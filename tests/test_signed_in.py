import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from router import UpstreamError
from fusion_router.signed_in import AppServer, SignedInRouter


class FakeAppServer:
    calls = []

    def __init__(self, executable, home, cwd, timeout):
        self.name = home.name

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def initialize(self):
        pass

    def quota_usage(self):
        return {"exhausted": 100, "first": 10, "second": 20}[self.name]

    def catalog(self):
        return {
            "quick": {"isDefault": True},
            "deep": {"supportedReasoningEfforts": [{"reasoningEffort": "high"}]},
        }

    def answer(self, model, effort, prompt, cwd):
        self.calls.append((self.name, model, effort, prompt))
        return "test answer"


class SignedInTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        FakeAppServer.calls.clear()
        config = self.root / "config.toml"
        config.write_text("""
[codex]
executable = "fake"
[profiles.a]
home = "first"
[profiles.b]
home = "second"
[profiles.c]
home = "exhausted"
[routing]
max_prompt_chars = 2400
escalation_threshold = 300
strong = ["deep"]
[tasks.review]
docs = ["review.md"]
checkpoint = true
""", encoding="utf-8")
        self.router = SignedInRouter(config, app_server=FakeAppServer)

    def test_quota_rotation_and_explicit_model(self):
        self.assertEqual(self.router.public_models(), ["auto", "deep", "quick"])
        for _ in range(2):
            result = self.router.complete({"input": "Hello", "model": "deep"})
            self.assertEqual(result["model"], "deep")
        self.assertEqual([call[:2] for call in FakeAppServer.calls],
                         [("first", "deep"), ("second", "deep")])

    def test_retryable_profile_failure_rotates_and_cools_down(self):
        class FailingFirstProfile(FakeAppServer):
            def answer(self, model, effort, prompt, cwd):
                result = super().answer(model, effort, prompt, cwd)
                if self.name == "first":
                    raise UpstreamError(502, "Simulated disconnect", retryable=True)
                return result

        self.router.app_server = FailingFirstProfile
        for _ in range(2):
            result = self.router.complete({"input": "Hello"})
            self.assertEqual(result["output_text"], "test answer")
        self.assertEqual([call[0] for call in FakeAppServer.calls],
                         ["first", "second", "second"])

    def test_catalog_rejects_repeated_cursor(self):
        app = AppServer.__new__(AppServer)
        page = {"data": [{"model": "quick"}], "nextCursor": "repeat"}
        with patch.object(app, "call", side_effect=[page, page, {"data": []}]) as call:
            with self.assertRaisesRegex(UpstreamError, "repeated a model catalog cursor"):
                app.catalog()
        self.assertEqual(call.call_count, 2)

    def test_native_strong_route_supports_newer_effort_levels(self):
        class NewCatalog(FakeAppServer):
            def catalog(self):
                return {"deep": {"supportedReasoningEfforts": [
                    {"reasoningEffort": "medium"}, {"reasoningEffort": "xhigh"},
                ], "defaultReasoningEffort": "medium"}}

        self.router.app_server = NewCatalog
        self.router.generate("Review this design.", "strong")
        self.assertEqual(FakeAppServer.calls[-1][2], "xhigh")

    def test_native_text_uses_the_active_user_task_for_routing(self):
        self.router.routing.update(escalation_threshold=1800, fusion_enabled=False)
        original = {"role": "user", "content": "Plan a schema migration with rollback."}
        history = [original, {"role": "assistant", "content": "Ready."}]
        for followup, model in (("Continue.", "deep"), ("Say hello.", "quick")):
            with self.subTest(followup=followup):
                result = self.router.complete({"messages": history + [{"role": "user", "content": followup}]})
                self.assertEqual(result["model"], model)

    def test_native_compaction_keeps_the_task_a_continuation_refers_to(self):
        self.router.routing.update(escalation_threshold=1800, fusion_enabled=False)
        original = "Plan a schema migration with rollback."
        self.router.complete({"messages": [
            {"role": "user", "content": original},
            {"role": "assistant", "content": "Earlier discussion " * 200},
            {"role": "user", "content": "Continue."},
        ]})
        _, model, _, prompt = FakeAppServer.calls[-1]
        self.assertEqual(model, "deep")
        self.assertIn(original, prompt)
        self.assertIn("Continue.", prompt)
        self.assertNotIn("Earlier discussion", prompt)

    def test_fusion_routes_final_to_strong_model_and_writes_task_checkpoint(self):
        (self.root / "review.md").write_text("Review the local criteria.", encoding="utf-8")
        with self.router.stream({"input": "Refactor " + "module " * 50,
                                 "metadata": {"task": "review"}}) as events:
            self.assertEqual(list(events)[-1][0], "response.completed")
        calls = FakeAppServer.calls
        self.assertEqual([call[1] for call in calls], ["quick", "quick", "deep"])
        self.assertEqual(calls[-1][2], "high")
        self.assertIn("Review the local criteria.", calls[-1][3])
        self.assertIn("Fusion: True", (self.root / ".fusion" / "review.md").read_text())

    def test_checkpoint_write_failure_preserves_the_successful_response_and_previous_checkpoint(self):
        self.router.complete({"input": "Review", "metadata": {"task": "review"}})
        directory = self.root / ".fusion"
        checkpoint = directory / "review.md"
        before = checkpoint.read_text()
        with (
            patch("fusion_router.signed_in.os.replace", side_effect=PermissionError("cannot replace")),
            patch("builtins.print") as diagnostic,
        ):
            result = self.router.complete({"input": "Review again", "metadata": {"task": "review"}})
        self.assertEqual(result["output_text"], "test answer")
        diagnostic.assert_called_once()
        self.assertEqual(checkpoint.read_text(), before)
        self.assertEqual(list(directory.iterdir()), [checkpoint])

    def test_compaction_preserves_instructions_and_latest_message(self):
        messages = [
            {"role": "developer", "content": "Keep this policy."},
            {"role": "user", "content": "older " * 1000},
            {"role": "user", "content": "Keep this question."},
        ]
        prompt = self.router.prompt(messages, {})
        self.assertLessEqual(len(prompt), 2400)
        self.assertIn("Keep this policy.", prompt)
        self.assertIn("Keep this question.", prompt)
        self.assertIn("Older conversation turns omitted", prompt)
        self.assertNotIn("older older", prompt)

    def test_non_finite_timeout_is_rejected_during_startup(self):
        config = self.root / "invalid.toml"
        for timeout in ("inf", "nan"):
            with self.subTest(timeout=timeout):
                config.write_text(
                    f'[codex]\nexecutable = "fake"\ntimeout = {timeout}\n[profiles.a]\nhome = "first"\n',
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "finite"):
                    SignedInRouter(config, app_server=FakeAppServer)

    def test_malformed_request_fields_fail_before_model_selection(self):
        requests = [
            {"input": "Hello", "instructions": []},
            {"input": "Hello", "metadata": []},
            {"input": [{"role": {}, "content": "Hello"}]},
            {"input": [{"role": "user", "content": [{"type": [], "text": "Hello"}]}]},
        ]
        for body in requests:
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.router.complete(body)
        self.assertEqual(FakeAppServer.calls, [])


if __name__ == "__main__":
    unittest.main()
