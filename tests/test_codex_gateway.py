import json
import tempfile
import unittest
import urllib.error
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from http.client import HTTPConnection, IncompleteRead
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import patch

from fusion_router.gateway import CodexGateway
from fusion_router.http_server import make_handler
from fusion_router.turn_analysis import inspect_turn
from router import UpstreamError


class GatewayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Path(directory.name) / "config.toml"
        config.write_text('[codex]\nexecutable = "fake"\n[cc_switch]\ncache = "cache.json"')
        self.gateway = CodexGateway(config)
        self.first = ("cc-switch", "first")
        self.second = ("cc-switch", "second")
        catalog = {"example": {"isDefault": True}}
        self.gateway.snapshots = lambda: [
            (self.first, (catalog, True, 10)),
            (self.second, (catalog, True, 20)),
        ]

    def test_tool_history_survives_quota_failover_and_compaction_keeps_affinity(self):
        calls = []

        def request(route, payload, headers, account):
            calls.append((route, dict(payload), account))
            if account == self.first:
                raise UpstreamError(429, "Quota", retryable=True)
            return nullcontext(None)

        items = [
            {"role": "user", "content": "Read a fixture"},
            {"type": "function_call", "name": "read", "arguments": "{}", "call_id": "call_1"},
            {"type": "function_call_output", "call_id": "call_1", "output": "fixture"},
        ]
        tools = [{"type": "function", "name": "read", "parameters": {"type": "object"}}]
        headers = {"session_id": "session"}
        with patch.object(self.gateway, "request", side_effect=request):
            with self.gateway.inference("responses", {"input": items, "tools": tools}, headers):
                pass
            with self.gateway.inference("responses/compact", {
                "input": [{"type": "compaction", "encrypted_content": "opaque"}],
            }, headers):
                pass
        self.assertEqual([call[2] for call in calls], [self.first, self.second, self.second])
        self.assertEqual(calls[1][1]["input"], items)
        self.assertEqual(calls[1][1]["tools"], tools)
        self.assertEqual(calls[1][1]["prompt_cache_key"], "session")
        self.assertFalse(calls[1][1]["store"])

    def test_usage_statistics_reload_without_request_content(self):
        from fusion_router.usage import load_usage

        self.gateway.routing["persist_usage_stats"] = True
        self.gateway.observe_usage("example", False, {
            "output_tokens": 25, "ignored": "private request content",
        })
        self.assertEqual(load_usage(self.gateway.root), {("example", False): (1, 25)})
        saved = self.gateway.root / ".fusion" / "model-usage.json"
        self.assertNotIn("private request content", saved.read_text())

    def test_usage_persistence_does_not_hold_the_routing_lock(self):
        self.gateway.routing["persist_usage_stats"] = True

        def save(root, measurements):
            acquired = self.gateway.lock.acquire(blocking=False)
            if acquired:
                self.gateway.lock.release()
            self.assertTrue(acquired, "Writing usage must leave the routing lock available")
            self.assertEqual(measurements[("example", False)], (1, 12))

        with patch("fusion_router.gateway.save_usage", side_effect=save) as persist:
            self.gateway.observe_usage("example", False, {"output_tokens": 12})
        persist.assert_called_once()

    def test_usage_logging_records_only_valid_token_counts(self):
        self.gateway.routing["log_token_usage"] = True
        usage = {
            "input_tokens": "unstructured upstream value",
            "input_tokens_details": {"cached_tokens": True, "cache_write_tokens": 24},
            "output_tokens": 16, "output_tokens_details": {"reasoning_tokens": 6},
        }
        with patch("builtins.print") as output:
            self.gateway.observe_usage("example", False, usage)
        logged = json.loads(output.call_args.args[0])
        self.assertEqual(logged, {
            "model": "example", "stage": "inference", "input_tokens": None,
            "cached_tokens": None, "cache_write_tokens": 24,
            "reasoning_tokens": 6, "output_tokens": 16,
        })

    def test_warm_tool_turn_reuses_account_without_catalog_discovery(self):
        from time import monotonic

        body = {"input": [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}]}
        self.gateway.affinity["session"] = self.first, "example", inspect_turn(body["input"]).key
        self.gateway.cache[self.first] = (
            monotonic() + 30, {"example": {"isDefault": True}}, True, 10,
        )
        with (
            patch.object(self.gateway, "snapshots",
                         side_effect=AssertionError("warm turn should not scan accounts")),
            patch.object(self.gateway, "request", return_value=nullcontext(None)) as request,
        ):
            with self.gateway.inference("responses", body, {"session_id": "session"}):
                pass
        self.assertEqual(request.call_args.args[-1], self.first)

    def test_warm_turn_refreshes_an_expired_model_catalog(self):
        body = {"input": "Continue checking"}
        turn = inspect_turn(body["input"]).key
        self.gateway.affinity["session"] = (self.first, "retired", turn)
        self.gateway.cache[self.first] = (90, {"retired": {}}, True, 0)
        with (
            patch("fusion_router.gateway.time.monotonic", return_value=100),
            patch.object(self.gateway, "snapshot", return_value=({"example": {}}, True, 10)) as snapshot,
            patch.object(self.gateway, "snapshots", side_effect=AssertionError("only refresh the pinned account")),
            patch.object(self.gateway, "request", return_value=nullcontext(None)) as request,
        ):
            with self.gateway.inference("responses", body, {"session_id": "session"}):
                pass
        self.assertEqual(request.call_args.args[1]["model"], "example")
        snapshot.assert_called_once_with(self.first)

    def test_image_inputs_and_tool_results_use_image_capable_models(self):
        text = {"inputModalities": ["text"], "isDefault": True}
        vision = {"inputModalities": ["text", "image"]}
        catalog = {"text": text, "vision": vision}
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        image = {"type": "input_image", "file_id": "fixture"}
        message = {"role": "user", "content": [{"type": "input_text", "text": "Inspect this."}]}
        tool = {"type": "function_call_output", "call_id": "capture", "output": [image]}
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            for items in ([message], [{**message, "content": [*message["content"], image]}], [message, tool]):
                with self.gateway.inference("responses", {"input": items, "model": "text"}, {}):
                    pass
        self.assertEqual([call.args[1]["model"] for call in request.call_args_list], ["text", "vision", "vision"])
        self.assertEqual(request.call_args.args[1]["input"], [message, tool])

    def test_image_routing_respects_model_pins_and_older_catalogs(self):
        catalog = {"text": {"inputModalities": ["text"]}, "older": {}}
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        self.gateway.routing["gateway_auto_models"] = False
        items = [{"role": "user", "content": [{"type": "input_image", "file_id": "fixture"}]}]
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            with self.assertRaisesRegex(UpstreamError, "for image input"):
                with self.gateway.inference("responses", {"input": items, "model": "text"}, {}):
                    self.fail("Image input should never be sent to a text-only model")
            with self.gateway.inference("responses", {"input": items, "model": "older"}, {}):
                pass
        request.assert_called_once()
        self.assertEqual(request.call_args.args[1]["model"], "older")

    def test_complex_turn_escalates_and_reuses_bounded_fusion_classifier(self):
        catalog = {
            "deep": {"supportedReasoningEfforts": [
                {"reasoningEffort": "high"}, {"reasoningEffort": "medium"},
            ]},
            "fast": {"supportedReasoningEfforts": [{"reasoningEffort": "low"}]},
        }
        self.gateway.routing.update({"strong": ["deep"], "fast": ["fast"], "escalation_threshold": 200})
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        self.gateway.snapshot = lambda name: (catalog, True, 0)
        prompt = "Refactor " + "large " * 400
        requests = []

        def request(route, payload, headers, name, timeout=None):
            requests.append((payload["model"], dict(payload), timeout))
            if payload["model"] == "fast":
                return nullcontext([
                    b"event: response.output_text.done\n",
                    b'data: {"text":"MEDIUM"}\n', b"\n",
                    b'data: {"type":"response.completed","response":{}}\n', b"\n",
                ])
            return nullcontext(None)

        with patch.object(self.gateway, "request", side_effect=request):
            for _ in range(2):
                with self.gateway.inference("responses", {"input": prompt}, {"session_id": "fusion"}):
                    pass
        self.assertEqual([call[0] for call in requests], ["fast", "deep", "deep"])
        self.assertLessEqual(len(requests[0][1]["input"][0]["content"]), 1600)
        self.assertEqual(requests[0][1]["reasoning"]["effort"], "low")
        self.assertEqual(requests[1][1]["input"], [{"role": "user", "content": prompt}])
        self.assertEqual(requests[1][1]["reasoning"]["effort"], "medium")

    def test_classifier_retries_after_truncation_and_caches_only_completed_decisions(self):
        catalog = {
            "deep": {"supportedReasoningEfforts": [
                {"reasoningEffort": "medium"}, {"reasoningEffort": "high"},
            ]},
            "fast": {"supportedReasoningEfforts": [{"reasoningEffort": "medium"}]},
        }
        self.gateway.routing["fast"] = ["fast"]
        self.gateway.snapshot = lambda name: (catalog, True, 0)
        answer = [b'data: {"type":"response.output_text.done","text":"MEDIUM"}\n', b"\n"]
        done = [b'data: {"type":"response.completed","response":{}}\n', b"\n"]
        with patch.object(self.gateway, "request", side_effect=[
            nullcontext(answer), nullcontext(answer + done),
        ]) as request:
            results = [self.gateway.fusion_effort(self.first, "deep", "Audit", "test", {}) for _ in range(3)]
        self.assertEqual(results, [("high", False), ("medium", True), ("medium", True)])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args.args[1]["reasoning"], {"effort": "medium"})

    def test_classifier_rate_limit_pauses_only_the_classifier(self):
        deep = {"supportedReasoningEfforts": [{"reasoningEffort": "medium"}, {"reasoningEffort": "high"}]}
        snapshot = ({"deep": deep, "fast": {}}, True, 0)
        self.gateway.routing.update(strong=["deep"], fast=["fast"], escalation_threshold=1)
        self.gateway.snapshots = lambda: [(self.first, snapshot)]
        self.gateway.snapshot = lambda name: snapshot
        calls = []

        def request(route, payload, headers, name, timeout=None):
            calls.append((name, payload["model"], payload.get("reasoning")))
            if payload["model"] == "fast":
                raise UpstreamError(429, "Quota", retryable=False, retry_after=120)
            return nullcontext(None)

        with patch.object(self.gateway, "request", side_effect=request):
            for now in (100, 219, 220):
                with patch("fusion_router.gateway.time.monotonic", return_value=now):
                    with self.gateway.inference("responses", {"input": "Refactor"}, {}) as result:
                        self.assertFalse(result[-1])
        self.assertFalse(self.gateway.unavailable_until)
        self.assertEqual(calls, [
            (self.first, "fast", None), (self.first, "deep", {"effort": "high"}),
            (self.first, "deep", {"effort": "high"}),
            (self.first, "fast", None), (self.first, "deep", {"effort": "high"}),
        ])

    def test_main_rate_limit_after_classifier_failure_still_fails_over(self):
        deep = {"supportedReasoningEfforts": [{"reasoningEffort": "medium"}, {"reasoningEffort": "high"}]}
        snapshots = {
            self.first: ({"deep": deep, "fast": {}}, True, 0),
            self.second: ({"deep": deep}, True, 10),
        }
        self.gateway.routing.update(strong=["deep"], fast=["fast"], escalation_threshold=1)
        self.gateway.snapshots = lambda: list(snapshots.items())
        self.gateway.snapshot = snapshots.__getitem__
        with (
            patch.object(self.gateway, "request", side_effect=[
                UpstreamError(503, "Classifier overloaded", retry_after=30),
                UpstreamError(429, "Inference quota", retryable=True, retry_after=120),
                nullcontext(None),
            ]) as request,
            patch("fusion_router.gateway.time.monotonic", return_value=100),
        ):
            with self.gateway.inference("responses", {"input": "Refactor"}, {}):
                pass
        self.assertEqual([(call.args[3], call.args[1]["model"]) for call in request.call_args_list],
                         [(self.first, "fast"), (self.first, "deep"), (self.second, "deep")])
        self.assertEqual(self.gateway.unavailable_until, {self.first: 220})

    def test_concurrent_requests_share_one_classifier_for_the_same_turn(self):
        self.gateway.routing["fast"] = ["fast"]
        self.gateway.snapshot = lambda name: ({"fast": {}, "deep": {}}, True, 0)
        first_request = Event()
        follower_arrived = Event()
        release = Event()
        result = Future.result

        def wait_for_result(future, timeout=None):
            if current_thread().name.startswith("classifier"):
                follower_arrived.set()
            return result(future, timeout)

        def classify(*args, **kwargs):
            if first_request.is_set():
                follower_arrived.set()
            first_request.set()
            if not release.wait(3):
                raise AssertionError("Classifier request was not released")
            return nullcontext([
                b'data: {"type":"response.output_text.done","text":"MEDIUM"}\n', b"\n",
                b'data: {"type":"response.completed","response":{}}\n', b"\n",
            ])

        args = (self.first, "deep", "Audit", "session", {})
        with (
            patch.object(Future, "result", new=wait_for_result),
            patch.object(self.gateway, "request", side_effect=classify) as request,
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="classifier") as pool,
        ):
            first = pool.submit(self.gateway.fusion_effort, *args)
            try:
                self.assertTrue(first_request.wait(3))
                second = pool.submit(self.gateway.fusion_effort, *args)
                self.assertTrue(follower_arrived.wait(3))
            finally:
                release.set()
            self.assertEqual(first.result(3), ("medium", True))
            self.assertEqual(second.result(3), ("medium", True))
        request.assert_called_once()

    def test_same_model_rotates_even_if_only_one_account_marks_it_default(self):
        self.gateway.routing["gateway_auto_models"] = False
        self.gateway.snapshots = lambda: [
            (self.first, ({"example": {"isDefault": True}}, True, 10)),
            (self.second, ({"example": {"isDefault": False}}, True, 20)),
        ]
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            for session in ("first-session", "second-session"):
                with self.gateway.inference("responses", {"model": "example", "input": "hello"},
                                            {"session_id": session}):
                    pass
        self.assertEqual([call.args[-1] for call in request.call_args_list], [self.first, self.second])

    def test_new_sessions_prefer_an_idle_equivalent_account(self):
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            with self.gateway.inference("responses", {"input": "first"}, {"session_id": "one"}):
                with self.gateway.inference("responses", {"input": "second"}, {"session_id": "two"}):
                    pass
                with self.gateway.inference("responses", {"input": "third"}, {"session_id": "three"}):
                    pass
        self.assertEqual([call.args[-1] for call in request.call_args_list],
                         [self.first, self.second, self.second])
        self.assertFalse(self.gateway.active_requests)

    def test_turn_change_can_escalate_model_and_refresh_task_context(self):
        context = self.gateway.root / "guide.md"
        context.write_text("original reference", encoding="utf-8")
        self.gateway.tasks["work"] = {"docs": ["guide.md"]}
        self.gateway.routing.update({"fast": ["fast"], "strong": ["deep"],
                                     "escalation_threshold": 200, "gateway_fusion_enabled": False})
        self.gateway.snapshots = lambda: [(self.first, ({"fast": {}, "deep": {}}, True, 0))]
        headers = {"session_id": "session", "X-Fusion-Task": "work"}
        first = {"role": "user", "content": "Hello"}
        tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
        second = {"role": "user", "content": "Design the architecture"}
        payloads = []

        def request(route, payload, headers, name):
            payloads.append(dict(payload))
            return nullcontext(None)

        with patch.object(self.gateway, "request", side_effect=request):
            with self.gateway.inference("responses", {"input": [first]}, headers):
                pass
            context.write_text("updated reference", encoding="utf-8")
            for items in ([first, tool_output], [first, tool_output, second]):
                with self.gateway.inference("responses", {"input": items}, headers):
                    pass
        self.assertEqual([item["model"] for item in payloads], ["fast", "fast", "deep"])
        self.assertEqual(payloads[0]["instructions"], payloads[1]["instructions"])
        self.assertIn("updated reference", payloads[2]["instructions"])

    def test_truncated_stream_emits_error_and_success_terminates(self):
        incomplete = [b'event: response.created\n', b'data: {"type":"response.created"}\n', b'\n']
        events = list(self.gateway.gateway_events(incomplete, "", {}, "example", False, False))
        self.assertEqual([event for event, _ in events], ["response.created", "error"])
        self.assertEqual(events[-1][1]["code"], "upstream_stream_incomplete")
        done = incomplete + [b'data: {"type":"response.completed","response":{}}\n', b'\n']
        events = list(self.gateway.gateway_events(done, "", {}, "example", False, False))
        self.assertEqual([event for event, _ in events], ["response.created", "response.completed"])

    def test_response_outcomes_are_preserved_over_http(self):
        class Upstream(BytesIO):
            headers = {"x-codex-turn-state": "test-state"}

        class Interrupted(Upstream):
            def __iter__(self):
                yield b'data: {"type":"response.created"}\n'
                yield b"\n"
                raise IncompleteRead(b"private partial response")

        incomplete = {"status": "incomplete", "output": [], "incomplete_details": {"reason": "max_output_tokens"}}
        terminal = {"type": "response.incomplete", "response": incomplete}
        cases = [
            ("responses", True, Interrupted(), 200, "upstream_stream_incomplete"),
            ("responses", False, Upstream(b'data: {"type":"response.completed","response":null}\n\n'), 502,
             "upstream_error"),
            ("responses", False, Upstream(f"data: {json.dumps(terminal)}\n\n".encode()), 200, incomplete),
            ("responses", "false", Upstream(), 400, "invalid_request_error"),
        ]

        handler = make_handler(self.gateway, 2048)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                for route, streaming, upstream, status, expected in cases:
                    with (
                        self.subTest(route=route, streaming=streaming, expected=expected),
                        patch.object(self.gateway, "request", return_value=upstream),
                        patch.object(handler, "log_message"),
                    ):
                        client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                        try:
                            body = json.dumps({"input": "test", "stream": streaming})
                            client.request("POST", "/v1/" + route, body)
                            response = client.getresponse()
                            self.assertEqual(response.status, status)
                            data = response.read()
                            if streaming is True:
                                self.assertEqual(response.getheader("x-codex-turn-state"), "test-state")
                                self.assertIn(b"event: response.created", data)
                                self.assertIn(b"event: error\n", data)
                                self.assertIn(expected.encode(), data)
                                self.assertNotIn(b"private partial response", data)
                            elif isinstance(expected, dict):
                                self.assertEqual(json.loads(data), expected)
                            else:
                                self.assertEqual(json.loads(data)["error"]["type"], expected)
                        finally:
                            client.close()
            finally:
                server.shutdown()
                thread.join()

    def test_codex_model_discovery_accepts_the_client_version_query(self):
        handler = make_handler(self.gateway, 2048)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            try:
                with patch.object(handler, "log_message"):
                    client.request("GET", "/v1/models?client_version=0.180.0")
                    response = client.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertEqual([model["id"] for model in json.loads(response.read())["data"]],
                                     ["auto", "example"])
            finally:
                client.close()
                server.shutdown()
                thread.join()

    def test_http_reports_validation_compaction_and_retry_errors(self):
        valid_body = {"input": "test"}
        cases = [
            ("/v1/responses", {"input": [{"type": []}]}, None, 400, "invalid_request_error", None),
            ("/v1/responses/compact", valid_body, BytesIO(b"invalid JSON"), 502, "upstream_error", None),
            ("/v1/responses/compact", valid_body, BytesIO(b"[]"), 502, "upstream_error", None),
            ("/v1/responses/compact", valid_body, BytesIO(b'{"output":[]}'), 200, None, None),
            ("/v1/responses", valid_body, UpstreamError(429, "Quota", retryable=False, retry_after=120),
             429, "upstream_error", "120"),
        ]
        handler = make_handler(self.gateway, 2048)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                for path, body, upstream, status, error_type, retry_after in cases:
                    with (
                        self.subTest(path=path, status=status),
                        patch.object(self.gateway, "request", side_effect=[upstream]) as request,
                        patch.object(handler, "log_message"),
                    ):
                        client = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                        try:
                            client.request("POST", path, json.dumps(body))
                            response = client.getresponse()
                            data = json.loads(response.read())
                            self.assertEqual(response.status, status)
                            self.assertEqual(response.getheader("Retry-After"), retry_after)
                            if error_type:
                                self.assertEqual(data["error"]["type"], error_type)
                            else:
                                self.assertEqual(data, {"output": []})
                            if upstream is None:
                                request.assert_not_called()
                        finally:
                            client.close()
            finally:
                server.shutdown()
                thread.join()

    def test_invalid_usage_metadata_does_not_block_completion(self):
        self.gateway.routing["log_token_usage"] = True
        stream = [b'data: {"type":"response.completed","response":{"usage":'
                  b'{"output_tokens":10,"input_tokens_details":"invalid"}}}\n', b"\n"]
        with patch("builtins.print"):
            events = list(self.gateway.gateway_events(stream, "", {}, "example", False, False))
        self.assertEqual([event for event, _ in events], ["response.completed"])
        self.assertEqual(self.gateway.usage["example", False], (1, 10))

    def test_quota_error_carries_retry_window_without_upstream_body(self):
        failure = urllib.error.HTTPError("https://chatgpt.com", 429, "Quota",
                                         {"Retry-After": "45"}, BytesIO(b"private response"))
        with (
            patch.object(self.gateway.cc_switch, "credentials", return_value={
                "accessToken": "test", "chatgptAccountId": "test",
            }),
            patch.object(self.gateway.opener, "open", side_effect=failure),
        ):
            with self.assertRaises(UpstreamError) as caught:
                self.gateway.request("responses", {}, {}, self.first)
        self.assertEqual(caught.exception.retry_after, 45)
        self.assertNotIn("private response", str(caught.exception))

    def test_overload_honors_http_date_retry_window(self):
        failure = urllib.error.HTTPError("https://chatgpt.com", 503, "Overloaded",
                                         {"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"}, BytesIO())
        with (
            patch.object(self.gateway.cc_switch, "credentials", return_value={
                "accessToken": "test", "chatgptAccountId": "test",
            }),
            patch.object(self.gateway.opener, "open", side_effect=[failure, nullcontext(None)]) as open_request,
            patch("fusion_router.gateway.time.time", return_value=100.5),
            patch("fusion_router.gateway.time.monotonic", return_value=100),
        ):
            with self.gateway.inference("responses", {"input": "hello"}, {}):
                pass
        self.assertEqual(open_request.call_count, 2)
        self.assertEqual(self.gateway.unavailable_until[self.first], 120)

    def test_upstream_no_retry_header_stops_account_failover(self):
        remote = urllib.error.HTTPError("https://chatgpt.com", 503, "Overloaded", {
            "x-should-retry": " false ", "Retry-After": "45",
        }, BytesIO())
        with (
            patch.object(self.gateway.cc_switch, "credentials", return_value={
                "accessToken": "test", "chatgptAccountId": "test",
            }),
            patch.object(self.gateway.opener, "open", side_effect=[remote, nullcontext(None)]) as request,
            patch("fusion_router.gateway.time.monotonic", return_value=100),
        ):
            with self.assertRaises(UpstreamError) as caught:
                with self.gateway.inference("responses", {"input": "hello"}, {}):
                    self.fail("The request must not be replayed")
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual(self.gateway.unavailable_until[self.first], 145)
        self.assertFalse(self.gateway.active_requests)
        request.assert_called_once()

    def test_persistent_reasoning_survives_automatic_effort_and_recovery(self):
        catalog = {"example": {"supportedReasoningEfforts": [
            {"reasoningEffort": "high"}, {"reasoningEffort": "max"},
        ], "defaultReasoningEffort": "high"}}
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        reasoning = {"experimental": {"persistent": {"deadline": "24h"}}}
        items = [{"role": "user", "content": "Check the architecture."},
                 {"type": "function_call_output", "call_id": "one", "status": "failed"},
                 {"type": "function_call_output", "call_id": "two", "status": "failed"}]
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            for options in (reasoning, {**reasoning, "effort": None}):
                with self.gateway.inference("responses", {"input": items, "reasoning": options}, {}):
                    pass
                self.assertEqual(request.call_args.args[1]["reasoning"], options)
        self.assertEqual(request.call_count, 2)

    def test_parallel_catalog_requests_share_the_same_probe(self):
        class App:
            def catalog(self):
                return {"example": {}}

            def quota_usage(self):
                return 25

        with (
            patch.object(self.gateway, "connect", return_value=nullcontext((App(), None))) as connect,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            snapshots = list(pool.map(self.gateway.snapshot, [self.first] * 4))
        self.assertEqual(snapshots, [({"example": {}}, True, 25)] * 4)
        connect.assert_called_once_with(self.first)

    def test_duplicate_terms_do_not_amplify_prompt_complexity(self):
        one = inspect_turn("Debug the issue")
        repeated = inspect_turn("Debug debug DEBUG debug the issue")
        self.assertEqual(repeated.score - one.score, 3)

    def test_default_complexity_gate_distinguishes_difficult_and_mechanical_prompts(self):
        prompts = [
            ("Find why simultaneous writers can both reserve the last seat. "
             "Fix it without dropping committed reservations.", True),
            ("Plan a schema migration with rollback while writes continue.", True),
            ("Investigate why concurrent checkouts can both claim the last ticket.", True),
            ("Design a zero-downtime migration for production accounts.", True),
            ("Debug why work is lost after a crash between writing the file and updating its index.", True),
            ("We need to migrate our production database online without interrupting writes.", True),
            ("Reconcile the billing worker and webhook so a payment cannot be applied twice.", True),
            ("Review this design for atomicity when two clients update the same balance.", True),
            ("Alphabetize these labels: architecture, security, concurrency, distributed, "
             "migration, refactor, debug, performance.", False),
            ("Count the words: " + "apple " * 1800, False),
            ("Summarize the following log:\n" + "debug performance " * 1000, False),
            ("Summarize this release note: Fix data loss in concurrent writes.", False),
            ("Find the definition of data loss in this glossary.", False),
            ("Review the wording of this incident title: Race condition during checkout.", False),
            ("Translate this paragraph into French: architecture migration performance concurrency "
             "distributed security refactor debug.", False),
            ("Format this text as a numbered list: architecture migration performance concurrency "
             "distributed security refactor debug.", False),
            ("Summarize the following log: failed tests.\n\nAlso fix the race condition causing the failures.", True),
        ]
        for prompt, strong in prompts:
            with self.subTest(prompt=prompt[:80]):
                self.assertEqual(inspect_turn(prompt).score >= 1800, strong)

    def test_continuations_inherit_the_latest_substantive_user_request(self):
        original = {"role": "user", "content": "Plan a schema migration with rollback."}
        history = [original, {"role": "assistant", "content": "Ready."},
                   {"role": "user", "content": "Continue."}, {"role": "user", "content": "Go ahead."}]
        original_signals = inspect_turn([original])
        signals = inspect_turn(history)
        self.assertEqual(signals.score, original_signals.score)
        self.assertEqual(signals.prompt, original_signals.prompt)
        self.assertNotEqual(signals.key, original_signals.key)
        self.assertLess(inspect_turn(history + [{"role": "user", "content": "Say hello."}]).score, 1800)

    def test_high_risk_task_goes_directly_to_high_effort(self):
        catalog = {
            "cheap": {"supportedReasoningEfforts": [{"reasoningEffort": "low"}]},
            "deep": {"supportedReasoningEfforts": [
                {"reasoningEffort": "medium"}, {"reasoningEffort": "high"},
            ]},
        }
        self.gateway.routing.update(fast=["cheap"], strong=["cheap", "deep"])
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        self.gateway.snapshot = lambda name: (catalog, True, 0)
        with patch.object(self.gateway, "request", return_value=nullcontext([])) as request:
            with self.gateway.inference("responses", {"input": "Plan a schema migration with rollback."}, {}):
                pass
        request.assert_called_once()
        self.assertEqual(request.call_args.args[1]["model"], "deep")
        self.assertEqual(request.call_args.args[1]["reasoning"], {"effort": "high"})

    def test_encrypted_reasoning_prefers_a_model_with_effort_headroom(self):
        self.gateway.routing.update(fast=["cheap"], strong=["deep"], gateway_fusion_enabled=False)
        catalog = {
            "cheap": {"supportedReasoningEfforts": [{"reasoningEffort": "low"}]},
            "deep": {"supportedReasoningEfforts": [
                {"reasoningEffort": "low"}, {"reasoningEffort": "high"},
            ]},
        }
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        self.gateway.snapshot = lambda name: (catalog, True, 0)
        headers = {"session_id": "opaque"}
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            with self.gateway.inference("responses", {"input": "Hello"}, {}):
                pass
            with self.gateway.inference("responses", {
                "input": "Hello", "include": ["reasoning.encrypted_content"],
            }, headers):
                pass
            with self.gateway.inference("responses", {
                "input": [{"type": "reasoning", "encrypted_content": "opaque"},
                          {"role": "user", "content": "Plan a schema migration with rollback."}],
            }, headers):
                pass
        self.assertEqual([(call.args[1]["model"], call.args[1]["reasoning"]["effort"])
                          for call in request.call_args_list],
                         [("cheap", "low"), ("deep", "low"), ("deep", "high")])
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            self.gateway.routing["gateway_auto_models"] = False
            with self.gateway.inference("responses", {
                "input": "Hello", "model": "cheap", "include": ["reasoning.encrypted_content"],
            }, {}):
                pass
            self.gateway.routing.update(gateway_auto_models=True, gateway_auto_effort=False)
            with self.gateway.inference("responses", {
                "input": "Hello", "include": ["reasoning.encrypted_content"],
            }, {}):
                pass
        self.assertEqual([call.args[1]["model"] for call in request.call_args_list], ["cheap", "cheap"])

    def test_usage_observations_do_not_change_equivalent_model_ranking(self):
        self.gateway.snapshots = lambda: [(self.first, ({"first": {}, "second": {}}, True, 0))]
        for _ in range(5):
            self.gateway.observe_usage("first", False, {"output_tokens": 300})
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            with self.gateway.inference("responses", {"input": "Hello"}, {}):
                pass
        self.assertEqual(request.call_args.args[1]["model"], "first")

    def test_tool_recovery_keeps_the_route_without_an_auxiliary_model(self):
        self.gateway.routing.update({"fast": ["cheap"], "strong": ["deep"]})
        catalog = {
            "cheap": {"supportedReasoningEfforts": [
                {"reasoningEffort": "low"}, {"reasoningEffort": "medium"}, {"reasoningEffort": "high"},
                {"reasoningEffort": "xhigh"}, {"reasoningEffort": "max"},
            ]},
            "deep": {},
        }
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        user = {"role": "user", "content": "Check the build."}
        first = {"type": "function_call_output", "call_id": "one", "output": "Exit code: 1\nOutput:\nfailed"}
        second = {"type": "function_call_output", "call_id": "two",
                  "output": "Chunk ID: test\nProcess exited with code 7\nOutput:\nerror"}
        success = {"type": "function_call_output", "call_id": "three",
                   "output": "Exit code: 0\nOutput:\nExit code: 2"}
        typed_failure = {**second, "output": [
            {"type": "input_image"},
            {"type": "input_text", "text": second["output"]},
        ]}
        pending = {"type": "function_call_output", "call_id": "four",
                   "status": "in_progress", "output": ""}
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            for items in ([user, first, first], [user, first, second], [user, first, typed_failure, pending],
                          [user, first, second, success], [user, first, second, user]):
                with self.gateway.inference("responses", {"input": items}, {"session_id": "recovery"}):
                    pass
        self.assertEqual([call.args[1]["model"] for call in request.call_args_list], ["cheap"] * 5)
        self.assertEqual([call.args[1]["reasoning"]["effort"] for call in request.call_args_list],
                         ["low", "max", "max", "low", "low"])

    def test_automatic_effort_adapts_to_catalog_without_high_or_low(self):
        def model(*levels):
            return {"supportedReasoningEfforts": [{"reasoningEffort": level} for level in levels]}

        catalog = {"deep": model("medium", "xhigh"), "medium-only": model("medium"), "fast": model("minimal")}
        self.gateway.routing["escalation_threshold"] = 200
        self.gateway.snapshots = lambda: [(self.first, (catalog, True, 0))]
        with patch.object(self.gateway, "request", return_value=nullcontext(None)) as request:
            with self.gateway.inference("responses", {"input": "Audit architecture", "model": "medium-only"}, {}):
                pass
            self.gateway.routing["fast"] = ["fast"]
            with self.gateway.inference("responses", {"input": "Hello"}, {}):
                pass
        self.assertEqual(
            [(call.args[1]["model"], call.args[1].get("reasoning")) for call in request.call_args_list],
            [("deep", {"effort": "xhigh"}), ("fast", {"effort": "minimal"})],
        )
