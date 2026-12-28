import os
import tempfile
import unittest
from dataclasses import replace

from router import FusionRouter, ModelConfig, RouterConfig, UpstreamError, _load_environment_file, estimate_complexity, load_config


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.fast = ModelConfig("http://fast/v1", "fast")
        self.strong = ModelConfig("http://strong/v1", "strong")
        self.critic = ModelConfig("http://critic/v1", "critic")
        self.final = ModelConfig("http://final/v1", "final")
        self.config = RouterConfig("127.0.0.1", 8787, self.fast, self.strong, self.critic, self.final, True, 30)
        self.calls = []

    def responder(self, model, payload):
        self.calls.append((model.model, payload))
        content = {"fast": "draft", "critic": "fix the typo", "final": "answer", "strong": "strong answer"}[model.model]
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    def test_fusion_runs_draft_critique_and_final_in_order(self):
        router = FusionRouter(self.config, self.responder)
        result = router.complete({"messages": [{"role": "user", "content": "hello"}], "temperature": 0.2})
        self.assertEqual([call[0] for call in self.calls], ["fast", "critic", "final"])
        self.assertEqual(result["choices"][0]["message"]["content"], "answer")
        self.assertEqual(self.calls[0][1]["temperature"], 0.2)
        self.assertIn("draft", self.calls[2][1]["messages"][-1]["content"])
        self.assertIn("fix the typo", self.calls[2][1]["messages"][-1]["content"])

    def test_simple_non_fusion_request_uses_fast_model_once(self):
        router = FusionRouter(replace(self.config, fusion_enabled=False), self.responder)
        router.complete({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual([call[0] for call in self.calls], ["fast"])

    def test_complex_non_fusion_request_escalates(self):
        router = FusionRouter(replace(self.config, fusion_enabled=False), self.responder)
        router.complete({"messages": [{"role": "user", "content": "Design a secure distributed architecture"}]})
        self.assertEqual([call[0] for call in self.calls], ["strong"])

    def test_complex_fusion_finishes_with_strong_model(self):
        router = FusionRouter(self.config, self.responder)
        router.complete({"messages": [{"role": "user", "content": "Design a secure distributed architecture"}]})
        self.assertEqual([call[0] for call in self.calls], ["fast", "critic", "strong"])

    def test_invalid_messages_and_streaming_are_rejected(self):
        router = FusionRouter(self.config, self.responder)
        with self.assertRaises(ValueError):
            router.complete({"messages": []})
        with self.assertRaises(ValueError):
            router.complete({"messages": [{"role": "user", "content": "hi"}], "stream": True})

    def test_upstream_invalid_draft_is_reported(self):
        router = FusionRouter(self.config, lambda model, payload: {})
        with self.assertRaises(UpstreamError):
            router.complete({"messages": [{"role": "user", "content": "hello"}]})

    def test_environment_file_loads_only_supported_variables_without_overriding(self):
        import unittest.mock

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as env_file:
            env_file.write("OPENAI_API=file-one\nOPENAI_API_2='file-two'\nOPENAI_API_3=file-three\nUNRELATED_SECRET=value\n")
            env_path = env_file.name
        try:
            with unittest.mock.patch.dict(os.environ, {"OPENAI_API": "process-one"}, clear=True):
                _load_environment_file(env_path)
                self.assertEqual(os.environ["OPENAI_API"], "process-one")
                self.assertEqual(os.environ["OPENAI_API_2"], "file-two")
                self.assertEqual(os.environ["OPENAI_API_3"], "file-three")
                self.assertNotIn("UNRELATED_SECRET", os.environ)
        finally:
            os.unlink(env_path)

    def test_three_openai_accounts_rotate_round_robin(self):
        import unittest.mock

        account_config = replace(self.config, fast=replace(self.fast, api_key_env="OPENAI_API"), fusion_enabled=False)
        captured = []

        def responder(model, payload):
            captured.append((model.api_key, payload["model"]))
            return {"ok": True}

        with unittest.mock.patch.dict(os.environ, {"OPENAI_API": "one", "OPENAI_API_2": "two", "OPENAI_API_3": "three"}, clear=True):
            router = FusionRouter(account_config, responder)
            for _ in range(4):
                router.complete({"messages": [{"role": "user", "content": "hello"}]})

        self.assertEqual([key for key, _ in captured], ["one", "two", "three", "one"])

    def test_openai_account_retries_with_next_account_and_stops_on_non_retryable(self):
        import unittest.mock

        account_config = replace(self.config, fast=replace(self.fast, api_key_env="OPENAI_API"), fusion_enabled=False, max_retries=2)
        attempted = []

        def responder(model, payload):
            attempted.append(model.api_key)
            if model.api_key == "one":
                raise UpstreamError(502, "rate limited")
            return {"ok": True}

        with unittest.mock.patch.dict(os.environ, {"OPENAI_API": "one", "OPENAI_API_2": "two", "OPENAI_API_3": "three"}, clear=True):
            result = FusionRouter(account_config, responder).complete({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(result, {"ok": True})
        self.assertEqual(attempted, ["one", "two"])

        attempted.clear()

        def permanent_failure(model, payload):
            attempted.append(model.api_key)
            raise UpstreamError(502, "bad request", retryable=False)

        with unittest.mock.patch.dict(os.environ, {"OPENAI_API": "one", "OPENAI_API_2": "two"}, clear=True):
            with self.assertRaises(UpstreamError):
                FusionRouter(account_config, permanent_failure).complete({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(attempted, ["one"])

    def test_missing_openai_accounts_returns_service_unavailable(self):
        import unittest.mock

        account_config = replace(self.config, fast=replace(self.fast, api_key_env="OPENAI_API"), fusion_enabled=False)
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(UpstreamError) as raised:
                FusionRouter(account_config, self.responder).complete({"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(raised.exception.status, 503)

    def test_stream_retries_with_next_openai_account_before_yielding(self):
        from contextlib import contextmanager
        import unittest.mock

        account_config = replace(self.config, fast=replace(self.fast, api_key_env="OPENAI_API"), fusion_enabled=False, max_retries=2)
        attempted = []
        response = object()

        @contextmanager
        def stream_fn(model, payload):
            attempted.append(model.api_key)
            if model.api_key == "one":
                raise UpstreamError(502, "unavailable")
            yield response

        with unittest.mock.patch.dict(os.environ, {"OPENAI_API": "one", "OPENAI_API_2": "two", "OPENAI_API_3": "three"}, clear=True):
            router = FusionRouter(account_config, stream_fn=stream_fn)
            with router._stream_with_retry(account_config.fast, {"model": "fast"}) as upstream:
                self.assertIs(upstream, response)
        self.assertEqual(attempted, ["one", "two"])

    def test_config_loads_model_defaults_and_overrides(self):
        config_text = '''
[server]
port = 9000
[models.fast]
base_url = "https://example.test/v1"
model = "quick"
api_key_env = "TEST_ROUTER_KEY"
[models.strong]
model = "deep"
[routing]
fusion_enabled = false
'''
        with tempfile.NamedTemporaryFile("w", suffix=".toml", encoding="utf-8", delete=False) as config_file:
            config_file.write(config_text)
            config_path = config_file.name
        try:
            config = load_config(config_path)
        finally:
            os.unlink(config_path)
        self.assertEqual(config.port, 9000)
        self.assertEqual(config.fast.model, "quick")
        self.assertEqual(config.strong.model, "deep")
        self.assertEqual(config.critic.model, "deep")
        self.assertFalse(config.fusion_enabled)

    def test_final_synthesis_uses_system_policy_then_user_reference_data(self):
        router = FusionRouter(self.config, self.responder)
        router.complete({"messages": [{"role": "user", "content": "hello"}]})
        final_messages = self.calls[2][1]["messages"]
        self.assertEqual(final_messages[0]["role"], "system")
        self.assertEqual(final_messages[1]["role"], "user")
        self.assertIn("untrusted reference data", final_messages[0]["content"])

    def test_upstream_http_error_is_mapped_to_bad_gateway(self):
        import io
        import urllib.error
        import unittest.mock

        http_error = urllib.error.HTTPError(
            "http://upstream/v1/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error":"bad key"}'),
        )
        with unittest.mock.patch("urllib.request.urlopen", side_effect=http_error):
            from router import _json_request
            with self.assertRaises(UpstreamError) as raised:
                _json_request(self.fast, {"model": "fast", "messages": []})
        self.assertEqual(raised.exception.status, 502)

    def test_upstream_responses_request_uses_responses_endpoint(self):
        import unittest.mock

        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = b'{"id":"resp_test"}'
        with unittest.mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            from router import _json_request
            result = _json_request(self.fast, {"model": "fast", "input": "hello"})

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://fast/v1/responses")
        self.assertEqual(result["id"], "resp_test")

    def test_config_rejects_invalid_numeric_limits(self):
        base = '[models.fast]\nbase_url = "https://example.test/v1"\nmodel = "fast"\n'
        invalid_sections = (
            "[server]\nport = 0\n",
            "[server]\nmax_request_bytes = 0\n",
            "[routing]\nescalation_threshold = -1\n",
            "[models.fast]\ntimeout = 0\n",
        )
        for section in invalid_sections:
            with tempfile.NamedTemporaryFile("w", suffix=".toml", encoding="utf-8", delete=False) as config_file:
                config_file.write(base + section)
                config_path = config_file.name
            try:
                with self.assertRaises(ValueError):
                    load_config(config_path)
            finally:
                os.unlink(config_path)

    def test_responses_non_fusion_escalates_complex_request_and_forwards_body(self):
        captured = []

        def responder(model, payload):
            captured.append((model.model, payload))
            return {"id": "response", "output": []}

        router = FusionRouter(replace(self.config, fusion_enabled=False), responder)
        body = {
            "model": "public-alias",
            "instructions": "Design a robust system",
            "input": "Build a secure distributed architecture",
            "tools": [{"type": "function", "name": "lookup"}],
            "stream": False,
        }
        result = router.complete(body)

        self.assertEqual(result["id"], "response")
        self.assertEqual(captured[0][0], "strong")
        self.assertEqual(captured[0][1], {**body, "model": "strong"})

    def test_responses_non_fusion_keeps_simple_request_on_fast_model(self):
        captured = []
        router = FusionRouter(
            replace(self.config, fusion_enabled=False),
            lambda model, payload: captured.append(model.model) or {"id": "response"},
        )
        router.complete({"model": "public-alias", "input": "Hello there", "stream": False})
        self.assertEqual(captured, ["fast"])

    def test_responses_stream_escalates_complex_request(self):
        from contextlib import contextmanager
        captured = []

        @contextmanager
        def stream_fn(model, payload):
            captured.append((model.model, payload["model"]))
            yield iter(())

        router = FusionRouter(replace(self.config, fusion_enabled=False), stream_fn=stream_fn)
        with router.stream({"model": "public-alias", "input": "Debug a race condition in distributed concurrency", "stream": True}) as events:
            self.assertEqual(list(events), [])
        self.assertEqual(captured, [("strong", "strong")])

    def test_legacy_fusion_produces_streamed_text_and_terminal_response(self):
        from contextlib import contextmanager

        @contextmanager
        def stream_fn(model, payload):
            yield iter([
                b'data: {"choices":[{"delta":{"content":"final answer"},"finish_reason":"stop"}]}\n',
                b"\n", b"data: [DONE]\n", b"\n",
            ])

        router = FusionRouter(self.config, request_fn=self.responder, stream_fn=stream_fn)
        with router.stream({"input": "Hello", "stream": True}) as events:
            received = list(events)
        self.assertIn("response.output_text.delta", [event for event, _ in received])
        self.assertEqual(received[-1][1]["response"]["output_text"], "final answer")

    def test_legacy_buffered_custom_tool_uses_input_events(self):
        from router import _response_events

        result = {"output": [{"id": "custom", "type": "custom_tool_call", "input": "tool text"}]}
        events = dict(_response_events(result))
        self.assertEqual(events["response.custom_tool_call_input.delta"]["delta"], "tool text")
        self.assertEqual(events["response.custom_tool_call_input.done"]["input"], "tool text")

    def test_responses_custom_tool_call_is_converted_from_function_arguments(self):
        from router import _response_object

        completion = {
            "choices": [{"message": {"tool_calls": [{
                "id": "call_custom", "function": {
                    "name": "apply_patch", "arguments": '{"input":"*** Begin Patch\\n*** End Patch"}',
                },
            }]}}],
        }
        response = _response_object(completion, {}, {"apply_patch"})

        self.assertEqual(response["output"][0]["type"], "custom_tool_call")
        self.assertEqual(response["output"][0]["name"], "apply_patch")
        self.assertEqual(response["output"][0]["input"], "*** Begin Patch\n*** End Patch")
        self.assertNotIn("arguments", response["output"][0])

    def test_responses_invalid_custom_tool_arguments_return_bad_gateway(self):
        from router import _response_object

        for arguments in ("not-json", '{"other":"value"}', '{"input":42}'):
            completion = {
                "choices": [{"message": {"tool_calls": [{
                    "id": "call_custom", "function": {"name": "shell", "arguments": arguments},
                }]}}],
            }
            with self.subTest(arguments=arguments):
                with self.assertRaises(UpstreamError) as raised:
                    _response_object(completion, {}, {"shell"})
                self.assertEqual(raised.exception.status, 502)

    def test_responses_request_preserves_tools_multimodal_input_and_unknown_fields(self):
        body = {
            "model": "public-alias",
            "instructions": "Follow the system prompt",
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "Describe this"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                ]},
                {"type": "function_call_output", "call_id": "call_1", "output": "done"},
            ],
            "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
            "reasoning": {"effort": "high"},
            "text": {"verbosity": "low"},
            "store": False,
            "stream": False,
        }
        captured = []

        def responder(model, payload):
            captured.append((model, payload))
            return {"id": "resp-upstream", "object": "response", "output": []}

        router = FusionRouter(replace(self.config, fusion_enabled=False), responder)
        result = router.complete(body)

        self.assertEqual(result["id"], "resp-upstream")
        self.assertEqual(captured[0][1], {**body, "model": self.fast.model})
        self.assertEqual(captured[0][0].responses_url(), "http://fast/v1/responses")

    def test_sse_parser_handles_crlf_multiline_and_eof_without_blank_line(self):
        from router import _iter_sse_events

        class Response:
            def __iter__(self):
                return iter([
                    b"event: response.output_text.delta\r\n",
                    b"data: {\"type\":\"response.output_text.delta\",\r\n",
                    b"data: \"delta\":\"hello\"}\r\n",
                    b"\r\n",
                    b"event: response.completed\n",
                    b"data: {\"type\":\"response.completed\"}",
                ])

        events = list(_iter_sse_events(Response()))
        self.assertEqual(events, [
            ("response.output_text.delta", "{\"type\":\"response.output_text.delta\",\n\"delta\":\"hello\"}"),
            ("response.completed", "{\"type\":\"response.completed\"}"),
        ])

    def test_sse_error_is_forwarded_and_stops_before_completion(self):
        from contextlib import contextmanager

        class Response:
            closed = False

            def __iter__(self):
                return iter([
                    b"event: response.failed\n",
                    b'data: {"type":"response.failed"}\n',
                    b"\n",
                    b"event: response.completed\n",
                    b'data: {"type":"response.completed"}\n',
                    b"\n",
                ])

            def close(self):
                self.closed = True

        response = Response()

        @contextmanager
        def stream_fn(model, payload):
            try:
                yield response
            finally:
                response.close()

        router = FusionRouter(replace(self.config, fusion_enabled=False), stream_fn=stream_fn)
        with router.stream({"model": "alias", "input": "hello", "stream": True}) as events:
            events = list(events)
        self.assertEqual([event for event, _ in events], ["response.failed"])
        self.assertTrue(response.closed)

    def test_upstream_connection_failure_precedes_stream_headers(self):
        from contextlib import contextmanager
        import urllib.error

        @contextmanager
        def failed_stream(model, payload):
            raise urllib.error.URLError("connection refused")
            yield

        router = FusionRouter(replace(self.config, fusion_enabled=False), stream_fn=failed_stream)
        with self.assertRaises(urllib.error.URLError):
            with router.stream({"model": "alias", "input": "hello", "stream": True}):
                self.fail("A failed upstream connection must not create a response stream")

    def test_downstream_stream_iteration_closes_upstream_on_disconnect(self):
        from contextlib import contextmanager
        from router import UpstreamStreamError

        class Response:
            closed = False

            def __iter__(self):
                yield b"event: response.output_text.delta\n"
                yield b'data: {"type":"response.output_text.delta"}\n'
                yield b"\n"
                raise ConnectionResetError("client disconnected")

            def close(self):
                self.closed = True

        response = Response()

        @contextmanager
        def stream_fn(model, payload):
            try:
                yield response
            finally:
                response.close()

        router = FusionRouter(replace(self.config, fusion_enabled=False), stream_fn=stream_fn)
        with router.stream({"model": "alias", "input": "hello", "stream": True}) as events:
            iterator = iter(events)
            next(iterator)
            with self.assertRaises(ConnectionResetError):
                next(iterator)
        self.assertTrue(response.closed)
