"""Loopback HTTP and Responses SSE transport."""

import json
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from .protocol import UpstreamError


def make_handler(router, max_request_bytes: int):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any], *, retry_after: int | None = None) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/healthz", "/health"):
                self._send_json(200, {"status": "ok"})
            elif path == "/v1/models":
                try:
                    models = router.public_models()
                except UpstreamError as error:
                    self._send_json(error.status, {"error": {"message": error.detail, "type": "upstream_error"}})
                    return
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": name, "object": "model"} for name in models],
                })
            else:
                self._send_json(404, {"error": {"message": "Not found", "type": "not_found_error"}})

        def do_POST(self) -> None:
            if self.headers.get("Origin"):
                self._send_json(403, {"error": {"message": "Browser origins are not supported"}})
                return
            path = urlsplit(self.path).path
            response_api = path in ("/v1/responses", "/v1/responses/compact")
            if not response_api and path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found", "type": "not_found_error"}})
                return
            try:
                length_header = self.headers.get("Content-Length")
                if length_header is None:
                    self._send_json(400, {"error": {"message": "Missing Content-Length header", "type": "invalid_request_error"}})
                    return
                try:
                    length = int(length_header)
                except (TypeError, ValueError):
                    self._send_json(400, {"error": {"message": "Invalid Content-Length header", "type": "invalid_request_error"}})
                    return
                if length <= 0:
                    self._send_json(400, {"error": {"message": "Request body must not be empty", "type": "invalid_request_error"}})
                    return
                if length > max_request_bytes:
                    self._send_json(413, {"error": {"message": "Invalid or oversized request body", "type": "invalid_request_error"}})
                    return

                raw_body = self.rfile.read(length)
                if len(raw_body) != length:
                    self._send_json(400, {"error": {"message": "Incomplete request body", "type": "invalid_request_error"}})
                    return
                body = json.loads(raw_body)
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
                streaming = body.get("stream")
                if response_api and streaming is not None and not isinstance(streaming, bool):
                    raise ValueError("Responses stream must be a boolean")
                if response_api and getattr(router, "cc_switch", None):
                    route = "responses/compact" if path.endswith("/compact") else "responses"
                    with router.inference(route, body, self.headers) as result:
                        upstream, task, settings, model, strong, fused = result[:6]
                        metadata_for = getattr(router, "request_metadata_for", None)
                        metadata = metadata_for(body, self.headers) if metadata_for else None
                        if route.endswith("/compact"):
                            try:
                                compacted = json.load(upstream)
                            except (HTTPException, OSError, ValueError, RecursionError):
                                raise UpstreamError(502, "Upstream did not return valid compaction JSON") from None
                            if not isinstance(compacted, dict):
                                raise UpstreamError(502, "Upstream did not return a compaction object")
                            router.record_outcome(metadata, "completed")
                            self._send_json(200, compacted)
                            return
                        events = router.gateway_events(upstream, task, settings, model, strong, fused, metadata)
                        if streaming:
                            self._send_events(events, upstream.headers.get("x-codex-turn-state"))
                            return
                        for event, item in events:
                            if event in {"response.completed", "response.incomplete"}:
                                self._send_json(200, item["response"])
                                return
                            if event in {"error", "response.failed"}:
                                break
                        raise UpstreamError(502, "Upstream did not complete the response")
                if path.endswith("/compact"):
                    raise ValueError("Native compaction requires the CC Switch gateway")
                if response_api:
                    if "input" not in body:
                        raise ValueError("Responses requests require input")
                    if body.get("stream") is True:
                        try:
                            with router.stream(body) as events:
                                self._send_events(events)
                        except (ValueError, UpstreamError) as error:
                            status = error.status if isinstance(error, UpstreamError) else 400
                            self._send_json(status, {"error": {"message": getattr(error, "detail", str(error)), "type": "upstream_error" if isinstance(error, UpstreamError) else "invalid_request_error"}})
                    else:
                        self._send_json(200, router.complete(body))
                else:
                    self._send_json(200, router.complete(body))
            except json.JSONDecodeError:
                self._send_json(400, {"error": {"message": "Malformed JSON", "type": "invalid_request_error"}})
            except ValueError as error:
                self._send_json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
            except UpstreamError as error:
                self._send_json(error.status, {"error": {"message": error.detail, "type": "upstream_error"}},
                                retry_after=error.retry_after)

        def _send_events(self, events, turn_state=None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.close_connection = True
            if turn_state:
                self.send_header("x-codex-turn-state", turn_state)
            self.end_headers()
            try:
                for event, data in events:
                    encoded = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(encoded)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, ValueError, UpstreamError):
                # Once headers were sent, terminate this stream rather than write a second HTTP response.
                self.close_connection = True

        def log_message(self, format: str, *args: Any) -> None:
            print("%s - %s" % (self.address_string(), format % args))

    return Handler
