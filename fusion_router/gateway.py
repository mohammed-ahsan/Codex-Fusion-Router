"""HTTP Responses gateway for the Codex client."""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter, OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from threading import Lock

from .protocol import DEEP_REASONING_EFFORTS, UpstreamError, _iter_sse_events
from .routing_policy import plan as make_routing_plan
from .signed_in import SignedInRouter
from .turn_analysis import has_image_input, inspect_turn
from .outcomes import add_outcome, load_outcomes, save_outcomes
from .usage import load_usage, save_usage, token_count


_EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_STRONG_EFFORTS = (*DEEP_REASONING_EFFORTS, "medium", "low", "minimal", "none")
_FAST_EFFORTS = ("low", "minimal", "none", "medium", "high", "xhigh", "max")
_TERMINAL_EVENTS = {"response.completed", "response.failed", "response.incomplete",
                    "response.cancelled", "error"}


def response_events(response):
    """Read Responses events until a terminal frame or an upstream failure."""
    try:
        for event, data in _iter_sse_events(response):
            if data == "[DONE]":
                return
            item = json.loads(data)
            if not isinstance(item, dict):
                return
            event = item.get("type", event)
            if not isinstance(event, str) or not event or "\r" in event or "\n" in event:
                return
            if event in {"response.completed", "response.incomplete"} and not isinstance(item.get("response"), dict):
                return
            yield event, item
            if event in _TERMINAL_EVENTS:
                return
    except (HTTPException, OSError, ValueError):
        return


def retry_delay(value):
    value = value.strip()
    if value.isascii() and value.isdigit():
        digits = value.lstrip("0")
        return 3600 if len(digits) > 4 else min(int(digits or "0"), 3600)
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return min(3600, max(0, math.ceil(retry_at.timestamp() - time.time())))
    except (ValueError, OverflowError, OSError):
        return None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        return None


class CodexGateway(SignedInRouter):
    endpoint = "https://chatgpt.com/backend-api/codex/"
    forwarded_headers = ("session_id", "conversation_id", "x-codex-turn-state",
                         "x-codex-turn-metadata", "x-client-request-id", "user-agent")

    def __init__(self, config_path):
        super().__init__(config_path)
        self.affinity = OrderedDict()
        self.task_context = OrderedDict()
        self.plans = OrderedDict()
        self.routing_decisions = OrderedDict()
        self.request_metadata = OrderedDict()
        self.pending_plans = {}
        self.classifier_cooldowns = OrderedDict()
        self.active_requests = Counter()
        self.usage = OrderedDict()
        self.outcomes = OrderedDict()
        self.usage_file_lock = Lock()
        self.outcome_file_lock = Lock()
        if self.routing.get("persist_usage_stats", False):
            self.usage.update(load_usage(self.root))
        if self.routing.get("persist_outcomes", False):
            self.outcomes.update(load_outcomes(self.root))
        self.opener = urllib.request.build_opener(NoRedirect())

    def task_for(self, headers):
        task = headers.get("X-Fusion-Task", "")
        if task and task not in self.tasks:
            raise ValueError("Unknown configured X-Fusion-Task")
        return task, self.tasks.get(task, {})

    def context_for(self, session, task, settings, turn=None):
        key = (session, task, turn)
        with self.lock:
            if session and key in self.task_context:
                self.task_context.move_to_end(key)
                return self.task_context[key]
        limit = 4000
        chunks = []
        for filename in settings.get("docs", []):
            path = (self.root / filename).resolve()
            if (not path.is_relative_to(self.root) or path.suffix.lower() not in {".md", ".txt"}
                    or path.name.lower() == "keys.txt"
                    or any(part.startswith(".") for part in path.relative_to(self.root).parts)):
                raise ValueError("Task context requires visible project documentation")
            try:
                with path.open(encoding="utf-8-sig") as source:
                    label = f"[{filename}]\n"
                    chunk = label + source.read(max(0, limit - len(label) - 2))
            except FileNotFoundError:
                continue
            chunks.append(chunk[:limit])
            limit -= len(chunks[-1]) + 2
            if limit <= 0:
                break
        result = "\n\n".join(chunks)
        with self.lock:
            if session:
                self.remember(self.task_context, key, result)
        return result

    @staticmethod
    def remember(cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > 256:
            cache.popitem(last=False)

    def select(self, body, session, strong, turn, needs_image):
        with self.lock:
            pinned = self.affinity.get(session)
            cached = self.cache.get(pinned[0]) if pinned else None
        items = body["input"] if isinstance(body.get("input"), list) else ()
        opaque = any(
            isinstance(item, dict) and (
                item.get("encrypted_content") or item.get("type") in ("compaction", "compaction_trigger")
            )
            for item in items
        )
        warm = pinned is not None and (opaque or pinned[2] == turn)
        route = pinned[:2] if pinned else None
        if warm:
            snapshot = cached[1:] if cached and cached[0] > time.monotonic() else self.snapshot(pinned[0])
            yield from self.rank(body, strong, route, opaque, warm, needs_image, [(pinned[0], snapshot)])
        yield from self.rank(body, strong, route, opaque, warm, needs_image, self.snapshots())

    def rank(self, body, strong, pinned, opaque, warm, needs_image, snapshots):
        requested = body.get("model")
        pin_model = not self.routing.get("gateway_auto_models", True)
        include = body.get("include")
        encrypted_reasoning = isinstance(include, list) and "reasoning.encrypted_content" in include
        keep_headroom = self.routing.get("gateway_auto_effort", True) and (opaque or encrypted_reasoning)
        role = "strong" if strong else "fast"
        preferences = self.routing.get(role, [])
        defaults = {model for _, (catalog, available, _) in snapshots if available
                    for model, info in catalog.items() if info.get("isDefault", False)}
        current = time.monotonic()
        candidates = []
        for name, (catalog, available, quota) in snapshots:
            if not isinstance(name, tuple) or not available:
                continue
            if opaque and pinned and name != pinned[0]:
                continue
            with self.lock:
                if self.unavailable_until.get(name, 0) > current:
                    continue
                used = self.last_used.get(name, 0)
                active = self.active_requests[name]
            for model, info in catalog.items():
                if pin_model and requested not in (None, model, "auto"):
                    continue
                if opaque and pinned and model != pinned[1]:
                    continue
                if needs_image and "image" not in info.get("inputModalities", ("text", "image")):
                    continue
                preferred = preferences.index(model) if model in preferences else len(preferences)
                effort_set = {item["reasoningEffort"] for item in info.get("supportedReasoningEfforts", [])}
                has_deep_effort = not effort_set.isdisjoint(DEEP_REASONING_EFFORTS)
                has_fast_effort = not effort_set.isdisjoint(("none", "minimal", "low"))
                effort_mismatch = ((strong and not has_deep_effort)
                                   or (not strong and keep_headroom and not (has_deep_effort and has_fast_effort)))
                candidates.append((
                    warm and (name, model) != pinned, effort_mismatch, preferred,
                    model != requested, model not in defaults,
                    bool(pinned and name != pinned[0]), active, used, quota,
                    name, model, info,
                ))
        return [(name, model, info) for *_, name, model, info
                in sorted(candidates, key=lambda candidate: candidate[:-3])]

    def fusion_effort(self, name, model, prompt, session, headers):
        """Use a small independent classifier only on complex, configured routes."""
        if not self.routing.get("gateway_fusion_enabled", True):
            return "high", False
        key = (session, name, model, hashlib.sha256(prompt.encode()).digest())
        with self.lock:
            if key in self.plans:
                self.plans.move_to_end(key)
                return self.plans[key]
            if self.classifier_cooldowns.get(name, 0) > time.monotonic():
                return "high", False
            pending = self.pending_plans.get(key)
            if pending is None:
                owner = Future()
                self.pending_plans[key] = owner
        if pending is not None:
            try:
                return pending.result(timeout=min(self.timeout, 12))
            except TimeoutError:
                return "high", False

        assessment = "high", False
        try:
            assessment = self.classify_effort(name, model, prompt, headers)
            return assessment
        finally:
            with self.lock:
                if assessment[1]:
                    self.remember(self.plans, key, assessment)
                owner.set_result(assessment)
                del self.pending_plans[key]

    def classify_effort(self, name, model, prompt, headers):
        with self.lock:
            cached = self.cache.get(name)
        catalog = cached[1] if cached else self.snapshot(name)[0]
        planner = next((candidate for candidate in self.routing.get("fast", [])
                        if candidate != model and candidate in catalog), None)
        if not planner:
            return "high", False
        excerpt = prompt if len(prompt) <= 1600 else prompt[:790] + "\n[...omitted...]\n" + prompt[-790:]
        payload = {
            "model": planner, "stream": True, "store": False,
            "instructions": ("Classify whether the supplied task needs deep reasoning due to ambiguity, "
                             "risk, migrations, or cross-component dependencies. Output HIGH or MEDIUM only."),
            "input": [{"role": "user", "content": excerpt}],
        }
        planner_efforts = {item["reasoningEffort"]
                           for item in catalog[planner].get("supportedReasoningEfforts", [])}
        effort = next((level for level in _EFFORT_LEVELS if level in planner_efforts), None)
        if effort:
            payload["reasoning"] = {"effort": effort}
        answers = set()
        try:
            with self.request("responses", payload, {"User-Agent": headers.get("User-Agent", "FusionRouter")},
                              name, timeout=min(self.timeout, 12)) as response:
                for event, item in response_events(response):
                    if event == "response.output_text.done":
                        answer = item.get("text")
                        answers.add(answer.strip().lower() if isinstance(answer, str) else "")
                    if event == "response.completed":
                        self.observe_usage(planner, False, item["response"].get("usage"), classifier=True)
                        if answers in ({"medium"}, {"high"}):
                            return next(iter(answers)), True
        except UpstreamError as error:
            if error.status in {429, 503}:
                retry_at = time.monotonic() + max(15, error.retry_after or 0)
                with self.lock:
                    self.remember(self.classifier_cooldowns, name,
                                  max(retry_at, self.classifier_cooldowns.get(name, 0)))
        except (OSError, ValueError):
            pass
        return "high", False

    def request(self, route, body, headers, name, timeout=None):
        auth = self.cc_switch.credentials(name[1])
        outgoing = {key: headers[key] for key in self.forwarded_headers if key in headers}
        outgoing.update({
            "Authorization": "Bearer " + auth["accessToken"],
            "ChatGPT-Account-Id": auth["chatgptAccountId"],
            "Accept": "text/event-stream" if route == "responses" else "application/json",
            "Content-Type": "application/json",
        })
        request = urllib.request.Request(self.endpoint + route,
                                         data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers=outgoing)
        try:
            return self.opener.open(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as error:
            status = error.code
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            retry_directive = error.headers.get("x-should-retry", "") if error.headers else ""
            error.close()
            if route == "responses/compact" and status == 404:
                raise UpstreamError(501, "This upstream does not expose the legacy compaction endpoint",
                                    retryable=False) from None
            retry = status in {401, 403, 429, 500, 502, 503, 504} and retry_directive.strip().casefold() != "false"
            delay = retry_delay(retry_after) if status in {429, 503} and retry_after else None
            raise UpstreamError(status, f"ChatGPT Codex rejected the request (HTTP {status})",
                                retryable=retry, retry_after=delay) from None
        except (HTTPException, OSError, ValueError):
            raise UpstreamError(502, "ChatGPT Codex connection failed", retryable=True) from None

    def route_reasoning(self, body, info, signals, strong, compacting, name, model, session, headers):
        reasoning = dict(body.get("reasoning") or {})
        experimental = reasoning.get("experimental")
        persistent = experimental.get("persistent") if isinstance(experimental, dict) else None
        if isinstance(persistent, dict) and persistent.get("deadline") is not None:
            return reasoning, False

        efforts = {item["reasoningEffort"] for item in info.get("supportedReasoningEfforts", [])}
        default = info.get("defaultReasoningEffort")
        if efforts and default not in efforts:
            default = None
        desired = reasoning.get("effort")
        fused = False
        if not compacting and self.routing.get("gateway_auto_effort", True):
            if signals.recovering:
                order = reversed(_EFFORT_LEVELS)
            elif strong:
                order = _STRONG_EFFORTS
            else:
                order = _FAST_EFFORTS
            desired = next((level for level in order if level in efforts), default or desired)
            if strong and not (signals.recovering or signals.high_risk) and {"medium", "high"} <= efforts:
                desired, fused = self.fusion_effort(name, model, signals.prompt, session, headers)
        if desired is not None and efforts and desired not in efforts:
            desired = default
        if desired is None:
            reasoning.pop("effort", None)
        else:
            reasoning["effort"] = desired
        return reasoning, fused

    @contextmanager
    def track_request(self, name):
        with self.lock:
            self.active_requests[name] += 1
        try:
            yield
        finally:
            with self.lock:
                self.active_requests[name] -= 1
                if not self.active_requests[name]:
                    del self.active_requests[name]

    def cool_down(self, name, delay):
        with self.lock:
            self.cache.pop(name, None)
            retry_at = time.monotonic() + max(15, delay or 0)
            self.unavailable_until[name] = max(retry_at, self.unavailable_until.get(name, 0))

    @contextmanager
    def inference(self, route, body, headers):
        if not self.cc_switch:
            raise UpstreamError(503, "Configure CC Switch accounts for Codex gateway routing")
        if body.get("previous_response_id"):
            raise ValueError("Use Codex HTTP transport with replayed input")
        if not isinstance(body.get("input"), (str, list)):
            raise ValueError("Responses input must be a string or an array")
        raw_session = headers.get("session_id") or headers.get("conversation_id") or body.get("prompt_cache_key")
        session = raw_session if isinstance(raw_session, str) and len(raw_session) <= 256 else None
        items = body["input"] if isinstance(body["input"], list) else []
        if any(isinstance(item, dict) and "type" in item and not isinstance(item["type"], str)
               for item in items):
            raise ValueError("Responses input item types must be text")
        signals = inspect_turn(body["input"])
        needs_image = has_image_input(items)
        task, settings = self.task_for(headers)
        decision = make_routing_plan(
            signals,
            threshold=self.routing.get("escalation_threshold", 1800),
            workflow=self.routing.get("workflow", "auto"),
            fusion_enabled=self.routing.get("gateway_fusion_enabled", True),
            supports_critique=False,
            adapter="gateway",
        )
        strong = signals.recovering or signals.score >= self.routing.get("escalation_threshold", 1800)
        decision_record = decision.as_record()
        decision_record["selected_model"] = None
        decision_record["selected_account"] = None
        decision_record["reasoning_effort"] = None
        decision_record["fallback_reasons"] = list(decision.fallback_reasons)
        with self.lock:
            self.remember(self.routing_decisions, decision.decision_id, decision_record)
        compacting = route.endswith("/compact") or any(
            isinstance(item, dict) and item.get("type") == "compaction_trigger" for item in items
        )
        strong = signals.recovering or signals.score >= self.routing.get("escalation_threshold", 1800)
        payload = dict(body)
        if isinstance(payload["input"], str):
            payload["input"] = [{"role": "user", "content": payload["input"]}]
        if route == "responses":
            payload.update(stream=True, store=False)
            instructions = payload.get("instructions")
            if instructions is not None and not isinstance(instructions, str):
                raise ValueError("Responses instructions must be text")
            if payload.get("reasoning") is not None and not isinstance(payload["reasoning"], dict):
                raise ValueError("Responses reasoning must be an object")
            effort = (payload.get("reasoning") or {}).get("effort")
            if effort is not None and not isinstance(effort, str):
                raise ValueError("Responses reasoning effort must be text or null")
            context = self.context_for(session, task, settings, signals.key) if task else ""
            payload["instructions"] = (instructions or "") + ("\n\nTask reference:\n" + context if context else "")
        if session and route == "responses":
            payload.setdefault("prompt_cache_key", session)
        attempted = set()
        last_error = None
        record = None
        for name, model, info in self.select(body, session, strong, signals.key, needs_image):
            if name in attempted:
                continue
            with self.lock:
                if self.unavailable_until.get(name, 0) > time.monotonic():
                    continue
            attempted.add(name)
            payload["model"] = model
            record = {
                "decision_id": decision.decision_id,
                "model": model,
                "account": name,
                "workflow": decision.workflow,
                "started": time.monotonic(),
                "retries": max(0, len(attempted) - 1),
                "input_tokens": None,
                "output_tokens": None,
                "cached_tokens": None,
                "reasoning_effort": None,
                "status": "incomplete",
                "recorded": False,
            }
            with self.lock:
                self.remember(self.request_metadata, (session, signals.key), record)
                decision_record.update(selected_model=model, selected_account=name)
            fused = False
            with self.track_request(name):
                try:
                    if route == "responses":
                        reasoning, fused = self.route_reasoning(body, info, signals, strong, compacting,
                                                                name, model, session, headers)
                        if reasoning:
                            payload["reasoning"] = reasoning
                        else:
                            payload.pop("reasoning", None)
                        record["reasoning_effort"] = reasoning.get("effort")
                        with self.lock:
                            if self.unavailable_until.get(name, 0) > time.monotonic():
                                continue
                    try:
                        response = self.request(route, payload, headers, name)
                    except UpstreamError as error:
                        if error.retryable or error.retry_after is not None:
                            self.cool_down(name, error.retry_after)
                        raise
                except UpstreamError as error:
                    if not error.retryable:
                        self.record_outcome(record, "failed")
                        raise
                    last_error = error
                    continue
                with self.lock:
                    self.last_used[name] = time.monotonic()
                    if session:
                        self.remember(self.affinity, session, (name, model, signals.key))
                with response:
                    yield response, task, settings, model, strong, fused
                return
        if last_error:
            self.record_outcome(record, "failed")
            raise last_error
        self.record_outcome(record, "failed")
        if needs_image:
            raise UpstreamError(503, "No eligible CC Switch Codex account and model for image input")
        raise UpstreamError(503, "No eligible CC Switch Codex account and model")

    def request_metadata_for(self, body, headers):
        raw_session = headers.get("session_id") or headers.get("conversation_id") or body.get("prompt_cache_key")
        session = raw_session if isinstance(raw_session, str) and len(raw_session) <= 256 else None
        signals = inspect_turn(body.get("input", ""))
        with self.lock:
            return self.request_metadata.get((session, signals.key))

    def record_outcome(self, metadata, status, usage=None):
        if not metadata or metadata.get("recorded"):
            return
        metadata["recorded"] = True
        usage = usage if isinstance(usage, dict) else {}
        input_details = usage.get("input_tokens_details")
        input_tokens = token_count(usage, "input_tokens")
        output_tokens = token_count(usage, "output_tokens")
        cached_tokens = token_count(input_details, "cached_tokens")
        metadata.update(
            status=status,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
        metrics_key = json.dumps(
            [metadata.get("workflow", "auto"), metadata.get("model", "unknown"), status],
            separators=(",", ":"),
        )
        with self.outcome_file_lock:
            with self.lock:
                add_outcome(
                    self.outcomes,
                    metrics_key,
                    status=status,
                    retries=metadata.get("retries", 0),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_tokens=cached_tokens,
                    latency_ms=(time.monotonic() - metadata.get("started", time.monotonic())) * 1000,
                    estimated_cost=None,
                )
                snapshot = OrderedDict((key, dict(row)) for key, row in self.outcomes.items())
            if self.routing.get("persist_outcomes", False):
                save_outcomes(self.root, snapshot)

    def gateway_events(self, response, task, settings, model, strong, fused, metadata=None):
        terminal = False
        for event, item in response_events(response):
            if event == "response.completed":
                usage = item["response"].get("usage")
                self.observe_usage(model, strong, usage)
                self.record_outcome(metadata, "completed", usage)
                if task and settings.get("checkpoint"):
                    self.record_checkpoint(task, model, "strong" if strong else "fast", fused)
            elif event in {"response.incomplete", "response.cancelled"}:
                usage = item.get("response", {}).get("usage")
                self.record_outcome(metadata, "incomplete", usage)
            elif event in {"response.failed", "error"}:
                self.record_outcome(metadata, "failed")
            if event in _TERMINAL_EVENTS:
                terminal = True
            yield event, item
            if terminal:
                return
        self.record_outcome(metadata, "incomplete")
        yield "error", {"type": "error", "code": "upstream_stream_incomplete",
                         "message": "The upstream Responses stream ended before a terminal event"}

    def observe_usage(self, model, strong, usage, *, classifier=False):
        output = token_count(usage, "output_tokens")
        if output is None or output >= 1_000_000:
            return
        key = (model, strong)
        if not classifier:
            with self.lock:
                count, average = self.usage.get(key, (0, output))
                self.remember(self.usage, key, (count + 1, average + (output - average) * 0.2))
            if self.routing.get("persist_usage_stats", False):
                with self.usage_file_lock:
                    with self.lock:
                        measurements = self.usage.copy()
                    save_usage(self.root, measurements)
        if self.routing.get("log_token_usage", False):
            input_details = usage.get("input_tokens_details")
            output_details = usage.get("output_tokens_details")
            with suppress(OSError):
                print(json.dumps({
                    "model": model,
                    "stage": "classifier" if classifier else "inference",
                    "input_tokens": token_count(usage, "input_tokens"),
                    "cached_tokens": token_count(input_details, "cached_tokens"),
                    "cache_write_tokens": token_count(input_details, "cache_write_tokens"),
                    "reasoning_tokens": token_count(output_details, "reasoning_tokens"),
                    "output_tokens": output,
                }), flush=True)
