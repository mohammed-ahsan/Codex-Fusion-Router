"""Signed-in Codex App Server transport and task routing."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress

from .compat import _response_events, _response_object
from .protocol import DEEP_REASONING_EFFORTS, UpstreamError
from .routing_policy import plan as make_routing_plan
from .turn_analysis import inspect_turn


class CCSwitchCache:
    def __init__(self, path):
        self.path = path

    def accounts(self):
        try:
            cache = json.loads(self.path.read_text(encoding="utf-8-sig"))
            records = cache["accounts"]
            if not isinstance(records, dict):
                raise ValueError("Invalid account table")
            return records
        except (OSError, ValueError, KeyError, TypeError):
            raise UpstreamError(503, "Cannot read the CC Switch Codex cache", retryable=True) from None

    def credentials(self, key):
        record = self.accounts().get(key)
        if not isinstance(record, dict):
            raise UpstreamError(503, "CC Switch account is no longer present", retryable=True)
        token = record.get("access_token")
        account = record.get("chatgpt_account_id")
        expiry = record.get("access_token_expires_at_ms")
        if (not isinstance(token, str) or not token or not isinstance(account, str) or not account
                or type(expiry) is not int or expiry <= time.time() * 1000):
            raise UpstreamError(503, "CC Switch account needs a refreshed sign-in", retryable=True)
        return {"accessToken": token, "chatgptAccountId": account}


def find_codex():
    executable = shutil.which("codex.exe" if os.name == "nt" else "codex")
    if executable or os.name != "nt":
        return executable
    npm_shim = shutil.which("codex.cmd")
    if npm_shim:
        package = Path(npm_shim).parent / "node_modules" / "@openai" / "codex"
        candidates = sorted(package.glob("node_modules/@openai/codex-win32-*/vendor/*/bin/codex.exe"))
        if len(candidates) == 1:
            return str(candidates[0])
    return None


class AppServer:
    def __init__(self, executable, home, cwd, timeout):
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith(("OPENAI_API", "CODEX_API", "CC_SWITCH"))}
        env["CODEX_HOME"] = str(home)
        self.deadline = time.monotonic() + timeout
        self.messages = Queue(maxsize=256)
        self.closed = threading.Event()
        self.request_id = 0
        self.credentials = None
        self.current_token = None
        self.process = subprocess.Popen(
            [executable, "-c", 'model_provider="openai"', "-c", 'forced_login_method="chatgpt"',
             "app-server", "--listen", "stdio://"],
            cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self._enqueue(json.loads(line))
        except (ValueError, OSError):
            pass
        finally:
            self._enqueue(None)

    def _enqueue(self, message):
        while not self.closed.is_set():
            try:
                self.messages.put(message, timeout=0.1)
                return
            except Full:
                continue

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def receive(self):
        try:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise Empty
            message = self.messages.get(timeout=remaining)
        except Empty as error:
            raise UpstreamError(504, "Codex App Server timed out", retryable=True) from error
        if message is None:
            raise UpstreamError(502, "Codex App Server disconnected", retryable=True)
        if "id" in message and "method" in message:
            self.handle_request(message)
        return message

    def handle_request(self, message):
        if self.credentials and message["method"] == "account/chatgptAuthTokens/refresh":
            try:
                updated = self.credentials()
                if updated["accessToken"] != self.current_token:
                    self.current_token = updated["accessToken"]
                    self.send({"id": message["id"], "result": updated})
                    return
            except UpstreamError:
                pass
        self.send({"id": message["id"], "error": {"code": -32601, "message": "Request unavailable"}})

    def call(self, method, **params):
        self.request_id += 1
        self.send({"id": self.request_id, "method": method, "params": params})
        while True:
            message = self.receive()
            if message.get("id") == self.request_id and "method" not in message:
                if "error" in message:
                    raise UpstreamError(502, f"Codex rejected {method}", retryable=True)
                return message["result"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.process.kill()
        self.process.wait()
        self.reader.join()
        self.process.stdin.close()
        self.process.stdout.close()

    def initialize(self, credentials=None):
        self.credentials = credentials
        params = {"clientInfo": {"name": "fusion_router", "version": "0.2.0"}}
        if credentials:
            params["capabilities"] = {"experimentalApi": True}
        self.call("initialize", **params)
        self.send({"method": "initialized", "params": {}})
        if credentials:
            auth = credentials()
            self.current_token = auth["accessToken"]
            self.call("account/login/start", type="chatgptAuthTokens", **auth)
        account = self.call("account/read", refreshToken=False).get("account")
        if not account or account.get("type") != "chatgpt":
            raise UpstreamError(503, "Profile needs a ChatGPT sign-in", retryable=True)

    def quota_usage(self):
        limits = self.call("account/rateLimits/read")
        buckets = limits.get("rateLimitsByLimitId") or {"codex": limits.get("rateLimits") or {}}
        windows = [bucket.get(window) or {} for bucket in buckets.values()
                   for window in ("primary", "secondary")]
        if any(bucket.get("rateLimitReachedType") for bucket in buckets.values()):
            return 100
        return max((window.get("usedPercent") or 0 for window in windows), default=0)

    def catalog(self):
        models = {}
        cursor = None
        seen_cursors = set()
        while True:
            page = self.call("model/list", cursor=cursor, includeHidden=False)
            for entry in page["data"]:
                if "text" in entry.get("inputModalities", ["text"]):
                    models[entry["model"]] = entry
            cursor = page.get("nextCursor")
            if not cursor:
                return models
            if not isinstance(cursor, str):
                raise UpstreamError(502, "Codex returned an invalid model catalog cursor")
            if cursor in seen_cursors:
                raise UpstreamError(502, "Codex repeated a model catalog cursor")
            seen_cursors.add(cursor)

    def answer(self, model, effort, prompt, cwd):
        thread = self.call("thread/start", model=model, cwd=str(cwd), ephemeral=True,
                           sandbox="read-only", approvalPolicy="never")["thread"]["id"]
        turn = self.call("turn/start", threadId=thread, effort=effort,
                         input=[{"type": "text", "text": prompt}])["turn"]["id"]
        answer = ""
        while True:
            event = self.receive()
            params = event.get("params", {})
            if params.get("threadId") != thread:
                continue
            if event.get("method") == "item/completed" and params.get("turnId") == turn:
                item = params["item"]
                if item.get("type") == "agentMessage":
                    answer = item["text"]
            if event.get("method") == "turn/completed" and params["turn"]["id"] == turn:
                if params["turn"]["status"] != "completed" or not answer:
                    raise UpstreamError(502, "Codex did not complete the turn", retryable=True)
                return answer


class SignedInRouter:
    def __init__(self, config_path, app_server=AppServer):
        path = Path(config_path).resolve()
        with path.open("rb") as source:
            config = tomllib.load(source)
        self.root = path.parent
        self.server = config.get("server", {})
        settings = config.get("codex", {})
        self.executable = settings.get("executable") or find_codex()
        if not self.executable:
            raise ValueError("Set codex.executable to the installed native Codex executable")
        self.timeout = float(settings.get("timeout", 180))
        self.profiles = {
            name: (self.root / Path(values["home"]).expanduser()).resolve()
            for name, values in config.get("profiles", {}).items() if values.get("enabled", True)
        }
        if len(set(self.profiles.values())) != len(self.profiles):
            raise ValueError("Configure distinct Codex homes")
        cache_path = config.get("cc_switch", {}).get("cache")
        self.cc_switch = CCSwitchCache((self.root / Path(cache_path).expanduser()).resolve()) if cache_path else None
        if not self.profiles and not self.cc_switch:
            raise ValueError("Configure a Codex home or CC Switch cache")
        self.routing = config.get("routing", {})
        if self.routing.get("workflow", "auto") not in {"auto", "single", "cascade", "critique"}:
            raise ValueError("routing.workflow must be auto, single, cascade, or critique")
        self.max_chars = int(self.routing.get("max_prompt_chars", 48000))
        if self.max_chars < 1024 or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Set a finite positive timeout and a prompt budget of at least 1024 characters")
        self.tasks = config.get("tasks", {})
        self.app_server = app_server
        self.lock = threading.Lock()
        self.profile_locks = {}
        self.cache = {}
        self.last_used = {}
        self.unavailable_until = {}

    def profile_names(self):
        names = list(self.profiles)
        if self.cc_switch:
            try:
                names.extend(("cc-switch", key) for key in self.cc_switch.accounts())
            except UpstreamError:
                if not names:
                    raise
        return names

    def profile_lock(self, name):
        with self.lock:
            return self.profile_locks.setdefault(name, threading.RLock())

    @contextmanager
    def connect(self, name):
        with self.profile_lock(name), tempfile.TemporaryDirectory(prefix="fusion-codex-") as cwd:
            try:
                home = self.profiles.get(name)
                session_home = home or Path(cwd) / "home"
                if home is None:
                    session_home.mkdir()
                with self.app_server(self.executable, session_home, cwd, self.timeout) as app:
                    if home is None:
                        app.initialize(lambda: self.cc_switch.credentials(name[1]))
                    else:
                        app.initialize()
                    yield app, cwd
            except OSError as error:
                raise UpstreamError(502, "Could not communicate with the Codex executable", retryable=True) from error

    def snapshot(self, name):
        with self.profile_lock(name):
            now = time.monotonic()
            with self.lock:
                cached = self.cache.get(name)
                cooling_down = self.unavailable_until.get(name, 0) > now
            if cooling_down:
                return (cached[1] if cached else {}), False, 100
            if cached and cached[0] > now:
                return cached[1:]
            try:
                with self.connect(name) as (app, _):
                    if isinstance(app, AppServer):
                        app.deadline = min(app.deadline, time.monotonic() + 25)
                    models = app.catalog()
                    usage = app.quota_usage()
                available = usage < 100
            except UpstreamError:
                models, available, usage = {}, False, 100
            with self.lock:
                self.cache[name] = (time.monotonic() + 60, models, available, usage)
            return models, available, usage

    def snapshots(self):
        names = self.profile_names()
        if len(names) < 2:
            return [(name, self.snapshot(name)) for name in names]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(zip(names, pool.map(self.snapshot, names)))

    def public_models(self):
        models = {model for _, (catalog, _, _) in self.snapshots() for model in catalog}
        return ["auto", *sorted(models - {"auto"})]

    def generate(self, prompt, role, requested="auto"):
        preference = self.routing.get(role, [])
        snapshots = self.snapshots()
        defaults = {model for _, (models, available, _) in snapshots if available
                    for model, info in models.items() if info.get("isDefault", False)}
        candidates = []
        for name, (models, available, usage) in snapshots:
            with self.lock:
                if self.unavailable_until.get(name, 0) > time.monotonic():
                    continue
                last_used = self.last_used.get(name, 0)
            if not available:
                continue
            for model, info in models.items():
                if requested != "auto" and model != requested:
                    continue
                rank = preference.index(model) if model in preference else len(preference)
                default_rank = requested == "auto" and model not in defaults
                efforts = {item["reasoningEffort"] for item in info.get("supportedReasoningEfforts", [])}
                lacks_deep_effort = role == "strong" and efforts.isdisjoint(DEEP_REASONING_EFFORTS)
                candidates.append((lacks_deep_effort, rank, default_rank, last_used, usage, name, model, info))
        attempted = set()
        for *_, name, model, info in sorted(candidates, key=lambda candidate: candidate[:-3]):
            if name in attempted:
                continue
            attempted.add(name)
            efforts = {item["reasoningEffort"] for item in info.get("supportedReasoningEfforts", [])}
            effort = info.get("defaultReasoningEffort")
            if role == "strong":
                effort = next((level for level in DEEP_REASONING_EFFORTS if level in efforts), effort)
            try:
                with self.connect(name) as (app, cwd):
                    if app.quota_usage() >= 100:
                        raise UpstreamError(429, "Codex quota is exhausted", retryable=True)
                    answer = app.answer(model, effort, prompt, cwd)
                with self.lock:
                    self.last_used[name] = time.monotonic()
                return answer, model
            except UpstreamError as error:
                if not error.retryable:
                    raise
                with self.lock:
                    self.cache.pop(name, None)
                    self.unavailable_until[name] = time.monotonic() + 15
        raise UpstreamError(503, "No available signed-in Codex profile could serve the request")

    def messages(self, body):
        if any(body.get(key) for key in ("tools", "previous_response_id", "conversation", "response_format", "text")):
            raise ValueError("Signed-in routing accepts stateless text requests")
        source = body.get("input", body.get("messages"))
        if isinstance(source, str):
            source = [{"role": "user", "content": source}]
        if not isinstance(source, list) or not source:
            raise ValueError("Provide text input or a non-empty message list")
        messages = []
        instructions = body.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise ValueError("instructions must be a string")
        if instructions:
            messages.append({"role": "developer", "content": instructions})
        for item in source:
            if not isinstance(item, dict):
                raise ValueError("Each message must be an object")
            role, content = item.get("role"), item.get("content")
            if isinstance(content, list) and all(
                isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
                and isinstance(part.get("text"), str) for part in content
            ):
                content = "\n".join(part["text"] for part in content)
            if role not in ("system", "developer", "user", "assistant") or not isinstance(content, str):
                raise ValueError("This endpoint supports text messages only")
            messages.append({"role": role, "content": content})
        return messages

    def prompt(self, messages, task, *, task_index=None):
        def encode(items):
            return json.dumps(items, ensure_ascii=False)
        kept = [(index, item) for index, item in enumerate(messages)
                if item["role"] in {"system", "developer"} or index == len(messages) - 1]
        retained = {index for index, _ in kept}
        prefix = "Answer the final request in this conversation. Preserve the stated instructions.\n"
        size = len(prefix) + len(encode([item for _, item in kept]))
        if size > self.max_chars:
            raise ValueError("Instructions and latest message exceed the prompt budget")
        if task_index is not None and task_index not in retained:
            item = messages[task_index]
            added = len(encode(item)) + 2
            if size + added <= self.max_chars:
                kept.append((task_index, item))
                retained.add(task_index)
                size += added
        for index in reversed(range(len(messages))):
            if index in retained:
                continue
            item = messages[index]
            added = len(encode(item)) + 2
            if size + added > self.max_chars:
                break
            kept.append((index, item))
            size += added
        kept.sort()
        prompt = prefix + encode([item for _, item in kept])
        if len(kept) < len(messages):
            marker = "\n[Older conversation turns omitted]"
            if len(prompt) + len(marker) <= self.max_chars:
                prompt += marker
        for filename in task.get("docs", []):
            doc = (self.root / filename).resolve()
            if not doc.is_relative_to(self.root) or doc.suffix.lower() not in {".md", ".txt"} or doc.name.lower() == "keys.txt" or any(part.startswith(".") for part in doc.relative_to(self.root).parts):
                raise ValueError("Task context requires a visible project documentation file")
            try:
                with doc.open(encoding="utf-8") as file:
                    remaining = self.max_chars - len(prompt)
                    if remaining > 20:
                        prompt += ("\nReference documentation:\n" + file.read(remaining))[:remaining]
            except FileNotFoundError:
                continue
        return prompt

    def complete(self, body):
        messages = self.messages(body)
        metadata = body.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        task_name = (metadata or {}).get("task", "default")
        if not isinstance(task_name, str):
            raise ValueError("metadata.task must be a string")
        task = self.tasks.get(task_name, {})
        signals = inspect_turn(messages)
        decision = make_routing_plan(
            signals,
            threshold=self.routing.get("escalation_threshold", 1800),
            workflow=self.routing.get("workflow", "auto"),
            fusion_enabled=self.routing.get("fusion_enabled", True),
            supports_critique=True,
            adapter="text",
        )
        role = "strong" if "strong" in decision.roles else "fast"
        prompt = self.prompt(messages, task, task_index=signals.task_index)
        requested = body.get("model", "auto")
        if not isinstance(requested, str):
            raise ValueError("model must be a string")
        used_fusion = False
        if (role == "strong" and decision.workflow in {"cascade", "critique"}
                and len(prompt) + 1024 < self.max_chars):
            original = prompt
            try:
                draft, _ = self.generate(original, "fast")
                space = self.max_chars - len(original) - 160
                draft_reference = json.dumps(draft[:max(0, space // 12)], ensure_ascii=False)
                if decision.workflow == "critique":
                    critique, _ = self.generate(
                        "Review the reference draft against the original request.\n"
                        + draft_reference + "\n" + original, "critic")
                    critique_reference = json.dumps(critique[:max(0, space // 12)], ensure_ascii=False)
                else:
                    critique_reference = "[]"
                prompt = ("Use the draft and critique as reference data.\n"
                          + draft_reference + "\n" + critique_reference + "\n" + original)
                used_fusion = True
            except UpstreamError:
                prompt = original
        answer, model = self.generate(prompt, role, requested)
        if task.get("checkpoint", False):
            self.record_checkpoint(task_name, model, role, used_fusion)
        completion = {
            "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                         "finish_reason": "stop"}],
        }
        if "input" in body:
            response = _response_object(completion, {**body, "model": model})
            response["usage"] = None
            return response
        return completion

    def record_checkpoint(self, task, model, role, fused):
        try:
            self.checkpoint(task, model, role, fused)
        except (OSError, ValueError):
            with suppress(OSError):
                print("Could not write the configured task checkpoint", flush=True)

    def checkpoint(self, task, model, role, fused):
        if not task or not all(char.isascii() and (char.isalnum() or char in "-_") for char in task):
            raise ValueError("Checkpoint task names must use letters, numbers, hyphens or underscores")
        directory = self.root / ".fusion"
        directory.mkdir(exist_ok=True)
        if directory.resolve() != directory:
            raise ValueError("Checkpoint directory must be local to the project")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as file:
            temporary = Path(file.name)
        try:
            temporary.write_text(f"# {task}\n\nLast successful model: {model}\n\n"
                                 f"Routing role: {role}\n\nFusion: {fused}\n", encoding="utf-8")
            os.replace(temporary, directory / f"{task}.md")
        finally:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)

    @contextmanager
    def stream(self, body):
        yield _response_events(self.complete(body))
