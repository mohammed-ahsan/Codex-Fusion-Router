"""Local routing signals for the active user turn and its tool results."""

import hashlib
import json
import re
from dataclasses import dataclass

from .protocol import estimate_complexity


_EXIT_STATUS = re.compile(r"^(?:exit code:|process exited with code)[ \t]+(-?\d+)[ \t\r]*$",
                          re.IGNORECASE | re.MULTILINE)
_TOOL_OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output", "local_shell_call_output")
_CONTINUATION = re.compile(
    r"(?:please\s+)?(?:continue|go ahead|do it|proceed|apply (?:it|the (?:fix|changes|patch)))"
    r"(?:\s+please)?[.!?]*", re.IGNORECASE,
)
_TEXT_OPERATION = re.compile(
    r"(?:please\s+)?(?:alphabeti[sz]e (?:these|the following) (?:labels|words|items|names)"
    r"|count (?:the )?(?:words|characters|lines)"
    r"|summari[sz]e (?:this|the following) (?:log|text|transcript|release notes?)"
    r"|(?:format|translate) (?:this|the following) [^\n:]{1,80}"
    r"|review the wording of (?:this|the following) [^\n:]{1,80})[ \t]*:",
    re.IGNORECASE,
)
_ADDITIONAL_TASK = re.compile(r"\n[ \t]*\n[ \t]*(?:and[ \t]+)?also[ \t]+", re.IGNORECASE)
_CHANGE_REQUEST = re.compile(
    r"^[ \t]*(?:(?:please|also|can you|could you|we need to)[ \t]+)*"
    r"(?:analy[sz]e|audit|debug|design|diagnose|find(?![ \t]+the definition\b)|fix|implement|"
    r"investigate|migrate|plan|prevent|reconcile|resolve|restore|review|work out)\b",
    re.IGNORECASE | re.MULTILINE,
)
_HIGH_RISK_TASK = re.compile(
    r"\b(?:atomicity|deadlocks?|data loss|race conditions?|double[- ](?:booking|spend|charge)"
    r"|(?:simultaneous|concurrent) (?:writers|writes|updates|requests|transactions|checkouts|purchases)"
    r"|(?:schema|data|database|zero[- ]downtime) migration|migrate (?:\w+[ \t]+){0,4}(?:database|schema)"
    r"|schema (?:\w+[ \t]+){0,4}roll(?:s)?[ -]back|payment (?:\w+[ \t]+){0,6}twice"
    r"|crash (?:between|during|after|before))\b", re.IGNORECASE,
)


@dataclass(frozen=True)
class TurnSignals:
    prompt: str
    key: bytes
    score: int
    recovering: bool
    high_risk: bool
    task_index: int | None
    intent: str
    scope: str
    reversibility: str
    verifiability: str
    confidence: float


def _classify_task(prompt, score, recovering, high_risk):
    lowered = prompt.casefold()
    if recovering:
        intent = "recovery"
    elif re.search(r"\b(?:debug|diagnos|investigat|find why|why does|why is)\w*\b", lowered):
        intent = "debug"
    elif re.search(r"\b(?:review|audit|critique|assess)\b", lowered):
        intent = "review"
    elif re.search(r"\b(?:design|architect|plan)\b", lowered):
        intent = "design"
    elif re.search(r"\b(?:implement|refactor|migrat|build|create|add|fix|change)\w*\b", lowered):
        intent = "change"
    elif re.search(r"\b(?:explain|describe|compare|summari[sz]e|what|how|when|where|who)\b", lowered):
        intent = "explanation"
    else:
        intent = "general"

    action_requested = bool(_CHANGE_REQUEST.search(prompt))
    scope = "cross_component" if score >= 2400 else "multi_step" if score >= 1000 else "local"
    reversibility = "caution" if high_risk else "reversible" if action_requested else "read_only"
    verifiability = "automated" if re.search(r"\b(?:test|tests|build|lint|typecheck|verify|validate)\b", lowered) else "reviewable"
    confidence = 0.9 if high_risk or recovering else 0.75 if action_requested or score >= 1000 else 0.6
    return intent, scope, reversibility, verifiability, confidence


def has_image_input(items):
    return isinstance(items, list) and any(
        isinstance(part, dict) and part.get("type") == "input_image"
        for item in items if isinstance(item, dict)
        for field in ("content", "output")
        if isinstance(parts := item.get(field), list)
        for part in parts
    )


def tool_failed(item):
    if item.get("is_error") is True or item.get("status") in ("failed", "error"):
        return True
    output = item.get("output")
    if isinstance(output, dict):
        return type(output.get("exit_code")) is int and output["exit_code"] != 0
    if isinstance(output, list):
        output = next((part["text"] for part in output if isinstance(part, dict)
                       and part.get("type") == "input_text" and isinstance(part.get("text"), str)), None)
    if not isinstance(output, str):
        return False
    # The native tool adapter places the exit status above the output body.
    header = re.split(r"(?im)^(?:final )?output:\s*$", output[:1024], maxsplit=1)[0]
    status = _EXIT_STATUS.search(header)
    return bool(status and status[1].lstrip("-").strip("0"))


def _user_text(item):
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content if isinstance(part, dict)
                         and isinstance(part.get("text"), str))
    return ""


def _score_task(prompt):
    prompt = prompt.lstrip()
    operation = _TEXT_OPERATION.match(prompt)
    if operation:
        additional = _ADDITIONAL_TASK.search(prompt, operation.end())
        prompt = operation[0] + ("\n" + prompt[additional.end():] if additional else "")
    score = estimate_complexity([{"content": prompt}], distinct_markers=True)
    high_risk = bool(_CHANGE_REQUEST.search(prompt) and _HIGH_RISK_TASK.search(prompt))
    return score + (1800 if high_risk else 0), high_risk


def inspect_turn(items):
    prompt = ""
    user = None
    task_index = None
    trailing_failures = 0
    seen_calls = set()
    if isinstance(items, str):
        user = (0, {"role": "user", "content": items})
        prompt = items
        task_index = 0
    else:
        checking_results = True
        for index in range(len(items) - 1, -1, -1):
            item = items[index]
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                if user is None:
                    user = (index, item)
                    checking_results = False
                text = _user_text(item)
                if task_index is None:
                    prompt = text
                    task_index = index
                if not _CONTINUATION.fullmatch(text.strip()):
                    prompt = text
                    task_index = index
                    break
            if checking_results and item.get("type") in _TOOL_OUTPUT_TYPES:
                if item.get("status") in ("in_progress", "queued"):
                    continue
                call_id = item.get("call_id")
                if isinstance(call_id, str):
                    if call_id in seen_calls:
                        continue
                    seen_calls.add(call_id)
                if tool_failed(item):
                    trailing_failures += 1
                else:
                    checking_results = False
                if trailing_failures == 2:
                    checking_results = False
    key = hashlib.sha256(json.dumps(user, sort_keys=True).encode()).digest()
    score, high_risk = _score_task(prompt)
    recovering = trailing_failures == 2
    intent, scope, reversibility, verifiability, confidence = _classify_task(
        prompt, score, recovering, high_risk,
    )
    return TurnSignals(prompt, key, score, recovering, high_risk, task_index,
                       intent, scope, reversibility, verifiability, confidence)
