"""Shared Responses stream parsing, prompt scoring, and upstream errors."""

import re
from typing import Any


DEEP_REASONING_EFFORTS = ("high", "xhigh", "max")


_COMPLEXITY_MARKERS = re.compile(
    r"\b(architecture|security|concurrency|distributed|migration|refactor|debug|"
    r"performance|race condition|multi[- ]step|complex)\b",
    re.IGNORECASE,
)


def estimate_complexity(messages: list[dict[str, Any]], *, distinct_markers: bool = False) -> int:
    """Return a rough complexity score using prompt size and task markers."""
    text = " ".join(str(message.get("content", "")) for message in messages)
    words = len(text.split())
    markers = _COMPLEXITY_MARKERS.findall(text)
    if distinct_markers:
        words = min(words, 400)
        marker_count = len({marker.casefold().replace("-", " ") for marker in markers})
    else:
        marker_count = len(markers)
    return words + marker_count * 250


def _iter_sse_events(response):
    """Yield parsed SSE events, including a final event without a blank line."""
    event_name = "message"
    data_lines: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        line = line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
            event_name, data_lines = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event_name = line[6:].lstrip()
        elif line.startswith("data:"):
            value = line[5:]
            data_lines.append(value[1:] if value.startswith(" ") else value)
    if data_lines:
        yield event_name, "\n".join(data_lines)


class UpstreamError(Exception):
    def __init__(self, status: int, detail: str, *, retryable: bool = True, retry_after: int | None = None):
        self.status = status
        self.detail = detail
        self.retryable = retryable
        self.retry_after = retry_after
        super().__init__(detail)


class UpstreamStreamError(UpstreamError):
    pass
