"""Bounded local aggregate outcome telemetry with no request content."""

import json
from pathlib import Path
import tempfile
from contextlib import suppress


MAX_BYTES = 128_000
MAX_KEYS = 256
_FIELDS = ("completed", "incomplete", "failed", "retries", "input_tokens", "output_tokens",
           "cached_tokens", "latency_ms", "estimated_cost")


def _path(root):
    directory = root / ".fusion"
    path = directory / "routing-outcomes.json"
    if directory.resolve() != directory or path.is_symlink():
        raise ValueError("Routing outcome statistics must remain in the project")
    return path


def load_outcomes(root):
    try:
        data = json.loads(_path(root).read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("metrics"), dict):
            return {}
        return {
            key: {field: value for field, value in row.items() if field in _FIELDS
                  and type(value) in (int, float) and 0 <= value < 1e15}
            for key, row in list(data["metrics"].items())[:MAX_KEYS]
            if isinstance(key, str) and isinstance(row, dict)
        }
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def save_outcomes(root, metrics):
    temporary = None
    try:
        path = _path(root)
        path.parent.mkdir(exist_ok=True)
        rows = {key: {field: row.get(field, 0) for field in _FIELDS}
                for key, row in list(metrics.items())[-MAX_KEYS:]}
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump({"version": 1, "metrics": rows}, file, separators=(",", ":"))
        if temporary.stat().st_size <= MAX_BYTES:
            temporary.replace(path)
    except (OSError, ValueError):
        pass
    finally:
        if temporary:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def add_outcome(metrics, key, *, status, retries, input_tokens, output_tokens,
                cached_tokens, latency_ms, estimated_cost):
    if key not in metrics and len(metrics) >= MAX_KEYS:
        metrics.pop(next(iter(metrics)))
    row = metrics.setdefault(key, dict.fromkeys(_FIELDS, 0))
    if status in {"completed", "incomplete", "failed"}:
        row[status] += 1
    row["retries"] += max(0, retries)
    row["input_tokens"] += input_tokens or 0
    row["output_tokens"] += output_tokens or 0
    row["cached_tokens"] += cached_tokens or 0
    row["latency_ms"] += max(0, latency_ms or 0)
    row["estimated_cost"] += max(0.0, estimated_cost or 0.0)
