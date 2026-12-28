"""Optional local storage for bounded aggregate routing measurements."""

import json
from pathlib import Path
import tempfile
from contextlib import suppress


def token_count(usage, key):
    count = usage.get(key) if isinstance(usage, dict) else None
    return count if type(count) is int and count >= 0 else None


def usage_path(root):
    directory = root / ".fusion"
    path = directory / "model-usage.json"
    if directory.resolve() != directory or path.is_symlink():
        raise ValueError("Usage statistics must remain in the project")
    return path


def load_usage(root):
    measurements = {}
    try:
        with usage_path(root).open(encoding="utf-8") as source:
            rows = json.loads(source.read(64_000))
        if not isinstance(rows, list):
            return measurements
        for row in rows[:256]:
            if not isinstance(row, list) or len(row) != 4:
                continue
            model, strong, count, average = row
            if (isinstance(model, str) and type(strong) is bool and type(count) is int
                    and count >= 1 and type(average) in (int, float) and 0 <= average < 1_000_000):
                measurements[model, strong] = count, average
    except (OSError, ValueError):
        pass
    return measurements


def save_usage(root, measurements):
    temporary = None
    try:
        path = usage_path(root)
        path.parent.mkdir(exist_ok=True)
        rows = [[model, strong, count, average]
                for (model, strong), (count, average) in measurements.items()]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(rows, file)
        temporary.replace(path)
    except (OSError, ValueError):
        pass
    finally:
        if temporary:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
