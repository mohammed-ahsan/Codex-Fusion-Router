"""Read-only CC Switch account metadata inventory."""

import json
import time
from pathlib import Path
from typing import Any


def cached_cc_switch_accounts(path: Path) -> list[dict[str, Any]]:
    """Return only account metadata from the CC Switch Codex OAuth cache."""
    try:
        cache = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError("Cannot read the CC Switch Codex account cache") from error
    if not isinstance(cache, dict) or not isinstance(cache.get("accounts"), dict):
        raise ValueError("Unsupported CC Switch Codex account cache format")
    now_ms = time.time() * 1000
    accounts = []
    for key, record in cache["accounts"].items():
        if not isinstance(record, dict):
            raise ValueError("Invalid CC Switch Codex account record")
        email = record.get("email")
        expires_ms = record.get("access_token_expires_at_ms")
        accounts.append({
            "email": email if isinstance(email, str) else None,
            "default": key == cache.get("default_account_id"),
            "cache_status": (
                ("unexpired" if expires_ms > now_ms else "expired")
                if type(expires_ms) is int else "unknown"
            ),
        })
    return accounts
