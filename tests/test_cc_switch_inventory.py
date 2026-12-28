import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fusion_router.inventory import cached_cc_switch_accounts


class CCSwitchInventoryTests(unittest.TestCase):
    def test_inventory_contains_only_account_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "accounts.json"
            cache.write_text(json.dumps({
                "default_account_id": "one",
                "accounts": {
                    "one": {"email": "one@example.test", "access_token_expires_at_ms": 2000,
                            "access_token": "private", "refresh_token": "private"},
                    "two": {"email": "two@example.test", "access_token_expires_at_ms": 1000},
                    "three": {},
                },
            }), encoding="utf-8")
            with patch("fusion_router.inventory.time.time", return_value=1):
                self.assertEqual(cached_cc_switch_accounts(cache), [
                    {"email": "one@example.test", "default": True, "cache_status": "unexpired"},
                    {"email": "two@example.test", "default": False, "cache_status": "expired"},
                    {"email": None, "default": False, "cache_status": "unknown"},
                ])

    def test_malformed_cache_error_does_not_echo_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "accounts.json"
            cache.write_text("invalid private data", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "^Cannot read the CC Switch Codex account cache$"):
                cached_cc_switch_accounts(cache)
