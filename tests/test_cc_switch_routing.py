import tempfile
import json
import unittest
from pathlib import Path

from router import UpstreamError
from fusion_router.signed_in import CCSwitchCache, SignedInRouter


class CCSwitchRoutingTests(unittest.TestCase):
    def test_external_profile_supplies_only_valid_access_credentials_to_app_server(self):
        class App:
            def __init__(self, executable, home, cwd, timeout):
                self.home = home

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def initialize(self, credentials):
                self.auth = credentials()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.toml"
            config.write_text('[codex]\nexecutable = "fake"\n[cc_switch]\ncache = "accounts.json"\n')
            cache = root / "accounts.json"
            cache.write_text(json.dumps({"accounts": {
                "valid": {"access_token": "test-access", "chatgpt_account_id": "test-account",
                          "access_token_expires_at_ms": 9999999999999, "refresh_token": "test-refresh"},
                "expired": {"access_token": "expired-access", "chatgpt_account_id": "test-account",
                            "access_token_expires_at_ms": 0},
            }}))
            router = SignedInRouter(config, app_server=App)
            self.assertEqual(len(router.profile_names()), 2)
            with router.connect(("cc-switch", "valid")) as (app, cwd):
                self.assertTrue(app.home.is_relative_to(cwd))
                self.assertEqual(app.auth, {
                    "accessToken": "test-access", "chatgptAccountId": "test-account",
                })
            self.assertFalse(app.home.exists())
            with self.assertRaisesRegex(UpstreamError, "refreshed sign-in"):
                CCSwitchCache(cache).credentials("expired")
