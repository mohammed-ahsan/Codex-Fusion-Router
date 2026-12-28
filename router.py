"""Backward-compatible launcher and imports for Codex Fusion Router."""

import sys

from fusion_router import compat
from fusion_router.cli import main
from fusion_router.http_server import make_handler
from fusion_router.inventory import cached_cc_switch_accounts

if __name__ == "__main__":
    main()
else:
    compat.main = main
    compat.make_handler = make_handler
    compat.cached_cc_switch_accounts = cached_cc_switch_accounts
    sys.modules[__name__] = compat
