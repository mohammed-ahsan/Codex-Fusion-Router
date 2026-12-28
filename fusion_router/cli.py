"""Command-line entry point for the local router."""

import argparse
import ipaddress
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path

from .http_server import make_handler
from .inventory import cached_cc_switch_accounts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Codex Fusion Router")
    parser.add_argument(
        "--cc-switch-accounts", nargs="?", type=Path,
        const=Path.home() / ".cc-switch" / "codex_oauth_auth.json",
        metavar="CACHE_PATH", help="List cached CC Switch Codex account metadata and exit",
    )
    args = parser.parse_args()
    if args.cc_switch_accounts is not None:
        try:
            accounts = cached_cc_switch_accounts(args.cc_switch_accounts.expanduser())
        except ValueError as error:
            parser.exit(1, f"{error}\n")
        print(json.dumps({"accounts": accounts}, indent=2))
        return

    from .gateway import CodexGateway

    config_path = os.environ.get("FUSION_CONFIG", str(Path.cwd() / "config.toml"))
    router = CodexGateway(config_path)
    host = os.environ.get("FUSION_HOST", router.server.get("host", "127.0.0.1"))
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("The signed-in router must bind to loopback")
    port = int(os.environ.get("FUSION_PORT", router.server.get("port", 8787)))
    max_bytes = int(router.server.get("max_request_bytes", 2_000_000))
    server = ThreadingHTTPServer((host, port), make_handler(router, max_bytes))
    print(f"Fusion router listening on http://{host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
