"""MythicFrame CLI entrypoint: serve | mcp | health."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from engine import __version__
from engine.config import EngineConfig
from engine.home_network import HomeNetwork
from engine.mcp_server import StdioBridge, run_stdio
from engine.server import MythicStudio, create_http_server
from engine.updater import Updater


def main() -> None:
    parser = argparse.ArgumentParser(prog="mythicframe", description="MythicFrame local AI studio engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run unified Studio UI + REST API + HTTP MCP on 127.0.0.1")
    p_serve.add_argument("--port", type=int, default=4200)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--api-token", type=str, default=None, help="Optional Bearer token protecting /api/* and /mcp")
    p_serve.add_argument("--data-dir", type=str, default=None)

    p_mcp = sub.add_parser("mcp", help="Run compact MCP server over stdio")
    p_mcp.add_argument("--data-dir", type=str, default=None)
    p_mcp.add_argument(
        "--profile",
        choices=["core", "full", "all"],
        default="full",
        help="Tool profile: core (8 smart-router tools for local LLMs), full (42 tools), or all",
    )

    p_health = sub.add_parser("health", help="Print hardware, backend, and safety-rail status")
    p_health.add_argument("--data-dir", type=str, default=None)

    args = parser.parse_args()
    cfg = EngineConfig()
    if getattr(args, "data_dir", None):
        cfg.data_dir = Path(args.data_dir)

    server_file = cfg.data_dir / "server.json"  # how the stdio MCP finds the open app

    if args.cmd == "mcp":

        def make_studio() -> MythicStudio:
            studio = MythicStudio(cfg)
            studio.autopilot.stop()  # publishing on a schedule is the app's job, not an agent session's
            return studio

        bridge = StdioBridge(server_file, make_studio, args.profile)
        try:
            run_stdio(bridge)
        finally:
            bridge.close()
        return

    studio = MythicStudio(cfg)
    try:
        if args.cmd == "health":
            print(json.dumps(studio.health(), indent=2))
            return

        if args.cmd == "serve":
            token = args.api_token or os.environ.get("MF_API_TOKEN") or None
            httpd = create_http_server(studio, host=args.host, port=args.port, api_token=token)
            actual_port = httpd.server_address[1]
            studio.main_server = httpd
            if args.host == "127.0.0.1":  # with another --host the user already chose who gets in
                studio.home_network = HomeNetwork(studio.db, lambda ip: create_http_server(studio, host=ip, port=actual_port, api_token=token, home=True), actual_port)
            if args.api_token:  # the restart gets it through the environment, never through a file
                os.environ["MF_API_TOKEN"] = args.api_token
            again = ["serve", "--host", args.host, "--port", str(actual_port), *(["--data-dir", str(cfg.data_dir.resolve())] if args.data_dir else [])]
            studio.updater = Updater(Path(__file__).resolve().parents[1], cfg.data_dir, __version__, busy=studio.busy, stop_app=httpd.shutdown, serve_args=again, port=actual_port)
            local_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "localhost") else args.host
            server_file.write_text(json.dumps({"url": f"http://{local_host}:{actual_port}", "pid": os.getpid()}), encoding="utf-8")
            print(
                f"MythicFrame running at http://{args.host}:{actual_port}  "
                f"(MCP: http://{args.host}:{actual_port}/mcp?profile=core | OpenAPI: /openapi.json)"
            )
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                httpd.server_close()
                server_file.unlink(missing_ok=True)
    finally:
        studio.close()


if __name__ == "__main__":
    main()
