"""MythicFrame CLI entrypoint: serve | mcp | health."""

from __future__ import annotations

import argparse
import json

from engine.config import EngineConfig
from engine.mcp_server import McpDispatcher, run_stdio
from engine.server import MythicStudio, create_http_server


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
        from pathlib import Path

        cfg.data_dir = Path(args.data_dir)

    studio = MythicStudio(cfg)
    try:
        if args.cmd == "health":
            print(json.dumps(studio.health(), indent=2))
            return

        if args.cmd == "mcp":
            run_stdio(
                McpDispatcher(
                    studio.dispatch_tool,
                    resource_handler=studio.read_mcp_resource,
                    prompt_handler=studio.get_mcp_prompt,
                    default_profile=args.profile,
                )
            )
            return

        if args.cmd == "serve":
            import os

            token = args.api_token or os.environ.get("MF_API_TOKEN") or None
            httpd = create_http_server(studio, host=args.host, port=args.port, api_token=token)
            actual_port = httpd.server_address[1]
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
    finally:
        studio.close()


if __name__ == "__main__":
    main()
