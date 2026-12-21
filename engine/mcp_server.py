"""Token-lean dual-transport MCP server (stdio + HTTP JSON-RPC 2.0 at POST /mcp)."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "studio_health",
        "description": "Hardware, active backends, queue depth, and VRAM lock status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "vram_status",
        "description": "Current GPU lock and local LLM handoff state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_models",
        "description": "List registered local models (.safetensors/.gguf).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "import_model",
        "description": "Inspect and register a local .safetensors or .gguf file.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "compile_workflow",
        "description": "Compile a ComfyUI API-format JSON workflow into a MythicRecipe.",
        "inputSchema": {
            "type": "object",
            "properties": {"workflow": {"type": "object"}},
            "required": ["workflow"],
        },
    },
    {
        "name": "create_project",
        "description": "Create a new film production project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_projects",
        "description": "List all projects with shot and approved-take counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_shot",
        "description": "Add a shot to a project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "title": {"type": "string"},
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                "duration_sec": {"type": "number"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "seed": {"type": "integer"},
            },
            "required": ["project_id", "title", "prompt"],
        },
    },
    {
        "name": "generate_take",
        "description": "Queue generation for a shot. Returns compact job id & state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shot_id": {"type": "string"},
                "backend": {"type": "string"},
            },
            "required": ["shot_id"],
        },
    },
    {
        "name": "get_job",
        "description": "Poll a generation job status and resulting take id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "review_take",
        "description": "Approve or reject a take.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "take_id": {"type": "string"},
                "status": {"type": "string", "enum": ["approved", "rejected", "pending_review"]},
                "note": {"type": "string"},
            },
            "required": ["take_id", "status"],
        },
    },
    {
        "name": "render_cut",
        "description": "Render approved takes for a project into MP4 + FCPXML 1.9.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
        },
    },
]


class McpDispatcher:
    """Shared JSON-RPC 2.0 MCP handler used by both HTTP `/mcp` and `stdio`."""

    def __init__(self, tool_handler: Callable[[str, dict[str, Any]], Any]) -> None:
        self._tool_handler = tool_handler

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        msg_id = message.get("id")
        method = message.get("method", "")
        params = message.get("params") or {}

        # Notifications have no id and expect no reply.
        if msg_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mythicframe", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOLS},
            }

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                result = self._tool_handler(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def run_stdio(dispatcher: McpDispatcher) -> None:
    """Serve MCP over stdin/stdout (newline-delimited JSON-RPC 2.0)."""
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        reply = dispatcher.handle(payload)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
