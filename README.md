# MythicFrame

Clean-room, local-first AI video & image studio where **the app itself is the engine** — no ComfyUI required, no MongoDB, no cloud SaaS wrapper.

- **One process:** `python -m engine serve` runs the embedded SQLite store, drag-and-drop model/workflow scanner, FIFO job queue, safety rails, Studio Web UI, REST API, and dual-transport MCP server (`stdio` + `POST /mcp`).
- **Scales from iGPU to Gaming GPU:** Runs real end-to-end FFmpeg media pipelines on iGPU/CPU PCs (for development, CI, and instant testing), automatically routing to `stable-diffusion.cpp` (MIT, Vulkan/CUDA/GGUF) or native `torch_cuda` (Apache-2.0 `LightX2V`/`Diffusers` + `SageAttention` + `cache-dit` + `Nunchaku`) on NVIDIA GPUs like the RTX 4080 Super (16 GB).
- **MCP-first for cloud & local agents:** Token-lean JSON-RPC 2.0 tools over both `stdio` and Streamable HTTP (`127.0.0.1:4200/mcp`), with a shared VRAM handoff coordinator so local LLMs and video generation don't OOM each other.

## Quick Start

Requires Python 3.10+ and `ffmpeg` on `PATH` (zero third-party pip packages required for core mode).

```bash
# Run the unified studio server (UI + REST + HTTP MCP on http://127.0.0.1:4200)
python -m engine serve --port 4200

# Check hardware, active backends, and safety-rail status
python -m engine health

# Run as a stdio MCP server (for Claude Code, Antigravity, Hermes, etc.)
python -m engine mcp
```

## Testing & Benchmark Spike

```bash
# Run full unit + end-to-end integration test suite (works on iGPU/CPU)
python -m unittest discover -s tests -v

# Run iGPU/CPU end-to-end timing spike
python -m bench.spike --mode igpu

# On an RTX 4080 Super (CUDA) machine
python -m bench.spike --mode cuda
```

## MCP Configuration

### HTTP (recommended for local & multi-agent setups)
Point your MCP client at:
```
http://127.0.0.1:4200/mcp
```

### stdio
```json
{
  "mcpServers": {
    "mythicframe": {
      "command": "python",
      "args": ["-m", "engine", "mcp"],
      "cwd": "<path-to-mythicframe>"
    }
  }
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Model weights dropped into MythicFrame retain their own upstream licenses.
