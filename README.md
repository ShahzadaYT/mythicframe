# MythicFrame

Clean-room, local-first AI video & image studio where **the app itself is the engine** — no ComfyUI required, no MongoDB, no cloud SaaS wrapper.

## What's Included (v1.0)

- **Single-process engine:** `python -m engine serve` runs the embedded SQLite store, drag-and-drop model/workflow scanner, Story Bible prompt compiler, Director state machine, FIFO job queue, safety rails, 5-view Studio Web UI, REST API, and dual-transport MCP server (`stdio` + `POST /mcp`).
- **One-click Windows launcher:** Run `mythicframe.bat` (or `.\launch.ps1`) to start the server and open `http://127.0.0.1:4200`.
- **6 Studio views:**
  1. **Drop & Models:** Drag-and-drop ComfyUI API `.json` workflows (compiles live + 1-click "Add as Shot") and `.safetensors`/`.gguf` header scanner (architecture + license badge without loading weights).
  2. **Story Bible & Director:** Script-to-production planner, continuity entries (`character`/`location`/`prop`/`style`), and Director Gate Board enforcing mandatory approvals (`story-bible`, `shot-plan`, `final-cut`).
  3. **Shots & Queue:** 4 starter templates (`Product Ad`, `Cinematic Scene`, `YouTube Explainer`, `Social Short 9:16`), Shot list, "Generate All Pending", and live queue with Cancel.
  4. **Takes & QC:** Inline `<video>` player, 4×3 QC contact sheet, provenance hash, and Approve/Reject controls.
  5. **Cut & Export:** Native mastering with `cut`/`crossfade`, color looks (`cinematic`, `noir`, `vivid`, `warm_film`), `-14 LUFS` loudness normalization, FCPXML 1.9 export, and Cut History.
  6. **Agents / MCP:** Live backend status, HTTP & `stdio` MCP configs (21 token-lean tools), and GPU lock state.
- **Scales from iGPU to Gaming GPU:** Verified end-to-end on iGPU/CPU via `ffmpeg_local`, with MIT `sd_cpp` and Apache-2.0 `torch_cuda` (`LightX2V`/`Diffusers` + `SageAttention` + `cache-dit` + `Nunchaku`) adapters ready for RTX 4080 Super (16 GB).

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
python -m bench.spike --mode cuda --model <local-model-path-or-repo-id>
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Model weights dropped into MythicFrame retain their own upstream licenses.
