# MythicFrame Architecture Specification (v0.1 — Clean-Room)

## 1. Goal

Replace a fragile 5-process wrapper stack (web app + external MongoDB + mock cloud API + dual ComfyUI servers) with **one unified, clean-room local AI video & image studio** where:

1. **The app itself is the engine** — users drop in `.safetensors`/`.gguf` models or ComfyUI `.json` workflows and hit Generate.
2. **Permissive license hygiene** — core engine uses only Apache-2.0 / MIT dependencies and clean-room implementations. GPLv3 (`mmgp`) and custom-licensed (`WanGP`) code are never embedded.
3. **Runs anywhere** — passes full end-to-end tests on an iGPU/CPU PC (`ffmpeg_local`), scales smoothly to `stable-diffusion.cpp` (MIT, GGUF/Vulkan/CUDA) and native `torch_cuda` (RTX 4080 Super 16 GB).
4. **MCP-first** — cloud and local agents share the same compact JSON-RPC 2.0 tool surface over `stdio` and HTTP `POST /mcp`, with VRAM handoff coordination.

---

## 2. Single-Process Topology

```
┌────────────────────────────────────────────────────────────────┐
│                    python -m engine serve                      │
│                   (bound to 127.0.0.1 only)                    │
│                                                                │
│  ┌──────────────┐  ┌──────────────────┐  ┌──────────────────┐  │
│  │  Studio UI   │  │    REST API      │  │   MCP Server     │  │
│  │  (ui/)       │  │  (/api/*)        │  │  (POST /mcp +    │  │
│  │  Drag & Drop │  │                  │  │   stdio mode)    │  │
│  └──────┬───────┘  └────────┬─────────┘  └────────┬─────────┘  │
│         └───────────────────┼─────────────────────┘            │
│                             ▼                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  SQLite Store (studio.db) + FIFO Worker + Safety Rails   │  │
│  │  • Admission Gate (VRAM + OS commit headroom)            │  │
│  │  • VramCoordinator (local LLM pause/unload/reload hook)  │  │
│  │  • LicenseGuard (blocks copyleft plugins in core)        │  │
│  │  • Director State Machine (mandatory human gates)        │  │
│  └──────────────────────────┬───────────────────────────────┘  │
│                             ▼                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │             Pluggable Backend Registry                   │  │
│  │  1. torch_cuda   (Apache-2.0: LightX2V/Diffusers +       │  │
│  │                   SageAttention + cache-dit + Nunchaku)  │  │
│  │  2. sd_cpp       (MIT: stable-diffusion.cpp GGUF/Vulkan) │  │
│  │  3. ffmpeg_local (Real H.264/AAC MP4 + 4×3 QC sheets)    │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
```

---

## 3. Pluggable Backends & Acceleration Stack

| Backend | License | Hardware Target | Status in v0.1 |
|---|---|---|---|
| `ffmpeg_local` | LGPL/system binary | Any CPU / iGPU PC | **Active & verified** — renders real H.264 MP4 + audio + 4×3 QC contact sheet + final cut + FCPXML 1.9 |
| `sd_cpp` | MIT | Vulkan / CUDA / OpenCL / CPU (GGUF) | **Adapter built** — auto-detects `sd-cli` / `sd` on `PATH` and builds GGUF CLI invocation |
| `torch_cuda` | Apache-2.0 stack | NVIDIA RTX (target: RTX 4080 Super 16 GB) | **Adapter built** — probes `torch.cuda`, `SageAttention`, `cache-dit`, `Nunchaku`, `lightx2v`/`diffusers`; ready for Step 3 CUDA benchmark |

### Clean-Room Memory Management (Replaces GPL `mmgp`)
On 8–16 GB VRAM cards, `torch_cuda` uses **sequential stage lifecycle** + PyTorch pinned memory offloading:
1. Encode prompt → immediately move text encoder to CPU / free cache.
2. Load DiT (FP8 / SVDQuant / 4-bit where available) with `SageAttention` + optional `cache-dit` → denoise.
3. Offload DiT → load VAE (tiled decode for long/high-res clips) → decode frames → mux audio via `ffmpeg`.

---

## 4. Safety Rails

1. **Memory Admission Gate (`engine/safety.py`):** Evaluates both free GPU VRAM (`min_vram_mib`) and OS commit headroom (`min_commit_headroom_mib`). Modes: `report` (warn & proceed) and `enforce` (wait/refuse cleanly before OOM).
2. **VRAM Handoff Coordinator (`VramCoordinator`):** Before running a heavy GPU job, acquires a GPU lock and optionally calls a webhook (e.g., local LLM router/orchestrator) to unload or pause any resident local model; releases it cleanly in a `finally` block.
3. **License Guard (`LicenseGuard`):** Permits `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense` inside core; blocks `GPL`, `AGPL`, and custom restricted plugins.
4. **Loopback & Path Safety:** Server binds exclusively to `127.0.0.1`; `safe_resolve_path()` prevents directory traversal on imports and media serving.

---

## 5. Drag-and-Drop Ingestion

- **Models (`.safetensors`, `.gguf`):** `engine/models.py` inspects only file headers (8-byte LE length + JSON for safetensors; `GGUF` magic/version for GGUF) — never loads multi-GB weights just to identify them. Auto-classifies `ltx`, `wan`, `minimax-h3`, `flux`, `z-image`, `sdxl`, `lora`, `vae`, `text-encoder`, extracts embedded license metadata if present, and records a fast SHA-256 fingerprint.
- **ComfyUI Workflows (`.json`):** `engine/compiler.py` parses API-format node graphs, extracts prompt/negative prompt/model/LoRAs/dimensions/frames/steps/cfg/seed into a typed `MythicRecipe`, and explicitly lists any unsupported custom node `class_type`s.

---

## 6. MCP Contract (Cloud & Local Agents)

All tools return **compact, token-lean JSON** suitable for smaller local LLMs:
- `studio_health` — hardware, backends, queue depth, active VRAM lock
- `vram_status` — current admission decision & local LLM lock state
- `list_models` / `import_model`
- `compile_workflow`
- `create_project` / `list_projects` / `add_shot`
- `generate_take` / `get_job` / `review_take`
- `render_cut` — outputs combined MP4 + FCPXML 1.9 path

Both `stdio` (`python -m engine mcp`) and HTTP (`POST http://127.0.0.1:4200/mcp`) call the exact same dispatcher in `engine/mcp_server.py`. When the app is open on the same data folder, `stdio` forwards calls to it, so both share one queue and one loaded model. Only the first process on a data folder recovers interrupted jobs.

---

## 7. Benchmark Pass Gates (RTX 4080 Super 16 GB)

To lock `torch_cuda` as the primary production engine after running `python -m bench.spike --mode cuda`:
- Warm render time **≤ recorded ComfyUI baseline** (LTX 2.5 T2V: 54–57 s, I2V: 82 s; MiniMax H3: 88–100 s) — target 20–40% faster.
- Peak OS private commit **≤ 32 GB** (vs. 33.7–36.8 GiB baseline) and VRAM **≤ 15.2 GB**.
- Visual fidelity & audio sync **≥ baseline** on side-by-side contact sheets.
