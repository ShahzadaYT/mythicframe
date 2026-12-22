# MythicFrame

Clean-room, local-first AI video & image studio where **the app itself is the engine** — no ComfyUI required, no MongoDB, no cloud SaaS wrapper.

## One-Click Setup

```powershell
# Auto-detects NVIDIA CUDA vs iGPU/CPU, sets up .venv (if CUDA), and builds MythicFrame.exe
.\setup.ps1

# Optional: also create a Desktop shortcut
.\setup.ps1 -CreateShortcut
```

Then double-click **`MythicFrame.exe`** (or run `.\mythicframe.bat`) to open the standalone desktop app at `http://127.0.0.1:4200`.

## Studio Workspace

- **Video Studio (`t2v` / `i2v`):** Model selector (`LTX 2.5`, `MiniMax H3 Turbo`, `Wan 2.2`, `HunyuanVideo` + scanned local models), resolution (`360p` → `4K` + custom `W×H`), steps slider (`4–20`), `Turbo / Fast / Balanced / Quality` profiles, and Start Frame handoff.
- **Photo Studio (`t2i`):** Model selector (`Z-Image Turbo`, `FLUX.1`, `SDXL`, `Qwen-Image` + scanned local models), negative prompt, seed, resolution (`360p` → `4K` + custom), Lightbox, **Download PNG**, and **Animate in Video Studio →**.
- **Asset Builder:**
  - **Character Sheet** (8 view tiles, presets, Auto/Manual sizing + MP readout, Layout Blueprint, Part Prompts)
  - **Location Sheet** (6 environment angle tiles)
  - **Scene Builder** (combines saved Story Bible Characters + Locations into keyframes or 4-beat boards)
  - **Persona & Dataset Studio** (4-step `Face → Body → Sheet → Captioned Dataset Batch + LoRA .zip Export`)
- **Drop & Models:** Drag-and-drop or browse ComfyUI API `.json` workflows, **Scan Folder** (quote-safe + native **Browse…** picker), **Starter Models (1-Click Download · Apache-2.0)**, and Saved Reusable Presets.
- **Bible & Director:** Script-to-film planner, continuity entries, and mandatory human approval gates.
- **Shots & Queue:** Starter templates, **Preview Prompt** (`#hash`), inline shot editor, reorder, batch generate, and cancel.
- **Takes & QC:** Video / 4×3 sheet toggle, Lightbox, review notes, and in-place Approve/Reject.
- **Cut & Export:** Visual Timeline, `cut`/`crossfade`, 5 color looks, background music mixing, `-14 LUFS` mastering, and FCPXML 1.9 export.
- **Agents / MCP (v2.3.0):**
  - **8 Core Smart-Router Tools (`?profile=core` / `--profile core`):** `mf_status`, `mf_create`, `mf_job`, `mf_prompt`, `mf_project`, `mf_creator`, `mf_drama_edit`, `mf_models` — engineered for local 7B–32B models (Ollama / LM Studio / Qwen / Llama) and token-lean frontier agent runs.
  - **42 Full Studio Tools (`?profile=full` / `--profile full`):** Complete granular control over every studio endpoint.
  - **MCP Resources & Prompts:** `mythicframe://status`, `mythicframe://models`, `mythicframe://projects` + 4 reusable workflow prompt templates.
  - **ChatGPT Actions / OpenAI SDK:** Live OpenAPI 3.1.0 schema at `GET http://127.0.0.1:4200/openapi.json`.
  - **Client Quick-Connect UI:** 4-tab switcher for **Antigravity**, **Claude**, **ChatGPT**, and **Local LLMs (8-Tool Core)**.
- **Security Hardening (v2.3.0):** CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, DNS-rebinding `Host` guard, same-origin mutation guard, SSRF metadata/scheme block, secret redaction in logs/errors, and optional `--api-token` / `MF_API_TOKEN` Bearer auth.
- **Engine Squeeze — Speed & Resolution Boosters (v2.3.0):** Architecture-aware resolution bucket snapping (`32`/`16`/`8`), FlowMatch `flow_shift` scheduler tuning, `torch.inference_mode()` + `cudnn.benchmark`, `PromptEmbedCache` LRU across batch seeds, 2-stage **Turbo-HD** Lanczos+unsharp finishing upscale, optional `torchao` FP8 weight-only quantization on ≤16 GB VRAM, and `sd-cli --diffusion-fa --flow-shift`.

## Testing & Gaming GPU Benchmark

```bash
# Run full unit + E2E test suite (works on iGPU/CPU)
python -m unittest discover -s tests -v

# Run iGPU/CPU smoke spike
python -m bench.spike --mode igpu

# On an RTX 4080 Super (CUDA) machine
.\.venv\Scripts\python.exe -m bench.spike --mode cuda --model <local-model-path-or-repo-id> --matrix
```

## License Hygiene

Apache License 2.0 — see [LICENSE](LICENSE). Core engine uses strictly permissive Apache-2.0 / MIT dependencies and patterns (no GPLv3 or custom-restricted libraries bundled). Model weights retain their own upstream licenses.
