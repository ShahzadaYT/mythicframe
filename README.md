<div align="center">

# MythicFrame

**Clean-room, local-first AI video & image studio where the app itself is the engine.**

No ComfyUI required. No MongoDB. No cloud SaaS wrapper. One standalone Windows desktop app with a built-in engine, timeline editor, asset builders, and MCP agent server.

[![Release](https://img.shields.io/github/v/release/ShahzadaYT/mythicframe?style=flat-square)](https://github.com/ShahzadaYT/mythicframe/releases)
[![License](https://img.shields.io/github/license/ShahzadaYT/mythicframe?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?style=flat-square)](#one-click-setup)
[![MCP](https://img.shields.io/badge/MCP-8--Tool%20Core%20%7C%2042--Tool%20Full-6E40C9?style=flat-square)](#agents--mcp-server)

[Download Latest Release](https://github.com/ShahzadaYT/mythicframe/releases) · [One-Click Setup](#one-click-setup) · [Studio Workspace](#studio-workspace) · [Agents & MCP](#agents--mcp-server) · [Engine & Security](#engine-squeeze--security) · [Testing & Benchmarks](#testing--gpu-benchmarks)

<!-- Uncomment once you add screenshots/GIFs to an assets/ folder -->
<!-- ![MythicFrame Studio](assets/screenshot-studio.png) -->

</div>

---

## Why MythicFrame?

| Typical Local AI Stack | MythicFrame |
| :--- | :--- |
| Juggling ComfyUI nodes, broken custom repos, and Python venvs | **One-click `setup.ps1` + standalone `MythicFrame.exe`** |
| Separate tools for images, video, character sheets, and editing | **Unified studio:** T2I, T2V/I2V, Asset Builder, Story Bible, Queue, QC & Timeline |
| Agents struggle with bloated tool lists or no API | **Dual-profile MCP server** (8-tool Core for local 7B–32B models, 42-tool Full) + live OpenAPI 3.1.0 |
| Restricted GPLv3 / mixed dependencies | **Clean-room Apache-2.0** core engine with permissive MIT/Apache-2.0 deps |

---

## One-Click Setup

```powershell
# Auto-detects NVIDIA CUDA vs iGPU/CPU, sets up .venv (if CUDA), and builds MythicFrame.exe
.\setup.ps1

# Optional: also create a Desktop shortcut
.\setup.ps1 -CreateShortcut
```

---

## Highlights (v2.11.0)

- **Simple and Pro:** one switch at the top. Simple shows a few clear steps on every page, Pro shows every setting. Both work with the same people, photos and films.
- **Long Video, 15 seconds to 2 minutes, from one idea:** the writer plans the scenes, and scenes in the same place are made together with real cuts, so the face, the room and the seat stay the same. A 28-second film with sound took about 7 minutes on an RTX 4080 SUPER.
- **Looks that mean something:** Real life, Cinema, Anime, 3D cartoon and more are written out for the model. A saved person can also be drawn as anime.
- **Faster H3 clips:** 5 seconds at 720p with sound in about 90 seconds in Fast, and under 4 minutes in Good (RTX 4080 SUPER, 4 and 14 steps).

- **Runs the model files you already have, with no ComfyUI** (tested on an RTX 4080 SUPER 16 GB): Z-Image Turbo photos, Wan 2.2 5B video, and MiniMax H3 and LTX 2.5 (distilled) video with sound from the condensed INT8 files. Files larger than VRAM are streamed: blocks stay in ordinary memory between steps and the next one loads while the card computes. Scan your model folders and Auto picks one that can run; the others are greyed out with the reason.
- **LoRAs with a strength setting** (Diffusers and kohya naming). Pick one or several per clip under Advanced in Video and Photo; only LoRAs that fit the chosen model are offered, grouped by purpose. Speed-up LoRAs set their own step count.
- **Home, and one way to work:** Home shows what you can make and what you made lately. Characters keep one face in videos, photos, dramas and films. Clips start from a sharp photo of the scene, so faces stay clean.
- **Short Drama in three steps:** type who says what, check a photo of every scene, then make the clips and join them. The chosen voice is described to the video model.
- **Director:** type one idea and get an editable plan of people, spoken lines, shots and lengths, then open it as a photo, clip, drama or film. The writer is a language model in [Ollama](https://ollama.com) on your own PC (get it with `ollama pull huihui_ai/gemma-4-abliterated:e4b`; `hermes3:8b` also works and starts faster), run on the processor so the graphics card stays free. Your own spoken lines stay word for word, with the person you gave them to.
- **Start from a video:** give the Director a video you like (up to 5 minutes). It writes down the people, places, story and mood, you correct that card, and you get a plan with new faces and a new story of the same kind. Needs `ollama pull huihui_ai/gemma-4-abliterated:E4b-qat` and 9 GB of free memory.
- **Social Creator photos that look real:** choose the photo model, use a ready-made set, or describe up to 12 photos of your own, one per line. The same face is kept in all of them.
- **Quality buttons** (Fast, Good, Best) set model, LoRA, steps and profile together, with the expected time. Fast uses a 4-step LoRA: with a saved person, LightX2V's Turbo Fusion file for reference photos makes 5 seconds in about 100 seconds on an RTX 4080 SUPER. Good keeps the face closest and also redraws small faces.
- **Shares the GPU politely:** free GPU memory is shown at the top, a render can be stopped at any step, a render waits while less than 5 GB is free and then starts by itself, and models are released after 3 idle minutes.
- **Start and end photos:** pick your own photo for a clip to start on; with MiniMax H3 also one to end on, or both for a smooth move between two shots.
- **Reference photos (MiniMax H3):** up to 4 photos keep a person or product the same in every clip. Works with MiniMax's own reference model and with Singularity V1.3.
- **SenseNova-U1.6 photos** (INT8 file from Comfy-Org, 8-step LoRA picked automatically): realistic pictures up to 2048 px and readable text on signs and posters. It also changes a photo you choose: describe the edit in plain words.
- **Qwen-Image 2.1 photos** (INT8 file, 8-step LoRA picked automatically, Qwen3-VL 8B text encoder): photos up to 2048 px from words, and changes to a photo you choose. Its licence allows non-commercial use only.
- **RTX upscaling** to 1080p or 4K in seconds with NVIDIA's RTX Video Super Resolution (optional, installed by `setup.ps1` under NVIDIA's own licence).
- **Opens normal ComfyUI workflow files**, matches the model and LoRAs with what you have, and saves them as one-click presets.
- **Quality renders 720p for real** on 16 GB and larger NVIDIA cards; the faster profiles render smaller and enlarge.
- **Not supported yet:** INT8 LoRAs, LTX 2.3 and older single files, the LTX upscalers, H3 image models, NVFP4 H3 text encoder.
- **Film in four steps (`Make → Film`):**
  1. **Pre-Prod (Blueprint & Bible):** 6 zero-LLM Cinematic Blueprints (*Noir Thriller*, *Product Commercial*, *Sci-Fi Trailer*, *Mini-Doc*, *Music Video*, *Vertical Short Drama*), editable Beat-Card Sequencer, and Story Bible (0 MB extra LLM VRAM).
  2. **Production (Shots & Queue):** Locked storyboard sequence, prompt preview, batch shoot, and live queue (optional Starter Templates drawer).
  3. **Review & QC (Takes & Gates):** Video / `4×3 Sheet`, **`Approve`/`Reject`**, 1-click **`Promote 1080p`**, WebP poster thumbnails (`preload="none"`), local RGB32 consistency QC scorer, and mandatory **Director Approval Gates**.
  4. **Post & Export (Cut & Master):** Visual timeline, transitions, 5 color looks, BGM mix, **`-14 LUFS`** mastering, MP4, and **FCPXML 1.9**.
- **Consumer VRAM × System RAM Auto-Tuning (`v2.4.0`):** Automatically probes **4 / 8 / 12 / 16+ GB VRAM** and **8 / 16 / 32+ GB RAM**, enforces strict 8 GB RAM warm-cache guards, applies native resolution caps with automatic **2-stage Turbo-HD** Lanczos+unsharp (or optional `realesrgan-ncnn-vulkan`) upscale, attention slicing on ≤8 GB, optional `torchao` FP8 resident promotion on 16 GB, and tier-aware `sd-cli` offload flags.
- **Smart Parent-Folder Scan & Batch SQLite Upserts:** Recursively classifies ComfyUI/Forge/A1111 subfolders (`diffusion_models/`, `vae/`, `text_encoders/`, `loras/`, `clip_vision/`, `audio_*`), auto-pairs stacks in one transaction, remembers **`Default`** and **`Last Working`** presets, and provides a smart **`Optimize (H3-IR / Model) ▾`** dropdown.
- **Find My Models:** one click in Drop & Models finds model files in ComfyUI folders on every drive, Downloads, and folders scanned before, then lists what can render and why the rest cannot. *Gather in one folder* links or copies them into one library (`.mythicframe/models`); originals stay.
- **Dual-Profile MCP Server & Security:** 8-tool Core Smart Router (`?profile=core` / `--profile core`) for local 7B–32B models, 42 Full tools, Resources, Prompts, live OpenAPI 3.1.0 (`/openapi.json`), CSP/DNS-rebinding/same-origin/SSRF guards, secret redaction, optional `--api-token` Bearer auth, `uv` wheel cache in `setup.ps1`, and GitHub Actions CI smoke gate.
