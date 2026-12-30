<div align="center">

# MythicFrame

### Make AI videos, photos and short films on your own PC

Type an idea. Get a video with sound, with the same faces in every scene.<br>
**Free and open source. Runs locally on your graphics card. No ComfyUI needed.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=for-the-badge)](LICENSE)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?style=for-the-badge)
![MCP](https://img.shields.io/badge/MCP-ready-6E40C9?style=for-the-badge)

### [⬇ Download for Windows](https://github.com/ShahzadaYT/mythicframe/releases/latest)

https://github.com/user-attachments/assets/ec653fac-d48e-4d8b-81af-91eb816ecb40

<sub>Made in MythicFrame from one sentence, on an RTX 4080 SUPER. Turn the sound on.</sub>

</div>

---

## What you can make

| | |
| :--- | :--- |
| 🎬 **Video** | One clip up to 10 seconds, from words or from a photo, with sound and speech |
| 🎞️ **Long Video** | 15 seconds to 2 minutes from one idea. The app writes the scenes, makes them and joins them |
| 🎭 **Short Drama** | Type who says what, check a photo of every scene, make vertical episodes |
| 📸 **Photo** | Pictures up to 2048 px, including readable text on signs and posters |
| 🧑 **Characters** | Save a face once, use it in videos, photos, dramas and films |
| 📱 **Social Creator** | Photo sets of one person |
| 🎯 **Director** | One idea in, an editable plan of people, lines and shots out |

## See it

<div align="center">
<img src="docs/assets/video.jpg" alt="MythicFrame video page" width="900">
</div>

| Long Video: one idea, whole video | Director: plan first, render when you say |
| :---: | :---: |
| <img src="docs/assets/long-video.jpg" alt="Long Video page"> | <img src="docs/assets/director.jpg" alt="Director page"> |

<div align="center">
<img src="docs/assets/models.jpg" alt="Models page: finds the model files already on your PC" width="700"><br>
<em>Finds the model files you already have.</em>
</div>

## How fast

Measured on an **RTX 4080 SUPER 16 GB**, MiniMax H3, 5 seconds at 720p with sound:

| Quality | Time |
| :--- | :--- |
| Fast | about 90 seconds |
| Good | about 4 minutes |

Other graphics cards have not been tested.

## Quick start

**You need:** Windows 10 or 11, [Python 3.10+](https://python.org), [FFmpeg](https://ffmpeg.org) (`winget install Gyan.FFmpeg`), and an NVIDIA card for the tested path.

1. Download the zip from [the latest release](https://github.com/ShahzadaYT/mythicframe/releases/latest) and unzip it.
2. In that folder, run:

```powershell
.\setup.ps1 -CreateShortcut
```

3. Start `MythicFrame.exe`, then open **Models → Find my models** (or **Download**).

## Models it runs

| For | Models |
| :--- | :--- |
| Video | MiniMax H3, LTX 2.5 (distilled), Wan 2.2 (5B and 14B) |
| Photo | Z-Image Turbo, Qwen-Image 2.1, SenseNova-U1.6, SDXL |

LoRAs are supported. Files larger than your video memory are streamed. Each model has its own licence; Qwen-Image 2.1 is for non-commercial use only.

## Works with AI agents

MythicFrame has a built-in MCP server: 9 tools for small local models, 43 for full control, plus a live OpenAPI description at `/openapi.json`. Open **AI Agents** in the app to connect.

<details>
<summary><b>All features</b></summary>

- **Simple and Pro:** one switch. Simple shows a few clear steps, Pro shows every setting.
- **Looks:** Real life, Cinema, Anime, 3D cartoon, Documentary and more.
- **Start and end photos** for a clip, and up to 4 reference photos to keep a person or product the same (MiniMax H3).
- **Film in four steps:** story bible and blueprints, shots and queue, review and approval, timeline with transitions, music, -14 LUFS audio, MP4 and FCPXML export.
- **Finished size:** 720p to 1440p for videos, up to 4K for photos, with RTX upscaling (optional, under NVIDIA's own licence).
- **More detail, Enlarge cartoon, Repair blurry:** each needs an extra model file that MythicFrame does not download for you. Without it you get a normal enlargement, or a message.
- **Photo models as `.gguf` files** need the free program [sd-cli](https://github.com/leejet/stable-diffusion.cpp/releases) (MIT) in `tools/sd-cpp`.
- **Opens ComfyUI workflow files** and saves them as one-click presets.
- **Shares the graphics card:** shows free memory, waits when the card is busy, releases models when idle.
- **Script writer on your own PC** through [Ollama](https://ollama.com).
- **Start from a video:** give the Director a video you like (up to 5 minutes). It writes down the people, places, story and mood, you correct that card, and you get a plan with new faces and a new story of the same kind. Needs `ollama pull huihui_ai/gemma-4-abliterated:E4b-qat` and 9 GB of free memory.
- **Updates itself:** Settings → This app shows your version and installs the newest one from GitHub. Your models, videos and settings stay, and a version that does not start is undone.
- **Work from any laptop, tablet or phone at home** (off by default): press "Use on another device", turn it on and open the address it shows in a browser. The PC does the work, and it keeps running when you close the window there. There is no password, so everyone on your Wi-Fi can use it; the internet cannot reach it.
- **Security:** local-only by default, optional API token, cross-site request protection.
- **Not supported yet:** INT8 LoRAs, LTX 2.3 and older single files, the LTX upscalers, H3 image models, NVFP4 H3 text encoder.

</details>

## Help and feedback

Something broke, or your card works (or doesn't)? [Open an issue](https://github.com/ShahzadaYT/mythicframe/issues). If MythicFrame is useful to you, a ⭐ helps other people find it.

How it is built: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Licence: [Apache-2.0](LICENSE)
