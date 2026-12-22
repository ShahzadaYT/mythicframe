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
