"""Two special ways to enlarge a finished photo: Cartoon (RealESRGAN, crisp lines) and Repair blurry (SeedVR2, brings lost detail back).

Compared on 2026-12-29: neither is a better standard than RTX. RealESRGAN gives real faces hard eyes; SeedVR2 is slow.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageOps

PHOTO_OPERATIONS = {"photo_natural": "Enlarged", "photo_cartoon": "Cartoon enlarge", "photo_repair": "Blurry photo repaired"}
LONGEST = 3840  # long side of the result
REPAIR_SHORT = 1440  # short side of a repaired photo; more needs more memory than a 16 GB card has free
TILE, EDGE = 512, 16  # photos are enlarged in pieces of this size, each seen with a bit of its surroundings


def open_photo(src: Path) -> Image.Image:
    """The photo upright, without its transparency."""
    try:
        return ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    except OSError as exc:
        raise ValueError(f"{src.name} is not a photo this app can read") from exc


def target_size(w: int, h: int, repair: bool) -> tuple[int, int]:
    """Twice as large, up to 4K. A repair may also give a smaller photo: a large blurry one holds no more than that."""
    k = min(2.0, LONGEST / max(w, h))
    if repair:
        k = min(k, REPAIR_SHORT / min(w, h))
    elif k <= 1:
        raise ValueError(f"This photo is already {w}x{h}, so there is nothing to enlarge")
    return round(w * k / 2) * 2, round(h * k / 2) * 2


def cartoon(photo: Image.Image, size: tuple[int, int], weights: Path) -> Image.Image:
    """RealESRGAN x4plus (RRDBNet, 23 blocks), then sized down to size."""
    import numpy as np
    from safetensors.torch import load_file
    import torch
    import torch.nn.functional as F

    p = {k: v.half() for k, v in load_file(str(weights), device="cuda").items()}
    conv = lambda x, name: F.conv2d(x, p[f"{name}.weight"], p[f"{name}.bias"], padding=1)  # noqa: E731
    act = lambda x: F.leaky_relu(x, 0.2)  # noqa: E731

    def dense(x, name):
        seen = x
        for i in range(1, 5):
            seen = torch.cat((seen, act(conv(seen, f"{name}.conv{i}"))), 1)
        return x + conv(seen, f"{name}.conv5") * 0.2

    def enlarge(x):
        first = conv(x, "conv_first")
        y = first
        for i in range(23):
            z = y
            for j in (1, 2, 3):
                z = dense(z, f"body.{i}.rdb{j}")
            y = y + z * 0.2
        y = first + conv(y, "conv_body")
        for name in ("conv_up1", "conv_up2"):
            y = act(conv(F.interpolate(y, scale_factor=2, mode="nearest"), name))
        return conv(act(conv(y, "conv_hr")), "conv_last")

    x = torch.from_numpy(np.array(photo)).cuda().permute(2, 0, 1)[None].half() / 255
    h, w = x.shape[2:]
    out = np.empty((h * 4, w * 4, 3), np.uint8)
    with torch.inference_mode():
        for top in range(0, h, TILE):
            for left in range(0, w, TILE):
                y0, x0, y1, x1 = max(0, top - EDGE), max(0, left - EDGE), min(h, top + TILE), min(w, left + TILE)
                part = enlarge(x[:, :, y0 : min(h, y1 + EDGE), x0 : min(w, x1 + EDGE)])[0]
                part = part[:, (top - y0) * 4 : (y1 - y0) * 4, (left - x0) * 4 : (x1 - x0) * 4]
                out[top * 4 : y1 * 4, left * 4 : x1 * 4] = (part.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(out).resize(size, Image.LANCZOS)


def repair_tool(model_folders: list[Path]) -> tuple[Path, Path] | None:
    """The Python and the SeedVR2 program of a portable ComfyUI whose models folder MythicFrame knows."""
    for models in model_folders:
        tool = models.parent / "custom_nodes" / "seedvr2_videoupscaler" / "inference_cli.py"
        python = models.parent.parent / "python_embeded" / "python.exe"
        if tool.is_file() and python.is_file():
            return python, tool
    return None


def repair(photo: Image.Image, size: tuple[int, int], weights: Path, tool: tuple[Path, Path]) -> Image.Image:
    """SeedVR2 3B in a program of its own, so all its memory is free again when it ends. It may not go online."""
    offline = {"HF_HUB_OFFLINE": "1", "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"}
    with tempfile.TemporaryDirectory(prefix="mf_repair_") as tmp:
        src, dst = Path(tmp) / "in.png", Path(tmp) / "out.png"
        photo.save(src)
        done = subprocess.run(
            [str(tool[0]), "-s", str(tool[1]), str(src), "--output", str(dst), "--output_format", "png", "--model_dir", str(weights.parent),
             "--dit_model", weights.name, "--resolution", str(min(size)), "--batch_size", "1", "--color_correction", "lab",
             "--dit_offload_device", "cpu", "--vae_offload_device", "cpu", "--vae_encode_tiled", "--vae_decode_tiled"],
            cwd=tool[0].parent.parent, env={**os.environ, "PYTHONUTF8": "1", **offline}, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if done.returncode or not dst.is_file():
            raise RuntimeError(f"SeedVR2 stopped: {(done.stderr or done.stdout).strip()[-200:]}")
        return Image.open(dst).convert("RGB").resize(size, Image.LANCZOS)
