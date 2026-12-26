"""NVIDIA RTX Video Super Resolution: sharper enlarging in about 2 ms per frame.

The library (nvidia-vfx) comes from NVIDIA through setup.ps1 and is optional; without it callers use FFmpeg's resize.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import subprocess

MAX_SCALE = 4.0


@lru_cache(maxsize=1)
def available() -> bool:
    if importlib.util.find_spec("nvvfx") is None or importlib.util.find_spec("torch") is None:
        return False
    try:
        import nvvfx  # noqa: F401
        import torch

        return torch.cuda.is_available()
    except Exception:  # wrong driver or card
        return False


def _cover(w: int, h: int, tw: int, th: int) -> tuple[int, int]:
    """Smallest even size with the source's shape that covers the target; the rest is cropped evenly."""
    k = max(tw / w, th / h)
    if k > MAX_SCALE:
        raise ValueError(f"RTX upscaling goes up to {MAX_SCALE:.0f}x; {w}x{h} to {tw}x{th} is {k:.1f}x. Choose a smaller size")
    return max(tw, round(w * k / 2) * 2), max(th, round(h * k / 2) * 2)


def _engine(width: int, height: int):
    from nvvfx import VideoSuperRes

    vsr = VideoSuperRes(quality=VideoSuperRes.QualityLevel.ULTRA)
    vsr.output_width, vsr.output_height = width, height
    vsr.load()
    return vsr


def _enlarge(vsr, pixels, edit=None):
    """(H, W, 3) uint8 array -> enlarged (H, W, 3) uint8 array. edit changes the enlarged (3, H, W) picture first."""
    import torch

    x = torch.from_numpy(pixels).cuda().permute(2, 0, 1).float().div_(255).contiguous()
    y = torch.from_dlpack(vsr.run(x).image).clone()  # the library reuses its output buffer
    if edit is not None:
        y = edit(y.clamp(0, 1))
    return y.clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0).contiguous().cpu().numpy()


def upscale(src: Path, dst: Path, width: int, height: int, edit=None) -> Path:
    """Enlarge a clip (sound and frame rate stay) or a picture to exactly width x height. edit(frame, number) changes each enlarged frame."""
    import numpy as np

    if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        from PIL import Image

        picture = np.array(Image.open(src).convert("RGB"))
        sw, sh = _cover(picture.shape[1], picture.shape[0], width, height)
        vsr = _engine(sw, sh)
        try:
            out = _enlarge(vsr, picture)
        finally:
            vsr.close()
        left, top = (sw - width) // 2, (sh - height) // 2
        Image.fromarray(out[top : top + height, left : left + width]).save(dst)
        return dst

    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip().split(",")
    w, h, rate = int(info[0]), int(info[1]), info[2]
    sw, sh = _cover(w, h, width, height)
    vsr = _engine(sw, sh)
    part = dst.with_name(f"{dst.stem}_part{dst.suffix}")
    decode = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    encode = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sw}x{sh}", "-r", rate, "-i", "-", "-i", str(src),
         "-map", "0:v", "-map", "1:a?", "-vf", f"crop={width}:{height}", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(part)],
        stdin=subprocess.PIPE,
    )
    frames, size = 0, w * h * 3
    try:
        while len(raw := decode.stdout.read(size)) == size:
            encode.stdin.write(_enlarge(vsr, np.frombuffer(bytearray(raw), dtype=np.uint8).reshape(h, w, 3), edit and (lambda y, i=frames: edit(y, i))).tobytes())
            frames += 1
    except BrokenPipeError:
        pass  # the encoder stopped; its exit code is checked below
    finally:
        decode.stdout.close()
        decode.wait()
        try:
            encode.stdin.close()
        except OSError:
            pass
        encode.wait()
        vsr.close()
    if decode.returncode or encode.returncode or not frames:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"RTX upscaling failed after {frames} frames")
    part.replace(dst)
    return dst
