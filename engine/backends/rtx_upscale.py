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


def fitted_sound(wav: Path, duration: float) -> list[str]:
    """Sound options for save_clip: as long as the picture. (-shortest drops the last frames.)"""
    return ["-i", str(wav), "-map", "1:a", "-af", f"apad=whole_dur={duration:.6f},atrim=end={duration:.6f}"]


def save_clip(frames, dst: Path, rate: int, sound: list[str], size: tuple[int, int] | None = None, edit=None) -> Path:
    """Write (N, H, W, 3) floats from 0 to 1 as one clip, enlarged to size on the way, so the picture is compressed only once.
    sound: FFmpeg options for the sound input (number 1) and how to use it."""
    h, w = frames.shape[1:3]
    width, height = size or (w, h)
    sw, sh = _cover(w, h, width, height) if size else (w, h)
    vsr = _engine(sw, sh) if size else None
    encode = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sw}x{sh}", "-r", str(rate), "-i", "-", *sound,
         "-map", "0:v", "-vf", f"crop={width}:{height}", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for i, frame in enumerate(frames):
            pixels = (frame * 255).round().astype("uint8")
            encode.stdin.write((_enlarge(vsr, pixels, edit and (lambda y, i=i: edit(y, i))) if vsr else pixels).tobytes())
    except BrokenPipeError:
        pass  # the encoder stopped; its exit code is checked below
    finally:
        if vsr:
            vsr.close()
    trouble = encode.communicate()[1]
    if encode.returncode:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"Could not save the clip: {trouble.decode(errors='replace')[-300:]}")
    return dst


def clip_info(src: Path) -> tuple[int, int, str]:
    """Width, height and frame rate."""
    w, h, rate = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip().split(",")[:3]
    return int(w), int(h), rate


def encoder(src: Path, dst: Path, rate: str, given: tuple[int, int], size: tuple[int, int]) -> subprocess.Popen:
    """FFmpeg waiting for raw frames of the given size; it crops them to size and copies the sound of src."""
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{given[0]}x{given[1]}", "-r", rate, "-i", "-", "-i", str(src),
         "-map", "0:v", "-map", "1:a?", "-vf", f"crop={size[0]}:{size[1]}", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(dst)],
        stdin=subprocess.PIPE,
    )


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

    w, h, rate = clip_info(src)
    sw, sh = _cover(w, h, width, height)
    vsr = _engine(sw, sh)
    part = dst.with_name(f"{dst.stem}_part{dst.suffix}")
    decode = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    encode = encoder(src, part, rate, (sw, sh), (width, height))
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
