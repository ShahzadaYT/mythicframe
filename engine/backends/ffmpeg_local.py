"""Local FFmpeg backend: real H.264/AAC MP4 + 4x3 QC contact sheets on any iGPU/CPU PC."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult


def build_contact_sheet(video_path: Path, sheet_path: Path, duration_sec: float) -> Path | None:
    """Generate a real 4x3 QC contact sheet PNG from a video using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    # Pick 12 evenly spaced frames across the clip duration.
    fps_val = 12.0 / max(duration_sec, 0.5)
    vf = f"fps={fps_val:.4f},scale=320:-1,tile=4x3:padding=4:margin=4:color=0x161618"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        vf,
        str(sheet_path),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None
    if res.returncode != 0 or not sheet_path.is_file():
        return None
    return sheet_path


class FfmpegLocalBackend(EngineBackend):
    """Deterministic local media backend for iGPU/CPU development, UI testing, and CI."""

    name = "ffmpeg_local"
    kind = "cpu"
    license = "Apache-2.0"
    required_vram_mib = 0

    def probe(self) -> dict:
        ffmpeg = shutil.which("ffmpeg")
        return {
            "name": self.name,
            "kind": self.kind,
            "license": self.license,
            "available": bool(ffmpeg),
            "reason": "ffmpeg ready" if ffmpeg else "ffmpeg not found on PATH",
            "binary": ffmpeg,
        }

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> GenerationResult:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required for ffmpeg_local backend")

        output_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb(0.15)

        width = max(160, (req.width // 2) * 2)
        height = max(120, (req.height // 2) * 2)
        duration = max(0.5, min(float(req.duration_sec), 30.0))

        # Seed-derived tone variation so different seeds produce visually distinct clips/stills.
        freq_hz = 220 + (abs(req.seed) % 330)
        hue_deg = abs(req.seed * 67) % 360
        bright = ((abs(req.seed) % 5) - 2) * 0.04
        contrast = 0.92 + (abs(req.seed) % 4) * 0.08

        if req.task == "t2i":
            media_path = output_dir / f"{req.job_id}.png"
            vf = f"hue=h={hue_deg},eq=brightness={bright:.2f}:contrast={contrast:.2f},scale={width}:{height}"
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate=1:duration=1",
                "-vf",
                vf,
                "-frames:v",
                "1",
                str(media_path),
            ]
            try:
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("ffmpeg render timed out after 180s") from exc
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg still render failed: {res.stderr[-400:]}")
            sheet_path = None
            out_dur = 0.0
        else:
            media_path = output_dir / f"{req.job_id}.mp4"
            vf = f"hue=h={hue_deg},format=yuv420p"
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate={req.fps}:duration={duration:.2f}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration:.2f}",
                "-vf",
                vf,
                "-af",
                "volume=0.08",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(media_path),
            ]
            try:
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("ffmpeg render timed out after 180s") from exc
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg video render failed: {res.stderr[-400:]}")
            if progress_cb:
                progress_cb(0.8)
            sheet_path = build_contact_sheet(media_path, output_dir / f"{req.job_id}_sheet.png", duration)
            out_dur = duration

        if progress_cb:
            progress_cb(1.0)
        render_ms = int((time.perf_counter() - t0) * 1000)

        return GenerationResult(
            backend=self.name,
            media_path=media_path,
            contact_sheet_path=sheet_path,
            duration_sec=out_dur,
            render_ms=render_ms,
            provenance={
                "backend": self.name,
                "mode": "igpu-cpu-synthetic",
                "task": req.task,
                "width": width,
                "height": height,
                "fps": req.fps,
                "steps": req.steps,
                "seed": req.seed,
                "prompt": req.prompt,
                "model_path": req.model_path,
            },
        )
