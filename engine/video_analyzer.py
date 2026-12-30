"""Analyze a reference video (probe metadata + extract keyframes) and map it onto saved avatars."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from engine import writer


def _ffbin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    try:
        from engine.timeline import _ffmpeg_bin
        if name == "ffmpeg":
            return _ffmpeg_bin()
    except Exception:
        pass
    return name


def probe_video(path: Path) -> dict[str, Any]:
    """Return duration_sec, width, height, fps, aspect, has_audio via ffprobe."""
    cmd = [
        _ffbin("ffprobe"), "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    w = int(vstream.get("width") or 720)
    h = int(vstream.get("height") or 1280)
    dur = round(float((data.get("format") or {}).get("duration") or 5.0), 2)
    rate_raw = str(vstream.get("r_frame_rate") or "24/1")
    try:
        num, den = (float(x) for x in rate_raw.split("/", 1))
        fps = round(num / den, 2) if den else 24.0
    except Exception:
        fps = 24.0
    ratio = w / max(h, 1)
    aspect = "1:1" if 0.85 <= ratio <= 1.18 else ("16:9" if ratio > 1.18 else "9:16")
    return {"duration_sec": dur, "width": w, "height": h, "fps": fps, "aspect": aspect, "has_audio": has_audio}


def extract_keyframes(path: Path, max_frames: int = 6) -> list[tuple[float, bytes]]:
    """Extract up to max_frames evenly spaced JPEG frames (<=768px) from path."""
    info = probe_video(path)
    dur = max(0.5, float(info["duration_sec"]))
    count = max(1, min(int(max_frames), 8))
    times = [round(dur * (i + 0.5) / count, 2) for i in range(count)]
    ffmpeg = _ffbin("ffmpeg")
    out: list[tuple[float, bytes]] = []
    with tempfile.TemporaryDirectory(prefix="mf_vprobe_") as tmp:
        for idx, ts in enumerate(times):
            jpg = Path(tmp) / f"f_{idx:02d}.jpg"
            cmd = [
                ffmpeg, "-y", "-ss", str(ts), "-i", str(path),
                "-frames:v", "1", "-vf", "scale='min(768,iw)':'min(768,ih)':force_original_aspect_ratio=decrease",
                "-q:v", "4", str(jpg),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if jpg.is_file() and jpg.stat().st_size > 0:
                out.append((ts, jpg.read_bytes()))
    return out


_ANALYZE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "style": {"type": "string"},
        "combined_prompt": {"type": "string"},
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number"},
                    "duration_sec": {"type": "number"},
                    "prompt": {"type": "string"},
                    "camera": {"type": "string"},
                    "characters": {"type": "array", "items": {"type": "string"}},
                    "recommended_model": {"type": "string"},
                },
                "required": ["start_sec", "duration_sec", "prompt", "camera", "characters", "recommended_model"],
            },
        },
    },
    "required": ["summary", "style", "combined_prompt", "shots"],
}


def analyze_reference_video(
    video_path: Path,
    *,
    personas: list[dict[str, Any]],
    writer_model: str | None = None,
    instruction: str = "",
) -> dict[str, Any]:
    """Probe video, extract keyframes, and ask writer_model to map shots onto selected avatars."""
    meta = probe_video(video_path)
    frames = extract_keyframes(video_path, max_frames=6)
    cast_lines = []
    for p in personas:
        bits = [p.get("traits") or "", p.get("body_preset") or "", p.get("marks") or ""]
        desc = ", ".join(b.strip() for b in bits if b and b.strip() and b.lower() != "editorial neutral")
        cast_lines.append(f"- {p['name']}" + (f" ({desc})" if desc else ""))
    cast_block = "\n".join(cast_lines) or "- (no saved characters selected)"
    names = [p["name"] for p in personas if p.get("name")]

    fallback_prompt = (
        f"{', '.join(names) + ' ' if names else ''}recreating the reference video motion and framing"
        + (f". {instruction.strip()}" if instruction.strip() else "")
    ).strip()
    result: dict[str, Any] = {
        **meta,
        "summary": f"Reference clip ({meta['duration_sec']}s, {meta['aspect']}, {'with audio' if meta['has_audio'] else 'silent'}).",
        "style": "Cinematic",
        "combined_prompt": fallback_prompt,
        "shots": [
            {
                "start_sec": 0.0,
                "duration_sec": min(5.0, max(1.0, float(meta["duration_sec"]))),
                "prompt": fallback_prompt,
                "camera": "Matches reference framing",
                "characters": names,
                "recommended_model": "wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M",
            }
        ],
        "keyframes_analyzed": len(frames),
        "model_used": writer_model or "metadata-fallback",
    }
    if not writer_model or not frames:
        return result

    sys_prompt = (
        "You are a film director analyzing keyframes from a reference video to recreate it with specific saved avatars.\n"
        "Describe exact pose, framing, camera move, lighting, and action per shot, replacing the people in the video with the selected avatars by name.\n"
        "For recommended_model pick from: 'PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned' (18+ video with sound), "
        "'wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M' (fast 4-step I2V + LoRAs), or 'ltx-2.5' (action/cinematic)."
    )
    user_prompt = (
        f"Video metadata: {meta['duration_sec']}s, {meta['width']}x{meta['height']} ({meta['aspect']}), has_audio={meta['has_audio']}.\n"
        f"Selected avatars to place in the recreation:\n{cast_block}\n"
        + (f"User direction: {instruction.strip()}\n" if instruction.strip() else "")
        + "Break this clip into 1 to 4 clear shots and also write one combined_prompt for a single-clip recreation."
    )
    try:
        parsed = writer._ask(writer_model, sys_prompt, user_prompt, _ANALYZE_SCHEMA, 900, files=[jpg for _, jpg in frames])
        if isinstance(parsed, dict) and parsed.get("combined_prompt"):
            result.update({
                "summary": str(parsed.get("summary") or result["summary"]),
                "style": str(parsed.get("style") or "Cinematic"),
                "combined_prompt": str(parsed.get("combined_prompt") or fallback_prompt),
                "shots": parsed.get("shots") if isinstance(parsed.get("shots"), list) and parsed.get("shots") else result["shots"],
            })
    except Exception as exc:
        result["note"] = f"Used metadata fallback ({exc})"
    return result
