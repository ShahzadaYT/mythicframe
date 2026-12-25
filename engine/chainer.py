"""Native long-video character swap & auto-chaining engine (stdlib + FFmpeg).

Clean-room Apache-2.0 implementation of overlap-context chunk chaining
(default 158-frame ~6.5s chunks with 22-frame overlap @ 24fps) to run
character swaps of arbitrary length within a 16 GB VRAM budget.

Includes automatic fixes for the two known chaining artifacts:
1. Color-Drift Lock: anchors chunk luma/exposure back to Chunk 0 via signalstats.
2. Seam Micro-Blend: optional 4-frame xfade cross-blend across trimmed joins.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable

from engine.backends.ffmpeg_local import build_contact_sheet

DEFAULT_FPS = 24
DEFAULT_CHUNK_FRAMES = 158
DEFAULT_OVERLAP_FRAMES = 22
DEFAULT_MIN_TAIL_FRAMES = 72
DEFAULT_SEAM_BLEND_FRAMES = 4

SWAP_PROMPT_SECTIONS = (
    ("source_subject", "Source Subject"),
    ("target_character", "Target Character"),
    ("motion_action", "Motion & Action"),
    ("keep_unchanged", "Keep Unchanged"),
    ("exclude_original", "Exclude Original Details"),
    ("environment_lighting", "Environment & Lighting"),
)


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start_frame: int
    end_frame: int
    overlap_in: int

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def new_frames(self) -> int:
        return self.frame_count - self.overlap_in

    def to_dict(self) -> dict[str, int]:
        return {
            "index": self.index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frame_count": self.frame_count,
            "overlap_in": self.overlap_in,
            "new_frames": self.new_frames,
        }


def compile_swap_prompt(sections: dict[str, Any] | None) -> str:
    """Compile the timestamp-free 6-section prompt shared across every chained chunk."""
    if not sections:
        return ""
    lines: list[str] = []
    for key, label in SWAP_PROMPT_SECTIONS:
        raw = str(sections.get(key, "") or "").strip()
        if raw:
            lines.append(f"{label}: {raw}")
    return "\n".join(lines)


def plan_chunks(
    total_frames: int,
    *,
    fps: int = DEFAULT_FPS,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
    min_tail_frames: int = DEFAULT_MIN_TAIL_FRAMES,
) -> dict[str, Any]:
    """Compute sequential frame-range chunks with overlap context and short-tail skipping."""
    total = max(0, int(total_frames))
    fps_val = max(1, int(fps))
    c_frames = int(chunk_frames)
    o_frames = int(overlap_frames)
    m_tail = max(0, int(min_tail_frames))

    if c_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    if o_frames < 0 or o_frames >= c_frames:
        raise ValueError("overlap_frames must satisfy 0 <= overlap_frames < chunk_frames")

    if total == 0:
        return {
            "fps": fps_val,
            "total_frames": 0,
            "chunk_frames": c_frames,
            "overlap_frames": o_frames,
            "min_tail_frames": m_tail,
            "skipped_tail_frames": 0,
            "chunks": [],
        }

    if total <= c_frames:
        return {
            "fps": fps_val,
            "total_frames": total,
            "chunk_frames": c_frames,
            "overlap_frames": o_frames,
            "min_tail_frames": m_tail,
            "skipped_tail_frames": 0,
            "chunks": [ChunkPlan(0, 0, total, 0).to_dict()],
        }

    step = c_frames - o_frames
    chunks: list[ChunkPlan] = []
    skipped_tail = 0
    start = 0
    idx = 0

    while start < total:
        overlap_in = 0 if idx == 0 else o_frames
        end = min(total, start + c_frames)
        new_frames = (end - start) - overlap_in
        if idx > 0 and end == total and new_frames < m_tail:
            skipped_tail = max(0, new_frames)
            break
        if new_frames <= 0:
            break
        chunks.append(ChunkPlan(idx, start, end, overlap_in))
        if end == total:
            break
        start += step
        idx += 1

    return {
        "fps": fps_val,
        "total_frames": total,
        "chunk_frames": c_frames,
        "overlap_frames": o_frames,
        "min_tail_frames": m_tail,
        "skipped_tail_frames": skipped_tail,
        "chunks": [c.to_dict() for c in chunks],
    }


def _require_tool(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"{name} is required on PATH for character swap chaining")
    return exe


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return float(DEFAULT_FPS)
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0:
                return num / den
        except ValueError:
            pass
    try:
        val = float(rate_str)
        return val if val > 0 else float(DEFAULT_FPS)
    except ValueError:
        return float(DEFAULT_FPS)


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read width, height, fps, duration_sec, total_frames, and audio presence via ffprobe."""
    ffprobe = _require_tool("ffprobe")
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {p.name}: {res.stderr[-300:]}")

    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vstream:
        raise ValueError(f"No video stream found in {p.name}")

    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    fps = _parse_fps(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate"))
    duration_sec = float(vstream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        total_frames = int(nb_frames_raw)
    else:
        total_frames = max(0, int(round(duration_sec * fps)))

    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_sec": round(duration_sec, 3),
        "total_frames": total_frames,
        "has_audio": astream is not None,
    }


def generate_sample_source_video(
    out_path: Path,
    *,
    duration_sec: float = 14.0,
    width: int = 640,
    height: int = 360,
    fps: int = DEFAULT_FPS,
) -> Path:
    """Create a real H.264/AAC multi-chunk sample source clip for iGPU testing and CI."""
    ffmpeg = _require_tool("ffmpeg")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = max(160, (int(width) // 2) * 2)
    h = max(120, (int(height) // 2) * 2)
    dur = max(1.0, float(duration_sec))
    fps_val = max(1, int(fps))

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={w}x{h}:rate={fps_val}:duration={dur:.3f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=261.63:sample_rate=48000:duration={dur:.3f}",
        "-af",
        "volume=0.06",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps_val),
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Sample clip render failed: {res.stderr[-400:]}")
    return out


def normalize_source_video(src_path: Path, out_path: Path, *, fps: int = DEFAULT_FPS) -> Path:
    """Normalize source video to constant fps, even dimensions, H.264 yuv420p + AAC audio."""
    ffmpeg = _require_tool("ffmpeg")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps_val = max(1, int(fps))

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_path),
        "-vf",
        f"fps={fps_val},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "20",
        "-r",
        str(fps_val),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(out),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Source normalization failed: {res.stderr[-400:]}")
    return out


def _measure_luma_yavg(video_path: Path) -> float | None:
    """Measure average luma (YAVG 0..255) on a sampled midpoint frame using signalstats."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not Path(video_path).is_file():
        return None
    try:
        info = probe_video(Path(video_path))
        mid_sec = max(0.0, info["duration_sec"] * 0.5)
    except Exception:
        mid_sec = 0.0

    cmd = [
        ffmpeg,
        "-v",
        "info",
        "-ss",
        f"{mid_sec:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        "signalstats,metadata=print",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=15)
    except Exception:
        return None
    m = re.search(r"lavfi\.signalstats\.YAVG=([0-9]+(?:\.[0-9]+)?)", res.stderr or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _extract_frame_range(src_path: Path, out_path: Path, start_frame: int, end_frame: int, fps: int) -> None:
    ffmpeg = _require_tool("ffmpeg")
    vf = f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS,format=yuv420p"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_path),
        "-vf",
        vf,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-r",
        str(fps),
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"Chunk extract failed [{start_frame}:{end_frame}]: {res.stderr[-350:]}")


def _extract_tail_context(prev_swapped: Path, context_mp4: Path, context_png: Path, overlap_frames: int, fps: int) -> None:
    """Extract the last overlap_frames of the previous swapped chunk for temporal handoff."""
    info = probe_video(prev_swapped)
    total = info["total_frames"]
    start = max(0, total - max(1, overlap_frames))
    _extract_frame_range(prev_swapped, context_mp4, start, total, fps)

    ffmpeg = _require_tool("ffmpeg")
    last_idx = max(0, total - 1)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(prev_swapped),
        "-vf",
        f"select=eq(n\\,{last_idx})",
        "-frames:v",
        "1",
        str(context_png),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _render_chunk_ffmpeg_local(
    chunk_src: Path,
    chunk_out: Path,
    *,
    character_sheet: Path | None,
    chunk_index: int,
    compiled_prompt: str,
    fps: int,
) -> None:
    """Deterministic iGPU/CPU stand-in swap preserving exact frame count and motion."""
    ffmpeg = _require_tool("ffmpeg")
    seed_hue = (sum(ord(c) for c in (compiled_prompt or "swap")) % 160) + 40
    # Apply a subtle deterministic hue/contrast shift so the swapped output is visibly distinct.
    base_vf = f"hue=h={seed_hue}:s=1.08,eq=contrast=1.04:brightness=0.01,format=yuv420p"

    if character_sheet and character_sheet.is_file():
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(chunk_src),
            "-i",
            str(character_sheet),
            "-filter_complex",
            (
                f"[0:v]{base_vf}[base];"
                "[1:v]scale=72:72:force_original_aspect_ratio=decrease[ref];"
                "[base][ref]overlay=W-w-12:12:format=auto,format=yuv420p[out]"
            ),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-r",
            str(fps),
            str(chunk_out),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(chunk_src),
            "-vf",
            base_vf,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-r",
            str(fps),
            str(chunk_out),
        ]

    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not chunk_out.is_file():
        raise RuntimeError(f"Chunk {chunk_index} swap render failed: {res.stderr[-350:]}")


def _trim_and_anchor_chunk(
    swapped_path: Path,
    out_path: Path,
    *,
    overlap_in: int,
    fps: int,
    brightness_delta: float,
) -> float:
    """Trim overlap prefix and apply optional Chunk-0 luma anchor; returns actual duration."""
    ffmpeg = _require_tool("ffmpeg")
    filters: list[str] = []
    if overlap_in > 0:
        filters.append(f"trim=start_frame={overlap_in},setpts=PTS-STARTPTS")
    if abs(brightness_delta) > 0.002:
        filters.append(f"eq=brightness={brightness_delta:.4f}")
    filters.append("format=yuv420p")

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(swapped_path),
        "-vf",
        ",".join(filters),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-r",
        str(fps),
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"Chunk trim failed: {res.stderr[-350:]}")
    return probe_video(out_path)["duration_sec"]


def _stitch_chunks(
    trimmed_paths: list[Path],
    trimmed_durations: list[float],
    joined_video: Path,
    *,
    seam_blend_frames: int,
    fps: int,
) -> str:
    """Stitch trimmed chunks using xfade seam micro-blend (with safe concat demuxer fallback)."""
    ffmpeg = _require_tool("ffmpeg")
    if len(trimmed_paths) == 1:
        shutil.copy2(trimmed_paths[0], joined_video)
        return "single"

    blend_sec = max(0.0, float(seam_blend_frames) / max(1, fps))
    can_xfade = blend_sec > 0.01 and all(d > blend_sec * 2.0 for d in trimmed_durations)

    if can_xfade:
        inputs: list[str] = []
        for tp in trimmed_paths:
            inputs.extend(["-i", str(tp)])

        fc_parts: list[str] = []
        prev_label = "0:v"
        running_offset = trimmed_durations[0]
        for i in range(1, len(trimmed_paths)):
            offset = max(0.0, running_offset - blend_sec)
            out_label = f"v{i}"
            fc_parts.append(
                f"[{prev_label}][{i}:v]xfade=transition=fade:duration={blend_sec:.4f}:offset={offset:.4f}[{out_label}]"
            )
            prev_label = out_label
            running_offset = offset + trimmed_durations[i]

        cmd = [
            ffmpeg,
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            f"[{prev_label}]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            str(joined_video),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and joined_video.is_file():
            return "xfade"

    # Safe concat demuxer fallback
    concat_file = joined_video.parent / "concat_list.txt"
    lines = [f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in trimmed_paths]
    concat_file.write_text("\n".join(lines), encoding="utf-8")
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-an",
        "-c:v",
        "copy",
        str(joined_video),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not joined_video.is_file():
        raise RuntimeError(f"Chunk concat failed: {res.stderr[-350:]}")
    return "concat"


def _mux_original_audio(joined_video: Path, norm_source: Path, final_out: Path, has_audio: bool) -> None:
    ffmpeg = _require_tool("ffmpeg")
    if has_audio:
        seconds = probe_video(joined_video)["duration_sec"]
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(joined_video),
            "-i",
            str(norm_source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-af",
            f"apad=whole_dur={seconds},atrim=end={seconds}",  # -shortest would drop the last copied frames
            "-movflags",
            "+faststart",
            str(final_out),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(joined_video),
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(final_out),
        ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not final_out.is_file():
        raise RuntimeError(f"Audio mux failed: {res.stderr[-350:]}")


def run_swap_chain(
    *,
    swap_id: str,
    source_video: Path,
    work_dir: Path,
    character_sheet: Path | None = None,
    prompt_sections: dict[str, Any] | None = None,
    compiled_prompt: str = "",
    backend_name: str = "ffmpeg_local",
    fps: int = DEFAULT_FPS,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
    seam_blend_frames: int = DEFAULT_SEAM_BLEND_FRAMES,
    color_anchor: bool = True,
    min_tail_frames: int = DEFAULT_MIN_TAIL_FRAMES,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run a resumable long-video character swap chain with overlap context, color lock, and seam blend."""
    t0 = time.perf_counter()
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    state_file = wdir / "chain_state.json"

    src = Path(source_video)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")
    sheet_path = Path(character_sheet) if character_sheet else None
    if sheet_path is not None and not sheet_path.is_file():
        sheet_path = None

    final_prompt = compiled_prompt.strip() or compile_swap_prompt(prompt_sections)
    norm_source = wdir / "source_norm.mp4"
    if not norm_source.is_file() or norm_source.stat().st_size == 0:
        normalize_source_video(src, norm_source, fps=fps)

    src_info = probe_video(norm_source)
    plan = plan_chunks(
        src_info["total_frames"],
        fps=fps,
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
        min_tail_frames=min_tail_frames,
    )
    chunks = plan["chunks"]
    if not chunks:
        raise ValueError("Source video is too short to plan any chunks")

    state: dict[str, Any] = {
        "swap_id": swap_id,
        "backend": backend_name,
        "fps": fps,
        "total_chunks": len(chunks),
        "completed_chunks": 0,
        "skipped_tail_frames": plan["skipped_tail_frames"],
        "compiled_prompt": final_prompt,
        "chunks": [],
    }

    reused_chunks = 0
    swapped_paths: list[Path] = []
    context_paths: list[str] = []

    for ch in chunks:
        idx = ch["index"]
        chunk_src = wdir / f"chunk_{idx:03d}_src.mp4"
        chunk_swapped = wdir / f"chunk_{idx:03d}_swapped.mp4"
        ctx_mp4 = wdir / f"chunk_{idx:03d}_context.mp4"
        ctx_png = wdir / f"chunk_{idx:03d}_context_last.png"

        if not chunk_src.is_file() or chunk_src.stat().st_size == 0:
            _extract_frame_range(norm_source, chunk_src, ch["start_frame"], ch["end_frame"], fps)

        if idx > 0 and ch["overlap_in"] > 0:
            if not ctx_mp4.is_file() or ctx_mp4.stat().st_size == 0:
                _extract_tail_context(swapped_paths[idx - 1], ctx_mp4, ctx_png, ch["overlap_in"], fps)
            context_paths.append(str(ctx_mp4))

        if chunk_swapped.is_file() and chunk_swapped.stat().st_size > 0:
            reused_chunks += 1
        else:
            # Backend hook: on iGPU/CPU hosts we run the deterministic FFmpeg swap pipeline;
            # on RTX 4080 Super CUDA hosts, torch_cuda Viggle Remake / MiniMax H3 plugs in here.
            _render_chunk_ffmpeg_local(
                chunk_src,
                chunk_swapped,
                character_sheet=sheet_path,
                chunk_index=idx,
                compiled_prompt=final_prompt,
                fps=fps,
            )

        swapped_paths.append(chunk_swapped)
        state["completed_chunks"] = idx + 1
        state["chunks"].append(
            {
                **ch,
                "src": str(chunk_src),
                "swapped": str(chunk_swapped),
                "context": str(ctx_mp4) if idx > 0 and ch["overlap_in"] > 0 else None,
            }
        )
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if progress_cb:
            progress_cb(idx + 1, len(chunks))

    # Color-Drift Lock (Chunk-0 luma anchor) + overlap trimming
    anchor_yavg = _measure_luma_yavg(swapped_paths[0]) if color_anchor else None
    trimmed_paths: list[Path] = []
    trimmed_durations: list[float] = []
    color_deltas: list[float] = []

    for ch, sp in zip(chunks, swapped_paths):
        idx = ch["index"]
        delta = 0.0
        if color_anchor and idx > 0 and anchor_yavg is not None:
            cur_yavg = _measure_luma_yavg(sp)
            if cur_yavg is not None:
                raw_delta = (anchor_yavg - cur_yavg) / 255.0
                delta = max(-0.08, min(0.08, raw_delta))
        color_deltas.append(round(delta, 4))

        trimmed_path = wdir / f"chunk_{idx:03d}_trimmed.mp4"
        dur = _trim_and_anchor_chunk(
            sp,
            trimmed_path,
            overlap_in=ch["overlap_in"],
            fps=fps,
            brightness_delta=delta,
        )
        trimmed_paths.append(trimmed_path)
        trimmed_durations.append(dur)

    joined_video = wdir / f"{swap_id}_joined.mp4"
    stitch_mode = _stitch_chunks(
        trimmed_paths,
        trimmed_durations,
        joined_video,
        seam_blend_frames=seam_blend_frames,
        fps=fps,
    )

    final_out = wdir / f"{swap_id}_final.mp4"
    _mux_original_audio(joined_video, norm_source, final_out, has_audio=src_info["has_audio"])

    final_info = probe_video(final_out)
    sheet_out = wdir / f"{swap_id}_sheet.png"
    built_sheet = build_contact_sheet(final_out, sheet_out, final_info["duration_sec"])

    render_ms = int((time.perf_counter() - t0) * 1000)
    result = {
        "swap_id": swap_id,
        "status": "done",
        "backend": backend_name,
        "total_chunks": len(chunks),
        "completed_chunks": len(chunks),
        "reused_chunks": reused_chunks,
        "skipped_tail_frames": plan["skipped_tail_frames"],
        "stitch_mode": stitch_mode,
        "color_anchor": color_anchor,
        "color_deltas": color_deltas,
        "context_files": context_paths,
        "output_path": str(final_out),
        "contact_sheet_path": str(built_sheet) if built_sheet else None,
        "duration_sec": final_info["duration_sec"],
        "has_audio": final_info["has_audio"],
        "render_ms": render_ms,
        "state_file": str(state_file),
    }
    state["result"] = result
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return result
