"""Native timeline mastering: cuts, crossfades, color looks, background music mix, -14 LUFS, and FCPXML 1.9."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
from xml.sax.saxutils import escape

EDIT_OPERATIONS: dict[str, dict[str, str]] = {
    "upscale": {
        "label": "2× Upscale",
        "vf": "scale='min(3840,iw*2)':'min(2160,ih*2)':flags=lanczos,unsharp=5:5:0.8:3:3:0.4",
    },
    "fps_boost": {
        "label": "60fps Boost",
        "vf": "fps=60",
    },
    "relight_golden": {
        "label": "Relight · Golden",
        "vf": "colorbalance=rs=0.14:gs=0.05:bs=-0.10,eq=contrast=1.08:brightness=0.03:saturation=1.14",
    },
    "relight_neon": {
        "label": "Relight · Neon",
        "vf": "colorbalance=rs=-0.06:gs=0.04:bs=0.16,eq=contrast=1.16:saturation=1.28",
    },
    "relight_noir": {
        "label": "Relight · Noir",
        "vf": "hue=s=0,eq=contrast=1.30:brightness=-0.04",
    },
    "color_cinematic": {
        "label": "Color · Cinematic",
        "vf": "eq=contrast=1.10:saturation=1.12,curves=vintage",
    },
    "color_warm": {
        "label": "Color · Warm",
        "vf": "colorbalance=rs=0.08:gs=0.02:bs=-0.06,eq=contrast=1.06",
    },
    "stabilize_lufs": {
        "label": "Clean & -14 LUFS",
        "vf": "hqdn3d=1.5:1.5:6:6",
        "af": "loudnorm=I=-14:TP=-1.5:LRA=11",
    },
}

LOOK_FILTERS: dict[str, str] = {
    "none": "",
    "cinematic": "eq=contrast=1.08:saturation=1.12,curves=vintage",
    "noir": "hue=s=0,eq=contrast=1.25",
    "vivid": "eq=saturation=1.30:contrast=1.05",
    "warm_film": "colorbalance=rs=0.08:gs=0.02:bs=-0.06,eq=contrast=1.06",
}


def write_fcpxml(project_name: str, clips: list[dict], out_xml: Path) -> Path:
    """Write a valid FCPXML 1.9 sequence referencing the approved takes."""
    resources = []
    spine_items = []
    offset_sec = 0.0
    for idx, clip in enumerate(clips, start=1):
        rid = f"r{idx}"
        dur = max(0.5, float(clip.get("duration_sec") or 2.0))
        media_uri = Path(clip["media_path"]).resolve().as_uri()
        name = escape(str(clip.get("shot_title") or f"Shot {idx}"))
        resources.append(
            f'    <asset id="{rid}" name="{name}" src="{escape(media_uri)}" duration="{dur:.3f}s" hasVideo="1" hasAudio="1"/>'
        )
        spine_items.append(
            f'            <asset-clip name="{name}" ref="{rid}" offset="{offset_sec:.3f}s" duration="{dur:.3f}s"/>'
        )
        offset_sec += dur

    xml = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<!DOCTYPE fcpxml>',
            '<fcpxml version="1.9">',
            '  <resources>',
            '    <format id="f0" name="FFVideoFormatRateUndefined" frameDuration="1/24s"/>',
            *resources,
            '  </resources>',
            '  <library>',
            f'    <event name="{escape(project_name)}">',
            f'      <project name="{escape(project_name)}">',
            f'        <sequence format="f0" duration="{offset_sec:.3f}s">',
            '          <spine>',
            *spine_items,
            '          </spine>',
            '        </sequence>',
            '      </project>',
            '    </event>',
            '  </library>',
            '</fcpxml>',
            '',
        ]
    )
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")
    return out_xml


def render_project_cut(
    project_name: str,
    approved_takes: list[dict],
    output_mp4: Path,
    *,
    transition: str = "cut",
    transition_sec: float = 0.35,
    look: str = "none",
    normalize_lufs: bool = False,
    music_path: str | None = None,
    music_volume: float = 0.22,
) -> dict:
    """Assemble approved video takes into a mastered H.264/AAC MP4 plus FCPXML 1.9."""
    if not approved_takes:
        raise ValueError("No approved takes found for this project")
    if transition not in ("cut", "crossfade"):
        raise ValueError(f"Unsupported transition: {transition}")
    if look not in LOOK_FILTERS:
        raise ValueError(f"Unsupported look: {look}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to render the cut")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [ffmpeg, "-y"]
    durations: list[float] = []
    for take in approved_takes:
        cmd.extend(["-i", str(Path(take["media_path"]).resolve())])
        durations.append(max(0.5, float(take.get("duration_sec") or 2.0)))

    music_file: Path | None = None
    if music_path:
        cand = Path(music_path).resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Music file not found: {music_path}")
        music_file = cand
        cmd.extend(["-stream_loop", "-1", "-i", str(music_file)])

    n = len(approved_takes)
    filters: list[str] = []
    for i in range(n):
        filters.append(f"[{i}:v]fps=24,format=yuv420p,settb=AVTB,setsar=1[v{i}]")
        filters.append(f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]")

    if transition == "crossfade" and n >= 2:
        t_dur = min(float(transition_sec), min(durations) * 0.45)
        cur_v = "v0"
        cur_a = "a0"
        cur_len = durations[0]
        for i in range(1, n):
            offset = max(0.05, cur_len - t_dur)
            next_v = f"xv{i}"
            next_a = f"xa{i}"
            filters.append(f"[{cur_v}][v{i}]xfade=transition=fade:duration={t_dur:.3f}:offset={offset:.3f}[{next_v}]")
            filters.append(f"[{cur_a}][a{i}]acrossfade=d={t_dur:.3f}:c1=tri:c2=tri[{next_a}]")
            cur_v = next_v
            cur_a = next_a
            cur_len = offset + durations[i]
        out_v = cur_v
        out_a = cur_a
        total_dur = cur_len
    elif n >= 2:
        concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(n))
        filters.append(f"{concat_inputs}concat=n={n}:v=1:a=1[cv][ca]")
        out_v = "cv"
        out_a = "ca"
        total_dur = sum(durations)
    else:
        out_v = "v0"
        out_a = "a0"
        total_dur = durations[0]

    look_expr = LOOK_FILTERS[look]
    if look_expr:
        filters.append(f"[{out_v}]{look_expr}[vout]")
        out_v = "vout"

    if music_file is not None:
        m_idx = n
        vol = max(0.0, min(float(music_volume), 1.5))
        filters.append(
            f"[{m_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{total_dur:.3f},volume={vol:.2f}[bgm]"
        )
        filters.append(f"[{out_a}][bgm]amix=inputs=2:duration=first:dropout_transition=2[amixed]")
        out_a = "amixed"

    if normalize_lufs:
        filters.append(f"[{out_a}]loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
        out_a = "aout"

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            f"[{out_v}]",
            "-map",
            f"[{out_a}]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )

    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not output_mp4.is_file():
        raise RuntimeError(f"Cut render failed: {res.stderr[-500:]}")

    fcpxml_path = output_mp4.with_suffix(".fcpxml")
    write_fcpxml(project_name, approved_takes, fcpxml_path)

    return {
        "cut_path": str(output_mp4),
        "fcpxml_path": str(fcpxml_path),
        "clip_count": n,
        "total_duration_sec": round(total_dur, 3),
        "settings": {
            "transition": transition,
            "transition_sec": round(float(transition_sec), 3),
            "look": look,
            "normalize_lufs": bool(normalize_lufs),
            "music_mixed": music_file is not None,
        },
    }


def process_edit_room_clip(
    input_path: Path,
    output_path: Path,
    operation: str,
) -> dict:
    """Apply a local FFmpeg Editing Room operation (upscale, fps_boost, relight, color look, LUFS)."""
    spec = EDIT_OPERATIONS.get(operation)
    if not spec:
        raise ValueError(f"Unsupported edit operation: {operation}")
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source clip not found: {src}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for Editing Room processing")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _run(include_af: bool) -> subprocess.CompletedProcess:
        cmd = [ffmpeg, "-y", "-i", str(src)]
        vf = spec.get("vf")
        if vf:
            cmd.extend(["-vf", vf])
        af = spec.get("af") if include_af else None
        if af:
            cmd.extend(["-af", af, "-c:a", "aac", "-b:a", "128k"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
        try:
            return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Editing Room '{operation}' timed out after 180s") from exc

    res = _run(include_af=bool(spec.get("af")))
    # Fallback cleanly without audio filter if the clip has no audio stream.
    if res.returncode != 0 and spec.get("af"):
        res = _run(include_af=False)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Editing Room failed: {res.stderr[-400:]}")

    return {
        "operation": operation,
        "label": spec["label"],
        "input_path": str(src),
        "output_path": str(out),
        "render_ms": int((time.perf_counter() - t0) * 1000),
        "bytes": out.stat().st_size,
    }


def process_edit_room_chain(
    input_path: Path,
    output_path: Path,
    operations: list[str],
) -> dict:
    """Apply multiple Editing Room operations in ONE single FFmpeg encode pass."""
    if not operations:
        raise ValueError("operations list cannot be empty")
    vfs: list[str] = []
    afs: list[str] = []
    labels: list[str] = []
    for op in operations:
        spec = EDIT_OPERATIONS.get(op)
        if not spec:
            raise ValueError(f"Unsupported edit operation: {op}")
        labels.append(spec["label"])
        if spec.get("vf"):
            vfs.append(spec["vf"])
        if spec.get("af"):
            afs.append(spec["af"])

    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source clip not found: {src}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for Editing Room processing")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _run(include_af: bool) -> subprocess.CompletedProcess:
        cmd = [ffmpeg, "-y", "-i", str(src)]
        if vfs:
            cmd.extend(["-vf", ",".join(vfs)])
        if include_af and afs:
            cmd.extend(["-af", ",".join(afs), "-c:a", "aac", "-b:a", "128k"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
        try:
            return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Editing Room chain timed out after 180s") from exc

    res = _run(include_af=bool(afs))
    if res.returncode != 0 and afs:
        res = _run(include_af=False)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Editing Room chain failed: {res.stderr[-400:]}")

    return {
        "operations": list(operations),
        "operation": "+".join(operations),
        "labels": labels,
        "label": " → ".join(labels),
        "input_path": str(src),
        "output_path": str(out),
        "render_ms": int((time.perf_counter() - t0) * 1000),
        "bytes": out.stat().st_size,
    }


def hires_upscale_media(src: Path, dst: Path, target_w: int, target_h: int) -> Path:
    """Detail-preserving FFmpeg Lanczos + unsharp finishing upscale for images and videos."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH for hi-res upscale")
    tw = max(2, (int(target_w) // 2) * 2)
    th = max(2, (int(target_h) // 2) * 2)
    vf = f"scale={tw}:{th}:flags=lanczos+accurate_rnd+full_chroma_int,unsharp=5:5:0.75:5:5:0.0"
    is_image = src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", vf]
    if is_image:
        cmd.extend(["-frames:v", "1", str(dst)])
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(dst),
            ]
        )
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
    if res.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"Hi-res upscale failed: {res.stderr[-300:]}")
    return dst
