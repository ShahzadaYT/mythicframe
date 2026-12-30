"""Native timeline mastering: cuts, crossfades, color looks, background music mix, -14 LUFS, and FCPXML 1.9."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
from xml.sax.saxutils import escape

# Short side in pixels; these run before the FFmpeg looks in a chain.
RTX_OPERATIONS = {"rtx_1080p": 1080, "rtx_4k": 2160}

# A mild film curve. FFmpeg's "vintage" preset, used before, turned dark scenes purple.
_CINEMATIC = "eq=saturation=1.06,curves=all='0/0 0.25/0.22 0.75/0.79 1/1',colorbalance=rs=-0.02:bs=0.02:rh=0.04:bh=-0.04"

EDIT_TIMEOUT_SEC = 900  # 60fps works on one processor core: about 6 s for each second of 720p, 14 s at 1080p

EDIT_OPERATIONS: dict[str, dict[str, str]] = {
    "rtx_1080p": {"label": "RTX Upscale · 1080p"},
    "rtx_4k": {"label": "RTX Upscale · 4K"},
    "upscale": {
        "label": "2× Upscale",
        "vf": "scale='min(3840,iw*2)':'min(2160,ih*2)':flags=lanczos,unsharp=5:5:0.8:3:3:0.4",
    },
    "fps_boost": {
        "label": "60fps Boost",
        # Draws the in-between pictures from the movement; plain fps=60 only repeats frames.
        "vf": "tpad=stop=2:stop_mode=clone,minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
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
        "vf": _CINEMATIC,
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
    "cinematic": _CINEMATIC,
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
            f'    <asset id="{rid}" name="{name}" src="{escape(media_uri)}" duration="{dur:.3f}s" hasVideo="1" hasAudio="{int(clip.get("has_audio", True))}"/>'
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

    from engine.chainer import probe_video

    cmd: list[str] = [ffmpeg, "-y"]
    clips: list[dict] = []
    for take in approved_takes:
        path = Path(take["media_path"]).resolve()
        info = probe_video(path)
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            info["duration_sec"] = 2.0
            cmd.extend(["-loop", "1", "-t", "2"])
        cmd.extend(["-i", str(path)])
        # Models round clip lengths to their own frame grid, so trust the file, not the planned length.
        real = info["duration_sec"] or float(take.get("duration_sec") or 2.0)
        clips.append({**take, "duration_sec": real, "has_audio": info["has_audio"], "size": (info["width"], info["height"])})
    durations = [c["duration_sec"] for c in clips]
    width, height = (n // 2 * 2 for n in max((c["size"] for c in clips), key=lambda s: s[0] * s[1]))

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
        fit = "" if clips[i]["size"] == (width, height) else (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        )
        filters.append(f"[{i}:v]{fit}fps=24,format=yuv420p,settb=AVTB,setsar=1[v{i}]")
        # Silent clips (Wan, photos) get silence, and every sound track is made exactly as long as its picture.
        source = f"[{i}:a]" if clips[i]["has_audio"] else "anullsrc=r=48000:cl=stereo,"
        filters.append(f"{source}aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=0:{durations[i]:.3f},asetpts=PTS-STARTPTS[a{i}]")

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
            "-crf",
            "16",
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
    write_fcpxml(project_name, clips, fcpxml_path)

    return {
        "cut_path": str(output_mp4),
        "fcpxml_path": str(fcpxml_path),
        "clip_count": n,
        "total_duration_sec": round(total_dur, 3),
        "clip_durations": durations,
        "settings": {
            "transition": transition,
            "transition_sec": round(float(transition_sec), 3),
            "look": look,
            "normalize_lufs": bool(normalize_lufs),
            "music_mixed": music_file is not None,
        },
    }


def rtx_upscale_clip(src: Path, out: Path, short_side: int) -> Path:
    """Enlarge a clip with RTX Video Super Resolution so its short side has the given size. Nearly 16:9 becomes exactly 16:9."""
    from engine.backends import rtx_upscale

    if not src.is_file():
        raise FileNotFoundError(f"Source clip not found: {src}")
    if not rtx_upscale.available():
        raise RuntimeError("RTX upscaling needs an NVIDIA RTX card and NVIDIA's library. Close MythicFrame and run setup.ps1 to add it.")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip().split(",")
    w, h = int(probe[0]), int(probe[1])
    if min(w, h) >= short_side:
        raise ValueError(f"This clip is already {w}x{h}, so there is nothing to enlarge")
    ratio = max(w, h) / min(w, h)
    if abs(ratio * 9 / 16 - 1) < 0.03:  # models make 1280x704; players and YouTube expect exactly 16:9
        ratio = 16 / 9
    long_side = round(short_side * ratio / 2) * 2
    out.parent.mkdir(parents=True, exist_ok=True)
    return rtx_upscale.upscale(src, out, *((long_side, short_side) if w >= h else (short_side, long_side)))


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
                "-crf",
                "16",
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
            return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Editing Room '{operation}' timed out after 15 minutes") from exc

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


ZERO_AI_OPERATIONS = frozenset({"trim", "speed", "reverse", "reframe", "mux_audio", "grab_frame"})


def _atempo_chain(speed: float) -> str:
    """Build valid FFmpeg atempo filter chain (each stage within [0.5, 2.0])."""
    parts: list[str] = []
    rem = speed
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.4f}")
    return ",".join(parts)


def process_zero_ai_edit(
    input_path: Path,
    output_path: Path,
    operation: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run zero-AI FFmpeg editing tools (trim, speed, reverse, reframe, mux_audio, grab_frame) with 0 VRAM."""
    if operation not in ZERO_AI_OPERATIONS:
        raise ValueError(f"Unsupported zero-AI operation: {operation}")
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source clip not found: {src}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for Editing Room processing")

    p = params or {}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if operation == "grab_frame":
        at_sec = max(0.0, float(p.get("at_sec") or 0.0))
        cmd = [ffmpeg, "-y", "-ss", f"{at_sec:.3f}", "-i", str(src), "-vframes", "1", str(out)]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=120)
        if res.returncode != 0 or not out.is_file():
            raise RuntimeError(f"Grab frame failed: {res.stderr[-400:]}")
        return {
            "operation": operation,
            "label": "Grab Still Frame",
            "input_path": str(src),
            "output_path": str(out),
            "render_ms": int((time.perf_counter() - t0) * 1000),
            "bytes": out.stat().st_size,
            "is_image": True,
        }

    if operation == "mux_audio":
        audio_raw = str(p.get("audio_path") or "").strip()
        audio = Path(audio_raw) if audio_raw else None
        if not audio or not audio.is_file():
            raise ValueError("Upload or choose an audio file first")
        replace_audio = bool(p.get("replace_audio", True))
        if replace_audio:
            cmd = [ffmpeg, "-y", "-i", str(src), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)
        else:
            cmd = [ffmpeg, "-y", "-i", str(src), "-i", str(audio), "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=shortest[a]", "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)
            if res.returncode != 0:
                cmd = [ffmpeg, "-y", "-i", str(src), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)
        if res.returncode != 0 or not out.is_file():
            raise RuntimeError(f"Audio mux failed: {res.stderr[-400:]}")
        return {
            "operation": operation,
            "label": "Attach Audio",
            "input_path": str(src),
            "output_path": str(out),
            "render_ms": int((time.perf_counter() - t0) * 1000),
            "bytes": out.stat().st_size,
        }

    def _run_encode(vf: str | None, af: str | None, *, ss: float | None = None, to: float | None = None) -> subprocess.CompletedProcess:
        cmd = [ffmpeg, "-y"]
        if ss is not None and ss > 0:
            cmd.extend(["-ss", f"{ss:.3f}"])
        if to is not None and to > (ss or 0.0):
            cmd.extend(["-to", f"{to:.3f}"])
        cmd.extend(["-i", str(src)])
        if vf:
            cmd.extend(["-vf", vf])
        if af:
            cmd.extend(["-af", af, "-c:a", "aac", "-b:a", "128k"])
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)

    vf: str | None = None
    af: str | None = None
    ss: float | None = None
    to: float | None = None
    label = operation

    if operation == "trim":
        ss = max(0.0, float(p.get("start_sec") or 0.0))
        raw_end = p.get("end_sec")
        to = float(raw_end) if raw_end not in (None, "") else None
        if to is not None and to <= ss:
            raise ValueError("End time must be greater than Start time")
        label = "Trim Clip"
    elif operation == "speed":
        spd = max(0.25, min(4.0, float(p.get("speed") or 1.0)))
        vf = f"setpts=PTS/{spd:.4f}"
        af = _atempo_chain(spd)
        label = f"Speed {spd:g}x"
    elif operation == "reverse":
        vf = "reverse"
        af = "areverse"
        label = "Reverse Clip"
    elif operation == "reframe":
        aspect = str(p.get("aspect") or "9:16")
        w, h = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}.get(aspect, (1080, 1920))
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
        label = f"Reframe {aspect}"

    res = _run_encode(vf, af, ss=ss, to=to)
    if res.returncode != 0 and af:
        res = _run_encode(vf, None, ss=ss, to=to)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Zero-AI edit '{operation}' failed: {res.stderr[-400:]}")

    return {
        "operation": operation,
        "label": label,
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
            vfs.insert(0 if op == "fps_boost" else len(vfs), spec["vf"])  # new frames first: far faster before enlarging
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
                "-crf",
                "16",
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
            return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=EDIT_TIMEOUT_SEC)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Editing Room chain timed out after 15 minutes") from exc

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


def hires_upscale_media(src: Path, dst: Path, target_w: int, target_h: int, edit=None) -> Path:
    """Detail-preserving upscale: uses optional Real-ESRGAN neural upscaler for images, else FFmpeg Lanczos + unsharp."""
    tw = max(2, (int(target_w) // 2) * 2)
    th = max(2, (int(target_h) // 2) * 2)
    is_image = src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    dst.parent.mkdir(parents=True, exist_ok=True)

    work_src = src
    neural_tmp: Path | None = None
    esrgan = shutil.which("realesrgan-ncnn-vulkan")
    if is_image and esrgan:
        try:
            neural_tmp = dst.with_name(f"{dst.stem}_esrgan.png")
            r_esr = subprocess.run(
                [esrgan, "-i", str(src), "-o", str(neural_tmp), "-s", "2"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )
            if r_esr.returncode == 0 and neural_tmp.is_file():
                work_src = neural_tmp
        except (OSError, subprocess.SubprocessError):
            pass

    from engine.backends import rtx_upscale

    if neural_tmp is None and rtx_upscale.available():
        try:
            return rtx_upscale.upscale(src, dst, tw, th, edit)
        except Exception:  # more than 4x, or the card is busy: the plain resize below always works
            pass

    ff = shutil.which("ffmpeg")
    if not ff:
        if neural_tmp and neural_tmp.is_file():
            shutil.move(str(neural_tmp), str(dst))
            return dst
        raise RuntimeError("ffmpeg not found on PATH for hi-res upscale")

    vf = f"scale={tw}:{th}:force_original_aspect_ratio=increase:force_divisible_by=2:flags=lanczos+accurate_rnd+full_chroma_int,crop={tw}:{th},unsharp=5:5:0.75:5:5:0.0"
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(work_src), "-vf", vf]
    if is_image:
        cmd.extend(["-frames:v", "1", str(dst)])
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                "16",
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
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
        if res.returncode != 0 or not dst.is_file():
            raise RuntimeError(f"Hi-res upscale failed: {res.stderr[-300:]}")
        return dst
    finally:
        if neural_tmp and neural_tmp.is_file():
            try:
                neural_tmp.unlink()
            except OSError:
                pass


def generate_poster_webp(video_path: Path, poster_path: Path, width: int = 480) -> Path | None:
    """Extract a lightweight WebP poster frame (falling back to JPEG if libwebp is unavailable)."""
    ff = shutil.which("ffmpeg")
    if not ff or not video_path.is_file():
        return None
    poster_path.parent.mkdir(parents=True, exist_ok=True)
    for target in (poster_path, poster_path.with_suffix(".jpg")):
        cmd = [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "0.1",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={int(width)}:-2",
        ]
        if target.suffix.lower() == ".webp":
            cmd.extend(["-quality", "78"])
        else:
            cmd.extend(["-q:v", "5"])
        cmd.append(str(target))
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=20)
            if res.returncode == 0 and target.is_file() and target.stat().st_size > 0:
                return target
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _extract_rgb32(media_path: Path) -> bytes:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH for QC consistency scoring")
    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-frames:v",
        "1",
        "-vf",
        "scale=32:32",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    if res.returncode != 0 or len(res.stdout) < 32 * 32 * 3:
        raise RuntimeError(f"Could not extract frame from {media_path.name}")
    return res.stdout[: 32 * 32 * 3]


def score_reference_consistency(take_media: Path, ref_media: Path) -> dict[str, object]:
    """Fast local reference-consistency QC score (0–100) using 32×32 RGB L1 similarity."""
    if not take_media.is_file():
        raise FileNotFoundError(f"Take media not found: {take_media}")
    if not ref_media.is_file():
        raise FileNotFoundError(f"Reference media not found: {ref_media}")
    a = _extract_rgb32(take_media)
    b = _extract_rgb32(ref_media)
    mad = sum(abs(x - y) for x, y in zip(a, b)) / (len(a) * 255.0)
    score = int(round(max(0.0, min(100.0, (1.0 - mad) * 100.0))))
    verdict = "pass" if score >= 75 else ("review" if score >= 50 else "drift")
    return {
        "score": score,
        "verdict": verdict,
        "take_path": str(take_media),
        "ref_path": str(ref_media),
        "method": "rgb32-l1-local",
    }
