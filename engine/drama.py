"""Standalone Short Drama Studio engine: 9:16 beat planner, shot/reverse-shot framing, SRT & caption export.

Pure stdlib Python + local FFmpeg (Apache-2.0). Zero third-party deps required.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from engine.timeline import render_project_cut

SAMPLE_THRILLER_SCRIPT = (
    "Maya [whisper]: Don't turn around, Kai. He knows we took the ledger.\n"
    "Kai [tense]: That's impossible. Only two people had the vault code.\n"
    "Maya [sharp]: Exactly. And your phone just lit up with his name.\n"
    "Kai [shocked]: Wait—I can explain everything before the elevator opens.\n"
    "Maya [cold]: Too late. Look behind you."
)

VOICE_PROFILES: list[dict[str, str]] = [
    {"id": "female-warm", "label": "Woman, warm", "sound": "in a warm, calm female voice"},
    {"id": "female-sharp", "label": "Woman, sharp", "sound": "in a cool, sharp female voice"},
    {"id": "male-deep", "label": "Man, deep", "sound": "in a deep, steady male voice"},
    {"id": "male-tense", "label": "Man, tense", "sound": "in a tense, low male voice"},
    {"id": "narrator-noir", "label": "Storyteller", "sound": "in a slow, husky storyteller voice"},
]

_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _'-]{0,28})(?:\s*\[([^\]]+)\])?\s*:\s*(.+?)\s*$")


def _slug(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return clean or "episode"


def _estimate_duration(dialogue: str) -> float:
    words = len([w for w in dialogue.split() if w.strip()])
    if words == 0:
        return 3.0
    return max(2.5, min(7.0, round(words / 2.4 + 1.0, 1)))


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def plan_drama_beats(
    script: str,
    *,
    cast: list[dict[str, Any]] | None = None,
    location: str = "",
    style: str = "Cinematic Vertical Drama",
    max_clips: int | None = None,
) -> list[dict[str, Any]]:
    """Split a micro-drama script into 9:16 Shot/Reverse-Shot beats (1 speaker per shot)."""
    raw_lines = [ln.strip() for ln in (script or "").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("Script cannot be empty")

    cast_map = {str(c.get("name", "")).strip().lower(): c for c in (cast or []) if c.get("name")}
    parsed: list[tuple[str, str, str]] = []
    for ln in raw_lines:
        m = _LINE_RE.match(ln)
        if m:
            speaker = m.group(1).strip()
            emotion = (m.group(2) or "neutral").strip().lower()
            dialogue = m.group(3).strip()
            parsed.append((speaker, emotion, dialogue))
        else:
            parsed.append(("", "neutral", ln))

    if max_clips is not None and max_clips > 0 and len(parsed) > max_clips:
        grouped: list[tuple[str, str, str]] = []
        n = len(parsed)
        for k in range(max_clips):
            start = (k * n) // max_clips
            end = ((k + 1) * n) // max_clips
            chunk = parsed[start:end]
            if not chunk:
                continue
            lead_speaker, lead_emotion, _ = chunk[0]
            if len(chunk) == 1:
                grouped.append(chunk[0])
            else:
                parts = []
                for sp, _em, dlg in chunk:
                    parts.append(f"{sp}: {dlg}" if sp and sp != lead_speaker else dlg)
                grouped.append((lead_speaker, lead_emotion, " ".join(parts)))
        parsed = grouped

    total = len(parsed)
    beats: list[dict[str, Any]] = []
    side_toggle = 0

    for idx, (speaker, emotion, dialogue) in enumerate(parsed):
        if idx == 0:
            beat_type = "hook"
            camera = "9:16 vertical close-up of head and shoulders, 3-second hook, subtle handheld tension"
        elif total >= 3 and idx == total - 1:
            beat_type = "cliffhanger"
            camera = "9:16 vertical dramatic slow push-in close-up, cliffhanger freeze tension"
        elif speaker:
            beat_type = "dialogue"
            side = "left" if side_toggle % 2 == 0 else "right"
            side_toggle += 1
            camera = f"9:16 vertical close-up seen slightly from the {side}, one person in frame, looking just past the camera"
        else:
            beat_type = "reaction"
            camera = "9:16 vertical medium reaction shot, shallow depth of field"

        member = cast_map.get(speaker.lower()) if speaker else None
        traits = str(member.get("visual_traits", "")).strip() if member else ""

        sound = next((v["sound"] for v in VOICE_PROFILES if member and v["id"] == member.get("voice_profile")), "")
        voice = f" {sound}" if sound else ""

        prompt_parts = [style, camera]
        if location.strip():
            prompt_parts.append(f"Location: {location.strip()}")
        if speaker:
            subj = f"{speaker}" + (f" ({traits})" if traits else "")
            prompt_parts.append(f"Subject: {subj}, {emotion} expression")
        if dialogue:
            line = dialogue.replace('"', "'")
            prompt_parts.append(f'{speaker} says{voice} "{line}"' if speaker else dialogue)
        prompt_parts.append("Vertical mobile framing, keep face in upper-middle safe zone, single speaker only")

        beats.append(
            {
                "index": idx,
                "beat_type": beat_type,
                "speaker": speaker,
                "emotion": emotion,
                "dialogue": dialogue,
                "camera": camera,
                "duration_sec": _estimate_duration(dialogue),
                "prompt": ". ".join(p for p in prompt_parts if p),
            }
        )
    return beats


def write_srt(beats: list[dict[str, Any]], out_srt: Path, *, names: bool = True) -> Path:
    """Write a valid UTF-8 .srt caption track from ordered drama beats."""
    out = Path(out_srt)
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    cursor = 0.0
    seq = 1
    for b in beats:
        dur = max(0.5, float(b.get("duration_sec") or 2.5))
        text = str(b.get("dialogue") or "").strip()
        if text:
            speaker = str(b.get("speaker") or "").strip()
            line = f"{speaker.upper()}: {text}" if speaker and names else text
            blocks.append(f"{seq}\n{_format_srt_ts(cursor)} --> {_format_srt_ts(cursor + dur)}\n{line}\n")
            seq += 1
        cursor += dur
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def export_drama_episode(
    episode_title: str,
    beat_clips: list[dict[str, Any]],
    output_dir: Path,
    *,
    look: str = "cinematic",
    normalize_lufs: bool = True,
    burn_captions: bool = True,
    music_path: str | None = None,
    music_volume: float = 0.18,
) -> dict[str, Any]:
    """Assemble 9:16 beats into mastered MP4 + .srt + FCPXML 1.9, with safe-zone caption burn."""
    if not beat_clips:
        raise ValueError("No rendered beat clips available to export")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(episode_title)

    master_mp4 = out_dir / f"{slug}.mp4"
    cut_res = render_project_cut(
        episode_title,
        beat_clips,
        master_mp4,
        transition="cut",
        look=look,
        normalize_lufs=normalize_lufs,
        music_path=music_path,
        music_volume=music_volume,
    )

    beat_clips = [{**b, "duration_sec": d} for b, d in zip(beat_clips, cut_res["clip_durations"])]
    srt_path = out_dir / f"{slug}.srt"
    write_srt(beat_clips, srt_path)
    has_srt_text = srt_path.is_file() and bool(srt_path.read_text(encoding="utf-8").strip())

    final_mp4 = master_mp4
    captions_burned = False
    if burn_captions and has_srt_text:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            captioned_mp4 = out_dir / f"{slug}_captioned.mp4"
            burn_srt = write_srt(beat_clips, out_dir / f"{slug}_burn.srt", names=False)  # the viewer sees who speaks
            # Run with cwd=out_dir and bare filename to avoid Windows drive-letter escaping issues.
            # Sizes count in libass's 288-line page, not in pixels: 62 is about a fifth up from the bottom.
            vf = (
                f"subtitles={burn_srt.name}:force_style="
                "'FontName=Arial,FontSize=11,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                "BorderStyle=1,Outline=1,Alignment=2,MarginV=62'"
            )
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                master_mp4.name,
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "20",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                captioned_mp4.name,
            ]
            res = subprocess.run(cmd, cwd=str(out_dir), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0 and captioned_mp4.is_file() and captioned_mp4.stat().st_size > 0:
                final_mp4 = captioned_mp4
                captions_burned = True

    return {
        "mp4_path": str(final_mp4),
        "srt_path": str(srt_path),
        "fcpxml_path": str(cut_res["fcpxml_path"]),
        "captions_burned": captions_burned,
        "duration_sec": cut_res.get("total_duration_sec", 0.0),
        "beat_count": len(beat_clips),
    }
