"""Timeline assembly: concatenates approved takes into an MP4 cut + FCPXML 1.9 export."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.sax.saxutils import escape


def write_fcpxml(project_name: str, clips: list[dict], out_xml: Path) -> Path:
    """Write a minimal valid FCPXML 1.9 sequence referencing the approved takes."""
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


def render_project_cut(project_name: str, approved_takes: list[dict], output_mp4: Path) -> dict:
    """Assemble approved video takes into a single H.264/AAC MP4 plus FCPXML 1.9."""
    if not approved_takes:
        raise ValueError("No approved takes found for this project")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to render the cut")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        concat_file = Path(f.name)
        for take in approved_takes:
            p = Path(take["media_path"]).resolve().as_posix().replace("'", "'\\''")
            f.write(f"file '{p}'\n")

    try:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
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
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0 or not output_mp4.is_file():
            raise RuntimeError(f"Cut render failed: {res.stderr[-400:]}")
    finally:
        try:
            concat_file.unlink()
        except OSError:
            pass

    fcpxml_path = output_mp4.with_suffix(".fcpxml")
    write_fcpxml(project_name, approved_takes, fcpxml_path)
    total_dur = sum(float(t.get("duration_sec") or 0.0) for t in approved_takes)

    return {
        "cut_path": str(output_mp4),
        "fcpxml_path": str(fcpxml_path),
        "clip_count": len(approved_takes),
        "total_duration_sec": round(total_dur, 3),
    }
