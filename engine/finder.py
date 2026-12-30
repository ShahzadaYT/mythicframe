"""Finds a reference video on YouTube and fetches one from a link, with yt-dlp. Nothing is posted and no account is used."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from engine.chainer import _require_tool
from engine.watcher import LONGEST

BIGGEST = "290M"


def _yt(*args: str, most: int) -> subprocess.CompletedProcess:
    try:
        exe = _require_tool("yt-dlp")
    except RuntimeError:
        raise RuntimeError("Finding videos needs yt-dlp. Get it with: winget install yt-dlp.yt-dlp") from None
    try:
        got = subprocess.run([exe, "--ignore-config", "--no-update", "--no-playlist", *args], capture_output=True, timeout=most, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise RuntimeError("The video site took too long to answer. Try again later.") from None
    if b"not a bot" in got.stderr:  # never worked around
        raise RuntimeError("YouTube asks for a sign-in now, after too many downloads. Try again in an hour or so, or use a video file.")
    return got


def _why(got: subprocess.CompletedProcess) -> str:
    lines = got.stderr.decode("utf-8", "replace").strip().splitlines()
    return re.sub(r"^ERROR:\s*", "", lines[-1])[:200] if lines else "no reason was given"


def search(words: str, most: int = 5) -> list[dict[str, Any]]:
    """Videos that are short enough to be read: [{title, channel, seconds, url}]."""
    words = words.strip()[:200]
    if not words:
        raise ValueError("Say what kind of video to look for")
    got = _yt("--flat-playlist", "--print", "%(.{id,title,channel,duration,live_status})j", "--", f"ytsearch20:{words}", most=40)
    rows = [json.loads(ln) for ln in got.stdout.decode("utf-8", "replace").splitlines() if ln.startswith("{")]
    if got.returncode and not rows:
        raise RuntimeError(f"The search did not work: {_why(got)}")
    return [
        {"title": r.get("title"), "channel": r.get("channel"), "seconds": int(r["duration"]), "url": f"https://www.youtube.com/watch?v={r['id']}"}
        for r in rows if r.get("live_status") not in ("is_live", "is_upcoming") and 1 <= (r.get("duration") or 0) <= LONGEST
    ][:most]


def caption_track(info: dict[str, Any]) -> str | None:
    """The captions in the language that is spoken. Never a translation."""
    spoken = str(info.get("language") or "")
    written = [k for k, v in (info.get("subtitles") or {}).items() if v and k != "live_chat"]
    heard = [k for k, v in (info.get("automatic_captions") or {}).items() if v and k.endswith("-orig")]
    if not spoken and len(heard) == 1:
        spoken = heard[0].removesuffix("-orig")
    same = [k for k in (*written, *heard) if spoken and k.split("-")[0] == spoken.split("-")[0]]
    return same[0] if same else None


def caption_words(track: dict[str, Any]) -> str:
    return " ".join("".join(s.get("utf8", "") for e in track.get("events", []) for s in [*(e.get("segs") or []), {"utf8": " "}]).split())


def fetch(link: str, folder: Path) -> dict[str, Any]:
    """{"path", "title", "words"}. words is None when the video has no captions of its own."""
    if not re.match(r"https?://", link):
        raise ValueError("That is not a link")
    known = ("--ies", "default,-generic")  # sites yt-dlp knows; never an address inside the home network
    got = _yt("-J", *known, "--", link, most=60)
    if got.returncode:
        raise RuntimeError(f"The video could not be opened: {_why(got)}")
    info = json.loads(got.stdout)
    seconds = info.get("duration") or 0
    if info.get("is_live") or "entries" in info or not seconds:
        raise RuntimeError("That link is not one finished video.")
    if seconds > LONGEST:
        raise RuntimeError(f"This video is {seconds / 60:.1f} minutes long. Use one of up to {LONGEST // 60} minutes.")
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"\W+", "-", f"{info.get('extractor_key', 'web')}-{info['id']}")[:80]
    path, about, track = folder / f"{name}.mp4", folder / f"{name}.info.json", caption_track(info)
    if not path.is_file():
        about.write_bytes(got.stdout)
        try:
            subs = ("--write-subs", "--write-auto-subs", "--sub-langs", f"^{re.escape(track)}$", "--sub-format", "json3") if track else ()
            down = _yt("--load-info-json", str(about), "--no-abort-on-error", *subs, "-f", "bv*[height<=720]+ba/b[height<=720]/b", "--max-filesize", BIGGEST,
                       "--merge-output-format", "mp4", "--remux-video", "mp4", "-o", str(folder / f"{name}.%(ext)s"), most=300)
        finally:
            about.unlink(missing_ok=True)
        if not path.is_file():
            raise RuntimeError(f"The video could not be fetched: {_why(down)}")
    words = None
    captions = folder / f"{name}.{track}.json3"
    if track and captions.is_file():
        words = caption_words(json.loads(captions.read_text(encoding="utf-8"))) or None
    return {"path": str(path), "title": str(info.get("title") or name), "words": words}
