"""Reads a reference video for the Director: who is in it, where, the story, the mood and the style, as a card the user can correct.

Pictures and sound go to a small model in Ollama on this PC, on the processor only. The people are described, never copied: the story gets new faces."""

from __future__ import annotations

import io
import random
import re
import subprocess
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from engine import config, writer
from engine.chainer import _require_tool, probe_video

# gemma-4 "e4b" says it can see, but answers the same for every picture. This one was tested with pictures and sound.
MODEL = "huihui_ai/gemma-4-abliterated:E4b-qat"
NEEDS_GB = 9.0  # it uses 7
LONGEST = 300  # seconds
PICTURES = 24
SOUND_PART = 28  # seconds the model hears at once
WOMEN = ("Nora", "Mira", "Tessa", "Ines", "Yara", "Lotte")
MEN = ("Elias", "Jonas", "Ravi", "Caleb", "Felix", "Amir")

_LOOK = '''Small words on the pictures are subtitles, not part of the clothes. The same few people come back in most pictures, close up and far away: count each person ONCE.
people: who (man, woman, boy, girl, other), role (father, boss, friend; no names), and look: age, hair and clothes with their colours.
places: each place once, with its light. story: 3 sentences. Use the spoken words to understand it.
mood and camera (how it is filmed): a few words each. style: real life or drawn, and the colours.'''

_RETELL = '''You make a NEW short film idea that feels like a video somebody liked. Answer in plain words.
The wish of the user comes first. Where the wish says nothing, stay with the kind of people, places and mood of the video.
people: everyone in the new story. from: the number of the person in the video they are like, or 0 for somebody new. changed: true when the wish gives them another age, sex, hair, clothes or job. look: age, hair, clothes, in one short phrase.
idea: five to seven sentences that tell the new story from start to end, with the places and the names. It has the same kind of conflict and mood, but other events. Never repeat a line that is said in the video.'''


def pick_times(seconds: float, cuts: list[float]) -> list[float]:
    """The middle of every shot, and evenly spaced ones between them: cut detection misses soft cuts."""
    edges = [0.0, *(c for c in cuts if 0 < c < seconds), seconds]
    at = [(a + b) / 2 for a, b in zip(edges, edges[1:]) if b - a > 0.4]
    for i in range(12):
        t = seconds * (i + 0.5) / 12
        if all(abs(t - x) > seconds / 24 for x in at):
            at.append(t)
    at.sort()
    return at if len(at) <= PICTURES else [at[round(i * (len(at) - 1) / (PICTURES - 1))] for i in range(PICTURES)]


def _ffmpeg(*args: str, most: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run([_require_tool("ffmpeg"), "-hide_banner", "-nostdin", *args], capture_output=True, timeout=most)


def _cuts(video: str) -> list[float]:
    said = _ffmpeg("-i", video, "-vf", "scale=320:-2,select='gt(scene,0.3)',showinfo", "-an", "-f", "null", "-").stderr.decode(errors="replace")
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", said)]


def _picture(video: str, at: float) -> bytes:
    return _ffmpeg("-v", "error", "-ss", f"{at:.3f}", "-i", video, "-frames:v", "1", "-vf", "scale=512:512:force_original_aspect_ratio=decrease:force_divisible_by=2",
                   "-c:v", "mjpeg", "-f", "image2pipe", "-", most=60).stdout


def _sound(video: str) -> list[bytes]:
    """The sound as short wav files, without the silent ones."""
    raw = _ffmpeg("-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-").stdout
    parts, step = [], SOUND_PART * 32000
    for i in range(0, len(raw), step):
        piece = raw[i : i + step]
        if len(piece) < 16000 or max(map(abs, array("h", piece[: len(piece) // 2 * 2]))) < 300:
            continue
        box = io.BytesIO()
        with wave.open(box, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(piece)
        parts.append(box.getvalue())
    return parts


def ready() -> None:
    """Raises RuntimeError, in words for the user, when the video cannot be read now."""
    have = writer.installed()
    if not have:
        raise RuntimeError("Reading a video needs Ollama. Start Ollama and try again.")
    if MODEL not in have:
        raise RuntimeError(f"Ollama does not have the model that can see. Get it with: ollama pull {MODEL}")
    free = config._probe_system_ram()["ram_avail_gb"]
    if free < NEEDS_GB:
        raise RuntimeError(f"Not enough free memory: {free:.0f} GB is free and reading a video needs {NEEDS_GB:.0f} GB. Close other big programs and try again.")


def _sees() -> None:
    """A model that is blind still describes pictures, so it is shown a colour first."""
    colour = random.choice(("red", "green", "yellow"))
    plain = _ffmpeg("-v", "error", "-f", "lavfi", "-i", f"color={colour}:s=256x256", "-frames:v", "1", "-c:v", "mjpeg", "-f", "image2pipe", "-", most=30).stdout
    got = writer._ask(MODEL, "Answer with one word.", "Which colour fills this picture?", writer._obj(colour={"type": "string", "enum": ["red", "green", "yellow", "blue", "black", "none"]}), 30, files=[plain])
    if got["colour"] != colour:
        raise RuntimeError("The model in Ollama cannot see pictures on this PC, so the video was not read. Updating Ollama may help.")


def new_name(taken: set[str], look: str) -> str:
    """A name that fits the look. taken holds small letters and gets the new name too."""
    fit = WOMEN if re.search(r"\b(woman|girl|lady)\b", look, re.I) else MEN if re.search(r"\b(man|boy|guy)\b", look, re.I) else (*WOMEN, *MEN)
    name = next((n for n in fit if n.lower() not in taken), "") or next(f"Person {i}" for i in range(1, 999) if f"person {i}" not in taken)
    taken.add(name.lower())
    return name


def read(video: str, taken: set[str], said_so: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    """{"people": [{name, role, look}], "places", "story", "mood", "camera", "style", "said", "seconds"}. taken: names in small letters that are in use."""
    said_so("Opening the video")
    info = probe_video(Path(video))
    seconds = info["duration_sec"]
    if not 1 <= seconds <= LONGEST:
        raise RuntimeError(f"This video is {seconds / 60:.1f} minutes long. Use one of up to {LONGEST // 60} minutes." if seconds > LONGEST else "This video is too short to read.")
    ready()
    said_so("Finding the shots")
    with ThreadPoolExecutor(4) as pool:
        pictures = [p for p in pool.map(lambda t: _picture(video, t), pick_times(seconds, _cuts(video))) if p]
    if not pictures:
        raise RuntimeError("No pictures could be taken from this video.")
    said_so("Starting the model")
    _sees()
    said = []
    sound = _sound(video) if info["has_audio"] else []
    for i, part in enumerate(sound, 1):
        said_so(f"Listening, part {i} of {len(sound)}")
        got = writer._ask(MODEL, "You write down speech.", "Write down the words spoken in this sound recording. If there is no speech, write NO SPEECH.", writer._obj(words=writer._TEXT), 400, files=[part])
        if "no speech" not in str(got["words"]).lower():
            said.append(str(got["words"]).strip())
    words = " ".join(filter(None, said))
    said_so(f"Looking at {len(pictures)} pictures")
    text = writer._TEXT
    got = writer._ask(
        MODEL, "You describe videos. Say only what you see and hear.",
        f"These {len(pictures)} pictures are in order from ONE short video. " + (f'Words spoken in it: "{words[:5000]}"' if words else "Nobody speaks in it.") + "\n" + _LOOK,
        writer._obj(people={"type": "array", "maxItems": 6, "items": writer._obj(who={"type": "string", "enum": ["man", "woman", "boy", "girl", "other"]}, role=text, look=text)}, places={"type": "array", "maxItems": 5, "items": text}, story=text, mood=text, camera=text, style=text),
        900, files=pictures, keep=0,  # its memory is free again for the writer
    )
    clean = lambda v: str(v).strip().rstrip(".")  # noqa: E731
    taken = taken | set(re.findall(r"\w+", words.lower()))
    people = [{"role": clean(p["role"]), "look": clean(p["look"]) if p["who"] == "other" or writer._has(p["who"], p["look"]) else f"{p['who']}, {clean(p['look'])}"} for p in got["people"] if clean(p["look"])]
    return {
        "people": [{"name": new_name(taken, p["look"]), **p} for p in people],
        "places": "; ".join(filter(None, map(clean, got["places"]))), "story": str(got["story"]).strip(), "mood": clean(got["mood"]), "camera": clean(got["camera"]),
        "style": clean(got["style"]), "said": words, "seconds": seconds,
    }


def retell(card: dict[str, Any], wish: str, saved: list[str], taken: set[str], model: str) -> dict[str, Any]:
    """{"idea", "cast": [{name, look}]}: a new story from the corrected card and what should be different. The looks on the card stay word for word unless the wish changes them."""
    people = [{k: str(p.get(k) or "").strip()[:300] for k in ("name", "role", "look")} for p in (card.get("people") or [])[:6]]
    people = [p for p in people if p["name"]]
    part = lambda k, most=600: str(card.get(k) or "").strip()[:most]  # noqa: E731
    text = writer._TEXT
    got = writer._ask(
        model, _RETELL,
        "The video:\n" + "\n".join(f"Person {i}: {p['name']}, {p['role']}, {p['look']}" for i, p in enumerate(people, 1))
        + f"\nPlaces: {part('places')}\nStory: {part('story', 1500)}\nMood: {part('mood')}\nFilmed: {part('camera')}"
        + (f"\nThese people must be in the new story: {', '.join(saved)}" if saved else "")
        + f"\n\nThe wish of the user: {wish or 'the same people, with other events'}",
        writer._obj(people={"type": "array", "minItems": 1, "maxItems": 4, "items": writer._obj(**{"name": text, "from": {"type": "integer"}, "changed": {"type": "boolean"}, "look": text})}, idea=text), 900,
    )
    idea, cast, used = str(got["idea"]).strip(), [], set()
    taken = taken - {p["name"].lower() for p in people}
    for p in got["people"]:
        name, look = str(p["name"]).strip(), str(p["look"]).strip().rstrip(".")
        if not name or any(name.lower() == n.lower() for n in [*saved, *(c["name"] for c in cast)]):
            continue
        like = people[p["from"] - 1] if 0 < p["from"] <= len(people) and p["from"] not in used else None
        if like:
            used.add(p["from"])
            if not p["changed"]:
                look = like["look"] or look
        to = like["name"] if like and not writer._has(name, wish) else name
        if to.lower() in taken and not writer._has(to, wish):  # a saved person with this name has a face of their own
            to = new_name(taken, look)
        if to != name:
            idea = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", lambda _: to, idea)
        cast.append({"name": to, "look": look})
    return {"idea": idea, "cast": cast}
