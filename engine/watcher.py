"""Reads a reference video for the Director: who is in it, where, the story, the mood and the style, as a card the user can correct.

The pictures go to a small model on the graphics card when there is one with room for it. Otherwise pictures and sound go to a model in Ollama, on the processor only. The people are described, never copied: the story gets new faces."""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.request
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from engine import config, writer
from engine.chainer import _require_tool, probe_video

# gemma-4 "e4b" says it can see, but answers the same for every picture. This one was tested with pictures and sound.
MODEL = "huihui_ai/gemma-4-abliterated:E4b-qat"
NEEDS_GB = 9.0  # it uses 7
EYE = "Qwen3.5-4B"  # sees, does not hear. 3 s on the graphics card against 45 s for MODEL, and better at people
EYE_NEEDS_MIB = 5000  # it uses 3500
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


def moments(video: str, times: list[float], most: int = 12) -> list[bytes]:
    """Large pictures from all over the video, without the black ones of a fade."""
    from PIL import Image

    few = times if len(times) <= most else [times[round(i * (len(times) - 1) / (most - 1))] for i in range(most)]
    pictures = [p for t in few if (p := _picture(video, t, 1080))]
    return [p for p in pictures if Image.open(io.BytesIO(p)).convert("L").getextrema()[1] > 40]


def _ffmpeg(*args: str, most: int = 240) -> subprocess.CompletedProcess:
    return subprocess.run([_require_tool("ffmpeg"), "-hide_banner", "-nostdin", *args], capture_output=True, timeout=most)


def _cuts(video: str) -> list[float]:
    said = _ffmpeg("-i", video, "-vf", "scale=320:-2,select='gt(scene,0.3)',showinfo", "-an", "-f", "null", "-").stderr.decode(errors="replace")
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", said)]


def _picture(video: str, at: float, size: int = 512) -> bytes:
    return _ffmpeg("-v", "error", "-ss", f"{at:.3f}", "-i", video, "-frames:v", "1", "-vf", f"scale={size}:{size}:force_original_aspect_ratio=decrease:force_divisible_by=2",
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
    have = writer.installed() or writer._wake()
    if not have:
        raise RuntimeError("Reading a video needs Ollama. Start Ollama and try again.")
    if MODEL not in have:
        raise RuntimeError(f"Ollama does not have the model that can see. Get it with: ollama pull {MODEL}")
    free = config._probe_system_ram()["ram_avail_gb"]
    if free < NEEDS_GB:
        raise RuntimeError(f"Not enough free memory: {free:.0f} GB is free and reading a video needs {NEEDS_GB:.0f} GB. Close other big programs and try again.")


def eye(busy_too: bool = False) -> tuple[str, Path] | None:
    """The program and the model that look at pictures on the graphics card, or None when one is missing or the card is busy. busy_too: only whether they are on this PC."""
    home = Path.home()
    exe = shutil.which("llama-server") or next(map(str, (home / ".unsloth/llama.cpp/build/bin/Release").glob("llama-server.exe")), None)
    hubs = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and f"{os.environ['HF_HOME']}/hub", home / ".cache/huggingface/hub", Path(__file__).resolve().parents[2] / "hub"]
    models = (m for h in hubs if h for m in Path(h).glob(f"models--*{EYE}*/snapshots/*/*.gguf") if not m.name.startswith("mmproj") and any(m.parent.glob("mmproj*.gguf")))
    model = next(models, None)
    if not (exe and model):
        return None
    return (exe, model) if busy_too or ((config._probe_nvidia_smi() or {}).get("vram_free_mib") or 0) >= EYE_NEEDS_MIB else None


@contextmanager
def _open_eye(exe: str, model: Path) -> Iterator[Callable[..., dict]]:
    """Runs the model while it is needed and gives a function like writer._ask."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{s.getsockname()[1]}"
    cuda = Path.home() / ".unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib"  # the graphics files Unsloth's llama-server needs
    proc = subprocess.Popen(
        [exe, "-m", str(model), "--mmproj", str(next(model.parent.glob("mmproj*.gguf"))), "-c", "16384", "-ngl", "99", "--parallel", "1", "--cache-ram", "0", "--jinja", "--host", "127.0.0.1", "--port", url.rsplit(":", 1)[1]],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env={**os.environ, "PATH": f"{cuda}{os.pathsep}{os.environ.get('PATH', '')}"},
    )

    def ask(_model: str, system: str, user: str, shape: dict, most: int, seed: int = 3, files: list[bytes] | None = None, **_: Any) -> dict:
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": [{"type": "text", "text": user}, *({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f).decode()}} for f in files or [])]}],
            "temperature": 0.4, "seed": seed, "max_tokens": most, "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": shape}},
        }
        with urllib.request.urlopen(urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120) as r:
            return json.loads(json.load(r)["choices"][0]["message"]["content"])

    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("the model on the graphics card did not start")
            try:
                urllib.request.urlopen(f"{url}/health", timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        yield ask
    finally:
        proc.kill()
        proc.wait()


def _sees(ask: Callable[..., dict] | None = None) -> None:
    """A model that is blind still describes pictures, so it is shown a colour first."""
    colour = random.choice(("red", "green", "yellow"))
    plain = _ffmpeg("-v", "error", "-f", "lavfi", "-i", f"color={colour}:s=256x256", "-frames:v", "1", "-c:v", "mjpeg", "-f", "image2pipe", "-", most=30).stdout
    got = (ask or writer._ask)(MODEL, "Answer with one word.", "Which colour fills this picture?", writer._obj(colour={"type": "string", "enum": ["red", "green", "yellow", "blue", "black", "none"]}), 30, files=[plain])
    if got["colour"] != colour:
        raise RuntimeError(f"The model {'on the graphics card' if ask else 'in Ollama'} cannot see pictures on this PC, so the video was not read. Updating Ollama may help.")


def new_name(taken: set[str], look: str) -> str:
    """A name that fits the look. taken holds small letters and gets the new name too."""
    fit = WOMEN if re.search(r"\b(woman|girl|lady)\b", look, re.I) else MEN if re.search(r"\b(man|boy|guy)\b", look, re.I) else (*WOMEN, *MEN)
    name = next((n for n in fit if n.lower() not in taken), "") or next(f"Person {i}" for i in range(1, 999) if f"person {i}" not in taken)
    taken.add(name.lower())
    return name


def _clean(v: Any) -> str:
    return str(v).strip().rstrip(".")


def _named(people: list[dict], taken: set[str]) -> list[dict[str, str]]:
    """[{name, who, role, look}] with new names, from what the model saw."""
    seen = [(p["who"], _clean(p["role"]), _clean(p["look"])) for p in people if _clean(p["look"])]
    seen = [(who, role, look if who == "other" or writer._has(who, look) else f"{who}, {look}") for who, role, look in seen]
    return [{"name": new_name(taken, look if who == "other" else who), "who": who, "role": role, "look": look} for who, role, look in seen]


def _ask_about(picture: bytes, *question: Any) -> dict:
    """One question about one picture: Tandemind's Qwen on this PC, else the small model on the graphics card, else Ollama."""
    if writer.tandemind_available() and not writer._lent:
        try:
            model, system, user, shape, _ = question
            return writer._ask_tandemind(writer.TANDEMIND_LOCAL, system, user, shape, 2500, files=[picture])
        except (RuntimeError, ValueError):  # a render has the card, or this model cannot see
            pass
    if looker := eye():
        try:
            with _open_eye(*looker) as ask:
                return ask(*question, files=[picture])
        except (OSError, RuntimeError, ValueError, KeyError):  # the card filled up meanwhile: the slower one does it
            pass
    ready()
    _sees()
    return writer._ask(*question, files=[picture], keep=0)


def place_in(picture: bytes) -> dict[str, str]:
    """{"place", "look"}: where one picture was taken and how it looks, without the people."""
    got = _ask_about(
        picture, MODEL, "You describe pictures. Say only what you see.",
        "Describe where this picture is and how it looks. Never mention people or their clothes.\n"
        "place: the place, its main things and the light, in one phrase of at most 25 words. look: real life or drawn, the colours, the mood and the camera, in at most 15 words.",
        writer._obj(place=writer._TEXT, look=writer._TEXT), 300,
    )
    return {k: _clean(got[k]) for k in ("place", "look")}


PARTS = ("Face Close-up", "Full Body", "Upper Body", "Side Profile", "Back / Hair", "Hands / Arms", "Eyes / Close-up", "Legs / Pose", "Outfit / Wardrobe", "Character Sheet")


def part_in(picture: bytes) -> dict[str, str]:
    """{"part", "clothes"}: what a reference photo of one person shows."""
    got = _ask_about(
        picture, MODEL, "You sort reference photos of a person. Say only what you see.",
        "part: what this photo shows best. Face Close-up: the whole face, head and shoulders. Full Body: one person from the head down to at least the knees, head included. Upper Body: head or neck to waist or hips. "
        "Side Profile: the head from the side. Back / Hair: seen from behind. Hands / Arms, Eyes / Close-up, Legs / Pose: only that part. Outfit / Wardrobe: clothes, the person is not important. "
        "Character Sheet: several views of the same person in one picture.\nclothes: every piece of clothing with its colour, at most 20 words, or an empty text when none can be seen.",
        writer._obj(part={"type": "string", "enum": list(PARTS)}, clothes={"type": "string"}), 200,
    )
    if got.get("part") not in PARTS:
        raise RuntimeError("Could not tell what this photo shows. Choose the body part yourself.")
    return {"part": got["part"], "clothes": _clean(got.get("clothes") or "")}


def people_in(picture: bytes, taken: set[str]) -> list[dict[str, str]]:
    """[{name, who, role, look}]: everyone who can be seen well in one picture."""
    got = _ask_about(
        picture,
        MODEL, "You describe pictures. Say only what you see.",
        "Describe each person who can be seen clearly in this picture. Leave out people who are blurred, far away or seen from behind.\n"
        "who: man, woman, boy, girl, other. Use boy or girl for everyone who looks under 18. role: what they do or are, in a few words, no names. look: age, hair, build and every piece of clothing with its colour. Leave out the pose, the expression, where they look and the other people.",
        writer._obj(people={"type": "array", "maxItems": 4, "items": writer._obj(who={"type": "string", "enum": ["man", "woman", "boy", "girl", "other"]}, role=writer._TEXT, look=writer._TEXT)}), 600,
    )
    return _named(got["people"], taken)


def _best_pictures(ask: Callable[..., dict], people: list[dict], pictures: list[bytes], said_so: Callable[[str], None]) -> dict[int, int]:
    """{person: picture}: for each person the picture that shows them best: alone, dressed, with a large face."""
    who = "\n".join(f"Person {i}: {p['who']}, {_clean(p['role'])}, {_clean(p['look'])}" for i, p in enumerate(people, 1))
    best: dict[int, tuple[int, int]] = {}
    for n, picture in enumerate(pictures):
        said_so(f"Finding their faces, picture {n + 1} of {len(pictures)}")
        got = ask(
            MODEL, "You compare people. Say only what you see.",
            f"These people are in a story:\n{who}\n\nLook at the one picture. count: how many people are in it, also blurred ones. person: the number of the person above whose face is the largest, or 0 when no face is clear or nobody fits. "
            "face: large (face and shoulders), medium (half the body), small. front: true when both eyes can be seen. dressed: false for a towel, underwear, swimwear or bare shoulders and chest.",
            writer._obj(count={"type": "integer"}, person={"type": "integer"}, face={"type": "string", "enum": ["large", "medium", "small"]}, front={"type": "boolean"}, dressed={"type": "boolean"}), 100, files=[picture],
        )
        if not (got["count"] == 1 and got["dressed"] and got["front"] and 0 < got["person"] <= len(people)):
            continue
        score = {"large": 2, "medium": 3, "small": 1}[got["face"]]  # medium shows the clothes too
        if score > best.get(got["person"] - 1, (0, 0))[0]:
            best[got["person"] - 1] = (score, n)
    return {i: n for i, (_, n) in best.items()}


def read(video: str, taken: set[str], said_so: Callable[[str], None] = lambda _: None, words: str | None = None, shots: Callable[[list[float]], list[bytes] | None] = lambda _: None, photos: list[bytes] | None = None) -> dict[str, Any]:
    """{"people": [{name, role, look, shot?}], "places", "story", "mood", "camera", "style", "said", "seconds"}. taken: names in small letters that are in use. words: what is said in it, when that is known.
    shots: gets the times of the pictures and gives back the large ones; shot is the number of the one that shows a person best. photos: read these instead of a video."""
    if photos:
        info, seconds, words = {"has_audio": False}, None, ""
    else:
        said_so("Opening the video")
        info = probe_video(Path(video))
        seconds = info["duration_sec"]
    if seconds is not None and not 1 <= seconds <= LONGEST:
        raise RuntimeError(f"This video is {seconds / 60:.1f} minutes long. Use one of up to {LONGEST // 60} minutes." if seconds > LONGEST else "This video is too short to read.")
    looker = eye()
    listens = info["has_audio"] and words is None
    try:
        if listens or not looker:
            ready()
    except RuntimeError:
        if not looker:
            raise
        listens = False  # the pictures can still be read
    if photos:
        pictures = large = photos
    else:
        said_so("Finding the shots")
        times = pick_times(seconds, _cuts(video))
        with ThreadPoolExecutor(4) as pool:
            pictures = [p for p in pool.map(lambda t: _picture(video, t), times) if p]
        if not pictures:
            raise RuntimeError("No pictures could be taken from this video.")
        large = shots(times) or []
    if not looker:
        said_so("Starting the model")
        _sees()
    said = []
    sound = _sound(video) if listens else []
    for i, part in enumerate(sound, 1):
        said_so(f"Listening, part {i} of {len(sound)}")
        got = writer._ask(MODEL, "You write down speech.", "Write down the words spoken in this sound recording. If there is no speech, write NO SPEECH.", writer._obj(words=writer._TEXT), 400, files=[part], **({"keep": 0} if looker and i == len(sound) else {}))
        if "no speech" not in str(got["words"]).lower():
            said.append(str(got["words"]).strip())
    heard = listens or words is not None or not info["has_audio"]
    words = " ".join(filter(None, said)) if words is None else words
    text = writer._TEXT
    if photos:
        intro = "These photos were chosen for a new film. Tell in story what could be going on."
    else:
        spoken = f'Words spoken in it: "{words[:5000]}"' if words else "Nobody speaks in it." if heard else "Its sound was not heard."
        intro = f"These {len(pictures)} pictures are in order from ONE short video. {spoken}"
    question = (
        MODEL, "You describe videos. Say only what you see and hear.",
        intro + "\n" + _LOOK,
        writer._obj(people={"type": "array", "maxItems": 6, "items": writer._obj(who={"type": "string", "enum": ["man", "woman", "boy", "girl", "other"]}, role=text, look=text)}, places={"type": "array", "maxItems": 5, "items": text}, story=text, mood=text, camera=text, style=text),
        900,
    )
    said_so(f"Looking at {len(pictures)} pictures")
    got, best = None, {}
    if looker:
        try:
            with _open_eye(*looker) as ask:
                _sees(ask)
                got = ask(*question, files=pictures)
                got["people"] = [p for p in got["people"] if _clean(p["look"])]
                try:
                    best = _best_pictures(ask, got["people"], large, said_so) if got["people"] else {}
                except (OSError, RuntimeError, ValueError, KeyError):  # the card is still good without them: the user can press a picture
                    pass
        except (OSError, RuntimeError, ValueError, KeyError):  # the card filled up meanwhile, or the answer was cut off: the slower one does it
            ready()
            said_so(f"Looking at {len(pictures)} pictures, the slower way")
            _sees()
    if got is None:
        got = writer._ask(*question, files=pictures, keep=0)  # its memory is free again for the writer
    clean = _clean
    taken = taken | set(re.findall(r"\w+", words.lower()))
    return {
        "people": [{**{k: v for k, v in p.items() if k != "who"}, **({"shot": best[i]} if i in best else {})} for i, p in enumerate(_named(got["people"], taken))],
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
