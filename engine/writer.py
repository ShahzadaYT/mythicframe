"""The Director's writer: sorts an idea (photo, clip, drama or film), improves its words and splits a story into shots.

It asks the small model from Unsloth's folder on the graphics card, only while it writes. When that one is missing or the card is busy, it asks a model in Ollama, on the processor only.
Nothing here starts a render: the user sees and changes the plan first."""

from __future__ import annotations

import base64
import itertools
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

OLLAMA = "http://127.0.0.1:11434"
MODELS = ("huihui_ai/gemma-4-abliterated:e4b", "huihui_ai/gemma-4-abliterated:E4b-qat", "hermes3:8b", "llama3.2:3b")  # tested, best first
UNSLOTH = "Qwen3.5-4B (Unsloth)"  # the same model that looks at videos: watcher.EYE
TANDEMIND = os.environ.get("TANDEMIND_URL", "http://127.0.0.1:31416").rstrip("/")
TANDEMIND_CLOUD = "Tandemind · Auto (Free Cloud)"
TANDEMIND_LOCAL = "Tandemind · Qwen4 35B (Local)"
TANDEMIND_LOCAL_MODEL_ID = os.environ.get("TANDEMIND_LOCAL_MODEL", "qwen4-35b-a3b-gsq-rco-iq3_xxs")
_TANDEMIND_CACHE: tuple[float, bool] = (0.0, False)
_lent = False  # a render has the card: Tandemind's local model cannot answer now
_PRIVATE = re.compile(r"\b(uncensored|nsfw|18\+|xxx|porn\w*|erotic\w*|nud(?:e|es|ity)|naked|topless|sex(?:ual\w*|y)?|intercourse|fetish\w*|keep (?:this |it )?(?:private|local))(?!\w)", re.I)  # the same words as Tandemind's private-text.ts
_desk = threading.local()  # .ask: the open model, while desk() holds it
KINDS = ("photo", "clip", "drama", "film")
USUAL_SECONDS = {"photo": 0, "clip": 5, "drama": 30, "film": 60}
LONGEST = 300
SHOTS_AT_ONCE = 6  # a small model loses the story in one long answer, so it writes scene by scene

_LINE = re.compile(r"^\s*@?([A-Za-z][A-Za-z0-9 _'-]{0,28}?)(?:\s*[\[(]([^\])]+)[\])])?\s*:\s*(\S.*)$")
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "half a": 0.5, "couple of": 2, "a couple of": 2}


class Stopped(Exception):
    pass


def installed() -> list[str]:
    """The models Ollama has; none when it is not running."""
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            return sorted(m["name"] for m in json.load(r)["models"] if "embed" not in m["name"])
    except (OSError, ValueError, KeyError):
        return []


def _wake() -> list[str]:
    """Start Ollama when it is on this PC but closed. Its models, or none when it does not answer within 15 seconds."""
    exe = shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    if not os.path.isfile(exe):
        return []
    subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    end = time.monotonic() + 15
    while not (have := installed()) and time.monotonic() < end:
        time.sleep(0.5)
    return have


def _tandemind_key() -> str | None:
    if env := os.environ.get("TANDEMIND_API_KEY"):
        return env.strip() or None
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    db_path = Path(appdata) / "LocalHub" / "freeapi.db"
    if not db_path.is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.0)
        try:
            row = con.execute("SELECT value FROM settings WHERE key = 'unified_api_key'").fetchone()
            return str(row[0]).strip() if row and row[0] else None
        finally:
            con.close()
    except Exception:
        return None


def tandemind_available(*, force: bool = False) -> bool:
    """True when Tandemind's local gateway responds on /v1/models with a valid key."""
    global _TANDEMIND_CACHE
    now = time.monotonic()
    ttl = 15.0 if _TANDEMIND_CACHE[1] else 3.0
    if not force and (now - _TANDEMIND_CACHE[0]) < ttl:
        return _TANDEMIND_CACHE[1]
    key = _tandemind_key()
    if not key:
        _TANDEMIND_CACHE = (now, False)
        return False
    req = urllib.request.Request(f"{TANDEMIND}/v1/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=3.0) as r:
            ok = r.status == 200
    except Exception:
        ok = False
    _TANDEMIND_CACHE = (now, ok)
    return ok


def _tandemind_mcp(tool: str, arguments: dict, timeout: float = 8.0) -> dict | None:
    key = _tandemind_key()
    if not key:
        return None
    body = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{TANDEMIND}/mcp",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.load(r).get("result") or {}
            if isinstance(res.get("structuredContent"), dict):
                return res["structuredContent"]
            txt = ((res.get("content") or [{}])[0]).get("text")
            return json.loads(txt) if txt else {}
    except Exception:
        return None


def tandemind_status() -> dict:
    return _tandemind_mcp("local_model_status", {}, timeout=3.0) or {}


def card_user(status: dict | None = None) -> str:
    """The program Tandemind keeps the graphics card free for, or "". A question to Qwen would wait minutes for it."""
    engine = (tandemind_status() if status is None else status).get("engine") or {}
    return str((engine.get("card") or {}).get("by") or "")


def tandemind_borrow(seconds: int = 120) -> str | None:
    """Borrow the graphics card from Tandemind's local model. Answers "lent" when Tandemind keeps count of it (call again to extend),
    the id of the model to load again for an older Tandemind, or None when there was nothing to move away."""
    global _lent
    if not tandemind_available():
        return None
    _lent = True
    got = _tandemind_mcp("load_local_model", {"lend_seconds": seconds}, timeout=75.0) or {}  # it finishes a running answer first
    if "lent" in got:
        return "lent"
    engine = tandemind_status().get("engine") or {}  # an older Tandemind, or an answer that took too long
    if engine.get("status") in (None, "", "idle") or engine.get("busy"):  # never in the middle of an answer: a waiting render asks again
        _lent = False
        return None
    model = engine.get("model")
    _tandemind_mcp("load_local_model", {"unload": True}, timeout=10.0)
    return str((model.get("id") if isinstance(model, dict) else model) or TANDEMIND_LOCAL_MODEL_ID)


def tandemind_give_back(was: str) -> None:
    """The render is done. Nothing is loaded now: the model comes back with the next message."""
    global _lent
    _lent = False
    if was == "lent":
        _tandemind_mcp("load_local_model", {"lend_seconds": 0}, timeout=10.0)
    else:  # an older Tandemind takes the unload for the user's own and only comes back when told
        tandemind_load(was)


def tandemind_load(model_id: str) -> bool:
    """Reload a local GGUF model into Tandemind after MythicFrame finishes rendering."""
    return _tandemind_mcp("load_local_model", {"model_id": model_id}, timeout=90.0) is not None


def _extract_json(text: str) -> dict:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I | re.S).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    lo, hi = raw.find("{"), raw.rfind("}")
    if lo != -1 and hi > lo:
        parsed = json.loads(raw[lo : hi + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("No JSON object found in model reply")


def _ask_tandemind(model_label: str, system: str, user: str, shape: dict, most: int, seed: int = 3, files: list[bytes] | None = None) -> dict:
    key = _tandemind_key()
    if not key:
        raise RuntimeError("Tandemind is not configured on this PC.")
    target = "auto" if model_label == TANDEMIND_CLOUD else TANDEMIND_LOCAL_MODEL_ID
    sys_prompt = f"{system}\n\nReturn ONLY a single valid JSON object matching this schema (no markdown, no explanation): {json.dumps(shape)}"
    if files:
        content: Any = [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(f).decode()}"}} for f in files
        ]
    else:
        content = user
    body: dict[str, Any] = {
        "model": target,
        "stream": False,
        "temperature": 0.4,
        "seed": seed,
        "max_tokens": max(int(most), 384),
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": content}],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "x-hub-mode": "cloud" if model_label == TANDEMIND_CLOUD else "private",
    }
    for again in (False, True):
        req = urllib.request.Request(f"{TANDEMIND}/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return _extract_json(reply)
        except ValueError:
            if again:
                raise RuntimeError("Tandemind gave an answer that could not be parsed as JSON. Try again.") from None
            body["seed"] = int(body.get("seed", 3)) + 1
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"Tandemind returned HTTP {err.code}: {detail}") from err
        except OSError as err:
            raise RuntimeError("Tandemind stopped answering. Check that Tandemind is running.") from err
    raise AssertionError


def writer_model(chosen: str | None = None, wake: bool = False) -> str | None:
    """The model the user chose, else Qwen in Tandemind, else its free cloud, else Unsloth's, else Ollama, or None."""
    from engine import watcher  # it imports this file

    if chosen in (TANDEMIND_CLOUD, TANDEMIND_LOCAL) and tandemind_available():
        return chosen
    if chosen in (None, "") and tandemind_available():  # Qwen answers in seconds and on this PC; the cloud took 3 to 62 s
        status = tandemind_status()
        here = not _lent and not card_user(status) and any(m.get("id") == TANDEMIND_LOCAL_MODEL_ID for m in status.get("installed_models") or [])
        return TANDEMIND_LOCAL if here else TANDEMIND_CLOUD
    if chosen in (None, "", UNSLOTH) and watcher.eye():
        return UNSLOTH
    return ollama_model(chosen, wake)


def writers() -> list[str]:
    """Every model the user can choose."""
    from engine import watcher

    tm = [TANDEMIND_CLOUD, TANDEMIND_LOCAL] if tandemind_available() else []
    return [*tm, *([UNSLOTH] if watcher.eye(busy_too=True) else []), *installed()]


@contextmanager
def desk(model: str | None) -> Iterator[None]:
    """Keeps Unsloth's model open for several questions, then gives the card back. Does nothing for the others."""
    from engine import watcher

    look = watcher.eye() if model == UNSLOTH else None
    if not look:
        yield
        return
    opened = watcher._open_eye(*look)
    try:
        _desk.ask = opened.__enter__()
    except (OSError, RuntimeError):  # it did not start: each question finds its own way
        yield
        return
    try:
        yield
    finally:
        _desk.ask = None
        opened.__exit__(None, None, None)


def _ask_unsloth(*question: Any, **more: Any) -> dict:
    if ask := getattr(_desk, "ask", None):
        return ask(*question, **more)
    with desk(UNSLOTH):
        if not getattr(_desk, "ask", None):
            raise RuntimeError("the card is busy")
        return _desk.ask(*question, **more)


def ollama_model(chosen: str | None = None, wake: bool = False) -> str | None:
    """The model the user chose, else the best tested one Ollama has, or None when Ollama is not running."""
    have = installed() or (_wake() if wake else [])
    return next((m for m in (chosen, *MODELS) if m in have), None)


def answered_by() -> str:
    """Which model really gave the last answer in this thread: a busy one is replaced by the next."""
    return getattr(_desk, "who", "")


def _from(model: str, answer: dict) -> dict:
    _desk.who = model
    return answer


def _ask(model: str, system: str, user: str, shape: dict, most: int, seed: int = 3, files: list[bytes] | None = None, keep: str | int = "2m") -> dict:
    """files: pictures or wav sound, for a model that can see and hear."""
    if model in (TANDEMIND_CLOUD, TANDEMIND_LOCAL):
        if files:  # pictures of people do not leave this PC
            model = UNSLOTH
        elif model == TANDEMIND_CLOUD and not _PRIVATE.search(user):
            try:
                return _from(model, _ask_tandemind(model, system, user, shape, most, seed=seed))
            except RuntimeError:
                model = TANDEMIND_LOCAL
        else:
            model = TANDEMIND_LOCAL
    if model == TANDEMIND_LOCAL:
        try:
            if not _lent and not card_user():
                return _from(model, _ask_tandemind(model, system, user, shape, most, seed=seed))
        except RuntimeError:
            pass
        model = UNSLOTH  # then Ollama on the processor, which also works while a render has the card
    if model == UNSLOTH:
        for more in (0, 1):
            try:
                return _from(model, _ask_unsloth(model, system, user, shape, most, seed=seed + more, files=files))
            except ValueError:  # cut off before the end
                continue
            except (OSError, RuntimeError, KeyError):  # the card filled up meanwhile
                break
        if not (model := ollama_model(wake=True) or ""):
            raise RuntimeError(f"The writer could not start: the graphics card is busy{f' with {by}' if (by := card_user()) else ''} and Ollama is not on this PC. Try again when the card is free, or use your own words.")
    body = {
        "model": model, "stream": False, "think": False, "format": shape, "keep_alive": keep,
        "options": {"num_gpu": 0, "num_thread": 8, "temperature": 0.4, "seed": seed, "num_ctx": 4096, "num_predict": most},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user, **({"images": [base64.b64encode(f).decode() for f in files]} if files else {})}],
    }
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for again in (False, True):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return _from(model, json.loads(json.load(r)["message"]["content"]))
        except ValueError:  # cut off before the end
            if again:
                raise RuntimeError("The writer gave an answer that could not be read. Try again, or shorten the idea.") from None
            body["options"]["seed"] += 1
            req.data = json.dumps(body).encode()
        except OSError as err:
            raise RuntimeError("The writer (Ollama) stopped answering. Start Ollama and try again, or use your own words.") from err
    raise AssertionError


def _obj(**fields: Any) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields)}


_TEXT = {"type": "string"}


def read_length(text: str) -> float | None:
    """Seconds asked for in the words: "2 minute story", "90 seconds", "1.5 min"."""
    low = re.sub(r'"[^"]*"', " ", text.lower())
    names = "|".join(sorted(map(re.escape, _NUMBERS), key=len, reverse=True))
    found = [(float(n) if n[0].isdigit() else _NUMBERS[n]) * (60 if u.startswith("m") else 1)
             for n, u in re.findall(rf"\b(\d+(?:\.\d+)?|{names})[\s-]*(minutes?|mins?|seconds?|secs?|s)\b(?! (?:ago|later|before|earlier|after|to|late))", low)
             if u != "s" or n[0].isdigit()]
    return min(LONGEST, max(1.0, sum(found[:2]) if re.search(r"min\w* (?:and )?\d+ ?s", low) else found[0])) if found else None


def script_lines(text: str) -> list[tuple[str, str, str]]:
    """(who, feeling, words) of every line written as "Maya [whisper]: ..."; who is empty for the other lines."""
    out = []
    for ln in filter(None, map(str.strip, text.splitlines())):
        m = _LINE.match(ln)
        out.append((m[1].strip(), (m[2] or "").strip(), m[3].strip().strip('"')) if m else ("", "", ln))
    return out


def read_kind(text: str, seconds: float | None) -> str | None:
    """What the words clearly ask for, or None when they do not say."""
    low = re.sub(r'"[^"]*"', " ", text.lower())
    if sum(bool(who) for who, _, _ in script_lines(text)) >= 2 or len(re.findall(r'\b[A-Z]\w+(?:\s*[\[(][^\])]*[\])])?:\s*["“]', text)) >= 2:
        return "drama"
    said = {
        "photo": r"\b(photo(graph)?|picture|portrait|poster|headshot|thumbnail|cover|still image|wallpaper)\b",
        "drama": r"\b(drama|episode|soap)\b",
        "film": r"\b((?:short )?(?:film|movie)|story|trailer|documentary)\b(?! (?:noir|look|style|grain|star|poster))",
        "clip": r"\b(clip|video|animation|shot of|footage)\b",
    }
    hits = [k for k, words in said.items() if re.search(words, low)]
    if "photo" in hits and seconds:
        hits.remove("photo")
    if hits == ["clip"] or not hits:
        return "film" if (seconds or 0) > 15 else "clip" if seconds or hits else None
    return hits[0] if len(hits) == 1 or (len(hits) == 2 and hits[1] == "clip") else None


def _aloud(text: str) -> str:
    """'says that she will find him' is a spoken line too: says "I will find him". Only when it is clear who "she" is: one named person."""
    if len(set(re.findall(r"\b[A-Z][a-z]+(?=(?: and)? [a-z]+s\b)", text)) - _NOT_NAMES) > 1:
        return text
    me = {"she": "I", "he": "I", "her": "my", "his": "my", "is": "am", "has": "have", "wants": "want", "needs": "need", "knows": "know"}

    def line(m: re.Match) -> str:
        first, verb, rest = m[2], m[3], m[4].strip()
        if re.search(r"\b(he|his)\b" if first.lower() == "she" else r"\b(she|her)\b", text[: m.start()], re.I):
            return m[0]
        own = {"she": "her", "he": "his"}[first.lower()]
        rest = re.sub(rf"\b{own}\b(?=\s+[a-z])", "my", rest)
        return f'{m[1]} "I {me.get(verb, verb)}{" " + rest if rest else ""}."'

    return re.sub(r'\b(says|said|whispers|shouts)(?:\s+that)?\s+(she|he)\s+(\w+)([^.!?"“\n]*)[.!?]?', line, text, flags=re.I)


def _mask(text: str) -> tuple[str, list[str]]:
    """Spoken lines out, [1] in: a small model changes or drops them, so it never sees them."""
    said = re.findall(r'"[^"]+"|“[^”]+”', text)
    for i, line in enumerate(said, 1):
        text = text.replace(line, f"[{i}]", 1)
    return text, said


def _unmask(text: str, said: list[str]) -> str:
    for i, line in enumerate(said, 1):
        text = text.replace(f"[{i}]", line)
    return re.sub(r'([.!?]["”])\.', r"\1", re.sub(r"\s*\[\d+\]", "", text))


def _has(name: str, text: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I))


_IMPROVE = '''You help a picture and video app. Answer with kind and better.
kind:
- photo: a still picture (portrait, cover, poster, picture)
- clip: one thing happening, someone moves or does something, seconds long
- drama: named people talking or arguing, an episode
- film: a story with several events, a movie, a minute or longer
better: rewrite the request as one or two plain sentences saying who, what they do, where, and the light. Keep every name. Keep every mark like [1] exactly where it is said. No new people, no new events.
Examples:
"a man runs on the beach" -> clip, "A man runs along a wide sandy beach at the edge of the water, in soft morning light."
"poster of a red car" -> photo, "A red car stands on an empty road, seen from the front, in low evening sun."
"Sam tells Ana the truth. Sam: [1]" -> drama, "Sam faces Ana across a small table in warm lamp light and says [1]"
"a story about a boy who builds a boat, 2 minutes" -> film, "A boy builds a small wooden boat in a sunny yard, then pushes it into the water."'''


def improve(idea: str, names: list[str], model: str) -> dict[str, str]:
    """{"kind", "better", "note"}. better is empty when the model lost a name or a spoken line: then the user's words stay."""
    masked, said = _mask(_aloud(idea))
    got = _ask(model, _IMPROVE, masked, _obj(kind={"type": "string", "enum": list(KINDS)}, better=_TEXT), 200)
    better = str(got["better"]).strip()
    kept = all(better.count(f"[{i}]") == 1 for i in range(1, len(said) + 1)) and all(_has(n, better) for n in names if _has(n, idea))
    return {"kind": got["kind"], "better": _unmask(better, said) if kept else "", "note": "" if kept else "The writer lost a name or a spoken line, so your own words are used."}


_RICHER = {
    "photo": '''You write the description of one photo for a painter who sees only your words. Rewrite the request as three or four plain sentences, 45 to 80 words.
Keep everything the request says: who, what they do, things, clothes, place, mood. Then fill in what is missing, and make it fit together:
- the exact pose, and what the hands do with the thing
- the place, with two or three real things in it
- the clothes with their colours
- where the light comes from and how it falls
- how close the camera is and from which side
It is a still photo: no camera moves, nothing that happens later. Everyone is dressed. No new people.
Example: "eating an apple" with Sam -> "Sam sits on the back step of a small brick house and bites into a red apple, holding it in the right hand while the left rests on the knee. He wears a faded blue denim shirt and grey trousers. Behind him are a green wooden door and a pot of herbs. Low evening sun comes from the left and warms one side of the step. Seen from the waist up, straight on, a few steps away."''',
    "clip": '''You write the description of one short video clip of a few seconds for a film crew that sees only your words. Rewrite the request as three or four plain sentences, 40 to 75 words.
Keep everything the request says, in the same order. Then fill in what is missing: where it is with two real things in it, the clothes with their colours, how the person moves step by step, where the light comes from, and one calm camera: still, or one slow move.
Only what fits in a few seconds: one or two movements. Keep every mark like [1] exactly where it is said: it stands for spoken words. Everyone is dressed. No new people, no new events.
Example: "Sam opens a letter and says [1]" -> "Sam stands at a wooden kitchen table in a grey jumper, morning light coming through the window on the left. He tears open a white envelope, unfolds the letter and reads it with a frown. He looks up and says [1] The camera stays still, showing him from the waist up."''',
    "story": '''You make a story idea clearer for a film maker. You get the events as a numbered list. Write each one again as one or two plain sentences in the present tense, and give back a list of the same length in the same order.
In every event the same people do the same thing as before: if she shows it to him, she still shows it to him. Keep every name and every mark like [1]: it stands for spoken words.
Add only what one can see: where it is, one or two real things, weather or time of day, what the hands do. No thoughts, no past, no reasons, no new people, no new events. Things and clothes stay the same from event to event.
Example: 1. Sam finds a key. 2. He gives it to Ana. -> ["Sam kneels in a dusty attic in the evening light and picks up a small brass key from between the floor boards.", "In the hallway below he holds out the brass key and lays it in Ana's open hand."]''',
    "person": '''You describe how one person looks, for a painter. Answer with one line of short parts with commas between them, 20 to 40 words: hair colour and cut, eyes, shape of the face, skin, build, and one small thing to remember them by.
Keep everything the request says. No clothes, no name, no place, no story. An adult, unless the request gives another age.
Example: "friendly baker" -> "short curly brown hair, warm hazel eyes, round face with laugh lines, light skin with freckles, sturdy build, small gap between the front teeth"''',
    "outfit": '''You describe one new person from head to toe, for a painter. Answer with one line of short parts with commas between them, 25 to 45 words: what they are, hair, face, build, then the clothes with their colours, shoes, and one thing they carry or wear.
Keep everything the request says. No name, no place, no story. An adult, unless the request gives another age.''',
    "clothes": '''You describe one set of clothes, for a painter. Answer with one line of short parts with commas between them, 12 to 30 words: each piece with its colour and cloth, the shoes, one small extra. It covers the body.
Keep everything the request says. No person, no place.''',
    "place": '''You describe one place with nobody in it, for a painter. Answer with two or three plain sentences, 35 to 60 words: what kind of place, how big, walls and floor with colours, four or five real things and where they stand, where the light comes from.
Keep everything the request says. No people, no story.''',
    "mood": '''You describe the mood and atmosphere of a scene for a filmmaker, in 8 to 20 plain words: time of day, weather or air, colour tone, and feeling.
Keep everything the request says. No plot, no people.''',
    "camera": '''You describe how a camera films a scene, in 8 to 20 plain words: framing distance, lens feel, angle, and calm movement.
Keep everything the request says. No plot, no people.''',
    "style": '''You describe the visual look and medium of a picture or film, in 8 to 20 plain words: medium (live-action, film stock, anime, 3D), colour palette, contrast, and texture.
Keep everything the request says. Leave out empty hype words.''',
}
_PLAIN = "\nLeave out empty words like stunning, cinematic, realistic, high quality, detailed skin, no logos. Never describe the face, hair, body or age of a person who has a name."


def improve_words(kind: str, idea: str, people: list[str], model: str, seed: int = 3) -> str:
    """The "Improve my words" button of every page. "" when the writer lost a name or a spoken line: then the user's words stay. Another seed gives another version."""
    if kind == "lines":  # one photo per line
        return "\n".join(improve_words("photo", line, people, model, seed) or line for line in map(str.strip, idea.splitlines()[:12]) if line)
    speaks = kind in ("clip", "story")
    asked, said = _mask(_aloud(idea)) if speaks else (idea, re.findall(r'"([^"]+)"', idea))  # in a picture, words in quotes are written on something
    who = ""
    if kind in ("photo", "clip", "story"):
        who = f"\nIn it: {', '.join(people)}. Call them by name." if people else "\nNobody was picked. If someone does something in the request, say a man or a woman. If nobody is in the request, leave people out."
    if kind == "story":
        events = [e for e in re.split(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+", asked) if e.strip()][:20]
        told = _ask(model, _RICHER[kind] + _PLAIN, "\n".join(f"{i}. {e}" for i, e in enumerate(events, 1)) + who,
                    _obj(events={"type": "array", "items": _TEXT, "minItems": len(events), "maxItems": len(events)}), 150 + 90 * len(events), seed)["events"]
        def whole(e: str, t: str) -> bool:
            names = [n for n in re.findall(r"\b[A-Z][a-z]+\b", e) if n not in _NOT_NAMES and not e.startswith(n)]
            return sorted(re.findall(r"\[\d+\]", e)) == sorted(re.findall(r"\[\d+\]", t)) and all(_has(n, t) for n in names)
        told = [str(t).strip() for t in told] + [""] * len(events)
        better = " ".join(t if t and whole(e, t) else e for e, t in zip(events, told))  # an event that lost something stays as the user wrote it
    else:
        if kind == "clip" and len(asked.split()) <= 25:  # asked for one text, Gemma gives a short request back as it is; part by part it cannot
            parts = _ask(model, _RICHER[kind] + _PLAIN, f"Request: {asked}{who}\nGive one full plain sentence for each part. The action has everything the request says{', and every mark like [1] stands in it' if said else ''}.",
                         _obj(place_and_things=_TEXT, clothes_with_colours=_TEXT, action=_TEXT, light_and_camera=_TEXT), 260, seed)
            better = " ".join(x if x.endswith(("]", "!", "?", ".")) else x + "." for x in (str(v).strip() for v in parts.values()) if x)
        else:
            better = str(_ask(model, _RICHER[kind] + _PLAIN, f"Request: {asked}{who}", _obj(better=_TEXT), 260, seed)["better"]).strip()
    if kind == "photo":  # the small model still likes to move the camera
        better = " ".join(x for x in re.split(r"(?<=[.!?])\s+", better) if not re.search(r"\bcamera\b.*\b(moves?|moving|pans?|panning|zooms?|zooming|tracks?|follows?)\b", x, re.I))
    kept = all(better.count(f"[{i}]") == 1 for i in range(1, len(said) + 1)) if speaks else all(_has(t, better) for t in said)
    if not better or not kept or not all(_has(n, better) for n in people):
        return ""
    return _unmask(better, said) if speaks else better


_PHOTOS = '''You plan a set of photos of one person for social media. Each photo is made separately, by a painter who sees only its own description.
Each photo is one or two plain sentences that start with what the person does ("Sitting on a stone wall ..."). Always say the place, the clothes with their colours, the light, and how it is taken: selfie, mirror selfie, close-up, full length, from far away, from the side, from behind.
Do what the request says: its places, clothes, things and mood go in. When it lists moments, each one gets a photo.
Every photo has another pose, distance and moment. In the same moment the clothes stay the same.
Never describe the face, hair, body or age. No names, no hashtags, no text in the picture. Everyone is dressed.'''


def plan_photos(brief: str, count: int, model: str) -> list[str]:
    """One idea as a list of different photos, each complete in its own words."""
    out: list[str] = []
    while len(out) < count:
        n = min(SHOTS_AT_ONCE, count - len(out))
        done = "Already planned, do not repeat:\n" + "\n".join(f"- {p}" for p in out) + "\n" if out else ""
        got = _ask(model, _PHOTOS, f"Request: {brief}\n{done}Write exactly {n} photo{'s' if n > 1 else ''}.",
                   _obj(photos={"type": "array", "minItems": n, "maxItems": n, "items": _TEXT}), 100 * n + 60)
        out += [" ".join(str(p).split()) for p in got["photos"][:n]] or ["" for _ in range(n)]
    return [p for p in out if p]


_POSTS = '''You plan photos of one person for social media. Each photo is made separately by a painter who sees only its own details.
what: what the person does, one plain sentence that starts with a verb ending in -ing. Things they hold or stand near go in.
place: where, in a few words.
outfit: the clothes with their colours.
light: the light and the time of day, in a few words.
face: the expression and where they look, in a few words.
how: one of: selfie, mirror selfie, close-up, waist up, full length, from far away, from the side, from behind.
caption: a short friendly text to post with it, at most 15 words, in the person's own voice. No hashtags.
Do what the request says: its places, clothes, things and mood go in. When it lists moments, each one gets a photo. In the same moment the clothes stay the same.
Every photo has another pose, distance and moment. Never describe the hair, body or age. No names. Everyone is dressed.'''

POST_PARTS = ("what", "place", "outfit", "light", "face", "how", "caption")


def plan_posts(brief: str, count: int, model: str, done: list[str] | None = None) -> list[dict[str, str]]:
    """One idea as photos whose details can each be changed. done: what was planned before, so it is not repeated."""
    out: list[dict[str, str]] = []
    while len(out) < count:
        n = min(4, count - len(out))
        before = [*(done or []), *(p["what"] for p in out)][-12:]
        said = "Already planned, do not repeat:\n" + "\n".join(f"- {p}" for p in before) + "\n" if before else ""
        got = _ask(model, _POSTS, f"Request: {brief}\n{said}Write exactly {n} photo{'s' if n > 1 else ''}.",
                   _obj(photos={"type": "array", "minItems": n, "maxItems": n, "items": _obj(**dict.fromkeys(POST_PARTS, _TEXT))}), 170 * n + 60)
        new = [{k: " ".join(str(p.get(k, "")).split()) for k in POST_PARTS} for p in got["photos"][:n]]
        if not new:
            break
        out += [p for p in new if p["what"]] or [{**dict.fromkeys(POST_PARTS, ""), "what": brief}]
    return out


_PLAN = '''You plan short films. Answer in plain words.
title: two to four words.
people: everyone who appears, with a name (give one if needed) and a look: age, hair, clothes, in one short phrase. As few people as possible.
places: every place the story needs, each once, as few as possible. name: two to four words. looks: the walls, the furniture, their colours and the light, in one short phrase. No people in it.
scenes: the parts of the story in order. Each has one of the places and what happens there. The first scene shows who it is about and what they want. The middle has a turn. The last scene ends the story clearly.
Keep the user's people and events. Marks like [1] are lines somebody says: keep each one in the scene where it is said.'''

_SHOTS = '''You split one scene of a film into shots. Each shot is a separate short clip of 3 to 6 seconds, made without seeing the other shots.
title: two to four words.
what_happens: one sentence with one action a camera can see. Always use the person's name, never he, she or they. At most two people. No thoughts, no feelings that cannot be seen, no camera words. Say how many people are there by naming each one. When only hands or a thing can be seen, say whose hands they are.
place: one of the places from the list.
speaker and line: who speaks and what they say out loud, at most 12 words. Leave both empty when nobody speaks. Most shots in a film have no line.
Each shot shows something new that follows from the shot before. Never repeat a shot.
Marks like [1] are lines from the user: put the mark alone in line.'''


def write_story(idea: str, kind: str, seconds: float, names: list[str], model: str, said_so: Callable[[str], None] = lambda _: None, cast: list[dict] | None = None) -> dict[str, Any]:
    """{"title", "people": [{name, look}], "shots": [{title, place, what, speaker, line, seconds}], "note"}. said_so gets the step in words and may raise Stopped.
    cast: people [{name, look}] who are in the story already; their looks stay word for word."""
    looks = {p["name"].lower(): p["look"] for p in cast or []}
    names = [*names, *(p["name"] for p in cast or [])]
    masked, lines = _mask(_aloud(idea))
    lines = [l.strip('"“”') for l in lines]
    count = max(2, min(70, round(seconds / 4.5)))
    told = len([s for s in re.split(r"[.!?\n]+\s*", masked) if len(s.split()) > 2])
    parts = max(1, round(count / SHOTS_AT_ONCE), min(count // 3, told))  # a short story may still move to another place
    said_so("Planning the story")
    plan = _ask(
        model, _PLAN,
        f"Idea: {masked}\n{'People to use: ' + ', '.join(names) + chr(10) if names else ''}Write exactly {parts} scene{'s' if parts > 1 else ''}.",
        _obj(title=_TEXT, people={"type": "array", "minItems": 1, "maxItems": 4, "items": _obj(name=_TEXT, look=_TEXT)},
             places={"type": "array", "minItems": 1, "maxItems": min(6, parts + 2), "items": _obj(name=_TEXT, looks=_TEXT)},
             scenes={"type": "array", "minItems": parts, "maxItems": parts, "items": _obj(place=_TEXT, what_happens=_TEXT)}),
        600 + 70 * parts,
    )
    # One text for each place, word for word the same in every shot: the picture of the place is found by it.
    places = {str(p["name"]).strip(): ": ".join(x for x in (str(p["name"]).strip(), str(p["looks"]).strip().rstrip(".")) if x) for p in plan.get("places") or [] if str(p["name"]).strip()}
    people = [{"name": str(p["name"]).strip(), "look": str(p["look"]).strip()} for p in plan["people"] if str(p["name"]).strip()]
    for n in names:
        if not any(p["name"].lower() == n.lower() for p in people):
            people.append({"name": n, "look": ""})
    for p in people:
        p["look"] = looks.get(p["name"].lower()) or p["look"]
    shots: list[dict[str, Any]] = []
    for i, scene in enumerate(plan["scenes"]):
        said_so(f"Writing the shots, part {i + 1} of {parts}")
        n = count * (i + 1) // parts - count * i // parts
        story = "\n".join(f"{j + 1}. {s['place']}: {s['what_happens']}{'   <- split THIS scene' if j == i else ''}" for j, s in enumerate(plan["scenes"]))
        got = _ask(
            model, _SHOTS,
            f"Idea: {masked}\nPeople: {', '.join(p['name'] for p in people)}\nPlaces: {'; '.join(places) or 'as in the scenes'}\nScenes:\n{story}\n"
            + (f"The shot before: {shots[-1]['what']}\n" if shots else "")
            + ("This is a drama: people talk in at least half of the shots, one speaker in each shot.\n" if kind == "drama" else "")
            + f"Write exactly {n} shots for scene {i + 1}.",
            _obj(shots={"type": "array", "minItems": n, "maxItems": n, "items": _obj(title=_TEXT, place={"type": "string", "enum": list(places)} if places else _TEXT, what_happens=_TEXT, speaker=_TEXT, line=_TEXT)}),
            120 * n + 100,
        )
        shots += [{"title": s["title"], "place": places.get(s["place"], s["place"]), "what": s["what_happens"], "speaker": s["speaker"], "line": s["line"]} for s in got["shots"]]
    # Somebody the model wrote about but left off its list, or the user named: they need a face too.
    everything = " ".join([idea, *(str(s["what"]) for s in shots)])
    for name in _first_names([str(s["what"]) for s in shots], everything):
        if (_has(name, idea) or sum(_has(name, str(s["what"])) for s in shots) > 1) and not any(_has(name, p["name"]) for p in people):
            people.append({"name": name, "look": ""})
    put = _put_back(shots, masked, [p["name"] for p in people], len(lines))
    _as_written(shots, masked, [p["name"] for p in people])
    return {
        "title": str(plan["title"]).strip(' "'), "people": people, "shots": tidy(shots, [p["name"] for p in people], seconds, lines),
        "note": "The writer missed a line, so it was put back: " + ", ".join(f'"{lines[i - 1]}"' for i in put) + ". Check that the right person says it." if put else "",
    }


def _first_names(sentences: list[str], everything: str) -> list[str]:
    """Names that open a sentence. A word that is also written small somewhere ("With", "Returning") is no name."""
    first = dict.fromkeys(m[1] for s in sentences if (m := re.match(r"([A-Z][a-z]+)(?:'s)?\b", s)))
    return [n for n in first if n not in _NOT_NAMES and not (n.endswith("ing") and len(n) > 5) and not re.search(rf"\b{n.lower()}\b", everything)]


_NOT_NAMES = {"With", "After", "Before", "While", "When", "From", "Now", "Later", "Finally", "Once", "By", "Near", "Next", "There", "This", "Slowly", "Quickly", "A", "An", "The", "In", "On", "At", "As", "Inside", "Outside", "Two", "Both", "His", "Her", "Their", "He", "She", "They", "It", "Then", "Suddenly", "Close", "Someone", "Another"}


def _put_back(shots: list[dict], masked: str, names: list[str], count: int) -> list[int]:
    """Every [n] the model dropped goes to the shot at the same point of the story, said by the last person named before it."""
    put = []
    for i in range(1, count + 1):
        mark = f"[{i}]"
        if any(mark in f"{s['what']} {s['line']}" for s in shots):
            continue
        before = masked[: masked.index(mark)]
        near = max(names, key=lambda n: max((m.end() for m in re.finditer(rf"(?<!\w){re.escape(n)}(?!\w)", before[-40:], re.I)), default=-1), default="")
        who = near if near and _has(near, before[-40:]) else (names or [""])[0]
        at = round(len(before) / max(1, len(masked)) * (len(shots) - 1))
        made_up = [j for j, s in enumerate(shots) if str(s["speaker"]).strip().lower() == who.lower() and str(s["line"]).strip() and "[" not in str(s["line"])]
        if made_up:  # the user's own line instead of the one the model invented for this person
            shots[min(made_up, key=lambda j: abs(j - at))]["line"] = mark
            put.append(i)
            continue
        shot = {"title": f"{who} speaks", "place": shots[at]["place"], "what": f"{who} speaks", "speaker": who, "line": mark}
        if shots[at]["line"].strip() or not _has(who, str(shots[at]["what"])):
            shots.insert(at + 1, shot)
        else:
            shots[at].update(speaker=who, line=mark)
        put.append(i)
    return put


def _as_written(shots: list[dict], masked: str, names: list[str]) -> None:
    """Every line of the user in the shot that shows its sentence, in the user's order, said by the person the user gave it to.

    The model swapped "Open it." and the answer, and put both behind the shots they belong to."""
    held = [i for i, s in enumerate(shots) if re.search(r"\[\d+\]", str(s["line"]))]
    marks = sorted((m for i in held for m in re.findall(r"\[\d+\]", str(shots[i]["line"]))), key=lambda m: int(m[1:-1]))
    if len(marks) != len(held) or any("[" in str(s["what"]) for s in shots):
        return  # two lines in one shot, or a line inside the action: left as the model wrote it
    words = [set(re.findall(r"\w{4,}", str(s["what"]).lower())) for s in shots]
    who, plan, last = [], [], -1
    for k, mark in enumerate(marks):
        before, after = masked.split(mark, 1)
        clause = re.split(r"(?<=[.!?\]])\s+(?=[A-Z\[])|\n", before + mark)[-1]
        first = sorted((m.start(), n) for n in names if (m := re.search(rf"(?<!\w){re.escape(n)}(?!\w)", clause, re.I)))
        told = first[0][1] if first else next((n for n in names if re.match(rf"\W*(?:says?|asks?|whispers?|shouts?|replies)\s+{re.escape(n)}(?!\w)", after, re.I)), "")
        skip = {n.lower() for n in names} | {"says", "said", "asks", "with"}
        about = set(re.findall(r"\w{4,}", clause.lower())) - skip
        room = range(last + 1, len(shots) - (len(marks) - k - 1))
        best = max(room, key=lambda i: (len(about & words[i]), i == held[k], -i))
        last = best if about & words[best] else max(held[k], last + 1) if max(held[k], last + 1) in room else best
        plan.append(last)
        who.append(told or shots[held[k]]["speaker"])
    for i in held:
        shots[i].update(line="", speaker="")
    for i, mark, name in zip(plan, marks, who, strict=True):
        shots[i].update(line=mark, speaker=name)
    for i in set(held) - set(plan):  # "Lena speaks." without a line makes the video model invent words
        shots[i]["what"] = re.sub(r"\b(?:speaks?|talks?|says|replies|answers)\b[^.]*", "listens", str(shots[i]["what"]))


def tidy(shots: list[dict], names: list[str], seconds: float, lines: list[str]) -> list[dict]:
    """Names instead of "she", real speakers only, time to say each line, and about the length asked for."""
    out, last = [], names[0] if names else ""
    for s in shots:
        marks = re.findall(r"\[\d+\]", str(s["line"]))  # the user's line is said as written, with nothing added
        what, line = str(s["what"]).strip(), _unmask(" ".join(marks) or str(s["line"]), lines).strip().strip('"“”').strip()
        if len(line) > 1 and line[0] == line[-1] == "'":
            line = line[1:-1].strip()
        what = re.sub(r"\s*(?<!\w)'[^\n]{6,}?[,.!?]'(?!\w)[^.!?]*[.!?]?", "", what).strip() or f"{s['speaker'] or 'Someone'} speaks"  # speech belongs in line only
        what = re.sub(r',?\s*(?:and\s+)?(?:says|asks|whispers|shouts|replies)[,:]?\s*"[^"]*"', "", what).strip() or f"{s['speaker'] or 'Someone'} looks up"
        what = _unmask(what, lines)
        speaker = next((n for n in names if n.lower() == str(s["speaker"]).strip().lower()), "")
        if line.lower() in ("none", "empty", "n/a", "-", "silent") or not re.search(r"\w", line):
            line = ""
        here = [n for n in names if _has(n, what)]
        if (not here or re.match(r"(he|she)\b", what, re.I)) and (speaker or last):
            what = re.sub(r"\b(he|she|they)\b", speaker or last, what, count=1, flags=re.I)
            here = [n for n in names if _has(n, what)]
        last = (here or [speaker or last])[0]
        if line and not speaker:
            speaker = here[0] if len(here) == 1 else ""
        talk = len(line.split()) / 2.5 + 1 if line and speaker else 0
        out.append({"title": str(s["title"]).strip(' "')[:80] or "Shot", "place": str(s["place"]).strip().rstrip("."), "what": what.rstrip(".") + ".",
                    "speaker": speaker if line else "", "line": line if speaker else "", "seconds": max(3.0, talk)})
    fill = (seconds - sum(s["seconds"] for s in out)) / max(1, len(out))
    for s in out:
        s["seconds"] = round(max(3.0, min(8.0, s["seconds"] + max(0.0, fill))) * 2) / 2
    return out


def joined(shots: list[dict], together: float = 12.5) -> list[dict]:
    """Scenes that follow each other in one place become one clip with cuts. In clips of their own she sat in another chair, or looked older, after every cut.

    together: seconds in one clip. Three scenes of 4 s took 124 s this way and 290 s as three clips; a shorter clip is drawn larger.
    """
    out: list[dict] = []
    for place, scenes in itertools.groupby(shots, key=lambda s: s.get("place") or ""):
        scenes = [{**s, "seconds": float(s.get("seconds") or 4)} for s in scenes]
        whole = sum(s["seconds"] for s in scenes)
        fair = whole / math.ceil(whole / together)  # 16 s become 8 and 8, not 12 and 4
        last = None
        for s in scenes:
            if last and place and last["seconds"] < fair and last["seconds"] + s["seconds"] <= together:
                last["what"] = f"{last['what']} Cut at {last['seconds']:g} s: {shot_words({**s, 'place': ''})}"
                last["seconds"] += s["seconds"]
            else:
                last = {**s, "what": shot_words(s), "speaker": "", "line": ""}
                out.append(last)
    return out


def from_script(text: str) -> list[dict]:
    """The user's own lines, one shot each, unchanged."""
    rows, shots, place = script_lines(text), [], ""
    if not any(who for who, _, _ in rows):
        rows = [("", "", p.strip()) for _, _, ln in rows for p in re.split(r'(?:(?<=[.!?])|(?<=[.!?]["”]))\s+(?=[A-Z@"])', ln) if p.strip()]
    for who, feeling, words in rows:
        what = f"{who} speaks{', ' + feeling if feeling else ''}." if who else words.rstrip(".") + "."
        spoken = words if who else " ".join(re.findall(r'"([^"]+)"', words))
        shots.append({"title": " ".join(re.sub(r"[^\w\s']", "", words).split()[:4]) or "Shot", "place": place, "what": what, "speaker": who, "line": words if who else "",
                      "seconds": min(15.0, max(3.0, round((len(spoken.split()) / 2.5 + 1) * 2) / 2 if spoken else 4.0))})
    return shots


def shot_words(shot: dict) -> str:
    """One shot as the text the video model gets and the user can edit."""
    parts = [str(shot.get("what") or "").strip().rstrip(".")]
    line = str(shot.get("line") or "").strip().replace('"', "'")
    if line and shot.get("speaker"):
        parts.append(f"Medium shot, {str(shot['speaker']).strip()}'s face is in view")  # else a man said his line while the camera looked at his hands
        parts.append(f'{str(shot["speaker"]).strip()} says "{line}"')
    if str(shot.get("place") or "").strip() and "Setting: " not in parts[0]:
        parts.append(f"Setting: {str(shot['place']).strip().rstrip('.')}")
    return re.sub(r'([.!?]")\.', r"\1", ". ".join(p for p in parts if p) + ".")
