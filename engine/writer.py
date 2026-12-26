"""The Director's writer: sorts an idea (photo, clip, drama or film), improves its words and splits a story into shots.

It asks a language model in Ollama on this PC, on the processor only, so the graphics card stays free for renders.
Nothing here starts a render: the user sees and changes the plan first."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable

OLLAMA = "http://127.0.0.1:11434"
MODELS = ("hermes3:8b", "llama3.2:3b")  # tested, best first
KINDS = ("photo", "clip", "drama", "film")
USUAL_SECONDS = {"photo": 0, "clip": 5, "drama": 30, "film": 60}
LONGEST = 300
SHOTS_AT_ONCE = 6  # a small model loses the story in one long answer, so it writes scene by scene

_LINE = re.compile(r"^\s*@?([A-Za-z][A-Za-z0-9 _'-]{0,28}?)(?:\s*[\[(]([^\])]+)[\])])?\s*:\s*(\S.*)$")
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "half a": 0.5, "couple of": 2, "a couple of": 2}


class Stopped(Exception):
    pass


def writer_model() -> str | None:
    """The best tested model Ollama has, or None when Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            have = {m["name"] for m in json.load(r)["models"]}
    except (OSError, ValueError, KeyError):
        return None
    return next((m for m in MODELS if m in have), None)


def _ask(model: str, system: str, user: str, shape: dict, most: int) -> dict:
    body = {
        "model": model, "stream": False, "format": shape, "keep_alive": "2m",
        "options": {"num_gpu": 0, "num_thread": 8, "temperature": 0.4, "seed": 3, "num_ctx": 4096, "num_predict": most},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for again in (False, True):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.loads(json.load(r)["message"]["content"])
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
    masked, said = _mask(idea)
    got = _ask(model, _IMPROVE, masked, _obj(kind={"type": "string", "enum": list(KINDS)}, better=_TEXT), 200)
    better = str(got["better"]).strip()
    kept = all(better.count(f"[{i}]") == 1 for i in range(1, len(said) + 1)) and all(_has(n, better) for n in names if _has(n, idea))
    return {"kind": got["kind"], "better": _unmask(better, said) if kept else "", "note": "" if kept else "The writer lost a name or a spoken line, so your own words are used."}


_PLAN = '''You plan short films. Answer in plain words.
title: two to four words.
people: everyone who appears, with a name (give one if needed) and a look: age, hair, clothes, in one short phrase. As few people as possible.
scenes: the parts of the story in order. Each has one place and what happens there. The first scene shows who it is about and what they want. The middle has a turn. The last scene ends the story clearly.
Keep the user's people and events. Marks like [1] are lines somebody says: keep each one in the scene where it is said.'''

_SHOTS = '''You split one scene of a film into shots. Each shot is a separate short clip of 3 to 6 seconds, made without seeing the other shots.
title: two to four words.
what_happens: one sentence with one action a camera can see. Always use the person's name, never he, she or they. At most two people. No thoughts, no feelings that cannot be seen, no camera words.
place: where it is and the light, in a few words. The same words for every shot in the same place.
speaker and line: who speaks and what they say out loud, at most 12 words. Leave both empty when nobody speaks. Most shots in a film have no line.
Each shot shows something new that follows from the shot before. Never repeat a shot.
Marks like [1] are lines from the user: put the mark alone in line.'''


def write_story(idea: str, kind: str, seconds: float, names: list[str], model: str, said_so: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    """{"title", "people": [{name, look}], "shots": [{title, place, what, speaker, line, seconds}], "note"}. said_so gets the step in words and may raise Stopped."""
    masked, lines = _mask(idea)
    lines = [l.strip('"“”') for l in lines]
    count = max(2, min(70, round(seconds / 4.5)))
    parts = max(1, round(count / SHOTS_AT_ONCE))
    said_so("Planning the story")
    plan = _ask(
        model, _PLAN,
        f"Idea: {masked}\n{'People to use: ' + ', '.join(names) + chr(10) if names else ''}Write exactly {parts} scene{'s' if parts > 1 else ''}.",
        _obj(title=_TEXT, people={"type": "array", "minItems": 1, "maxItems": 4, "items": _obj(name=_TEXT, look=_TEXT)},
             scenes={"type": "array", "minItems": parts, "maxItems": parts, "items": _obj(place=_TEXT, what_happens=_TEXT)}),
        400 + 70 * parts,
    )
    people = [{"name": str(p["name"]).strip(), "look": str(p["look"]).strip()} for p in plan["people"] if str(p["name"]).strip()]
    for n in names:
        if not any(p["name"].lower() == n.lower() for p in people):
            people.append({"name": n, "look": ""})
    shots: list[dict[str, Any]] = []
    for i, scene in enumerate(plan["scenes"]):
        said_so(f"Writing the shots, part {i + 1} of {parts}")
        n = count * (i + 1) // parts - count * i // parts
        story = "\n".join(f"{j + 1}. {s['place']}: {s['what_happens']}{'   <- split THIS scene' if j == i else ''}" for j, s in enumerate(plan["scenes"]))
        got = _ask(
            model, _SHOTS,
            f"Idea: {masked}\nPeople: {', '.join(p['name'] for p in people)}\nScenes:\n{story}\n"
            + (f"The shot before: {shots[-1]['what']}\n" if shots else "")
            + ("This is a drama: people talk in at least half of the shots, one speaker in each shot.\n" if kind == "drama" else "")
            + f"Write exactly {n} shots for scene {i + 1}.",
            _obj(shots={"type": "array", "minItems": n, "maxItems": n, "items": _obj(title=_TEXT, place=_TEXT, what_happens=_TEXT, speaker=_TEXT, line=_TEXT)}),
            120 * n + 100,
        )
        shots += [{"title": s["title"], "place": s["place"], "what": s["what_happens"], "speaker": s["speaker"], "line": s["line"]} for s in got["shots"]]
    # Somebody the model wrote about but left off its list, or the user named: they need a face too.
    for name in dict.fromkeys(m[1] for s in shots if (m := re.match(r"([A-Z][a-z]+)(?:'s)?\b", str(s["what"]))) and m[1] not in _NOT_NAMES):
        if (_has(name, idea) or sum(_has(name, str(s["what"])) for s in shots) > 1) and not any(_has(name, p["name"]) for p in people):
            people.append({"name": name, "look": ""})
    put = _put_back(shots, masked, [p["name"] for p in people], len(lines))
    return {
        "title": str(plan["title"]).strip(' "'), "people": people, "shots": tidy(shots, [p["name"] for p in people], seconds, lines),
        "note": "The writer missed a line, so it was put back: " + ", ".join(f'"{lines[i - 1]}"' for i in put) + ". Check that the right person says it." if put else "",
    }


_NOT_NAMES = {"A", "An", "The", "In", "On", "At", "As", "Inside", "Outside", "Two", "Both", "His", "Her", "Their", "He", "She", "They", "It", "Then", "Suddenly", "Close", "Someone", "Another"}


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


def tidy(shots: list[dict], names: list[str], seconds: float, lines: list[str]) -> list[dict]:
    """Names instead of "she", real speakers only, time to say each line, and about the length asked for."""
    out, last = [], names[0] if names else ""
    for s in shots:
        marks = re.findall(r"\[\d+\]", str(s["line"]))  # the user's line is said as written, with nothing added
        what, line = str(s["what"]).strip(), _unmask(" ".join(marks) or str(s["line"]), lines).strip().strip('"“”').strip()
        if len(line) > 1 and line[0] == line[-1] == "'":
            line = line[1:-1].strip()
        what = re.sub(r"\s*(?<!\w)'[^\n]{6,}?[,.!?]'(?!\w)[^.!?]*[.!?]?", "", what).strip() or f"{s['speaker'] or 'Someone'} speaks"  # speech belongs in line only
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
        parts.append(f'{str(shot["speaker"]).strip()} says "{line}"')
    if str(shot.get("place") or "").strip():
        parts.append(f"Setting: {str(shot['place']).strip().rstrip('.')}")
    return re.sub(r'([.!?]")\.', r"\1", ". ".join(p for p in parts if p) + ".")
