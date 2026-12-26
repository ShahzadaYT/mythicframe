"""Zero-LLM Cinematic Blueprint & Beat-Card Director (pure stdlib, 0 MB extra VRAM).

Combines:
  1. Deterministic genre shot grammars (6 curated blueprints with proven pacing).
  2. Keyword / @tag / dialogue extraction mapped to camera, lens, lighting, and duration.
  3. Editable Beat-Card compilation via the existing model-aware prompt compiler.
"""

from __future__ import annotations

import re
from typing import Any

from engine.prompt_compiler import _infer_family, compile_model_prompt

BEAT_ROLES: list[str] = [
    "HOOK",
    "ESTABLISHING",
    "DIALOGUE",
    "ACTION",
    "INSERT",
    "CLIFFHANGER",
    "OUTRO",
]

CAMERA_MOVES: list[str] = [
    "slow dolly push-in",
    "static locked tripod",
    "handheld tracking follow",
    "low-angle crane rise",
    "whip pan reveal",
    "smooth orbital arc",
    "aerial drone glide",
    "over-the-shoulder drift",
]

LENS_CHOICES: list[str] = [
    "24mm wide",
    "35mm cinema",
    "50mm natural",
    "85mm portrait",
    "100mm macro",
]

LIGHTING_CHOICES: list[str] = [
    "moody neon rain reflections",
    "golden hour rim light",
    "soft overcast window light",
    "high-contrast noir chiaroscuro",
    "cool cyan twilight",
    "warm practical tungsten",
    "crisp studio key light",
]

DIRECTOR_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "id": "noir_thriller",
        "name": "Noir Thriller",
        "tagline": "Rain, shadows, tension close-ups, cliffhanger ending.",
        "default_aspect": "16:9",
        "default_style": "Noir Cinematic",
        "sample_story": (
            "@maya waits on a rain-slicked rooftop overlooking the neon city. "
            "She checks the encrypted ledger as distant sirens echo. "
            "Maya [whisper]: He knows we took it. "
            "@kai steps from the shadows beside the stairwell and watches the elevator light turn red."
        ),
        "beats": [
            {"role": "HOOK", "title": "Cold Open", "camera": "slow dolly push-in", "lens": "35mm cinema", "lighting": "moody neon rain reflections", "mood": "tense", "duration_sec": 3.0},
            {"role": "ESTABLISHING", "title": "Location World", "camera": "low-angle crane rise", "lens": "24mm wide", "lighting": "cool cyan twilight", "mood": "atmospheric", "duration_sec": 3.5},
            {"role": "DIALOGUE", "title": "Turn / Reveal", "camera": "over-the-shoulder drift", "lens": "85mm portrait", "lighting": "high-contrast noir chiaroscuro", "mood": "whispered tension", "duration_sec": 3.5},
            {"role": "INSERT", "title": "Key Clue", "camera": "static locked tripod", "lens": "100mm macro", "lighting": "warm practical tungsten", "mood": "suspense", "duration_sec": 2.0},
            {"role": "CLIFFHANGER", "title": "Final Cut", "camera": "handheld tracking follow", "lens": "50mm natural", "lighting": "moody neon rain reflections", "mood": "urgent", "duration_sec": 3.0},
        ],
    },
    {
        "id": "product_commercial",
        "name": "Product Commercial",
        "tagline": "Hero macro, texture beats, lifestyle proof, clean end card.",
        "default_aspect": "16:9",
        "default_style": "Commercial",
        "sample_story": (
            "Morning sunlight hits a matte-black espresso machine on travertine stone. "
            "Rich golden crema pours in slow motion with rising steam curl. "
            "A creator lifts the ceramic cup and smiles beside the sunlit kitchen window."
        ),
        "beats": [
            {"role": "HOOK", "title": "Hero Flash", "camera": "smooth orbital arc", "lens": "100mm macro", "lighting": "crisp studio key light", "mood": "premium", "duration_sec": 2.5},
            {"role": "INSERT", "title": "Material Detail", "camera": "slow dolly push-in", "lens": "100mm macro", "lighting": "golden hour rim light", "mood": "tactile", "duration_sec": 2.5},
            {"role": "ACTION", "title": "In-Use Proof", "camera": "handheld tracking follow", "lens": "35mm cinema", "lighting": "soft overcast window light", "mood": "effortless", "duration_sec": 3.0},
            {"role": "OUTRO", "title": "Clean Hero End", "camera": "static locked tripod", "lens": "50mm natural", "lighting": "crisp studio key light", "mood": "minimal", "duration_sec": 2.5},
        ],
    },
    {
        "id": "scifi_trailer",
        "name": "Sci-Fi Trailer",
        "tagline": "Monumental scale, escalating pulse, awe reveal.",
        "default_aspect": "16:9",
        "default_style": "Sci-Fi",
        "sample_story": (
            "@aris crosses a silent salt flat toward a towering obsidian monolith humming under twin moons. "
            "Holographic dust drifts across her visor as the structure splits open. "
            "She raises her flare and steps inside the glowing corridor."
        ),
        "beats": [
            {"role": "ESTABLISHING", "title": "Vast Scale", "camera": "aerial drone glide", "lens": "24mm wide", "lighting": "cool cyan twilight", "mood": "awe", "duration_sec": 4.0},
            {"role": "HOOK", "title": "Anomaly Pulse", "camera": "slow dolly push-in", "lens": "35mm cinema", "lighting": "moody neon rain reflections", "mood": "mysterious", "duration_sec": 3.0},
            {"role": "DIALOGUE", "title": "Human Reaction", "camera": "static locked tripod", "lens": "85mm portrait", "lighting": "golden hour rim light", "mood": "wonder", "duration_sec": 2.5},
            {"role": "ACTION", "title": "Escalation", "camera": "whip pan reveal", "lens": "24mm wide", "lighting": "cool cyan twilight", "mood": "kinetic", "duration_sec": 3.0},
            {"role": "CLIFFHANGER", "title": "Blackout Title Beat", "camera": "low-angle crane rise", "lens": "35mm cinema", "lighting": "high-contrast noir chiaroscuro", "mood": "epic", "duration_sec": 3.0},
        ],
    },
    {
        "id": "mini_doc",
        "name": "Mini-Doc",
        "tagline": "Authentic hands-on craft, natural light, warm voice rhythm.",
        "default_aspect": "16:9",
        "default_style": "Documentary",
        "sample_story": (
            "Inside a quiet woodshop at sunrise, @sam sharpens a hand plane by the open window. "
            "Shavings curl off walnut timber as he checks the grain. "
            "He carries the finished chair outside into warm afternoon air."
        ),
        "beats": [
            {"role": "ESTABLISHING", "title": "Morning Space", "camera": "static locked tripod", "lens": "24mm wide", "lighting": "soft overcast window light", "mood": "grounded", "duration_sec": 3.5},
            {"role": "INSERT", "title": "Hands & Craft", "camera": "handheld tracking follow", "lens": "50mm natural", "lighting": "warm practical tungsten", "mood": "intimate", "duration_sec": 3.0},
            {"role": "DIALOGUE", "title": "Portrait Beat", "camera": "slow dolly push-in", "lens": "85mm portrait", "lighting": "soft overcast window light", "mood": "honest", "duration_sec": 3.5},
            {"role": "OUTRO", "title": "Quiet Resolution", "camera": "smooth orbital arc", "lens": "35mm cinema", "lighting": "golden hour rim light", "mood": "warm", "duration_sec": 3.5},
        ],
    },
    {
        "id": "music_video",
        "name": "Music Video",
        "tagline": "Kinetic cuts, color contrast, energy peak.",
        "default_aspect": "9:16",
        "default_style": "Stylized",
        "sample_story": (
            "@nova dances through an empty neon subway corridor at midnight. "
            "Reflections ripple across wet tile floors while overhead lights strobe in rhythm. "
            "She sprints up the stairs into a glowing skyline sunrise."
        ),
        "beats": [
            {"role": "HOOK", "title": "Beat Drop Intro", "camera": "whip pan reveal", "lens": "24mm wide", "lighting": "moody neon rain reflections", "mood": "electric", "duration_sec": 2.0},
            {"role": "ACTION", "title": "Verse Motion", "camera": "handheld tracking follow", "lens": "35mm cinema", "lighting": "cool cyan twilight", "mood": "kinetic", "duration_sec": 2.5},
            {"role": "INSERT", "title": "Texture Flash", "camera": "smooth orbital arc", "lens": "100mm macro", "lighting": "warm practical tungsten", "mood": "hypnotic", "duration_sec": 1.5},
            {"role": "ACTION", "title": "Chorus Peak", "camera": "low-angle crane rise", "lens": "24mm wide", "lighting": "moody neon rain reflections", "mood": "explosive", "duration_sec": 2.5},
            {"role": "OUTRO", "title": "Fade Hold", "camera": "slow dolly push-in", "lens": "85mm portrait", "lighting": "golden hour rim light", "mood": "euphoric", "duration_sec": 3.0},
        ],
    },
    {
        "id": "romance_drama",
        "name": "Vertical Short Drama",
        "tagline": "9:16 shot/reverse-shot dialogue with emotional hook.",
        "default_aspect": "9:16",
        "default_style": "Cinematic",
        "sample_story": (
            "@elena meets @marcus in a quiet corner cafe before the last train departs. "
            "Elena [soft]: You never told me you were leaving tonight. "
            "Marcus [hesitant]: If I had, I would never have bought the ticket."
        ),
        "beats": [
            {"role": "HOOK", "title": "Emotional Close-Up", "camera": "slow dolly push-in", "lens": "85mm portrait", "lighting": "warm practical tungsten", "mood": "bittersweet", "duration_sec": 3.0},
            {"role": "ESTABLISHING", "title": "Two-Shot World", "camera": "static locked tripod", "lens": "35mm cinema", "lighting": "soft overcast window light", "mood": "quiet", "duration_sec": 3.0},
            {"role": "DIALOGUE", "title": "Shot A", "camera": "over-the-shoulder drift", "lens": "85mm portrait", "lighting": "warm practical tungsten", "mood": "vulnerable", "duration_sec": 3.5},
            {"role": "DIALOGUE", "title": "Reverse Shot B", "camera": "over-the-shoulder drift", "lens": "85mm portrait", "lighting": "golden hour rim light", "mood": "longing", "duration_sec": 3.5},
            {"role": "CLIFFHANGER", "title": "Unanswered Look", "camera": "slow dolly push-in", "lens": "50mm natural", "lighting": "cool cyan twilight", "mood": "unresolved", "duration_sec": 3.0},
        ],
    },
]

_BP_BY_ID = {bp["id"]: bp for bp in DIRECTOR_BLUEPRINTS}
_DIALOGUE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _'-]{0,24})\s*(?:\[([^\]]+)\])?\s*:\s*(.+)$")
_TAG_RE = re.compile(r"@([A-Za-z0-9_\-]+)")

_LIGHTING_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("rain", "neon", "midnight", "alley"), "moody neon rain reflections"),
    (("golden", "sunset", "sunrise", "dawn"), "golden hour rim light"),
    (("noir", "shadow", "dark", "stairwell"), "high-contrast noir chiaroscuro"),
    (("cafe", "lamp", "candle", "tungsten", "cozy"), "warm practical tungsten"),
    (("window", "morning", "overcast", "studio"), "soft overcast window light"),
    (("twilight", "blue hour", "moon", "dusk"), "cool cyan twilight"),
]

_CAMERA_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("run", "sprint", "chase", "dance", "fight"), "handheld tracking follow"),
    (("sky", "city", "desert", "salt flat", "mountain"), "aerial drone glide"),
    (("whisper", "smile", "tears", "eyes", "look"), "slow dolly push-in"),
    (("reveal", "explode", "flash", "open"), "whip pan reveal"),
]


def list_director_meta() -> dict[str, Any]:
    return {
        "blueprints": DIRECTOR_BLUEPRINTS,
        "roles": BEAT_ROLES,
        "cameras": CAMERA_MOVES,
        "lenses": LENS_CHOICES,
        "lighting": LIGHTING_CHOICES,
    }


def _infer_override(text: str, table: list[tuple[tuple[str, ...], str]], fallback: str) -> str:
    low = text.lower()
    for keys, choice in table:
        if any(k in low for k in keys):
            return choice
    return fallback


def _split_story_units(story: str) -> list[str]:
    raw_lines = [ln.strip() for ln in re.split(r"[\n]+", story.strip()) if ln.strip()]
    units: list[str] = []
    for ln in raw_lines:
        if _DIALOGUE_RE.match(ln):
            units.append(ln)
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", ln) if p.strip()]
        units.extend(parts or [ln])
    return units


def plan_director_storyboard(
    story: str,
    *,
    blueprint_id: str = "noir_thriller",
    model: str = "auto",
    cast: str = "",
    location: str = "",
    aspect: str | None = None,
) -> dict[str, Any]:
    """Deterministically plan a cinematic storyboard from a story brief (0 ms, zero LLM)."""
    bp = _BP_BY_ID.get(blueprint_id, DIRECTOR_BLUEPRINTS[0])
    clean_story = (story or "").strip() or bp["sample_story"]
    eff_aspect = aspect or bp["default_aspect"]

    tags = []
    for t in _TAG_RE.findall(clean_story):
        if t not in tags:
            tags.append(t)
    cast_list = [c.strip() for c in cast.split(",") if c.strip()]
    if not cast_list:
        cast_list = [t.capitalize() for t in tags[:4]]

    units = _split_story_units(clean_story)
    dialogue_lines: list[tuple[str, str, str]] = []
    for u in units:
        m = _DIALOGUE_RE.match(u)
        if m:
            dialogue_lines.append((m.group(1).strip(), (m.group(2) or "").strip(), m.group(3).strip()))

    planned_beats: list[dict[str, Any]] = []
    beats = bp["beats"]
    if len(units) >= 3:  # one shot for everything that happens; the kind of film gives the opening, the ending and the looks in between
        middle = beats[1:-1] or beats
        beats = [beats[0], *(middle[i % len(middle)] for i in range(len(units) - 2)), beats[-1]]
    told = len(units) == len(beats)
    for idx, tpl in enumerate(beats):
        raw_action = units[idx * len(units) // len(beats)]  # a one-line idea is shown from several sides, never back in time
        dialogue_text = ""
        m = _DIALOGUE_RE.match(raw_action)
        if m:
            speaker, emo, line = m.group(1).strip(), (m.group(2) or "").strip(), m.group(3).strip()
            emo_tag = f" ({emo})" if emo else ""
            raw_action = f"{speaker}{emo_tag} reacts and speaks in close-up"
            dialogue_text = f"{speaker}: {line}"
        elif not told and tpl["role"] == "DIALOGUE" and dialogue_lines:
            speaker, emo, line = dialogue_lines[idx % len(dialogue_lines)]
            dialogue_text = f"{speaker}: {line}"

        if 1 < len(cast_list) <= 3 and not all(c.lower() in raw_action.lower() for c in cast_list):
            # Each shot is made alone: "they" says who only when the names are in it, else one person is drawn twice.
            raw_action = re.sub(r"\bthey\b", " and ".join(cast_list), raw_action, count=1, flags=re.I)

        camera = _infer_override(raw_action, _CAMERA_KEYWORDS, tpl["camera"])
        lighting = _infer_override(raw_action, _LIGHTING_KEYWORDS, beats[0]["lighting"])  # one light for the whole film

        beat = {
            "index": idx + 1,
            "role": "DIALOGUE" if dialogue_text else "ACTION" if told and tpl["role"] == "DIALOGUE" else tpl["role"],
            "title": tpl["title"],
            "action": raw_action,
            "dialogue": dialogue_text,
            "camera": camera,
            "lens": tpl["lens"],
            "lighting": lighting,
            "mood": tpl["mood"],
            "duration_sec": max(float(tpl["duration_sec"]), min(15.0, round(len(dialogue_text.split()) / 2.5 + 1, 1))),  # time to say the line
        }
        planned_beats.append(beat)

    compiled = compile_beat_cards(
        planned_beats,
        model=model,
        cast=", ".join(cast_list),
        location=location.strip(),
        style=bp["default_style"],
    )
    total_dur = round(sum(float(b["duration_sec"]) for b in compiled), 2)
    return {
        "blueprint": {"id": bp["id"], "name": bp["name"], "tagline": bp["tagline"], "default_style": bp["default_style"]},
        "model": model,
        "aspect": eff_aspect,
        "cast_list": cast_list,
        "location": location.strip(),
        "tags_found": tags,
        "beats": compiled,
        "total_duration_sec": total_dur,
    }


def compile_beat_cards(
    beats: list[dict[str, Any]],
    *,
    model: str = "auto",
    cast: str = "",
    location: str = "",
    style: str = "",
) -> list[dict[str, Any]]:
    """Compile editable Beat Cards into model-optimal prompts using prompt_compiler."""
    out: list[dict[str, Any]] = []
    family = _infer_family(model, "t2v")
    for idx, b in enumerate(beats):
        action = str(b.get("action") or b.get("title") or "Cinematic beat").strip()
        lens = str(b.get("lens") or "35mm cinema").strip()
        camera = str(b.get("camera") or "slow dolly push-in").strip()
        lighting = str(b.get("lighting") or "soft overcast window light").strip()
        mood = str(b.get("mood") or "cinematic").strip()
        dialogue = str(b.get("dialogue") or "").strip()
        dur = max(1.0, min(15.0, float(b.get("duration_sec") or 3.0)))

        # "Maya: line" names the speaker: the line must be spoken by that person, without the name being read out.
        spoken = re.match(r"([^:\"]{1,40}):\s*(.+)$", dialogue, re.S)
        prose_parts = [action.rstrip(". ")]
        if spoken and family != "wan":  # Wan makes silent video
            prose_parts.append(f'{spoken[1].strip()} says "{spoken[2].strip().replace(chr(34), chr(39))}"')
        people = [c.strip() for c in cast.split(",") if c.strip()]
        said = f"{action} {dialogue}".lower()
        if people and not any(re.search(rf"\b{re.escape(p.lower())}\b", said) for p in people):
            # Naming everybody would put them all in the picture; "she checks the ledger" is about the lead.
            group = re.search(r"\b(they|both|two|each other)\b", said)
            prose_parts.append("Cast: " + ", ".join(people if group else people[:1]))
        if location.strip():
            prose_parts.append(f"Setting: {location.strip()}")
        prose_parts.append(f"{lens}, {mood} mood")

        res = compile_model_prompt(
            ". ".join(prose_parts),
            model=model,
            task="t2v",
            duration_sec=dur,
            dialogue="" if spoken else dialogue,
            camera=camera,
            lighting=lighting,
            style=style,
        )
        out.append(
            {
                "index": idx + 1,
                "role": str(b.get("role") or "SHOT").upper(),
                "title": str(b.get("title") or f"Beat {idx + 1}").strip(),
                "action": action,
                "dialogue": dialogue,
                "camera": camera,
                "lens": lens,
                "lighting": lighting,
                "mood": mood,
                "duration_sec": dur,
                "compiled_prompt": res["compiled_prompt"],
                "words": ". ".join([*prose_parts, camera[:1].upper() + camera[1:], f"Lighting: {lighting}"]) + ".",  # the same shot as text a person can edit
                "family": res["family"],
            }
        )
    return out
