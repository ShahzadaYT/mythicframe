"""Deterministic Story Bible prompt compiler and script-to-production planner."""

from __future__ import annotations

import hashlib
import re

from engine.prompt_compiler import is_h3_prompt

VALID_BIBLE_KINDS = ("character", "location", "prop", "style")

_KIND_ORDER = {"style": 0, "location": 1, "character": 2, "prop": 3}


def compile_shot_prompt(
    shot_prompt: str,
    bible_entries: list[dict],
    style_hint: str = "",
) -> dict:
    """Merge a shot prompt with Story Bible continuity entries deterministically."""
    base = shot_prompt.strip()
    entries = sorted(
        bible_entries,
        key=lambda e: (_KIND_ORDER.get(str(e.get("kind", "")).lower(), 9), str(e.get("name", "")).lower()),
    )

    # A shot that names someone is about them: describing the rest of the cast would put everybody in the picture.
    named = [e for e in entries if str(e.get("kind", "")).lower() == "character" and re.search(rf"(?<!\w){re.escape(str(e.get('name') or '').strip())}(?!\w)", base, re.I) and str(e.get("name") or "").strip()]
    if named:
        entries = [e for e in entries if e in named or str(e.get("kind", "")).lower() != "character"]

    clauses: list[str] = [base] if base else []
    entries_used: list[str] = []

    for entry in entries:
        kind = str(entry.get("kind", "")).strip().lower()
        name = str(entry.get("name", "")).strip()
        desc = str(entry.get("description", "")).strip()
        if not name and not desc:
            continue
        if not desc and name.lower() in base.lower():
            continue  # already named in the shot; there is nothing to add
        label = f"{name}: {desc}" if (name and desc) else (name or desc)
        if kind == "style":
            clauses.append(f"Style — {label}")
        elif kind == "location":
            clauses.append(f"Setting — {label}")
        elif kind == "character":
            clauses.append(f"Subject — {label}")
        elif kind == "prop":
            clauses.append(f"Prop — {label}")
        else:
            clauses.append(label)
        entries_used.append(name or kind)

    if style_hint.strip():
        clauses.append(style_hint.strip())

    # In MiniMax's layout these belong to the picture; at the very end they would describe the background music.
    layout_end = base.find("\n\noverall_soundscape:") if is_h3_prompt(base) else -1
    tail = ""
    if layout_end >= 0:
        clauses[0], tail = base[:layout_end], base[layout_end:]
    compiled = ". ".join(c.rstrip(".") for c in clauses if c.strip())
    if compiled and not compiled.endswith("."):
        compiled += "."
    compiled += tail
    prompt_hash = hashlib.sha256(compiled.encode("utf-8")).hexdigest()[:12]

    return {
        "prompt": compiled,
        "prompt_hash": prompt_hash,
        "entries_used": entries_used,
    }


def plan_film_from_script(script_text: str, project_name: str = "Untitled") -> dict:
    """Deterministically turn a pasted script/brief into Story Bible candidates + ordered shots.

    Pure function (no LLM call required), so it works identically on iGPU, CI, or offline hosts.
    """
    cleaned = script_text.strip()
    if not cleaned:
        raise ValueError("Script or brief text cannot be empty")

    # Split by blank lines first; if single paragraph, split on sentences.
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", cleaned) if b.strip()]
    if len(blocks) == 1:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", blocks[0]) if s.strip()]
        blocks = sentences if len(sentences) >= 2 else blocks

    # Cap to 2-5 crisp shots for initial plan.
    selected = blocks[:5]
    if len(selected) == 1:
        only = selected[0]
        selected = [
            f"Establishing wide shot introducing: {only}",
            f"Close-up visual beat completing: {only}",
        ]

    # Simple heuristic extraction for Story Bible starters.
    bible: list[dict] = []
    lower = cleaned.lower()
    if any(w in lower for w in ("night", "neon", "rain", "city", "street")):
        bible.append(
            {
                "kind": "style",
                "name": "Moody Contrast",
                "description": "soft volumetric haze, crisp highlights, restrained shadows",
            }
        )
    elif any(w in lower for w in ("studio", "product", "desk", "minimal", "clean")):
        bible.append(
            {
                "kind": "style",
                "name": "Clean Studio",
                "description": "neutral key light, subtle rim separation, natural color",
            }
        )
    else:
        bible.append(
            {
                "kind": "style",
                "name": f"{project_name} Look",
                "description": "coherent color palette, natural lighting, steady camera",
            }
        )

    # Extract explicit "Location:" / "Character:" / "Scene:" hints if present.
    for line in cleaned.splitlines():
        m = re.match(r"^(character|location|prop|style)\s*:\s*(.+)$", line.strip(), flags=re.IGNORECASE)
        if m:
            kind = m.group(1).lower()
            raw_val = m.group(2).strip()
            if " - " in raw_val:
                name, desc = raw_val.split(" - ", 1)
            else:
                name, desc = raw_val[:40], raw_val
            bible.append({"kind": kind, "name": name.strip(), "description": desc.strip()})

    shots: list[dict] = []
    for idx, block in enumerate(selected, start=1):
        first_line = block.splitlines()[0].strip()
        title = first_line[:36].rstrip(".,:;!?") or f"Shot {idx}"
        prompt = " ".join(block.split())
        shots.append(
            {
                "title": f"{idx:02d} {title}",
                "prompt": prompt,
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
                "seed": 100 + idx * 17,
            }
        )

    return {
        "project_name": project_name,
        "bible": bible,
        "shots": shots,
        "gates": ["story-bible", "shot-plan", "final-cut"],
    }
