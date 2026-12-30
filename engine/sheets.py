"""Zero-prompt multi-view sheet designer for Character, Location, and Scene pre-vis.

Inspired by multi-view character sheet workflows (e.g. H3 Character Sheet Designer):
pick visual view tiles + presets, auto-compute sheet resolution & panel layout blueprint,
and optionally override per-panel part prompts before generation.
"""

from __future__ import annotations

import math

CHARACTER_VIEWS: list[dict] = [
    {"id": "portrait", "label": "Portrait", "prompt": "front head-and-shoulders close-up portrait, neutral expression"},
    {"id": "left_portrait", "label": "Left Portrait", "prompt": "left 3/4 profile head-and-shoulders portrait"},
    {"id": "front", "label": "Front", "prompt": "full-body front view standing neutral A-pose"},
    {"id": "left_side", "label": "Left Side", "prompt": "full-body left side profile view"},
    {"id": "back", "label": "Back", "prompt": "full-body rear view showing back of outfit and hair"},
    {"id": "hands", "label": "Hands", "prompt": "close-up detail study of both hands and accessories"},
    {"id": "footwear", "label": "Footwear", "prompt": "close-up detail study of boots/shoes from front and side"},
    {"id": "expressions", "label": "Expressions", "prompt": "mini expression trio: calm, determined, subtle smile"},
]

CHARACTER_PRESETS: dict[str, dict] = {
    "detail-7": {
        "label": "Detail · 7 views",
        "views": ["portrait", "left_portrait", "front", "left_side", "back", "hands", "footwear"],
    },
    "turnaround-3": {
        "label": "Turnaround · 3 views",
        "views": ["front", "left_side", "back"],
    },
    "face-body-4": {
        "label": "Face & Body · 4 views",
        "views": ["portrait", "front", "left_side", "back"],
    },
    "orbit-6": {
        "label": "360° Orbit · 6 views",
        "views": ["portrait", "left_portrait", "front", "left_side", "back", "expressions"],
    },
}

LOCATION_VIEWS: list[dict] = [
    {"id": "establishing_wide", "label": "Establishing Wide", "prompt": "ultra-wide establishing shot showing full environment geography"},
    {"id": "mid_interior", "label": "Mid / Interior", "prompt": "eye-level medium view inside the main focal area"},
    {"id": "reverse_angle", "label": "Reverse Angle", "prompt": "180-degree reverse angle looking back across the space"},
    {"id": "overhead_plan", "label": "Overhead Plan", "prompt": "high-angle isometric overview showing layout and sightlines"},
    {"id": "detail_texture", "label": "Detail / Texture", "prompt": "close-up material and prop texture study"},
    {"id": "day_night", "label": "Day / Night", "prompt": "alternate lighting pass matching exact geometry at dusk/night"},
]

LOCATION_PRESETS: dict[str, dict] = {
    "set-3": {
        "label": "3-Angle Set",
        "views": ["establishing_wide", "mid_interior", "reverse_angle"],
    },
    "full-6": {
        "label": "Full Location Pack · 6 views",
        "views": ["establishing_wide", "mid_interior", "reverse_angle", "overhead_plan", "detail_texture", "day_night"],
    },
    "lighting-3": {
        "label": "Lighting Study · 3 views",
        "views": ["establishing_wide", "detail_texture", "day_night"],
    },
}

SCENE_FRAMINGS: dict[str, str] = {
    "wide": "wide establishing shot",
    "medium": "medium shot at eye level",
    "close_up": "intimate close-up shot, shallow depth of field",
    "over_shoulder": "over-the-shoulder cinematic framing",
    "low_angle": "heroic low-angle shot",
    "dutch": "subtle Dutch angle for tension",
}

SCENE_LIGHTINGS: list[str] = [
    "Golden Hour",
    "Blue Hour",
    "Moody Rim",
    "Clean Studio",
    "Neon Rain",
]


def list_sheet_presets() -> dict:
    return {
        "character_views": CHARACTER_VIEWS,
        "character_presets": CHARACTER_PRESETS,
        "location_views": LOCATION_VIEWS,
        "location_presets": LOCATION_PRESETS,
        "scene_framings": SCENE_FRAMINGS,
        "scene_lightings": SCENE_LIGHTINGS,
    }


def _view_lookup(kind: str) -> dict[str, dict]:
    items = CHARACTER_VIEWS if kind == "character" else LOCATION_VIEWS
    return {v["id"]: v for v in items}


def compute_sheet_layout(
    views: list[str],
    *,
    kind: str = "character",
    panel_height: int = 1120,
    size_mode: str = "auto",
    manual_width: int | None = None,
    manual_height: int | None = None,
) -> dict:
    """Compute even sheet dimensions, megapixels, and panel grid blueprint."""
    count = max(1, len(views))
    lookup = _view_lookup(kind)

    if count <= 4:
        cols, rows = count, 1
    elif count == 5:
        cols, rows = 3, 2
    elif count == 6:
        cols, rows = 3, 2
    else:
        cols = math.ceil(count / 2)
        rows = 2

    if size_mode == "manual" and manual_width and manual_height:
        width = (max(256, min(4096, int(manual_width))) // 2) * 2
        height = (max(256, min(4096, int(manual_height))) // 2) * 2
    else:
        ph = max(384, min(1440, int(panel_height)))
        pw = int(round(ph * 0.56)) if kind == "character" else int(round(ph * 1.15))
        raw_w = min(3840, cols * pw)
        raw_h = min(2160, rows * ph if rows == 1 else int(round(ph * 1.15)))
        width = (max(512, raw_w) // 2) * 2
        height = (max(384, raw_h) // 2) * 2

    megapixels = round((width * height) / 1_000_000, 2)
    panels = []
    for idx, vid in enumerate(views):
        meta = lookup.get(vid, {"id": vid, "label": vid.replace("_", " ").title()})
        panels.append(
            {
                "id": vid,
                "label": meta["label"],
                "col": idx % cols,
                "row": idx // cols,
            }
        )

    return {
        "width": width,
        "height": height,
        "megapixels": megapixels,
        "cols": cols,
        "rows": rows,
        "panel_count": len(views),
        "panels": panels,
    }


def compile_asset_sheet(
    kind: str,
    subject: str,
    views: list[str] | None = None,
    *,
    panel_height: int = 1120,
    size_mode: str = "auto",
    manual_width: int | None = None,
    manual_height: int | None = None,
    part_prompts: dict[str, str] | None = None,
    camera: str = "medium",
    lighting: str = "Golden Hour",
    scene_mode: str = "single",
    character_desc: str = "",
    location_desc: str = "",
) -> dict:
    """Compile a Character Sheet, Location Sheet, or Scene Builder keyframe prompt + layout."""
    clean_kind = kind.strip().lower()
    if clean_kind not in ("character", "location", "scene"):
        raise ValueError(f"Unsupported sheet kind: {kind}")

    clean_subject = subject.strip() or f"Untitled {clean_kind}"
    overrides = part_prompts or {}

    if clean_kind == "scene":
        framing_text = SCENE_FRAMINGS.get(camera) or camera.strip() or SCENE_FRAMINGS["medium"]  # a key, or the user's own words
        parts = [f"Cinematic {framing_text}"]
        if character_desc.strip():
            parts.append(f"Character: {character_desc.strip()}")
        if location_desc.strip():
            parts.append(f"Location: {location_desc.strip()}")
        parts.append(clean_subject)
        parts.append(f"Lighting: {lighting}")
        if scene_mode == "board-4":
            parts.append("Layout: clean 2x2 four-beat storyboard grid preserving exact character and location continuity")
            width, height = (1536, 864) if size_mode != "manual" else (int(manual_width or 1536), int(manual_height or 864))
            layout = {
                "width": (max(256, min(4096, width)) // 2) * 2,
                "height": (max(256, min(4096, height)) // 2) * 2,
                "megapixels": round((width * height) / 1_000_000, 2),
                "cols": 2,
                "rows": 2,
                "panel_count": 4,
                "panels": [
                    {"id": "beat_1", "label": "Beat 1 · Establish", "col": 0, "row": 0},
                    {"id": "beat_2", "label": "Beat 2 · Approach", "col": 1, "row": 0},
                    {"id": "beat_3", "label": "Beat 3 · Action", "col": 0, "row": 1},
                    {"id": "beat_4", "label": "Beat 4 · Close", "col": 1, "row": 1},
                ],
            }
        else:
            width, height = (1280, 720) if size_mode != "manual" else (int(manual_width or 1280), int(manual_height or 720))
            layout = {
                "width": (max(256, min(4096, width)) // 2) * 2,
                "height": (max(256, min(4096, height)) // 2) * 2,
                "megapixels": round((width * height) / 1_000_000, 2),
                "cols": 1,
                "rows": 1,
                "panel_count": 1,
                "panels": [{"id": "keyframe", "label": f"Scene · {camera.replace('_', ' ').title()}", "col": 0, "row": 0}],
            }
        return {
            "kind": clean_kind,
            "subject": clean_subject,
            "prompt": ". ".join(parts) + ".",
            **layout,
        }

    selected_views = list(views or (CHARACTER_PRESETS["detail-7"]["views"] if clean_kind == "character" else LOCATION_PRESETS["set-3"]["views"]))
    lookup = _view_lookup(clean_kind)
    layout = compute_sheet_layout(
        selected_views,
        kind=clean_kind,
        panel_height=panel_height,
        size_mode=size_mode,
        manual_width=manual_width,
        manual_height=manual_height,
    )

    sheet_title = "photorealistic studio reference photo grid" if clean_kind == "character" else "location environment reference sheet"
    panel_lines = []
    for idx, vid in enumerate(selected_views, start=1):
        meta = lookup.get(vid, {"label": vid.replace("_", " ").title(), "prompt": vid})
        desc = str(overrides.get(vid) or meta["prompt"]).strip()
        panel_lines.append(f"{'First' if idx == 1 else 'Then'}, {desc}")

    bg_note = (
        "Unretouched real full-frame 85mm studio photography, natural skin texture with pores, realistic body proportions matching the reference photos, neutral matte studio grey background, consistent lighting, clothing, face, and colors across every panel — not illustrated, not anime, not 3D."
        if clean_kind == "character"
        else "Consistent architectural geometry, materials, props, and atmosphere across every angle."
    )
    prompt = (
        f"Clean {layout['panel_count']}-panel {sheet_title} ({layout['cols']}x{layout['rows']} layout) of: {clean_subject}. "
        + " ".join(f"{line}." for line in panel_lines)
        + f" {bg_note} Pictures only: no writing, no titles, no captions, no numbers, no names anywhere."
    )

    return {
        "kind": clean_kind,
        "subject": clean_subject,
        "views": selected_views,
        "prompt": prompt,
        **layout,
    }
