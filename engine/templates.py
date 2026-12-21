"""Starter shot-list templates for one-click MythicFrame productions."""

from __future__ import annotations

from copy import deepcopy

TEMPLATES: list[dict] = [
    {
        "id": "product-ad",
        "name": "Product Ad",
        "description": "3-shot launch spot: hero reveal, macro detail, closing packshot.",
        "shots": [
            {
                "title": "Hero Reveal",
                "prompt": "Slow dolly push-in on a minimalist matte-black hardware device on brushed slate, soft rim light, crisp studio reflection",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Macro Detail",
                "prompt": "Tight macro pan across chamfered aluminum edges and tactile dials, shallow depth of field, warm key light",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Packshot Close",
                "prompt": "Clean centered studio packshot on dark charcoal gradient, subtle floating light sweep, calm locked camera",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
        ],
    },
    {
        "id": "cinematic-scene",
        "name": "Cinematic Scene",
        "description": "4-shot narrative sequence: wide establish, approach, close-up beat, pull-out.",
        "shots": [
            {
                "title": "Establishing Wide",
                "prompt": "Wide aerial shot over a rain-slicked coastal ridge at blue hour, drifting mist, subtle ocean swell",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Character Approach",
                "prompt": "Medium tracking shot following a traveler in a dark weathered coat walking toward a warm glowing lighthouse",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Close-Up Beat",
                "prompt": "Intimate close-up lit by flickering amber lantern light, quiet determination, subtle wind moving coat collar",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Closing Pull-Out",
                "prompt": "Slow backward crane shot revealing the lone lighthouse beam sweeping across calm dark water",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
        ],
    },
    {
        "id": "youtube-explainer",
        "name": "YouTube Explainer",
        "description": "3-shot tech explainer flow: hook visual, system diagram vibe, outro card.",
        "shots": [
            {
                "title": "Visual Hook",
                "prompt": "Crisp studio desk overhead shot showing a glowing glass prism splitting light beams into clean geometric lines",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Concept Motion",
                "prompt": "Clean minimal isometric 3D layers stacking smoothly on a matte off-white stage, subtle blue accent light",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
            {
                "title": "Calm Outro",
                "prompt": "Soft focus dark studio background with subtle warm brass bokeh drifting slowly for end-card overlay",
                "duration_sec": 2.0,
                "width": 640,
                "height": 360,
                "task": "t2v",
            },
        ],
    },
    {
        "id": "social-short",
        "name": "Social Short (9:16)",
        "description": "3 punchy vertical clips built for Reels, Shorts, and TikTok.",
        "shots": [
            {
                "title": "Stop-Scroll Hook",
                "prompt": "Fast snap-zoom into swirling golden ink dissolving inside crystal clear water, dramatic dark backdrop",
                "duration_sec": 1.5,
                "width": 360,
                "height": 640,
                "task": "t2v",
            },
            {
                "title": "Mid Action",
                "prompt": "Energetic handheld tracking shot through glowing neon-lit rain reflections at night, crisp motion",
                "duration_sec": 1.5,
                "width": 360,
                "height": 640,
                "task": "t2v",
            },
            {
                "title": "Loop End",
                "prompt": "Clean top-down symmetrical composition settling into calm stillness for seamless loop",
                "duration_sec": 1.5,
                "width": 360,
                "height": 640,
                "task": "t2v",
            },
        ],
    },
]

_TEMPLATES_BY_ID = {t["id"]: t for t in TEMPLATES}


def list_templates() -> list[dict]:
    return deepcopy(TEMPLATES)


def get_template(template_id: str) -> dict:
    tpl = _TEMPLATES_BY_ID.get(template_id)
    if tpl is None:
        raise KeyError(f"Unknown template: {template_id}")
    return deepcopy(tpl)
