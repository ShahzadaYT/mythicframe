"""Standalone AI Creator / Instagram Realistic Studio engine.

Combines clean-room patterns from Vultessa (6-step Identity/Closet/Room + 30-day calendar),
Face Value AI (Master Face + multi-shot QC + 'no logos and no lettering'), and STAI OFM
(Instagram Selfie / Mirror / Carousel + handheld 9:16 Reels).

Pure stdlib Python (Apache-2.0). Zero third-party deps required.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any
import zipfile

CREATOR_NICHES: list[str] = [
    "Fitness / Gym",
    "Lifestyle / Travel",
    "Street Editorial",
    "Tech / Founder",
    "Minimalist Fashion",
    "Cozy / Gamer",
    "Culinary",
]

INSTAGRAM_FORMATS: dict[str, dict[str, Any]] = {
    "feed-4x5": {"id": "feed-4x5", "label": "4:5 Feed Portrait", "width": 1080, "height": 1350, "aspect": "4:5"},
    "square-1x1": {"id": "square-1x1", "label": "1:1 Square", "width": 1080, "height": 1080, "aspect": "1:1"},
    "story-9x16": {"id": "story-9x16", "label": "9:16 Story / Reel", "width": 1080, "height": 1920, "aspect": "9:16"},
}

CAMERA_STYLES: list[str] = [
    "iPhone Front Selfie",
    "Full-Length Mirror Shot",
    "Candid 35mm Street",
    "85mm Editorial Portrait",
    "Handheld Smartphone Reel",
]

WARDROBE_PRESETS: list[str] = [
    "Athleisure matching set",
    "Oversized hoodie & denim",
    "Minimalist neutral blazer",
    "Summer sundress",
    "Evening monochrome jacket",
    "Cozy knit loungewear",
]

ROOM_PRESETS: list[str] = [
    "Sunlit modern apartment bedroom",
    "Bright boutique gym",
    "Aesthetic corner coffee shop",
    "City rooftop at golden hour",
    "Minimalist home studio",
]

LIGHTING_PRESETS: list[str] = [
    "Soft window daylight",
    "Golden hour warm sun",
    "Overhead gym ambient",
    "Cozy warm lamp evening",
    "Overcast editorial daylight",
]

EXPRESSION_PRESETS: list[str] = [
    "Soft natural smile",
    "Candid mid-laugh",
    "Confident eye contact",
    "Relaxed neutral glance",
    "Playful wink",
]

INSTA_SHOT_PACKS: dict[str, dict[str, Any]] = {
    "daily-trio": {
        "id": "daily-trio",
        "label": "Daily Trio (Selfie + Mirror + Feed)",
        "shots": [
            ("Morning Selfie", "iPhone Front Selfie", "Soft window daylight", "Soft natural smile"),
            ("Outfit Mirror Check", "Full-Length Mirror Shot", "Soft window daylight", "Confident eye contact"),
            ("4:5 Feed Feature", "Candid 35mm Street", "Golden hour warm sun", "Candid mid-laugh"),
        ],
    },
    "carousel-4": {
        "id": "carousel-4",
        "label": "Instagram Carousel · 4 Shots",
        "shots": [
            ("Cover Portrait", "85mm Editorial Portrait", "Golden hour warm sun", "Confident eye contact"),
            ("Candid Walk", "Candid 35mm Street", "Golden hour warm sun", "Candid mid-laugh"),
            ("Close-Up Detail", "iPhone Front Selfie", "Soft window daylight", "Soft natural smile"),
            ("Closing Look", "Full-Length Mirror Shot", "Cozy warm lamp evening", "Relaxed neutral glance"),
        ],
    },
    "lifestyle-6": {
        "id": "lifestyle-6",
        "label": "Lifestyle Drop · 6 Shots",
        "shots": [
            ("Wake-Up Coffee", "iPhone Front Selfie", "Soft window daylight", "Soft natural smile"),
            ("Mirror Fit", "Full-Length Mirror Shot", "Soft window daylight", "Confident eye contact"),
            ("Street Stroll", "Candid 35mm Street", "Overcast editorial daylight", "Candid mid-laugh"),
            ("Editorial Frame", "85mm Editorial Portrait", "Golden hour warm sun", "Relaxed neutral glance"),
            ("Golden Angle", "Candid 35mm Street", "Golden hour warm sun", "Playful wink"),
            ("Evening Wrap", "iPhone Front Selfie", "Cozy warm lamp evening", "Soft natural smile"),
        ],
    },
    "lora-12": {
        "id": "lora-12",
        "label": "LoRA Training Pack · 12 Shots",
        "shots": [
            ("Front Daylight", "iPhone Front Selfie", "Soft window daylight", "Soft natural smile"),
            ("Left 3/4", "85mm Editorial Portrait", "Soft window daylight", "Relaxed neutral glance"),
            ("Right 3/4", "85mm Editorial Portrait", "Overcast editorial daylight", "Confident eye contact"),
            ("Full Mirror", "Full-Length Mirror Shot", "Soft window daylight", "Soft natural smile"),
            ("Candid Laugh", "Candid 35mm Street", "Golden hour warm sun", "Candid mid-laugh"),
            ("Over Shoulder", "Candid 35mm Street", "Golden hour warm sun", "Playful wink"),
            ("Lamp Evening", "iPhone Front Selfie", "Cozy warm lamp evening", "Soft natural smile"),
            ("Side Profile", "85mm Editorial Portrait", "Overcast editorial daylight", "Relaxed neutral glance"),
            ("Gym / Active", "Full-Length Mirror Shot", "Overhead gym ambient", "Confident eye contact"),
            ("Walking Wide", "Candid 35mm Street", "Overcast editorial daylight", "Soft natural smile"),
            ("Close Eye Contact", "85mm Editorial Portrait", "Golden hour warm sun", "Confident eye contact"),
            ("Closing Portrait", "iPhone Front Selfie", "Golden hour warm sun", "Candid mid-laugh"),
        ],
    },
}

_NAMES = ["Maya", "Sora", "Elena", "Nadia", "Chloe", "Kira", "Amara", "Zoe"]
_CITIES = ["Austin, TX", "Miami, FL", "Toronto, ON", "London, UK", "Lisbon, PT", "Vancouver, BC"]
_HAIR = ["wavy chestnut hair", "sleek jet-black bob", "honey blonde layered hair", "copper auburn waves", "dark espresso curls"]
_EYES = ["hazel green eyes", "warm brown eyes", "light grey-blue eyes", "deep amber eyes"]
_SKIN = ["warm olive skin with subtle freckles", "light neutral skin with natural texture", "rich golden-brown skin", "sun-kissed fair skin"]
_MARKS = ["tiny mole above left cheekbone", "light nose freckles", "distinctive dimples", "clean natural brow arch"]
_PERSONALITIES = ["warm, witty, effortlessly grounded", "ambitious, playful, coffee-obsessed", "calm, minimalist, quietly confident"]
_INTERESTS_BY_NICHE: dict[str, str] = {
    "Fitness / Gym": "morning strength training, iced matcha, trail runs, meal prep",
    "Lifestyle / Travel": "boutique cafes, coastal road trips, film photography, Sunday markets",
    "Street Editorial": "vintage thrifting, architectural walks, vinyl shops, late-night ramen",
    "Tech / Founder": "product design, minimalist desks, espresso bars, weekend hikes",
    "Minimalist Fashion": "neutral tailoring, gallery mornings, linen sets, quiet luxury",
    "Cozy / Gamer": "indie games, mechanical keyboards, rainy-day playlists, ramen bowls",
    "Culinary": "sourdough baking, farmers markets, ceramic tableware, home espresso",
}


def get_creator_meta() -> dict[str, Any]:
    return {
        "niches": CREATOR_NICHES,
        "formats": list(INSTAGRAM_FORMATS.values()),
        "cameras": CAMERA_STYLES,
        "wardrobes": WARDROBE_PRESETS,
        "rooms": ROOM_PRESETS,
        "lighting": LIGHTING_PRESETS,
        "expressions": EXPRESSION_PRESETS,
        "packs": [{"id": p["id"], "label": p["label"], "count": len(p["shots"])} for p in INSTA_SHOT_PACKS.values()],
    }


def randomize_creator_story(niche: str = "Lifestyle / Travel") -> dict[str, Any]:
    rng = random.SystemRandom()
    clean_niche = niche if niche in CREATOR_NICHES else rng.choice(CREATOR_NICHES)
    return {
        "name": rng.choice(_NAMES),
        "niche": clean_niche,
        "age": rng.randint(22, 31),
        "city": rng.choice(_CITIES),
        "personality": rng.choice(_PERSONALITIES),
        "interests": _INTERESTS_BY_NICHE.get(clean_niche, _INTERESTS_BY_NICHE["Lifestyle / Travel"]),
        "look": {
            "hair": rng.choice(_HAIR),
            "eyes": rng.choice(_EYES),
            "skin": rng.choice(_SKIN),
            "marks": rng.choice(_MARKS),
        },
        "wardrobe": rng.sample(WARDROBE_PRESETS, 3),
        "rooms": rng.sample(ROOM_PRESETS, 2),
    }


def _describe_look(profile: dict[str, Any]) -> str:
    look = profile.get("look") if isinstance(profile.get("look"), dict) else {}
    parts = [
        f"{profile.get('age', 25)}-year-old",
        str(profile.get("name") or "creator"),
    ]
    for k in ("hair", "eyes", "skin", "marks"):
        v = str(look.get(k) or "").strip()
        if v:
            parts.append(v)
    return ", ".join(parts)


def build_instagram_shot_prompts(
    profile: dict[str, Any],
    *,
    pack_id: str = "carousel-4",
    camera: str = "",
    location: str = "",
    wardrobe: str = "",
    lighting: str = "",
    expression: str = "",
) -> list[dict[str, str]]:
    """Build cohesive multi-shot Instagram prompts locked to a creator profile."""
    pack = INSTA_SHOT_PACKS.get(pack_id) or INSTA_SHOT_PACKS["carousel-4"]
    look_desc = _describe_look(profile)
    wardrobe_list = profile.get("wardrobe") if isinstance(profile.get("wardrobe"), list) else []
    rooms_list = profile.get("rooms") if isinstance(profile.get("rooms"), list) else []

    chosen_room = location.strip() or (str(rooms_list[0]) if rooms_list else ROOM_PRESETS[0])
    chosen_outfit = wardrobe.strip() or (str(wardrobe_list[0]) if wardrobe_list else WARDROBE_PRESETS[0])
    name = str(profile.get("name") or "creator")
    city = str(profile.get("city") or "")

    out: list[dict[str, str]] = []
    for idx, (label, def_cam, def_light, def_expr) in enumerate(pack["shots"]):
        cam = camera.strip() or def_cam
        lgt = lighting.strip() or def_light
        expr = expression.strip() or def_expr
        prompt = (
            f"{cam} of {look_desc}. "
            f"Wearing {chosen_outfit}. "
            f"Setting: {chosen_room}. "
            f"Expression: {expr}. "
            f"Lighting: {lgt}. "
            "Authentic photorealistic natural skin texture, pores, subtle imperfections, candid camera optics, "
            "explicitly clothed, no logos and no lettering."
        )
        caption = f"{label} · {chosen_room.lower()}" + (f" ({city})" if city else "") + f" — {name} #{profile.get('niche', 'lifestyle').lower().split('/')[0].strip()}"
        reel_motion = (
            f"Handheld 9:16 smartphone video of {name} in {chosen_room}, wearing {chosen_outfit}, "
            f"subtle natural camera shake, {expr.lower()}, natural breathing and blink motion, {lgt.lower()}."
        )
        out.append(
            {
                "index": str(idx + 1),
                "label": label,
                "camera": cam,
                "prompt": prompt,
                "caption": caption,
                "reel_motion_prompt": reel_motion,
            }
        )
    return out


def generate_30_day_calendar(profile: dict[str, Any], *, pace: str = "steady") -> list[dict[str, Any]]:
    """Deterministically generate a 30-day story-driven Instagram content calendar."""
    name = str(profile.get("name") or "Creator")
    niche = str(profile.get("niche") or "Lifestyle / Travel")
    city = str(profile.get("city") or "the city")
    interests = [x.strip() for x in str(profile.get("interests") or "coffee, morning walks, design").split(",") if x.strip()]
    wardrobe = profile.get("wardrobe") if isinstance(profile.get("wardrobe"), list) and profile.get("wardrobe") else WARDROBE_PRESETS
    rooms = profile.get("rooms") if isinstance(profile.get("rooms"), list) and profile.get("rooms") else ROOM_PRESETS
    look_desc = _describe_look(profile)

    if pace == "max-growth":
        formats = ["9:16 Reel", "4:5 Carousel", "9:16 Reel", "9:16 Story", "9:16 Reel"]
    elif pace == "balanced":
        formats = ["4:5 Feed", "9:16 Reel", "4:5 Carousel", "9:16 Story"]
    else:  # steady
        formats = ["4:5 Feed", "9:16 Story", "4:5 Carousel", "9:16 Reel", "4:5 Feed"]

    hooks = [
        "Morning reset before the day gets loud",
        "POV: finding the quietest corner in town",
        "Three small habits keeping me consistent",
        "Quick fit check before heading out",
        "Behind the lens from today's shoot",
        "Golden hour always wins",
    ]

    calendar: list[dict[str, Any]] = []
    for day in range(1, 31):
        fmt = formats[(day - 1) % len(formats)]
        outfit = str(wardrobe[(day - 1) % len(wardrobe)])
        room = str(rooms[(day - 1) % len(rooms)])
        topic = interests[(day - 1) % len(interests)]
        hook = hooks[(day - 1) % len(hooks)]
        scene = f"{room} — {topic}"
        caption = f"Day {day}: {hook}. Little moments around {city} with {topic}. ✨ #{niche.lower().split('/')[0].strip()}"
        prompt = (
            f"Candid photorealistic photo of {look_desc}, wearing {outfit}, in {room}, "
            f"theme: {topic}. Soft natural daylight, authentic skin texture, explicitly clothed, "
            "no logos and no lettering."
        )
        calendar.append(
            {
                "day_num": day,
                "format": fmt,
                "hook": hook,
                "scene": scene,
                "wardrobe": outfit,
                "location": room,
                "caption": caption,
                "prompt": prompt,
            }
        )
    return calendar


def export_carousel_zip(profile_name: str, items: list[dict[str, Any]], out_zip: Path) -> dict[str, Any]:
    """Bundle kept rendered Instagram shots + captions.txt + manifest JSON into a .zip."""
    kept_items = [it for it in items if it.get("kept", True) and it.get("media_path") and Path(it["media_path"]).is_file()]
    if not kept_items:
        raise ValueError("No kept rendered Instagram shots available to export")

    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    caption_lines: list[str] = []
    manifest_items: list[dict[str, Any]] = []

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, it in enumerate(kept_items, start=1):
            src = Path(it["media_path"])
            arc = f"slide_{idx:02d}{src.suffix.lower() or '.png'}"
            zf.write(src, arcname=arc)
            cap = str(it.get("caption") or "").strip()
            caption_lines.append(f"[{arc}]\n{cap}\n")
            manifest_items.append({"slide": idx, "file": arc, "caption": cap, "format": it.get("format", "4:5 Feed")})
        zf.writestr("captions.txt", "\n".join(caption_lines))
        zf.writestr(
            "carousel_manifest.json",
            json.dumps({"profile": profile_name, "slide_count": len(manifest_items), "slides": manifest_items}, indent=2),
        )

    return {
        "zip_path": str(out),
        "slide_count": len(manifest_items),
        "bytes": out.stat().st_size,
    }
