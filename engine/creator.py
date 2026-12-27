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
import re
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
    "Photography / Film",
    "Music / DJ",
    "Architecture / Design",
    "Outdoor / Adventure",
    "Beauty / Skincare",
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
    "50mm Analog Film",
    "Ultra-Wide Travel POV",
]

WARDROBE_PRESETS: list[str] = [
    "Athleisure matching set",
    "Oversized hoodie & denim",
    "Minimalist neutral blazer",
    "Summer sundress",
    "Evening monochrome jacket",
    "Cozy knit loungewear",
    "Tailored trench coat & boots",
    "Vintage leather bomber",
    "Relaxed linen button-down",
    "Utility cargo jacket & tee",
]

ROOM_PRESETS: list[str] = [
    "Sunlit modern apartment bedroom",
    "Bright boutique gym",
    "Aesthetic corner coffee shop",
    "City rooftop at golden hour",
    "Minimalist home studio",
    "Concrete art gallery atrium",
    "Warm vinyl listening lounge",
    "Coastal boardwalk overlook",
    "Modern sunlit kitchen island",
    "Neighborhood bookstore alley",
]

LIGHTING_PRESETS: list[str] = [
    "Soft window daylight",
    "Golden hour warm sun",
    "Overhead gym ambient",
    "Cozy warm lamp evening",
    "Overcast editorial daylight",
    "Blue hour city twilight",
    "Dappled tree-shade noon",
    "Neon storefront bounce",
]

EXPRESSION_PRESETS: list[str] = [
    "Soft natural smile",
    "Candid mid-laugh",
    "Confident eye contact",
    "Relaxed neutral glance",
    "Playful wink",
    "Thoughtful gaze off-camera",
    "Focused mid-motion",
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
    "golden-editorial": {
        "id": "golden-editorial",
        "label": "Golden Hour Editorial · 5 Shots",
        "shots": [
            ("Hero Close-Up", "85mm Editorial Portrait", "Golden hour warm sun", "Confident eye contact"),
            ("Sun Flare Walk", "50mm Analog Film", "Golden hour warm sun", "Candid mid-laugh"),
            ("Side Profile", "85mm Editorial Portrait", "Blue hour city twilight", "Thoughtful gaze off-camera"),
            ("Candid Glance", "Candid 35mm Street", "Golden hour warm sun", "Soft natural smile"),
            ("Wide Atmosphere", "Ultra-Wide Travel POV", "Blue hour city twilight", "Relaxed neutral glance"),
        ],
    },
    "travel-diary": {
        "id": "travel-diary",
        "label": "Travel Diary · 6 Shots",
        "shots": [
            ("Morning Coffee Stop", "50mm Analog Film", "Soft window daylight", "Soft natural smile"),
            ("City Overlook POV", "Ultra-Wide Travel POV", "Golden hour warm sun", "Thoughtful gaze off-camera"),
            ("Street Crossing", "Candid 35mm Street", "Overcast editorial daylight", "Focused mid-motion"),
            ("Mirror Hotel Fit", "Full-Length Mirror Shot", "Soft window daylight", "Confident eye contact"),
            ("Sunset Walk", "Handheld Smartphone Reel", "Golden hour warm sun", "Candid mid-laugh"),
            ("Night Lights Wrap", "50mm Analog Film", "Neon storefront bounce", "Playful wink"),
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

_NAMES = [
    "Maya", "Sora", "Mateo", "Amara", "Priya", "Kai", "Elena", "Tariq", "Mei", "Chloe",
    "Liam", "Noor", "Sofia", "Devon", "Hana", "Lucas", "Zara", "Diego", "Aisha", "Kenji",
]
_CITIES = [
    "Austin, TX", "Tokyo, JP", "Seoul, KR", "London, UK", "Lisbon, PT", "Dubai, UAE",
    "Melbourne, AU", "Toronto, ON", "Barcelona, ES", "New York, NY", "Paris, FR",
    "Vancouver, BC", "Singapore", "Stockholm, SE", "Miami, FL", "Mexico City, MX",
]
_HAIR = [
    "wavy chestnut hair", "sleek jet-black bob", "honey blonde layered hair", "copper auburn waves",
    "dark espresso curls", "textured short crop", "shoulder-length soft shag", "braided dark coils",
    "ash brown curtain bangs", "cropped curly fade",
]
_EYES = [
    "hazel green eyes", "warm brown eyes", "light grey-blue eyes", "deep amber eyes",
    "dark obsidian eyes", "olive flecked eyes",
]
_SKIN = [
    "warm olive skin with subtle freckles", "light neutral skin with natural texture",
    "rich golden-brown skin", "sun-kissed fair skin", "deep espresso radiant skin",
    "soft bronze undertone skin",
]
_MARKS = [
    "tiny mole above left cheekbone", "light nose freckles", "distinctive dimples",
    "clean natural brow arch", "warm smile lines around eyes", "subtle cleft chin",
]
_PERSONALITIES = [
    "warm, witty, effortlessly grounded",
    "ambitious, playful, coffee-obsessed",
    "calm, minimalist, quietly confident",
    "curious, adventurous, spontaneous",
    "observant, artistic, dry humor",
    "energetic, encouraging, community-first",
]
# Where a post is set when the user named no place.
_PLACE_BY_NICHE: dict[str, str] = {
    "Fitness / Gym": "Bright boutique gym",
    "Lifestyle / Travel": "Coastal boardwalk overlook",
    "Street Editorial": "City street with old brick walls",
    "Tech / Founder": "Minimalist home studio",
    "Minimalist Fashion": "Concrete art gallery atrium",
    "Cozy / Gamer": "Cozy desk corner with warm lamps",
    "Culinary": "Modern sunlit kitchen island",
    "Photography / Film": "City rooftop at golden hour",
    "Music / DJ": "Warm vinyl listening lounge",
    "Architecture / Design": "Concrete art gallery atrium",
    "Outdoor / Adventure": "Mountain trail above a valley",
    "Beauty / Skincare": "Bright bathroom with a large mirror",
}
_INTERESTS_BY_NICHE: dict[str, str] = {
    "Fitness / Gym": "morning strength training, iced matcha, trail runs, meal prep, mobility work",
    "Lifestyle / Travel": "boutique cafes, coastal road trips, film photography, Sunday markets, hidden courtyards",
    "Street Editorial": "vintage thrifting, architectural walks, vinyl shops, late-night ramen, concrete plazas",
    "Tech / Founder": "product design, minimalist desks, espresso bars, weekend hikes, hardware prototypes",
    "Minimalist Fashion": "neutral tailoring, gallery mornings, linen sets, quiet luxury, capsule wardrobes",
    "Cozy / Gamer": "indie games, mechanical keyboards, rainy-day playlists, ramen bowls, desk lighting",
    "Culinary": "sourdough baking, farmers markets, ceramic tableware, home espresso, spice blends",
    "Photography / Film": "35mm street rolls, darkroom prints, golden hour walks, vintage lenses, zine layouts",
    "Music / DJ": "crate digging, rooftop sunset sets, analog synths, late studio sessions, headphone checks",
    "Architecture / Design": "brutalist facades, natural light studies, sculptural furniture, blueprint sketches, museum cafes",
    "Outdoor / Adventure": "alpine ridgelines, camp coffee, trail mapping, cold plunges, golden dusk bivouacs",
    "Beauty / Skincare": "morning glass-skin routine, botanical serums, clean daylight swatches, minimalist vanities, SPF habits",
}

# 30 unique, non-repeating story hooks grouped into 4 cohesive weekly themes.
_WEEKLY_HOOKS: list[tuple[int, str, str]] = [
    # Week 1: Intro & Daily Rhythm (Days 1-7)
    (1, "Intro & Daily Rhythm", "First cup before the city wakes up"),
    (1, "Intro & Daily Rhythm", "Quick intro: what I'm actually building this year"),
    (1, "Intro & Daily Rhythm", "Three non-negotiables in my morning routine"),
    (1, "Intro & Daily Rhythm", "The uniform I keep reaching for all week"),
    (1, "Intro & Daily Rhythm", "Five-minute reset when energy dips at 3pm"),
    (1, "Intro & Daily Rhythm", "Weekend walk with no headphones, just street noise"),
    (1, "Intro & Daily Rhythm", "Sunday night prep that saves my whole Monday"),
    # Week 2: Lifestyle & City Deep Dive (Days 8-14)
    (2, "Lifestyle & City Deep Dive", "My favorite quiet corner in town right now"),
    (2, "Lifestyle & City Deep Dive", "One neighborhood spot that never misses"),
    (2, "Lifestyle & City Deep Dive", "Golden hour light hit this street perfectly"),
    (2, "Lifestyle & City Deep Dive", "Unfiltered daylight check — zero heavy edits"),
    (2, "Lifestyle & City Deep Dive", "What's actually inside my everyday tote bag"),
    (2, "Lifestyle & City Deep Dive", "Mid-week errand run turned mini photo walk"),
    (2, "Lifestyle & City Deep Dive", "Saturday market haul & slow afternoon plans"),
    # Week 3: Craft & Behind the Scenes (Days 15-21)
    (3, "Craft & Behind the Scenes", "Raw frame vs. final color — side by side"),
    (3, "Craft & Behind the Scenes", "Mistake I stopped making after months of testing"),
    (3, "Craft & Behind the Scenes", "Three tiny details that elevate any simple shot"),
    (3, "Craft & Behind the Scenes", "How I pick locations with natural bounce light"),
    (3, "Craft & Behind the Scenes", "Behind the lens from today's 20-minute session"),
    (3, "Craft & Behind the Scenes", "Gear & setup breakdown — keeping it lightweight"),
    (3, "Craft & Behind the Scenes", "One playlist + one project on a rainy afternoon"),
    # Week 4: Community, Q&A & Milestones (Days 22-30)
    (4, "Community, Q&A & Milestones", "Answering the top question sitting in my DMs"),
    (4, "Community, Q&A & Milestones", "Unpopular opinion that actually works for me"),
    (4, "Community, Q&A & Milestones", "Three favorites I'd re-buy without thinking"),
    (4, "Community, Q&A & Milestones", "Throwback moment vs. where things stand today"),
    (4, "Community, Q&A & Milestones", "Help me pick next week's shoot location"),
    (4, "Community, Q&A & Milestones", "Honest check-in: what felt harder than expected"),
    (4, "Community, Q&A & Milestones", "Small wins worth celebrating this month"),
    (4, "Community, Q&A & Milestones", "A quiet evening wind-down before the month wraps"),
    (4, "Community, Q&A & Milestones", "Day 30 wrap: what worked, what's next"),
]

_CAPTION_TEMPLATES: list[str] = [
    "{hook}. Caught this around {city} between {topic}. #{tag}",
    "Day {day} in {city} — {hook}. Leaning into {topic} today. #{tag}",
    "{hook} ✨ Slow moment with {topic} in {city}. #{tag}",
    "Notes from {city}: {hook}. Always coming back to {topic}. #{tag}",
    "{hook}. Simple rhythm, real texture, {topic} energy. #{tag}",
    "Checking in from {city} — {hook}. Big week for {topic}. #{tag}",
]


def get_creator_meta() -> dict[str, Any]:
    return {
        "niches": CREATOR_NICHES,
        "formats": list(INSTAGRAM_FORMATS.values()),
        "cameras": CAMERA_STYLES,
        "wardrobes": WARDROBE_PRESETS,
        "rooms": ROOM_PRESETS,
        "lighting": LIGHTING_PRESETS,
        "expressions": EXPRESSION_PRESETS,
        "styles": [{"id": k, "label": v[0]} for k, v in PHOTO_STYLES.items()],
        "packs": [{"id": p["id"], "label": p["label"], "count": len(p["shots"])} for p in INSTA_SHOT_PACKS.values()],
    }


def randomize_creator_story(niche: str = "Lifestyle / Travel") -> dict[str, Any]:
    rng = random.SystemRandom()
    clean_niche = niche if niche in CREATOR_NICHES else rng.choice(CREATOR_NICHES)
    return {
        "name": rng.choice(_NAMES),
        "niche": clean_niche,
        "age": rng.randint(21, 34),
        "city": rng.choice(_CITIES),
        "personality": rng.choice(_PERSONALITIES),
        "interests": _INTERESTS_BY_NICHE.get(clean_niche, _INTERESTS_BY_NICHE["Lifestyle / Travel"]),
        "look": {
            "hair": rng.choice(_HAIR),
            "eyes": rng.choice(_EYES),
            "skin": rng.choice(_SKIN),
            "marks": rng.choice(_MARKS),
        },
        "wardrobe": rng.sample(WARDROBE_PRESETS, 4),
        "rooms": rng.sample(ROOM_PRESETS, 3),
    }


MAX_OWN_PHOTOS = 12
# Plain phone wording: "photorealistic", "editorial" and "perfect" are what make faces look like plastic.
CLOTHED = "Everyone is explicitly clothed, no logos and no lettering."  # scenes.dressed adds what that means
REAL_PHOTO = (
    "An unedited photo straight from a phone: real skin with visible pores and fine hairs, natural colours, slight sensor noise. "
    f"No beauty filter, no retouching, no studio light. {CLOTHED}"
)
# id -> (name on the page, how the picture is called, what makes it look like that)
PHOTO_STYLES: dict[str, tuple[str, str, str]] = {
    "phone": ("Phone photo", "Candid phone photo", REAL_PHOTO),
    "camera": ("Good camera", "Photo", f"Taken with a full-frame camera and a 50 mm lens: sharp eyes, soft background, natural colours, real skin with visible pores. No retouching. {CLOTHED}"),
    "film": ("Old film camera", "35 mm film photo", f"Shot on colour negative film: visible grain, soft contrast, slightly faded colours, real skin texture. {CLOTHED}"),
    "studio": ("Magazine studio", "Magazine photo", f"A fashion magazine shoot: planned light, strong composition, real skin with visible pores. {CLOTHED}"),
    "free": ("Only what I write", "Picture", CLOTHED),
}


def _finish(prompt: str, end: str = REAL_PHOTO) -> str:
    # Every word "mirror" drew a mirror with a second, different woman in it, also after "no mirror frame". So the picture is
    # asked for as it would look in the mirror. The phone's screen would show the person again with a face small enough to melt.
    prompt, found = re.subn(r"\b(?:full-length mirror shot|(?:mirror (?:selfie|photo|picture|shot)))\b", "Full-length outfit photo", prompt, flags=re.I)
    prompt = re.sub(r",? (?:with|in front of|in|at) (?:a|the|her|his|their) (?:\w+ )?mirror\b", "", prompt, flags=re.I) if found else prompt
    phone = "One person alone, facing the camera, holding a phone at chest height, its back with the lenses towards us, its screen not visible. " if found else ""
    return f"{prompt}{phone}{end}"


def _describe_look(profile: dict[str, Any]) -> str:
    look = profile.get("look") if isinstance(profile.get("look"), dict) else {}
    parts = [str(profile.get("name") or "creator")]
    if not profile.get("persona_id"):  # a saved face already shows the age; other words would change it
        parts.append(f"{profile.get('age', 25)} years old")
    for k in ("words", "hair", "eyes", "skin", "marks"):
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
    ideas: list[str] | None = None,
    style: str = "phone",
    note: str = "",
) -> list[dict[str, str]]:
    """Build cohesive multi-shot Instagram prompts locked to a creator profile. ideas: your own photos in your own words, one each; note is added to all of them."""
    if ideas is not None:
        return _own_shot_prompts(profile, ideas, style, note)
    pack = INSTA_SHOT_PACKS.get(pack_id) or INSTA_SHOT_PACKS["carousel-4"]
    look_desc = _describe_look(profile)
    wardrobe_list = profile.get("wardrobe") if isinstance(profile.get("wardrobe"), list) else []
    rooms_list = profile.get("rooms") if isinstance(profile.get("rooms"), list) else []

    chosen_room = location.strip() or (str(rooms_list[0]) if rooms_list else _PLACE_BY_NICHE.get(str(profile.get("niche")), ROOM_PRESETS[0]))
    chosen_outfit = wardrobe.strip() or (str(wardrobe_list[0]) if wardrobe_list else WARDROBE_PRESETS[0])
    name = str(profile.get("name") or "creator")
    city = str(profile.get("city") or "")

    out: list[dict[str, str]] = []
    for idx, (label, def_cam, def_light, def_expr) in enumerate(pack["shots"]):
        cam = camera.strip() or def_cam
        lgt = lighting.strip() or def_light
        expr = expression.strip() or def_expr
        prompt = _finish(
            f"{cam} of {look_desc}. "
            f"Wearing {chosen_outfit}. "
            f"Setting: {chosen_room}. "
            f"Expression: {expr}. "
            f"Lighting: {lgt}. "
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


def post_words(post: dict[str, Any]) -> str:
    """The details of one planned photo as the words the photo model gets. Every detail may be empty."""
    get = lambda k: " ".join(str(post.get(k) or "").split()).strip(" .")  # noqa: E731
    parts = [get("what"), get("place") and f"Place: {get('place')}", get("outfit") and f"Wearing {get('outfit')}", get("light") and f"Light: {get('light')}", get("face") and f"Expression: {get('face')}", get("how") and f"Taken as: {get('how')}"]
    return ". ".join(p for p in parts if p)


def own_day(profile: dict[str, Any], scene: str, location: str, wardrobe: str, style: str = "phone") -> str:
    """The prompt of one day of the month, from words the user can change."""
    return _own_shot_prompts(profile, [post_words({"what": scene, "place": location, "outfit": wardrobe})], style, "")[0]["prompt"]


def _own_shot_prompts(profile: dict[str, Any], ideas: list[str], style: str, note: str) -> list[dict[str, str]]:
    ideas = [" ".join(str(x).split()).rstrip(" .") for x in ideas]
    ideas = [x for x in ideas if x]
    if not ideas:
        raise ValueError("Describe at least one photo")
    if len(ideas) > MAX_OWN_PHOTOS:
        raise ValueError(f"At most {MAX_OWN_PHOTOS} photos at a time")
    name = str(profile.get("name") or "creator")
    _, called, end = PHOTO_STYLES.get(style) or PHOTO_STYLES["phone"]
    note = " ".join(note.split()).rstrip(" .")
    note = f"{note}. " if note else ""
    return [
        {
            "index": str(i),
            "label": idea if len(idea) <= 48 else idea[:48].rsplit(" ", 1)[0] + "…",
            "camera": called,
            "prompt": _finish(f"{called} of {_describe_look(profile)}. {idea}. {note}", end),
            "caption": idea,
            "reel_motion_prompt": f"Handheld 9:16 smartphone video of {name}. {idea}. {note}Subtle natural camera shake, natural breathing and blink motion.",
        }
        for i, idea in enumerate(ideas, 1)
    ]


def generate_30_day_calendar(profile: dict[str, Any], *, pace: str = "steady") -> list[dict[str, Any]]:
    """Generate a 30-day story-driven Instagram content calendar with 30 unique hooks & weekly themes."""
    niche = str(profile.get("niche") or "Lifestyle / Travel")
    city = str(profile.get("city") or "the city")
    interests = [x.strip() for x in str(profile.get("interests") or _INTERESTS_BY_NICHE.get(niche, "coffee, morning walks, design")).split(",") if x.strip()]
    wardrobe = profile.get("wardrobe") if isinstance(profile.get("wardrobe"), list) and profile.get("wardrobe") else WARDROBE_PRESETS
    rooms = profile.get("rooms") if isinstance(profile.get("rooms"), list) and profile.get("rooms") else [*([_PLACE_BY_NICHE[niche]] if niche in _PLACE_BY_NICHE else []), *ROOM_PRESETS]
    look_desc = _describe_look(profile)
    tag = niche.lower().split("/")[0].strip().replace(" ", "")

    if pace == "max-growth":
        formats = ["9:16 Reel", "4:5 Carousel", "9:16 Reel", "9:16 Story", "9:16 Reel"]
    elif pace == "balanced":
        formats = ["4:5 Feed", "9:16 Reel", "4:5 Carousel", "9:16 Story"]
    else:  # steady
        formats = ["4:5 Feed", "9:16 Story", "4:5 Carousel", "9:16 Reel", "4:5 Feed"]

    calendar: list[dict[str, Any]] = []
    for day in range(1, 31):
        week, week_theme, hook = _WEEKLY_HOOKS[day - 1]
        fmt = formats[(day - 1) % len(formats)]
        outfit = str(wardrobe[(day - 1) % len(wardrobe)])
        room = str(rooms[(day - 1) % len(rooms)])
        topic = interests[(day - 1) % len(interests)]
        light = LIGHTING_PRESETS[(day - 1) % len(LIGHTING_PRESETS)]
        tpl = _CAPTION_TEMPLATES[(day - 1) % len(_CAPTION_TEMPLATES)]
        scene = f"{room} — {topic}"
        caption = tpl.format(day=day, hook=hook, city=city, topic=topic, tag=tag)
        prompt = (
            f"Candid photo of {look_desc}, wearing {outfit}, in {room}, "
            f"theme: {topic}. {light}. {REAL_PHOTO}"
        )
        calendar.append(
            {
                "day_num": day,
                "week": week,
                "week_theme": week_theme,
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
