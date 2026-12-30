"""A photo of each scene before its video: what to ask the photo model, and who has to be in it."""

from __future__ import annotations

import re

from engine.prompt_compiler import is_h3_prompt

_SPOKEN = re.compile(
    r"(?<![\w'-])@?(?!(?:that|which|it|signs?|posters?|banners?|labels?|covers?|screens?|boards?|chalkboard|mugs?|cups?|cakes?|cards?|notes?|t-shirts?|shirts?|books?|doors?|windows?)\b)[\w'-]+(?: \([^)]*\))* (?:says?|asks?|shouts?|whispers?|replies|sings?|yells?|calls out)(?: in an? [^\".\n]{1,80}? voice| \w+ly| to @?[\w'-]+){0,2}[,:]? ?(?:<d>.*?</d>|\"[^\"]*\")[.,]?", re.I | re.S
)
_MOVES = re.compile(r"\b(?:audio|soundscape|we hear|background music)\b", re.I)


def still_prompt(video_prompt: str) -> str:
    """The first moment of a video prompt as a photo: no spoken words (they would be painted as text), no sound."""
    text = video_prompt
    if is_h3_prompt(text):
        text = text.split("integrated_multimodal_description:", 1)[1].split("\n\noverall_soundscape:")[0]
    text = _SPOKEN.sub("", re.sub(r"\[Shot \d+\]|\[\d+(?:\.\d+)?s?\s*-\s*\d+(?:\.\d+)?s?\]", "", text))
    kept = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if re.search(r"\w", s) and not _MOVES.search(s)]
    return " ".join(kept).replace("@", "")


_OUTER = re.compile(r"\b(coat|raincoat|jacket|blazer|hoodie|cardigan|kimono|robe|bathrobe|vest|waistcoat|dungarees|overalls)\b", re.I)
_UNDER = re.compile(r"\b(t-?shirt|tee|shirt|blouse|top|jumper|sweater|turtleneck|polo|dress|bodysuit|sweatshirt|knit)\b", re.I)


_WANTS_WORDS = re.compile(r"[\"“”]|(?<!\w)'[^']{1,60}'(?!\w)|\b(titled|text|words?|lettering|logo|writing|written|slogan|saying|label(?:l?ed)|spells?)\b", re.I)


_CARRIES_WORDS = re.compile(r"\b(books?|notebooks?|magazines?|newspapers?|letters?|menus?|posters?|signs?|(?:cereal |cardboard )?box(?:es)?|packages?|packets?|bottles?|cans?|jars?|phones?|laptops?|t-shirts?|mugs?|cups?|bags?|cards?)\b", re.I)


def lettering(prompt: str) -> str:
    """What to do with writing in a photo. Left alone, a book came back with a made-up title, also after "no lettering".

    Only things the user named are mentioned: "signs and packages are blank" put signs and packages into a park."""
    if _WANTS_WORDS.search(prompt):
        return "That is the only writing in the picture, spelled exactly like that. Everything else is bare."
    things = list(dict.fromkeys(x.lower() for x in _CARRIES_WORDS.findall(prompt)))[:4]
    return " ".join(f"The {x} {'are' if x.endswith('s') else 'is'} plain and blank, in one colour, without a title or print." for x in things)


_UNDRESSED = re.compile(
    r"\b(naked|nude|nudity|topless|bottomless|bikini|lingerie|underwear|bra|panties|swimsuit|swimwear|undressed|unclothed|nsfw|boudoir|erotic|explicit|sex|intimate|intercourse|sensual|shirtless|bare\s+(?:chest|skin|body|back))\b",
    re.I,
)


def dressed(prompt: str) -> str:
    """Words that keep people clothed. A coat with nothing named under it came back with nothing under it, so a top is named."""
    if _UNDRESSED.search(prompt):
        return ""
    under = "Under the outer layer is a plain white crew-neck T-shirt, clearly visible. " if _OUTER.search(prompt) and not _UNDER.search(prompt) else ""
    return f"{under}Everyone wears complete everyday clothes: chest and hips are covered by fabric."


def keep_in_view(prompt: str, names: list[str]) -> str:
    """Words for a clip that goes on from the one before: in a long take the camera drifted away from the person and the light went out."""
    stay = f" The camera stays with {' and '.join(names)}, whose face is in the picture the whole time." if names else ""
    return f"{prompt.rstrip()}{stay} The light stays as bright as at the start of the clip."


def swap_prompt(who: str, name: str, looks: str) -> str:
    """Words for the H3 character-swap LoRA. Without "nothing of ... remains" and the new person's own looks, the old hair stays.

    who may be named only once: a second "long red hair" brought the hair back (same seed, with and without)."""
    who = re.sub(r"^(the|a|an)\s+", "", who.strip().rstrip("."), flags=re.I) or "person"
    looks = f": {looks.strip().rstrip('.')}" if looks.strip() else ""
    return (
        f"Replace the {who} in <Video 1> with the character in <Picture 1>, {name}{looks}. The character's head, hairstyle, face and clothing come only from <Picture 1>; "
        f"nothing of the original person's hair or clothes remains. Follow the source performance's pose, gaze, expression and movement. Preserve the scene and the other people."
    )


_DRAWN = re.compile(r"\b(anime|cartoon|animated|animation|hand-drawn|3d film|watercolou?r|comic|pixel art|claymation|illustrat\w+|concept painting|cel shading)\b", re.I)


# What a look button means to the models. Only the button's own words are exchanged, so a look in the user's words stays as written.
_ANIME = "2D anime film, hand-drawn clean line art, flat cel shading with crisp shadows, large expressive eyes, softly painted background"
_TOON = "3D animated family film, rounded friendly shapes, big glossy eyes, soft fur and cloth detail, warm global light, shallow depth of field"
_LOOKS = {
    "anime, hand-drawn 2d animation": _ANIME, "anime drawing": _ANIME, "3d animated cartoon film": _TOON, "3d cartoon": _TOON,
    "realistic, natural light, everyday places": "Live-action, unposed everyday footage, natural skin with visible pores, available light, true colours",
    "cinematic": "Live-action feature film, natural skin, motivated light, gentle contrast, shallow depth of field",
    "documentary": "Live-action documentary, handheld camera, available light, real skin, unposed people",
    "product studio": "Live-action product commercial, clean studio, soft box light, crisp edges and true material texture",
    "social energy": "Live-action vertical phone video, bright daylight, natural skin, lively and unposed",
    "black and white film": "Live-action black and white film, rich greys, soft grain, one strong light from the side",
    "photoreal": "Real photo, natural skin with visible pores, available light, true colours",
    "social media phone photo": "Casual phone photo, deep focus, available light, real skin with small flaws, slightly off-centre",
    "concept art": "Digital concept painting, visible brush strokes, strong shapes, dramatic light",
}


def full_look(prompt: str) -> str:
    """The short name of a look button, written out for the model."""
    return re.sub(r"(Style(?:: | — (?:Look: )?))([^.\n]+)(?=\.|$)", lambda m: m[1] + _LOOKS.get(m[2].strip().lower(), m[2]), prompt)


def scene_prompt(video_prompt: str, people: list[str], family: str = "", *, has_body_ref: bool = False, body_desc: str = "") -> str:
    """people: one name per character photo handed to the model, in the same order."""
    cleaned = re.sub(r"^integrated_multimodal_description:\s*(?:\[Shot\s*\d+\]\s*)?", "", video_prompt.strip(), flags=re.I)
    cleaned = re.sub(r"\n\s*overall_soundscape:.*$", "", cleaned, flags=re.I | re.S)
    for n in people:
        cleaned = re.sub(rf"@({re.escape(n)})(?!\w)", r"\1", cleaned, flags=re.I)
    base = still_prompt(cleaned)
    if people and family != "qwen-image" and not any(re.search(rf"(?<![\w@]){re.escape(n)}(?!\w)", base, re.I) for n in people):
        base = f"{' and '.join(people)}, {base}"
    if people and family == "qwen-image":  # it also edits photos: with the person first it only changed their photo
        clean_b = body_desc.strip().rstrip(".") if body_desc else ""
        if clean_b and len(people) in (1, 2):
            if re.search(rf"(?<![\w@]){re.escape(people[0])}(?!\w)", base, re.I):
                base = re.sub(rf"(?<![\w@])({re.escape(people[0])})(?!\w)", rf"\1 ({clean_b})", base, count=1, flags=re.I)
            else:
                base = f"{base} {people[0]} ({clean_b}) is in it."
        if len(people) == 1 and has_body_ref:
            lock = (
                f"Use picture 1 for {people[0]}'s exact full-body figure, bust, waist, and hip proportions, "
                f"and picture 2 for {people[0]}'s exact face, eyes, hair, and age "
                f"(match her body proportions from picture 1 faithfully — neither slimmer nor exaggerated)."
            )
        elif len(people) == 2 and has_body_ref:
            lock = (
                f"Use picture 1 for {people[0]}'s exact full-body figure, bust, waist, and hip proportions, "
                f"picture 2 for {people[0]}'s exact face, eyes, and hair, and picture 3 for {people[1]}'s exact face, hair, and age "
                f"(match {people[0]}'s body proportions from picture 1 faithfully — neither slimmer nor exaggerated)."
            )
        elif len(people) == 1:
            lock = f"Use the attached picture only to know what {people[0]} looks like. Keep the same face, hair and age."
        else:
            who = ", ".join(f"picture {i} is {n}" for i, n in enumerate(people, 1))
            lock = f"Use the attached pictures only to know what people look like: {who}. Keep the same face, hair and age."
        cloth = dressed(cleaned)
        return f"{base} {lettering(base)} {lock} Do not copy the pose, background or light.{' ' + cloth if cloth else ''}".strip()
    look = "One clear picture, drawn in exactly this style, not a photo." if _DRAWN.search(video_prompt) else "A sharp photo with natural skin texture."
    scene = f"{base} {look} {lettering(base)}"
    if not people:
        return scene
    if len(people) == 1:
        who = f"The person in the photo is {people[0]}: keep the same face, hair and age. {people[0]} is alone in the picture, nobody else is visible."
    else:
        who = " ".join(f"The person in Image-{i} is {name}." for i, name in enumerate(people, 1)) + " Keep each face, hair and age the same."
    return f"{who} Show them in a new scene with a new pose and background: {scene}"


# Words for people who are not in the cast: then the clip may show more people than the named ones.
OTHERS = re.compile(r"\b(man|men|woman|women|boy|girl|child|children|kids?|people|crowds?|guests?|friends?|family|strangers?|waiters?|waitress|police\w*|officers?|soldiers?|passengers?|audience|team|couple|neighbou?rs?|someone|everyone|others)\b", re.I)


def place_prompt(place: str, look: str = "") -> str:
    return f"{place.strip().rstrip('.')}. A wide view of the whole place, empty, nobody in it. {look.strip().rstrip('.') + '. ' if look.strip() else ''}No captions, no lettering."


def portrait_prompt(name: str, traits: str = "", marks: str = "", wardrobe: str = "") -> str:
    look = ", ".join(x.strip().rstrip(".") for x in (traits, marks) if x.strip())
    wear = wardrobe.split(",")[0].strip()
    return (
        f"Portrait photo of {name}, an adult{', ' + look if look else ''}{', wearing ' + wear if wear else ''}. Head and shoulders, facing the camera, "
        "calm expression, eyes open, soft daylight, plain light grey background. Unretouched photo from a full-frame camera with an 85mm lens: visible pores, "
        "fine lines around the eyes, slightly uneven skin tone, single stray hairs, sharp focus on the eyes. No lettering."
    )
