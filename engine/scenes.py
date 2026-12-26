"""A photo of each scene before its video: what to ask the photo model, and who has to be in it."""

from __future__ import annotations

import re

from engine.prompt_compiler import is_h3_prompt

_SPOKEN = re.compile(
    r"@?[\w'-]+(?: \([^)]*\))* (?:says?|asks?|shouts?|whispers?|replies|sings?|yells?|calls out)[,:]? ?(?:<d>.*?</d>|\"[^\"]*\")[.,]?", re.I | re.S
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


def scene_prompt(video_prompt: str, people: list[str]) -> str:
    """people: one name per character photo handed to the model, in the same order."""
    scene = f"{still_prompt(video_prompt)} A sharp photo with natural skin texture. No captions, no lettering."
    if not people:
        return scene
    if len(people) == 1:
        who = f"The person in the photo is {people[0]}: keep the same face, hair and age. {people[0]} is alone in the picture, nobody else is visible."
    else:
        who = " ".join(f"The person in Image-{i} is {name}." for i, name in enumerate(people, 1)) + " Keep each face, hair and age the same."
    return f"{who} Show them in a new scene with a new pose and background: {scene}"


def portrait_prompt(name: str, traits: str = "", marks: str = "", wardrobe: str = "") -> str:
    look = ", ".join(x.strip().rstrip(".") for x in (traits, marks) if x.strip())
    wear = wardrobe.split(",")[0].strip()
    return (
        f"Portrait photo of {name}, an adult{', ' + look if look else ''}{', wearing ' + wear if wear else ''}. Head and shoulders, facing the camera, "
        "calm expression, eyes open, soft daylight, plain light grey background. Natural skin texture, sharp focus. No lettering."
    )
