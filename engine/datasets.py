"""4-step Persona & LoRA Dataset builder (Face -> Body -> Sheet -> Reference-driven Dataset + .zip)."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

BODY_PRESETS: list[str] = [
    "Editorial Neutral",
    "Athletic",
    "Techwear / Street",
    "Business / Formal",
    "Casual Everyday",
]

_SHOT_LIBRARY: list[dict] = [
    {"label": "Cafe Candid", "scene": "seated at a sunlit sidewalk cafe, holding a ceramic cup, natural candid expression"},
    {"label": "Golden Hour Street", "scene": "walking across a warm golden hour city street, soft backlight, shallow depth of field"},
    {"label": "Studio Portrait", "scene": "clean head-and-shoulders studio portrait, neutral grey backdrop, soft key light"},
    {"label": "Window Light", "scene": "standing beside a tall apartment window, soft diffused daylight, calm gaze"},
    {"label": "Crosswalk Motion", "scene": "mid-stride crossing an urban intersection, subtle motion, crisp 50mm lens"},
    {"label": "Rooftop Dusk", "scene": "leaning on a rooftop railing at blue hour, distant city bokeh"},
    {"label": "Bookstore Aisle", "scene": "browsing warm wooden bookshelves indoors, gentle rim light"},
    {"label": "Park Bench", "scene": "relaxed pose on a shaded park bench, dappled afternoon light"},
    {"label": "Over-Shoulder Look", "scene": "looking back over shoulder outdoors, wind catching hair"},
    {"label": "Neon Evening", "scene": "standing under soft rain-slicked neon awning at night, crisp reflections"},
    {"label": "Low Angle Hero", "scene": "confident low-angle 3/4 portrait against clean architectural concrete"},
    {"label": "Minimal Kitchen", "scene": "leaning on a matte stone kitchen counter in morning light, natural smile"},
]

DATASET_PACKS: dict[str, dict] = {
    "starter-4": {
        "id": "starter-4",
        "label": "Starter · 4 shots",
        "description": "Fast preview batch covering candid, outdoor, studio, and daylight.",
        "shots": _SHOT_LIBRARY[:4],
    },
    "lifestyle-8": {
        "id": "lifestyle-8",
        "label": "Lifestyle · 8 shots",
        "description": "Varied poses, environments, and lighting for consistent identity.",
        "shots": _SHOT_LIBRARY[:8],
    },
    "editorial-12": {
        "id": "editorial-12",
        "label": "Editorial · 12 shots",
        "description": "Full 12-image LoRA training dataset across studio and real-world scenes.",
        "shots": _SHOT_LIBRARY[:12],
    },
}


def list_dataset_packs() -> dict:
    return {
        "packs": list(DATASET_PACKS.values()),
        "body_presets": BODY_PRESETS,
    }


def build_face_prompt(name: str, trigger: str, traits: str, marks: str = "") -> str:
    bits = [
        f"Ultra-realistic close-up portrait of {name} ({trigger})",
        traits.strip() or "natural skin texture, sharp eyes, balanced facial features",
    ]
    if marks.strip():
        bits.append(f"distinctive features: {marks.strip()}")
    bits.append("neutral grey studio background, soft directional key light, 85mm lens, photorealistic")
    return ". ".join(b.rstrip(".") for b in bits if b.strip()) + "."


def build_body_prompt(name: str, trigger: str, traits: str, body_preset: str, wardrobe: str = "") -> str:
    bits = [
        f"Full-body studio reference shot of {name} ({trigger})",
        traits.strip(),
        f"build and posture: {body_preset}",
    ]
    if wardrobe.strip():
        bits.append(f"wearing {wardrobe.strip()}")
    bits.append("neutral A-pose facing camera, consistent face identity, matte grey studio backdrop, even lighting")
    return ". ".join(b.rstrip(".") for b in bits if b.strip()) + "."


def build_dataset_prompts(
    persona: dict,
    pack_id: str = "starter-4",
    custom_scenes: list[str] | None = None,
) -> list[dict]:
    """Generate prompt + LoRA training `.txt` caption pairs anchored on the persona's trigger word."""
    trigger = str(persona.get("trigger_word") or persona.get("name") or "subject").strip()
    traits = str(persona.get("traits") or "").strip()
    marks = str(persona.get("marks") or "").strip()
    wardrobe = str(persona.get("wardrobe") or "").strip()
    body = str(persona.get("body_preset") or "Editorial Neutral").strip()

    pack = DATASET_PACKS.get(pack_id, DATASET_PACKS["starter-4"])
    shots = list(pack["shots"])
    if custom_scenes:
        for idx, line in enumerate(custom_scenes, start=1):
            clean = line.strip()
            if clean:
                shots.append({"label": f"Custom {idx}", "scene": clean})

    identity = ", ".join(p for p in [traits, marks, body, f"wearing {wardrobe}" if wardrobe else ""] if p)
    results: list[dict] = []
    for shot in shots:
        scene = shot["scene"]
        prompt = f"Photorealistic photo of {trigger}, {identity}, {scene}. Natural lighting, authentic skin texture, exact face consistency."
        caption = f"{trigger}, {scene}" + (f", {identity}" if identity else "")
        results.append(
            {
                "label": shot["label"],
                "prompt": prompt,
                "caption": caption,
            }
        )
    return results


def export_dataset_zip(persona: dict, items: list[dict], out_zip: Path) -> dict:
    """Package every kept dataset image with its matching `.txt` caption and `metadata.json`."""
    kept = [it for it in items if it.get("kept", 1) and it.get("media_path") and Path(it["media_path"]).is_file()]
    if not kept:
        raise ValueError("No rendered kept dataset images available to export.")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    meta_records: list[dict] = []
    img_count = 0
    cap_count = 0

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, item in enumerate(kept, start=1):
            src = Path(item["media_path"])
            stem = f"{idx:03d}_{persona.get('trigger_word') or 'persona'}"
            img_name = f"{stem}{src.suffix.lower() or '.png'}"
            txt_name = f"{stem}.txt"
            zf.write(src, arcname=img_name)
            img_count += 1
            caption = str(item.get("caption") or "").strip()
            zf.writestr(txt_name, caption + "\n")
            cap_count += 1
            meta_records.append({"file": img_name, "caption": txt_name, "label": item.get("label", ""), "text": caption})

        zf.writestr(
            "metadata.json",
            json.dumps(
                {
                    "persona": persona.get("name"),
                    "trigger_word": persona.get("trigger_word"),
                    "count": img_count,
                    "items": meta_records,
                },
                indent=2,
            ),
        )

    return {
        "zip_path": str(out_zip),
        "image_count": img_count,
        "caption_count": cap_count,
        "bytes": out_zip.stat().st_size,
    }
