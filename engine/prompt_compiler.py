"""Model-Aware Prompt Compiler (clean-room OpenH3 Context-IR + LTX / Wan / FLUX / Z-Image / SDXL).

Pure stdlib Python (Apache-2.0). Turns plain story prose with `@tags` into the exact
structured brief each local model expects — zero ComfyUI required, optional local LLM refine.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib import request as urlrequest

_AT_TAG_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_-]{0,31})")

MODEL_SAMPLING_DEFAULTS: dict[str, dict[str, Any]] = {
    "minimax-h3": {"recommended_steps": 16, "recommended_cfg": 4.0, "recommended_fps": 24},
    "ltx": {"recommended_steps": 8, "recommended_cfg": 3.0, "recommended_fps": 24},
    "wan": {"recommended_steps": 16, "recommended_cfg": 5.0, "recommended_fps": 16},
    "flux-schnell": {"recommended_steps": 4, "recommended_cfg": 1.0, "recommended_fps": 1},
    "flux": {"recommended_steps": 16, "recommended_cfg": 3.5, "recommended_fps": 1},
    "z-image": {"recommended_steps": 6, "recommended_cfg": 1.5, "recommended_fps": 1},
    "sdxl": {"recommended_steps": 20, "recommended_cfg": 5.5, "recommended_fps": 1},
}


def extract_at_tags(text: str) -> list[str]:
    """Return unique `@tag` names in first-seen order (excluding @speaks)."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _AT_TAG_RE.finditer(text or ""):
        tag = m.group(1)
        if tag.lower() == "speaks":
            continue
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            out.append(tag)
    return out


def _infer_family(model: str, task: str) -> str:
    m = (model or "auto").strip().lower()
    if "minimax" in m or "h3" in m:
        return "minimax-h3"
    if "ltx" in m:
        return "ltx"
    if "wan" in m:
        return "wan"
    if "flux" in m:
        return "flux"
    if "z-image" in m or "z_image" in m or "zimage" in m:
        return "z-image"
    if "sdxl" in m:
        return "sdxl"
    if task == "t2i":
        return "flux"
    return "minimax-h3"


def _frame_grid_timecodes(duration_sec: float, fps: int, story: str) -> list[dict[str, Any]]:
    dur = max(1.0, min(30.0, float(duration_sec or 5.0)))
    fps_val = max(1, int(fps or 24))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", story.strip()) if s.strip()]
    if not sentences:
        sentences = [story.strip() or "Establishing cinematic action."]

    seg_count = min(max(1, len(sentences)), 4)
    if dur <= 3.0 and seg_count > 1:
        seg_count = 1
    elif dur <= 6.0 and seg_count > 2:
        seg_count = 2

    total_frames = max(fps_val, int(round(dur * fps_val)))
    base_step = total_frames // seg_count
    blocks: list[dict[str, Any]] = []
    start_f = 0
    for i in range(seg_count):
        end_f = total_frames if i == seg_count - 1 else start_f + base_step
        start_s = round(start_f / fps_val, 2)
        end_s = round(end_f / fps_val, 2)
        chunk_text = sentences[i] if i < len(sentences) else sentences[-1]
        if seg_count == 1 and len(sentences) > 1:
            chunk_text = " ".join(sentences)
        blocks.append(
            {
                "label": f"[{start_s:.1f}s-{end_s:.1f}s]",
                "start_frame": start_f,
                "end_frame": end_f,
                "text": chunk_text,
            }
        )
        start_f = end_f
    return blocks


def compile_model_prompt(
    story: str,
    *,
    model: str = "auto",
    task: str = "t2v",
    duration_sec: float = 5.0,
    fps: int = 24,
    references: dict[str, str] | None = None,
    dialogue: str = "",
    audio_cue: str = "",
    camera: str = "",
    lighting: str = "",
    style: str = "",
) -> dict[str, Any]:
    """Compile plain story prose + `@tags` into the optimal structure for the target model family."""
    clean_story = (story or "").strip()
    if not clean_story:
        raise ValueError("Story or prompt text is required")

    family = _infer_family(model, task)
    model_low = (model or "").lower()
    sampling_key = "flux-schnell" if (family == "flux" and "schnell" in model_low) else family
    sampling = dict(MODEL_SAMPLING_DEFAULTS.get(sampling_key, MODEL_SAMPLING_DEFAULTS["ltx"]))
    tags = extract_at_tags(clean_story)
    refs_in = references or {}
    refs_lower = {str(k).lower(): str(v).strip() for k, v in refs_in.items() if str(v).strip()}
    for k in refs_in.keys():
        if k.lower() not in {t.lower() for t in tags}:
            tags.append(k)

    def _expand_tags_inline(text: str) -> str:
        def _repl(match: re.Match[str]) -> str:
            t = match.group(1)
            traits = refs_lower.get(t.lower())
            return f"{t} ({traits})" if traits else t
        return re.sub(r"@([A-Za-z][A-Za-z0-9_-]*)", _repl, text)

    bindings: dict[str, str] = {}
    for idx, tag in enumerate(tags, start=1):
        bindings[f"@{tag}"] = f"<Picture {idx}>"

    clean_cam = camera.strip() or ("natural handheld smartphone camera with subtle movement" if "reel" in clean_story.lower() else "steady cinematic camera move")
    clean_light = lighting.strip() or "natural motivated lighting with soft shadows"
    clean_style = style.strip()
    clean_dlg = dialogue.strip()
    clean_audio = audio_cue.strip() or "natural room tone and subtle environmental ambience"

    timecodes: list[dict[str, Any]] = []
    negative = ""

    if family == "minimax-h3":
        # OpenH3 Context-IR style fixed sections + <Picture N> bindings + legal frame-grid timecodes
        bound_story = clean_story
        for at_tag, pic_ref in bindings.items():
            bound_story = re.sub(rf"(?<!\w){re.escape(at_tag)}(?!\w)", f"{at_tag} ({pic_ref})", bound_story)

        timecodes = _frame_grid_timecodes(duration_sec, fps, bound_story)
        sec_refs = (
            [f"- {pic_ref}: {at_tag}" + (f" ({refs_in[at_tag[1:]]})" if refs_in.get(at_tag[1:]) else "") for at_tag, pic_ref in bindings.items()]
            if bindings
            else ["- No external picture references bound."]
        )
        sec_timeline = [f"{tc['label']} {tc['text']}" for tc in timecodes]
        sec_audio = []
        if clean_dlg:
            speaker_ref = next(iter(bindings.values()), "Subject")
            sec_audio.append(f'@speaks({speaker_ref}): "{clean_dlg}"')
        sec_audio.append(f"Ambience: {clean_audio}")

        lines = [
            "[Subject & References]",
            *sec_refs,
            "",
            "[Timeline]",
            *sec_timeline,
            "",
            "[Dialogue & Audio]",
            *sec_audio,
            "",
            "[Camera & Continuity]",
            f"Camera: {clean_cam}. Lighting: {clean_light}." + (f" Style: {clean_style}." if clean_style else ""),
            "Keep identity, wardrobe, and environment consistent across the entire duration.",
        ]
        compiled = "\n".join(lines)
        negative = "warped face, extra limbs, flickering identity, logos, watermarks, text overlays"
        notes = "Compiled to H3 Context-IR (fixed sections, <Picture N> bindings, frame-grid timecodes)."

    elif family == "ltx":
        # Flowing present-tense cinematic paragraph (camera -> motion -> light/texture -> audio)
        parts = [clean_cam.capitalize() + "."]
        body = _expand_tags_inline(clean_story)
        parts.append(body.rstrip(".") + ".")
        parts.append(f"Illuminated by {clean_light}, natural skin and material texture.")
        if clean_style:
            parts.append(f"{clean_style} look.")
        if clean_dlg:
            parts.append(f'The subject speaks naturally, saying "{clean_dlg}" over {clean_audio}.')
        else:
            parts.append(f"Audio features {clean_audio}.")
        compiled = " ".join(parts)
        negative = "blurry, low quality, distorted anatomy, jittery flicker, watermark, text"
        notes = "Compiled to flowing present-tense LTX 2.5 cinematic paragraph with synced audio cue."

    elif family == "wan":
        # Motion-first visual brief (no dialogue tags)
        body = _expand_tags_inline(clean_story)
        parts = [
            body.rstrip(".") + ".",
            f"Camera motion: {clean_cam}.",
            f"Lighting and atmosphere: {clean_light}.",
        ]
        if clean_style:
            parts.append(f"Visual aesthetic: {clean_style}.")
        parts.append("Smooth continuous motion, crisp subject focus, physically grounded movement.")
        compiled = " ".join(parts)
        negative = "static frame, warped hands, morphed face, oversaturated, text, logos, watermarks, compression artifacts"
        notes = "Compiled to motion-first Wan 2.2 visual brief."

    else:
        # FLUX / Z-Image / SDXL: natural photographic brief, zero tag spam, no logos/lettering
        body = _expand_tags_inline(clean_story)
        opt = clean_cam if clean_cam else "35mm candid lens, natural depth of field"
        parts = [body.rstrip(".") + ".", f"Shot on {opt}, {clean_light}."]
        if clean_style:
            parts.append(f"{clean_style}.")
        parts.append("Authentic natural skin texture, realistic pores and fabric detail, no logos and no lettering.")
        compiled = " ".join(parts)
        negative = "plastic skin, waxy face, extra fingers, deformed anatomy, duplicate reflections, logos, lettering, watermark"
        notes = f"Compiled to clean photographic brief for {family}."

    return {
        "family": family,
        "compiled_prompt": compiled,
        "negative_prompt": negative,
        "reference_bindings": bindings,
        "timecodes": timecodes,
        "sampling": sampling,
        "notes": notes,
    }


def refine_with_local_llm(
    compiled: dict[str, Any],
    story: str,
    *,
    endpoint: str = "http://127.0.0.1:11434/v1/chat/completions",
    model_name: str = "qwen2.5:7b",
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Optional best-effort refinement via a local OpenAI-compatible LLM (Ollama / LM Studio)."""
    sys_msg = (
        f"You are a prompt compiler for the {compiled.get('family', 'video')} generative model. "
        "Preserve every section header, <Picture N> reference tag, and [start-end] timecode exactly. "
        "Tighten visual specificity without adding commentary or markdown fences."
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Original story:\n{story}\n\nDraft compiled brief:\n{compiled['compiled_prompt']}"},
        ],
        "temperature": 0.35,
    }
    try:
        req = urlrequest.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data["choices"][0]["message"]["content"]).strip()
        if not text:
            raise ValueError("Empty LLM response")
        return {**compiled, "compiled_prompt": text, "enhanced": True, "llm_model": model_name}
    except Exception:
        return {
            **compiled,
            "enhanced": False,
            "reason": "Local LLM not reachable — using instant deterministic compiler",
        }
