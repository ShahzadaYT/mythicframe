"""Model-Aware Prompt Compiler (official MiniMax H3 layout, LTX / Wan / FLUX / Z-Image / SDXL).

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
    "sensenova": {"recommended_steps": 8, "recommended_cfg": 1.0, "recommended_fps": 1},
    "qwen-image": {"recommended_steps": 8, "recommended_cfg": 1.0, "recommended_fps": 1},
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
    if "sensenova" in m:
        return "sensenova"
    if "qwen" in m:
        return "qwen-image"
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
        # The last segment takes every remaining sentence so none is dropped.
        chunk_text = " ".join(sentences[i:]) if i == seg_count - 1 else sentences[i]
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


_SPEECH = re.compile(r'(?P<who>@?[\w\'-]+(?: \([^)]*\))?) (?P<how>says?|asks?|shouts?|whispers?|replies|sings?|yells?|calls out)(?P<voice> in an? [^".<>]{2,60} voice)?[,:]? "(?P<line>[^"]+)"', re.I)
_SOUND_LINE = re.compile(r"\b(hear|sounds?|audio|ambien\w+)\b", re.I)
_TALK = re.compile(r"<d>|\"|\b(speak|talk|say|said|tell|told|sing|sang|shout|whisper|yell|scream|laugh|ask|repl|call|chat|argu|discuss|announc|narrat|voice|interview|read\w* (?:it )?aloud)", re.I)
_CUT = re.compile(r"Cut at ([\d.]+) s: ")  # several scenes in one clip: "Lena reads. Cut at 4 s: Lena looks up."
_MUSIC_LINE = re.compile(r"\b(background music|soundtrack|musical score|film score)\b", re.I)
_SCRIPTS = (("Japanese", r"[\u3040-\u30ff]"), ("Korean", r"[\uac00-\ud7af]"), ("Chinese", r"[\u4e00-\u9fff]"), ("Russian", r"[\u0400-\u04ff]"), ("Arabic", r"[\u0600-\u06ff]"))


H3_START_PHOTO_LINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


def end_photo_line(photos: int, seconds: float) -> str:
    """MiniMax's fixed first line that ties the photos to the timeline (VIDEO_PROMPT_WRITING_GUIDE_base_en.md)."""
    how = "How the reference pictures align with the target video \u2014 "
    if photos == 2:
        return (
            f"{how}Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
            f"Picture 2 (from Shot 1) aligns with the {seconds:.2f}-second mark of the target video."
        )
    return f"{how}<Picture 1> (from [Shot 1]) aligns with the {seconds:.2f}-second mark of the target video."


def format_h3_reference_prompt(text: str, names: list[str], *, place: bool = False, nobody_else: bool = False) -> str:
    """MiniMax's six-part layout for clips with reference photos (VIDEO_PROMPT_WRITING_GUIDE_ref_en.md).

    names: what each photo shows ("the woman"), one per photo; the same name twice means the same subject.
    place: one more photo follows them and shows the empty place. nobody_else: only these people may be seen.
    """
    if "subject_definitions:" in text:
        return text
    subjects: dict[str, list[str]] = {}
    for i, name in enumerate(names, start=1):
        subjects.setdefault((name or "").strip().rstrip(".") or f"the subject of photo {i}", []).append(f"<Picture {i}>")
    base = format_h3_prompt(text)
    story, sound, music = (part.split(": ", 1)[1] for part in base.split("\n\n")[-3:])
    story = story.removeprefix("[Shot 1] ")
    look, _, action = story.partition(". ")
    action, *cuts = re.split(r"\n(?=\[Shot \d+\])", action)
    seen = ", ".join(f"[Shot {n}]" for n in range(1, len(cuts) + 2))
    labels = []
    for n, (name, pictures) in enumerate(subjects.items(), start=1):
        labels.append(f"<Subject {n}>")
        bare = re.sub(r"^(the|a|an)\s+", "", name, flags=re.I)
        action, found = re.subn(rf"(?i)\b(?:the|a|an)?\s*\b{re.escape(bare)}\b", f" <Subject {n}>, {name},", action, count=1)
        cuts = [re.sub(rf"(?i)\b(?:the|a|an)?\s*\b{re.escape(bare)}\b", f" <Subject {n}>, {name},", cut, count=1) for cut in cuts]
        if not found and not any(f"<Subject {n}>" in cut for cut in cuts):
            action = f"<Subject {n}>, {name}, is in the scene. {action}"
    definitions = [f"<Subject {n}> is {name} in {' and '.join(p)}." for n, (name, p) in enumerate(subjects.items(), start=1)]
    kept = [f"{x} (appears in {seen}): fully_preserved - face, shape, colours, clothing and details are retained." for x in labels]
    if nobody_else:
        who = " and ".join(subjects)
        action += f" {who} {'is the only person' if len(subjects) == 1 else 'are the only people'} in the scene, seen once, nobody else is there." if who else " Nobody is in the scene."
    if place:
        labels.append(f"<Subject {len(labels) + 1}>")
        definitions.append(f"{labels[-1]} is the place in <Picture {len(names) + 1}>.")
        kept.append(f"{labels[-1]} (appears in {seen}): partially_preserved - the same room or place, furniture, colours and light are retained, seen from the camera angle of this shot.")
        action += f" It happens in {labels[-1]}, the place."
    action = "\n".join(re.sub(r"\s{2,}", " ", part).strip() for part in (action, *cuts))
    return "\n\n".join([
        "subject_definitions:\n" + "\n".join(definitions),
        f"summary:\n[reference generation] The target video shows {' and '.join(labels)} in {f'{len(cuts) + 1} shots of one continuous scene' if cuts else 'one continuous shot'}.",
        "retention_analysis:\n" + "\n".join(kept),
        f"detailed_description:\nThe target video uses this style: {look}.\n[Shot 1] {action}",
        f"overall_soundscape:\n{sound}",
        f"non_diegetic_music:\n{music}",
    ])


def is_h3_prompt(text: str) -> bool:
    return "integrated_multimodal_description:" in text


def format_h3_prompt(
    text: str, *, style: str = "", camera: str = "", lighting: str = "", sound: str = "", music: str = "", first_frame: bool = False
) -> str:
    """Arrange plain text the way MiniMax H3 was trained to read it. The user's words are kept, only sorted.

    Layout: huggingface.co/MiniMaxAI/MiniMax-H3, docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md
    """
    if is_h3_prompt(text):
        return text
    text = re.sub(r"\s*(?=\bCut at [\d.]+ s: )", "\n", text)
    shared = re.search(r"\s*\bStyle(?:: | — (?:Look: )?)([^.\n]+)\.?", text)
    if shared and not style:  # the film's own look (compile_shot_prompt) goes first, instead of "Live-action, cinematic"
        style, text = shared[1], text[: shared.start()] + text[shared.end() :]
    speakers: dict[str, str] = {}

    def speech(m: re.Match[str]) -> str:
        who = speakers.setdefault(m["who"].lower(), f"S{len(speakers) + 1}")
        language = next((name for name, chars in _SCRIPTS if re.search(chars, m["line"])), "English")
        return f"{m['who']} ({who}) {m['how']}{m['voice'] or ''}: <d>[{language}] {m['line']}</d>"

    story, heard, scored = [], [sound.strip()] if sound.strip() else [], [music.strip()] if music.strip() else []
    # A quoted line can hold full stops, so sentences are only split outside quotes.
    text = re.sub(r'([.!?]")\s+(?=[A-Z@])', r'\1\n', text.strip())  # a quoted line can also end the sentence
    for part in re.findall(r'(?:"[^"]*"|[^".!?\n]|\.(?=\d))+[.!?]*', text):
        part = part.strip()
        if not re.search(r"\w", part):
            continue
        spoken = _SPEECH.sub(speech, part)
        target = story if _CUT.match(part) else scored if _MUSIC_LINE.search(part) else heard if _SOUND_LINE.search(part) and '"' not in part else story
        target.append(spoken if spoken.endswith((".", "!", "?", "</d>")) else spoken + ".")
    look = style.strip().rstrip(".") or "Live-action, cinematic"
    if not _TALK.search(" ".join(story)):  # without this a silent scene got a voice that said made-up words
        story[-1:] = [f"{story[-1]} Nobody speaks."] if story else []
        heard = heard or ["Only quiet room tone and the small sounds of what is seen: cloth, steps, objects. There is no human voice in the whole clip."]
    number = 1
    for i, part in enumerate(story):
        if cut := _CUT.match(part):
            number += 1
            view = "a new camera angle" if number % 2 else "a medium close-up"
            story[i] = f"\n[Shot {number}] At {int(float(cut[1]) // 60):02d}:{float(cut[1]) % 60:06.3f}, the shot cuts to {view}, going on from the same moment: {part[cut.end():]}"
    if camera.strip():
        story.append(camera.strip().rstrip(".") + ".")
    if lighting.strip():
        story.append(f"Lighting: {lighting.strip().rstrip('.')}.")
    told = " ".join(story).replace(" \n", "\n")
    fields = [
        f"integrated_multimodal_description: [Shot 1] {look}. {told}",
        f"overall_soundscape: {' '.join(heard) or 'Natural sound of the scene and of the visible actions.'}",
        f"non_diegetic_music: {' '.join(scored) or 'N/A'}",
    ]
    if first_frame:
        fields.insert(0, H3_START_PHOTO_LINE)
    return "\n\n".join(fields)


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
        timecodes = _frame_grid_timecodes(duration_sec, fps, clean_story)
        body = _expand_tags_inline(clean_story)
        if clean_dlg:
            who = tags[0] if tags else "The main subject"
            body = f'{body.rstrip(". ")}. {who} says "{clean_dlg}"'
        compiled = format_h3_prompt(
            body, style=clean_style, camera=camera.strip(), lighting=lighting.strip(), sound=audio_cue.strip(), first_frame=task == "i2v"
        )
        negative = ""  # H3 runs without a negative prompt
        notes = "Arranged in MiniMax's official H3 layout: one timeline, the soundscape, and the background music."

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

    elif family in ("sensenova", "qwen-image"):
        # Follows plain wording closely and writes text well, so only what was asked for is added.
        parts = [_expand_tags_inline(clean_story).rstrip(".") + "."]
        parts += [f"{x[0].upper()}{x[1:]}." for x in (camera.strip().rstrip("."), lighting.strip().rstrip("."), clean_style.rstrip(".")) if x]
        compiled = " ".join(parts)
        notes = f"Plain description for {'SenseNova' if family == 'sensenova' else 'Qwen-Image'}. Naming composition, light and texture gives better pictures; put text for signs in quotes."

    else:
        # FLUX / Z-Image / SDXL: natural photographic brief, zero tag spam, no logos/lettering
        body = _expand_tags_inline(clean_story)
        opt = camera.strip() or "35mm candid lens, natural depth of field"  # a photo has no camera move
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


_EXPAND_RULES = """- The user's sentence is already in the prompt, word for word. Do not repeat it or reword it.
- Never change what anyone does, holds or looks at.
- Do not add people, objects, clothing, colours or speech. Write no quotation marks.
- Only things a camera can see or a microphone can hear. No feelings, no poetry.
- Output only the new sentences."""

_EXPAND_SYSTEM = f"""You add detail after a video idea.
Rules:
- Write 2 to 4 sentences, present tense: the place, the light, the camera move, the background sounds.
{_EXPAND_RULES}

Example idea: a dog runs on a beach
Example output: Small waves roll in along the wet sand. Low evening sun lights the scene from the side. The camera tracks alongside at knee height. We hear waves and wind."""

# H3 follows a timeline, so it gets fewer, shorter sentences.
_EXPAND_SYSTEM_H3 = f"""You add detail after the first beat of a video shot.
Rules:
- Write 2 short sentences, present tense: one for the camera and light, one for the background sounds.
- The shot lasts about 5 seconds, so add no new action.
{_EXPAND_RULES}

Example idea: a dog runs on a beach
Example output: The camera tracks alongside at knee height in low evening sun. We hear waves and wind."""


def expand_idea(
    story: str,
    *,
    family: str = "",
    endpoint: str = "http://127.0.0.1:11434",
    model_name: str = "hermes3:8b",
    timeout: float = 120.0,
) -> str | None:
    """The user's own text, unchanged, followed by detail from a local Ollama model.

    The model runs on CPU and unloads right after. Returns None (caller keeps the
    user's text alone) if it is unreachable or adds nothing usable.
    """
    payload = {
        "model": model_name,
        "system": _EXPAND_SYSTEM_H3 if family == "minimax-h3" else _EXPAND_SYSTEM,
        "prompt": f"Idea: {story}",
        "stream": False,
        "keep_alive": 0,
        "options": {"num_gpu": 0, "num_ctx": 2048, "num_predict": 200, "temperature": 0.3},
    }
    try:
        req = urlrequest.Request(
            endpoint.rstrip("/") + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            reply = str(json.loads(resp.read().decode("utf-8"))["response"]).strip()
    except Exception:
        return None
    story = story.strip()
    detail = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", reply):
        # Quoted text would be spoken a second time; a copy of the idea would repeat the action.
        if sentence and '"' not in sentence and story.lower() not in sentence.lower():
            detail.append(sentence)
    added = " ".join(detail)
    if not added:
        return None
    for tag in extract_at_tags(story):
        added = re.sub(rf"(?i)(?<![\w-])@?{re.escape(tag)}(?![\w-])", f"@{tag}", added)
    stop = "" if story.endswith((".", "!", "?")) else "."
    return f"{story}{stop} {added}"
