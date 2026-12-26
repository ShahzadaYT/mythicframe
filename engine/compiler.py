"""ComfyUI workflow (normal saved file or API export) -> typed MythicRecipe."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

# Node types MythicFrame compiles cleanly into native recipes without ComfyUI.
SUPPORTED_NODES = frozenset(
    {
        "CheckpointLoaderSimple",
        "UNETLoader",
        "WanVideoModelLoader",
        "VAELoader",
        "CLIPLoader",
        "DualCLIPLoader",
        "LoraLoader",
        "LoraLoaderModelOnly",
        "CLIPTextEncode",
        "LTXVConditioning",
        "LTXVScheduler",
        "ModelSamplingSD3",
        "FluxGuidance",
        "EmptyLatentImage",
        "EmptySD3LatentImage",
        "EmptyHunyuanLatentVideo",
        "EmptyLTXVLatentVideo",
        "LoadImage",
        "VHS_LoadVideo",
        "LoadAudio",
        "KSampler",
        "KSamplerAdvanced",
        "BasicGuider",
        "SamplerCustomAdvanced",
        "CFGGuider",
        "VAEDecode",
        "VAEDecodeTiled",
        "RIFE VFI",
        "SaveImage",
        "SaveVideo",
        "CreateVideo",
        "VHS_VideoCombine",
    }
)


@dataclass
class MythicRecipe:
    """Engine-neutral generation recipe extracted from a ComfyUI API graph."""

    task: str  # "t2v", "i2v", "t2i"
    prompt: str = ""
    negative_prompt: str = ""
    model: str | None = None
    loras: list[dict] = field(default_factory=list)
    width: int = 832
    height: int = 480
    frames: int = 121
    fps: int = 24
    steps: int = 20
    cfg: float = 4.0
    guidance: float | None = None
    seed: int = 42
    sampler: str | None = None
    native_compatible: bool = True
    unsupported_nodes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    node_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _is_link(value: object) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


# Parts that change the result and that MythicFrame does not do; everything else is plumbing it has its own version of.
_SKIPPED_FEATURES = (
    (r"steppe|relayvsr|seedvr|upscale|esrgan|rtx.?vsr", "upscaling"), (r"rife|gimm|film.?vfi|interpolat", "extra in-between frames"),
    (r"controlnet|pose|depth", "pose or depth control"), (r"ReferenceToVideo|refmod|ref2v", "reference images"),
    (r"facefix|facedetail", "face repair"), (r"extend|prefixstream|longvideo", "longer clips by extending"),
    (r"piflow|pi-flow", "the pi-H3 sampler"), (r"LastFrame|FLF", "a last frame"),
)
_PROMPT_NODES = re.compile(r"textencode|ImageToVideo|TextToVideo|PrimitiveString|prompt", re.I)
_MODEL_NODES = re.compile(r"^(UNETLoader|UnetLoaderGGUF|CheckpointLoader\w*|WanVideoModelLoader|DiffusionModelLoader\w*)$")


def _widgets(node: dict) -> dict[str, object]:
    """Names of a saved node's values. The file lists the values only; the names come from its input slots."""
    values = node.get("widgets_values")
    if isinstance(values, dict):
        return dict(values)
    if not isinstance(values, list):
        return {}
    names = [i["widget"]["name"] for i in node.get("inputs") or [] if isinstance(i, dict) and isinstance(i.get("widget"), dict) and i["widget"].get("name")]
    known = {
        "KSampler": ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"], "BasicScheduler": ["scheduler", "steps", "denoise"],
        "LoraLoaderModelOnly": ["lora_name", "strength_model"], "LoraLoader": ["lora_name", "strength_model", "strength_clip"],
        "UNETLoader": ["unet_name", "weight_dtype"], "CheckpointLoaderSimple": ["ckpt_name"], "CLIPTextEncode": ["text"],
        "RandomNoise": ["noise_seed"], "KSamplerSelect": ["sampler_name"], "CreateVideo": ["fps"],
        "EmptyLatentImage": ["width", "height", "batch_size"], "EmptySD3LatentImage": ["width", "height", "batch_size"],
        "EmptyLTXVLatentVideo": ["width", "height", "length", "batch_size"], "EmptyHunyuanLatentVideo": ["width", "height", "length", "batch_size"],
    }
    names = names or known.get(str(node.get("type")), [])
    left = list(values)
    out: dict[str, object] = {}
    for name in names:
        if not left:
            break
        out[name] = left.pop(0)
        if "seed" in name and left and left[0] in ("fixed", "randomize", "increment", "decrement"):
            left.pop(0)  # the "control after generate" choice has no slot of its own
    return out


def _read_saved_file(workflow: dict) -> MythicRecipe:
    """A normal saved ComfyUI file: take the settings that matter from its active nodes, wherever they are wired."""
    groups = {str(s.get("id")): s.get("nodes") or [] for s in (workflow.get("definitions") or {}).get("subgraphs", []) if isinstance(s, dict)}
    active: list[dict] = []

    def add(nodes: list, depth: int = 0) -> None:
        for n in nodes:
            if not isinstance(n, dict) or n.get("mode") in (2, 4):  # muted or bypassed
                continue
            if str(n.get("type")) in groups and depth < 6:
                add(groups[str(n["type"])], depth + 1)
            else:
                active.append(n)

    add(workflow["nodes"])
    recipe = MythicRecipe(task="t2i", node_count=len(active), cfg=1.0)
    models: list[str] = []
    texts: list[str] = []
    video = photo = size_known = False
    for n in active:
        kind = str(n.get("type") or "")
        w = _widgets(n)
        num = lambda key: w[key] if isinstance(w.get(key), (int, float)) and not isinstance(w.get(key), bool) else None  # noqa: B023, E731
        if _MODEL_NODES.match(kind):
            models += [str(v) for v in w.values() if isinstance(v, str) and v.lower().endswith((".safetensors", ".gguf"))][:1]
        elif re.search("lora", kind, re.I) and isinstance(w.get("lora_name"), str):
            strength = float(num("strength_model") if num("strength_model") is not None else num("strength") if num("strength") is not None else 1.0)
            if strength:
                recipe.loras.append({"name": w["lora_name"], "strength": strength})
        if _PROMPT_NODES.search(kind):
            texts += [v.strip() for k, v in w.items() if isinstance(v, str) and len(v.strip()) > 12 and k in ("text", "prompt", "value", "positive_prompt")]
        if num("width") and num("height") and num("width") >= 64 and re.search("latent|video|size|resolution|image", kind, re.I):
            # The node that makes the picture sets the size; one that only resizes a control picture does not.
            makes = bool(re.search("latent|ToVideo", kind, re.I)) and not re.search("control|resize|scale|crop", kind, re.I)
            if makes or not size_known:
                recipe.width, recipe.height = int(num("width")), int(num("height"))
                size_known = makes
        length = num("length") or num("num_frames") or num("frames")
        if length and length > 1 and re.search("video|latent", kind, re.I):
            recipe.frames, video = int(length), True
        if num("steps") and re.search("sampler|scheduler", kind, re.I):
            recipe.steps = int(num("steps"))
        for key in ("seed", "noise_seed"):
            if num(key) is not None:
                recipe.seed = int(num(key))
        if num("cfg"):
            recipe.cfg = float(num("cfg"))
        if isinstance(w.get("sampler_name"), str):
            recipe.sampler = w["sampler_name"]
        if kind in ("CreateVideo", "VHS_VideoCombine", "SaveVideo"):
            video = True
            fps = num("fps") or num("frame_rate")
            recipe.fps = int(round(fps)) if fps else recipe.fps
        photo = photo or kind == "LoadImage"
    if not models:
        raise ValueError("No model loader found in this workflow, so there is nothing to import")
    recipe.model = models[0]
    if len(set(models)) > 1:
        recipe.warnings.append(f"It uses {len(set(models))} models; only the first one ({models[0]}) is taken")
    recipe.prompt = max(texts, key=len, default="")
    recipe.task = ("i2v" if photo else "t2v") if video else "t2i"
    if not video:
        recipe.frames = 1
    kinds = " ".join(str(n.get("type")) for n in active)
    skipped = [label for pattern, label in _SKIPPED_FEATURES if re.search(pattern, kinds, re.I)]
    if sum(bool(re.match(r"KSampler(Advanced)?$|SamplerCustom", str(n.get("type")))) for n in active) > 1:
        skipped.append("a second sampling pass")
    if skipped:
        recipe.warnings.append(f"MythicFrame does not do this part yet, so it is left out: {', '.join(skipped)}")
    recipe.unsupported_nodes = skipped
    recipe.native_compatible = not skipped
    return recipe


def compile_comfy_workflow(workflow: dict) -> MythicRecipe:
    """Parse a ComfyUI API-format JSON dict into a typed MythicRecipe."""
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("Workflow must be a non-empty JSON object keyed by node id")

    if isinstance(workflow.get("nodes"), list):
        return _read_saved_file(workflow)

    recipe = MythicRecipe(task="t2i", node_count=len(workflow))
    prompts: list[str] = []
    has_video = False
    has_load_image = False
    unsupported: set[str] = set()

    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type", "")).strip()
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if not class_type:
            recipe.warnings.append(f"Node '{node_id}' missing class_type")
            continue

        if class_type not in SUPPORTED_NODES:
            unsupported.add(class_type)

        if class_type in ("CheckpointLoaderSimple", "UNETLoader", "WanVideoModelLoader"):
            name = inputs.get("ckpt_name") or inputs.get("unet_name") or inputs.get("model")
            if isinstance(name, str) and name:
                recipe.model = name

        elif class_type in ("LoraLoader", "LoraLoaderModelOnly"):
            lora_name = inputs.get("lora_name")
            if isinstance(lora_name, str) and lora_name:
                strength = inputs.get("strength_model", 1.0)
                recipe.loras.append({"name": lora_name, "strength": float(strength)})

        elif class_type == "CLIPTextEncode":
            text = inputs.get("text")
            if isinstance(text, str) and text.strip():
                prompts.append(text.strip())

        elif class_type == "FluxGuidance":
            if isinstance(inputs.get("guidance"), (int, float)):
                recipe.guidance = float(inputs["guidance"])

        elif class_type in ("EmptyLatentImage", "EmptySD3LatentImage"):
            if isinstance(inputs.get("width"), (int, float)):
                recipe.width = int(inputs["width"])
            if isinstance(inputs.get("height"), (int, float)):
                recipe.height = int(inputs["height"])

        elif class_type in ("EmptyHunyuanLatentVideo", "EmptyLTXVLatentVideo"):
            has_video = True
            if isinstance(inputs.get("width"), (int, float)):
                recipe.width = int(inputs["width"])
            if isinstance(inputs.get("height"), (int, float)):
                recipe.height = int(inputs["height"])
            if isinstance(inputs.get("length"), (int, float)):
                recipe.frames = int(inputs["length"])

        elif class_type in ("SaveVideo", "CreateVideo", "VHS_VideoCombine", "VHS_LoadVideo", "RIFE VFI"):
            has_video = True
            fps_val = inputs.get("frame_rate") or inputs.get("fps")
            if isinstance(fps_val, (int, float)) and fps_val > 0:
                recipe.fps = int(round(fps_val))

        elif class_type == "LoadImage":
            has_load_image = True

        elif class_type in ("KSampler", "KSamplerAdvanced"):
            if isinstance(inputs.get("steps"), (int, float)):
                recipe.steps = int(inputs["steps"])
            if isinstance(inputs.get("cfg"), (int, float)):
                recipe.cfg = float(inputs["cfg"])
            if isinstance(inputs.get("seed"), (int, float)):
                recipe.seed = int(inputs["seed"])
            elif isinstance(inputs.get("noise_seed"), (int, float)):
                recipe.seed = int(inputs["noise_seed"])
            if isinstance(inputs.get("sampler_name"), str):
                recipe.sampler = inputs["sampler_name"]

            pos_ref = inputs.get("positive")
            neg_ref = inputs.get("negative")
            if _is_link(pos_ref):
                pos_node = workflow.get(pos_ref[0], {})
                pos_text = pos_node.get("inputs", {}).get("text") if isinstance(pos_node, dict) else None
                if isinstance(pos_text, str) and pos_text.strip():
                    recipe.prompt = pos_text.strip()
            if _is_link(neg_ref):
                neg_node = workflow.get(neg_ref[0], {})
                neg_text = neg_node.get("inputs", {}).get("text") if isinstance(neg_node, dict) else None
                if isinstance(neg_text, str) and neg_text.strip():
                    recipe.negative_prompt = neg_text.strip()

    if not recipe.prompt and prompts:
        recipe.prompt = prompts[0]
        if len(prompts) > 1 and not recipe.negative_prompt:
            recipe.negative_prompt = prompts[1]

    if has_video:
        recipe.task = "i2v" if has_load_image else "t2v"
    else:
        recipe.task = "t2i"
        recipe.frames = 1

    if unsupported:
        recipe.unsupported_nodes = sorted(unsupported)
        recipe.native_compatible = False
        recipe.warnings.append(
            f"{len(unsupported)} custom/unsupported node(s) require compatibility runner: {', '.join(recipe.unsupported_nodes)}"
        )

    return recipe
