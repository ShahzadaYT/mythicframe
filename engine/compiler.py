"""ComfyUI API-format workflow compiler -> typed MythicRecipe."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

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


def compile_comfy_workflow(workflow: dict) -> MythicRecipe:
    """Parse a ComfyUI API-format JSON dict into a typed MythicRecipe."""
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("Workflow must be a non-empty JSON object keyed by node id")

    if "nodes" in workflow and isinstance(workflow["nodes"], list):
        raise ValueError(
            "Expected ComfyUI API-format workflow (keyed by node id), not UI graph export format"
        )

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
