"""Unified Model Pipeline: component auto-pairing, mix-and-match compatibility guards & smooth hot-switching.

Pure stdlib Python (Apache-2.0). Zero third-party deps required on iGPU/CPU hosts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import gc
import hashlib
import json
import re
import shutil
import socket
from functools import lru_cache
from pathlib import Path
import threading
import time
from typing import Any, Callable

from engine.models import _infer_role_from_folder, classify_component_role, read_gguf_shapes

MODEL_FAMILIES: dict[str, dict[str, Any]] = {
    "ltx": {
        "kind": "video",
        "vae": "vae-ltx",
        "text_encoders": ["t5xxl"],
        "optional": ["audio_vae", "vocoder", "audio_encoder", "vision_encoder", "lora"],
        "diffusers_class": "LTXPipeline",
    },
    "wan": {
        "kind": "video",
        "vae": "vae-wan",
        "text_encoders": ["umt5"],
        "optional": ["vision_encoder", "audio_encoder", "lora"],
        "diffusers_class": "WanPipeline",
    },
    "minimax-h3": {
        "kind": "video",
        "vae": "vae-h3",
        "text_encoders": ["qwen"],
        "optional": ["audio_vae", "vision_encoder", "audio_encoder", "lora"],
        "diffusers_class": "DiffusionPipeline",
    },
    "hunyuan": {
        "kind": "video",
        "vae": "vae-generic",
        "text_encoders": ["clip_l", "llm"],
        "optional": ["vision_encoder", "audio_encoder", "lora"],
        "diffusers_class": "HunyuanVideoPipeline",
    },
    "flux": {
        "kind": "photo",
        "vae": "vae-flux",
        "text_encoders": ["clip_l", "t5xxl"],
        "optional": ["vision_encoder", "lora"],
        "diffusers_class": "FluxPipeline",
    },
    "z-image": {
        "kind": "photo",
        "vae": "vae-flux",
        "text_encoders": ["qwen"],
        "optional": ["vision_encoder", "lora"],
        "diffusers_class": "DiffusionPipeline",
    },
    "sdxl": {
        "kind": "photo",
        "vae": "vae-sdxl",
        "text_encoders": ["clip_l", "clip_g"],
        "optional": ["vision_encoder", "lora"],
        "diffusers_class": "StableDiffusionXLPipeline",
    },
    # One file that reads the prompt and paints pixels itself.
    "sensenova": {"kind": "photo", "vae": None, "text_encoders": [], "optional": ["lora"], "diffusers_class": "SenseNovaU1"},
    "qwen-image": {"kind": "photo", "vae": "vae-qwen", "text_encoders": ["qwen"], "optional": ["lora"], "diffusers_class": "QwenImage21Pipeline"},
    "moss-image": {"kind": "photo", "vae": "vae-flux2", "text_encoders": ["qwen"], "optional": ["lora"], "diffusers_class": "MOSSImagePipeline"},
}

FAMILY_COMPAT: dict[str, dict[str, Any]] = {
    "ltx": {
        "latent_channels": 128,
        "compatible_vaes": {"vae-ltx"},
        "compatible_encoders": {"t5xxl": {"t5xxl", "umt5"}, "gemma": {"gemma"}},
        "blocked_encoders": {"music3"},
    },
    "wan": {
        "latent_channels": 16,
        "compatible_vaes": {"vae-wan", "vae-generic"},
        "compatible_encoders": {"umt5": {"umt5", "t5xxl"}},
        "blocked_encoders": {"music3", "clip_g"},
    },
    "minimax-h3": {
        "latent_channels": 24,
        "compatible_vaes": {"vae-h3"},
        "compatible_encoders": {"qwen": {"qwen"}},
        "blocked_encoders": {"music3"},
    },
    "hunyuan": {
        "latent_channels": 16,
        "compatible_vaes": {"vae-generic", "vae-wan", "vae-flux"},
        "compatible_encoders": {"clip_l": {"clip_l"}, "llm": {"qwen", "gemma", "text-encoder"}},
        "blocked_encoders": {"music3"},
    },
    "flux": {
        "latent_channels": 16,
        "compatible_vaes": {"vae-flux", "vae-generic"},
        "compatible_encoders": {"clip_l": {"clip_l"}, "t5xxl": {"t5xxl", "umt5"}},
        "blocked_encoders": {"music3"},
    },
    "z-image": {
        "latent_channels": 16,
        "compatible_vaes": {"vae-flux", "vae-generic"},
        "compatible_encoders": {"qwen": {"qwen"}},
        "blocked_encoders": {"music3"},
    },
    "qwen-image": {
        "latent_channels": 64,
        "compatible_vaes": {"vae-qwen"},
        "compatible_encoders": {"qwen": {"qwen"}},
        "blocked_encoders": {"music3"},
    },
    "moss-image": {
        "latent_channels": 128,
        "compatible_vaes": {"vae-flux2", "vae-flux", "vae-generic"},
        "compatible_encoders": {"qwen": {"qwen"}},
        "blocked_encoders": {"music3"},
    },
    "sdxl": {
        "latent_channels": 4,
        "compatible_vaes": {"vae-sdxl", "vae-generic"},
        "compatible_encoders": {"clip_l": {"clip_l"}, "clip_g": {"clip_g"}},
        "blocked_encoders": {"music3"},
    },
}

VAE_CHANNELS: dict[str, int] = {
    "vae-ltx": 128,
    "vae-wan": 16,
    "vae-h3": 24,
    "vae-flux": 16,
    "vae-sdxl": 4,
    "vae-qwen": 64,
}

# What the right VAE looks like inside: its first decoder weight, that weight's leading sizes, its dimensions, and a name for messages.
VAE_SHAPES: dict[str, tuple[str, tuple[int | None, int], int, str]] = {
    "minimax-h3": ("decoder.x_embedder.weight", (2048, 24), 2, "the H3 video VAE (minimax_h3_video_vae)"),  # the H3 image VAE is 1024
    "wan2.2-5b": ("decoder.conv1.weight", (None, 48), 5, "the Wan 2.2 VAE (Wan2_2_VAE)"),
    "wan": ("decoder.conv1.weight", (None, 16), 5, "the Wan 2.1 VAE (Wan2_1_VAE)"),
    "z-image": ("decoder.conv_in.weight", (None, 16), 4, "the FLUX.1 VAE (ae.safetensors)"),
    "qwen-image": ("decoder.conv1.weight", (None, 64), 5, "the Qwen-Image 2.1 VAE (qwen_image_2.1_vae)"),
    "flux": ("decoder.conv_in.weight", (None, 16), 4, "the FLUX.1 VAE (ae.safetensors)"),
    "sdxl": ("decoder.conv_in.weight", (None, 4), 4, "the SDXL VAE (sdxl_vae)"),
}


def _shape_key(arch: str, model_path: str) -> str:
    return "wan2.2-5b" if arch == "wan" and "5b" in Path(model_path).stem.lower() else arch


def vae_fits(arch: str, model_path: str, vae_path: str | None) -> bool | None:
    """Whether this VAE file was made for this model, read from the file itself. None: cannot tell."""
    wanted = VAE_SHAPES.get(_shape_key(arch, model_path))
    path = Path(vae_path or "")
    if wanted is None or path.suffix.lower() != ".safetensors" or not path.is_file():
        return None
    try:
        shape = _header(str(path), path.stat().st_mtime).get(wanted[0], {}).get("shape") or []
    except (OSError, ValueError, AttributeError):
        return None
    return len(shape) == wanted[2] and all(w in (None, s) for w, s in zip(wanted[1], shape))


INFERENCE_PRESETS: dict[str, dict[str, Any]] = {
    "ltx": {"scheduler": "flow_match_euler", "guidance_scale": 3.0, "flow_shift": 3.0},
    "wan": {"scheduler": "flow_match_euler", "guidance_scale": 5.0, "flow_shift": 5.0},
    "minimax-h3": {"scheduler": "minimax_h3", "guidance_scale": None, "flow_shift": None},
    "hunyuan": {"scheduler": "flow_match_euler", "guidance_scale": 6.0, "flow_shift": 7.0},
    "flux": {"scheduler": "flow_match_euler", "guidance_scale": 3.5, "flow_shift": 3.0},
    "z-image": {"scheduler": "flow_match_euler", "guidance_scale": 0.0, "flow_shift": 3.0},
    "sensenova": {"scheduler": "flow_match_euler", "guidance_scale": 4.0, "flow_shift": 3.0},
    "qwen-image": {"scheduler": "flow_match_euler", "guidance_scale": 5.0, "flow_shift": None},
    "moss-image": {"scheduler": "flow_match_euler", "guidance_scale": 3.0, "flow_shift": 5.0},
    "sdxl": {"scheduler": "dpm_multistep", "guidance_scale": 7.0, "flow_shift": None},
}


@dataclass(frozen=True)
class ResolvedStack:
    """Complete, validated, ready-to-load component stack for a single diffusion model."""

    stack_key: str
    model_id: str
    name: str
    architecture: str
    kind: str
    diffusion_path: str
    self_contained: bool
    vae_path: str | None
    audio_vae_path: str | None
    text_encoders: dict[str, str] = field(default_factory=dict)
    lora_paths: list[str] = field(default_factory=list)
    ready: bool = False
    missing_roles: list[str] = field(default_factory=list)
    diffusers_class: str = "DiffusionPipeline"
    audio_encoder_path: str | None = None
    vision_encoder_path: str | None = None
    vocoder_path: str | None = None
    compatibility: dict[str, Any] = field(
        default_factory=lambda: {"status": "ok", "adaptations": [], "warnings": []}
    )
    inference_preset: dict[str, Any] = field(default_factory=dict)

    def component_map(self) -> dict[str, str]:
        """Flat role->path map used for component-level diffing during switches."""
        cmap: dict[str, str] = {"diffusion": self.diffusion_path}
        if self.vae_path:
            cmap["vae"] = self.vae_path
        if self.audio_vae_path:
            cmap["audio_vae"] = self.audio_vae_path
        if self.audio_encoder_path:
            cmap["audio_encoder"] = self.audio_encoder_path
        if self.vision_encoder_path:
            cmap["vision_encoder"] = self.vision_encoder_path
        if self.vocoder_path:
            cmap["vocoder"] = self.vocoder_path
        for slot, path in sorted(self.text_encoders.items()):
            cmap[f"text_encoder:{slot}"] = path
        for i, lp in enumerate(sorted(self.lora_paths)):
            cmap[f"lora:{i}"] = lp
        return cmap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_stack_key(
    diffusion_path: str,
    vae_path: str | None,
    audio_vae_path: str | None,
    text_encoders: dict[str, str],
    lora_paths: list[str],
    audio_encoder_path: str | None = None,
    vision_encoder_path: str | None = None,
    vocoder_path: str | None = None,
) -> str:
    payload = {
        "diffusion": diffusion_path,
        "vae": vae_path,
        "audio_vae": audio_vae_path,
        "audio_encoder": audio_encoder_path,
        "vision_encoder": vision_encoder_path,
        "vocoder": vocoder_path,
        "text_encoders": dict(sorted(text_encoders.items())),
        "loras": sorted(lora_paths),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _classify_record(m: dict[str, Any]) -> tuple[str, str | None]:
    path_str = str(m.get("path") or "")
    stem = Path(path_str).stem if path_str else str(m.get("name") or "")
    arch = str(m.get("architecture") or "unknown")
    hint = _infer_role_from_folder(Path(path_str)) if path_str else None
    return classify_component_role(arch, stem, folder_hint=hint)


_MAX_HEADER_BYTES = 64 * 1024 * 1024  # real safetensors headers are < 5 MB; corrupt/non-safetensors files must not allocate GBs


def _read_safetensors_header(path: str) -> dict[str, Any]:
    if Path(path).suffix.lower() != ".safetensors":
        raise ValueError("not a safetensors file")
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated safetensors header")
        size = int.from_bytes(raw, "little")
        if size <= 0 or size > _MAX_HEADER_BYTES:
            raise ValueError(f"invalid safetensors header size: {size}")
        return json.loads(f.read(size))


@lru_cache(maxsize=512)
def _header(path: str, _mtime: float) -> dict[str, Any]:
    header = read_gguf_shapes(path) if path.lower().endswith(".gguf") else _read_safetensors_header(path)
    header.pop("__metadata__", None)
    return plain_h3_names(header)


def plain_h3_names(header: dict[str, Any]) -> dict[str, Any]:
    """Community H3 files (Singularity) are packed like MiniMax's own, but put a prefix before every name."""
    prefix = "model.diffusion_model."
    if prefix + "adaln_t_table" not in header:
        return header
    return {key.removeprefix(prefix): val for key, val in header.items()}


H3_REFERENCE_BLOCKER = "used by itself when you add reference photos; choose the fl2va file here"


def _h3_blocker(path: Path, header: dict[str, Any], vae_path: str | None, encoder_path: str | None) -> str | None:
    name = path.stem.lower()
    if "adaln_t_table" not in header or "audio_patch_proj.weight" not in header:
        return "only the condensed (pruned) INT8 H3 video files work so far"
    if "ref2va" in name or "ref2v" in name:
        return H3_REFERENCE_BLOCKER
    if header.get("blocks.0.attn.out_proj.weight", {}).get("dtype") != "I8" or any(k.endswith("weight_s_rel") for k in header):
        return "an H3 video model, packed in a way MythicFrame cannot read yet. The INT8 version works"
    if not vae_path or not Path(vae_path).is_file():
        return "no H3 video VAE paired"
    if vae_fits("minimax-h3", str(path), vae_path) is False:
        return f"needs {VAE_SHAPES['minimax-h3'][3]}"
    if not encoder_path or not Path(encoder_path).is_file():
        return "no Qwen3-VL 32B text encoder paired"
    encoder = _header(encoder_path, Path(encoder_path).stat().st_mtime)
    if encoder.get("model.layers.0.mlp.down_proj.weight", {}).get("dtype") != "I8":
        return "needs the INT8 text encoder (qwen3vl_32b_minimax_h3_int8_convrot)"
    return None


def is_ltx25(path: str) -> bool:
    """LTX 2.5 needs other parts than older LTX files; the file's own tensors tell them apart, names do not."""
    p = Path(path)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        return False
    try:
        header = _header(str(p), p.stat().st_mtime)
    except (OSError, ValueError):
        return False
    return "model.diffusion_model.keyframes_abs_pos_embedding" in header


def _ltx_blocker(path: Path, header: dict[str, Any], vae_path: str | None, encoder_path: str | None) -> str | None:
    if not is_ltx25(str(path)):
        return "only LTX 2.5 distilled INT8 single files work so far"
    if header.get("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", {}).get("dtype") != "I8":
        return "only the INT8 version of LTX 2.5 works so far"
    if "distilled" not in path.stem.lower():
        return "only the distilled version of LTX 2.5 works so far"
    if not vae_path or not Path(vae_path).is_file():
        return "no LTX 2.5 video VAE paired"
    if not any(k.startswith("decoder.diff_blocks.") for k in _header(vae_path, Path(vae_path).stat().st_mtime)):
        return "needs the LTX 2.5 video VAE (ltx-2.5-video-vae)"
    if not encoder_path or not Path(encoder_path).is_file():
        return "no Gemma 4 text encoder paired"
    encoder = _header(encoder_path, Path(encoder_path).stat().st_mtime)
    if "text_embedding_projection.video_aggregate_embed.weight" not in encoder:
        return "needs the LTX 2.5 text encoder (gemma4-12b-with-proj-ltx-2.5)"
    return None


_LORA_KEY = re.compile(r"(.+?)\.(lora_A|lora_B|lora_down|lora_up)(?:\.weight)?|(.+?)\.(alpha|diff|diff_b)")
_LORA_PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_", "lora_transformer_")
_LORA_KINDS = {"lora_A": "down", "lora_down": "down", "lora_B": "up", "lora_up": "up"}


def lora_layer(key: str) -> tuple[str, str] | None:
    """LoRA tensor name -> (layer name with underscores, down/up/alpha/diff/diff_b); None for other tensors."""
    m = _LORA_KEY.fullmatch(key.replace(".default.", ".").replace(".lora.down.", ".lora_down.").replace(".lora.up.", ".lora_up."))
    if m is None:
        return None
    base, kind = (m[1], m[2]) if m[1] else (m[3], m[4])
    for prefix in _LORA_PREFIXES:
        base = base.removeprefix(prefix)
    return base.replace(".", "_"), _LORA_KINDS.get(kind, kind)


@lru_cache(maxsize=256)
def _layer_widths(path: str, mtime: float) -> dict[str, int]:
    """Model layer -> input width."""
    out = {}
    for key, info in _header(path, mtime).items():
        if key.endswith(".weight") and len(info["shape"]) >= 2:
            base = key.removesuffix(".weight").removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")
            if "_mot_gen" in base:  # SenseNova: LoRAs belong to the painting half and leave this mark out
                base = base.removeprefix("language_model.model.").replace("_mot_gen", "")
            out[base.replace(".", "_")] = info["shape"][1]
    return out


@lru_cache(maxsize=512)
def _lora_widths(path: str, mtime: float) -> dict[str, int | None]:
    """LoRA layer -> input width it was trained for (None for full deltas)."""
    out: dict[str, int | None] = {}
    for key, info in _header(path, mtime).items():
        layer = lora_layer(key)
        if layer and layer[1] == "down":
            out[layer[0]] = info["shape"][-1]
        elif layer:
            out.setdefault(layer[0], None)
    return out


_UNC_CACHE: dict[str, tuple[float, bool]] = {}
_UNC_LOCK = threading.Lock()


def _unc_reachable(path: str) -> bool:
    """Fast TCP:445 check (cached 30s) so offline NAS shares fail in <1ms instead of 20s SMB timeouts."""
    if not path.startswith("\\\\"):
        return True
    host = path.lstrip("\\").split("\\", 1)[0].lower()
    if not host:
        return False
    now = time.time()
    with _UNC_LOCK:
        cached = _UNC_CACHE.get(host)
        if cached and (now - cached[0]) < 30.0:
            return cached[1]
    ok = False
    try:
        with socket.create_connection((host, 445), timeout=0.6):
            ok = True
    except OSError:
        ok = False
    with _UNC_LOCK:
        _UNC_CACHE[host] = (now, ok)
    return ok


def lora_blocker(lora_ref: str, model_path: str) -> str | None:
    """Why this LoRA cannot be used with this model file, or None. Compares layer names and sizes; reads headers only."""
    lora_str = re.sub(r"@\d*\.?\d+$", "", lora_ref)
    if not _unc_reachable(lora_str) or not _unc_reachable(model_path):
        return "network drive offline"
    lora, model = Path(lora_str), Path(model_path)
    if not model.is_file():
        return None  # Diffusers folders check their own LoRAs
    if not lora.is_file():
        return "file not found"
    try:
        stamp = lora.stat().st_mtime
        if any(v.get("dtype") in ("I8", "I4", "U8") for v in _header(str(lora), stamp).values()):
            return "compressed INT8 LoRAs are not supported"
        wanted, layers = _lora_widths(str(lora), stamp), _layer_widths(str(model), model.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        return "unreadable file"
    fits = sum(1 for name, width in wanted.items() if name in layers and width in (None, layers[name]))
    return None if fits and fits * 2 >= len(wanted) else "made for a different model"


def wan_kind(path: str) -> str | None:
    """What a big Wan 14B file starts from: "text" or "photo". None for the 5B, special versions and unreadable files."""
    try:
        header = _header(path, Path(path).stat().st_mtime)
    except (OSError, ValueError):
        return None
    if any("face_adapter" in k or "vace" in k for k in header):
        return None
    shapes = [v.get("shape") or [] for k, v in header.items() if k.endswith("patch_embedding.weight")]
    return {16: "text", 36: "photo"}.get(next((s[1] for s in shapes if s[:1] == [5120]), 0))


_WAN_HALF = re.compile(r"(?<![a-z])(high|low)(?![a-z])", re.IGNORECASE)


def wan_half(path: str) -> str | None:
    """Big Wan 2.2 models come as two files: "high" starts the clip and "low" finishes it. None for one that does both."""
    found = _WAN_HALF.search(Path(path).stem)
    return found[1].lower() if found else None


def wan_pair(path: str) -> tuple[str, str | None]:
    """(file that starts the clip, file that finishes it or None), given either one. Both lie in the same folder."""
    p, half = Path(path), wan_half(path)
    if half is None:
        return str(p), None
    other = "low" if half == "high" else "high"
    twin: Path | None = p.with_name(_WAN_HALF.sub(other, p.name))
    if not twin.is_file():
        # Named differently: the one other half of the same kind and size whose own twin is not here.
        fast, size = distilled_steps(None, path) is None, p.stat().st_size if p.is_file() else 0
        found = [
            c for c in sorted(p.parent.glob(f"*{p.suffix}"))
            if wan_half(str(c)) == other and abs(c.stat().st_size - size) <= size / 100 and (distilled_steps(None, str(c)) is None) == fast
            and wan_kind(str(c)) == wan_kind(path) is not None and not c.with_name(_WAN_HALF.sub(half, c.name)).is_file()
        ]
        twin = found[0] if len(found) == 1 else None
    if twin is None:
        return str(p), None
    return (str(p), str(twin)) if half == "high" else (str(twin), str(p))


def _wan_blocker(path: str, header: dict[str, Any]) -> str | None:
    """Why this Wan file cannot run, or None. Looks at the file itself, not at its VAE and text encoder."""
    patch = next((v.get("shape") for k, v in header.items() if k.endswith("patch_embedding.weight")), None) or []
    gguf = path.lower().endswith(".gguf")
    if patch[:2] == [3072, 48] and not gguf:
        return None
    if any("face_adapter" in k for k in header):
        return "copies the movement of a person from another video, which this app cannot give it yet"
    if any("img_emb." in k for k in header):
        return "an older Wan 2.1 that needs an extra picture reader. MythicFrame runs Wan 2.2"
    if wan_kind(path) is None:
        return "not a kind of Wan model MythicFrame can run"
    half = wan_half(path)
    if half and wan_pair(path)[1] is None:
        return f"one half of a model. Its {'low' if half == 'high' else 'high'} noise file is not in the same folder"
    if not gguf and next((v.get("dtype") for k, v in header.items() if k.endswith("blocks.0.ffn.0.weight")), None) != "F8_E4M3":
        return "a big Wan 14B file in a format MythicFrame cannot read yet. The FP8 and GGUF versions work"
    return None


@lru_cache(maxsize=512)
def _file_notes(path: str) -> dict[str, Any]:
    """What the maker wrote into a .safetensors file, {} when there is nothing."""
    try:
        return _read_safetensors_header(path).get("__metadata__") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def lora_note(lora_path: str, model_path: str) -> str | None:
    """Fits by structure, but its name or the notes inside the file say it was made for something else."""
    lora, model = Path(lora_path).stem.lower(), Path(model_path).stem.lower()
    notes = _file_notes(lora_path)
    if re.search(r"open_regenerate|ripple|character_swap", lora):
        return "needs a source video, which this app cannot give it yet"
    if (re.search(r"ref2v", lora) or "ref2v" in str(notes.get("ss_base_model_version")).lower()) and "ref2v" not in model:
        return "made for reference mode"
    if "convrot" in model and "non-convrot" in str(notes.get("base_checkpoint_requirement")).lower():
        return "its maker says it glitches on this compact model file"
    if "wan" in model and distilled_steps([lora_path]):
        if distilled_steps(None, model_path):
            return "this model is already a fast one"
        kinds = {"t2v": "text", "i2v": "photo"}
        made_for = next((kind for tag, kind in kinds.items() if tag in lora), None)
        if made_for and wan_kind(model_path) not in (None, made_for):
            return f"made for videos that start from {'a photo' if made_for == 'photo' else 'text only'}"
    if re.search(r"ltx[-_ ]?2\.3", lora) and "2.3" not in model:
        return "made for LTX 2.3"
    return None


def _wan_speed_lora(path: str) -> str:
    """Name pattern of the 4-step LoRA for a big Wan 2.2 pair ("" when none is needed); the loader adds its low noise twin."""
    if not _unc_reachable(path) or distilled_steps(None, path) or wan_pair(path)[1] is None:
        return ""
    return {"text": r"wan2\.2_t2v_lightx2v_4steps.*high", "photo": r"wan2\.2_i2v_lightx2v_4steps.*high"}.get(wan_kind(path) or "", "")


def with_loras(stack: ResolvedStack, lora_paths: list[str]) -> ResolvedStack:
    """The same stack with other LoRAs, and its own cache key so a loaded pipeline is not reused by mistake."""
    key = _compute_stack_key(
        stack.diffusion_path, stack.vae_path, stack.audio_vae_path, stack.text_encoders, lora_paths,
        audio_encoder_path=stack.audio_encoder_path, vision_encoder_path=stack.vision_encoder_path, vocoder_path=stack.vocoder_path,
    )
    return replace(stack, lora_paths=list(lora_paths), stack_key=key)


# Fewest steps that give a usable picture without a speed-up LoRA.
MIN_STEPS = {"wan": 12, "minimax-h3": 12, "qwen-image": 20}


_HELPERS = re.compile(r"upscaler|controlnet|rt_detr|sdpose|relayvsr|steppe", re.IGNORECASE)


def plain_blocker(name: str, blocker: str | None) -> tuple[str | None, bool]:
    """(the reason in plain words, True for a file that never makes pictures by itself)."""
    if blocker is None:
        return None, False
    if blocker == H3_REFERENCE_BLOCKER:
        return blocker, True
    if _HELPERS.search(name):
        return "a helper file, not a model that draws by itself", True
    for pattern, reason in (
        (r"ace_step|yue\d", "makes music. MythicFrame makes photos and videos"),
        (r"krea_?2", "a Krea 2 photo model. MythicFrame cannot run that kind yet"),
        (r"h3_image", "the photo version of H3. Only the video version works so far"),
    ):
        if re.search(pattern, name, re.IGNORECASE):
            return reason, False
    return blocker, False


LORA_GROUPS = ("Speed (fewer steps, less detail)", "Realism and detail", "Camera and motion", "Look and style", "People and characters", "Action", "Other")


def lora_purpose(name: str) -> str:
    """Group for the LoRA list, from the file name."""
    low = name.lower()
    if distilled_steps([f"{low}.safetensors"]):
        return "Speed (fewer steps, less detail)"
    if re.search(r"realis|detail|skin|texture|enhance", low):
        return "Realism and detail"
    if re.search(r"camera|motion|dolly|orbit|zoom|flf2v|pan_", low):
        return "Camera and motion"
    if re.search(r"style|film|cinema|tape|vhs|art|anime|look|\u7535\u5f71", low):
        return "Look and style"
    return "Other"


def distilled_steps(lora_paths: list[str] | None, model_path: str | None = None) -> int | None:
    """Step count a speed-up LoRA or distilled model was made for ("...turbo_4step..."), or None."""
    refs = list(lora_paths or [])
    if model_path:
        refs.append(model_path)
    for ref in refs:
        path, _, strength = ref.rpartition("@")
        if path and re.fullmatch(r"\d*\.?\d+", strength):
            if float(strength) < 0.9:  # only blended in: the user's own step count applies
                continue
            ref = path
        name = Path(ref).stem.lower()
        found = re.search(r"(?<!\d)([1-9])[ _-]?steps?(?![ _-]?\d)", name)
        if found:
            return int(found[1])
        if any(tag in name for tag in ("turbo", "lightx2v", "fastwan", "distill", "rapid")):
            return 4
    return None


SD_CLI_MISSING = "this kind of GGUF file needs the free program sd-cli (stable-diffusion.cpp), which is not on this PC. Put its files in tools/sd-cpp in the MythicFrame folder, or use a .safetensors version of the model"


def run_blocker(arch: str, path: str, vae_path: str | None, text_encoders: dict[str, str] | None) -> str | None:
    """Why MythicFrame's own engine cannot run this model, or None when it can. Reads file headers only."""
    if not _unc_reachable(str(path)):
        return "network drive offline"
    p = Path(path)
    if (p / "model_index.json").is_file():
        return "a folder; this kind of model runs from one file" if arch in ("minimax-h3", "ltx") else None
    if not p.is_file():
        return "file not found"
    if p.suffix.lower() == ".gguf":
        if arch == "wan":
            try:
                reason = _wan_blocker(path, _header(path, p.stat().st_mtime))
            except (OSError, ValueError):
                reason = None
            if reason:
                return reason
            if not vae_path:
                return "no VAE paired"
            if vae_fits(arch, path, vae_path) is False:
                return f"needs {VAE_SHAPES[_shape_key(arch, path)][3]}, this one is for another model"
            slot = MODEL_FAMILIES["wan"]["text_encoders"][0]
            return None if (text_encoders or {}).get(slot) else f"no {slot} text encoder paired"
        from engine.backends.sd_cpp import find_sd_cli
        return None if find_sd_cli() else SD_CLI_MISSING
    try:
        header = _header(str(p), p.stat().st_mtime)
    except (OSError, ValueError):
        return "unreadable file"
    if arch == "minimax-h3":
        return _h3_blocker(p, header, vae_path, (text_encoders or {}).get("qwen"))
    if arch == "ltx":
        return _ltx_blocker(p, header, vae_path, (text_encoders or {}).get("gemma"))
    if arch == "sensenova":
        ours = header.get("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight", {}).get("dtype") == "I8" and "fm_modules.fm_head.conv2.weight" in header
        return None if ours else "only the INT8 version of SenseNova-U1 works so far"
    if arch == "qwen-image":
        if header.get("transformer_blocks.0.attn.to_q.weight", {}).get("dtype") != "I8" or "transformer_blocks.0.attn.to_q.comfy_quant" not in header:
            return "only the INT8 version of Qwen-Image 2.1 works so far"
        if vae_path is None or vae_fits(arch, path, vae_path) is False:
            return f"needs {VAE_SHAPES[arch][3]}"
        encoder = Path((text_encoders or {}).get("qwen") or "")
        try:
            reader = _header(str(encoder), encoder.stat().st_mtime) if encoder.is_file() else {}
        except (OSError, ValueError):
            reader = {}
        fits = reader.get("model.embed_tokens.weight", {}).get("shape", [0, 0])[1] == 4096 and "model.visual.pos_embed.weight" in reader
        if not fits or any(v.get("dtype") in ("I8", "I4") for v in reader.values()):
            return "needs the Qwen3-VL 8B text encoder (qwen3vl_8b), FP8 or NVFP4"
        return None
    if arch == "moss-image":
        return "a MOSS photo model. MythicFrame runs the GGUF version of it so far"
    if any(v.get("dtype") in ("I8", "I4") for v in header.values()):
        return "INT8/INT4 weights, needs the FP8, BF16 or FP16 version"
    if arch == "sdxl":
        return None if any(k.startswith("first_stage_model.") for k in header) else "needs the all-in-one SDXL checkpoint"
    if arch == "wan":
        reason = _wan_blocker(path, header)
        if reason:
            return reason
    elif arch == "z-image":
        if not any(k.endswith("cap_embedder.0.weight") for k in header):
            return "not a Z-Image model file"
    else:
        return "not supported as a single file yet"
    if not vae_path:
        return "no VAE paired"
    if vae_fits(arch, path, vae_path) is False:
        return f"needs {VAE_SHAPES[_shape_key(arch, path)][3]}, this one is for another model"
    slot = MODEL_FAMILIES[arch]["text_encoders"][0]
    return None if (text_encoders or {}).get(slot) else f"no {slot} text encoder paired"


# Several encoders/VAEs share a type (Qwen3 4B vs Qwen3-VL 32B, Wan 2.1 vs 2.2 VAE); these names mark the right one.
_FILE_HINTS: dict[str, tuple[str, ...]] = {
    "z-image": ("qwen_3_4b", "qwen3_4b", "qwen3-4b", "qwen-3-4b"),
    "minimax-h3": ("minimax_h3_int8", "minimax_h3_video_vae_int8", "minimax_h3_video_vae", "minimax_h3", "minimax-h3", "qwen3vl_32b"),
    "qwen-image": ("qwen3vl_8b_nvfp4", "qwen3vl_8b_fp8", "qwen3vl_8b", "qwen_image_2.1"),
    "ltx": ("ltx-2.5", "ltx_2.5", "ltx2.5", "ltx25", "gemma4"),
    "moss-image": ("moss_image_vae", "flux2-vae", "qwen3.5-9b-q4_k_m", "qwen3.5_9b"),
    "wan2.2-5b": ("wan2_2", "wan2.2", "wan22"),
    "wan": ("wan_2.1", "wan2_1", "wan2.1", "wan21"),
}


def _prefer(items: list[dict[str, Any]], arch: str, model_path: str = "") -> list[dict[str, Any]]:
    """Stable sort: files whose name marks them as made for this model come first, best hint first."""
    key = _shape_key(arch, model_path)
    hints = _FILE_HINTS.get(key, ())

    def rank(item: dict[str, Any]) -> int:
        stem = Path(str(item.get("path") or "")).stem.lower()
        return next((n for n, h in enumerate(hints) if h in stem), len(hints))

    return sorted(items, key=rank)


def _pick_vae(target_sub: str, vaes: list[dict[str, Any]], arch: str = "", model_path: str = "") -> str | None:
    """First VAE of the right type whose insides do not say otherwise; a file with an unclear name only counts when it can fit."""
    for wanted in (target_sub, "vae-generic"):
        for v in vaes:
            if v.get("component_type") == wanted and vae_fits(arch, model_path, str(v["path"])) is not False:
                return str(v["path"])
    return None


def _pick_encoder(slot: str, encoders: list[dict[str, Any]]) -> str | None:
    for e in encoders:
        if e.get("component_type") == slot:
            return str(e["path"])
    if slot == "llm":
        for e in encoders:
            if e.get("component_type") in ("qwen", "gemma", "text-encoder"):
                return str(e["path"])
    return None


def normalize_encoder_overrides(
    raw_enc: dict[str, str] | None,
    expected_slots: list[str],
) -> dict[str, str]:
    """Map generic UI keys ('primary', 'secondary') onto real architecture encoder slots."""
    if not isinstance(raw_enc, dict):
        return {}
    out: dict[str, str] = {}
    generic_paths: list[str] = []
    for slot, path in raw_enc.items():
        if not path:
            continue
        p_str = str(path)
        if slot in ("primary", "secondary"):
            generic_paths.append(p_str)
        else:
            out[slot] = p_str

    for p_str in generic_paths:
        _, comp_type = classify_component_role("text-encoder", Path(p_str).stem)
        target_slot = comp_type or "text-encoder"
        if target_slot in expected_slots and target_slot not in out:
            out[target_slot] = p_str
        elif target_slot in ("qwen", "gemma", "text-encoder") and "llm" in expected_slots and "llm" not in out:
            out["llm"] = p_str
        elif target_slot == "t5xxl" and "umt5" in expected_slots and "umt5" not in out:
            out["umt5"] = p_str
        elif target_slot == "umt5" and "t5xxl" in expected_slots and "t5xxl" not in out:
            out["t5xxl"] = p_str
        else:
            out[target_slot] = p_str
    return out


def validate_and_adapt_stack(
    arch: str,
    spec: dict[str, Any],
    *,
    self_contained: bool,
    vae_path: str | None,
    enc_map: dict[str, str],
    vaes: list[dict[str, Any]],
    text_encoders: list[dict[str, Any]],
    model_path: str = "",
) -> tuple[str | None, dict[str, str], dict[str, Any]]:
    """Validate VAE & text encoder pairings; auto-adapt mismatches instead of crashing."""
    compat = FAMILY_COMPAT.get(arch)
    adaptations: list[str] = []
    warnings: list[str] = []

    final_vae = vae_path
    final_enc = dict(enc_map)

    if compat is not None:
        # 1. VAE channel & family compatibility check
        if final_vae:
            _, v_type = classify_component_role("vae", Path(final_vae).stem)
            v_type = v_type or "vae-generic"
            target_ch = compat["latent_channels"]
            v_ch = VAE_CHANNELS.get(v_type)
            fits = vae_fits(arch, model_path, final_vae)  # the file itself knows better than its name
            if fits is False:
                needed = VAE_SHAPES[_shape_key(arch, model_path)][3]
                fallback = _pick_vae(spec["vae"], vaes, arch, model_path)
                note = f"{Path(final_vae).name} is not made for this model, which needs {needed}"
                note += f"; using {Path(fallback).name}" if fallback else "; it was left out"
                adaptations.append(note)
                warnings.append(note)
                final_vae = fallback
            elif fits:
                pass
            elif v_type in compat["compatible_vaes"]:
                if v_type != spec["vae"]:
                    adaptations.append(f"Adapted compatible {v_type} for {arch}")
            elif v_ch is not None and v_ch != target_ch:
                fallback = _pick_vae(spec["vae"], vaes, arch, model_path)
                if fallback and fallback == final_vae:
                    fallback = None
                if fallback:
                    adaptations.append(
                        f"Blocked {v_ch}-ch {v_type} on {target_ch}-ch {arch}; auto-switched to {Path(fallback).name}"
                    )
                    warnings.append(
                        f"Incompatible VAE ({v_type}, {v_ch}-ch) for {arch} ({target_ch}-ch); auto-switched to compatible VAE"
                    )
                    final_vae = fallback
                else:
                    adaptations.append(
                        f"Blocked {v_ch}-ch {v_type} on {target_ch}-ch {arch}; using bundled/auto VAE"
                    )
                    warnings.append(
                        f"Incompatible VAE ({v_type}, {v_ch}-ch) for {arch} ({target_ch}-ch); skipped to prevent crash"
                    )
                    final_vae = None
            elif v_type != "vae-generic":
                adaptations.append(f"Cross-family VAE {v_type} paired with {arch} (verified at load)")

        # 2. Text encoder compatibility check
        blocked = compat.get("blocked_encoders", set())
        compat_encs = compat.get("compatible_encoders", {})
        for slot, ep in list(final_enc.items()):
            _, e_type = classify_component_role("text-encoder", Path(ep).stem)
            e_type = e_type or "text-encoder"
            allowed_for_slot = compat_encs.get(slot)

            is_blocked = e_type in blocked
            is_slot_mismatch = (
                allowed_for_slot is not None
                and e_type not in allowed_for_slot
                and slot in spec.get("text_encoders", [])
            )

            if is_blocked or is_slot_mismatch:
                fallback = _pick_encoder(slot, text_encoders)
                if fallback and fallback == ep:
                    fallback = None
                reason = (
                    f"{e_type} encoder causes sampler crashes on {arch}"
                    if is_blocked
                    else f"{e_type} does not match {arch} slot '{slot}'"
                )
                if fallback:
                    fb_type = classify_component_role("text-encoder", Path(fallback).stem)[1] or slot
                    adaptations.append(f"Blocked {reason}; auto-switched to {fb_type}")
                    warnings.append(f"Blocked {reason}; auto-switched to {fb_type}")
                    final_enc[slot] = fallback
                else:
                    adaptations.append(f"Blocked {reason}; cleared to prevent crash")
                    warnings.append(f"Blocked {reason}; cleared to prevent crash")
                    del final_enc[slot]
            elif allowed_for_slot is not None and e_type != slot and e_type in allowed_for_slot:
                adaptations.append(f"Cross-paired {e_type} encoder into {arch} slot '{slot}'")

    status = "adapted" if (adaptations or warnings) else "ok"
    return final_vae, final_enc, {"status": status, "adaptations": adaptations, "warnings": warnings}


def resolve_model_stacks(
    models: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Auto-pair registered diffusion models with compatible VAEs, Text/Audio/Vision Encoders, Vocoders, and LoRAs."""
    ov_map = overrides or {}
    diffusion_models: list[dict[str, Any]] = []
    vaes: list[dict[str, Any]] = []
    text_encoders: list[dict[str, Any]] = []
    audio_vaes: list[dict[str, Any]] = []
    audio_encoders: list[dict[str, Any]] = []
    vision_encoders: list[dict[str, Any]] = []
    vocoders: list[dict[str, Any]] = []
    loras: list[dict[str, Any]] = []

    for m in sorted(models, key=lambda m: str(m.get("path") or "").startswith("\\\\")):  # local files before network shares
        role, comp_type = _classify_record(m)
        rec = {
            **m,
            "role": role,
            "component_type": comp_type,
        }
        if role == "vae":
            vaes.append(rec)
        elif role == "text_encoder":
            text_encoders.append(rec)
        elif role == "audio_vae":
            audio_vaes.append(rec)
        elif role == "audio_encoder":
            audio_encoders.append(rec)
        elif role == "vision_encoder":
            vision_encoders.append(rec)
        elif role == "vocoder":
            vocoders.append(rec)
        elif role == "lora":
            loras.append(rec)
        elif role == "diffusion":
            diffusion_models.append(rec)

    stacks: list[dict[str, Any]] = []
    for dm in diffusion_models:
        model_id = str(dm.get("id") or dm.get("name") or dm.get("path"))
        arch = str(dm.get("architecture") or "unknown").lower()
        spec = MODEL_FAMILIES.get(
            arch,
            {
                "kind": "video",
                "vae": "vae-generic",
                "text_encoders": [],
                "optional": ["vision_encoder", "audio_encoder", "lora"],
                "diffusers_class": "DiffusionPipeline",
            },
        )
        diff_path = str(dm.get("path") or "")
        ltx25 = arch == "ltx" and is_ltx25(diff_path)
        if ltx25:
            spec = {**spec, "text_encoders": ["gemma"], "diffusers_class": "LTX2Pipeline"}
        self_contained = arch == "sensenova" or (bool(diff_path) and Path(diff_path).is_dir() and (Path(diff_path) / "model_index.json").is_file())

        ov = ov_map.get(model_id) or {}
        encoders = text_encoders
        if arch == "wan":  # its loader reads safetensors encoders only. A pairing saved with a GGUF one never worked, so choose again
            encoders = [e for e in text_encoders if not str(e["path"]).lower().endswith(".gguf")]
            if any(str(p).lower().endswith(".gguf") for p in (ov.get("text_encoders") or {}).values()):
                ov = {}
        raw_vae = None if spec["vae"] is None else ov.get("vae_path") or _pick_vae(spec["vae"], _prefer(vaes, arch, diff_path), arch, diff_path)
        raw_enc_ov = normalize_encoder_overrides(ov.get("text_encoders"), spec["text_encoders"])

        enc_map: dict[str, str] = {}
        for slot in spec["text_encoders"]:
            picked = raw_enc_ov.get(slot) or _pick_encoder(slot, _prefer(encoders, arch))
            if picked:
                enc_map[slot] = str(picked)
        for slot, ep in raw_enc_ov.items():
            if ep and slot not in enc_map:
                enc_map[slot] = str(ep)

        vae_path, enc_map, compatibility = validate_and_adapt_stack(
            arch,
            spec,
            self_contained=self_contained,
            vae_path=raw_vae,
            enc_map=enc_map,
            vaes=_prefer(vaes, arch, diff_path),
            text_encoders=encoders,
            model_path=diff_path,
        )
        if spec["text_encoders"]:  # an encoder saved for a slot this family does not have is never loaded
            enc_map = {slot: ep for slot, ep in enc_map.items() if slot in spec["text_encoders"]}

        audio_vae_path = ov.get("audio_vae_path") or (
            str(_prefer(audio_vaes, arch)[0]["path"]) if ("audio_vae" in spec["optional"] and audio_vaes) else None
        )
        audio_encoder_path = ov.get("audio_encoder_path") or (
            str(audio_encoders[0]["path"]) if ("audio_encoder" in spec["optional"] and audio_encoders) else None
        )
        vision_encoder_path = ov.get("vision_encoder_path") or (
            str(vision_encoders[0]["path"]) if ("vision_encoder" in spec["optional"] and vision_encoders) else None
        )
        vocoder_path = ov.get("vocoder_path") or (
            str(vocoders[0]["path"]) if ("vocoder" in spec["optional"] and vocoders) else None
        )

        ov_loras = ov.get("lora_paths") if isinstance(ov.get("lora_paths"), list) else []
        lora_paths = [str(x) for x in ov_loras if x]
        # Start with the model's own speed-up LoRA when it is installed. Not for H3: at 4 steps its faces and teeth smear.
        wanted = {
            "sensenova": r"sensenova.*u1\.6.*8step",
            "qwen-image": r"(omni|qwen.*2\.1).*turbo.*8step",
            "wan": r"5b.*fastwan" if "5b" in Path(diff_path).stem.lower() else _wan_speed_lora(diff_path) if arch == "wan" else "",
        }.get(arch)
        if wanted and not ov:
            turbo = next((str(l["path"]) for l in loras if re.search(wanted, Path(str(l["path"])).stem.lower())), None)
            lora_paths = [turbo] if turbo else []

        missing: list[str] = []
        all_in_one = arch == "sdxl" and Path(diff_path).is_file() and run_blocker(arch, diff_path, vae_path, enc_map) is None
        if not self_contained and not all_in_one:
            if not vae_path:
                missing.append(spec["vae"])
            for slot in spec["text_encoders"]:
                if slot not in enc_map:
                    missing.append(f"text_encoder:{slot}")

        preset = dict(INFERENCE_PRESETS.get(arch, {"scheduler": "flow_match_euler", "guidance_scale": 4.5, "flow_shift": None}))
        if ltx25:
            preset.update(guidance_scale=1.0, flow_shift=1.0)  # distilled: no guidance
        stack_key = _compute_stack_key(
            diff_path,
            vae_path,
            audio_vae_path,
            enc_map,
            lora_paths,
            audio_encoder_path=audio_encoder_path,
            vision_encoder_path=vision_encoder_path,
            vocoder_path=vocoder_path,
        )
        resolved = ResolvedStack(
            stack_key=stack_key,
            model_id=model_id,
            name=str(dm.get("name") or Path(diff_path).stem),
            architecture=arch,
            kind=spec["kind"],
            diffusion_path=diff_path,
            self_contained=self_contained,
            vae_path=vae_path,
            audio_vae_path=audio_vae_path,
            text_encoders=enc_map,
            lora_paths=lora_paths,
            ready=len(missing) == 0,
            missing_roles=missing,
            diffusers_class=spec["diffusers_class"],
            audio_encoder_path=audio_encoder_path,
            vision_encoder_path=vision_encoder_path,
            vocoder_path=vocoder_path,
            compatibility=compatibility,
            inference_preset=preset,
        )
        stacks.append(resolved.to_dict())

    return {
        "stacks": stacks,
        "components": {
            "vaes": vaes,
            "text_encoders": text_encoders,
            "audio_vaes": audio_vaes,
            "audio_encoders": audio_encoders,
            "vision_encoders": vision_encoders,
            "vocoders": vocoders,
            "loras": loras,
        },
    }


def validate_override_pairing(
    model_id: str,
    models: list[dict[str, Any]],
    override: dict[str, Any],
) -> dict[str, Any]:
    """Preview compatibility & auto-adaptations for a candidate mix-and-match pairing without saving."""
    res = resolve_model_stacks(models, {model_id: override})
    for st in res["stacks"]:
        if st["model_id"] == model_id:
            return {
                "model_id": model_id,
                "architecture": st["architecture"],
                "ready": st["ready"],
                "missing_roles": st["missing_roles"],
                "compatibility": st["compatibility"],
                "effective_vae": st["vae_path"],
                "effective_text_encoders": st["text_encoders"],
                "inference_preset": st["inference_preset"],
            }
    return {
        "model_id": model_id,
        "architecture": "unknown",
        "ready": False,
        "missing_roles": [],
        "compatibility": {"status": "ok", "adaptations": [], "warnings": []},
        "effective_vae": override.get("vae_path"),
        "effective_text_encoders": override.get("text_encoders") or {},
        "inference_preset": {},
    }


# Models made for adult pictures: the user picks them by name; Auto and family names take one only if nothing else can run.
ADULT_ONLY = re.compile(r"nsfw|uncensored|unlocked|facefuck|(?<![a-z])cum(?![a-z])|pinkcherry|qwen-image-2\.1-omni|unstablerevolution", re.IGNORECASE)


def resolve_stack_for_request(
    model_ref: str | None,
    models: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> ResolvedStack | None:
    """Find the best matching ResolvedStack for a UI/API/MCP model reference."""
    if not model_ref or str(model_ref).strip().lower() in ("", "auto"):
        return None
    ref = str(model_ref).strip()
    ref_low = ref.lower()
    resolved = resolve_model_stacks(models, overrides)["stacks"]
    for item in resolved:
        if (
            item["model_id"] == ref
            or item["name"].lower() == ref_low
            or item["diffusion_path"] == ref
        ):
            return ResolvedStack(**item)
    family = sorted((i for i in resolved if ref_low.startswith(i["architecture"].lower())), key=lambda i: bool(ADULT_ONLY.search(i["name"])))
    # A family has files that cannot run by themselves (H3 reference model, half-downloads); take one that can.
    usable = (i for i in family if run_blocker(i["architecture"], i["diffusion_path"], i.get("vae_path"), i.get("text_encoders")) is None)
    item = next(usable, family[0] if family else None)
    return ResolvedStack(**item) if item else None


_ARCH_STRIDE: dict[str, int] = {
    "ltx": 32,
    "wan": 32,
    "minimax-h3": 32,
    "hunyuan": 32,
    "flux": 16,
    "z-image": 16,
    "sensenova": 32,
    "qwen-image": 32,
    "moss-image": 32,
    "sdxl": 8,
}


def snap_resolution_bucket(width: int, height: int, architecture: str | None) -> tuple[int, int]:
    """Snap WxH to the architecture's optimal tensor-core / VAE stride multiple."""
    arch = (architecture or "").strip().lower()
    stride = _ARCH_STRIDE.get(arch, 16)
    w = max(stride, (int(width) // stride) * stride)
    h = max(stride, (int(height) // stride) * stride)
    return w, h


def compute_turbo_hd_plan(
    width: int,
    height: int,
    task: str,
    architecture: str | None,
    accel_profile: str,
    *,
    hires_fix: bool = False,
    native_cap: int | None = None,
) -> dict[str, Any]:
    """Compute a fast native sweet-spot generation size + optional crisp HD upscale plan."""
    tw, th = snap_resolution_bucket(width, height, architecture)
    max_target = max(tw, th)
    out_w, out_h = int(width) // 2 * 2, int(height) // 2 * 2  # only the model needs its multiples: 720p must be 720 lines
    exceeds_cap = native_cap is not None and int(native_cap) > 0 and max_target > int(native_cap)
    should_two_stage = (
        exceeds_cap
        or (hires_fix and max_target >= 1080)
        or (accel_profile == "turbo" and max_target >= 1280)
    )
    if not should_two_stage:
        return {
            "gen_width": tw,
            "gen_height": th,
            "target_width": out_w,
            "target_height": out_h,
            "upscale_needed": (tw, th) != (out_w, out_h),
        }
    sweet_long = int(native_cap) if exceeds_cap and native_cap else (1280 if task == "t2i" else 960)
    if max_target <= sweet_long:
        return {
            "gen_width": tw,
            "gen_height": th,
            "target_width": out_w,
            "target_height": out_h,
            "upscale_needed": (tw, th) != (out_w, out_h),
        }
    scale = sweet_long / float(max_target)
    gw, gh = snap_resolution_bucket(round(tw * scale), round(th * scale), architecture)
    return {
        "gen_width": gw,
        "gen_height": gh,
        "target_width": out_w,
        "target_height": out_h,
        "upscale_needed": (gw, gh) != (out_w, out_h),
    }


class PromptEmbedCache:
    """Thread-safe LRU cache for encoded prompt embeddings across batch seeds."""

    def __init__(self, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(stack_key: str, prompt: str, negative_prompt: str = "") -> str:
        raw = f"{stack_key}|{prompt}|{negative_prompt}".encode("utf-8", errors="replace")
        return hashlib.sha256(raw).hexdigest()[:24]

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key in self._data:
                val = self._data.pop(key)
                self._data[key] = val
                self.hits += 1
                return val
            self.misses += 1
            return None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._data:
                self._data.pop(key)
            self._data[key] = value
            while len(self._data) > self._max_entries:
                oldest = next(iter(self._data))
                del self._data[oldest]

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"size": len(self._data), "hits": self.hits, "misses": self.misses, "max": self._max_entries}


class PipelineManager:
    """Thread-safe warm pipeline cache & zero-leak model/component switcher."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.active_stack: ResolvedStack | None = None
        self.active_components: dict[str, str] = {}
        self._pipe_handle: Any = None
        self.prompt_cache = PromptEmbedCache(max_entries=32)
        self.switch_count: int = 0
        self.cache_hits: int = 0
        self.last_switch_ms: int = 0
        self.history: list[dict[str, Any]] = []

    def _clear_accelerator_memory(self) -> None:
        gc.collect()
        try:
            import sys

            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def prepare_transition(
        self,
        target: ResolvedStack,
        *,
        unload_hook: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        """Prepare VRAM/cache for `target`, reusing matching components and evicting stale ones."""
        with self._lock:
            target_components = target.component_map()
            if self.active_stack is not None and self.active_stack.stack_key == target.stack_key:
                self.cache_hits += 1
                return {
                    "action": "warm_hit",
                    "stack_key": target.stack_key,
                    "reused_components": sorted(self.active_components.keys()),
                    "evicted_components": [],
                    "switch_ms": 0,
                }

            t0 = time.perf_counter()
            reused = sorted(
                k for k, v in target_components.items() if self.active_components.get(k) == v
            )
            evicted = sorted(
                k for k, v in self.active_components.items() if target_components.get(k) != v
            )

            if self._pipe_handle is not None:
                if unload_hook:
                    try:
                        unload_hook(self._pipe_handle)
                    except Exception:
                        pass
                self._pipe_handle = None

            if evicted or self.active_stack is not None:
                self.prompt_cache.clear()
                self._clear_accelerator_memory()

            switch_ms = int((time.perf_counter() - t0) * 1000)
            prev_name = self.active_stack.name if self.active_stack else None
            self.active_stack = target
            self.active_components = target_components
            self.switch_count += 1
            self.last_switch_ms = switch_ms

            entry = {
                "from": prev_name,
                "to": target.name,
                "architecture": target.architecture,
                "reused": reused,
                "evicted": evicted,
                "switch_ms": switch_ms,
                "at": time.time(),
            }
            self.history.append(entry)
            if len(self.history) > 10:
                self.history = self.history[-10:]

            return {
                "action": "switched" if prev_name else "cold_load",
                "stack_key": target.stack_key,
                "reused_components": reused,
                "evicted_components": evicted,
                "switch_ms": switch_ms,
            }

    def set_pipe_handle(self, stack_key: str, handle: Any) -> None:
        with self._lock:
            if self.active_stack and self.active_stack.stack_key == stack_key:
                self._pipe_handle = handle

    def get_pipe_handle(self, stack_key: str) -> Any | None:
        with self._lock:
            if self.active_stack and self.active_stack.stack_key == stack_key:
                return self._pipe_handle
            return None

    def unload_all(self, unload_hook: Callable[[Any], None] | None = None) -> dict[str, Any]:
        """Evict the active stack and clear accelerator memory."""
        with self._lock:
            evicted = sorted(self.active_components.keys())
            had_stack = self.active_stack is not None or self._pipe_handle is not None
            if self._pipe_handle is not None and unload_hook:
                try:
                    unload_hook(self._pipe_handle)
                except Exception:
                    pass
            self._pipe_handle = None
            self.active_stack = None
            self.active_components = {}
            if had_stack:
                self.prompt_cache.clear()
                self._clear_accelerator_memory()
            return {"unloaded": had_stack, "evicted_components": evicted}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": "loaded" if self.active_stack else "idle",
                "active_model": self.active_stack.name if self.active_stack else None,
                "active_model_id": self.active_stack.model_id if self.active_stack else None,
                "active_architecture": self.active_stack.architecture if self.active_stack else None,
                "stack_key": self.active_stack.stack_key if self.active_stack else None,
                "loaded_components": dict(self.active_components),
                "switch_count": self.switch_count,
                "cache_hits": self.cache_hits,
                "prompt_cache": self.prompt_cache.stats(),
                "last_switch_ms": self.last_switch_ms,
                "history": list(self.history),
            }
