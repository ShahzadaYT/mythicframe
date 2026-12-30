"""Drag-and-drop model header inspector (safetensors & GGUF KV parser) — never loads weights."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import struct

from engine.safety import LicenseGuard

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap
MAX_GGUF_KV_ITEMS = 512
FINGERPRINT_CHUNK_BYTES = 1024 * 1024  # 1 MiB head + 1 MiB tail

# GGUF value type IDs (per ggml GGUF spec)
_GGUF_SCALAR_SIZES = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


@dataclass(frozen=True)
class ModelInfo:
    """Compact model descriptor stored in SQLite."""

    name: str
    path: str
    format: str  # "safetensors", "gguf", "unknown"
    architecture: str  # "ltx", "wan", "minimax-h3", "flux", "z-image", "sdxl", "lora", "vae", "text-encoder", "unknown"
    size_bytes: int
    sha256_fingerprint: str
    tensor_count: int
    license: str | None
    license_tier: str  # "permissive", "restricted", "unknown"
    estimated_vram_gb: float = 0.0
    recommended_backends: list[str] = field(default_factory=list)
    quantization: str | None = None
    role: str = "unknown"  # "diffusion", "vae", "text_encoder", "audio_vae", "lora", "unknown"
    component_type: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _fast_fingerprint(path: Path, size_bytes: int) -> str:
    """SHA-256 of full file if <= 2 MiB, otherwise size + head 1 MiB + tail 1 MiB."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        if size_bytes <= 2 * FINGERPRINT_CHUNK_BYTES:
            h.update(f.read())
        else:
            h.update(struct.pack("<Q", size_bytes))
            h.update(f.read(FINGERPRINT_CHUNK_BYTES))
            f.seek(max(0, size_bytes - FINGERPRINT_CHUNK_BYTES))
            h.update(f.read(FINGERPRINT_CHUNK_BYTES))
    return h.hexdigest()


def _estimate_vram_gb(size_bytes: int, arch: str, fmt: str) -> float:
    """Heuristic VRAM estimate including activations/KV headroom."""
    weight_gb = size_bytes / (1024**3)
    if arch == "lora":
        return round(max(0.2, weight_gb * 1.2), 2)
    multiplier = 1.35 if fmt == "gguf" else 1.45
    overhead = 1.5 if arch in ("ltx", "wan", "minimax-h3") else 0.8
    if size_bytes < 1024 * 1024:  # tiny synthetic test fixtures
        return round(max(0.01, weight_gb), 2)
    return round(weight_gb * multiplier + overhead, 2)


def _recommended_backends(fmt: str) -> list[str]:
    if fmt == "gguf":
        return ["sd_cpp", "torch_cuda"]
    return ["torch_cuda", "sd_cpp"]


_DIFFUSION_ARCHS = frozenset({"ltx", "wan", "minimax-h3", "flux", "z-image", "sdxl", "hunyuan", "sensenova", "qwen-image", "moss-image"})

_FOLDER_ROLE_MAP: dict[str, tuple[str, str | None]] = {
    "loras": ("lora", None),
    "lora": ("lora", None),
    "lycoris": ("lora", None),
    "audio_vae": ("audio_vae", "audio-vae-generic"),
    "audio-vae": ("audio_vae", "audio-vae-generic"),
    "vocoder": ("vocoder", "vocoder-generic"),
    "vocoders": ("vocoder", "vocoder-generic"),
    "audio_encoders": ("audio_encoder", "audio-encoder"),
    "audio_encoder": ("audio_encoder", "audio-encoder"),
    "audio-encoders": ("audio_encoder", "audio-encoder"),
    "clip_vision": ("vision_encoder", "clip-vision"),
    "clip-vision": ("vision_encoder", "clip-vision"),
    "vision_encoders": ("vision_encoder", "clip-vision"),
    "vision_encoder": ("vision_encoder", "clip-vision"),
    "text_encoders": ("text_encoder", "text-encoder"),
    "text_encoder": ("text_encoder", "text-encoder"),
    "text-encoders": ("text_encoder", "text-encoder"),
    "clip": ("text_encoder", "text-encoder"),
    "t5": ("text_encoder", "t5xxl"),
    "encoders": ("text_encoder", "text-encoder"),
    "vae": ("vae", "vae-generic"),
    "vaes": ("vae", "vae-generic"),
    "vae_approx": ("vae", "vae-generic"),
    "diffusion_models": ("diffusion", None),
    "unet": ("diffusion", None),
    "unets": ("diffusion", None),
    "checkpoints": ("diffusion", None),
    "dit": ("diffusion", None),
}


def _infer_role_from_folder(path: Path) -> tuple[str | None, str | None]:
    """Infer model component role from standard ComfyUI/Forge/A1111/HF parent folder names."""
    for folder in (path.parent.name, path.parent.parent.name if path.parent.parent else ""):
        key = folder.strip().lower()
        if key in _FOLDER_ROLE_MAP:
            return _FOLDER_ROLE_MAP[key]
    return None, None


def _refine_component_type(role: str, stem: str, fallback: str | None) -> str | None:
    lower_stem = stem.lower()
    if role == "text_encoder":
        if "music3" in lower_stem or "music-3" in lower_stem or "music_3" in lower_stem:
            return "music3"
        if "umt5" in lower_stem:
            return "umt5"
        if "t5" in lower_stem:
            return "t5xxl"
        if "clip_g" in lower_stem or "clip-g" in lower_stem or "openclip" in lower_stem:
            return "clip_g"
        if "clip_l" in lower_stem or "clip-l" in lower_stem:
            return "clip_l"
        if "qwen" in lower_stem:
            return "qwen"
        if "gemma" in lower_stem:
            return "gemma"
        return fallback or "text-encoder"
    if role == "vae":
        if "ltx" in lower_stem:
            return "vae-ltx"
        if "wan" in lower_stem:
            return "vae-wan"
        if "h3" in lower_stem or "minimax" in lower_stem:
            return "vae-h3"
        if "sdxl" in lower_stem:
            return "vae-sdxl"
        if "flux2" in lower_stem or "flux.2" in lower_stem:
            return "vae-flux2"
        if "flux" in lower_stem or lower_stem == "ae" or lower_stem.endswith(("_ae", "-ae")):
            return "vae-flux"
        return fallback or "vae-generic"
    if role == "audio_vae":
        return "audio-vae-ltx" if "ltx" in lower_stem else (fallback or "audio-vae-generic")
    if role == "vocoder":
        return "vocoder-ltx" if "ltx" in lower_stem else (fallback or "vocoder-generic")
    if role == "audio_encoder":
        for tok in ("whisper", "wav2vec", "hubert", "audioclip"):
            if tok in lower_stem:
                return tok
        return fallback or "audio-encoder"
    if role == "vision_encoder":
        if "siglip" in lower_stem:
            return "siglip"
        if "dinov2" in lower_stem:
            return "dinov2"
        if "clip_vision" in lower_stem or "clip-vision" in lower_stem or "vit" in lower_stem:
            return "clip-vision"
        return fallback or "vision-encoder"
    return fallback


def classify_component_role(
    arch: str,
    stem: str,
    keys: list[str] | None = None,
    folder_hint: tuple[str | None, str | None] | None = None,
) -> tuple[str, str | None]:
    """Classify a scanned model file into (role, component_type) for automatic stack pairing."""
    lower_stem = stem.lower()
    lower_arch = (arch or "").lower()
    lower_keys = [k.lower() for k in (keys or [])]

    if lower_arch == "qwen-image":  # its name looks like a Qwen text encoder
        return "diffusion", "qwen-image"
    if "qwen" in lower_stem and "vae" in lower_stem and lower_arch == "vae":
        return "vae", "vae-qwen"
    if lower_arch == "lora" or "lora" in lower_stem:
        return "lora", None

    # Audio VAE (e.g., LTX 2.5 audio VAE) must be checked before generic VAE.
    if ("audio" in lower_stem and "vae" in lower_stem) or lower_arch == "audio_vae":
        return "audio_vae", "audio-vae-ltx" if "ltx" in lower_stem else "audio-vae-generic"

    # Incompatible look-alike guard (e.g., Music3 encoder must not pair with MiniMax H3).
    if any(tok in lower_stem for tok in ("music3", "music-3", "music_3")):
        return "text_encoder", "music3"

    # Vocoders (e.g., LTX audio vocoder / HiFiGAN / BigVGAN)
    if lower_arch == "vocoder" or any(tok in lower_stem for tok in ("vocoder", "hifigan", "bigvgan")):
        return "vocoder", "vocoder-ltx" if "ltx" in lower_stem else "vocoder-generic"

    # Audio encoders (e.g., Whisper, Wav2Vec, HuBERT, AudioCLIP, BeatNet)
    if lower_arch == "audio_encoder" or any(
        tok in lower_stem for tok in ("whisper", "wav2vec", "hubert", "audioclip", "audio_encoder", "audio-encoder", "beatnet")
    ):
        if "whisper" in lower_stem:
            return "audio_encoder", "whisper"
        if "wav2vec" in lower_stem:
            return "audio_encoder", "wav2vec"
        if "hubert" in lower_stem:
            return "audio_encoder", "hubert"
        if "audioclip" in lower_stem:
            return "audio_encoder", "audioclip"
        return "audio_encoder", "audio-encoder"

    # Vision / video encoders (e.g., CLIP-Vision, SigLIP, DINOv2, ViT-L, image/video encoders)
    if lower_arch == "vision_encoder" or any(
        tok in lower_stem
        for tok in ("clip_vision", "clip-vision", "siglip", "dinov2", "vision_encoder", "vision-encoder", "vit_l", "vit-l", "image_encoder", "image-encoder", "video_encoder", "video-encoder")
    ):
        if "siglip" in lower_stem:
            return "vision_encoder", "siglip"
        if "dinov2" in lower_stem:
            return "vision_encoder", "dinov2"
        if "clip_vision" in lower_stem or "clip-vision" in lower_stem or "vit" in lower_stem:
            return "vision_encoder", "clip-vision"
        if "video_encoder" in lower_stem or "video-encoder" in lower_stem:
            return "vision_encoder", "video-encoder"
        return "vision_encoder", "vision-encoder"

    # Text encoders
    is_text_enc = (
        lower_arch == "text-encoder"
        or any(tok in lower_stem for tok in ("umt5", "t5xxl", "t5_xxl", "t5-xxl", "google_t5", "clip_l", "clip-l", "clip_g", "clip-g", "openclip", "qwen", "gemma", "text_encoder", "text-encoder"))
        or (
            bool(lower_keys)
            and all(
                k.startswith(("text_model.", "encoder.block.", "model.embed_tokens.", "model.layers."))
                for k in lower_keys
            )
        )
    )
    if is_text_enc:
        if "umt5" in lower_stem:
            return "text_encoder", "umt5"
        if "t5" in lower_stem:
            return "text_encoder", "t5xxl"
        if "clip_g" in lower_stem or "clip-g" in lower_stem or "openclip" in lower_stem:
            return "text_encoder", "clip_g"
        if "clip_l" in lower_stem or "clip-l" in lower_stem:
            return "text_encoder", "clip_l"
        if "qwen" in lower_stem:
            return "text_encoder", "qwen"
        if "gemma" in lower_stem:
            return "text_encoder", "gemma"
        return "text_encoder", "text-encoder"

    # VAEs
    is_vae = (
        lower_arch == "vae"
        or lower_stem in ("ae", "vae")
        or lower_stem.endswith(("_ae", "-ae", "_vae", "-vae"))
        or "vae" in lower_stem
        or (
            bool(lower_keys)
            and all(
                k.startswith(("encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "first_stage_model."))
                for k in lower_keys
            )
        )
    )
    if is_vae:
        if "ltx" in lower_stem:
            return "vae", "vae-ltx"
        if "wan" in lower_stem:
            return "vae", "vae-wan"
        if "h3" in lower_stem or "minimax" in lower_stem:
            return "vae", "vae-h3"
        if "sdxl" in lower_stem:
            return "vae", "vae-sdxl"
        if "flux2" in lower_stem or "flux.2" in lower_stem:
            return "vae", "vae-flux2"  # 32 channels; FLUX.1 and Z-Image use 16
        if "flux" in lower_stem or lower_stem == "ae" or lower_stem.endswith(("_ae", "-ae")):
            return "vae", "vae-flux"
        return "vae", "vae-generic"

    if lower_arch in _DIFFUSION_ARCHS:
        # Allow explicit auxiliary folders (loras/, vae/, text_encoders/, etc.) to refine generic diffusion matches
        if folder_hint and folder_hint[0] and folder_hint[0] != "diffusion":
            return folder_hint[0], _refine_component_type(folder_hint[0], stem, folder_hint[1])
        return "diffusion", lower_arch

    if folder_hint and folder_hint[0]:
        f_role, f_ctype = folder_hint
        if f_role == "diffusion":
            return "diffusion", lower_arch if lower_arch not in ("", "unknown") else "unknown"
        return f_role, _refine_component_type(f_role, stem, f_ctype)

    return "unknown", None


def _classify_tensor_keys(keys: list[str], metadata: dict, stem: str) -> str:
    """Heuristic architecture classification inspired by InvokeAI's model scanner."""
    lower_keys = [k.lower() for k in keys]
    lower_stem = stem.lower()
    # ComfyUI saves its whole workflow in the file; the other models named in there say nothing about this one.
    meta_text = " ".join(str(v).lower() for k, v in metadata.items() if k not in ("workflow", "prompt") and isinstance(v, (str, int, float)))

    if any("lora_up" in k or "lora_down" in k or "lora_a." in k or "lora_b." in k for k in lower_keys):
        return "lora"
    if any("language_model.model.layers.0.self_attn.q_proj_mot_gen" in k for k in lower_keys):
        return "sensenova"
    if "txt_in.text_norm.weight" in lower_keys and "transformer_blocks.0.attn.to_q.weight" in lower_keys:
        return "qwen-image"  # 2.1; the first Qwen-Image is built differently
    if any(k.endswith("cap_embedder.0.weight") for k in lower_keys) and any(k.endswith("x_pad_token") for k in lower_keys):
        return "z-image"  # also when somebody else's version has another name
    if any(k.endswith("adaln_t_table") for k in lower_keys) and any(k.endswith("audio_patch_proj.weight") for k in lower_keys):
        return "minimax-h3"
    if "final_linear_video.weight" in lower_keys and any(k.endswith("layers.0.proj.qkv.weight") for k in lower_keys):
        return "moss-image"
    if all(any(k.endswith(part) for k in lower_keys) for part in ("patch_embedding.weight", "blocks.0.cross_attn.k.weight", "blocks.0.ffn.0.weight")):
        return "wan"
    if "qwen" in lower_stem and "vae" in lower_stem:
        return "vae"
    if any(tok in lower_stem for tok in ("vocoder", "hifigan", "bigvgan")):
        return "vocoder"
    if any(tok in lower_stem for tok in ("whisper", "wav2vec", "hubert", "audioclip", "audio_encoder", "audio-encoder", "beatnet")):
        return "audio_encoder"
    if any(tok in lower_stem for tok in ("clip_vision", "clip-vision", "siglip", "dinov2", "vision_encoder", "vision-encoder", "vit_l", "vit-l", "image_encoder", "image-encoder", "video_encoder", "video-encoder")):
        return "vision_encoder"
    if any(tok in lower_stem for tok in ("music3", "music-3", "music_3", "umt5", "t5xxl", "t5_xxl", "t5-xxl", "clip_l", "clip-l", "clip_g", "clip-g", "openclip", "qwen", "gemma", "text_encoder", "text-encoder")):
        return "text-encoder"
    if ("vae" in lower_stem) or lower_stem in ("ae", "vae") or lower_stem.endswith(("_ae", "-ae")):
        return "vae"
    if "moss_image" in lower_stem or "moss-image" in lower_stem or "moss_image" in meta_text:
        return "moss-image"
    if "ltx" in lower_stem or "ltx" in meta_text or any("transformer_blocks" in k and "audio" in k for k in lower_keys):
        return "ltx"
    if "minimax" in lower_stem or "h3" in lower_stem or "minimax" in meta_text:
        return "minimax-h3"
    if "wan" in lower_stem or "wan" in meta_text or any("blocks." in k and "cross_attn.k_img" in k for k in lower_keys):
        return "wan"
    if "hunyuan" in lower_stem or "hunyuan" in meta_text:
        return "hunyuan"
    if "z-image" in lower_stem or "z_image" in lower_stem or "zimage" in lower_stem:
        return "z-image"
    if "flux" in lower_stem or "flux" in meta_text or any("double_blocks." in k or "single_blocks." in k for k in lower_keys):
        return "flux"
    if any("conditioner.embedders" in k for k in lower_keys) or "sdxl" in lower_stem:
        return "sdxl"
    if lower_keys and all(
        k.startswith(("encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "first_stage_model."))
        for k in lower_keys
    ):
        return "vae"
    if lower_keys and all(
        k.startswith(("text_model.", "encoder.block.", "model.embed_tokens.", "model.layers."))
        for k in lower_keys
    ):
        return "text-encoder"
    return "unknown"


def _read_gguf_string(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise ValueError("EOF reading GGUF string length")
    length = struct.unpack("<Q", raw_len)[0]
    if length > 1024 * 1024:
        raise ValueError("GGUF string exceeds safety bound")
    raw = f.read(length)
    if len(raw) < length:
        raise ValueError("EOF reading GGUF string body")
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_gguf_value(f, vtype: int):
    if vtype == 8:  # string
        return _read_gguf_string(f)
    if vtype == 9:  # array (skip safely)
        hdr = f.read(12)
        if len(hdr) < 12:
            raise ValueError("EOF reading GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if count > 100_000:
            raise ValueError("GGUF array exceeds safety bound")
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, 1)
        elif elem_type == 8:
            for _ in range(count):
                _read_gguf_string(f)
        else:
            raise ValueError(f"Unsupported GGUF array element type {elem_type}")
        return None
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        raw = f.read(size)
        if len(raw) < size:
            raise ValueError("EOF reading GGUF scalar")
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        if vtype == 5:
            return struct.unpack("<i", raw)[0]
        if vtype == 10:
            return struct.unpack("<Q", raw)[0]
        return None
    raise ValueError(f"Unknown GGUF value type {vtype}")


def inspect_safetensors(path: Path) -> ModelInfo:
    """Read only the 8-byte LE header length + JSON metadata of a `.safetensors` file."""
    size_bytes = path.stat().st_size
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors header: {path.name}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or header_len > size_bytes - 8:
            raise ValueError(f"Invalid safetensors header length ({header_len}) in {path.name}")
        header_bytes = f.read(header_len)

    header = json.loads(header_bytes.decode("utf-8"))
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    arch = _classify_tensor_keys(tensor_keys, metadata, path.stem)
    role, comp_type = classify_component_role(arch, path.stem, tensor_keys, folder_hint=_infer_role_from_folder(path))
    lic = metadata.get("license") or metadata.get("modelspec.license")
    lic_str = str(lic) if lic is not None else None

    return ModelInfo(
        name=path.stem,
        path=str(path),
        format="safetensors",
        architecture=arch,
        size_bytes=size_bytes,
        sha256_fingerprint=_fast_fingerprint(path, size_bytes),
        tensor_count=len(tensor_keys),
        license=lic_str,
        license_tier=LicenseGuard.classify(lic_str),
        estimated_vram_gb=_estimate_vram_gb(size_bytes, arch, "safetensors"),
        recommended_backends=_recommended_backends("safetensors"),
        quantization=metadata.get("quantization") if isinstance(metadata.get("quantization"), str) else None,
        role=role,
        component_type=comp_type,
    )


def read_gguf_shapes(path: str) -> dict[str, dict[str, object]]:
    """Tensor name -> {shape, dtype} of a GGUF file, in the same form and order as a .safetensors header."""
    out: dict[str, dict[str, object]] = {}
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if head[:4] != b"GGUF":
                raise ValueError(f"Invalid GGUF magic bytes: {path}")
            tensors, notes = struct.unpack("<QQ", head[8:24])
            for _ in range(notes):
                _read_gguf_string(f)
                _skip_or_read_gguf_value(f, struct.unpack("<I", f.read(4))[0])
            for _ in range(tensors):
                name = _read_gguf_string(f)
                dims = struct.unpack("<I", f.read(4))[0]
                if dims > 8:
                    raise ValueError(f"Unreadable GGUF tensor list: {path}")
                shape = struct.unpack(f"<{dims}Q", f.read(8 * dims))
                kind = struct.unpack("<IQ", f.read(12))[0]
                out[name] = {"shape": list(reversed(shape)), "dtype": f"gguf-{kind}"}
    except struct.error as err:
        raise ValueError(f"Cut-off GGUF file: {path}") from err
    return out


def inspect_gguf(path: Path) -> ModelInfo:
    """Validate GGUF magic bytes and parse v2/v3 KV metadata safely (pure stdlib)."""
    size_bytes = path.stat().st_size
    kv_meta: dict[str, object] = {}
    with path.open("rb") as f:
        header = f.read(24)
        if len(header) < 24 or header[:4] != b"GGUF":
            raise ValueError(f"Invalid GGUF magic bytes: {path.name}")
        version = struct.unpack("<I", header[4:8])[0]
        tensor_count = struct.unpack("<Q", header[8:16])[0]
        kv_count = struct.unpack("<Q", header[16:24])[0]
        if version < 1 or version > 10:
            raise ValueError(f"Unsupported GGUF version ({version}) in {path.name}")

        # Best-effort bounded KV parse; falls back cleanly to filename heuristic.
        try:
            for _ in range(min(int(kv_count), MAX_GGUF_KV_ITEMS)):
                key = _read_gguf_string(f)
                vtype_raw = f.read(4)
                if len(vtype_raw) < 4:
                    break
                vtype = struct.unpack("<I", vtype_raw)[0]
                val = _skip_or_read_gguf_value(f, vtype)
                if val is not None and key.startswith("general."):
                    kv_meta[key] = val
        except (ValueError, OSError, struct.error):
            pass

    raw_arch = kv_meta.get("general.architecture")
    arch = _classify_tensor_keys([], kv_meta, path.stem)
    if arch == "unknown" and isinstance(raw_arch, str) and raw_arch.strip():
        arch = raw_arch.strip().lower()

    name = str(kv_meta.get("general.name")).strip() if kv_meta.get("general.name") else path.stem
    lic = str(kv_meta.get("general.license")).strip() if kv_meta.get("general.license") else None
    file_type = kv_meta.get("general.file_type")
    quant = f"ftype-{file_type}" if isinstance(file_type, int) else None
    role, comp_type = classify_component_role(arch, path.stem, [], folder_hint=_infer_role_from_folder(path))

    return ModelInfo(
        name=name or path.stem,
        path=str(path),
        format="gguf",
        architecture=arch,
        size_bytes=size_bytes,
        sha256_fingerprint=_fast_fingerprint(path, size_bytes),
        tensor_count=int(tensor_count),
        license=lic,
        license_tier=LicenseGuard.classify(lic),
        estimated_vram_gb=_estimate_vram_gb(size_bytes, arch, "gguf"),
        recommended_backends=_recommended_backends("gguf"),
        quantization=quant,
        role=role,
        component_type=comp_type,
    )


_PRUNE_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__", ".mythicframe", ".next"})


def _clean_user_path(raw: str | Path) -> Path:
    """Strip surrounding whitespace/quotes (from Explorer 'Copy as path') and expand env/~."""
    text = str(raw).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    text = os.path.expandvars(os.path.expanduser(text))
    return Path(text)


def inspect_model_file(path: str | Path) -> ModelInfo:
    """Auto-detect model format by extension and return metadata."""
    p = _clean_user_path(path)
    if (p / "model_index.json").is_file():
        return inspect_model_dir(p)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".safetensors":
        return inspect_safetensors(p)
    if ext == ".gguf":
        return inspect_gguf(p)
    raise ValueError(f"Unsupported model extension '{ext}'. Expected .safetensors or .gguf")


def inspect_model_dir(path: Path) -> ModelInfo:
    """Describe a Diffusers repo folder (model_index.json + component subfolders)."""
    index = path / "model_index.json"
    pipeline = str(json.loads(index.read_text(encoding="utf-8")).get("_class_name", ""))
    low = pipeline.lower()
    names = (("zimage", "z-image"), ("ltx", "ltx"), ("wan", "wan"), ("minimaxh3", "minimax-h3"), ("flux", "flux"), ("xl", "sdxl"), ("hunyuan", "hunyuan"))
    arch = next((a for token, a in names if token in low), "unknown")
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and ".cache" not in f.parts)
    return ModelInfo(
        name=path.name,
        path=str(path.resolve()),
        format="diffusers",
        architecture=arch,
        size_bytes=size,
        sha256_fingerprint=_fast_fingerprint(index, index.stat().st_size),
        tensor_count=0,
        license=None,
        license_tier="unknown",
        estimated_vram_gb=_estimate_vram_gb(size, arch, "diffusers"),
        recommended_backends=["torch_cuda"],
        role="diffusion",
    )


def scan_models_folder(folder_path: str | Path, *, recursive: bool = True) -> list[ModelInfo]:
    """Recursively scan any local/ComfyUI models folder header-only (InvokeAI pattern)."""
    root = _clean_user_path(folder_path)
    if not str(root) or str(root) == ".":
        raise ValueError("Please provide a folder path to scan.")
    if root.is_file():
        if root.suffix.lower() in (".safetensors", ".gguf"):
            return [inspect_model_file(root)]
        raise ValueError(f"Expected a folder or .safetensors/.gguf file, got: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Model folder not found: {root}")

    candidates: list[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _e: None):
            if "model_index.json" in filenames:  # a Diffusers repo is one model, not a pile of shards
                candidates.append(Path(dirpath))
                dirnames[:] = []
                continue
            dirnames[:] = sorted(d for d in dirnames if d not in _PRUNE_DIRS)
            for fname in sorted(filenames):
                if fname.lower().endswith((".safetensors", ".gguf")):
                    candidates.append(Path(dirpath) / fname)
    else:
        for entry in sorted(root.iterdir()):
            if entry.is_file() and entry.suffix.lower() in (".safetensors", ".gguf"):
                candidates.append(entry)

    def _safe_inspect(entry: Path) -> ModelInfo | None:
        try:
            return inspect_model_file(entry)
        except (ValueError, OSError):
            return None

    found: list[ModelInfo] = []
    if len(candidates) > 4:
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for info in pool.map(_safe_inspect, candidates):
                if info is not None:
                    found.append(info)
    else:
        for entry in candidates:
            info = _safe_inspect(entry)
            if info is not None:
                found.append(info)
    found.sort(key=lambda m: m.path)
    return found
