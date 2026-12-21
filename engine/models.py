"""Drag-and-drop model header inspector (safetensors & GGUF) — never loads weights."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import struct

from engine.safety import LicenseGuard

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap
FINGERPRINT_CHUNK_BYTES = 1024 * 1024  # 1 MiB head + 1 MiB tail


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


def _classify_tensor_keys(keys: list[str], metadata: dict, stem: str) -> str:
    """Heuristic architecture classification inspired by InvokeAI's model scanner."""
    lower_keys = [k.lower() for k in keys]
    lower_stem = stem.lower()
    meta_text = " ".join(str(v).lower() for v in metadata.values() if isinstance(v, (str, int, float)))

    if any("lora_up" in k or "lora_down" in k or "lora_a." in k or "lora_b." in k for k in lower_keys):
        return "lora"
    if "ltx" in lower_stem or "ltx" in meta_text or any("transformer_blocks" in k and "audio" in k for k in lower_keys):
        return "ltx"
    if "minimax" in lower_stem or "h3" in lower_stem or "minimax" in meta_text:
        return "minimax-h3"
    if "wan" in lower_stem or any("blocks." in k and "cross_attn.k_img" in k for k in lower_keys):
        return "wan"
    if "z-image" in lower_stem or "z_image" in lower_stem or "zimage" in lower_stem:
        return "z-image"
    if "flux" in lower_stem or any("double_blocks." in k or "single_blocks." in k for k in lower_keys):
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
    )


def inspect_gguf(path: Path) -> ModelInfo:
    """Validate GGUF magic bytes and header version without loading tensor payloads."""
    size_bytes = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic bytes: {path.name}")
    version = struct.unpack("<I", header[4:8])[0]
    tensor_count = struct.unpack("<Q", header[8:16])[0]
    if version < 1 or version > 10:
        raise ValueError(f"Unsupported GGUF version ({version}) in {path.name}")

    arch = _classify_tensor_keys([], {}, path.stem)
    return ModelInfo(
        name=path.stem,
        path=str(path),
        format="gguf",
        architecture=arch,
        size_bytes=size_bytes,
        sha256_fingerprint=_fast_fingerprint(path, size_bytes),
        tensor_count=int(tensor_count),
        license=None,
        license_tier="unknown",
    )


def inspect_model_file(path: str | Path) -> ModelInfo:
    """Auto-detect model format by extension and return metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".safetensors":
        return inspect_safetensors(p)
    if ext == ".gguf":
        return inspect_gguf(p)
    raise ValueError(f"Unsupported model extension '{ext}'. Expected .safetensors or .gguf")
