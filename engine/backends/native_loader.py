"""Assemble a pipeline from separate single-file parts (transformer + VAE + text encoder), no ComfyUI.

Handles the scaled-FP8 and NVFP4 weight layouts most shared checkpoints use. Weights stay FP8 in VRAM and are
expanded per layer while computing, so Z-Image Turbo and Wan 2.2 5B fit a 16 GB card.
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import json
from functools import lru_cache
from pathlib import Path
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.pipeline import lora_layer, wan_kind, wan_pair

try:  # optional maths library: the same INT8 layers and attention about 3x faster on NVIDIA cards
    import comfy_kitchen as kitchen
except Exception:  # not installed, or this PyTorch is too old for it
    kitchen = None
_quick = False  # set by quick_math while a video model runs its steps; reading the prompt stays exact

# arch -> (text encoder slot, tokenizer repo, tokenizer subfolder)
FAMILIES = {
    "sensenova": (None, "sensenova/SenseNova-U1.6-8B-MoT", "."),
    "z-image": ("qwen", "Tongyi-MAI/Z-Image-Turbo", "tokenizer"),
    "wan": ("umt5", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "tokenizer"),
    "minimax-h3": ("qwen", "Qwen/Qwen3-VL-32B-Instruct", "."),
}
_FP8 = {"F8_E4M3": "e4m3", "F8_E5M2": "e5m2"}
_FP8_MAX = 448.0
_SCALE_SUFFIXES = (".scale_weight", ".weight_scale")

_FLUX_VAE = dict(
    in_channels=3, out_channels=3, latent_channels=16, layers_per_block=2, norm_num_groups=32, sample_size=1024,
    block_out_channels=[128, 256, 512, 512], down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4, scaling_factor=0.3611, shift_factor=0.1159,
    use_quant_conv=False, use_post_quant_conv=False,
)
_WAN22_VAE = dict(
    base_dim=160, decoder_base_dim=256, z_dim=48, is_residual=True, in_channels=12, out_channels=12, patch_size=2,
    scale_factor_spatial=16, scale_factor_temporal=4, temperal_downsample=[False, True, True],
    latents_mean=[
        -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891,
        0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
        -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723,
        -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
    ],
    latents_std=[
        0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
        0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
        0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
        0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
    ],
)


class UnsupportedModelFile(RuntimeError):
    """The file is readable but MythicFrame cannot run it; the message says why."""


@lru_cache(maxsize=8)
def _rotation(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    with torch.inference_mode(False):
        block = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32) / 2
        full = block
        for _ in range(3):
            full = torch.kron(full, block)
        return full.to(device, dtype)


def rotate256(x: torch.Tensor) -> torch.Tensor:
    """Apply the "convrot" rotation to the last dimension in groups of 256. It is its own inverse.

    The matrix is the 4-fold Kronecker power of a symmetric 4x4 Hadamard block divided by 16, recovered by comparing
    an INT8 checkpoint with its uncompressed twin. One multiplication is about 30x faster than four small ones and
    rounds less.
    """
    return (x.reshape(-1, 256) @ _rotation(x.device, x.dtype)).reshape(x.shape)


class PackedLinear(nn.Module):
    """Linear layer whose weight stays 8-bit in VRAM. kind: "e4m3", "e5m2", "int8", "int8rot" or "gguf-<type>".

    Stored as uint8 so dtype probes never see FP8. LoRAs are added at run time, so they lose no precision.
    """

    _DTYPES = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2, "int8": torch.int8, "int8rot": torch.int8}

    def __init__(self, raw: torch.Tensor | None, kind: str, scale: torch.Tensor | None, bias: torch.Tensor | None = None):
        super().__init__()
        self.kind = kind
        self.register_buffer("raw", raw)
        self.register_buffer("scale", scale.float() if scale is not None else None)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.loras: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _apply(self, fn, recurse=True):
        # .to(dtype) must move the layer without touching the packed weight or its scale precision.
        super()._apply(fn, recurse)
        if self.scale is not None:
            self.scale = self.scale.float()
        self.loras = [(fn(a), fn(b)) for a, b in self.loras]
        return self

    def weight_float(self) -> torch.Tensor:
        if self.kind.startswith("gguf-"):
            from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor

            return dequantize_gguf_tensor(GGUFParameter(self.raw, quant_type=int(self.kind[5:]))).float() * self.scale
        weight = self.raw.view(self._DTYPES[self.kind]).float() * self.scale
        return rotate256(weight) if self.kind == "int8rot" else weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The scale is per row (or one for all), so it can multiply the output instead of the whole weight.
        # In place: on long clips one extra copy of the output is close to 2 GB.
        if _quick and x.is_cuda and self.kind in ("int8", "int8rot"):
            out = kitchen.int8_linear(x, self.raw.view(torch.int8), self.scale, out_dtype=x.dtype, convrot=self.kind == "int8rot")
        elif self.kind.startswith("gguf-"):
            out = F.linear(x, self.weight_float().to(x.dtype))
        else:
            rotated = rotate256(x) if self.kind == "int8rot" else x
            out = F.linear(rotated, self.raw.view(self._DTYPES[self.kind]).to(x.dtype))
            del rotated
            out.mul_(self.scale.reshape(-1).to(x.dtype))
        if self.bias is not None:
            out.add_(self.bias.to(x.dtype))
        for down, up in self.loras:
            out.view(-1, out.shape[-1]).addmm_(F.linear(x, down.to(x.dtype)).reshape(-1, down.shape[0]), up.to(x.dtype).T)
        return out


@contextmanager
def quick_math(module):
    """INT8 layers and, for long sequences, INT8 attention in a Diffusers transformer module. Without the library: no change."""
    # Sparse attention (kitchen.sol_attn, 20 %) was tried: 142 ms against 118 ms for this at 33,000 rows (5 s at 1280x704).
    global _quick
    if kitchen is None or not torch.cuda.is_available() or not kitchen.int8_attention_is_available(torch.device("cuda")):
        yield
        return
    exact = module.dispatch_attention_fn

    def dispatch(query, key, value, attn_mask=None, **kwargs):
        if attn_mask is not None or min(query.shape[1], key.shape[1]) < 2048:
            return exact(query, key, value, attn_mask=attn_mask, **kwargs)
        q, k, v = (t.transpose(1, 2).contiguous() for t in (query, key, value))
        return kitchen.int8_attention(q, k, v).transpose(1, 2)

    module.dispatch_attention_fn, _quick = dispatch, True
    try:
        yield
    finally:
        _quick = False
        module.dispatch_attention_fn = exact


def split_strength(ref: str) -> tuple[str, float]:
    """"C:/x.safetensors@0.8" -> ("C:/x.safetensors", 0.8)."""
    path, sep, strength = ref.rpartition("@")
    try:
        return (path, float(strength)) if sep else (ref, 1.0)
    except ValueError:
        return ref, 1.0


def read_lora(path: str, strength: float, bases: list[str], convert, device: str = "cuda") -> tuple[dict, dict]:
    """Read a LoRA into model names: ({weight key: (down, up)}, {parameter key: delta}).

    bases: layer names as the original checkpoint spells them; convert renames/splits rows exactly like the weights.
    Accepts lora_A/lora_B, lora_down/lora_up, kohya underscore names, alpha, and diff/diff_b full deltas.
    """
    sd = _load(path, device)
    by_flat = {b.replace(".", "_"): b for b in bases}
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for key, val in sd.items():
        layer = lora_layer(key)
        base = by_flat.get(layer[0]) if layer else None
        if base is not None:
            kind = layer[1]
            parts.setdefault(base, {})[kind] = val
    sd.clear()  # each layer is let go once converted, so a large LoRA is never on the card twice
    val = None
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    deltas: dict[str, torch.Tensor] = {}
    for base in list(parts):
        p = parts.pop(base)
        if "down" in p and "up" in p and p["down"].ndim == 2:
            rank = p["down"].shape[0]
            scale = strength * (float(p["alpha"]) / rank if "alpha" in p else 1.0)
            for key, up in convert({f"{base}.weight": p["up"].float() * scale}).items():
                pairs[key] = (p["down"].to(torch.bfloat16), up.to(torch.bfloat16))
        for kind, leaf in (("diff", "weight"), ("diff_b", "bias")):
            if kind in p:
                deltas.update({k: v.float() * strength for k, v in convert({f"{base}.{leaf}": p[kind]}).items()})
    if not pairs and not deltas:
        raise UnsupportedModelFile(f"{Path(path).name} does not match this model, so none of it was applied.")
    return pairs, deltas


@torch.no_grad()
def apply_lora(model: nn.Module, pairs: dict, deltas: dict) -> None:
    """Attach a read_lora() result. Packed layers get it at run time, ordinary weights are updated in place."""
    params = dict(model.named_parameters())
    for key, (down, up) in pairs.items():
        name = key.removesuffix(".weight")
        module = model.get_submodule(name)
        if up.shape[0] != getattr(module, "raw", getattr(module, "weight", up)).shape[0]:
            raise UnsupportedModelFile(f"LoRA was made for a different model size (layer {name}).")
        if isinstance(module, PackedLinear):
            module.loras.append((down, up))
        else:
            module.weight += (up.float() @ down.float()).to(module.weight)
    for key, delta in deltas.items():
        module = model.get_submodule(key.rpartition(".")[0]) if key not in params else None
        if key in params:
            params[key] += delta.reshape(params[key].shape).to(params[key])
        elif isinstance(module, PackedLinear) and key.endswith(".weight"):
            raw, kind, scale = _pack_fp8(module.weight_float() + delta)
            module.raw, module.kind, module.scale = raw, kind, scale


def read_header(path: str | Path) -> dict:
    with open(path, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    header.pop("__metadata__", None)
    return header


def check_supported(path: str | Path) -> dict:
    """Return the header, or raise with a readable reason when the weight format cannot be decoded."""
    header = read_header(path)
    if any(v["dtype"] in ("I8", "I4") for v in header.values()):
        raise UnsupportedModelFile(
            f"{Path(path).name} uses INT8/INT4 compressed weights, which MythicFrame cannot decode yet. "
            "Use the FP8, BF16 or FP16 version of this model."
        )
    return header


def _load(path: str | Path, device: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device=device) as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _place(model: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent), leaf, module)


def _assign(model: nn.Module, plain: dict, packed: dict, dtype: torch.dtype, device: str) -> nn.Module:
    """Fill a meta-device model. packed: weight key -> (uint8 weight, kind, scale). Fails on any gap."""
    keep32 = getattr(model, "_keep_in_fp32_modules", None) or []
    precise = getattr(model, "_skip_layerwise_casting_patterns", None) or []
    for key, (raw, kind, scale) in packed.items():
        name = key.removesuffix(".weight")
        if any(p in name for p in precise):  # small, precision-sensitive layers: expand them fully
            plain[key] = PackedLinear(raw, kind, scale).weight_float()
            continue
        want = tuple(model.get_submodule(name).weight.shape)
        if want != tuple(raw.shape):
            raise UnsupportedModelFile(f"Shape mismatch at {name}: file {tuple(raw.shape)}, model {want}")
        bias = plain.pop(f"{name}.bias", None)
        _place(model, name, PackedLinear(raw, kind, scale, bias.to(dtype) if bias is not None else None))
    plain = {
        k: v.to(torch.float32 if any(n in k.split(".") for n in keep32) else dtype) if v.is_floating_point() else v
        for k, v in plain.items()
    }
    missing, unexpected = model.load_state_dict(plain, strict=False, assign=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    empty = [n for n, p in model.named_parameters() if p.is_meta]
    if empty or unexpected:
        raise UnsupportedModelFile(
            f"File does not match {type(model).__name__}: {len(empty)} missing (e.g. {empty[:2]}), "
            f"{len(unexpected)} unexpected (e.g. {list(unexpected)[:2]})"
        )
    return model.to(device).eval().requires_grad_(False)


def _split_packed(path: str, device: str) -> tuple[dict, dict, str | None]:
    """Read a transformer file into (plain tensors, scales keyed by weight name, packed kind or None)."""
    header = check_supported(path)
    sd = {k.removeprefix("model.diffusion_model."): v for k, v in _load(path, device).items()}
    fp8 = {v["dtype"] for v in header.values()} & set(_FP8)
    if len(fp8) > 1:
        raise UnsupportedModelFile(f"{Path(path).name} mixes FP8 formats, which is not supported.")
    scales: dict[str, torch.Tensor] = {}
    for key in list(sd):
        if key.endswith(_SCALE_SUFFIXES):
            scales[key.rpartition(".")[0] + ".weight"] = sd.pop(key)
        elif key == "scaled_fp8" or key.endswith((".comfy_quant", ".input_scale", ".scale_input")):
            sd.pop(key)
    return sd, scales, _FP8[fp8.pop()] if fp8 else None


def _load_transformer(cls, config: dict, convert, path: str, dtype: torch.dtype, device: str, loras: list[str] = ()) -> nn.Module:
    from accelerate import init_empty_weights

    sd, scales, kind = _split_packed(path, device)
    bases = sorted({k.rpartition(".")[0] for k in sd})
    if kind is not None:
        for key, val in sd.items():
            if val.dtype == PackedLinear._DTYPES[kind]:
                rows = val.shape[0]
                scales[key] = scales.get(key, val.new_ones(1, dtype=torch.float32)).float().reshape(-1, 1).expand(rows, 1)
                sd[key] = val.view(torch.uint8)
    # Run the scales through the same renaming/splitting as the weights so each row keeps its scale.
    scales = convert({k: v for k, v in scales.items() if sd[k].dtype == torch.uint8})
    sd = convert(sd)
    with init_empty_weights():
        model = cls.from_config(config)
    packed = {k: (sd.pop(k).contiguous(), kind, s.contiguous()) for k, s in scales.items()}
    model = _assign(model, sd, packed, dtype, device)
    for ref in loras:
        apply_lora(model, *read_lora(*split_strength(ref), bases, convert, device))
    return model


def _pack_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, str, torch.Tensor]:
    weight = weight.float()
    scale = (weight.abs().amax(dim=1, keepdim=True) / _FP8_MAX).clamp(min=1e-12)
    return (weight / scale).to(torch.float8_e4m3fn).view(torch.uint8), "e4m3", scale


def _in_rows(scales: torch.Tensor) -> torch.Tensor:
    """NVFP4 block scales lie in the graphics card's own order: tiles of 128 rows by 4, whose four parts of 32 rows are interleaved."""
    rows, cols = scales.shape
    if rows % 128 or cols % 4:
        raise UnsupportedModelFile("This file has NVFP4 layers in a size that cannot be decoded yet.")
    tiles = scales.reshape(rows // 128, cols // 4, 32, 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape(rows, cols)


def _load_text_encoder(arch: str, path: str, dtype: torch.dtype, device: str) -> nn.Module:
    """Load the encoder one tensor at a time, re-packing linear weights to row-scaled FP8."""
    from accelerate import init_empty_weights
    from diffusers.quantizers.bfl.utils import dequantize_nvfp4
    import transformers as tf
    from engine.backends.weight_stream import WeightFile

    header = check_supported(path)
    if arch == "z-image":
        embed = header.get("model.embed_tokens.weight", {}).get("shape")
        if embed is None or embed[1] != 2560:
            raise UnsupportedModelFile(f"Z-Image needs the Qwen3 4B text encoder; {Path(path).name} is a different model.")
        config = tf.Qwen3Config(
            vocab_size=embed[0], hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
            num_key_value_heads=8, head_dim=128, max_position_embeddings=40960, rms_norm_eps=1e-6,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        cls, prefix, skip = tf.Qwen3Model, "model.", ("lm_head.",)
    elif arch == "qwen-image":
        if header.get("model.embed_tokens.weight", {}).get("shape") != [151936, 4096] or "model.visual.pos_embed.weight" not in header:
            raise UnsupportedModelFile(f"Qwen-Image 2.1 needs the Qwen3-VL 8B text encoder; {Path(path).name} is a different model.")
        config = tf.Qwen3VLConfig(
            text_config=dict(
                vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36, num_attention_heads=32,
                num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=262144,
                rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [24, 20, 20], "mrope_interleaved": True},
            ),
            vision_config=dict(out_hidden_size=4096),
        )
        cls, prefix, skip = tf.Qwen3VLModel, "model.", ("lm_head.",)
    else:
        embed = header.get("shared.weight", {}).get("shape")
        if embed != [256384, 4096]:
            raise UnsupportedModelFile(f"Wan needs the UMT5-XXL text encoder; {Path(path).name} is a different model.")
        config = tf.UMT5Config(
            vocab_size=256384, d_model=4096, d_kv=64, d_ff=10240, num_layers=24, num_heads=64,
            feed_forward_proj="gated-gelu", dense_act_fn="gelu_new", is_gated_act=True, tie_word_embeddings=False,
        )
        cls, prefix, skip = tf.UMT5EncoderModel, "", ("spiece_model",)

    with init_empty_weights():
        model = cls(config)
    plain: dict = {}
    packed: dict = {}
    f = WeightFile(path)  # not mapped: an 11 GB file in memory left Windows without any
    try:
        for key in header:
            if key.startswith(skip) or key.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale")):
                continue
            if key.endswith("scaled_fp8") or key.endswith((".scale_weight", ".scale_input")):
                continue
            val, base, name = f.read(key, device), key.rpartition(".")[0], key.removeprefix(prefix)
            if arch == "qwen-image" and not name.startswith("visual."):
                name = f"language_model.{name}"
            if f"{base}.weight_scale_2" in header and key.endswith(".weight"):
                # Shared checkpoints put the first element in the high nibble; Diffusers expects it in the low one.
                val = dequantize_nvfp4(((val & 0x0F) << 4) | (val >> 4), _in_rows(f.read(f"{base}.weight_scale", device).float()), f.read(f"{base}.weight_scale_2", device))
            elif header[key]["dtype"] in _FP8:
                scale_key = next((base + s for s in _SCALE_SUFFIXES if base + s in header), None)
                scale = f.read(scale_key, device).float().reshape(-1, 1) if scale_key else 1.0
                val = val.float() * scale
            is_linear = name.endswith(".weight") and isinstance(model.get_submodule(name.removesuffix(".weight")), nn.Linear)
            # T5 reads wo.weight.dtype in its forward pass, so that layer must stay a normal Linear.
            if is_linear and not name.endswith(".wo.weight") and not name.startswith("visual."):
                packed[name] = _pack_fp8(val)
            else:
                plain[name] = val.to(torch.float32 if ".wo." in name else dtype)  # T5 needs those exact; converting later holds them twice
        del val  # the word table alone is 2 GB
    finally:
        f.close()
    if arch == "wan":
        plain.setdefault("encoder.embed_tokens.weight", plain["shared.weight"])
    return _assign(model, plain, packed, dtype, device)


def _convert_wan22_vae(sd: dict) -> dict:
    """Wan 2.2 (and Qwen-Image 2.1, built the same way) nests its blocks (downsamples.B.downsamples.R); the shared middle/head keys follow Wan 2.1."""
    parts = {"residual.0": "norm1", "residual.2": "conv1", "residual.3": "norm2", "residual.6": "conv2", "shortcut": "conv_shortcut"}
    top = {
        "encoder.conv1": "encoder.conv_in", "decoder.conv1": "decoder.conv_in", "conv1": "quant_conv", "conv2": "post_quant_conv",
        "encoder.head.0": "encoder.norm_out", "encoder.head.2": "encoder.conv_out",
        "decoder.head.0": "decoder.norm_out", "decoder.head.2": "decoder.conv_out",
    }
    out = {}
    for key, val in sd.items():
        name, _, leaf = key.rpartition(".")
        side = name.split(".")[0]
        nested = re.fullmatch(r"(?:encoder|decoder)\.(down|up)samples\.(\d+)\.(?:down|up)samples\.(\d+)\.(.+)", name)
        middle = re.fullmatch(r"(?:encoder|decoder)\.middle\.(\d)\.(.+)", name)
        if nested:
            way, block, idx, rest = nested.groups()
            if rest in parts:
                name = f"{side}.{way}_blocks.{block}.resnets.{idx}.{parts[rest]}"
            else:
                name = f"{side}.{way}_blocks.{block}.{way}sampler.{rest}"
        elif middle:
            idx, rest = middle.groups()
            name = f"{side}.mid_block.attentions.0.{rest}" if idx == "1" else f"{side}.mid_block.resnets.{int(idx) // 2}.{parts[rest]}"
        else:
            name = top[name]
        out[f"{name}.{leaf}"] = val
    return out


def _load_vae(arch: str, path: str, device: str) -> nn.Module:
    from accelerate import init_empty_weights
    import diffusers
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    check_supported(path)
    sd = _load(path, device)
    if arch == "z-image":
        if sd.get("decoder.conv_in.weight", torch.empty(0, 0)).shape[1] != 16:
            raise UnsupportedModelFile(f"Z-Image needs the FLUX VAE (ae.safetensors); {Path(path).name} is a different VAE.")
        cls, config, sd = diffusers.AutoencoderKL, _FLUX_VAE, convert_ldm_vae_checkpoint(sd, _FLUX_VAE)
    elif arch == "qwen-image":
        if sd.get("decoder.conv1.weight", torch.empty(0, 0)).shape[1] != 64:
            raise UnsupportedModelFile(f"Qwen-Image 2.1 needs its own VAE; {Path(path).name} is a different VAE.")
        cls, config, sd = diffusers.AutoencoderKLQwenImage21, {}, {k: v.squeeze(2) if v.ndim == 5 else v for k, v in _convert_wan22_vae(sd).items()}  # one picture, no time
    else:
        ch = sd.get("decoder.conv1.weight", torch.empty(0, 0)).shape[1]
        if ch == 16:
            return diffusers.AutoencoderKLWan.from_single_file(path, torch_dtype=torch.bfloat16).to(device)
        if ch != 48:
            raise UnsupportedModelFile(f"Wan 2.2 5B needs the Wan 2.2 VAE; {Path(path).name} is a different VAE.")
        cls, config, sd = diffusers.AutoencoderKLWan, _WAN22_VAE, _convert_wan22_vae(sd)
    with init_empty_weights():
        model = cls.from_config(config)
    # ponytail: VAEs run in bf16; switch to fp32 if banding shows up in smooth gradients.
    return _assign(model, sd, {}, torch.bfloat16, device)


def _tokenizer(arch: str, data_dir: Path):
    """Tokenizer files only (a few MB), kept in the app's data folder after the first use."""
    from transformers import AutoTokenizer

    _, repo, sub = FAMILIES[arch]
    root = data_dir / "tokenizers" / arch
    local = root / sub
    if not (local / "tokenizer_config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(repo, allow_patterns=["tokenizer*.json", "vocab.json", "merges.txt"] if sub == "." else [f"{sub}/*"], local_dir=str(root))
    return AutoTokenizer.from_pretrained(str(local))


def _expand_wan_lora_pairs(loras: list[str]) -> list[str]:
    """Auto-pair -H-/-L-, -HN-/-LN-, and high_noise/low_noise Wan 2.2 LoRA twins in the same folder."""
    seen: dict[str, str] = {}
    ordered: list[str] = []

    def add_ref(ref: str) -> None:
        lp, _ = split_strength(ref)
        key = str(Path(lp)).lower()
        if key not in seen:
            seen[key] = ref
            ordered.append(ref)

    for ref in loras or []:
        add_ref(ref)
        lp, strength = split_strength(ref)
        p = Path(lp)
        if not p.is_file():
            continue
        stem = p.stem
        twin_stem = None
        for pat, rep in (
            (r"(^|[_-])hn($|[_-])", lambda m: f"{m[1]}{'LN' if 'HN' in m[0] else 'ln'}{m[2]}"),
            (r"(^|[_-])ln($|[_-])", lambda m: f"{m[1]}{'HN' if 'LN' in m[0] else 'hn'}{m[2]}"),
            (r"(^|[_-])h($|[_-])", lambda m: f"{m[1]}{'L' if 'H' in m[0] else 'l'}{m[2]}"),
            (r"(^|[_-])l($|[_-])", lambda m: f"{m[1]}{'H' if 'L' in m[0] else 'h'}{m[2]}"),
            (r"high([_-]?)noise", r"low\1noise"),
            (r"low([_-]?)noise", r"high\1noise"),
        ):
            cand = re.sub(pat, rep, stem, flags=re.I)
            if cand != stem:
                twin_stem = cand
                break
        if twin_stem:
            twin = p.with_name(f"{twin_stem}{p.suffix}")
            if twin.is_file():
                add_ref(f"{twin}@{strength}" if strength != 1.0 else str(twin))
    return ordered


def _lora_halves(path: str, pair: bool) -> list[bool]:
    """Which halves of a big Wan model this LoRA is for (False: high noise, True: low noise), from its name."""
    stem = Path(path).stem.lower()
    if re.search(r"(?:^|[_-])(?:hn|h)(?:$|[_-])|high[_-]?noise", stem):
        return [False]
    if not pair:
        return [False]
    return [True] if re.search(r"(?:^|[_-])(?:ln|l)(?:$|[_-])|low[_-]?noise", stem) else [False, True]


def _load_wan_half(path: str, channels: int, loras: list[str], device: str = "cuda") -> nn.Module:
    """One FP8 or GGUF file of a big Wan 2.2 (10 to 14 GB). Its blocks are streamed; only the half that is computing holds memory."""
    from accelerate import init_empty_weights
    import diffusers
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers as convert
    from engine.backends import weight_stream as ws
    from engine.backends.native_h3 import _check_filled, _fill

    with init_empty_weights():
        model = diffusers.WanTransformer3DModel(in_channels=channels, out_channels=16).eval().requires_grad_(False)
    exact = set(model._keep_in_fp32_modules)
    file = ws.WeightFile(path)
    lead = "model.diffusion_model." if any(k.startswith("model.diffusion_model.") for k in file.header) else ""
    extras = (*_SCALE_SUFFIXES, ".scale_input", ".input_scale", ".comfy_quant", "scaled_fp8")
    ours = [k for k in file.header if k.startswith(lead) and not k.endswith(extras)]
    names = convert({k: k for k in ours})  # model name -> name in the file
    blocks = [{n: k for n, k in names.items() if n.startswith(f"blocks.{i}.")} for i in range(len(model.blocks))]
    deltas: dict[str, torch.Tensor] = {}

    def packing(key: str) -> str | None:
        kind = file.header[key]["dtype"]
        return _FP8.get(kind) or (kind if kind.startswith("gguf-") else None)

    def read(f, wanted: dict[str, str], pack: bool) -> tuple[dict, dict]:
        plain, packed = {}, {}
        for name, key in wanted.items():
            val, kind = f.read(key, device), packing(key)
            if kind:
                base = key.removesuffix(".weight")
                scale = next((f.read(base + s, device).float() for s in _SCALE_SUFFIXES if base + s in f.header), torch.ones(1, device=device))
                if pack and name not in deltas:
                    packed[name] = (val.view(torch.uint8), kind, scale)
                    continue
                val = PackedLinear(val.view(torch.uint8), kind, scale).weight_float()
            if name in deltas:
                val = val.float() + deltas[name].reshape(val.shape)
            if pack and kind:
                packed[name] = _pack_fp8(val)
            else:
                plain[name] = val.to(torch.float32 if exact & set(name.split(".")) else torch.bfloat16)
        return plain, packed

    _fill(model, *read(file, {n: k for n, k in names.items() if not n.startswith("blocks.")}, False))
    model.rope.to(device)
    # Empty packed layers, so LoRAs can attach before the first run.
    meta = lambda shape: torch.empty(shape, dtype=torch.uint8, device="meta")
    for name, key in ((n, k) for b in blocks for n, k in b.items() if packing(k)):
        info, layer = file.header[key], name.removesuffix(".weight")
        if list(model.get_submodule(layer).weight.shape) != info["shape"]:
            raise UnsupportedModelFile(f"{Path(path).name} does not hold a Wan 14B model.")
        _place(model, layer, PackedLinear(meta(info.get("stored", info["shape"])), packing(key), meta([1]), meta([info["shape"][0]])))
    file.close()
    _check_filled(model, "blocks.")
    if any(n not in b for i, b in enumerate(blocks) for n in (f"blocks.{i}.{p}" for p, _ in model.blocks[i].named_parameters())):
        raise UnsupportedModelFile(f"{Path(path).name} does not hold a complete Wan 14B model.")
    bases = [k.removeprefix(lead).rpartition(".")[0] for k in ours]
    for ref in loras:
        pairs, changes = read_lora(*split_strength(ref), bases, convert, device)
        apply_lora(model, pairs, {k: v for k, v in changes.items() if not k.startswith("blocks.")})
        for k, v in changes.items():
            if k.startswith("blocks."):
                deltas[k] = deltas[k] + v if k in deltas else v
    feed = None

    def load(i: int) -> None:
        nonlocal feed
        if feed not in ws._OPEN_STREAMS:
            ws.close_streams()  # the other half
            feed = ws.BlockStream(ws.WeightFile(path), [f"{lead}blocks.{n}." for n in range(len(blocks))], repeat=True)
        feed.load(i)
        plain, packed = read(feed.f, blocks[i], True)
        _fill(model, plain, packed)
        for name, (_, kind, _) in packed.items():
            model.get_submodule(name.removesuffix(".weight")).kind = kind  # a full-weight LoRA repacks a layer as FP8

    def drop(block, _args, _out) -> None:
        for sub in block.modules():
            if isinstance(sub, PackedLinear):
                sub.raw = sub.scale = None
            for name, p in sub._parameters.items():
                if p is not None:
                    sub._parameters[name] = nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False)
        feed.done()

    for i, block in enumerate(model.blocks):
        block.register_forward_pre_hook(lambda *_, i=i: load(i))
        block.register_forward_hook(drop)
    return model


def _load_big_wan(model_path: str, vae_path: str, loras: list[str] = (), device: str = "cuda"):
    """Load a big Wan 2.2 (14B): a high and low noise pair, or one file that does both."""
    import diffusers

    high_path, low_path = wan_pair(model_path)
    files = [p for p in (high_path, low_path) if p]
    from_text = wan_kind(high_path) == "text"
    refs = [r for r in _expand_wan_lora_pairs(loras) if Path(split_strength(r)[0]).is_file()]
    halves = [
        _load_wan_half(path, 16 if from_text else 36, [r for r in refs if bool(n) in _lora_halves(split_strength(r)[0], low_path is not None)], device)
        for n, path in enumerate(files)
    ]
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    # Diffusers' own list applies the shift twice at the end, which wastes the last of 4 steps. These are the steps the fast models learned.
    even = scheduler.set_timesteps
    scheduler.set_timesteps = lambda count, device=None: even(sigmas=[1 - i / count for i in range(count)], device=device)
    return (diffusers.WanPipeline if from_text else diffusers.WanImageToVideoPipeline)(
        tokenizer=None,
        text_encoder=None,
        vae=_load_vae("wan", vae_path, device),
        scheduler=scheduler,
        transformer=halves[0],
        transformer_2=halves[1] if low_path else None,
        boundary_ratio=(0.875 if from_text else 0.9) if low_path else None,
        expand_timesteps=False,
    )


def load_pipeline(arch: str, model_path: str, vae_path: str, loras: list[str] = (), device: str = "cuda"):
    """Build the pipeline without its text encoder; encode_prompts() supplies the embeddings."""
    import diffusers
    from diffusers.loaders import single_file_utils as sfu

    if arch == "wan" and (model_path.lower().endswith(".gguf") or wan_kind(model_path)):
        return _load_big_wan(model_path, vae_path, loras, device)

    if arch == "z-image":
        # The cap_embedder/x_embedder defaults in Diffusers already describe Z-Image Turbo.
        transformer = _load_transformer(
            diffusers.ZImageTransformer2DModel, {}, sfu.convert_z_image_transformer_checkpoint_to_diffusers, model_path, torch.bfloat16, device, loras
        )
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
        return diffusers.ZImagePipeline(
            scheduler=scheduler, vae=_load_vae(arch, vae_path, device), text_encoder=None, tokenizer=None, transformer=transformer
        )

    config = dict(num_attention_heads=24, attention_head_dim=128, in_channels=48, out_channels=48, ffn_dim=14336, num_layers=30)
    transformer = _load_transformer(
        diffusers.WanTransformer3DModel, config, sfu.convert_wan_transformer_to_diffusers, model_path, torch.bfloat16, device, loras
    )
    scheduler = diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0)
    return diffusers.WanPipeline(
        tokenizer=None, text_encoder=None, vae=_load_vae(arch, vae_path, device), scheduler=scheduler,
        transformer=transformer, expand_timesteps=True,
    )


_find_wan_pair = wan_pair  # older name, still used by tests


_embeds: dict[tuple, dict] = {}  # ponytail: remembers the last prompt only; enough for seed batches


@torch.inference_mode()
def encode_prompts(pipe, arch: str, text_encoder_path: str, prompt: str, negative: str | None, data_dir: Path, device: str = "cuda") -> dict:
    """Return prompt embeddings. Call before load_pipeline (pipe=None) so encoder and transformer never share VRAM;
    a pipeline kept from an earlier job is parked in RAM meanwhile."""
    key = (arch, text_encoder_path, prompt, negative)
    if key in _embeds:
        return _embeds[key]
    tokenizer = _tokenizer(arch, data_dir)
    if pipe is not None:
        if getattr(pipe, "transformer", None) is not None:
            pipe.transformer.to("cpu")
        if getattr(pipe, "transformer_2", None) is not None:
            pipe.transformer_2.to("cpu")
        torch.cuda.empty_cache()
    encoder = _load_text_encoder(arch, text_encoder_path, torch.bfloat16, device)
    try:
        def run(text: str) -> torch.Tensor:
            if arch == "z-image":
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
            ids = tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = encoder(input_ids=ids.input_ids, attention_mask=ids.attention_mask, output_hidden_states=arch == "z-image")
            if arch == "z-image":
                return out.hidden_states[-2][0]
            emb = out.last_hidden_state[0]
            return F.pad(emb, (0, 0, 0, 512 - emb.shape[0]))[None]

        result = {"prompt_embeds": [run(prompt)] if arch == "z-image" else run(prompt)}
        if arch == "wan":
            result["negative_prompt_embeds"] = run(negative or "")
    finally:
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
        if pipe is not None and not hasattr(pipe, "_all_hooks") and getattr(pipe, "transformer", None) is not None:
            pipe.transformer.to(device)
    _embeds.clear()
    _embeds[key] = result
    return result
