"""LTX 2.5 distilled (video + sound) from the condensed INT8 single files, no ComfyUI.

Uses the same streaming as MiniMax H3 (see native_h3): the text encoder makes one pass from disk and transformer
blocks that do not fit in VRAM are read as they are needed.
"""

from __future__ import annotations

import gc
import io
import json
from pathlib import Path
import re
import subprocess

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.backends import native_loader
from engine.backends.native_h3 import _check_filled, _fill, _load_blocks, _read_layers, _stream, attach_lora
from engine.backends.native_loader import UnsupportedModelFile, quick_math, read_lora, split_strength
from engine.backends.weight_stream import WeightFile, cached_prompt

FPS = 24
STEPS = 8  # the distilled model is trained for exactly this schedule
_PREFIX = "model.diffusion_model."


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _bf16(plain: dict) -> dict:
    return {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in plain.items()}


def tokenizer_from(f: WeightFile, folder: Path):
    """The encoder file carries its own tokenizer, so nothing has to be downloaded."""
    from transformers import AutoTokenizer

    if not (folder / "tokenizer_config.json").is_file():
        folder.mkdir(parents=True, exist_ok=True)
        for key, name in (("tokenizer_json", "tokenizer.json"), ("hf_asset__tokenizer_config.json", "tokenizer_config.json")):
            (folder / name).write_bytes(f.read(key, "cpu").numpy().tobytes())
    return AutoTokenizer.from_pretrained(str(folder))


@torch.inference_mode()
def encode_prompt(encoder_path: str, transformer_path: str, prompt: str, tokenizer_dir: Path) -> tuple[torch.Tensor, ...]:
    """Prompt -> (video text tokens, audio text tokens, mask), i.e. what LTX's connectors hand to the transformer."""
    from accelerate import init_empty_weights
    from diffusers import LTX2TextConnectors
    import transformers as tf

    f = WeightFile(encoder_path)
    if "text_embedding_projection.video_aggregate_embed.weight" not in f.header or "gemma_config" not in f.metadata:
        raise UnsupportedModelFile(f"{Path(encoder_path).name} is not the LTX 2.5 text encoder (gemma4-12b-with-proj).")
    config = tf.Gemma4UnifiedConfig.from_dict(json.loads(f.metadata["gemma_config"])).text_config
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = tf.Gemma4UnifiedTextModel(config).eval()

    def rename(sd: dict) -> dict:
        return {k.removeprefix("model."): v for k, v in sd.items()}

    _fill(model, *_read_layers(f, ("model.embed_tokens.", "model.norm."), rename))
    buffers: set[str] = set()
    for i, layer in enumerate(model.layers):
        for name, buffer in list(layer.named_buffers()):  # layer_scalar is a buffer, so _fill does not see it
            value = f.read(f"model.layers.{i}.{name}")
            parent, _, leaf = name.rpartition(".")
            layer.get_submodule(parent)._buffers[leaf] = value.reshape(buffer.shape)
            buffers.add(f"model.layers.{i}.{name}")

    def fill(prefix: str) -> None:
        _fill(model, *_read_layers(f, prefix, lambda sd: rename({k: v for k, v in sd.items() if k not in buffers})))

    _stream(list(model.layers), f, [f"model.layers.{i}." for i in range(len(model.layers))], fill, repeat=False)
    for module in model.modules():  # rotary tables are built on the CPU
        for name, buffer in module._buffers.items():
            if buffer is not None and not buffer.is_meta:
                module._buffers[name] = buffer.to("cuda")

    tokenizer = tokenizer_from(f, tokenizer_dir)
    tokenizer.padding_side = "left"
    tokens = tokenizer(prompt.strip(), padding="max_length", max_length=1024, truncation=True, return_tensors="pt").to("cuda")
    states = model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, output_hidden_states=True, use_cache=False).hidden_states
    packed = torch.stack(states, dim=-1).flatten(2, 3).to(torch.bfloat16)
    del model, states
    _free()

    with init_empty_weights():
        connectors = LTX2TextConnectors(
            video_connector_num_attention_heads=32, video_connector_num_layers=8, video_gated_attn=True,
            audio_connector_num_attention_heads=32, audio_connector_attention_head_dim=64, audio_connector_num_layers=8,
            audio_gated_attn=True, causal_temporal_positioning=True, rope_type="split", per_modality_projections=True, proj_bias=True,
        ).eval()

    def rename_connector(sd: dict) -> dict:
        rules = (
            (_PREFIX, ""), ("video_embeddings_connector", "video_connector"), ("audio_embeddings_connector", "audio_connector"),
            ("transformer_1d_blocks", "transformer_blocks"), ("q_norm", "norm_q"), ("k_norm", "norm_k"),
            ("text_embedding_projection.", ""), ("_aggregate_embed", "_text_proj_in"),
        )
        out = {}
        for key, val in sd.items():
            for old, new in rules:
                key = key.replace(old, new)
            out[key] = val
        return out

    _fill(connectors, *_read_layers(f, "text_embedding_projection.", rename_connector))
    f.close()
    t = WeightFile(transformer_path)
    _fill(connectors, *_read_layers(t, (_PREFIX + "video_embeddings_connector.", _PREFIX + "audio_embeddings_connector."), rename_connector))
    t.close()
    _check_filled(connectors, "-")
    result = tuple(x.clone() for x in connectors(packed, tokens.attention_mask, padding_side="left"))
    del connectors, packed
    _free()
    return result


class _Connected(nn.Module):
    """Stands in for the connectors inside the pipeline: the prompt is already encoded."""

    def __init__(self, result: tuple[torch.Tensor, ...]):
        super().__init__()
        self.result = result

    def forward(self, *_args, **_kwargs):
        return self.result


def _convert(sd: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_ltx2_transformer_to_diffusers

    return {k.replace("prompt_adaln_single.", "prompt_adaln."): v for k, v in convert_ltx2_transformer_to_diffusers(sd).items()}


def load_transformer(path: str, loras: list[str], num_tokens: int, free_mib: int) -> nn.Module:
    from accelerate import init_empty_weights
    import diffusers

    f = WeightFile(path)
    with init_empty_weights():
        model = diffusers.LTX2VideoTransformer3DModel(
            gated_attn=True, audio_gated_attn=True, cross_attn_mod=True, audio_cross_attn_mod=True, use_prompt_embeddings=False,
            rope_type="split", ff_bias=False, audio_ff_bias=True, use_keyframes_abs_pos_embedding=True,
        ).eval()

    def fill(prefix) -> None:
        plain, packed = _read_layers(f, prefix, _convert)
        _fill(model, _bf16(plain), packed)

    skip = (_PREFIX + "transformer_blocks.", _PREFIX + "video_embeddings_connector.", _PREFIX + "audio_embeddings_connector.")
    fill(tuple(sorted({k for k in f.header if not k.startswith(skip)})))
    _check_filled(model, "transformer_blocks.")

    first = _PREFIX + "transformer_blocks.0."
    kind = f.kind(first + "attn1.to_q")
    if kind is None:
        raise UnsupportedModelFile(f"{Path(path).name} is not a compressed INT8 LTX 2.5 file.")
    block_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in f.header.items() if k.startswith(first))
    lora_bytes = sum(Path(split_strength(r)[0]).stat().st_size for r in loras)
    room = free_mib * 2**20 - torch.cuda.memory_allocated() - (1.8 * 2**30 + num_tokens * 220_000 + lora_bytes + 2 * block_bytes)
    resident = max(0, min(len(model.transformer_blocks), int(room // block_bytes)))
    prefixes = [f"{_PREFIX}transformer_blocks.{i}." for i in range(len(model.transformer_blocks))]
    _load_blocks(model, f, prefixes, resident, kind, _convert, fill)
    bases = sorted({k.removeprefix(_PREFIX).rpartition(".")[0] for k in f.header if k.endswith(".weight")})
    for ref in loras:
        attach_lora(model, *read_lora(*split_strength(ref), bases, _convert))
    return model


class _WindowAttention:
    """Neighbourhood attention for the video decoder with ordinary PyTorch attention.

    Every position sees a fixed window around it, shifted inward at the borders. Working in tiles whose keys cover all
    windows of the tile gives the same result as NATTEN or FlexAttention without needing either.
    """

    tile = (6, 8, 8)

    @staticmethod
    def _axis(size: int, kernel: int, tile: int, device) -> list[tuple[int, int, int, int, torch.Tensor]]:
        kernel = min(kernel, size)
        start = (torch.arange(size, device=device) - kernel // 2).clamp(0, size - kernel)
        out = []
        for a in range(0, size, tile):
            b = min(size, a + tile)
            lo, hi = int(start[a]), int(start[b - 1]) + kernel
            keys = torch.arange(lo, hi, device=device)[None]
            first = start[a:b, None]
            out.append((a, b, lo, hi, (keys >= first) & (keys < first + kernel)))
        return out

    def __call__(self, attn, hidden_states: torch.Tensor, block_mask=None) -> torch.Tensor:
        shape = hidden_states.shape
        query, key, value = attn.project_qkv(hidden_states)
        if native_loader.kitchen is not None:
            out = native_loader.kitchen.na3d(query.contiguous(), key.contiguous(), value.contiguous(), list(attn.kernel_size), None, 1.0)
            return attn.to_out[0](out.flatten(-2))
        out = torch.empty_like(value)
        axes = [self._axis(n, k, t, value.device) for n, k, t in zip(shape[1:4], attn.kernel_size, self.tile)]
        for t0, t1, kt0, kt1, mt in axes[0]:
            for h0, h1, kh0, kh1, mh in axes[1]:
                for w0, w1, kw0, kw1, mw in axes[2]:
                    mask = (mt[:, None, None, :, None, None] & mh[None, :, None, None, :, None] & mw[None, None, :, None, None, :])
                    mask = mask.flatten(0, 2).flatten(1, 3)
                    q = query[:, t0:t1, h0:h1, w0:w1]
                    k, v = (x[:, kt0:kt1, kh0:kh1, kw0:kw1].flatten(1, 3).transpose(1, 2) for x in (key, value))
                    # scale=1: the query is already scaled in project_qkv.
                    res = F.scaled_dot_product_attention(q.flatten(1, 3).transpose(1, 2), k, v, attn_mask=mask, scale=1.0)
                    out[:, t0:t1, h0:h1, w0:w1] = res.transpose(1, 2).reshape(q.shape)
        return attn.to_out[0](out.flatten(-2))


def _convert_decoder(sd: dict) -> dict:
    out = {}
    for key, val in sd.items():
        if key == "decoder.type_emb":
            continue
        for old, new in (
            (r"\.attn\.proj\.", ".attn.to_out.0."), ("q_norm", "norm_q"), ("k_norm", "norm_k"), (r"t_embedder\.mlp\.0", "t_embedder.timestep_embedder.linear_1"),
            (r"t_embedder\.mlp\.2", "t_embedder.timestep_embedder.linear_2"), (r"^per_channel_statistics\.mean-of-means", "latents_mean"),
            (r"^per_channel_statistics\.std-of-means", "latents_std"),
        ):
            key = re.sub(old, new, key)
        if ".attn.qkv." in key:
            for name, part in zip("qkv", val.chunk(3, dim=0)):
                out[key.replace(".qkv.", f".to_{name}.")] = part.clone()
        else:
            out[key] = val
    return out


def _load_small(model: nn.Module, f: WeightFile, keys: list[str], convert, dtype: torch.dtype) -> nn.Module:
    """For the VAEs and vocoder: small enough to read whole. Buffers included, names must match exactly."""
    f.preload(keys)
    sd = convert({k: f.read(k).clone() for k in keys})
    f._loaded = None
    model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True)
    return model.to("cuda").eval().requires_grad_(False)


def load_decoder(path: str) -> nn.Module:
    from accelerate import init_empty_weights
    import diffusers

    f = WeightFile(path)
    if not any(k.startswith("decoder.diff_blocks.") for k in f.header):
        raise UnsupportedModelFile(f"{Path(path).name} is not the LTX 2.5 video VAE.")
    with init_empty_weights():
        model = diffusers.LTX2VideoDiffusionDecoderModel()
    model = _load_small(model, f, [k for k in f.header if not k.startswith("encoder.")], _convert_decoder, torch.bfloat16)
    f.close()
    for module in model.modules():
        if hasattr(module, "project_qkv"):
            module.processor = _WindowAttention()
    return model


def load_encoder(path: str) -> nn.Module:
    """Image encoder and latent statistics; the pipeline also reads its geometry."""
    from accelerate import init_empty_weights
    import diffusers
    from diffusers.loaders.single_file_utils import convert_ltx2_vae_to_diffusers

    f = WeightFile(path)
    with init_empty_weights():
        model = diffusers.AutoencoderKLLTX2Video(  # Diffusers would derive 64x/16x from the block count, which is wrong for LTX 2.5
            block_out_channels=(256, 512, 1024, 1024), layers_per_block=(4, 6, 4, 2, 2), spatial_compression_ratio=32, temporal_compression_ratio=8,
        )
    model.decoder = nn.Module()
    model = _load_small(model, f, [k for k in f.header if not k.startswith("decoder.")], convert_ltx2_vae_to_diffusers, torch.bfloat16)
    f.close()
    return model


def load_audio(path: str) -> tuple[nn.Module, nn.Module]:
    from accelerate import init_empty_weights
    import diffusers
    from diffusers.loaders.single_file_utils import convert_ltx2_audio_vae_to_diffusers
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    def rename_vocoder(sd: dict) -> dict:
        rules = (("vocoder.", "", 1), ("conv_pre", "conv_in"), ("conv_post", "conv_out"), ("act_post", "act_out"), ("resblocks", "resnets"),
                 (".ups.", ".upsamplers."), ("downsample.lowpass.", "downsample."))
        out = {}
        for key, val in sd.items():
            for rule in rules:
                key = key.replace(*rule)
            out[key] = val
        return out

    f = WeightFile(path)
    if not any(k.startswith("vocoder.") for k in f.header):
        raise UnsupportedModelFile(f"{Path(path).name} is not the LTX 2.5 audio VAE.")
    with init_empty_weights():
        vae, vocoder = diffusers.AutoencoderKLLTX2Audio(), LTX2VocoderWithBWE()
    vae = _load_small(vae, f, [k for k in f.header if k.startswith("audio_vae.")], convert_ltx2_audio_vae_to_diffusers, torch.float32)
    vocoder = _load_small(vocoder, f, [k for k in f.header if k.startswith("vocoder.")], rename_vocoder, torch.float32)
    f.close()
    return vae, vocoder


def _camera_compress(image):
    """LTX was trained on start images taken from compressed video, so give it one (H.264, CRF 18)."""
    from PIL import Image

    raw = io.BytesIO()
    image.save(raw, "PNG")
    base = ["ffmpeg", "-v", "error", "-i", "pipe:0"]
    video = subprocess.run([*base, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-f", "matroska", "pipe:1"], input=raw.getvalue(), capture_output=True, timeout=30)
    frame = subprocess.run([*base, "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"], input=video.stdout, capture_output=True, timeout=30)
    return Image.open(io.BytesIO(frame.stdout)).convert("RGB") if frame.returncode == 0 and frame.stdout else image


@torch.inference_mode()
def generate(
    *, model_path: str, video_vae: str, audio_vae: str, text_encoder: str, loras: list[str], tokenizer_dir: Path, prompt: str,
    width: int, height: int, num_frames: int, seed: int, image=None, free_mib: int, progress_cb=None, cache_dir: Path | None = None,
) -> dict:
    """Returns the same dictionary as native_h3.generate."""
    import diffusers
    from diffusers.models.transformers import transformer_ltx2
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES

    tick = progress_cb or (lambda _p: None)
    num_frames = max(2, round((num_frames - 1) / 8)) * 8 + 1  # the VAE works in groups of 8 frames plus one
    parts = ["ltx", *WeightFile.identity(text_encoder), *WeightFile.identity(model_path), prompt.strip()]
    encoded = cached_prompt(
        cache_dir, parts, lambda: dict(zip(("video", "audio", "mask"), encode_prompt(text_encoder, model_path, prompt, tokenizer_dir)))
    )
    connected = (encoded["video"], encoded["audio"], encoded["mask"])
    tick(0.25)
    vae = load_encoder(video_vae)
    audio, vocoder = load_audio(audio_vae)
    vocoder.to("cpu")
    tokens = (width // 32) * (height // 32) * ((num_frames - 1) // 8 + 1)
    transformer = load_transformer(model_path, loras, tokens, free_mib)
    tick(0.35)
    cls = diffusers.LTX2ImageToVideoPipeline if image is not None else diffusers.LTX2Pipeline
    pipe = cls(
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False, shift=1.0), vae=vae, audio_vae=audio,
        text_encoder=None, tokenizer=None, connectors=_Connected(connected), transformer=transformer, vocoder=vocoder,
    )

    def step(_pipe, i, _t, kwargs):
        tick(min(0.85, 0.35 + 0.5 * (i + 1) / STEPS))
        return kwargs

    dummy, mask = torch.zeros(1, 1024, 1, device="cuda", dtype=torch.bfloat16), torch.ones(1, 1024, device="cuda", dtype=torch.long)
    extra = {"image": _camera_compress(image), "image_crf": 0} if image is not None else {}
    try:
        with quick_math(transformer_ltx2):
            latents, audio_latents = pipe(
                prompt_embeds=dummy, prompt_attention_mask=mask, width=width, height=height, num_frames=num_frames, frame_rate=float(FPS),
                num_inference_steps=STEPS, sigmas=DISTILLED_SIGMA_VALUES, guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0,
                audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0,
                generator=torch.Generator("cuda").manual_seed(seed), output_type="latent", return_dict=False, callback_on_step_end=step, **extra,
            )
    finally:
        transformer._mf_file.close()
        resident = transformer._mf_resident
        del pipe, transformer, vae
        _free()

    sound = vocoder.to("cuda")(audio.decode(audio_latents.float(), return_dict=False)[0])[0].float().cpu()
    rate = vocoder.config.output_sampling_rate
    del audio, vocoder
    _free()
    tick(0.9)
    decoder = load_decoder(video_vae)
    if num_frames * width * height > 25_000_000:  # above 25 frames at 1280x704 one piece gets too tight in 16 GB
        decoder.enable_tiling(
            tile_sample_min_height=512, tile_sample_min_width=704, tile_sample_min_num_frames=40,
            tile_sample_stride_height=448, tile_sample_stride_width=576, tile_sample_stride_num_frames=32,
        )
    video = decoder.decode(latents.to(torch.bfloat16), generator=torch.Generator("cuda").manual_seed(seed), return_dict=False)[0]
    frames = ((video[0].float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).cpu().numpy()
    del decoder, video
    _free()
    return {"frames": frames, "audio": sound, "sampling_rate": rate, "resident_blocks": resident}
