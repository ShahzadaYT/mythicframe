"""MiniMax H3 (video + sound) from the condensed INT8 single files, no ComfyUI.

The transformer (19.5 GB) and text encoder (27 GB) are larger than a 16 GB card and most PCs' RAM, so their blocks are
read from disk as they are needed. As many transformer blocks as fit stay in VRAM; the text encoder makes one pass.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
import torch.nn as nn

from engine.backends.native_loader import PackedLinear, UnsupportedModelFile, apply_lora, quick_math, read_lora, split_strength
from engine.prompt_compiler import H3_START_PHOTO_LINE, end_photo_line
from engine.backends.weight_stream import BlockStream, WeightFile, cached_prompt

FPS = 24

def _read_layers(f: WeightFile, prefix: str | tuple[str, ...], convert) -> tuple[dict, dict]:
    """Read every tensor below prefix: (plain tensors, {weight key: (raw, kind, scale)}), renamed by convert."""
    plain, raws, scales, kind = {}, {}, {}, None
    single = f._loaded is None
    if single:
        f.preload(f.keys(prefix))
    for key in f.keys(prefix):
        if key.endswith((".comfy_quant", ".weight_scale")):
            continue
        base, _, leaf = key.rpartition(".")
        layer_kind = f.kind(base) if leaf == "weight" else None
        if layer_kind is None:
            plain[key] = f.read(key).clone()  # aligned memory: the card rounds differently on odd addresses
        else:
            kind = layer_kind
            raws[key] = f.read(key).view(torch.uint8)
            scales[key] = f.read(f"{base}.weight_scale").clone().float().reshape(-1, 1).expand(raws[key].shape[0], 1)
    if single:
        f._loaded = None
    raws, scales = convert(raws), convert(scales)
    return convert(plain), {k: (v, kind, scales[k]) for k, v in raws.items()}


def _fill(model: nn.Module, plain: dict, packed: dict, dtype: torch.dtype = torch.bfloat16) -> None:
    """Put tensors into a (meta) model. Reuses PackedLinear shells so attached LoRAs survive streaming."""
    for key, (raw, kind, scale) in packed.items():
        name = key.removesuffix(".weight")
        module = model.get_submodule(name)
        if not isinstance(module, PackedLinear):
            if tuple(module.weight.shape) != tuple(raw.shape):
                raise UnsupportedModelFile(f"Shape mismatch at {name}: file {tuple(raw.shape)}, model {tuple(module.weight.shape)}")
            parent, _, leaf = name.rpartition(".")
            shell = PackedLinear(None, kind, None)
            setattr(model.get_submodule(parent), leaf, shell)
            module = shell
        module.raw, module.scale = raw, scale.contiguous()
    for key, val in plain.items():
        parent, _, leaf = key.rpartition(".")
        module = model.get_submodule(parent)
        if isinstance(module, PackedLinear):
            module.bias = nn.Parameter(val.to(dtype), requires_grad=False)
            continue
        if leaf not in module._parameters or tuple(module._parameters[leaf].shape) != tuple(val.shape):
            raise UnsupportedModelFile(f"This file does not match the expected model at {key}.")
        keep = val.dtype if val.dtype in (torch.float32, torch.bfloat16) else dtype
        module._parameters[leaf] = nn.Parameter(val.to(keep), requires_grad=False)


def _add_shells(model: nn.Module, f: WeightFile, prefix: str, kind: str, convert) -> None:
    """Swap in empty packed layers for a streamed block, so LoRAs can attach before its first load."""
    bases = [k.removesuffix(".comfy_quant") for k in f.header if k.startswith(prefix) and k.endswith(".comfy_quant")]
    for key in convert({f"{b}.weight": torch.empty(6, 1) for b in bases}):
        parent, _, leaf = key.removesuffix(".weight").rpartition(".")
        setattr(model.get_submodule(parent), leaf, PackedLinear(None, kind, None))


def _stream(modules: list[nn.Module], f: WeightFile, prefixes: list[str], fill, *, repeat: bool) -> None:
    """Load each block just before it runs and drop it right after; the following ones are fetched meanwhile."""
    feed = BlockStream(f, prefixes, repeat=repeat)

    def drop(mod, _args, output):
        for sub in mod.modules():
            if isinstance(sub, PackedLinear):
                sub.raw = sub.scale = None
            for name, p in sub._parameters.items():
                if p is not None:
                    sub._parameters[name] = nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False)
        feed.done()
        return output

    for i, (module, prefix) in enumerate(zip(modules, prefixes)):

        def load(*_, i=i, prefix=prefix) -> None:
            feed.load(i)
            fill(prefix)

        module.register_forward_pre_hook(load)
        module.register_forward_hook(drop)


def _load_blocks(model: nn.Module, f: WeightFile, prefixes: list[str], resident: int, kind: str, convert, fill) -> None:
    """The first blocks stay on the card, the rest are streamed."""
    if resident:
        feed = BlockStream(f, prefixes[:resident])
        for i, prefix in enumerate(prefixes[:resident]):
            feed.load(i)
            fill(prefix)
            f._loaded = None
            for sub in model.transformer_blocks[i].modules():
                if isinstance(sub, PackedLinear):
                    sub.raw = sub.raw.clone()  # a view would keep the whole chunk, including parts that were split into copies
        feed.close()  # its buffers would count as used memory when the streamed blocks are shared out
    for prefix in prefixes[resident:]:
        _add_shells(model, f, prefix, kind, convert)
    if resident < len(prefixes):
        _stream(list(model.transformer_blocks)[resident:], f, prefixes[resident:], fill, repeat=True)
    model._mf_file, model._mf_resident = f, resident


def _check_filled(model: nn.Module, streamed: str) -> None:
    empty = [n for n, p in model.named_parameters() if p.is_meta and not n.startswith(streamed)]
    if empty:
        raise UnsupportedModelFile(f"{len(empty)} weights are missing from the file (e.g. {empty[:2]}).")


@torch.inference_mode()
def encode_prompt(path: str, tokenizer, prompt: str, images: list) -> dict:
    """Prompt (and optional start and end photos) -> the hidden state after layer 50 of Qwen3-VL 32B, plus row tags."""
    from accelerate import init_empty_weights
    import transformers as tf
    from transformers.integrations import sdpa_attention

    f = WeightFile(path)
    if f.header.get("model.embed_tokens.weight", {}).get("shape") != [151936, 5120]:
        raise UnsupportedModelFile(f"MiniMax H3 needs the Qwen3-VL 32B text encoder; {Path(path).name} is a different model.")
    config = tf.Qwen3VLConfig(
        text_config=dict(
            vocab_size=151936, hidden_size=5120, intermediate_size=25600, num_hidden_layers=50, num_attention_heads=64,
            num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=262144,
            rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [24, 20, 20], "mrope_interleaved": True},
        ),
        vision_config=dict(out_hidden_size=5120),
    )
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = tf.Qwen3VLModel(config).eval()
    model.language_model.norm = nn.Identity()  # H3 conditions on the un-normalized layer 50 output

    def rename(sd: dict) -> dict:
        return {("language_" + k if k.startswith("model.") else k): v for k, v in sd.items()}

    # "model.layers.0.x" -> "language_model.layers.0.x"
    _fill(model, *_read_layers(f, "model.embed_tokens.", rename))
    if images:
        _fill(model, *_read_layers(f, "visual.", rename))
    model.language_model.rotary_emb.to("cuda")
    model.visual.rotary_pos_emb.to("cuda") if hasattr(model.visual, "rotary_pos_emb") else None
    layers = list(model.language_model.layers)
    _stream(layers, f, [f"model.layers.{i}." for i in range(len(layers))], lambda p: _fill(model, *_read_layers(f, p, rename)), repeat=False)

    ids: list[int] = []
    tags: list[int] = []
    extra: dict = {}
    if images:
        processor = tf.Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        )
        vision = processor(images=images, return_tensors="pt")
        extra = {
            "pixel_values": vision["pixel_values"].to("cuda", torch.bfloat16),
            "image_grid_thw": vision["image_grid_thw"].to("cuda"),
        }
        for i, grid in enumerate(vision["image_grid_thw"]):
            label = tokenizer(f"<Picture {i + 1}>: ", add_special_tokens=False)["input_ids"]
            block = tokenizer.convert_tokens_to_ids(["<|vision_start|>"] + ["<|image_pad|>"] * (int(grid.prod()) // 4) + ["<|vision_end|>"])
            ids, tags = ids + label + block, tags + [1] * len(label) + [0] * len(block)
    text = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids, tags = ids + text, tags + [1] * len(text)
    input_ids = torch.tensor([ids], device="cuda")
    if images:
        extra["mm_token_type_ids"] = (input_ids == config.image_token_id).long()
    # PyTorch on Windows has no flash attention, and with shared heads its fallback builds the whole
    # table: 5.5 GB for four photos. Repeated heads use the memory-saving kernel instead (about 0.1 GB).
    shared_heads = sdpa_attention.use_gqa_in_sdpa
    if not torch.backends.cuda.is_flash_attention_available():
        sdpa_attention.use_gqa_in_sdpa = lambda *_: False
    try:
        out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, **extra)
        return {"prompt_embeds": out.last_hidden_state.clone(), "text_token_tags": torch.tensor(tags)}
    finally:
        sdpa_attention.use_gqa_in_sdpa = shared_heads
        f.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()


class _TimestepTable(nn.Module):
    """Condensed H3 files replace the timestep MLP with a table over t in [0, 1]; read it with linear interpolation."""

    def __init__(self, table: torch.Tensor):
        super().__init__()
        self.register_buffer("table", table.float())

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        pos = t.float().clamp(0, 1) * (self.table.shape[0] - 1)
        low = pos.floor().long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.table[low], self.table[low + 1], (pos - low).unsqueeze(-1))


class _PassThrough(nn.Module):
    def __init__(self):
        super().__init__()
        self.dtype_probe = nn.Parameter(torch.zeros(1, device="cuda"), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _block_modulation(self, temb):
    # The table already contains the activation, so the SiLU of the full model must not run again.
    return self.linear(temb.to(self.linear.weight.dtype)).view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


def _sliced(forward, size: int = 8192):
    """Feed-forward layers treat every position on its own, so long clips can pass in slices and need far less memory."""

    def run(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if x.shape[1] <= size:
            return forward(x, *args, **kwargs)
        return torch.cat([forward(part, *args, **kwargs) for part in x.split(size, dim=1)], dim=1)

    return run


def _final_modulation(self, hidden_states, temb, timestep_indices):
    shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
    return self.norm(hidden_states) * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


def _convert(sd: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers

    return convert_minimax_h3_transformer_checkpoint_to_diffusers(sd, None)


def load_transformer(path: str, loras: list[str], num_tokens: int, free_mib: int) -> nn.Module:
    """num_tokens sizes the working memory; whatever VRAM is left holds resident blocks."""
    from accelerate import init_empty_weights
    import diffusers

    f = WeightFile(path)
    if "adaln_t_table" not in f.header:
        raise UnsupportedModelFile(f"{Path(path).name} is not a condensed (pruned) MiniMax H3 file.")
    with init_empty_weights():
        model = diffusers.MiniMaxH3Transformer3DModel(time_embed_dim=f.header["adaln_t_table"]["shape"][1]).eval()
    for block in model.transformer_blocks:
        block.adaln_proj.forward = _block_modulation.__get__(block.adaln_proj)
        block.ff.forward = _sliced(block.ff.forward)
    model.norm_out.forward = _final_modulation.__get__(model.norm_out)
    model.time_proj = _TimestepTable(f.read("adaln_t_table"))
    model.time_embedder = _PassThrough()
    model.rope.to("cuda")

    for prefix in sorted({k.split(".")[0] + "." for k in f.header} - {"blocks.", "adaln_t_table.", "rope."}):
        plain, packed = _read_layers(f, prefix, _convert)
        for key, val in plain.items():  # Singularity shortened four weights but not their biases; a layer needs one type
            bias = plain.get(key.removesuffix("weight") + "bias")
            if bias is not None and bias.dtype == torch.float32:
                plain[key] = val.float()
        _fill(model, plain, packed)
    _check_filled(model, "transformer_blocks.")

    block_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in f.header.items() if k.startswith("blocks.0."))
    lora_bytes = sum(Path(split_strength(r)[0]).stat().st_size for r in loras)
    working = 2.2 * 2**30 + num_tokens * 230_000 + lora_bytes + 3 * block_bytes  # more blocks are on their way
    # free_mib was measured before the shared parts above were loaded.
    room = free_mib * 2**20 - torch.cuda.memory_allocated() - working
    resident = max(0, min(len(model.transformer_blocks), int(room // block_bytes)))
    kind = f.kind("blocks.0.attn.out_proj")
    if kind is None:
        raise UnsupportedModelFile(f"{Path(path).name} is not a compressed INT8 MiniMax H3 file.")
    prefixes = [f"blocks.{i}." for i in range(len(model.transformer_blocks))]
    _load_blocks(model, f, prefixes, resident, kind, _convert, lambda p: _fill(model, *_read_layers(f, p, _convert)))

    bases = sorted({k.rpartition(".")[0] for k in f.header if k.endswith(".weight")})
    for ref in loras:
        pairs, deltas = read_lora(*split_strength(ref), bases, _convert)
        attach_lora(model, pairs, deltas)
    return model


def attach_lora(model: nn.Module, pairs: dict, deltas: dict) -> None:
    """Streamed blocks have empty weights between runs, so only their packed layers can take a LoRA."""
    # ponytail: LoRA parts for the timing projections of H3 blocks are skipped; they do not fit the condensed table.
    usable = {k: v for k, v in pairs.items() if isinstance(model.get_submodule(k.removesuffix(".weight")), PackedLinear)}
    rest = {k: v for k, v in pairs.items() if k not in usable and not k.startswith("transformer_blocks.")}
    if not usable:
        raise UnsupportedModelFile("This LoRA has no layers MiniMax H3 can use.")
    for key, (_, up) in usable.items():
        module = model.get_submodule(key.removesuffix(".weight"))
        module.loras.append(usable[key])
    apply_lora(model, {k: v for k, v in rest.items() if "adaln" not in k and "norm_out" not in k}, {})


def _convert_vae(sd: dict) -> dict:
    out = {}
    for key, val in sd.items():
        if key in ("decoder.mask_token", "latents_mean", "latents_std"):
            continue
        for old, new in (
            ("decoder.x_embedder.", "decoder.proj_in."), ("encoder.down.", "encoder.down_blocks."), (".block.", ".resnets."),
            (".downsample.", ".downsamplers.0."), (".nin_shortcut.", ".conv_shortcut."), (".attn.to_out.", ".attn.to_out.0."),
            (".ff.w2.", ".ff.net.2."),
        ):
            key = key.replace(old, new)
        if ".attn.to_qkv." in key:
            # The VAE stores [q k v] per attention head (32 heads of 64), unlike the transformer's stacked q; k; v.
            for name, part in zip(("to_q", "to_k", "to_v"), val.unflatten(0, (32, 3, 64)).unbind(1)):
                out[key.replace("to_qkv", name)] = part.flatten(0, 1).contiguous()
        elif ".ff.w1." in key:
            gate, value = val.chunk(2, dim=0)
            out[key.replace(".ff.w1.", ".ff.net.0.proj.")] = torch.cat([value, gate], dim=0)
        else:
            out[key] = val
    return out


def load_video_vae(path: str, half: str, free_mib: int = 16000) -> nn.Module:
    """half: "encoder" (start frame) or "decoder" (final video). Only that half is read, to leave VRAM for the work."""
    from accelerate import init_empty_weights
    import diffusers

    f = WeightFile(path)
    calibration = json.loads(f.metadata.get("minimax_h3_video_vae", "{}"))
    if "decoder.x_embedder.weight" not in f.header or "latents_mean" not in calibration:
        raise UnsupportedModelFile(f"{Path(path).name} is not the MiniMax H3 video VAE.")
    with init_empty_weights():
        model = diffusers.AutoencoderKLMiniMaxH3().eval()
    setattr(model, "decoder" if half == "encoder" else "encoder", nn.Module())
    plain, packed = _read_layers(f, (half + ".", "quant_conv.", "post_quant_conv."), _convert_vae)
    # Expanding the weights once is faster than on every call, but takes three times their size while loading.
    if free_mib * 2**20 > 3 * sum(v[0].numel() for v in packed.values()) + 3 * 2**30:
        plain |= {k: PackedLinear(*v).weight_float().to(torch.bfloat16) for k, v in packed.items()}
        packed = {}
    for key, val in plain.items():
        if ".attn.to_" in key or ".ff.net." in key:
            plain[key] = val.to(torch.bfloat16)
    _fill(model, plain, packed, dtype=torch.float32)
    f.close()
    _check_filled(model, "-")
    model.register_to_config(**{k: calibration[k] for k in ("latents_mean", "latents_std")})
    return model.to("cuda")


def load_audio_vae(path: str) -> nn.Module:
    import diffusers

    f = WeightFile(path)
    model = diffusers.AutoencoderKLMiniMaxH3Audio().eval()
    for module in model.modules():
        if hasattr(module, "weight_g"):
            nn.utils.remove_weight_norm(module)  # the file stores the merged weights
    model.load_state_dict({k: f.read(k, "cpu") for k in f.header if not k.startswith("latents_")})
    model.register_to_config(**{k: f.read(k, "cpu").flatten().tolist() for k in ("latents_mean", "latents_std")})
    f.close()
    return model.to("cuda").requires_grad_(False)


def _run(blocks, components: dict, **inputs):
    pipe = blocks.init_pipeline()
    # Diffusers refuses clips under 5 s, the length H3 was trained on. Shorter ones work and are handy as tests.
    pipe.__class__ = type("ShortClipPipeline", (type(pipe),), {"min_duration": 0.0})
    pipe.update_components(**components)
    return pipe(**inputs)


@torch.inference_mode()
def generate(
    *, model_path: str, video_vae: str, audio_vae: str, text_encoder: str, loras: list[str], tokenizer, prompt: str,
    width: int, height: int, num_frames: int, steps: int, seed: int, image=None, end_image=None, references: list | None = None, free_mib: int, progress_cb=None, cache_dir: Path | None = None,
    video_shift: float = 12.0,
) -> dict:
    """Returns {"frames": (N, H, W, 3) floats, "audio": (2, samples) tensor, "sampling_rate": int, "resident_blocks": int}."""
    from diffusers import MiniMaxH3Scheduler
    from diffusers.models.transformers import transformer_minimax_h3
    from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as h3

    tick = progress_cb or (lambda _p: None)
    num_frames = max(1, round((num_frames - 5) / 17)) * 17 + 5  # the VAE decodes 17n + 5 frames
    anchors = tuple(name for name, photo in (("first", image), ("last", end_image)) if photo is not None)
    images = [photo for photo in (image, end_image) if photo is not None] or list(references or [])
    if end_image is not None:
        body = prompt.removeprefix(H3_START_PHOTO_LINE).lstrip()  # only one line may tie photos to the timeline
        prompt = end_photo_line(len(images), num_frames / FPS) + "\n\n" + body
    parts = ["h3", *WeightFile.identity(text_encoder), prompt, *(x for photo in images for x in (photo.tobytes(), photo.size))]
    cond = cached_prompt(cache_dir, parts, lambda: encode_prompt(text_encoder, tokenizer, prompt, images))
    cond["text_token_tags"] = cond["text_token_tags"].cpu()
    tick(0.25)
    if images:
        vae = load_video_vae(video_vae, "encoder")
        state = _run(h3.MiniMaxH3KeyframeVaeEncoderStep(), {"vae": vae}, keyframes=images)
        cond |= {"condition_latents": state.get("condition_latents"), "keyframe_anchors": anchors}
        if references:
            from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference

            del cond["keyframe_anchors"]
            cond |= {"normalized_references": [MiniMaxH3ImageReference(image=x) for x in images], "audio_condition_latents": []}
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    video_tokens = (width // 32) * (height // 32) * ((num_frames - 5) // 17 * 5 + 2)
    tokens = video_tokens + len(cond["text_token_tags"]) + sum((w // 32) * (h // 32) for w, h in (photo.size for photo in references or []))
    transformer = load_transformer(model_path, loras, tokens, free_mib)
    tick(0.35)
    done = 0

    def count(*_):
        nonlocal done
        done += 1
        tick(min(0.85, 0.35 + 0.5 * done / steps))

    transformer.register_forward_hook(count)
    blocks = h3.MiniMaxH3Ref2VACoreDenoiseStep() if references else h3.MiniMaxH3FL2VACoreDenoiseStep() if images else h3.MiniMaxH3CoreDenoiseStep()
    try:
        with quick_math(transformer_minimax_h3):
            state = _run(
                blocks,
                {
                    "transformer_ref" if references else "transformer": transformer,
                    "scheduler": MiniMaxH3Scheduler(shift=video_shift),
                    "audio_scheduler": MiniMaxH3Scheduler(shift=3.0),
                },
                **cond, width=width, height=height, num_frames=num_frames, num_inference_steps=steps + 1,  # it counts grid points, not steps
                generator=torch.Generator("cpu").manual_seed(seed),
            )
    finally:
        transformer._mf_file.close()
        resident = transformer._mf_resident
        del transformer
        gc.collect()
        torch.cuda.empty_cache()
    latents, audio_latents = state.get("latents"), state.get("audio_latents")

    video = _run(h3.MiniMaxH3VideoDecodeStep(), {"vae": load_video_vae(video_vae, "decoder", free_mib)}, latents=latents, output_type="np").get("videos")
    gc.collect()
    torch.cuda.empty_cache()
    tick(0.95)
    sound = _run(h3.MiniMaxH3AudioDecodeStep(), {"audio_vae": load_audio_vae(audio_vae)}, audio_latents=audio_latents)
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "frames": video[0], "audio": sound.get("audio")[0].cpu(), "sampling_rate": sound.get("sampling_rate"),
        "resident_blocks": resident,
    }
