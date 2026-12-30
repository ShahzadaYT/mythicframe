"""MiniMax H3 (video + sound) from the condensed INT8 single files, no ComfyUI.

The transformer (19.5 GB) and text encoder (27 GB) are larger than a 16 GB card and most PCs' RAM, so their blocks are
read from disk as they are needed. As many transformer blocks as fit stay in VRAM; the text encoder makes one pass.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from engine.backends.native_loader import PackedLinear, UnsupportedModelFile, apply_lora, kitchen, quick_math, read_lora, split_strength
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
            raw = f.read(key).view(torch.uint8)
            raws[key] = raw if raw.data_ptr() % 64 == 0 else raw.clone()  # the fast INT8 maths stops with an error on odd addresses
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
    # Some H3 mixes keep one of a layer's weight and bias in 32 bit and the other in 16; a layer needs one type.
    wide = {k.rpartition(".")[0] for k, v in plain.items() if v.dtype == torch.float32 and k.endswith((".weight", ".bias"))}
    for key, val in plain.items():
        parent, _, leaf = key.rpartition(".")
        module = model.get_submodule(parent)
        if isinstance(module, PackedLinear):
            module.bias = nn.Parameter(val.to(dtype), requires_grad=False)
            continue
        if leaf not in module._parameters or tuple(module._parameters[leaf].shape) != tuple(val.shape):
            raise UnsupportedModelFile(f"This file does not match the expected model at {key}.")
        keep = torch.float32 if val.dtype == torch.float32 or (parent in wide and leaf in ("weight", "bias")) else val.dtype if val.dtype == torch.bfloat16 else dtype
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
def encode_prompt(path: str, tokenizer, prompt: str, images: list, clip=None) -> dict:
    """Prompt (and an optional clip, (N, H, W, 3) bytes at 24 fps, and start and end photos) -> the hidden state after layer 50 of Qwen3-VL 32B, plus row tags."""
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
    if images or clip is not None:
        _fill(model, *_read_layers(f, "visual.", rename))
    model.language_model.rotary_emb.to("cuda")
    model.visual.rotary_pos_emb.to("cuda") if hasattr(model.visual, "rotary_pos_emb") else None
    layers = list(model.language_model.layers)
    _stream(layers, f, [f"model.layers.{i}." for i in range(len(layers))], lambda p: _fill(model, *_read_layers(f, p, rename)), repeat=False)

    ids: list[int] = []
    tags: list[int] = []
    extra: dict = {}
    if clip is not None:
        seen = clip[::FPS // 2]  # the model reads a clip at 2 pictures a second, in pairs
        seen = np.concatenate([seen, seen[-1:]]) if len(seen) % 2 else seen
        video = tf.Qwen3VLVideoProcessor(size={"shortest_edge": 4096, "longest_edge": 25165824})(
            videos=[seen], do_sample_frames=False, return_tensors="pt",
        )
        grid = video["video_grid_thw"]
        extra |= {"pixel_values_videos": video["pixel_values_videos"].to("cuda", torch.bfloat16), "video_grid_thw": grid.to("cuda")}
        ids = tokenizer("<Video 1>: ", add_special_tokens=False)["input_ids"]
        tags = [1] * len(ids)
        block = tokenizer.convert_tokens_to_ids(["<|vision_start|>"] + ["<|video_pad|>"] * (int(grid[0, 1] * grid[0, 2]) // 4) + ["<|vision_end|>"])
        for pair in range(int(grid[0, 0])):
            label = tokenizer(f"<{pair + 0.25:.1f} seconds>", add_special_tokens=False)["input_ids"]
            ids, tags = ids + label + block, tags + [1] * len(label) + [0] * len(block)
    if images:
        processor = tf.Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        )
        vision = processor(images=images, return_tensors="pt")
        extra |= {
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
    if extra:
        extra["mm_token_type_ids"] = (input_ids == config.image_token_id).long() + 2 * (input_ids == config.video_token_id).long()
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


def _last(make):
    """Remember the answer for the last tensor: every block of a step asks for the same ones."""
    seen: list = [None, None]

    def get(x):
        if seen[0] is not x:
            seen[:] = x, make(x)
        return seen[1]

    return get


@_last
def _runs(rows: torch.Tensor) -> list[tuple[int, int, int]]:
    """(start, end, value) of equal neighbours. Text, sound and picture lie in long runs, so one row can serve thousands of positions."""
    values, counts = torch.unique_consecutive(rows, return_counts=True)
    ends = counts.cumsum(0).tolist()
    return list(zip([0, *ends], ends, values.tolist()))


@_last
def _turns(rotary: tuple) -> torch.Tensor:
    cos, sin = (x[:, : x.shape[-1] // 2] for x in rotary)
    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)[None, :, None]


def _quick_block(self, x, temb, rows, rotary, attention_mask=None):
    """The Diffusers block with its small steps joined: the same sums, 226 ms instead of 268 for 5 s at 1280x704."""
    from diffusers.models.transformers import transformer_minimax_h3 as h3

    runs, attn = _runs(rows), self.attn
    shift, scale, gate, shift2, scale2, gate2 = self.adaln_proj(temb)

    def prepare(norm, x, scale, shift):
        out, weight = torch.empty_like(x), norm.weight.to(x.dtype)
        for a, b, i in runs:
            out[:, a:b] = kitchen.rms_adaln(
                x[:, a:b],
                (weight * (1 + scale[i]) - 1).to(x.dtype)[None, None],
                shift[i].to(x.dtype)[None, None],
                norm.eps,
            )
        return out

    def add(x, more, gate):
        for a, b, i in runs:
            x[:, a:b].addcmul_(more[:, a:b], gate[i].to(x.dtype))
        return x

    y = prepare(self.norm1, x, scale, shift)
    q, k, v = (layer(y).unflatten(-1, (-1, attn.head_dim)) for layer in (attn.to_q, attn.to_k, attn.to_v))
    q, k = kitchen.rms_rope_split_half(q, k, _turns(rotary), attn.norm_q.weight.to(q.dtype), attn.norm_k.weight.to(q.dtype), attn.norm_q.eps, rotary[0].shape[-1])
    y = attn.to_out[0](h3.dispatch_attention_fn(q, k, v).flatten(2))
    del q, k, v
    x = add(x, y, gate)
    return add(x, self.ff(prepare(self.norm2, x, scale2, shift2)), gate2)


def _final_modulation(self, hidden_states, temb, timestep_indices):
    shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
    return (self.norm(hidden_states) * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)).to(hidden_states.dtype)


def _convert(sd: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_minimax_h3_transformer_checkpoint_to_diffusers

    return convert_minimax_h3_transformer_checkpoint_to_diffusers(sd, None)


def count_frames(wanted: int) -> int:
    """The nearest length the VAE decodes: 17n + 5 frames."""
    return max(1, round((wanted - 5) / 17)) * 17 + 5


SOUND_RATE = 32000
CARRIED = 22  # frames a continuing shot takes over from the shot before: 7 latent frames, so both clips are cut into the same groups


def hold_start(blocks, scheduler, audio_scheduler, before: torch.Tensor, sound: torch.Tensor | None, width: int, height: int, num_frames: int, seed: int) -> dict:
    """A shot that goes on from the one before: its first latents are the end of that shot, marked as finished and never changed.

    before: (1, 24, 7, height/16, width/16); sound: (2, channels, latents) or None. Returns the pipeline inputs with those latents in place."""
    make = torch.Generator().manual_seed(seed)
    latents = torch.randn((1, before.shape[1], (num_frames - 5) // 17 * 5 + 2, height // 16, width // 16), generator=make)
    latents[:, :, : before.shape[2]] = before
    rows = torch.arange(before.shape[2] * (width // 32) * (height // 32))
    inputs, sound_rows = {"latents": latents}, rows[:0]
    if sound is not None:
        total = round(num_frames / FPS * 40)  # 40 sound latents a second
        audio = torch.randn((2, sound.shape[1], total), generator=make)
        audio[..., : sound.shape[2]] = sound
        inputs["audio_latents"] = audio
        sound_rows = torch.cat([torch.arange(sound.shape[2]) + total * n for n in range(2)])  # left channel first, then right

    def keep(steps, held):
        change = steps.step

        def step(model_output, timestep, sample, **kwargs):
            out = change(model_output, timestep, sample, **kwargs)[0].clone()
            at = held.to(out.device)
            out[at] = sample[at]
            return (out,)

        steps.step = step

    keep(scheduler, rows)
    keep(audio_scheduler, sound_rows)
    plan = blocks.sub_blocks["set_timesteps"]
    build = plan.build_row_timesteps

    def finished_rows(video_indices, audio_indices, num_condition_video_rows, num_condition_audio_rows, *rest):
        times, index = build(video_indices, audio_indices, num_condition_video_rows, num_condition_audio_rows, *rest)
        per_row = times[index]
        at = video_indices.cpu()[num_condition_video_rows:][rows]
        per_row[at] = per_row[at].clamp(min=0.999)  # the level H3 was trained to keep given frames at
        per_row[audio_indices.cpu()[num_condition_audio_rows:][sound_rows]] = 1.0
        return torch.unique(per_row, sorted=True, return_inverse=True)

    plan.build_row_timesteps = finished_rows
    return inputs


def match_colour(frames, before):
    """The new shot without the frames it carried over. H3 draws its first new frames about 5 of 255 darker than the ones it was given; that step is taken out.

    ponytail: compares the average of 4 frames on each side, at most 10 of 255; a real change of light at the join is evened out by that much too."""
    import numpy as np

    new = frames[len(before) :]
    step = before[-4:].reshape(-1, 3).mean(0) / 255 - new[:4].reshape(-1, 3).mean(0)
    return np.clip(new + np.clip(step, -10 / 255, 10 / 255), 0, 1).astype(frames.dtype)


def fit_size(width: int, height: int, num_frames: int, free_mib: int, clips: int = 1) -> tuple[int, int]:
    """A long clip that does not fit on the card is made smaller, in the same shape; it is enlarged afterwards.

    4 GB is what the model needs whatever the length, and each token takes about 230 kB (see load_transformer). clips: 2 when it also looks at a clip of that size."""
    most = max(12_000, (free_mib - 3900) * 2**20 / 230_000) / ((count_frames(num_frames) - 5) // 17 * 5 + 2) / clips
    k = min(1.0, (most / ((width // 32) * (height // 32))) ** 0.5)
    return (width, height) if k == 1.0 else (max(8, int(width * k) // 32) * 32, max(8, int(height * k) // 32) * 32)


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
        if kitchen is not None and torch.cuda.is_available():
            block.forward = _quick_block.__get__(block)
    model.norm_out.forward = _final_modulation.__get__(model.norm_out)
    model.time_proj = _TimestepTable(f.read("adaln_t_table"))
    model.time_embedder = _PassThrough()
    model.rope.to("cuda")

    for prefix in sorted({k.split(".")[0] + "." for k in f.header} - {"blocks.", "adaln_t_table.", "rope."}):
        _fill(model, *_read_layers(f, prefix, _convert))
    _check_filled(model, "transformer_blocks.")

    block_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in f.header.items() if k.startswith("blocks.0."))
    lora_bytes = sum(Path(split_strength(r)[0]).stat().st_size for r in loras)
    # ponytail: about 2 GiB more than it uses (measured 1.1 GiB + 169 kB a token). 10 blocks on the card instead of 3 were not faster (3.8 and 3.6 s a step), so it stays careful.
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
    rest = {k: v for k, v in pairs.items() if k not in usable and not k.startswith("transformer_blocks.") and "adaln" not in k and "norm_out" not in k}
    if not usable and not rest:
        raise UnsupportedModelFile("This LoRA has no layers MiniMax H3 can use.")
    for key, (_, up) in usable.items():
        module = model.get_submodule(key.removesuffix(".weight"))
        module.loras.append(usable[key])
    apply_lora(model, rest, {})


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


def _quick_vae_block(self, x, rotary_emb=None):
    """The Diffusers block of the picture decoder with its small steps joined."""
    from torch.nn.functional import rms_norm

    attn, half = self.attn, torch.bfloat16
    y = rms_norm(x.float(), x.shape[-1:], self.norm1.weight.float(), self.norm1.eps).to(half)
    q, k, v = (layer(y).unflatten(2, (attn.heads, -1)) for layer in (attn.to_q, attn.to_k, attn.to_v))
    even = torch.ones(q.shape[-1], dtype=half, device=q.device)  # these two norms have no weights of their own
    q, k = kitchen.rms_rope_split_half(q, k, _vae_turns(rotary_emb), even, even, attn.norm_q.eps, rotary_emb[0].shape[-1])
    y = nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
    x = torch.addcmul(x.float(), attn.to_out[0](y.transpose(1, 2).flatten(2)).float(), self.scale1.float())
    y = rms_norm(x, x.shape[-1:], self.norm2.weight.float(), self.norm2.eps).to(half)
    return x.addcmul_(self.ff(y).float(), self.scale2.float())


@_last
def _vae_turns(rotary: tuple) -> torch.Tensor:
    cos, sin = (x[..., : x.shape[-1] // 2].float() for x in rotary)
    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)


def _decode_clip(self, z: torch.Tensor, together: int = 14) -> torch.Tensor:
    """Same tiles and seams as Diffusers, but several tiles in one go."""
    r = self.spatial_compression_ratio
    ys, hs, over_y = self._split_tiles(z.shape[-2] * r, self.tile_sample_min_height, self.tile_sample_min_overlap_height)
    xs, ws, over_x = self._split_tiles(z.shape[-1] * r, self.tile_sample_min_width, self.tile_sample_min_overlap_width)
    tiles = torch.cat([z[..., y // r : (y + h) // r, x // r : (x + w) // r] for y, h in zip(ys, hs) for x, w in zip(xs, ws)])
    out = [t for part in tiles.split(together) for t in self.decoder(self.post_quant_conv(part)).split(1)]
    return self._stitch_tiles([out[i : i + len(xs)] for i in range(0, len(out), len(xs))], over_y, over_x)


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
    # The INT8 maths of the library is faster still: 15 s instead of 24 for 5 s at 1280x704, 58 dB from the exact picture.
    quick = half == "decoder" and packed and kitchen is not None and torch.cuda.is_available()
    if quick:
        model._decode_clip = _decode_clip.__get__(model)
        for block in model.decoder.transformer_blocks:
            block.forward = _quick_vae_block.__get__(block)
    if not quick and free_mib * 2**20 > 3 * sum(v[0].numel() for v in packed.values()) + 3 * 2**30:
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


def decode_video(vae: nn.Module, latents: torch.Tensor) -> np.ndarray:
    """(frames, height, width, 3) floats from 0 to 1."""
    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3
    from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as h3

    with quick_math(autoencoder_kl_minimax_h3):
        return _run(h3.MiniMaxH3VideoDecodeStep(), {"vae": vae}, latents=latents, output_type="np").get("videos")[0]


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
def redraw_faces(
    frames, audio_latents: torch.Tensor, cond: dict, *, finder: str, photo, model_path: str, video_vae: str, loras: list[str], seed: int,
    free_mib: int, strength: float = 0.6, steps: int = 6, largest: float = 160, most: int = 2, clip=None,
) -> list[dict]:
    """Draw small faces of a finished clip again in close-up, with the same words, sound and photos.

    Every 32x32 pixels are one token, so a face needs about 160 pixels before eyes and teeth hold together. The close-up starts
    from the clip itself with some noise (strength), so the movement and the lips stay; its first frame is cut from the full-size photo.
    clip: the clip a person was put into; then only that person is drawn again, following the same close-up of the clip.
    """
    from diffusers import MiniMaxH3Scheduler
    from diffusers.models.transformers import transformer_minimax_h3
    from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as h3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from engine.backends import face_fix

    class Halfway(MiniMaxH3Scheduler):
        """Starts at the noise level the close-up was given instead of at pure noise."""

        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None):
            start = strength / (self.shift - (self.shift - 1) * strength)
            base = torch.linspace(start, 0.0, num_inference_steps, dtype=torch.float64)
            grid = (self.shift * base / (1 + (self.shift - 1) * base)).float()
            self.sigmas, self.timesteps = grid.to(device), (1.0 - grid[:-1]).to(device)
            self.num_inference_steps, self._step_index, self._begin_index = len(grid) - 1, None, None

    class Finished(Halfway):
        """The sound is done: the model hears it, nothing changes it."""

        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None):
            self.timesteps = torch.ones(num_inference_steps - 1, device=device)

        def step(self, model_output, timestep, sample, **_):
            return (sample,)

    height, width = frames.shape[1:3]
    pictures = torch.from_numpy(frames).permute(0, 3, 1, 2)
    model = face_fix.load_finder(finder)
    people = face_fix.follow([face_fix.find_faces(model, f.cuda().float()) for f in pictures])
    del model
    if clip is not None:  # the new person is where the two clips differ most
        def changed(person) -> float:
            at = range(0, len(clip), 12)
            return float(np.mean([(face_fix.cut(pictures[i].float(), person[i]) - face_fix.cut(torch.from_numpy(clip[i]).permute(2, 0, 1) / 255, person[i])).abs().mean() for i in at]))

        people = sorted(people, key=changed)[-1:]
    windows = [p for p in people if float(p[:, 2].median()) < largest][:most]
    if not windows:
        return []

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    vae = load_video_vae(video_vae, "encoder")
    jobs = []
    for window in windows:
        close = torch.stack([(face_fix.cut(f.cuda().float(), w) * 255).round().byte() for f, w in zip(pictures, window)], 1)[None]
        extra = dict(cond)
        if clip is not None:
            acted = torch.stack([(face_fix.cut(torch.from_numpy(f).cuda().permute(2, 0, 1) / 255, w) * 255).round().byte() for f, w in zip(clip, window)], 1)[None]
            extra["condition_latents"] = [encode_vae_condition(vae, acted, mean, std), *cond["condition_latents"][1:]]
        if "keyframe_anchors" in cond:
            source = pictures[0].cuda().float()
            place = window[0]
            if photo is not None:
                source = torch.from_numpy(np.array(photo.convert("RGB"))).cuda().permute(2, 0, 1).float() / 255
                k = min(source.shape[2] / width, source.shape[1] / height)
                place = place * k + torch.tensor([(source.shape[2] - width * k) / 2, (source.shape[1] - height * k) / 2, 0.0])
            first = (face_fix.cut(source, place) * 255).round().byte()[None, :, None]
            extra |= {"keyframe_anchors": ("first",), "condition_latents": [encode_vae_condition(vae, first, mean, std)]}
        jobs.append((window, encode_vae_condition(vae, close, mean, std), extra))
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    references = "normalized_references" in cond
    tokens = (face_fix.SIZE // 32) ** 2 * jobs[0][1].shape[2] * (1 if clip is None else 2) + len(cond["text_token_tags"])
    transformer = load_transformer(model_path, loras, tokens + (4096 if references else 0), free_mib)
    blocks = h3.MiniMaxH3Ref2VACoreDenoiseStep if references else h3.MiniMaxH3FL2VACoreDenoiseStep if "keyframe_anchors" in cond else h3.MiniMaxH3CoreDenoiseStep
    done = []
    try:
        with quick_math(transformer_minimax_h3):
            for window, clean, extra in jobs:
                noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed + 1))
                state = _run(
                    blocks(),
                    {
                        "transformer_ref" if references else "transformer": transformer,
                        "scheduler": Halfway(shift=12.0), "audio_scheduler": Finished(shift=3.0),
                    },
                    **extra, width=face_fix.SIZE, height=face_fix.SIZE, num_frames=len(frames), num_inference_steps=steps + 1,
                    latents=(1 - strength) * clean + strength * noise, audio_latents=audio_latents,
                    generator=torch.Generator("cpu").manual_seed(seed),
                )
                done.append(state.get("latents"))
    finally:
        transformer._mf_file.close()
        del transformer
        gc.collect()
        torch.cuda.empty_cache()
    vae = load_video_vae(video_vae, "decoder", free_mib)
    out = []
    for window, latents in zip(windows, done):
        new = decode_video(vae, latents)
        out.append({"frames": torch.from_numpy((new * 255).round().astype("uint8")).permute(0, 3, 1, 2), "windows": window, "strength": 1.0})
    return out


@torch.inference_mode()
def generate(
    *, model_path: str, video_vae: str, audio_vae: str, text_encoder: str, loras: list[str], tokenizer, prompt: str,
    width: int, height: int, num_frames: int, steps: int, seed: int, image=None, end_image=None, references: list | None = None, free_mib: int, progress_cb=None, cache_dir: Path | None = None,
    video_shift: float = 12.0, face_finder: str | None = None, largest_face: float = 160, start_photo=None, clip=None, before=None,
) -> dict:
    """Returns {"frames": (N, H, W, 3) floats, "audio": (2, samples) tensor, "sampling_rate": int, "resident_blocks": int}.
    face_finder: a face_yolov8*.pt file; small faces are then drawn again in close-up and returned as "faces" for face_fix.paste_all.
    start_photo: the start photo in full size, for those close-ups.
    clip: (num_frames, height, width, 3) bytes at 24 fps, <Video 1> in the prompt; needs references too.
    before: (frames, sound), the last CARRIED frames of the shot before as bytes and its (2, samples) sound at SOUND_RATE or None. The new shot goes on from there;
    those frames are not returned again."""
    from diffusers import MiniMaxH3Scheduler
    from diffusers.models.transformers import transformer_minimax_h3
    from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as h3

    tick = progress_cb or (lambda _p: None)
    num_frames = count_frames(num_frames + (CARRIED if before is not None else 0))
    anchors = tuple(name for name, photo in (("first", image), ("last", end_image)) if photo is not None)
    images = [photo for photo in (image, end_image) if photo is not None] or list(references or [])
    if end_image is not None:
        body = prompt.removeprefix(H3_START_PHOTO_LINE).lstrip()  # only one line may tie photos to the timeline
        prompt = end_photo_line(len(images), num_frames / FPS) + "\n\n" + body
    parts = ["h3", *WeightFile.identity(text_encoder), prompt, *(x for photo in images for x in (photo.tobytes(), photo.size))]
    if clip is not None:
        parts += [clip.tobytes(), clip.shape]
    cond = cached_prompt(cache_dir, parts, lambda: encode_prompt(text_encoder, tokenizer, prompt, images, clip))
    cond["text_token_tags"] = cond["text_token_tags"].cpu()
    tick(0.25)
    if images:
        vae = load_video_vae(video_vae, "encoder")
        state = _run(h3.MiniMaxH3KeyframeVaeEncoderStep(), {"vae": vae}, keyframes=images)
        cond |= {"condition_latents": state.get("condition_latents"), "keyframe_anchors": anchors}
        if references:
            from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference, MiniMaxH3VideoReference
            from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

            del cond["keyframe_anchors"]
            cond |= {"normalized_references": [MiniMaxH3ImageReference(image=x) for x in images], "audio_condition_latents": []}
        if clip is not None:  # in the order of the prompt: first the clip, then the photos
            pixels = torch.from_numpy(clip).permute(3, 0, 1, 2)[None].to("cuda")
            cond["condition_latents"] = [encode_vae_condition(vae, pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), *cond["condition_latents"]]
            cond["normalized_references"] = [MiniMaxH3VideoReference(frames=clip), *cond["normalized_references"]]
            del pixels
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    if before is not None:
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

        vae = load_video_vae(video_vae, "encoder")
        held = encode_vae_condition(vae, torch.from_numpy(before[0]).permute(3, 0, 1, 2)[None].to("cuda"), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        del vae
        held_sound = None
        if before[1] is not None:
            vae = load_audio_vae(audio_vae)
            mean, std = (torch.tensor(x).view(1, -1, 1) for x in (vae.config.latents_mean, vae.config.latents_std))
            held_sound = ((vae.encode(before[1][:, None].to("cuda"), return_dict=False)[0].mode().float().cpu() - mean) / std)[..., : CARRIED * 40 // FPS]
            del vae
        gc.collect()
        torch.cuda.empty_cache()

    video_tokens = (width // 32) * (height // 32) * ((num_frames - 5) // 17 * 5 + 2)
    tokens = video_tokens * (1 if clip is None else 2) + len(cond["text_token_tags"]) + sum((w // 32) * (h // 32) for w, h in (photo.size for photo in references or []))
    transformer = load_transformer(model_path, loras, tokens, free_mib)
    tick(0.35)
    done = 0

    def count(*_):
        nonlocal done
        done += 1
        tick(min(0.85, 0.35 + 0.5 * done / steps))

    transformer.register_forward_hook(count)
    blocks = h3.MiniMaxH3Ref2VACoreDenoiseStep() if references else h3.MiniMaxH3FL2VACoreDenoiseStep() if images else h3.MiniMaxH3CoreDenoiseStep()
    scheduler, audio_scheduler = MiniMaxH3Scheduler(shift=video_shift), MiniMaxH3Scheduler(shift=3.0)
    start = {}
    if before is not None:
        start = hold_start(blocks, scheduler, audio_scheduler, held, held_sound, width, height, num_frames, seed)
    try:
        with quick_math(transformer_minimax_h3):
            state = _run(
                blocks,
                {
                    "transformer_ref" if references else "transformer": transformer,
                    "scheduler": scheduler,
                    "audio_scheduler": audio_scheduler,
                },
                **cond, **start, width=width, height=height, num_frames=num_frames, num_inference_steps=steps + 1,  # it counts grid points, not steps
                generator=torch.Generator("cpu").manual_seed(seed),
            )
    finally:
        transformer._mf_file.close()
        resident = transformer._mf_resident
        del transformer
        gc.collect()
        torch.cuda.empty_cache()
    latents, audio_latents = state.get("latents"), state.get("audio_latents")

    video = decode_video(load_video_vae(video_vae, "decoder", free_mib), latents)
    gc.collect()
    torch.cuda.empty_cache()
    tick(0.95)
    sound = _run(h3.MiniMaxH3AudioDecodeStep(), {"audio_vae": load_audio_vae(audio_vae)}, audio_latents=audio_latents)
    gc.collect()
    torch.cuda.empty_cache()
    faces = []
    if face_finder:
        try:
            faces = redraw_faces(
                video, audio_latents, cond, finder=face_finder, photo=start_photo, model_path=model_path, video_vae=video_vae,
                loras=loras, seed=seed, free_mib=free_mib, clip=clip, largest=largest_face, strength=0.6 if clip is None else 0.7,
                most=min(2, len(references or [1, 2])),  # one photo: only that person, not a stranger in the background
            )
        except torch.OutOfMemoryError:  # another program took the card meanwhile; the clip itself is finished and stays
            pass
    frames, audio, rate = video, sound.get("audio")[0].cpu(), sound.get("sampling_rate")
    if before is not None:  # the shot before already shows these
        frames, audio = match_colour(frames, before[0]), audio[:, round(CARRIED / FPS * rate) :]
        faces = [f | {"frames": f["frames"][CARRIED:], "windows": f["windows"][CARRIED:]} for f in faces]
    return {
        "faces": faces,
        "frames": frames, "audio": audio, "sampling_rate": rate,
        "resident_blocks": resident,
    }
