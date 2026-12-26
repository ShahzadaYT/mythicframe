"""Qwen-Image 2.1 (photos from words, and changing photos) from the condensed INT8 single file, no ComfyUI.

Qwen3-VL 8B reads the prompt and the photos and leaves the card again; then the 7 GB painter draws. Its licence allows
non-commercial use only.
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from engine.backends import native_loader
from engine.backends.native_h3 import _check_filled, _fill, _load_blocks, _read_layers
from engine.backends.native_loader import PackedLinear, UnsupportedModelFile, apply_lora, quick_math, read_lora, split_strength
from engine.backends.weight_stream import WeightFile, cached_prompt

CELL = 32  # one word slot of the reader; the painter sees it as 2x2 tokens
TOKEN = 16
SEEN = 1024 * 1024  # a photo to change is looked at in this size, like in the model's own examples
FACE_SEEN = 512 * 512  # a person to put in a new picture: larger, or in the new picture's shape, and it draws that photo again with burnt colours
_SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
_SCHEDULE = dict(
    base_image_seq_len=256, max_image_seq_len=8192, base_shift=0.5, max_shift=0.9, shift=1.0, shift_terminal=0.02, use_dynamic_shifting=True,
)


def prompt_text(prompt: str, photos: int = 0) -> str:
    seen = " ".join(f"<image{i}><|vision_start|><|image_pad|><|vision_end|>" for i in range(1, photos + 1))
    return f"{_SYSTEM}<|im_start|>user\n{seen}{prompt or ' '}<|im_end|>\n<|im_start|>assistant\n"


def _convert(sd: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_qwen_image21_transformer_checkpoint_to_diffusers

    return convert_qwen_image21_transformer_checkpoint_to_diffusers(sd)


@torch.inference_mode()
def read_prompts(path: str, tokenizer, prompts: list[str], photos: list) -> dict[str, torch.Tensor]:
    """{"words0": (1, n, 4096), "slots0": (1, n) True where a photo goes, "words1": ...}, one pair per prompt."""
    import transformers as tf

    extra: dict = {}
    cells: list[int] = []
    if photos:
        processor = tf.Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        )
        vision = processor(images=photos, return_tensors="pt")
        cells = [int(g.prod()) // 4 for g in vision["image_grid_thw"]]
        extra = {"pixel_values": vision["pixel_values"].to("cuda", torch.bfloat16), "image_grid_thw": vision["image_grid_thw"].to("cuda")}
    model = native_loader._load_text_encoder("qwen-image", path, torch.bfloat16, "cuda")
    model.language_model.norm = torch.nn.Identity()  # the painter was trained on the last layer as it is
    out, pad, skip = {}, tokenizer.convert_tokens_to_ids("<|image_pad|>"), len(tokenizer(_SYSTEM, add_special_tokens=False)["input_ids"])
    try:
        for n, prompt in enumerate(prompts):
            left = iter(cells)
            ids = [x for t in tokenizer(prompt_text(prompt, len(photos)), add_special_tokens=False)["input_ids"] for x in ([pad] * next(left) if t == pad else [t])]
            ids = torch.tensor([ids], device="cuda")
            if photos:
                extra["mm_token_type_ids"] = (ids == pad).long()
            seen = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **extra).last_hidden_state
            out |= {f"words{n}": seen[:, skip:].clone(), f"slots{n}": ids[:, skip:] == pad}
        return out
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def load_painter(path: str, loras: list[str], prefix: int, target: int, free_mib: int, passes: int):
    """prefix: tokens of the words and photos, remembered once per pass; target: tokens of the new picture."""
    from accelerate import init_empty_weights
    import diffusers

    f = WeightFile(path)
    kind = f.kind("transformer_blocks.0.attn.to_q")
    if kind is None or "txt_in.text_norm.weight" not in f.header:
        raise UnsupportedModelFile(f"{Path(path).name} is not a compressed INT8 Qwen-Image 2.1 file.")
    with init_empty_weights():
        model = diffusers.QwenImage21Transformer2DModel().eval()
    for shared in sorted({k.split(".")[0] + "." for k in f.header} - {"transformer_blocks."}):
        _fill(model, *_read_layers(f, shared, _convert))
    _check_filled(model, "transformer_blocks.")
    prefixes = [f"transformer_blocks.{i}." for i in range(len(model.transformer_blocks))]
    block_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in f.header.items() if k.startswith(prefixes[0]))
    memory = passes * prefix * len(prefixes) * 2 * 4096 * 2  # keys and values of every layer, 2 bytes each
    working = 1.2 * 2**30 + (prefix + target) * 160_000 + memory + sum(Path(split_strength(r)[0]).stat().st_size for r in loras) + 3 * block_bytes
    room = free_mib * 2**20 - torch.cuda.memory_allocated() - working
    resident = max(0, min(len(prefixes), int(room // block_bytes)))
    _load_blocks(model, f, prefixes, resident, kind, _convert, lambda p: _fill(model, *_read_layers(f, p, _convert)))
    bases = [n for n, m in model.named_modules() if isinstance(m, (PackedLinear, torch.nn.Linear))]
    for ref in loras:
        pairs, _ = read_lora(*split_strength(ref), bases, dict)  # ponytail: low-rank LoRAs only; streamed blocks cannot take full deltas
        packed = {k: v for k, v in pairs.items() if isinstance(model.get_submodule(k.removesuffix(".weight")), PackedLinear)}
        rest = {k: v for k, v in pairs.items() if k not in packed}
        if not pairs or any(k.startswith("transformer_blocks.") for k in rest):
            raise UnsupportedModelFile(f"{Path(split_strength(ref)[0]).name} has layers Qwen-Image cannot use.")
        for key, pair in packed.items():  # a streamed block has no weights yet, but its layers can already hold a LoRA
            model.get_submodule(key.removesuffix(".weight")).loras.append(pair)
        apply_lora(model, rest, {})
    return model


def _scale(vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.tensor(v, device=like.device, dtype=like.dtype).view(1, -1, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))


@torch.inference_mode()
def generate(
    *, model_path: str, vae_path: str, encoder_path: str, loras: list[str], tokenizer, prompt: str, negative: str = "", width: int, height: int,
    steps: int, seed: int, guidance: float = 1.0, few_steps: bool = False, free_mib: int, progress_cb=None, cache_dir: Path | None = None, photos: list | None = None, seen_size: int = SEEN,
) -> dict:
    """photos: RGB PIL pictures the prompt talks about, to change or to take people from. few_steps: an 8-step LoRA is in use.
    Returns {"image": (3, H, W) floats in 0..1 on the CPU, "resident_blocks": int}."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.transformers import transformer_qwenimage21 as tq
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift
    from torchvision.transforms.functional import pil_to_tensor

    from engine.backends.native_sensenova import size_like

    tick = progress_cb or (lambda _p: None)
    width, height = (max(256, round(v / CELL) * CELL) for v in (width, height))
    photos = [p.resize(size_like(p.size, seen_size), 1) for p in photos or []]  # 1 = Lanczos
    prompts = [prompt, negative or " "] if guidance > 1 else [prompt]
    model = None
    try:
        read = cached_prompt(
            None if photos else cache_dir, ["qwen-image", *WeightFile.identity(encoder_path), *prompts],
            lambda: read_prompts(encoder_path, tokenizer, prompts, photos),
        )
        tick(0.2)
        seen = None
        if photos:
            vae = native_loader._load_vae("qwen-image", vae_path, "cuda")
            mean, std = _scale(vae, torch.empty(0, device="cuda", dtype=torch.bfloat16))
            parts = []
            for p in photos:
                x = pil_to_tensor(p).to("cuda", torch.bfloat16)[None, :, None] / 127.5 - 1
                x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)  # the fourth channel is "not see-through"
                parts.append(((vae.encode(x).latent_dist.mode() - mean) / std).flatten(2).transpose(1, 2))
            seen = torch.cat(parts, dim=1)
            del vae
            gc.collect()
            torch.cuda.empty_cache()
        rows, cols = height // TOKEN, width // TOKEN
        shapes = [[*((1, p.height // TOKEN, p.width // TOKEN) for p in photos), (1, rows, cols)]]
        slots = [torch.cat([read[f"slots{n}"], torch.ones(1, rows * cols // 4, dtype=torch.bool, device="cuda")], dim=1) for n in range(len(prompts))]
        words = [read[f"words{n}"].to(torch.bfloat16) for n in range(len(prompts))]
        prefix = max(w.shape[1] for w in words) + (seen.shape[1] if photos else 0)
        model = load_painter(model_path, loras, prefix, rows * cols, free_mib, len(prompts))
        tick(0.3)

        noise = torch.randn((1, 1, 64, rows, cols), generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)
        image = noise.flatten(3)[0].transpose(1, 2).to("cuda")
        schedule = FlowMatchEulerDiscreteScheduler(**{**_SCHEDULE, **({"shift_terminal": None} if few_steps else {})})  # the 8-step LoRA learned the unstretched one
        schedule.set_timesteps(sigmas=torch.linspace(1, 1 / steps, steps).tolist(), device="cuda", mu=calculate_shift(rows * cols, 256, 8192, 0.5, 0.9))
        memory = [tq.QwenImage21KVCache(len(model.transformer_blocks)) for _ in prompts]
        with quick_math(tq):
            for i, t in enumerate(schedule.timesteps):
                x = image.to(torch.bfloat16)
                x = torch.cat([seen, x], dim=1) if photos else x
                aims = [
                    model(
                        hidden_states=x, timestep=t[None] / 1000, encoder_hidden_states=words[n], img_shapes=shapes, img_mask=slots[n],
                        kv_cache=memory[n], kv_cache_mode="cached" if i else "extract", return_dict=False,
                    )[0][:, -rows * cols :].float()
                    for n in range(len(prompts))
                ]
                aim = aims[0] if len(aims) == 1 else aims[1] + guidance * (aims[0] - aims[1])
                image = schedule.step(aim, t, image, return_dict=False)[0]
                tick(0.3 + 0.6 * (i + 1) / steps)
        resident = model._mf_resident
        model._mf_file.close()
        del model, memory, words, aims, aim, x, seen
        model = None
        gc.collect()
        torch.cuda.empty_cache()

        vae = native_loader._load_vae("qwen-image", vae_path, "cuda")
        mean, std = _scale(vae, torch.empty(0, device="cuda", dtype=torch.bfloat16))
        latents = image.to(torch.bfloat16).transpose(1, 2).reshape(1, 64, 1, rows, cols) * std + mean
        # Whole takes 13 GB. 1024 px tiles take 7 GB and look the same; the VAE's own 256 px tiles left purple streaks on faces.
        for tile, step in ((1024, 768), (512, 384)):
            vae.enable_tiling(tile, tile, step, step)
            try:
                out = vae.decode(latents, return_dict=False)[0]
                break
            except torch.cuda.OutOfMemoryError:
                if tile == 512:
                    raise
            torch.cuda.empty_cache()
        return {"image": (out[0, :3, 0].float() / 2 + 0.5).clamp(0, 1).cpu(), "resident_blocks": resident}
    finally:
        if model is not None:
            model._mf_file.close()
        model = vae = None
        gc.collect()
        torch.cuda.empty_cache()
