"""SenseNova-U1.6 8B: photos from text, one file without a separate text encoder or VAE.

The file holds two halves of 42 layers. One reads the prompt once and leaves its keys and values; the other
("_mot_gen") paints pixels and looks at them on every step. Maths follows the vendor's Apache-2.0 code
(OpenSenseNova/SenseNova-U1, t2i_generate). Imported only when a render starts, because it needs torch.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

from engine.backends.native_h3 import _check_filled, _fill, _load_blocks, _read_layers, _stream
from engine.backends.native_loader import PackedLinear, UnsupportedModelFile, quick_math, read_lora, rotate256, split_strength
from engine.backends.weight_stream import WeightFile, cached_prompt

LAYERS, WIDTH, HEADS, KV_HEADS, HEAD = 42, 4096, 32, 8, 128
CELL = 32  # pixels per token side
FACE_SIZE = 1440  # a close-up is drawn at about 2 MP: with fewer pixels this model burns the colours
FACE_ONE = "Close-up photo of the person in the photo: exactly the same face, eyes, hair and age. Sharp focus, natural skin texture. No lettering."
FACE_MORE = "Close-up photo of one of the people in these photos: exactly the same face, eyes, hair and age as in their own photo. Sharp focus, natural skin texture. No lettering."
_LINEAR = {"q_proj": (WIDTH, WIDTH), "k_proj": (WIDTH, 1024), "v_proj": (WIDTH, 1024), "o_proj": (WIDTH, WIDTH),
           "gate_proj": (WIDTH, 12288), "up_proj": (WIDTH, 12288), "down_proj": (12288, WIDTH)}
_NORM = {"q_norm": 64, "q_norm_hw": 64, "k_norm": 64, "k_norm_hw": 64, "input_layernorm": WIDTH, "post_attention_layernorm": WIDTH}
SYSTEM = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)


def prompt_text(prompt: str) -> str:
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>"


def edit_text(prompt: str, photos: int) -> str:
    """The instruction after its photos. Marks the model uses itself are taken out of the user's words."""
    for mark in ("<image>", "<img>", "</img>", "<IMG_CONTEXT>"):
        prompt = prompt.replace(mark, "")
    if photos > 1:
        return "".join(f"Image-{i + 1}:<image>\n" for i in range(photos)) + prompt
    return "<image>\n" + prompt


def timesteps(steps: int, shift: float = 3.0) -> list[float]:
    """From 0 (noise) to 1 (picture), with more of the steps spent early."""
    return [1 - shift * s / (1 + (shift - 1) * s) for s in (1 - i / steps for i in range(steps + 1))]


def dispatch_attention_fn(query, key, value, attn_mask=None):
    """(batch, rows, heads, width) like Diffusers, so quick_math can swap in INT8 attention."""
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2)


def _rope(pos: torch.Tensor, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    angle = pos.float()[:, None] * theta ** (-torch.arange(0, dim, 2, device=pos.device).float() / dim)
    angle = torch.cat((angle, angle), -1)[None, :, None]
    return angle.cos().to(torch.bfloat16), angle.sin().to(torch.bfloat16)


def ropes(t: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> tuple:
    return _rope(t, 64, 5e6), _rope(h, 32, 1e4), _rope(w, 32, 1e4)


def _turn(x: torch.Tensor, rope: tuple) -> torch.Tensor:
    out = []
    for part, (cos, sin) in zip(x.split((64, 32, 32), -1), rope):
        a, b = part.chunk(2, -1)
        out.append(part * cos + torch.cat((-b, a), -1) * sin)
    return torch.cat(out, -1)


class _Norm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        for name, (a, b) in _LINEAR.items():
            setattr(self, name, nn.Linear(a, b, bias=False))
        for name, width in _NORM.items():
            setattr(self, name, _Norm(width))

    def forward(self, x: torch.Tensor, rope: tuple, past: tuple | None, keep: list | None, mask: torch.Tensor | None = None):
        """past: keys and values of the prompt (painting). keep: collects them (reading)."""
        rows = x.shape[1]
        y = self.input_layernorm(x)
        q, k = self.q_proj(y).view(1, rows, HEADS, HEAD), self.k_proj(y).view(1, rows, KV_HEADS, HEAD)
        v = self.v_proj(y).view(1, rows, KV_HEADS, HEAD)
        q = _turn(torch.cat((self.q_norm(q[..., :64]), self.q_norm_hw(q[..., 64:])), -1), rope)
        k = _turn(torch.cat((self.k_norm(k[..., :64]), self.k_norm_hw(k[..., 64:])), -1), rope)
        if past is not None:
            k, v = torch.cat((past[0], k), 1), torch.cat((past[1], v), 1)
        # Shared heads are repeated: the shortcut for them has no memory-saving version on Windows.
        kk, vv = (t.repeat_interleave(HEADS // KV_HEADS, 2) for t in (k, v))
        if keep is not None:
            keep.append((k, v))
            q, kk, vv = (t.transpose(1, 2) for t in (q, kk, vv))
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask, is_causal=mask is None).transpose(1, 2)
        else:
            y = dispatch_attention_fn(q, kk, vv)
        x = x + self.o_proj(y.reshape(1, rows, WIDTH))
        y = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class _Half(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(_Block() for _ in range(LAYERS))


def _convert(sd: dict) -> dict:
    """File and LoRA names -> _Half names; the two halves never meet in one call."""
    def name(key: str) -> str:
        key = key.removeprefix("language_model.model.").replace("_mot_gen", "").replace("self_attn.", "").replace("mlp.", "")
        return key.replace("layers.", "transformer_blocks.", 1)

    return {name(k): v for k, v in sd.items()}


def _prefixes(paint: bool) -> list[tuple[str, ...]]:
    end = "_mot_gen" if paint else ""
    out = []
    for i in range(LAYERS):
        base = f"language_model.model.layers.{i}."
        attention = [f"{base}self_attn.{n}{end}." for n in (*_LINEAR, *_NORM) if n[1:].startswith(("_proj", "_norm"))]
        out.append((*attention, f"{base}mlp{end}.", f"{base}input_layernorm{end}.", f"{base}post_attention_layernorm{end}."))
    return out


def _open(path: str) -> WeightFile:
    f = WeightFile(path)
    if "language_model.model.layers.0.self_attn.q_proj_mot_gen.comfy_quant" not in f.header:
        f.close()
        raise UnsupportedModelFile(f"{Path(path).name} is not the INT8 SenseNova-U1 file.")
    return f


def _pixels(photo) -> torch.Tensor:
    x = torch.frombuffer(bytearray(photo.tobytes()), dtype=torch.uint8).view(photo.height, photo.width, 3).cuda().permute(2, 0, 1).float() / 255
    mean, spread = (torch.tensor(v, device="cuda").view(3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return ((x - mean) / spread).to(torch.bfloat16)[None]


def look(image: torch.Tensor, s: dict) -> torch.Tensor:
    """Pixels -> one row per 32x32 cell, with the place of every 16x16 patch turned in."""
    x = F.gelu(F.conv2d(image, s["patch_embedding.weight"], s["patch_embedding.bias"], stride=16))
    _, _, high, wide = x.shape
    at = torch.arange(high * wide, device="cuda")
    out = []
    for part, pos in zip(x.flatten(2).transpose(1, 2).chunk(2, -1), (at % wide, at // wide)):
        angle = pos.float()[:, None] * 1e4 ** (-torch.arange(0, 512, 2, device="cuda").float() / 512)
        a, b = part.float().unflatten(-1, (-1, 2)).unbind(-1)
        out.append(torch.stack((a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1).flatten(-2))
    x = torch.cat(out, -1).to(torch.bfloat16).transpose(1, 2).reshape(1, 1024, high, wide)
    return F.conv2d(x, s["dense_embedding.weight"], s["dense_embedding.bias"], stride=2).flatten(2).transpose(1, 2)


def size_like(photo: tuple[int, int], area: int) -> tuple[int, int]:
    """Width and height with the photo's shape, about this many pixels, in whole cells."""
    k = math.sqrt(area / (photo[0] * photo[1]))
    return tuple(max(CELL, round(v * k / CELL) * CELL) for v in photo)


def places(ids: list[int], context: int, cells: list[tuple[int, int]]) -> torch.Tensor:
    """(time, row, column) of every row. A whole photo shares one moment; words follow each other."""
    out, t, left = [], -1, iter(cells)
    i = 0
    while i < len(ids):
        if ids[i] == context:
            high, wide = next(left)
            t += 1
            out += [(t, y, x) for y in range(high) for x in range(wide)]
            i += high * wide
            continue
        t += 1
        out.append((t, 0, 0))
        i += 1
    return torch.tensor(out).T


@torch.no_grad()
def read_prompt(path: str, tokenizer, text: str, photos: list | None = None) -> dict[str, torch.Tensor]:
    """Run the reading half once, one layer on the card at a time. photos: PIL pictures, one per <image> in the text."""
    from accelerate import init_empty_weights

    f = _open(path)
    try:
        cells = [(p.height // CELL, p.width // CELL) for p in photos or []]
        for high, wide in cells:
            text = text.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (high * wide) + "</img>", 1)
        ids = torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"])
        base = "language_model.model.embed_tokens"
        x = f.read(f"{base}.weight", "cpu")[ids].cuda().float() * f.read(f"{base}.weight_scale", "cpu")[ids].cuda()
        x = (rotate256(x) if f.kind(base) == "int8rot" else x).to(torch.bfloat16)[None]
        context = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        if photos:
            see = {k.removeprefix("vision_model.embeddings."): f.read(k) for k in f.keys("vision_model.embeddings.")}
            x[0, (ids == context).cuda()] = torch.cat([look(_pixels(p), see)[0] for p in photos])
        with init_empty_weights():
            model = _Half()
        prefixes = _prefixes(paint=False)
        _stream(list(model.transformer_blocks), f, prefixes, lambda p: _fill(model, *_read_layers(f, p, _convert)), repeat=False)
        at, keep = places(ids.tolist(), context if photos else -1, cells).cuda(), []
        rope, mask = ropes(*at), None
        if photos:  # words look back only; the cells of one photo also see each other
            mask = torch.ones(len(ids), len(ids), dtype=torch.bool, device="cuda").tril_() | (at[0][:, None] == at[0][None])
        for block in model.transformer_blocks:
            x = block(x, rope, None, keep, mask)
        return {"k": torch.cat([k for k, _ in keep]), "v": torch.cat([v for _, v in keep]), "next": at[0, -1:] + 1}
    finally:
        f.close()


class Painter:
    """The painting half plus the small layers that turn pixels into rows and back."""

    def __init__(self, path: str, loras: list[str], free_mib: int, rows: int):
        from accelerate import init_empty_weights

        f = _open(path)
        with init_empty_weights():
            self.model = _Half()
        self.small = {k.removeprefix("fm_modules."): f.read(k).to(torch.bfloat16) for k in f.keys("fm_modules.")}
        self.norm = _Norm(WIDTH)
        self.norm.weight = nn.Parameter(f.read("language_model.model.norm_mot_gen.weight").to(torch.bfloat16), requires_grad=False)
        prefixes = _prefixes(paint=True)
        size = sum(f.header[k]["data_offsets"][1] - f.header[k]["data_offsets"][0] for k in f.keys(prefixes[0]))
        lora_bytes = sum(Path(split_strength(r)[0]).stat().st_size for r in loras)
        room = free_mib * 2**20 - lora_bytes - 1.5 * 2**30 - rows * 200_000
        self.resident = LAYERS if room > LAYERS * size else max(0, int((room - 3 * size) // size))
        _load_blocks(self.model, f, prefixes, self.resident, f.kind("language_model.model.layers.0.self_attn.q_proj_mot_gen"), _convert,
                     lambda p: _fill(self.model, *_read_layers(f, p, _convert)))
        _check_filled(self.model, "transformer_blocks.")
        bases = [f"layers.{i}.{'self_attn' if n[0] in 'qkvo' else 'mlp'}.{n}" for i in range(LAYERS) for n in _LINEAR]
        for ref in loras:
            pairs, _ = read_lora(*split_strength(ref), bases, _convert)
            for key, pair in pairs.items():
                module = self.model.get_submodule(key.removesuffix(".weight"))
                if isinstance(module, PackedLinear):
                    module.loras.append(pair)

    def _embed(self, value: float, name: str) -> torch.Tensor:
        angle = value * torch.exp(-math.log(10000.0) * torch.arange(128, device="cuda").float() / 128)
        x = torch.cat((angle.cos(), angle.sin()))[None].to(torch.bfloat16)
        s = self.small
        x = F.silu(F.linear(x, s[f"{name}.mlp.0.weight"], s[f"{name}.mlp.0.bias"]))
        return F.linear(x, s[f"{name}.mlp.2.weight"], s[f"{name}.mlp.2.bias"])

    def __call__(self, image: torch.Tensor, t: float, noise: float, prompt: dict) -> torch.Tensor:
        """The finished picture as the model imagines it at time t."""
        high, wide = image.shape[2] // CELL, image.shape[3] // CELL
        see = {k.rpartition("embeddings.")[2]: v for k, v in self.small.items() if k.startswith("vision_model_mot_gen.")}
        x = look(image.to(torch.bfloat16), see) + (self._embed(t, "timestep_embedder") + self._embed(noise / 16, "noise_scale_embedder"))[None]
        at = torch.arange(high * wide, device="cuda")
        words = int(prompt["next"]) if "next" in prompt else prompt["k"].shape[1]  # prompts saved by 2.8.8 have no "next"
        rope = ropes(torch.full_like(at, words), at // wide, at % wide)
        for i, block in enumerate(self.model.transformer_blocks):
            x = block(x, rope, (prompt["k"][i : i + 1], prompt["v"][i : i + 1]), None)
        x = self.norm(x).transpose(1, 2).reshape(1, WIDTH, high, wide)
        s = self.small
        x = F.gelu(F.conv2d(F.pixel_shuffle(x, 2), s["fm_head.conv1.weight"], s["fm_head.conv1.bias"], padding=1))
        x = F.conv2d(F.pixel_shuffle(x, 2), s["fm_head.conv2.weight"], s["fm_head.conv2.bias"], padding=1)
        return F.pixel_shuffle(x, 8).float()

    def close(self) -> None:
        self.model._mf_file.close()


def pick_faces(boxes: list[list[float]], people: int, largest: float) -> list[torch.Tensor]:
    """Which faces to draw again: at most one per saved person, not the small ones far behind them, and only when they are small."""
    tall = [(b[3] - b[1], b) for b in boxes]
    top = max((t for t, _ in tall), default=0.0)
    main = sorted((x for x in tall if x[0] > 0.5 * top), key=lambda x: -x[0])[:people]
    return [torch.tensor([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, t]) for t, b in main if t < largest]


def redraw_faces(image: torch.Tensor, painter: Painter, part: dict, *, finder: str, people: int, steps: int, seed: int, strength: float = 0.5, largest: float = 260) -> tuple[torch.Tensor, int]:
    """Draw small faces of a finished photo (3, H, W, 0..1, on the card) again in close-up, looking at the saved portraits.

    Every 32x32 pixels are one token, so a small face loses its likeness. part is the prompt with the portraits in it.
    """
    from engine.backends import face_fix

    model = face_fix.load_finder(finder)
    windows = pick_faces(face_fix.find_faces(model, image), people, largest)
    del model
    if not windows:
        return image, 0
    part = {k: v.cuda() for k, v in part.items()}
    noise = min(16.0, math.sqrt(FACE_SIZE**2 / CELL**2 / 64))
    at = [1 - strength, *(t for t in timesteps(steps) if t > 1 - strength + 0.02)]
    for n, window in enumerate(windows):
        close = face_fix.cut(image, window, FACE_SIZE)
        grain = torch.randn((1, 3, FACE_SIZE, FACE_SIZE), device="cuda", generator=torch.Generator("cuda").manual_seed(seed + n))
        x = at[0] * (close[None] * 2 - 1) + (1 - at[0]) * noise * grain
        for t, after in zip(at, at[1:]):
            x = x + (after - t) * (painter(x, t, noise, part) - x) / max(1 - t, 0.02)
        image = face_fix.paste(image, (x[0] * 0.5 + 0.5).clamp(0, 1), window)
    return image, len(windows)


@torch.no_grad()
def generate(
    *, model_path: str, loras: list[str], tokenizer, prompt: str, width: int, height: int, steps: int, seed: int,
    guidance: float = 1.0, free_mib: int, progress_cb=None, cache_dir: Path | None = None, photos: list | None = None,
    face_finder: str | None = None,
) -> dict:
    """photos: RGB PIL pictures to edit; the prompt then says what to change. face_finder: a face_yolov8*.pt file; the photos are then
    portraits of saved people, and their small faces are drawn again in close-up.
    Returns {"image": (3, H, W) floats in 0..1 on the CPU, "resident_blocks": int, "faces": int}."""
    tick = progress_cb or (lambda _p: None)
    width, height = (max(256, round(v / CELL) * CELL) for v in (width, height))
    photos = [p.resize(size_like(p.size, min(2048**2, 4096**2 // len(photos))), 1) for p in photos or []]  # 1 = Lanczos
    texts = [prompt_text(edit_text(prompt, len(photos)) if photos else prompt)]
    if guidance > 1 and photos:  # compared with the photo alone, so only the instruction is strengthened
        texts.append("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n" + "<image>" * len(photos) + "<|im_end|>\n<|im_start|>assistant\n<img>")
    elif guidance > 1:
        texts.append("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>")
    me = sys.modules[__name__]
    painter = None
    try:
        with quick_math(me):
            read = [
                {k: v.cuda() for k, v in cached_prompt(None if photos else cache_dir, ["sensenova", *WeightFile.identity(model_path), text], lambda text=text: read_prompt(model_path, tokenizer, text, photos)).items()}  # with a photo it is 700 MB
                for text in texts
            ]
            close_up = None
            if face_finder and photos:  # read now: next to the painter there is no room for it
                text = prompt_text(edit_text(FACE_ONE if len(photos) == 1 else FACE_MORE, len(photos)))
                close_up = {k: v.cpu() for k, v in read_prompt(model_path, tokenizer, text, photos).items()}
            tick(0.25)
            painter = Painter(model_path, loras, free_mib, width * height // CELL**2 + read[0]["k"].shape[1])
            tick(0.35)
            noise = min(16.0, math.sqrt(width * height / CELL**2 / 64))
            image = noise * torch.randn((1, 3, height, width), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
            at = timesteps(steps)
            for i in range(steps):
                seen = [painter(image, at[i], noise, part) for part in read]
                aim = seen[0] if len(seen) == 1 else seen[1] + guidance * (seen[0] - seen[1])
                image = image + (at[i + 1] - at[i]) * (aim - image) / max(1 - at[i], 0.02)
                tick(0.35 + 0.55 * (i + 1) / steps)
            image, faces = (image[0] * 0.5 + 0.5).clamp(0, 1), 0
            if close_up:
                read.clear()
                seen = aim = part = None
                try:
                    image, faces = redraw_faces(image, painter, close_up, finder=face_finder, people=len(photos), steps=8, seed=seed)
                except torch.cuda.OutOfMemoryError:
                    pass  # the photo is fine without it
            return {"image": image.cpu(), "resident_blocks": painter.resident, "faces": faces}
    finally:
        if painter is not None:
            painter.close()
        del painter
        gc.collect()
        torch.cuda.empty_cache()
