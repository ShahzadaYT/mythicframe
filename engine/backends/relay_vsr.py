"""RelayVSR 4x: enlarges a clip and adds natural fine detail (skin, hair, cloth).

One pass of a Wan 5B sized model over every 15th frame, then a small decoder draws every frame between two of those.
Model and method: https://github.com/kopperx/RelayVSR (Apache-2.0).
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

from engine.backends.native_loader import kitchen
from engine.backends.rtx_upscale import _cover, clip_info, encoder

SCALE = 4
STRIDE = 16 // SCALE  # pixels of the small clip per latent pixel
EVERY = 15
NEAR = 3  # frames beside a key frame that come out sharper than the rest
WAN = dict(layers=30, heads=24, head=128, axes=(44, 42, 42), window=(22, 40), context=4)
DECODER = dict(layers=10, heads=8, groups=2, head=64, axes=(16, 24, 24), near=(24, 24), far=(48, 48))


def available() -> bool:
    return kitchen is not None and hasattr(kitchen, "window_attention") and torch.cuda.is_available()


def key_frames(count: int) -> list[int]:
    return [*range(0, count - 1, EVERY), count - 1]


def even_out(plain: list[float], full: list[float]) -> list[float]:
    """How much of the added detail each frame between two key frames keeps, from its sharpness without and with that detail.
    The frames near a key frame come out about 10 % sharper, which shows as a tick twice a second, so they are brought
    down to those in between."""
    count = len(full)
    if count < 2 * NEAR + 3:
        return [1.0] * count
    middle = sorted(full[NEAR:-NEAR])[(count - 2 * NEAR) // 2]
    return [
        1.0 if NEAR <= i < count - NEAR or f <= max(middle, p) else max(0.6, (middle - p) / (f - p))
        for i, (p, f) in enumerate(zip(plain, full))
    ]


def _sharpness(x: torch.Tensor) -> float:
    return float((4 * x[..., 1:-1, 1:-1] - x[..., :-2, 1:-1] - x[..., 2:, 1:-1] - x[..., 1:-1, :-2] - x[..., 1:-1, 2:]).abs().mean())


class _Weights:
    """A weight file on the card, used by name."""

    def __init__(self, path: str, dtype: torch.dtype):
        from safetensors import safe_open

        self.w: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cuda") as f:
            for k in f.keys():
                if not k.endswith(".comfy_quant"):
                    v = f.get_tensor(k)
                    self.w[k] = v if v.dtype == torch.int8 or k.endswith(".weight_scale") else v.to(dtype)

    def lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        weight, bias = self.w[f"{name}.weight"], self.w.get(f"{name}.bias")
        if weight.dtype != torch.int8:
            return F.linear(x, weight, bias)
        out = kitchen.int8_linear(x, weight, self.w[f"{name}.weight_scale"], out_dtype=x.dtype, convrot=True)
        return out if bias is None else out.add_(bias)

    def rms(self, name: str, x: torch.Tensor, eps: float) -> torch.Tensor:
        return F.rms_norm(x, x.shape[-1:], self.w[f"{name}.weight"], eps)

    def conv(self, name: str, x: torch.Tensor, **kw) -> torch.Tensor:
        return F.conv2d(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"], **kw)


def _rope(t: int, h: int, w: int, axes: tuple[int, ...]) -> torch.Tensor:
    """Rotations for one plane of positions, as (1, h*w, 1, half, 2, 2)."""
    parts = []
    for place, dim in zip((torch.full((h, w), t), torch.arange(h)[:, None].expand(h, w), torch.arange(w).expand(h, w)), axes):
        angle = place.reshape(-1, 1).double() / 10000.0 ** (torch.arange(0, dim, 2).double() / dim)
        parts.append(angle)
    a = torch.cat(parts, -1)
    return torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], -1).float().view(1, h * w, 1, -1, 2, 2).cuda()


def _draw_keys(path: str, small: torch.Tensor, seed: int) -> torch.Tensor:
    """The key frames (K, 3, H, W) from -1 to 1 -> their detailed latents (K, 48, H/4, W/4)."""
    m, c = _Weights(path, torch.bfloat16), WAN
    count, lh, lw = len(small), small.shape[-2] // STRIDE, small.shape[-1] // STRIDE
    h, w, heads, head = lh // 2, lw // 2, c["heads"], c["head"]
    dim = heads * head
    noise = torch.randn((1, 48, count, lh, lw), generator=torch.manual_seed(seed))[0].transpose(0, 1).cuda()

    angle = 1000.0 / 10000.0 ** (torch.arange(128, device="cuda").double() / 128)
    e = m.lin("time_embedding.2", F.silu(m.lin("time_embedding.0", torch.cat([angle.cos(), angle.sin()]).bfloat16()[None])))
    e6 = m.lin("time_projection.1", F.silu(e)).view(1, 6, dim)
    text = m.lin("text_embedding.2", F.gelu(m.lin("text_embedding.0", m.w["positive_conditioning"][None]), approximate="tanh"))

    hidden = []
    for frame, start in zip(small, noise):
        x = F.interpolate(frame[None].cuda().float(), scale_factor=SCALE, mode="bilinear", align_corners=False).bfloat16()
        x = m.conv("lq_proj_in.conv1", F.pixel_unshuffle(x, 4 * SCALE)).movedim(1, -1)
        x = m.conv("lq_proj_in.conv2", F.silu(m.rms("lq_proj_in.norm1", x, 1e-6)).movedim(-1, 1), stride=2, padding=1).flatten(2).transpose(1, 2)
        x = m.lin("lq_proj_in.linear", F.silu(m.rms("lq_proj_in.norm2", x, 1e-6)))
        patch = F.conv2d(start[None], m.w["patch_embedding.weight"][:, :, 0].float(), m.w["patch_embedding.bias"].float(), stride=2)
        hidden.append(x + patch.bfloat16().flatten(2).transpose(1, 2))

    norm = lambda x: F.layer_norm(x, (dim,), eps=1e-6)
    ropes = [_rope(k, h, w, c["axes"]) for k in range(count)]
    # A key frame looks only at itself and the three before it. So layer by layer, only one layer's past is kept.
    for i in range(c["layers"]):
        b = f"blocks.{i}"
        move, grow, gate, move2, grow2, gate2 = (m.w[f"{b}.modulation"] + e6).unbind(1)
        words = [m.lin(f"{b}.cross_attn.{n}", text) for n in "kv"]
        wk, wv = (t.view(1, -1, heads, head).transpose(1, 2) for t in (m.rms(f"{b}.cross_attn.norm_k", words[0], 1e-6), words[1]))
        past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for n in range(count):
            x = hidden[n]
            y = norm(x) * (1 + grow) + move
            q, k = (kitchen.apply_rope1(m.rms(f"{b}.self_attn.norm_{s}", m.lin(f"{b}.self_attn.{s}", y), 1e-6).view(1, -1, heads, head), ropes[n]).view(1, 1, h, w, heads, head) for s in "qk")
            past = [*past, (k, m.lin(f"{b}.self_attn.v", y).view(1, 1, h, w, heads, head))][-c["context"]:]
            y = kitchen.window_attention(q, *(torch.cat(t, 1) for t in zip(*past)), c["window"], temporal_window=c["context"])
            x = x + m.lin(f"{b}.self_attn.o", y.reshape(1, -1, dim)) * gate
            y = F.layer_norm(x, (dim,), m.w[f"{b}.norm3.weight"], m.w[f"{b}.norm3.bias"], 1e-6)
            q = m.rms(f"{b}.cross_attn.norm_q", m.lin(f"{b}.cross_attn.q", y), 1e-6).view(1, -1, heads, head).transpose(1, 2)
            x = x + m.lin(f"{b}.cross_attn.o", F.scaled_dot_product_attention(q, wk, wv).transpose(1, 2).reshape(1, -1, dim))
            y = F.gelu(m.lin(f"{b}.ffn.0", norm(x) * (1 + grow2) + move2), approximate="tanh")
            hidden[n] = x + m.lin(f"{b}.ffn.2", y) * gate2
    move, grow = (m.w["head.modulation"] + e[:, None]).unbind(1)
    out = [m.lin("head.head", norm(x) * (1 + grow) + move).view(h, w, 2, 2, 48).permute(4, 0, 2, 1, 3).reshape(48, lh, lw) for x in hidden]
    return noise - torch.stack(out).float()


class _Decoder:
    def __init__(self, path: str, h: int, w: int):
        self.m, self.h, self.w = _Weights(path, torch.float16), h, w
        self.now, self.before = _rope(0, h, w, DECODER["axes"]), _rope(-1, h, w, DECODER["axes"])

    def _turn(self, x, rope=None):
        return (x if rope is None else kitchen.apply_rope1(x, rope)).view(1, 1, self.h, self.w, -1, DECODER["head"])

    def _layer(self, i: int, x, lead: str, others: list, windows: list):
        """others: (keys, values) of the planes it may look at besides itself. Returns x and its own unturned keys and values."""
        m, a, c = self.m, f"backbone.blocks.{i}.attention", DECODER
        y = m.rms(f"backbone.blocks.{i}.attention_norm", x, 1e-5)
        k, v = (m.rms(f"{a}.{s}_norm", m.lin(f"{a}.{lead}{s}", y).view(1, -1, c["groups"], c["head"]), 1e-5) for s in ("key", "value"))
        q = self._turn(m.lin(f"{a}.query", y).view(1, -1, c["heads"], c["head"]), self.now)
        planes = [*others, (self._turn(k, self.now), self._turn(v))]
        y = kitchen.window_attention(q, *(torch.cat(t, 1) for t in zip(*planes)), windows, clamp=False)
        x = x + m.lin(f"{a}.output", y.reshape(x.shape))
        gate, up = m.lin(f"backbone.blocks.{i}.feed_forward.gate_up_proj", m.rms(f"backbone.blocks.{i}.feed_forward_norm", x, 1e-5)).chunk(2, -1)
        return x + m.lin(f"backbone.blocks.{i}.feed_forward.down", F.silu(gate) * up), (k, v), planes[-1]

    def key(self, latent) -> list:
        """What every layer remembers of one key frame."""
        x = self.m.conv("condition_encoder.projection", latent[None].half()).flatten(2).transpose(1, 2)
        x = self.m.rms("condition_encoder.norm", x, 1e-5) + self.m.w["condition_type_embedding"]
        kept = []
        for i in range(DECODER["layers"]):
            x, _, own = self._layer(i, x, "condition_", [], [DECODER["far"]])
            kept.append(own)
        return kept

    def frame(self, small, start: list, end: list, last: list | None):
        """One small frame (1, 3, h*4, w*4) from -1 to 1 -> the detail to add to its plain enlargement, and what the next frame needs."""
        x = small.half()
        for n, stride in ((0, 2), (2, 2), (4, STRIDE // 4)):
            x = F.silu(self.m.conv(f"lr_encoder.layers.{n}", x, stride=stride, padding=1))
        x = self.m.rms("lr_encoder.norm", self.m.conv("lr_encoder.layers.6", x).flatten(2).transpose(1, 2), 1e-5) + self.m.w["video_type_embedding"]
        kept = []
        for i in range(DECODER["layers"]):
            others = [start[i], end[i], *([(self._turn(last[i][0], self.before), self._turn(last[i][1]))] if last else [])]
            x, own, _ = self._layer(i, x, "", others, [DECODER["far"]] * 2 + [DECODER["near"]] * (len(others) - 1))
            kept.append(own)
        x = self.m.lin("residual_projection", F.silu(self.m.lin("spatial_head.0", x))).transpose(1, 2).reshape(1, 768, self.h, self.w)
        return F.pixel_shuffle(x, 16), kept


@torch.inference_mode()
def enlarge(frames: torch.Tensor, model: str, decoder: str, seed: int = 0):
    """(N, H, W, 3) uint8 -> yields (3, 4H, 4W) floats from 0 to 1 on the card, frame by frame."""
    h, w = frames.shape[1:3]
    lh, lw = (math.ceil(n / (STRIDE * 2)) * 2 for n in (h, w))

    def small(picked) -> torch.Tensor:
        x = frames[picked].cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
        return F.pad(x, (0, lw * STRIDE - w, 0, lh * STRIDE - h), mode="replicate")

    keys = key_frames(len(frames))
    latents = _draw_keys(model, small(keys), seed)
    torch.cuda.empty_cache()
    draw = _Decoder(decoder, lh, lw)
    start = draw.key(latents[0])
    for n, (first, last) in enumerate(zip(keys, keys[1:] or keys)):
        end, history = draw.key(latents[min(n + 1, len(keys) - 1)]), None
        plain = lambda i: F.interpolate(small([i]), scale_factor=SCALE, mode="bicubic", align_corners=False)  # noqa: E731
        seen = lambda x: _sharpness(F.interpolate(x, scale_factor=0.5, mode="area"))  # noqa: E731, as sharp as the saved clip shows it
        details, before, after = [], [], []
        for i in range(first, last + 1):
            detail, history = draw.frame(small([i]), start, end, history)
            base = plain(i)
            before.append(seen(base))
            after.append(seen(base + detail.float()))
            details.append(detail)
        for i, gain in zip(range(first, last + 1), even_out(before, after)):
            detail = details.pop(0)
            if n == 0 or i > first:  # the shared key frame was already given; here it only starts the memory
                yield (plain(i) + detail.float() * gain)[0, :, : h * SCALE, : w * SCALE].add(1).div(2).clamp(0, 1)
        start = end


def upscale(src: Path, dst: Path, width: int, height: int, files: tuple[str, str], edit=None) -> Path:
    """Like rtx_upscale.upscale, for clips. files: the model and its decoder. Everything else must be off the card: it needs about 8 GB."""
    w, h, rate = clip_info(src)
    size = _cover(w, h, width, height)
    if size[0] <= w:
        raise ValueError(f"{w}x{h} is not smaller than {width}x{height}, so there is no detail to add")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, h, w, 3)
    del raw
    part = dst.with_name(f"{dst.stem}_part{dst.suffix}")
    encode = encoder(src, part, rate, size, (width, height))
    done = 0
    try:
        for i, big in enumerate(enlarge(frames, *files)):
            y = F.interpolate(big[None], size=size[::-1], mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)
            y = edit(y, i).clamp(0, 1) if edit else y
            encode.stdin.write((y * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
            done += 1
    except BrokenPipeError:
        pass  # the encoder stopped; its exit code is checked below
    finally:
        try:
            encode.stdin.close()
        except OSError:
            pass
        encode.wait()
        gc.collect()
        torch.cuda.empty_cache()
        if encode.returncode or done != len(frames):
            part.unlink(missing_ok=True)
    if encode.returncode or done != len(frames):
        raise RuntimeError(f"RelayVSR stopped after {done} of {len(frames)} frames")
    part.replace(dst)
    return dst
