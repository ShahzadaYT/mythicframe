"""Find and follow faces in a clip, cut a close-up window around them and paste a redrawn window back.

H3 draws every 32x32 pixels as one token, so a face in a wide shot gets a handful of tokens and melts. native_h3 redraws a
768 px close-up of it; this file does the finding, cutting and blending. The finder is a YOLOv8 face file (face_yolov8*.pt,
the one ComfyUI's face detailer uses), read by PyTorch's safe loader into the few layers below.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 768  # pixels of the redrawn close-up
ZOOM = 2.5  # the close-up is this many times as wide as the face, so hair and neck guide the redraw


class _Conv(nn.Module):
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _Bottleneck(nn.Module):
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class _C2f(nn.Module):
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class _SPPF(nn.Module):
    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(self.m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class _Concat(nn.Module):
    def forward(self, xs):
        return torch.cat(xs, 1)


class _DFL(nn.Module):
    pass


class _Detect(nn.Module):
    def forward(self, xs):
        """-> (1, N, 5): x0, y0, x1, y1 in input pixels, and how sure it is."""
        out = []
        for x, boxes, scores in zip(xs, self.cv2, self.cv3):
            h, w = x.shape[2:]
            step = self.size[0] / h
            side = boxes(x).view(1, 4, 16, h * w).softmax(2)
            left, top, right, bottom = (side * torch.arange(16, device=x.device, dtype=x.dtype).view(1, 1, 16, 1)).sum(2)[0]
            gy, gx = (g.flatten() + 0.5 for g in torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"))
            out.append(torch.stack([(gx - left) * step, (gy - top) * step, (gx + right) * step, (gy + bottom) * step, scores(x).sigmoid()[0].amax(0).flatten()], -1))
        return torch.cat(out)


class _Yolo(nn.Module):
    def forward(self, x):
        self.model[-1].size, kept = x.shape[2:], []
        for layer in self.model:
            src = layer.f
            x = layer(x if src == -1 else kept[src] if isinstance(src, int) else [x if i == -1 else kept[i] for i in src])
            kept.append(x)
        return x


def load_finder(path: str | Path, device: str = "cuda") -> nn.Module:
    m = "ultralytics.nn.modules."
    known = [
        (_Yolo, "ultralytics.nn.tasks.DetectionModel"), (_Conv, m + "conv.Conv"), (_Concat, m + "conv.Concat"), (_C2f, m + "block.C2f"),
        (_Bottleneck, m + "block.Bottleneck"), (_SPPF, m + "block.SPPF"), (_DFL, m + "block.DFL"), (_Detect, m + "head.Detect"),
        nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.MaxPool2d, nn.Upsample, set,
    ]
    with torch.serialization.safe_globals(known):
        return torch.load(path, map_location="cpu", weights_only=True)["model"].float().eval().to(device)


@torch.inference_mode()
def find_faces(finder: nn.Module, frame: torch.Tensor, sure: float = 0.45) -> list[list[float]]:
    """frame: (3, H, W) 0..1 -> face boxes [x0, y0, x1, y1] in frame pixels, largest first."""
    h, w = frame.shape[1:]
    k = 960 / max(h, w)  # larger than the usual 640: small faces are the ones that need help
    th, tw = (round(v * k / 32) * 32 for v in (h, w))
    found = finder(F.interpolate(frame[None], (th, tw), mode="bilinear", antialias=k < 1))
    found = found[found[:, 4] > sure]
    found[:, [0, 2]] *= w / tw
    found[:, [1, 3]] *= h / th
    keep: list[list[float]] = []
    for box in found[found[:, 4].argsort(descending=True)][:, :4].tolist():
        if all(_overlap(box, other) < 0.4 for other in keep):
            keep.append(box)
    return sorted(keep, key=lambda b: b[0] - b[2])


def head_shot(photo, finder_path: str | None):
    """The largest face in a PIL photo with its hair, as a square; the middle of the photo when no face is found."""
    from torchvision.transforms.functional import to_tensor

    w, h = photo.size
    found = []
    if finder_path:
        with torch.inference_mode():
            found = find_faces(load_finder(finder_path, "cpu"), to_tensor(photo))
    x0, y0, x1, y1 = found[0] if found else (w / 2, h * 0.4, w / 2, h * 0.4)
    side = min(w, h, round(1.7 * (y1 - y0)) if found else w)
    left = round(min(max((x0 + x1 - side) / 2, 0), w - side))
    top = round(min(max((y0 + y1) / 2 - 0.52 * side, 0), h - side))
    return photo.crop((left, top, left + side, top + side))


def _overlap(a: list[float], b: list[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def follow(found: list[list[list[float]]]) -> list[torch.Tensor]:
    """Boxes per frame -> one (frames, 3) tensor of centre x, centre y, face height per person, gaps filled and smoothed."""
    people: list[dict[int, list[float]]] = []
    for i, boxes in enumerate(found):
        free = list(people)
        for box in boxes:
            x, y, tall = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]

            def away(p: dict) -> float:
                last = p[max(p)]
                return max(abs(last[0] - x), abs(last[1] - y), abs(last[2] - tall)) / max(last[2], tall)

            near = min(free, key=away, default=None)
            if near is not None and away(near) < 0.7:
                near[i] = [x, y, tall]
                free.remove(near)
            else:
                people.append({i: [x, y, tall]})
    out = []
    for p in people:
        if len(p) < 0.6 * len(found):  # someone passing by, or a false alarm
            continue
        at, val, n = sorted(p), torch.tensor([p[i] for i in sorted(p)]), len(found)
        filled = torch.stack([_between(at, val[:, c], n) for c in range(3)], 1)
        pad = 12
        kernel = torch.exp(-0.5 * (torch.arange(-pad, pad + 1) / 4.0) ** 2)
        smooth = F.conv1d(F.pad(filled.T[None], (pad, pad), mode="replicate"), (kernel / kernel.sum()).expand(3, 1, -1), groups=3)
        out.append(smooth[0].T)
    return sorted(out, key=lambda t: -float(t[:, 2].mean()))


def _between(at: list[int], val: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty(n)
    out[: at[0]], out[at[-1] :] = val[0], val[-1]
    for a, b, va, vb in zip(at, at[1:], val, val[1:]):
        out[a:b] = va + (vb - va) * torch.arange(b - a) / (b - a)
    return out


def _view(window: torch.Tensor, w: int, h: int, back: bool, tall: int, wide: int, device) -> torch.Tensor:
    """Sampling grid between the frame and the close-up (back: from close-up to frame)."""
    x, y, half = float(window[0]), float(window[1]), float(window[2]) * ZOOM / 2
    sx, sy, ox, oy = 2 * half / w, 2 * half / h, 2 * x / w - 1, 2 * y / h - 1
    theta = [[1 / sx, 0, -ox / sx], [0, 1 / sy, -oy / sy]] if back else [[sx, 0, ox], [0, sy, oy]]
    return F.affine_grid(torch.tensor([theta], device=device, dtype=torch.float32), (1, 3, tall, wide), align_corners=False)


def cut(frame: torch.Tensor, window: torch.Tensor, size: int = SIZE) -> torch.Tensor:
    """(3, H, W) -> the (3, size, size) close-up."""
    h, w = frame.shape[1:]
    grid = _view(window, w, h, False, size, size, frame.device)
    shrink = float(window[2]) * ZOOM / size
    if shrink > 1.3:  # a large photo: shrink first, plain sampling would skip pixels
        frame = F.interpolate(frame[None], scale_factor=1 / shrink, mode="bilinear", antialias=True)[0]
    return F.grid_sample(frame[None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0].clamp(0, 1)


def _soft(x: torch.Tensor) -> torch.Tensor:
    """Only the light and colour of a picture: everything smaller than about half a face is gone."""
    small = F.avg_pool2d(F.interpolate(x[None], (24, 24), mode="area"), 5, 1, 2, count_include_pad=False)
    return F.interpolate(small, x.shape[1:], mode="bicubic", align_corners=False)[0]


def paste(frame: torch.Tensor, new: torch.Tensor, window: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Blend the redrawn close-up into a frame of any size with the same shape; window is in this frame's pixels."""
    (h, w), size = frame.shape[1:], new.shape[-1]
    new = new + _soft(cut(frame, window, size)) - _soft(new)  # the clip's own light, the redraw's detail
    ramp = torch.linspace(-1, 1, size, device=frame.device)
    far = (ramp[:, None].abs() ** 4 + ramp[None].abs() ** 4) ** 0.25  # a square with round corners
    mask = ((0.92 - far) / 0.32).clamp(0, 1)
    mask = (mask * mask * (3 - 2 * mask) * strength)[None]
    x, y, half = float(window[0]), float(window[1]), float(window[2]) * ZOOM / 2
    x0, y0, x1, y1 = max(0, int(x - half)), max(0, int(y - half)), min(w, int(x + half) + 1), min(h, int(y + half) + 1)
    small = min(size, max(32, round(2 * half)))
    if small < size:  # shrink cleanly before placing, or fine hair flickers
        new, mask = (F.interpolate(t[None], (small, small), mode="bilinear", antialias=True)[0] for t in (new, mask))
    grid = _view(window, w, h, True, h, w, frame.device)[:, y0:y1, x0:x1]
    placed = F.grid_sample(torch.cat([new, mask])[None], grid, mode="bicubic", padding_mode="zeros", align_corners=False)[0]
    alpha = placed[3:].clamp(0, 1)
    out = frame.clone()
    out[:, y0:y1, x0:x1] = (out[:, y0:y1, x0:x1] * (1 - alpha) + placed[:3] * alpha).clamp(0, 1)
    return out


def paste_all(frame: torch.Tensor, index: int, faces: list[dict], width: int, height: int) -> torch.Tensor:
    """faces come from native_h3 for a width x height clip; the frame may be an enlarged and trimmed copy of it."""
    h, w = frame.shape[1:]
    k = max(w / width, h / height)
    shift = torch.tensor([(width * k - w) / 2, (height * k - h) / 2, 0.0])
    for face in faces:
        frame = paste(frame, face["frames"][index].to(frame.device).float().div(255), face["windows"][index] * k - shift, face["strength"])
    return frame
