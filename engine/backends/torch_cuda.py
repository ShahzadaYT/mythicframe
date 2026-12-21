"""Apache-2.0 native CUDA backend for NVIDIA GPUs (target: RTX 4080 Super 16 GB)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


class TorchCudaBackend(EngineBackend):
    """Native PyTorch CUDA pipeline adapter (LightX2V / Diffusers + SageAttention + cache-dit + Nunchaku).

    Uses clean-room sequential stage offloading (text encoder -> DiT -> tiled VAE)
    instead of GPL-licensed offloading libraries.
    """

    name = "torch_cuda"
    kind = "cuda"
    license = "Apache-2.0"
    required_vram_mib = 12000

    def probe(self) -> dict:
        has_torch = _has("torch")
        cuda_ok = False
        gpu_name = None
        if has_torch:
            try:
                import torch  # type: ignore[import-not-found]

                cuda_ok = bool(torch.cuda.is_available())
                if cuda_ok:
                    gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                cuda_ok = False

        accelerators = {
            "diffusers": _has("diffusers"),
            "lightx2v": _has("lightx2v"),
            "sageattention": _has("sageattention"),
            "cache_dit": _has("cache_dit"),
            "nunchaku": _has("nunchaku"),
        }
        has_pipeline = accelerators["lightx2v"] or accelerators["diffusers"]
        available = cuda_ok and has_pipeline

        if not cuda_ok:
            reason = "CUDA GPU not available on this host (expected on iGPU)"
        elif not has_pipeline:
            reason = "Install Apache-2.0 pipeline stack (diffusers or lightx2v) for native CUDA execution"
        else:
            reason = f"CUDA ready on {gpu_name}"

        return {
            "name": self.name,
            "kind": self.kind,
            "license": self.license,
            "available": available,
            "reason": reason,
            "gpu_name": gpu_name,
            "accelerators": accelerators,
        }

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> GenerationResult:
        info = self.probe()
        if not info["available"]:
            raise RuntimeError(f"torch_cuda unavailable: {info['reason']}")
        raise NotImplementedError(
            "Native CUDA pipeline runner is gated behind Step 3 RTX 4080 Super benchmark spike "
            "(run `python -m bench.spike --mode cuda` on the GPU machine)."
        )
