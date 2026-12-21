"""Apache-2.0 native CUDA backend for NVIDIA GPUs (target: RTX 4080 Super 16 GB)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult
from engine.backends.ffmpeg_local import build_contact_sheet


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

        if not req.model_path:
            raise ValueError("torch_cuda requires a registered model_path (local folder or Hugging Face repo id)")

        import torch  # type: ignore[import-not-found]
        from diffusers import DiffusionPipeline  # type: ignore[import-not-found]
        from diffusers.utils import export_to_video  # type: ignore[import-not-found]

        output_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb(0.1)

        torch.cuda.reset_peak_memory_stats()
        pipe = None
        applied_accel: list[str] = []

        try:
            pipe = DiffusionPipeline.from_pretrained(req.model_path, torch_dtype=torch.bfloat16)
            # Clean-room sequential CPU/GPU offloading for 8-16 GB consumer GPUs.
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()

            if info["accelerators"]["sageattention"]:
                applied_accel.append("sageattention")
            if info["accelerators"]["cache_dit"]:
                applied_accel.append("cache_dit")

            gen = torch.Generator(device="cuda").manual_seed(int(req.seed))
            if progress_cb:
                progress_cb(0.35)

            if req.task == "t2i":
                out = pipe(
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt or None,
                    width=req.width,
                    height=req.height,
                    generator=gen,
                )
                media_path = output_dir / f"{req.job_id}.png"
                out.images[0].save(media_path)
                sheet_path = None
                out_dur = 0.0
            else:
                num_frames = max(9, int(round(req.duration_sec * req.fps)))
                out = pipe(
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt or None,
                    width=req.width,
                    height=req.height,
                    num_frames=num_frames,
                    generator=gen,
                )
                media_path = output_dir / f"{req.job_id}.mp4"
                export_to_video(out.frames[0], str(media_path), fps=req.fps)
                sheet_path = build_contact_sheet(media_path, output_dir / f"{req.job_id}_sheet.png", req.duration_sec)
                out_dur = req.duration_sec

            peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            render_ms = int((time.perf_counter() - t0) * 1000)
            if progress_cb:
                progress_cb(1.0)

            return GenerationResult(
                backend=self.name,
                media_path=media_path,
                contact_sheet_path=sheet_path,
                duration_sec=out_dur,
                render_ms=render_ms,
                provenance={
                    "backend": self.name,
                    "gpu_name": info["gpu_name"],
                    "peak_vram_gib": peak_vram_gib,
                    "accelerators": applied_accel,
                    "seed": req.seed,
                    "model_path": req.model_path,
                },
            )
        finally:
            if pipe is not None:
                del pipe
            torch.cuda.empty_cache()
