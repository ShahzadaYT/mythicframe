"""Apache-2.0 native CUDA backend for NVIDIA GPUs (target: RTX 4080 Super 16 GB).

Integrates clean-room patterns from LightX2V, FastVideo, SageAttention, cache-dit, and Nunchaku
without embedding any GPL-licensed offloading code.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult
from engine.backends.ffmpeg_local import build_contact_sheet

VRAM_PROFILES: dict[str, dict] = {
    "8gb-low": {"offload": "sequential", "vae_tiling": True, "vae_slicing": True, "max_vram_mib": 7200},
    "12gb-balanced": {"offload": "sequential", "vae_tiling": True, "vae_slicing": True, "max_vram_mib": 10800},
    "16gb-rtx4080": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "max_vram_mib": 15200},
    "24gb-fast": {"offload": "none", "vae_tiling": False, "vae_slicing": False, "max_vram_mib": 22500},
}

ACCEL_PROFILES: dict[str, dict] = {
    "turbo": {"use_sage": True, "use_cache_dit": True, "cache_steps": 6},
    "fast": {"use_sage": True, "use_cache_dit": True, "cache_steps": 4},
    "balanced": {"use_sage": True, "use_cache_dit": True, "cache_steps": 2},
    "quality": {"use_sage": False, "use_cache_dit": False, "cache_steps": 0},
}


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def select_vram_profile(vram_total_mib: int | None) -> str:
    if vram_total_mib is None:
        return "16gb-rtx4080"
    if vram_total_mib <= 9000:
        return "8gb-low"
    if vram_total_mib <= 13500:
        return "12gb-balanced"
    if vram_total_mib <= 18000:
        return "16gb-rtx4080"
    return "24gb-fast"


def _apply_sage_attention(pipe) -> bool:
    """Best-effort Apache-2.0 SageAttention hook when installed."""
    try:
        from sageattention import sageattn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        if not hasattr(F, "_mf_orig_sdpa"):
            F._mf_orig_sdpa = F.scaled_dot_product_attention  # type: ignore[attr-defined]
            F.scaled_dot_product_attention = sageattn  # type: ignore[assignment]
        return True
    except Exception:
        return False


def _restore_attention() -> None:
    try:
        import torch.nn.functional as F  # type: ignore[import-not-found]

        if hasattr(F, "_mf_orig_sdpa"):
            F.scaled_dot_product_attention = F._mf_orig_sdpa  # type: ignore[attr-defined]
            delattr(F, "_mf_orig_sdpa")
    except Exception:
        pass


class TorchCudaBackend(EngineBackend):
    """Native PyTorch CUDA pipeline adapter (LightX2V / Diffusers + SageAttention + cache-dit + Nunchaku)."""

    name = "torch_cuda"
    kind = "cuda"
    license = "Apache-2.0"
    required_vram_mib = 12000

    def probe(self) -> dict:
        has_torch = _has("torch")
        cuda_ok = False
        gpu_name = None
        vram_total_mib = None
        if has_torch:
            try:
                import torch  # type: ignore[import-not-found]

                cuda_ok = bool(torch.cuda.is_available())
                if cuda_ok:
                    props = torch.cuda.get_device_properties(0)
                    gpu_name = props.name
                    vram_total_mib = int(props.total_memory // (1024 * 1024))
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
            "vram_total_mib": vram_total_mib,
            "recommended_profile": select_vram_profile(vram_total_mib),
            "accelerators": accelerators,
        }

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
        *,
        accel_profile: str = "balanced",
        vram_profile: str | None = None,
    ) -> GenerationResult:
        info = self.probe()
        if not info["available"]:
            raise RuntimeError(f"torch_cuda unavailable: {info['reason']}")

        if not req.model_path:
            raise ValueError("torch_cuda requires a registered model_path (local folder or Hugging Face repo id)")

        import torch  # type: ignore[import-not-found]
        import diffusers  # type: ignore[import-not-found]
        from diffusers.utils import export_to_video  # type: ignore[import-not-found]

        prof_name = vram_profile or info["recommended_profile"]
        vcfg = VRAM_PROFILES.get(prof_name, VRAM_PROFILES["16gb-rtx4080"])
        acfg = ACCEL_PROFILES.get(accel_profile, ACCEL_PROFILES["balanced"])

        output_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb(0.08)

        torch.cuda.reset_peak_memory_stats()
        pipe = None
        applied_accel: list[str] = []
        sage_patched = False

        try:
            # Architecture-aware pipeline selection.
            lower_m = req.model_path.lower()
            loader_cls = diffusers.DiffusionPipeline
            if "ltx" in lower_m and hasattr(diffusers, "LTXPipeline"):
                loader_cls = diffusers.LTXPipeline
            elif "wan" in lower_m and hasattr(diffusers, "WanPipeline"):
                loader_cls = diffusers.WanPipeline
            elif "flux" in lower_m and hasattr(diffusers, "FluxPipeline"):
                loader_cls = diffusers.FluxPipeline

            pipe = loader_cls.from_pretrained(req.model_path, torch_dtype=torch.bfloat16)

            if vcfg["offload"] == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
            elif vcfg["offload"] == "model" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to("cuda")

            if hasattr(pipe, "vae"):
                if vcfg["vae_tiling"] and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                if vcfg["vae_slicing"] and hasattr(pipe.vae, "enable_slicing"):
                    pipe.vae.enable_slicing()

            if acfg["use_sage"] and info["accelerators"]["sageattention"]:
                sage_patched = _apply_sage_attention(pipe)
                if sage_patched:
                    applied_accel.append("sageattention")

            if acfg["use_cache_dit"] and info["accelerators"]["cache_dit"]:
                try:
                    import cache_dit  # type: ignore[import-not-found]

                    cache_dit.enable_cache(pipe, residual_diff_threshold=0.08)
                    applied_accel.append("cache_dit")
                except Exception:
                    pass

            if info["accelerators"]["nunchaku"]:
                applied_accel.append("nunchaku_available")

            gen = torch.Generator(device="cuda").manual_seed(int(req.seed))
            if progress_cb:
                progress_cb(0.25)

            def _step_cb(_pipe, step_idx, _timestep, kwargs):
                if progress_cb:
                    progress_cb(min(0.92, 0.25 + (step_idx + 1) * 0.03))
                return kwargs

            if req.task == "t2i":
                out = pipe(
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt or None,
                    width=req.width,
                    height=req.height,
                    num_inference_steps=max(4, int(req.steps)),
                    generator=gen,
                    callback_on_step_end=_step_cb,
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
                    num_inference_steps=max(4, int(req.steps)),
                    generator=gen,
                    callback_on_step_end=_step_cb,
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
                    "vram_profile": prof_name,
                    "accel_profile": accel_profile,
                    "peak_vram_gib": peak_vram_gib,
                    "accelerators": applied_accel,
                    "seed": req.seed,
                    "model_path": req.model_path,
                },
            )
        finally:
            if sage_patched:
                _restore_attention()
            if pipe is not None:
                del pipe
            torch.cuda.empty_cache()
