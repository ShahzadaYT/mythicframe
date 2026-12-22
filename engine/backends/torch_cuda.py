"""Apache-2.0 native CUDA backend for NVIDIA GPUs (target: RTX 4080 Super 16 GB).

Integrates clean-room patterns from LightX2V, FastVideo, SageAttention, cache-dit, and Nunchaku
without embedding any GPL-licensed offloading code.
"""

from __future__ import annotations

import importlib.util
import inspect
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
    "amd-rocm": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "max_vram_mib": 15200},
    "amd-vulkan-dml": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "max_vram_mib": 10800},
}

ACCEL_PROFILES: dict[str, dict] = {
    "turbo": {"use_sage": True, "use_cache_dit": True, "cache_steps": 6, "cache_threshold": 0.12, "use_tf32": True, "recommended_steps": 4},
    "fast": {"use_sage": True, "use_cache_dit": True, "cache_steps": 4, "cache_threshold": 0.08, "use_tf32": True, "recommended_steps": 8},
    "balanced": {"use_sage": True, "use_cache_dit": True, "cache_steps": 2, "cache_threshold": 0.05, "use_tf32": True, "recommended_steps": 12},
    "quality": {"use_sage": False, "use_cache_dit": False, "cache_steps": 0, "cache_threshold": 0.0, "use_tf32": True, "recommended_steps": 20},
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

    def __init__(self, pipeline_manager: object | None = None) -> None:
        self.pipeline_manager = pipeline_manager

    def probe(self) -> dict:
        has_torch = _has("torch")
        has_directml = _has("torch_directml")
        cuda_ok = False
        is_rocm = False
        vendor = "none"
        gpu_name = None
        vram_total_mib = None
        if has_torch:
            try:
                import torch  # type: ignore[import-not-found]

                is_rocm = bool(getattr(torch.version, "hip", None))
                cuda_ok = bool(torch.cuda.is_available())
                if cuda_ok:
                    props = torch.cuda.get_device_properties(0)
                    gpu_name = props.name
                    vram_total_mib = int(props.total_memory // (1024 * 1024))
                    vendor = "amd-rocm" if is_rocm else "nvidia"
            except Exception:
                cuda_ok = False

        if not cuda_ok and has_directml:
            vendor = "directml"
            gpu_name = "DirectML GPU (AMD/Intel)"

        accelerators = {
            "diffusers": _has("diffusers"),
            "lightx2v": _has("lightx2v"),
            "sageattention": _has("sageattention"),
            "cache_dit": _has("cache_dit"),
            "nunchaku": _has("nunchaku"),
            "rocm": is_rocm and cuda_ok,
            "directml": has_directml,
        }
        has_pipeline = accelerators["lightx2v"] or accelerators["diffusers"]
        available = (cuda_ok or has_directml) and has_pipeline

        if not (cuda_ok or has_directml):
            reason = "No CUDA, ROCm, or DirectML GPU stack detected on this host"
        elif not has_pipeline:
            reason = "Install Apache-2.0 pipeline stack (diffusers or lightx2v) for GPU execution"
        else:
            reason = f"{vendor.upper()} ready on {gpu_name}"

        return {
            "name": self.name,
            "kind": self.kind,
            "vendor": vendor,
            "license": self.license,
            "available": available,
            "reason": reason,
            "gpu_name": gpu_name,
            "vram_total_mib": vram_total_mib,
            "recommended_profile": (
                "amd-rocm" if vendor == "amd-rocm" else ("amd-vulkan-dml" if vendor == "directml" else select_vram_profile(vram_total_mib))
            ),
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
        pipeline_manager: object | None = None,
        stack_key: str | None = None,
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

        use_directml = info.get("vendor") == "directml"
        dtype = torch.float16 if (use_directml or prof_name in ("8gb-low", "amd-vulkan-dml")) else torch.bfloat16
        if not use_directml and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pm = pipeline_manager or self.pipeline_manager
        eff_key = stack_key or f"{req.model_path}|{req.vae_path or ''}|{sorted((req.text_encoders or {}).items())}|{sorted(req.lora_paths or [])}"
        pipe = pm.get_pipe_handle(eff_key) if pm is not None and hasattr(pm, "get_pipe_handle") else None
        cache_hit = pipe is not None
        applied_accel: list[str] = []
        sage_patched = False

        try:
            if pipe is None:
                # Architecture-aware pipeline selection.
                lower_m = f"{req.architecture or ''} {req.model_path}".lower()
                loader_cls = diffusers.DiffusionPipeline
                if "ltx" in lower_m and hasattr(diffusers, "LTXPipeline"):
                    loader_cls = diffusers.LTXPipeline
                elif "wan" in lower_m and hasattr(diffusers, "WanPipeline"):
                    loader_cls = diffusers.WanPipeline
                elif "flux" in lower_m and hasattr(diffusers, "FluxPipeline"):
                    loader_cls = diffusers.FluxPipeline
                elif "sdxl" in lower_m and hasattr(diffusers, "StableDiffusionXLPipeline"):
                    loader_cls = diffusers.StableDiffusionXLPipeline

                model_p = Path(req.model_path)
                if model_p.is_file() and hasattr(loader_cls, "from_single_file"):
                    pipe = loader_cls.from_single_file(str(model_p), torch_dtype=dtype)
                else:
                    pipe = loader_cls.from_pretrained(req.model_path, torch_dtype=dtype)

                if req.vae_path and hasattr(diffusers, "AutoencoderKL") and Path(req.vae_path).is_file():
                    try:
                        pipe.vae = diffusers.AutoencoderKL.from_single_file(req.vae_path, torch_dtype=dtype)
                    except Exception:
                        pass

                if req.lora_paths and hasattr(pipe, "load_lora_weights"):
                    for lp in req.lora_paths:
                        if Path(lp).is_file():
                            try:
                                pipe.load_lora_weights(lp)
                            except Exception:
                                pass

                if use_directml:
                    import torch_directml  # type: ignore[import-not-found]

                    pipe = pipe.to(torch_directml.device())
                    applied_accel.append("directml")
                elif vcfg["offload"] == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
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

                if pm is not None and hasattr(pm, "set_pipe_handle"):
                    pm.set_pipe_handle(eff_key, pipe)

            if acfg.get("use_tf32") and not use_directml and torch.cuda.is_available():
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    applied_accel.append("tf32")
                except Exception:
                    pass

            if acfg["use_sage"] and info["accelerators"]["sageattention"]:
                sage_patched = _apply_sage_attention(pipe)
                if sage_patched:
                    applied_accel.append("sageattention")

            if acfg["use_cache_dit"] and info["accelerators"]["cache_dit"]:
                try:
                    import cache_dit  # type: ignore[import-not-found]

                    thresh = float(acfg.get("cache_threshold") or 0.08)
                    cache_dit.enable_cache(pipe, residual_diff_threshold=thresh)
                    applied_accel.append("cache_dit")
                except Exception:
                    pass

            import os
            if os.environ.get("MF_TORCH_COMPILE") == "1" and hasattr(torch, "compile") and hasattr(pipe, "transformer"):
                try:
                    pipe.transformer = torch.compile(pipe.transformer, mode="reduce-overhead")
                    applied_accel.append("torch_compile")
                except Exception:
                    pass

            if info["accelerators"]["nunchaku"]:
                applied_accel.append("nunchaku_available")

            gen = torch.Generator(device="cpu" if use_directml else "cuda").manual_seed(int(req.seed))
            if progress_cb:
                progress_cb(0.25)

            def _step_cb(_pipe, step_idx, _timestep, kwargs):
                if progress_cb:
                    progress_cb(min(0.92, 0.25 + (step_idx + 1) * 0.03))
                return kwargs

            def _call_pipe(call_kwargs: dict):
                oom_rec = False
                try:
                    return pipe(**call_kwargs), oom_rec
                except Exception as exc:
                    if "out of memory" not in str(exc).lower() or use_directml or not torch.cuda.is_available():
                        raise
                    oom_rec = True
                    torch.cuda.empty_cache()
                    if hasattr(pipe, "enable_sequential_cpu_offload"):
                        try:
                            pipe.enable_sequential_cpu_offload()
                        except Exception:
                            pass
                    if hasattr(pipe, "vae"):
                        if hasattr(pipe.vae, "enable_tiling"):
                            pipe.vae.enable_tiling()
                        if hasattr(pipe.vae, "enable_slicing"):
                            pipe.vae.enable_slicing()
                    return pipe(**call_kwargs), oom_rec

            oom_recovered = False
            if req.task == "t2i":
                out, oom_recovered = _call_pipe(
                    {
                        "prompt": req.prompt,
                        "negative_prompt": req.negative_prompt or None,
                        "width": req.width,
                        "height": req.height,
                        "num_inference_steps": max(4, int(req.steps)),
                        "generator": gen,
                        "callback_on_step_end": _step_cb,
                    }
                )
                media_path = output_dir / f"{req.job_id}.png"
                out.images[0].save(media_path)
                sheet_path = None
                out_dur = 0.0
            else:
                num_frames = max(9, int(round(req.duration_sec * req.fps)))
                vid_kwargs: dict = {
                    "prompt": req.prompt,
                    "negative_prompt": req.negative_prompt or None,
                    "width": req.width,
                    "height": req.height,
                    "num_frames": num_frames,
                    "num_inference_steps": max(4, int(req.steps)),
                    "generator": gen,
                    "callback_on_step_end": _step_cb,
                }
                if req.task == "i2v" and req.start_image and Path(req.start_image).is_file():
                    try:
                        if "image" in inspect.signature(pipe.__call__).parameters:
                            from PIL import Image  # type: ignore[import-not-found]

                            vid_kwargs["image"] = Image.open(req.start_image).convert("RGB")
                    except Exception:
                        pass
                out, oom_recovered = _call_pipe(vid_kwargs)
                media_path = output_dir / f"{req.job_id}.mp4"
                export_to_video(out.frames[0], str(media_path), fps=req.fps)
                sheet_path = build_contact_sheet(media_path, output_dir / f"{req.job_id}_sheet.png", req.duration_sec)
                out_dur = req.duration_sec

            peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if (not use_directml and torch.cuda.is_available()) else 0.0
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
                    "vae_path": req.vae_path,
                    "text_encoders": req.text_encoders or {},
                    "lora_paths": req.lora_paths or [],
                    "cache_hit": cache_hit,
                    "oom_recovered": oom_recovered,
                },
            )
        finally:
            if sage_patched:
                _restore_attention()
            if pm is None:
                if pipe is not None:
                    del pipe
                if not use_directml and torch.cuda.is_available():
                    torch.cuda.empty_cache()
