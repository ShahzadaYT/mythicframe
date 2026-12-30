"""Apache-2.0 native CUDA backend for NVIDIA GPUs (target: RTX 4080 Super 16 GB).

Integrates clean-room patterns from LightX2V, FastVideo, SageAttention, cache-dit, and Nunchaku
without embedding any GPL-licensed offloading code.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
from pathlib import Path
import time
from typing import Callable

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult, GpuBusy, card_is_busy
from engine.backends.ffmpeg_local import build_contact_sheet
from engine.pipeline import MIN_STEPS, compute_turbo_hd_plan, distilled_steps, run_blocker, wan_kind
from engine.timeline import hires_upscale_media

MIN_FREE_MIB = 5000  # below this even streaming spills into shared memory, which slows every program on the card


QWEN_FREE_MIB = 10500  # Qwen-Image's text reader (Qwen3-VL 8B) has to fit on the card in one piece


def _check_free_vram(needed: int = MIN_FREE_MIB) -> None:
    from engine.config import _probe_nvidia_smi

    card = _probe_nvidia_smi() or {}
    free = card.get("vram_free_mib")
    if card_is_busy(card, needed):
        if card.get("vram_total_mib", needed) < needed:  # waiting would never help
            raise RuntimeError(f"This graphics card is too small: a render needs {needed / 1024:.0f} GB of free memory.")
        raise GpuBusy(free, needed, bool(card.get("chat_model")))


VRAM_PROFILES: dict[str, dict] = {
    "4gb-ultra-low": {"offload": "sequential", "vae_tiling": True, "vae_slicing": True, "attention_slicing": True, "max_vram_mib": 3600, "native_video_cap": 480, "native_photo_cap": 768},
    "8gb-low": {"offload": "sequential", "vae_tiling": True, "vae_slicing": True, "attention_slicing": True, "max_vram_mib": 7200, "native_video_cap": 576, "native_photo_cap": 1024},
    "12gb-balanced": {"offload": "sequential", "vae_tiling": True, "vae_slicing": True, "attention_slicing": False, "max_vram_mib": 10800, "native_video_cap": 720, "native_photo_cap": 1024},
    "16gb-rtx4080": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "attention_slicing": False, "max_vram_mib": 15200, "native_video_cap": 720, "native_photo_cap": 1280, "quality_video_cap": 1280},
    "24gb-fast": {"offload": "none", "vae_tiling": False, "vae_slicing": False, "attention_slicing": False, "max_vram_mib": 22500, "native_video_cap": 1080, "native_photo_cap": 1536, "quality_video_cap": 1280},
    "amd-rocm": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "attention_slicing": False, "max_vram_mib": 15200, "native_video_cap": 720, "native_photo_cap": 1280},
    "amd-vulkan-dml": {"offload": "model", "vae_tiling": True, "vae_slicing": True, "attention_slicing": True, "max_vram_mib": 10800, "native_video_cap": 576, "native_photo_cap": 1024},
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
    if vram_total_mib <= 5200:
        return "4gb-ultra-low"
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


def _safe_inject_vae(pipe, vae_path: str, dtype, diffusers) -> tuple[bool, str | None]:
    """Swap pipe.vae only if latent_channels match to prevent runtime tensor crashes."""
    try:
        if not hasattr(diffusers, "AutoencoderKL") or not Path(vae_path).is_file():
            return False, f"VAE skipped: file unavailable ({Path(vae_path).name})"
        new_vae = diffusers.AutoencoderKL.from_single_file(vae_path, torch_dtype=dtype)
        cur_ch = getattr(getattr(getattr(pipe, "vae", None), "config", None), "latent_channels", None)
        new_ch = getattr(getattr(new_vae, "config", None), "latent_channels", None)
        if cur_ch is not None and new_ch is not None and cur_ch != new_ch:
            return (
                False,
                f"Skipped VAE swap ({Path(vae_path).name}): latent_channels mismatch ({new_ch} != {cur_ch})",
            )
        pipe.vae = new_vae
        return True, None
    except Exception as exc:
        return False, f"Skipped VAE swap ({Path(vae_path).name}): {type(exc).__name__}"


def _safe_inject_aux_modules(pipe, req: GenerationRequest, dtype, diffusers) -> tuple[list[str], list[str]]:
    """Best-effort attach audio_vae, vocoder, and vision/image encoder only when pipe supports them."""
    loaded: list[str] = []
    skipped: list[str] = []
    candidates = [
        ("audio_vae", req.audio_vae_path, "AutoencoderKL"),
        ("vocoder", req.vocoder_path, None),
        ("image_encoder", req.vision_encoder_path, None),
    ]
    for attr, mpath, cls_name in candidates:
        if not mpath:
            continue
        if not Path(mpath).is_file():
            skipped.append(f"{attr}:missing_file")
            continue
        if not hasattr(pipe, attr):
            skipped.append(f"{attr}:unsupported_by_pipeline")
            continue
        if cls_name and hasattr(diffusers, cls_name):
            try:
                mod = getattr(diffusers, cls_name).from_single_file(mpath, torch_dtype=dtype)
                setattr(pipe, attr, mod)
                loaded.append(attr)
                continue
            except Exception as exc:
                skipped.append(f"{attr}:{type(exc).__name__}")
                continue
        skipped.append(f"{attr}:bundled_kept")
    return loaded, skipped


def _safe_load_loras(pipe, lora_paths: list[str] | None) -> tuple[list[str], list[str]]:
    """Load each LoRA independently so one mismatched LoRA never crashes the render."""
    loaded: list[str] = []
    skipped: list[str] = []
    if not lora_paths or not hasattr(pipe, "load_lora_weights"):
        return loaded, skipped
    for idx, lp in enumerate(lora_paths):
        p = Path(lp)
        if not p.is_file():
            skipped.append(f"lora:{p.name}:missing")
            continue
        try:
            pipe.load_lora_weights(lp, adapter_name=f"mf_lora_{idx}")
            loaded.append(f"lora:{p.name}")
        except TypeError:
            try:
                pipe.load_lora_weights(lp)
                loaded.append(f"lora:{p.name}")
            except Exception as exc:
                skipped.append(f"lora:{p.name}:{type(exc).__name__}")
        except Exception as exc:
            skipped.append(f"lora:{p.name}:{type(exc).__name__}")
    return loaded, skipped


def _configure_scheduler(pipe, arch: str | None, preset: dict | None, diffusers) -> str | None:
    """Apply optimal FlowMatch (with flow_shift) / DPM scheduler for the target model family."""
    sched_name = (preset or {}).get("scheduler")
    if not sched_name or not hasattr(pipe, "scheduler") or getattr(pipe, "scheduler", None) is None:
        return None
    try:
        cfg = pipe.scheduler.config
        if sched_name == "flow_match_euler" and hasattr(diffusers, "FlowMatchEulerDiscreteScheduler"):
            flow_shift = (preset or {}).get("flow_shift")
            kwargs: dict = {}
            if flow_shift is not None:
                try:
                    sig = inspect.signature(diffusers.FlowMatchEulerDiscreteScheduler.from_config)
                    if "shift" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        kwargs["shift"] = float(flow_shift)
                except Exception:
                    pass
            pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(cfg, **kwargs)
            return "flow_match_euler"
        if sched_name == "dpm_multistep" and hasattr(diffusers, "DPMSolverMultistepScheduler"):
            pipe.scheduler = diffusers.DPMSolverMultistepScheduler.from_config(cfg)
            return "dpm_multistep"
    except Exception:
        return None
    return None


def _try_quantize_fp8(pipe) -> bool:
    """Best-effort Apache-2.0 torchao FP8 weight-only quantization to keep models resident in 16 GB."""
    try:
        from torchao.quantization import float8_weight_only, quantize_  # type: ignore[import-not-found]

        if hasattr(pipe, "transformer"):
            quantize_(pipe.transformer, float8_weight_only())
            return True
    except Exception:
        return False
    return False


def _add_detail(req, src: Path, dst: Path, size: tuple[int, int], edit=None) -> tuple[Path | None, dict]:
    """Enlarge a clip with RelayVSR. (the clip or None, what to note with the take): any trouble leaves the clip to the usual enlarging."""
    try:
        if not all(Path(f).is_file() for f in req.detail_files):
            raise RuntimeError("the RelayVSR files are not on this PC")
        from engine.backends import relay_vsr

        if not relay_vsr.available():
            raise RuntimeError("the maths library for it is missing")
        return relay_vsr.upscale(src, dst, *size, req.detail_files, edit), {"enlarged_by": "RelayVSR"}
    except Exception as exc:  # not enough memory, more than 4x, or already that large
        return None, {"no_extra_detail": str(exc)[:200]}


def video_size_plan(req, arch: str | None, profile: str, vcfg: dict) -> dict:
    """The size to generate at. Quality makes real pixels up to 1280; the faster profiles go smaller and enlarge."""
    full = vcfg.get("quality_video_cap") if profile == "quality" else None
    plan = compute_turbo_hd_plan(
        req.width, req.height, req.task, arch, profile,
        hires_fix=bool(req.hires_fix) and not full, native_cap=full or vcfg.get("native_video_cap"),
    )
    if req.finish_size:
        plan["target_width"], plan["target_height"] = req.finish_size
        plan["upscale_needed"] = (plan["gen_width"], plan["gen_height"]) != tuple(req.finish_size)
    return plan


def _reference_photo(path: str):
    """A reference keeps its own shape. H3 was made for 2048 px on the short side; 1024 needs a quarter of the memory."""
    from PIL import Image, ImageOps

    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = 1024 / min(photo.size)
    w, h = (max(1024, min(2048, round(x * k / 32) * 32)) for x in photo.size)
    return ImageOps.fit(photo, (w, h))


def read_clip(path: str, start: float, size: tuple[int, int], count: int):
    """(N, H, W, 3) bytes at 24 fps, cut to a length H3 can make: 17n + 5 frames, at least 22 (about a second)."""
    import subprocess

    import numpy as np

    w, h = size
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path), "-map", "0:v:0", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-vf", f"fps=24,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-"],
        capture_output=True, timeout=300,
    )
    frames = np.frombuffer(res.stdout[: len(res.stdout) // (w * h * 3) * (w * h * 3)], np.uint8).reshape(-1, h, w, 3)
    if len(frames) < 22:
        raise RuntimeError("There is less than a second of video from that start point. Start earlier, or use a longer clip.")
    return frames[: (len(frames) - 5) // 17 * 17 + 5].copy()


def read_end(path: str, size: tuple[int, int], count: int, rate: int):
    """The last `count` frames of a clip as (count, H, W, 3) bytes at 24 fps, and the sound under them as (2, samples), or None when it has none."""
    import subprocess

    import numpy as np
    import torch

    w, h = size
    length = float(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=30, check=True,
    ).stdout.strip().strip(","))
    start = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, length - (count + 0.5) / 24):.4f}", "-i", str(path)]
    raw = subprocess.run(
        [*start, "-map", "0:v:0", "-vf", f"fps=24,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=300, check=True,
    ).stdout
    frames = np.frombuffer(raw[: len(raw) // (w * h * 3) * (w * h * 3)], np.uint8).reshape(-1, h, w, 3)[-count:].copy()
    if len(frames) < count:
        raise RuntimeError("The shot before is shorter than a second, too short to go on from.")
    sound = subprocess.run([*start, "-map", "0:a:0?", "-ac", "2", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, timeout=300).stdout
    need = round(count / 24 * rate)
    sound = torch.from_numpy(np.frombuffer(sound[: len(sound) // 8 * 8], np.float32).reshape(-1, 2).T.copy())
    return frames, sound[:, -need:] if sound.shape[1] >= need else None


def level_sound(audio):
    """H3 often makes very quiet sound (-33 dB). Raise it to about -20 dB, never above -1 dB peak, at most 15 dB; silence stays silent."""
    loud, peak = float(audio.float().pow(2).mean().sqrt()), float(audio.abs().max())
    if loud < 0.001:
        return audio
    return audio * max(1.0, min(0.1 / loud, 0.89 / peak, 5.6))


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

    def _generate_photo(self, req, arch: str, output_dir: Path, progress_cb, info: dict, accel_profile: str, steps: int, guidance: float, t0: float):
        """SenseNova and Qwen-Image: photos from words, from a photo to change, or of the people in some photos."""
        import gc

        from PIL import Image, ImageOps
        import torch

        from engine.backends import native_loader, native_qwen, native_sensenova, weight_stream
        from engine.config import EngineConfig, _probe_nvidia_smi

        if req.task != "t2i":
            raise RuntimeError("SenseNova and Qwen-Image make photos. Pick a video model such as MiniMax H3.")
        photos, width, height = [], req.width, req.height
        qwen = arch == "qwen-image"
        GOOD = 1024 * 1024 if qwen else 1920 * 1080  # fewer pixels than this give burnt colours and melted faces
        if req.start_image:
            photo = ImageOps.exif_transpose(Image.open(req.start_image)).convert("RGBA")
            photos = [Image.alpha_composite(Image.new("RGBA", photo.size, "white"), photo).convert("RGB")]
            width, height = native_sensenova.size_like(photo.size, max(GOOD, min(width * height, 2048**2)))  # an edit keeps the photo's shape
        elif req.reference_images:  # a new picture of the people in these photos, in the size asked for
            if qwen:
                from engine.backends.face_fix import head_shot

                photos = [head_shot(ImageOps.exif_transpose(Image.open(p)).convert("RGB"), req.face_finder) for p in req.reference_images]
            else:
                photos = [_reference_photo(p) for p in req.reference_images]
        plan = compute_turbo_hd_plan(width, height, "t2i", arch, accel_profile, native_cap=None if req.start_image else 2048)
        if plan["gen_width"] * plan["gen_height"] < GOOD * 0.9:  # drawn large, then made as small as asked
            plan["gen_width"], plan["gen_height"] = native_sensenova.size_like((width, height), GOOD)
            plan["upscale_needed"] = False
        if photos and req.start_image and req.finish_size and (k := min(req.finish_size) / min(width, height)) > 1:  # an edit is drawn at its own size
            plan |= {"target_width": round(width * k / 2) * 2, "target_height": round(height * k / 2) * 2, "upscale_needed": True}
        gc.collect()
        torch.cuda.empty_cache()
        # Other apps use the same card; what does not fit is streamed from memory.
        free_mib = ((_probe_nvidia_smi() or {}).get("vram_free_mib") or 0) - 1500
        data_dir = EngineConfig().data_dir
        try:
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.1, (free_mib + 1000) / (torch.cuda.get_device_properties(0).total_memory >> 20))))
            out = native_qwen.generate(
                model_path=req.model_path, vae_path=req.vae_path, encoder_path=req.text_encoders["qwen"], loras=req.lora_paths or [],
                tokenizer=native_loader._tokenizer("minimax-h3", data_dir), prompt=req.prompt, negative=req.negative_prompt or "",  # H3's reader has the same words
                width=plan["gen_width"], height=plan["gen_height"], steps=steps, seed=int(req.seed), guidance=guidance, few_steps=guidance == 1.0,
                free_mib=free_mib, progress_cb=progress_cb, cache_dir=data_dir / "prompt_cache", photos=photos,
                seen_size=native_qwen.SEEN if req.start_image else native_qwen.FACE_SEEN,
            ) if qwen else native_sensenova.generate(
                model_path=req.model_path, loras=req.lora_paths or [], tokenizer=native_loader._tokenizer("sensenova", data_dir), prompt=req.prompt,
                width=plan["gen_width"], height=plan["gen_height"], steps=steps, seed=int(req.seed), guidance=guidance,
                free_mib=free_mib, progress_cb=progress_cb, cache_dir=data_dir / "prompt_cache", photos=photos,
                face_finder=req.face_finder if req.reference_images and req.lora_paths else None,  # the redraw needs the 8-step LoRA
            )
        finally:
            weight_stream.close_streams()
            weight_stream.free_locked_memory()
            torch.cuda.set_per_process_memory_fraction(1.0)
        media_path = output_dir / f"{req.job_id}.png"
        picture = Image.fromarray((out["image"].permute(1, 2, 0) * 255).round().byte().numpy())
        if picture.width > plan["target_width"]:
            picture = picture.resize((plan["target_width"], plan["target_height"]), Image.LANCZOS)
        picture.save(media_path)
        if plan["upscale_needed"]:
            media_path = hires_upscale_media(media_path, output_dir / f"{req.job_id}_hd.png", plan["target_width"], plan["target_height"])
        return GenerationResult(
            backend=self.name, media_path=media_path, contact_sheet_path=None, duration_sec=0.0,
            render_ms=int((time.perf_counter() - t0) * 1000),
            provenance={
                "backend": self.name, "gpu_name": info["gpu_name"], "accel_profile": accel_profile, "seed": req.seed, "steps": steps,
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3), "model_path": req.model_path,
                "lora_paths": req.lora_paths or [], "resident_blocks": out["resident_blocks"], "faces_redrawn": out.get("faces", 0), "guidance_scale": guidance,
                "gen_size": [plan["gen_width"], plan["gen_height"]], "edited_photo": Path(req.start_image).name if req.start_image else None, "character_photos": [Path(p).name for p in req.reference_images or []],
            },
        )

    def _generate_with_sound(self, req, arch, output_dir, progress_cb, info, vcfg, steps, t0) -> GenerationResult:
        """MiniMax H3 and LTX 2.5 stream their own weights and make sound, so they do not use a cached Diffusers pipeline."""
        import gc
        import wave

        from PIL import Image, ImageOps  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        from engine.backends import face_fix, native_h3, native_loader, native_ltx, rtx_upscale, weight_stream
        from engine.config import EngineConfig, _probe_nvidia_smi

        ltx = arch == "ltx"
        label = "LTX 2.5" if ltx else "MiniMax H3"
        if req.task == "t2i":
            raise RuntimeError(f"{label} makes video. Pick a photo model such as Z-Image.")
        if not req.audio_vae_path or not Path(req.audio_vae_path).is_file():
            vae_name = "ltx-2.5-audio-vae" if ltx else "minimax_h3_audio_vae"
            raise RuntimeError(f"{label} needs its audio VAE ({vae_name}). Scan the folder that holds it.")
        plan = video_size_plan(req, arch, req.accel_profile, vcfg)
        gc.collect()
        torch.cuda.empty_cache()
        # Other apps use the same card; running into shared memory is far slower than streaming a few more blocks.
        free_mib = ((_probe_nvidia_smi() or {}).get("vram_free_mib") or 0) - 1500
        if not ltx:
            size = native_h3.fit_size(plan["gen_width"], plan["gen_height"], round(req.duration_sec * native_h3.FPS) + (native_h3.CARRIED if req.context_video else 0), free_mib, 2 if req.source_video else 1)
            if size != (plan["gen_width"], plan["gen_height"]):
                plan |= {"gen_width": size[0], "gen_height": size[1], "upscale_needed": True}
        size = (plan["gen_width"], plan["gen_height"])
        def photo(path: str | None):
            return ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), size) if path and req.task == "i2v" else None

        image = photo(req.start_image)
        data_dir, engine = EngineConfig().data_dir, native_ltx if ltx else native_h3
        if ltx:
            steps = native_ltx.STEPS
            extra = {"text_encoder": req.text_encoders["gemma"], "tokenizer_dir": data_dir / "tokenizers" / "ltx"}
        else:
            extra = {
                "text_encoder": req.text_encoders["qwen"], "tokenizer": native_loader._tokenizer(arch, data_dir), "steps": steps,
                "end_image": photo(req.end_image), "references": [_reference_photo(p) for p in req.reference_images or []],
                "face_finder": req.face_finder, "largest_face": 160 if steps >= 8 else 120,  # a fast clip only pays for faces that would smear
                "start_photo": ImageOps.exif_transpose(Image.open(req.start_image)).convert("RGB") if image is not None else None,
            }
            if req.context_video:
                extra["before"] = read_end(req.context_video, size, native_h3.CARRIED, native_h3.SOUND_RATE)
            if req.source_video:
                extra["clip"] = read_clip(req.source_video, req.source_start, size, native_h3.count_frames(round(req.duration_sec * native_h3.FPS)))
        settings = dict(
            model_path=req.reference_model_path or req.model_path, video_vae=req.vae_path, audio_vae=req.audio_vae_path, loras=req.lora_paths or [], prompt=req.prompt,
            width=size[0], height=size[1], num_frames=len(extra["clip"]) if req.source_video else round(req.duration_sec * engine.FPS), seed=int(req.seed),
            image=image, progress_cb=progress_cb, cache_dir=data_dir / "prompt_cache", **extra,
        )
        total_mib = torch.cuda.get_device_properties(0).total_memory >> 20
        try:
            # Over this limit Windows would spill into ordinary memory, which is 10x slower and can stall the whole PC.
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.1, (free_mib + 1000) / total_mib)))
            try:
                out = engine.generate(free_mib=free_mib, **settings)
            except torch.OutOfMemoryError:
                out = None
            if out is None:  # outside the except block, so the failed attempt's memory can be freed
                weight_stream.close_streams()
                gc.collect()
                torch.cuda.empty_cache()
                out = engine.generate(free_mib=free_mib - 3500, **settings)
        finally:
            weight_stream.close_streams()
            torch.cuda.set_per_process_memory_fraction(1.0)
        gc.collect()
        torch.cuda.empty_cache()
        weight_stream.free_locked_memory()
        audio = level_sound(out["audio"])
        wav, media_path = output_dir / f"{req.job_id}.wav", output_dir / f"{req.job_id}.mp4"
        duration = len(out["frames"]) / engine.FPS
        full, paste, enlarge = (plan["target_width"], plan["target_height"]), None, plan["upscale_needed"]
        if out.get("faces"):
            def paste(frame, number):
                return face_fix.paste_all(frame, number, out["faces"], *size)

        with wave.open(str(wav), "wb") as f:
            f.setnchannels(audio.shape[0])
            f.setsampwidth(2)
            f.setframerate(out["sampling_rate"])
            f.writeframes((audio.clamp(-1, 1) * 32767).short().T.contiguous().numpy().tobytes())
        if req.source_video:  # the clip keeps its own sound
            sound = ["-ss", f"{req.source_start:.3f}", "-i", req.source_video, "-map", "1:a:0?", "-t", f"{duration:.6f}"]
        else:
            sound = rtx_upscale.fitted_sound(wav, duration)
        sound += ["-c:a", "aac", "-b:a", "192k"]
        saved, detail = None, {}
        if enlarge and req.detail_files:
            small = rtx_upscale.save_clip(out["frames"], media_path, engine.FPS, sound)
            saved, detail = _add_detail(req, small, output_dir / f"{req.job_id}_hd.mp4", full, paste)
            if saved:
                small.unlink(missing_ok=True)
        if saved is None and enlarge and rtx_upscale.available():
            try:
                saved = rtx_upscale.save_clip(out["frames"], output_dir / f"{req.job_id}_hd.mp4", engine.FPS, sound, full, paste)
            except Exception:  # more than 4x, or the card is busy: the plain resize below always works
                pass
        if saved is None:
            if paste is not None:
                for i, f in enumerate(out["frames"]):
                    out["frames"][i] = paste(torch.from_numpy(f).cuda().permute(2, 0, 1).float(), i).permute(1, 2, 0).cpu().numpy()
            saved = rtx_upscale.save_clip(out["frames"], media_path, engine.FPS, sound)
            if enlarge:
                saved = hires_upscale_media(saved, output_dir / f"{req.job_id}_hd.mp4", *full)
        media_path = saved
        wav.unlink(missing_ok=True)
        return GenerationResult(
            backend=self.name,
            media_path=media_path,
            contact_sheet_path=build_contact_sheet(media_path, output_dir / f"{req.job_id}_sheet.png", duration),
            duration_sec=duration,
            render_ms=int((time.perf_counter() - t0) * 1000),
            provenance={
                "backend": self.name, "gpu_name": info["gpu_name"], "accel_profile": req.accel_profile, "seed": req.seed, "steps": steps,
                "model_path": req.reference_model_path or req.model_path, "vae_path": req.vae_path, "audio_vae_path": req.audio_vae_path,
                "text_encoders": req.text_encoders, "lora_paths": req.lora_paths or [], "resident_blocks": out["resident_blocks"],
                "faces_redrawn": len(out.get("faces") or []),
                "scheduler": "FlowMatchEulerDiscreteScheduler" if ltx else "MiniMaxH3Scheduler", "sound": True, **detail,
            },
        )

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
        *,
        accel_profile: str | None = None,
        vram_profile: str | None = None,
        pipeline_manager: object | None = None,
        stack_key: str | None = None,
    ) -> GenerationResult:
        accel_profile = accel_profile or req.accel_profile or "balanced"
        info = self.probe()
        if not info["available"]:
            raise RuntimeError(f"torch_cuda unavailable: {info['reason']}")

        if not req.model_path:
            raise ValueError("torch_cuda requires a registered model_path (local folder or Hugging Face repo id)")

        import torch  # type: ignore[import-not-found]
        import diffusers  # type: ignore[import-not-found]
        from diffusers.utils import export_to_video  # type: ignore[import-not-found]

        # NVIDIA's maths library keeps 8 MB from its first call on. Claimed here it gets its own corner; claimed
        # between the model weights it would hold 1.5 GB of the card for good.
        first = torch.ones(2, 2, device="cuda", dtype=torch.bfloat16)
        first @ first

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
        # The server registers the resolved stack just before calling us; without its key the pipeline is never reused.
        active = getattr(pm, "active_stack", None)
        if stack_key is None and active is not None and active.diffusion_path == req.model_path:
            stack_key = active.stack_key
        eff_key = stack_key or f"{req.model_path}|{req.vae_path or ''}|{sorted((req.text_encoders or {}).items())}|{sorted(req.lora_paths or [])}"
        pipe = pm.get_pipe_handle(eff_key) if pm is not None and hasattr(pm, "get_pipe_handle") else None
        cache_hit = pipe is not None
        applied_accel: list[str] = []
        loaded_modules: list[str] = ["diffusion"]
        skipped_modules: list[str] = []
        active_scheduler: str | None = None
        preset = req.inference_preset or {}
        eff_guidance: float | None = float(preset["guidance_scale"]) if preset.get("guidance_scale") is not None else None
        sage_patched = False

        model_p = Path(req.model_path)
        arch = (req.architecture or "").lower()
        native = False
        if model_p.is_file():
            blocker = run_blocker(arch, req.model_path, req.vae_path, req.text_encoders)
            if blocker:
                raise RuntimeError(f"MythicFrame cannot run {model_p.name}: {blocker}.")
            native = arch in ("z-image", "wan")
            if native and use_directml:
                raise RuntimeError(f"{model_p.name} needs an NVIDIA GPU as a single file.")
            if pipe is None:
                _check_free_vram(QWEN_FREE_MIB if arch == "qwen-image" else MIN_FREE_MIB)
        if native:
            from engine.backends import native_loader

        if req.end_image and arch != "minimax-h3":
            raise ValueError("Only MiniMax H3 can end on a chosen photo")
        if req.task == "t2i" and req.start_image and arch not in ("sensenova", "qwen-image"):
            raise ValueError("Only SenseNova and Qwen-Image can change a photo")
        photos = [p for p in (req.start_image, req.end_image) if p]
        if req.task == "i2v" and (not photos or not all(Path(p).is_file() for p in photos)):
            raise ValueError("Image-to-video needs a start image")
        big_wan = wan_kind(req.model_path) if arch == "wan" and model_p.is_file() else None
        if big_wan == "text" and req.task == "i2v":
            raise ValueError(f"{model_p.name} starts from text only; choose a model that starts from a photo")
        if big_wan == "photo" and req.task != "i2v":
            raise ValueError(f"{model_p.name} needs a start photo")
        steps = max(4, int(req.steps))
        speed_up = distilled_steps(req.lora_paths, req.model_path)
        if speed_up is not None:  # these LoRAs are trained for few steps without guidance; more makes it worse
            steps, eff_guidance = min(steps, speed_up), (1.0 if arch == "wan" else eff_guidance)
        else:
            steps = max(steps, MIN_STEPS.get(arch, 4))  # 4 steps without a speed-up LoRA gave a nearly black Wan clip and noisy H3
        if model_p.is_file() and arch in ("minimax-h3", "ltx"):
            return self._generate_with_sound(req, arch, output_dir, progress_cb, info, vcfg, steps, t0)
        if arch in ("sensenova", "qwen-image"):
            full = 5.0 if arch == "qwen-image" else 4.0
            return self._generate_photo(req, arch, output_dir, progress_cb, info, accel_profile, steps, 1.0 if speed_up is not None else eff_guidance or full, t0)
        embeds: dict = {}
        if native:
            from engine.config import EngineConfig

            encoder_path = (req.text_encoders or {})[native_loader.FAMILIES[arch][0]]
            embeds = native_loader.encode_prompts(
                pipe, arch, encoder_path, req.prompt, req.negative_prompt, EngineConfig().data_dir
            )
            if progress_cb:
                progress_cb(0.15)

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

                if native:
                    pipe = native_loader.load_pipeline(arch, req.model_path, req.vae_path, req.lora_paths or [])
                    loaded_modules += ["vae", "text_encoder"]
                    active_scheduler = type(pipe.scheduler).__name__
                    loaded_modules += [f"lora:{Path(lp).name}" for lp in req.lora_paths or []]
                elif model_p.is_file() and hasattr(loader_cls, "from_single_file"):
                    pipe = loader_cls.from_single_file(str(model_p), torch_dtype=dtype)
                else:
                    pipe = loader_cls.from_pretrained(req.model_path, torch_dtype=dtype)

                if req.vae_path and not native:
                    ok_vae, vae_note = _safe_inject_vae(pipe, req.vae_path, dtype, diffusers)
                    if ok_vae:
                        loaded_modules.append("vae")
                    elif vae_note:
                        skipped_modules.append(vae_note)

                if not native:
                    aux_loaded, aux_skipped = _safe_inject_aux_modules(pipe, req, dtype, diffusers)
                    loaded_modules.extend(aux_loaded)
                    skipped_modules.extend(aux_skipped)

                    lora_loaded, lora_skipped = _safe_load_loras(pipe, req.lora_paths)
                    loaded_modules.extend(lora_loaded)
                    skipped_modules.extend(lora_skipped)

                    active_scheduler = _configure_scheduler(pipe, req.architecture, preset, diffusers)

                if not native and accel_profile in ("turbo", "fast", "balanced") and not use_directml and vcfg["max_vram_mib"] <= 16500:
                    if _try_quantize_fp8(pipe):
                        applied_accel.append("fp8_torchao")
                        if prof_name == "16gb-rtx4080":
                            vcfg = {**vcfg, "offload": "none"}

                if vcfg.get("attention_slicing") and hasattr(pipe, "enable_attention_slicing"):
                    try:
                        pipe.enable_attention_slicing("auto")
                        applied_accel.append("attention_slicing")
                    except Exception:
                        pass

                if native:
                    pass  # already placed on the GPU part by part
                elif use_directml:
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

                from engine.config import _probe_system_ram

                ram_info = _probe_system_ram()
                if pm is not None and hasattr(pm, "set_pipe_handle") and ram_info.get("ram_tier") != "8gb":
                    pm.set_pipe_handle(eff_key, pipe)

            if acfg.get("use_tf32") and not use_directml and torch.cuda.is_available():
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    # cudnn.benchmark stays off: its trial runs add ~5 GB of VRAM to the first decode.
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
                    if hasattr(pipe, "enable_sequential_cpu_offload") and not big_wan:  # that one is streamed already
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

            if native and arch == "z-image":
                # A 12 GB Z-Image file leaves no room to turn the result into a picture: Windows then swaps for minutes. It steps aside for that moment.
                pipe.transformer.to("cuda")
                decode = type(pipe.vae).decode

                def _decode(*args, **kw):
                    if torch.cuda.mem_get_info()[0] < 4 * 1024**3:
                        pipe.transformer.to("cpu")
                        torch.cuda.empty_cache()
                    return decode(pipe.vae, *args, **kw)

                pipe.vae.decode = _decode

            hd_plan = video_size_plan(req, req.architecture, accel_profile, vcfg) if req.task != "t2i" else compute_turbo_hd_plan(
                req.width,
                req.height,
                req.task,
                req.architecture,
                accel_profile,
                hires_fix=bool(getattr(req, "hires_fix", False)),
                native_cap=vcfg.get("native_photo_cap"),
            )
            gen_w, gen_h = hd_plan["gen_width"], hd_plan["gen_height"]
            if hd_plan["upscale_needed"]:
                applied_accel.append("turbo_hd_2stage")

            oom_recovered = False
            if req.task == "i2v" and arch == "wan" and not isinstance(pipe, diffusers.WanImageToVideoPipeline):
                parts = {k: v for k, v in pipe.components.items() if k != "transformer_2"}
                pipe = diffusers.WanImageToVideoPipeline(**parts, expand_timesteps=bool(pipe.config.expand_timesteps))
            try:
                call_params = set(inspect.signature(pipe.__call__).parameters)
            except Exception:
                call_params = set()
            faces_redrawn, detail = 0, {}
            with torch.inference_mode():
                if req.task == "t2i":
                    img_kwargs: dict = {
                        "prompt": req.prompt,
                        "negative_prompt": req.negative_prompt or None,
                        "width": gen_w,
                        "height": gen_h,
                        "num_inference_steps": steps,
                        "generator": gen,
                        "callback_on_step_end": _step_cb,
                    }
                    if eff_guidance is not None and "guidance_scale" in call_params:
                        img_kwargs["guidance_scale"] = eff_guidance
                    if embeds:
                        img_kwargs.update(embeds, prompt=None, negative_prompt=None)
                    out, oom_recovered = _call_pipe(img_kwargs)
                    media_path = output_dir / f"{req.job_id}.png"
                    out.images[0].save(media_path)
                    if hd_plan["upscale_needed"]:
                        up_path = output_dir / f"{req.job_id}_hd.png"
                        hires_upscale_media(media_path, up_path, hd_plan["target_width"], hd_plan["target_height"])
                        media_path = up_path
                    sheet_path = None
                    out_dur = 0.0
                else:
                    # The big Wan files know movement at 16 frames a second; at 24 it would play too fast. Films bring every clip to 24.
                    fps = 16 if arch == "wan" and wan_kind(str(model_p)) else req.fps
                    num_frames = max(9, int(round(req.duration_sec * fps)))
                    vid_kwargs: dict = {
                        "prompt": req.prompt,
                        "negative_prompt": req.negative_prompt or None,
                        "width": gen_w,
                        "height": gen_h,
                        "num_frames": num_frames,
                        "num_inference_steps": steps,
                        "generator": gen,
                        "callback_on_step_end": _step_cb,
                    }
                    if eff_guidance is not None and "guidance_scale" in call_params:
                        vid_kwargs["guidance_scale"] = eff_guidance
                    if req.task == "i2v":
                        if "image" not in call_params:
                            raise RuntimeError(f"{model_p.name} cannot animate a start image; use Text to Video or another model.")
                        from PIL import Image, ImageOps  # type: ignore[import-not-found]

                        # Crop to the output shape instead of stretching the picture.
                        vid_kwargs["image"] = ImageOps.fit(Image.open(req.start_image).convert("RGB"), (gen_w, gen_h))
                    if embeds:
                        vid_kwargs.update(embeds, prompt=None, negative_prompt=None)
                    out, oom_recovered = _call_pipe(vid_kwargs)
                    frames_out = out.frames[0]
                    if (
                        arch == "wan"
                        and req.task == "i2v"
                        and req.face_finder
                        and Path(req.face_finder).is_file()
                        and req.start_image
                        and Path(req.start_image).is_file()
                        and accel_profile != "quality"
                    ):
                        try:
                            import numpy as np
                            from PIL import Image
                            from engine.backends import face_fix

                            arr = np.stack([np.asarray(f) for f in frames_out])
                            if arr.dtype != np.float32:
                                arr = arr.astype(np.float32) / (255.0 if arr.max() > 1.0 else 1.0)
                            pics = torch.from_numpy(arr).permute(0, 3, 1, 2)
                            finder = face_fix.load_finder(req.face_finder)
                            people = face_fix.follow([face_fix.find_faces(finder, f.cuda().float()) for f in pics])
                            del finder
                            windows = [p for p in people if float(p[:, 2].median()) < 160][:1]
                            if windows:
                                w0 = windows[0]
                                src_img = Image.open(req.start_image).convert("RGB")
                                src_t = torch.from_numpy(np.array(src_img)).cuda().permute(2, 0, 1).float() / 255.0
                                k = min(src_t.shape[2] / gen_w, src_t.shape[1] / gen_h)
                                place = w0[0] * k + torch.tensor([(src_t.shape[2] - gen_w * k) / 2, (src_t.shape[1] - gen_h * k) / 2, 0.0])
                                sz = 480
                                crop = (face_fix.cut(src_t, place, size=sz) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                                close_kw = {**vid_kwargs, "width": sz, "height": sz, "image": Image.fromarray(crop)}
                                close_out, _ = _call_pipe(close_kw)
                                c_arr = np.stack([np.asarray(f) for f in close_out.frames[0]])
                                if c_arr.dtype == np.float32 or c_arr.max() <= 1.0:
                                    c_arr = (c_arr * 255.0).round().clip(0, 255).astype(np.uint8)
                                c_u8 = torch.from_numpy(c_arr).permute(0, 3, 1, 2)
                                face_entry = [{"frames": c_u8, "windows": w0, "strength": 1.0}]
                                blended = [
                                    (face_fix.paste_all(pics[i].cuda(), i, face_entry, gen_w, gen_h).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                                    for i in range(len(pics))
                                ]
                                frames_out = [Image.fromarray(f) for f in blended]
                                faces_redrawn = 1
                        except Exception:
                            pass
                    media_path = output_dir / f"{req.job_id}.mp4"
                    export_to_video(frames_out, str(media_path), fps=fps)
                    if hd_plan["upscale_needed"]:
                        up_path = output_dir / f"{req.job_id}_hd.mp4"
                        full, done = (hd_plan["target_width"], hd_plan["target_height"]), None
                        if req.detail_files:  # it needs the card for itself, so the video model leaves first
                            pipe = out = close_out = frames_out = None
                            if big_wan:
                                from engine.backends import weight_stream

                                weight_stream.close_streams()
                                weight_stream.RAM.release()
                            if pm is not None and hasattr(pm, "unload_all"):
                                pm.unload_all()
                            gc.collect()
                            torch.cuda.empty_cache()
                            done, detail = _add_detail(req, media_path, up_path, full)
                        if done is None:
                            hires_upscale_media(media_path, up_path, *full)
                        media_path = up_path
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
                    "steps": steps,
                    "model_path": req.model_path,
                    "vae_path": req.vae_path,
                    "text_encoders": req.text_encoders or {},
                    "lora_paths": req.lora_paths or [],
                    "loaded_modules": loaded_modules,
                    "skipped_modules": skipped_modules,
                    "scheduler": active_scheduler,
                    "guidance_scale": eff_guidance,
                    "cache_hit": cache_hit,
                    "oom_recovered": oom_recovered,
                    "faces_redrawn": faces_redrawn,
                    **detail,
                },
            )
        finally:
            if sage_patched:
                _restore_attention()
            # The big Wan 2.2 models hold up to ~20 GB of CPU RAM; release immediately after render so local LLMs (Qwen4) can load.
            if big_wan or (arch == "wan" and req.model_path.lower().endswith(".gguf")):
                from engine.backends import weight_stream

                weight_stream.close_streams()
                weight_stream.RAM.release()
                if pm is not None and hasattr(pm, "unload_all"):
                    pm.unload_all()
                if pipe is not None:
                    del pipe
                gc.collect()
                if not use_directml and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elif pm is None:
                if pipe is not None:
                    del pipe
                if not use_directml and torch.cuda.is_available():
                    torch.cuda.empty_cache()
