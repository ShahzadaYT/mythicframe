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

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult, GpuBusy
from engine.backends.ffmpeg_local import build_contact_sheet
from engine.pipeline import MIN_STEPS, compute_turbo_hd_plan, distilled_steps, run_blocker
from engine.timeline import hires_upscale_media

MIN_FREE_MIB = 5000  # below this even streaming spills into shared memory, which slows every program on the card


QWEN_FREE_MIB = 10500  # Qwen-Image's text reader (Qwen3-VL 8B) has to fit on the card in one piece


def _check_free_vram(needed: int = MIN_FREE_MIB) -> None:
    from engine.config import _probe_nvidia_smi

    card = _probe_nvidia_smi() or {}
    free = card.get("vram_free_mib")
    if free is not None and free < needed:
        if card.get("vram_total_mib", needed) < needed:  # waiting would never help
            raise RuntimeError(f"This graphics card is too small: a render needs {needed / 1024:.0f} GB of free memory.")
        raise GpuBusy(free, needed)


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


def video_size_plan(req, arch: str | None, profile: str, vcfg: dict) -> dict:
    """The size to generate at. Quality makes real pixels up to 1280; the faster profiles go smaller and enlarge."""
    full = vcfg.get("quality_video_cap") if profile == "quality" else None
    return compute_turbo_hd_plan(
        req.width, req.height, req.task, arch, profile,
        hires_fix=bool(req.hires_fix) and not full, native_cap=full or vcfg.get("native_video_cap"),
    )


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


def add_sound(video: Path, wav: Path, out: Path, duration: float) -> None:
    """Join picture and sound, fitting the sound to the picture. (-shortest with a copied picture drops the last frames.)"""
    import subprocess

    res = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-af", f"apad=whole_dur={duration:.6f},atrim=end={duration:.6f}", str(out)],
        capture_output=True, text=True, timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Could not add the sound track: {res.stderr[-300:]}")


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

        from diffusers.utils import export_to_video  # type: ignore[import-not-found]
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
                "face_finder": req.face_finder if steps >= 8 else None,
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
        silent, wav = output_dir / f"{req.job_id}_silent.mp4", output_dir / f"{req.job_id}.wav"
        media_path = output_dir / f"{req.job_id}.mp4"
        paste, enlarge = None, plan["upscale_needed"]
        if out.get("faces"):
            def paste(frame, number):
                return face_fix.paste_all(frame, number, out["faces"], *size)

            if not (enlarge and rtx_upscale.available()):  # FFmpeg enlarges the whole clip at once, so the faces go in before
                for i, f in enumerate(out["frames"]):
                    out["frames"][i] = paste(torch.from_numpy(f).cuda().permute(2, 0, 1).float(), i).permute(1, 2, 0).cpu().numpy()
                paste = None
        export_to_video(list(out["frames"]), str(silent), fps=engine.FPS, quality=9)  # the usual 5 smears fine detail, and the next shot may go on from this file
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(audio.shape[0])
            f.setsampwidth(2)
            f.setframerate(out["sampling_rate"])
            f.writeframes((audio.clamp(-1, 1) * 32767).short().T.contiguous().numpy().tobytes())
        if req.source_video:  # the clip keeps its own sound
            import subprocess

            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{req.source_start:.3f}", "-i", req.source_video, "-i", str(silent), "-map", "1:v", "-map", "0:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-t", f"{len(out['frames']) / engine.FPS:.6f}", str(media_path)],
                capture_output=True, text=True, timeout=300, check=True,
            )
        else:
            add_sound(silent, wav, media_path, len(out["frames"]) / engine.FPS)
        silent.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
        if plan["upscale_needed"]:
            media_path = hires_upscale_media(media_path, output_dir / f"{req.job_id}_hd.mp4", plan["target_width"], plan["target_height"], paste)
        duration = len(out["frames"]) / engine.FPS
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
                "scheduler": "FlowMatchEulerDiscreteScheduler" if ltx else "MiniMaxH3Scheduler", "sound": True,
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
        steps = max(4, int(req.steps))
        speed_up = distilled_steps(req.lora_paths)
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
            if req.task == "i2v" and arch == "wan":
                parts = {k: v for k, v in pipe.components.items() if k != "transformer_2"}
                pipe = diffusers.WanImageToVideoPipeline(**parts, expand_timesteps=bool(pipe.config.expand_timesteps))
            try:
                call_params = set(inspect.signature(pipe.__call__).parameters)
            except Exception:
                call_params = set()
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
                    num_frames = max(9, int(round(req.duration_sec * req.fps)))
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
                    media_path = output_dir / f"{req.job_id}.mp4"
                    export_to_video(out.frames[0], str(media_path), fps=req.fps)
                    if hd_plan["upscale_needed"]:
                        up_path = output_dir / f"{req.job_id}_hd.mp4"
                        hires_upscale_media(media_path, up_path, hd_plan["target_width"], hd_plan["target_height"])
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
