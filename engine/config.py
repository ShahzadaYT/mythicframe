"""Engine configuration and hardware capability probing (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import platform
import json
import shutil
import subprocess
import time

_GPU_CACHE: dict = {"ts": 0.0, "gpus": []}
_GPU_CACHE_TTL_SEC = 60.0


@dataclass
class EngineConfig:
    """Runtime configuration for a MythicFrame instance."""

    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("MF_DATA_DIR", ".mythicframe")))
    host: str = "127.0.0.1"
    port: int = int(os.environ.get("MF_PORT", "4200"))
    gate_mode: str = os.environ.get("MF_GATE_MODE", "report")
    min_vram_mib: int = int(os.environ.get("MF_MIN_VRAM_MIB", "12000"))
    min_commit_headroom_mib: int = int(os.environ.get("MF_MIN_COMMIT_HEADROOM_MIB", "3072"))
    preferred_backend: str = os.environ.get("MF_BACKEND", "auto")
    llm_handoff_url: str | None = os.environ.get("MF_LLM_HANDOFF_URL") or None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "studio.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def lock_file(self) -> Path:
        return self.data_dir / "gpu.lock"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _probe_nvidia_smi() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 4:
            return None
        return {
            "name": parts[0],
            "vram_total_mib": int(float(parts[1])),
            "vram_free_mib": int(float(parts[2])),
            "driver": parts[3],
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _probe_windows_gpus() -> list[dict]:
    """Query Windows GPU adapters via CIM (cached for 60s so /api/health stays fast)."""
    if platform.system().lower() != "windows":
        return []
    now = time.time()
    if _GPU_CACHE["gpus"] and (now - _GPU_CACHE["ts"]) < _GPU_CACHE_TTL_SEC:
        return list(_GPU_CACHE["gpus"])
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return []
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            parsed = [parsed]
        gpus = []
        for item in parsed:
            if not isinstance(item, dict) or not item.get("Name"):
                continue
            ram = item.get("AdapterRAM")
            vram_mib = int(ram // (1024 * 1024)) if isinstance(ram, (int, float)) and ram > 0 else None
            gpus.append({"name": str(item["Name"]).strip(), "vram_mib": vram_mib})
        _GPU_CACHE["ts"] = now
        _GPU_CACHE["gpus"] = gpus
        return list(gpus)
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError):
        return []


def _probe_rocm_smi() -> dict | None:
    exe = shutil.which("rocm-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "--showproductname"], stderr=subprocess.DEVNULL, timeout=3, text=True).strip()
        return {"name": out.splitlines()[0].strip() if out else "AMD ROCm GPU"}
    except (OSError, subprocess.SubprocessError):
        return None


def recommend_gpu_profile(hw: dict) -> dict:
    """Compute optimal backend, precision, offload, and VRAM profile for NVIDIA, AMD, Intel, or CPU."""
    nvidia = hw.get("nvidia")
    rocm = hw.get("rocm")
    gpus = hw.get("gpus") or []
    pkgs = hw.get("packages") or {}
    has_sd_cpp = bool(hw.get("sd_cpp"))

    if nvidia:
        vram_mib = int(nvidia.get("vram_total_mib") or 0)
        vram_gb = round(vram_mib / 1024.0, 1) if vram_mib else 0.0
        if vram_mib and vram_mib <= 9000:
            vp, offload = "8gb-low", "sequential"
        elif vram_mib and vram_mib <= 13500:
            vp, offload = "12gb-balanced", "sequential"
        elif vram_mib and vram_mib <= 18000:
            vp, offload = "16gb-rtx4080", "model"
        else:
            vp, offload = "24gb-fast", "none"
        return {
            "vendor": "nvidia",
            "gpu_name": nvidia.get("name", "NVIDIA GPU"),
            "vram_gb": vram_gb,
            "recommended_backend": "torch_cuda" if (pkgs.get("cuda") and pkgs.get("diffusers")) else ("sd_cpp" if has_sd_cpp else "ffmpeg_local"),
            "vram_profile": vp,
            "precision": "bf16",
            "offload": offload,
            "notes": "NVIDIA CUDA auto-profile (bf16 + VAE tiling + optional SageAttention/cache-dit).",
        }

    amd_gpu = next((g for g in gpus if any(t in g.get("name", "").lower() for t in ("amd", "radeon"))), None)
    if rocm or amd_gpu:
        name = (rocm or {}).get("name") or (amd_gpu or {}).get("name") or "AMD Radeon GPU"
        vram_mib = (amd_gpu or {}).get("vram_mib") or 0
        vram_gb = round(vram_mib / 1024.0, 1) if vram_mib else 0.0
        has_accel = bool(pkgs.get("rocm") or pkgs.get("directml")) and bool(pkgs.get("diffusers"))
        return {
            "vendor": "amd",
            "gpu_name": name,
            "vram_gb": vram_gb,
            "recommended_backend": "torch_cuda" if has_accel else ("sd_cpp" if has_sd_cpp else "ffmpeg_local"),
            "vram_profile": "amd-rocm" if (rocm or pkgs.get("rocm")) else "amd-vulkan-dml",
            "precision": "fp16",
            "offload": "model",
            "notes": "AMD Radeon profile (ROCm / DirectML fp16 or Vulkan GGUF via sd-cli).",
        }

    intel_gpu = next((g for g in gpus if "intel" in g.get("name", "").lower()), None)
    if intel_gpu:
        return {
            "vendor": "intel",
            "gpu_name": intel_gpu.get("name", "Intel GPU"),
            "vram_gb": 0.0,
            "recommended_backend": "sd_cpp" if has_sd_cpp else "ffmpeg_local",
            "vram_profile": "igpu-low",
            "precision": "fp16",
            "offload": "sequential",
            "notes": "Intel iGPU/Arc profile (Vulkan GGUF via sd-cli or local FFmpeg preview).",
        }

    return {
        "vendor": "cpu",
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "recommended_backend": "sd_cpp" if has_sd_cpp else "ffmpeg_local",
        "vram_profile": "igpu-low",
        "precision": "fp16",
        "offload": "sequential",
        "notes": "CPU / iGPU safe mode (zero extra dependencies).",
    }


def probe_hardware() -> dict:
    """Detect local CPU, binaries, NVIDIA/AMD/Intel GPUs, and optional acceleration packages."""
    nvidia = _probe_nvidia_smi()
    rocm = _probe_rocm_smi()
    gpus = _probe_windows_gpus()
    torch_installed = _has_module("torch")
    directml_installed = _has_module("torch_directml")
    cuda_available = False
    rocm_available = False
    if torch_installed:
        try:
            import torch  # type: ignore[import-not-found]

            is_hip = bool(getattr(torch.version, "hip", None))
            if torch.cuda.is_available():
                if is_hip:
                    rocm_available = True
                else:
                    cuda_available = True
        except Exception:
            cuda_available = False
            rocm_available = False

    hw = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "sd_cpp": shutil.which("sd-cli") or shutil.which("sd"),
        "nvidia": nvidia,
        "rocm": rocm,
        "gpus": gpus,
        "gpu_class": "cuda" if (nvidia or cuda_available) else ("amd-rocm" if (rocm or rocm_available) else ("directml" if directml_installed else "igpu-or-cpu")),
        "packages": {
            "torch": torch_installed,
            "cuda": cuda_available,
            "rocm": rocm_available,
            "directml": directml_installed,
            "diffusers": _has_module("diffusers"),
            "lightx2v": _has_module("lightx2v"),
            "sageattention": _has_module("sageattention"),
            "cache_dit": _has_module("cache_dit"),
            "nunchaku": _has_module("nunchaku"),
        },
    }
    prof = recommend_gpu_profile(hw)
    hw["vendor"] = prof["vendor"]
    hw["gpu_profile"] = prof
    return hw
