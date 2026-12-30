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


def _chat_model_on(smi: str) -> bool:
    """Whether llama-server (Tandemind, Unsloth, llama.cpp) has a model on the graphics card now."""
    try:
        out = subprocess.check_output([smi, "--query-compute-apps=process_name", "--format=csv,noheader"], stderr=subprocess.DEVNULL, timeout=3, text=True, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return False
    return "llama-server" in out.lower()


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
            "chat_model": _chat_model_on(exe),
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


def _probe_system_ram() -> dict:
    """Detect total and available system RAM (stdlib only) and map to 8gb / 16gb / 32gb+ tier."""
    total_bytes = 0
    avail_bytes = 0
    if platform.system().lower() == "windows":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_bytes = int(stat.ullTotalPhys)
                avail_bytes = int(stat.ullAvailPhys)
        except Exception:
            total_bytes = 0
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("MemTotal:"):
                        total_bytes = int(ln.split()[1]) * 1024
                    elif ln.startswith("MemAvailable:"):
                        avail_bytes = int(ln.split()[1]) * 1024
        except OSError:
            try:
                total_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except (AttributeError, ValueError, OSError):
                total_bytes = 0

    ram_total_gb = round(total_bytes / (1024**3), 1) if total_bytes > 0 else 16.0
    ram_avail_gb = round(avail_bytes / (1024**3), 1) if avail_bytes > 0 else 0.0
    if ram_total_gb <= 10.5:
        ram_tier = "8gb"
    elif ram_total_gb <= 20.5:
        ram_tier = "16gb"
    else:
        ram_tier = "32gb+"
    return {"ram_total_gb": ram_total_gb, "ram_avail_gb": ram_avail_gb, "ram_tier": ram_tier}


_TIER_TUNING: dict[str, dict] = {
    "4gb-ultra-low": {
        "native_video_cap": 480,
        "native_photo_cap": 768,
        "attention_slicing": True,
        "recommended_quant": "Q4_K_M / Q3_K_M GGUF",
    },
    "igpu-low": {
        "native_video_cap": 480,
        "native_photo_cap": 768,
        "attention_slicing": True,
        "recommended_quant": "Q4_K_M / Q3_K_M GGUF",
    },
    "8gb-low": {
        "native_video_cap": 576,
        "native_photo_cap": 1024,
        "attention_slicing": True,
        "recommended_quant": "FP8 / Q4_K_M GGUF",
    },
    "12gb-balanced": {
        "native_video_cap": 720,
        "native_photo_cap": 1024,
        "attention_slicing": False,
        "recommended_quant": "FP8 / Q6_K GGUF",
    },
    "16gb-rtx4080": {
        "native_video_cap": 720,
        "native_photo_cap": 1280,
        "attention_slicing": False,
        "recommended_quant": "FP8 Resident / Q8_0",
    },
    "amd-rocm": {
        "native_video_cap": 720,
        "native_photo_cap": 1280,
        "attention_slicing": False,
        "recommended_quant": "FP8 Resident / Q8_0",
    },
    "amd-vulkan-dml": {
        "native_video_cap": 576,
        "native_photo_cap": 1024,
        "attention_slicing": True,
        "recommended_quant": "FP16 / Q4_K_M GGUF",
    },
    "24gb-fast": {
        "native_video_cap": 1080,
        "native_photo_cap": 1536,
        "attention_slicing": False,
        "recommended_quant": "BF16 Native",
    },
}


def _apply_ram_and_tier_tuning(prof: dict, mem: dict, *, has_sd_cpp: bool) -> dict:
    ram_total_gb = float(mem.get("ram_total_gb") or 16.0)
    ram_tier = str(mem.get("ram_tier") or ("8gb" if ram_total_gb <= 10.5 else ("16gb" if ram_total_gb <= 20.5 else "32gb+")))
    tier = _TIER_TUNING.get(prof["vram_profile"], _TIER_TUNING["8gb-low"])
    out = {**prof, **tier, "ram_total_gb": ram_total_gb, "ram_tier": ram_tier}
    if ram_tier == "8gb":
        out["keep_warm_cache"] = False
        out["prompt_cache_max"] = 4
        out["ram_guard"] = "strict-8gb"
        out["offload"] = "sequential"
        if has_sd_cpp and float(out.get("vram_gb") or 0.0) <= 8.5:
            out["recommended_backend"] = "sd_cpp"
    elif ram_tier == "16gb":
        out["keep_warm_cache"] = True
        out["prompt_cache_max"] = 12
        out["ram_guard"] = "balanced-16gb"
    else:
        out["keep_warm_cache"] = True
        out["prompt_cache_max"] = 32
        out["ram_guard"] = "full-32gb+"
    return out


def recommend_gpu_profile(hw: dict) -> dict:
    """Compute optimal backend, precision, offload, and VRAM×RAM profile for NVIDIA, AMD, Intel, or CPU."""
    nvidia = hw.get("nvidia")
    rocm = hw.get("rocm")
    gpus = hw.get("gpus") or []
    pkgs = hw.get("packages") or {}
    has_sd_cpp = bool(hw.get("sd_cpp"))
    mem = hw.get("memory") or {"ram_total_gb": 16.0, "ram_tier": "16gb"}

    if nvidia:
        vram_mib = int(nvidia.get("vram_total_mib") or 0)
        vram_gb = round(vram_mib / 1024.0, 1) if vram_mib else 0.0
        if vram_mib and vram_mib <= 5200:
            vp, offload = "4gb-ultra-low", "sequential"
        elif vram_mib and vram_mib <= 9000:
            vp, offload = "8gb-low", "sequential"
        elif vram_mib and vram_mib <= 13500:
            vp, offload = "12gb-balanced", "sequential"
        elif vram_mib and vram_mib <= 18000:
            vp, offload = "16gb-rtx4080", "model"
        else:
            vp, offload = "24gb-fast", "none"
        return _apply_ram_and_tier_tuning(
            {
                "vendor": "nvidia",
                "gpu_name": nvidia.get("name", "NVIDIA GPU"),
                "vram_gb": vram_gb,
                "recommended_backend": "torch_cuda" if (pkgs.get("cuda") and pkgs.get("diffusers")) else ("sd_cpp" if has_sd_cpp else "ffmpeg_local"),
                "vram_profile": vp,
                "precision": "bf16",
                "offload": offload,
                "notes": "NVIDIA CUDA auto-profile (VRAM×RAM tuned + VAE tiling + optional SageAttention/cache-dit/FP8).",
            },
            mem,
            has_sd_cpp=has_sd_cpp,
        )

    amd_gpu = next((g for g in gpus if any(t in g.get("name", "").lower() for t in ("amd", "radeon"))), None)
    if rocm or amd_gpu:
        name = (rocm or {}).get("name") or (amd_gpu or {}).get("name") or "AMD Radeon GPU"
        vram_mib = (amd_gpu or {}).get("vram_mib") or 0
        vram_gb = round(vram_mib / 1024.0, 1) if vram_mib else 0.0
        has_accel = bool(pkgs.get("rocm") or pkgs.get("directml")) and bool(pkgs.get("diffusers"))
        vp = "amd-rocm" if (rocm or pkgs.get("rocm")) else ("4gb-ultra-low" if (0 < vram_mib <= 5200) else "amd-vulkan-dml")
        return _apply_ram_and_tier_tuning(
            {
                "vendor": "amd",
                "gpu_name": name,
                "vram_gb": vram_gb,
                "recommended_backend": "torch_cuda" if has_accel else ("sd_cpp" if has_sd_cpp else "ffmpeg_local"),
                "vram_profile": vp,
                "precision": "fp16",
                "offload": "sequential" if vp == "4gb-ultra-low" else "model",
                "notes": "AMD Radeon profile (ROCm / DirectML fp16 or Vulkan GGUF via sd-cli).",
            },
            mem,
            has_sd_cpp=has_sd_cpp,
        )

    intel_gpu = next((g for g in gpus if "intel" in g.get("name", "").lower()), None)
    if intel_gpu:
        return _apply_ram_and_tier_tuning(
            {
                "vendor": "intel",
                "gpu_name": intel_gpu.get("name", "Intel GPU"),
                "vram_gb": 0.0,
                "recommended_backend": "sd_cpp" if has_sd_cpp else "ffmpeg_local",
                "vram_profile": "igpu-low",
                "precision": "fp16",
                "offload": "sequential",
                "notes": "Intel iGPU/Arc profile (Vulkan GGUF via sd-cli or local FFmpeg preview).",
            },
            mem,
            has_sd_cpp=has_sd_cpp,
        )

    return _apply_ram_and_tier_tuning(
        {
            "vendor": "cpu",
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "recommended_backend": "sd_cpp" if has_sd_cpp else "ffmpeg_local",
            "vram_profile": "igpu-low",
            "precision": "fp16",
            "offload": "sequential",
            "notes": "CPU / iGPU safe mode (zero extra dependencies).",
        },
        mem,
        has_sd_cpp=has_sd_cpp,
    )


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

    from engine.backends.sd_cpp import find_sd_cli  # here, not on top: the backends import this file

    hw = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "sd_cpp": find_sd_cli(),
        "nvidia": nvidia,
        "rocm": rocm,
        "gpus": gpus,
        "memory": _probe_system_ram(),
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
