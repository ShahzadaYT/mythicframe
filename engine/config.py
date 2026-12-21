"""Engine configuration and hardware capability probing (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess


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


def probe_hardware() -> dict:
    """Detect local CPU, binaries, NVIDIA GPU, and optional acceleration packages."""
    nvidia = _probe_nvidia_smi()
    torch_installed = _has_module("torch")
    cuda_available = False
    if torch_installed and nvidia is not None:
        try:
            import torch  # type: ignore[import-not-found]

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "sd_cpp": shutil.which("sd-cli") or shutil.which("sd"),
        "nvidia": nvidia,
        "gpu_class": "cuda" if (nvidia or cuda_available) else "igpu-or-cpu",
        "packages": {
            "torch": torch_installed,
            "cuda": cuda_available,
            "diffusers": _has_module("diffusers"),
            "lightx2v": _has_module("lightx2v"),
            "sageattention": _has_module("sageattention"),
            "cache_dit": _has_module("cache_dit"),
            "nunchaku": _has_module("nunchaku"),
        },
    }
