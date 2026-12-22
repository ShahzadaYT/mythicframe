"""Pluggable backend router (SwarmUI pattern): always prefers local engines first."""

from __future__ import annotations

from pathlib import Path

from engine.backends.base import EngineBackend
from engine.backends.ffmpeg_local import FfmpegLocalBackend
from engine.backends.remote_api import RemoteApiBackend
from engine.backends.sd_cpp import SdCppBackend
from engine.backends.torch_cuda import TorchCudaBackend


class BackendRegistry:
    """Maintains available generation backends ordered by local-first capability."""

    def __init__(self, providers_file: Path | None = None) -> None:
        self._backends: list[EngineBackend] = [
            TorchCudaBackend(),
            SdCppBackend(),
            FfmpegLocalBackend(),
            RemoteApiBackend(providers_file),
        ]
        self._by_name: dict[str, EngineBackend] = {b.name: b for b in self._backends}

    def list_status(self) -> list[dict]:
        return [b.probe() for b in self._backends]

    def resolve(self, preferred: str = "auto") -> EngineBackend:
        if preferred and preferred != "auto":
            backend = self._by_name.get(preferred)
            if backend is None:
                raise ValueError(f"Unknown backend: {preferred}")
            if not backend.probe().get("available"):
                raise RuntimeError(f"Requested backend '{preferred}' is not available on this host")
            return backend

        for backend in self._backends:
            if not getattr(backend, "auto_eligible", True):
                continue
            if backend.probe().get("available"):
                return backend
        raise RuntimeError("No local generation backend is available (install ffmpeg, sd-cli, or CUDA stack)")
