"""Curated permissive starter model catalog and background downloader."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Callable
from urllib import request as urlrequest

STARTER_MODELS: list[dict] = [
    {
        "id": "wan-2.1-t2v-1.3b",
        "name": "Wan 2.1 T2V (1.3B)",
        "kind": "video",
        "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "vram_gb": 8,
        "size_gb": 5.2,
        "license": "Apache-2.0",
        "notes": "Fast consumer-GPU video starter for 8–16 GB cards.",
    },
    {
        "id": "ltx-video-2b",
        "name": "LTX-Video (2B)",
        "kind": "video",
        "repo_id": "Lightricks/LTX-Video",
        "vram_gb": 10,
        "size_gb": 7.6,
        "license": "Apache-2.0",
        "notes": "Strong speed/quality balance for local T2V and I2V.",
    },
    {
        "id": "flux-1-schnell",
        "name": "FLUX.1 Schnell",
        "kind": "photo",
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "vram_gb": 12,
        "size_gb": 11.9,
        "license": "Apache-2.0",
        "notes": "4-step high-speed still image starter.",
    },
    {
        "id": "z-image-turbo",
        "name": "Z-Image Turbo",
        "kind": "photo",
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "vram_gb": 8,
        "size_gb": 6.2,
        "license": "Apache-2.0",
        "notes": "Lightweight fast local stills & start-frame keyframes.",
    },
]

_STARTER_BY_ID = {m["id"]: m for m in STARTER_MODELS}


class ModelDownloader:
    """Manages background starter model downloads (direct URL or Hugging Face Hub)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, dict] = {}

    def list_catalog(self) -> dict:
        with self._lock:
            return {
                "models": list(STARTER_MODELS),
                "downloads": {k: dict(v) for k, v in self._states.items()},
            }

    def status(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._states.items()}

    def _set_state(self, model_id: str, **fields: object) -> None:
        with self._lock:
            cur = self._states.setdefault(model_id, {"model_id": model_id, "state": "idle", "progress": 0.0})
            cur.update(fields)

    def start_download(
        self,
        model_id: str,
        target_dir: Path,
        *,
        custom_url: str | None = None,
        on_complete: Callable[[Path], None] | None = None,
    ) -> dict:
        meta = _STARTER_BY_ID.get(model_id)
        if not meta and not custom_url:
            raise KeyError(f"Unknown starter model: {model_id}")

        target_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            cur = self._states.get(model_id)
            if cur and cur.get("state") == "downloading":
                return dict(cur)
            self._states[model_id] = {
                "model_id": model_id,
                "name": meta["name"] if meta else model_id,
                "state": "downloading",
                "progress": 0.01,
                "error": None,
                "path": None,
                "started_at": time.time(),
            }

        def _worker() -> None:
            try:
                if custom_url:
                    fname = Path(custom_url.split("?")[0]).name or f"{model_id}.safetensors"
                    dest = target_dir / fname
                    with urlrequest.urlopen(custom_url, timeout=60) as resp:
                        total = int(resp.headers.get("Content-Length") or 0)
                        written = 0
                        with dest.open("wb") as out:
                            while True:
                                chunk = resp.read(256 * 1024)
                                if not chunk:
                                    break
                                out.write(chunk)
                                written += len(chunk)
                                if total > 0:
                                    self._set_state(model_id, progress=min(0.99, written / total))
                    if on_complete:
                        on_complete(dest)
                    self._set_state(model_id, state="done", progress=1.0, path=str(dest))
                    return

                try:
                    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise RuntimeError(
                        "huggingface_hub is not installed yet. Run .\\setup.ps1 on your GPU PC to enable 1-click repo downloads."
                    ) from exc

                dest_dir = target_dir / model_id
                local_path = snapshot_download(
                    repo_id=meta["repo_id"],
                    local_dir=str(dest_dir),
                )
                if on_complete:
                    on_complete(Path(local_path))
                self._set_state(model_id, state="done", progress=1.0, path=str(local_path))
            except Exception as exc:
                self._set_state(model_id, state="failed", error=str(exc))

        threading.Thread(target=_worker, daemon=True, name=f"mf-dl-{model_id}").start()
        with self._lock:
            return dict(self._states[model_id])
