"""Strictly opt-in Cloud API & LAN GPU backend (stdlib only, Apache-2.0).

Local backends ALWAYS stay 1st (`auto_eligible = False`). This backend runs only when a user
explicitly picks an `api:<provider>:<model>` target or passes `backend="remote_api"`.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
from urllib import error as urlerror
from urllib import request as urlrequest

from engine.backends.base import EngineBackend, GenerationRequest, GenerationResult
from engine.backends.ffmpeg_local import build_contact_sheet

PROVIDER_CATALOG: list[dict[str, Any]] = [
    {
        "id": "fal",
        "name": "fal.ai",
        "env_var": "FAL_KEY",
        "default_base_url": "https://queue.fal.run",
        "requires_key": True,
        "requires_url": False,
        "description": "Fast queue-based cloud video & image models (Kling, Wan, LTX, FLUX).",
        "models": [
            {"id": "fal-ai/kling-video/v2/master/text-to-video", "name": "Kling 2.0 Master", "kind": "video"},
            {"id": "fal-ai/wan/v2.1/1.3b/text-to-video", "name": "Wan 2.1 Cloud", "kind": "video"},
            {"id": "fal-ai/ltx-video", "name": "LTX-Video Cloud", "kind": "video"},
            {"id": "fal-ai/flux-pro/v1.1", "name": "FLUX 1.1 Pro", "kind": "photo"},
            {"id": "fal-ai/flux/schnell", "name": "FLUX Schnell Cloud", "kind": "photo"},
        ],
    },
    {
        "id": "replicate",
        "name": "Replicate",
        "env_var": "REPLICATE_API_TOKEN",
        "default_base_url": "https://api.replicate.com/v1",
        "requires_key": True,
        "requires_url": False,
        "description": "Prediction API for MiniMax Hailuo, Wan 2.1, FLUX, and Recraft.",
        "models": [
            {"id": "minimax/video-01", "name": "MiniMax Hailuo", "kind": "video"},
            {"id": "wavespeedai/wan-2.1-t2v-480p", "name": "Wan 2.1 (480p)", "kind": "video"},
            {"id": "black-forest-labs/flux-1.1-pro", "name": "FLUX 1.1 Pro", "kind": "photo"},
            {"id": "recraft-ai/recraft-v3", "name": "Recraft v3", "kind": "photo"},
        ],
    },
    {
        "id": "openai",
        "name": "OpenAI / Compatible",
        "env_var": "OPENAI_API_KEY",
        "default_base_url": "https://api.openai.com/v1",
        "requires_key": True,
        "requires_url": False,
        "description": "Any OpenAI-compatible /v1/images/generations endpoint (OpenAI, Together, custom).",
        "models": [
            {"id": "gpt-image-1", "name": "GPT Image 1", "kind": "photo"},
            {"id": "dall-e-3", "name": "DALL-E 3", "kind": "photo"},
        ],
    },
    {
        "id": "minimax",
        "name": "MiniMax Hailuo",
        "env_var": "MINIMAX_API_KEY",
        "default_base_url": "https://api.minimaxi.chat/v1",
        "requires_key": True,
        "requires_url": False,
        "description": "Direct MiniMax Hailuo cloud video generation API.",
        "models": [
            {"id": "MiniMax-Hailuo-02", "name": "Hailuo 02", "kind": "video"},
            {"id": "T2V-01-Director", "name": "T2V-01 Director", "kind": "video"},
        ],
    },
    {
        "id": "lan_gpu",
        "name": "Remote MythicFrame (LAN GPU)",
        "env_var": "MF_LAN_URL",
        "default_base_url": "",
        "requires_key": False,
        "requires_url": True,
        "description": "Offload renders from an iGPU laptop to another MythicFrame PC on your LAN.",
        "models": [
            {"id": "auto", "name": "LAN GPU · Auto Video", "kind": "video"},
            {"id": "auto", "name": "LAN GPU · Auto Photo", "kind": "photo"},
        ],
    },
]

_PROVIDER_BY_ID = {p["id"]: p for p in PROVIDER_CATALOG}


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 4:
        return "****"
    return "****" + key[-4:]


def _http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    from engine.safety import redact_secrets, validate_outbound_url

    url = validate_outbound_url(url)
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urlrequest.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urlerror.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Provider HTTP {exc.code}: {redact_secrets(body)}") from exc
    except Exception as exc:
        raise RuntimeError(f"Provider request failed: {type(exc).__name__}: {redact_secrets(str(exc))}") from exc


def _download_file(url: str, dest: Path, headers: dict[str, str] | None = None, timeout: int = 120) -> Path:
    from engine.safety import validate_outbound_url

    url = validate_outbound_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urlrequest.Request(url, headers=headers or {})
    with urlrequest.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest


def parse_api_model_ref(model_ref: str | None) -> tuple[str, str] | None:
    """Parse 'api:<provider_id>:<model_id>' into (provider_id, model_id)."""
    if not model_ref:
        return None
    s = str(model_ref).strip()
    if not s.startswith("api:"):
        return None
    parts = s.split(":", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


class ProviderStore:
    """Thread-safe local JSON store for opt-in Cloud API / LAN GPU provider configs."""

    def __init__(self, providers_file: Path | None = None) -> None:
        self.providers_file = Path(providers_file) if providers_file else Path(".mythicframe") / "api_providers.json"
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.providers_file.is_file():
                self._data = {}
                return
            try:
                raw = json.loads(self.providers_file.read_text(encoding="utf-8"))
                self._data = raw if isinstance(raw, dict) else {}
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def _persist(self) -> None:
        self.providers_file.parent.mkdir(parents=True, exist_ok=True)
        self.providers_file.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def save_provider(
        self,
        provider_id: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        if provider_id not in _PROVIDER_BY_ID:
            raise KeyError(f"Unknown provider: {provider_id}")
        with self._lock:
            cur = dict(self._data.get(provider_id) or {})
            if api_key is not None and api_key.strip() != "":
                cur["api_key"] = api_key.strip()
            if base_url is not None:
                cur["base_url"] = base_url.strip().rstrip("/")
            cur["enabled"] = bool(enabled)
            self._data[provider_id] = cur
            self._persist()
        return self.get_public(provider_id)

    def clear_provider(self, provider_id: str) -> dict[str, Any]:
        if provider_id not in _PROVIDER_BY_ID:
            raise KeyError(f"Unknown provider: {provider_id}")
        with self._lock:
            self._data.pop(provider_id, None)
            self._persist()
        return self.get_public(provider_id)

    def get_secret(self, provider_id: str) -> str:
        meta = _PROVIDER_BY_ID.get(provider_id)
        if not meta:
            return ""
        with self._lock:
            saved = str((self._data.get(provider_id) or {}).get("api_key") or "").strip()
        if saved:
            return saved
        return os.environ.get(meta["env_var"], "").strip()

    def get_base_url(self, provider_id: str) -> str:
        meta = _PROVIDER_BY_ID.get(provider_id)
        if not meta:
            return ""
        with self._lock:
            saved = str((self._data.get(provider_id) or {}).get("base_url") or "").strip().rstrip("/")
        if saved:
            return saved
        if provider_id == "lan_gpu":
            return os.environ.get(meta["env_var"], "").strip().rstrip("/")
        return str(meta["default_base_url"]).rstrip("/")

    def is_enabled(self, provider_id: str) -> bool:
        with self._lock:
            cur = self._data.get(provider_id)
            if cur is None:
                return True
            return bool(cur.get("enabled", True))

    def is_configured(self, provider_id: str) -> bool:
        meta = _PROVIDER_BY_ID.get(provider_id)
        if not meta or not self.is_enabled(provider_id):
            return False
        if meta["requires_url"] and not self.get_base_url(provider_id):
            return False
        if meta["requires_key"] and not self.get_secret(provider_id):
            return False
        return True

    def get_public(self, provider_id: str) -> dict[str, Any]:
        meta = _PROVIDER_BY_ID[provider_id]
        key = self.get_secret(provider_id) if meta["requires_key"] else self.get_secret(provider_id)
        base_url = self.get_base_url(provider_id)
        return {
            "id": meta["id"],
            "name": meta["name"],
            "env_var": meta["env_var"],
            "description": meta["description"],
            "requires_key": meta["requires_key"],
            "requires_url": meta["requires_url"],
            "default_base_url": meta["default_base_url"],
            "base_url": base_url,
            "enabled": self.is_enabled(provider_id),
            "configured": self.is_configured(provider_id),
            "key_masked": _mask_key(key),
            "models": list(meta["models"]),
        }

    def list_public(self) -> list[dict[str, Any]]:
        return [self.get_public(p["id"]) for p in PROVIDER_CATALOG]

    def list_configured_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for meta in PROVIDER_CATALOG:
            pid = meta["id"]
            if not self.is_configured(pid):
                continue
            for m in meta["models"]:
                out.append(
                    {
                        "id": f"api:{pid}:{m['id']}",
                        "provider": pid,
                        "provider_name": meta["name"],
                        "model": m["id"],
                        "name": f"{m['name']} ({meta['name']})",
                        "kind": m["kind"],
                    }
                )
        return out


class RemoteApiBackend(EngineBackend):
    """Opt-in Cloud API & LAN MythicFrame backend. Never auto-selected over local engines."""

    name = "remote_api"
    kind = "api"
    license = "Apache-2.0"
    required_vram_mib = 0
    auto_eligible = False

    def __init__(self, providers_file: Path | None = None) -> None:
        self.store = ProviderStore(providers_file)

    def probe(self) -> dict[str, Any]:
        configured = [p["id"] for p in self.store.list_public() if p["configured"]]
        return {
            "name": self.name,
            "kind": self.kind,
            "license": self.license,
            "available": bool(configured),
            "configured_providers": configured,
            "reason": (
                f"Opt-in API ready ({', '.join(configured)})"
                if configured
                else "No cloud API or LAN GPU providers configured (optional)"
            ),
        }

    def test_provider(self, provider_id: str) -> dict[str, Any]:
        if provider_id not in _PROVIDER_BY_ID:
            raise KeyError(f"Unknown provider: {provider_id}")
        if not self.store.is_configured(provider_id):
            return {"ok": False, "provider": provider_id, "message": "Provider is not configured yet"}
        base = self.store.get_base_url(provider_id)
        key = self.store.get_secret(provider_id)
        try:
            if provider_id == "lan_gpu":
                info = _http_json("GET", f"{base}/api/health", timeout=5)
                return {
                    "ok": True,
                    "provider": provider_id,
                    "message": f"Connected to {info.get('app', 'MythicFrame')} v{info.get('version', '?')} ({info.get('gpu_class', '?')})",
                }
            if provider_id == "openai":
                _http_json("GET", f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=5)
                return {"ok": True, "provider": provider_id, "message": "OpenAI-compatible endpoint reachable"}
            return {"ok": True, "provider": provider_id, "message": f"{_PROVIDER_BY_ID[provider_id]['name']} credentials saved"}
        except Exception as exc:
            return {"ok": False, "provider": provider_id, "message": str(exc)}

    def _run_openai_compatible(
        self, base: str, key: str, model_id: str, req: GenerationRequest, output_dir: Path
    ) -> tuple[Path, float]:
        size = "1024x1024"
        if req.width > req.height:
            size = "1536x1024" if model_id == "gpt-image-1" else "1792x1024"
        elif req.height > req.width:
            size = "1024x1536" if model_id == "gpt-image-1" else "1024x1792"
        resp = _http_json(
            "POST",
            f"{base}/images/generations",
            headers={"Authorization": f"Bearer {key}"},
            payload={"model": model_id, "prompt": req.prompt, "n": 1, "size": size},
            timeout=120,
        )
        items = resp.get("data") or []
        if not items:
            raise RuntimeError("OpenAI-compatible API returned no images")
        first = items[0]
        out_path = output_dir / f"{req.job_id}.png"
        if first.get("b64_json"):
            out_path.write_bytes(base64.b64decode(first["b64_json"]))
        elif first.get("url"):
            _download_file(str(first["url"]), out_path)
        else:
            raise RuntimeError("OpenAI-compatible API response missing b64_json and url")
        return out_path, 0.0

    def _run_fal(
        self, base: str, key: str, model_id: str, req: GenerationRequest, output_dir: Path
    ) -> tuple[Path, float]:
        hdrs = {"Authorization": f"Key {key}"}
        submit = _http_json(
            "POST",
            f"{base}/{model_id}",
            headers=hdrs,
            payload={"prompt": req.prompt, "seed": int(req.seed)},
            timeout=60,
        )
        status_url = submit.get("status_url")
        response_url = submit.get("response_url")
        result = submit
        if status_url and response_url:
            deadline = time.time() + 300
            while time.time() < deadline:
                st = _http_json("GET", str(status_url), headers=hdrs, timeout=30)
                if st.get("status") == "COMPLETED":
                    result = _http_json("GET", str(response_url), headers=hdrs, timeout=30)
                    break
                if st.get("status") in ("FAILED", "CANCELLED"):
                    raise RuntimeError(f"fal.ai job {st.get('status')}")
                time.sleep(2.0)
        media_url = None
        if isinstance(result.get("video"), dict):
            media_url = result["video"].get("url")
        elif isinstance(result.get("images"), list) and result["images"]:
            media_url = result["images"][0].get("url")
        if not media_url:
            raise RuntimeError("fal.ai response did not include a media URL")
        suffix = ".png" if req.task == "t2i" else ".mp4"
        out_path = output_dir / f"{req.job_id}{suffix}"
        _download_file(str(media_url), out_path)
        return out_path, 0.0 if req.task == "t2i" else req.duration_sec

    def _run_replicate(
        self, base: str, key: str, model_id: str, req: GenerationRequest, output_dir: Path
    ) -> tuple[Path, float]:
        hdrs = {"Authorization": f"Bearer {key}", "Prefer": "wait=60"}
        pred = _http_json(
            "POST",
            f"{base}/models/{model_id}/predictions",
            headers=hdrs,
            payload={"input": {"prompt": req.prompt}},
            timeout=90,
        )
        get_url = (pred.get("urls") or {}).get("get")
        deadline = time.time() + 300
        while pred.get("status") in ("starting", "processing") and get_url and time.time() < deadline:
            time.sleep(2.0)
            pred = _http_json("GET", str(get_url), headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if pred.get("status") not in ("succeeded", None):
            raise RuntimeError(f"Replicate prediction ended with status: {pred.get('status')}")
        output = pred.get("output")
        media_url = output[0] if isinstance(output, list) and output else output
        if not isinstance(media_url, str):
            raise RuntimeError("Replicate response missing output URL")
        suffix = ".png" if req.task == "t2i" else ".mp4"
        out_path = output_dir / f"{req.job_id}{suffix}"
        _download_file(media_url, out_path)
        return out_path, 0.0 if req.task == "t2i" else req.duration_sec

    def _run_minimax(
        self, base: str, key: str, model_id: str, req: GenerationRequest, output_dir: Path
    ) -> tuple[Path, float]:
        hdrs = {"Authorization": f"Bearer {key}"}
        submit = _http_json(
            "POST",
            f"{base}/video_generation",
            headers=hdrs,
            payload={"model": model_id, "prompt": req.prompt},
            timeout=60,
        )
        task_id = submit.get("task_id")
        if not task_id:
            raise RuntimeError("MiniMax API did not return task_id")
        file_id = None
        deadline = time.time() + 300
        while time.time() < deadline:
            q = _http_json("GET", f"{base}/query/video_generation?task_id={task_id}", headers=hdrs, timeout=30)
            if q.get("status") == "Success":
                file_id = q.get("file_id")
                break
            if q.get("status") == "Fail":
                raise RuntimeError("MiniMax video generation failed")
            time.sleep(3.0)
        if not file_id:
            raise RuntimeError("MiniMax video generation timed out")
        finfo = _http_json("GET", f"{base}/files/retrieve?file_id={file_id}", headers=hdrs, timeout=30)
        dl_url = (finfo.get("file") or {}).get("download_url")
        if not dl_url:
            raise RuntimeError("MiniMax file retrieve missing download_url")
        out_path = output_dir / f"{req.job_id}.mp4"
        _download_file(str(dl_url), out_path)
        return out_path, req.duration_sec

    def _run_lan_mythicframe(
        self, base: str, key: str, model_id: str, req: GenerationRequest, output_dir: Path
    ) -> tuple[Path, float]:
        hdrs = {"Authorization": f"Bearer {key}"} if key else {}
        created = _http_json(
            "POST",
            f"{base}/api/quick-create",
            headers=hdrs,
            payload={
                "prompt": req.prompt,
                "task": req.task,
                "width": req.width,
                "height": req.height,
                "duration_sec": req.duration_sec,
                "steps": req.steps,
                "seed": req.seed,
                "model_name": None if model_id == "auto" else model_id,
            },
            timeout=30,
        )
        job_id = (created.get("job") or {}).get("id")
        proj_id = created.get("project_id")
        if not job_id:
            raise RuntimeError("LAN MythicFrame did not return job id")
        deadline = time.time() + 600
        job = {}
        while time.time() < deadline:
            job = _http_json("GET", f"{base}/api/jobs/{job_id}", headers=hdrs, timeout=15)
            if job.get("state") == "done":
                break
            if job.get("state") in ("failed", "cancelled"):
                raise RuntimeError(f"LAN MythicFrame job {job.get('state')}: {job.get('error')}")
            time.sleep(1.0)
        take_id = job.get("take_id")
        media_url = None
        if proj_id:
            proj = _http_json("GET", f"{base}/api/projects/{proj_id}", headers=hdrs, timeout=15)
            for t in proj.get("takes") or []:
                if t.get("id") == take_id:
                    media_url = t.get("media_url")
                    break
        if not media_url:
            raise RuntimeError("LAN MythicFrame job completed without media_url")
        suffix = ".png" if req.task == "t2i" else ".mp4"
        out_path = output_dir / f"{req.job_id}{suffix}"
        _download_file(f"{base}{media_url}", out_path, headers=hdrs)
        return out_path, 0.0 if req.task == "t2i" else req.duration_sec

    def generate(
        self,
        req: GenerationRequest,
        output_dir: Path,
        progress_cb: Callable[[float], None] | None = None,
    ) -> GenerationResult:
        parsed = parse_api_model_ref(req.model_path)
        if not parsed:
            raise ValueError("Select an api:<provider>:<model> target for remote_api")
        provider_id, model_id = parsed
        if provider_id not in _PROVIDER_BY_ID:
            raise ValueError(f"Unknown cloud provider: {provider_id}")
        if not self.store.is_configured(provider_id):
            raise RuntimeError(f"Provider '{provider_id}' is not configured yet (open Engine -> Cloud APIs)")

        output_dir.mkdir(parents=True, exist_ok=True)
        base = self.store.get_base_url(provider_id)
        key = self.store.get_secret(provider_id)
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb(0.15)

        if provider_id == "openai":
            out_path, out_dur = self._run_openai_compatible(base, key, model_id, req, output_dir)
        elif provider_id == "fal":
            out_path, out_dur = self._run_fal(base, key, model_id, req, output_dir)
        elif provider_id == "replicate":
            out_path, out_dur = self._run_replicate(base, key, model_id, req, output_dir)
        elif provider_id == "minimax":
            out_path, out_dur = self._run_minimax(base, key, model_id, req, output_dir)
        elif provider_id == "lan_gpu":
            out_path, out_dur = self._run_lan_mythicframe(base, key, model_id, req, output_dir)
        else:
            raise ValueError(f"Unsupported provider: {provider_id}")

        sheet_path = None
        if out_path.suffix.lower() == ".mp4":
            sheet_path = build_contact_sheet(out_path, output_dir / f"{req.job_id}_sheet.png", req.duration_sec)
        if progress_cb:
            progress_cb(1.0)

        return GenerationResult(
            backend=self.name,
            media_path=out_path,
            contact_sheet_path=sheet_path,
            duration_sec=out_dur,
            render_ms=int((time.perf_counter() - t0) * 1000),
            provenance={
                "backend": self.name,
                "provider": provider_id,
                "model": model_id,
                "task": req.task,
                "seed": req.seed,
                "license": self.license,
            },
        )
