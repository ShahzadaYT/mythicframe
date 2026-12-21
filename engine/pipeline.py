"""Unified Model Pipeline: component auto-pairing (Diffusion + VAE + Text Encoders + LoRA) & smooth hot-switching.

Pure stdlib Python (Apache-2.0). Zero third-party deps required on iGPU/CPU hosts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from engine.models import classify_component_role

MODEL_FAMILIES: dict[str, dict[str, Any]] = {
    "ltx": {
        "kind": "video",
        "vae": "vae-ltx",
        "text_encoders": ["t5xxl"],
        "optional": ["audio_vae", "lora"],
        "diffusers_class": "LTXPipeline",
    },
    "wan": {
        "kind": "video",
        "vae": "vae-wan",
        "text_encoders": ["umt5"],
        "optional": ["lora"],
        "diffusers_class": "WanPipeline",
    },
    "minimax-h3": {
        "kind": "video",
        "vae": "vae-h3",
        "text_encoders": ["qwen"],
        "optional": ["lora"],
        "diffusers_class": "DiffusionPipeline",
    },
    "hunyuan": {
        "kind": "video",
        "vae": "vae-generic",
        "text_encoders": ["clip_l", "llm"],
        "optional": ["lora"],
        "diffusers_class": "HunyuanVideoPipeline",
    },
    "flux": {
        "kind": "photo",
        "vae": "vae-flux",
        "text_encoders": ["clip_l", "t5xxl"],
        "optional": ["lora"],
        "diffusers_class": "FluxPipeline",
    },
    "z-image": {
        "kind": "photo",
        "vae": "vae-flux",
        "text_encoders": ["qwen"],
        "optional": ["lora"],
        "diffusers_class": "DiffusionPipeline",
    },
    "sdxl": {
        "kind": "photo",
        "vae": "vae-sdxl",
        "text_encoders": ["clip_l", "clip_g"],
        "optional": ["lora"],
        "diffusers_class": "StableDiffusionXLPipeline",
    },
}


@dataclass(frozen=True)
class ResolvedStack:
    """Complete, ready-to-load component stack for a single diffusion model."""

    stack_key: str
    model_id: str
    name: str
    architecture: str
    kind: str
    diffusion_path: str
    self_contained: bool
    vae_path: str | None
    audio_vae_path: str | None
    text_encoders: dict[str, str] = field(default_factory=dict)
    lora_paths: list[str] = field(default_factory=list)
    ready: bool = False
    missing_roles: list[str] = field(default_factory=list)
    diffusers_class: str = "DiffusionPipeline"

    def component_map(self) -> dict[str, str]:
        """Flat role->path map used for component-level diffing during switches."""
        cmap: dict[str, str] = {"diffusion": self.diffusion_path}
        if self.vae_path:
            cmap["vae"] = self.vae_path
        if self.audio_vae_path:
            cmap["audio_vae"] = self.audio_vae_path
        for slot, path in sorted(self.text_encoders.items()):
            cmap[f"text_encoder:{slot}"] = path
        for i, lp in enumerate(sorted(self.lora_paths)):
            cmap[f"lora:{i}"] = lp
        return cmap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_stack_key(
    diffusion_path: str,
    vae_path: str | None,
    audio_vae_path: str | None,
    text_encoders: dict[str, str],
    lora_paths: list[str],
) -> str:
    payload = {
        "diffusion": diffusion_path,
        "vae": vae_path,
        "audio_vae": audio_vae_path,
        "text_encoders": dict(sorted(text_encoders.items())),
        "loras": sorted(lora_paths),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _classify_record(m: dict[str, Any]) -> tuple[str, str | None]:
    path_str = str(m.get("path") or "")
    stem = Path(path_str).stem if path_str else str(m.get("name") or "")
    arch = str(m.get("architecture") or "unknown")
    return classify_component_role(arch, stem)


def _pick_vae(target_sub: str, vaes: list[dict[str, Any]]) -> str | None:
    for v in vaes:
        if v.get("component_type") == target_sub:
            return str(v["path"])
    for v in vaes:
        if v.get("component_type") == "vae-generic":
            return str(v["path"])
    return None


def _pick_encoder(slot: str, encoders: list[dict[str, Any]]) -> str | None:
    for e in encoders:
        if e.get("component_type") == slot:
            return str(e["path"])
    if slot == "llm":
        for e in encoders:
            if e.get("component_type") in ("qwen", "gemma", "text-encoder"):
                return str(e["path"])
    return None


def resolve_model_stacks(
    models: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Auto-pair registered diffusion models with compatible VAEs, Text Encoders, Audio VAEs, and LoRAs."""
    ov_map = overrides or {}
    diffusion_models: list[dict[str, Any]] = []
    vaes: list[dict[str, Any]] = []
    text_encoders: list[dict[str, Any]] = []
    audio_vaes: list[dict[str, Any]] = []
    loras: list[dict[str, Any]] = []

    for m in models:
        role, comp_type = _classify_record(m)
        rec = {
            **m,
            "role": role,
            "component_type": comp_type,
        }
        if role == "vae":
            vaes.append(rec)
        elif role == "text_encoder":
            text_encoders.append(rec)
        elif role == "audio_vae":
            audio_vaes.append(rec)
        elif role == "lora":
            loras.append(rec)
        elif role == "diffusion":
            diffusion_models.append(rec)

    stacks: list[dict[str, Any]] = []
    for dm in diffusion_models:
        model_id = str(dm.get("id") or dm.get("name") or dm.get("path"))
        arch = str(dm.get("architecture") or "unknown").lower()
        spec = MODEL_FAMILIES.get(
            arch,
            {
                "kind": "video",
                "vae": "vae-generic",
                "text_encoders": [],
                "optional": ["lora"],
                "diffusers_class": "DiffusionPipeline",
            },
        )
        diff_path = str(dm.get("path") or "")
        self_contained = bool(diff_path) and Path(diff_path).is_dir() and (Path(diff_path) / "model_index.json").is_file()

        ov = ov_map.get(model_id) or {}
        vae_path = ov.get("vae_path") or _pick_vae(spec["vae"], vaes)
        audio_vae_path = str(audio_vaes[0]["path"]) if ("audio_vae" in spec["optional"] and audio_vaes) else None

        enc_map: dict[str, str] = {}
        ov_enc = ov.get("text_encoders") if isinstance(ov.get("text_encoders"), dict) else {}
        for slot in spec["text_encoders"]:
            picked = ov_enc.get(slot) or _pick_encoder(slot, text_encoders)
            if picked:
                enc_map[slot] = str(picked)
        for slot, ep in ov_enc.items():
            if ep and slot not in enc_map:
                enc_map[slot] = str(ep)

        ov_loras = ov.get("lora_paths") if isinstance(ov.get("lora_paths"), list) else []
        lora_paths = [str(x) for x in ov_loras if x]

        missing: list[str] = []
        if not self_contained:
            if not vae_path:
                missing.append(spec["vae"])
            for slot in spec["text_encoders"]:
                if slot not in enc_map:
                    missing.append(f"text_encoder:{slot}")

        stack_key = _compute_stack_key(diff_path, vae_path, audio_vae_path, enc_map, lora_paths)
        resolved = ResolvedStack(
            stack_key=stack_key,
            model_id=model_id,
            name=str(dm.get("name") or Path(diff_path).stem),
            architecture=arch,
            kind=spec["kind"],
            diffusion_path=diff_path,
            self_contained=self_contained,
            vae_path=vae_path,
            audio_vae_path=audio_vae_path,
            text_encoders=enc_map,
            lora_paths=lora_paths,
            ready=len(missing) == 0,
            missing_roles=missing,
            diffusers_class=spec["diffusers_class"],
        )
        stacks.append(resolved.to_dict())

    return {
        "stacks": stacks,
        "components": {
            "vaes": vaes,
            "text_encoders": text_encoders,
            "audio_vaes": audio_vaes,
            "loras": loras,
        },
    }


def resolve_stack_for_request(
    model_ref: str | None,
    models: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> ResolvedStack | None:
    """Find the best matching ResolvedStack for a UI/API/MCP model reference."""
    if not model_ref or str(model_ref).strip().lower() in ("", "auto"):
        return None
    ref = str(model_ref).strip()
    ref_low = ref.lower()
    resolved = resolve_model_stacks(models, overrides)["stacks"]
    for item in resolved:
        if (
            item["model_id"] == ref
            or item["name"].lower() == ref_low
            or item["diffusion_path"] == ref
        ):
            return ResolvedStack(**item)
    for item in resolved:
        if item["architecture"].lower() == ref_low or ref_low.startswith(item["architecture"].lower()):
            return ResolvedStack(**item)
    return None


class PipelineManager:
    """Thread-safe warm pipeline cache & zero-leak model/component switcher."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.active_stack: ResolvedStack | None = None
        self.active_components: dict[str, str] = {}
        self._pipe_handle: Any = None
        self.switch_count: int = 0
        self.cache_hits: int = 0
        self.last_switch_ms: int = 0
        self.history: list[dict[str, Any]] = []

    def _clear_accelerator_memory(self) -> None:
        gc.collect()
        try:
            import sys

            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def prepare_transition(
        self,
        target: ResolvedStack,
        *,
        unload_hook: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        """Prepare VRAM/cache for `target`, reusing matching components and evicting stale ones."""
        with self._lock:
            target_components = target.component_map()
            if self.active_stack is not None and self.active_stack.stack_key == target.stack_key:
                self.cache_hits += 1
                return {
                    "action": "warm_hit",
                    "stack_key": target.stack_key,
                    "reused_components": sorted(self.active_components.keys()),
                    "evicted_components": [],
                    "switch_ms": 0,
                }

            t0 = time.perf_counter()
            reused = sorted(
                k for k, v in target_components.items() if self.active_components.get(k) == v
            )
            evicted = sorted(
                k for k, v in self.active_components.items() if target_components.get(k) != v
            )

            if self._pipe_handle is not None:
                if unload_hook:
                    try:
                        unload_hook(self._pipe_handle)
                    except Exception:
                        pass
                self._pipe_handle = None

            if evicted or self.active_stack is not None:
                self._clear_accelerator_memory()

            switch_ms = int((time.perf_counter() - t0) * 1000)
            prev_name = self.active_stack.name if self.active_stack else None
            self.active_stack = target
            self.active_components = target_components
            self.switch_count += 1
            self.last_switch_ms = switch_ms

            entry = {
                "from": prev_name,
                "to": target.name,
                "architecture": target.architecture,
                "reused": reused,
                "evicted": evicted,
                "switch_ms": switch_ms,
                "at": time.time(),
            }
            self.history.append(entry)
            if len(self.history) > 10:
                self.history = self.history[-10:]

            return {
                "action": "switched" if prev_name else "cold_load",
                "stack_key": target.stack_key,
                "reused_components": reused,
                "evicted_components": evicted,
                "switch_ms": switch_ms,
            }

    def set_pipe_handle(self, stack_key: str, handle: Any) -> None:
        with self._lock:
            if self.active_stack and self.active_stack.stack_key == stack_key:
                self._pipe_handle = handle

    def get_pipe_handle(self, stack_key: str) -> Any | None:
        with self._lock:
            if self.active_stack and self.active_stack.stack_key == stack_key:
                return self._pipe_handle
            return None

    def unload_all(self, unload_hook: Callable[[Any], None] | None = None) -> dict[str, Any]:
        """Evict the active stack and clear accelerator memory."""
        with self._lock:
            evicted = sorted(self.active_components.keys())
            had_stack = self.active_stack is not None or self._pipe_handle is not None
            if self._pipe_handle is not None and unload_hook:
                try:
                    unload_hook(self._pipe_handle)
                except Exception:
                    pass
            self._pipe_handle = None
            self.active_stack = None
            self.active_components = {}
            if had_stack:
                self._clear_accelerator_memory()
            return {"unloaded": had_stack, "evicted_components": evicted}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": "loaded" if self.active_stack else "idle",
                "active_model": self.active_stack.name if self.active_stack else None,
                "active_model_id": self.active_stack.model_id if self.active_stack else None,
                "active_architecture": self.active_stack.architecture if self.active_stack else None,
                "stack_key": self.active_stack.stack_key if self.active_stack else None,
                "loaded_components": dict(self.active_components),
                "switch_count": self.switch_count,
                "cache_hits": self.cache_hits,
                "last_switch_ms": self.last_switch_ms,
                "history": list(self.history),
            }
