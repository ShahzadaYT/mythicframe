"""Unified single-process MythicFrame runtime: SQLite + Worker + REST + HTTP MCP + Web UI."""

from __future__ import annotations

from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import gc
import gzip
import hashlib
import itertools
import json
import logging
import mimetypes
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from engine import __version__
from engine.autopilot import (
    AutopilotScheduler,
    build_n8n_workflow_template,
    dispatch_publish,
)
from engine.backends.base import GenerationRequest, GpuBusy
from engine.backends.registry import BackendRegistry
from engine.chainer import (
    DEFAULT_CHUNK_FRAMES,
    DEFAULT_FPS,
    DEFAULT_OVERLAP_FRAMES,
    DEFAULT_SEAM_BLEND_FRAMES,
    compile_swap_prompt,
    generate_sample_source_video,
    plan_chunks,
    probe_video,
    run_swap_chain,
)
from engine.compiler import compile_comfy_workflow
from engine import config as engine_config, watcher, writer
from engine.config import EngineConfig, probe_hardware
from engine.db import StudioDB
from engine.mcp_server import McpDispatcher, build_openapi_schema
from engine.library import find_model_folders, is_inside, library_target, place_in_library, same_file_keys, throw_away
from engine.models import inspect_model_file, scan_models_folder
from engine.pipeline import (
    ADULT_ONLY,
    plain_blocker,
    H3_REFERENCE_BLOCKER,
    _classify_record,
    distilled_steps,
    lora_purpose,
    lora_blocker,
    lora_note,
    with_loras,
    PipelineManager,
    resolve_model_stacks,
    resolve_stack_for_request,
    run_blocker,
    validate_override_pairing,
)
from engine.safety import (
    hold_instance_lock,
    AdmissionPolicy,
    LicenseGuard,
    MemoryReading,
    VramCoordinator,
    evaluate_admission,
    is_allowed_host,
    is_allowed_origin,
    redact_secrets,
    safe_resolve_path,
)
from engine.director import compile_beat_cards, list_director_meta, plan_director_storyboard
from engine.scenes import OTHERS, full_look, keep_in_view, lettering, place_prompt, portrait_prompt, scene_prompt, swap_prompt
from engine.story import compile_shot_prompt, plan_film_from_script
from engine.datasets import (
    build_body_prompt,
    build_dataset_prompts,
    build_face_prompt,
    export_dataset_zip,
    list_dataset_packs,
)
from engine.downloader import ModelDownloader
from engine.drama import (
    SAMPLE_THRILLER_SCRIPT,
    VOICE_PROFILES,
    export_drama_episode,
    plan_drama_beats,
)
from engine.creator import (
    INSTAGRAM_FORMATS,
    build_instagram_shot_prompts,
    export_carousel_zip,
    own_day,
    post_words,
    generate_30_day_calendar,
    MAX_OWN_PHOTOS,
    get_creator_meta,
    randomize_creator_story,
)
from engine.prompt_compiler import _infer_family, compile_model_prompt, expand_idea, format_h3_prompt, format_h3_reference_prompt
from engine.sheets import compile_asset_sheet, list_sheet_presets
from engine.templates import get_template, list_templates
from engine.timeline import (
    EDIT_OPERATIONS,
    generate_poster_webp,
    RTX_OPERATIONS,
    process_edit_room_chain,
    rtx_upscale_clip,
    process_edit_room_clip,
    render_project_cut,
    score_reference_consistency,
)

UI_DIR = Path(__file__).resolve().parent.parent / "ui"

RESOLUTION_SHORT_SIDE: dict[str, int] = {
    "360p": 360,
    "480p": 480,
    "720p": 720,
    "1080p": 1080,
    "1440p": 1440,
    "2160p": 2160,
}


def _resolve_dimensions(
    aspect: str,
    resolution: str | None,
    custom_width: int | None,
    custom_height: int | None,
) -> tuple[int, int]:
    """Compute even WxH dimensions from resolution preset + aspect ratio, or explicit custom WxH."""
    if (resolution == "custom") or (custom_width and custom_height):
        w = max(256, min(4096, int(custom_width or 640)))
        h = max(256, min(4096, int(custom_height or 360)))
        return (w // 2) * 2, (h // 2) * 2

    res_key = (resolution or "360p").strip().lower()
    short = RESOLUTION_SHORT_SIDE.get(res_key, 360)
    if aspect == "9:16":
        w, h = short, round(short * 16 / 9)
    elif aspect == "1:1":
        w, h = short, short
    elif aspect == "4:3":
        w, h = round(short * 4 / 3), short
    else:  # 16:9
        w, h = round(short * 16 / 9), short
    return (max(256, w) // 2) * 2, (max(256, h) // 2) * 2


def _same_shape(w: int, h: int, resolution: str) -> tuple[int, int]:
    """The same picture shape at another resolution. Drafts are rounded (852x480), so a common shape gets its exact size."""
    shape = next((a for a, r in (("16:9", 16 / 9), ("9:16", 9 / 16), ("4:3", 4 / 3), ("1:1", 1)) if abs(w / h - r) < 0.02), None)
    if shape:
        return _resolve_dimensions(shape, resolution, None, None)
    scale = RESOLUTION_SHORT_SIDE.get(resolution, 1080) / min(w, h)
    return _resolve_dimensions("", "custom", round(w * scale), round(h * scale))


class JobCancelled(Exception):
    """Raised inside a render at its next progress report after the user cancelled it."""


def _release_vram() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


IDLE_RELEASE_SECONDS = 180
GPU_WAIT_SECONDS = 4  # how often a waiting render looks at the card


class MythicStudio:
    """Core application service shared by REST API, MCP (HTTP/stdio), and background worker."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.config.ensure_dirs()
        self.db = StudioDB(self.config.db_path)
        self._brief: dict[str, Any] = {}  # the Director's plan being written: one at a time
        self._seen: dict[str, Any] = {}  # the reference video being read: one at a time
        self.registry = BackendRegistry(providers_file=self.config.data_dir / "api_providers.json")
        self.pipeline = PipelineManager()
        cuda_be = self.registry._by_name.get("torch_cuda")
        if cuda_be is not None and hasattr(cuda_be, "pipeline_manager"):
            cuda_be.pipeline_manager = self.pipeline
        self.downloader = ModelDownloader()
        self.vram = VramCoordinator(
            lock_file=self.config.lock_file,
            handoff_url=self.config.llm_handoff_url,
        )
        self._jobs: queue.Queue[str | None] = queue.Queue()
        self._closing = threading.Event()
        self._hw_cache: tuple[float, dict[str, Any]] | None = None
        self._persona_hooks: dict[str, tuple[str, str]] = {}  # job_id -> (persona_id, field)
        # Only the first process on a data folder may recover jobs: a second one would fail the first one's render.
        self._instance_lock = hold_instance_lock(self.config.data_dir / "studio.lock")
        self._stale_lock_cleaned = False
        self._startup_recovery: dict[str, Any] = {"failed_running": 0, "requeued_ids": []}
        if self._instance_lock is not None:
            self._stale_lock_cleaned = self.vram.cleanup_stale_lock()
            self._startup_recovery = self.db.recover_interrupted_jobs()
        for jid in self._startup_recovery["requeued_ids"]:
            self._jobs.put(jid)
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="mf-worker")
        self._worker.start()
        self.autopilot = AutopilotScheduler(self.db, self.run_autopilot_rule)

    def close(self) -> None:
        self.autopilot.stop()
        self._closing.set()
        self._jobs.put(None)
        self._worker.join(timeout=2)
        self.db.close()
        if self._instance_lock is not None:
            self._instance_lock.close()

    def health(self) -> dict[str, Any]:
        now = time.time()
        if self._hw_cache is not None and (now - self._hw_cache[0]) < 30.0:
            hw, backends = self._hw_cache[1]
        else:
            hw = probe_hardware()
            backends = self.registry.list_status()
            self._hw_cache = (now, (hw, backends))
        return {
            "app": "MythicFrame",
            "version": __version__,
            "pid": os.getpid(),
            "gpu_class": hw["gpu_class"],
            "journal_mode": self.db.journal_mode,
            "backends": backends,
            "queue_depth": self._jobs.qsize(),
            "vram": self.vram.status(),
            "pipeline": self.pipeline.status(),
            "gate_mode": self.config.gate_mode,
            "hardware": hw,
            "recovery": {
                "stale_lock_cleaned": self._stale_lock_cleaned,
                "failed_running": self._startup_recovery["failed_running"],
                "requeued": len(self._startup_recovery["requeued_ids"]),
            },
        }

    def set_gate_mode(self, mode: str) -> str:
        if mode not in ("report", "enforce"):
            raise ValueError(f"Invalid gate mode: {mode}. Expected 'report' or 'enforce'.")
        self.config.gate_mode = mode
        return self.config.gate_mode

    def _media_url(self, path: str | None) -> str | None:
        if not path:
            return None
        try:
            rel = Path(path).resolve().relative_to(self.config.media_dir.resolve())
            return "/media/" + rel.as_posix()
        except ValueError:
            return None

    def _decorate_take(self, take: dict) -> dict:
        out = dict(take)
        mp = take.get("media_path")
        out["media_url"] = self._media_url(mp)
        out["contact_sheet_url"] = self._media_url(take.get("contact_sheet_path"))
        poster_url = None
        if mp:
            p = Path(mp)
            for ext in (".webp", ".jpg"):
                cand = p.with_name(f"{p.stem}_poster{ext}")
                if cand.is_file():
                    poster_url = self._media_url(str(cand))
                    break
        out["poster_url"] = poster_url
        return out

    def _decorate_cut(self, cut: dict) -> dict:
        out = dict(cut)
        out["cut_url"] = self._media_url(cut.get("cut_path"))
        out["fcpxml_url"] = self._media_url(cut.get("fcpxml_path"))
        return out

    def _decorate_creator_profile(self, prof: dict) -> dict:
        out = dict(prof)
        out["ref_sheet_url"] = self._media_url(prof.get("ref_sheet_media"))
        items_out = []
        for it in prof.get("items", []):
            io = dict(it)
            io["media_url"] = self._media_url(it.get("media_path"))
            items_out.append(io)
        if "items" in prof:
            out["items"] = items_out
        return out

    def compile_prompt_for_model(
        self,
        story: str,
        *,
        model: str = "auto",
        task: str = "t2v",
        duration_sec: float = 5.0,
        dialogue: str = "",
        audio_cue: str = "",
        camera: str = "",
        lighting: str = "",
        style: str = "",
        use_local_llm: bool = False,
        llm_endpoint: str | None = None,
        llm_model: str | None = None,
    ) -> dict[str, Any]:
        auto_refs: dict[str, str] = {}
        try:
            for cp in self.db.list_creator_profiles():
                nm = str(cp.get("name") or "").strip()
                if not nm:
                    continue
                look = cp.get("look") if isinstance(cp.get("look"), dict) else {}
                desc = ", ".join(str(x).strip() for x in [look.get("hair"), look.get("eyes"), look.get("skin"), look.get("marks")] if x)
                if desc:
                    auto_refs[nm] = desc
        except Exception:
            pass
        model = self._model_family(model, task)
        expanded = None
        if use_local_llm and story.strip():
            kwargs: dict[str, Any] = {"family": _infer_family(model, task)}
            if llm_endpoint:
                kwargs["endpoint"] = llm_endpoint
            if named := llm_model or writer.writer_model(self.db.get_setting("writer_model")):
                kwargs["model_name"] = named
            expanded = expand_idea(story.strip(), **kwargs)
        compiled = compile_model_prompt(
            expanded or story,
            model=model,
            task=task,
            duration_sec=duration_sec,
            references=auto_refs,
            dialogue=dialogue,
            audio_cue=audio_cue,
            camera=camera,
            lighting=lighting,
            style=style,
        )
        if use_local_llm:
            compiled["enhanced"] = expanded is not None
        return compiled

    def generate_creator_pack(
        self,
        profile_id: str,
        *,
        pack_id: str = "carousel-4",
        fmt_id: str = "feed-4x5",
        camera: str = "",
        location: str = "",
        wardrobe: str = "",
        lighting: str = "",
        expression: str = "",
        model_name: str | None = None,
        steps: int = 0,
        quality: str = "",
        ideas: list[str] | None = None,
        style: str = "phone",
        note: str = "",
        posts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """posts: planned photos with their details (what, place, outfit, light, face, how, caption); used in place of ideas."""
        if posts is not None:
            posts = [p for p in posts if str(p.get("what") or "").strip()]
            ideas = [post_words(p) for p in posts]
        prof = self.db.get_creator_profile(profile_id)
        if not prof:
            raise KeyError(f"Creator profile not found: {profile_id}")
        who = self._creator_character(prof)
        model_name, steps = self._creator_model(model_name, steps)
        fmt = INSTAGRAM_FORMATS.get(fmt_id) or INSTAGRAM_FORMATS["feed-4x5"]
        prompts = build_instagram_shot_prompts(
            prof,
            pack_id=pack_id,
            camera=camera,
            location=location,
            wardrobe=wardrobe,
            lighting=lighting,
            expression=expression,
            ideas=ideas,
            style=style,
            note=note,
        )
        proj = self.db.get_or_create_project(f"IG · {prof['name']}", "Instagram AI Realistic Creator")
        items = []
        for idx, p in enumerate(prompts):
            if posts:
                p["label"] = str(posts[idx]["what"])[:60]
                p["caption"] = str(posts[idx].get("caption") or posts[idx]["what"])
            shot = self.db.add_shot(
                proj["id"],
                f"{prof['name']} · {p['label']}",
                p["prompt"],
                task="t2i",
                duration_sec=0.0,
                width=fmt["width"],
                height=fmt["height"],
                seed=500 + idx * 19,
                model_name=model_name,
                options={"characters": [who]},
            )
            self.db.update_shot(shot["id"], steps=int(steps))
            job = self.enqueue_shot(shot["id"], "auto", quality)
            item = self.db.add_creator_shot_item(
                profile_id,
                day_num=0,
                fmt=fmt["label"],
                hook=p["label"],
                scene=p["reel_motion_prompt"],
                wardrobe=wardrobe or (prof.get("wardrobe") or [""])[0],
                location=location or (prof.get("rooms") or [""])[0],
                caption=p["caption"],
                prompt=p["prompt"],
                shot_id=shot["id"],
                job_id=job["id"],
            )
            items.append(item)
        return {"profile_id": profile_id, "queued_count": len(items), "items": items}

    def _creator_model(self, model_name: str | None, steps: int) -> tuple[str | None, int]:
        """The photo model for a creator's posts. One picked on the page is remembered, so the 30 days and Autopilot use it too."""
        if model_name:
            self.db.set_setting("creator_model", model_name)
        wanted = model_name or self.db.get_setting("creator_model") or "auto"
        found = next((c for c in self.model_choices() if c["model_id"] == wanted), None)
        if wanted == "auto" or not (found or model_name):  # the remembered file is gone
            return None, steps or 12
        usual = {"sdxl": 8 if "lightning" in found["name"].lower() else 30, "z-image": 9} if found else {}
        return wanted, steps or usual.get(found["architecture"] if found else "", 12)

    def _creator_character(self, prof: dict) -> str:
        """The saved character behind a creator, so every post shows the same face."""
        if prof.get("persona_id") and self.db.get_persona(prof["persona_id"]):
            return prof["persona_id"]
        look = prof.get("look") if isinstance(prof.get("look"), dict) else {}
        traits = ", ".join([f"{prof.get('age') or 25} years old", *(str(look[k]).strip() for k in ("words", "hair", "eyes", "skin") if look.get(k))])
        who = self.character_for(prof["name"], traits=traits, marks=str(look.get("marks") or ""), wardrobe=(prof.get("wardrobe") or [""])[0])
        self.db.update_creator_profile(prof["id"], persona_id=who["id"])
        return who["id"]

    def generate_creator_month(self, profile_id: str, *, pace: str = "steady", posts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """posts: the days in order, planned from the user's own idea; days without one keep the usual plan."""
        prof = self.db.get_creator_profile(profile_id)
        if not prof:
            raise KeyError(f"Creator profile not found: {profile_id}")
        entries = generate_30_day_calendar(prof, pace=pace)
        for e, p in zip(entries, posts or []):
            get = lambda k, p=p: " ".join(str(p.get(k) or "").split())  # noqa: E731
            if get("what"):
                scene = post_words({k: get(k) for k in ("what", "light", "face", "how")})
                e.update(hook=get("what")[:70], scene=scene, wardrobe=get("outfit"), location=get("place"), caption=get("caption") or get("what"), prompt=own_day(prof, scene, get("place"), get("outfit")))
        saved = self.db.save_creator_calendar(profile_id, entries)
        return {"profile_id": profile_id, "count": len(saved), "items": saved}

    def change_creator_day(self, item_id: str, words: dict[str, Any]) -> dict[str, Any]:
        """The user's own words for one planned day. The next photo of that day follows them."""
        item = self.db.get_creator_item(item_id)
        prof = self.db.get_creator_profile(item["profile_id"]) if item else None
        if not prof:
            raise KeyError(f"Creator calendar item not found: {item_id}")
        new = {k: str(words[k]).strip()[:600] for k in ("scene", "wardrobe", "location", "caption") if words.get(k) is not None}
        if "scene" in new and not new["scene"]:
            raise ValueError("Say what happens in the photo")
        now = {**item, **new}
        if any(new.get(k, item[k]) != item[k] for k in ("scene", "wardrobe", "location")):
            new["prompt"] = own_day(prof, now["scene"], now["location"], now["wardrobe"])
        return self.db.update_creator_item(item_id, **new) or {}

    def face_choices(self, name: str, traits: str, marks: str = "", wardrobe: str = "", count: int = 3) -> dict[str, Any]:
        """Several people who fit the words, to pick one from."""
        if not traits.strip():
            raise ValueError("Say what the person looks like first")
        return self.quick_create_batch(portrait_prompt(name or "the person", traits, marks, wardrobe), count=count, task="t2i", style="", resolution="custom", width=1024, height=1024, quality="best", project_name="Faces")

    def queue_creator_calendar_day(
        self,
        item_id: str,
        *,
        fmt_id: str = "",  # empty: the shape that fits the day, tall for stories and clips
        model_name: str | None = None,
        steps: int = 0,
        quality: str = "",
    ) -> dict[str, Any]:
        item = self.db.get_creator_item(item_id)
        if not item:
            raise KeyError(f"Creator calendar item not found: {item_id}")
        prof = self.db.get_creator_profile(item["profile_id"])
        if not prof:
            raise KeyError(f"Creator profile not found: {item['profile_id']}")
        fmt = INSTAGRAM_FORMATS.get(fmt_id) or (
            INSTAGRAM_FORMATS["story-9x16"] if "9:16" in item.get("format", "") else INSTAGRAM_FORMATS["feed-4x5"]
        )
        model_name, steps = self._creator_model(model_name, steps)
        proj = self.db.get_or_create_project(f"IG · {prof['name']}", "Instagram AI Realistic Creator")
        shot = self.db.add_shot(
            proj["id"],
            f"{prof['name']} · Day {item['day_num']}",
            item["prompt"],
            task="t2i",
            duration_sec=0.0,
            width=fmt["width"],
            height=fmt["height"],
            seed=900 + int(item["day_num"]) * 13,
            model_name=model_name,
            options={"characters": [self._creator_character(prof)]},
        )
        self.db.update_shot(shot["id"], steps=int(steps))
        job = self.enqueue_shot(shot["id"], "auto", quality)
        self.db.bind_creator_item_job(item_id, shot["id"], job["id"])
        return {"item_id": item_id, "shot_id": shot["id"], "job_id": job["id"]}

    def export_creator_carousel(self, profile_id: str) -> dict[str, Any]:
        prof = self.db.get_creator_profile(profile_id)
        if not prof:
            raise KeyError(f"Creator profile not found: {profile_id}")
        out_zip = self.config.media_dir / "creator" / f"{profile_id}_carousel.zip"
        res = export_carousel_zip(prof["name"], prof.get("items", []), out_zip)
        res["zip_url"] = self._media_url(res["zip_path"])
        return res

    def _autopilot_secrets_path(self) -> Path:
        return self.config.data_dir / "autopilot_secrets.json"

    def _get_ig_token(self, rule_id: str) -> str:
        sp = self._autopilot_secrets_path()
        if not sp.is_file():
            return ""
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            return str(data.get(rule_id) or "").strip()
        except (OSError, json.JSONDecodeError):
            return ""

    def _set_ig_token(self, rule_id: str, token: str) -> None:
        sp = self._autopilot_secrets_path()
        data: dict[str, str] = {}
        if sp.is_file():
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        if token.strip():
            data[rule_id] = token.strip()
        else:
            data.pop(rule_id, None)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def run_autopilot_rule(self, rule_id: str) -> dict[str, Any]:
        rule = self.db.get_autopilot_rule(rule_id)
        if not rule:
            raise KeyError(f"Autopilot rule not found: {rule_id}")
        prof = self.db.get_creator_profile(rule["profile_id"])
        if not prof:
            raise KeyError(f"Creator profile not found: {rule['profile_id']}")
        cal_items = sorted(
            [it for it in (prof.get("items") or []) if int(it.get("day_num") or 0) > 0 and not it.get("published_at")],
            key=lambda x: int(x.get("day_num") or 0),
        )
        if not cal_items:
            raise ValueError("All 30 days are already published (or generate the 30-day calendar first)")
        item = cal_items[0]
        day_num = int(item["day_num"])
        media_path_str = str(item.get("media_path") or "")
        if not media_path_str or not Path(media_path_str).is_file():
            queued = self.queue_creator_calendar_day(item["id"])
            jid = queued["job_id"]
            deadline = time.time() + 900.0
            job = None
            while time.time() < deadline:
                job = self.db.get_job(jid)
                if job and job["state"] in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.1)
            if not job or job["state"] != "done":
                err = (job or {}).get("error") or "render timed out"
                run = self.db.add_autopilot_run(rule_id, rule["profile_id"], day_num, "failed", rule["target_type"], detail=err)
                raise RuntimeError(f"Autopilot render failed for Day {day_num}: {err}")
            refreshed = self.db.get_creator_item(item["id"]) or item
            media_path_str = str(refreshed.get("media_path") or "")

        media_url = self._media_url(media_path_str) or ""
        try:
            pub = dispatch_publish(
                rule["target_type"],
                rule=rule,
                item=item,
                media_path=Path(media_path_str),
                media_url=media_url,
                ig_token=self._get_ig_token(rule_id),
            )
        except Exception as exc:
            self.db.add_autopilot_run(
                rule_id, rule["profile_id"], day_num, "failed", rule["target_type"], media_path=media_path_str, detail=str(exc)
            )
            raise

        self.db.mark_creator_item_published(item["id"])
        self.db.touch_autopilot_rule(rule_id)
        run = self.db.add_autopilot_run(
            rule_id,
            rule["profile_id"],
            day_num,
            "published",
            rule["target_type"],
            media_path=media_path_str,
            detail=str(pub.get("detail") or "Published"),
        )
        run["media_url"] = media_url
        return run

    def _scene_photo_url(self, shot: dict) -> str | None:
        return self._media_url((json.loads(shot.get("options_json") or "{}").get("scene_photo") or {}).get("path"))

    def _decorate_episode(self, ep: dict) -> dict:
        out = dict(ep)
        out["output_mp4_url"] = self._media_url(ep.get("output_mp4"))
        out["output_srt_url"] = self._media_url(ep.get("output_srt"))
        out["output_fcpxml_url"] = self._media_url(ep.get("output_fcpxml"))
        proj = self.db.get_project(ep["project_id"])
        beats_out, beats = [], {b.get("shot_id"): b for b in ep.get("beats", [])}
        for shot in (proj or {}).get("shots", []):  # the timeline decides what is in the episode, in which order and how long
            bo = dict(beats.get(shot["id"]) or {"shot_id": shot["id"], "beat_type": "reaction", "speaker": "", "emotion": "", "dialogue": "", "camera": ""})
            t = self._current_take(shot, proj["takes"])
            said = re.search(r'([^\s".,]+) says[^"]*"([^"]+)"', shot["prompt"])
            if shot["prompt"] != bo.get("prompt"):  # its words were changed: the captions follow
                bo["speaker"], bo["dialogue"] = (said[1], said[2]) if said else ("", "")
            bo["prompt"], bo["duration_sec"] = shot["prompt"], (t or {}).get("duration_sec") or shot["duration_sec"]
            if t:
                bo["take_id"] = t["id"]
                bo["media_url"] = self._media_url(t.get("media_path"))
                bo["media_path"] = t.get("media_path")
                bo["take_status"] = t.get("status")
                bo["rendered"] = True
            else:
                bo["take_id"] = None
                bo["media_url"] = None
                bo["media_path"] = None
                bo["take_status"] = None
                bo["rendered"] = False
            bo["photo_url"] = self._scene_photo_url(shot)
            beats_out.append(bo)
        out["beats"] = beats_out
        return out

    def create_drama_episode_from_script(
        self,
        series_id: str,
        *,
        episode_number: int = 1,
        title: str = "Episode 1",
        script: str = "",
        location: str = "",
        resolution: str = "480p",
        model_name: str | None = None,
    ) -> dict[str, Any]:
        series = self.db.get_drama_series(series_id)
        if not series:
            raise KeyError(f"Drama series not found: {series_id}")
        proj = self.db.create_project(
            f"{series['title']} · Ep {episode_number}",
            f"9:16 vertical short drama — {title}",
        )
        for member in series.get("cast", []):
            self.db.add_bible_entry(
                proj["id"],
                "character",
                member["name"],
                member.get("visual_traits", ""),
                ref_media=member.get("ref_media"),
            )
        if location.strip():
            self.db.add_bible_entry(proj["id"], "location", location.strip(), location.strip())

        planned = plan_drama_beats(
            script,
            cast=series.get("cast", []),
            location=location,
            style=series.get("style", "Cinematic Vertical Drama"),
        )
        ep = self.db.create_drama_episode(
            series_id,
            proj["id"],
            int(episode_number),
            title,
            location,
            script,
            resolution=resolution,
        )
        w, h = _resolve_dimensions("9:16", resolution, None, None)
        for b in planned:
            shot_title = f"Ep{episode_number} B{b['index'] + 1} {b['beat_type'].upper()}" + (
                f" · {b['speaker']}" if b["speaker"] else ""
            )
            seen = [c["persona_id"] for c in series.get("cast", []) if c.get("persona_id") and (
                c["name"].strip().lower() == b["speaker"].lower() if b["speaker"] else re.search(rf"\b{re.escape(c['name'].strip())}\b", b["dialogue"], re.I))]
            shot = self.db.add_shot(
                proj["id"],
                shot_title,
                b["prompt"],
                task="t2v",
                duration_sec=b["duration_sec"],
                width=w,
                height=h,
                seed=100 + int(episode_number) * 31 + b["index"] * 17,
                model_name=model_name,
                options={"characters": seen} if seen else None,
            )
            self.db.add_drama_beat(
                ep["id"],
                shot["id"],
                b["index"],
                b["beat_type"],
                b["speaker"],
                b["emotion"],
                b["dialogue"],
                b["camera"],
                b["duration_sec"],
                b["prompt"],
            )
        full = self.db.get_drama_episode(ep["id"]) or ep
        return self._decorate_episode(full)

    def render_drama_episode(self, episode_id: str, backend: str = "auto", quality: str = "good", missing_only: bool = False) -> dict[str, Any]:
        ep = self.db.get_drama_episode(episode_id)
        if not ep:
            raise KeyError(f"Drama episode not found: {episode_id}")
        jobs = []
        done = {b["shot_id"] for b in self._decorate_episode(ep)["beats"] if b["photo_url" if backend == "scene-photo" else "media_url"]} if missing_only else set()
        for b in self._decorate_episode(ep)["beats"]:
            if b["shot_id"] not in done:
                jobs.append(self.enqueue_shot(b["shot_id"], backend, quality))
        updated = self.db.update_drama_episode(episode_id, status="rendering") or ep
        return {"episode": self._decorate_episode(updated), "queued_count": len(jobs), "jobs": jobs}

    def export_drama_episode_cut(
        self,
        episode_id: str,
        *,
        look: str = "cinematic",
        normalize_lufs: bool = True,
        burn_captions: bool = True,
        music_path: str | None = None,
        music_volume: float = 0.18,
    ) -> dict[str, Any]:
        ep = self.db.get_drama_episode(episode_id)
        if not ep:
            raise KeyError(f"Drama episode not found: {episode_id}")
        dec = self._decorate_episode(ep)
        beat_clips: list[dict[str, Any]] = []
        for b in dec.get("beats", []):
            if b.get("media_path"):
                beat_clips.append(
                    {
                        "media_path": b["media_path"],
                        "duration_sec": b["duration_sec"],
                        "shot_title": f"{b['beat_type'].upper()} · {b['speaker']}" if b["speaker"] else b["beat_type"].upper(),
                        "speaker": b["speaker"],
                        "dialogue": b["dialogue"],
                    }
                )
        if not beat_clips:
            raise ValueError("No rendered beats found. Click Render All Beats first.")

        out_dir = self.config.media_dir / "drama" / episode_id
        res = export_drama_episode(
            f"{ep['title']}_ep{ep['episode_number']}",
            beat_clips,
            out_dir,
            look=look,
            normalize_lufs=normalize_lufs,
            burn_captions=burn_captions,
            music_path=music_path,
            music_volume=music_volume,
        )
        updated = self.db.update_drama_episode(
            episode_id,
            status="done",
            output_mp4=res["mp4_path"],
            output_srt=res["srt_path"],
            output_fcpxml=res["fcpxml_path"],
        ) or ep
        return {
            "episode": self._decorate_episode(updated),
            "export": res,
        }

    def _decorate_swap(self, swap: dict) -> dict:
        out = dict(swap)
        out["output_url"] = self._media_url(swap.get("output_path"))
        out["contact_sheet_url"] = self._media_url(swap.get("contact_sheet_path"))
        out["source_url"] = self._media_url(swap.get("source_video"))
        out["sheet_url"] = self._media_url(swap.get("character_sheet"))
        return out

    @staticmethod
    def _build_pairing_snapshot(stack: dict[str, Any]) -> dict[str, Any]:
        return {
            "model_id": stack.get("model_id"),
            "name": stack.get("name"),
            "architecture": stack.get("architecture"),
            "kind": stack.get("kind"),
            "vae_path": stack.get("vae_path"),
            "text_encoders": dict(stack.get("text_encoders") or {}),
            "lora_paths": list(stack.get("lora_paths") or []),
            "audio_vae_path": stack.get("audio_vae_path"),
            "audio_encoder_path": stack.get("audio_encoder_path"),
            "vision_encoder_path": stack.get("vision_encoder_path"),
            "vocoder_path": stack.get("vocoder_path"),
            "ready": bool(stack.get("ready")),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def get_pipeline_overview(self) -> dict[str, Any]:
        resolved = resolve_model_stacks(self.db.list_models(), self.db.list_model_overrides())
        return {
            "manager": self.pipeline.status(),
            "stacks": resolved["stacks"],
            "components": resolved["components"],
            "default_pairing": self.db.get_setting("default_pairing"),
            "last_working_pairing": self.db.get_setting("last_working_pairing"),
        }

    def switch_model_stack(self, model_ref: str) -> dict[str, Any]:
        stack = resolve_stack_for_request(model_ref, self.db.list_models(), self.db.list_model_overrides())
        if not stack:
            raise KeyError(f"No matching local model stack for: {model_ref}")
        transition = self.pipeline.prepare_transition(stack)
        snap = self._build_pairing_snapshot(stack.to_dict())
        self._remember_pairing("last_working_pairing", snap)
        return {
            "transition": transition,
            "stack": stack.to_dict(),
            "manager": self.pipeline.status(),
            "last_working_pairing": snap,
        }

    def use_last_working_pairing(self) -> dict[str, Any]:
        snap = self.db.get_setting("last_working_pairing") or self.db.get_setting("default_pairing")
        if not isinstance(snap, dict) or not snap.get("model_id"):
            raise ValueError("No last working pairing saved yet. Scan a models folder and load or save a pairing first.")
        mid = str(snap["model_id"])
        self.set_model_override(
            mid,
            vae_path=snap.get("vae_path"),
            text_encoders=snap.get("text_encoders") if isinstance(snap.get("text_encoders"), dict) else {},
            lora_paths=snap.get("lora_paths") if isinstance(snap.get("lora_paths"), list) else [],
            audio_vae_path=snap.get("audio_vae_path"),
            audio_encoder_path=snap.get("audio_encoder_path"),
            vision_encoder_path=snap.get("vision_encoder_path"),
            vocoder_path=snap.get("vocoder_path"),
            set_default=True,
        )
        sw = self.switch_model_stack(mid)
        return {**sw, "pipeline": self.get_pipeline_overview()}

    def _long_videos(self) -> list[dict[str, Any]]:
        """Finished videos that are no take: films and drama episodes joined from several clips, and edited clips."""
        out = []
        for p in self.db.list_projects():
            for c in self.db.list_cuts(p["id"]):
                files = [c.get("cut_path"), c.get("fcpxml_path")]
                out.append({"id": c["id"], "prompt": p["name"], "duration_sec": c.get("total_duration_sec"), "created_at": c["created_at"], "files": files})
        for ep in self.db.finished_episodes():
            files = [ep["output_mp4"], ep.get("output_srt"), ep.get("output_fcpxml")]
            out.append({"id": ep["id"], "prompt": f"{ep['series_title']}: {ep['title']}", "duration_sec": None, "created_at": ep["created_at"], "files": files})
        for f in (self.config.media_dir / "edits").glob("edit_*.mp4"):  # made on Edit a Clip; they have no list of their own
            made = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(f.stat().st_mtime))
            out.append({"id": f"/media/edits/{f.name}", "prompt": "Edited clip", "duration_sec": None, "created_at": made, "files": [str(f)], "kind": "video"})
        return [{"kind": "long", **v, "media_path": v["files"][0]} for v in out if v["files"][0]]

    def delete_results(self, ids: list[str], check: bool = False) -> dict[str, Any]:
        """Delete photos, clips and finished videos: from every list, and the files from the disk. check=True only says what would happen."""
        media, today = self.config.media_dir.resolve(), {v["id"]: v for v in self._long_videos()}
        faces = {str(Path(p[f]).resolve()): p["name"] for p in self.db.list_personas() for f in ("face_media", "body_media", "sheet_media") if p.get(f)}
        faces.update({str(Path(p["ref_sheet_media"]).resolve()): p["name"] for p in self.db.list_creator_profiles() if p.get("ref_sheet_media")})
        do, kept, in_film, deleted = [], [], 0, []
        for rid in dict.fromkeys(map(str, ids)):
            rid = rid.split("?")[0]
            if rid.startswith("/media/") and rid not in today:  # pages that only know the picture itself
                rid = self.db.take_of_file(str(safe_resolve_path(self.config.media_dir, unquote(rid[len("/media/"):])))) or rid
            if rid in today:
                do.append((rid, [Path(f) for f in today[rid]["files"] if f], None))
                continue
            take = self.db.get_take(rid)
            if not take:
                continue
            path = Path(take["media_path"])
            if name := faces.get(str(path.resolve())):
                kept.append(f"This is a picture of {name} on the Characters page. Delete or change the person there first.")
                continue
            files = [path, *(Path(take["contact_sheet_path"]) for _ in "1" if take.get("contact_sheet_path"))]
            stem = path.stem.removesuffix("_hd")  # job_1_hd.png was made from job_1.png; a clip has job_1_poster.webp
            files += [f for f in path.parent.glob(f"{stem}*") if f.stem in (stem, f"{stem}_hd", f"{stem}_poster", f"{stem}_hd_poster")]
            project = self.db.get_project(take["project_id"]) or {}
            in_film += path.suffix.lower() == ".mp4" and not re.match(r"(Video Studio|Photo Studio|Asset Sheets)$|IG ·|Dataset:|Persona:", project.get("name", ""))
            do.append((rid, files, take))
        if check:
            return {"count": len(do), "kept": kept, "in_film": in_film, "urls": [u for _, files, _ in do for f in files[:1] if (u := self._media_url(str(f)))]}
        where = ""
        for rid, files, take in do:
            mine = [f for f in dict.fromkeys(x.resolve() for x in files) if f.is_relative_to(media)]  # never touch a file outside the app's own folder
            where = throw_away(mine, self.config.data_dir / "deleted") or where
            self.db.forget_result(rid, take["media_path"] if take else None)
            deleted.append(rid)
        return {"deleted": deleted, "kept": kept, "where": where}

    def recent_results(self, limit: int = 12) -> list[dict[str, Any]]:
        """The newest photos and videos from every tool, for the Home page."""
        own_words = self.db.creator_words()
        takes = self._long_videos()
        for p in self.db.list_projects():
            full = self.db.get_project(p["id"]) or {}
            words = {s["id"]: s.get("prompt") for s in full.get("shots") or []}
            takes += [{**t, "prompt": words.get(t.get("shot_id"))} for t in full.get("takes") or []]
        takes.sort(key=lambda t: t.get("created_at") or "", reverse=True)
        takes = [{**t, "prompt": own_words.get(t.get("job_id")) or t.get("prompt")} for t in takes]
        shown = (self._decorate_take(t) for t in takes if Path(str(t.get("media_path") or "")).is_file())
        return list(itertools.islice((t for t in shown if t["media_url"]), limit))

    def list_recent_video_clips(self, limit: int = 20) -> list[dict[str, Any]]:
        clips: list[dict[str, Any]] = []
        for proj in self.db.list_projects():
            full = self.db.get_project(proj["id"])
            if not full:
                continue
            for t in full.get("takes") or []:
                mp = str(t.get("media_path") or "")
                if mp.lower().endswith(".mp4") and Path(mp).is_file():
                    clips.append(
                        {
                            "take_id": t["id"],
                            "project_name": proj["name"],
                            "media_path": mp,
                            "media_url": self._media_url(mp),
                            "duration_sec": t.get("duration_sec", 0.0),
                            "backend": t.get("backend", ""),
                            "created_at": t.get("created_at", ""),
                        }
                    )
        clips.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return clips[:limit]

    def run_edit_room_operation(
        self,
        media_ref: str,
        operation: str | None = None,
        operations: list[str] | None = None,
    ) -> dict[str, Any]:
        ref = str(media_ref or "").strip()
        if not ref:
            raise ValueError("media_path or media_url is required")
        if ref.startswith("/media/"):
            src = safe_resolve_path(self.config.media_dir, ref[len("/media/"):])
        else:
            src = Path(self._clean_path_str(ref))
        op_list = [str(x).strip() for x in (operations or [operation or ""]) if str(x).strip()]
        rtx = [x for x in op_list if x in RTX_OPERATIONS]
        enlarged: Path | None = None
        if rtx:
            t0 = time.perf_counter()
            enlarged = rtx_upscale_clip(src, self.config.media_dir / "edits" / f"edit_{int(time.time() * 1000)}_{rtx[-1]}.mp4", RTX_OPERATIONS[rtx[-1]])
            op_list = [x for x in op_list if x not in RTX_OPERATIONS and x != "upscale"]
            if not op_list:
                return {
                    "operation": rtx[-1], "label": EDIT_OPERATIONS[rtx[-1]]["label"], "input_path": str(src), "output_path": str(enlarged),
                    "output_url": self._media_url(str(enlarged)), "render_ms": int((time.perf_counter() - t0) * 1000), "bytes": enlarged.stat().st_size,
                }
            src, operations = enlarged, op_list
        elif not operations:
            op_list = []
        if op_list:
            out_name = f"edit_{int(time.time() * 1000)}_chain_{len(op_list)}.mp4"
            out_path = self.config.media_dir / "edits" / out_name
            res = process_edit_room_chain(src, out_path, op_list)
        else:
            op = str(operation or "").strip()
            out_name = f"edit_{int(time.time() * 1000)}_{op}.mp4"
            out_path = self.config.media_dir / "edits" / out_name
            res = process_edit_room_clip(src, out_path, op)
        if enlarged is not None:
            enlarged.unlink(missing_ok=True)  # only a step on the way to the finished clip
        res["output_url"] = self._media_url(str(out_path))
        return res

    def model_choices(self) -> list[dict[str, Any]]:
        """Diffusion models for the pickers, runnable ones first, each with the reason it cannot run (or None)."""
        stacks = resolve_model_stacks(self.db.list_models(), self.db.list_model_overrides())["stacks"]
        out = [
            {
                "model_id": s["model_id"],
                "name": s["name"],
                "architecture": s["architecture"],
                "kind": s["kind"] if s["architecture"] != "unknown" else "other",  # detectors and other helpers are not video models
                "blocker": run_blocker(s["architecture"], s["diffusion_path"], s.get("vae_path"), s.get("text_encoders")),
                "steps": distilled_steps(s.get("lora_paths")),  # set by the speed-up LoRA the app adds itself
                "seconds": self.db.photo_seconds(s["diffusion_path"]),
                "far": s["diffusion_path"].startswith("\\\\"),  # 12 GB took 90 s to read from a network drive, 6 s from this PC
            }
            for s in stacks
        ]
        for c in out:
            c["blocker"], c["helper"] = plain_blocker(c["name"], c["blocker"])
        return sorted(out, key=lambda c: (c["blocker"] is not None, c["name"].lower()))

    def lora_choices(self) -> dict[str, list[dict[str, Any]]]:
        """Per runnable single-file model: the installed LoRAs that fit it, plain matches first."""
        records = self.db.list_models()
        loras = [m for m in records if _classify_record(m)[0] == "lora"]
        out: dict[str, list[dict[str, Any]]] = {}
        for s in resolve_model_stacks(records, self.db.list_model_overrides())["stacks"]:
            path = s["diffusion_path"]
            if run_blocker(s["architecture"], path, s.get("vae_path"), s.get("text_encoders")) is None:
                fits = [
                    {"path": x["path"], "name": x["name"], "note": lora_note(x["path"], path), "steps": distilled_steps([x["path"]]), "purpose": lora_purpose(x["name"])}
                    for x in loras if lora_blocker(x["path"], path) is None
                ]
                out[s["model_id"]] = sorted(fits, key=lambda x: (x["note"] is not None, x["name"].lower()))
        return out

    def quality_choices(self) -> dict[str, list[dict[str, Any]]]:
        """The Quality buttons: tested settings for the best installed model, [] when it is not there.
        seconds: measured on an RTX 4080 SUPER, for a photo or for a clip of 1 and of 5 seconds with one small face to redraw."""
        ready = {c["architecture"]: c["model_id"] for c in reversed(self.model_choices()) if c["blocker"] is None and not ADULT_ONLY.search(c["name"])}
        loras = [m["path"] for m in self.db.list_models() if _classify_record(m)[0] == "lora"]
        out: dict[str, list[dict[str, Any]]] = {"video": [], "photo": []}

        def add(kind: str, arch: str, id: str, label: str, note: str, steps: int, seconds: list[int], lora: str = "") -> None:
            speed = max((p for p in loras if lora and re.search(lora, Path(p).stem.lower())), key=lambda p: Path(p).stem.lower(), default=None)  # the newest version
            if arch in ready and (speed or not lora):
                out[kind].append({
                    "id": id, "label": label, "note": note, "model_id": ready[arch], "steps": steps,
                    "lora_paths": [speed] if speed else [], "accel_profile": "quality", "seconds": seconds,
                })

        add("video", "minimax-h3", "preview", "Fast", "Good for most clips. Hands and small faces are better in Good", 4, [50, 120], r"h3_fl2v_turbo_4step")
        add("video", "minimax-h3", "good", "Good", "The closest face, natural light", 14, [97, 390])
        add("video", "minimax-h3", "best", "Best", "Most detail, for final clips", 20, [110, 470])
        add("photo", "sensenova", "fast", "Fast", "Good for trying ideas", 8, [12], r"sensenova.*8step")
        add("photo", "sensenova", "best", "Best", "Most detail, for start photos of videos", 50, [58])
        return out

    def _check_loras(self, refs: list[str], model_name: str | None, task: str) -> tuple[str | None, list[str]]:
        """Pin the model the LoRAs are for and refuse files that are not registered or do not fit it."""
        if not isinstance(refs, list):
            raise ValueError("lora_paths must be a list")
        refs = [r for r in (self._clean_path_str(x) for x in refs) if r]
        if not refs or (model_name or "").startswith("api:"):
            return model_name, []
        records = self.db.list_models()
        model_name = model_name or self._auto_model(task)
        stack = resolve_stack_for_request(model_name, records, self.db.list_model_overrides())
        if stack is None:
            raise ValueError("Choose an installed model before adding a LoRA")
        known = {m["path"] for m in records if _classify_record(m)[0] == "lora"}
        for ref in refs:
            path = re.sub(r"@\d*\.?\d+$", "", ref)
            reason = lora_blocker(path, stack.diffusion_path) if path in known else "scan the folder that holds it first"
            if reason:
                raise ValueError(f"LoRA {Path(path).name} cannot be used with {stack.name}: {reason}")
        return stack.model_id, refs

    def _model_family(self, model: str, task: str = "t2v") -> str:
        """Pickers send a model id (or auto); the prompt style depends on its family."""
        wanted = self._auto_model(task) if model.strip().lower() in ("", "auto") else model
        return next((c["architecture"] for c in self.model_choices() if c["model_id"] == wanted), model)

    def _remember_pairing(self, slot: str, snapshot: dict[str, Any]) -> None:
        """Also kept per kind, so rendering a video does not make Auto forget which photo model you use."""
        self.db.set_setting(slot, snapshot)
        self.db.set_setting(f"{slot}_{snapshot['kind']}", snapshot)

    def _auto_model(self, task: str) -> str | None:
        """Best installed model for Auto: the default, then the last one that worked, then any that can run."""
        kind = "photo" if task == "t2i" else "video"
        ready = [c for c in self.model_choices() if c["kind"] == kind and c["blocker"] is None]
        for setting in (f"default_pairing_{kind}", "default_pairing", f"last_working_pairing_{kind}", "last_working_pairing"):
            wanted = (self.db.get_setting(setting) or {}).get("model_id")
            if any(c["model_id"] == wanted and (setting.startswith("default") or not ADULT_ONLY.search(c["name"])) for c in ready):
                return wanted
        # SenseNova and Qwen-Image are picked by hand until the user makes it the default; the older SDXL files follow prompts least.
        rank = {"z-image": 0, "minimax-h3": 0, "sdxl": 2, "sensenova": 3, "qwen-image": 4}
        return next((c["model_id"] for c in sorted(ready, key=lambda c: (bool(ADULT_ONLY.search(c["name"])), rank.get(c["architecture"], 1), c["architecture"] not in c["name"].lower()))), None)  # the original before somebody's own version

    def _resolve_start_image(self, ref: str) -> str:
        """Accept a /media/... URL from the UI or an absolute image path from an agent."""
        ref = str(ref).split("?")[0]
        if ref.startswith("/media/"):
            path = safe_resolve_path(self.config.media_dir, unquote(ref[len("/media/"):]))
        else:
            path = Path(ref)
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") or not path.is_file():
            raise ValueError(f"Start image not found or not an image: {Path(ref).name}")
        return str(path)

    def _resolve_clip(self, ref: str) -> tuple[str, int, int]:
        """A /media/... URL or an absolute path of a video -> its path and the size it is shown at (phones store clips on their side)."""
        ref = str(ref).split("?")[0]
        path = safe_resolve_path(self.config.media_dir, unquote(ref[len("/media/"):])) if ref.startswith("/media/") else Path(ref)
        if path.suffix.lower() not in (".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi") or not path.is_file():
            raise ValueError(f"Video not found: {Path(ref).name}")
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        stream = (json.loads(res.stdout or "{}").get("streams") or [{}])[0]
        if not stream.get("width"):
            raise ValueError(f"{path.name} is not a video FFmpeg can read")
        turned = any(abs(int(d.get("rotation") or 0)) % 180 == 90 for d in stream.get("side_data_list") or [])
        w, h = stream["width"], stream["height"]
        return (str(path), h, w) if turned else (str(path), w, h)

    def _swap_lora(self) -> str | None:
        """The LoRA that puts a person into an existing clip."""
        return max((m["path"] for m in self.db.list_models() if "h3_character_swap" in Path(m["path"]).stem.lower() and Path(m["path"]).is_file()), key=lambda p: Path(p).stem.lower(), default=None)

    def _reference_model(self, wanted: str = "") -> str | None:
        """An H3 file made for reference photos: the one whose name contains wanted, else MiniMax's own first."""
        found = [
            m["path"] for m in self.db.list_models()
            if m["architecture"] == "minimax-h3" and Path(m["path"]).is_file()
            and run_blocker("minimax-h3", m["path"], None, None) == H3_REFERENCE_BLOCKER
        ]
        found = [p for p in found if wanted.lower() in Path(p).stem.lower()]
        return min(found, key=lambda p: (not Path(p).stem.lower().startswith("minimax_h3_ref2va"), Path(p).stem.lower()), default=None)

    def _reference_loras(self, chosen: list[str]) -> list[str]:
        """Swap a speed-up LoRA for start/end photos for one made for reference photos; style LoRAs stay."""
        kept = [ref for ref in chosen if distilled_steps([ref]) is None or "ref2v" in ref.lower()]
        if any(distilled_steps([ref]) for ref in kept) or len(kept) == len(chosen):
            return kept
        return [*self._reference_speed(distilled_steps(chosen) or 8), *kept]

    def _anti_burn(self, chosen: list[str]) -> list[str]:
        """A clip that goes on from another copies its small flaws, so faces get harsher clip by clip. This LoRA is made against that; never for a first clip."""
        found = [m["path"] for m in self.db.list_models() if re.search(r"anti[-_ ]?burn", Path(m["path"]).stem.lower()) and _classify_record(m)[0] == "lora"]
        return [] if any(re.search(r"anti[-_ ]?burn", ref.lower()) for ref in chosen) else [f"{p}@0.5" for p in found[:1]]

    def _reference_speed(self, steps: int = 8) -> list[str]:
        """The speed-up file made for this many steps. An 8-step file stopped after 4 steps smears; the Fusion one for 4 keeps the face."""
        speed = [m["path"] for m in self.db.list_models() if "ref2v" in Path(m["path"]).stem.lower() and distilled_steps([m["path"]]) and "int8" not in m["path"].lower() and _classify_record(m)[0] == "lora"]
        size = lambda p: Path(p).stat().st_size if Path(p).is_file() else 1 << 60  # noqa: E731
        speed.sort(key=lambda p: (distilled_steps([p]) != steps, distilled_steps([p]) != 8, "fusion" not in p.lower(), size(p), p))  # a small file leaves room for photos
        return speed[:1]

    def import_workflow(self, workflow: dict) -> dict[str, Any]:
        """Read a ComfyUI workflow and match its model and LoRAs with the installed files, by file name."""
        recipe = compile_comfy_workflow(workflow).to_dict()
        name = lambda p: re.split(r"[\\\\/]", str(p or ""))[-1].lower()  # noqa: E731
        records = {name(m["path"]): m for m in self.db.list_models()}
        problems = []
        model = records.get(name(recipe["model"]))
        choice = next((c for c in self.model_choices() if model and c["model_id"] == model["id"]), None)
        if model is None:
            problems.append(f"Model not found on this PC: {name(recipe['model']) or 'none named'}")
        elif choice is None or choice["blocker"]:
            problems.append(f"{model['name']} cannot run here: {choice['blocker'] if choice else 'it is not a video or photo model'}")
        paths = []
        for lora in recipe["loras"]:
            found = records.get(name(lora["name"]))
            reason = "not found on this PC" if found is None else lora_blocker(found["path"], model["path"]) if model else None
            if reason:
                problems.append(f"LoRA {name(lora['name'])}: {reason}")
            else:
                paths.append(f"{found['path']}@{lora['strength']:g}")
        return {**recipe, "model_id": model["id"] if choice and not choice["blocker"] else None, "lora_paths": paths, "problems": problems}

    def quick_create_batch(self, prompt: str, *, count: int = 4, **kwargs: Any) -> dict[str, Any]:
        n = max(2, min(4, int(count)))
        raw_seed = kwargs.pop("seed", None)
        base_seed = int(raw_seed) if raw_seed not in (None, "") else (int(time.time()) % 100000)
        jobs: list[dict[str, Any]] = []
        proj_id = None
        for i in range(n):
            res = self.quick_create(prompt, seed=base_seed + i * 137, **kwargs)
            proj_id = res["project_id"]
            jobs.append(res["job"])
        return {"count": n, "project_id": proj_id, "jobs": jobs, "seeds": [base_seed + i * 137 for i in range(n)]}

    def run_local_benchmark(self) -> dict[str, Any]:
        hw = probe_hardware()
        backend = self.registry.resolve("auto")
        bench_dir = self.config.media_dir / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_be = self.registry._by_name["ffmpeg_local"]
        vid_req = GenerationRequest(
            job_id=f"bench_v_{int(time.time() * 1000)}",
            task="t2v",
            prompt="benchmark test",
            width=640,
            height=360,
            duration_sec=1.0,
            fps=24,
            seed=7,
        )
        img_req = GenerationRequest(
            job_id=f"bench_i_{int(time.time() * 1000)}",
            task="t2i",
            prompt="benchmark still",
            width=512,
            height=512,
            duration_sec=0.5,
            seed=11,
        )
        t0 = time.perf_counter()
        v_res = ffmpeg_be.generate(vid_req, bench_dir)
        video_ms = int((time.perf_counter() - t0) * 1000)
        t1 = time.perf_counter()
        i_res = ffmpeg_be.generate(img_req, bench_dir)
        photo_ms = int((time.perf_counter() - t1) * 1000)
        for p_del in (v_res.media_path, v_res.contact_sheet_path, i_res.media_path):
            if p_del and Path(p_del).is_file():
                try:
                    Path(p_del).unlink()
                except OSError:
                    pass
        gp = hw.get("gpu_profile") or {}
        rec_steps = 8 if backend.name == "ffmpeg_local" else (12 if gp.get("vram_gb", 0) and gp["vram_gb"] >= 12 else 6)
        return {
            "backend": backend.name,
            "gpu_name": gp.get("gpu_name") or hw.get("gpu_class"),
            "gpu_profile": gp.get("vram_profile") or hw.get("gpu_class"),
            "video_ms": video_ms,
            "photo_ms": photo_ms,
            "recommended_steps": rec_steps,
            "recommended_resolution": "720p" if (gp.get("vram_gb") or 0) >= 12 else "360p",
        }

    def unload_pipeline(self) -> dict[str, Any]:
        res = self.pipeline.unload_all()
        stream = sys.modules.get("engine.backends.weight_stream")
        if stream is not None:
            res["ram_freed_mib"] = stream.RAM.release() >> 20
        return {**res, "manager": self.pipeline.status()}

    def set_model_override(
        self,
        model_id: str,
        *,
        vae_path: str | None = None,
        text_encoders: dict[str, str] | None = None,
        lora_paths: list[str] | None = None,
        audio_vae_path: str | None = None,
        audio_encoder_path: str | None = None,
        vision_encoder_path: str | None = None,
        vocoder_path: str | None = None,
        set_default: bool = True,
    ) -> dict[str, Any]:
        ov = self.db.set_model_override(
            model_id,
            vae_path=self._clean_path_str(vae_path) or None,
            text_encoders={str(k): self._clean_path_str(v) for k, v in (text_encoders or {}).items() if self._clean_path_str(v)},
            lora_paths=[self._clean_path_str(x) for x in (lora_paths or []) if self._clean_path_str(x)],
            audio_vae_path=self._clean_path_str(audio_vae_path) or None,
            audio_encoder_path=self._clean_path_str(audio_encoder_path) or None,
            vision_encoder_path=self._clean_path_str(vision_encoder_path) or None,
            vocoder_path=self._clean_path_str(vocoder_path) or None,
        )
        validation = validate_override_pairing(model_id, self.db.list_models(), ov)
        if set_default:
            resolved = resolve_model_stacks(self.db.list_models(), self.db.list_model_overrides())
            matched = next((s for s in resolved["stacks"] if s.get("model_id") == model_id), None)
            if matched:
                self._remember_pairing("default_pairing", self._build_pairing_snapshot(matched))
        pipeline_ov = self.get_pipeline_overview()
        return {
            "override": ov,
            "validation": validation,
            "pipeline": pipeline_ov,
            "default_pairing": pipeline_ov["default_pairing"],
            "last_working_pairing": pipeline_ov["last_working_pairing"],
        }

    def validate_model_override(self, model_id: str, override: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(override.get("text_encoders") or {}, dict) or not isinstance(override.get("lora_paths") or [], list):
            raise ValueError("text_encoders must be an object and lora_paths a list")
        cleaned = {
            "vae_path": self._clean_path_str(override.get("vae_path")) or None,
            "text_encoders": {
                str(k): self._clean_path_str(v)
                for k, v in (override.get("text_encoders") or {}).items()
                if self._clean_path_str(v)
            },
            "lora_paths": [self._clean_path_str(x) for x in (override.get("lora_paths") or []) if self._clean_path_str(x)],
            "audio_vae_path": self._clean_path_str(override.get("audio_vae_path")) or None,
            "audio_encoder_path": self._clean_path_str(override.get("audio_encoder_path")) or None,
            "vision_encoder_path": self._clean_path_str(override.get("vision_encoder_path")) or None,
            "vocoder_path": self._clean_path_str(override.get("vocoder_path")) or None,
        }
        return validate_override_pairing(model_id, self.db.list_models(), cleaned)

    def _clean_path_str(self, raw: str | None) -> str:
        s = str(raw or "").strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
            s = s[1:-1].strip()
        return s

    def upload_swap_media(self, filename: str, data_base64: str, kind: str = "video") -> dict[str, Any]:
        raw = data_base64.strip()
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        data = base64.b64decode(raw)
        safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(filename).name) or (
            "source.mp4" if kind == "video" else "sheet.png"
        )
        uploads_dir = self.config.media_dir / "swaps" / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / f"{int(time.time() * 1000)}_{safe_name}"
        dest.write_bytes(data)
        out: dict[str, Any] = {"path": str(dest), "url": self._media_url(str(dest)), "kind": kind}
        if kind == "video":
            try:
                info = probe_video(dest)
            except RuntimeError as exc:
                dest.unlink(missing_ok=True)
                raise ValueError(f"{Path(filename).name or 'This file'} is not a video FFmpeg can read") from exc
            out["probe"] = info
            out["plan"] = plan_chunks(info["total_frames"], fps=DEFAULT_FPS)
        return out

    def create_sample_swap_clip(self, duration_sec: float = 14.0) -> dict[str, Any]:
        uploads_dir = self.config.media_dir / "swaps" / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dur = max(2.0, min(60.0, float(duration_sec)))
        dest = uploads_dir / f"sample_{int(round(dur))}s.mp4"
        if not dest.is_file() or dest.stat().st_size == 0:
            generate_sample_source_video(dest, duration_sec=dur, width=640, height=360, fps=DEFAULT_FPS)
        info = probe_video(dest)
        return {
            "path": str(dest),
            "url": self._media_url(str(dest)),
            "probe": info,
            "plan": plan_chunks(info["total_frames"], fps=DEFAULT_FPS),
        }

    def _spawn_swap_worker(self, swap: dict[str, Any]) -> None:
        swap_id = swap["id"]
        work_dir = self.config.media_dir / "swaps" / swap_id

        def _worker() -> None:
            if not self.vram.acquire_gpu(swap_id, 0):
                self.db.update_swap_job(swap_id, status="failed", error="GPU currently held by another job")
                return
            try:
                self.db.update_swap_job(swap_id, status="running", error=None)
                res = run_swap_chain(
                    swap_id=swap_id,
                    source_video=Path(swap["source_video"]),
                    work_dir=work_dir,
                    character_sheet=Path(swap["character_sheet"]) if swap.get("character_sheet") else None,
                    prompt_sections=swap.get("prompt_sections") or {},
                    compiled_prompt=swap.get("compiled_prompt") or "",
                    fps=int(swap.get("fps") or DEFAULT_FPS),
                    chunk_frames=int(swap.get("chunk_frames") or DEFAULT_CHUNK_FRAMES),
                    overlap_frames=int(swap.get("overlap_frames") or DEFAULT_OVERLAP_FRAMES),
                    seam_blend_frames=int(swap.get("seam_blend_frames") if swap.get("seam_blend_frames") is not None else DEFAULT_SEAM_BLEND_FRAMES),
                    color_anchor=bool(swap.get("color_anchor", True)),
                    progress_cb=lambda done, total: self.db.update_swap_job(
                        swap_id, completed_chunks=done, total_chunks=total
                    ),
                )
                self.db.update_swap_job(
                    swap_id,
                    status="done",
                    total_chunks=res["total_chunks"],
                    completed_chunks=res["completed_chunks"],
                    skipped_tail_frames=res["skipped_tail_frames"],
                    output_path=res["output_path"],
                    contact_sheet_path=res["contact_sheet_path"],
                    render_ms=res["render_ms"],
                    error=None,
                )
            except Exception as exc:
                self.db.update_swap_job(swap_id, status="failed", error=str(exc))
            finally:
                self.vram.release_gpu(swap_id)

        threading.Thread(target=_worker, daemon=True, name=f"mf-swap-{swap_id}").start()

    def start_swap_job(
        self,
        *,
        source_video: str,
        title: str = "Character Swap",
        character_sheet: str | None = None,
        prompt_sections: dict[str, Any] | None = None,
        model_name: str | None = None,
        fps: int = DEFAULT_FPS,
        chunk_frames: int = DEFAULT_CHUNK_FRAMES,
        overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
        seam_blend_frames: int = DEFAULT_SEAM_BLEND_FRAMES,
        color_anchor: bool = True,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        src_clean = self._clean_path_str(source_video)
        if not src_clean:
            raise ValueError("source_video path is required")
        src_path = Path(src_clean)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source video not found: {src_path}")

        sheet_clean = self._clean_path_str(character_sheet) or None
        if sheet_clean and sheet_clean.startswith("/media/"):
            sheet_clean = str(safe_resolve_path(self.config.media_dir, sheet_clean[len("/media/") :]))

        info = probe_video(src_path)
        plan = plan_chunks(
            max(1, int(round(info["duration_sec"] * max(1, int(fps))))),
            fps=int(fps),
            chunk_frames=int(chunk_frames),
            overlap_frames=int(overlap_frames),
        )
        compiled = compile_swap_prompt(prompt_sections)
        swap = self.db.create_swap_job(
            source_video=str(src_path),
            title=title,
            character_sheet=sheet_clean,
            prompt_json=prompt_sections or {},
            compiled_prompt=compiled,
            model_name=model_name,
            fps=int(fps),
            chunk_frames=int(chunk_frames),
            overlap_frames=int(overlap_frames),
            seam_blend_frames=int(seam_blend_frames),
            color_anchor=bool(color_anchor),
            project_id=project_id,
            total_chunks=len(plan["chunks"]),
            skipped_tail_frames=plan["skipped_tail_frames"],
        )
        self._spawn_swap_worker(swap)
        return self._decorate_swap(swap)

    def resume_swap_job(self, swap_id: str) -> dict[str, Any]:
        swap = self.db.get_swap_job(swap_id)
        if not swap:
            raise KeyError(f"Swap job not found: {swap_id}")
        self.db.update_swap_job(swap_id, status="queued", error=None)
        refreshed = self.db.get_swap_job(swap_id) or swap
        self._spawn_swap_worker(refreshed)
        return self._decorate_swap(refreshed)

    def get_project(self, project_id: str) -> dict | None:
        proj = self.db.get_project(project_id)
        if not proj:
            return None
        proj["takes"] = [self._decorate_take(t) for t in proj["takes"]]
        proj["cuts"] = [self._decorate_cut(c) for c in proj["cuts"]]
        before, jobs = None, self.db.last_jobs(project_id)
        for shot in proj["shots"]:
            shot["job"] = jobs.get(shot["id"])
            shot["photo_url"] = self._scene_photo_url(shot)
            opts = json.loads(shot.get("options_json") or "{}")
            take = self._current_take(shot, proj["takes"])
            shot["continues"] = bool(opts.get("continues"))
            shot["take_id"] = take["id"] if take else None
            made = (take or {}).get("provenance", {}).get("made_from")
            shot["changed"] = bool(made) and made != self._made_from(shot, proj["bible"], before)
            before = take
        return proj

    @staticmethod
    def _current_take(shot: dict, takes: list[dict]) -> dict | None:
        """The clip a shot has in the film: the one the user approved last, else the newest that was not rejected."""
        mine = [t for t in takes if t["shot_id"] == shot["id"] and t["status"] != "rejected"]
        picked = json.loads(shot.get("options_json") or "{}").get("take_id")
        return next((t for t in mine if t["id"] == picked), None) or max(mine, key=lambda t: t["created_at"], default=None)

    @staticmethod
    def _made_from(shot: dict, bible: list[dict], before: dict | None) -> str:
        """What a clip depends on. A different value later means the clip no longer shows what the film asks for."""
        goes_on = bool(json.loads(shot.get("options_json") or "{}").get("continues")) and before is not None
        return hashlib.sha256(json.dumps([compile_shot_prompt(shot["prompt"], bible)["prompt"], float(shot["duration_sec"]), before["id"] if goes_on else None]).encode()).hexdigest()[:16]

    def _take_before(self, shot: dict) -> dict | None:
        """The clip of the shot before this one, or None for the first shot."""
        proj = self.db.get_project(shot["project_id"])
        number = next(i for i, s in enumerate(proj["shots"]) if s["id"] == shot["id"])
        if not number:
            return None
        take = self._current_take(proj["shots"][number - 1], proj["takes"])
        if take is None:
            raise RuntimeError(f"Shot {number + 1} goes on from shot {number}, which has no clip yet. Make shot {number} first.")
        return take

    def set_shot_options(self, shot_id: str, **options: Any) -> dict:
        """Change some render settings of a shot; None takes one away."""
        shot = self.db.get_shot(shot_id)
        if not shot:
            raise KeyError(f"Shot not found: {shot_id}")
        opts = {k: v for k, v in (json.loads(shot.get("options_json") or "{}") | options).items() if v is not None}
        return self.db.update_shot(shot_id, options_json=json.dumps(opts))

    def set_film_style(self, project_id: str, text: str) -> None:
        """One look for every shot of a film. It replaces the style entries the film had."""
        for e in self.db.list_bible(project_id):
            if e["kind"] == "style":
                self.db.delete_bible_entry(e["id"])
        if text.strip():
            self.db.add_bible_entry(project_id, "style", "Look", re.sub(r"[.\n]+\s*", ", ", text.strip().rstrip(".")))  # one sentence

    def import_model_path(self, raw_path: str) -> dict:
        cleaned = str(raw_path).strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = safe_resolve_path(self.config.models_dir, cleaned)
        info = inspect_model_file(candidate)
        return self.db.upsert_model(info.to_dict())

    def scan_models_folder(self, raw_path: str, *, recursive: bool = True, auto_pair: bool = True) -> dict:
        infos = scan_models_folder(raw_path, recursive=recursive)
        # The same file in two places (a copy, a hard link) is listed once.
        seen: dict[tuple, str] = {}
        for m in self.db.list_models():
            if Path(m["path"]).exists():
                for key in same_file_keys(m["path"], m["sha256_fingerprint"], m["size_bytes"]):
                    seen.setdefault(key, m["path"])
        unique = []
        for i in infos:
            keys = same_file_keys(i.path, i.sha256_fingerprint, i.size_bytes)
            if all(seen.get(key, i.path) == i.path for key in keys):
                unique.append(i)
                seen.update(dict.fromkeys(keys, i.path))
        duplicate_count, infos = len(infos) - len(unique), unique
        batch_rows = self.db.upsert_models_batch([i.to_dict() for i in infos])
        folder = Path(self._clean_path_str(raw_path)).expanduser()
        if (infos or duplicate_count) and folder.is_dir() and not is_inside(folder, self.config.models_dir):
            known = self.db.get_setting("model_folders") or []
            if str(folder.resolve()) not in known:
                self.db.set_setting("model_folders", [*known, str(folder.resolve())])
        registered = []
        counts: dict[str, int] = {
            "diffusion": 0,
            "vae": 0,
            "text_encoder": 0,
            "lora": 0,
            "audio": 0,
            "vision": 0,
            "other": 0,
        }
        for i, rec in zip(infos, batch_rows):
            rec["role"] = i.role
            rec["component_type"] = i.component_type
            registered.append(rec)
            role = str(i.role or "").lower()
            if role == "diffusion":
                counts["diffusion"] += 1
            elif role == "vae":
                counts["vae"] += 1
            elif role == "text_encoder":
                counts["text_encoder"] += 1
            elif role == "lora":
                counts["lora"] += 1
            elif role in ("audio_vae", "audio_encoder", "vocoder"):
                counts["audio"] += 1
            elif role == "vision_encoder":
                counts["vision"] += 1
            else:
                counts["other"] += 1

        auto_paired_count = self._auto_pair() if auto_pair and registered else 0
        return {
            "scanned_count": len(registered),
            "counts_by_role": counts,
            "auto_paired_count": auto_paired_count,
            "default_pairing": self.db.get_setting("default_pairing"),
            "models": registered,
            "duplicate_count": duplicate_count,
            "path": str(raw_path).strip(),
        }

    def _auto_pair(self) -> int:
        """Pair every model with the VAE, encoders and LoRAs it needs; keeps saved pairings that work."""
        auto_paired_count = 0
        existing_ov = self.db.list_model_overrides()
        resolved = resolve_model_stacks(self.db.list_models(), existing_ov)
        for st in resolved["stacks"]:
            mid = st.get("model_id")
            if not mid:
                continue
            if mid in existing_ov:
                # Keep a saved pairing unless it cannot run and the newly scanned files fix that.
                if run_blocker(st["architecture"], st["diffusion_path"], st["vae_path"], st["text_encoders"]) is None:
                    continue
                others = {k: v for k, v in existing_ov.items() if k != mid}
                st = next(s for s in resolve_model_stacks(self.db.list_models(), others)["stacks"] if s["model_id"] == mid)
                if run_blocker(st["architecture"], st["diffusion_path"], st["vae_path"], st["text_encoders"]) is not None:
                    continue
            has_aux = bool(
                st.get("vae_path")
                or st.get("text_encoders")
                or st.get("lora_paths")
                or st.get("audio_vae_path")
                or st.get("vision_encoder_path")
            )
            if has_aux:
                self.db.set_model_override(
                    mid,
                    vae_path=st.get("vae_path"),
                    text_encoders=dict(st.get("text_encoders") or {}),
                    lora_paths=list(st.get("lora_paths") or []),
                    audio_vae_path=st.get("audio_vae_path"),
                    audio_encoder_path=st.get("audio_encoder_path"),
                    vision_encoder_path=st.get("vision_encoder_path"),
                    vocoder_path=st.get("vocoder_path"),
                )
                auto_paired_count += 1
        preferred_id = next((c["model_id"] for c in self.model_choices() if c["blocker"] is None), None) or next(
            (s["model_id"] for s in resolved["stacks"] if s.get("ready") and s["architecture"] != "unknown"), None
        )
        if not self.db.get_setting("default_pairing") and preferred_id:
            preferred = next(s for s in resolved["stacks"] if s["model_id"] == preferred_id)
            self._remember_pairing("default_pairing", self._build_pairing_snapshot(preferred))
        return auto_paired_count

    def _face_finder(self) -> str | None:
        """The face finder ComfyUI's face detailer uses, wherever it is on this PC. Without it clips keep their faces as they are."""
        known = self.db.get_setting("face_finder")
        if known and Path(known).is_file():
            return known
        for f in [self.config.models_dir, *map(Path, self.db.get_setting("model_folders") or [])]:  # Find my models fills these
            found = sorted([*f.glob("face_yolov8*.pt"), *f.glob("ultralytics/**/face_yolov8*.pt")], key=lambda p: ("8m" not in p.name, p.name))
            if found:
                self.db.set_setting("face_finder", str(found[0]))
                return str(found[0])
        return None

    def scan_all_models(self) -> dict[str, Any]:
        """Scan the library, folders scanned before, Downloads and every ComfyUI models folder on this PC."""
        remembered = [Path(p) for p in self.db.get_setting("model_folders") or []]
        folders: list[Path] = []
        for f in [self.config.models_dir, *remembered, *find_model_folders(), Path.home() / "Downloads"]:
            f = f.resolve()
            if f.is_dir() and not any(f == g or f.is_relative_to(g) for g in folders):
                folders.append(f)
        before = {m["id"] for m in self.db.list_models()}
        removed = []
        for m in self.db.list_models():
            # A file on an unplugged drive is not gone, so its drive must be there.
            if not Path(m["path"]).exists() and Path(Path(m["path"]).anchor).exists():
                self.db.delete_model(m["id"])
                removed.append(m["name"])
        if (self.db.get_setting("default_pairing") or {}).get("model_id") not in {m["id"] for m in self.db.list_models()}:
            self.db.set_setting("default_pairing", None)
        results = []
        for f in folders:
            res = self.scan_models_folder(str(f), auto_pair=False)
            results.append({"path": str(f), "found": res["scanned_count"], "duplicates": res["duplicate_count"]})
        self._auto_pair()
        models = self.db.list_models()
        return {
            "folders": results,
            "total": len(models),
            "new": len({m["id"] for m in models} - before),
            "removed": removed,
            "library": str(self.config.models_dir.resolve()),
            "outside_library": sum(not is_inside(m["path"], self.config.models_dir) for m in models),
            "ready": [c for c in self.model_choices() if c["blocker"] is None],
        }

    def gather_models(self) -> dict[str, Any]:
        """Put every registered model file into the library folder. Originals are never moved or deleted."""
        library = self.config.models_dir.resolve()
        blocked = {c["model_id"]: c["blocker"] for c in self.model_choices() if c["blocker"]}
        done = {"linked": 0, "copied": 0}
        skipped = []
        # Links take no time, so they go before copies from other drives.
        for m in sorted(self.db.list_models(), key=lambda m: Path(m["path"]).anchor.lower() != library.anchor.lower()):
            src = Path(m["path"])
            if is_inside(src, library):
                continue
            try:
                if src.is_dir():
                    raise OSError("model folder, used from where it is")
                if m["id"] in blocked and src.anchor.lower() != library.anchor.lower():
                    raise OSError(f"not copied from {src.anchor} because it cannot run: {blocked[m['id']]}")
                target, how = place_in_library(src, library_target(src, _classify_record(m)[0], library))
            except OSError as exc:
                skipped.append({"name": m["name"], "reason": str(exc)})
                continue
            self.db.relocate_model(m["id"], m["path"], str(target))
            done[how] += 1
        return {"path": str(library), **done, "skipped": skipped}

    def pick_folder_dialog(self) -> dict:
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "print(filedialog.askdirectory(title='Select Models Folder') or '')"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or "Folder picker unavailable")
        picked = res.stdout.strip()
        return {"path": picked, "cancelled": not bool(picked)}

    def apply_template(self, project_id: str, template_id: str) -> dict:
        if not self.db.get_project(project_id):
            raise KeyError(f"Project not found: {project_id}")
        tpl = get_template(template_id)
        created = []
        for idx, s in enumerate(tpl["shots"], start=1):
            created.append(
                self.db.add_shot(
                    project_id,
                    s["title"],
                    s["prompt"],
                    task=s.get("task", "t2v"),
                    duration_sec=s.get("duration_sec", 2.0),
                    width=s.get("width", 640),
                    height=s.get("height", 360),
                    seed=100 + idx * 13,
                )
            )
        return {"template_id": template_id, "shots_added": len(created), "shots": created}

    def start_brief(self, idea: str, *, kind: str = "", seconds: float | None = None, people: list[str] | None = None, exact: bool = False, card: dict | None = None, then: Callable[[dict], None] | None = None) -> dict[str, Any]:
        """then: called with the finished plan, before it is said to be done. The Director reads an idea and makes a plan in the background: see brief. A new one replaces the one being written. exact: only split the user's own words."""
        idea = idea.strip()[:6000]
        if not idea and not card:
            raise ValueError("Write your idea first")
        if card:  # what was seen in a reference video, corrected by the user
            if kind in ("photo", "clip"):
                raise ValueError("A video can start a short drama or a film. Choose one of those.")
            kind, exact = kind or "film", False
            seconds = seconds or writer.read_length(idea) or max(10.0, min(float(writer.LONGEST), float(card.get("seconds") or 60)))
        if kind and kind not in writer.KINDS:
            raise ValueError(f"Unknown kind {kind!r}")
        brief: dict[str, Any] = {"id": uuid.uuid4().hex[:12], "state": "working", "step": "Reading your idea", "idea": idea, "asked": kind, "exact": exact, "card": card}
        self._brief = brief
        names = [p["name"] for p in self.db.list_personas() if p["id"] in set(people or [])]
        threading.Thread(target=self._write_brief, args=(brief, kind, seconds, names, then), daemon=True, name="director-brief").start()
        return dict(brief)

    def brief(self, brief_id: str) -> dict[str, Any]:
        if self._brief.get("id") != brief_id:
            raise KeyError("That plan was replaced by a newer one")
        return dict(self._brief)

    def watch(self, video: str) -> dict[str, Any]:
        """Reads a reference video in the background: see seen. A new one replaces the one being read."""
        path, w, h = self._resolve_clip(video)
        seen: dict[str, Any] = {"id": uuid.uuid4().hex[:12], "state": "working", "step": "Opening the video"}
        self._seen = seen

        def step(text: str) -> None:
            if self._seen is not seen:
                raise writer.Stopped
            seen["step"] = text

        def work() -> None:
            try:
                card = watcher.read(path, {p["name"].strip().lower() for p in self.db.list_personas()}, step)
                seen.update(card={**card, "tall": h > w}, step="", state="done")
            except writer.Stopped:
                pass
            except Exception as err:  # noqa: BLE001
                seen.update(state="failed", error=str(err) if isinstance(err, RuntimeError) else f"The video could not be read: {err}")

        threading.Thread(target=work, daemon=True, name="director-watch").start()
        return dict(seen)

    def seen(self, watch_id: str) -> dict[str, Any]:
        if self._seen.get("id") != watch_id:
            raise KeyError("That video was replaced by a newer one")
        return dict(self._seen)

    def stop_watch(self, watch_id: str) -> None:
        if self._seen.get("id") == watch_id:
            self._seen = {}

    def stop_brief(self, brief_id: str) -> None:
        if self._brief.get("id") == brief_id:
            self._brief = {}

    def _write_brief(self, brief: dict, kind: str, seconds: float | None, names: list[str], then: Callable[[dict], None] | None = None) -> None:
        def step(text: str) -> None:
            if self._brief is not brief:
                raise writer.Stopped
            brief["step"] = text

        try:
            idea, model = brief["idea"], None if brief["exact"] else writer.writer_model(self.db.get_setting("writer_model"))
            seconds = seconds or writer.read_length(idea)
            found = kind or writer.read_kind(idea, seconds)
            why = "you chose it" if kind else "from your words" if found else ""
            better, note = "", "" if model or brief["exact"] else "The writer (Ollama) is not running, so your own words are used."
            script = sum(bool(who) for who, _, _ in writer.script_lines(idea)) >= 2
            if model and found not in ("drama", "film"):
                step("Improving your words")
                got = writer.improve(idea, names, model)
                better, note = got["better"], got["note"]
                if not found:
                    found, why = got["kind"], "a guess, change it if it is wrong"
            found = found or "clip"
            seconds = 0 if found == "photo" else max(1.0, min(15.0 if found == "clip" else writer.LONGEST, seconds or writer.USUAL_SECONDS[found]))
            plan: dict[str, Any] = {}
            cast = None
            if brief["card"]:
                if not model:
                    raise RuntimeError("The writer (Ollama) is not running. Start Ollama and try again.")
                step("Thinking of a new story")
                new = watcher.retell(brief["card"], idea, names, {p["name"].strip().lower() for p in self.db.list_personas()}, model)
                idea, cast, script = new["idea"], new["cast"], False
                why = "like your video"
            if found in ("drama", "film"):
                if model and not script:
                    step("Planning the story")
                    plan = writer.write_story(idea, found, seconds, names, model, step, cast)
                else:
                    shots = writer.from_script(idea)
                    who = dict.fromkeys([*names, *(s["speaker"] for s in shots if s["speaker"])])
                    plan = {"title": "", "people": [{"name": n, "look": ""} for n in who], "shots": shots, "note": note}
                note = plan.pop("note")
            step("")
            brief.update(kind=found, why=why, seconds=seconds, better=better, note=note, plan=plan, writer=model or "")
            if then:
                then(brief)
            brief["state"] = "done"
        except writer.Stopped:
            pass
        except Exception as err:  # noqa: BLE001
            brief.update(state="failed", error=str(err) if isinstance(err, RuntimeError) else f"The plan could not be made: {err}")

    def make_long_video(self, story: str, *, seconds: float, people: list[str], shape: str = "16:9", quality: str = "good", look: str = "", photos_first: bool = False, one_take: bool = False) -> dict[str, Any]:
        """One button: write the scenes, make every clip from the faces and one picture of each place, join them. It goes on when the page is closed.

        photos_first: stop after the scene photos, until long_video_clips is called.
        one_take: every clip goes on from the last second of the one before, so there are no cuts.
        """
        saved = {p["name"].strip().lower(): p["id"] for p in self.db.list_personas() if p["id"] in set(people)}

        def make(brief: dict) -> None:
            plan = brief["plan"]
            for p in plan.get("people") or []:  # the person the user picked, whatever look the writer gave them
                p["persona_id"] = saved.get(p["name"].strip().lower())
            if not one_take and not photos_first:
                plan = {**plan, "shots": writer.joined(plan.get("shots") or [], 8.0 if quality == "good" else 12.0)}
            pid = self.make_story({**plan, "kind": "film", "look": look, "shape": shape, "continuous": one_take})["project_id"]
            self.db.set_auto_join(pid, "photos" if photos_first else "join")
            self.generate_all_pending(pid, "scene-photo" if photos_first else "auto", quality)
            brief["project_id"] = pid

        if one_take:
            story = "One unbroken take in one single place, the camera never cuts. " + story
        return self.start_brief(story, kind="film", seconds=seconds, people=people, then=make)

    def long_video_clips(self, project_id: str, quality: str = "good", shot_ids: list[str] | None = None) -> dict[str, Any]:
        """Make the clips that are missing, or these again; the joined video follows by itself. In one take, what follows a clip starts from it, so it is made again too."""
        if shot_ids:
            again = set(shot_ids)
            for before, shot in zip(shots := (self.db.get_project(project_id) or {"shots": []})["shots"], shots[1:]):
                if before["id"] in again and json.loads(shot["options_json"] or "{}").get("continues"):
                    again.add(shot["id"])
            shot_ids = [s["id"] for s in shots if s["id"] in again]
        made = self.generate_all_pending(project_id, quality=quality, shot_ids=shot_ids)
        self.db.set_auto_join(project_id, "join")
        if not made["queued_count"]:
            self._join_long_video(project_id)
        return made

    def _join_long_video(self, project_id: str) -> None:
        """Join a Long Video when its last clip is there. A clip made again joins it again."""
        proj = self.db.get_project(project_id)
        if not proj or proj.get("auto_join") != "join" or not proj["shots"]:
            return
        if any(j["state"] in ("queued", "running") for j in self.db.last_jobs(project_id).values()):
            return
        takes = [self._current_take(s, proj["takes"]) for s in proj["shots"]]
        if any(t is None or not str(t["media_path"]).endswith(".mp4") for t in takes):
            return
        self.render_cut(project_id, every_shot=True, normalize_lufs=True)

    def make_story(self, plan: dict[str, Any]) -> dict[str, Any]:
        """A plan the user agreed to, as a film project or a drama episode. It renders nothing yet."""
        kind = plan.get("kind")
        shots = [s for s in plan.get("shots") or [] if str(s.get("what") or "").strip() or str(s.get("line") or "").strip()]
        if kind not in ("film", "drama") or not shots:
            raise ValueError("The plan has no shots yet")
        title = str(plan.get("title") or "").strip()[:80] or ("My drama" if kind == "drama" else "My film")
        proj = self.db.create_project(title, "Made with the Director")
        saved, cast = {p["id"]: p for p in self.db.list_personas()}, []
        for p in plan.get("people") or []:
            name, look = str(p.get("name") or "").strip(), str(p.get("look") or "").strip()
            if not name:
                continue
            persona = saved.get(p.get("persona_id") or "") or self.character_for(name, traits=look)
            cast.append((name, persona))
            wears = str(persona.get("wardrobe") or "").split(",")[0].strip()  # a close-up of hands needs the sleeves too
            self.db.add_bible_entry(proj["id"], "character", name, look if persona["id"] not in saved else f"wears {wears}" if wears else "")
        self.set_film_style(proj["id"], str(plan.get("look") or ""))
        w, h = _resolve_dimensions("9:16" if kind == "drama" else str(plan.get("shape") or "16:9"), "720p", None, None)
        episode = None
        if kind == "drama":
            series = self.db.create_drama_series(title)
            for name, persona in cast:
                self.db.add_drama_cast(series["id"], name, persona_id=persona["id"], visual_traits=persona.get("traits") or "")
            script = "\n".join(f"{s['speaker']}: {s['line']}" if s.get("line") and s.get("speaker") else str(s.get("what") or "") for s in shots)
            episode = self.db.create_drama_episode(series["id"], proj["id"], 1, title, "", script, resolution="720p")
        seed = int(time.time() * 1000) % 90000
        for i, s in enumerate(shots):
            words = writer.shot_words(s)
            seen = [persona["id"] for name, persona in cast if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", words, re.I)][:3]
            opts = {**({"characters": seen} if seen else {}), **({"continues": True} if plan.get("continuous") and i else {}), **({"place": str(s["place"]).strip().rstrip(".")} if str(s.get("place") or "").strip() else {})}
            length = max(1.0, min(15.0, float(s.get("seconds") or 4)))
            shot = self.db.add_shot(proj["id"], str(s.get("title") or f"Shot {i + 1}")[:80], words, task="t2v", duration_sec=length, width=w, height=h, seed=seed + i * 17, options=opts or None)
            if episode:
                self.db.add_drama_beat(episode["id"], shot["id"], i, "dialogue" if s.get("line") else "reaction", str(s.get("speaker") or ""), "", str(s.get("line") or ""), "", length, words)
        return {"project_id": proj["id"], "episode_id": (episode or {}).get("id"), "series_id": (episode or {}).get("series_id"), "shots": len(shots)}

    def direct_and_shoot(
        self,
        *,
        title: str = "",
        story: str = "",
        blueprint_id: str = "noir_thriller",
        beats: list[dict[str, Any]] | None = None,
        model: str = "auto",
        cast: str = "",
        location: str = "",
        aspect: str | None = None,
        resolution: str = "480p",
        auto_queue: bool = True,
        quality: str = "good",
        continuous: bool = False,
    ) -> dict[str, Any]:
        """continuous: every shot goes on from the end of the one before, as one unbroken take."""
        family = self._model_family(model)
        planned = plan_director_storyboard(
            story,
            blueprint_id=blueprint_id,
            model=family,
            cast=cast,
            location=location,
            aspect=aspect,
        )
        eff_aspect = aspect or planned["aspect"]
        beat_cards = compile_beat_cards(  # the look belongs to the film, not to each shot: see set_film_style
            beats or planned["beats"], model=family, cast=", ".join(planned["cast_list"]) or cast, location=location or planned["location"],
        )

        proj_name = title.strip() or f"Director: {planned['blueprint']['name']}"
        proj = self.db.create_project(
            proj_name,
            f"Directed from zero-LLM blueprint '{planned['blueprint']['name']}' ({len(beat_cards)} beats).",
        )
        for char_name in planned["cast_list"]:
            self.character_for(char_name)
            self.db.add_bible_entry(proj["id"], "character", char_name, "")  # the user adds looks; filler would end up in every prompt
        if planned["location"]:
            self.db.add_bible_entry(proj["id"], "location", planned["location"], "")

        self.set_film_style(proj["id"], planned["blueprint"]["default_style"])

        dims = _resolve_dimensions(eff_aspect, resolution, None, None)
        chosen_model = None if (not model or model.lower() == "auto") else model
        shots = []
        jobs = []
        base_seed = int(time.time() * 1000) % 90000
        for idx, b in enumerate(beat_cards):
            shot = self.db.add_shot(
                proj["id"],
                f"{b['role']} · {b['title']}",
                b["words"] if b["family"] == "minimax-h3" else b["compiled_prompt"],  # H3's layout is made when it renders
                task="t2v",
                duration_sec=float(b["duration_sec"]),
                width=dims[0],
                height=dims[1],
                steps=8 if resolution in ("360p", "480p") else 12,
                seed=base_seed + idx * 17,
                model_name=chosen_model,
                options={"continues": True} if continuous and idx else None,
            )
            shots.append(shot)
            if auto_queue:
                jobs.append(self.enqueue_shot(shot["id"], backend="auto", quality=quality))

        gate_task = self.db.create_director_task(
            proj["id"],
            "approve-480p-drafts-before-1080p",
            gate="final-cut",
        )
        return {
            "project": proj,
            "project_id": proj["id"],
            "blueprint": planned["blueprint"],
            "aspect": eff_aspect,
            "resolution": resolution,
            "shots": shots,
            "jobs": jobs,
            "queued_count": len(jobs),
            "gate_task": gate_task,
            "total_duration_sec": round(sum(float(b["duration_sec"]) for b in beat_cards), 2),
        }

    def plan_from_script(self, project_id: str, script: str) -> dict:
        proj = self.db.get_project(project_id)
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        plan = plan_film_from_script(script, project_name=proj["name"])
        bible_created = [
            self.db.add_bible_entry(project_id, b["kind"], b["name"], b["description"])
            for b in plan["bible"]
        ]
        shots_created = [
            self.db.add_shot(
                project_id,
                s["title"],
                s["prompt"],
                task=s["task"],
                duration_sec=s["duration_sec"],
                width=s["width"],
                height=s["height"],
                seed=s["seed"],
            )
            for s in plan["shots"]
        ]
        existing_gates = {t["gate"] for t in proj["director_tasks"] if t.get("gate")}
        gates_created = []
        for gate_name in plan["gates"]:
            if gate_name not in existing_gates:
                cap = {
                    "story-bible": "visual-consistency",
                    "shot-plan": "production-planning",
                    "final-cut": "assembly",
                }[gate_name]
                gates_created.append(self.db.create_director_task(project_id, cap, gate=gate_name))
        return {
            "bible_added": len(bible_created),
            "shots_added": len(shots_created),
            "gates_added": len(gates_created),
        }

    def enqueue_shot(self, shot_id: str, backend: str = "auto", quality: str = "", fresh: bool = False) -> dict:
        """quality: a Quality button for this shot. backend "scene-photo" makes only the photo the clip will start from.
        fresh: try something different (another seed, so also another scene photo)."""
        shot = self.db.get_shot(shot_id)
        if not shot:
            raise KeyError(f"Shot not found: {shot_id}")
        if quality:
            self._use_quality(shot, quality)
        if fresh:
            self.db.update_shot(shot_id, seed=(int(shot["seed"]) + 7919) % 1_000_000)
        if backend == "scene-photo" and (shot["task"] == "t2i" or not self._photo_settings("fast")):
            raise ValueError("Scene photos are for videos and need SenseNova-U1.6, which is not installed or cannot run here")
        job = self.db.create_job(shot["project_id"], shot_id, backend=backend)
        self._jobs.put(job["id"])
        return job

    def _photo_settings(self, quality: str) -> dict[str, Any] | None:
        found = {q["id"]: q for q in self.quality_choices()["photo"]}
        return found.get(quality) or next(iter(found.values()), None)

    def _use_quality(self, shot: dict, quality: str) -> None:
        """Give a shot the tested settings behind a Quality button. A model the user picked for it stays."""
        photo = shot["task"] == "t2i"
        if photo:
            quality = {"preview": "fast", "good": "best"}.get(quality, quality)
        elif quality == "fast":
            quality = "preview"
        opts = json.loads(shot.get("options_json") or "{}")
        choice = next((q for q in self.quality_choices()["photo" if photo else "video"] if q["id"] == quality), None)
        if quality not in ("fast", "preview", "good", "best"):
            raise ValueError(f"Unknown quality {quality!r}. Expected preview, good or best (photos: fast or best)")
        fields: dict[str, Any] = {}
        if choice and shot.get("model_name") in (None, "", "auto", choice["model_id"]):
            fields = {"model_name": choice["model_id"], "steps": choice["steps"]}
            opts.update(lora_paths=choice["lora_paths"], accel_profile=choice["accel_profile"])
        if not photo:
            if opts.get("photo_first") or not (opts.get("characters") and self._reference_model()):
                opts["photo_first"] = "fast" if quality == "preview" else "best"
            if quality != "preview":
                size = _same_shape(int(shot["width"]), int(shot["height"]), "1080p" if quality == "best" else "720p")
                if min(size) > min(shot["width"], shot["height"]):
                    fields["width"], fields["height"] = size
        self.db.update_shot(shot["id"], options_json=json.dumps(opts), **fields)

    def character_for(self, name: str, *, traits: str = "", marks: str = "", wardrobe: str = "") -> dict:
        """The saved character with this name and look, made when it is new. A different look means a different person."""
        same = [p for p in self.db.list_personas() if p["name"].strip().lower() == name.strip().lower()]
        for p in same:
            if not traits.strip() or not p["traits"].strip() or p["traits"].strip().lower() == traits.strip().lower():
                return p
        return self.db.create_persona(name, "", traits=traits, marks=marks, wardrobe=wardrobe)

    def _people_in(self, shot: dict, opts: dict, bible: list[dict]) -> list[dict]:
        """Whose photos this shot needs: chosen for it, tagged @Name, or in the project's cast and named in the shot."""
        text = shot["prompt"]
        named = lambda n, at="": bool(re.search(rf"(?<![\w@]){at}{re.escape(n)}(?!\w)", text, re.I))  # noqa: E731
        cast = {str(e["name"]).strip().lower(): e for e in bible if e["kind"] == "character" and str(e["name"]).strip()}
        saved, found = self.db.list_personas(), {}
        chosen = {p["id"] for p in saved} & set(opts.get("characters") or [])
        for p in saved:
            name = p["name"].strip()
            key = name.lower()
            if p["id"] in chosen or (name and key not in found and not chosen and (named(name, "@") or (key in cast and (named(name) or named(name, "@"))))):
                found[key] = {"name": name, "id": p["id"], "photo": p.get("face_media"), "persona": p}
        for key, e in cast.items():  # a photo added straight to the Story Bible
            path = self._local_media(e.get("ref_media"))
            if path and key not in found and (named(e["name"]) or named(e["name"], "@")):
                found[key] = {"name": e["name"], "id": e["id"], "photo": path}
        return list(found.values())[:3]

    def _local_media(self, ref: str | None) -> str | None:
        try:
            return self._resolve_start_image(ref) if ref else None
        except (ValueError, OSError):
            return None

    def _make_photo(self, backend: Any, job_id: str, name: str, prompt: str, size: tuple[int, int], faces: list[str], settings: dict, seed: int, folder: Path, report: Any) -> str:
        stack = resolve_stack_for_request(settings["model_id"], self.db.list_models(), self.db.list_model_overrides())
        stack = with_loras(stack, settings["lora_paths"])
        req = GenerationRequest(
            job_id=f"{job_id}_{name}", task="t2i", prompt=prompt, width=size[0], height=size[1], duration_sec=0.0, fps=24, steps=settings["steps"], seed=seed,
            model_path=stack.diffusion_path, architecture=stack.architecture, vae_path=stack.vae_path, text_encoders=stack.text_encoders, lora_paths=stack.lora_paths,
            accel_profile=settings["accel_profile"], reference_images=faces or None, face_finder=self._face_finder(), title=name,
        )
        return str(self._generate_when_free(backend, req, folder, report).media_path)

    def _place_photo(self, shot: dict, opts: dict, bible: list[dict], backend: Any, job_id: str, report: Any) -> str | None:
        """One empty picture of a place that several shots of a story share, so the kitchen stays the same kitchen."""
        place = opts.get("place") or ""
        if not place or place not in shot["prompt"] or sum(place in s["prompt"] for s in self.db.get_project(shot["project_id"])["shots"]) < 2:
            return None
        look = next((e["description"] for e in bible if e["kind"] == "style"), "")
        look = look and full_look(f"Style: {look}")[7:]
        size = _same_shape(shot["width"], shot["height"], "1080p")
        path = self.config.media_dir / "takes" / shot["project_id"] / f"place_{hashlib.sha256(json.dumps([place, look, size]).encode()).hexdigest()[:12]}.png"
        if not path.is_file():
            made = self._make_photo(backend, job_id, "place", place_prompt(place, look), size, [], self._photo_settings("fast"), 7, path.parent, report)
            os.replace(made, path)
        return str(path)

    def _faces(self, people: list[dict], backend: Any, job_id: str, report: Any, settings: dict | None = None) -> list[str]:
        """One photo per person. A character without one gets a portrait now and keeps it for every later scene."""
        faces = []
        for person in people:
            path = self._local_media(person["photo"])
            if path is None and "persona" in person:
                p = person["persona"]
                path = self._make_photo(
                    backend, job_id, "portrait", portrait_prompt(p["name"], p["traits"], p["marks"], p["wardrobe"]), (1024, 1024), [],
                    settings or self._photo_settings("best"), 7, self.config.media_dir / "characters" / p["id"], report,
                )
                self.db.update_persona(p["id"], face_media=path)
            if path:
                faces.append(path)
        return faces

    def _scene_photo(self, shot: dict, opts: dict, prompt: str, people: list[dict], backend: Any, job_id: str, report: Any) -> str:
        """The photo a clip starts from. Kept with the shot, so the storyboard photo is the one that gets animated."""
        faces = self._faces(people, backend, job_id, report)
        key = hashlib.sha256(json.dumps([prompt, shot["seed"], shot["width"] > shot["height"], faces]).encode()).hexdigest()[:16]
        made = opts.get("scene_photo") or {}
        if made.get("key") == key and Path(str(made.get("path"))).is_file():
            return made["path"]
        path = self._make_photo(
            backend, job_id, "scene", scene_prompt(prompt, [p["name"] for p in people]), _same_shape(shot["width"], shot["height"], "1080p"), faces,
            self._photo_settings("fast" if faces else opts.get("photo_first") or "fast"), shot["seed"], self.config.media_dir / "takes" / shot["project_id"], report,
        )
        opts["scene_photo"] = {"key": key, "path": path}
        self.db.update_shot(shot["id"], options_json=json.dumps(opts))
        return path

    def _generate_when_free(self, backend: Any, req: GenerationRequest, out_dir: Path, report: Any, job_id: str | None = None, adm: dict | None = None) -> Any:
        """Render, and wait first while another program fills the card."""
        job_id = job_id or req.job_id.rsplit("_scene", 1)[0].rsplit("_portrait", 1)[0]
        while True:
            try:
                return backend.generate(req, out_dir, progress_cb=report)
            except GpuBusy as busy:
                needed = busy.needed_mib
            self._wait_for_gpu(job_id, needed, adm or {"allowed": True, "status": "pass", "reasons": []})

    def promote_take_to_hd(
        self,
        take_id: str,
        *,
        resolution: str = "1080p",
        steps: int = 14,
    ) -> dict[str, Any]:
        take = self.db.get_take(take_id)
        if not take:
            raise KeyError(f"Take not found: {take_id}")
        proj = self.db.get_project(take["project_id"])
        shot = next((s for s in (proj or {}).get("shots", []) if s["id"] == take["shot_id"]), None)
        if not shot:
            raise KeyError(f"Shot not found for take: {take_id}")
        sw, sh = int(shot.get("width") or 640), int(shot.get("height") or 360)
        width, height = _same_shape(sw, sh, resolution)
        opts = json.loads(shot.get("options_json") or "{}")
        res = self.quick_create(
            str(shot["prompt"]),
            task=str(shot.get("task") or "t2v"),
            style="",
            resolution="custom",
            width=width,
            height=height,
            duration_sec=float(shot.get("duration_sec") or 2.0),
            steps=max(4, min(50, int(steps))),
            seed=int(take.get("seed") or shot.get("seed") or 42),
            model_name=shot.get("model_name") or None,
            negative_prompt=str(opts.get("negative_prompt") or ""),
            start_image=opts.get("start_image") or None,
            source_video=opts.get("source_video") or None,
            source_start=float(opts.get("source_start") or 0),
            characters=opts.get("characters") or None,
            end_image=opts.get("end_image") or None,
            reference_images=opts.get("reference_images") or None,
            reference_model=opts.get("reference_model") or "",
            accel_profile="quality",  # the faster profiles would make the draft's own 704 px again and only enlarge it
            lora_paths=opts.get("lora_paths"),
            project_name=(proj or {}).get("name") or None,
        )
        return {**res, "promoted_from_take_id": take_id, "resolution": resolution, "locked_seed": int(take.get("seed") or 42)}

    def score_take_consistency(self, take_id: str, ref_path: str) -> dict[str, Any]:
        take = self.db.get_take(take_id)
        if not take or not take.get("media_path"):
            raise KeyError(f"Take not found: {take_id}")
        return score_reference_consistency(Path(str(take["media_path"])), Path(self._clean_path_str(ref_path)))

    def retry_job(self, job_id: str) -> dict:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if job["state"] not in ("failed", "cancelled"):
            raise ValueError(f"Only failed or cancelled jobs can be retried (current state: {job['state']})")
        return self.enqueue_shot(job["shot_id"], job.get("backend") or "auto")

    def quick_create(
        self,
        prompt: str,
        *,
        task: str = "t2v",
        style: str = "Cinematic",
        aspect: str = "16:9",
        resolution: str = "360p",
        width: int | None = None,
        height: int | None = None,
        duration_sec: float = 2.0,
        steps: int = 12,
        backend: str = "auto",
        model_name: str | None = None,
        recipe_id: str | None = None,
        accel_profile: str = "balanced",
        negative_prompt: str = "",
        seed: int | None = None,
        start_image: str | None = None,
        end_image: str | None = None,
        reference_images: list[Any] | None = None,
        reference_model: str = "",
        project_name: str | None = None,
        hires_fix: bool = False,
        lora_paths: list[str] | None = None,
        characters: list[str] | None = None,
        photo_first: str = "",
        quality: str = "",
        source_video: str | None = None,
        source_start: float = 0.0,
    ) -> dict:
        """source_video: put the one person in characters into this clip; the prompt then says who is replaced. lora_paths: "path" or "path@strength"; None keeps the LoRAs paired with the model, [] uses none.
        characters: ids of saved characters to show (or write @Name in the prompt). photo_first: "fast" or "best" makes a photo
        of the scene and animates it; leave it empty with characters, their own photos keep the face better. quality: preview, good or best (photos: fast, best) chooses the tested model and settings."""
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty")
        if task not in ("t2v", "i2v", "t2i"):
            raise ValueError(f"Unsupported task '{task}'. Expected t2v, i2v, or t2i.")
        dims = _resolve_dimensions(aspect, resolution, width, height)
        chosen_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
        if chosen_model and chosen_model.lower() == "auto":
            chosen_model = None
        if recipe_id:
            rcp = self.db.get_recipe(recipe_id)
            if rcp:
                rdata = rcp["recipe"]
                if not chosen_model:
                    chosen_model = rdata.get("model_id") or rdata.get("model")
                if lora_paths is None and rdata.get("model_id") and chosen_model == rdata["model_id"]:
                    lora_paths = rdata.get("lora_paths")
                if resolution == "360p" and not (width and height) and aspect == "16:9" and rdata.get("width") and rdata.get("height"):
                    dims = (int(rdata["width"]), int(rdata["height"]))
        if source_video:
            source_video, *shape = self._resolve_clip(source_video)
            if task != "t2v" or start_image or end_image or reference_images:
                raise ValueError("Putting a person into a clip works with task t2v, without other photos")
            if len(characters or []) != 1:
                raise ValueError("Pick one person to put into the clip")
            if not (self._swap_lora() and self._reference_model() and self._reference_speed()):
                raise ValueError("This needs three MiniMax H3 files: h3_character_swap, minimax_h3_ref2va and a ref2v turbo LoRA. Press Find my models if you have them")
            # Up to 5 s: the model looks at the clip while it draws, so a clip costs twice its own length.
            dims, duration_sec, style, steps, lora_paths = _same_shape(*shape, "720p"), min(5.2, float(duration_sec)), "", 8, None
            accel_profile, photo_first, quality = "quality", "", ""
        if end_image:
            if task != "i2v":
                raise ValueError("An end photo needs Image to Video (task i2v)")
        references = []
        for item in reference_images or []:
            item = item if isinstance(item, dict) else {"path": item}
            references.append({"path": self._resolve_start_image(str(item.get("path") or "")), "name": str(item.get("name") or "").strip()[:80]})
        if references:
            if task != "t2v" or start_image or end_image:
                raise ValueError("Reference photos work with Text to Video, without a start or end photo")
            if len(references) > 4:
                raise ValueError("Use at most 4 reference photos")
            if reference_model and self._reference_model(reference_model) is None:
                raise ValueError(f"No installed H3 reference model is called {reference_model[:80]!r}")
            if self._reference_model() is None:
                raise ValueError("Reference photos need the H3 reference model (minimax_h3_ref2va_pruned_int8_convrot). Press Find my models if you have it")
        if end_image or references or source_video:
            what = "end on a chosen photo" if end_image else "put a person into a clip" if source_video else "use reference photos"
            ready = [c["model_id"] for c in self.model_choices() if c["architecture"] == "minimax-h3" and c["blocker"] is None]
            if not ready:
                raise ValueError(f"Only MiniMax H3 can {what}, and it is not installed or cannot run here")
            stack = resolve_stack_for_request(chosen_model, self.db.list_models(), self.db.list_model_overrides()) if chosen_model else None
            if chosen_model and (stack is None or stack.architecture != "minimax-h3"):
                raise ValueError(f"Only MiniMax H3 can {what}. Choose H3, or remove the photo")
            chosen_model = chosen_model or ready[0]
        editing = task == "t2i" and bool(start_image)
        if editing:
            able = ("sensenova", "qwen-image")  # Auto takes the first one that is installed
            ready = [c["model_id"] for a in able for c in self.model_choices() if c["architecture"] == a and c["blocker"] is None]
            if not ready:
                raise ValueError("Changing a photo needs SenseNova-U1.6 or Qwen-Image 2.1, and neither is installed or can run here")
            stack = resolve_stack_for_request(chosen_model, self.db.list_models(), self.db.list_model_overrides()) if chosen_model else None
            if chosen_model and (stack is None or stack.architecture not in able):
                raise ValueError("Only SenseNova and Qwen-Image can change a photo. Choose one of them or Auto, or remove the photo")
            chosen_model = chosen_model or ready[0]
        if lora_paths is not None:
            chosen_model, lora_paths = self._check_loras(lora_paths, chosen_model, task)
        clamped_steps = max(4, min(50, int(steps)))
        default_proj = "Photo Studio" if task == "t2i" else "Video Studio"
        pname = project_name.strip() if project_name and project_name.strip() else default_proj
        pdesc = "Standalone still images created in Photo Studio." if task == "t2i" else "Standalone clips created in Video Studio."
        proj = self.db.get_or_create_project(pname, pdesc)
        parts = [clean_prompt]
        if style.strip() and not editing:  # a style would change more of the photo than asked for
            parts.append(f"Style: {style.strip()}")
        styled_prompt = " ".join(p if p[-1] in '.!?"”' else p + "." for p in parts)
        options = {
            "negative_prompt": negative_prompt.strip(),
            "accel_profile": accel_profile,
            "start_image": self._resolve_start_image(start_image) if start_image else None,
            "end_image": self._resolve_start_image(end_image) if end_image else None,
            "reference_images": references or None,
            "reference_model": (reference_model or None) if references else None,
            "hires_fix": bool(hires_fix),
        }
        if lora_paths is not None:
            options["lora_paths"] = lora_paths
        for who in characters or []:
            if not self.db.get_persona(str(who)):
                raise ValueError(f"No saved character has the id {str(who)[:40]!r}")
        if photo_first not in ("", "fast", "best"):
            raise ValueError('photo_first must be "fast" or "best"')
        options.update(characters=characters or None, photo_first=photo_first or None)
        if source_video:
            options.update(source_video=source_video, source_start=max(0.0, float(source_start)))
        title = clean_prompt[:32].strip() or ("Photo" if task == "t2i" else "Video Clip")
        chosen_seed = int(seed) if seed is not None else int(time.time() * 1000) % 100000
        shot = self.db.add_shot(
            proj["id"],
            title,
            styled_prompt,
            task=task,
            duration_sec=0.0 if task == "t2i" else max(0.5, min(float(duration_sec), 15.0)),
            width=dims[0],
            height=dims[1],
            steps=clamped_steps,
            seed=chosen_seed,
            model_name=chosen_model,
            options=options,
        )
        job = self.enqueue_shot(shot["id"], backend=backend, quality=quality)
        return {
            "project_id": proj["id"],
            "shot": shot,
            "job": job,
            "task": task,
            "accel_profile": accel_profile,
            "steps": clamped_steps,
            "model_name": chosen_model,
        }

    def _decorate_persona(self, persona: dict) -> dict:
        out = dict(persona)
        out["face_url"] = self._media_url(persona.get("face_media"))
        out["body_url"] = self._media_url(persona.get("body_media"))
        out["sheet_url"] = self._media_url(persona.get("sheet_media"))
        items = []
        for it in persona.get("items") or []:
            d = dict(it)
            d["media_url"] = self._media_url(it.get("media_path"))
            items.append(d)
        out["items"] = items
        return out

    def run_persona_step(
        self,
        persona_id: str,
        step: str,
        *,
        model_name: str | None = None,
        steps: int = 12,
        quality: str = "",
    ) -> dict:
        persona = self.db.get_persona(persona_id)
        if not persona:
            raise KeyError(f"Persona not found: {persona_id}")
        if step == "face":
            prompt = portrait_prompt(persona["name"], persona["traits"], persona["marks"], persona["wardrobe"])
            width, height = 1024, 1024
            field = "face_media"
        elif step == "body":
            prompt = build_body_prompt(
                persona["name"], persona["trigger_word"], persona["traits"], persona["body_preset"], persona["wardrobe"]
            )
            width, height = 768, 1152
            field = "body_media"
        elif step == "sheet":
            compiled = compile_asset_sheet(
                "character",
                f"{persona['name']} ({persona['trigger_word']}), {persona['traits']}, wearing {persona['wardrobe'] or 'neutral studio wear'}",
                ["portrait", "left_portrait", "front", "left_side", "back", "expressions"],
                panel_height=768,
            )
            prompt = compiled["prompt"]
            width, height = compiled["width"], compiled["height"]
            field = "sheet_media"
        else:
            raise ValueError(f"Unknown persona step: {step}. Expected face, body, or sheet.")

        res = self.quick_create(
            prompt,
            task="t2i",
            style="",
            resolution="custom",
            width=width,
            height=height,
            steps=steps,
            model_name=model_name,
            quality=quality,
            characters=None if step == "face" or not persona.get("face_media") else [persona_id],
            seed=None if step == "face" else 7,
            project_name=f"Persona: {persona['name']}",
        )
        self._persona_hooks[res["job"]["id"]] = (persona_id, field)
        return {"persona_id": persona_id, "step": step, "job_id": res["job"]["id"], "project_id": res["project_id"]}

    def generate_dataset_batch(
        self,
        persona_id: str,
        pack_id: str = "starter-4",
        *,
        custom_scenes: list[str] | None = None,
        model_name: str | None = None,
        steps: int = 12,
        quality: str = "",
    ) -> dict:
        persona = self.db.get_persona(persona_id)
        if not persona:
            raise KeyError(f"Persona not found: {persona_id}")
        prompts = build_dataset_prompts(persona, pack_id=pack_id, custom_scenes=custom_scenes)
        created_items = []
        for idx, p in enumerate(prompts, start=1):
            res = self.quick_create(
                p["prompt"],
                task="t2i",
                style="",
                resolution="custom",
                width=768,
                height=1024,
                steps=steps,
                model_name=model_name,
                seed=500 + (len(persona.get("items") or []) + idx) * 17,
                quality=quality,
                characters=[persona_id],
                project_name=f"Dataset: {persona['name']}",
            )
            item = self.db.add_dataset_item(
                persona_id,
                p["label"],
                p["caption"],
                shot_id=res["shot"]["id"],
                job_id=res["job"]["id"],
            )
            created_items.append(item)
        return {"persona_id": persona_id, "pack_id": pack_id, "queued_count": len(created_items), "items": created_items}

    def export_persona_dataset(self, persona_id: str) -> dict:
        persona = self.db.get_persona(persona_id)
        if not persona:
            raise KeyError(f"Persona not found: {persona_id}")
        out_zip = self.config.media_dir / "datasets" / f"{persona['trigger_word']}_{int(time.time())}.zip"
        res = export_dataset_zip(persona, persona["items"], out_zip)
        res["zip_url"] = self._media_url(res["zip_path"])
        return res

    def save_reference_image(self, project_id: str, filename: str, data_base64: str) -> dict:
        if not self.db.get_project(project_id):
            raise KeyError(f"Project not found: {project_id}")
        target = self._save_photo(project_id, filename, data_base64)
        return {"path": target, "url": self._media_url(target)}

    def _save_photo(self, project_id: str, filename: str, data_base64: str) -> str:
        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            raise ValueError(f"Unsupported reference extension '{ext}'. Expected .png, .jpg, .jpeg, or .webp")
        raw = base64.b64decode(data_base64, validate=True)
        refs_dir = self.config.media_dir / "refs" / project_id
        refs_dir.mkdir(parents=True, exist_ok=True)
        target = safe_resolve_path(refs_dir, f"{int(time.time() * 1000)}_{safe_name}")
        target.write_bytes(raw)
        return str(target)

    def generate_all_pending(self, project_id: str, backend: str = "auto", quality: str = "", shot_ids: list[str] | None = None) -> dict:
        """shot_ids: make exactly these again, whatever they have; otherwise every shot without a clip."""
        proj = self.db.get_project(project_id)
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        if shot_ids is not None:
            finished = {s["id"] for s in proj["shots"]} - set(shot_ids)
        elif backend == "scene-photo":
            finished = {s["id"] for s in proj["shots"] if s["task"] == "t2i" or self._scene_photo_url(s)}
        else:  # a rejected take asks for another try
            finished = {t["shot_id"] for t in proj["takes"] if t["status"] != "rejected"}
        queued = []
        for shot in proj["shots"]:
            if shot["id"] in finished:
                continue
            queued.append(self.enqueue_shot(shot["id"], backend=backend, quality=quality, fresh=shot_ids is not None and any(t["shot_id"] == shot["id"] for t in proj["takes"])))
        return {"queued_count": len(queued), "jobs": queued}

    def render_cut(
        self,
        project_id: str,
        *,
        transition: str = "cut",
        transition_sec: float = 0.35,
        look: str = "none",
        normalize_lufs: bool = False,
        music_path: str | None = None,
        music_volume: float = 0.22,
        every_shot: bool = False,
    ) -> dict:
        """every_shot: use the clip each shot has now instead of only the approved ones."""
        proj = self.db.get_project(project_id)
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        if every_shot:
            approved = [self._current_take(s, proj["takes"]) for s in proj["shots"]]
            missing = [str(n) for n, t in enumerate(approved, 1) if t is None]
            if missing:
                raise ValueError(f"No clip yet for shot {', '.join(missing)}. Make it first.")
            approved = [t | {"shot_title": s["title"]} for t, s in zip(approved, proj["shots"])]
        else:
            approved = self.db.approved_takes_for_project(project_id)
        stamp = int(time.time() * 1000)
        out_mp4 = self.config.media_dir / "cuts" / f"{project_id}_cut_{stamp}.mp4"
        res = render_project_cut(
            proj["name"],
            approved,
            out_mp4,
            transition=transition,
            transition_sec=transition_sec,
            look=look,
            normalize_lufs=normalize_lufs,
            music_path=music_path,
            music_volume=music_volume,
        )
        saved = self.db.save_cut(project_id, res, res["settings"])
        return self._decorate_cut(saved)

    def _is_cancelled(self, job_id: str) -> bool:
        return (self.db.get_job(job_id) or {}).get("state") == "cancelled"

    def _run_worker(self) -> None:
        holding = False
        while True:
            try:
                job_id = self._jobs.get(timeout=IDLE_RELEASE_SECONDS if holding else None)
            except queue.Empty:
                holding = False
                self.unload_pipeline()  # a finished model must not keep the card from other apps
                continue
            holding = True
            if job_id is None:
                return
            stopped_early = True
            try:
                self._execute_job(job_id)
                stopped_early = False
                done = self.db.get_job(job_id) or {}
                if done.get("state") == "done" and done.get("backend") != "scene-photo":
                    try:
                        self._join_long_video(done["project_id"])
                    except Exception as exc:  # noqa: BLE001 - the clip itself is fine
                        logging.getLogger(__name__).warning("Joining %s failed: %s", done["project_id"], exc)
            except JobCancelled:
                pass
            except Exception as exc:
                import sqlite3

                try:
                    if not self._is_cancelled(job_id):
                        self.db.update_job(job_id, state="failed", error=str(exc))
                except sqlite3.ProgrammingError:
                    return
            if stopped_early:
                _release_vram()  # the error kept half-built models alive until here

    def _wait_for_gpu(self, job_id: str, needed_mib: int, admission: dict[str, Any]) -> None:
        """Hold this render, and with it the queue, until other programs leave enough of the card.

        The job is "queued" meanwhile: it can be cancelled, and it is picked up again after a restart.
        ponytail: one queue, so cloud and FFmpeg jobs behind it wait too; give them their own if that ever hurts.
        """
        _release_vram()
        state, good = "running", 0
        while good < 2:  # two looks in a row, so a short gap between another program's own jobs is left alone
            free = (engine_config._probe_nvidia_smi() or {}).get("vram_free_mib")
            if free is None:  # no reading: let the render decide
                free = needed_mib
            good = good + 1 if free >= needed_mib else 0
            if not self.db.move_job(job_id, state, "queued", {"allowed": False, "status": "waiting", "reasons": [GpuBusy.text(free, needed_mib)]}):
                raise JobCancelled
            state = "queued"
            if self._closing.wait(GPU_WAIT_SECONDS):
                raise JobCancelled  # stays queued for the next start
        if not self.db.move_job(job_id, "queued", "running", admission):
            raise JobCancelled

    def _execute_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if not job or job["state"] == "cancelled":
            return
        shot = self.db.get_shot(job["shot_id"])
        if not shot:
            self.db.update_job(job_id, state="failed", error="Shot deleted before render")
            return

        requested_backend = job.get("backend") or self.config.preferred_backend
        photo_only = requested_backend == "scene-photo"
        if photo_only:
            requested_backend = "auto"
        model_ref_raw = str(shot.get("model_name") or "").strip()
        fallback_reason: str | None = None
        if model_ref_raw.startswith("api:"):
            backend = self.registry.resolve("remote_api")
            resolved_stack = None
            effective_model_path = model_ref_raw
        else:
            backend = self.registry.resolve(requested_backend)
            if model_ref_raw.lower() in ("", "auto") and backend.name == "torch_cuda":
                model_ref_raw = self._auto_model(shot["task"]) or ""
            resolved_stack = resolve_stack_for_request(
                model_ref_raw,
                self.db.list_models(),
                self.db.list_model_overrides(),
            )
            picked_loras = json.loads(shot.get("options_json") or "{}").get("lora_paths")
            if resolved_stack is not None and picked_loras is not None:
                resolved_stack = with_loras(resolved_stack, picked_loras)
            effective_model_path = resolved_stack.diffusion_path if resolved_stack else model_ref_raw
            if effective_model_path.lower() == "auto":
                effective_model_path = None
            if requested_backend == "auto" and backend.name == "ffmpeg_local":
                if effective_model_path:
                    # A chosen model must never "succeed" as an FFmpeg test pattern.
                    gpu_reason = self.registry._by_name["torch_cuda"].probe()["reason"]
                    raise RuntimeError(
                        f"Cannot render with '{Path(effective_model_path).name}': {gpu_reason}. If this PC has a supported GPU, close MythicFrame and re-run setup.ps1."
                    )
                fallback_reason = "No model selected; rendered an FFmpeg test pattern (ffmpeg_local)"
            if (
                requested_backend == "auto"
                and backend.name in ("torch_cuda", "sd_cpp")
                and not effective_model_path
            ):
                orig_backend = backend.name
                backend = self.registry.resolve("ffmpeg_local")
                fallback_reason = f"{orig_backend} requires a registered model; fell back to ffmpeg_local"

        ok_lic, lic_msg = LicenseGuard.check_engine_plugin(backend.name, backend.license)
        if not ok_lic:
            self.db.update_job(job_id, state="failed", error=lic_msg)
            return

        hw = probe_hardware()
        nvidia = hw.get("nvidia")
        reading = MemoryReading(
            vram_free_mib=nvidia["vram_free_mib"] if nvidia else None,
            vram_total_mib=nvidia["vram_total_mib"] if nvidia else None,
        )
        policy = AdmissionPolicy(
            mode=self.config.gate_mode,
            min_vram_mib=self.config.min_vram_mib,
            min_commit_headroom_mib=self.config.min_commit_headroom_mib,
        )
        decision = evaluate_admission(reading, policy, requires_vram=backend.required_vram_mib > 0)
        adm_dict = {"allowed": decision.allowed, "status": decision.status, "reasons": list(decision.reasons), "started": time.time()}
        if not decision.allowed:
            self.db.update_job(
                job_id,
                state="failed",
                backend=backend.name,
                admission=adm_dict,
                error="; ".join(decision.reasons),
            )
            return

        if not self.vram.acquire_gpu(job_id, backend.required_vram_mib):
            self.db.update_job(job_id, state="failed", error="GPU currently held by another job")
            return

        try:
            bible_entries = self.db.list_bible(shot["project_id"])
            compiled_prompt = compile_shot_prompt(shot["prompt"], bible_entries)
            opts = json.loads(shot.get("options_json") or "{}")
            transition = self.pipeline.prepare_transition(resolved_stack) if resolved_stack else None
            if self._is_cancelled(job_id):
                return
            self.db.update_job(job_id, state="running", progress=0.05, backend=backend.name, admission=adm_dict)
            req = GenerationRequest(
                job_id=job_id,
                task=shot["task"],
                prompt=full_look(compiled_prompt["prompt"]),
                width=shot["width"],
                height=shot["height"],
                duration_sec=shot["duration_sec"],
                fps=shot["fps"],
                steps=shot.get("steps", 12),
                seed=shot["seed"],
                model_path=effective_model_path,
                architecture=resolved_stack.architecture if resolved_stack else None,
                vae_path=resolved_stack.vae_path if resolved_stack else None,
                text_encoders=resolved_stack.text_encoders if resolved_stack else None,
                lora_paths=resolved_stack.lora_paths if resolved_stack else None,
                audio_vae_path=resolved_stack.audio_vae_path if resolved_stack else None,
                audio_encoder_path=resolved_stack.audio_encoder_path if resolved_stack else None,
                vision_encoder_path=resolved_stack.vision_encoder_path if resolved_stack else None,
                vocoder_path=resolved_stack.vocoder_path if resolved_stack else None,
                inference_preset=resolved_stack.inference_preset if resolved_stack else None,
                hires_fix=bool(opts.get("hires_fix")),
                face_finder=self._face_finder(),
                negative_prompt=opts.get("negative_prompt") or "",
                accel_profile=opts.get("accel_profile") or "balanced",
                start_image=opts.get("start_image"),
                end_image=opts.get("end_image"),
                reference_images=[r["path"] for r in opts.get("reference_images") or []] or None,
                title=shot["title"],
            )
            def from_photos(req: GenerationRequest, photos: list[str], names: list[str], **more: Any) -> GenerationRequest:
                return replace(
                    req, reference_images=photos, prompt=format_h3_reference_prompt(req.prompt, names, **more),
                    reference_model_path=self._reference_model(opts.get("reference_model") or ""), lora_paths=self._reference_loras(req.lora_paths or []),
                )

            if req.reference_images:
                req = from_photos(req, req.reference_images, [r["name"] for r in opts["reference_images"]])
            out_dir = self.config.media_dir / "takes" / shot["project_id"]
            def report(progress: float) -> None:
                if self._is_cancelled(job_id):
                    raise JobCancelled
                self.db.update_job(job_id, progress=progress)

            local = backend.name == "torch_cuda" and resolved_stack is not None and self._photo_settings("fast") is not None
            swap = opts.get("source_video")
            people = self._people_in({**shot, "prompt": ""}, opts, []) if swap else self._people_in(shot, opts, bible_entries) if local and not (req.start_image or req.reference_images) else []
            before = self._take_before(shot) if opts.get("continues") and req.task != "t2i" and not swap else None
            if before is not None:  # it starts from the last second of that clip, so no photo of the scene is needed
                if req.architecture != "minimax-h3":
                    raise RuntimeError("Going on from the shot before works with MiniMax H3 only. Pick H3, or switch it off for this shot.")
                if Path(before["media_path"]).suffix.lower() not in (".mp4", ".mov", ".webm"):
                    raise RuntimeError("The shot before is a photo, so there is no movement to go on from. Switch it off for this shot.")
                req = replace(req, task="t2v", start_image=None, end_image=None, context_video=before["media_path"])
                people = people or (self._people_in(shot, opts, bible_entries) if local and not req.reference_images else [])
                req = replace(req, prompt=keep_in_view(req.prompt, [p["name"] for p in people]))
                if people and self._reference_model():
                    req = from_photos(replace(req, prompt=req.prompt.replace("@", "")), self._faces(people, backend, job_id, report), [p["name"] for p in people])
                req = replace(req, lora_paths=[*(req.lora_paths or []), *self._anti_burn(req.lora_paths or [])])
            elif swap:
                faces = self._faces(people, backend, job_id, report)
                if not faces:
                    raise RuntimeError("That person has no photo yet. Add one under Characters")
                p = people[0]["persona"]
                req = replace(
                    req, source_video=swap, source_start=float(opts.get("source_start") or 0), reference_images=faces, steps=8,
                    prompt=swap_prompt(shot["prompt"], p["name"], ", ".join(x for x in (p["traits"], p["marks"], p["wardrobe"]) if x)),
                    reference_model_path=self._reference_model(), lora_paths=[*self._reference_speed(), self._swap_lora()],
                )
            elif people and req.task == "t2i" and req.architecture in ("sensenova", "qwen-image"):
                qwen = req.architecture == "qwen-image"  # its first portrait takes the slow way for real skin, and every later photo keeps that skin
                own = {"model_id": resolved_stack.model_id, "steps": 25, "lora_paths": [], "accel_profile": req.accel_profile} if qwen else None
                faces = self._faces(people, backend, job_id, report, own)
                req = replace(req, reference_images=faces, prompt=scene_prompt(req.prompt, [p["name"] for p in people], req.architecture))
                quick = self._photo_settings("fast")
                if faces and qwen and not req.lora_paths:  # 25 steps without its 8-step LoRA burnt the picture in 2 of 3 scenes with a person
                    speed = resolve_stack_for_request(resolved_stack.model_id, self.db.list_models()).lora_paths
                    req = replace(req, lora_paths=speed or None)
                if faces and req.architecture == "sensenova" and not req.lora_paths and quick["lora_paths"]:  # 8 steps keep the face better than 50 (match 0.53 against 0.32, 5 of 5 pairs)
                    req = replace(req, steps=quick["steps"], lora_paths=quick["lora_paths"])
            elif (people or opts.get("place")) and local and not (req.start_image or req.reference_images) and req.task == "t2v" and req.architecture == "minimax-h3" and not (photo_only or opts.get("photo_first") or opts.get("scene_photo")) and self._reference_model():
                # Their own photos keep the face twice as well as a photo of the scene (match 0.57 against 0.24) and save a step.
                faces = self._faces(people, backend, job_id, report)
                place = self._place_photo(shot, opts, bible_entries, backend, job_id, report) if len(faces) < 3 else None  # three pictures at most
                alone = "place" in opts and not OTHERS.search(shot["prompt"].replace(opts["place"], ""))
                if faces or place:
                    req = from_photos(
                        replace(req, prompt=req.prompt.replace("@", "")), [x for x in (*faces, place) if x], [p["name"] for p in people],
                        place=bool(place), nobody_else=alone,
                    )
            elif local and req.task == "t2v" and not (req.start_image or req.reference_images) and (people or photo_only or opts.get("photo_first")):
                photo = self._scene_photo(shot, opts, req.prompt, people, backend, job_id, report)
                if photo_only:
                    self.db.update_job(job_id, state="done", progress=1.0)
                    return
                if req.architecture in ("minimax-h3", "ltx", "wan"):
                    req = replace(req, task="i2v", start_image=photo)
            if req.architecture == "minimax-h3" and not req.reference_images:
                req = replace(req, prompt=format_h3_prompt(req.prompt, first_frame=bool(req.start_image)))
            if req.task == "t2i" and not people and not req.start_image and req.architecture in ("sensenova", "qwen-image", "z-image"):
                req = replace(req, prompt=f"{req.prompt.rstrip()} {lettering(shot['prompt'])}")
            res = self._generate_when_free(backend, req, out_dir, report, job_id, adm_dict)
            if self._is_cancelled(job_id):
                raise JobCancelled
            provenance = dict(res.provenance)
            provenance["prompt_hash"] = compiled_prompt["prompt_hash"]
            provenance["bible_entries"] = compiled_prompt["entries_used"]
            provenance["made_from"] = self._made_from(shot, bible_entries, before)
            if before is not None:
                provenance["goes_on_from"] = before["id"]
            if people:
                provenance["characters"] = [p["name"] for p in people]
            if opts.get("scene_photo") and req.start_image == opts["scene_photo"]["path"]:
                provenance["scene_photo"] = req.start_image
            if fallback_reason:
                provenance["fallback_reason"] = fallback_reason
            if resolved_stack is not None:
                provenance["compatibility"] = resolved_stack.compatibility
            if transition is not None:
                provenance["pipeline_transition"] = transition
            take = self.db.create_take(
                shot_id=shot["id"],
                project_id=shot["project_id"],
                job_id=job_id,
                backend=res.backend,
                media_path=str(res.media_path),
                contact_sheet_path=str(res.contact_sheet_path) if res.contact_sheet_path else None,
                duration_sec=res.duration_sec,
                render_ms=res.render_ms,
                seed=shot["seed"],
                provenance=provenance,
            )
            if opts.get("take_id"):
                self.set_shot_options(shot["id"], take_id=None)  # the new clip is the one in the film now
            if res.media_path.suffix.lower() in (".mp4", ".mov", ".webm"):
                try:
                    generate_poster_webp(res.media_path, res.media_path.with_name(f"{res.media_path.stem}_poster.webp"))
                except Exception:
                    pass
            self.db.sync_dataset_item_media(job_id, str(res.media_path))
            self.db.sync_creator_item_media(job_id, str(res.media_path))
            hook = self._persona_hooks.pop(job_id, None)
            if hook:
                p_id, p_field = hook
                self.db.update_persona(p_id, **{p_field: str(res.media_path)})
            if resolved_stack is not None:
                self._remember_pairing("last_working_pairing", self._build_pairing_snapshot(resolved_stack.to_dict()))
            self.db.update_job(job_id, state="done", progress=1.0, take_id=take["id"])
        finally:
            self.vram.release_gpu(job_id)

    # --- MCP Tool Dispatch ---

    def read_mcp_resource(self, uri: str) -> dict[str, Any]:
        if uri == "mythicframe://status":
            return self.health()
        if uri == "mythicframe://models":
            return {
                "models": self.db.list_models(),
                "pipeline": self.pipeline.status(),
            }
        if uri == "mythicframe://projects":
            return {"projects": self.db.list_projects()}
        raise ValueError(f"Unknown resource URI: {uri}")

    def get_mcp_prompt(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "cinematic_video":
            idea = str(args.get("idea", "a rain-slicked neon alley at dusk"))
            model = str(args.get("model", "auto"))
            return {
                "description": "Craft a model-optimized cinematic video shot",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Call mf_prompt(story={idea!r}, model={model!r}, task='t2v') to optimize the prompt, "
                                "then call mf_create(task='t2v', accel_profile='fast', hires_fix=true) to render it."
                            ),
                        },
                    }
                ],
            }
        if name == "instagram_creator_pack":
            pid = str(args.get("profile_id", ""))
            pack = str(args.get("pack_id", "carousel-4"))
            return {
                "description": "Queue a multi-shot photorealistic Instagram pack",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": f"Call mf_creator(action='instagram_pack', profile_id={pid!r}, pack_id={pack!r}).",
                        },
                    }
                ],
            }
        if name == "short_drama_episode":
            sid = str(args.get("series_id", ""))
            premise = str(args.get("premise", ""))
            return {
                "description": "Plan and export a 9:16 Short Drama episode",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Write a crisp 5-line thriller dialogue for premise {premise!r} and call "
                                f"mf_drama_edit(action='plan_drama', series_id={sid!r}, script=...)."
                            ),
                        },
                    }
                ],
            }
        if name == "character_sheet":
            cname = str(args.get("name", "Lead Character"))
            traits = str(args.get("traits", ""))
            return {
                "description": "Build a multi-view Character Sheet prompt",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Call mf_create(task='t2i', prompt='character turnaround sheet, {cname}, {traits}, "
                                "front side back 3/4 view, neutral studio lighting, no logos, no lettering')."
                            ),
                        },
                    }
                ],
            }
        raise ValueError(f"Unknown MCP prompt: {name}")

    def mcp_stdio_config(self) -> dict[str, Any]:
        """Ready-to-paste client config: the Python that runs this app, from any working folder."""
        root = Path(__file__).resolve().parent.parent
        return {
            "mcpServers": {
                "mythicframe": {
                    "command": sys.executable,
                    "args": ["-m", "engine", "mcp", "--profile", "full", "--data-dir", str(self.config.data_dir.resolve())],
                    "env": {"PYTHONPATH": str(root)},
                }
            }
        }

    @staticmethod
    def _create_options(args: dict[str, Any]) -> dict[str, Any]:
        """quick_create settings shared by the mf_create and quick_create tools."""
        return {
            "style": str(args.get("style", "Cinematic")),
            "aspect": str(args.get("aspect", "16:9")),
            "steps": int(args.get("steps", 12)),
            "model_name": args.get("model_name") or None,
            "duration_sec": float(args.get("duration_sec", 2.0)),
            "hires_fix": bool(args.get("hires_fix", False)),
            "negative_prompt": str(args.get("negative_prompt", "")),
            "seed": args.get("seed"),
            "start_image": args.get("start_image") or None,
            "source_video": args.get("source_video") or None,
            "source_start": float(args.get("source_start") or 0),
            "characters": args.get("characters") or None,
            "end_image": args.get("end_image") or None,
            "reference_images": args.get("reference_images") or None,
            "reference_model": str(args.get("reference_model") or ""),
            "quality": str(args.get("quality") or ""),
            "photo_first": str(args.get("photo_first") or ""),
            "lora_paths": args.get("lora_paths"),
            "recipe_id": args.get("recipe_id") or None,
        }

    def dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        args = {k: v for k, v in args.items() if v is not None}  # null means "not given"
        if name in ("mf_create", "quick_create") and args.get("task") == "i2v" and not (args.get("start_image") or args.get("end_image")):
            raise ValueError("i2v needs start_image (path of the photo to animate), end_image, or both")
        # --- Core 8 Smart-Router MCP Tools (Local 7B-32B & Frontier Token-Lean) ---
        if name == "mf_status":
            h = self.health()
            return {
                "app": h["app"],
                "version": h["version"],
                "gpu_class": h["gpu_class"],
                "gate_mode": h["gate_mode"],
                "queue_depth": h["queue_depth"],
                "vram_busy": h["vram"]["busy"],
                "model_count": len(self.db.list_models()),
                "backends": [{k: b[k] for k in ("name", "available", "kind")} for b in h["backends"]],
            }
        if name == "mf_create":
            prompt_text = str(args["prompt"])
            task = str(args.get("task", "t2v"))
            if bool(args.get("auto_compile", False)):
                comp = self.compile_prompt_for_model(
                    prompt_text,
                    model=str(args.get("model_name") or "auto"),
                    task="t2i" if task == "t2i" else "t2v",
                )
                prompt_text = str(comp.get("compiled_prompt") or prompt_text)
            if task == "batch_4x":
                return self.quick_create_batch(
                    prompt_text,
                    task="t2i",
                    count=4,
                    resolution=str(args.get("resolution", "480p")),
                    accel_profile=str(args.get("accel_profile", "fast")),
                    **self._create_options(args),
                )
            return self.quick_create(
                prompt_text,
                task=task,
                resolution=str(args.get("resolution", "480p")),
                accel_profile=str(args.get("accel_profile", "balanced")),
                **self._create_options(args),
            )
        if name == "mf_job":
            action = str(args["action"])
            if action == "list":
                return {"jobs": self.db.list_jobs()[:20]}
            jid = str(args["job_id"])
            if action == "get":
                return self.dispatch_tool("get_job", {"job_id": jid})
            if action == "cancel":
                return self.dispatch_tool("cancel_job", {"job_id": jid})
            if action == "retry":
                return self.dispatch_tool("retry_job", {"job_id": jid})
            raise ValueError(f"Unknown mf_job action: {action}")
        if name == "mf_prompt":
            return self.dispatch_tool("compile_model_prompt", args)
        if name == "mf_project":
            action = str(args["action"])
            if action == "list":
                return self.db.list_projects()
            if action == "create":
                return self.db.create_project(str(args["name"]), str(args.get("description", "")))
            if action == "add_bible":
                return self.db.add_bible_entry(
                    str(args["project_id"]),
                    str(args.get("kind", "character")),
                    str(args["name"]),
                    str(args.get("description", "")),
                )
            if action == "plan_script":
                return self.plan_from_script(str(args["project_id"]), str(args["script"]))
            if action == "direct_blueprint":
                res = self.direct_and_shoot(
                    title=str(args.get("title") or args.get("name") or ""),
                    story=str(args.get("story") or args.get("script") or ""),
                    blueprint_id=str(args.get("blueprint") or "noir_thriller"),
                    cast=str(args.get("cast") or ""),
                    location=str(args.get("location") or ""),
                    auto_queue=bool(args.get("auto_queue", True)),
                )
                return {
                    "project_id": res["project_id"],
                    "queued_count": res["queued_count"],
                    "shot_count": len(res["shots"]),
                    "total_duration_sec": res["total_duration_sec"],
                }
            if action == "add_shot":
                return self.dispatch_tool("add_shot", args)
            if action == "generate_shot":
                return self.dispatch_tool("generate_take", args)
            if action == "review_take":
                return self.dispatch_tool("review_take", args)
            if action == "render_cut":
                return self.render_cut(
                    str(args["project_id"]),
                    transition=str(args.get("transition", "cut")),
                    look=str(args.get("look", "none")),
                    normalize_lufs=bool(args.get("normalize_lufs", False)),
                )
            raise ValueError(f"Unknown mf_project action: {action}")
        if name == "mf_creator":
            action = str(args["action"])
            if action == "list_profiles":
                return {"profiles": [self._decorate_creator_profile(p) for p in self.db.list_creator_profiles()]}
            if action == "create_profile":
                return self.db.create_creator_profile(
                    str(args.get("name", "Creator")),
                    niche=str(args.get("niche", "Fitness / Gym")),
                )
            if action == "instagram_pack":
                return self.dispatch_tool("generate_instagram_pack", args)
            if action == "month_plan":
                return self.generate_creator_month(str(args["profile_id"]))
            if action == "autopilot_run":
                return self.run_autopilot_rule(str(args["rule_id"]))
            raise ValueError(f"Unknown mf_creator action: {action}")
        if name == "mf_drama_edit":
            action = str(args["action"])
            if action == "plan_drama":
                return self.dispatch_tool("create_drama_episode", args)
            if action == "drama_photos":
                return self.render_drama_episode(str(args["episode_id"]), "scene-photo", str(args.get("quality") or "good"))
            if action == "render_drama":
                return self.render_drama_episode(str(args["episode_id"]), "auto", str(args.get("quality") or "good"))
            if action == "export_drama":
                return self.dispatch_tool("export_drama_episode", args)
            if action == "edit_clip":
                return self.run_edit_room_operation(str(args["input_path"]), str(args.get("operation", "rtx_1080p")))
            if action == "edit_chain":
                if not args.get("operations"):
                    raise ValueError("edit_chain needs operations")
                return self.run_edit_room_operation(str(args["input_path"]), operations=args["operations"])
            raise ValueError(f"Unknown mf_drama_edit action: {action}")
        if name == "mf_models":
            action = str(args["action"])
            if action == "ready":
                return {"choices": self.model_choices(), "loras": self.lora_choices()}
            if action == "list":
                return self.db.list_models()
            if action == "scan":
                return self.scan_models_folder(str(args["path"])) if args.get("path") else self.scan_all_models()
            if action == "gather":
                return self.gather_models()
            if action == "validate_stack":
                return self.validate_model_override(str(args["model_id"]), dict(args.get("override") or {}))
            if action == "cloud_providers":
                return self.dispatch_tool("list_cloud_providers", {})
            if action == "benchmark":
                return self.run_local_benchmark()
            raise ValueError(f"Unknown mf_models action: {action}")

        if name == "studio_health":
            h = self.health()
            return {
                "app": h["app"],
                "version": h["version"],
                "gpu_class": h["gpu_class"],
                "gate_mode": h["gate_mode"],
                "backends": [{k: b[k] for k in ("name", "available", "kind")} for b in h["backends"]],
                "queue_depth": h["queue_depth"],
                "vram_busy": h["vram"]["busy"],
            }
        if name == "vram_status":
            return self.vram.status()
        if name == "list_models":
            return self.db.list_models()
        if name == "import_model":
            return self.import_model_path(str(args["path"]))
        if name == "compile_workflow":
            return self.import_workflow(args["workflow"])
        if name == "list_templates":
            return [{"id": t["id"], "name": t["name"], "shots": len(t["shots"])} for t in list_templates()]
        if name == "apply_template":
            return self.apply_template(str(args["project_id"]), str(args["template_id"]))
        if name == "create_project":
            return self.db.create_project(str(args["name"]), str(args.get("description", "")))
        if name == "list_projects":
            return self.db.list_projects()
        if name == "add_bible_entry":
            return self.db.add_bible_entry(
                str(args["project_id"]),
                str(args["kind"]),
                str(args["name"]),
                str(args.get("description", "")),
            )
        if name == "list_bible":
            return self.db.list_bible(str(args["project_id"]))
        if name == "plan_from_script":
            return self.plan_from_script(str(args["project_id"]), str(args["script"]))
        if name == "list_director_tasks":
            return self.db.list_director_tasks(str(args["project_id"]))
        if name == "transition_director_task":
            return self.db.transition_director_task(
                str(args["task_id"]),
                str(args["state"]),
                str(args.get("note", "")),
            )
        if name == "add_shot":
            return self.db.add_shot(
                str(args["project_id"]),
                str(args["title"]),
                str(args["prompt"]),
                task=str(args.get("task", "t2v")),
                duration_sec=float(args.get("duration_sec", 2.0)),
                width=int(args.get("width", 640)),
                height=int(args.get("height", 360)),
                seed=int(args.get("seed", 42)),
            )
        if name == "generate_take":
            job = self.enqueue_shot(str(args["shot_id"]), str(args.get("backend", "auto")))
            return {"job_id": job["id"], "state": job["state"], "shot_id": job["shot_id"]}
        if name == "get_job":
            job = self.db.get_job(str(args["job_id"]))
            if not job:
                raise KeyError(f"Job not found: {args['job_id']}")
            take = (self.db.get_take(job["take_id"]) if job["take_id"] else None) or {}
            return {
                "id": job["id"],
                "state": job["state"],
                "progress": job["progress"],
                "backend": job["backend"],
                "take_id": job["take_id"],
                "media_path": str(Path(take["media_path"]).resolve()) if take.get("media_path") else None,
                "error": job["error"],
                "waiting_for": job["admission"]["reasons"][0] if job["state"] == "queued" and job["admission"].get("status") == "waiting" else None,
            }
        if name == "cancel_job":
            job = self.db.cancel_job(str(args["job_id"]))
            if not job:
                raise KeyError(f"Job not found: {args['job_id']}")
            return {"id": job["id"], "state": job["state"]}
        if name == "retry_job":
            job = self.retry_job(str(args["job_id"]))
            return {"job_id": job["id"], "state": job["state"], "shot_id": job["shot_id"]}
        if name == "validate_model_stack":
            return self.validate_model_override(str(args["model_id"]), dict(args.get("override") or {}))
        if name == "list_cloud_providers":
            remote_be = self.registry._by_name["remote_api"]
            return {
                "providers": remote_be.store.list_public(),
                "models": remote_be.store.list_configured_models(),
            }
        if name == "run_autopilot_rule":
            return self.run_autopilot_rule(str(args["rule_id"]))
        if name == "review_take":
            take = self.db.review_take(str(args["take_id"]), str(args["status"]), str(args.get("note", "")))
            if not take:
                raise KeyError(f"Take not found: {args['take_id']}")
            return {"id": take["id"], "status": take["status"], "note": take["note"]}
        if name == "render_cut":
            return self.render_cut(
                str(args["project_id"]),
                transition=str(args.get("transition", "cut")),
                look=str(args.get("look", "none")),
                normalize_lufs=bool(args.get("normalize_lufs", False)),
            )
        if name == "list_cuts":
            return [self._decorate_cut(c) for c in self.db.list_cuts(str(args["project_id"]))]
        if name == "quick_create":
            res = self.quick_create(
                str(args["prompt"]),
                task=str(args.get("task", "t2v")),
                resolution=str(args.get("resolution", "360p")),
                width=args.get("width"),
                height=args.get("height"),
                accel_profile=str(args.get("accel_profile", "balanced")),
                **self._create_options(args),
            )
            return {"project_id": res["project_id"], "shot_id": res["shot"]["id"], "job_id": res["job"]["id"], "task": res["task"]}
        if name == "delete_shot":
            return {"deleted": self.db.delete_shot(str(args["shot_id"])), "shot_id": str(args["shot_id"])}
        if name == "generate_asset_sheet":
            compiled = compile_asset_sheet(
                str(args["kind"]),
                str(args["subject"]),
                args.get("views"),
                camera=str(args.get("camera", "medium")),
                lighting=str(args.get("lighting", "Golden Hour")),
            )
            res = self.quick_create(
                compiled["prompt"],
                task="t2i",
                resolution="custom",
                width=compiled["width"],
                height=compiled["height"],
                steps=int(args.get("steps", 12)),
                model_name=args.get("model_name"),
                project_name="Asset Sheets",
            )
            return {
                "project_id": res["project_id"],
                "job_id": res["job"]["id"],
                "kind": compiled["kind"],
                "width": compiled["width"],
                "height": compiled["height"],
                "megapixels": compiled["megapixels"],
            }
        if name == "create_persona":
            return self.db.create_persona(
                str(args["name"]),
                str(args["trigger_word"]),
                traits=str(args.get("traits", "")),
                marks=str(args.get("marks", "")),
                body_preset=str(args.get("body_preset", "Editorial Neutral")),
                wardrobe=str(args.get("wardrobe", "")),
            )
        if name == "generate_dataset_batch":
            res = self.generate_dataset_batch(
                str(args["persona_id"]),
                str(args.get("pack_id", "starter-4")),
            )
            return {"persona_id": res["persona_id"], "queued_count": res["queued_count"]}
        if name == "export_dataset":
            return self.export_persona_dataset(str(args["persona_id"]))
        if name == "scan_models_folder":
            return self.scan_models_folder(str(args["path"]), recursive=bool(args.get("recursive", True)))
        if name == "list_recipes":
            return self.db.list_recipes()
        if name == "save_recipe":
            return self.db.save_recipe(str(args["name"]), dict(args["recipe"]), source=str(args.get("source", "mcp")))
        if name == "start_character_swap":
            sections = args.get("prompt_sections") or {
                "source_subject": args.get("source_subject", ""),
                "target_character": args.get("target_character", ""),
                "motion_action": args.get("motion_action", ""),
                "keep_unchanged": args.get("keep_unchanged", ""),
                "exclude_original": args.get("exclude_original", ""),
                "environment_lighting": args.get("environment_lighting", ""),
            }
            swap = self.start_swap_job(
                source_video=str(args["source_video"]),
                title=str(args.get("title", "Character Swap")),
                character_sheet=args.get("character_sheet") or None,
                prompt_sections=sections,
                fps=int(args.get("fps", DEFAULT_FPS)),
                chunk_frames=int(args.get("chunk_frames", DEFAULT_CHUNK_FRAMES)),
                overlap_frames=int(args.get("overlap_frames", DEFAULT_OVERLAP_FRAMES)),
                seam_blend_frames=int(args.get("seam_blend_frames", DEFAULT_SEAM_BLEND_FRAMES)),
                color_anchor=bool(args.get("color_anchor", True)),
            )
            return {
                "swap_id": swap["id"],
                "status": swap["status"],
                "total_chunks": swap["total_chunks"],
                "skipped_tail_frames": swap["skipped_tail_frames"],
            }
        if name == "get_swap_status":
            swap = self.db.get_swap_job(str(args["swap_id"]))
            if not swap:
                raise KeyError(f"Swap job not found: {args['swap_id']}")
            dec = self._decorate_swap(swap)
            return {
                "id": dec["id"],
                "status": dec["status"],
                "completed_chunks": dec["completed_chunks"],
                "total_chunks": dec["total_chunks"],
                "skipped_tail_frames": dec["skipped_tail_frames"],
                "output_url": dec["output_url"],
                "contact_sheet_url": dec["contact_sheet_url"],
                "error": dec["error"],
            }
        if name == "pipeline_status":
            return {**self.get_pipeline_overview(), "choices": self.model_choices(), "loras": self.lora_choices()}
        if name == "switch_model_stack":
            return self.switch_model_stack(str(args["model_ref"]))
        if name == "create_drama_episode":
            ep = self.create_drama_episode_from_script(
                str(args["series_id"]),
                episode_number=int(args.get("episode_number", 1)),
                title=str(args.get("title", "Episode 1")),
                script=str(args.get("script", "")),
                location=str(args.get("location", "")),
                resolution=str(args.get("resolution", "480p")),
            )
            return {"episode_id": ep["id"], "project_id": ep["project_id"], "beat_count": len(ep.get("beats", []))}
        if name == "export_drama_episode":
            res = self.export_drama_episode_cut(
                str(args["episode_id"]),
                look=str(args.get("look", "cinematic")),
                normalize_lufs=bool(args.get("normalize_lufs", True)),
                burn_captions=bool(args.get("burn_captions", True)),
            )
            ep = res["episode"]
            return {
                "episode_id": ep["id"],
                "output_mp4_url": ep["output_mp4_url"],
                "output_srt_url": ep["output_srt_url"],
                "output_fcpxml_url": ep["output_fcpxml_url"],
                "captions_burned": res["export"]["captions_burned"],
            }
        if name == "compile_model_prompt":
            return self.compile_prompt_for_model(
                str(args["story"]),
                model=str(args.get("model", "auto")),
                task=str(args.get("task", "t2v")),
                duration_sec=float(args.get("duration_sec", 5.0)),
                dialogue=str(args.get("dialogue", "")),
                audio_cue=str(args.get("audio_cue", "")),
                camera=str(args.get("camera", "")),
                lighting=str(args.get("lighting", "")),
            )
        if name == "generate_instagram_pack":
            res = self.generate_creator_pack(
                str(args["profile_id"]),
                pack_id=str(args.get("pack_id", "carousel-4")),
                fmt_id=str(args.get("fmt_id", "feed-4x5")),
                ideas=[str(x) for x in args["ideas"]] if args.get("ideas") else None,
                style=str(args.get("style", "phone")),
            )
            return {"profile_id": res["profile_id"], "queued_count": res["queued_count"]}
        raise ValueError(f"Unknown MCP tool: {name}")


class StudioHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128  # the page opens about 17 requests at once; with the default of 5 Windows refuses some


def create_http_server(
    studio: MythicStudio,
    host: str = "127.0.0.1",
    port: int = 4200,
    api_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create the hardened HTTP server mounting Studio UI, REST API, OpenAPI, and POST /mcp."""
    mcp = McpDispatcher(
        studio.dispatch_tool,
        resource_handler=studio.read_mcp_resource,
        prompt_handler=studio.get_mcp_prompt,
    )
    bound_host = host
    required_token = (api_token or "").strip() or None

    def _log_server_error(path: str, exc: Exception) -> None:
        try:
            log_path = studio.config.data_dir / "server.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {path} {type(exc).__name__}: {redact_secrets(str(exc))}\n"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; script-src 'self'",
            )

        def _check_request_security(self, path: str, *, mutating: bool = False) -> bool:
            if not is_allowed_host(self.headers.get("Host"), bound_host=bound_host):
                self._send_json(403, {"error": "Forbidden host header"})
                return False
            if mutating and not is_allowed_origin(self.headers.get("Origin"), bound_host=bound_host):
                self._send_json(403, {"error": "Forbidden cross-origin request"})
                return False
            if required_token and (path == "/mcp" or (path.startswith("/api/") and path != "/api/health")):
                auth = (self.headers.get("Authorization") or "").strip()
                if auth != f"Bearer {required_token}":
                    self._send_json(401, {"error": "Missing or invalid Bearer token"})
                    return False
            return True

        def do_OPTIONS(self) -> None:  # noqa: N802
            origin = self.headers.get("Origin")
            if not is_allowed_origin(origin, bound_host=bound_host):
                self._send_json(403, {"error": "Forbidden origin"})
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Mcp-Protocol-Version")
            self._send_security_headers()
            self.end_headers()

        def _wants_gzip(self) -> bool:
            return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

        def _send_json(self, code: int, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload).encode("utf-8")
            use_gz = len(raw) > 1024 and self._wants_gzip()
            body = gzip.compress(raw, compresslevel=5) if use_gz else raw
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self._send_security_headers()
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            limit_mb = 400 if self.path.split("?")[0] == "/api/swaps/upload" else 10  # clips arrive as base64
            if length > limit_mb * 1024 * 1024:
                raise ValueError(f"Request body too large (max {limit_mb} MB)")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid JSON body") from exc

        def _drain_body(self) -> None:
            """Read what a refused client sent. Closing with unread data makes Windows drop the connection, and the answer with it."""
            try:
                left = min(int(self.headers.get("Content-Length") or 0), 1024 * 1024)
                self.connection.settimeout(2)
                while left > 0 and (part := self.rfile.read(min(left, 65536))):
                    left -= len(part)
            except (OSError, ValueError):
                pass

        def _serve_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            st = path.stat()
            size = st.st_size
            etag = f'W/"{st.st_mtime_ns}-{size}"'
            range_hdr = (self.headers.get("Range") or "").strip()
            if not range_hdr and (self.headers.get("If-None-Match") or "").strip() == etag:
                try:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            mime, _ = mimetypes.guess_type(str(path))
            ctype = mime or "application/octet-stream"
            if range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                parts = spec.split("-", 1)
                try:
                    if len(parts) != 2:
                        raise ValueError("bad range")
                    s_raw, e_raw = parts[0].strip(), parts[1].strip()
                    if s_raw == "" and e_raw == "":
                        raise ValueError("empty range")
                    if s_raw == "":
                        length = int(e_raw)
                        start = max(0, size - length)
                        end = size - 1
                    else:
                        start = int(s_raw)
                        end = int(e_raw) if e_raw else size - 1
                    if start < 0 or end < start or start >= size:
                        raise ValueError("out of bounds")
                    end = min(end, size - 1)
                except ValueError:
                    try:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                chunk_len = end - start + 1
                try:
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("ETag", etag)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(chunk_len))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    remaining = chunk_len
                    with path.open("rb") as fh:
                        fh.seek(start)
                        while remaining > 0:
                            buf = fh.read(min(256 * 1024, remaining))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            remaining -= len(buf)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            compressible = ctype.startswith(("text/", "application/javascript", "application/json")) and size <= 2 * 1024 * 1024
            try:
                if compressible and size > 1024 and self._wants_gzip():
                    body = gzip.compress(path.read_bytes(), compresslevel=5)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("ETag", etag)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                    self.send_header("Content-Length", str(len(body)))
                    self._send_security_headers()
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("ETag", etag)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(size))
                    self._send_security_headers()
                    self.end_headers()
                    with path.open("rb") as fh:
                        while True:
                            buf = fh.read(256 * 1024)
                            if not buf:
                                break
                            self.wfile.write(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if not self._check_request_security(p, mutating=False):
                return

            if p == "/openapi.json":
                base = f"http://{self.headers.get('Host') or f'{bound_host}:{port}'}"
                self._send_json(200, build_openapi_schema(base))
                return
            if p == "/api/mcp-config":
                self._send_json(200, studio.mcp_stdio_config())
                return
            if p == "/api/health":
                self._send_json(200, studio.health())
                return
            if p == "/api/providers":
                remote_be = studio.registry._by_name["remote_api"]
                self._send_json(
                    200,
                    {
                        "providers": remote_be.store.list_public(),
                        "models": remote_be.store.list_configured_models(),
                    },
                )
                return
            if p == "/api/templates":
                self._send_json(200, {"templates": list_templates()})
                return
            if p == "/api/sheets/presets":
                self._send_json(200, list_sheet_presets())
                return
            if p == "/api/datasets/packs":
                self._send_json(200, list_dataset_packs())
                return
            if p == "/api/personas":
                self._send_json(200, {"personas": [studio._decorate_persona(x) for x in studio.db.list_personas()]})
                return
            if p.startswith("/api/personas/"):
                pid = p.split("/")[3]
                per = studio.db.get_persona(pid)
                if not per:
                    self._send_json(404, {"error": "Persona not found"})
                    return
                self._send_json(200, studio._decorate_persona(per))
                return
            if p == "/api/models":
                auto = {"photo": studio._auto_model("t2i"), "video": studio._auto_model("t2v")}
                self._send_json(
                    200, {"models": studio.db.list_models(), "choices": studio.model_choices(), "loras": studio.lora_choices(), "auto": auto, "quality": studio.quality_choices()}
                )
                return
            if p == "/api/models/starter-catalog":
                self._send_json(200, studio.downloader.list_catalog())
                return
            if p == "/api/models/downloads":
                self._send_json(200, {"downloads": studio.downloader.status()})
                return
            if p == "/api/pipeline/status":
                self._send_json(200, studio.get_pipeline_overview())
                return
            if p == "/api/recent":
                limit = max(1, min(500, int(parse_qs(urlparse(self.path).query).get("limit", ["12"])[0])))
                self._send_json(200, {"takes": studio.recent_results(limit)})
                return
            if p == "/api/edit-room/recent":
                self._send_json(200, {"clips": studio.list_recent_video_clips(), "operations": EDIT_OPERATIONS})
                return
            if p == "/api/autopilot":
                rules = []
                for r in studio.db.list_autopilot_rules():
                    rr = dict(r)
                    rr["has_ig_token"] = bool(studio._get_ig_token(r["id"]))
                    rules.append(rr)
                self._send_json(
                    200,
                    {"rules": rules, "runs": studio.db.list_autopilot_runs(), "scheduler_running": studio.autopilot.running},
                )
                return
            if p == "/api/autopilot/n8n-template":
                self._send_json(200, build_n8n_workflow_template())
                return
            if p == "/api/director/writer":
                self._send_json(200, {"model": writer.writer_model(studio.db.get_setting("writer_model")), "models": writer.installed()})
                return
            if p.startswith(("/api/director/watch/", "/api/director/brief/")):
                kind, one = p.split("/")[3:5]
                try:
                    self._send_json(200, studio.seen(one) if kind == "watch" else studio.brief(one))
                except KeyError as err:  # a newer one, or the app was restarted
                    self._send_json(404, {"error": err.args[0]})
                return
            if p == "/api/director/blueprints":
                self._send_json(200, list_director_meta())
                return
            if p == "/api/drama/meta":
                self._send_json(200, {"voice_profiles": VOICE_PROFILES, "sample_script": SAMPLE_THRILLER_SCRIPT})
                return
            if p == "/api/creator/meta":
                self._send_json(200, {**get_creator_meta(), "model": studio.db.get_setting("creator_model") or "auto"})
                return
            if p == "/api/creator/profiles":
                self._send_json(200, {"profiles": [studio._decorate_creator_profile(x) for x in studio.db.list_creator_profiles()]})
                return
            if p.startswith("/api/creator/profiles/"):
                cid = p.split("/")[4]
                prof = studio.db.get_creator_profile(cid)
                if not prof:
                    self._send_json(404, {"error": "Creator profile not found"})
                    return
                self._send_json(200, studio._decorate_creator_profile(prof))
                return
            if p == "/api/drama/series":
                self._send_json(200, {"series": studio.db.list_drama_series()})
                return
            if p.startswith("/api/drama/series/"):
                sid = p.split("/")[4]
                ser = studio.db.get_drama_series(sid)
                if not ser:
                    self._send_json(404, {"error": "Drama series not found"})
                    return
                self._send_json(200, ser)
                return
            if p.startswith("/api/drama/episodes/"):
                eid = p.split("/")[4]
                ep = studio.db.get_drama_episode(eid)
                if not ep:
                    self._send_json(404, {"error": "Drama episode not found"})
                    return
                self._send_json(200, studio._decorate_episode(ep))
                return
            if p == "/api/swaps":
                self._send_json(200, {"swaps": [studio._decorate_swap(s) for s in studio.db.list_swap_jobs()]})
                return
            if p.startswith("/api/swaps/"):
                sid = p.split("/")[3]
                swap = studio.db.get_swap_job(sid)
                if not swap:
                    self._send_json(404, {"error": "Swap job not found"})
                    return
                self._send_json(200, studio._decorate_swap(swap))
                return
            if p == "/api/recipes":
                self._send_json(200, {"recipes": studio.db.list_recipes()})
                return
            if p == "/api/projects":
                self._send_json(200, {"projects": studio.db.list_projects()})
                return
            if p.startswith("/api/projects/"):
                parts = p.split("/")
                pid = parts[3]
                if len(parts) == 4:
                    proj = studio.get_project(pid)
                    if not proj:
                        self._send_json(404, {"error": "Project not found"})
                        return
                    self._send_json(200, proj)
                    return
                if parts[4] == "bible":
                    self._send_json(200, {"entries": studio.db.list_bible(pid)})
                    return
                if parts[4] == "director":
                    self._send_json(200, {"tasks": studio.db.list_director_tasks(pid)})
                    return
                if parts[4] == "cuts":
                    self._send_json(200, {"cuts": [studio._decorate_cut(c) for c in studio.db.list_cuts(pid)]})
                    return
            if p == "/api/jobs":
                jobs = studio.db.list_jobs()
                for j in jobs:
                    if j["state"] in ("queued", "running"):
                        j["task"] = (studio.db.get_shot(j["shot_id"]) or {}).get("task")
                self._send_json(200, {"jobs": jobs})
                return
            if p.startswith("/api/jobs/"):
                jid = p.split("/")[3]
                job = studio.db.get_job(jid)
                if not job:
                    self._send_json(404, {"error": "Job not found"})
                    return
                self._send_json(200, job)
                return
            if p.startswith("/media/"):
                try:
                    target = safe_resolve_path(studio.config.media_dir, unquote(p[len("/media/") :]))
                except ValueError:
                    self._send_json(403, {"error": "Forbidden path"})
                    return
                self._serve_file(target)
                return

            if p == "/" or p == "/index.html":
                self._serve_file(UI_DIR / "index.html")
                return
            try:
                target = safe_resolve_path(UI_DIR, p.lstrip("/"))
            except ValueError:
                self._send_json(403, {"error": "Forbidden path"})
                return
            self._serve_file(target)

        def do_DELETE(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if not self._check_request_security(p, mutating=True):
                self._drain_body()
                return
            if p.startswith("/api/providers/"):
                pid = p.split("/")[3]
                remote_be = studio.registry._by_name["remote_api"]
                try:
                    pub = remote_be.store.clear_provider(pid)
                except KeyError:
                    self._send_json(404, {"error": f"Unknown provider: {pid}"})
                    return
                studio._hw_cache = None
                self._send_json(
                    200,
                    {
                        "provider": pub,
                        "providers": remote_be.store.list_public(),
                        "models": remote_be.store.list_configured_models(),
                    },
                )
                return
            if p.startswith("/api/autopilot/rules/"):
                rid = p.split("/")[4]
                deleted = studio.db.delete_autopilot_rule(rid)
                studio._set_ig_token(rid, "")
                if not deleted:
                    self._send_json(404, {"error": "Autopilot rule not found"})
                    return
                self._send_json(200, {"deleted": True, "id": rid})
                return
            if p.startswith("/api/personas/"):
                deleted = studio.db.delete_persona(p.split("/")[3])
                self._send_json(200 if deleted else 404, {"deleted": True} if deleted else {"error": "Character not found"})
                return
            if p.startswith("/api/bible/"):
                eid = p.split("/")[3]
                deleted = studio.db.delete_bible_entry(eid)
                if not deleted:
                    self._send_json(404, {"error": "Entry not found"})
                    return
                self._send_json(200, {"deleted": True, "id": eid})
                return
            if p.startswith("/api/recipes/"):
                rid = p.split("/")[3]
                deleted = studio.db.delete_recipe(rid)
                if not deleted:
                    self._send_json(404, {"error": "Recipe not found"})
                    return
                self._send_json(200, {"deleted": True, "id": rid})
                return
            if p.startswith("/api/shots/"):
                sid = p.split("/")[3]
                deleted = studio.db.delete_shot(sid)
                if not deleted:
                    self._send_json(404, {"error": "Shot not found"})
                    return
                self._send_json(200, {"deleted": True, "id": sid})
                return
            if p.startswith("/api/projects/"):
                pid = p.split("/")[3]
                deleted = studio.db.delete_project(pid)
                if not deleted:
                    self._send_json(404, {"error": "Project not found"})
                    return
                self._send_json(200, {"deleted": True, "id": pid})
                return
            self._send_json(404, {"error": f"Unknown endpoint: {p}"})

        def do_PATCH(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if not self._check_request_security(p, mutating=True):
                self._drain_body()
                return
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return
            if p.startswith("/api/shots/"):
                sid = p.split("/")[3]
                if "continues" in body and studio.db.get_shot(sid):
                    studio.set_shot_options(sid, continues=True if body.pop("continues") else None)
                shot = studio.db.update_shot(sid, **body)
                if not shot:
                    self._send_json(404, {"error": "Shot not found"})
                    return
                self._send_json(200, shot)
                return
            self._send_json(404, {"error": f"Unknown endpoint: {p}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed_url = urlparse(self.path)
            p = parsed_url.path
            if not self._check_request_security(p, mutating=True):
                self._drain_body()
                return
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return
            if p != "/mcp":
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "Request body must be a JSON object"})
                    return
                body = {k: v for k, v in body.items() if v is not None}  # null means "not given"

            try:
                if p == "/mcp":
                    qs = parse_qs(parsed_url.query)
                    prof = (qs.get("profile") or [None])[0]
                    reply = mcp.handle(body, profile=prof)
                    if reply is None:
                        self.send_response(204)
                        self.send_header("Mcp-Protocol-Version", "2024-11-05")
                        self._send_security_headers()
                        self.end_headers()
                    else:
                        self._send_json(200, reply, extra_headers={"Mcp-Protocol-Version": "2024-11-05"})
                    return

                if p == "/api/settings/gate-mode":
                    mode = studio.set_gate_mode(str(body.get("mode", "")))
                    self._send_json(200, {"gate_mode": mode})
                    return

                if p == "/api/shutdown":
                    self._send_json(200, {"shutting_down": True})
                    threading.Timer(0.15, self.server.shutdown).start()
                    return

                if p == "/api/results/delete":
                    ids = body.get("ids")
                    if not isinstance(ids, list) or not ids:
                        raise ValueError("Pick something to delete first")
                    self._send_json(200, studio.delete_results(ids, check=bool(body.get("check"))))
                    return
                if p == "/api/quick-create":
                    raw_seed = body.get("seed")
                    seed_val = int(raw_seed) if raw_seed not in (None, "") else None
                    raw_w = body.get("width")
                    raw_h = body.get("height")
                    res = studio.quick_create(
                        str(body.get("prompt", "")),
                        task=str(body.get("task", "t2v")),
                        style=str(body.get("style", "Cinematic")),
                        aspect=str(body.get("aspect", "16:9")),
                        resolution=str(body.get("resolution", "360p")),
                        width=int(raw_w) if raw_w not in (None, "") else None,
                        height=int(raw_h) if raw_h not in (None, "") else None,
                        duration_sec=float(body.get("duration_sec", 2.0)),
                        steps=int(body.get("steps", 12)),
                        backend=str(body.get("backend", "auto")),
                        model_name=body.get("model_name") or None,
                        recipe_id=body.get("recipe_id") or None,
                        accel_profile=str(body.get("accel_profile", "balanced")),
                        negative_prompt=str(body.get("negative_prompt", "")),
                        seed=seed_val,
                        start_image=body.get("start_image") or None,
                        end_image=body.get("end_image") or None,
                        reference_images=body.get("reference_images") or None,
                        reference_model=str(body.get("reference_model") or ""),
                        characters=body.get("characters") or None,
                        photo_first=str(body.get("photo_first") or ""),
                        quality=str(body.get("quality") or ""),
                        source_video=body.get("source_video") or None,
                        source_start=float(body.get("source_start") or 0),
                        project_name=body.get("project_name") or None,
                        hires_fix=bool(body.get("hires_fix", False)),
                        lora_paths=body.get("lora_paths"),
                    )
                    self._send_json(202, res)
                    return

                if p == "/api/models/scan-all":
                    self._send_json(200, studio.scan_all_models())
                    return
                if p == "/api/models/gather":
                    self._send_json(200, studio.gather_models())
                    return
                if p == "/api/models/scan-folder":
                    res = studio.scan_models_folder(
                        str(body.get("path", "")),
                        recursive=bool(body.get("recursive", True)),
                    )
                    self._send_json(200, res)
                    return

                if p == "/api/models/download":
                    mid = str(body.get("model_id", "")).strip()
                    custom_url = body.get("url") or None
                    def _on_done(dest: Path) -> None:
                        # A failure here must surface as a failed download, not a model that silently never appears.
                        if dest.is_dir() or dest.suffix.lower() in (".safetensors", ".gguf"):
                            studio.import_model_path(str(dest))
                    st = studio.downloader.start_download(mid, studio.config.models_dir, custom_url=custom_url, on_complete=_on_done)
                    self._send_json(202, st)
                    return

                if p == "/api/dialog/pick-folder":
                    res = studio.pick_folder_dialog()
                    self._send_json(200, res)
                    return

                if p == "/api/pipeline/switch":
                    ref = str(body.get("model_ref") or body.get("model_id") or "")
                    self._send_json(200, studio.switch_model_stack(ref))
                    return

                if p == "/api/pipeline/unload":
                    self._send_json(200, studio.unload_pipeline())
                    return

                if p == "/api/edit-room/process":
                    ref = str(body.get("media_path") or body.get("media_url") or "")
                    op = body.get("operation")
                    ops = body.get("operations") if isinstance(body.get("operations"), list) else None
                    self._send_json(200, studio.run_edit_room_operation(ref, operation=op, operations=ops))
                    return

                if p == "/api/autopilot/rules":
                    pid = str(body.get("profile_id") or "").strip()
                    if not pid:
                        raise ValueError("profile_id is required")
                    rule = studio.db.save_autopilot_rule(
                        rule_id=body.get("id") or None,
                        name=str(body.get("name") or "Creator Autopilot"),
                        profile_id=pid,
                        target_type=str(body.get("target_type") or "n8n_webhook"),
                        webhook_url=str(body.get("webhook_url") or "").strip(),
                        export_dir=str(body.get("export_dir") or "").strip(),
                        ig_user_id=str(body.get("ig_user_id") or "").strip(),
                        schedule_minutes=int(body.get("schedule_minutes") or 0),
                        enabled=bool(body.get("enabled", True)),
                    )
                    if body.get("ig_access_token"):
                        studio._set_ig_token(rule["id"], str(body["ig_access_token"]))
                    rule["has_ig_token"] = bool(studio._get_ig_token(rule["id"]))
                    self._send_json(201, rule)
                    return

                if p.startswith("/api/autopilot/rules/") and p.endswith("/run"):
                    rid = p.split("/")[4]
                    self._send_json(200, studio.run_autopilot_rule(rid))
                    return

                if p == "/api/benchmark/run":
                    self._send_json(200, studio.run_local_benchmark())
                    return

                if p == "/api/quick-create/batch":
                    raw_seed = body.get("seed")
                    raw_w = body.get("width")
                    raw_h = body.get("height")
                    res = studio.quick_create_batch(
                        str(body.get("prompt", "")),
                        count=int(body.get("count", 4)),
                        task=str(body.get("task", "t2v")),
                        style=str(body.get("style", "Cinematic")),
                        aspect=str(body.get("aspect", "16:9")),
                        resolution=str(body.get("resolution", "360p")),
                        width=int(raw_w) if raw_w not in (None, "") else None,
                        height=int(raw_h) if raw_h not in (None, "") else None,
                        duration_sec=float(body.get("duration_sec", 2.0)),
                        steps=int(body.get("steps", 12)),
                        backend=str(body.get("backend", "auto")),
                        model_name=body.get("model_name") or None,
                        accel_profile=str(body.get("accel_profile", "balanced")),
                        negative_prompt=str(body.get("negative_prompt", "")),
                        seed=int(raw_seed) if raw_seed not in (None, "") else None,
                        recipe_id=body.get("recipe_id") or None,
                        start_image=body.get("start_image") or None,
                        end_image=body.get("end_image") or None,
                        reference_images=body.get("reference_images") or None,
                        reference_model=str(body.get("reference_model") or ""),
                        characters=body.get("characters") or None,
                        photo_first=str(body.get("photo_first") or ""),
                        quality=str(body.get("quality") or ""),
                        source_video=body.get("source_video") or None,
                        source_start=float(body.get("source_start") or 0),
                        lora_paths=body.get("lora_paths"),
                    )
                    self._send_json(202, res)
                    return

                if p == "/api/pipeline/validate":
                    mid = str(body.get("model_id", "")).strip()
                    if not mid:
                        raise ValueError("model_id is required")
                    self._send_json(200, studio.validate_model_override(mid, body))
                    return

                if p == "/api/pipeline/override":
                    mid = str(body.get("model_id", "")).strip()
                    if not mid:
                        raise ValueError("model_id is required")
                    if body.get("automatic"):  # forget the saved choice, the app matches the parts again
                        studio.db.clear_model_override(mid)
                        self._send_json(200, {"model_id": mid})
                        return
                    res = studio.set_model_override(
                        mid,
                        vae_path=body.get("vae_path"),
                        text_encoders=body.get("text_encoders") if isinstance(body.get("text_encoders"), dict) else None,
                        lora_paths=body.get("lora_paths") if isinstance(body.get("lora_paths"), list) else None,
                        audio_vae_path=body.get("audio_vae_path"),
                        audio_encoder_path=body.get("audio_encoder_path"),
                        vision_encoder_path=body.get("vision_encoder_path"),
                        vocoder_path=body.get("vocoder_path"),
                        set_default=bool(body.get("set_default", True)),
                    )
                    self._send_json(200, res)
                    return

                if p == "/api/pipeline/use-last-working":
                    res = studio.use_last_working_pairing()
                    self._send_json(200, res)
                    return

                if p.startswith("/api/providers/") and p.endswith("/test"):
                    pid = p.split("/")[3]
                    remote_be = studio.registry._by_name["remote_api"]
                    try:
                        res = remote_be.test_provider(pid)
                    except KeyError:
                        self._send_json(404, {"error": f"Unknown provider: {pid}"})
                        return
                    self._send_json(200, res)
                    return

                if p.startswith("/api/providers/"):
                    pid = p.split("/")[3]
                    remote_be = studio.registry._by_name["remote_api"]
                    try:
                        pub = remote_be.store.save_provider(
                            pid,
                            api_key=body.get("api_key") if "api_key" in body else None,
                            base_url=body.get("base_url") if "base_url" in body else None,
                            enabled=bool(body.get("enabled", True)),
                        )
                    except KeyError:
                        self._send_json(404, {"error": f"Unknown provider: {pid}"})
                        return
                    studio._hw_cache = None
                    self._send_json(
                        200,
                        {
                            "provider": pub,
                            "providers": remote_be.store.list_public(),
                            "models": remote_be.store.list_configured_models(),
                        },
                    )
                    return

                if p == "/api/drama/series":
                    ser = studio.db.create_drama_series(
                        str(body.get("title", "Untitled Series")),
                        genre=str(body.get("genre", "Thriller")),
                        style=str(body.get("style", "Cinematic Vertical Drama")),
                        description=str(body.get("description", "")),
                    )
                    self._send_json(201, ser)
                    return

                if p == "/api/prompts/compile":
                    res = studio.compile_prompt_for_model(
                        str(body.get("story", "")),
                        model=str(body.get("model", "auto")),
                        task=str(body.get("task", "t2v")),
                        duration_sec=float(body.get("duration_sec", 5.0)),
                        dialogue=str(body.get("dialogue", "")),
                        audio_cue=str(body.get("audio_cue", "")),
                        camera=str(body.get("camera", "")),
                        lighting=str(body.get("lighting", "")),
                        style=str(body.get("style", "")),
                        use_local_llm=bool(body.get("use_local_llm", False)),
                        llm_endpoint=body.get("llm_endpoint") or None,
                        llm_model=body.get("llm_model") or None,
                    )
                    self._send_json(200, res)
                    return

                if p == "/api/prompts/improve":
                    model = writer.writer_model(studio.db.get_setting("writer_model"))
                    if not model:
                        raise ValueError("The writer needs Ollama. Start Ollama, or use your own words. No writing model yet? Run: ollama pull huihui_ai/gemma-4-abliterated:e4b")
                    people = [w["name"] for w in map(studio.db.get_persona, map(str, body.get("people") or [])) if w]
                    self._send_json(200, {"better": writer.improve_words(str(body.get("kind")), str(body.get("idea", ""))[:6000], people, model, int(time.time()) % 100000)})
                    return

                if p == "/api/creator/plan-photos":
                    model = writer.writer_model(studio.db.get_setting("writer_model"))
                    if not model:
                        raise ValueError("The list writer needs Ollama. Start it, or write the photos yourself. No writing model yet? Run: ollama pull huihui_ai/gemma-4-abliterated:e4b")
                    brief = str(body.get("brief", "")).strip()[:1500]
                    if not brief:
                        raise ValueError("Say what photos you want first")
                    if body.get("details"):
                        self._send_json(200, {"photos": writer.plan_posts(brief, max(1, min(MAX_OWN_PHOTOS, int(body.get("count") or 4))), model, [str(x)[:200] for x in body.get("done") or []])})
                        return
                    self._send_json(200, {"photos": writer.plan_photos(brief, max(1, min(MAX_OWN_PHOTOS, int(body.get("count") or 4))), model)})
                    return

                if p == "/api/creator/randomize":
                    self._send_json(200, randomize_creator_story(str(body.get("niche", "Lifestyle / Travel"))))
                    return

                if p == "/api/creator/profiles":
                    prof = studio.db.create_creator_profile(
                        str(body.get("name", "Maya")),
                        niche=str(body.get("niche", "Lifestyle / Travel")),
                        age=max(18, int(body.get("age", 25))),
                        persona_id=str(body["persona_id"]) if body.get("persona_id") else None,
                        city=str(body.get("city", "")),
                        personality=str(body.get("personality", "")),
                        interests=str(body.get("interests", "")),
                        look=body.get("look") if isinstance(body.get("look"), dict) else {},
                        wardrobe=body.get("wardrobe") if isinstance(body.get("wardrobe"), list) else [],
                        rooms=body.get("rooms") if isinstance(body.get("rooms"), list) else [],
                    )
                    self._send_json(201, studio._decorate_creator_profile(prof))
                    return

                if p.startswith("/api/creator/profiles/"):
                    parts = p.split("/")
                    cid = parts[4]
                    action = parts[5] if len(parts) > 5 else ""
                    if action == "":
                        new = {k: str(body[k]).strip() for k in ("name", "niche", "city", "personality", "interests") if body.get(k) is not None}
                        new |= {k: [str(x) for x in body[k]] for k in ("wardrobe", "rooms") if isinstance(body.get(k), list)}
                        if isinstance(body.get("look"), dict):
                            new["look"] = body["look"]
                        if body.get("age"):
                            new["age"] = max(18, int(body["age"]))
                        prof = studio.db.update_creator_profile(cid, **new)
                        self._send_json(200 if prof else 404, studio._decorate_creator_profile(prof) if prof else {"error": "Creator not found"})
                        return
                    if action == "generate-pack":
                        res = studio.generate_creator_pack(
                            cid,
                            pack_id=str(body.get("pack_id", "carousel-4")),
                            fmt_id=str(body.get("fmt_id", "feed-4x5")),
                            camera=str(body.get("camera", "")),
                            location=str(body.get("location", "")),
                            wardrobe=str(body.get("wardrobe", "")),
                            lighting=str(body.get("lighting", "")),
                            expression=str(body.get("expression", "")),
                            model_name=body.get("model_name") or None,
                            steps=int(body.get("steps") or 0),
                            quality=str(body.get("quality", "")),
                            ideas=[str(x) for x in body["ideas"]] if isinstance(body.get("ideas"), list) else None,
                            style=str(body.get("style", "phone")),
                            note=str(body.get("note", ""))[:300],
                            posts=[x for x in body["posts"] if isinstance(x, dict)] if isinstance(body.get("posts"), list) else None,
                        )
                        self._send_json(202, res)
                        return
                    if action == "calendar":
                        res = studio.generate_creator_month(cid, pace=str(body.get("pace", "steady")), posts=[x for x in body["posts"] if isinstance(x, dict)] if isinstance(body.get("posts"), list) else None)
                        self._send_json(201, res)
                        return
                    if action == "export":
                        self._send_json(200, studio.export_creator_carousel(cid))
                        return

                if p.startswith("/api/creator/items/"):
                    parts = p.split("/")
                    iid = parts[4]
                    action = parts[5] if len(parts) > 5 else ""
                    if action == "queue":
                        res = studio.queue_creator_calendar_day(
                            iid,
                            fmt_id=str(body.get("fmt_id", "")),
                            model_name=body.get("model_name") or None,
                            steps=int(body.get("steps") or 0),
                            quality=str(body.get("quality", "")),
                        )
                        self._send_json(202, res)
                        return
                    if action == "":
                        self._send_json(200, studio.change_creator_day(iid, body))
                        return
                    if action == "keep":
                        updated = studio.db.set_creator_item_kept(iid, bool(body.get("kept", True)))
                        if not updated:
                            self._send_json(404, {"error": "Creator item not found"})
                            return
                        self._send_json(200, updated)
                        return

                if p.startswith("/api/drama/series/"):
                    parts = p.split("/")
                    sid = parts[4]
                    action = parts[5] if len(parts) > 5 else ""
                    if action == "cast":
                        name, traits = str(body.get("name", "")).strip(), str(body.get("visual_traits", ""))
                        who = studio.db.get_persona(str(body["persona_id"])) if body.get("persona_id") else studio.character_for(name, traits=traits) if name else None
                        member = studio.db.add_drama_cast(
                            sid,
                            name or (who["name"] if who else ""),
                            visual_traits=traits or (who["traits"] if who else ""),
                            voice_profile=str(body.get("voice_profile", "female-warm")),
                            persona_id=who["id"] if who else None,
                            ref_media=body.get("ref_media") or None,
                        )
                        self._send_json(201, member)
                        return
                    if action == "episodes":
                        ep = studio.create_drama_episode_from_script(
                            sid,
                            episode_number=int(body.get("episode_number", 1)),
                            title=str(body.get("title", "Episode 1")),
                            script=str(body.get("script", "")),
                            location=str(body.get("location", "")),
                            resolution=str(body.get("resolution", "480p")),
                            model_name=body.get("model_name") or None,
                        )
                        self._send_json(201, ep)
                        return

                if p.startswith("/api/drama/episodes/"):
                    parts = p.split("/")
                    eid = parts[4]
                    action = parts[5] if len(parts) > 5 else ""
                    if action == "render-all":
                        self._send_json(202, studio.render_drama_episode(
                            eid, str(body.get("backend", "auto")), str(body.get("quality", "good")), bool(body.get("missing_only", False))))
                        return
                    if action == "export":
                        res = studio.export_drama_episode_cut(
                            eid,
                            look=str(body.get("look", "cinematic")),
                            normalize_lufs=bool(body.get("normalize_lufs", True)),
                            burn_captions=bool(body.get("burn_captions", True)),
                            music_path=body.get("music_path") or None,
                            music_volume=float(body.get("music_volume", 0.18)),
                        )
                        self._send_json(200, res)
                        return

                if p == "/api/swaps/upload":
                    res = studio.upload_swap_media(
                        str(body.get("filename", "upload.mp4")),
                        str(body.get("data_base64", "")),
                        kind=str(body.get("kind", "video")),
                    )
                    self._send_json(201, res)
                    return

                if p == "/api/swaps/sample":
                    res = studio.create_sample_swap_clip(float(body.get("duration_sec", 14.0)))
                    self._send_json(201, res)
                    return

                if p == "/api/swaps/plan":
                    fps_val = int(body.get("fps", DEFAULT_FPS))
                    if body.get("total_frames") is not None:
                        total_f = int(body["total_frames"])
                    else:
                        total_f = int(round(float(body.get("duration_sec", 0.0)) * fps_val))
                    plan = plan_chunks(
                        total_f,
                        fps=fps_val,
                        chunk_frames=int(body.get("chunk_frames", DEFAULT_CHUNK_FRAMES)),
                        overlap_frames=int(body.get("overlap_frames", DEFAULT_OVERLAP_FRAMES)),
                    )
                    self._send_json(200, plan)
                    return

                if p == "/api/swaps":
                    swap = studio.start_swap_job(
                        source_video=str(body.get("source_video", "")),
                        title=str(body.get("title", "Character Swap")),
                        character_sheet=body.get("character_sheet") or None,
                        prompt_sections=body.get("prompt_sections") if isinstance(body.get("prompt_sections"), dict) else {},
                        model_name=body.get("model_name") or None,
                        fps=int(body.get("fps", DEFAULT_FPS)),
                        chunk_frames=int(body.get("chunk_frames", DEFAULT_CHUNK_FRAMES)),
                        overlap_frames=int(body.get("overlap_frames", DEFAULT_OVERLAP_FRAMES)),
                        seam_blend_frames=int(body.get("seam_blend_frames", DEFAULT_SEAM_BLEND_FRAMES)),
                        color_anchor=bool(body.get("color_anchor", True)),
                        project_id=body.get("project_id") or None,
                    )
                    self._send_json(202, swap)
                    return

                if p.startswith("/api/swaps/") and p.endswith("/resume"):
                    sid = p.split("/")[3]
                    self._send_json(202, studio.resume_swap_job(sid))
                    return

                if p == "/api/sheets/compile":
                    compiled = compile_asset_sheet(
                        str(body.get("kind", "character")),
                        str(body.get("subject", "")),
                        body.get("views"),
                        panel_height=int(body.get("panel_height", 1120)),
                        size_mode=str(body.get("size_mode", "auto")),
                        manual_width=int(body["manual_width"]) if body.get("manual_width") not in (None, "") else None,
                        manual_height=int(body["manual_height"]) if body.get("manual_height") not in (None, "") else None,
                        part_prompts=body.get("part_prompts") if isinstance(body.get("part_prompts"), dict) else None,
                        camera=str(body.get("camera", "medium")),
                        lighting=str(body.get("lighting", "Golden Hour")),
                        scene_mode=str(body.get("scene_mode", "single")),
                        character_desc=str(body.get("character_desc", "")),
                        location_desc=str(body.get("location_desc", "")),
                    )
                    self._send_json(200, compiled)
                    return

                if p == "/api/sheets/generate":
                    compiled = compile_asset_sheet(
                        str(body.get("kind", "character")),
                        str(body.get("subject", "")),
                        body.get("views"),
                        panel_height=int(body.get("panel_height", 1120)),
                        size_mode=str(body.get("size_mode", "auto")),
                        manual_width=int(body["manual_width"]) if body.get("manual_width") not in (None, "") else None,
                        manual_height=int(body["manual_height"]) if body.get("manual_height") not in (None, "") else None,
                        part_prompts=body.get("part_prompts") if isinstance(body.get("part_prompts"), dict) else None,
                        camera=str(body.get("camera", "medium")),
                        lighting=str(body.get("lighting", "Golden Hour")),
                        scene_mode=str(body.get("scene_mode", "single")),
                        character_desc=str(body.get("character_desc", "")),
                        location_desc=str(body.get("location_desc", "")),
                    )
                    res = studio.quick_create(
                        compiled["prompt"],
                        task="t2i",
                        style="",
                        resolution="custom",
                        width=compiled["width"],
                        height=compiled["height"],
                        steps=int(body.get("steps", 12)),
                        model_name=body.get("model_name") or None,
                        accel_profile=str(body.get("accel_profile", "balanced")),
                        project_name="Asset Sheets",
                    )
                    res["compiled"] = compiled
                    self._send_json(202, res)
                    return

                if p == "/api/recipes":
                    rcp = studio.db.save_recipe(
                        str(body.get("name", "Untitled Preset")),
                        dict(body.get("recipe", {})),
                        source=str(body.get("source", "compiled")),
                    )
                    self._send_json(201, rcp)
                    return

                if p == "/api/personas/faces":
                    self._send_json(202, studio.face_choices(str(body.get("name", "")), str(body.get("traits", "")), str(body.get("marks", "")), str(body.get("wardrobe", "")), int(body.get("count") or 3)))
                    return
                if p == "/api/personas":
                    per = studio.db.create_persona(
                        str(body.get("name", "Persona")),
                        str(body.get("trigger_word", "")),
                        traits=str(body.get("traits", "")),
                        marks=str(body.get("marks", "")),
                        body_preset=str(body.get("body_preset", "Editorial Neutral")),
                        wardrobe=str(body.get("wardrobe", "")),
                        project_id=body.get("project_id") or None,
                    )
                    self._send_json(201, studio._decorate_persona(per))
                    return

                if p.startswith("/api/personas/"):
                    parts = p.split("/")
                    pid = parts[3]
                    action = parts[4] if len(parts) > 4 else ""
                    if action == "":
                        per = studio.db.update_persona(pid, **{k: str(body[k]).strip() for k in ("name", "traits", "marks", "wardrobe") if body.get(k) is not None})
                        self._send_json(200 if per else 404, studio._decorate_persona(per) if per else {"error": "Character not found"})
                        return
                    if action == "photo":  # the user's own photo, or one made in the app
                        if not studio.db.get_persona(pid):
                            self._send_json(404, {"error": "Character not found"})
                            return
                        path = studio._resolve_start_image(str(body["url"])) if body.get("url") else studio._save_photo(pid, str(body.get("filename", "face.png")), str(body.get("data_base64", "")))
                        self._send_json(200, studio._decorate_persona(studio.db.update_persona(pid, face_media=path)))
                        return
                    if action == "step":
                        res = studio.run_persona_step(
                            pid,
                            str(body.get("step", "face")),
                            model_name=body.get("model_name") or None,
                            steps=int(body.get("steps", 12)),
                            quality=str(body.get("quality", "")),
                        )
                        self._send_json(202, res)
                        return
                    if action == "dataset":
                        custom = body.get("custom_scenes")
                        if isinstance(custom, str):
                            custom = [ln for ln in custom.splitlines() if ln.strip()]
                        res = studio.generate_dataset_batch(
                            pid,
                            str(body.get("pack_id", "starter-4")),
                            custom_scenes=custom if isinstance(custom, list) else None,
                            model_name=body.get("model_name") or None,
                            steps=int(body.get("steps", 12)),
                            quality=str(body.get("quality", "")),
                        )
                        self._send_json(202, res)
                        return
                    if action == "export":
                        self._send_json(200, studio.export_persona_dataset(pid))
                        return
                    if action == "save-bible":
                        per = studio.db.get_persona(pid)
                        if not per:
                            self._send_json(404, {"error": "Persona not found"})
                            return
                        target_pid = str(body.get("project_id", ""))
                        ref_url = studio._media_url(per.get("sheet_media") or per.get("face_media") or per.get("body_media"))
                        desc = ", ".join(x for x in [per["traits"], per["marks"], per["body_preset"], per["wardrobe"]] if x)
                        entry = studio.db.add_bible_entry(target_pid, "character", per["name"], desc, ref_media=ref_url)
                        self._send_json(201, entry)
                        return

                if p.startswith("/api/dataset-items/") and p.endswith("/keep"):
                    did = p.split("/")[3]
                    updated = studio.db.set_dataset_item_kept(did, bool(body.get("kept", True)))
                    if not updated:
                        self._send_json(404, {"error": "Dataset item not found"})
                        return
                    self._send_json(200, updated)
                    return

                if p.startswith("/api/shots/") and p.endswith("/move"):
                    sid = p.split("/")[3]
                    shots = studio.db.reorder_shot(sid, str(body.get("direction", "up")))
                    self._send_json(200, {"shots": shots})
                    return

                if p == "/api/models/import":
                    model = studio.import_model_path(str(body.get("path", "")))
                    self._send_json(201, model)
                    return

                if p == "/api/workflows/compile":
                    self._send_json(200, studio.import_workflow(body.get("workflow", body)))
                    return

                if p == "/api/projects":
                    proj = studio.db.create_project(str(body.get("name", "Untitled")), str(body.get("description", "")))
                    self._send_json(201, proj)
                    return

                if p.startswith("/api/projects/"):
                    parts = p.split("/")
                    pid = parts[3]
                    action = parts[4] if len(parts) > 4 else ""
                    if studio.db.get_project(pid) is None:
                        self._send_json(404, {"error": "Project not found"})
                        return
                    if action == "shots":
                        shot = studio.db.add_shot(
                            pid,
                            str(body.get("title", "Shot")),
                            str(body.get("prompt", "")),
                            task=str(body.get("task", "t2v")),
                            duration_sec=float(body.get("duration_sec", 2.0)),
                            width=int(body.get("width", 640)),
                            height=int(body.get("height", 360)),
                            seed=int(body.get("seed", 42)),
                            model_name=body.get("model_name"),
                        )
                        self._send_json(201, shot)
                        return
                    if action == "bible":
                        entry = studio.db.add_bible_entry(
                            pid,
                            str(body.get("kind", "style")),
                            str(body.get("name", "")),
                            str(body.get("description", "")),
                            ref_media=body.get("ref_media") or None,
                        )
                        self._send_json(201, entry)
                        return
                    if action == "apply-template":
                        res = studio.apply_template(pid, str(body["template_id"]))
                        self._send_json(201, res)
                        return
                    if action == "plan-from-script":
                        res = studio.plan_from_script(pid, str(body.get("script", "")))
                        self._send_json(201, res)
                        return
                    if action == "long-video":
                        self._send_json(202, studio.long_video_clips(pid, str(body.get("quality", "good")), body.get("shot_ids")))
                        return
                    if action == "generate-all":
                        res = studio.generate_all_pending(pid, str(body.get("backend", "auto")), str(body.get("quality", "")), body.get("shot_ids"))
                        self._send_json(202, res)
                        return
                    if action == "upload-reference":
                        res = studio.save_reference_image(
                            pid,
                            str(body.get("filename", "ref.png")),
                            str(body.get("data_base64", "")),
                        )
                        self._send_json(201, res)
                        return
                    if action == "preview-prompt":
                        entries = studio.db.list_bible(pid)
                        self._send_json(200, compile_shot_prompt(str(body.get("prompt", "")), entries))
                        return
                    if action == "cut":
                        res = studio.render_cut(
                            pid,
                            transition=str(body.get("transition", "cut")),
                            transition_sec=float(body.get("transition_sec", 0.35)),
                            look=str(body.get("look", "none")),
                            normalize_lufs=bool(body.get("normalize_lufs", False)),
                            music_path=body.get("music_path") or None,
                            music_volume=float(body.get("music_volume", 0.22)),
                            every_shot=bool(body.get("every_shot", False)),
                        )
                        self._send_json(200, res)
                        return
                    if action == "order":
                        studio.db.order_shots(pid, [str(x) for x in body.get("shot_ids") or []])
                        self._send_json(200, studio.get_project(pid))
                        return
                    if action == "style":
                        studio.set_film_style(pid, str(body.get("text", "")))
                        self._send_json(200, studio.get_project(pid))
                        return

                if p == "/api/director/brief":
                    self._send_json(202, studio.start_brief(
                        str(body.get("idea", "")), kind=str(body.get("kind") or ""), seconds=float(body["seconds"]) if body.get("seconds") else None,
                        people=[str(x) for x in body.get("people") or []], exact=bool(body.get("exact")),
                        card=body["card"] if isinstance(body.get("card"), dict) else None,
                    ))
                    return
                if p == "/api/director/watch":
                    self._send_json(202, studio.watch(str(body.get("video", ""))))
                    return
                if p.startswith("/api/director/watch/") and p.endswith("/stop"):
                    studio.stop_watch(p.split("/")[4])
                    self._send_json(200, {"stopped": True})
                    return
                if p.startswith("/api/director/brief/") and p.endswith("/stop"):
                    studio.stop_brief(p.split("/")[4])
                    self._send_json(200, {"stopped": True})
                    return
                if p == "/api/long-video":
                    self._send_json(202, studio.make_long_video(
                        str(body.get("story", "")), seconds=float(body.get("seconds") or 30), people=[str(x) for x in body.get("people") or []],
                        shape=str(body.get("shape") or "16:9"), quality=str(body.get("quality") or "good"), look=str(body.get("look") or ""), photos_first=bool(body.get("photos_first")), one_take=bool(body.get("one_take")),
                    ))
                    return
                if p == "/api/director/writer":
                    chosen = str(body.get("model") or "")
                    if chosen and chosen not in writer.installed():
                        raise ValueError("Ollama does not have that model")
                    studio.db.set_setting("writer_model", chosen)
                    self._send_json(200, {"model": writer.writer_model(chosen)})
                    return

                if p == "/api/director/make":
                    self._send_json(201, studio.make_story(body))
                    return

                if p == "/api/director/plan":
                    res = plan_director_storyboard(
                        str(body.get("story", "")),
                        blueprint_id=str(body.get("blueprint_id", "noir_thriller")),
                        model=studio._model_family(str(body.get("model", "auto"))),
                        cast=str(body.get("cast", "")),
                        location=str(body.get("location", "")),
                        aspect=body.get("aspect") or None,
                    )
                    self._send_json(200, res)
                    return

                if p == "/api/director/shoot":
                    res = studio.direct_and_shoot(
                        title=str(body.get("title", "")),
                        story=str(body.get("story", "")),
                        blueprint_id=str(body.get("blueprint_id", "noir_thriller")),
                        beats=body.get("beats") if isinstance(body.get("beats"), list) else None,
                        model=str(body.get("model", "auto")),
                        cast=str(body.get("cast", "")),
                        location=str(body.get("location", "")),
                        aspect=body.get("aspect") or None,
                        resolution=str(body.get("resolution", "480p")),
                        auto_queue=bool(body.get("auto_queue", True)),
                        quality=str(body.get("quality", "good")),
                        continuous=bool(body.get("continuous", False)),
                    )
                    self._send_json(201, res)
                    return

                if p.startswith("/api/director/tasks/") and p.endswith("/transition"):
                    tid = p.split("/")[4]
                    task = studio.db.transition_director_task(tid, str(body["state"]), str(body.get("note", "")))
                    self._send_json(200, task)
                    return

                if p == "/api/jobs":
                    job = studio.enqueue_shot(str(body["shot_id"]), str(body.get("backend", "auto")), str(body.get("quality", "")), bool(body.get("fresh", False)))
                    self._send_json(202, job)
                    return

                if p.startswith("/api/jobs/") and p.endswith("/cancel"):
                    jid = p.split("/")[3]
                    job = studio.db.cancel_job(jid)
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, job)
                    return

                if p.startswith("/api/jobs/") and p.endswith("/retry"):
                    jid = p.split("/")[3]
                    try:
                        job = studio.retry_job(jid)
                    except KeyError:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(202, job)
                    return

                if p.startswith("/api/models/downloads/") and p.endswith("/cancel"):
                    mid = p.split("/")[4]
                    st = studio.downloader.cancel_download(mid)
                    if st is None:
                        self._send_json(404, {"error": "Download not found"})
                        return
                    self._send_json(200, st)
                    return

                if p.startswith("/api/takes/") and p.endswith("/review"):
                    tid = p.split("/")[3]
                    take = studio.db.review_take(tid, str(body["status"]), str(body.get("note", "")))
                    if take and body["status"] == "approved":
                        studio.set_shot_options(take["shot_id"], take_id=tid)
                    if not take:
                        self._send_json(404, {"error": "Take not found"})
                        return
                    self._send_json(200, studio._decorate_take(take))
                    return

                if p.startswith("/api/takes/") and p.endswith("/promote-hd"):
                    tid = p.split("/")[3]
                    try:
                        res = studio.promote_take_to_hd(
                            tid,
                            resolution=str(body.get("resolution", "1080p")),
                            steps=int(body.get("steps", 14)),
                        )
                    except KeyError:
                        self._send_json(404, {"error": "Take not found"})
                        return
                    self._send_json(202, res)
                    return

                if p.startswith("/api/takes/") and p.endswith("/qc-score"):
                    tid = p.split("/")[3]
                    ref = str(body.get("ref_path", "")).strip()
                    if not ref:
                        raise ValueError("ref_path is required")
                    try:
                        res = studio.score_take_consistency(tid, ref)
                    except KeyError:
                        self._send_json(404, {"error": "Take not found"})
                        return
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {p}"})
            except (KeyError, ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
                self._send_json(400, {"error": redact_secrets(str(exc))})
            except Exception as exc:
                _log_server_error(p, exc)
                self._send_json(500, {"error": redact_secrets(str(exc))})

    return StudioHTTPServer((host, port), Handler)
