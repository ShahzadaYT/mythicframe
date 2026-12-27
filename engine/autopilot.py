"""Native n8n-style Autopilot & Auto-Publish engine (stdlib only, Apache-2.0).

Supports 3 real publishing targets for MythicFrame's 30-Day Creator Calendar:
  1. `n8n_webhook`: POST rendered media metadata & caption to any n8n / Make / Zapier / website webhook.
  2. `local_folder`: Auto-drop rendered media + caption.txt + post.json into `day_XX/` folders.
  3. `instagram_graph`: Official Meta Instagram Graph API container + publish flow.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable
from urllib import error as urlerror
from urllib import request as urlrequest

from engine.safety import redact_secrets, validate_outbound_url


def build_n8n_workflow_template(webhook_path: str = "mythicframe-autopost") -> dict[str, Any]:
    """Return a valid, ready-to-import n8n workflow JSON that receives MythicFrame posts."""
    return {
        "name": "MythicFrame → Auto-Publish (Instagram / Website)",
        "nodes": [
            {
                "parameters": {"httpMethod": "POST", "path": webhook_path, "responseMode": "onReceived"},
                "id": "mf-webhook-trigger",
                "name": "MythicFrame Post Ready",
                "type": "n8n-nodes-base.webhook",
                "typeVersion": 2,
                "position": [240, 300],
            },
            {
                "parameters": {
                    "jsCode": (
                        "const body = $input.first().json.body || $input.first().json;\n"
                        "return [{ json: {\n"
                        "  day_num: body.day_num,\n"
                        "  format: body.format,\n"
                        "  hook: body.hook,\n"
                        "  caption: body.caption,\n"
                        "  media_url: body.media_url,\n"
                        "  filename: body.filename,\n"
                        "} }];"
                    )
                },
                "id": "mf-format-payload",
                "name": "Format Caption & Media",
                "type": "n8n-nodes-base.code",
                "typeVersion": 2,
                "position": [480, 300],
            },
            {
                "parameters": {
                    "method": "POST",
                    "url": "https://your-site-or-instagram-endpoint.example/publish",
                    "sendBody": True,
                    "specifyBody": "json",
                    "jsonBody": "={{ JSON.stringify($json) }}",
                },
                "id": "mf-publish-http",
                "name": "Publish to Website / Instagram",
                "type": "n8n-nodes-base.httpRequest",
                "typeVersion": 4.2,
                "position": [740, 300],
            },
        ],
        "connections": {
            "MythicFrame Post Ready": {"main": [[{"node": "Format Caption & Media", "type": "main", "index": 0}]]},
            "Format Caption & Media": {"main": [[{"node": "Publish to Website / Instagram", "type": "main", "index": 0}]]},
        },
        "active": False,
        "settings": {"executionOrder": "v1"},
        "meta": {"source": "MythicFrame Autopilot"},
    }


def dispatch_publish(
    target_type: str,
    *,
    rule: dict[str, Any],
    item: dict[str, Any],
    media_path: Path,
    media_url: str,
    ig_token: str = "",
) -> dict[str, Any]:
    """Deliver a rendered calendar post to the configured destination."""
    day_num = int(item.get("day_num") or 0)
    src = Path(media_path)
    if not src.is_file():
        raise FileNotFoundError(f"Rendered media file not found: {src}")

    if target_type == "local_folder":
        base_dir = str(rule.get("export_dir") or "").strip()
        if not base_dir:
            raise ValueError("export_dir is required for local_folder autopilot")
        day_dir = Path(base_dir) / f"day_{day_num:02d}"
        day_dir.mkdir(parents=True, exist_ok=True)
        dest_media = day_dir / src.name
        shutil.copy2(src, dest_media)
        (day_dir / "caption.txt").write_text(str(item.get("caption") or ""), encoding="utf-8")
        (day_dir / "post.json").write_text(
            json.dumps(
                {
                    "event": "mythicframe.post.ready",
                    "day_num": day_num,
                    "format": item.get("format"),
                    "hook": item.get("hook"),
                    "caption": item.get("caption"),
                    "filename": dest_media.name,
                    "media_path": str(dest_media),
                    "media_url": media_url,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"ok": True, "detail": f"Dropped into {day_dir}"}

    if target_type == "n8n_webhook":
        hook_url = validate_outbound_url(str(rule.get("webhook_url") or "").strip())
        payload = json.dumps(
            {
                "event": "mythicframe.post.ready",
                "rule_id": rule.get("id"),
                "rule_name": rule.get("name"),
                "profile_id": item.get("profile_id"),
                "day_num": day_num,
                "format": item.get("format"),
                "hook": item.get("hook"),
                "caption": item.get("caption"),
                "media_url": media_url,
                "media_path": str(src),
                "filename": src.name,
            }
        ).encode("utf-8")
        req = urlrequest.Request(
            hook_url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "MythicFrame-Autopilot/1.0"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=20) as resp:
                return {"ok": True, "detail": f"Webhook HTTP {resp.status}"}
        except urlerror.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"Webhook HTTP {exc.code}: {redact_secrets(body)}") from exc
        except Exception as exc:
            raise RuntimeError(f"Webhook failed: {type(exc).__name__}: {redact_secrets(str(exc))}") from exc

    if target_type == "instagram_graph":
        ig_uid = str(rule.get("ig_user_id") or "").strip()
        token = (ig_token or os.environ.get("IG_ACCESS_TOKEN", "")).strip()
        if not ig_uid:
            raise ValueError("ig_user_id is required for instagram_graph autopilot")
        if not token:
            raise ValueError("IG access token is required (save token in Autopilot or set IG_ACCESS_TOKEN)")
        if not media_url.startswith(("http://", "https://")):
            raise ValueError("Instagram Graph API requires a publicly reachable media URL (use n8n_webhook for local media)")
        is_video = src.suffix.lower() in (".mp4", ".mov")
        create_payload = {
            "caption": str(item.get("caption") or ""),
            "access_token": token,
            **({"media_type": "REELS", "video_url": media_url} if is_video else {"image_url": media_url}),
        }
        c_req = urlrequest.Request(
            f"https://graph.facebook.com/v21.0/{ig_uid}/media",
            data=json.dumps(create_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlrequest.urlopen(c_req, timeout=30) as resp:
            creation = json.loads(resp.read().decode("utf-8"))
        cid = creation.get("id")
        if not cid:
            raise RuntimeError("Instagram Graph API did not return container id")
        p_req = urlrequest.Request(
            f"https://graph.facebook.com/v21.0/{ig_uid}/media_publish",
            data=json.dumps({"creation_id": cid, "access_token": token}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlrequest.urlopen(p_req, timeout=30) as resp:
            pub = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "detail": f"Published IG media {pub.get('id', cid)}"}

    raise ValueError(f"Unsupported autopilot target_type: {target_type}")


def _parse_iso(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return 0.0


class AutopilotScheduler:
    """Lightweight daemon scheduler checking enabled autopilot rules every 30s."""

    def __init__(self, db: Any, run_rule_fn: Callable[[str], dict[str, Any]], poll_sec: float = 30.0) -> None:
        self.db = db
        self.run_rule_fn = run_rule_fn
        self.poll_sec = poll_sec
        self._stop = threading.Event()
        self._retry_at: dict[str, float] = {}  # a rule that failed waits, instead of trying again at every look
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mf-autopilot")
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_sec):
            try:
                now = time.time()
                for rule in self.db.list_autopilot_rules():
                    if not rule.get("enabled"):
                        continue
                    mins = int(rule.get("schedule_minutes") or 0)
                    if mins <= 0:
                        continue
                    last = _parse_iso(rule.get("last_run_at"))
                    if (now - last) >= mins * 60 and now >= self._retry_at.get(rule["id"], 0.0):
                        try:
                            self.run_rule_fn(rule["id"])
                        except Exception:
                            self._retry_at[rule["id"]] = time.time() + 1800
            except Exception:
                pass
