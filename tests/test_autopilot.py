"""Tests for native n8n-style Autopilot & Auto-Publish (webhook, local folder, n8n template, MCP)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib import request as urlrequest

from engine.autopilot import AutopilotScheduler
from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.server import MythicStudio, create_http_server


class TestAutopilotAndPublish(unittest.TestCase):
    def test_webhook_auto_run_advances_days_and_exports_n8n_template(self) -> None:
        received: list[dict] = []

        class MockWebhookHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                received.append(json.loads(raw.decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        hook_srv = HTTPServer(("127.0.0.1", 0), MockWebhookHandler)
        hook_port = hook_srv.server_address[1]
        threading.Thread(target=hook_srv.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            httpd = create_http_server(studio, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                def post(path: str, payload: dict) -> dict:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req, timeout=30) as r:
                        return json.loads(r.read().decode("utf-8"))

                # 1. Create creator + 30-day calendar
                prof = post("/api/creator/profiles", {"name": "Elena", "niche": "Lifestyle / Travel", "city": "Lisbon, PT"})
                pid = prof["id"]
                cal = post(f"/api/creator/profiles/{pid}/calendar", {"pace": "steady"})
                self.assertEqual(cal["count"], 30)

                # 2. Save n8n_webhook autopilot rule
                rule = post(
                    "/api/autopilot/rules",
                    {
                        "name": "Elena n8n",
                        "profile_id": pid,
                        "target_type": "n8n_webhook",
                        "webhook_url": f"http://127.0.0.1:{hook_port}/webhook/mf",
                        "schedule_minutes": 0,
                        "enabled": True,
                    },
                )
                rid = rule["id"]

                # 3. First auto-run publishes Day 1
                run1 = post(f"/api/autopilot/rules/{rid}/run", {})
                self.assertEqual(run1["day_num"], 1)
                self.assertEqual(run1["status"], "published")
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0]["event"], "mythicframe.post.ready")
                self.assertEqual(received[0]["day_num"], 1)

                # 4. Second auto-run automatically advances to Day 2
                run2 = post(f"/api/autopilot/rules/{rid}/run", {})
                self.assertEqual(run2["day_num"], 2)
                self.assertEqual(len(received), 2)

                # 5. n8n workflow template JSON is valid
                with urlrequest.urlopen(f"{base}/api/autopilot/n8n-template", timeout=5) as r:
                    tpl = json.loads(r.read().decode("utf-8"))
                self.assertIn("nodes", tpl)
                self.assertIn("connections", tpl)
                self.assertEqual(len(TOOLS), 43)
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()
                hook_srv.shutdown()
                hook_srv.server_close()

    def test_a_failing_rule_waits_before_it_tries_again(self) -> None:
        tries: list[str] = []

        def fail(rule_id: str) -> dict:
            tries.append(rule_id)
            raise RuntimeError("no address")

        db = mock.Mock()
        db.list_autopilot_rules.return_value = [{"id": "r", "enabled": 1, "schedule_minutes": 60, "last_run_at": None}]
        sched = AutopilotScheduler(db, fail, poll_sec=0.01)
        time.sleep(0.3)
        sched.stop()
        self.assertEqual(tries, ["r"])

    def test_local_folder_auto_drop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = EngineConfig(data_dir=root / "data")
            drop_dir = root / "autodrop"
            studio = MythicStudio(cfg)
            try:
                prof = studio.db.create_creator_profile("Kai", niche="Street Editorial", city="Tokyo, JP")
                studio.generate_creator_month(prof["id"], pace="steady")
                rule = studio.db.save_autopilot_rule(
                    name="Kai Drop",
                    profile_id=prof["id"],
                    target_type="local_folder",
                    export_dir=str(drop_dir),
                    enabled=True,
                )
                run = studio.run_autopilot_rule(rule["id"])
                self.assertEqual(run["day_num"], 1)
                day_dir = drop_dir / "day_01"
                self.assertTrue((day_dir / "caption.txt").is_file())
                self.assertTrue((day_dir / "post.json").is_file())
                self.assertTrue(any(p.suffix == ".png" for p in day_dir.iterdir()))
            finally:
                studio.close()


if __name__ == "__main__":
    unittest.main()
