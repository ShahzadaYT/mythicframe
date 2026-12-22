"""Tests for the local Editing Room backend (upscale, fps_boost, relight, color, LUFS)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import request as urlrequest

from engine.config import EngineConfig
from engine.server import MythicStudio, create_http_server
from engine.timeline import process_edit_room_clip


class TestEditingRoom(unittest.TestCase):
    def test_edit_room_operations_and_rest_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            httpd = create_http_server(studio, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                qc = studio.quick_create("edit room test clip", task="t2v", duration_sec=1.0, resolution="360p")
                jid = qc["job"]["id"]
                deadline = time.time() + 15.0
                job = None
                while time.time() < deadline:
                    job = studio.db.get_job(jid)
                    if job and job["state"] in ("done", "failed"):
                        break
                    time.sleep(0.05)
                assert job is not None and job["state"] == "done"
                take = studio.db.get_take(job["take_id"])
                assert take is not None
                src = Path(take["media_path"])
                self.assertTrue(src.is_file())

                for op in ("upscale", "fps_boost", "relight_golden", "stabilize_lufs"):
                    out_p = Path(tmp) / f"out_{op}.mp4"
                    res = process_edit_room_clip(src, out_p, op)
                    self.assertTrue(out_p.is_file())
                    self.assertGreater(res["bytes"], 100)

                # GET /api/edit-room/recent
                with urlrequest.urlopen(f"{base}/api/edit-room/recent", timeout=5) as r:
                    rec = json.loads(r.read().decode("utf-8"))
                self.assertGreaterEqual(len(rec["clips"]), 1)
                clip_url = rec["clips"][0]["media_url"]

                # POST /api/edit-room/process
                req = urlrequest.Request(
                    f"{base}/api/edit-room/process",
                    data=json.dumps({"media_url": clip_url, "operation": "relight_neon"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req, timeout=30) as r:
                    out = json.loads(r.read().decode("utf-8"))
                self.assertEqual(out["operation"], "relight_neon")
                self.assertTrue(str(out["output_url"]).startswith("/media/edits/"))
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
