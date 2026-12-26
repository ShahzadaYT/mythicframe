"""Tests for the local Editing Room backend (upscale, fps_boost, relight, color, LUFS)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from urllib import request as urlrequest

from engine.config import EngineConfig
from engine.server import MythicStudio, create_http_server
from engine.timeline import EDIT_OPERATIONS, process_edit_room_chain, process_edit_room_clip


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

                # Single-pass multi-step chain
                chain_out = Path(tmp) / "out_chain.mp4"
                cres = process_edit_room_chain(src, chain_out, ["relight_golden", "upscale", "stabilize_lufs"])
                self.assertTrue(chain_out.is_file())
                self.assertEqual(len(cres["operations"]), 3)
                self.assertGreater(cres["bytes"], 100)

                # GET /api/edit-room/recent
                with urlrequest.urlopen(f"{base}/api/edit-room/recent", timeout=5) as r:
                    rec = json.loads(r.read().decode("utf-8"))
                self.assertGreaterEqual(len(rec["clips"]), 1)
                clip_url = rec["clips"][0]["media_url"]

                # POST /api/edit-room/process (single & chain)
                req = urlrequest.Request(
                    f"{base}/api/edit-room/process",
                    data=json.dumps({"media_url": clip_url, "operation": "relight_neon"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req, timeout=30) as r:
                    out = json.loads(r.read().decode("utf-8"))
                self.assertIn("minterpolate", EDIT_OPERATIONS["fps_boost"]["vf"])  # plain fps=60 only repeats frames
                self.assertEqual(out["operation"], "relight_neon")
                self.assertTrue(str(out["output_url"]).startswith("/media/edits/"))

                req_ch = urlrequest.Request(
                    f"{base}/api/edit-room/process",
                    data=json.dumps({"media_url": clip_url, "operations": ["color_warm", "fps_boost"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req_ch, timeout=30) as r:
                    out_ch = json.loads(r.read().decode("utf-8"))
                self.assertEqual(out_ch["operations"], ["color_warm", "fps_boost"])
                self.assertTrue(str(out_ch["output_url"]).startswith("/media/edits/"))

                # POST /api/quick-create/batch (4 distinct seeds)
                req_b = urlrequest.Request(
                    f"{base}/api/quick-create/batch",
                    data=json.dumps({"prompt": "neon alley seed test", "task": "t2i", "count": 4}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req_b, timeout=10) as r:
                    self.assertEqual(r.status, 202)
                    bres = json.loads(r.read().decode("utf-8"))
                self.assertEqual(bres["count"], 4)
                self.assertEqual(len(set(bres["seeds"])), 4)
                b_deadline = time.time() + 20.0
                while time.time() < b_deadline:
                    states = [studio.db.get_job(j["id"])["state"] for j in bres["jobs"]]
                    if all(s in ("done", "failed") for s in states):
                        break
                    time.sleep(0.1)
                self.assertTrue(all(studio.db.get_job(j["id"])["state"] == "done" for j in bres["jobs"]))

                # POST /api/benchmark/run
                req_bm = urlrequest.Request(f"{base}/api/benchmark/run", data=b"{}", method="POST")
                with urlrequest.urlopen(req_bm, timeout=30) as r:
                    bm = json.loads(r.read().decode("utf-8"))
                self.assertIn("video_ms", bm)
                self.assertIn("photo_ms", bm)
                self.assertIn("gpu_profile", bm)
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()


    def test_rtx_upscale_sizes_and_fallback(self) -> None:
        from unittest import mock

        from engine.backends import rtx_upscale
        from engine.timeline import hires_upscale_media, rtx_upscale_clip

        self.assertEqual(rtx_upscale._cover(1280, 704, 1920, 1080), (1964, 1080))
        self.assertEqual(rtx_upscale._cover(704, 384, 1280, 704), (1290, 704))
        with self.assertRaisesRegex(ValueError, "up to 4x"):
            rtx_upscale._cover(640, 352, 3840, 2160)
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "a.mp4", Path(tmp) / "b.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=24", "-f", "lavfi", "-i", "sine", "-frames:v", "12", "-t", "0.5",
                 "-pix_fmt", "yuv420p", str(src)], check=True)

            def probe(path: Path) -> list[str]:
                return subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames", "-of", "csv=p=0", str(path)],
                    capture_output=True, text=True, check=True).stdout.split()

            with mock.patch.object(rtx_upscale, "available", lambda: False):
                hires_upscale_media(src, out, 640, 360)  # the plain resize
                self.assertEqual(probe(out)[0], "video,640,360,12")
                with self.assertRaisesRegex(RuntimeError, "setup.ps1"):
                    rtx_upscale_clip(src, out, 1080)
            if rtx_upscale.available():
                near = Path(tmp) / "near.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=384x704:r=24", "-frames:v", "3", "-pix_fmt", "yuv420p", str(near)], check=True)
                rtx_upscale_clip(near, out, 1080)
                self.assertEqual(probe(out)[0], "video,1080,1980,3")  # not near 9:16, so the shape stays
                rtx_upscale_clip(src, out, 720)
                self.assertEqual(probe(out)[0], "video,1280,720,12")
                self.assertTrue(probe(out)[1].startswith("audio"))
                with self.assertRaisesRegex(ValueError, "nothing to enlarge"):
                    rtx_upscale_clip(out, src, 720)


if __name__ == "__main__":
    unittest.main()
