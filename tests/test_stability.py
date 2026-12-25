"""Stability tests: crash recovery, retry, HTTP Range streaming, atomic downloads, auto-fallback."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib import error as urlerror
from urllib import request as urlrequest

from engine.config import EngineConfig
from engine.db import StudioDB
from engine.downloader import ModelDownloader
from engine.server import MythicStudio, create_http_server


def _wait_job(studio: MythicStudio, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = studio.db.get_job(job_id)
        if job and job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for job {job_id}")


class TestStabilityAndResilience(unittest.TestCase):
    def test_startup_recovery_cleans_stale_lock_and_recovers_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            cfg = EngineConfig(data_dir=data_dir)
            cfg.ensure_dirs()
            # Pre-seed stale GPU lock + one stuck 'running' job + one 'queued' job.
            cfg.lock_file.write_text('{"job_id":"job_old","pid":999999}', encoding="utf-8")
            db = StudioDB(cfg.db_path)
            proj = db.create_project("Recover", "test")
            shot = db.add_shot(proj["id"], "S1", "sunny ridge", task="t2i", width=256, height=256, duration_sec=0.5)
            j_run = db.create_job(proj["id"], shot["id"], backend="ffmpeg_local")
            db.update_job(j_run["id"], state="running", progress=0.5)
            j_q = db.create_job(proj["id"], shot["id"], backend="ffmpeg_local")
            db.close()

            studio = MythicStudio(cfg)
            try:
                h = studio.health()
                self.assertTrue(h["recovery"]["stale_lock_cleaned"])
                self.assertEqual(h["recovery"]["failed_running"], 1)
                self.assertEqual(h["recovery"]["requeued"], 1)
                failed = studio.db.get_job(j_run["id"])
                self.assertIsNotNone(failed)
                self.assertEqual(failed["state"], "failed")
                self.assertIn("restart", (failed["error"] or "").lower())
                done = _wait_job(studio, j_q["id"])
                self.assertEqual(done["state"], "done")
            finally:
                studio.close()

    def test_retry_range_streaming_and_bad_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            httpd = create_http_server(studio, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                proj = studio.db.create_project("RetryProj", "test")
                shot = studio.db.add_shot(proj["id"], "S1", "misty pine", task="t2i", width=256, height=256, duration_sec=0.5)
                j_fail = studio.db.create_job(proj["id"], shot["id"], backend="ffmpeg_local")
                studio.db.update_job(j_fail["id"], state="failed", error="simulated failure")

                # Retry failed job -> 202 and completes to done.
                req = urlrequest.Request(f"{base}/api/jobs/{j_fail['id']}/retry", data=b"{}", method="POST")
                with urlrequest.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 202)
                    new_job = json.loads(resp.read().decode("utf-8"))
                done = _wait_job(studio, new_job["id"])
                self.assertEqual(done["state"], "done")

                # Retrying a done job returns 400.
                req_bad = urlrequest.Request(f"{base}/api/jobs/{done['id']}/retry", data=b"{}", method="POST")
                with self.assertRaises(urlerror.HTTPError) as ctx:
                    urlrequest.urlopen(req_bad, timeout=5)
                self.assertEqual(ctx.exception.code, 400)

                # Malformed JSON returns 400 instead of 500.
                req_json = urlrequest.Request(
                    f"{base}/api/projects",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urlerror.HTTPError) as ctx2:
                    urlrequest.urlopen(req_json, timeout=5)
                self.assertEqual(ctx2.exception.code, 400)

                # Range request on generated PNG returns 206 Partial Content with 16 exact bytes.
                take = studio.db.get_take(done["take_id"])
                assert take is not None
                media_url = studio._media_url(take["media_path"])
                assert media_url is not None
                req_range = urlrequest.Request(f"{base}{media_url}", headers={"Range": "bytes=0-15"})
                with urlrequest.urlopen(req_range, timeout=5) as resp_r:
                    self.assertEqual(resp_r.status, 206)
                    self.assertTrue(resp_r.headers.get("Content-Range", "").startswith("bytes 0-15/"))
                    self.assertEqual(resp_r.headers.get("Accept-Ranges"), "bytes")
                    self.assertEqual(len(resp_r.read()), 16)
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()

    def test_atomic_download_and_cancel(self) -> None:
        class SlowHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                total = 512 * 1024
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                for _ in range(16):
                    try:
                        self.wfile.write(b"x" * (32 * 1024))
                        self.wfile.flush()
                        time.sleep(0.05)
                    except OSError:
                        return

        srv = HTTPServer(("127.0.0.1", 0), SlowHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                dl = ModelDownloader()
                dest_dir = Path(tmp) / "models"
                dl.start_download("cancel-test", dest_dir, custom_url=f"http://127.0.0.1:{port}/model.safetensors")
                time.sleep(0.08)
                st = dl.cancel_download("cancel-test")
                self.assertIsNotNone(st)
                self.assertEqual(st["state"], "cancelled")
                # Give worker a moment to unwind before checking files and removing temp dir.
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    alive = any(th.name == "mf-dl-cancel-test" and th.is_alive() for th in threading.enumerate())
                    if not alive:
                        break
                    time.sleep(0.05)
                self.assertFalse((dest_dir / "model.safetensors").exists())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_auto_fallback_to_ffmpeg_when_gpu_backend_has_no_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            try:
                proj = studio.db.create_project("FallbackProj", "test")
                shot = studio.db.add_shot(proj["id"], "S1", "desert dusk", task="t2i", width=256, height=256, duration_sec=0.5)
                fake_sd = studio.registry._by_name["sd_cpp"]
                with patch.object(fake_sd, "probe", return_value={"name": "sd_cpp", "kind": "vulkan", "license": "MIT", "available": True, "reason": "mock"}):
                    job = studio.enqueue_shot(shot["id"], backend="auto")
                    done = _wait_job(studio, job["id"])
                self.assertEqual(done["state"], "done")
                self.assertEqual(done["backend"], "ffmpeg_local")
                take = studio.db.get_take(done["take_id"])
                self.assertIsNotNone(take)
                self.assertIn("fell back to ffmpeg_local", take["provenance"].get("fallback_reason", ""))
            finally:
                studio.close()

    def test_chosen_model_without_gpu_fails_instead_of_test_pattern(self) -> None:
        no_gpu = {"available": False, "reason": "mock: no GPU"}
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            try:
                reg = studio.registry._by_name
                with patch.object(reg["torch_cuda"], "probe", return_value=no_gpu), patch.object(reg["sd_cpp"], "probe", return_value=no_gpu):
                    proj = studio.db.create_project("NoGpu", "test")
                    for model, state in (("wan-test.safetensors", "failed"), ("auto", "done"), (None, "done")):
                        shot = studio.db.add_shot(proj["id"], "S", "desert", task="t2i", width=256, height=256, model_name=model)
                        job = _wait_job(studio, studio.enqueue_shot(shot["id"])["id"])
                        self.assertEqual(job["state"], state, model)
                        if state == "failed":
                            self.assertIn("mock: no GPU", job["error"])
                            self.assertIsNone(job["take_id"])
                        else:
                            take = studio.db.get_take(job["take_id"])
                            self.assertIn("test pattern", take["provenance"]["fallback_reason"])
            finally:
                studio.close()


class TestIdleRelease(unittest.TestCase):
    def test_model_is_released_once_after_the_last_job(self) -> None:
        import time
        from unittest import mock

        from engine import server

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(server, "IDLE_RELEASE_SECONDS", 0.1):
            with mock.patch.object(server.MythicStudio, "unload_pipeline") as unload:
                studio = server.MythicStudio(server.EngineConfig(data_dir=Path(tmp)))
                try:
                    time.sleep(0.3)
                    self.assertEqual(unload.call_count, 0)  # nothing was loaded yet
                    studio._jobs.put("missing-job")
                    time.sleep(0.6)
                    self.assertEqual(unload.call_count, 1)
                finally:
                    studio.close()


if __name__ == "__main__":
    unittest.main()
