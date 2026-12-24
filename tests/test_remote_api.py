"""Tests for strictly opt-in Cloud API & LAN GPU backend (local-first guarantee + key masking)."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import request as urlrequest

from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.server import MythicStudio, create_http_server


# 1x1 valid PNG bytes
_TINY_PNG_B64 = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
    )
).decode("ascii")


def _wait_job(studio: MythicStudio, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = studio.db.get_job(job_id)
        if job and job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for job {job_id}")


class TestRemoteApiBackend(unittest.TestCase):
    def test_local_first_key_masking_and_mock_openai_generation(self) -> None:
        raw_secret = "sk-test-secret-key-9876"

        class MockOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                if self.path == "/v1/images/generations":
                    length = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(length)
                    body = json.dumps({"data": [{"b64_json": _TINY_PNG_B64}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        mock_srv = HTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
        mock_port = mock_srv.server_address[1]
        threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            httpd = create_http_server(studio, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Configure OpenAI-compatible provider via REST API.
                req_save = urlrequest.Request(
                    f"{base}/api/providers/openai",
                    data=json.dumps(
                        {
                            "api_key": raw_secret,
                            "base_url": f"http://127.0.0.1:{mock_port}/v1",
                            "enabled": True,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req_save, timeout=5) as resp:
                    saved = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(saved["provider"]["configured"])
                self.assertEqual(saved["provider"]["key_masked"], "****9876")
                self.assertNotIn(raw_secret, json.dumps(saved))

                # 2. Local-first guarantee: auto STILL picks a local backend, never remote_api!
                auto_be = studio.registry.resolve("auto")
                self.assertIn(auto_be.name, ("torch_cuda", "sd_cpp", "ffmpeg_local"))

                # 3. GET /api/providers masks key and exposes unlocked cloud models.
                with urlrequest.urlopen(f"{base}/api/providers", timeout=5) as resp_get:
                    raw_get = resp_get.read().decode("utf-8")
                    self.assertNotIn(raw_secret, raw_get)
                    data = json.loads(raw_get)
                self.assertTrue(any(m["id"] == "api:openai:gpt-image-1" for m in data["models"]))

                # 4. Explicit api:openai:gpt-image-1 shot routes to remote_api and saves PNG take without leaking key.
                qc = studio.quick_create(
                    "cinematic mountain sunrise",
                    task="t2i",
                    model_name="api:openai:gpt-image-1",
                )
                done = _wait_job(studio, qc["job"]["id"])
                self.assertEqual(done["state"], "done")
                self.assertEqual(done["backend"], "remote_api")
                take = studio.db.get_take(done["take_id"])
                self.assertIsNotNone(take)
                self.assertTrue(Path(take["media_path"]).is_file())
                self.assertNotIn(raw_secret, json.dumps(take["provenance"]))
                self.assertEqual(take["provenance"].get("provider"), "openai")

                # 5. MCP tool list_cloud_providers works and total count is 41.
                self.assertEqual(len(TOOLS), 42)
                mcp_res = studio.dispatch_tool("list_cloud_providers", {})
                self.assertNotIn(raw_secret, json.dumps(mcp_res))

                # 6. DELETE clears provider credentials.
                req_del = urlrequest.Request(f"{base}/api/providers/openai", method="DELETE")
                with urlrequest.urlopen(req_del, timeout=5) as resp_del:
                    cleared = json.loads(resp_del.read().decode("utf-8"))
                self.assertFalse(cleared["provider"]["configured"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()
                mock_srv.shutdown()
                mock_srv.server_close()


if __name__ == "__main__":
    unittest.main()
