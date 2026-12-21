"""Unit tests for starter model catalog hygiene and background downloader."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest

from engine.downloader import ModelDownloader, STARTER_MODELS
from engine.models import inspect_model_file
from engine.safety import LicenseGuard


class TestModelDownloader(unittest.TestCase):
    def test_starter_catalog_is_permissive(self) -> None:
        self.assertGreaterEqual(len(STARTER_MODELS), 4)
        for model in STARTER_MODELS:
            self.assertEqual(LicenseGuard.classify(model["license"]), "permissive")

    def test_background_direct_download(self) -> None:
        hdr = json.dumps({"__metadata__": {"license": "Apache-2.0"}, "double_blocks.0.w": {}}).encode("utf-8")
        payload = struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        httpd = HTTPServer(("127.0.0.1", 0), Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                dl = ModelDownloader()
                dl.start_download("test-flux", Path(tmp), custom_url=f"http://127.0.0.1:{port}/flux_test.safetensors")
                deadline = time.time() + 10
                while time.time() < deadline:
                    st = dl.status()["test-flux"]
                    if st["state"] in ("done", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st["state"], "done", st.get("error"))
                self.assertEqual(st["progress"], 1.0)
                info = inspect_model_file(st["path"])
                self.assertEqual(info.architecture, "flux")
                self.assertEqual(info.license_tier, "permissive")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
