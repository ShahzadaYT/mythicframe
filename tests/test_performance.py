"""Tests for Stages 1, 4 & 5 optimizations: caching, gzip, ETag, parallel scan, sampling defaults, CUDA fast-path."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from urllib import error as urlerr
from urllib import request as urlreq

from engine.backends.torch_cuda import ACCEL_PROFILES
from engine.config import EngineConfig
from engine.models import scan_models_folder
from engine.prompt_compiler import compile_model_prompt
from engine.server import MythicStudio, create_http_server


def _write_min_safetensors(path: Path, key: str) -> None:
    hdr = json.dumps({key: {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(b"\x00" * 4)


class TestPerformanceAndFastPath(unittest.TestCase):
    def test_parallel_folder_scan_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(12):
                _write_min_safetensors(root / f"model_{i:02d}_flux.safetensors", f"double_blocks.{i}.weight")
            found = scan_models_folder(root)
            self.assertEqual(len(found), 12)
            paths = [m.path for m in found]
            self.assertEqual(paths, sorted(paths))

    def test_prompt_sampling_defaults_and_accel_profiles(self) -> None:
        self.assertEqual(compile_model_prompt("@a at @b", model="flux-schnell", task="t2i")["sampling"]["recommended_steps"], 4)
        self.assertEqual(compile_model_prompt("@a at @b", model="z-image-turbo", task="t2i")["sampling"]["recommended_steps"], 6)
        self.assertEqual(compile_model_prompt("@a at @b", model="ltx-2.5", task="t2v")["sampling"]["recommended_steps"], 8)
        for name in ("turbo", "fast", "balanced", "quality"):
            self.assertIn(name, ACCEL_PROFILES)
            self.assertIn("cache_threshold", ACCEL_PROFILES[name])
            self.assertIn("use_tf32", ACCEL_PROFILES[name])

    def test_cached_health_gzip_etag_and_creator_autorefs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            studio.db.create_creator_profile(
                "Maya",
                look={"hair": "copper waves", "eyes": "hazel eyes"},
            )
            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                # Warm cache then measure cached /api/health
                with urlreq.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as r:
                    r.read()
                t0 = time.perf_counter()
                with urlreq.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as r:
                    r.read()
                self.assertLess((time.perf_counter() - t0) * 1000, 100.0)

                # Static gzip + ETag 304
                req = urlreq.Request(f"http://127.0.0.1:{port}/app.js", headers={"Accept-Encoding": "gzip"})
                with urlreq.urlopen(req, timeout=10) as r:
                    self.assertEqual(r.headers.get("Content-Encoding"), "gzip")
                    etag = r.headers.get("ETag")
                    raw = gzip.decompress(r.read())
                    self.assertGreater(len(raw), 10000)

                req304 = urlreq.Request(f"http://127.0.0.1:{port}/app.js", headers={"If-None-Match": etag})
                with self.assertRaises(urlerr.HTTPError) as ctx:
                    urlreq.urlopen(req304, timeout=10)
                self.assertEqual(ctx.exception.code, 304)

                # Auto-resolve @Maya traits from creator_profiles
                preq = urlreq.Request(
                    f"http://127.0.0.1:{port}/api/prompts/compile",
                    data=json.dumps({"story": "@Maya walks through the rain", "model": "ltx-2.5"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlreq.urlopen(preq, timeout=10) as r:
                    data = json.loads(r.read().decode("utf-8"))
                self.assertIn("copper waves", data["compiled_prompt"])
                self.assertEqual(data["sampling"]["recommended_steps"], 8)
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
