"""End-to-end iGPU/CPU pipeline test: REST API, real FFmpeg renders, cut + FCPXML, HTTP & stdio MCP."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib import request as urlrequest

from engine.config import EngineConfig
from engine.server import MythicStudio, create_http_server


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urlrequest.Request(url, data=data, headers=headers, method=method)
    with urlrequest.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_studio_and_mcp_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "mf_data"
            fake_model = data_dir / "models" / "ltx_test.safetensors"
            fake_model.parent.mkdir(parents=True, exist_ok=True)
            hdr = json.dumps({"__metadata__": {"license": "Apache-2.0"}, "blocks.0.w": {}}).encode("utf-8")
            fake_model.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)

            cfg = EngineConfig(data_dir=data_dir)
            studio = MythicStudio(cfg)
            httpd = create_http_server(studio, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            base = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()

            try:
                # 1. Health & UI
                health = _http_json(f"{base}/api/health")
                self.assertEqual(health["app"], "MythicFrame")
                with urlrequest.urlopen(f"{base}/", timeout=5) as ui_resp:
                    self.assertIn(b"MythicFrame", ui_resp.read())

                # 2. Director mandatory gate enforcement
                proj = _http_json(f"{base}/api/projects", "POST", {"name": "Demo Film"})
                pid = proj["id"]
                t = studio.db.create_director_task(pid, "production-planning", gate="shot-plan")
                studio.db.transition_director_task(t["id"], "running")
                with self.assertRaises(ValueError):
                    studio.db.transition_director_task(t["id"], "done")
                studio.db.transition_director_task(t["id"], "awaiting_approval")
                done_task = studio.db.transition_director_task(t["id"], "done")
                self.assertEqual(done_task["state"], "done")

                # 3. Model import + ComfyUI workflow compile
                mdl = _http_json(f"{base}/api/models/import", "POST", {"path": "ltx_test.safetensors"})
                self.assertEqual(mdl["architecture"], "ltx")

                compiled = _http_json(
                    f"{base}/api/workflows/compile",
                    "POST",
                    {
                        "workflow": {
                            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "wide establishing shot"}},
                            "2": {"class_type": "SaveVideo", "inputs": {}},
                        }
                    },
                )
                self.assertEqual(compiled["task"], "t2v")
                self.assertTrue(compiled["native_compatible"])

                # 4. Add 2 shots, generate 2 real MP4 takes + 4x3 contact sheets
                s1 = _http_json(
                    f"{base}/api/projects/{pid}/shots",
                    "POST",
                    {"title": "Shot 1", "prompt": "sunrise", "duration_sec": 1.0, "width": 320, "height": 180, "seed": 11},
                )
                s2 = _http_json(
                    f"{base}/api/projects/{pid}/shots",
                    "POST",
                    {"title": "Shot 2", "prompt": "waves", "duration_sec": 1.0, "width": 320, "height": 180, "seed": 22},
                )
                j1 = _http_json(f"{base}/api/jobs", "POST", {"shot_id": s1["id"]})
                j2 = _http_json(f"{base}/api/jobs", "POST", {"shot_id": s2["id"]})

                take_ids = []
                for jid in (j1["id"], j2["id"]):
                    deadline = time.time() + 20
                    while time.time() < deadline:
                        cur = _http_json(f"{base}/api/jobs/{jid}")
                        if cur["state"] in ("done", "failed"):
                            break
                        time.sleep(0.15)
                    self.assertEqual(cur["state"], "done", cur.get("error"))
                    take_ids.append(cur["take_id"])

                # 5. Approve both takes & render combined MP4 cut + FCPXML 1.9
                for tid in take_ids:
                    rev = _http_json(f"{base}/api/takes/{tid}/review", "POST", {"status": "approved"})
                    self.assertEqual(rev["status"], "approved")
                    self.assertTrue(Path(rev["media_path"]).is_file())
                    self.assertTrue(Path(rev["contact_sheet_path"]).is_file())

                cut = _http_json(f"{base}/api/projects/{pid}/cut", "POST", {})
                self.assertEqual(cut["clip_count"], 2)
                self.assertTrue(Path(cut["cut_path"]).is_file())
                self.assertGreater(Path(cut["cut_path"]).stat().st_size, 1000)
                self.assertIn('<fcpxml version="1.9">', Path(cut["fcpxml_path"]).read_text(encoding="utf-8"))

                # 6. HTTP MCP JSON-RPC 2.0 check
                init_reply = _http_json(f"{base}/mcp", "POST", {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                self.assertEqual(init_reply["result"]["serverInfo"]["name"], "mythicframe")
                tools_reply = _http_json(f"{base}/mcp", "POST", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                self.assertGreaterEqual(len(tools_reply["result"]["tools"]), 10)
                call_reply = _http_json(
                    f"{base}/mcp",
                    "POST",
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "studio_health", "arguments": {}}},
                )
                self.assertFalse(call_reply["result"]["isError"])
                self.assertEqual(call_reply["result"]["structuredContent"]["app"], "MythicFrame")

                # 7. stdio MCP subprocess check
                repo_root = Path(__file__).resolve().parent.parent
                msgs = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_projects", "arguments": {}}}),
                    ]
                ) + "\n"
                proc = subprocess.run(
                    [sys.executable, "-m", "engine", "mcp", "--data-dir", str(data_dir)],
                    input=msgs,
                    text=True,
                    capture_output=True,
                    cwd=str(repo_root),
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
                self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "mythicframe")
                self.assertFalse(lines[1]["result"]["isError"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
