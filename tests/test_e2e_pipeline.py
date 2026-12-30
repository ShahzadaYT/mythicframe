"""End-to-end iGPU/CPU pipeline test covering all MythicFrame v1.0 REST & MCP endpoints."""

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
    with urlrequest.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_studio_v1_and_mcp_flow(self) -> None:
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
                # 1. Health, gate toggle & UI
                health = _http_json(f"{base}/api/health")
                self.assertEqual(health["app"], "MythicFrame")
                toggled = _http_json(f"{base}/api/settings/gate-mode", "POST", {"mode": "enforce"})
                self.assertEqual(toggled["gate_mode"], "enforce")
                _http_json(f"{base}/api/settings/gate-mode", "POST", {"mode": "report"})
                with urlrequest.urlopen(f"{base}/pro", timeout=5) as ui_resp:
                    self.assertIn(b"Story Bible", ui_resp.read())

                # 2. Templates + Script planner + Story Bible + Director gates
                tpls = _http_json(f"{base}/api/templates")
                self.assertGreaterEqual(len(tpls["templates"]), 4)
                proj = _http_json(f"{base}/api/projects", "POST", {"name": "Demo Film"})
                pid = proj["id"]

                planned = _http_json(
                    f"{base}/api/projects/{pid}/plan-from-script",
                    "POST",
                    {"script": "Character: Alex - dark coat\n\nAlex enters the studio.\n\nClose-up of the desk."},
                )
                self.assertEqual(planned["gates_added"], 3)
                self.assertGreaterEqual(planned["shots_added"], 2)

                # Mandatory gate enforcement through REST
                tasks = _http_json(f"{base}/api/projects/{pid}/director")["tasks"]
                gate_task = tasks[0]
                _http_json(f"{base}/api/director/tasks/{gate_task['id']}/transition", "POST", {"state": "running"})
                _http_json(f"{base}/api/director/tasks/{gate_task['id']}/transition", "POST", {"state": "awaiting_approval"})
                done_task = _http_json(f"{base}/api/director/tasks/{gate_task['id']}/transition", "POST", {"state": "done"})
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

                # 4. Generate all pending shots & wait for completion
                queued = _http_json(f"{base}/api/projects/{pid}/generate-all", "POST", {})
                self.assertGreaterEqual(queued["queued_count"], 2)
                take_ids = []
                for job in queued["jobs"]:
                    deadline = time.time() + 25
                    while time.time() < deadline:
                        cur = _http_json(f"{base}/api/jobs/{job['id']}")
                        if cur["state"] in ("done", "failed"):
                            break
                        time.sleep(0.15)
                    self.assertEqual(cur["state"], "done", cur.get("error"))
                    take_ids.append(cur["take_id"])

                # 5. Approve takes, verify prompt hash provenance, render mastered cut + history
                for tid in take_ids:
                    rev = _http_json(f"{base}/api/takes/{tid}/review", "POST", {"status": "approved"})
                    self.assertEqual(rev["status"], "approved")
                    self.assertTrue(rev["provenance"].get("prompt_hash"))
                    self.assertTrue(Path(rev["media_path"]).is_file())
                    self.assertTrue(Path(rev["contact_sheet_path"]).is_file())

                cut = _http_json(
                    f"{base}/api/projects/{pid}/cut",
                    "POST",
                    {"transition": "crossfade", "look": "cinematic", "normalize_lufs": True},
                )
                self.assertGreaterEqual(cut["clip_count"], 2)
                self.assertTrue(Path(cut["cut_path"]).is_file())
                cuts_hist = _http_json(f"{base}/api/projects/{pid}/cuts")["cuts"]
                self.assertEqual(len(cuts_hist), 1)

                # 6. Quick Create (Photo t2i custom 512x768 + Video i2v 1080p + turbo + steps)
                p_qc = _http_json(
                    f"{base}/api/quick-create",
                    "POST",
                    {
                        "task": "t2i",
                        "prompt": "Editorial studio portrait",
                        "style": "Photoreal",
                        "resolution": "custom",
                        "width": 512,
                        "height": 768,
                        "steps": 6,
                        "accel_profile": "turbo",
                        "model_name": "auto",
                        "seed": 77,
                    },
                )
                self.assertEqual(p_qc["shot"]["width"], 512)
                self.assertEqual(p_qc["shot"]["height"], 768)
                self.assertEqual(p_qc["shot"]["steps"], 6)
                self.assertIsNone(p_qc["shot"]["model_name"])
                self.assertEqual(p_qc["accel_profile"], "turbo")
                deadline = time.time() + 20
                while time.time() < deadline:
                    pcur = _http_json(f"{base}/api/jobs/{p_qc['job']['id']}")
                    if pcur["state"] in ("done", "failed"):
                        break
                    time.sleep(0.15)
                self.assertEqual(pcur["state"], "done")
                photo_proj = _http_json(f"{base}/api/projects/{p_qc['project_id']}")
                photo_take = next(t for t in photo_proj["takes"] if t["id"] == pcur["take_id"])
                self.assertTrue(photo_take["media_url"].endswith(".png"))
                self.assertEqual(photo_take["provenance"]["steps"], 6)

                qc = _http_json(
                    f"{base}/api/quick-create",
                    "POST",
                    {
                        "task": "i2v",
                        "prompt": "Golden hour ridge",
                        "style": "Cinematic",
                        "aspect": "16:9",
                        "resolution": "1080p",
                        "steps": 4,
                        "accel_profile": "turbo",
                        "backend": "ffmpeg_local",
                        "model_name": "ltx-2.5",
                        "duration_sec": 1.0,
                        "start_image": photo_take["media_url"],
                    },
                )
                self.assertEqual(qc["shot"]["width"], 1920)
                self.assertEqual(qc["shot"]["height"], 1080)
                self.assertEqual(qc["shot"]["steps"], 4)
                qc_job_id = qc["job"]["id"]
                deadline = time.time() + 20
                while time.time() < deadline:
                    qcur = _http_json(f"{base}/api/jobs/{qc_job_id}")
                    if qcur["state"] in ("done", "failed"):
                        break
                    time.sleep(0.15)
                self.assertEqual(qcur["state"], "done")

                # Update + move + delete shot
                patched = _http_json(f"{base}/api/shots/{qc['shot']['id']}", "PATCH", {"title": "Renamed Shot"})
                self.assertEqual(patched["title"], "Renamed Shot")
                moved = _http_json(f"{base}/api/shots/{qc['shot']['id']}/move", "POST", {"direction": "up"})
                self.assertTrue(len(moved["shots"]) >= 1)

                # Reference image upload
                import base64
                tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
                ref = _http_json(
                    f"{base}/api/projects/{pid}/upload-reference",
                    "POST",
                    {"filename": "ref.png", "data_base64": tiny_png},
                )
                self.assertTrue(Path(ref["path"]).is_file())

                # Delete shot + project cleanup
                del_proj = _http_json(f"{base}/api/projects", "POST", {"name": "Temp Delete"})
                ds = _http_json(f"{base}/api/projects/{del_proj['id']}/shots", "POST", {"title": "Temp", "prompt": "x"})
                self.assertTrue(_http_json(f"{base}/api/shots/{ds['id']}", "DELETE")["deleted"])
                self.assertTrue(_http_json(f"{base}/api/projects/{del_proj['id']}", "DELETE")["deleted"])

                # 7. HTTP MCP JSON-RPC 2.0 check (26 tools) + Recipes CRUD + Folder Scan + Prompt Preview
                scan = _http_json(f"{base}/api/models/scan-folder", "POST", {"path": str(data_dir / "models")})
                self.assertGreaterEqual(scan["scanned_count"], 1)

                prev = _http_json(f"{base}/api/projects/{pid}/preview-prompt", "POST", {"prompt": "door opens"})
                self.assertTrue(prev["prompt_hash"])

                saved_rcp = _http_json(
                    f"{base}/api/recipes",
                    "POST",
                    {"name": "Preset LTX", "recipe": compiled, "source": "compiled"},
                )
                self.assertEqual(len(_http_json(f"{base}/api/recipes")["recipes"]), 1)
                self.assertTrue(_http_json(f"{base}/api/recipes/{saved_rcp['id']}", "DELETE")["deleted"])

                # Persona -> Dataset Batch -> LoRA .zip export check
                per = _http_json(
                    f"{base}/api/personas",
                    "POST",
                    {"name": "Maya", "trigger_word": "ohwx_maya", "traits": "brown eyes", "wardrobe": "teal jacket"},
                )
                ds = _http_json(f"{base}/api/personas/{per['id']}/dataset", "POST", {"pack_id": "starter-4"})
                self.assertEqual(ds["queued_count"], 4)
                for it in ds["items"]:
                    deadline = time.time() + 25
                    while time.time() < deadline:
                        jcur = _http_json(f"{base}/api/jobs/{it['job_id']}")
                        if jcur["state"] in ("done", "failed"):
                            break
                        time.sleep(0.15)
                    self.assertEqual(jcur["state"], "done")
                exp = _http_json(f"{base}/api/personas/{per['id']}/export", "POST", {})
                self.assertEqual(exp["image_count"], 4)
                self.assertEqual(exp["caption_count"], 4)
                self.assertTrue(Path(exp["zip_path"]).is_file())

                tools_reply = _http_json(f"{base}/mcp", "POST", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                self.assertEqual(len(tools_reply["result"]["tools"]), 43)
                call_reply = _http_json(
                    f"{base}/mcp",
                    "POST",
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_templates", "arguments": {}}},
                )
                self.assertFalse(call_reply["result"]["isError"])
                self.assertGreaterEqual(len(call_reply["result"]["structuredContent"]["items"]), 4)

                # 7. stdio MCP subprocess check
                repo_root = Path(__file__).resolve().parent.parent
                msgs = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_cuts", "arguments": {"project_id": pid}}}),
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
                self.assertEqual(lines[0]["result"]["serverInfo"]["version"], "2.13.0")
                self.assertEqual(len(lines[1]["result"]["structuredContent"]["items"]), 1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
