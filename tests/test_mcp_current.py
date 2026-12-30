"""MCP: every tool reaches real code, current options arrive, and an agent session never disturbs the open app."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from engine.config import EngineConfig
from engine.mcp_server import CORE_TOOLS, TOOLS, McpDispatcher
from engine.server import MythicStudio, create_http_server

REPO = Path(__file__).resolve().parent.parent


def _stdio(data_dir: Path, *messages: dict) -> list[dict]:
    text = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in messages)
    proc = subprocess.run(
        [sys.executable, "-m", "engine", "mcp", "--profile", "core", "--data-dir", str(data_dir)],
        input=text.encode("utf-8"), capture_output=True, cwd=REPO, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return [json.loads(line) for line in proc.stdout.splitlines()]


def _call(name: str, args: dict, msg_id: int = 1) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "method": "tools/call", "params": {"name": name, "arguments": args}}


class TestMcpCurrent(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.studio = MythicStudio(EngineConfig(data_dir=self.data))
        self.addCleanup(self.studio.close)

    def _queued_job(self) -> str:
        proj = self.studio.db.create_project("p", "")
        shot = self.studio.db.add_shot(proj["id"], "s", "x")
        return self.studio.db.create_job(proj["id"], shot["id"])["id"]

    def test_dispatch_only_uses_what_exists(self) -> None:
        src = inspect.getsource(MythicStudio.dispatch_tool)
        self.assertEqual([m for m in set(re.findall(r"self\.(\w+)\(", src)) if not hasattr(MythicStudio, m)], [])
        for tool in CORE_TOOLS + TOOLS:
            self.assertIn(f'name == "{tool["name"]}"', src)
        src += inspect.getsource(MythicStudio.reference)
        for tool in CORE_TOOLS:
            for action in tool["inputSchema"]["properties"].get("action", {}).get("enum", []):
                self.assertIn(f'action == "{action}"', src)

    def test_create_passes_every_advertised_option(self) -> None:
        photo = self.data / "a.png"
        photo.write_bytes(b"x")
        args = {"prompt": "p", "task": "i2v", "resolution": "720p", "steps": 8, "model_name": "m", "seed": 7,
                "negative_prompt": "blur", "start_image": str(photo), "lora_paths": ["x.safetensors@0.5"], "duration_sec": 1}
        for tool in ("mf_create", "quick_create"):
            with mock.patch.object(self.studio, "quick_create", return_value={"project_id": 1, "shot": {"id": 1}, "job": {"id": 1}, "task": "i2v"}) as qc:
                self.studio.dispatch_tool(tool, args)
                for key, value in args.items():
                    if key != "prompt":
                        self.assertEqual(qc.call_args.kwargs[key], value, f"{tool}.{key}")
            with self.assertRaisesRegex(ValueError, "start_image"):
                self.studio.dispatch_tool(tool, {"prompt": "p", "task": "i2v"})

    def test_end_photo_goes_to_h3_only(self) -> None:
        photo = self.data / "end \u00fc.png"
        photo.write_bytes(b"x")
        h3 = [{"model_id": "h", "name": "H3", "architecture": "minimax-h3", "kind": "video", "blocker": None}]
        with mock.patch.object(self.studio, "model_choices", return_value=h3), mock.patch.object(self.studio, "enqueue_shot", return_value={"id": "j"}):
            res = self.studio.quick_create("a car", task="i2v", end_image=str(photo))
            self.assertEqual(res["model_name"], "h")  # Auto picks the model that can do it
            self.assertEqual(json.loads(res["shot"]["options_json"])["end_image"], str(photo))
            with self.assertRaisesRegex(ValueError, "Only MiniMax H3"):
                self.studio.quick_create("a car", task="i2v", end_image=str(photo), model_name="ltx-something")
            with self.assertRaisesRegex(ValueError, "Image to Video"):
                self.studio.quick_create("a car", task="t2v", end_image=str(photo))
        with self.assertRaisesRegex(ValueError, "not installed"):
            self.studio.quick_create("a car", task="i2v", end_image=str(photo))

    def test_changing_a_photo_needs_sensenova_and_adds_no_style(self) -> None:
        photo = self.data / "p.png"
        photo.write_bytes(b"x")
        models = [{"model_id": i, "name": i, "architecture": a, "kind": "photo", "blocker": None} for i, a in (("z", "z-image"), ("s", "sensenova"))]
        with mock.patch.object(self.studio, "enqueue_shot", return_value={"id": "j"}):
            with mock.patch.object(self.studio, "model_choices", return_value=models[:1]), self.assertRaisesRegex(ValueError, "needs SenseNova"):
                self.studio.quick_create("make it night", task="t2i", start_image=str(photo))
            with mock.patch.object(self.studio, "model_choices", return_value=models):
                res = self.studio.quick_create("make it night", task="t2i", style="Cinematic", start_image=str(photo))
                self.assertEqual((res["model_name"], res["shot"]["prompt"]), ("s", "make it night."))
                self.assertEqual(json.loads(res["shot"]["options_json"])["start_image"], str(photo))
                with self.assertRaisesRegex(ValueError, "Only SenseNova"):
                    self.studio.quick_create("make it night", task="t2i", start_image=str(photo), model_name="z")

    def test_reference_photos_use_the_reference_model_and_its_lora(self) -> None:
        photo = self.data / "p.png"
        photo.write_bytes(b"x")
        h3 = [{"model_id": "h", "name": "H3", "architecture": "minimax-h3", "kind": "video", "blocker": None}]
        with mock.patch.object(self.studio, "model_choices", return_value=h3), mock.patch.object(self.studio, "enqueue_shot", return_value={"id": "j"}):
            with self.assertRaisesRegex(ValueError, "reference model"):
                self.studio.quick_create("the woman waves", reference_images=[{"path": str(photo)}])
            with mock.patch.object(self.studio, "_reference_model", return_value="C:/ref2va.safetensors"):
                res = self.studio.quick_create("the woman waves", reference_images=[{"path": str(photo), "name": "the woman"}, str(photo)])
                self.assertEqual(json.loads(res["shot"]["options_json"])["reference_images"], [{"path": str(photo), "name": "the woman"}, {"path": str(photo), "name": ""}])
                for bad in ({"task": "i2v", "start_image": str(photo)}, {"reference_images": [str(photo)] * 5}, {"model_name": "ltx-x"}):
                    with self.assertRaises(ValueError):
                        self.studio.quick_create("x", **{"reference_images": [str(photo)], **bad})
        files = ["C:/l/h3_ref2v_turbo_8step_v1.safetensors", "C:/l/h3_ref2v_flex_4step_lite.safetensors", "C:/l/h3_fl2v_turbo_4step.safetensors"]
        with mock.patch.object(self.studio.db, "list_models", return_value=[{"path": p, "name": p, "architecture": "lora"} for p in files]):
            self.assertEqual(self.studio._reference_loras([files[2], "C:/l/style.safetensors@0.8"]), [files[1], "C:/l/style.safetensors@0.8"])
            self.assertEqual(self.studio._reference_speed(), [files[0]])  # face swap draws 8 steps
            self.assertEqual(self.studio._reference_loras([files[1]]), [files[1]])
            self.assertEqual(self.studio._reference_loras(["C:/l/style.safetensors"]), ["C:/l/style.safetensors"])
        big, small = self.data / "a_ref2v_turbo_8step.safetensors", self.data / "b_ref2v_turbo_8step.safetensors"
        big.write_bytes(b"x" * 20)
        small.write_bytes(b"x")
        with mock.patch.object(self.studio.db, "list_models", return_value=[{"path": str(p), "name": p.name, "architecture": "lora"} for p in (big, small)]):
            self.assertEqual(self.studio._reference_loras([files[2]]), [str(small)])  # photos need the room

    def test_protocol(self) -> None:
        d = McpDispatcher(self.studio.dispatch_tool)
        self.assertEqual(d.handle({"id": 1, "method": "ping"})["result"], {})
        self.assertEqual(d.handle([1])["error"]["code"], -32600)
        init = {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        self.assertEqual(d.handle(init)["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(d.handle(_call("list_projects", {}))["result"]["structuredContent"], {"items": []})
        self.assertIn("choices", d.handle(_call("mf_models", {"action": "ready"}))["result"]["structuredContent"])

    def test_second_process_leaves_running_job_alone(self) -> None:
        job = self._queued_job()
        self.studio.db.update_job(job, state="running")
        reply = _stdio(self.data, _call("mf_job", {"action": "get", "job_id": job}))[0]
        self.assertEqual(reply["result"]["structuredContent"]["state"], "running")
        self.assertEqual(self.studio.db.get_job(job)["state"], "running")

    def test_wait_answers_when_the_job_is_finished(self) -> None:
        job = self._queued_job()
        self.studio.db.update_job(job, state="running")
        threading.Timer(0.5, lambda: self.studio.db.update_job(job, state="done")).start()
        self.assertEqual(self.studio.dispatch_tool("mf_job", {"action": "wait", "job_id": job})["state"], "done")

    def test_first_process_still_recovers(self) -> None:
        job = self._queued_job()
        self.studio.db.update_job(job, state="running")
        self.studio.close()
        self.studio = MythicStudio(EngineConfig(data_dir=self.data))
        self.addCleanup(self.studio.close)
        self.assertEqual(self.studio.db.get_job(job)["state"], "failed")

    def test_stdio_forwards_to_open_app(self) -> None:
        with mock.patch.object(self.studio, "dispatch_tool", return_value={"from": "app"}) as app:
            httpd = create_http_server(self.studio, host="127.0.0.1", port=0)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            info = {"url": f"http://127.0.0.1:{httpd.server_address[1]}", "pid": os.getpid()}
            (self.data / "server.json").write_text(json.dumps(info), encoding="utf-8")
            replies = _stdio(self.data, _call("mf_prompt", {"story": "café 雨"}))
        self.assertEqual(replies[0]["result"]["structuredContent"], {"from": "app"})
        self.assertEqual(app.call_args.args, ("mf_prompt", {"story": "café 雨"}))


if __name__ == "__main__":
    unittest.main()
