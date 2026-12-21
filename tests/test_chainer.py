"""Tests for native long-video character swap & auto-chaining."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import request as urlreq

from engine.chainer import (
    compile_swap_prompt,
    generate_sample_source_video,
    plan_chunks,
    probe_video,
    run_swap_chain,
)
from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.server import MythicStudio, create_http_server


class TestChainer(unittest.TestCase):
    def test_plan_chunks_single_and_multi(self) -> None:
        # Single short clip (4s @ 24fps = 96 frames <= 158)
        single = plan_chunks(96, fps=24, chunk_frames=158, overlap_frames=22)
        self.assertEqual(len(single["chunks"]), 1)
        self.assertEqual(single["skipped_tail_frames"], 0)
        self.assertEqual(single["chunks"][0]["overlap_in"], 0)

        # 33s @ 24fps = 792 frames (step = 136):
        # c0 [0,158), c1 [136,294), c2 [272,430), c3 [408,566), c4 [544,702), c5 [680,792) new=90 >= 72
        long_plan = plan_chunks(792, fps=24, chunk_frames=158, overlap_frames=22, min_tail_frames=72)
        self.assertEqual(len(long_plan["chunks"]), 6)
        self.assertEqual(long_plan["skipped_tail_frames"], 0)
        self.assertEqual(long_plan["chunks"][1]["overlap_in"], 22)

        # Trailing <3s remainder (e.g. 200 frames -> c0 [0,158), c1 [136,200) new=42 < 72 -> skipped)
        short_tail = plan_chunks(200, fps=24, chunk_frames=158, overlap_frames=22, min_tail_frames=72)
        self.assertEqual(len(short_tail["chunks"]), 1)
        self.assertEqual(short_tail["skipped_tail_frames"], 42)

    def test_compile_swap_prompt_six_sections(self) -> None:
        prompt = compile_swap_prompt(
            {
                "source_subject": "dancer in red jacket",
                "target_character": "stylized caveman",
                "motion_action": "keep full dance choreography",
                "keep_unchanged": "stage lighting and backdrop",
                "exclude_original": "original red jacket",
                "environment_lighting": "warm sunset studio",
            }
        )
        self.assertIn("Source Subject: dancer in red jacket", prompt)
        self.assertIn("Target Character: stylized caveman", prompt)
        self.assertIn("Exclude Original Details: original red jacket", prompt)
        self.assertEqual(len(prompt.splitlines()), 6)
        self.assertNotIn("0:00", prompt)

    def test_run_swap_chain_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sample_14s.mp4"
            generate_sample_source_video(src, duration_sec=14.0, width=320, height=180, fps=24)

            work = root / "swap_work"
            res1 = run_swap_chain(
                swap_id="swp_test1",
                source_video=src,
                work_dir=work,
                prompt_sections={"target_character": "bronze robot"},
                fps=24,
                chunk_frames=158,
                overlap_frames=22,
                seam_blend_frames=4,
                color_anchor=True,
            )
            # 14s * 24fps = 336 frames -> 2 full chunks (remaining 42 new frames skipped) or 3 chunks depending on exact count
            self.assertGreaterEqual(res1["total_chunks"], 2)
            self.assertEqual(res1["reused_chunks"], 0)
            self.assertTrue(Path(res1["output_path"]).is_file())
            self.assertTrue(res1["has_audio"])
            self.assertIsNotNone(res1["contact_sheet_path"])
            self.assertTrue(Path(res1["contact_sheet_path"]).is_file())
            self.assertGreaterEqual(len(res1["context_files"]), 1)
            for cf in res1["context_files"]:
                self.assertTrue(Path(cf).is_file())

            info = probe_video(Path(res1["output_path"]))
            self.assertGreater(info["duration_sec"], 5.0)
            self.assertTrue(info["has_audio"])

            # Resume run must reuse all completed chunks on disk
            res2 = run_swap_chain(
                swap_id="swp_test1",
                source_video=src,
                work_dir=work,
                prompt_sections={"target_character": "bronze robot"},
                fps=24,
                chunk_frames=158,
                overlap_frames=22,
                seam_blend_frames=4,
                color_anchor=True,
            )
            self.assertEqual(res2["reused_chunks"], res1["total_chunks"])

    def test_rest_and_mcp_swap_flow(self) -> None:
        self.assertEqual(len(TOOLS), 34)
        names = {t["name"] for t in TOOLS}
        self.assertIn("start_character_swap", names)
        self.assertIn("get_swap_status", names)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = EngineConfig(data_dir=root / "data")
            studio = MythicStudio(cfg)
            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def post(path: str, payload: dict) -> dict:
                    req = urlreq.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlreq.urlopen(req, timeout=20) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                sample = post("/api/swaps/sample", {"duration_sec": 14.0})
                self.assertTrue(Path(sample["path"]).is_file())
                self.assertTrue(sample["probe"]["has_audio"])

                # Start via REST
                swap = post(
                    "/api/swaps",
                    {
                        "source_video": sample["path"],
                        "prompt_sections": {"target_character": "caveman"},
                    },
                )
                swap_id = swap["id"]

                # Poll via MCP get_swap_status
                deadline = time.time() + 25
                status = None
                while time.time() < deadline:
                    reply = post(
                        "/mcp",
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {"name": "get_swap_status", "arguments": {"swap_id": swap_id}},
                        },
                    )
                    status = reply["result"]["structuredContent"]
                    if status["status"] in ("done", "failed"):
                        break
                    time.sleep(0.3)

                self.assertIsNotNone(status)
                self.assertEqual(status["status"], "done", msg=str(status))
                self.assertIsNotNone(status["output_url"])
                self.assertIsNotNone(status["contact_sheet_url"])
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
