"""Tests for standalone Short Drama Studio: 9:16 beat planner, SRT export, REST & MCP E2E."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import request as urlreq

from engine.config import EngineConfig
from engine.drama import SAMPLE_THRILLER_SCRIPT, plan_drama_beats, write_srt
from engine.mcp_server import TOOLS
from engine.server import MythicStudio, create_http_server


class TestShortDramaStudio(unittest.TestCase):
    def test_the_chosen_voice_reaches_the_video_model(self) -> None:
        from engine.prompt_compiler import format_h3_prompt

        beat = plan_drama_beats("Omar [calm]: I never left.", cast=[{"name": "Omar", "voice_profile": "male-deep"}])[0]
        self.assertIn("Omar (S1) says in a deep, steady male voice: <d>[English] I never left.</d>", format_h3_prompt(beat["prompt"]))
        self.assertIn('Omar says "Hi."', plan_drama_beats("Omar: Hi.")[0]["prompt"])

    def test_plan_drama_beats_hook_shot_reverse_cliffhanger(self) -> None:
        cast = [
            {"name": "Maya", "visual_traits": "charcoal trench coat, dark bob"},
            {"name": "Kai", "visual_traits": "navy suit, silver watch"},
        ]
        beats = plan_drama_beats(SAMPLE_THRILLER_SCRIPT, cast=cast, location="rain-slicked rooftop")
        self.assertEqual(len(beats), 5)
        self.assertEqual(beats[0]["beat_type"], "hook")
        self.assertEqual(beats[1]["beat_type"], "dialogue")
        self.assertEqual(beats[2]["beat_type"], "dialogue")
        self.assertEqual(beats[4]["beat_type"], "cliffhanger")
        self.assertIn("charcoal trench coat", beats[0]["prompt"])
        self.assertIn("navy suit", beats[1]["prompt"])
        self.assertIn("rain-slicked rooftop", beats[0]["prompt"])
        self.assertIn("single speaker only", beats[0]["prompt"])

    def test_write_srt_formats_valid_blocks(self) -> None:
        beats = [
            {"speaker": "Maya", "dialogue": "Don't move.", "duration_sec": 2.5},
            {"speaker": "", "dialogue": "", "duration_sec": 1.0},
            {"speaker": "Kai", "dialogue": "I had no choice.", "duration_sec": 3.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = write_srt(beats, Path(tmp) / "ep1.srt")
            text = srt_path.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:02,500", text)
            self.assertIn("MAYA: Don't move.", text)
            self.assertIn("00:00:03,500 --> 00:00:06,500", text)
            self.assertIn("KAI: I had no choice.", text)

    def test_a_deleted_film_takes_its_episode_with_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp)))
            try:
                pid, series = studio.db.create_project("Film", "")["id"], studio.db.create_drama_series("S")["id"]
                studio.db.create_drama_episode(series, pid, 1, "One", "", "")
                self.assertEqual(len(studio.db.get_drama_series(series)["episodes"]), 1)
                studio.db.delete_project(pid)
                self.assertEqual(studio.db.get_drama_series(series)["episodes"], [])
            finally:
                studio.close()

    def test_rest_and_mcp_drama_e2e(self) -> None:
        self.assertEqual(len(TOOLS), 42)
        names = {t["name"] for t in TOOLS}
        self.assertIn("create_drama_episode", names)
        self.assertIn("export_drama_episode", names)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = EngineConfig(data_dir=root / "data")
            studio = MythicStudio(cfg)
            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def get(path: str) -> dict:
                    with urlreq.urlopen(f"http://127.0.0.1:{port}{path}", timeout=20) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def post(path: str, payload: dict) -> dict:
                    req = urlreq.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlreq.urlopen(req, timeout=30) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                meta = get("/api/drama/meta")
                self.assertGreaterEqual(len(meta["voice_profiles"]), 3)

                ser = post("/api/drama/series", {"title": "Rooftop Debt", "genre": "Thriller"})
                post(f"/api/drama/series/{ser['id']}/cast", {"name": "Maya", "voice_profile": "female-sharp", "visual_traits": "red scarf"})
                post(f"/api/drama/series/{ser['id']}/cast", {"name": "Kai", "voice_profile": "male-tense", "visual_traits": "dark blazer"})

                # Create 3-beat episode via REST
                script_3 = "Maya [whisper]: Stop right there.\nKai [tense]: Let me explain.\nMaya [cold]: Too late."
                ep = post(
                    f"/api/drama/series/{ser['id']}/episodes",
                    {"episode_number": 1, "title": "Betrayal", "location": "rooftop", "script": script_3, "resolution": "360p"},
                )
                self.assertEqual(len(ep["beats"]), 3)
                self.assertEqual(ep["aspect"], "9:16")

                # Batch render all 3 beats
                rnd = post(f"/api/drama/episodes/{ep['id']}/render-all", {})
                self.assertEqual(rnd["queued_count"], 3)

                deadline = time.time() + 25
                while time.time() < deadline:
                    jobs = get("/api/jobs")["jobs"]
                    if jobs and all(j["state"] in ("done", "failed") for j in jobs):
                        break
                    time.sleep(0.3)

                # Export 9:16 episode via MCP
                mcp_res = post(
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "export_drama_episode",
                            "arguments": {"episode_id": ep["id"], "look": "cinematic", "burn_captions": True},
                        },
                    },
                )
                self.assertFalse(mcp_res["result"].get("isError"), msg=str(mcp_res))
                out = mcp_res["result"]["structuredContent"]
                self.assertIsNotNone(out["output_mp4_url"])
                self.assertIsNotNone(out["output_srt_url"])
                self.assertIsNotNone(out["output_fcpxml_url"])
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
