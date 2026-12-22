"""Tests for standalone AI Creator / Instagram Realistic Studio."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import request as urlreq
import zipfile

from engine.config import EngineConfig
from engine.creator import build_instagram_shot_prompts, generate_30_day_calendar, get_creator_meta, randomize_creator_story
from engine.mcp_server import TOOLS
from engine.server import MythicStudio, create_http_server


class TestAICreatorStudio(unittest.TestCase):
    def test_randomize_shots_and_30_day_calendar(self) -> None:
        r = randomize_creator_story("Fitness / Gym")
        self.assertEqual(r["niche"], "Fitness / Gym")
        self.assertIn("hair", r["look"])
        self.assertGreaterEqual(len(r["wardrobe"]), 2)

        shots = build_instagram_shot_prompts(r, pack_id="daily-trio")
        self.assertEqual(len(shots), 3)
        self.assertIn("no logos and no lettering", shots[0]["prompt"])
        self.assertIn("explicitly clothed", shots[0]["prompt"])

        meta = get_creator_meta()
        self.assertEqual(len(meta["niches"]), 12)
        self.assertEqual(len(meta["packs"]), 6)

        cal = generate_30_day_calendar(r, pace="steady")
        self.assertEqual(len(cal), 30)
        self.assertEqual(cal[0]["day_num"], 1)
        self.assertEqual(cal[29]["day_num"], 30)
        self.assertEqual(len({d["hook"] for d in cal}), 30)
        self.assertEqual(len({d["caption"] for d in cal}), 30)
        self.assertEqual({d["week"] for d in cal}, {1, 2, 3, 4})
        self.assertTrue(all(d.get("week_theme") for d in cal))

    def test_rest_and_mcp_instagram_pack_and_zip_export(self) -> None:
        self.assertEqual(len(TOOLS), 41)
        self.assertIn("generate_instagram_pack", {t["name"] for t in TOOLS})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            studio = MythicStudio(EngineConfig(data_dir=root / "data"))
            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def get(path: str) -> dict:
                    with urlreq.urlopen(f"http://127.0.0.1:{port}{path}", timeout=15) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def post(path: str, payload: dict) -> dict:
                    req = urlreq.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlreq.urlopen(req, timeout=20) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                meta = get("/api/creator/meta")
                self.assertGreaterEqual(len(meta["niches"]), 5)

                rand = post("/api/creator/randomize", {"niche": "Street Editorial"})
                prof = post("/api/creator/profiles", rand)
                pid = prof["id"]

                # Generate 3-shot daily trio via MCP
                mr = post(
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "generate_instagram_pack", "arguments": {"profile_id": pid, "pack_id": "daily-trio", "fmt_id": "feed-4x5"}},
                    },
                )
                self.assertEqual(mr["result"]["structuredContent"]["queued_count"], 3)

                deadline = time.time() + 25
                while time.time() < deadline:
                    jobs = get("/api/jobs")["jobs"]
                    if jobs and all(j["state"] in ("done", "failed") for j in jobs):
                        break
                    time.sleep(0.3)

                # Generate 30-day calendar
                cal = post(f"/api/creator/profiles/{pid}/calendar", {"pace": "balanced"})
                self.assertEqual(cal["count"], 30)

                # Export carousel .zip
                exp = post(f"/api/creator/profiles/{pid}/export", {})
                self.assertEqual(exp["slide_count"], 3)
                zip_path = Path(exp["zip_path"])
                self.assertTrue(zip_path.is_file())
                with zipfile.ZipFile(zip_path, "r") as zf:
                    names = zf.namelist()
                    self.assertIn("captions.txt", names)
                    self.assertIn("carousel_manifest.json", names)
                    self.assertIn("slide_01.png", names)
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
