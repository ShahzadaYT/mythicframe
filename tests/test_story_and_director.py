"""Unit tests for templates, Story Bible prompt compilation, script planner, and Director gates."""

from pathlib import Path
import tempfile
import unittest

from engine.db import StudioDB
from engine.story import compile_shot_prompt, plan_film_from_script
from engine.templates import get_template, list_templates


class TestStoryAndDirector(unittest.TestCase):
    def test_templates_available(self) -> None:
        tpls = list_templates()
        self.assertGreaterEqual(len(tpls), 4)
        ids = {t["id"] for t in tpls}
        self.assertIn("product-ad", ids)
        self.assertIn("social-short", ids)
        ad = get_template("product-ad")
        self.assertGreaterEqual(len(ad["shots"]), 3)

    def test_compile_shot_prompt_deterministic_and_hashed(self) -> None:
        bible = [
            {"kind": "character", "name": "Maya", "description": "red rain jacket"},
            {"kind": "style", "name": "Noir", "description": "soft rim light"},
        ]
        r1 = compile_shot_prompt("walks through alley", bible)
        r2 = compile_shot_prompt("walks through alley", list(reversed(bible)))
        self.assertEqual(r1["prompt"], r2["prompt"])
        self.assertEqual(r1["prompt_hash"], r2["prompt_hash"])
        self.assertIn("Style — Noir", r1["prompt"])
        self.assertIn("Subject — Maya", r1["prompt"])

    def test_plan_from_script_extracts_bible_and_shots(self) -> None:
        script = (
            "Character: Sam - weathered explorer in olive jacket\n"
            "Location: Canyon - misty sandstone ridge at dawn\n\n"
            "Sam steps onto the ridge looking over the foggy valley at night.\n\n"
            "Close-up on Sam checking a brass compass as rain begins."
        )
        plan = plan_film_from_script(script, project_name="Compass")
        self.assertGreaterEqual(len(plan["shots"]), 2)
        self.assertTrue(any(b["kind"] == "character" for b in plan["bible"]))
        self.assertEqual(plan["gates"], ["story-bible", "shot-plan", "final-cut"])

    def test_bible_crud_and_gate_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = StudioDB(Path(tmp) / "studio.db")
            try:
                p = db.create_project("Test")
                e = db.add_bible_entry(p["id"], "location", "Harbor", "wet cobblestones")
                self.assertEqual(len(db.list_bible(p["id"])), 1)
                self.assertTrue(db.delete_bible_entry(e["id"]))
                self.assertEqual(len(db.list_bible(p["id"])), 0)

                task = db.create_director_task(p["id"], "assembly", gate="final-cut")
                db.transition_director_task(task["id"], "running")
                with self.assertRaises(ValueError):
                    db.transition_director_task(task["id"], "done")
                db.transition_director_task(task["id"], "awaiting_approval")
                done = db.transition_director_task(task["id"], "done")
                self.assertEqual(done["state"], "done")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
