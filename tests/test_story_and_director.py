"""Unit tests for templates, Story Bible prompt compilation, script planner, and Director gates."""

from pathlib import Path
import tempfile
import unittest

from engine.db import StudioDB
from engine.config import EngineConfig
from engine.director import plan_director_storyboard
from engine.drama import plan_drama_beats
from engine.prompt_compiler import format_h3_prompt
from engine.server import MythicStudio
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

    def test_bible_text_stays_in_the_picture_part_of_an_h3_prompt(self) -> None:
        bible = [
            {"kind": "character", "name": "Maya", "description": "red rain jacket"},
            {"kind": "character", "name": "Kai", "description": "grey beard"},
            {"kind": "character", "name": "Zed", "description": ""},
            {"kind": "location", "name": "Harbor", "description": "wet cobblestones"},
        ]
        out = compile_shot_prompt(format_h3_prompt("Maya walks through the alley with Zed."), bible)
        picture, _, rest = out["prompt"].partition("overall_soundscape:")
        self.assertIn("Subject — Maya: red rain jacket", picture)
        self.assertIn("Setting — Harbor: wet cobblestones", picture)
        self.assertTrue(rest.endswith("non_diegetic_music: N/A"))  # text after it would describe the music
        self.assertNotIn("Kai", out["prompt"])  # not in this shot
        self.assertEqual(out["entries_used"], ["Harbor", "Maya"])  # Zed has no description to add

    def test_film_studio_lines_are_spoken_by_their_own_speaker(self) -> None:
        story = "@maya waits on a roof. Maya [whisper]: He knows we took it. @kai steps out."
        for model, wanted in (("minimax-h3", "Maya (S1) says: <d>[English] He knows we took it.</d>"), ("ltx", 'Maya says "He knows we took it."')):
            beats = plan_director_storyboard(story, model=model, cast="Maya, Kai")["beats"]
            talking = [b["compiled_prompt"] for b in beats if b["dialogue"]]
            self.assertTrue(talking)
            for prompt in talking:
                self.assertIn(wanted, prompt)
                self.assertNotIn("Maya: He knows", prompt)
            self.assertFalse([b for b in beats if ".." in b["compiled_prompt"]])
        silent = plan_director_storyboard(story, model="wan")["beats"]
        self.assertFalse([b for b in silent if '"' in b["compiled_prompt"]])

    def test_drama_lines_are_spoken(self) -> None:
        beats = plan_drama_beats("Maya [tense]: Don't turn around.\nThe lift opens.", cast=[{"name": "Maya", "visual_traits": "bob"}])
        self.assertIn("Maya says \"Don't turn around.\"", beats[0]["prompt"])

    def test_film_studio_uses_the_layout_of_the_chosen_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp)))
            try:
                studio.model_choices = lambda: [{"model_id": "mdl_1", "architecture": "ltx", "kind": "video", "blocker": None, "name": "x"}]
                for model in ("auto", "mdl_1"):
                    res = studio.direct_and_shoot(story="@maya runs", model=model, auto_queue=False)
                    self.assertFalse([s for s in res["shots"] if "integrated_multimodal" in s["prompt"]])
            finally:
                studio.close()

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

    def test_they_becomes_the_names(self) -> None:
        plan = plan_director_storyboard("Omar opens the door and they look at each other.", cast="Lena, Omar")
        self.assertEqual(plan["beats"][0]["action"], "Omar opens the door and Lena and Omar look at each other.")


if __name__ == "__main__":
    unittest.main()
