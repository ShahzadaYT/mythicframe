"""Long Video: one call writes the scenes, queues every clip with the chosen person and joins the film by itself."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from engine import writer
from engine.config import EngineConfig
from engine.prompt_compiler import format_h3_prompt, format_h3_reference_prompt
from engine.scenes import full_look, keep_in_view, scene_prompt
from engine.server import MythicStudio


class TestLongVideo(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.studio = MythicStudio(EngineConfig(data_dir=Path(tmp.name)))
        self.addCleanup(self.studio.close)
        self.lena = self.studio.db.create_persona("Lena", "", traits="red hair, green coat")
        plan = {"title": "The Letter", "people": [{"name": "Lena", "look": "a blonde pilot"}], "note": "",
                "shots": [{"title": f"S{n}", "what": f"Lena reads page {n}", "speaker": "", "line": "", "seconds": 4} for n in range(2)]}
        self.queued: list[tuple] = []
        for p in (mock.patch("engine.writer.writer_model", return_value="m"), mock.patch("engine.writer.write_story", side_effect=lambda *a, **k: dict(plan)),
                  mock.patch.object(self.studio, "enqueue_shot", side_effect=lambda sid, **k: self.queued.append((sid, k)) or {}),
                  mock.patch.object(self.studio, "render_cut")):
            p.start()
            self.addCleanup(p.stop)

    def _make(self, **more) -> str:
        brief = self.studio.make_long_video("Lena reads a letter", seconds=9, people=[self.lena["id"]], shape="9:16", quality="preview", **more)
        for _ in range(200):
            now = self.studio.brief(brief["id"])
            if now["state"] != "working":
                break
            time.sleep(0.02)
        self.assertEqual(now["state"], "done", now.get("error"))
        return now["project_id"]

    def _clip(self, pid: str, shot: dict) -> None:
        self.studio.db.create_take(shot_id=shot["id"], project_id=pid, job_id=None, backend="native", media_path="x.mp4", contact_sheet_path=None, duration_sec=4, render_ms=1, seed=1, provenance={})

    def test_shots_in_one_place_share_one_empty_picture_and_name_who_is_there(self) -> None:
        kitchen = "Kitchen: white cupboards, morning light"
        plan = {"kind": "film", "title": "T", "people": [], "shots": [{"what": "Lena reads", "place": kitchen}, {"what": "Lena waves", "place": kitchen + "."}, {"what": "Rain falls", "place": "Street"}]}
        pid = self.studio.make_story(plan)["project_id"]
        shots, made = self.studio.db.get_project(pid)["shots"], []

        def paint(_b, _j, _n, prompt, _size, _f, _s, _seed, folder, _r):
            made.append(prompt)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "x.png").write_bytes(b"x")
            return str(folder / "x.png")

        with mock.patch.object(self.studio, "_make_photo", side_effect=paint), mock.patch.object(self.studio, "_photo_settings"):
            got = [self.studio._place_photo(s, json.loads(s["options_json"]), [], None, "j", None) for s in shots]
        self.assertTrue(got[0] and got[0] == got[1] and got[2] is None and len(made) == 1 and "nobody in it" in made[0])
        text = format_h3_reference_prompt(shots[0]["prompt"], ["Lena"], place=True, nobody_else=True)
        for words in ("<Subject 2> is the place in <Picture 2>.", "Lena is the only person in the scene", "It happens in <Subject 2>"):
            self.assertIn(words, text)
        self.assertNotIn("only person", format_h3_reference_prompt(shots[0]["prompt"], ["Lena"]))

    def test_the_picked_person_is_used_and_the_film_joins_after_the_last_clip(self) -> None:
        pid = self._make(look="Warm film")
        shots = self.studio.db.get_project(pid)["shots"]
        self.assertEqual(len(self.studio.db.list_personas()), 1)  # not a second Lena with the writer's look
        self.assertIn(self.lena["id"], shots[0]["options_json"])
        self.assertGreater(shots[0]["height"], shots[0]["width"])
        self.assertEqual([k["quality"] for _, k in self.queued], ["preview"] * 2)
        self._clip(pid, shots[0])
        self.studio._join_long_video(pid)
        self.studio.render_cut.assert_not_called()
        self._clip(pid, shots[1])
        self.studio._join_long_video(pid)
        self.studio.render_cut.assert_called_once()

    def test_photos_first_waits_for_the_user(self) -> None:
        pid = self._make(photos_first=True)
        self.assertEqual([k["backend"] for _, k in self.queued], ["scene-photo"] * 2)
        for s in self.studio.db.get_project(pid)["shots"]:
            self._clip(pid, s)
        self.studio._join_long_video(pid)
        self.studio.render_cut.assert_not_called()
        self.studio.long_video_clips(pid)
        self.studio.render_cut.assert_called_once()

    def test_one_take_goes_on_from_the_clip_before_and_redoes_what_follows(self) -> None:
        pid = self._make(one_take=True)
        shots = self.studio.db.get_project(pid)["shots"]
        self.assertEqual([json.loads(s["options_json"]).get("continues", False) for s in shots], [False, True])
        for wanted, redone in ((shots[0], shots), (shots[1], shots[1:])):
            self.queued.clear()
            self.studio.long_video_clips(pid, shot_ids=[wanted["id"]])
            self.assertEqual([sid for sid, _ in self.queued], [s["id"] for s in redone])

    def test_scenes_in_one_place_are_one_clip_with_cuts(self) -> None:
        shot = lambda what, place, line="", seconds=4: {"title": what, "what": what, "place": place, "speaker": "Lena" if line else "", "line": line, "seconds": seconds}  # noqa: E731
        got = writer.joined([shot("Lena sits.", "Kitchen"), shot("Lena looks up. You hear a clock.", "Kitchen", "I will go. Now.", 4.5), shot("You hear rain as Lena stands.", "Kitchen", "", 3), shot("Lena waits.", "Kitchen"), shot("Lena walks.", "Street")])
        self.assertEqual([s["seconds"] for s in got], [8.5, 7, 4])
        words = writer.shot_words(got[0])
        self.assertEqual(words.count("Setting: Kitchen"), 1)
        text = format_h3_reference_prompt(words, ["Lena"], place=True, nobody_else=True)
        for part in ("in 2 shots of one continuous scene", "(appears in [Shot 1], [Shot 2])", "\n[Shot 2] At 00:04.000, the shot cuts to", "<d>[English] I will go. Now.</d>"):
            self.assertIn(part, text)
        self.assertEqual(text.count("<Subject 1>, Lena,"), 2)
        self.assertIn("in one continuous shot", format_h3_reference_prompt("Lena drinks.", ["Lena"]))

    def test_a_clip_that_goes_on_keeps_the_person_in_view(self) -> None:
        self.assertIn("stays with Lena and Omar, whose face", keep_in_view("They talk.", ["Lena", "Omar"]))
        self.assertNotIn("camera", keep_in_view("Rain falls.", []))

    def test_anti_burn_is_added_once_when_it_is_installed(self) -> None:
        self.assertEqual(self.studio._anti_burn([]), [])
        with mock.patch.object(self.studio.db, "list_models", return_value=[{"path": "C:/l/h3_antiburn_v1.safetensors", "name": "h3_antiburn_v1", "architecture": "lora"}]):
            self.assertEqual(self.studio._anti_burn([]), ["C:/l/h3_antiburn_v1.safetensors@0.5"])
            self.assertEqual(self.studio._anti_burn(["C:/l/h3_antiburn_v1.safetensors@0.8"]), [])

    def test_a_drawn_look_is_not_asked_for_as_a_photo(self) -> None:
        self.assertNotIn("natural skin", scene_prompt("A fox runs. Style: Anime, hand-drawn 2D animation", []))
        self.assertIn("natural skin", scene_prompt("A fox runs. Style: Cinematic", []))
        drawn = full_look("A fox runs. Style: Anime drawing.")
        self.assertIn("flat cel shading", drawn)
        self.assertNotIn("Live-action", format_h3_prompt(drawn))  # the look goes first, in place of the usual one
        self.assertIn("flat cel shading", full_look("A fox runs. Style — Look: Anime, hand-drawn 2D animation."))
        self.assertEqual(full_look("Lena paints. Style: my own faded look."), "Lena paints. Style: my own faded look.")

    def test_the_users_lines_stay_in_order_and_with_their_speaker(self) -> None:
        story = "Omar and Lena sit on a bench. Lena gives Omar a wrapped present and says [1] Omar unwraps a compass, looks at Lena and says [2] [3] says Lena."
        what = ["They sit on the bench", "Lena gives Omar a present", "Omar unwraps a compass", "Lena speaks", "Omar speaks"]
        shots = [{"what": w, "line": n, "speaker": p} for w, n, p in zip(what, ["", "", "[3]", "[2]", "[1]"], ["", "", "Omar", "Lena", "Omar"], strict=True)]
        writer._as_written(shots, story, ["Omar", "Lena"])
        self.assertEqual([(s["line"], s["speaker"]) for s in shots], [("", ""), ("[1]", "Lena"), ("[2]", "Omar"), ("", ""), ("[3]", "Lena")])
        self.assertEqual(shots[3]["what"], "Lena listens")
        shots = [{"what": "Omar looks up", "line": "[1]", "speaker": "Omar"}]
        writer._as_written(shots, "He stands and says [1]", ["Omar", "Lena"])
        self.assertEqual((shots[0]["line"], shots[0]["speaker"]), ("[1]", "Omar"))


if __name__ == "__main__":
    unittest.main()
