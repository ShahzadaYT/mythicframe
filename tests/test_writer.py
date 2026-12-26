"""The Director's writer: rules, repair of what a small model loses, and the plan becoming a film or an episode. No model is called."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from engine import writer
from engine.config import EngineConfig
from engine.server import MythicStudio


class WriterRules(unittest.TestCase):
    def test_length_and_kind_come_from_the_words(self):
        for text, want in {"2 minute story": 120, "short movie, 90 seconds": 90, "one minute 30 seconds film": 90, "half a minute": 30, "she waits 5 minutes later": None, 'he says "give me 5 minutes"': None}.items():
            self.assertEqual(writer.read_length(text), want, text)
        for text, want in {
            "portrait of Omar": "photo", "2 minute story about a keeper": "film", "Maya opens the door, 8 seconds": "clip", "vertical episode with Maya": "drama",
            "girl walks in rain": None, 'In a kitchen. Lena: "You lied." Omar: "I had to."': "drama", "film noir look, a man smokes": None, "a movie poster": "photo",
        }.items():
            self.assertEqual(writer.read_kind(text, writer.read_length(text)), want, text)

    def test_improve_never_loses_a_spoken_line_or_a_name(self):
        with mock.patch.object(writer, "_ask", return_value={"kind": "clip", "better": "Lena stands at the door and says [1]"}):
            self.assertEqual(writer.improve('Lena says "Hello."', ["Lena"], "m")["better"], 'Lena stands at the door and says "Hello."')
        with mock.patch.object(writer, "_ask", return_value={"kind": "clip", "better": "A woman stands at the door."}):
            got = writer.improve('Lena says "Hello."', ["Lena"], "m")
        self.assertEqual(got["better"], "")
        self.assertTrue(got["note"])

    def test_story_gets_back_the_line_and_the_person_the_model_left_out(self):
        plan = {"title": "The Lighthouse", "people": [{"name": "Lena", "look": "red hair"}], "scenes": [{"place": "lighthouse", "what_happens": "Lena finds Tom."}]}
        shot = lambda what, speaker="", line="": {"title": "t", "place": "lighthouse", "what_happens": what, "speaker": speaker, "line": line}  # noqa: E731
        shots = {"shots": [shot("Lena opens a door"), shot("She climbs the stairs"), shot("Tom steps out of the dark", "Narrator", "Ten years passed"), shot("Lena hugs Tom")]}
        with mock.patch.object(writer, "_ask", side_effect=[plan, shots]):
            got = writer.write_story('Lena looks for her brother Tom. Lena says "I knew it."', "film", 18, [], "m")
        self.assertEqual([p["name"] for p in got["people"]], ["Lena", "Tom"])
        self.assertEqual(got["shots"][1]["what"], "Lena climbs the stairs.")
        self.assertEqual((got["shots"][2]["speaker"], got["shots"][2]["line"]), ("Tom", "Ten years passed"))
        self.assertEqual((got["shots"][3]["speaker"], got["shots"][3]["line"]), ("Lena", "I knew it."))
        self.assertIn("I knew it.", got["note"])
        self.assertAlmostEqual(sum(s["seconds"] for s in got["shots"]), 18, delta=2)

    def test_own_line_replaces_an_invented_one_and_speech_leaves_the_action(self):
        shots = [{"title": "a", "place": "p", "what": "Tom grabs Lena. 'I've been waiting for you, Lena,' he whispers.", "speaker": "Tom", "line": "'I had to hide our family's secret.'"}]
        plain = writer.tidy([dict(s) for s in shots], ["Lena", "Tom"], 4, [])[0]
        self.assertEqual((plain["what"], plain["line"]), ("Tom grabs Lena.", "I had to hide our family's secret."))
        self.assertEqual(writer._put_back(shots, "Tom says [1]", ["Lena", "Tom"], 1), [1])
        self.assertEqual((len(shots), shots[0]["line"]), (1, "[1]"))
        self.assertEqual(writer._unmask("She says [1].", ['"Hi."']), 'She says "Hi."')

    def test_own_script_is_kept_word_for_word(self):
        shots = writer.from_script("Maya [whisper]: Don't turn around.\nKai: Why?\nThe lights go out.")
        self.assertEqual([(s["speaker"], s["line"]) for s in shots], [("Maya", "Don't turn around."), ("Kai", "Why?"), ("", "")])
        self.assertEqual(shots[2]["what"], "The lights go out.")
        self.assertEqual(len(writer.from_script('Lena opens the door. She says "Hi." The end comes.')), 3)


class DirectorPlans(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.studio = MythicStudio(EngineConfig(data_dir=Path(self.tmp.name)))

    def tearDown(self):
        self.studio.close()
        self.tmp.cleanup()

    def plan(self, idea, **kw):
        b = self.studio.start_brief(idea, **kw)
        for _ in range(200):
            b = self.studio.brief(b["id"])
            if b["state"] != "working":
                return b
            time.sleep(0.02)
        self.fail("the plan never finished")

    def test_without_a_writer_the_own_words_become_an_episode_with_live_captions(self):
        with mock.patch.object(writer, "writer_model", return_value=None):
            b = self.plan("Maya: Don't turn around.\nKai: Why?")
        self.assertEqual((b["state"], b["kind"]), ("done", "drama"))
        res = self.studio.make_story({**b["plan"], "kind": "drama", "title": "Rooftop", "look": "Warm film"})
        ep = self.studio._decorate_episode(self.studio.db.get_drama_episode(res["episode_id"]))
        self.assertEqual([x["dialogue"] for x in ep["beats"]], ["Don't turn around.", "Why?"])
        proj = self.studio.get_project(res["project_id"])
        self.assertLess(proj["shots"][0]["width"], proj["shots"][0]["height"])
        self.assertEqual(len(json.loads(proj["shots"][0]["options_json"])["characters"]), 1)
        self.assertFalse(self.studio.db.list_jobs())  # a plan renders nothing
        ids = [s["id"] for s in proj["shots"]]
        self.studio.db.update_shot(ids[0], prompt='Maya speaks. Maya says "Run."')
        self.studio.db.order_shots(res["project_id"], ids[::-1])
        ep = self.studio._decorate_episode(self.studio.db.get_drama_episode(res["episode_id"]))
        self.assertEqual([x["dialogue"] for x in ep["beats"]], ["Why?", "Run."])

    def test_adult_models_are_never_behind_the_quality_buttons(self):
        rows = [{"model_id": n, "name": n, "architecture": "minimax-h3", "kind": "video", "blocker": None} for n in ("A_PinkCherry_v1", "h3_fl2va")]
        with mock.patch.object(self.studio, "model_choices", return_value=rows):
            self.assertEqual({q["model_id"] for q in self.studio.quality_choices()["video"]}, {"h3_fl2va"})

    def test_a_new_plan_replaces_the_old_one_and_a_film_needs_shots(self):
        with mock.patch.object(writer, "writer_model", return_value=None):
            old = self.studio.start_brief("a cat", kind="photo")
            new = self.plan("a dog runs", kind="clip")
        self.assertEqual(new["seconds"], 5)
        with self.assertRaises(KeyError):
            self.studio.brief(old["id"])
        with self.assertRaises(ValueError):
            self.studio.make_story({"kind": "film", "shots": []})


if __name__ == "__main__":
    unittest.main()
