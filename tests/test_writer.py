"""The Director's writer: rules, repair of what a small model loses, and the plan becoming a film or an episode. No model is called."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from engine import watcher, writer
from engine.config import EngineConfig
from engine.server import MythicStudio


class WriterRules(unittest.TestCase):
    def setUp(self) -> None:  # these rules are about the models on this PC, also while the real Tandemind runs
        off = mock.patch.object(writer, "tandemind_available", return_value=False)
        off.start()
        self.addCleanup(off.stop)

    def test_length_and_kind_come_from_the_words(self):
        for text, want in {"2 minute story": 120, "short movie, 90 seconds": 90, "one minute 30 seconds film": 90, "half a minute": 30, "she waits 5 minutes later": None, 'he says "give me 5 minutes"': None}.items():
            self.assertEqual(writer.read_length(text), want, text)
        for text, want in {
            "portrait of Omar": "photo", "2 minute story about a keeper": "film", "Maya opens the door, 8 seconds": "clip", "vertical episode with Maya": "drama",
            "girl walks in rain": None, 'In a kitchen. Lena: "You lied." Omar: "I had to."': "drama", "film noir look, a man smokes": None, "a movie poster": "photo",
        }.items():
            self.assertEqual(writer.read_kind(text, writer.read_length(text)), want, text)

    def test_reported_words_become_a_spoken_line(self):
        self.assertEqual(writer._aloud("Lena waits and says that she will go and find him."), 'Lena waits and says "I will go and find him."')
        self.assertEqual(writer._aloud("Tom says he is late for his train. He runs."), 'Tom says "I am late for my train." He runs.')
        for unclear in ("Lena waits. She looks up and says that he is late.", "Lena waits. Omar arrives and says he is late."):
            self.assertEqual(writer._aloud(unclear), unclear)
        self.assertEqual(writer._aloud('Tom says "she is late."'), 'Tom says "she is late."')

    def test_a_word_that_opens_a_sentence_is_not_a_person(self):
        said = ["With determination, Lena stands up.", "Returning to the table, Lena sits.", "Emily waves.", "Tom's hands shake."]
        self.assertEqual(writer._first_names(said, "Lena drinks with a cup of tea. " + " ".join(said)), ["Emily", "Tom"])

    def test_improve_never_loses_a_spoken_line_or_a_name(self):
        with mock.patch.object(writer, "_ask", return_value={"kind": "clip", "better": "Lena stands at the door and says [1]"}):
            self.assertEqual(writer.improve('Lena says "Hello."', ["Lena"], "m")["better"], 'Lena stands at the door and says "Hello."')
        with mock.patch.object(writer, "_ask", return_value={"kind": "clip", "better": "A woman stands at the door."}):
            got = writer.improve('Lena says "Hello."', ["Lena"], "m")
        self.assertEqual(got["better"], "")
        self.assertTrue(got["note"])

    def test_the_chosen_writer_is_used_while_ollama_has_it(self) -> None:
        with mock.patch.object(watcher, "eye", return_value=None), mock.patch.object(writer, "installed", return_value=["dolphin3:8b", "hermes3:8b"]):
            self.assertEqual([writer.writer_model(x) for x in ("dolphin3:8b", "gone:1b", None, "")], ["dolphin3:8b", "hermes3:8b", "hermes3:8b", "hermes3:8b"])

    def test_a_plan_starts_ollama_when_it_is_closed_but_looking_does_not(self) -> None:
        with mock.patch.object(watcher, "eye", return_value=None), mock.patch.object(writer, "installed", side_effect=[[], [], [], ["hermes3:8b"]]), mock.patch.object(writer.time, "sleep"), \
                mock.patch.object(writer.os.path, "isfile", return_value=True), mock.patch.object(writer.subprocess, "Popen") as started:
            self.assertIsNone(writer.writer_model())
            started.assert_not_called()
            self.assertEqual(writer.writer_model(wake=True), "hermes3:8b")
            started.assert_called_once()

    def test_unsloth_writes_while_the_card_has_room_and_ollama_does_when_it_is_busy(self) -> None:
        opened, ask = mock.MagicMock(), mock.Mock(return_value={"better": "x"})
        opened.return_value.__enter__.return_value = ask
        with mock.patch.object(watcher, "eye", return_value=("llama-server", Path("m.gguf"))) as eye, mock.patch.object(watcher, "_open_eye", opened), \
                mock.patch.object(writer, "ollama_model", return_value="hermes3:8b"), mock.patch.object(writer.urllib.request, "urlopen", side_effect=OSError) as ollama:
            self.assertEqual([writer.writer_model(x) for x in (None, writer.UNSLOTH, "hermes3:8b")], [writer.UNSLOTH, writer.UNSLOTH, "hermes3:8b"])
            with writer.desk(writer.UNSLOTH):
                for _ in range(2):
                    self.assertEqual(writer._ask(writer.UNSLOTH, "s", "u", {}, 9), {"better": "x"})
            opened.assert_called_once()  # one start for all questions, and closed after them
            opened.return_value.__exit__.assert_called_once()
            ollama.assert_not_called()
            opened.return_value.__enter__.side_effect = RuntimeError  # it does not start
            with writer.desk(writer.UNSLOTH), self.assertRaises(Exception):
                writer._ask(writer.UNSLOTH, "s", "u", {}, 9)
            ollama.assert_called()
            eye.return_value = None
            self.assertEqual(writer.writer_model(writer.UNSLOTH), "hermes3:8b")

    def test_improve_button_keeps_names_and_lines_and_a_photo_has_no_camera_move(self):
        def says(kind, idea, people, answer):
            with mock.patch.object(writer, "_ask", return_value={"better": answer}):
                return writer.improve_words(kind, idea, people, "m")
        self.assertEqual(says("photo", "having tea", ["Nia"], "Nia holds a cup. The camera slowly moves to the side."), "Nia holds a cup.")
        self.assertEqual(says("photo", "having tea", ["Nia"], "A woman holds a cup."), "")
        self.assertEqual(says("photo", 'a shop with a sign "BREAD"', [], "A small shop with a sign."), "")
        with mock.patch.object(writer, "_ask", return_value={"place": "A small kitchen", "clothes": "", "action": "Lena waves and says [1]", "light": "Morning light."}):
            self.assertEqual(writer.improve_words("clip", 'Lena says "Hello."', [], "m"), 'A small kitchen. Lena waves and says "Hello." Morning light.')
        self.assertEqual(says("clip", 'Lena says "Hello."', [], "Lena waves and says [1]"), 'Lena waves and says "Hello."')
        self.assertEqual(says("clip", 'Lena says "Hello."', [], "Lena waves."), "")
        with mock.patch.object(writer, "_ask", return_value={"events": ["Lena opens a drawer.", "She waves."]}):
            self.assertEqual(writer.improve_words("story", "Lena finds a letter. She shows it to Omar.", [], "m"), "Lena opens a drawer. She shows it to Omar.")
        self.assertEqual(says("lines", "tea\n\nrun", [], "Better."), "Better.\nBetter.")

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

    def test_a_short_story_can_move_to_another_place(self):
        with mock.patch.object(writer, "_ask", side_effect=StopIteration) as ask, self.assertRaises(StopIteration):
            writer.write_story("Lena finds a letter in the kitchen. She shows it to Omar. They burn it in the garden.", "drama", 30, [], "m")
        self.assertIn("exactly 2 scenes", ask.call_args[0][2])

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

    def test_an_agent_that_names_only_a_model_gets_tested_settings_and_keeps_its_look(self):
        rows = [
            {"model_id": "m1", "name": "h3_fl2va", "architecture": "minimax-h3", "kind": "video", "blocker": None},
            {"model_id": "m2", "name": "ltx-2.5", "architecture": "ltx", "kind": "video", "blocker": None},
        ]
        loras = {"look": "C:/l/film_look.safetensors", "speed": "C:/l/h3_fl2v_turbo_4step.safetensors"}
        def make(**args):
            res = self.studio.dispatch_tool("mf_create", {"prompt": "a dog runs on a beach", **args})
            shot = self.studio.db.get_shot(res["shot"]["id"])
            return shot, json.loads(shot["options_json"])
        with mock.patch.object(self.studio, "model_choices", return_value=rows), mock.patch.object(self.studio._jobs, "put"), \
             mock.patch.object(self.studio, "_check_loras", side_effect=lambda refs, model, task: (model, refs)), \
             mock.patch.object(self.studio.db, "list_models", return_value=[{"id": "l", "path": loras["speed"], "name": "s", "architecture": "lora"}]):
            shot, opts = make(model_name="h3_fl2va", lora_paths=[loras["look"]])
            self.assertEqual((shot["model_name"], shot["steps"], shot["height"]), ("m1", 14, 576))
            self.assertEqual((opts["accel_profile"], opts["lora_paths"]), ("quality", [loras["look"]]))
            shot, opts = make(model_name="H3_FL2VA", quality="preview", lora_paths=[loras["look"], loras["speed"]])
            self.assertEqual((shot["steps"], opts["lora_paths"]), (4, [loras["speed"], loras["look"]]))
            shot, opts = make(model_name="ltx-2.5")
            self.assertEqual((shot["model_name"], shot["height"], opts["accel_profile"]), ("m2", 576, "quality"))
            shot, opts = make(model_name="ltx-2.5", steps=8, accel_profile="fast")  # what is asked for stays
            self.assertEqual((shot["steps"], opts["accel_profile"]), (8, "fast"))
            shot, _ = make(task="t2i")
            self.assertEqual(shot["height"], 1080)

    def test_practice_tries_every_model_once_and_goes_on_where_it_stopped(self):
        rows = [
            {"model_id": "v", "name": "ltx-2.5", "architecture": "ltx", "kind": "video", "blocker": None, "adult_only": False},
            {"model_id": "p", "name": "z-image", "architecture": "z-image", "kind": "photo", "blocker": None, "adult_only": False},
            {"model_id": "x", "name": "broken", "architecture": "wan", "kind": "video", "blocker": "file not found", "adult_only": False},
            {"model_id": "a", "name": "PinkCherry", "architecture": "minimax-h3", "kind": "video", "blocker": None, "adult_only": True},
        ]
        loras = {"v": [{"path": "C:/l/film_look.safetensors", "name": "film_look", "purpose": "Look and style", "note": None, "adult_only": False}, {"path": "C:/l/x1.safetensors", "name": "x1", "purpose": "Other", "note": None, "adult_only": False}]}
        ask = lambda **a: self.studio.dispatch_tool("mf_create", {"task": "practice", **a})  # noqa: E731
        with mock.patch.object(self.studio, "model_choices", return_value=rows), mock.patch.object(self.studio, "lora_choices", return_value=loras), \
             mock.patch.object(self.studio, "_check_loras", side_effect=lambda refs, model, task: (model, refs)), mock.patch.object(self.studio._jobs, "put"):
            first = ask(count=3)
            self.assertEqual([j["model_name"] for j in first["jobs"]], ["ltx-2.5", "z-image", "ltx-2.5"])
            self.assertEqual((first["tried_before"], first["still_to_try"]), (0, 13))  # 7 small, 2 with the LoRA, 7 at full quality
            self.studio.db.cancel_job(first["jobs"][0]["id"])  # stopped by the user, so it is not known yet
            again = ask(count=8)
            self.assertEqual((again["tried_before"], len(again["jobs"]), again["jobs"][0]["model_name"]), (2, 8, "ltx-2.5"))
            self.assertIn({"quality": "preview", "duration_sec": 1, "lora_paths": ["C:/l/film_look.safetensors"]}, [j["settings"] for j in again["jobs"]])
            chosen = ask(lora_paths=["C:/l/x1.safetensors"])
            self.assertEqual(len(chosen["jobs"]), 2)
            with self.assertRaises(ValueError):
                ask(model_name="PinkCherry")

    def test_a_long_request_becomes_one_job_that_ends_with_the_joined_video(self):
        story = {"title": "Harbour", "people": [], "note": "", "shots": [{"what": f"scene {i}", "where": "a pier", "seconds": 5} for i in range(4)]}
        with mock.patch.object(writer, "writer_model", return_value="m") as chosen, mock.patch.object(writer, "write_story", return_value=story), \
             mock.patch.object(self.studio._jobs, "put"):
            job = self.studio.dispatch_tool("mf_create", {"prompt": "A boat comes home.", "duration_sec": 60, "style": "", "quality": "fast"})["job"]["id"]
            for _ in range(300):
                film = self.studio.dispatch_tool("mf_job", {"action": "get", "job_id": job})
                if film.get("project_id") or film["state"] != "running":
                    break
                time.sleep(0.02)
        self.assertEqual((film["state"], film["media_path"]), ("running", None))
        self.assertEqual(chosen.call_args.args[0], writer.TANDEMIND_LOCAL)  # written on this PC
        pid = film["project_id"]
        self.assertEqual(self.studio.db.get_project(pid)["auto_join"], "join")
        self.assertEqual({s["height"] for s in self.studio.db.get_project(pid)["shots"]}, {480})  # fast is 480p
        jobs = [j["id"] for j in self.studio.db.last_jobs(pid).values()]
        self.assertTrue(jobs)
        for j in jobs:
            self.studio.db.update_job(j, state="done")
        cut = Path(self.tmp.name) / "film.mp4"
        cut.write_bytes(b"x")
        with mock.patch.object(self.studio.db, "list_cuts", return_value=[{"cut_path": str(cut)}]):
            film = self.studio.dispatch_tool("mf_job", {"action": "wait", "job_id": job})
        self.assertEqual((film["state"], film["media_path"]), ("done", str(cut.resolve())))
        self.studio.db.update_job(jobs[0], state="queued")
        self.assertEqual(self.studio.dispatch_tool("mf_job", {"action": "cancel", "job_id": job})["state"], "cancelled")
        self.assertEqual(self.studio.db.get_job(jobs[0])["state"], "cancelled")
        self.assertEqual(self.studio.dispatch_tool("mf_job", {"action": "get", "job_id": "film_lost"})["state"], "failed")
        with self.assertRaises(ValueError):
            self.studio.dispatch_tool("mf_create", {"prompt": "x", "duration_sec": 60, "start_image": "x.png"})

    def test_clip_times_are_the_middle_of_what_this_pc_needed(self):
        project = self.studio.db.create_project("p", "")
        shot = self.studio.db.add_shot(project["id"], "s", "x")
        for ms in (30000, 90000, 40000):
            self.studio.db._conn.execute(
                "INSERT INTO takes (id, shot_id, project_id, backend, status, media_path, duration_sec, render_ms, seed, provenance_json, created_at) VALUES (?, ?, ?, 'x', 'done', 'a.mp4', 1.6, ?, 1, ?, ?)",
                (str(ms), shot["id"], project["id"], ms, json.dumps({"model_path": "m", "steps": 4}), ms))
        self.assertEqual(self.studio.db.clip_times("m"), [{"clip": 2, "steps": 4, "seconds": 40}])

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
