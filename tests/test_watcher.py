"""Reading a reference video, and a new story from what was seen. No model is called."""

import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from engine import watcher, writer
from engine.config import EngineConfig
from engine.server import MythicStudio, create_http_server

PEOPLE = [{"name": "Nora", "role": "keeper", "look": "older woman, grey braids, yellow raincoat"}, {"name": "Elias", "role": "nephew", "look": "young man, flat cap, green coat"}]
CARD = {"people": PEOPLE, "places": "harbour at dusk", "story": "She shows him the lamp.", "mood": "quiet", "camera": "slow", "style": "real life, muted", "seconds": 28.6}


def told(*people, idea="Nora waits. Elias comes."):
    return {"people": [dict(zip(("name", "from", "changed", "look"), p)) for p in people], "idea": idea}


class Reader(unittest.TestCase):
    def test_pictures_come_from_every_shot_and_from_the_gaps(self):
        at = watcher.pick_times(28.6, [22.6])
        self.assertTrue(12 <= len(at) <= 14)
        self.assertEqual(at, sorted(at))
        self.assertTrue(all(0 < t < 28.6 for t in at))
        many = watcher.pick_times(300, [float(i) for i in range(2, 300, 2)])
        self.assertEqual(len(many), watcher.PICTURES)
        self.assertGreater(many[-1], 290)

    def test_a_video_becomes_a_card_with_new_names(self):
        answers = [{"words": "Mira, come here."}, {
            "people": [{"who": "man", "role": "Boss", "look": "tall, grey suit."}, {"who": "woman", "role": "Guest", "look": "woman, red hat"}, {"who": "woman", "role": "Guest", "look": "blonde"}],
            "places": ["Office.", "Street"], "story": "They argue.", "mood": "tense", "camera": "close", "style": "real life"}]
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest", str(clip)], check=True)
            with mock.patch.object(watcher, "ready"), mock.patch.object(watcher, "_sees"), mock.patch.object(writer, "_ask", side_effect=answers) as ask:
                card = watcher.read(str(clip), {"elias"})
        self.assertEqual([p["name"] for p in card["people"]], ["Jonas", "Nora", "Tessa"])  # Mira is said in the video, Elias is saved
        self.assertEqual((card["places"], card["people"][0]["look"], card["said"]), ("Office; Street", "man, tall, grey suit", "Mira, come here."))
        self.assertEqual(ask.call_args_list[0].kwargs["files"][0][:4], b"RIFF")
        self.assertTrue(all(f[:2] == b"\xff\xd8" for f in ask.call_args_list[1].kwargs["files"]))
        self.assertIn("Mira, come here.", ask.call_args_list[1].args[2])

    def test_a_blind_or_missing_model_or_a_full_memory_says_so(self):
        with mock.patch.object(writer, "_ask", return_value={"colour": "none"}), self.assertRaisesRegex(RuntimeError, "cannot see"):
            watcher._sees()
        with mock.patch.object(writer, "installed", return_value=["hermes3:8b"]), self.assertRaisesRegex(RuntimeError, "ollama pull"):
            watcher.ready()
        with mock.patch.object(writer, "installed", return_value=[watcher.MODEL]), mock.patch.object(watcher.config, "_probe_system_ram", return_value={"ram_avail_gb": 3.0}), self.assertRaisesRegex(RuntimeError, "3 GB is free"):
            watcher.ready()


class NewStory(unittest.TestCase):
    def retell(self, answer, wish="", saved=(), taken=()):
        with mock.patch.object(writer, "_ask", return_value=answer):
            return watcher.retell(CARD, wish, list(saved), set(taken), "m")

    def test_looks_on_the_card_stay_unless_the_wish_changes_them(self):
        got = self.retell(told(("Nora", 1, False, "a woman"), ("Elias", 2, True, "young man, desert scarf")), "Elias lives in the desert")
        self.assertEqual([p["look"] for p in got["cast"]], ["older woman, grey braids, yellow raincoat", "young man, desert scarf"])

    def test_a_new_person_never_takes_the_name_of_a_saved_one(self):
        got = self.retell(told(("Sam", 0, True, "a boy"), idea="Sam runs. Sam's dog barks."), taken={"sam"})
        self.assertEqual(got["cast"][0]["name"], "Elias")
        self.assertEqual(got["idea"], "Elias runs. Elias's dog barks.")
        self.assertEqual(self.retell(told(("Sam", 0, True, "a boy"), idea="Sam runs."), "about Sam", taken={"sam"})["cast"][0]["name"], "Sam")
        self.assertEqual(self.retell(told(("Lena", 0, False, "x"), ("Nora", 1, False, "y")), saved=["Lena"])["cast"], [{"name": "Nora", "look": PEOPLE[0]["look"]}])

    def test_the_plan_keeps_the_looks(self):
        plan = {"title": "T", "people": [{"name": "Nora", "look": "blonde"}], "places": [], "scenes": [{"place": "p", "what_happens": "w"}]}
        shots = {"shots": [{"title": "t", "place": "p", "what_happens": "Nora waves", "speaker": "", "line": ""}] * 2}
        with mock.patch.object(writer, "_ask", side_effect=[plan, shots]):
            got = writer.write_story("Nora waves.", "film", 9, [], "m", cast=[{"name": p["name"], "look": p["look"]} for p in PEOPLE])
        self.assertEqual([(p["name"], p["look"]) for p in got["people"]], [(p["name"], p["look"]) for p in PEOPLE])


class Studio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.studio = MythicStudio(EngineConfig(data_dir=Path(self.tmp.name)))

    def tearDown(self):
        self.studio.close()
        self.tmp.cleanup()

    def wait(self, look, got):
        for _ in range(200):
            got = look(got["id"])
            if got["state"] != "working":
                return got
            time.sleep(0.02)
        self.fail("never finished")

    def test_after_a_restart_the_page_is_told(self):
        httpd = create_http_server(self.studio, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        for kind in ("watch", "brief"):
            with self.assertRaises(urllib.error.HTTPError) as got:
                urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/api/director/{kind}/gone")
            self.assertEqual(got.exception.code, 404)
            self.assertIn(b"replaced", got.exception.read())  # the word the page looks for
            got.exception.close()

    def test_watch_gives_a_card_or_the_reason(self):
        with mock.patch.object(self.studio, "_resolve_clip", return_value=("a.mp4", 9, 16)):
            with mock.patch.object(watcher, "read", return_value=dict(CARD)):
                self.assertTrue(self.wait(self.studio.seen, self.studio.watch("a.mp4"))["card"]["tall"])
            with mock.patch.object(watcher, "read", side_effect=RuntimeError("Close other big programs")):
                self.assertEqual(self.wait(self.studio.seen, self.studio.watch("a.mp4"))["error"], "Close other big programs")
        with self.assertRaises(ValueError):
            self.studio.watch("C:/no/such.mp4")

    def test_a_card_needs_no_words_and_makes_a_film_as_long_as_the_video(self):
        story = {"title": "T", "people": [], "shots": [], "note": ""}
        with mock.patch.object(writer, "writer_model", return_value="m"), mock.patch.object(watcher, "retell", return_value={"idea": "New.", "cast": PEOPLE}), mock.patch.object(writer, "write_story", return_value=story) as wrote:
            b = self.wait(self.studio.brief, self.studio.start_brief("", card=CARD))
        self.assertEqual((b["state"], b["kind"], b["seconds"]), ("done", "film", 28.6))
        self.assertEqual((wrote.call_args.args[0], wrote.call_args.args[-1]), ("New.", PEOPLE))
        with self.assertRaises(ValueError):
            self.studio.start_brief("", kind="photo", card=CARD)
        with self.assertRaises(ValueError):
            self.studio.start_brief("")


if __name__ == "__main__":
    unittest.main()
