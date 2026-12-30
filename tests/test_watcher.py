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

try:
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("needs Pillow")

from engine import finder, watcher, writer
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

    def test_a_picture_gives_people_and_a_face_is_kept_only_when_asked_and_adult(self):
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp)))
            url = "/media/references/shots/0123456789ab/0.jpg"
            shot = studio.config.media_dir / url[len("/media/"):]
            shot.parent.mkdir(parents=True)
            shot.write_bytes(b"jpg")
            one = lambda who: [{"who": who, "role": "Host", "look": "30, dark hair, cream dress."}]  # noqa: E731
            with mock.patch.object(watcher, "eye", return_value=None), mock.patch.object(watcher, "ready"), mock.patch.object(watcher, "_sees"), \
                    mock.patch.object(writer, "_ask", side_effect=lambda *a, **k: {"people": seen}):
                seen = one("woman")
                self.assertEqual(studio.people_from_picture(url, ["Nora"])["people"], [{"name": "Mira", "role": "Host", "look": "woman, 30, dark hair, cream dress"}])
                self.assertEqual(studio.db.list_personas(), [])
                saved = studio.people_from_picture(url, [], True)["persona"]
                self.assertEqual(Path(studio.db.get_persona(saved["id"])["face_media"]).read_bytes(), b"jpg")
                for seen, why in ((one("girl"), "adult"), (one("man") * 2, "more than one"), ([], "Nobody")):
                    with self.assertRaisesRegex(ValueError, why):
                        studio.people_from_picture(url, [], True)
                with self.assertRaisesRegex(ValueError, "gone"):
                    studio.people_from_picture("/media/references/shots/0123456789ab/../../x.jpg", [])
                self.assertEqual(len(studio.db.list_personas()), 1)
            studio.close()

    def test_a_man_beside_a_woman_gets_a_mans_name(self):
        (him,) = watcher._named([{"who": "man", "role": "Boss", "look": "55, grey hair, looking toward the woman"}], set())
        self.assertIn(him["name"], watcher.MEN)

    def test_a_photo_and_a_video_become_reference_pictures(self):
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp)))
            up = studio.config.media_dir / "swaps" / "uploads"
            up.mkdir(parents=True)
            turned = Image.Exif()
            turned[0x0112] = 6  # a phone photo, stored on its side
            Image.new("RGB", (2000, 1000), "red").save(up / "a.jpg", exif=turned)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:d=3", str(up / "b.mp4")], check=True)
            (url,) = studio.reference_pictures("/media/swaps/uploads/a.jpg")["pictures"]
            with Image.open(studio._reference_file(url)) as im:
                self.assertEqual(im.size, (540, 1080))
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:d=2,tpad=stop_duration=2:color=black", str(up / "fade.mp4")], check=True)
            whole, fade = (len(studio.reference_pictures(f"/media/swaps/uploads/{n}.mp4")["pictures"]) for n in ("b", "fade"))
            self.assertTrue(10 <= whole <= 12, whole)
            self.assertTrue(4 <= fade <= 7, fade)  # nothing from the black half
            (up / "c.png").write_bytes(b"no photo")
            for name in ("c.png", "c.txt"):
                with self.assertRaises(ValueError):
                    studio.reference_pictures(f"/media/swaps/uploads/{name}")
            with mock.patch.object(watcher, "eye", return_value=None), mock.patch.object(watcher, "ready"), mock.patch.object(watcher, "_sees"), \
                    mock.patch.object(writer, "tandemind_available", return_value=False), mock.patch.object(writer, "_ask", return_value={"place": "a red hall, warm light.", "look": "real life"}):
                self.assertEqual(watcher.place_in(studio._reference_file(url).read_bytes()), {"place": "a red hall, warm light", "look": "real life"})
            studio.close()

    def test_a_video_becomes_a_card_with_new_names(self):
        answers = [{"words": "Mira, come here."}, {
            "people": [{"who": "man", "role": "Boss", "look": "tall, grey suit."}, {"who": "woman", "role": "Guest", "look": "woman, red hat"}, {"who": "woman", "role": "Guest", "look": "blonde"}],
            "places": ["Office.", "Street"], "story": "They argue.", "mood": "tense", "camera": "close", "style": "real life"}]
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest", str(clip)], check=True)
            with mock.patch.object(watcher, "eye", return_value=None), mock.patch.object(watcher, "ready"), mock.patch.object(watcher, "_sees"), mock.patch.object(writer, "_ask", side_effect=answers) as ask:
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


class GraphicsCard(unittest.TestCase):
    SEEN = {"people": [{"who": "man", "role": "Boss", "look": "man, grey suit"}], "places": ["Office"], "story": "He waits.", "mood": "tense", "camera": "close", "style": "real life"}

    def read(self, words, opened, **patches):
        with mock.patch.object(watcher, "eye", return_value=("llama-server", Path("m.gguf"))), mock.patch.object(watcher, "_open_eye", opened), mock.patch.object(watcher, "_sees"), \
                mock.patch.object(watcher, "probe_video", return_value={"duration_sec": 5.0, "has_audio": True}), mock.patch.object(watcher, "_cuts", return_value=[]), \
                mock.patch.object(watcher, "_picture", return_value=b"p"), mock.patch.object(watcher, "_sound", return_value=[b"RIFF"]), mock.patch.object(watcher, "ready", **patches), \
                mock.patch.object(writer, "_ask", side_effect=[{"words": "Hi."}, self.SEEN] if words is None else [self.SEEN]) as slow:
            return watcher.read("a.mp4", set(), words=words), slow

    def test_it_looks_with_the_card_and_uses_known_words(self):
        eye = mock.Mock(return_value=self.SEEN)
        opened = mock.MagicMock()
        opened.return_value.__enter__.return_value = eye
        opened.return_value.__exit__.return_value = False
        card, slow = self.read("Captions here.", opened)
        self.assertEqual((card["said"], card["places"], slow.call_count), ("Captions here.", "Office", 0))
        self.assertIn("Captions here.", eye.call_args.args[2])
        card, slow = self.read(None, opened)
        self.assertEqual((card["said"], slow.call_count), ("Hi.", 1))  # the other model listens
        card, slow = self.read(None, opened, side_effect=RuntimeError("no Ollama"))
        self.assertIn("not heard", eye.call_args.args[2])

    def test_a_card_that_filled_up_falls_back(self):
        card, slow = self.read("x", mock.Mock(side_effect=RuntimeError("did not start")))
        self.assertEqual((card["places"], slow.call_count), ("Office", 1))


class Finder(unittest.TestCase):
    def test_search_keeps_finished_short_videos(self):
        rows = b'{"id":"a","title":"A","duration":90}\n{"id":"b","title":"B","duration":900}\n{"id":"c","title":"C","duration":null,"live_status":"is_live"}\n'
        with mock.patch.object(finder, "_yt", return_value=subprocess.CompletedProcess([], 0, rows, b"")):
            self.assertEqual([v["url"] for v in finder.search("rain")], ["https://www.youtube.com/watch?v=a"])
        with self.assertRaises(ValueError):
            finder.search(" ")

    def test_captions_are_in_the_spoken_language(self):
        auto = {"en-orig": [1], "de": [1]}
        self.assertEqual(finder.caption_track({"language": "en", "automatic_captions": auto}), "en-orig")
        self.assertEqual(finder.caption_track({"language": "en-US", "subtitles": {"de": [1], "en": [1]}, "automatic_captions": auto}), "en")
        self.assertIsNone(finder.caption_track({"language": "fr", "automatic_captions": auto}))
        self.assertEqual(finder.caption_words({"events": [{"segs": [{"utf8": "a "}, {"utf8": "b"}]}, {}, {"segs": [{"utf8": "\n"}]}, {"segs": [{"utf8": "c"}]}]}), "a b c")

    def test_only_web_links_of_known_sites(self):
        with self.assertRaises(ValueError):
            finder.fetch("file:///C:/x", Path("."))
        with mock.patch.object(finder, "_yt", return_value=subprocess.CompletedProcess([], 1, b"", b"ERROR: Unsupported URL")) as yt, self.assertRaisesRegex(RuntimeError, "Unsupported"):
            finder.fetch("http://192.168.1.1/a.mp4", Path("."))
        self.assertIn("default,-generic", yt.call_args.args)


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

    def test_an_agent_searches_watches_a_link_and_plans(self):
        ask = lambda **k: self.studio.dispatch_tool("mf_reference", k)  # noqa: E731
        with self.assertRaisesRegex(ValueError, "first"):
            ask(action="wait")
        with self.assertRaisesRegex(ValueError, "first"):
            ask(action="plan", wish="a desert")
        got = {"path": "x.mp4", "title": "Harbour", "words": "Hello."}
        with mock.patch.object(finder, "fetch", return_value=got) as fetch, mock.patch.object(self.studio, "_resolve_clip", return_value=("x.mp4", 9, 16)), mock.patch.object(watcher, "read", return_value=dict(CARD)) as read:
            seen = ask(action="watch", video="https://youtu.be/abc")
        self.assertEqual((seen["state"], seen["name"], seen["card"]["tall"]), ("done", "Harbour", True))
        self.assertEqual((fetch.call_args.args[0], read.call_args.args[-1]), ("https://youtu.be/abc", "Hello."))
        self.assertIsNone(self.studio.db.get_setting("director_sent")["brief"])
        self.studio._seen = {}  # the app was restarted
        story = {"title": "T", "people": [], "shots": [], "note": ""}
        with mock.patch.object(writer, "writer_model", return_value="m"), mock.patch.object(watcher, "retell", return_value={"idea": "New.", "cast": PEOPLE}), mock.patch.object(writer, "write_story", return_value=story):
            self.assertEqual(ask(action="plan", wish="in a desert")["plan"]["title"], "T")
        sent = self.studio.db.get_setting("director_sent")
        self.assertEqual((sent["seen"]["name"], sent["brief"]["state"], sent["brief"]["idea"]), ("Harbour", "done", "in a desert"))

    def test_a_link_that_fails_says_why(self):
        with mock.patch.object(finder, "fetch", side_effect=RuntimeError("Private video")):
            self.assertEqual(self.studio.dispatch_tool("mf_reference", {"action": "watch", "video": "https://youtu.be/abc"}), {"state": "failed", "error": "Private video"})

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
