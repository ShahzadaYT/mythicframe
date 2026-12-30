"""One face everywhere: scene photos, saved characters and the Quality setting, with a fake graphics card."""

from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.backends.base import GenerationResult
from engine.config import EngineConfig
from engine.prompt_compiler import compile_model_prompt
from engine.scenes import scene_prompt, still_prompt
from engine.server import MythicStudio

PHOTO = {"id": "best", "model_id": "photo", "steps": 50, "lora_paths": [], "accel_profile": "quality"}
GOOD = {"id": "good", "model_id": "video", "steps": 14, "lora_paths": [], "accel_profile": "quality"}


class Card:
    name, license, required_vram_mib = "torch_cuda", "Apache-2.0", 0

    def __init__(self):
        self.seen = []

    def generate(self, req, out_dir, progress_cb=None):
        self.seen.append(req)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{req.job_id}{'.png' if req.task == 't2i' else '.mp4'}"
        path.write_bytes(b"x")
        return GenerationResult(backend=self.name, media_path=path, contact_sheet_path=None, duration_sec=req.duration_sec, render_ms=1, provenance={})


class SceneTests(unittest.TestCase):
    def test_speech_and_sound_stay_out_of_the_photo(self):
        plain = 'Cinematic. Close-up. Subject: Maya (leather coat), tense expression. Maya says "Don\'t turn around, Kai. He knows.". Vertical framing'
        for text in (plain, compile_model_prompt(plain, model="minimax-h3")["compiled_prompt"]):
            still = still_prompt(text)
            self.assertIn("leather coat", still)
            for word in ("turn around", "says", "<d>", "soundscape", "[Shot", "He knows"):
                self.assertNotIn(word, still)
        self.assertIn("Image-2 is Kai", scene_prompt("A roof.", ["Maya", "Kai"]))
        self.assertTrue(scene_prompt("A roof.", ["Maya"], "qwen-image").startswith("A roof."))  # person first made it copy their photo
        self.assertIn("T-shirt", scene_prompt("Maya in a long coat and jeans.", ["Maya"], "qwen-image"))
        self.assertNotIn("T-shirt", scene_prompt("Maya in a blazer over a black top.", ["Maya"], "qwen-image"))
        self.assertIn("picture 2 is Kai", scene_prompt("A roof.", ["Maya", "Kai"], "qwen-image"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.studio = s = MythicStudio(EngineConfig(data_dir=Path(self.tmp.name), gate_mode="report"))
        self.addCleanup(s.close)
        self.card = Card()
        stack = lambda ref, *_: type("S", (), {  # noqa: E731
            "model_id": ref, "diffusion_path": f"{ref}.safetensors", "architecture": "sensenova" if ref == "photo" else "minimax-h3", "compatibility": "ok",
            "vae_path": None, "text_encoders": {}, "lora_paths": [], "audio_vae_path": None, "audio_encoder_path": None, "vision_encoder_path": None,
            "vocoder_path": None, "inference_preset": None, "to_dict": lambda self: {}})()
        self.wan = lambda ref, *_: (lambda st: (setattr(st, "architecture", "wan"), st)[1])(stack(ref))
        for target, value in (
            ("engine.server.resolve_stack_for_request", stack), ("engine.server.with_loras", lambda st, _l: st),
        ):
            p = unittest.mock.patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        s.quality_choices = lambda: {"video": [GOOD], "photo": [PHOTO]}
        s.registry.resolve = lambda _n: self.card
        s.pipeline.prepare_transition = lambda _s: None
        s._remember_pairing = lambda *_: None
        s._build_pairing_snapshot = lambda *_: {}
        s._jobs.put = lambda _j: None  # the test runs each job itself

    def test_a_wan_that_works_from_words_gets_no_start_photo(self):
        shot = lambda **more: self.studio.quick_create("A boat in a harbour.", task="t2v", duration_sec=1, model_name="video", quality="", photo_first="fast", **more)["job"]  # noqa: E731
        who = self.studio.db.create_persona("Ada", "ada", traits="woman, adult")
        with unittest.mock.patch("engine.server.wan_kind", return_value="text"), unittest.mock.patch("engine.server.resolve_stack_for_request", self.wan):
            self.run_jobs([shot()])
            self.assertEqual([(r.task, r.start_image) for r in self.card.seen], [("t2v", None)])
            with self.assertRaisesRegex(RuntimeError, "cannot keep a person's face"):
                self.studio._execute_job(shot(characters=[who["id"]])["id"])
        self.assertEqual(len(self.card.seen), 1)  # said before any photo was made

    def run_jobs(self, jobs):
        for j in jobs:
            self.studio._execute_job(j["id"])
            self.assertEqual(self.studio.db.get_job(j["id"])["state"], "done", self.studio.db.get_job(j["id"])["error"])

    def test_drama_keeps_one_face_and_animates_the_storyboard_photo(self):
        s = self.studio
        series = s.db.create_drama_series("Roof", genre="Thriller")
        maya = s.character_for("Maya", traits="black bob")
        self.assertEqual(s.character_for("maya")["id"], maya["id"])
        self.assertNotEqual(s.character_for("Maya", traits="red curls")["id"], maya["id"])
        s.db.add_drama_cast(series["id"], "Maya", visual_traits="black bob", persona_id=maya["id"])
        ep = s.create_drama_episode_from_script(series["id"], script="Maya [tense]: Run.\nMaya [cold]: Too late.")
        self.run_jobs(s.render_drama_episode(ep["id"], "scene-photo")["jobs"])
        self.assertEqual([r.task for r in self.card.seen], ["t2i"] * 3)  # one portrait, two scenes
        face = s.db.get_persona(maya["id"])["face_media"]
        self.assertEqual([r.reference_images for r in self.card.seen], [None, [face], [face]])
        beats = s._decorate_episode(s.db.get_drama_episode(ep["id"]))["beats"]
        self.assertTrue(all(b["photo_url"] and not b["media_url"] for b in beats))
        self.assertEqual(s.render_drama_episode(ep["id"], "scene-photo", missing_only=True)["queued_count"], 0)

        self.card.seen.clear()
        self.run_jobs(s.render_drama_episode(ep["id"])["jobs"])
        self.assertEqual([(r.task, r.steps, min(r.width, r.height)) for r in self.card.seen], [("i2v", 14, 576)] * 2)  # photos are reused
        self.assertIn("<d>[English] Run.</d>", self.card.seen[0].prompt)
        self.assertIn("<Picture 1>", self.card.seen[0].prompt)

    def test_a_tag_brings_the_character_and_plain_prompts_stay_plain(self):
        s = self.studio
        maya = s.character_for("Maya")
        self.run_jobs([s.quick_create("A cat on a chair", task="t2v", model_name="video")["job"]])
        self.assertEqual([r.task for r in self.card.seen], ["t2v"])
        self.card.seen.clear()
        self.run_jobs([s.quick_create("@Maya drinks coffee", task="t2v", model_name="video")["job"]])
        self.assertEqual([r.task for r in self.card.seen], ["t2i", "t2i", "i2v"])
        self.card.seen.clear()
        self.run_jobs([s.quick_create("@Maya on a beach", task="t2i", model_name="photo")["job"]])
        self.assertEqual(self.card.seen[0].reference_images, [s.db.get_persona(maya["id"])["face_media"]])

    def test_people_in_a_video_are_drawn_from_their_own_photo(self):
        face = Path(self.tmp.name) / "media" / "lena.png"
        face.parent.mkdir(parents=True, exist_ok=True)
        face.write_bytes(b"x")
        who = self.studio.db.create_persona("Lena", "")
        self.studio.db.update_persona(who["id"], face_media=str(face))
        self.studio._reference_model = lambda _w="": "ref2va.safetensors"
        self.run_jobs([self.studio.quick_create("@Lena waves.", characters=[who["id"]], quality="good")["job"]])
        clip, = self.card.seen  # no scene photo is made first
        self.assertEqual((clip.reference_images, clip.reference_model_path), ([str(face)], "ref2va.safetensors"))
        self.assertIn("<Subject 1> is Lena in <Picture 1>", clip.prompt)
        self.assertNotIn("@", clip.prompt)

    def test_photos_of_a_person_use_the_quick_setting(self):
        fast = {**PHOTO, "id": "fast", "steps": 8, "lora_paths": ["8step.safetensors"]}
        self.studio.quality_choices = lambda: {"video": [GOOD], "photo": [fast, PHOTO]}
        self.studio.character_for("Maya")
        for prompt, steps in (("@Maya on a beach", [50, 8]), ("A beach", [50])):  # the portrait itself is made with the best one
            self.card.seen.clear()
            self.run_jobs([self.studio.quick_create(prompt, task="t2i", model_name="photo", quality="best")["job"]])
            self.assertEqual([r.steps for r in self.card.seen], steps)

    def test_a_person_goes_into_an_existing_clip(self):
        clip = Path(self.tmp.name) / "phone.mp4"
        clip.write_bytes(b"clip")
        s = self.studio
        s._resolve_clip = lambda ref: (str(clip), 1080, 1920)
        s._reference_model, s._reference_speed, s._swap_lora = lambda *_: "ref2va.safetensors", lambda: ["ref2v_8step.safetensors"], lambda: "swap.safetensors"
        s.model_choices = lambda: [{"model_id": "h3", "architecture": "minimax-h3", "blocker": None}]
        lena, omar = s.character_for("Lena"), s.character_for("Omar")
        s.db.update_persona(lena["id"], traits="wavy red hair")
        make = lambda **kw: s.quick_create("the man in the black suit", **{"source_video": "x", "duration_sec": 9, "characters": [lena["id"]], **kw})  # noqa: E731
        for wrong in ({"characters": []}, {"characters": [lena["id"], omar["id"]]}, {"task": "i2v"}):
            with self.assertRaises(ValueError):
                make(**wrong)
        self.run_jobs([make(source_start=2)["job"]])
        req = self.card.seen[-1]
        self.assertEqual((req.source_video, req.source_start, req.steps, len(req.reference_images)), (str(clip), 2.0, 8, 1))
        self.assertEqual(req.lora_paths, ["ref2v_8step.safetensors", "swap.safetensors"])
        self.assertLess(req.width, req.height)
        self.assertLessEqual(req.duration_sec, 5.2)
        self.assertIn("Replace the man in the black suit in <Video 1> with the character in <Picture 1>, Lena: wavy red hair.", req.prompt)
        self.assertEqual(req.prompt.count("black suit"), 1)  # named twice, the old look comes back


class TestWritingInPhotos(unittest.TestCase):
    def test_writing_is_blank_unless_the_user_asks_for_it(self) -> None:
        from engine.scenes import lettering, scene_prompt, still_prompt
        self.assertIn("plain and blank", scene_prompt("She reads a book in the park", ["Nia"], "qwen-image"))
        self.assertEqual(lettering("She walks in the park"), "")  # naming signs here put signs into the picture
        sign = 'A cafe with a sign that says "OPEN" above the door'
        self.assertEqual(still_prompt(sign), sign)
        self.assertIn("spelled exactly", lettering(sign))
        self.assertNotIn("Hello", still_prompt('Lena says "Hello." She waves.'))
        self.assertNotIn("key", still_prompt('Night. Lena says in a warm, calm female voice "You kept the key.". Tall framing.'))  # a drama photo had the line painted on it
        self.assertNotIn("Wait", still_prompt('Omar whispers softly to Lena: "Wait." He turns.'))


if __name__ == "__main__":
    unittest.main()
