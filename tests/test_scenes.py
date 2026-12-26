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
        self.assertEqual([(r.task, r.steps, min(r.width, r.height)) for r in self.card.seen], [("i2v", 14, 720)] * 2)  # photos are reused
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


if __name__ == "__main__":
    unittest.main()
