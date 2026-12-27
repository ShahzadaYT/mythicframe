"""Social Creator: the photo model you pick is used, remembered, and never stuck on a file that is gone."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from engine.config import EngineConfig
from engine.creator import build_instagram_shot_prompts
from engine.models import _classify_tensor_keys
from engine.pipeline import H3_REFERENCE_BLOCKER, plain_blocker
from engine.server import MythicStudio


class TestCreatorModel(unittest.TestCase):
    def test_picked_model_is_remembered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            try:
                have = [{"model_id": "q", "name": "qwen-image", "architecture": "qwen-image"}, {"model_id": "x", "name": "Real_Lightning", "architecture": "sdxl"}]
                with mock.patch.object(studio, "model_choices", return_value=have):
                    self.assertEqual(studio._creator_model(None, 0), (None, 12))
                    self.assertEqual(studio._creator_model("q", 0), ("q", 12))
                    self.assertEqual(studio._creator_model(None, 0), ("q", 12))  # the 30 days and Autopilot
                    self.assertEqual(studio._creator_model("x", 0), ("x", 8))
                    self.assertEqual(studio._creator_model("auto", 0), (None, 12))
                    studio._creator_model("q", 0)
                with mock.patch.object(studio, "model_choices", return_value=[]):
                    self.assertEqual(studio._creator_model(None, 0), (None, 12))
            finally:
                studio.close()

    def test_own_photos_keep_the_words_and_add_nothing_else(self) -> None:
        who = {"name": "Nia", "age": 27, "wardrobe": ["Beige blazer"], "rooms": ["Art gallery"]}
        shots = build_instagram_shot_prompts(who, ideas=["Reading on a train, red coat. ", " ", "Mirror selfie"], note="Soft lamp light")
        self.assertEqual(len(shots), 2)
        self.assertIn("Reading on a train, red coat. Soft lamp light.", shots[0]["prompt"])
        self.assertIn("explicitly clothed", shots[0]["prompt"])
        self.assertNotIn("blazer", shots[0]["prompt"])
        self.assertIn("screen not visible", shots[1]["prompt"])
        self.assertNotIn("holding a phone", shots[0]["prompt"])
        studio = build_instagram_shot_prompts(who, ideas=["Standing on a red box"], style="studio")[0]["prompt"]
        self.assertTrue("no studio light" not in studio and "phone" not in studio and "explicitly clothed" in studio)
        for bad in ([" "], ["x"] * 13):
            with self.assertRaises(ValueError):
                build_instagram_shot_prompts(who, ideas=bad)

    def test_planned_details_reach_the_photo_and_a_day_can_be_changed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            try:
                prof = studio.db.create_creator_profile("Nia", age=27)
                post = {"what": "Walking a dog", "place": "a wet garden path", "outfit": "yellow raincoat", "light": "grey day", "face": "", "how": "full length", "caption": "Rain again"}
                with mock.patch.object(studio, "enqueue_shot", side_effect=lambda *a, **k: {"id": None}):
                    item = studio.generate_creator_pack(prof["id"], posts=[post, {"what": " "}])["items"]
                self.assertEqual((len(item), item[0]["caption"]), (1, "Rain again"))
                for words in ("Walking a dog. Place: a wet garden path. Wearing yellow raincoat. Light: grey day. Taken as: full length",):
                    self.assertIn(words, item[0]["prompt"])
                days = studio.generate_creator_month(prof["id"], posts=[post])["items"]
                self.assertEqual((len(days), days[0]["location"], days[0]["caption"]), (30, "a wet garden path", "Rain again"))
                self.assertNotEqual(days[1]["location"], "a wet garden path")
                day = studio.change_creator_day(days[0]["id"], {"location": "a bridge", "caption": "Hello"})
                self.assertTrue("Place: a bridge" in day["prompt"] and "Walking a dog" in day["prompt"] and day["caption"] == "Hello")
                with self.assertRaises(ValueError):
                    studio.change_creator_day(days[0]["id"], {"scene": " "})
                tall = next(d for d in days if "9:16" in d["format"])
                for day, shape in ((tall, "story-9x16"), (days[0], "")):
                    with mock.patch.object(studio.db, "add_shot", side_effect=RuntimeError("stop")) as shot, self.assertRaises(RuntimeError):
                        studio.queue_creator_calendar_day(day["id"])
                    if shape:
                        self.assertGreater(shot.call_args.kwargs["height"], 1.7 * shot.call_args.kwargs["width"])
            finally:
                studio.close()

    def test_reasons_and_renamed_z_image(self) -> None:
        self.assertEqual(plain_blocker("z-image", None), (None, False))
        self.assertEqual(plain_blocker("h3_ref2va", H3_REFERENCE_BLOCKER), (H3_REFERENCE_BLOCKER, True))
        self.assertTrue(plain_blocker("minimax_h3_latent_upscaler_2d", "x")[1])
        self.assertIn("Krea 2", plain_blocker("some_30Krea2", "x")[0])
        keys = ["model.diffusion_model.cap_embedder.0.weight", "model.diffusion_model.x_pad_token"]
        self.assertEqual(_classify_tensor_keys(keys, {}, "somebodys_V3"), "z-image")


if __name__ == "__main__":
    unittest.main()
