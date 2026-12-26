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
        shots = build_instagram_shot_prompts(who, ideas=["Reading on a train, red coat. ", " ", "Cooking pasta"], lighting="Soft lamp")
        self.assertEqual(len(shots), 2)
        self.assertIn("Reading on a train, red coat. Lighting: Soft lamp.", shots[0]["prompt"])
        self.assertIn("explicitly clothed", shots[0]["prompt"])
        self.assertNotIn("blazer", shots[0]["prompt"])
        for bad in ([" "], ["x"] * 13):
            with self.assertRaises(ValueError):
                build_instagram_shot_prompts(who, ideas=bad)

    def test_reasons_and_renamed_z_image(self) -> None:
        self.assertEqual(plain_blocker("z-image", None), (None, False))
        self.assertEqual(plain_blocker("h3_ref2va", H3_REFERENCE_BLOCKER), (H3_REFERENCE_BLOCKER, True))
        self.assertTrue(plain_blocker("minimax_h3_latent_upscaler_2d", "x")[1])
        self.assertIn("Krea 2", plain_blocker("some_30Krea2", "x")[0])
        keys = ["model.diffusion_model.cap_embedder.0.weight", "model.diffusion_model.x_pad_token"]
        self.assertEqual(_classify_tensor_keys(keys, {}, "somebodys_V3"), "z-image")


if __name__ == "__main__":
    unittest.main()
