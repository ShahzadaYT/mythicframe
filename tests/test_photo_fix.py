"""Enlarging a photo in three ways: sizes, the fallback, and that a render waits its turn."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from engine.config import EngineConfig
from engine.server import MythicStudio

if importlib.util.find_spec("PIL"):
    from PIL import Image

    from engine import photo_fix


@unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow")
class TestPhotoFix(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(photo_fix.target_size(960, 512, False), (1920, 1024))
        self.assertEqual(photo_fix.target_size(3000, 2000, False), (3840, 2560))
        self.assertEqual(photo_fix.target_size(640, 352, True), (1280, 704))
        self.assertEqual(photo_fix.target_size(4000, 3000, True), (1920, 1440))  # a large blurry photo is made smaller first
        with self.assertRaises(ValueError):
            photo_fix.target_size(3840, 2160, False)

    def test_the_tool_is_found_beside_a_known_models_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "ComfyUI" / "models"
            tool, python = Path(tmp) / "ComfyUI/custom_nodes/seedvr2_videoupscaler/inference_cli.py", Path(tmp) / "python_embeded/python.exe"
            self.assertIsNone(photo_fix.repair_tool([models]))
            for f in (tool, python):
                f.parent.mkdir(parents=True)
                f.touch()
            self.assertEqual(photo_fix.repair_tool([Path("Z:/not-there"), models]), (python, tool))

    def test_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            try:
                src = Path(tmp) / "photo.png"
                Image.new("RGB", (64, 48), "red").save(src)
                before = src.read_bytes()
                plain = lambda s, d, w, h: Image.open(s).resize((w, h)).save(d)  # noqa: E731
                with patch("engine.server.hires_upscale_media", side_effect=plain):
                    res = studio.run_edit_room_operation(str(src), "photo_natural")
                    self.assertEqual((Image.open(res["output_path"]).size, res["label"], res["is_image"]), ((128, 96), "Enlarged", True))
                    # no model files here: the photo is enlarged the usual way, the label says so, and the card is free again
                    res = studio.run_edit_room_operation(str(src), "photo_repair")
                    self.assertIn("not on this PC", res["not_done"])
                    self.assertIn("did not work", res["label"])
                    self.assertTrue(Path(res["output_path"]).is_file())
                    self.assertIsNone(studio.vram._holder)
                    studio.vram.acquire_gpu("a-render", 0)
                    with self.assertRaisesRegex(RuntimeError, "making something"):
                        studio.run_edit_room_operation(str(src), "photo_cartoon")
                    self.assertEqual(studio.vram._holder, "a-render")
                    studio.vram.release_gpu("a-render")
                self.assertEqual(src.read_bytes(), before)
                self.assertFalse(list((studio.config.media_dir / "edits").glob("*_in.png")))
                (Path(tmp) / "no.png").write_text("text")
                with self.assertRaisesRegex(ValueError, "not a photo"):
                    studio.run_edit_room_operation(str(Path(tmp) / "no.png"), "photo_natural")
            finally:
                studio.close()


if __name__ == "__main__":
    unittest.main()
