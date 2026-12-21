"""Unit tests for 4-step Persona & LoRA Dataset builder and .zip export."""

from pathlib import Path
import tempfile
import unittest
import zipfile

from engine.datasets import (
    build_body_prompt,
    build_dataset_prompts,
    build_face_prompt,
    export_dataset_zip,
    list_dataset_packs,
)


class TestPersonaDatasets(unittest.TestCase):
    def test_packs_and_prompts(self) -> None:
        info = list_dataset_packs()
        self.assertEqual(len(info["packs"]), 3)
        face = build_face_prompt("Maya", "ohwx_maya", "dark curly hair", "small scar on brow")
        self.assertIn("ohwx_maya", face)
        self.assertIn("small scar on brow", face)

        body = build_body_prompt("Maya", "ohwx_maya", "dark curly hair", "Athletic", "cropped jacket")
        self.assertIn("Athletic", body)
        self.assertIn("cropped jacket", body)

        persona = {
            "name": "Maya",
            "trigger_word": "ohwx_maya",
            "traits": "dark curly hair",
            "marks": "small brow scar",
            "body_preset": "Athletic",
            "wardrobe": "cropped jacket",
        }
        items = build_dataset_prompts(persona, pack_id="starter-4", custom_scenes=["rainy train platform"])
        self.assertEqual(len(items), 5)
        self.assertTrue(all(it["caption"].startswith("ohwx_maya,") for it in items))

    def test_export_zip_contains_images_captions_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p1 = tdir / "a.png"
            p2 = tdir / "b.png"
            p1.write_bytes(b"\x89PNG\r\n\x1a\n1")
            p2.write_bytes(b"\x89PNG\r\n\x1a\n2")

            out_zip = tdir / "dataset.zip"
            res = export_dataset_zip(
                {"name": "Maya", "trigger_word": "ohwx_maya"},
                [
                    {"label": "Cafe", "caption": "ohwx_maya, cafe", "media_path": str(p1), "kept": 1},
                    {"label": "Street", "caption": "ohwx_maya, street", "media_path": str(p2), "kept": 0},
                ],
                out_zip,
            )
            self.assertEqual(res["image_count"], 1)
            self.assertEqual(res["caption_count"], 1)
            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("001_ohwx_maya.png", names)
                self.assertIn("001_ohwx_maya.txt", names)
                self.assertIn("metadata.json", names)


if __name__ == "__main__":
    unittest.main()
