"""Unit & API tests for Character Sheet, Location Sheet, and Scene Builder compilation."""

import unittest

from engine.sheets import compile_asset_sheet, compute_sheet_layout, list_sheet_presets


class TestAssetSheets(unittest.TestCase):
    def test_presets_available(self) -> None:
        presets = list_sheet_presets()
        self.assertEqual(len(presets["character_views"]), 8)
        self.assertEqual(len(presets["location_views"]), 6)
        self.assertIn("detail-7", presets["character_presets"])
        self.assertIn("set-3", presets["location_presets"])

    def test_character_sheet_auto_and_manual_size(self) -> None:
        auto = compile_asset_sheet(
            "character",
            "Cyberpunk courier in teal jacket",
            ["portrait", "left_portrait", "front", "left_side", "back", "hands", "footwear"],
            panel_height=1120,
            part_prompts={"hands": "fingerless leather gloves"},
        )
        self.assertEqual(auto["panel_count"], 7)
        self.assertEqual(auto["cols"], 4)
        self.assertEqual(auto["rows"], 2)
        self.assertGreater(auto["megapixels"], 1.0)
        self.assertIn("fingerless leather gloves", auto["prompt"])

        manual = compute_sheet_layout(
            ["front", "left_side", "back"],
            kind="character",
            size_mode="manual",
            manual_width=2816,
            manual_height=1280,
        )
        self.assertEqual(manual["width"], 2816)
        self.assertEqual(manual["height"], 1280)
        self.assertEqual(manual["megapixels"], 3.6)

    def test_location_and_scene_builder(self) -> None:
        loc = compile_asset_sheet(
            "location",
            "Rain-slicked rooftop market at dusk",
            ["establishing_wide", "mid_interior", "reverse_angle"],
        )
        self.assertEqual(loc["kind"], "location")
        self.assertEqual(loc["cols"], 3)
        self.assertIn("location environment reference sheet", loc["prompt"])
        self.assertNotIn("Reverse Angle", loc["prompt"])  # view names in the text get drawn as garbled labels

        scene = compile_asset_sheet(
            "scene",
            "Looking across the neon skyline",
            camera="close_up",
            lighting="Neon Rain",
            scene_mode="board-4",
            character_desc="Elena: dark coat",
            location_desc="Rooftop: wet concrete",
        )
        self.assertEqual(scene["panel_count"], 4)
        self.assertEqual(scene["width"], 1536)
        self.assertIn("Elena: dark coat", scene["prompt"])
        self.assertIn("Rooftop: wet concrete", scene["prompt"])


if __name__ == "__main__":
    unittest.main()
