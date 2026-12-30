"""Finished size: drawn at the size of its quality, saved at the size that was picked."""

import importlib.util
import json
import unittest
from pathlib import Path

from engine.backends.base import GenerationRequest
from engine.backends.torch_cuda import VRAM_PROFILES, _add_detail, video_size_plan
from tests.test_scenes import GOOD, SceneTests


class FinishedSizeTests(unittest.TestCase):
    setUp, run_jobs = SceneTests.setUp, SceneTests.run_jobs

    def made(self, prompt="A cat on a chair", **kw):
        self.card.seen.clear()
        job = self.studio.quick_create(prompt, model_name="photo" if kw.get("task") == "t2i" else "video", **kw)["job"]
        self.run_jobs([job])
        return self.card.seen[-1]

    def test_a_clip_is_drawn_small_and_saved_large(self):
        self.studio.quality_choices = lambda: {"video": [GOOD, {**GOOD, "id": "preview", "steps": 4}, {**GOOD, "id": "best"}], "photo": []}
        for quality, finish, drawn, saved in (
            ("preview", "1440p", 480, (2560, 1440)), ("good", "1440p", 576, (2560, 1440)), ("good", "720p", 576, (1280, 720)),
            ("best", "1080p", 704, (1920, 1080)), ("best", "720p", 704, (1280, 720)),
        ):
            req = self.made(quality=quality, finish=finish)
            plan = video_size_plan(req, "minimax-h3", req.accel_profile, VRAM_PROFILES["16gb-rtx4080"])
            self.assertAlmostEqual(min(plan["gen_width"], plan["gen_height"]), drawn, delta=32, msg=(quality, finish, plan))
            self.assertEqual((plan["target_width"], plan["target_height"], plan["upscale_needed"]), (*saved, True))
        self.assertIsNone(self.made(quality="good").finish_size)
        self.assertEqual(self.made(quality="good", finish="1080p", aspect="9:16").finish_size, (1080, 1920))

    def test_photos_go_up_to_4k_and_videos_do_not(self):
        req = self.made(task="t2i", quality="best", finish="4K", aspect="16:9")
        self.assertEqual((req.width, req.height), (3840, 2160))
        for finish in ("2160p", "huge"):
            with self.assertRaisesRegex(ValueError, "Finished size must be"):
                self.studio.quick_create("A cat", finish=finish)

    def test_more_detail_goes_with_the_size_for_videos_only(self):
        self.studio._detail_files = lambda: ("model", "decoder")
        req = self.made(quality="good", finish="1080p+detail")
        self.assertEqual((req.finish_size, req.detail_files), ((1920, 1080), ("model", "decoder")))
        self.assertIsNone(self.made(quality="good", finish="1080p").detail_files)
        photo = self.made(task="t2i", quality="best", finish="4k+detail", aspect="16:9")
        self.assertEqual((photo.width, photo.height, photo.detail_files), (3840, 2160, None))
        with self.assertRaisesRegex(ValueError, "only .detail"):
            self.studio.quick_create("A cat", finish="1080p+magic")

    def test_the_detail_files_are_found_in_any_model_folder(self):
        self.assertEqual(self.studio._detail_files(), ("", ""))
        more = Path(self.tmp.name) / "more"
        self.studio.db.set_setting("model_folders", [str(more)])
        files = [more / "diffusion_models" / "x" / "relayvsr_x4_int8.safetensors", more / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"]
        for f in files:
            f.parent.mkdir(parents=True)
            f.touch()
        self.assertEqual(self.studio._detail_files(), tuple(map(str, files)))

    def test_trouble_with_the_detail_leaves_the_usual_enlarging(self):
        req = GenerationRequest("j", "t2v", "x", detail_files=("missing", "missing"))
        self.assertEqual(_add_detail(req, Path("a.mp4"), Path("b.mp4"), (1920, 1080)), (None, {"no_extra_detail": "the RelayVSR files are not on this PC"}))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_frames_beside_a_key_frame_are_not_sharper(self):
        from engine.backends.relay_vsr import even_out, key_frames

        self.assertEqual([key_frames(n) for n in (1, 16, 25)], [[0], [0, 15], [0, 15, 24]])
        plain, full = [1.0] * 16, [2.4, 2.2, 2.0, *[2.0] * 10, 1.9, 2.1, 9.0]
        gains = even_out(plain, full)
        after = [p + (f - p) * g for p, f, g in zip(plain, full, gains)]
        self.assertEqual([round(x, 2) for x in after[:15]], [2.0] * 13 + [1.9, 2.0])
        self.assertEqual(gains[15], 0.6)  # a cut in the picture is not pressed flat
        self.assertEqual(even_out([1.0] * 5, [3, 1, 2, 1, 3]), [1.0] * 5)

    def test_a_film_keeps_its_size_when_a_clip_is_made_again(self):
        s = self.studio
        proj = s.db.create_project("Film")
        shot = s.db.add_shot(proj["id"], "one", "A cat walks", task="t2v", duration_sec=2, width=852, height=480)
        s.long_video_clips(proj["id"], "good", finish="1440p")
        s.enqueue_shot(shot["id"], quality="good")
        self.assertEqual(json.loads(s.db.get_shot(shot["id"])["options_json"])["finish"], "1440p")

    def test_qwen_gets_the_same_size_as_the_pages(self):
        got = []
        self.studio.quick_create = lambda _p, **kw: got.append(kw.get("finish")) or {}
        for args in ({}, {"finish": "1440p"}, {"resolution": "480p"}, {"task": "t2i"}):
            self.studio.dispatch_tool("mf_create", {"prompt": "A cat", **args})
        self.assertEqual(got, ["1080p", "1440p", "", ""])


if __name__ == "__main__":
    unittest.main()
