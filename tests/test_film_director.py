"""A film as one timeline: shared look, order, shots that go on from the one before, and clips made again."""

import json
from pathlib import Path
import tempfile
import types
import unittest

from engine.config import EngineConfig
from engine.director import plan_director_storyboard
from engine.prompt_compiler import format_h3_prompt, format_h3_reference_prompt
from engine.server import MythicStudio


class FilmDirectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.studio = MythicStudio(EngineConfig(data_dir=Path(self.tmp.name)))
        self.pid = self.studio.db.create_project("Film", "")["id"]
        self.shots = [self.studio.db.add_shot(self.pid, f"S{n}", f"Lena walks {n}") for n in range(3)]

    def tearDown(self):
        self.studio.close()
        self.tmp.cleanup()

    def take(self, shot, before=None, **more):
        shot = self.studio.db.get_shot(shot["id"])
        made = self.studio._made_from(shot, self.studio.db.list_bible(self.pid), before)
        job = self.studio.db.create_job(self.pid, shot["id"])
        return self.studio.db.create_take(shot_id=shot["id"], project_id=self.pid, job_id=job["id"], backend="t", media_path=str(Path(self.tmp.name) / f"{job['id']}.mp4"), contact_sheet_path=None,
                                          duration_sec=2.0, render_ms=1, seed=1, provenance={"made_from": made}, **more)

    def changed(self):
        return [s["changed"] for s in self.studio.get_project(self.pid)["shots"]]

    def test_story_keeps_every_moment_in_order(self):
        story = "Maya opens the door. She sees the letter. Maya: Who left this here?\nShe runs out. A car stops. Kai steps out. Kai: Get in.\nThey drive off."
        beats = plan_director_storyboard(story, cast="Maya, Kai")["beats"]
        self.assertEqual(len(beats), 8)
        self.assertEqual([b["dialogue"] for b in beats if b["dialogue"]], ["Maya: Who left this here?", "Kai: Get in."])
        self.assertIn("drive off", beats[-1]["action"])
        self.assertEqual(len({b["lighting"] for b in beats}), 1)

    def test_shared_look_reaches_the_prompt_and_marks_clips_as_changed(self):
        one = self.take(self.shots[0])
        self.assertEqual(self.changed(), [False, False, False])
        self.studio.set_film_style(self.pid, "Hand-drawn anime. Soft colours.")
        self.studio.set_film_style(self.pid, "Hand-drawn anime. Soft colours.")
        self.assertEqual(len(self.studio.db.list_bible(self.pid)), 1)
        self.assertEqual(self.changed(), [True, False, False])
        for text in (format_h3_prompt("Lena walks. Style — Look: Hand-drawn anime, Soft colours."), format_h3_reference_prompt("Lena walks. Style — Look: Hand-drawn anime, Soft colours.", ["Lena"])):
            self.assertIn("Hand-drawn anime, Soft colours", text)
            self.assertNotIn("Live-action", text)
        self.assertEqual(self.studio._current_take(self.shots[0], [one])["id"], one["id"])

    def test_a_shot_that_goes_on_needs_the_clip_before_it(self):
        self.studio.set_shot_options(self.shots[1]["id"], continues=True)
        second = self.studio.db.get_shot(self.shots[1]["id"])
        self.assertIsNone(self.studio._take_before(self.shots[0]))
        with self.assertRaisesRegex(RuntimeError, "Make shot 1 first"):
            self.studio._take_before(second)
        one = self.take(self.shots[0])
        self.assertEqual(self.studio._take_before(second)["id"], one["id"])
        self.take(second, one)
        self.assertEqual(self.changed(), [False, False, False])
        self.take(self.shots[0])  # shot 1 made again: shot 2 no longer fits it
        self.assertEqual(self.changed(), [False, True, False])
        self.studio.db.order_shots(self.pid, [self.shots[i]["id"] for i in (2, 0, 1)])
        with self.assertRaises(ValueError):
            self.studio.db.order_shots(self.pid, [self.shots[0]["id"]])

    def test_only_the_ticked_shots_are_made_again(self):
        self.studio._jobs = types.SimpleNamespace(put=lambda _: None)
        self.take(self.shots[0])
        self.take(self.shots[1])
        res = self.studio.generate_all_pending(self.pid, shot_ids=[self.shots[1]["id"]])
        self.assertEqual([j["shot_id"] for j in res["jobs"]], [self.shots[1]["id"]])
        self.assertEqual(self.studio.get_project(self.pid)["shots"][1]["job"]["state"], "queued")
        self.assertNotEqual(self.studio.db.get_shot(self.shots[1]["id"])["seed"], self.shots[1]["seed"])
        with self.assertRaisesRegex(ValueError, "shot 3"):
            self.studio.render_cut(self.pid, every_shot=True)

    def test_hold_start_keeps_the_end_of_the_shot_before(self):
        try:
            import torch
            from diffusers import MiniMaxH3Scheduler
            from diffusers.modular_pipelines.minimax_h3 import modular_blocks_minimax_h3 as h3
        except ImportError:
            self.skipTest("needs the render libraries")
        import numpy as np

        from engine.backends.native_h3 import CARRIED, hold_start, match_colour

        old = np.full((22, 8, 8, 3), 100, dtype=np.uint8)
        darker = np.concatenate([old, old[:5] - np.uint8(5)]) / 255
        self.assertTrue(np.allclose(match_colour(darker, old), old[:5] / 255, atol=1e-3))
        self.assertTrue(np.allclose(match_colour(np.concatenate([old, old[:5] - np.uint8(60)]) / 255, old), 50 / 255, atol=1e-3))  # a new scene stays dark

        blocks, video, audio = h3.MiniMaxH3CoreDenoiseStep(), MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)
        before, sound = torch.full((1, 24, 7, 4, 4), 0.5), torch.full((2, 128, 36), 0.25)
        inputs = hold_start(blocks, video, audio, before, sound, 64, 64, 56, 1)
        self.assertEqual(tuple(inputs["latents"].shape), (1, 24, 17, 4, 4))
        self.assertTrue(torch.equal(inputs["latents"][:, :, :7], before))
        self.assertTrue(torch.equal(inputs["audio_latents"][..., :36], sound))
        self.assertEqual(CARRIED, 22)
        video.set_timesteps(4)
        rows = torch.randn(17 * 4, 8)
        after = video.step(torch.ones_like(rows), video.timesteps[0], rows, return_dict=False)[0]
        self.assertTrue(torch.equal(after[:28], rows[:28]))
        self.assertFalse(torch.equal(after[28:], rows[28:]))
        n_audio = inputs["audio_latents"].shape[2]
        times, index = blocks.sub_blocks["set_timesteps"].build_row_timesteps(torch.arange(10 + 2 * n_audio, 10 + 2 * n_audio + 68), torch.arange(10, 10 + 2 * n_audio), 0, 0, 10, 0.2, 0.1, 0.999, 1.0)
        per_row = times[index]
        self.assertTrue(torch.allclose(per_row[10 + 2 * n_audio :][:28], torch.tensor(0.999)))
        self.assertTrue(torch.allclose(per_row[10 + 2 * n_audio + 28 :], torch.tensor(0.2)))
        self.assertTrue(torch.allclose(per_row[10:][:36], torch.tensor(1.0)))
        self.assertTrue(torch.allclose(per_row[10 + 36 : 10 + n_audio], torch.tensor(0.1)))


if __name__ == "__main__":
    unittest.main()
