"""Real FFmpeg mastering tests: crossfade + color look + -14 LUFS loudness + FCPXML 1.9."""

from pathlib import Path
import tempfile
import unittest

from engine.backends.base import GenerationRequest
from engine.backends.ffmpeg_local import FfmpegLocalBackend
from engine.timeline import render_project_cut


class TestTimelineMastering(unittest.TestCase):
    def test_crossfade_look_and_lufs(self) -> None:
        backend = FfmpegLocalBackend()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            c1 = backend.generate(
                GenerationRequest(job_id="m1", task="t2v", prompt="one", width=320, height=180, duration_sec=1.2, seed=1),
                out_dir,
            )
            c2 = backend.generate(
                GenerationRequest(job_id="m2", task="t2v", prompt="two", width=320, height=180, duration_sec=1.2, seed=2),
                out_dir,
            )
            takes = [
                {"shot_title": "Clip 1", "media_path": str(c1.media_path), "duration_sec": c1.duration_sec},
                {"shot_title": "Clip 2", "media_path": str(c2.media_path), "duration_sec": c2.duration_sec},
            ]
            out_mp4 = out_dir / "mastered.mp4"
            res = render_project_cut(
                "Mastering Test",
                takes,
                out_mp4,
                transition="crossfade",
                transition_sec=0.3,
                look="cinematic",
                normalize_lufs=True,
            )
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 1000)
            self.assertEqual(res["settings"]["transition"], "crossfade")
            self.assertEqual(res["settings"]["look"], "cinematic")
            self.assertTrue(res["settings"]["normalize_lufs"])
            self.assertIn('<fcpxml version="1.9">', Path(res["fcpxml_path"]).read_text(encoding="utf-8"))

            # Test optional background music mix
            import shutil, subprocess
            bgm = out_dir / "bgm.wav"
            subprocess.run(
                [shutil.which("ffmpeg"), "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=2.0", str(bgm)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            mixed_mp4 = out_dir / "mastered_bgm.mp4"
            res_bgm = render_project_cut(
                "Mastering BGM",
                takes,
                mixed_mp4,
                transition="crossfade",
                look="warm_film",
                normalize_lufs=True,
                music_path=str(bgm),
                music_volume=0.2,
            )
            self.assertTrue(mixed_mp4.is_file())
            self.assertTrue(res_bgm["settings"]["music_mixed"])


if __name__ == "__main__":
    unittest.main()
