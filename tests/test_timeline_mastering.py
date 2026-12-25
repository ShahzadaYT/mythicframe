"""Real FFmpeg mastering tests: crossfade + color look + -14 LUFS loudness + FCPXML 1.9."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from engine.backends.base import GenerationRequest
from engine.backends.ffmpeg_local import FfmpegLocalBackend
from engine.chainer import probe_video
from engine.timeline import EDIT_OPERATIONS, LOOK_FILTERS, render_project_cut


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

    def test_silent_clips_photos_and_mixed_sizes_cut_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            loud = FfmpegLocalBackend().generate(
                GenerationRequest(job_id="s1", task="t2v", prompt="one", width=320, height=180, duration_sec=1.0, seed=1), out
            ).media_path
            silent, photo = out / "silent.mp4", out / "photo.png"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(loud), "-an", "-vf", "scale=180:320", str(silent)], check=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(loud), "-frames:v", "1", str(photo)], check=True)
            takes = [{"shot_title": p.stem, "media_path": str(p), "duration_sec": 5.0} for p in (silent, loud, photo)]
            for transition in ("cut", "crossfade"):
                res = render_project_cut("Mixed", takes, out / f"{transition}.mp4", transition=transition, normalize_lufs=True)
                info = probe_video(Path(res["cut_path"]))
                self.assertTrue(info["has_audio"])
                self.assertAlmostEqual(info["duration_sec"], res["total_duration_sec"], delta=0.15)
                self.assertEqual((info["width"], info["height"]) in ((320, 180), (180, 320)), True)



    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
    def test_adding_sound_keeps_every_frame(self) -> None:
        from engine.backends.torch_cuda import add_sound

        with tempfile.TemporaryDirectory() as tmp:
            v, out = Path(tmp) / "v.mp4", Path(tmp) / "out.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x176:r=24", "-frames:v", "25", "-pix_fmt", "yuv420p", str(v)], check=True)
            for seconds in (1.01, 1.5):  # sound shorter and longer than the picture
                wav = Path(tmp) / f"{seconds}.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=d={seconds}", str(wav)], check=True)
                add_sound(v, wav, out, 25 / 24)
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames:format=duration", "-of", "csv=p=0", str(out)],
                    capture_output=True, text=True, check=True,
                ).stdout.split()
                self.assertEqual(probe[0], "25")
                self.assertAlmostEqual(float(probe[1]), 25 / 24, delta=0.03)


class TestLooks(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_cinematic_look_keeps_dark_grey_neutral(self) -> None:
        for vf in (LOOK_FILTERS["cinematic"], EDIT_OPERATIONS["color_cinematic"]["vf"]):
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=0x141414:size=16x16:duration=0.1,format=yuv420p", "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True,
            ).stdout
            self.assertLess(max(raw[:3]) - min(raw[:3]), 14, list(raw[:3]))


if __name__ == "__main__":
    unittest.main()
