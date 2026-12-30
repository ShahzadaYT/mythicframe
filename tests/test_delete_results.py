"""Deleting a result takes it out of every list and its files off the disk, and never touches a person's own picture."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from engine.config import EngineConfig
from engine.server import MythicStudio


class TestDeleteResults(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.studio = MythicStudio(EngineConfig(data_dir=Path(tmp.name).resolve() / "data"))
        self.addCleanup(self.studio.close)
        p = mock.patch("engine.library.sys.platform", "linux")  # not into the real Recycle Bin
        p.start()
        self.addCleanup(p.stop)

    def _take(self, project: str, *files: str, where: Path | None = None) -> tuple[dict, list[Path]]:
        db = self.studio.db
        proj = db.get_or_create_project(project, "")
        shot = db.add_shot(proj["id"], "a", "a dog", task="t2i")
        folder = where or self.studio.config.media_dir / "takes" / proj["id"]
        folder.mkdir(parents=True, exist_ok=True)
        paths = [folder / f for f in files]
        for f in paths:
            f.write_bytes(b"x")
        return db.create_take(shot_id=shot["id"], project_id=proj["id"], job_id=None, backend="native", media_path=str(paths[0]), contact_sheet_path=None, duration_sec=0, render_ms=1, seed=1, provenance={}), paths

    def test_files_and_record_go_and_neighbours_stay(self) -> None:
        take, files = self._take("Photo Studio", "job_1_hd.png", "job_1.png", "job_1_hd_poster.webp")
        other, stay = self._take("Photo Studio", "job_10.png")
        plan = self.studio.delete_results([take["id"]], check=True)
        self.assertEqual((plan["count"], plan["kept"], plan["in_film"], len(plan["urls"])), (1, [], 0, 1))
        self.assertTrue(files[0].is_file())
        res = self.studio.delete_results([take["id"], "take_unknown"])
        self.assertEqual(res["deleted"], [take["id"]])
        self.assertFalse(any(f.exists() for f in files))
        self.assertTrue(stay[0].is_file())
        self.assertEqual(len(list((self.studio.config.data_dir / "deleted").iterdir())), 3)
        self.assertEqual([t["id"] for t in self.studio.recent_results()], [other["id"]])

    def test_a_persons_face_is_kept_and_a_film_clip_is_named(self) -> None:
        face, files = self._take("Persona: Nia", "job_2.png")
        nia = self.studio.db.create_persona("Nia", "nia")
        self.studio.db.update_persona(nia["id"], face_media=str(files[0]))
        clip, _ = self._take("The Letter", "job_3.mp4")
        res = self.studio.delete_results([face["id"], clip["id"]], check=True)
        self.assertEqual((res["count"], res["in_film"], len(res["kept"])), (1, 1, 1))
        self.studio.delete_results([face["id"]])
        self.assertTrue(files[0].is_file())

    def test_an_edited_clip_and_a_picture_known_by_its_address(self) -> None:
        clip = self.studio.config.media_dir / "edits" / "edit_1_upscale.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"x")
        take, files = self._take("IG \u00b7 Nia", "job_7.png")
        self.assertEqual({r["kind"] for r in self.studio.recent_results() if r.get("kind")}, {"video"})
        url = self.studio._media_url(str(files[0]))
        self.assertEqual(self.studio.delete_results(["/media/edits/edit_1_upscale.mp4?v=1", url])["deleted"], ["/media/edits/edit_1_upscale.mp4", take["id"]])
        self.assertFalse(clip.exists() or files[0].exists())
        with self.assertRaises(ValueError):
            self.studio.delete_results(["/media/../../secret.txt"])

    def test_a_films_photos_are_listed_with_their_film(self) -> None:
        db, photo = self.studio.db, self.studio.config.media_dir / "job_8_scene.png"
        photo.parent.mkdir(parents=True, exist_ok=True)
        photo.write_bytes(b"x")
        film = db.get_or_create_project("The Letter", "")
        db.add_shot(film["id"], "a", "a dog", options={"scene_photo": {"key": "k", "path": str(photo)}})
        db.add_shot(film["id"], "b", "no photo yet")
        (seen,) = self.studio.recent_results()
        self.assertEqual((seen["kind"], seen["film"]), ("photo", {"name": "The Letter", "project_id": film["id"]}))
        self.assertTrue(seen["media_url"])

    def test_a_file_outside_the_apps_folder_is_never_deleted(self) -> None:
        take, files = self._take("Photo Studio", "mine.png", where=Path(self.studio.config.data_dir).parent / "my pictures")
        self.studio.delete_results([take["id"]])
        self.assertTrue(files[0].is_file())

    def test_a_finished_film_is_listed_and_deleted_but_its_clips_stay(self) -> None:
        clip, clips = self._take("The Letter", "job_4.mp4")
        cut = self.studio.config.media_dir / "cuts" / "film.mp4"
        cut.parent.mkdir(parents=True, exist_ok=True)
        cut.write_bytes(b"x")
        self.studio.db.save_cut(clip["project_id"], {"cut_path": str(cut), "fcpxml_path": str(cut.with_suffix(".fcpxml")), "clip_count": 1, "total_duration_sec": 5}, {})
        film = next(t for t in self.studio.recent_results() if t.get("kind") == "long")
        self.studio.delete_results([film["id"]])
        self.assertFalse(cut.exists())
        self.assertTrue(clips[0].is_file())


if __name__ == "__main__":
    unittest.main()
