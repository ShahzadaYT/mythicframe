"""Moving the data folder keeps every photo and clip."""

from pathlib import Path
import tempfile
import unittest

from engine.db import StudioDB


class TestMovedFolder(unittest.TestCase):
    def test_paths_follow_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp).resolve() / "old", Path(tmp).resolve() / "new"
            db = StudioDB(old / "studio.db")
            who = db.create_persona("Lena", "")
            db.update_persona(who["id"], face_media=str(old / "media" / "lena.png"))
            db.set_setting("note", {"photo": str(old / "media" / "a.png"), "other": str(Path(tmp).resolve() / "older" / "b.png")})
            db.close()
            old.rename(new)
            db = StudioDB(new / "studio.db")
            self.assertEqual(db.get_persona(who["id"])["face_media"], str(new / "media" / "lena.png"))
            note = db.get_setting("note")
            self.assertEqual(note["photo"], str(new / "media" / "a.png"))
            self.assertIn("older", note["other"])
            db.close()


if __name__ == "__main__":
    unittest.main()
