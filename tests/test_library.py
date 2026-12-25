"""Find my models + one library folder: duplicates listed once, originals kept, saved pairings follow the file."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from engine.config import EngineConfig
from engine.library import find_model_folders, place_in_library
from engine.server import MythicStudio


def _file(path: Path, key: str, fill: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({key: {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes([fill]) * 64)
    return path


class TestLibrary(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / "home"
        self.comfy = self.root / "apps" / "ComfyUI" / "models"
        self.lora = _file(self.comfy / "loras" / "style.safetensors", "a.lora_A.weight", 1)
        self.vae = _file(self.comfy / "vae" / "wan_vae.safetensors", "decoder.x", 2)
        _file(self.home / "Downloads" / "style.safetensors", "a.lora_A.weight", 1)
        self.new = _file(self.home / "Downloads" / "风格.safetensors", "b.lora_A.weight", 3)
        self.studio = MythicStudio(EngineConfig(data_dir=self.root / "data"))
        self.addCleanup(self.studio.close)
        find = find_model_folders
        for target, value in (("engine.server.find_model_folders", lambda: find([self.root])), ("pathlib.Path.home", lambda: self.home)):
            p = mock.patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def _paths(self) -> set[str]:
        return {m["path"] for m in self.studio.db.list_models()}

    def test_scan_all_lists_each_file_once_and_forgets_deleted_ones(self) -> None:
        res = self.studio.scan_all_models()
        self.assertEqual(self._paths(), {str(self.lora), str(self.vae), str(self.new)})
        self.assertEqual((res["new"], res["outside_library"], sum(f["duplicates"] for f in res["folders"])), (3, 3, 1))
        self.new.unlink()
        self.assertEqual(self.studio.scan_all_models()["removed"], [self.new.stem])
        self.assertEqual(self._paths(), {str(self.lora), str(self.vae)})

    def test_scanned_folder_is_remembered(self) -> None:
        extra = _file(self.root / "elsewhere" / "x.safetensors", "c.lora_A.weight", 4)
        self.studio.scan_models_folder(str(extra.parent))
        _file(extra.with_name("y.safetensors"), "d.lora_A.weight", 5)
        self.assertEqual(self.studio.scan_all_models()["new"], 4)

    def test_gather_keeps_originals_and_updates_pairings(self) -> None:
        self.studio.scan_all_models()
        self.studio.db.set_model_override("m1", vae_path=str(self.vae), lora_paths=[f"{self.lora}@0.8"])
        res = self.studio.gather_models()
        lib = self.studio.config.models_dir.resolve()
        self.assertEqual((res["linked"], res["skipped"]), (3, []))
        self.assertEqual(self._paths(), {str(lib / "loras" / "style.safetensors"), str(lib / "vae" / "wan_vae.safetensors"), str(lib / "loras" / "风格.safetensors")})
        self.assertTrue(self.lora.exists() and self.new.exists())
        self.assertTrue((lib / "loras" / "style.safetensors").samefile(self.lora))
        ov = self.studio.db.list_model_overrides()["m1"]
        self.assertEqual((ov["vae_path"], ov["lora_paths"]), (str(lib / "vae" / "wan_vae.safetensors"), [str(lib / "loras" / "style.safetensors") + "@0.8"]))
        again = self.studio.scan_all_models()
        self.assertEqual((again["new"], again["total"], again["outside_library"]), (0, 3, 0))
        self.assertEqual(self.studio.gather_models()["linked"], 0)

    def test_other_drive_is_copied_and_names_never_overwrite(self) -> None:
        taken = _file(self.root / "lib" / "style.safetensors", "z", 9)
        with mock.patch("engine.library.os.link", side_effect=OSError):
            target, how = place_in_library(self.lora, taken)
        self.assertEqual((target.name, how), ("style_2.safetensors", "copied"))
        self.assertEqual(target.read_bytes(), self.lora.read_bytes())
        self.assertNotEqual(taken.read_bytes(), self.lora.read_bytes())
        self.assertEqual(list(taken.parent.glob("*.part")), [])
        with mock.patch("engine.library.os.link", side_effect=OSError):
            self.assertEqual(place_in_library(self.lora, taken)[0], target)  # no third copy on the next run

    def test_equal_content_under_another_name_stays_listed(self) -> None:
        _file(self.comfy / "loras" / "other name.safetensors", "a.lora_A.weight", 1)
        self.studio.scan_all_models()
        self.assertEqual(len(self._paths()), 4)


if __name__ == "__main__":
    unittest.main()
