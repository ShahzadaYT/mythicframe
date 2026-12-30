"""Files put into the models folder show up by themselves, are recognised by what is inside, and get labelled."""
import json
import os
import struct
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

from engine.config import EngineConfig
from engine.models import inspect_model_file
from engine.pipeline import lora_note, run_blocker, wan_kind
from engine.server import MythicStudio


def write(path: Path, tensors: dict, notes: dict | None = None) -> Path:
    head = json.dumps({**({"__metadata__": notes} if notes else {}), **{k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in tensors.items()}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(head)) + head)
    old = time.time() - 60
    os.utime(path, (old, old))
    return path


H3 = {"model.diffusion_model.adaln_t_table": ("F32", [1025, 8]), "model.diffusion_model.audio_patch_proj.weight": ("F32", [5376, 32]),
      "model.diffusion_model.blocks.0.attn.out_proj.weight_s_rel": ("F8_E4M3", [5376, 224])}


class NewModels(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_recognised_by_what_is_inside(self):
        h3 = write(self.root / "Turbo H3X.safetensors", H3, {"workflow": '{"type": "LTXVLoader"}'})
        self.assertEqual(inspect_model_file(h3).architecture, "minimax-h3")
        self.assertIn("packed in a way", run_blocker("minimax-h3", str(h3), None, {}))
        moss = write(self.root / "someones_mix.safetensors", {"final_linear_video.weight": ("I8", [128, 3072]), "layers.0.proj.qkv.weight": ("I8", [9216, 3072])})
        self.assertEqual(inspect_model_file(moss).architecture, "moss-image")
        self.assertIn("GGUF", run_blocker("moss-image", str(moss), None, {}))

    def test_big_wan_kinds(self):
        mix = write(self.root / "SmoothMix.safetensors", {f"model.diffusion_model.{k}.weight": ("F8_E4M3", [5120, 16]) for k in ("patch_embedding", "blocks.0.cross_attn.k", "blocks.0.ffn.0")})
        self.assertEqual(inspect_model_file(mix).architecture, "wan")
        text = write(self.root / "wan_a.safetensors", {"patch_embedding.weight": ("F16", [5120, 16, 1, 2, 2])})
        photo = write(self.root / "wan_b.safetensors", {"patch_embedding.weight": ("F16", [5120, 36, 1, 2, 2])})
        self.assertEqual((wan_kind(str(text)), wan_kind(str(photo))), ("text", "photo"))
        self.assertIn("GGUF", run_blocker("wan", str(photo), None, {}))
        self.assertIn("from text only", lora_note("wan2.2_t2v_4steps_lora.safetensors", str(photo)))
        self.assertIsNone(lora_note("wan2.2_i2v_4steps_lora.safetensors", str(photo)))

    def test_new_file_is_picked_up_and_labelled(self):
        studio = MythicStudio(EngineConfig(data_dir=self.root / "data"))
        try:
            folder = studio.config.models_dir / "loras"
            path = write(folder / "plain_name.safetensors", {"diffusion_model.blocks.0.attn.lora_A.weight": ("F16", [4, 64])},
                         {"ss_base_model_version": "krea2", "ss_tag_frequency": '{"a": {"red coat": 9, "hat": 2}}'})
            studio._looked_at.clear()
            late = time.time() + 60
            with unittest.mock.patch("engine.server.time.time", return_value=late):
                self.assertEqual(studio.pick_up_new_files(), 1)
                self.assertEqual(studio.pick_up_new_files(), 0)
            new = studio.dispatch_tool("mf_models", {"action": "new"})
            row = new["files"][0]
            self.assertEqual((new["left"], row["trained_on"], row["maker_says"]["ss_base_model_version"]), (1, ["red coat", "hat"], "krea2"))
            self.assertEqual(row["fits"], "no model here can use it")
            label = lambda **row: studio.dispatch_tool("mf_models", {"action": "label", "labels": [row]})
            self.assertEqual((label(model_id=row["model_id"], purpose="nonsense")["saved"], label(model_id="no")["saved"]), ([], []))
            done = label(model_id=row["model_id"], adult=True, purpose="Look and style", about="Red coats")
            self.assertEqual((done["saved"], done["left"]), (["plain_name"], 0))
            self.assertTrue(studio.db.get_setting("model_labels")[str(path.resolve())]["adult"])
            path.unlink()
            studio.pick_up_new_files()
            self.assertEqual(studio.db.list_models(), [])
        finally:
            studio.close()

    def test_a_label_never_takes_the_mark_off(self):
        self.assertTrue(MythicStudio._is_adult("nsfw_thing", "x", {"x": {"adult": False}}))
        self.assertFalse(MythicStudio._is_adult("document_scan", "x", {}))
        self.assertTrue(MythicStudio._is_adult("plain", "x", {"x": {"adult": True}}))


if __name__ == "__main__":
    unittest.main()
