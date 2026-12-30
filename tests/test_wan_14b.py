"""The big Wan 2.2 (14B) files: which halves belong together, what is blocked and why, and how packed layers compute."""
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    raise unittest.SkipTest("needs PyTorch")

from engine.backends import native_loader as nl
from engine.pipeline import resolve_model_stacks, run_blocker, wan_half, wan_pair


def fake(path: Path, channels: int = 16, dtype: str = "F8_E4M3", extra: tuple = (), lead: str = "", size: int = 0) -> str:
    keys = {f"{lead}patch_embedding.weight": ("F16", [5120, channels, 1, 2, 2]), f"{lead}blocks.0.ffn.0.weight": (dtype, [13824, 5120]), **{k: ("F16", [4]) for k in extra}}
    head = json.dumps({k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in keys.items()}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"\0" * size)
    return str(path)


class BigWan(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        patch = mock.patch("engine.pipeline.vae_fits", return_value=True)
        patch.start()
        self.addCleanup(patch.stop)

    def blocker(self, path: str) -> str | None:
        return run_blocker("wan", path, "vae", {"umt5": "x"})

    def test_halves_find_each_other(self):
        high = fake(self.root / "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", 36, size=1000)
        low = fake(self.root / "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", 36, size=1000)
        fast_high = fake(self.root / "wan2.2_i2v_A14b_high_noise_lightx2v_4step_1030-fp8.safetensors", 36, size=1000)
        fast_low = fake(self.root / "wan2.2_i2v-low_noise-lightx2v-distilled-fp8.safetensors", 36, size=1000)
        for pair in ((high, low), (fast_high, fast_low)):
            self.assertEqual((wan_pair(pair[0]), wan_pair(pair[1])), (pair, pair))
            self.assertEqual([self.blocker(p) for p in pair], [None, None])

    def test_lone_half_is_blocked_and_all_in_one_is_not(self):
        mix = fake(self.root / "SmoothMix_T2V_High_v4.safetensors", lead="model.diffusion_model.")
        fake(self.root / "wan2.2_i2v_low_noise.safetensors", 36)  # another kind is no match
        self.assertEqual((wan_half(mix), wan_pair(mix)), ("high", (mix, None)))
        self.assertIn("one half", self.blocker(mix))
        one = fake(self.root / "wan2.2-t2v-rapid-aio.safetensors")
        self.assertEqual((wan_pair(one), self.blocker(one)), ((one, None), None))

    def test_other_kinds_get_a_reason(self):
        for name, args, words in (
            ("animate", dict(channels=36, extra=("face_adapter.x",)), "another video"),
            ("wan2.1_i2v", dict(channels=36, extra=("img_emb.proj.0.weight",)), "Wan 2.1"),
            ("full", dict(dtype="F16"), "FP8 and GGUF"),
        ):
            self.assertIn(words, self.blocker(fake(self.root / f"{name}.safetensors", **args)))

    def test_pairs_start_with_their_speed_lora(self):
        def stack(*files: str) -> dict:
            rows = [{"id": str(i), "name": Path(f).stem, "path": f, "architecture": "wan"} for i, f in enumerate([*files, *loras])]
            return {s["name"]: s["lora_paths"] for s in resolve_model_stacks(rows)["stacks"]}

        (self.root / "loras").mkdir()
        loras = [str(self.root / "loras" / f"wan2.2_{k}_lightx2v_4steps_lora_{h}_noise.safetensors") for k in ("t2v", "i2v") for h in ("low", "high")]
        files = [fake(self.root / f"wan2.2_{k}_{h}_noise_14B.safetensors", c) for k, c in (("t2v", 16), ("i2v", 36)) for h in ("high", "low")]
        fast = [fake(self.root / f"wan2.2_i2v_{h}_noise_lightx2v.safetensors", 36) for h in ("high", "low")]
        got = stack(*files, *fast)
        self.assertEqual(got["wan2.2_t2v_high_noise_14B"], [loras[1]])
        self.assertEqual(got["wan2.2_i2v_low_noise_14B"], [loras[3]])
        self.assertEqual(got["wan2.2_i2v_high_noise_lightx2v"], [])
        self.assertEqual([nl._lora_halves(p, True) for p in (loras[1], loras[0], "style.safetensors")], [[False], [True], [False, True]])

    def test_a_gguf_text_encoder_is_never_used(self):
        files = [fake(self.root / f"wan2.2_t2v_{h}_noise_14B.safetensors") for h in ("high", "low")]
        lora = str(self.root / "wan2.2_t2v_lightx2v_4steps_lora_high_noise.safetensors")
        words = [str(self.root / n) for n in ("umt5-xxl-encoder-Q4_K_M.gguf", "umt5_xxl_fp16.safetensors")]
        rows = [{"id": Path(f).stem, "name": Path(f).stem, "path": f, "architecture": "wan"} for f in (*files, lora)]
        rows += [{"id": Path(f).stem, "name": Path(f).stem, "path": f, "architecture": "text-encoder"} for f in words]
        broken = {Path(files[0]).stem: {"text_encoders": {"umt5": words[0]}, "lora_paths": []}}  # what a scan once saved
        for saved in ({}, broken):
            got = next(s for s in resolve_model_stacks(rows, saved)["stacks"] if s["diffusion_path"] == files[0])
            self.assertEqual((got["text_encoders"], got["lora_paths"]), ({"umt5": words[1]}, [lora]))

    def test_gguf_file_and_layer(self):
        import gguf
        import numpy as np
        from engine.backends.weight_stream import WeightFile

        weight = np.random.default_rng(0).standard_normal((8, 256), dtype=np.float32)
        path = self.root / "tiny.gguf"
        out = gguf.GGUFWriter(str(path), "wan")
        kind = gguf.GGMLQuantizationType.Q8_0
        out.add_tensor("a.weight", gguf.quantize(weight, kind), raw_dtype=kind)
        out.add_tensor("a.bias", np.ones(8, dtype=np.float32))
        out.write_header_to_file(), out.write_kv_data_to_file(), out.write_tensors_to_file(), out.close()
        f = WeightFile(path)
        try:
            self.assertEqual(f.header["a.weight"]["shape"], [8, 256])
            layer = nl.PackedLinear(f.read("a.weight", "cpu"), f.header["a.weight"]["dtype"], torch.ones(1), f.read("a.bias", "cpu"))
        finally:
            f.close()
        x = torch.eye(256)  # gives back the weight itself, so the rounding of the file is the only difference
        self.assertLess((layer(x) - torch.nn.functional.linear(x, torch.from_numpy(weight)) - 1).abs().max().item(), 0.02)


if __name__ == "__main__":
    unittest.main()
