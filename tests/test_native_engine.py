"""Model pickers, Auto, render settings and FP8 loading for the native engine (no GPU or weights needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from engine.backends.base import GenerationResult
from engine.config import EngineConfig
from engine.server import MythicStudio


def _fake(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> Path:
    header = json.dumps({k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in tensors.items()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


class TestNativeEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.studio = MythicStudio(EngineConfig(data_dir=self.root / "data"))

    def tearDown(self) -> None:
        self.studio.close()
        self._tmp.cleanup()

    def _scan(self) -> dict:
        m = self.root / "models"
        dm = m / "diffusion_models"
        _fake(dm / "z-image-turbo_fp8.safetensors", {"cap_embedder.0.weight": ("F32", [2560])})
        _fake(dm / "minimax_h3_int8.safetensors", {"blocks.0.attn.weight": ("I8", [8, 8])})
        _fake(dm / "Wan2_2-TI2V-5B_fp8.safetensors", {"patch_embedding.weight": ("F32", [3072, 48, 1, 2, 2])})
        _fake(m / "vae" / "ae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])})
        _fake(m / "vae" / "Wan2_1_VAE.safetensors", {"conv1.weight": ("F32", [32, 32, 1, 1, 1])})
        _fake(m / "vae" / "Wan2_2_VAE.safetensors", {"conv1.weight": ("F32", [96, 96, 1, 1, 1])})
        _fake(m / "text_encoders" / "qwen3vl_32b.safetensors", {"model.embed_tokens.weight": ("BF16", [1, 5120])})
        _fake(m / "text_encoders" / "qwen_3_4b.safetensors", {"model.embed_tokens.weight": ("BF16", [1, 2560])})
        _fake(m / "text_encoders" / "umt5_xxl.safetensors", {"shared.weight": ("F16", [256384, 4096])})
        self.studio.scan_models_folder(str(m))
        return {c["name"]: c for c in self.studio.model_choices()}

    def test_pickers_auto_and_pairing_agree_on_what_can_run(self) -> None:
        choices = self._scan()
        self.assertIsNone(choices["z-image-turbo_fp8"]["blocker"])
        self.assertIsNone(choices["Wan2_2-TI2V-5B_fp8"]["blocker"])
        self.assertIn("INT8", choices["minimax_h3_int8"]["blocker"])
        self.assertEqual(self.studio._auto_model("t2i"), choices["z-image-turbo_fp8"]["model_id"])
        self.assertEqual(self.studio._auto_model("t2v"), choices["Wan2_2-TI2V-5B_fp8"]["model_id"])
        stacks = {s["name"]: s for s in self.studio.get_pipeline_overview()["stacks"]}
        self.assertIn("qwen_3_4b", stacks["z-image-turbo_fp8"]["text_encoders"]["qwen"])
        self.assertIn("Wan2_2_VAE", stacks["Wan2_2-TI2V-5B_fp8"]["vae_path"])

    def test_render_settings_reach_the_engine_and_not_the_prompt(self) -> None:
        self._scan()
        img = self.studio.config.media_dir / "takes" / "start frame.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"png")
        cuda, seen = self.studio.registry._by_name["torch_cuda"], []

        def fake_generate(req, out_dir, progress_cb=None):
            seen.append(req)
            return GenerationResult("torch_cuda", img, None, 1.0, 1, {})

        with patch.object(cuda, "probe", return_value={"available": True, "reason": "mock"}), patch.object(cuda, "generate", fake_generate):
            res = self.studio.quick_create(
                "a red car", task="i2v", negative_prompt="blurry", accel_profile="fast", start_image="/media/takes/start%20frame.png"
            )
            self.studio._jobs.put(None)
            self.studio._worker.join(timeout=15)
        self.assertEqual(self.studio.db.get_job(res["job"]["id"])["state"], "done")
        req = seen[0]
        self.assertEqual((req.negative_prompt, req.accel_profile), ("blurry", "fast"))
        self.assertEqual(Path(req.start_image), img)
        self.assertIn("Wan2_2", req.model_path)
        for leaked in ("Accel", "Steps", "Avoid", "StartFrame", "Model:"):
            self.assertNotIn(leaked, req.prompt)

    def test_start_image_must_be_an_existing_image(self) -> None:
        with self.assertRaises(ValueError):
            self.studio.quick_create("a car", task="i2v", start_image="/media/missing.png")

    def test_downloaded_repo_folder_is_one_registered_model(self) -> None:
        repo = self.root / "repo" / "z-image-turbo"
        _fake(repo / "transformer" / "shard-1.safetensors", {"x": ("BF16", [1])})
        (repo / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}), encoding="utf-8")
        self.assertEqual(self.studio.import_model_path(str(repo))["architecture"], "z-image")
        self.assertEqual(self.studio.scan_models_folder(str(repo.parent))["scanned_count"], 1)
        self.assertEqual([c["blocker"] for c in self.studio.model_choices()], [None])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"), "needs the GPU packages")
    def test_fp8_linear_matches_the_original_layer(self) -> None:
        import torch
        from engine.backends.native_loader import ScaledFP8Linear, _pack_fp8

        torch.manual_seed(0)
        weight, bias, x = torch.randn(32, 64) * 0.02, torch.randn(32), torch.randn(4, 64)
        packed = ScaledFP8Linear(*_pack_fp8(weight), bias).to(torch.bfloat16)
        self.assertEqual(packed.scale.dtype, torch.float32)
        want = torch.nn.functional.linear(x, weight, bias)
        self.assertLess((packed(x) - want).abs().max().item(), 0.05)


if __name__ == "__main__":
    unittest.main()
