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
from engine.pipeline import distilled_steps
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

    def test_h3_pairs_int8_encoder_and_turbo_lora_even_when_scanned_later(self) -> None:
        a, b = self.root / "a", self.root / "b"
        h3 = {"adaln_t_table": ("F32", [1025, 8]), "audio_patch_proj.weight": ("F32", [5376, 32]), "blocks.0.attn.out_proj.weight": ("I8", [1, 1])}
        _fake(a / "diffusion_models" / "minimax_h3_fl2va_int8.safetensors", h3)
        _fake(a / "diffusion_models" / "minimax_h3_ref2va_int8.safetensors", h3)
        _fake(a / "vae" / "minimax_h3_video_vae.safetensors", {"decoder.x_embedder.weight": ("F32", [2048, 24])})
        _fake(a / "vae" / "minimax_h3_image_vae.safetensors", {"decoder.x_embedder.weight": ("F32", [1024, 24])})
        _fake(a / "vae" / "minimax_h3_audio_vae.safetensors", {"decoder.x": ("F32", [1])})
        _fake(a / "loras" / "minimax_h3_fl2v_turbo_4step_v1.safetensors", {"x.lora_A.weight": ("F32", [1, 1])})
        _fake(a / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4.safetensors", {"model.layers.0.mlp.down_proj.weight": ("U8", [1, 1])})
        _fake(b / "text_encoders" / "qwen3vl_32b_minimax_h3_int8.safetensors", {"model.layers.0.mlp.down_proj.weight": ("I8", [1, 1])})
        self.studio.scan_models_folder(str(a))
        blockers = {c["name"]: c["blocker"] for c in self.studio.model_choices()}
        self.assertIn("INT8 text encoder", blockers["minimax_h3_fl2va_int8"])
        self.studio.scan_models_folder(str(b))
        blockers = {c["name"]: c["blocker"] for c in self.studio.model_choices()}
        self.assertIsNone(blockers["minimax_h3_fl2va_int8"])
        self.assertIn("reference", blockers["minimax_h3_ref2va_int8"])
        stack = next(s for s in self.studio.get_pipeline_overview()["stacks"] if s["name"] == "minimax_h3_fl2va_int8")
        self.assertIn("turbo_4step", stack["lora_paths"][0])
        self.assertIn("audio_vae", stack["audio_vae_path"])
        self.assertIn("video_vae", stack["vae_path"])
        self.assertEqual(distilled_steps(stack["lora_paths"]), 4)
        self.assertIsNone(distilled_steps(["C:/film_look.safetensors@0.8"]))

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
        from engine.backends.native_loader import PackedLinear, _pack_fp8

        torch.manual_seed(0)
        weight, bias, x = torch.randn(32, 64) * 0.02, torch.randn(32), torch.randn(4, 64)
        packed = PackedLinear(*_pack_fp8(weight), bias).to(torch.bfloat16)
        self.assertEqual(packed.scale.dtype, torch.float32)
        want = torch.nn.functional.linear(x, weight, bias)
        self.assertLess((packed(x) - want).abs().max().item(), 0.05)
        plain = packed(x)
        down, up = torch.randn(4, 64) * 0.1, torch.randn(32, 4) * 0.1
        packed.loras.append((down, up))
        self.assertTrue(torch.allclose(packed(x) - plain, x @ down.T @ up.T, atol=1e-4))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"), "needs the GPU packages")
    def test_rotated_int8_and_lora_file_formats(self) -> None:
        import torch
        from safetensors.torch import save_file
        from engine.backends.native_loader import PackedLinear, read_lora, rotate256, split_strength

        torch.manual_seed(0)
        weight, x = torch.randn(8, 512), torch.randn(2, 512)
        self.assertTrue(torch.allclose(rotate256(rotate256(x)), x, atol=1e-5))
        rotated = rotate256(weight)
        scale = rotated.abs().amax(1, keepdim=True) / 127
        packed = PackedLinear((rotated / scale).round().to(torch.int8).view(torch.uint8), "int8rot", scale)
        self.assertLess((packed(x) - x @ weight.T).abs().max().item(), 0.5)
        self.assertEqual(split_strength("C:/a@b.safetensors@0.8"), ("C:/a@b.safetensors", 0.8))
        down, up = torch.randn(2, 4), torch.randn(6, 2)
        files = {
            "diffusers": {"diffusion_model.blocks.0.q.lora_A.weight": down, "diffusion_model.blocks.0.q.lora_B.weight": up},
            "kohya": {"lora_unet_blocks_0_q.lora_down.weight": down, "lora_unet_blocks_0_q.lora_up.weight": up, "lora_unet_blocks_0_q.alpha": torch.tensor(1.0)},
        }
        for name, tensors in files.items():
            path = str(self.root / f"{name}.safetensors")
            save_file(tensors, path)
            pairs, _ = read_lora(path, 0.5, ["blocks.0.q"], lambda sd: sd, "cpu")
            want = 0.5 * up @ down * (0.5 if name == "kohya" else 1.0)
            got = pairs["blocks.0.q.weight"]
            self.assertTrue(torch.allclose(got[1].float() @ got[0].float(), want, atol=0.05), name)


if __name__ == "__main__":
    unittest.main()
