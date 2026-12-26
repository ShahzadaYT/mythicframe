"""Qwen-Image 2.1: found, paired, picked for edits, and its file layouts (no GPU or weights needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from engine.config import EngineConfig
from engine.pipeline import lora_layer
from engine.server import MythicStudio

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _fake(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> Path:
    header = json.dumps({k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in tensors.items()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


class TestQwenImage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.m = Path(self._tmp.name) / "models"
        self.studio = MythicStudio(EngineConfig(data_dir=Path(self._tmp.name) / "data"))
        block = "transformer_blocks.0.attn.to_q"
        _fake(self.m / "diffusion_models" / "qwen-image-2.1-int8.safetensors",
              {f"{block}.weight": ("I8", [64, 32]), f"{block}.comfy_quant": ("U8", [9]), "txt_in.text_norm.weight": ("BF16", [8])})
        self.vae = _fake(self.m / "vae" / "qwen_image_2.1_vae.safetensors", {"decoder.conv1.weight": ("BF16", [1152, 64, 1, 3, 3])})
        _fake(self.m / "vae" / "ae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])})
        _fake(self.m / "text_encoders" / "qwen_3_4b.safetensors", {"model.embed_tokens.weight": ("BF16", [1, 2560])})
        self.lora = _fake(self.m / "loras" / "chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors",
                          {f"transformer.{block}.lora.{k}.weight": ("F32", s) for k, s in (("down", [4, 32]), ("up", [64, 4]))})

    def tearDown(self) -> None:
        self.studio.close()
        self._tmp.cleanup()

    def _choice(self) -> dict:
        self.studio.scan_models_folder(str(self.m))
        return next(c for c in self.studio.model_choices() if c["architecture"] == "qwen-image")

    def test_it_needs_its_own_reader_and_then_runs_with_its_lora(self) -> None:
        self.assertIn("Qwen3-VL 8B", self._choice()["blocker"])  # the Z-Image encoder is too small
        reader = _fake(self.m / "text_encoders" / "qwen3vl_8b_nvfp4.safetensors",
                       {"model.embed_tokens.weight": ("F8_E4M3", [1, 4096]), "model.visual.pos_embed.weight": ("BF16", [1, 1])})
        choice = self._choice()
        self.assertEqual((choice["kind"], choice["blocker"]), ("photo", None))
        stack = next(s for s in self.studio.get_pipeline_overview()["stacks"] if s["architecture"] == "qwen-image")
        self.assertEqual((stack["vae_path"], stack["text_encoders"], stack["lora_paths"], stack["ready"]), (str(self.vae), {"qwen": str(reader)}, [str(self.lora)], True))
        self.assertEqual([x["steps"] for x in self.studio.lora_choices()[choice["model_id"]]], [8])

    def test_edits_take_sensenova_first_and_qwen_when_asked(self) -> None:
        photo = Path(self._tmp.name) / "p.png"
        photo.write_bytes(b"x")
        models = [{"model_id": i, "name": i, "architecture": a, "kind": "photo", "blocker": None} for i, a in (("q", "qwen-image"), ("s", "sensenova"), ("z", "z-image"))]
        with mock.patch.object(self.studio, "enqueue_shot", return_value={"id": "j"}):
            for have, asked, got in ((models, None, "s"), (models[:1], None, "q"), (models, "q", "q")):
                stack = mock.Mock(architecture="qwen-image", model_id="q")
                with mock.patch.object(self.studio, "model_choices", return_value=have), mock.patch("engine.server.resolve_stack_for_request", return_value=stack if asked else None):
                    self.assertEqual(self.studio.quick_create("make it night", task="t2i", start_image=str(photo), model_name=asked)["model_name"], got)

    def test_it_waits_until_its_reader_fits(self) -> None:
        from engine.backends import torch_cuda
        from engine.backends.base import GpuBusy

        with mock.patch("engine.config._probe_nvidia_smi", return_value={"vram_free_mib": 8931, "vram_total_mib": 16376}):
            torch_cuda._check_free_vram()  # enough for models that stream everything
            with self.assertRaises(GpuBusy):
                torch_cuda._check_free_vram(torch_cuda.QWEN_FREE_MIB)

    def test_lora_names(self) -> None:
        self.assertEqual(lora_layer("transformer.transformer_blocks.3.attn.to_q.lora.down.weight"), ("transformer_blocks_3_attn_to_q", "down"))
        self.assertEqual(lora_layer("transformer.transformer_blocks.3.img_mlp.proj.lora_B.weight"), ("transformer_blocks_3_img_mlp_proj", "up"))

    @unittest.skipUnless(HAS_TORCH, "needs PyTorch")
    def test_layouts(self) -> None:
        import torch

        from engine.backends.native_loader import _in_rows
        from engine.backends.native_qwen import _convert, prompt_text

        # NVFP4 scales are stored tile by tile; row r, column c of a tile lies at (r % 32) * 16 + r // 32 * 4 + c.
        rows, cols = 256, 8
        want = torch.arange(rows * cols).reshape(rows, cols).float()
        stored = torch.empty(rows * cols)
        for r in range(rows):
            for c in range(cols):
                stored[(r // 128 * (cols // 4) + c // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4] = want[r, c]
        self.assertTrue(torch.equal(_in_rows(stored.reshape(rows, cols)), want))
        split = _convert({"transformer_blocks.0.img_mlp.gate_up.weight": torch.tensor([[1.0], [2.0]])})
        self.assertEqual({k.split(".")[-2]: v.item() for k, v in split.items()}, {"gate_layer": 1.0, "proj": 2.0})
        from engine.backends.native_h3 import _fill

        for weight, bias in ((torch.float32, torch.float16), (torch.float16, torch.float32)):  # PinkCherry, Singularity
            layer = torch.nn.Sequential(torch.nn.Linear(2, 2, device="meta"))
            _fill(layer, {"0.weight": torch.ones(2, 2, dtype=weight), "0.bias": torch.ones(2, dtype=bias)}, {})
            self.assertEqual({p.dtype for p in layer.parameters()}, {torch.float32})
        self.assertEqual(prompt_text("hi", 2).count("<|image_pad|>"), 2)


if __name__ == "__main__":
    unittest.main()
