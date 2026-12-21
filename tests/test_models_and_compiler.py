"""Unit tests for safetensors/GGUF header scanning and ComfyUI workflow compilation."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from engine.compiler import compile_comfy_workflow
from engine.models import inspect_model_file


def _write_fake_safetensors(path: Path, header: dict) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 16)


def _write_fake_gguf(path: Path, version: int = 3, tensor_count: int = 12) -> None:
    header = b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", tensor_count) + struct.pack("<Q", 0)
    path.write_bytes(header + b"\x00" * 16)


class TestModelsAndCompiler(unittest.TestCase):
    def test_safetensors_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            ltx = tdir / "ltx_25_distilled.safetensors"
            _write_fake_safetensors(
                ltx,
                {
                    "__metadata__": {"license": "Apache-2.0"},
                    "transformer_blocks.0.audio_attn.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
                },
            )
            info = inspect_model_file(ltx)
            self.assertEqual(info.architecture, "ltx")
            self.assertEqual(info.license_tier, "permissive")
            self.assertEqual(info.tensor_count, 1)

            lora = tdir / "style_adapter.safetensors"
            _write_fake_safetensors(
                lora,
                {"lora_unet_block.lora_up.weight": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}},
            )
            self.assertEqual(inspect_model_file(lora).architecture, "lora")

            flux = tdir / "hero_dev.safetensors"
            _write_fake_safetensors(
                flux,
                {"double_blocks.0.img_attn.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}},
            )
            self.assertEqual(inspect_model_file(flux).architecture, "flux")

    def test_gguf_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wan_2_2_q4.gguf"
            _write_fake_gguf(p, version=3, tensor_count=256)
            info = inspect_model_file(p)
            self.assertEqual(info.format, "gguf")
            self.assertEqual(info.architecture, "wan")
            self.assertEqual(info.tensor_count, 256)

    def test_comfy_compiler_native_and_custom_nodes(self) -> None:
        native_wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx_25.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "turbo.safetensors", "strength_model": 0.8}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a sunlit canyon at dawn"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, watermark"}},
            "5": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": 960, "height": 544, "length": 121}},
            "6": {
                "class_type": "KSampler",
                "inputs": {"steps": 8, "cfg": 1.5, "seed": 77, "positive": ["3", 0], "negative": ["4", 0]},
            },
            "7": {"class_type": "SaveVideo", "inputs": {}},
        }
        recipe = compile_comfy_workflow(native_wf)
        self.assertTrue(recipe.native_compatible)
        self.assertEqual(recipe.task, "t2v")
        self.assertEqual(recipe.model, "ltx_25.safetensors")
        self.assertEqual(recipe.prompt, "a sunlit canyon at dawn")
        self.assertEqual(recipe.negative_prompt, "blurry, watermark")
        self.assertEqual(recipe.width, 960)
        self.assertEqual(recipe.frames, 121)
        self.assertEqual(recipe.seed, 77)
        self.assertEqual(len(recipe.loras), 1)

        custom_wf = dict(native_wf)
        custom_wf["99"] = {"class_type": "MyExoticCustomNode", "inputs": {}}
        r2 = compile_comfy_workflow(custom_wf)
        self.assertFalse(r2.native_compatible)
        self.assertEqual(r2.unsupported_nodes, ["MyExoticCustomNode"])


if __name__ == "__main__":
    unittest.main()
