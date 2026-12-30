"""Unit tests for safetensors/GGUF header scanning and ComfyUI workflow compilation."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from engine.backends.base import GenerationRequest
from engine.backends.sd_cpp import SdCppBackend
from engine.backends.torch_cuda import select_vram_profile
from engine.compiler import compile_comfy_workflow
from engine.models import inspect_model_file, scan_models_folder
from engine.pipeline import lora_note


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
            self.assertEqual(info.recommended_backends[0], "sd_cpp")

    def test_lora_is_matched_to_a_gguf_model_by_its_layers(self) -> None:
        import json
        import struct

        from engine.pipeline import lora_blocker

        def text(s: str) -> bytes:
            return struct.pack("<Q", len(s)) + s.encode()

        def lora(path: Path, layer: str, width: int) -> str:
            head = json.dumps({f"{layer}.lora_down.weight": {"dtype": "F16", "shape": [4, width], "data_offsets": [0, 0]}}).encode()
            path.write_bytes(struct.pack("<Q", len(head)) + head)
            return str(path)

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "moss.gguf"
            model.write_bytes(
                b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + text("general.architecture") + struct.pack("<I", 8) + text("moss")
                + text("layers.0.proj.k.weight") + struct.pack("<I2QIQ", 2, 3072, 1024, 8, 0)  # GGUF writes the input width first
            )
            self.assertIsNone(lora_blocker(lora(Path(tmp) / "a.safetensors", "layers.0.proj.k", 3072), str(model)))
            for name, layer, width in (("turbo_001", "blocks.0.attn.k", 3072), ("other_size", "layers.0.proj.k", 1024)):
                self.assertEqual(lora_blocker(lora(Path(tmp) / f"{name}.safetensors", layer, width), str(model)), "made for a different model")

    def test_gguf_kv_metadata_and_folder_scan(self) -> None:
        def _gguf_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "nested"
            sub.mkdir()
            kv = (
                _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("ltx")
                + _gguf_str("general.name") + struct.pack("<I", 8) + _gguf_str("LTX 2.5 Q4")
                + _gguf_str("general.license") + struct.pack("<I", 8) + _gguf_str("Apache-2.0")
            )
            p = sub / "model.gguf"
            hdr = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 64) + struct.pack("<Q", 3)
            p.write_bytes(hdr + kv + b"\x00" * 16)

            _write_fake_safetensors(root / "flux_dev.safetensors", {"double_blocks.0.w": {}})
            # Pruned directories must be skipped.
            ignored = root / "node_modules"
            ignored.mkdir()
            _write_fake_safetensors(ignored / "skip_me.safetensors", {"double_blocks.0.w": {}})

            # Quoted Windows Explorer "Copy as path" format should work cleanly.
            found = scan_models_folder(f'"{root}"', recursive=True)
            self.assertEqual(len(found), 2)
            gg = next(m for m in found if m.format == "gguf")
            self.assertEqual(gg.architecture, "ltx")
            self.assertEqual(gg.name, "LTX 2.5 Q4")
            self.assertEqual(gg.license_tier, "permissive")

    def test_cuda_profile_and_sd_cpp_command(self) -> None:
        self.assertEqual(select_vram_profile(8192), "8gb-low")
        self.assertEqual(select_vram_profile(16384), "16gb-rtx4080")
        self.assertEqual(select_vram_profile(24576), "24gb-fast")
        cmd = SdCppBackend().build_command(
            "sd-cli",
            GenerationRequest(job_id="j1", task="t2i", prompt="forest", model_path="m.gguf"),
            Path("out.png"),
            steps=12,
            low_vram=True,
        )
        self.assertIn("--diffusion-model", cmd)
        self.assertIn("--offload-to-cpu", cmd)
        self.assertIn("--vae-tiling", cmd)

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


class TestSavedWorkflowFiles(unittest.TestCase):
    """Normal saved ComfyUI files: values are matched to names, muted nodes and strength 0 LoRAs do not count."""

    def _node(self, kind, values, names=(), mode=0):
        return {"type": kind, "mode": mode, "widgets_values": values, "inputs": [{"name": n, "widget": {"name": n}} for n in names]}

    def test_settings_come_from_active_nodes_and_subgraphs(self) -> None:
        inner = [
            self._node("UNETLoader", ["video\\\\h3.safetensors", "default"]),
            self._node("MiniMaxH3ImageToVideo", ["A long enough prompt here", 640, 1152, 124, 1], ["prompt", "width", "height", "length", "batch_size"]),
        ]
        wf = {
            "nodes": [
                {"type": "sub-1", "mode": 0}, {"type": "sub-2", "mode": 4}, self._node("LoadImage", ["a.png", "image"]),
                self._node("KSampler", [5101, "randomize", 8, 1, "euler", "simple", 1]),
                self._node("LoraLoaderModelOnly", ["turbo_8step.safetensors", 0.75]), self._node("LoraLoaderModelOnly", ["off.safetensors", 0]),
                self._node("LoraLoaderModelOnly", ["muted.safetensors", 1], mode=2), self._node("RIFE VFI", [2]), self._node("CreateVideo", [24]),
            ],
            "definitions": {"subgraphs": [{"id": "sub-1", "nodes": inner}, {"id": "sub-2", "nodes": [self._node("UNETLoader", ["other.safetensors"])]}]},
        }
        r = compile_comfy_workflow(wf)
        self.assertEqual((r.task, r.width, r.height, r.frames, r.steps, r.seed, r.prompt), ("i2v", 640, 1152, 124, 8, 5101, "A long enough prompt here"))
        self.assertEqual(r.loras, [{"name": "turbo_8step.safetensors", "strength": 0.75}])
        self.assertTrue(r.model.endswith("h3.safetensors"))
        self.assertIn("extra in-between frames", r.warnings[0])
        with self.assertRaisesRegex(ValueError, "No model loader"):
            compile_comfy_workflow({"nodes": [self._node("Note", ["hello"])]})

    def test_a_resized_control_picture_does_not_set_the_size(self) -> None:
        model, picture = self._node("UNETLoader", ["a.safetensors"]), self._node("EmptyLatentImage", [1024, 768, 1])
        control = self._node("ImageResize", [512, 512], ["width", "height"])
        for nodes in ([model, picture, control], [model, control, picture]):
            r = compile_comfy_workflow({"nodes": nodes})
            self.assertEqual((r.width, r.height), (1024, 768))

    def test_blended_speed_lora_leaves_the_steps_alone(self) -> None:
        from engine.pipeline import distilled_steps

        self.assertEqual(distilled_steps(["C:/a_4step.safetensors"]), 4)
        self.assertEqual(distilled_steps(["C:/a_4step.safetensors@1"]), 4)
        self.assertIsNone(distilled_steps(["C:/a_4step.safetensors@0.75"]))


class TestLoraNotes(unittest.TestCase):
    def test_notes_inside_the_file_are_used(self) -> None:
        def lora(folder: str, name: str, notes: dict) -> str:
            head = json.dumps({"__metadata__": notes}).encode()
            path = Path(folder) / f"{name}.safetensors"
            path.write_bytes(len(head).to_bytes(8, "little") + head)
            return str(path)

        model = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("reference mode", lora_note(lora(tmp, "film_look", {"ss_base_model_version": "minimax_h3_ref2va"}), model))
            self.assertIn("glitches", lora_note(lora(tmp, "tape", {"base_checkpoint_requirement": "Requires a NON-pruned, non-convrot base"}), model))
            self.assertIn("source video", lora_note(lora(tmp, "Ripple-v1", {}), model))
            self.assertIsNone(lora_note(lora(tmp, "plain", {}), model))


if __name__ == "__main__":
    unittest.main()
