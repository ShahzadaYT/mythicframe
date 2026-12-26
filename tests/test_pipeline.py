"""Tests for the unified Model Pipeline: component pairing, overrides, hot-switching, and backend wiring."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from urllib import request as urlreq

from engine.backends.base import GenerationRequest
from engine.backends.sd_cpp import SdCppBackend
from engine.config import EngineConfig, recommend_gpu_profile
from engine.mcp_server import TOOLS
from engine.models import classify_component_role, inspect_model_file
from engine.pipeline import PipelineManager, resolve_model_stacks, resolve_stack_for_request
from engine.server import MythicStudio, create_http_server


def _write_fake_safetensors(path: Path, keys: list[str], metadata: dict | None = None) -> Path:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    for k in keys:
        header[k] = {"dtype": "F16", "shape": [512, 16, 3, 3] if k == "decoder.conv_in.weight" else [2, 2], "data_offsets": [0, 8]}
    header_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * 16)
    return path


class TestUnifiedModelPipeline(unittest.TestCase):
    def test_component_role_classification(self) -> None:
        self.assertEqual(classify_component_role("vae", "flux_ae"), ("vae", "vae-flux"))
        self.assertEqual(classify_component_role("vae", "flux2-vae"), ("vae", "vae-flux2"))
        share = "\\\\nas\\vae\\"
        recs = [
            {"id": "z", "name": "z-image-turbo", "path": "D:/m/diffusion_models/z-image-turbo.safetensors", "architecture": "z-image"},
            {"id": "a", "name": "flux2-vae", "path": share + "flux2-vae.safetensors", "architecture": "vae"},
            {"id": "b", "name": "ae", "path": share + "ae.safetensors", "architecture": "vae"},
            {"id": "c", "name": "ae", "path": "D:/m/vae/ae.safetensors", "architecture": "vae"},
        ]
        self.assertEqual(resolve_model_stacks(recs)["stacks"][0]["vae_path"], "D:/m/vae/ae.safetensors")
        self.assertEqual(classify_component_role("vae", "ltx_video_vae"), ("vae", "vae-ltx"))
        self.assertEqual(classify_component_role("vae", "wan_2.1_vae"), ("vae", "vae-wan"))
        self.assertEqual(classify_component_role("vae", "minimax_h3_video_vae_fp16"), ("vae", "vae-h3"))
        self.assertEqual(classify_component_role("unknown", "ltx_audio_vae"), ("audio_vae", "audio-vae-ltx"))
        self.assertEqual(classify_component_role("text-encoder", "t5xxl_fp8_e4m3fn"), ("text_encoder", "t5xxl"))
        self.assertEqual(classify_component_role("text-encoder", "umt5_xxl_fp8"), ("text_encoder", "umt5"))
        self.assertEqual(classify_component_role("text-encoder", "clip_l"), ("text_encoder", "clip_l"))
        self.assertEqual(classify_component_role("text-encoder", "clip_g"), ("text_encoder", "clip_g"))
        self.assertEqual(classify_component_role("text-encoder", "qwen3vl_32b_minimax_h3"), ("text_encoder", "qwen"))
        self.assertEqual(classify_component_role("lora", "cinematic_lora"), ("lora", None))
        self.assertEqual(classify_component_role("flux", "flux1-dev"), ("diffusion", "flux"))

    def test_auto_pairing_overrides_and_shared_encoder_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flux_p = _write_fake_safetensors(root / "flux1-dev.safetensors", ["double_blocks.0.weight"])
            ltx_p = _write_fake_safetensors(root / "ltx_2.5_dev.safetensors", ["transformer_blocks.0.weight"])
            flux_vae = _write_fake_safetensors(root / "flux_ae.safetensors", ["encoder.conv_in.weight", "decoder.conv_in.weight"])
            ltx_vae = _write_fake_safetensors(root / "ltx_vae.safetensors", ["decoder.conv_out.weight"])
            t5_p = _write_fake_safetensors(root / "t5xxl_fp8.safetensors", ["encoder.block.0.weight"])
            clip_l_p = _write_fake_safetensors(root / "clip_l.safetensors", ["text_model.embeddings.weight"])
            custom_vae = _write_fake_safetensors(root / "custom_vae.safetensors", ["encoder.conv_in.weight", "decoder.conv_in.weight"])

            records = []
            for idx, p in enumerate([flux_p, ltx_p, flux_vae, ltx_vae, t5_p, clip_l_p, custom_vae]):
                d = inspect_model_file(p).to_dict()
                d["id"] = f"m_{idx}"
                records.append(d)

            resolved = resolve_model_stacks(records)
            stacks = {s["architecture"]: s for s in resolved["stacks"]}

            # Both FLUX and LTX should be fully paired and ready.
            self.assertTrue(stacks["flux"]["ready"])
            self.assertEqual(stacks["flux"]["vae_path"], str(flux_vae))
            self.assertEqual(stacks["flux"]["text_encoders"], {"clip_l": str(clip_l_p), "t5xxl": str(t5_p)})

            self.assertTrue(stacks["ltx"]["ready"])
            self.assertEqual(stacks["ltx"]["vae_path"], str(ltx_vae))
            self.assertEqual(stacks["ltx"]["text_encoders"], {"t5xxl": str(t5_p)})

            # Override pinning
            flux_id = stacks["flux"]["model_id"]
            ov_resolved = resolve_model_stacks(records, overrides={flux_id: {"vae_path": str(custom_vae)}})
            ov_flux = next(s for s in ov_resolved["stacks"] if s["model_id"] == flux_id)
            self.assertEqual(ov_flux["vae_path"], str(custom_vae))

            # PipelineManager: cold load -> warm hit -> cross-family switch reusing t5xxl -> unload
            pm = PipelineManager()
            flux_stack = resolve_stack_for_request("flux", records)
            ltx_stack = resolve_stack_for_request("ltx", records)
            assert flux_stack is not None and ltx_stack is not None

            t1 = pm.prepare_transition(flux_stack)
            self.assertEqual(t1["action"], "cold_load")
            self.assertEqual(pm.status()["active_architecture"], "flux")

            t2 = pm.prepare_transition(flux_stack)
            self.assertEqual(t2["action"], "warm_hit")
            self.assertEqual(pm.status()["cache_hits"], 1)

            t3 = pm.prepare_transition(ltx_stack)
            self.assertEqual(t3["action"], "switched")
            self.assertIn("text_encoder:t5xxl", t3["reused_components"])
            self.assertIn("diffusion", t3["evicted_components"])
            self.assertIn("vae", t3["evicted_components"])
            self.assertEqual(pm.status()["switch_count"], 2)

            un = pm.unload_all()
            self.assertTrue(un["unloaded"])
            self.assertEqual(pm.status()["state"], "idle")

    def test_sd_cpp_command_includes_vae_encoders_and_lora(self) -> None:
        be = SdCppBackend()
        req = GenerationRequest(
            job_id="j1",
            task="t2i",
            prompt="sunset over ocean",
            model_path="models/flux.gguf",
            vae_path="models/ae.safetensors",
            text_encoders={"clip_l": "models/clip_l.safetensors", "t5xxl": "models/t5xxl.safetensors", "qwen": "models/qwen.gguf"},
            lora_paths=["models/loras/style.safetensors"],
        )
        cmd = be.build_command("sd-cli", req, Path("out.png"))
        self.assertIn("--vae", cmd)
        self.assertIn("models/ae.safetensors", cmd)
        self.assertIn("--clip_l", cmd)
        self.assertIn("--t5xxl", cmd)
        self.assertIn("--llm", cmd)
        self.assertIn("--lora-model-dir", cmd)

    def test_recommend_gpu_profile_nvidia_amd_intel(self) -> None:
        nv8 = recommend_gpu_profile({"nvidia": {"name": "RTX 4060", "vram_total_mib": 8192}, "packages": {"cuda": True, "diffusers": True}})
        self.assertEqual(nv8["vendor"], "nvidia")
        self.assertEqual(nv8["vram_profile"], "8gb-low")
        self.assertEqual(nv8["recommended_backend"], "torch_cuda")

        nv16 = recommend_gpu_profile({"nvidia": {"name": "RTX 4080 Super", "vram_total_mib": 16384}, "packages": {"cuda": True, "diffusers": True}})
        self.assertEqual(nv16["vram_profile"], "16gb-rtx4080")
        self.assertEqual(nv16["precision"], "bf16")

        nv24 = recommend_gpu_profile({"nvidia": {"name": "RTX 4090", "vram_total_mib": 24576}, "packages": {"cuda": True, "diffusers": True}})
        self.assertEqual(nv24["vram_profile"], "24gb-fast")

        amd = recommend_gpu_profile({"gpus": [{"name": "AMD Radeon RX 7900 XTX", "vram_mib": 24576}], "packages": {"directml": True, "diffusers": True}})
        self.assertEqual(amd["vendor"], "amd")
        self.assertEqual(amd["precision"], "fp16")
        self.assertEqual(amd["recommended_backend"], "torch_cuda")

        amd_vk = recommend_gpu_profile({"gpus": [{"name": "AMD Radeon 780M"}], "sd_cpp": "sd-cli.exe", "packages": {}})
        self.assertEqual(amd_vk["vendor"], "amd")
        self.assertEqual(amd_vk["recommended_backend"], "sd_cpp")

        intel = recommend_gpu_profile({"gpus": [{"name": "Intel Iris Xe Graphics"}], "packages": {}})
        self.assertEqual(intel["vendor"], "intel")
        self.assertEqual(intel["vram_profile"], "igpu-low")

    def test_rest_and_mcp_pipeline_endpoints(self) -> None:
        self.assertEqual(len(TOOLS), 42)
        names = {t["name"] for t in TOOLS}
        self.assertIn("pipeline_status", names)
        self.assertIn("switch_model_stack", names)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ltx_p = _write_fake_safetensors(root / "ltx_video.safetensors", ["transformer_blocks.0.weight"])
            t5_p = _write_fake_safetensors(root / "t5xxl.safetensors", ["encoder.block.0.weight"])
            ltx_vae = _write_fake_safetensors(root / "ltx_vae.safetensors", ["decoder.conv_out.weight"])

            cfg = EngineConfig(data_dir=root / "data")
            studio = MythicStudio(cfg)
            studio.import_model_path(str(ltx_p))
            studio.import_model_path(str(t5_p))
            studio.import_model_path(str(ltx_vae))

            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def get(path: str) -> dict:
                    with urlreq.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def post(path: str, payload: dict) -> dict:
                    req = urlreq.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlreq.urlopen(req, timeout=10) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                ov = get("/api/pipeline/status")
                self.assertEqual(len(ov["stacks"]), 1)
                self.assertTrue(ov["stacks"][0]["ready"])
                mid = ov["stacks"][0]["model_id"]

                # Override VAE
                ov_res = post("/api/pipeline/override", {"model_id": mid, "vae_path": str(ltx_vae)})
                self.assertEqual(ov_res["override"]["vae_path"], str(ltx_vae))

                # Switch via REST
                sw = post("/api/pipeline/switch", {"model_ref": mid})
                self.assertEqual(sw["manager"]["state"], "loaded")

                # Verify via MCP pipeline_status
                mcp_res = post(
                    "/mcp",
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "pipeline_status", "arguments": {}}},
                )
                self.assertEqual(mcp_res["result"]["structuredContent"]["manager"]["state"], "loaded")

                # Unload
                un = post("/api/pipeline/unload", {})
                self.assertTrue(un["unloaded"])
                self.assertEqual(un["manager"]["state"], "idle")
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
