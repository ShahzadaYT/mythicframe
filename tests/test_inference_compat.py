"""Tests for mix-and-match inference compatibility, audio/vision detection, and crash guards."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from engine.backends.base import GenerationRequest
from engine.backends.sd_cpp import SdCppBackend
from engine.backends.torch_cuda import _safe_inject_vae
from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.models import classify_component_role
from engine.pipeline import resolve_model_stacks, validate_override_pairing
from engine.server import MythicStudio


class TestInferenceCompatibility(unittest.TestCase):
    def test_detects_audio_vision_vocoder_and_music3(self) -> None:
        self.assertEqual(classify_component_role("unknown", "ltx_audio_vae_fp16"), ("audio_vae", "audio-vae-ltx"))
        self.assertEqual(classify_component_role("unknown", "ltx_vocoder_v1"), ("vocoder", "vocoder-ltx"))
        self.assertEqual(classify_component_role("unknown", "hifigan_vocoder"), ("vocoder", "vocoder-generic"))
        self.assertEqual(classify_component_role("unknown", "whisper_large_v3_turbo"), ("audio_encoder", "whisper"))
        self.assertEqual(classify_component_role("unknown", "hubert_base"), ("audio_encoder", "hubert"))
        self.assertEqual(classify_component_role("unknown", "clip_vision_h"), ("vision_encoder", "clip-vision"))
        self.assertEqual(classify_component_role("unknown", "siglip_so400m_patch14"), ("vision_encoder", "siglip"))
        self.assertEqual(classify_component_role("unknown", "music3_text_encoder"), ("text_encoder", "music3"))

    def test_mix_and_match_blocks_crashes_and_adapts(self) -> None:
        models = [
            {"id": "h3_1", "name": "MiniMax H3", "architecture": "minimax-h3", "path": "/m/minimax_h3.safetensors"},
            {"id": "flux_1", "name": "FLUX Dev", "architecture": "flux", "path": "/m/flux_dev.safetensors"},
            {"id": "z_1", "name": "Z-Image", "architecture": "z-image", "path": "/m/z_image.safetensors"},
            {"id": "wan_1", "name": "Wan 2.1", "architecture": "wan", "path": "/m/wan21.safetensors"},
            {"id": "vae_h3", "name": "H3 VAE", "architecture": "vae", "path": "/m/minimax_h3_vae.safetensors"},
            {"id": "vae_flux", "name": "FLUX VAE", "architecture": "vae", "path": "/m/flux_ae.safetensors"},
            {"id": "vae_sdxl", "name": "SDXL VAE", "architecture": "vae", "path": "/m/sdxl_vae.safetensors"},
            {"id": "enc_qwen", "name": "Qwen3 VL", "architecture": "text-encoder", "path": "/m/qwen3vl_32b.safetensors"},
            {"id": "enc_music3", "name": "Music3 Enc", "architecture": "text-encoder", "path": "/m/music3_encoder.safetensors"},
            {"id": "enc_t5", "name": "T5XXL", "architecture": "text-encoder", "path": "/m/t5xxl_fp8.safetensors"},
            {"id": "enc_clip_l", "name": "CLIP-L", "architecture": "text-encoder", "path": "/m/clip_l.safetensors"},
            {"id": "aud_vae", "name": "LTX Audio VAE", "architecture": "audio_vae", "path": "/m/ltx_audio_vae.safetensors"},
            {"id": "aud_enc", "name": "Whisper", "architecture": "audio_encoder", "path": "/m/whisper_large.safetensors"},
            {"id": "vis_enc", "name": "SigLIP", "architecture": "vision_encoder", "path": "/m/siglip_patch14.safetensors"},
            {"id": "voc_1", "name": "LTX Vocoder", "architecture": "vocoder", "path": "/m/ltx_vocoder.safetensors"},
        ]

        # 1. Music3 encoder on MiniMax H3 is blocked & auto-switched to Qwen.
        h3_val = validate_override_pairing("h3_1", models, {"text_encoders": {"primary": "/m/music3_encoder.safetensors"}})
        self.assertEqual(h3_val["compatibility"]["status"], "adapted")
        self.assertEqual(h3_val["effective_text_encoders"].get("qwen"), "/m/qwen3vl_32b.safetensors")
        self.assertTrue(any("music3" in w.lower() for w in h3_val["compatibility"]["warnings"]))

        # 2. 4-ch SDXL VAE on 16-ch FLUX is blocked & auto-switched to FLUX VAE.
        flux_val = validate_override_pairing("flux_1", models, {"vae_path": "/m/sdxl_vae.safetensors"})
        self.assertEqual(flux_val["compatibility"]["status"], "adapted")
        self.assertEqual(flux_val["effective_vae"], "/m/flux_ae.safetensors")
        self.assertTrue(any("4-ch" in w for w in flux_val["compatibility"]["warnings"]))

        # 3. Cross-family compatible: T5XXL into Wan's umt5 slot is adapted cleanly without blocking.
        wan_val = validate_override_pairing(
            "wan_1",
            models,
            {"text_encoders": {"primary": "/m/t5xxl_fp8.safetensors"}},
        )
        self.assertEqual(wan_val["compatibility"]["status"], "adapted")
        self.assertEqual(wan_val["effective_text_encoders"].get("umt5"), "/m/t5xxl_fp8.safetensors")

        # 4. Components include audio_encoders, vision_encoders, and vocoders.
        overview = resolve_model_stacks(models)
        comps = overview["components"]
        self.assertEqual(len(comps["audio_encoders"]), 1)
        self.assertEqual(len(comps["vision_encoders"]), 1)
        self.assertEqual(len(comps["vocoders"]), 1)

    def test_sd_cpp_command_normalizes_encoders_and_adds_vision_and_euler(self) -> None:
        be = SdCppBackend()
        req = GenerationRequest(
            job_id="j1",
            task="t2v",
            prompt="neon rain",
            model_path="/m/flux_dev.gguf",
            architecture="flux",
            vae_path="/m/flux_ae.safetensors",
            vision_encoder_path="/m/clip_vision_h.safetensors",
            text_encoders={
                "primary": "/m/t5xxl_fp8.safetensors",
                "secondary": "/m/clip_l.safetensors",
            },
            inference_preset={"scheduler": "flow_match_euler", "guidance_scale": 3.5},
        )
        cmd = be.build_command("sd-cli", req, Path("out.mp4"), steps=8)
        self.assertIn("--clip-vision", cmd)
        self.assertIn("--sampling-method", cmd)
        self.assertIn("euler", cmd)
        self.assertIn("--t5xxl", cmd)
        self.assertIn("--clip_l", cmd)
        self.assertIn("3.50", cmd)

    def test_safe_inject_vae_skips_channel_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_vae_path = Path(tmp) / "sdxl_vae.safetensors"
            fake_vae_path.write_bytes(b"fake")

            orig_vae = SimpleNamespace(config=SimpleNamespace(latent_channels=16))
            pipe = SimpleNamespace(vae=orig_vae)

            class FakeAutoencoderKL:
                @staticmethod
                def from_single_file(_path, torch_dtype=None):  # noqa: ARG004
                    return SimpleNamespace(config=SimpleNamespace(latent_channels=4))

            fake_diffusers = SimpleNamespace(AutoencoderKL=FakeAutoencoderKL)
            ok, note = _safe_inject_vae(pipe, str(fake_vae_path), None, fake_diffusers)
            self.assertFalse(ok)
            self.assertIsNotNone(note)
            self.assertIn("latent_channels mismatch", note)
            self.assertIs(pipe.vae, orig_vae)

    def test_mcp_validate_model_stack_tool(self) -> None:
        self.assertEqual(len(TOOLS), 41)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(data_dir=Path(tmp) / "data")
            studio = MythicStudio(cfg)
            try:
                res = studio.dispatch_tool("validate_model_stack", {"model_id": "missing_model", "override": {}})
                self.assertEqual(res["model_id"], "missing_model")
                self.assertIn("compatibility", res)
            finally:
                studio.close()


if __name__ == "__main__":
    unittest.main()
