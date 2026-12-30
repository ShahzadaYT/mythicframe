"""Model pickers, Auto, render settings and FP8 loading for the native engine (no GPU or weights needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

from engine.backends.base import GenerationResult, GpuBusy
from engine.config import EngineConfig
from engine.pipeline import distilled_steps, resolve_model_stacks, run_blocker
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
        _fake(m / "vae" / "Wan2_1_VAE.safetensors", {"decoder.conv1.weight": ("F32", [384, 16, 3, 3, 3])})
        _fake(m / "vae" / "Wan2_2_VAE.safetensors", {"decoder.conv1.weight": ("F32", [1024, 48, 3, 3, 3])})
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

    def test_h3_pairs_int8_encoder_and_leaves_the_speed_lora_to_the_user(self) -> None:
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
        self.assertEqual(stack["lora_paths"], [])  # 4 steps smears faces: only the Preview button uses it
        presets = {q["id"]: q for q in self.studio.quality_choices()["video"]}
        self.assertEqual({k: (q["steps"], len(q["lora_paths"]), q["model_id"] == stack["model_id"]) for k, q in presets.items()},
                         {"preview": (4, 1, True), "good": (14, 0, True), "best": (20, 0, True)})
        self.assertEqual(self.studio.quality_choices()["photo"], [])
        self.assertIn("audio_vae", stack["audio_vae_path"])
        self.assertIn("video_vae", stack["vae_path"])
        self.assertEqual(distilled_steps(presets["preview"]["lora_paths"]), 4)
        self.assertIsNone(distilled_steps(["C:/film_look.safetensors@0.8"]))

    def test_a_vae_made_for_another_model_is_replaced_by_the_right_one(self) -> None:
        choices = self._scan()
        vae = self.root / "models" / "vae"
        # Names that say nothing, or the wrong thing: only the file's insides tell.
        _fake(vae / "ema_vae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3, 3])})
        _fake(vae / "wan_mislabelled_vae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 4, 3, 3])})
        self.studio.scan_models_folder(str(self.root / "models"))
        for model, right in (("Wan2_2-TI2V-5B_fp8", "Wan2_2_VAE"), ("z-image-turbo_fp8", "ae")):
            mid = choices[model]["model_id"]
            for wrong in ("Wan2_1_VAE", "ema_vae", "wan_mislabelled_vae"):
                res = self.studio.set_model_override(mid, vae_path=str(vae / f"{wrong}.safetensors"), set_default=False)["validation"]
                self.assertEqual(Path(res["effective_vae"]).stem, right, (model, wrong))
                self.assertIn("not made for this model", res["compatibility"]["warnings"][0])
            self.assertIsNone({c["name"]: c["blocker"] for c in self.studio.model_choices()}[model])
        path = str(self.root / "models" / "diffusion_models" / "Wan2_2-TI2V-5B_fp8.safetensors")
        self.assertIn("needs the Wan 2.2 VAE", run_blocker("wan", path, str(vae / "Wan2_1_VAE.safetensors"), {"umt5": "x"}))

    def test_an_h3_folder_is_not_offered(self) -> None:
        (self.root / "Spark-H3").mkdir(parents=True)
        (self.root / "Spark-H3" / "model_index.json").write_text("{}")
        self.assertIn("a folder", run_blocker("minimax-h3", str(self.root / "Spark-H3"), None, None))

    def test_wan_5b_starts_with_its_speed_up_lora(self) -> None:
        # Without it the Turbo button's 4 steps give a nearly black clip.
        files = ["diffusion_models/Wan2_2-TI2V-5B_fp8.safetensors", "diffusion_models/wan2.1_i2v_480p_14B_fp8.safetensors", "loras/Wan2_2_5B_FastWanFullAttn_lora.safetensors"]
        models = [{"id": str(i), "name": Path(f).stem, "path": f"C:/m/{f}", "architecture": "wan"} for i, f in enumerate(files)]
        stacks = {s["name"]: s["lora_paths"] for s in resolve_model_stacks(models, {})["stacks"]}
        self.assertEqual(stacks["Wan2_2-TI2V-5B_fp8"], [f"C:/m/{files[2]}"])
        self.assertEqual(stacks["wan2.1_i2v_480p_14B_fp8"], [])

    def test_auto_remembers_photo_and_video_models_apart(self) -> None:
        self._scan()
        self.studio.model_choices = lambda: [
            {"model_id": i, "name": i, "architecture": a, "kind": k, "blocker": None}
            for i, a, k in (("dream", "sdxl", "photo"), ("sense", "sensenova", "photo"), ("z", "z-image", "photo"), ("ltx", "ltx", "video"), ("h3", "minimax-h3", "video"))
        ]
        for setting in ("default_pairing", "default_pairing_photo", "default_pairing_video"):
            self.studio.db.set_setting(setting, None)
        self.assertEqual(self.studio._auto_model("t2i"), "z")
        self.studio._remember_pairing("last_working_pairing", {"model_id": "sense", "kind": "photo"})
        self.studio._remember_pairing("last_working_pairing", {"model_id": "h3", "kind": "video"})
        self.assertEqual((self.studio._auto_model("t2i"), self.studio._auto_model("t2v")), ("sense", "h3"))
        self.studio._remember_pairing("default_pairing", {"model_id": "z", "kind": "photo"})
        self.studio._remember_pairing("default_pairing", {"model_id": "ltx", "kind": "video"})
        self.assertEqual((self.studio._auto_model("t2i"), self.studio._auto_model("t2v")), ("z", "ltx"))

    def test_loras_are_matched_to_models_and_picked_per_clip(self) -> None:
        self._scan()
        loras, z = self.root / "models" / "loras", "diffusion_model.layers.0.q"
        _fake(self.root / "models" / "diffusion_models" / "z-image-turbo_fp8.safetensors",
              {"cap_embedder.0.weight": ("F32", [2560]), "layers.0.q.weight": ("F8_E4M3", [64, 32])})
        good = _fake(loras / "style.safetensors", {f"{z}.lora_A.weight": ("F32", [4, 32]), f"{z}.lora_B.weight": ("F32", [64, 4])})
        wrong = _fake(loras / "wrong_size.safetensors", {f"{z}.lora_A.weight": ("F32", [4, 99]), f"{z}.lora_B.weight": ("F32", [64, 4])})
        packed = _fake(loras / "int8.safetensors", {f"{z}.lora_A.weight": ("I8", [4, 32]), f"{z}.lora_B.weight": ("I8", [64, 4])})
        self.studio.scan_models_folder(str(self.root / "models"))
        photo = self.studio._auto_model("t2i")
        self.assertEqual([x["name"] for x in self.studio.lora_choices()[photo]], ["style"])
        for bad in (wrong, packed, self.root / "unknown.safetensors"):
            with self.assertRaisesRegex(ValueError, "cannot be used"):
                self.studio.quick_create("a car", task="t2i", lora_paths=[str(bad)])
        cuda, seen = self.studio.registry._by_name["torch_cuda"], []

        def fake_generate(req, out_dir, progress_cb=None):
            seen.append((req.lora_paths, self.studio.pipeline.active_stack.stack_key))
            return GenerationResult("torch_cuda", good, None, 1.0, 1, {})

        with patch.object(cuda, "probe", return_value={"available": True, "reason": "mock"}), patch.object(cuda, "generate", fake_generate):
            self.studio.quick_create("a car", task="t2i", lora_paths=[f"{good}@0.6"])
            self.studio.quick_create("a car", task="t2i", lora_paths=[])
            self.studio._jobs.put(None)
            self.studio._worker.join(timeout=15)
        self.assertEqual([x[0] for x in seen], [[f"{good}@0.6"], []])
        self.assertNotEqual(seen[0][1], seen[1][1])  # another LoRA must not reuse the loaded pipeline
        self.assertEqual([distilled_steps([n]) for n in ("h3_hyperflow_8step_v1", "draft_2step", "GOLD_V3-step00004500", "style_v4_step600")], [8, 2, None, None])

    def test_sensenova_is_one_file_with_its_own_lora(self) -> None:
        self._scan()
        m, layer = self.root / "models", "language_model.model.layers.0.self_attn.q_proj"
        _fake(m / "diffusion_models" / "sensenova_u1.6_8b_mot_int8.safetensors",
              {f"{layer}.weight": ("I8", [64, 32]), f"{layer}_mot_gen.weight": ("I8", [64, 32]), "fm_modules.fm_head.conv2.weight": ("BF16", [8, 8])})
        lora = _fake(m / "loras" / "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors",
                     {f"diffusion_model.layers.0.self_attn.q_proj.lora_{k}.weight": ("BF16", s) for k, s in (("down", [4, 32]), ("up", [64, 4]))})
        self.studio.scan_models_folder(str(m))
        choice = next(c for c in self.studio.model_choices() if c["architecture"] == "sensenova")
        self.assertEqual((choice["kind"], choice["blocker"]), ("photo", None))
        stack = next(s for s in self.studio.get_pipeline_overview()["stacks"] if s["architecture"] == "sensenova")
        self.assertEqual((stack["vae_path"], stack["text_encoders"], stack["lora_paths"], stack["ready"]), (None, {}, [str(lora)], True))
        self.assertEqual([x["path"] for x in self.studio.lora_choices()[choice["model_id"]]], [str(lora)])
        self.assertNotEqual(self.studio._auto_model("t2i"), choice["model_id"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_sensenova_maths(self) -> None:
        import torch

        from engine.backends import native_sensenova as sn

        at = sn.timesteps(8)
        self.assertEqual((at[0], at[-1], len(at)), (0.0, 1.0, 9))
        self.assertAlmostEqual(at[4], 0.25)  # shift 3: half of the steps are spent on the first quarter
        self.assertEqual(sn._convert({"language_model.model.layers.3.mlp_mot_gen.up_proj.weight": 1, "layers.3.self_attn.q_proj.weight": 2}),
                         {"transformer_blocks.3.up_proj.weight": 1, "transformer_blocks.3.q_proj.weight": 2})
        # Words count on one by one, a photo of 2x3 cells shares one moment.
        self.assertEqual(sn.places([5, 6, 9, 9, 9, 9, 9, 9, 7], 9, [(2, 3)]).tolist(),
                         [[0, 1, 2, 2, 2, 2, 2, 2, 3], [0, 0, 0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 2, 0, 1, 2, 0]])
        self.assertEqual(sn.size_like((1500, 1000), 1024**2), (1248, 832))
        self.assertEqual(sn.edit_text("a<img><image>b", 1), "<image>\nab")
        self.assertEqual(sn.edit_text("mix", 2), "Image-1:<image>\nImage-2:<image>\nmix")
        x = torch.randn(1, 5, 2, 128)
        zero, place = torch.zeros(5), torch.arange(5)
        self.assertTrue(torch.equal(sn._turn(x, sn.ropes(zero, zero, zero)), x))
        turned = sn._turn(x, sn.ropes(place, zero, zero))
        self.assertTrue(torch.equal(turned[..., 64:], x[..., 64:]))
        self.assertTrue(torch.allclose(turned.norm(dim=-1), x.norm(dim=-1), rtol=0.02))

    def test_community_reference_model_can_be_chosen(self) -> None:
        dm = self.root / "models" / "diffusion_models"
        names = {"adaln_t_table": ("F32", [4, 8]), "audio_patch_proj.weight": ("F32", [8, 8]), "blocks.0.attn.out_proj.weight": ("I8", [8, 8])}
        own = _fake(dm / "minimax_h3_ref2va_int8.safetensors", names)
        other = _fake(dm / "Minimax-h3_Singularity_ref2va_int8.safetensors", {"model.diffusion_model." + k: v for k, v in names.items()})
        self.studio.scan_models_folder(str(self.root / "models"))
        self.assertEqual(Path(self.studio._reference_model()), own)
        self.assertEqual(Path(self.studio._reference_model("singularity")), other)
        self.assertIsNone(self.studio._reference_model("missing"))

    def test_reference_photos_reach_the_engine(self) -> None:
        self._scan()
        photo = self.root / "p.png"
        photo.write_bytes(b"png")
        model = next(c for c in self.studio.model_choices() if "Wan2_2" in c["name"])
        cuda, seen = self.studio.registry._by_name["torch_cuda"], []

        def fake_generate(req, out_dir, progress_cb=None):
            seen.append(req)
            return GenerationResult("torch_cuda", photo, None, 1.0, 1, {})

        with patch.object(cuda, "probe", return_value={"available": True, "reason": "mock"}), patch.object(cuda, "generate", fake_generate), \
                patch.object(self.studio, "model_choices", return_value=[{**model, "architecture": "minimax-h3"}]), \
                patch.object(self.studio, "_reference_model", return_value="C:/ref2va.safetensors"):
            res = self.studio.quick_create("the woman waves", task="t2v", reference_images=[{"path": str(photo), "name": "the woman"}])
            self.studio._jobs.put(None)
            self.studio._worker.join(timeout=15)
        self.assertIsNone(self.studio.db.get_job(res["job"]["id"])["error"])
        self.assertEqual((seen[0].reference_images, seen[0].reference_model_path), ([str(photo)], "C:/ref2va.safetensors"))
        self.assertIn("<Subject 1> is the woman in <Picture 1>.", seen[0].prompt)

    def test_running_render_stops_when_cancelled(self) -> None:
        self._scan()
        cuda, reached = self.studio.registry._by_name["torch_cuda"], []

        def fake_generate(req, out_dir, progress_cb=None):
            progress_cb(0.3)
            self.studio.db.cancel_job(req.job_id)
            progress_cb(0.4)
            reached.append(True)

        with patch.object(cuda, "probe", return_value={"available": True, "reason": "mock"}), patch.object(cuda, "generate", fake_generate):
            res = self.studio.quick_create("a car", task="t2v")
            self.studio._jobs.put(None)
            self.studio._worker.join(timeout=15)
        self.assertEqual((self.studio.db.get_job(res["job"]["id"])["state"], reached), ("cancelled", []))
        self.assertEqual(self.studio.retry_job(res["job"]["id"])["state"], "queued")

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"), "needs the GPU packages")
    def test_render_is_refused_on_a_card_that_is_too_small(self) -> None:
        self._scan()
        cuda = self.studio.registry._by_name["torch_cuda"]
        ready = {"available": True, "reason": "mock", "recommended_profile": "16gb-rtx4080", "vendor": "nvidia", "gpu_name": "mock"}
        with patch.object(cuda, "probe", return_value=ready), patch("engine.config._probe_nvidia_smi", return_value={"vram_free_mib": 3370, "vram_total_mib": 4096}):
            res = self.studio.quick_create("a car", task="t2v")
            self.studio._jobs.put(None)
            self.studio._worker.join(timeout=30)
        job = self.studio.db.get_job(res["job"]["id"])
        self.assertEqual(job["state"], "failed")
        self.assertIn("too small", job["error"])

    def _busy_card(self, cuda, free: list[int], rendered: list[str]):
        """A card another program fills: free holds what each look finds, the last value stays."""
        def fake_generate(req, out_dir, progress_cb=None):
            if free[0] < 5000:
                raise GpuBusy(free[0], 5000)
            rendered.append(req.job_id)
            return GenerationResult("torch_cuda", self.root / "x.png", None, 1.0, 1, {})

        def look():
            return {"vram_free_mib": free.pop(0) if len(free) > 1 else free[0], "vram_total_mib": 16376}

        for p in (patch.object(cuda, "probe", return_value={"available": True, "reason": "mock"}), patch.object(cuda, "generate", fake_generate),
                  patch("engine.config._probe_nvidia_smi", look), patch("engine.server.GPU_WAIT_SECONDS", 0.02)):
            p.start()
            self.addCleanup(p.stop)

    def _until(self, check) -> None:
        end = time.time() + 10
        while not check():
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.01)

    def test_renders_wait_for_a_full_card_and_then_all_run_in_order(self) -> None:
        self._scan()
        rendered: list[str] = []
        free = [3370]
        self._busy_card(self.studio.registry._by_name["torch_cuda"], free, rendered)
        jobs = [self.studio.quick_create("a car", task="t2v")["job"]["id"] for _ in range(3)]
        get = self.studio.db.get_job
        self._until(lambda: get(jobs[0])["admission"].get("status") == "waiting")
        self.assertEqual([get(j)["state"] for j in jobs], ["queued"] * 3)
        self.assertIn("3.3 GB of the graphics card is free", get(jobs[0])["admission"]["reasons"][0])
        self.assertRegex(self.studio.dispatch_tool("mf_job", {"action": "get", "job_id": jobs[0]})["waiting_for"], "3.3 GB.*finish now")
        self.assertIsNone(self.studio.dispatch_tool("mf_job", {"action": "get", "job_id": jobs[1]})["waiting_for"])
        self.studio.db.cancel_job(jobs[1])
        free[:] = [9000]
        self._until(lambda: get(jobs[2])["state"] == "done")
        self.assertEqual((rendered, get(jobs[0])["state"], get(jobs[1])["state"]), ([jobs[0], jobs[2]], "done", "cancelled"))
        self.assertNotEqual(get(jobs[0])["admission"].get("status"), "waiting")

    def test_a_render_waits_for_a_chat_model_to_leave_even_with_room_beside_it(self) -> None:
        from engine.backends.torch_cuda import _check_free_vram

        self._scan()
        card = {"vram_free_mib": 8000, "vram_total_mib": 16376, "chat_model": True}
        rendered: list[str] = []

        def generate(req, out_dir, progress_cb=None):
            _check_free_vram()
            rendered.append(req.job_id)
            return GenerationResult("torch_cuda", self.root / "x.png", None, 1.0, 1, {})

        self._busy_card(self.studio.registry._by_name["torch_cuda"], [8000], [])
        with patch("engine.config._probe_nvidia_smi", lambda: dict(card)), patch.object(self.studio.registry._by_name["torch_cuda"], "generate", generate), patch.object(self.studio, "_yield_external_llm") as asked:
            job = self.studio.quick_create("a car", task="t2v")["job"]["id"]
            get = self.studio.db.get_job
            self._until(lambda: get(job)["admission"].get("status") == "waiting")
            time.sleep(0.2)
            self.assertGreater(asked.call_count, 0)  # asks for the card again on every round, not only at the start
            self.assertEqual((get(job)["state"], rendered), ("queued", []))
            self.assertRegex(self.studio.dispatch_tool("mf_job", {"action": "get", "job_id": job})["waiting_for"], "chat model.*finish now")
            card["chat_model"] = False
            self._until(lambda: get(job)["state"] == "done")
            self.assertEqual(rendered, [job])
            card.update(chat_model=True, vram_free_mib=20000)  # a big card has room for both
            _check_free_vram()

    def test_a_waiting_render_can_be_stopped_and_survives_closing(self) -> None:
        self._scan()
        rendered: list[str] = []
        self._busy_card(self.studio.registry._by_name["torch_cuda"], [3370], rendered)
        get = self.studio.db.get_job
        first, second = (self.studio.quick_create("a car", task="t2v")["job"]["id"] for _ in range(2))
        self._until(lambda: get(first)["admission"].get("status") == "waiting")
        self.studio.db.cancel_job(first)
        self._until(lambda: get(second)["admission"].get("status") == "waiting")
        self.assertEqual(get(first)["state"], "cancelled")
        self.studio._closing.set()
        self.studio._jobs.put(None)
        self.studio._worker.join(timeout=5)
        self.assertFalse(self.studio._worker.is_alive())
        self.assertEqual((get(second)["state"], rendered), ("queued", []))
        self.assertIn(second, self.studio.db.recover_interrupted_jobs()["requeued_ids"])

    def test_ltx25_pairs_its_own_parts_and_older_ltx_files_stay_blocked(self) -> None:
        m, pre = self.root / "ltx", "model.diffusion_model."
        ltx25 = {pre + "keyframes_abs_pos_embedding": ("F32", [1]), pre + "transformer_blocks.0.attn1.to_q.weight": ("I8", [1, 1])}
        _fake(m / "diffusion_models" / "ltx-2.5-22b-distilled-int8.safetensors", ltx25)
        _fake(m / "diffusion_models" / "ltx-2.3-22b-dev-fp8.safetensors", {pre + "transformer_blocks.0.attn1.to_q.weight": ("F8_E4M3", [1, 1])})
        _fake(m / "vae" / "a-ltx-2.3-video-vae.safetensors", {"decoder.up_blocks.0.weight": ("F32", [1])})
        _fake(m / "vae" / "ltx-2.5-video-vae.safetensors", {"decoder.diff_blocks.0.weight": ("F32", [1])})
        _fake(m / "vae" / "a_minimax_h3_audio_vae.safetensors", {"decoder.x": ("F32", [1])})
        _fake(m / "vae" / "ltx-2.5-audio-vae.safetensors", {"vocoder.x": ("F32", [1])})
        _fake(m / "text_encoders" / "gemma_3_12b.safetensors", {"model.embed_tokens.weight": ("F32", [1, 1])})
        self.studio.scan_models_folder(str(m))
        blockers = {c["name"]: c["blocker"] for c in self.studio.model_choices()}
        self.assertIn("LTX 2.5 text encoder", blockers["ltx-2.5-22b-distilled-int8"])
        self.assertIn("only LTX 2.5", blockers["ltx-2.3-22b-dev-fp8"])
        _fake(m / "text_encoders" / "gemma4-12b-ltx-2.5.safetensors", {"text_embedding_projection.video_aggregate_embed.weight": ("F32", [1])})
        self.studio.scan_models_folder(str(m))
        self.assertIsNone({c["name"]: c["blocker"] for c in self.studio.model_choices()}["ltx-2.5-22b-distilled-int8"])
        stack = next(s for s in self.studio.get_pipeline_overview()["stacks"] if s["name"] == "ltx-2.5-22b-distilled-int8")
        self.assertIn("ltx-2.5-audio-vae", stack["audio_vae_path"])
        self.assertIn("ltx-2.5-video-vae", stack["vae_path"])
        self.assertIn("gemma4", stack["text_encoders"]["gemma"])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"), "needs the GPU packages")
    def test_ltx_window_attention_matches_a_position_by_position_version(self) -> None:
        import torch
        from engine.backends.native_ltx import _WindowAttention

        torch.manual_seed(0)
        size, kernel = (7, 9, 10), (3, 5, 5)
        q, k, v = (torch.randn(1, *size, 2, 8) for _ in range(3))

        class Attn:
            kernel_size, to_out = kernel, [torch.nn.Identity()]

            def project_qkv(self, _x):
                return q, k, v

        got = _WindowAttention()(Attn(), torch.zeros(1, *size, 16)).reshape(q.shape)
        for pos in ((0, 0, 0), (3, 4, 5), (6, 8, 9), (5, 7, 8)):
            box = [slice(s := min(max(p - n // 2, 0), full - n), s + n) for p, n, full in zip(pos, kernel, size)]
            keys, values = (x[0][tuple(box)].flatten(0, 2) for x in (k, v))
            weights = torch.einsum("hc,nhc->hn", q[(0, *pos)], keys).softmax(-1)
            self.assertTrue(torch.allclose(got[(0, *pos)], torch.einsum("hn,nhc->hc", weights, values), atol=1e-5), pos)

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


    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_quiet_sound_is_raised_without_clipping(self) -> None:
        import torch
        from engine.backends.torch_cuda import level_sound

        wave = torch.sin(torch.arange(24000) / 10).repeat(2, 1)
        level = lambda a: float(level_sound(a).pow(2).mean().sqrt())  # noqa: E731
        self.assertAlmostEqual(level(wave * 0.03), 0.1, places=2)
        self.assertTrue(torch.equal(level_sound(wave * 0.0005), wave * 0.0005))  # silence stays silent
        self.assertTrue(torch.equal(level_sound(wave * 0.9), wave * 0.9))
        spiky = wave * 0.02
        spiky[:, 5] = 0.8
        self.assertLessEqual(float(level_sound(spiky).abs().max()), 0.9)

    def test_quality_makes_real_720p_and_faster_profiles_stay_small(self) -> None:
        from types import SimpleNamespace

        from engine.backends.torch_cuda import VRAM_PROFILES, video_size_plan

        def size(profile, w, h, card="16gb-rtx4080", hires=False):
            plan = video_size_plan(SimpleNamespace(width=w, height=h, task="t2v", hires_fix=hires, finish_size=None), "ltx", profile, VRAM_PROFILES[card])
            return plan["gen_width"], plan["gen_height"], plan["upscale_needed"]

        self.assertEqual(size("quality", 1280, 720), (1280, 704, True))
        self.assertEqual(size("quality", 1280, 720, hires=True), (1280, 704, True))
        self.assertEqual(size("quality", 720, 1280), (704, 1280, True))
        self.assertEqual(size("quality", 1920, 1080), (1280, 704, True))
        self.assertEqual(size("quality", 1280, 704), (1280, 704, False))
        plan = video_size_plan(SimpleNamespace(width=1280, height=720, task="t2v", hires_fix=False, finish_size=None), "ltx", "quality", VRAM_PROFILES["16gb-rtx4080"])
        self.assertEqual((plan["target_width"], plan["target_height"]), (1280, 720))
        for profile in ("turbo", "fast", "balanced"):
            self.assertEqual(size(profile, 1280, 720), (704, 384, True))
        self.assertEqual(size("quality", 1280, 720, card="8gb-low")[2], True)


    def test_end_photo_line_follows_the_official_wording(self) -> None:
        from engine.prompt_compiler import end_photo_line

        self.assertTrue(end_photo_line(2, 8).endswith("Picture 2 (from Shot 1) aligns with the 8.00-second mark of the target video."))
        self.assertTrue(end_photo_line(1, 6).endswith("<Picture 1> (from [Shot 1]) aligns with the 6.00-second mark of the target video."))


if __name__ == "__main__":
    unittest.main()
