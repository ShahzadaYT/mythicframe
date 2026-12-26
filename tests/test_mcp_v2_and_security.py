"""Tests for MCP v2.3 (8-tool Core, Resources, Prompts, OpenAPI), Security Hardening, and Turbo-HD Boosters."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from urllib import error as urlerror
from urllib import request as urlrequest

from engine.backends.base import GenerationRequest
from engine.backends.sd_cpp import SdCppBackend
from engine.config import EngineConfig
from engine.mcp_server import CORE_TOOLS, TOOLS
from engine.pipeline import PromptEmbedCache, compute_turbo_hd_plan, snap_resolution_bucket
from engine.safety import is_allowed_host, is_allowed_origin, redact_secrets, validate_outbound_url
from engine.server import MythicStudio, create_http_server
from engine.timeline import hires_upscale_media


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict | None = None,
) -> tuple[int, dict, dict]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urlrequest.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urlrequest.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw": body}
            return exc.code, dict(exc.headers), parsed
        finally:
            exc.close()


class TestMcpV2SecurityAndSqueeze(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.studio = MythicStudio(EngineConfig(data_dir=self.data_dir))
        self.httpd = create_http_server(self.studio, host="127.0.0.1", port=0)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._t.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._t.join(timeout=2)
        self.studio.close()
        self._tmp.cleanup()

    def test_mcp_profiles_resources_prompts_and_openapi(self) -> None:
        code, hdrs, init_res = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        self.assertEqual(code, 200)
        self.assertEqual(hdrs.get("Mcp-Protocol-Version"), "2024-11-05")
        caps = init_res["result"]["capabilities"]
        self.assertIn("tools", caps)
        self.assertIn("resources", caps)
        self.assertIn("prompts", caps)

        _, _, core_list = _http_json(
            f"{self.base}/mcp?profile=core",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        self.assertEqual(len(core_list["result"]["tools"]), 8)
        self.assertEqual(len(CORE_TOOLS), 8)

        _, _, full_list = _http_json(
            f"{self.base}/mcp?profile=full",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        )
        self.assertEqual(len(full_list["result"]["tools"]), len(TOOLS))
        self.assertEqual(len(TOOLS), 42)

        # Call core router tools
        _, _, st_res = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mf_status", "arguments": {}}},
        )
        self.assertFalse(st_res["result"]["isError"])
        self.assertIn("model_count", st_res["result"]["structuredContent"])

        _, _, pr_res = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "mf_prompt", "arguments": {"story": "@maya walks in rain", "model": "ltx"}},
            },
        )
        self.assertFalse(pr_res["result"]["isError"])

        _, _, mod_res = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "mf_models", "arguments": {"action": "list"}},
            },
        )
        self.assertFalse(mod_res["result"]["isError"])

        # Resources
        _, _, res_list = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 7, "method": "resources/list"},
        )
        uris = [r["uri"] for r in res_list["result"]["resources"]]
        self.assertIn("mythicframe://status", uris)
        _, _, res_read = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 8, "method": "resources/read", "params": {"uri": "mythicframe://status"}},
        )
        self.assertEqual(res_read["result"]["contents"][0]["mimeType"], "application/json")

        # Prompts
        _, _, p_list = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 9, "method": "prompts/list"},
        )
        self.assertEqual(len(p_list["result"]["prompts"]), 4)
        _, _, p_get = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 10, "method": "prompts/get", "params": {"name": "cinematic_video", "arguments": {"idea": "neon street"}}},
        )
        self.assertTrue(len(p_get["result"]["messages"]) >= 1)

        # OpenAPI schema for ChatGPT Actions
        o_code, _, schema = _http_json(f"{self.base}/openapi.json")
        self.assertEqual(o_code, 200)
        self.assertEqual(schema["openapi"], "3.1.0")
        self.assertIn("/api/quick-create", schema["paths"])
        self.assertIn("/api/prompts/compile", schema["paths"])
        self.assertIn("/mcp", schema["paths"])

    def test_security_headers_and_guards(self) -> None:
        code, hdrs, _ = _http_json(f"{self.base}/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")
        self.assertIn("default-src 'self'", hdrs.get("Content-Security-Policy", ""))

        # DNS rebinding guard
        reb_code, _, _ = _http_json(f"{self.base}/api/health", headers={"Host": "evil.example"})
        self.assertEqual(reb_code, 403)

        # Cross-origin mutation guard
        x_code, _, _ = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(x_code, 403)

        # Helpers
        self.assertTrue(is_allowed_host("127.0.0.1:4200"))
        self.assertFalse(is_allowed_host("attacker.com"))
        self.assertTrue(is_allowed_origin(None))
        self.assertFalse(is_allowed_origin("https://attacker.com"))

        with self.assertRaises(ValueError):
            validate_outbound_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            validate_outbound_url("http://169.254.169.254/latest/meta-data/")
        self.assertEqual(validate_outbound_url("https://example.com/hook"), "https://example.com/hook")

        masked = redact_secrets("Authorization: Bearer sk-1234567890abcdef and access_token=tok99999")
        self.assertNotIn("sk-1234567890abcdef", masked)
        self.assertNotIn("tok99999", masked)

    def test_optional_bearer_token_auth(self) -> None:
        tok_httpd = create_http_server(self.studio, host="127.0.0.1", port=0, api_token="secret-mf-token-123")
        tok_port = tok_httpd.server_address[1]
        t = threading.Thread(target=tok_httpd.serve_forever, daemon=True)
        t.start()
        try:
            unauth_code, _, _ = _http_json(f"http://127.0.0.1:{tok_port}/api/models")
            self.assertEqual(unauth_code, 401)
            ok_code, _, _ = _http_json(
                f"http://127.0.0.1:{tok_port}/api/models",
                headers={"Authorization": "Bearer secret-mf-token-123"},
            )
            self.assertEqual(ok_code, 200)
            # /api/health stays accessible for liveness checks
            h_code, _, _ = _http_json(f"http://127.0.0.1:{tok_port}/api/health")
            self.assertEqual(h_code, 200)
        finally:
            tok_httpd.shutdown()
            tok_httpd.server_close()
            t.join(timeout=2)

    def test_engine_squeeze_helpers_and_upscale(self) -> None:
        self.assertEqual(snap_resolution_bucket(1000, 580, "ltx"), (992, 576))
        self.assertEqual(snap_resolution_bucket(1000, 580, "flux"), (992, 576))
        self.assertEqual(snap_resolution_bucket(1005, 505, "sdxl"), (1000, 504))

        plan = compute_turbo_hd_plan(1920, 1080, "t2v", "ltx", "turbo", hires_fix=True)
        self.assertTrue(plan["upscale_needed"])
        self.assertLess(plan["gen_width"], 1920)
        self.assertEqual((plan["target_width"], plan["target_height"]), (1920, 1080))

        cache = PromptEmbedCache(max_entries=2)
        k1 = cache.make_key("s1", "hello")
        cache.put(k1, "emb1")
        self.assertEqual(cache.get(k1), "emb1")
        self.assertEqual(cache.stats()["hits"], 1)

        be = SdCppBackend()
        cmd = be.build_command(
            "sd-cli",
            GenerationRequest(
                job_id="j1",
                task="t2i",
                prompt="test",
                width=1024,
                height=1024,
                model_path="model.gguf",
                architecture="flux",
                inference_preset={"scheduler": "flow_match_euler", "flow_shift": 3.0, "guidance_scale": 3.5},
            ),
            self.data_dir / "out.png",
        )
        self.assertIn("--diffusion-fa", cmd)
        self.assertIn("--flow-shift", cmd)

        if shutil.which("ffmpeg"):
            src_img = self.data_dir / "src.png"
            dst_img = self.data_dir / "dst.png"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x180", "-frames:v", "1", str(src_img)],
                check=True,
            )
            hires_upscale_media(src_img, dst_img, 640, 360)
            self.assertTrue(dst_img.is_file())
            self.assertGreater(dst_img.stat().st_size, 0)

    def test_parent_folder_scan_auto_pair_and_last_working_preset(self) -> None:
        import struct

        def _write_st(path: Path, header: dict) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            hb = json.dumps(header).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)

        root = self.data_dir / "ComfyModels"
        _write_st(root / "diffusion_models" / "my_ltx_v2.safetensors", {"transformer_blocks.0.attn.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}})
        _write_st(root / "vae" / "generic_decoder.safetensors", {"decoder.conv_in.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}})
        _write_st(root / "text_encoders" / "t5xxl_fp8.safetensors", {"encoder.block.0.weight": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]}})
        _write_st(root / "loras" / "cinematic_style.safetensors", {"lora_up.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}})
        _write_st(root / "clip_vision" / "my_vision_helper.safetensors", {"proj.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}})

        code, _, scan_res = _http_json(
            f"{self.base}/api/models/scan-folder",
            method="POST",
            payload={"path": str(root), "recursive": True},
        )
        self.assertEqual(code, 200)
        self.assertEqual(scan_res["scanned_count"], 5)
        counts = scan_res["counts_by_role"]
        self.assertEqual(counts["diffusion"], 1)
        self.assertEqual(counts["vae"], 1)
        self.assertEqual(counts["text_encoder"], 1)
        self.assertEqual(counts["lora"], 1)
        self.assertEqual(counts["vision"], 1)
        self.assertGreaterEqual(scan_res["auto_paired_count"], 1)
        self.assertIsNotNone(scan_res["default_pairing"])

        mid = scan_res["default_pairing"]["model_id"]
        # Save custom pairing as default
        c2, _, ov_res = _http_json(
            f"{self.base}/api/pipeline/override",
            method="POST",
            payload={
                "model_id": mid,
                "vae_path": str(root / "vae" / "generic_decoder.safetensors"),
                "lora_paths": [str(root / "loras" / "cinematic_style.safetensors")],
                "set_default": True,
            },
        )
        self.assertEqual(c2, 200)
        self.assertEqual(ov_res["default_pairing"]["model_id"], mid)

        # Switch stack -> records last_working_pairing
        c3, _, sw_res = _http_json(
            f"{self.base}/api/pipeline/switch",
            method="POST",
            payload={"model_ref": mid},
        )
        self.assertEqual(c3, 200)
        self.assertEqual(sw_res["last_working_pairing"]["model_id"], mid)

        # Regression: resolve_model_stacks preserves folder-inferred roles for generic filenames
        _, _, pipe_st = _http_json(f"{self.base}/api/pipeline/status")
        vis_names = [v["name"] for v in pipe_st["components"]["vision_encoders"]]
        lora_names = [l["name"] for l in pipe_st["components"]["loras"]]
        self.assertIn("my_vision_helper", vis_names)
        self.assertIn("cinematic_style", lora_names)

        # Regression: quick-create accepts hires_fix flag cleanly
        qc_code, _, qc_res = _http_json(
            f"{self.base}/api/quick-create",
            method="POST",
            payload={"prompt": "hi-res check", "task": "t2i", "hires_fix": True},
        )
        self.assertEqual(qc_code, 202)
        self.assertIn("job", qc_res)

        # Restore last working pairing via API
        c4, _, rst_res = _http_json(
            f"{self.base}/api/pipeline/use-last-working",
            method="POST",
            payload={},
        )
        self.assertEqual(c4, 200)
        self.assertEqual(rst_res["stack"]["model_id"], mid)
        self.assertEqual(rst_res["pipeline"]["default_pairing"]["model_id"], mid)

    def test_consumer_vram_and_ram_optimization_matrix(self) -> None:
        from engine.config import recommend_gpu_profile

        # 4 GB VRAM + 8 GB RAM
        p4_8 = recommend_gpu_profile(
            {
                "nvidia": {"name": "GTX 1650", "vram_total_mib": 4096},
                "memory": {"ram_total_gb": 8.0, "ram_tier": "8gb"},
                "packages": {"cuda": True, "diffusers": True},
                "sd_cpp": "sd-cli",
            }
        )
        self.assertEqual(p4_8["vram_profile"], "4gb-ultra-low")
        self.assertFalse(p4_8["keep_warm_cache"])
        self.assertEqual(p4_8["native_video_cap"], 480)
        self.assertEqual(p4_8["prompt_cache_max"], 4)
        self.assertEqual(p4_8["recommended_backend"], "sd_cpp")

        # 8 GB VRAM + 16 GB RAM
        p8_16 = recommend_gpu_profile(
            {
                "nvidia": {"name": "RTX 4060", "vram_total_mib": 8192},
                "memory": {"ram_total_gb": 16.0, "ram_tier": "16gb"},
                "packages": {"cuda": True, "diffusers": True},
            }
        )
        self.assertEqual(p8_16["vram_profile"], "8gb-low")
        self.assertTrue(p8_16["attention_slicing"])
        self.assertEqual(p8_16["prompt_cache_max"], 12)
        plan_8 = compute_turbo_hd_plan(1920, 1080, "t2v", "ltx", "balanced", hires_fix=False, native_cap=p8_16["native_video_cap"])
        self.assertTrue(plan_8["upscale_needed"])
        self.assertLessEqual(plan_8["gen_width"], 576)

        # 12 GB VRAM + 16 GB RAM
        p12_16 = recommend_gpu_profile(
            {
                "nvidia": {"name": "RTX 4070", "vram_total_mib": 12288},
                "memory": {"ram_total_gb": 16.0, "ram_tier": "16gb"},
                "packages": {"cuda": True, "diffusers": True},
            }
        )
        self.assertEqual(p12_16["vram_profile"], "12gb-balanced")
        self.assertFalse(p12_16["attention_slicing"])

        # 16 GB VRAM + 32 GB RAM
        p16_32 = recommend_gpu_profile(
            {
                "nvidia": {"name": "RTX 4080 Super", "vram_total_mib": 16384},
                "memory": {"ram_total_gb": 32.0, "ram_tier": "32gb+"},
                "packages": {"cuda": True, "diffusers": True},
            }
        )
        self.assertEqual(p16_32["vram_profile"], "16gb-rtx4080")
        self.assertTrue(p16_32["keep_warm_cache"])
        self.assertEqual(p16_32["prompt_cache_max"], 32)

        # sd_cpp flags per VRAM/RAM tier
        be = SdCppBackend()
        req = GenerationRequest(job_id="t1", task="t2i", prompt="test", width=512, height=512, model_path="m.gguf", architecture="flux")
        cmd_4gb = be.build_command("sd-cli", req, self.data_dir / "a.png", vram_gb=4.0, ram_tier="8gb")
        self.assertIn("--vae-on-cpu", cmd_4gb)
        self.assertIn("--offload-to-cpu", cmd_4gb)
        cmd_12gb = be.build_command("sd-cli", req, self.data_dir / "b.png", vram_gb=12.0, ram_tier="16gb")
        self.assertNotIn("--offload-to-cpu", cmd_12gb)
        self.assertIn("--vae-tiling", cmd_12gb)

    def test_v250_batch_upsert_poster_promote_and_qc_score(self) -> None:
        from engine.timeline import generate_poster_webp, score_reference_consistency

        # 1. Batch upsert in one SQLite transaction
        rows = self.studio.db.upsert_models_batch(
            [
                {
                    "name": "m_batch_1",
                    "path": str(self.data_dir / "b1.safetensors"),
                    "format": "safetensors",
                    "architecture": "flux",
                    "size_bytes": 100,
                    "sha256_fingerprint": "aaa1",
                },
                {
                    "name": "m_batch_2",
                    "path": str(self.data_dir / "b2.safetensors"),
                    "format": "safetensors",
                    "architecture": "ltx",
                    "size_bytes": 200,
                    "sha256_fingerprint": "bbb2",
                },
            ]
        )
        self.assertEqual(len(rows), 2)
        names = {r["name"] for r in self.studio.db.list_models()}
        self.assertTrue({"m_batch_1", "m_batch_2"}.issubset(names))

        # 2. Poster WebP/JPG + QC consistency scoring
        if shutil.which("ffmpeg"):
            vid = self.data_dir / "sample.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=navy:s=320x180:d=0.5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(vid),
                ],
                check=True,
            )
            poster = generate_poster_webp(vid, self.data_dir / "sample_poster.webp", width=160)
            self.assertIsNotNone(poster)
            self.assertTrue(poster.is_file())  # type: ignore[union-attr]

            qc_same = score_reference_consistency(poster, poster)  # type: ignore[arg-type]
            self.assertEqual(qc_same["score"], 100)
            self.assertEqual(qc_same["verdict"], "pass")

            # 3. Promote take to 1080p HD via REST + QC score via REST
            proj = self.studio.db.create_project("Promote Test")
            shot = self.studio.db.add_shot(proj["id"], "Draft", "neon alley", task="t2v", width=640, height=360, seed=77)
            job = self.studio.db.create_job(proj["id"], shot["id"])
            take = self.studio.db.create_take(
                shot_id=shot["id"],
                project_id=proj["id"],
                job_id=job["id"],
                backend="ffmpeg_local",
                media_path=str(vid),
                contact_sheet_path=None,
                duration_sec=0.5,
                render_ms=10,
                seed=77,
                provenance={},
            )
            p_code, _, p_res = _http_json(
                f"{self.base}/api/takes/{take['id']}/promote-hd",
                method="POST",
                payload={"resolution": "1080p", "steps": 14},
            )
            self.assertEqual(p_code, 202)
            self.assertEqual(p_res["locked_seed"], 77)
            self.assertEqual(p_res["resolution"], "1080p")
            # The faster profiles would only enlarge the draft's own pixels.
            self.assertEqual(p_res["accel_profile"], "quality")
            self.assertEqual((p_res["shot"]["width"], p_res["shot"]["height"]), (1920, 1080))

            q_code, _, q_res = _http_json(
                f"{self.base}/api/takes/{take['id']}/qc-score",
                method="POST",
                payload={"ref_path": str(poster)},
            )
            self.assertEqual(q_code, 200)
            self.assertGreaterEqual(q_res["score"], 90)
            self.assertEqual(q_res["verdict"], "pass")

    def test_a_burst_of_requests_is_not_refused(self) -> None:
        studio = MythicStudio(EngineConfig(data_dir=self.data_dir / "burst"))
        server = create_http_server(studio, port=0)  # nobody accepts yet, so every connection has to wait in line
        conns = []
        try:
            for _ in range(30):
                conns.append(socket.create_connection(server.server_address, timeout=2))
        finally:
            for c in conns:
                c.close()
            server.server_close()
            studio.close()

    def test_adding_to_a_missing_project_is_not_a_server_error(self) -> None:
        for action, payload in (("bible", {"kind": "character", "name": "x"}), ("shots", {"prompt": "x"})):
            code, _, _ = _http_json(f"{self.base}/api/projects/nope/{action}", method="POST", payload=payload)
            self.assertEqual(code, 404)

    def test_v260_zero_llm_director_blueprints_and_mcp(self) -> None:
        code, _, meta = _http_json(f"{self.base}/api/director/blueprints")
        self.assertEqual(code, 200)
        self.assertEqual(len(meta["blueprints"]), 6)

        p_code, _, plan = _http_json(
            f"{self.base}/api/director/plan",
            method="POST",
            payload={
                "story": "@maya waits in rain. Maya [whisper]: He knows we took it. @kai enters.",
                "blueprint_id": "noir_thriller",
                "model": "ltx-2.5",
                "location": "Rain-slicked rooftop",
            },
        )
        self.assertEqual(p_code, 200)
        self.assertEqual(len(plan["beats"]), 3)  # one shot for each thing that happens
        self.assertIn("Maya", plan["cast_list"])
        self.assertTrue(all(b.get("compiled_prompt") for b in plan["beats"]))

        s_code, _, shoot = _http_json(
            f"{self.base}/api/director/shoot",
            method="POST",
            payload={
                "title": "Rooftop Test",
                "story": "@maya waits in rain.",
                "blueprint_id": "noir_thriller",
                "beats": plan["beats"][:2],
                "resolution": "480p",
                "auto_queue": True,
            },
        )
        self.assertEqual(s_code, 201)
        self.assertEqual(shoot["queued_count"], 2)
        self.assertTrue(shoot["gate_task"]["requires_approval"])

        m_code, _, mcp_res = _http_json(
            f"{self.base}/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "mf_project",
                    "arguments": {
                        "action": "direct_blueprint",
                        "title": "MCP Film",
                        "blueprint": "product_commercial",
                        "story": "Sunlight hits an espresso machine.",
                        "auto_queue": False,
                    },
                },
            },
        )
        self.assertEqual(m_code, 200)
        self.assertFalse(mcp_res["result"]["isError"])
        self.assertEqual(mcp_res["result"]["structuredContent"]["shot_count"], 4)


if __name__ == "__main__":
    unittest.main()
