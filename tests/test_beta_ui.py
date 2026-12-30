import struct
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from urllib import request as urlrequest

from engine import drama, server, writer
from engine.config import EngineConfig


def test_writer_improve_words_new_kinds():
    for kind in ("mood", "camera", "style"):
        with patch.object(writer, "_ask", return_value={"better": f"enriched {kind} description"}) as mock_ask:
            out = writer.improve_words(kind, "dark rainy street", [], "mock-model")
            assert out == f"enriched {kind} description"
            mock_ask.assert_called_once()


def test_drama_max_clips_groups_18_lines():
    lines = [
        f"{'Maya' if i % 2 == 0 else 'Kai'} [tense]: Line number {i + 1}."
        for i in range(18)
    ]
    script = "\n".join(lines)

    full_beats = drama.plan_drama_beats(script)
    assert len(full_beats) == 18

    grouped_beats = drama.plan_drama_beats(script, max_clips=6)
    assert len(grouped_beats) == 6
    combined = " ".join(b["dialogue"] for b in grouped_beats)
    for i in range(18):
        assert f"Line number {i + 1}." in combined


def test_beta_ui_files_exist():
    beta_dir = Path(__file__).resolve().parents[1] / "ui" / "beta"
    for name in ("index.html", "styles.css", "core.js", "pages-create.js", "pages-story.js", "pages-library.js"):
        assert (beta_dir / name).is_file(), f"Missing {name}"


def test_smart_mix_and_batch_queue_helpers():
    choices = [
        {"model_id": "mdl_ltx", "name": "ltx-2.5", "architecture": "ltx", "kind": "video", "blocker": None},
        {"model_id": "mdl_h3_adult", "name": "PinkCherry_h3", "architecture": "minimax-h3", "kind": "video", "blocker": None},
        {"model_id": "mdl_h3", "name": "minimax_h3_fl2va", "architecture": "minimax-h3", "kind": "video", "blocker": None},
        {"model_id": "mdl_wan", "name": "wan2.2", "architecture": "wan", "kind": "video", "blocker": None},
    ]
    speech_shot = {"title": "Talk", "prompt": 'Maya says "Hello"', "options_json": "{}"}
    wide_shot = {"title": "Wide", "prompt": "Wide aerial shot over misty mountains", "options_json": "{}"}
    cutaway_shot = {"title": "Hands", "prompt": "Close view of a brass key on a wooden table", "options_json": "{}"}

    assert server.smart_mix_model_for_shot(speech_shot, choices) == "mdl_h3"
    assert server.smart_mix_model_for_shot(wide_shot, choices) == "mdl_ltx"
    assert server.smart_mix_model_for_shot(cutaway_shot, choices) == "mdl_wan"
    wan = {"name": "a", "architecture": "wan", "kind": "video", "blocker": None}
    halves = [{**wan, "model_id": "low", "helper": True}, {**wan, "model_id": "words", "starts": "text"}]
    assert server.smart_mix_model_for_shot(cutaway_shot, halves) == "words"  # never a second half by itself
    assert server.smart_mix_model_for_shot(cutaway_shot, [*halves, choices[3]]) == "mdl_wan"

    interleaved = [
        {"id": "s1", "model_name": "mdl_h3", "options_json": "{}"},
        {"id": "s2", "model_name": "mdl_ltx", "options_json": "{}"},
        {"id": "s3", "model_name": "mdl_h3", "options_json": "{}"},
        {"id": "s4", "model_name": "mdl_wan", "options_json": "{}"},
        {"id": "s5", "model_name": "mdl_ltx", "options_json": "{}"},
    ]
    assert [s["id"] for s in server.order_shots_for_queue(interleaved, False)] == ["s1", "s2", "s3", "s4", "s5"]
    assert [s["id"] for s in server.order_shots_for_queue(interleaved, True)] == ["s1", "s3", "s2", "s5", "s4"]

    chained = [dict(interleaved[0]), {**interleaved[1], "options_json": json.dumps({"continues": True})}, dict(interleaved[2])]
    assert [s["id"] for s in server.order_shots_for_queue(chained, True)] == ["s1", "s2", "s3"]
    film = [{"id": i, "model_name": m, "options_json": json.dumps({"continues": c})} for i, m, c in (("a", "h3", False), ("b", "wan", False), ("c", "wan", True), ("d", "h3", False), ("e", "wan", False))]
    assert [s["id"] for s in server.order_shots_for_queue(film, True)] == ["a", "d", "b", "c", "e"]  # c stays behind b


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urlrequest.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urlrequest.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_full_http_e2e_beta_and_main(tmp_path: Path):
    cfg = EngineConfig()
    cfg.data_dir = tmp_path / "data"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    studio = server.MythicStudio(cfg)
    httpd = server.create_http_server(studio, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Both Main (/) and Beta (/beta) serve cleanly
        for path, needle in [("/", "MythicFrame"), ("/beta", "b-topbar"), ("/pro", "data-pro"), ("/beta/core.js", "peoplePicker"), ("/beta/styles.css", ".b-studio-grid")]:
            with urlrequest.urlopen(f"{base}{path}", timeout=5) as r:
                assert r.status == 200
                assert needle in r.read().decode("utf-8")

        # 2. Character CRUD
        st, char = _http_json(f"{base}/api/personas", "POST", {"name": "E2E Maya", "traits": "short black hair"})
        assert st in (200, 201)
        st, plist = _http_json(f"{base}/api/personas")
        assert st == 200 and any(p["id"] == char["id"] for p in plist["personas"])
        st, dchar = _http_json(f"{base}/api/personas/{char['id']}", "DELETE")
        assert st == 200 and dchar["deleted"] is True

        # 3. Short Drama with max_clips=6 grouping
        st, ser = _http_json(f"{base}/api/drama/series", "POST", {"title": "E2E Series", "genre": "Thriller"})
        assert st in (200, 201)
        script = "\n".join(f"Maya [tense]: Line {i}" for i in range(18))
        st, ep = _http_json(f"{base}/api/drama/series/{ser['id']}/episodes", "POST", {"episode_number": 1, "title": "Ep 1", "script": script, "max_clips": 6})
        assert st in (200, 201)
        assert len(ep["beats"]) == 6

        # 4. Smart Mix + Batched Queue on Long Video project + Shot/Project Delete
        st, proj = _http_json(f"{base}/api/projects", "POST", {"name": "E2E Film"})
        assert st in (200, 201)
        s1 = studio.db.add_shot(proj["id"], "Wide", "Wide mountain valley at dawn", task="t2v", duration_sec=4)
        s2 = studio.db.add_shot(proj["id"], "Talk", 'Maya says "Wait for me"', task="t2v", duration_sec=4)
        s3 = studio.db.add_shot(proj["id"], "Wide 2", "Calm river flowing through forest", task="t2v", duration_sec=4)

        mock_choices = [
            {"model_id": "mdl_ltx", "name": "ltx-2.5", "architecture": "ltx", "kind": "video", "blocker": None},
            {"model_id": "mdl_h3", "name": "minimax_h3", "architecture": "minimax-h3", "kind": "video", "blocker": None},
        ]
        enqueued: list[tuple[str, str | None]] = []

        def fake_enqueue(shot_id: str, backend: str = "auto", quality: str = "", fresh: bool = False, finish: str = ""):
            sh = studio.db.get_shot(shot_id)
            assert finish == "1440p"
            enqueued.append((shot_id, sh["model_name"] if sh else None))
            return {"id": f"job_{shot_id}", "shot_id": shot_id, "state": "queued"}

        with patch.object(studio, "model_choices", return_value=mock_choices), patch.object(studio, "enqueue_shot", side_effect=fake_enqueue):
            st, res = _http_json(f"{base}/api/projects/{proj['id']}/long-video", "POST", {"quality": "good", "smart_mix": True, "batch_by_model": True, "finish": "1440p"})
            assert st == 202 and res["queued_count"] == 3
            assert enqueued == [(s1["id"], "mdl_ltx"), (s3["id"], "mdl_ltx"), (s2["id"], "mdl_h3")]

        st, dshot = _http_json(f"{base}/api/shots/{s1['id']}", "DELETE")
        assert st == 200 and dshot["deleted"] is True
        st, dproj = _http_json(f"{base}/api/projects/{proj['id']}", "DELETE")
        assert st == 200 and dproj["deleted"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        studio.close()


def test_adult_only_regex_covers_installed_nsfw_models():
    from engine.pipeline import ADULT_ONLY

    assert ADULT_ONLY.search("PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned")
    assert ADULT_ONLY.search("qwen-image-2.1-omni-v0.2-INT8-ConvRot-comfy")
    assert ADULT_ONLY.search("unstableRevolution_V3Fp16")
    assert not ADULT_ONLY.search("z-image-turbo_fp8_scaled_e5m2_KJ")
    assert not ADULT_ONLY.search("ltx-2.5-22b-distilled-transformer-comfy-int8-convrot")


def test_smart_mix_respects_allow_nsfw_flag():
    from engine.server import smart_mix_model_for_shot

    choices = [
        {"kind": "video", "architecture": "minimax-h3", "model_id": "h3-sfw", "name": "minimax_h3_fl2va_pruned_int8_convrot", "blocker": None},
        {"kind": "video", "architecture": "minimax-h3", "model_id": "h3-nsfw", "name": "PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned", "blocker": None},
        {"kind": "video", "architecture": "ltx", "model_id": "ltx-1", "name": "ltx-2.5-22b", "blocker": None},
    ]
    speech_shot = {"title": "Shot 1", "prompt": 'Maya says "Wait."', "options_json": "{}"}
    assert smart_mix_model_for_shot(speech_shot, choices, allow_nsfw=False) == "h3-sfw"
    assert smart_mix_model_for_shot(speech_shot, choices, allow_nsfw=True) == "h3-nsfw"


def test_character_for_skips_script_headings(tmp_path):
    from engine.config import EngineConfig
    from engine.server import MythicStudio

    cfg = EngineConfig()
    cfg.data_dir = tmp_path / "data"
    studio = MythicStudio(cfg)
    try:
        skipped_1 = studio.character_for("Scene 4")
        skipped_2 = studio.character_for("Camera angle")
        real = studio.character_for("Maya", traits="dark coat")

        assert skipped_1["id"] == ""
        assert skipped_2["id"] == ""
        assert real["id"] != ""
        names = [p["name"] for p in studio.db.list_personas()]
        assert "Maya" in names
        assert "Scene 4" not in names
        assert "Camera angle" not in names
    finally:
        studio.close()


def test_merge_personas_links_photos_and_dedupes_traits(tmp_path):
    from engine.config import EngineConfig
    from engine.server import MythicStudio

    cfg = EngineConfig()
    cfg.data_dir = tmp_path / "data"
    studio = MythicStudio(cfg)
    try:
        fahira = studio.db.create_persona("Fahira", "", traits="long dark wavy hair", wardrobe="cream dress")
        studio.db.update_persona(fahira["id"], face_media=str(tmp_path / "fahira.jpg"))
        ines = studio.db.create_persona("Ines", "", traits="long dark wavy hair, gold hoop earrings", wardrobe="white robe")
        studio.db.update_persona(ines["id"], face_media=str(tmp_path / "ines_closeup.jpg"))

        merged = studio.db.merge_personas(fahira["id"], [ines["id"]])
        assert merged is not None
        assert studio.db.get_persona(ines["id"]) is None
        assert "gold hoop earrings" in merged["traits"]
        assert merged["traits"].lower().count("long dark wavy hair") == 1
        assert "white robe" in merged["wardrobe"]
        assert any(it.get("media_path") == str(tmp_path / "ines_closeup.jpg") for it in merged["items"])
    finally:
        studio.close()


def test_persona_body_and_part_references(tmp_path):
    from engine.config import EngineConfig
    from engine.server import MythicStudio

    cfg = EngineConfig()
    cfg.data_dir = tmp_path / "data"
    studio = MythicStudio(cfg)
    try:
        p = studio.db.create_persona("Fahira", "", traits="dark wavy hair")
        updated = studio.db.update_persona(p["id"], body_preset="Slender", marks="gold hoop earrings")
        assert updated["body_preset"] == "Slender"
        assert updated["marks"] == "gold hoop earrings"

        body_path = str(tmp_path / "body.jpg")
        studio.db.update_persona(p["id"], body_media=body_path)
        item = studio.db.add_dataset_item(p["id"], "Hands / Arms", "gold bracelet", media_path=str(tmp_path / "hands.jpg"))
        full = studio.db.get_persona(p["id"])
        assert full["body_media"] == body_path
        assert len(full["items"]) == 1
        assert full["items"][0]["label"] == "Hands / Arms"

        assert studio.db.delete_dataset_item(item["id"]) is True
        assert studio.db.get_persona(p["id"])["items"] == []
    finally:
        studio.close()


def test_qwen_scene_prompt_respects_adult_and_sfw_prompts():
    from engine.scenes import scene_prompt

    sfw = scene_prompt("Fahira walking in a sunlit cafe", ["Fahira"], "qwen-image")
    assert "chest and hips are covered" in sfw

    bikini = scene_prompt("Fahira on a beach in a red bikini", ["Fahira"], "qwen-image")
    naked = scene_prompt("Fahira naked in warm candlelight", ["Fahira"], "qwen-image")
    assert "chest and hips are covered" not in bikini
    assert "chest and hips are covered" not in naked

    short_naked = scene_prompt("naked", ["Fahira"], "qwen-image")
    assert "chest and hips are covered" not in short_naked

    with_body = scene_prompt("naked", ["Fahira"], "qwen-image", has_body_ref=True, body_desc="Hourglass figure")
    assert "Fahira (Hourglass figure)" in with_body
    assert "picture 1 for Fahira's exact full-body figure" in with_body
    assert "picture 2 for Fahira's exact face" in with_body


def test_header_rejects_corrupt_or_non_safetensors_without_oom(tmp_path):
    import pytest
    from engine.pipeline import _file_notes, _header

    fake_pt = tmp_path / "bad_lora.pt"
    fake_pt.write_bytes(b"\xff" * 64)
    with pytest.raises(ValueError, match="not a safetensors"):
        _header(str(fake_pt), 1.0)
    assert _file_notes(str(fake_pt)) == {}

    corrupt_st = tmp_path / "corrupt.safetensors"
    corrupt_st.write_bytes(b"\xff" * 16)
    with pytest.raises(ValueError, match="invalid safetensors header size"):
        _header(str(corrupt_st), 1.0)
    assert _file_notes(str(corrupt_st)) == {}


def test_zero_ai_edit_tools(tmp_path):
    import shutil
    import subprocess
    import pytest
    from engine.timeline import process_zero_ai_edit

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(src),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    trimmed = process_zero_ai_edit(src, tmp_path / "trim.mp4", "trim", {"start_sec": 0.2, "end_sec": 1.2})
    assert trimmed["bytes"] > 1024

    sped = process_zero_ai_edit(src, tmp_path / "speed.mp4", "speed", {"speed": 2.0})
    assert sped["bytes"] > 1024

    rev = process_zero_ai_edit(src, tmp_path / "rev.mp4", "reverse")
    assert rev["bytes"] > 1024

    ref = process_zero_ai_edit(src, tmp_path / "reframe.mp4", "reframe", {"aspect": "9:16"})
    assert ref["bytes"] > 1024

    png = process_zero_ai_edit(src, tmp_path / "frame.png", "grab_frame", {"at_sec": 0.5})
    assert png["is_image"] is True and png["bytes"] > 500


def test_writer_extract_json_handles_fences_and_preamble():
    assert writer._extract_json('```json\n{"kind":"photo","better":"ok"}\n```') == {"kind": "photo", "better": "ok"}
    assert writer._extract_json('Here you go:\n{"kind":"clip","better":"A boat"} Thanks!') == {"kind": "clip", "better": "A boat"}


def test_writer_prefers_tandemind_when_available_and_falls_back(monkeypatch):
    monkeypatch.setattr(writer, "tandemind_available", lambda force=False: True)
    monkeypatch.setattr(writer, "installed", lambda: [])
    monkeypatch.setattr(writer, "_lent", False)
    monkeypatch.setattr(writer, "tandemind_status", lambda: {"installed_models": []})
    assert writer.writer_model(None) == writer.TANDEMIND_CLOUD
    monkeypatch.setattr(writer, "tandemind_status", lambda: {"installed_models": [{"id": writer.TANDEMIND_LOCAL_MODEL_ID}]})
    assert writer.writer_model(None) == writer.TANDEMIND_LOCAL
    monkeypatch.setattr(writer, "_lent", True)  # a render has the card
    assert writer.writer_model(None) == writer.TANDEMIND_CLOUD
    assert writer.writer_model(writer.TANDEMIND_LOCAL) == writer.TANDEMIND_LOCAL
    assert writer.writers()[:2] == [writer.TANDEMIND_CLOUD, writer.TANDEMIND_LOCAL]

    monkeypatch.setattr(writer, "tandemind_available", lambda force=False: False)
    assert writer.writer_model(writer.TANDEMIND_CLOUD) != writer.TANDEMIND_CLOUD


def test_vram_coordinator_calls_on_acquire_baton_pass(tmp_path):
    from engine.safety import VramCoordinator

    seen: list[tuple[str, int]] = []
    coord = VramCoordinator(lock_file=tmp_path / "gpu.lock", on_acquire=lambda jid, mib: seen.append((jid, mib)))
    assert coord.acquire_gpu("job_test", 4096) is True
    assert seen == [("job_test", 4096)]
    coord.release_gpu("job_test")


def test_wan_a14b_gguf_distilled_steps_pair_and_blocker(tmp_path, monkeypatch):
    from engine.backends import native_loader
    from engine.pipeline import distilled_steps, lora_blocker, run_blocker

    hi = tmp_path / "wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M.gguf"
    lo = tmp_path / "wan2.2_i2v_A14b_low_noise_lightx2v_4step_720p_260412-Q4_K_M.gguf"
    vae = tmp_path / "wan_2.1_vae.safetensors"
    enc = tmp_path / "umt5_xxl_fp16.safetensors"
    hi.write_bytes(b"GGUF")
    lo.write_bytes(b"GGUF")
    vae.write_bytes(b"{}")
    enc.write_bytes(b"{}")

    assert distilled_steps([], str(hi)) == 4
    assert native_loader._find_wan_pair(str(hi)) == (str(hi), str(lo))
    assert native_loader._find_wan_pair(str(lo)) == (str(hi), str(lo))

    monkeypatch.setattr("engine.pipeline.vae_fits", lambda arch, m, v: True)
    assert run_blocker("wan", str(hi), str(vae), {"umt5": str(enc)}) is None

    # Matched by the layers inside, whatever the file is called.
    layer = "blocks.0.self_attn.k"
    text = lambda t: struct.pack("<Q", len(t)) + t.encode()
    hi.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + text(f"{layer}.weight") + struct.pack("<I2QIQ", 2, 5120, 5120, 12, 0))
    for name, width, blocker in (("action-W22-T2V-HN-v1", 5120, None), ("wan2.2-5b", 3072, "made for a different model")):
        head = json.dumps({f"lora_unet_{layer.replace('.', '_')}.lora_down.weight": {"dtype": "F16", "shape": [4, width], "data_offsets": [0, 0]}}).encode()
        (tmp_path / f"{name}.safetensors").write_bytes(struct.pack("<Q", len(head)) + head)
        assert lora_blocker(str(tmp_path / f"{name}.safetensors"), str(hi)) == blocker


def test_short_model_label_maps_installed_models():
    assert server._short_model_label("PinkCherry_hybrid_v1.8_int8_minimax_h3_pruned.safetensors") == "PinkCherry [18+]"
    assert server._short_model_label("wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M.gguf") == "Wan 2.2 A14B"
    assert server._short_model_label("qwen-image-2.1-omni-v0.2-INT8-ConvRot-comfy.safetensors") == "Qwen-Image 2.1 [18+]"
    assert server._short_model_label("z-image-turbo_fp8_scaled_e5m2_KJ.safetensors") == "Z-Image Turbo"


def test_expand_wan_lora_pairs_matches_h_and_l(tmp_path):
    from engine.backends import native_loader

    hi = tmp_path / "NSFW-22-H-e8.safetensors"
    lo = tmp_path / "NSFW-22-L-e8.safetensors"
    hi.write_bytes(b"{}")
    lo.write_bytes(b"{}")
    paired = native_loader._expand_wan_lora_pairs([f"{hi}@0.8"])
    assert paired == [f"{hi}@0.8", f"{lo}@0.8"]


def test_analyze_reference_video_extracts_frames_and_maps_avatars(tmp_path, monkeypatch):
    import subprocess
    from engine import video_analyzer

    clip = tmp_path / "ref.mp4"
    subprocess.run(
        [
            video_analyzer._ffbin("ffmpeg"), "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=320x480:d=1.5:r=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(clip),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    monkeypatch.setattr(
        writer,
        "_ask",
        lambda *a, **kw: {
            "summary": "Fahira and Billy walk by the pool.",
            "style": "Cinematic",
            "combined_prompt": "Fahira and Billy walk by a sunlit pool.",
            "shots": [{"start_sec": 0.0, "duration_sec": 1.5, "prompt": "Fahira and Billy walk.", "camera": "Tracking", "characters": ["Fahira", "Billy"], "recommended_model": "wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412-Q4_K_M"}],
        },
    )
    out = video_analyzer.analyze_reference_video(
        clip,
        personas=[{"name": "Fahira", "traits": "long dark hair"}, {"name": "Billy", "traits": "short beard"}],
        writer_model="Tandemind · Qwen4 35B (Local)",
    )
    assert out["keyframes_analyzed"] >= 1
    assert out["aspect"] == "9:16"
    assert out["has_audio"] is True
    assert "Fahira" in out["combined_prompt"]
    assert len(out["shots"]) == 1


def test_borrowing_the_card_works_with_new_and_older_tandemind(monkeypatch):
    calls: list[dict] = []
    reply: dict = {"lent": True}
    monkeypatch.setattr(writer, "_lent", False)
    monkeypatch.setattr(writer, "tandemind_available", lambda force=False: True)
    monkeypatch.setattr(writer, "tandemind_status", lambda: {"engine": {"status": "ready", "model": {"id": "my-model"}}})
    monkeypatch.setattr(writer, "_tandemind_mcp", lambda tool, args, timeout=8.0: calls.append(args) or (reply if "lend_seconds" in args else {}))
    assert writer.tandemind_borrow() == "lent" and writer._lent
    writer.tandemind_give_back("lent")
    assert calls == [{"lend_seconds": 120}, {"lend_seconds": 0}] and not writer._lent
    calls.clear()
    reply.clear()  # an older Tandemind does not know the word
    assert writer.tandemind_borrow() == "my-model"
    writer.tandemind_give_back("my-model")
    assert calls == [{"lend_seconds": 120}, {"unload": True}, {"model_id": "my-model"}]


def test_private_words_and_pictures_never_go_to_the_cloud(monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(writer, "tandemind_status", lambda: {})
    monkeypatch.setattr(writer, "_lent", False)
    monkeypatch.setattr(writer, "_ask_tandemind", lambda model, *a, **k: asked.append(model) or {"ok": 1})
    monkeypatch.setattr(writer, "_ask_unsloth", lambda model, *a, **k: asked.append(model) or {"ok": 1})
    writer._ask(writer.TANDEMIND_CLOUD, "s", "A baker holds a loaf", {}, 10)
    writer._ask(writer.TANDEMIND_CLOUD, "s", "Keep this private: my diary", {}, 10)
    writer._ask(writer.TANDEMIND_CLOUD, "s", "Look at this", {}, 10, files=[b"x"])
    monkeypatch.setattr(writer, "_lent", True)  # a render has the card: do not wait for the local model
    writer._ask(writer.TANDEMIND_CLOUD, "s", "Keep this private: my diary", {}, 10)
    assert asked == [writer.TANDEMIND_CLOUD, writer.TANDEMIND_LOCAL, writer.UNSLOTH, writer.UNSLOTH]


def test_it_says_which_model_really_answered(monkeypatch):
    monkeypatch.setattr(writer, "tandemind_status", lambda: {})
    monkeypatch.setattr(writer, "_lent", False)
    monkeypatch.setattr(writer, "_ask_tandemind", lambda *a, **k: {"ok": 1})
    monkeypatch.setattr(writer, "_ask_unsloth", lambda *a, **k: {"ok": 1})
    writer._ask(writer.TANDEMIND_LOCAL, "s", "A baker", {}, 10)
    assert writer.answered_by() == writer.TANDEMIND_LOCAL

    def busy(*a, **k):
        raise RuntimeError("busy")

    monkeypatch.setattr(writer, "_ask_tandemind", busy)
    writer._ask(writer.TANDEMIND_LOCAL, "s", "A baker", {}, 10)
    assert writer.answered_by() == writer.UNSLOTH

    # Another program works on the card: Qwen would keep the question waiting, so it is not asked.
    monkeypatch.setattr(writer, "_ask_tandemind", lambda *a, **k: pytest.fail("asked Qwen while the card is taken"))
    monkeypatch.setattr(writer, "tandemind_status", lambda: {"engine": {"card": {"by": "Blender"}}})
    writer._ask(writer.TANDEMIND_LOCAL, "s", "A baker", {}, 10)
    assert writer.answered_by() == writer.UNSLOTH
    assert writer.card_user() == "Blender"


def test_status_answers_while_the_card_is_being_freed(tmp_path):
    from engine.safety import VramCoordinator

    seen: list[bool] = []
    coord = VramCoordinator(lock_file=tmp_path / "gpu.lock", on_acquire=lambda *_: seen.append(coord.status()["busy"]))
    assert coord.acquire_gpu("job", 1) and seen == [True]


def test_mf_status_and_mf_project_expose_saved_characters(tmp_path):
    cfg = server.EngineConfig(data_dir=tmp_path / "mf")
    studio = server.MythicStudio(cfg)
    try:
        p = studio.db.create_persona("Fahira", "", traits="long dark hair", body_preset="Curvy hourglass")
        st = studio.dispatch_tool("mf_status", {})
        chars = st["characters"]
        assert len(chars) == 1 and chars[0]["id"] == p["id"] and chars[0]["name"] == "Fahira"
        listed = studio.dispatch_tool("mf_project", {"action": "list_characters"})
        assert listed == chars
        assert studio._resolve_character_refs(["fahira"]) == [p["id"]]
    finally:
        studio.close()


def test_scene_prompt_strips_h3_boilerplate_and_locks_two_characters():
    from engine.scenes import scene_prompt

    raw = "integrated_multimodal_description: [Shot 1] Live-action. @Fahira and @Bobby in a dimly lit room.\noverall_soundscape: quiet room tone"
    out = scene_prompt(raw, ["Fahira", "Bobby"], "qwen-image", has_body_ref=True, body_desc="Curvy hourglass figure")
    assert "integrated_multimodal_description" not in out
    assert "overall_soundscape" not in out
    assert "picture 1 for Fahira's exact full-body figure" in out
    assert "picture 2 for Fahira's exact face" in out
    assert "picture 3 for Bobby's exact face" in out


def test_delete_results_supports_scene_start_frame(tmp_path):
    cfg = server.EngineConfig(data_dir=tmp_path / "mf")
    studio = server.MythicStudio(cfg)
    try:
        proj = studio.db.create_project("Test", "")
        scene_img = cfg.media_dir / "takes" / proj["id"] / "job_1_scene_hd.png"
        scene_img.parent.mkdir(parents=True, exist_ok=True)
        scene_img.write_bytes(b"png")
        shot = studio.db.add_shot(proj["id"], "Scene", "prompt", task="t2v", options={"scene_photo": {"key": "abc", "path": str(scene_img)}})
        label = lambda: next(t["model_label"] for t in studio.recent_results() if t["id"].startswith("scene:"))  # noqa: E731
        assert label() == "Start photo"  # made before the model was kept
        studio.db.update_shot(shot["id"], options_json=json.dumps({"scene_photo": {"key": "abc", "path": str(scene_img), "model": "C:/m/sensenova_u1.safetensors"}}))
        assert label() == "SenseNova U1.6 · start photo"
        res = studio.delete_results([f"scene:{shot['id']}"])
        assert res["deleted"] == [f"scene:{shot['id']}"]
        assert not scene_img.exists()
        assert "scene_photo" not in json.loads(studio.db.get_shot(shot["id"])["options_json"])
    finally:
        studio.close()


def test_references_from_one_photo_and_sorting(tmp_path, monkeypatch):
    from PIL import Image

    from engine import watcher

    studio = server.MythicStudio(server.EngineConfig(data_dir=tmp_path))
    try:
        monkeypatch.setattr(studio._jobs, "put", lambda *a, **k: None)
        pics = [studio.config.media_dir / f"p{i}.png" for i in range(3)]
        for pic in pics:
            pic.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), "grey").save(pic)
        who = studio.db.create_persona("Ada", "ada", traits="woman, adult, red hair")
        looks = {"part": "Full Body", "clothes": "green coat"}
        monkeypatch.setattr(watcher, "part_in", lambda jpg: dict(looks))
        res = studio.references_from_photo(who["id"], str(pics[0]), ["Full Body", "Side Profile"])
        shots = [studio.db.get_shot(studio.db.get_job(j["id"])["shot_id"]) for j in res["jobs"]]
        assert all(json.loads(s["options_json"])["person_photo"] == str(pics[0]) and "green coat" in s["prompt"] for s in shots)
        assert studio._people_in(shots[1], json.loads(shots[1]["options_json"]), [])[0]["photo"] == str(pics[0])
        assert [i["label"] for i in studio.db.get_persona(who["id"])["items"]] == ["Side Profile"]  # the body goes to its own place
        with unittest.TestCase().assertRaises(ValueError):
            studio.references_from_photo(who["id"], str(pics[0]), ["Tessa"])
        monkeypatch.setattr(studio, "_model_family", lambda *a: "z-image")  # it cannot see the photo and would draw somebody else
        with unittest.TestCase().assertRaises(ValueError):
            studio.references_from_photo(who["id"], str(pics[0]), ["Full Body"], model_name="z")
        one, two = (studio.db.add_dataset_item(who["id"], "Tessa", "", media_path=str(x)) for x in pics[1:])
        assert studio.sort_reference(one["id"]) == {"part": "Full Body", "moved": True}
        assert studio.sort_reference(two["id"]) == {"part": "Full Body", "moved": False}  # that place is taken now
        now = studio.db.get_persona(who["id"])
        assert now["body_media"] == str(pics[1]) and studio.db.get_dataset_item(one["id"]) is None
        other = studio.db.create_persona("Tessa", "tessa")
        studio.db.update_persona(other["id"], body_media=str(pics[0]))
        merged = studio.db.merge_personas(who["id"], [other["id"]])
        assert "Tessa" not in [i["label"] for i in merged["items"]]
    finally:
        studio.close()
