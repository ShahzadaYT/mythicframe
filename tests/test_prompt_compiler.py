"""Tests for Model-Aware Prompt Compiler (OpenH3 Context-IR + LTX / Wan / FLUX)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import request as urlreq

from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.prompt_compiler import compile_model_prompt, extract_at_tags, refine_with_local_llm
from engine.server import MythicStudio, create_http_server


class TestPromptCompiler(unittest.TestCase):
    def test_extract_at_tags(self) -> None:
        tags = extract_at_tags("@maya walks into @cafe with @maya and @speaks(x)")
        self.assertEqual(tags, ["maya", "cafe"])

    def test_minimax_h3_context_ir(self) -> None:
        res = compile_model_prompt(
            "@maya walks into @cafe and smiles. She picks up her espresso.",
            model="minimax-h3-turbo",
            duration_sec=5.0,
            fps=24,
            dialogue="Morning! Ready to shoot?",
            audio_cue="soft espresso machine hiss",
        )
        self.assertEqual(res["family"], "minimax-h3")
        txt = res["compiled_prompt"]
        self.assertIn("[Subject & References]", txt)
        self.assertIn("<Picture 1>", txt)
        self.assertIn("<Picture 2>", txt)
        self.assertIn("[Timeline]", txt)
        self.assertIn("[0.0s-", txt)
        self.assertIn('@speaks(<Picture 1>): "Morning! Ready to shoot?"', txt)
        self.assertIn("soft espresso machine hiss", txt)

    def test_ltx_wan_and_flux_formats(self) -> None:
        ltx = compile_model_prompt("@maya turns toward the window", model="ltx-2.5", dialogue="Watch this.")
        self.assertEqual(ltx["family"], "ltx")
        self.assertNotIn("[Timeline]", ltx["compiled_prompt"])
        self.assertIn("Watch this.", ltx["compiled_prompt"])

        wan = compile_model_prompt("@maya sprints across the bridge", model="wan-2.2")
        self.assertEqual(wan["family"], "wan")
        self.assertIn("Camera motion:", wan["compiled_prompt"])

        flux = compile_model_prompt("@maya sipping coffee by the window", model="flux-1-dev", task="t2i")
        self.assertEqual(flux["family"], "flux")
        self.assertIn("no logos and no lettering", flux["compiled_prompt"])

    def test_local_llm_fallback_never_raises(self) -> None:
        base = compile_model_prompt("@maya smiles", model="minimax-h3")
        out = refine_with_local_llm(base, "@maya smiles", endpoint="http://127.0.0.1:1/v1/chat/completions", timeout=0.5)
        self.assertFalse(out["enhanced"])
        self.assertEqual(out["compiled_prompt"], base["compiled_prompt"])

    def test_rest_and_mcp_prompt_compile(self) -> None:
        self.assertEqual(len(TOOLS), 39)
        self.assertIn("compile_model_prompt", {t["name"] for t in TOOLS})
        with tempfile.TemporaryDirectory() as tmp:
            studio = MythicStudio(EngineConfig(data_dir=Path(tmp) / "data"))
            server = create_http_server(studio, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                def post(path: str, payload: dict) -> dict:
                    req = urlreq.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlreq.urlopen(req, timeout=10) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                r = post("/api/prompts/compile", {"story": "@maya at @rooftop", "model": "minimax-h3"})
                self.assertEqual(r["family"], "minimax-h3")
                self.assertIn("<Picture 1>", r["compiled_prompt"])

                mr = post(
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "compile_model_prompt", "arguments": {"story": "@maya at @cafe", "model": "ltx-2.5"}},
                    },
                )
                self.assertEqual(mr["result"]["structuredContent"]["family"], "ltx")
            finally:
                server.shutdown()
                server.server_close()
                studio.close()


if __name__ == "__main__":
    unittest.main()
