"""Tests for Model-Aware Prompt Compiler (official H3 layout, LTX / Wan / FLUX)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from urllib import request as urlreq

from engine.config import EngineConfig
from engine.mcp_server import TOOLS
from engine.prompt_compiler import compile_model_prompt, expand_idea, extract_at_tags, format_h3_prompt, format_h3_reference_prompt
from engine.server import MythicStudio, create_http_server


class TestPromptCompiler(unittest.TestCase):
    def test_extract_at_tags(self) -> None:
        tags = extract_at_tags("@maya walks into @cafe with @maya and @speaks(x)")
        self.assertEqual(tags, ["maya", "cafe"])

    def test_minimax_h3_official_layout(self) -> None:
        res = compile_model_prompt(
            "@maya walks into @cafe and smiles.", model="minimax-h3-turbo", duration_sec=5.0, references={"maya": "red coat"},
            dialogue="Morning! Ready to shoot?", audio_cue="soft espresso machine hiss",
        )
        self.assertEqual(res["family"], "minimax-h3")
        self.assertEqual(
            res["compiled_prompt"],
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic. maya (red coat) walks into cafe and smiles. "
            "maya (S1) says: <d>[English] Morning! Ready to shoot?</d>\n\n"
            "overall_soundscape: soft espresso machine hiss\n\nnon_diegetic_music: N/A",
        )

    def test_h3_layout_sorts_sound_music_signs_and_speakers(self) -> None:
        story = 'A man says "Hi. You!" and a girl asks "Me?" A sign reads "OPEN 24.5". We hear rain. Background music is a soft piano.'
        text = format_h3_prompt(story, first_frame=True)
        self.assertTrue(text.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1])"))
        self.assertIn("man (S1) says: <d>[English] Hi. You!</d>", text)
        self.assertIn("girl (S2) asks: <d>[English] Me?</d>", text)
        self.assertIn('A sign reads "OPEN 24.5".', text)
        self.assertIn("overall_soundscape: We hear rain.", text)
        self.assertIn("non_diegetic_music: Background music is a soft piano.", text)
        self.assertEqual(format_h3_prompt(text), text)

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

    def test_expand_idea_keeps_the_users_sentence_first(self) -> None:
        idea = '@Maya says "so tiny"'

        def run(reply: str) -> str | None:
            body = io.BytesIO(json.dumps({"response": reply}).encode())
            with mock.patch("engine.prompt_compiler.urlrequest.urlopen", return_value=body) as call:
                out = expand_idea(idea)
            sent = json.loads(call.call_args.args[0].data)
            self.assertEqual((sent["keep_alive"], sent["options"]["num_gpu"]), (0, 0))
            return out

        self.assertEqual(
            run('Soft light falls on Maya. She says "wow". We hear rain.'),
            idea + ". Soft light falls on @Maya. We hear rain.",
        )
        self.assertIsNone(run('She says "wow".'))
        self.assertIsNone(expand_idea("x", endpoint="http://127.0.0.1:1", timeout=0.5))

    def test_sensenova_keeps_plain_words_and_text(self) -> None:
        out = compile_model_prompt('A shop sign reads "OPEN"', model="sensenova", task="t2i", style="warm film look")
        self.assertEqual((out["family"], out["compiled_prompt"]), ("sensenova", 'A shop sign reads "OPEN". Warm film look.'))

    def test_h3_reference_layout_names_each_photo(self) -> None:
        text = format_h3_reference_prompt('The woman lifts the blue mug and smiles. We hear birds.', ["the woman", "the blue mug", "the woman"])
        self.assertIn("<Subject 1> is the woman in <Picture 1> and <Picture 3>.\n<Subject 2> is the blue mug in <Picture 2>.", text)
        self.assertIn("[Shot 1] <Subject 1>, the woman, lifts <Subject 2>, the blue mug, and smiles.", text)
        self.assertIn("overall_soundscape:\nWe hear birds.", text)
        self.assertIn("<Subject 1>, the subject of photo 1, is in the scene.", format_h3_reference_prompt("Rain falls.", [""]))
        self.assertEqual(format_h3_reference_prompt(text, ["x"]), text)

    def test_h3_timeline_keeps_every_sentence(self) -> None:
        txt = compile_model_prompt("One. Two. Three. Four five.", model="minimax-h3", duration_sec=5)["compiled_prompt"]
        for part in ("One.", "Two.", "Three.", "Four five."):
            self.assertIn(part, txt)

    def test_rest_and_mcp_prompt_compile(self) -> None:
        self.assertEqual(len(TOOLS), 42)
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
                self.assertIn("integrated_multimodal_description: [Shot 1]", r["compiled_prompt"])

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
