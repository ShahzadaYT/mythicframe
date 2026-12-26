"""Asking for "minimax-h3" picks a file that can run by itself, not the reference-only one."""

import unittest
from unittest import mock

from engine import pipeline


def _stack(name: str) -> dict:
    fields = pipeline.ResolvedStack.__dataclass_fields__
    return {**{f: None for f in fields}, "model_id": name, "name": name, "architecture": "minimax-h3", "diffusion_path": name}


class TestModelFamily(unittest.TestCase):
    def test_family_name_prefers_a_file_that_runs(self) -> None:
        stacks = {"stacks": [_stack("ref2va"), _stack("fl2va")]}
        with mock.patch.object(pipeline, "resolve_model_stacks", return_value=stacks), \
             mock.patch.object(pipeline, "run_blocker", side_effect=lambda arch, path, *a: "reference only" if path == "ref2va" else None):
            self.assertEqual(pipeline.resolve_stack_for_request("minimax-h3", []).name, "fl2va")
            stacks["stacks"].insert(0, _stack("PinkCherry_v1.8"))
            self.assertEqual(pipeline.resolve_stack_for_request("minimax-h3", []).name, "fl2va")  # adult models only by their own name
            self.assertEqual(pipeline.resolve_stack_for_request("PinkCherry_v1.8", []).name, "PinkCherry_v1.8")
            self.assertEqual(pipeline.resolve_stack_for_request("ref2va", []).name, "ref2va")  # an exact choice is kept


if __name__ == "__main__":
    unittest.main()
