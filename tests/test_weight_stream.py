"""Fast weight reading: right bytes, cached prompts, memory given back. The card is only needed for the last test."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

try:
    import torch

    from engine.backends import weight_stream as ws
    from engine.backends.native_loader import UnsupportedModelFile, rotate256
except ImportError:
    torch = None


@unittest.skipUnless(torch, "needs PyTorch")
class TestWeightStream(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        gen = torch.Generator().manual_seed(1)
        self.tensors = {}
        for i in range(6):
            self.tensors[f"b.{i}.weight"] = torch.randint(-128, 127, (300 + i, 4099), dtype=torch.int8, generator=gen)
            self.tensors[f"b.{i}.scale"] = torch.rand(37, generator=gen)
        header, data = {}, b""
        for key, val in self.tensors.items():
            raw = val.numpy().tobytes()
            header[key] = {"dtype": {torch.int8: "I8", torch.float32: "F32"}[val.dtype], "shape": list(val.shape), "data_offsets": [len(data), len(data) + len(raw)]}
            data += raw + bytes(-len(raw) % 8)
        head = json.dumps(header).encode()
        head += b" " * (-len(head) % 8)
        self.path = self.dir / "m.safetensors"
        self.path.write_bytes(struct.pack("<Q", len(head)) + head + data)

    def test_bulk_read_returns_the_right_bytes(self) -> None:
        f = ws.WeightFile(self.path)
        self.addCleanup(f.close)
        layout = ws._Layout(f, f.keys(("b.1.", "b.4.")))
        host = ws._pinned(layout.size)
        f.fetch(layout, host)
        for key, at in layout.at.items():
            want = self.tensors[key].contiguous().view(torch.uint8).reshape(-1)
            self.assertTrue(torch.equal(host[at : at + want.numel()], want), key)
        self.assertTrue(torch.equal(f.read("b.2.scale", "cpu"), self.tensors["b.2.scale"]))

    def test_cut_off_file_is_reported(self) -> None:
        self.path.write_bytes(self.path.read_bytes()[:-2_000_000])
        f = ws.WeightFile(self.path)
        self.addCleanup(f.close)
        layout = ws._Layout(f, f.keys("b.5."))
        with self.assertRaisesRegex(UnsupportedModelFile, "incomplete"):
            f.fetch(layout, ws._pinned(layout.size))

    def test_rotation_is_its_own_inverse(self) -> None:
        x = torch.randn(3, 512)
        self.assertLess(float((rotate256(rotate256(x)) - x).abs().max()), 1e-5)

    def test_kept_blocks_go_back_to_windows(self) -> None:
        data = torch.arange(5000, dtype=torch.int64).view(torch.uint8)
        copy = ws._ordinary_copy(data[:39_999])
        data.zero_()
        self.assertEqual((copy.numel(), int(copy[8]), int(copy[39_992 - 8 + 1])), (39_999, 1, 4998 >> 8))
        self.assertEqual(ws._ordinary_copy(data[:0]).numel(), 0)

    def test_kept_blocks_make_room_when_memory_is_short(self) -> None:
        free = {"bytes": 1 * 2**30}
        cache = ws._RamCache()
        cache.blocks = {("f", i): torch.zeros(4) for i in range(8)}

        def available() -> int:  # every dropped block gives half a GB back
            return free["bytes"] + (8 - len(cache.blocks)) * 2**29

        with mock.patch.object(ws, "_available_ram", available):
            cache.make_room(3 * 2**30)
            self.assertEqual(len(cache.blocks), 4)
            free["bytes"] = -(2**40)
            cache.make_room(3 * 2**30)  # more than there is: gives all it has and stops
        self.assertEqual(cache.blocks, {})

    @unittest.skipUnless(torch and torch.cuda.is_available(), "needs an NVIDIA card")
    def test_blocks_are_not_kept_when_memory_runs_out_during_a_render(self) -> None:
        self.addCleanup(ws.RAM.release)
        f = ws.WeightFile(self.path)
        feed = ws.BlockStream(f, [f"b.{i}." for i in range(6)], repeat=True)
        with mock.patch.object(ws, "_available_ram", lambda: ws._RAM_FLOOR // 2):
            for i in [*range(6), 0]:
                feed.load(i)
                self.assertTrue(torch.equal(f.read(f"b.{i}.weight").cpu(), self.tensors[f"b.{i}.weight"]))
                feed.done()
            f.close()
        self.assertEqual(ws.RAM.blocks, {})

    @unittest.skipUnless(torch and torch.cuda.is_available(), "needs an NVIDIA card")
    def test_failed_render_gives_its_memory_back(self) -> None:
        users = ws.RAM.users
        f = ws.WeightFile(self.path)
        ws.BlockStream(f, ["b.0.", "b.1."], repeat=True)
        ws.BlockStream(f, ["b.2."])
        self.assertEqual(ws.RAM.users, users + 2)
        ws.close_streams()  # nobody closed the file, as after an error
        self.assertEqual((ws.RAM.users, f._streams, len(ws._OPEN_STREAMS)), (users, [], 0))

    @unittest.skipUnless(torch and torch.cuda.is_available(), "needs an NVIDIA card")
    def test_streamed_blocks_and_prompt_cache(self) -> None:
        self.addCleanup(ws.RAM.release)
        room = mock.patch.object(ws, "_available_ram", lambda: 12 * 2**30)  # whatever else is open on this PC
        room.start()
        self.addCleanup(room.stop)
        for _clip in range(2):  # the second one finds the blocks in memory
            f = ws.WeightFile(self.path)
            feed = ws.BlockStream(f, [f"b.{i}." for i in range(6)], repeat=True)
            for _step in range(3):
                for i in range(6):
                    feed.load(i)
                    self.assertTrue(torch.equal(f.read(f"b.{i}.weight").cpu(), self.tensors[f"b.{i}.weight"]))
                    feed.done()
            f.close()
        self.assertGreater(ws.RAM.release(), 0)
        self.assertEqual(ws.RAM.blocks, {})
        calls = []
        make = lambda: calls.append(1) or {"x": torch.arange(4.0, device="cuda")}  # noqa: E731
        first, again = (ws.cached_prompt(self.dir / "p", ["a prompt", 1], make) for _ in range(2))
        self.assertTrue(torch.equal(first["x"], again["x"]))
        ws.cached_prompt(self.dir / "p", ["another prompt", 1], make)
        self.assertEqual(len(calls), 2)

    def test_lora_for_the_prompt_part_only_is_applied(self):
        from engine.backends.native_h3 import UnsupportedModelFile, attach_lora

        model = torch.nn.Module()
        model.token_refiner, model.norm_out = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
        before = model.token_refiner.weight.detach().clone()
        pair = (torch.ones(1, 4), torch.ones(4, 1))
        attach_lora(model, {"token_refiner.weight": pair}, {})
        self.assertTrue(torch.allclose(model.token_refiner.weight, before + 1))
        with self.assertRaises(UnsupportedModelFile):
            attach_lora(model, {"norm_out.weight": pair}, {})


if __name__ == "__main__":
    unittest.main()
