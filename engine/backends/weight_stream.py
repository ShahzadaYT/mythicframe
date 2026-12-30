"""Fast weight streaming for models larger than the graphics card.

A disk gives about 2 GB/s, ordinary memory about 20 GB/s. So blocks are read in one piece ahead of time, as many as
safely fit stay in ordinary memory (also for the next clip), and copies to the card overlap with the computing.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import gc
import hashlib
import json
import mmap
import os
from pathlib import Path
import queue
import threading
import time

import torch

from engine.backends.native_loader import UnsupportedModelFile
from engine.pipeline import plain_h3_names

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8, "I32": torch.int32, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}
_PAGE = 4096
_PART = 8 << 20
_GAP = 1 << 20  # tensors closer than this are read together
_READERS = 4
_STAGING = 4
_RAM_RESERVE = 4 * 2**30  # always left for Windows and other apps
_RAM_FLOOR = 3 * 2**30  # below this an idle cache is given back at once
_IDLE_SECONDS = 300


def _available_ram() -> int:
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail", "virt_total", "virt_avail", "ext")
            ]

        st = Status(size=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return min(st.avail, st.page_avail)
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


class _DirectReader:
    """Parallel reads that bypass the Windows file cache, which would only push other apps' memory out."""

    def __init__(self, path: str):
        self._pool = ThreadPoolExecutor(_READERS, thread_name_prefix="mf-read")
        self._fds: list = []
        if os.name == "nt":
            k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.restype = ctypes.c_void_p
            k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
            k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
            k.CloseHandle.argtypes = [ctypes.c_void_p]
            for _ in range(_READERS):
                # GENERIC_READ, share all, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
                h = k.CreateFileW(str(Path(path).resolve()), 0x80000000, 7, None, 3, 0x20000000, None)
                if h in (None, ctypes.c_void_p(-1).value):
                    raise OSError(ctypes.get_last_error(), f"Cannot open {Path(path).name}")
                self._fds.append(h)
        else:
            self._fds = [os.open(path, os.O_RDONLY) for _ in range(_READERS)]

    def _part(self, fd, address: int, offset: int, size: int) -> int:
        if os.name != "nt":
            return os.preadv(fd, [(ctypes.c_char * size).from_address(address)], offset)

        class Overlapped(ctypes.Structure):
            _fields_ = [("a", ctypes.c_void_p), ("b", ctypes.c_void_p), ("low", ctypes.c_uint32), ("high", ctypes.c_uint32), ("event", ctypes.c_void_p)]

        got = ctypes.c_uint32()
        where = Overlapped(low=offset & 0xFFFFFFFF, high=offset >> 32)
        if not self._k.ReadFile(fd, address, size, ctypes.byref(got), ctypes.byref(where)) and ctypes.get_last_error() != 38:  # 38: end of file
            raise OSError(ctypes.get_last_error(), "Reading the model file failed")
        return got.value

    def read(self, jobs: list[tuple[int, int, int]]) -> int:
        """jobs: (address, file offset, size), all page aligned. Returns the bytes read."""
        parts = [(a + p, o + p, min(_PART, n - p)) for a, o, n in jobs for p in range(0, n, _PART)]

        def work(i: int) -> int:
            return sum(self._part(self._fds[i], *part) for part in parts[i::_READERS])

        return sum(self._pool.map(work, range(_READERS)))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for fd in self._fds:
            self._k.CloseHandle(fd) if os.name == "nt" else os.close(fd)
        self._fds = []


class _Layout:
    """Where a group of tensors lies in the file and in one page-aligned buffer."""

    def __init__(self, f: "WeightFile", keys: list[str]):
        spans = sorted((f.base + f.header[k]["data_offsets"][0], f.base + f.header[k]["data_offsets"][1], k) for k in keys)
        self.runs: list[tuple[int, int, int]] = []  # (buffer offset, file offset, size)
        self.at: dict[str, int] = {}
        self.size = self.need = 0
        start = end = -1
        group: list[tuple[int, str]] = []

        def flush() -> None:
            if not group:
                return
            size = -(-(end - start) // _PAGE) * _PAGE
            self.runs.append((self.size, start, size))
            self.at.update({k: self.size + a - start for a, k in group})
            self.size += size
            self.need += end - start

        for a, b, key in spans:
            if start < 0 or a - end > _GAP:
                flush()
                group, start = [], a // _PAGE * _PAGE
                end = start
            group.append((a, key))
            end = max(end, b)
        flush()


def _pinned(size: int) -> torch.Tensor:
    raw = torch.empty(size + _PAGE, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    skip = -raw.data_ptr() % _PAGE
    return raw[skip : skip + size]


def _ordinary_copy(data: torch.Tensor) -> torch.Tensor:
    """A copy in memory taken straight from Windows. PyTorch keeps what a helper thread allocated, even after it is freed."""
    copy = torch.frombuffer(mmap.mmap(-1, max(1, data.numel())), dtype=torch.uint8)[: data.numel()]
    return copy.copy_(data)


def free_locked_memory() -> None:
    """PyTorch holds on to locked buffers after use; hand them back to Windows."""
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


class _RamCache:
    """Blocks of the last streamed model, kept in ordinary memory between clips and given back when idle."""

    def __init__(self) -> None:
        self.blocks: dict[tuple, torch.Tensor] = {}
        self.users = 0
        self._lock = threading.Lock()
        self._last = 0.0
        self._watching = False

    def enter(self) -> None:
        with self._lock:
            self.users += 1

    def leave(self) -> None:
        with self._lock:
            self.users -= 1
            self._last = time.monotonic()
            if self.blocks and not self._watching:
                self._watching = True
                threading.Thread(target=self._watch, daemon=True, name="mf-ram").start()

    def _watch(self) -> None:
        while True:
            time.sleep(5)
            with self._lock:
                idle = not self.users and (time.monotonic() - self._last > _IDLE_SECONDS or _available_ram() < _RAM_FLOOR)
                if idle:
                    self._drop(lambda _k: True)
                if not self.blocks:
                    self._watching = False
                    return

    def _drop(self, match) -> None:
        gone = [k for k in self.blocks if match(k)]
        for k in gone:
            del self.blocks[k]

    def keep_only(self, file_key: tuple) -> None:
        with self._lock:
            self._drop(lambda k: k[0] != file_key)

    def make_room(self, wanted: int) -> None:
        """Drop blocks one by one until that much memory is free. At zero, Windows swaps to disk and everything crawls."""
        with self._lock:
            while self.blocks and _available_ram() < wanted:
                self.blocks.popitem()

    def release(self) -> int:
        """Give everything back unless a render is using it. Returns the bytes freed."""
        with self._lock:
            if self.users:
                return 0
            size = sum(b.numel() for b in self.blocks.values())
            self._drop(lambda _k: True)
            return size


RAM = _RamCache()


def _gguf_header(path: str) -> dict:
    """A GGUF file's tensors in the form of a safetensors header. "stored" is the shape of a packed one in bytes."""
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        kind = t.tensor_type.name if t.tensor_type.name in ("F32", "F16", "BF16") else f"gguf-{int(t.tensor_type)}"
        out[t.name] = {"dtype": kind, "shape": t.shape.tolist()[::-1], "data_offsets": [int(t.data_offset), int(t.data_offset + t.n_bytes)]}
        if kind.startswith("gguf-"):
            out[t.name]["stored"] = list(t.data.shape)
    return out


class WeightFile:
    """Safetensors and GGUF reader. Memory-mapping these files counts against Windows' commit limit and can crash."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._f = open(path, "rb")
        if self.path.lower().endswith(".gguf"):
            self.header, self.metadata, self.base = _gguf_header(self.path), {}, 0
        else:
            size = int.from_bytes(self._f.read(8), "little")
            self.header = json.loads(self._f.read(size))
            self.metadata = self.header.pop("__metadata__", None) or {}
            self.header = plain_h3_names(self.header)
            self.base = 8 + size
        self.id = self.identity(path)
        self._loaded: tuple[_Layout, torch.Tensor] | None = None
        self._reader: _DirectReader | None = None
        self._streams: list[BlockStream] = []
        self._kinds: dict[str, str | None] = {}
        self._under: dict[object, list[str]] = {}

    @staticmethod
    def identity(path: str | Path) -> tuple:
        st = os.stat(path)
        return (Path(path).name, st.st_size, st.st_mtime_ns)

    def keys(self, prefix: str | tuple[str, ...]) -> list[str]:
        if prefix not in self._under:
            self._under[prefix] = [k for k in self.header if k.startswith(prefix)]
        return self._under[prefix]

    def open_reader(self) -> None:
        if self._reader is None:
            self._reader = _DirectReader(self.path)

    def fetch(self, layout: _Layout, into: torch.Tensor) -> None:
        self.open_reader()
        if self._reader.read([(into.data_ptr() + at, offset, size) for at, offset, size in layout.runs]) < layout.need:
            raise UnsupportedModelFile(f"{Path(self.path).name} is incomplete; copy or download it again.")

    def preload(self, keys: list[str]) -> None:
        """Bring a group of tensors to the card in one piece; read() then returns views of it."""
        layout = _Layout(self, keys)
        host = _pinned(layout.size)
        self.fetch(layout, host)
        self._loaded = (layout, host.to("cuda"))

    def read(self, key: str, device: str = "cuda") -> torch.Tensor:
        info = self.header[key]
        start, end = info["data_offsets"]
        dtype, shape = (torch.uint8, info["stored"]) if "stored" in info else (_DTYPES[info["dtype"]], info["shape"])
        if device == "cuda" and self._loaded is not None and key in self._loaded[0].at:
            layout, blob = self._loaded
            return blob[layout.at[key] : layout.at[key] + end - start].view(dtype).reshape(shape)
        data = torch.empty(end - start, dtype=torch.uint8)
        self._f.seek(self.base + start)
        if self._f.readinto(memoryview(data.numpy())) != end - start:
            raise UnsupportedModelFile(f"{Path(self.path).name} is incomplete; copy or download it again.")
        return data.view(dtype).reshape(shape).to(device)

    def kind(self, base: str) -> str | None:
        """Packed kind of a layer, or None when its weight is stored uncompressed."""
        if base not in self._kinds:
            self._kinds[base] = self._read_kind(base)
        return self._kinds[base]

    def _read_kind(self, base: str) -> str | None:
        if f"{base}.comfy_quant" not in self.header:
            return None
        conf = json.loads(bytes(self.read(f"{base}.comfy_quant", "cpu").tolist()))
        if conf.get("format") != "int8_tensorwise" or conf.get("convrot_groupsize", 256) != 256:
            raise UnsupportedModelFile(f"{Path(self.path).name} uses {conf.get('format')} weights, which cannot be decoded yet.")
        return "int8rot" if conf.get("convrot") else "int8"

    def close(self) -> None:
        for s in list(self._streams):
            s.close()
        self._loaded = None
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._f.close()
        free_locked_memory()


_OPEN_STREAMS: set["BlockStream"] = set()


def close_streams() -> None:
    """Close what a failed render left open; until then its memory counts as in use. Only one render runs at a time."""
    for stream in list(_OPEN_STREAMS):
        if stream in _OPEN_STREAMS:  # closing a file closes all its streams
            stream.f.close()


class BlockStream:
    """Feeds blocks to the card in order. repeat: the model runs again and again (one pass per step)."""

    def __init__(self, f: WeightFile, prefixes: list[str], *, repeat: bool = False):
        self.f, self.repeat = f, repeat
        self.layouts = [_Layout(f, f.keys(p)) for p in prefixes]
        self._disk = ThreadPoolExecutor(2, thread_name_prefix="mf-ahead")  # one can copy from memory while the other reads the disk
        f.open_reader()
        self._host: dict[int, Future] = {}
        self._card: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        self._finished: list[torch.cuda.Event] = []
        self._copy = torch.cuda.Stream()
        self._stop = False
        big = max((x.size for x in self.layouts), default=0)
        self._keep: set[int] = set()
        if repeat:
            RAM.keep_only(f.id)
        RAM.make_room(_RAM_RESERVE)  # the last clip may have filled what this one needs
        if repeat:
            self._choose_kept(_available_ram() - _RAM_RESERVE - _STAGING * big)
        self._free: queue.Queue = queue.Queue()
        for _ in range(_STAGING):
            self._free.put((None, None, big))
        RAM.enter()
        f._streams.append(self)
        _OPEN_STREAMS.add(self)

    def _name(self, i: int) -> tuple:
        return (self.f.id, tuple(self.layouts[i].runs))  # all of them: small tensors of two blocks can start in the same page

    def _choose_kept(self, budget: int) -> None:
        """Blocks to hold in memory: those already there, then evenly spread, so each disk read hides behind others."""
        n = len(self.layouts)
        self._keep = {i for i in range(n) if self._name(i) in RAM.blocks}
        missing = [i for i in range(n) if i not in self._keep]
        room = min(len(missing), max(0, budget) // max((x.size for x in self.layouts), default=1)) if missing else 0
        self._keep |= {i for at, i in enumerate(missing) if (at + 1) * room // len(missing) > at * room // len(missing)}

    def _fetch(self, i: int) -> torch.Tensor:
        layout, name = self.layouts[i], self._name(i)
        if self._stop:
            raise RuntimeError("stopped")
        host, copied, size = self._free.get()
        if host is None:
            host = _pinned(size)
        if copied is not None:
            copied.synchronize()
        # A LoRA or another program can take memory after the plan was made, so look again every time.
        spare = _available_ram() - _RAM_FLOOR if self.repeat else 0
        kept = RAM.blocks.get(name)
        if kept is not None:
            host[: layout.size].copy_(kept)
            if spare < 0:
                RAM.blocks.pop(name, None)
            return host
        self.f.fetch(layout, host)
        if i in self._keep and spare > 2 * layout.size:
            RAM.blocks[name] = _ordinary_copy(host[: layout.size])  # Windows allows little locked memory per app
        return host

    def _ahead(self, i: int) -> list[int]:
        n = len(self.layouts)
        found = [(i + d) % n if self.repeat else i + d for d in range(_STAGING)]
        return list(dict.fromkeys(x for x in found if x < n))

    def _to_card(self, i: int) -> None:
        if i in self._card:
            return
        host = self._host.pop(i).result()
        size = self.layouts[i].size
        with torch.cuda.stream(self._copy):  # its own pool: this memory never overlaps work still running elsewhere
            blob = torch.empty(size, dtype=torch.uint8, device="cuda")
            blob.copy_(host[:size], non_blocking=True)
            copied = self._copy.record_event()
        self._card[i] = (blob, copied)
        self._free.put((host, copied, host.numel()))

    def load(self, i: int) -> None:
        """Make block i readable through the file, and start on the ones after it."""
        ahead = self._ahead(i)
        for x in ahead:
            if x not in self._host and x not in self._card:
                self._host[x] = self._disk.submit(self._fetch, x)
        self._to_card(i)
        while len(self._finished) > 1:  # the CPU queues work faster than the card does it; do not pile up blocks
            self._finished.pop(0).synchronize()
        if len(ahead) > 1 and ahead[1] in self._host and self._host[ahead[1]].done():
            self._to_card(ahead[1])
        blob, copied = self._card.pop(i)
        main = torch.cuda.current_stream()
        main.wait_event(copied)
        blob.record_stream(main)
        self.f._loaded = (self.layouts[i], blob)

    def done(self) -> None:
        self.f._loaded = None
        self._finished.append(torch.cuda.current_stream().record_event())

    def close(self) -> None:
        self._stop = True
        for fut in self._host.values():
            fut.cancel()
        for _ in range(_STAGING):  # wake a reader that waits for a free buffer
            self._free.put((None, None, _PAGE))
        self._disk.shutdown(wait=True)
        self._copy.synchronize()
        self._host.clear()
        self._card.clear()
        self._free = queue.Queue()
        self.f._streams.remove(self)
        _OPEN_STREAMS.discard(self)
        free_locked_memory()
        RAM.leave()


def cached_prompt(folder: Path | None, parts: list, make) -> dict[str, torch.Tensor]:
    """Encoding a prompt reads a 15-26 GB file, so the (small) result is kept on disk for the next render."""

    def fresh() -> dict[str, torch.Tensor]:
        # A few MB of results would keep the 2 GB they were computed in reserved, so park them outside the card.
        out = {k: v.detach().cpu().contiguous() for k, v in make().items()}
        gc.collect()
        torch.cuda.empty_cache()
        return out

    if folder is None:
        return {k: v.to("cuda") for k, v in fresh().items()}
    from safetensors.torch import load_file, save_file

    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else repr(part).encode("utf-8"))
        digest.update(b"\0")
    path = folder / f"{digest.hexdigest()[:40]}.safetensors"
    if path.is_file():
        try:
            out = load_file(str(path), device="cuda")
            os.utime(path)
            return out
        except Exception:  # damaged by a crash: encode again
            path.unlink(missing_ok=True)
    out = fresh()
    folder.mkdir(parents=True, exist_ok=True)
    part_file = path.with_suffix(".part")
    save_file(out, str(part_file))
    part_file.replace(path)
    for old in sorted(folder.glob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True)[200:]:
        old.unlink(missing_ok=True)
    return {k: v.to("cuda") for k, v in out.items()}
