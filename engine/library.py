"""Find model folders on this PC and gather their files into one library folder."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import string
import sys
import time

from engine.models import _fast_fingerprint

_MODEL_SUBFOLDERS = {"diffusion_models", "checkpoints", "loras", "unet"}
_SKIP_DIRS = {
    "windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information",
    "recovery", "appdata", "node_modules", ".git", ".venv", "venv", "site-packages", "__pycache__", ".cache",
    ".mythicframe", "hub", "_quarantine", "_backups",
}
_ROLE_FOLDERS = {
    "diffusion": "diffusion_models",
    "vae": "vae",
    "text_encoder": "text_encoders",
    "lora": "loras",
    "audio_vae": "vae",
    "vision_encoder": "clip_vision",
}
_KEEP_FREE_BYTES = 10 * 1024**3


def _drives() -> list[Path]:
    if os.name == "nt":
        return [Path(f"{c}:\\") for c in string.ascii_uppercase if c not in "AB" and os.path.exists(f"{c}:\\")]
    return [Path.home()]


def find_model_folders(roots: list[Path] | None = None, *, max_depth: int = 5) -> list[Path]:
    """ComfyUI-style "models" folders on the given roots (default: every drive), by name only; opens no files."""
    found: list[Path] = []
    stack = [(r, 0) for r in (roots if roots is not None else _drives())]
    while stack:
        folder, depth = stack.pop()
        try:
            subs = [e.name for e in os.scandir(folder) if e.is_dir(follow_symlinks=False)]
        except OSError:
            continue
        if folder.name.lower() == "models" and _MODEL_SUBFOLDERS & {s.lower() for s in subs}:
            found.append(folder)
        elif depth < max_depth:
            stack += [(folder / s, depth + 1) for s in subs if s.lower() not in _SKIP_DIRS]
    return sorted(found)


def library_target(path: Path, role: str, library: Path) -> Path:
    """Where a file belongs: its own place below a "models" folder if it has one, else a folder for its role."""
    parents = [p.name.lower() for p in path.parents]
    if "models" in parents:
        return library / path.relative_to(path.parents[parents.index("models")])
    return library / _ROLE_FOLDERS.get(role, "other") / path.name


def place_in_library(path: Path, target: Path) -> tuple[Path, str]:
    """Hard-link the file (no extra space, original stays) or, from another drive, copy it. Returns (new path, how)."""
    n = 2
    base = target
    while target.exists():
        size = path.stat().st_size
        if target.samefile(path):
            return target, "linked"
        if target.stat().st_size == size and _fast_fingerprint(target, size) == _fast_fingerprint(path, size):
            return target, "copied"
        target = base.with_stem(f"{base.stem}_{n}")
        n += 1
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(path, target)
        return target, "linked"
    except OSError:
        pass  # another drive, or a file system without hard links
    if shutil.disk_usage(target.parent).free < path.stat().st_size + _KEEP_FREE_BYTES:
        raise OSError("not enough free disk space to copy it")
    part = target.with_name(target.name + ".part")
    try:
        shutil.copy2(path, part)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target, "copied"


def is_inside(path: str | Path, folder: Path) -> bool:
    return Path(path).resolve().is_relative_to(folder.resolve())


def same_file_keys(path: str, fingerprint: str, size: int) -> list[tuple]:
    """Two records are the same file when they share one: the physical file, or equal content under an equal name."""
    p = Path(path)
    st = p.stat()
    return [(st.st_dev, st.st_ino), (fingerprint, int(size), p.name.lower())]


def throw_away(paths: list[Path], kept_in: Path) -> str:
    """Take files off the disk in a way the user can undo: the Recycle Bin, or the folder kept_in where there is none."""
    paths = [p.resolve() for p in paths if p.is_file()]
    if not paths:
        return ""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        if all(ctypes.windll.kernel32.GetDriveTypeW(p.anchor) == 3 for p in paths):  # only fixed disks have a Recycle Bin

            class Op(ctypes.Structure):
                _fields_ = [
                    ("hwnd", wintypes.HWND), ("func", wintypes.UINT), ("source", wintypes.LPCWSTR), ("target", wintypes.LPCWSTR), ("flags", ctypes.c_ushort),
                    ("aborted", wintypes.BOOL), ("mappings", ctypes.c_void_p), ("title", wintypes.LPCWSTR),
                ]

            # delete; no progress window, no question, no error window, but ask when a file is too big for the Recycle Bin
            op = Op(None, 3, "\0".join(map(str, paths)) + "\0", None, 0x40 | 0x4 | 0x10 | 0x400 | 0x4000, False, None, None)
            failed = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
            if failed or op.aborted or any(p.exists() for p in paths):
                raise OSError("Windows could not delete a file. Close it in other programs and try again")
            return "Recycle Bin"
    kept_in.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.move(str(p), str(kept_in / f"{time.time_ns()}_{p.name}"))
    return str(kept_in)
