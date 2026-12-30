"""Updates MythicFrame from its own GitHub releases.

Two halves. Inside the running app: look, download, check, back up. Then a copy of this file runs on its own,
waits for the app to close, swaps the program files, starts the app and puts everything back if it does not answer.
The second half uses only the standard library, because the engine folder is being replaced under it.

Models, videos, settings and the Python packages are never part of a release, so the swap cannot touch them.
Every file is saved before the first one is replaced, and each is replaced in one step: a power cut leaves
old or new files, never missing ones, and the launcher undoes a half-done swap at the next start (--recover).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.request
import zipfile

REPO = "ShahzadaYT/mythicframe"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
FILES = f"https://github.com/{REPO}/releases/download/"
GIT = f"https://github.com/{REPO}.git"
# The program itself. A release that brings anything else at the top is refused.
OURS = {"engine", "ui", "desktop", "docs", "tests", "bench", "MythicFrame.exe", "mythicframe.bat", "launch.ps1", "setup.ps1", "README.md", "LICENSE", ".gitignore", ".ignore", ".github"}
MOST_BYTES = 300 * 1024 * 1024
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def number(version: str) -> tuple[int, ...]:
    """v1.10.0 is newer than v1.9.0, so versions are compared as numbers."""
    found = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", version.strip())
    if not found:
        raise ValueError(f"Not a version: {version!r}")
    return tuple(int(x) for x in found.groups())


def _get(url: str, timeout: float = 15) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MythicFrame", "Accept": "application/vnd.github+json"}), timeout=timeout)


def _git(root: Path, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env, stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)


def _say(folder: Path, name: str, value: dict[str, Any]) -> None:
    """Written beside the old one and then swapped in, so it is never half a file."""
    part = folder / f"{name}.part"
    part.write_text(json.dumps(value), encoding="utf-8")
    os.replace(part, folder / name)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class Updater:
    def __init__(self, root: Path, data_dir: Path, version: str, *, busy: Callable[[], bool], stop_app: Callable[[], None], serve_args: list[str] | None = None, port: int = 4200) -> None:
        self.root, self.data, self.version = root.resolve(), data_dir.resolve(), version
        self.folder = self.data / "update"
        self._busy, self._stop_app, self._args, self._port = busy, stop_app, serve_args or [], port
        self._lock = threading.Lock()
        self._found: tuple[float, dict[str, Any]] | None = None
        self._progress: dict[str, Any] = {"state": "idle"}

    # --- looking ---
    def look(self, fresh: bool = False) -> dict[str, Any]:
        """The newest release. Asked at most once an hour unless the user presses the button."""
        if self._found and not fresh and time.time() - self._found[0] < 3600:
            return self._found[1]
        try:
            with _get(LATEST) as answer:
                release = json.loads(answer.read(2_000_000))
            newest = str(release["tag_name"])
            newer = number(newest) > number(self.version)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"error": f"Could not ask GitHub for the newest version ({exc})"}
        want = f"MythicFrame-{newest}-win64.zip"
        asset = next((a for a in release.get("assets") or [] if a.get("name") == want), {})
        found = {"newest": newest.lstrip("v"), "newer": newer, "notes": str(release.get("body") or "")[:20000], "size": int(asset.get("size") or 0),
                 "url": asset.get("browser_download_url") or "", "digest": asset.get("digest") or ""}
        self._found = (time.time(), found)
        return found

    def status(self, fresh: bool = False, look: bool = True) -> dict[str, Any]:
        found = self.look(fresh) if look else {}
        return {"version": self.version, "last": _read(self.folder / "result.json"), "progress": self._progress, **{k: v for k, v in found.items() if k not in ("url", "digest")}}

    # --- installing ---
    def install(self) -> dict[str, Any]:
        with self._lock:
            if self._progress["state"] in ("working", "restarting"):
                return self._progress
            if self._busy():
                raise ValueError("Something is being made right now. Update when it is finished.")
            self._progress = {"state": "working", "step": "Getting ready", "percent": 0}
        threading.Thread(target=self._run, daemon=True, name="update").start()
        return self._progress

    def _step(self, step: str, percent: int = 0) -> None:
        self._progress = {"state": "working", "step": step, "percent": percent}

    def _run(self) -> None:
        try:
            found = self.look(fresh=True)
            if found.get("error"):
                raise RuntimeError(found["error"])
            if not found["newer"]:
                raise RuntimeError("You already have the newest version")
            self.folder.mkdir(parents=True, exist_ok=True)
            if (self.folder / "swap.json").exists():
                raise RuntimeError("An earlier update was not finished. Close MythicFrame and open it again, then try once more.")
            if (self.root / ".git").exists():
                plan = self._from_git(found)
            else:
                plan = self._from_zip(found)
            self._step("Saving your data first")
            plan["database"] = self._save_database(found["newest"])
            if self._busy():
                raise RuntimeError("Something started being made. Nothing was changed; update when it is finished.")
            plan |= {"root": str(self.root), "data": str(self.data), "pid": os.getpid(), "port": self._port, "python": sys.executable, "args": self._args, "from": self.version, "to": found["newest"]}
            _say(self.folder, "plan.json", plan)
            shutil.copyfile(Path(__file__), self.folder / "apply.py")
            (self.folder / "result.json").unlink(missing_ok=True)
            flags = _NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            with (self.folder / "update.log").open("ab") as log:
                subprocess.Popen([sys.executable, str(self.folder / "apply.py"), str(self.folder)], cwd=self.folder, stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=flags, close_fds=True)
            self._progress = {"state": "restarting", "step": "Restarting with the new version", "percent": 100, "to": found["newest"]}
            time.sleep(1.5)  # the page picks this up before the app closes
            self._stop_app()
        except Exception as exc:  # shown to the user; nothing has been changed yet
            self._progress = {"state": "failed", "error": str(exc) or type(exc).__name__}

    def _save_database(self, newest: str) -> str:
        source = self.data / "studio.db"
        if not source.is_file():
            return ""
        folder = self.data / "backups"
        folder.mkdir(exist_ok=True)
        copy = folder / f"studio-{self.version}-before-{newest}-{time.strftime('%Y%m%d-%H%M%S')}.db"
        old, new = sqlite3.connect(source), sqlite3.connect(copy)
        try:
            old.backup(new)
            if new.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("The copy of your data is not good, so the update stopped. Nothing was changed.")
        finally:
            old.close()
            new.close()
        return str(copy)

    def _from_zip(self, found: dict[str, Any]) -> dict[str, Any]:
        digest = re.fullmatch(r"sha256:([0-9a-f]{64})", found["digest"])
        if not found["url"].startswith(FILES) or not digest:
            raise RuntimeError("This release has no download that can be checked, so nothing was installed")
        if not 0 < found["size"] <= MOST_BYTES:
            raise RuntimeError("The download has an unexpected size, so nothing was installed")
        target, got, sha = self.folder / "new.zip", 0, hashlib.sha256()
        self._step("Downloading")
        with _get(found["url"], 60) as answer, target.open("wb") as out:
            while part := answer.read(256 * 1024):
                got += len(part)
                if got > found["size"]:
                    break
                sha.update(part)
                out.write(part)
                self._step("Downloading", got * 100 // found["size"])
        if got != found["size"] or sha.hexdigest() != digest[1]:
            target.unlink(missing_ok=True)
            raise RuntimeError("The download does not match what GitHub lists, so it was thrown away. Try again.")
        self._step("Unpacking")
        new = self.folder / "new"
        shutil.rmtree(new, ignore_errors=True)
        files = unpack(target, new)
        target.unlink(missing_ok=True)
        told = re.search(r'__version__ = "([^"]+)"', (new / "engine/__init__.py").read_text(encoding="utf-8"))
        if not told or told[1] != found["newest"]:
            raise RuntimeError("The download is not the version it says it is, so nothing was installed")
        return {"kind": "files", "files": files}

    def _from_git(self, found: dict[str, Any]) -> dict[str, Any]:
        """A copy made with git is moved forward by git, and only when that cannot lose anything."""
        tag = f"v{found['newest']}"
        if shutil.which("git") is None:
            raise RuntimeError("This copy was made with git, but git is not installed")
        self._step("Looking at your own changes")
        changed = _git(self.root, "status", "--porcelain", "--untracked-files=no")
        if changed.returncode:
            raise RuntimeError(f"git could not read this folder: {changed.stderr.strip()[-200:]}")
        if changed.stdout.strip():
            raise RuntimeError("This copy has changes that are not saved in git. Nothing was changed, so they are safe. Save them first.")
        self._step("Downloading")
        got = _git(self.root, "fetch", "--no-tags", GIT, f"refs/tags/{tag}", timeout=600)
        if got.returncode:
            raise RuntimeError(f"git could not download it: {got.stderr.strip()[-200:]}")
        new = _git(self.root, "rev-parse", "FETCH_HEAD^{commit}").stdout.strip()
        old = _git(self.root, "rev-parse", "HEAD").stdout.strip()
        if not new or not old or _git(self.root, "merge-base", "--is-ancestor", old, new).returncode:
            raise RuntimeError("This copy has its own saved work that is not in the release. Nothing was changed, so it is safe.")
        return {"kind": "git", "old": old, "new": new}


def unpack(archive: Path, target: Path) -> list[str]:
    """Unpacks a release and returns its files, relative to the app folder. Refuses anything that is not the program."""
    files: list[str] = []
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist()) > 4 * MOST_BYTES:
            raise RuntimeError("The download unpacks to far too much, so nothing was installed")
        for info in z.infolist():
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if info.is_dir():
                continue
            if len(parts) < 2 or parts[0] != "MythicFrame" or parts[1] not in OURS or any(p in ("..", ".") or ":" in p for p in parts):
                raise RuntimeError(f"The download holds a file that does not belong in it ({info.filename}), so nothing was installed")
            path = target.joinpath(*parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, path.open("wb") as out:
                shutil.copyfileobj(src, out)
            files.append("/".join(parts[1:]))
    if not {"engine/__init__.py", "engine/updater.py", "ui/index.html", "desktop/run_app.ps1"} <= set(files):
        raise RuntimeError("The download is not complete, so nothing was installed")
    return files


# --- the half that runs on its own ---------------------------------------------------------------------------------

def _put(src: Path, dst: Path) -> None:
    """Replace dst in one step. A running .exe cannot be overwritten on Windows, but it can be renamed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.name}.mf-new")
    shutil.copyfile(src, part)
    for tries in range(20):
        try:
            os.replace(part, dst)
            return
        except PermissionError:
            if dst.suffix.lower() == ".exe":
                aside = dst.with_name(f"{dst.name}.mf-old")
                try:
                    aside.unlink(missing_ok=True)
                    os.replace(dst, aside)
                    continue
                except PermissionError:
                    pass
            if tries == 19:
                part.unlink(missing_ok=True)
                raise
            time.sleep(0.5)  # a virus scanner looking at the file


def swap(plan: dict[str, Any], folder: Path) -> None:
    root = Path(plan["root"])
    if plan["kind"] == "git":
        _say(folder, "swap.json", plan)
        done = _git(root, "merge", "--ff-only", plan["new"])
        if done.returncode:
            raise RuntimeError(f"git could not move forward: {done.stderr.strip()[-200:]}")
        return
    old = folder / "old"
    shutil.rmtree(old, ignore_errors=True)
    old.mkdir()
    for name in plan["files"]:
        if (root / name).is_file():
            (old / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, old / name)
    _say(folder, "swap.json", plan)  # from here on the launcher knows how to go back
    for name in plan["files"]:
        if not (old / name).is_file() or (old / name).read_bytes() != (folder / "new" / name).read_bytes():
            _put(folder / "new" / name, root / name)


def go_back(plan: dict[str, Any], folder: Path) -> None:
    root = Path(plan["root"])
    if plan["kind"] == "git":
        done = _git(root, "reset", "--keep", plan["old"])
        if done.returncode:
            raise RuntimeError(f"git could not go back: {done.stderr.strip()[-200:]}")
    else:
        for name in plan["files"]:
            if (folder / "old" / name).is_file():
                if not (root / name).is_file() or (root / name).read_bytes() != (folder / "old" / name).read_bytes():
                    _put(folder / "old" / name, root / name)
            else:
                (root / name).unlink(missing_ok=True)
    copy = Path(plan["database"]) if plan.get("database") else None
    if copy and copy.is_file():  # the new version may have changed the tables; nothing was made since the copy
        data = Path(plan["data"])
        _put(copy, data / "studio.db")
        for extra in ("studio.db-wal", "studio.db-shm"):
            (data / extra).unlink(missing_ok=True)
    (folder / "swap.json").unlink(missing_ok=True)


def _answers(port: int) -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
            return json.loads(r.read())["version"]
    except (OSError, ValueError, KeyError):
        return None


def _start(plan: dict[str, Any]) -> subprocess.Popen:
    return subprocess.Popen([plan["python"], "-m", "engine", *plan["args"]], cwd=plan["root"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW, close_fds=True)


def _start_and_ask(plan: dict[str, Any], version: str, wait: float) -> subprocess.Popen | None:
    app = _start(plan)
    end = time.time() + wait
    while time.time() < end and app.poll() is None:
        if _answers(plan["port"]) == version:
            return app
        time.sleep(0.5)
    if app.poll() is None:  # only what was started here, and its children (a venv's python starts another one)
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(app.pid), "/T", "/F"], capture_output=True, creationflags=_NO_WINDOW)
        else:
            app.kill()
        app.wait(20)
    return None


def _hold(folder: Path) -> Any:
    """One updater at a time: the launcher's --recover waits here while an update is still running."""
    fh = open(folder / "lock", "a+b")
    if os.name == "nt":
        import msvcrt

        for _ in range(3600):
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return fh
            except OSError:
                time.sleep(0.5)
        raise TimeoutError("another update is still running")
    import fcntl

    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def _packages(plan: dict[str, Any], folder: Path) -> None:
    """A release that changes setup.ps1 may need other Python packages, so its own setup runs."""
    root = Path(plan["root"])
    if os.name != "nt" or not (root / ".venv").is_dir():
        return
    if plan["kind"] == "git":
        same = _git(root, "diff", "--quiet", plan["old"], plan["new"], "--", "setup.ps1").returncode == 0
    else:
        before = folder / "old" / "setup.ps1"
        same = before.is_file() and before.read_bytes() == (root / "setup.ps1").read_bytes()
    if same:
        return
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(root / "setup.ps1"), "-SkipExe"], cwd=root, stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr, timeout=3600, creationflags=_NO_WINDOW)
    if done.returncode:
        raise RuntimeError("the new version's setup did not finish")


def apply(folder: Path, wait: float = 120) -> bool:
    plan = _read(folder / "plan.json")
    if plan is None:
        return False
    with _hold(folder):
        end = time.time() + 60
        while _answers(plan["port"]) is not None or not _closed(Path(plan["data"])):
            if time.time() > end:
                _say(folder, "result.json", {"ok": False, "message": "MythicFrame did not close, so nothing was changed. Close it and try again."})
                return False
            time.sleep(0.3)
        try:
            swap(plan, folder)
            _packages(plan, folder)
            if _start_and_ask(plan, plan["to"], wait) is None:
                raise RuntimeError("the new version did not start")
        except Exception as exc:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), type(exc).__name__, exc, flush=True)
            if (folder / "swap.json").exists():
                go_back(plan, folder)
            _say(folder, "result.json", {"ok": False, "message": f"The update to {plan['to']} was undone: {exc}. You are back on {plan['from']} and your data is as it was."})
            _start(plan)
            return False
        (folder / "swap.json").unlink(missing_ok=True)
        _say(folder, "result.json", {"ok": True, "message": f"Updated from {plan['from']} to {plan['to']}."})
        shutil.rmtree(folder / "new", ignore_errors=True)
        return True


def _closed(data: Path) -> bool:
    """The app holds studio.lock while it runs."""
    path = data / "studio.lock"
    if os.name != "nt" or not path.is_file():
        return True
    import msvcrt

    try:
        with open(path, "a+b") as fh:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return True
    except OSError:
        return False


def recover(folder: Path) -> bool:
    """Run by the launcher when an update was cut off."""
    with _hold(folder):
        plan = _read(folder / "swap.json")
        if plan is None:  # it finished while this waited
            return False
        go_back(plan, folder)
        _say(folder, "result.json", {"ok": False, "message": f"The update to {plan['to']} was interrupted, so it was undone. You are on {plan['from']} and your data is as it was."})
        return True


if __name__ == "__main__":
    here = Path(sys.argv[-1]).resolve()
    recover(here) if "--recover" in sys.argv else apply(here)
