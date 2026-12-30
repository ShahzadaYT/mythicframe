"""Opens the app to other devices at home, and starts it with Windows. Both are off until the user turns them on.

There is no PIN: the owner chose that. What keeps it at home is that only private addresses are answered,
nothing that came through a proxy or tunnel is, and web pages from elsewhere cannot use it.
"""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import socket
import subprocess
import threading
from typing import Any, Callable

from engine import firewall

_HOME = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
_PASSED_ON = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "Via")
SETTING = "home_network"


def is_home_address(ip: str) -> bool:
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(address in net for net in _HOME)


def my_address() -> str | None:
    """This PC's address on the home network. Connecting a UDP socket sends nothing; it only picks the way out."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
        except OSError:
            return None
    return ip if is_home_address(ip) else None


def why_refused(headers: Any, own_ip: str) -> str | None:
    """None when a request from another device may go on. The sender's address is checked before this."""
    if any(headers.get(h) for h in _PASSED_ON):
        return "This app only answers devices at home, not a proxy or tunnel"
    host = (headers.get("Host") or "").strip().lower()
    name = socket.gethostname().lower()
    if host.rsplit(":", 1)[0] not in (own_ip, name, f"{name}.local"):
        return "Forbidden host header"
    origin = (headers.get("Origin") or "").strip().lower()
    if origin and origin != f"http://{host}":
        return "Forbidden cross-origin request"
    return None


class HomeNetwork:
    """A second listener on the home address. The normal one stays on 127.0.0.1, so nothing changes for this PC."""

    def __init__(self, db: Any, open_server: Callable[[str], Any], port: int, *, address: Callable[[], str | None] = my_address, every: float = 20.0) -> None:
        self._db, self._open, self.port, self._address, self._every = db, open_server, port, address, every
        self._server: Any = None
        self._ip: str | None = None
        self._error = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.follow()
        # The PC can sign in before the network is there, and a router can hand out a new address.
        threading.Thread(target=self._watch, daemon=True, name="home-network").start()

    @property
    def on(self) -> bool:
        return self._db.get_setting(SETTING) is True

    def _watch(self) -> None:
        while not self._stop.wait(self._every):
            self.follow()

    def follow(self) -> None:
        """Make the listener match the switch and the address."""
        with self._lock:
            want = self._address() if self.on and not self._stop.is_set() else None
            if want == self._ip and (want is None or self._server is not None):
                return
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None
            self._ip, self._error = want, ""
            if want is None:
                return
            try:
                self._server = self._open(want)
            except OSError as exc:
                self._error = f"Could not open {want}:{self.port}: {exc.strerror or exc}"
                return
            threading.Thread(target=self._server.serve_forever, daemon=True, name="home-server").start()

    def turn(self, on: bool) -> dict[str, Any]:
        if on:  # before the door opens, or Windows asks by itself, on a screen nobody may be looking at
            firewall.let_in(self.port)
        self._db.set_setting(SETTING, bool(on))
        if on:
            self.follow()
        else:  # the request may have come through the listener that closes now
            threading.Timer(0.3, self.follow).start()
        return self.status()

    def status(self) -> dict[str, Any]:
        on, live = self.on, self._server is not None
        ip = self._ip if live else None
        note = self._error or ("No home network found. It opens by itself when there is one." if on and not live else "")
        # The name stays the same when the router hands out a new number, but not every device can find it.
        name = f"http://{socket.gethostname().lower()}.local:{self.port}"
        return {"on": on, "url": f"http://{ip}:{self.port}" if on and ip else None, "name_url": name if on and ip else None, "note": note}

    def close(self) -> None:
        self._stop.set()
        self.follow()


def _startup_link() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/MythicFrame.lnk"


def starts_with_windows() -> bool | None:
    """None when this PC cannot do it."""
    return _startup_link().is_file() if os.name == "nt" and os.environ.get("APPDATA") else None


def start_with_windows(on: bool, root: Path) -> bool:
    link = _startup_link()
    if not on:
        link.unlink(missing_ok=True)
        return False
    exe = root / "MythicFrame.exe"
    if not exe.is_file():
        raise ValueError("MythicFrame.exe is missing. Run setup.ps1 once, then try again.")
    script = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:MF_LINK);"
        "$s.TargetPath=$env:MF_EXE;$s.Arguments='-Background';$s.WorkingDirectory=$env:MF_ROOT;$s.Save()"
    )
    env = {**os.environ, "MF_LINK": str(link), "MF_EXE": str(exe), "MF_ROOT": str(root)}
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode or not link.is_file():
        raise RuntimeError(f"Windows did not save the start-up entry: {done.stderr.strip()[-200:]}")
    return True
