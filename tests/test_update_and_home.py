"""The update button and the switch for other devices at home. No internet and no real start-up entry is used."""

import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock
import zipfile

from engine import firewall, home_network as hn, updater as up
from engine.config import EngineConfig
from engine.server import HomeHTTPServer, MythicStudio, create_http_server


def release(version: str, extra: dict[str, str] | None = None) -> bytes:
    files = {"engine/__init__.py": f'__version__ = "{version}"\n', "engine/updater.py": "new", "ui/index.html": "new page", "desktop/run_app.ps1": "new", "engine/added.py": "added", **(extra or {})}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, text in files.items():
            z.writestr(name if name.startswith("!") else f"MythicFrame/{name}", text)
    return out.getvalue()


class UpdateCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "my app"
        for name, text in {"engine/__init__.py": '__version__ = "2.9.0"\n', "engine/updater.py": "old", "ui/index.html": "old page", "desktop/run_app.ps1": "old", "models.txt": "mine"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.data = self.root / ".mythicframe"
        (self.data / "media").mkdir(parents=True)
        (self.data / "media/film.mp4").write_text("my film")
        db = sqlite3.connect(self.data / "studio.db")
        db.execute("CREATE TABLE t (x)")
        db.execute("INSERT INTO t VALUES ('mine')")
        db.commit()
        db.close()
        self.busy, self.stopped = False, threading.Event()
        self.app = up.Updater(self.root, self.data, "2.9.0", busy=lambda: self.busy, stop_app=self.stopped.set, port=1)

    def offer(self, version="2.10.0", body=None, **change):
        body = release(version) if body is None else body
        name = f"MythicFrame-v{version}-win64.zip"
        asset = {"name": name, "size": len(body), "digest": "sha256:" + hashlib.sha256(body).hexdigest(), "browser_download_url": f"{up.FILES}v{version}/{name}", **change}
        answers = {up.LATEST: json.dumps({"tag_name": f"v{version}", "body": "notes", "assets": [asset]}).encode(), asset["browser_download_url"]: body}
        return mock.patch.object(up, "_get", lambda url, timeout=15: io.BytesIO(answers[url]))

    def run_it(self):
        with mock.patch.object(up.subprocess, "Popen") as started, mock.patch.object(up.time, "sleep"):
            self.app._run()
        return started

    def plan(self):
        return json.loads((self.app.folder / "plan.json").read_text())

    def text(self, name):
        return (self.root / name).read_text()


class Checks(UpdateCase):
    def test_ten_is_newer_than_nine(self):
        with self.offer():
            self.assertTrue(self.app.look()["newer"])
        self.assertGreater(up.number("v1.10.0"), up.number("1.9.0"))

    def test_a_good_release_is_prepared_and_nothing_is_swapped_yet(self):
        with self.offer():
            started = self.run_it()
        self.assertTrue(started.called and self.stopped.is_set())
        self.assertEqual(self.text("ui/index.html"), "old page")
        copy = sqlite3.connect(self.plan()["database"])
        self.assertEqual(copy.execute("SELECT x FROM t").fetchone()[0], "mine")
        copy.close()

    def refused(self, word, **offer):
        with self.offer(**offer):
            started = self.run_it()
        self.assertFalse(started.called or self.stopped.is_set())
        self.assertEqual(self.app._progress["state"], "failed")
        self.assertIn(word, self.app._progress["error"])
        self.assertEqual(self.text("ui/index.html"), "old page")

    def test_wrong_digest(self):
        self.refused("does not match", digest="sha256:" + "0" * 64)

    def test_no_digest(self):
        self.refused("can be checked", digest=None)

    def test_other_place(self):
        self.refused("can be checked", browser_download_url="https://github.com/someone/else/releases/download/v2.10.0/x.zip")

    def test_file_outside_the_program(self):
        for name in ("../evil.py", ".mythicframe/studio.db", "engine/../../evil.py", "engine/C:evil.py", "!engine/loose.py"):
            with self.subTest(name):
                self.refused("does not belong", body=release("2.10.0", {name: "x"}))

    def test_zip_says_another_version(self):
        self.refused("not the version", body=release("2.8.0"))

    def test_failed_backup_stops_it(self):
        with mock.patch.object(self.app, "_save_database", side_effect=RuntimeError("disk full")):
            self.refused("disk full")

    def test_not_while_something_is_made(self):
        self.busy = True
        with self.assertRaises(ValueError):
            self.app.install()

    def test_no_internet_is_said(self):
        with mock.patch.object(up, "_get", side_effect=OSError("no route")):
            self.assertIn("GitHub", self.app.status()["error"])


class Swap(UpdateCase):
    def setUp(self):
        super().setUp()
        with self.offer():
            self.run_it()

    def apply(self, starts=True):
        with mock.patch.object(up, "_start_and_ask", return_value=object() if starts else None), mock.patch.object(up, "_start") as again, mock.patch.object(up, "_answers", return_value=None):
            return up.apply(self.app.folder), again

    def unharmed(self):
        self.assertEqual((self.data / "media/film.mp4").read_text(), "my film")
        self.assertEqual(self.text("models.txt"), "mine")
        db = sqlite3.connect(self.data / "studio.db")
        self.assertEqual(db.execute("SELECT x FROM t").fetchall(), [("mine",)])
        db.close()

    def test_new_files_are_in_and_the_users_stay(self):
        self.assertTrue(self.apply()[0])
        self.assertEqual((self.text("ui/index.html"), self.text("engine/added.py")), ("new page", "added"))
        self.assertFalse((self.app.folder / "swap.json").exists())
        self.assertTrue(self.app.status(look=False)["last"]["ok"])
        self.unharmed()

    def test_new_version_that_does_not_start_is_undone(self):
        done, again = self.apply(starts=False)
        self.assertFalse(done)
        self.assertTrue(again.called)
        self.assertEqual(self.text("ui/index.html"), "old page")
        self.assertFalse((self.root / "engine/added.py").exists())
        self.assertIn("undone", self.app.status(look=False)["last"]["message"])
        self.unharmed()

    def test_cut_off_in_the_middle_is_undone_at_the_next_start(self):
        real, count = up._put, []

        def cut(src, dst):
            count.append(1)
            if len(count) == 3:
                raise KeyboardInterrupt  # like a power cut: no clean-up code runs
            real(src, dst)

        with mock.patch.object(up, "_put", cut), self.assertRaises(KeyboardInterrupt):
            up.swap(self.plan(), self.app.folder)
        self.assertEqual(self.text("engine/__init__.py"), '__version__ = "2.10.0"\n')  # half new
        for name in self.plan()["files"][:4]:
            self.assertTrue((self.root / name).is_file(), name)  # never missing
        self.assertTrue(up.recover(self.app.folder))
        self.assertEqual((self.text("engine/__init__.py"), self.text("ui/index.html")), ('__version__ = "2.9.0"\n', "old page"))
        self.assertFalse(up.recover(self.app.folder))
        self.unharmed()

    @unittest.skipUnless(os.name == "nt", "Windows keeps a running program locked")
    def test_app_that_stays_open_changes_nothing(self):
        from engine.safety import hold_instance_lock

        lock = hold_instance_lock(self.data / "studio.lock")
        try:
            with mock.patch.object(up.time, "time", side_effect=iter(range(0, 10**6, 30))), mock.patch.object(up.time, "sleep"), mock.patch.object(up, "_answers", return_value=None):
                self.assertFalse(up.apply(self.app.folder))
        finally:
            lock.close()
        self.assertEqual(self.text("ui/index.html"), "old page")


class GitCopy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.origin, self.root = Path(tmp.name) / "origin", Path(tmp.name) / "copy"
        self.origin.mkdir()
        self.git(self.origin, "init", "-q")
        self.commit(self.origin, "a.txt", "one")
        self.git(Path(tmp.name), "clone", "-q", str(self.origin), str(self.root))
        self.commit(self.origin, "a.txt", "two")
        self.git(self.origin, "tag", "v2.10.0")
        patched = mock.patch.object(up, "GIT", str(self.origin))
        patched.start()
        self.addCleanup(patched.stop)
        self.app = up.Updater(self.root, self.root / "data", "2.9.0", busy=lambda: False, stop_app=lambda: None)

    def git(self, where, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(where), *args], check=True, capture_output=True)

    def commit(self, where, name, text):
        (where / name).write_text(text)
        self.git(where, "add", "-A")
        self.git(where, "commit", "-qm", text)

    def test_moves_forward_and_back(self):
        plan = {**self.app._from_git({"newest": "2.10.0"}), "root": str(self.root)}
        folder = self.root / "data"
        folder.mkdir()
        up.swap(plan, folder)
        self.assertEqual((self.root / "a.txt").read_text(), "two")
        up.go_back(plan, folder)
        self.assertEqual((self.root / "a.txt").read_text(), "one")

    def test_own_commit_is_never_overwritten(self):
        self.commit(self.root, "mine.txt", "my work")
        with self.assertRaisesRegex(RuntimeError, "own saved work"):
            self.app._from_git({"newest": "2.10.0"})

    def test_unsaved_change_is_never_overwritten(self):
        (self.root / "a.txt").write_text("changed by me")
        with self.assertRaisesRegex(RuntimeError, "not saved in git"):
            self.app._from_git({"newest": "2.10.0"})
        self.assertEqual((self.root / "a.txt").read_text(), "changed by me")


REAL_LET_IN = firewall.let_in


class HomeNetworkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.studio = MythicStudio(EngineConfig(data_dir=Path(tmp.name)))
        self.addCleanup(self.studio.close)
        asked = mock.patch.object(firewall, "let_in")  # a test never asks Windows for anything
        self.let_in = asked.start()
        self.addCleanup(asked.stop)

    def test_the_firewall_comes_first(self):
        opened = []
        self.let_in.side_effect = ValueError("no permission")
        home = hn.HomeNetwork(self.studio.db, opened.append, 4200, address=lambda: "192.168.1.5", every=999)
        self.addCleanup(home.close)
        with self.assertRaises(ValueError):
            home.turn(True)
        self.assertEqual((home.on, opened), (False, []))

    def test_firewall_rule_is_narrow(self):
        script = firewall.allow_script("C:/it's/python.exe", 4200)
        for part in ("-LocalPort 4200", "-Profile Private", "-RemoteAddress LocalSubnet", "'C:/it''s/python.exe'"):
            self.assertIn(part, script)

    def test_firewall_asks_only_when_needed(self):
        for now, asks in (((True, False), 0), ((True, True), 1), ((False, False), 1)):
            with mock.patch.object(firewall, "state", return_value={"allowed": now[0], "blocked": now[1], "public": False}), mock.patch.object(firewall, "_powershell") as run:
                REAL_LET_IN(4200)
                self.assertEqual(run.call_count, asks, now)

    def test_only_home_addresses(self):
        for ip in ("192.168.50.7", "10.1.2.3", "172.16.0.1", "172.31.255.1"):
            self.assertTrue(hn.is_home_address(ip), ip)
        for ip in ("8.8.8.8", "172.32.0.1", "127.0.0.1", "169.254.1.1", "::1", "100.64.0.1", "x"):
            self.assertFalse(hn.is_home_address(ip), ip)
            self.assertFalse(HomeHTTPServer.verify_request(None, None, (ip, 1)), ip)

    def test_requests(self):
        def ask(**headers):
            return hn.why_refused({k.replace("_", "-"): v for k, v in headers.items()}, "192.168.1.5")

        self.assertIsNone(ask(Host="192.168.1.5:4200"))
        self.assertIsNone(ask(Host="192.168.1.5:4200", Origin="http://192.168.1.5:4200"))
        self.assertIsNone(ask(Host=f"{hn.socket.gethostname()}.local:4200"))
        for bad in ({}, {"Host": "evil.com"}, {"Host": "192.168.1.6:4200"}, {"Host": "192.168.1.5:4200", "Origin": "http://evil.com"}, {"Host": "192.168.1.5:4200", "Origin": "null"},
                    {"Host": "192.168.1.5:4200", "Origin": "http://192.168.1.5:9999"}, {"Host": "192.168.1.5:4200", "X-Forwarded-For": "1.2.3.4"}, {"Host": "192.168.1.5:4200", "Forwarded": "for=1.2.3.4"}, {"Host": "192.168.1.5:4200", "X-Real-IP": "1.2.3.4"}):
            self.assertIsNotNone(ask(**{k.replace("-", "_"): v for k, v in bad.items()}), bad)

    def test_the_switch_opens_and_closes_it(self):
        # 127.0.0.1 stands in for the home address, so the sender check is opened for this test only
        with mock.patch.object(HomeHTTPServer, "verify_request", return_value=True):
            ports = []

            def opened(ip):
                server = create_http_server(self.studio, host=ip, port=0, home=True)
                ports.append(server.server_address[1])
                return server

            home = hn.HomeNetwork(self.studio.db, opened, 0, address=lambda: "127.0.0.1", every=999)
            self.addCleanup(home.close)
            self.assertEqual((home.status()["on"], ports), (False, []))
            self.assertTrue(home.turn(True)["on"])

            def get(path, method="GET", **headers):
                c = http.client.HTTPConnection("127.0.0.1", ports[0], timeout=5)
                c.request(method, path, body="{}" if method == "POST" else None, headers=headers)
                r = c.getresponse()
                r.read()
                return r.status

            own = f"127.0.0.1:{ports[0]}"
            self.assertEqual(get("/api/app"), 200)
            self.assertEqual(get("/api/app", Host="evil.com"), 403)
            with mock.patch.object(self.studio, "pick_folder_dialog") as window:
                self.assertEqual(get("/api/dialog/pick-folder", "POST"), 400)
                window.assert_not_called()
            self.assertEqual(get("/media/x.png", **{"X-Forwarded-For": "1.2.3.4"}), 403)
            self.assertEqual(get("/api/settings/gate-mode", "POST", Origin="http://evil.com"), 403)
            self.assertNotEqual(get("/api/settings/gate-mode", "POST", Origin=f"http://{own}"), 403)
            home.turn(False)
            time.sleep(1.2)
            with self.assertRaises(OSError):
                get("/api/app")

    def test_new_address_is_followed(self):
        opened, where = [], ["192.168.1.5"]
        home = hn.HomeNetwork(self.studio.db, lambda ip: opened.append(ip) or mock.Mock(), 4200, address=lambda: where[0], every=999)
        home.turn(True)
        home.follow()
        where[0] = None
        home.follow()
        self.assertIn("No home network", home.status()["note"])
        where[0] = "192.168.1.9"
        home.follow()
        self.assertEqual((opened, home.status()["url"]), (["192.168.1.5", "192.168.1.9"], "http://192.168.1.9:4200"))
        home.close()


if __name__ == "__main__":
    unittest.main()
