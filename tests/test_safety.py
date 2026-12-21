"""Unit tests for MythicFrame safety rails."""

from pathlib import Path
import tempfile
import unittest

from engine.safety import (
    AdmissionPolicy,
    LicenseGuard,
    MemoryReading,
    VramCoordinator,
    evaluate_admission,
    safe_resolve_path,
)


class TestSafetyRails(unittest.TestCase):
    def test_admission_ok(self) -> None:
        dec = evaluate_admission(
            MemoryReading(vram_free_mib=15000, commit_headroom_mib=10000),
            AdmissionPolicy(mode="enforce", min_vram_mib=12000, min_commit_headroom_mib=3072),
        )
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.status, "ok")

    def test_admission_report_warns_enforce_blocks(self) -> None:
        reading = MemoryReading(vram_free_mib=8000, commit_headroom_mib=4000)
        warn = evaluate_admission(
            reading,
            AdmissionPolicy(mode="report", min_vram_mib=12000, min_commit_headroom_mib=3072),
        )
        self.assertTrue(warn.allowed)
        self.assertEqual(warn.status, "warn")

        block = evaluate_admission(
            reading,
            AdmissionPolicy(mode="enforce", min_vram_mib=12000, min_commit_headroom_mib=3072),
        )
        self.assertFalse(block.allowed)
        self.assertEqual(block.status, "blocked")
        self.assertTrue(any("VRAM" in r for r in block.reasons))

    def test_vram_coordinator_handoff(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            lock_file = Path(tmp) / "gpu.lock"
            coord = VramCoordinator(
                lock_file=lock_file,
                on_acquire=lambda jid, vram: events.append(f"acq:{jid}:{vram}"),
                on_release=lambda jid: events.append(f"rel:{jid}"),
            )
            self.assertTrue(coord.acquire_gpu("job_1", 12000))
            self.assertFalse(coord.acquire_gpu("job_2", 12000))
            self.assertTrue(lock_file.is_file())
            self.assertTrue(coord.status()["busy"])
            coord.release_gpu("job_1")
            self.assertFalse(coord.status()["busy"])
            self.assertFalse(lock_file.exists())
            self.assertEqual(events, ["acq:job_1:12000", "rel:job_1"])

    def test_license_guard(self) -> None:
        self.assertEqual(LicenseGuard.classify("Apache-2.0"), "permissive")
        self.assertEqual(LicenseGuard.classify("MIT"), "permissive")
        self.assertEqual(LicenseGuard.classify("GPL-3.0"), "restricted")
        self.assertEqual(LicenseGuard.classify("Custom Source-Available"), "restricted")
        ok, _ = LicenseGuard.check_engine_plugin("torch_cuda", "Apache-2.0")
        bad, _ = LicenseGuard.check_engine_plugin("mmgp", "GPLv3")
        self.assertTrue(ok)
        self.assertFalse(bad)

    def test_safe_resolve_path_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ok = safe_resolve_path(base, "sub/file.txt")
            self.assertEqual(ok, (base / "sub" / "file.txt").resolve())
            with self.assertRaises(ValueError):
                safe_resolve_path(base, "../escape.txt")


if __name__ == "__main__":
    unittest.main()
