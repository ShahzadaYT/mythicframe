"""Safety rails: memory admission gate, local LLM VRAM handoff, license guard, path safety."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import IO, Callable
from urllib import error as urlerror
from urllib import request as urlrequest


@dataclass(frozen=True)
class MemoryReading:
    """Snapshot of GPU VRAM and OS commit headroom in MiB."""

    vram_free_mib: int | None = None
    vram_total_mib: int | None = None
    commit_headroom_mib: int | None = None
    ram_free_mib: int | None = None


@dataclass(frozen=True)
class AdmissionPolicy:
    """Thresholds for starting a generation job safely."""

    mode: str = "report"  # "report" (warn) or "enforce" (block)
    min_vram_mib: int = 12000
    min_commit_headroom_mib: int = 3072
    predicted_peak_commit_mib: int = 0


@dataclass(frozen=True)
class AdmissionDecision:
    """Outcome of checking a job against the memory admission policy."""

    allowed: bool
    status: str  # "ok", "warn", "blocked"
    reasons: tuple[str, ...] = ()


def evaluate_admission(
    reading: MemoryReading,
    policy: AdmissionPolicy,
    *,
    requires_vram: bool = True,
) -> AdmissionDecision:
    """Decide whether a job may start given current memory readings."""
    issues: list[str] = []

    if requires_vram and reading.vram_free_mib is not None:
        if reading.vram_free_mib < policy.min_vram_mib:
            issues.append(
                f"Low VRAM: {reading.vram_free_mib} MiB free < {policy.min_vram_mib} MiB required"
            )

    if reading.commit_headroom_mib is not None:
        remaining = reading.commit_headroom_mib - policy.predicted_peak_commit_mib
        if remaining < policy.min_commit_headroom_mib:
            issues.append(
                f"Low commit headroom: {remaining} MiB projected < {policy.min_commit_headroom_mib} MiB floor"
            )

    if not issues:
        return AdmissionDecision(allowed=True, status="ok", reasons=())

    if policy.mode == "enforce":
        return AdmissionDecision(allowed=False, status="blocked", reasons=tuple(issues))

    return AdmissionDecision(allowed=True, status="warn", reasons=tuple(issues))


def hold_instance_lock(path: Path) -> IO[bytes] | None:
    """Claim a data folder for this process until the returned file is closed; None if another process has it."""
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


@dataclass
class VramCoordinator:
    """Coordinates exclusive GPU access between video jobs and resident local LLMs."""

    lock_file: Path | None = None
    handoff_url: str | None = None
    on_acquire: Callable[[str, int], None] | None = None
    on_release: Callable[[str], None] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _holder: str | None = field(default=None, init=False, repr=False)
    _acquired_at: float | None = field(default=None, init=False, repr=False)
    _required_vram_mib: int = field(default=0, init=False, repr=False)
    _last_handoff: str = field(default="none", init=False, repr=False)

    def _notify_webhook(self, action: str, job_id: str, required_vram_mib: int) -> None:
        if not self.handoff_url:
            self._last_handoff = f"local-{action}"
            return
        payload = json.dumps(
            {
                "action": action,
                "job_id": job_id,
                "required_vram_mib": required_vram_mib,
                "source": "mythicframe",
            }
        ).encode("utf-8")
        req = urlrequest.Request(
            self.handoff_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=3) as resp:
                self._last_handoff = f"webhook-{action}-{resp.status}"
        except (OSError, urlerror.URLError) as exc:
            self._last_handoff = f"webhook-{action}-unavailable:{type(exc).__name__}"

    def acquire_gpu(self, job_id: str, required_vram_mib: int = 0) -> bool:
        """Reserve the GPU for `job_id` and notify any local LLM coordinator to yield VRAM."""
        with self._lock:
            if self._holder is not None and self._holder != job_id:
                return False
            self._holder = job_id
            self._acquired_at = time.time()
            self._required_vram_mib = required_vram_mib
            if self.lock_file is not None:
                self.lock_file.parent.mkdir(parents=True, exist_ok=True)
                self.lock_file.write_text(
                    json.dumps(
                        {
                            "job_id": job_id,
                            "pid": os.getpid(),
                            "required_vram_mib": required_vram_mib,
                            "acquired_at": self._acquired_at,
                        }
                    ),
                    encoding="utf-8",
                )
        # Outside the lock: moving a chat model away takes seconds, and status() must keep answering.
        if self.on_acquire is not None:
            self.on_acquire(job_id, required_vram_mib)
        self._notify_webhook("acquire", job_id, required_vram_mib)
        return True

    def release_gpu(self, job_id: str) -> None:
        """Release the GPU lock and allow local LLMs to reload."""
        with self._lock:
            if self._holder != job_id:
                return
            self._holder = None
            self._acquired_at = None
            self._required_vram_mib = 0
            if self.lock_file is not None and self.lock_file.exists():
                try:
                    self.lock_file.unlink()
                except OSError:
                    pass
            if self.on_release is not None:
                self.on_release(job_id)
            self._notify_webhook("release", job_id, 0)

    def cleanup_stale_lock(self) -> bool:
        """Remove a leftover GPU lock file on server startup when no job is held in-process."""
        with self._lock:
            if self._holder is not None or self.lock_file is None or not self.lock_file.exists():
                return False
            try:
                self.lock_file.unlink()
                self._last_handoff = "stale-lock-cleaned"
                return True
            except OSError:
                return False

    def status(self) -> dict:
        with self._lock:
            return {
                "busy": self._holder is not None,
                "holder": self._holder,
                "required_vram_mib": self._required_vram_mib,
                "acquired_at": self._acquired_at,
                "last_handoff": self._last_handoff,
                "handoff_webhook_configured": bool(self.handoff_url),
            }


PERMISSIVE_LICENSES = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "cc0-1.0",
    }
)

RESTRICTED_MARKERS = (
    "gpl",
    "agpl",
    "non-commercial",
    "noncommercial",
    "cc-by-nc",
    "proprietary",
    "custom",
    "source-available",
)


class LicenseGuard:
    """Enforces clean-room license hygiene for engine plugins and reports model weight status."""

    @staticmethod
    def classify(spdx_or_text: str | None) -> str:
        """Return 'permissive', 'restricted', or 'unknown'."""
        if not spdx_or_text or not spdx_or_text.strip():
            return "unknown"
        normalized = spdx_or_text.strip().lower()
        if normalized in PERMISSIVE_LICENSES:
            return "permissive"
        for marker in RESTRICTED_MARKERS:
            if marker in normalized:
                return "restricted"
        return "unknown"

    @classmethod
    def check_engine_plugin(cls, name: str, license_id: str | None) -> tuple[bool, str]:
        """Engine plugins bundled into MythicFrame core must be permissively licensed."""
        tier = cls.classify(license_id)
        if tier == "permissive":
            return True, f"Plugin '{name}' allowed ({license_id})"
        return (
            False,
            f"Plugin '{name}' blocked by clean-room LicenseGuard (status={tier}, license={license_id!r})",
        )


def safe_resolve_path(base_dir: Path, user_path: str | Path) -> Path:
    """Resolve `user_path` under `base_dir` and reject any directory traversal."""
    base = base_dir.resolve()
    candidate = Path(user_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path escapes allowed directory: {user_path}") from exc
    return resolved


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "metadata.google.internal",
        "fd00:ec2::254",
    }
)


def _strip_host_port(host_header: str) -> str:
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[: end + 1] if end != -1 else raw
    if raw.count(":") == 1:
        return raw.rsplit(":", 1)[0]
    return raw


def is_allowed_host(host_header: str | None, bound_host: str = "127.0.0.1") -> bool:
    """Reject DNS-rebinding Host headers; permit loopback and the explicitly bound host."""
    if not host_header or not host_header.strip():
        return True
    hostname = _strip_host_port(host_header)
    allowed = set(_LOOPBACK_HOSTS)
    if bound_host and bound_host.strip() not in ("", "0.0.0.0", "::"):
        bh = bound_host.strip().lower()
        allowed.add(bh)
        allowed.add(f"[{bh}]" if ":" in bh and not bh.startswith("[") else bh)
    if bound_host in ("0.0.0.0", "::"):
        return True
    return hostname in allowed


def is_allowed_origin(origin_header: str | None, bound_host: str = "127.0.0.1") -> bool:
    """Block cross-site browser mutations while permitting non-browser clients (empty Origin)."""
    if not origin_header or not origin_header.strip():
        return True
    from urllib.parse import urlparse

    parsed = urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    return is_allowed_host(parsed.netloc, bound_host=bound_host)


def validate_outbound_url(url: str) -> str:
    """Allow only http/https outbound URLs and block cloud metadata endpoints (SSRF guard)."""
    from urllib.parse import urlparse

    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("URL must not be empty")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Blocked outbound URL scheme: {parsed.scheme!r} (only http/https allowed)")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Outbound URL is missing a valid hostname")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked outbound metadata host: {host}")
    return cleaned


def redact_secrets(text: str) -> str:
    """Redact common bearer tokens, API keys, and query-string credentials from logs/errors."""
    import re

    out = str(text or "")
    out = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}", r"\1[REDACTED]", out)
    out = re.sub(r"(?i)(key\s+)[A-Za-z0-9._\-:/]{8,}", r"\1[REDACTED]", out)
    out = re.sub(r"(?i)(access_token=)[^&\s\"']+", r"\1[REDACTED]", out)
    out = re.sub(r"\b(sk-[A-Za-z0-9_\-]{12,}|r8_[A-Za-z0-9_\-]{12,})", "[REDACTED]", out)
    return out
