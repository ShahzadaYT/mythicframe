"""Lets devices at home through the Windows firewall. Reading needs no permission; changing asks Windows once.

This runs before the app opens for the home network. Otherwise Windows shows its own question,
and one that is not answered leaves a rule that blocks the app for good.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys

RULE = "MythicFrame on the home network"


def _program() -> str:
    """The file that really runs: the .venv starts another python, and uv reaches that one through a linked folder."""
    return os.path.realpath(getattr(sys, "_base_executable", "") or sys.executable)


def _q(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _encoded(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode()


def _powershell(script: str, timeout: float) -> str:
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", _encoded(script)], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode:
        raise OSError("Windows did not do it")
    return done.stdout


def check_script(program: str, port: int) -> str:
    """Private networks are profile 2; protocol 6 is TCP and 256 any; action 1 allows and 0 blocks."""
    return f"""$ErrorActionPreference = 'Stop'
$fw = New-Object -ComObject HNetCfg.FwPolicy2
$r = @($fw.Rules | Where-Object {{ $_.Enabled -and $_.Direction -eq 1 -and $_.ApplicationName -eq {_q(program)} -and ($_.Protocol -eq 6 -or $_.Protocol -eq 256) -and ($_.Profiles -band 2) -and (-not $_.LocalPorts -or $_.LocalPorts -eq '*' -or ($_.LocalPorts -split ',') -contains '{int(port)}') }})
$n = @(Get-NetConnectionProfile -ErrorAction SilentlyContinue)
@{{ allowed = (-not $fw.FirewallEnabled(2)) -or [bool]@($r | Where-Object {{ $_.Action -eq 1 }}).Count
blocked = $fw.FirewallEnabled(2) -and [bool]@($r | Where-Object {{ $_.Action -eq 0 }}).Count
public = ($n.Count -gt 0) -and -not @($n | Where-Object {{ $_.NetworkCategory -ne 'Public' }}).Count }} | ConvertTo-Json -Compress"""


def allow_script(program: str, port: int) -> str:
    """Takes away blocks on this program for private networks and lets the same network in on this port. Nothing else."""
    return f"""$ErrorActionPreference = 'Stop'
Get-NetFirewallRule -DisplayName {_q(RULE)} -ErrorAction SilentlyContinue | Remove-NetFirewallRule
Get-NetFirewallApplicationFilter -Program {_q(program)} -ErrorAction SilentlyContinue | Get-NetFirewallRule | Where-Object {{ $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' -and "$($_.Profile)" -match 'Private|Any' }} | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName {_q(RULE)} -Direction Inbound -Action Allow -Program {_q(program)} -Protocol TCP -LocalPort {int(port)} -Profile Private -RemoteAddress LocalSubnet | Out-Null"""


def state(port: int) -> dict[str, bool]:
    """{allowed, blocked, public}. When Windows does not tell, nothing counts as allowed."""
    if os.name != "nt":
        return {"allowed": True, "blocked": False, "public": False}
    try:
        got = json.loads(_powershell(check_script(_program(), port), 20))
        return {k: bool(got[k]) for k in ("allowed", "blocked", "public")}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return {"allowed": False, "blocked": False, "public": False}


def let_in(port: int) -> None:
    """Raises ValueError, in words for the user, when devices cannot get in."""
    now = state(port)
    if now["public"]:
        raise ValueError("Windows treats this network as public, so it keeps phones out. If this is your home, open Windows Settings > Network & internet, choose your network and pick Private network. Then try again.")
    if now["allowed"] and not now["blocked"]:
        return
    script = f"$p = Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -Wait -PassThru -ArgumentList '-NoProfile','-NonInteractive','-EncodedCommand','{_encoded(allow_script(_program(), port))}'; exit $p.ExitCode"
    try:
        _powershell(script, 180)
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Windows did not get your permission, so your phone cannot get in. Try again and press Yes when Windows asks.") from None
