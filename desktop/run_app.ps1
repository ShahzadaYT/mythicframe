param(
    [int]$Port = 4200,
    [switch]$Background  # start with Windows: only the engine, no window
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $Repo

$VenvPython = Join-Path $Repo ".venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { "python" }
$Url = "http://127.0.0.1:$Port"
$ProfileDir = Join-Path $Repo ".mythicframe\desktop-profile"
New-Item -ItemType Directory -Force -Path $ProfileDir | Out-Null

# An update that was cut off (power, restart) is undone before anything starts. It waits when an update is still running.
$Update = Join-Path $Repo ".mythicframe\update"
if ((Test-Path -LiteralPath (Join-Path $Update "swap.json")) -and (Test-Path -LiteralPath (Join-Path $Update "apply.py"))) {
    Start-Process -FilePath $Python -ArgumentList "`"$Update\apply.py`"", "--recover", "`"$Update`"" -WindowStyle Hidden -Wait
}

# Reuse if already running, otherwise launch hidden backend.
$startedByUs = $false
$serverProc = $null
try {
    $null = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 1
} catch {
    $serverProc = Start-Process -FilePath $Python -ArgumentList "-m", "engine", "serve", "--port", "$Port" -WindowStyle Hidden -PassThru
    $startedByUs = $true
    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        try {
            $null = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 250
        }
    }
    if (-not $ready) {
        if ($serverProc -and -not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force }
        throw "MythicFrame backend failed to start on $Url."
    }
}

if ($Background) { return }

$Edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$Chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$Browser = if (Test-Path $Edge) { $Edge } elseif (Test-Path $Chrome) { $Chrome } else { $null }

if ($Browser) {
    $win = Start-Process -FilePath $Browser -ArgumentList "--app=$Url", "--window-size=1360,860", "--user-data-dir=$ProfileDir", "--no-first-run" -PassThru
    $win.WaitForExit()
    # With a MythicFrame window already open, the new process hands over to it and exits at once.
    $exeName = Split-Path -Leaf $Browser
    while (Get-CimInstance Win32_Process -Filter "Name='$exeName'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($ProfileDir) }) {
        Start-Sleep -Seconds 1
    }
} else {
    Start-Process $Url
    return
}

if ($startedByUs) {
    # Other devices at home may be working in it: closing the window here must not cut them off.
    try { if ((Invoke-RestMethod -Uri "$Url/api/app" -TimeoutSec 3).home.on) { return } } catch { }
    try {
        Invoke-RestMethod -Method POST -Uri "$Url/api/shutdown" -Body "{}" -ContentType "application/json" -TimeoutSec 2 | Out-Null
    } catch {
        if ($serverProc -and -not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force }
    }
}
