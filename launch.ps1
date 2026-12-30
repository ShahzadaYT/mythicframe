param(
    [int]$Port = 4200,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Repo

$VenvPython = Join-Path $Repo ".venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { "python" }
$Url = "http://127.0.0.1:$Port"

# Undo an update that was cut off, see desktop\run_app.ps1
$Update = Join-Path $Repo ".mythicframe\update"
if ((Test-Path -LiteralPath (Join-Path $Update "swap.json")) -and (Test-Path -LiteralPath (Join-Path $Update "apply.py"))) {
    Start-Process -FilePath $Python -ArgumentList "`"$Update\apply.py`"", "--recover", "`"$Update`"" -WindowStyle Hidden -Wait
}

Write-Host "Starting MythicFrame at $Url ..." -ForegroundColor Yellow
$proc = Start-Process -FilePath $Python -ArgumentList "-m", "engine", "serve", "--port", "$Port" -PassThru -WindowStyle Minimized

$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $null = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
        $ready = $true
        break
    } catch {
        Start-Sleep -Milliseconds 300
    }
}

if (-not $ready) {
    Write-Error "MythicFrame failed to become ready on $Url (PID $($proc.Id))."
    exit 1
}

Write-Host "MythicFrame ready (PID $($proc.Id))  |  MCP: $Url/mcp" -ForegroundColor Green
if (-not $NoBrowser) {
    Start-Process $Url
}
