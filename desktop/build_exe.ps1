param()

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$OutExe = Join-Path $Repo "MythicFrame.exe"

if (-not (Test-Path -LiteralPath $Csc)) {
    throw "csc.exe not found at $Csc. Use mythicframe.bat instead."
}

$Source = @"
using System;
using System.Diagnostics;
using System.IO;

static class Program {
    [STAThread]
    static void Main(string[] args) {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(baseDir, "desktop", "run_app.ps1");
        var psi = new ProcessStartInfo {
            FileName = "powershell.exe",
            Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"" + script + "\"" + (Array.IndexOf(args, "-Background") >= 0 ? " -Background" : ""),
            WorkingDirectory = baseDir,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        Process.Start(psi);
    }
}
"@

$TempCs = Join-Path $env:TEMP "mythicframe_launcher.cs"
Set-Content -LiteralPath $TempCs -Value $Source -Encoding UTF8
try {
    & $Csc /nologo /target:winexe /out:$OutExe $TempCs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutExe)) {
        throw "Failed to compile MythicFrame.exe"
    }
    Write-Host "Built standalone launcher: $OutExe" -ForegroundColor Green
} finally {
    Remove-Item -LiteralPath $TempCs -ErrorAction SilentlyContinue
}
