param()

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Exe = Join-Path $Repo "MythicFrame.exe"
$Target = if (Test-Path -LiteralPath $Exe) { $Exe } else { Join-Path $Repo "mythicframe.bat" }
$Desktop = [Environment]::GetFolderPath("Desktop")
$LinkPath = Join-Path $Desktop "MythicFrame.lnk"

$Wsh = New-Object -ComObject WScript.Shell
$Shortcut = $Wsh.CreateShortcut($LinkPath)
$Shortcut.TargetPath = $Target
$Shortcut.WorkingDirectory = $Repo
$Shortcut.Description = "MythicFrame Local AI Video Studio"
$Shortcut.Save()
Write-Host "Created desktop shortcut: $LinkPath -> $Target" -ForegroundColor Green
