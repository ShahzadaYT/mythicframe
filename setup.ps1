<#
.SYNOPSIS
  One-click setup for MythicFrame (auto-detects NVIDIA CUDA vs iGPU/CPU).
.DESCRIPTION
  - Checks Python, uv, ffmpeg, and NVIDIA GPU (nvidia-smi).
  - In CUDA mode: creates .venv, installs Apache-2.0 PyTorch CUDA + Diffusers + Hugging Face Hub
    with pinned CUDA wheels, then verifies that PyTorch can really use the GPU.
  - In iGPU/CPU mode: keeps setup zero-bloat (stdlib Python + ffmpeg) and notes optional sd-cli (MIT).
  - Compiles native MythicFrame.exe launcher via desktop\build_exe.ps1 (unless -SkipExe).
  - Optionally creates a Desktop shortcut (-CreateShortcut).
#>
param(
    [ValidateSet("auto", "nvidia", "cuda", "amd", "vulkan", "igpu")]
    [string]$Mode = "auto",
    [switch]$SkipExe,
    [switch]$CreateShortcut
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Repo

Write-Host "=== MythicFrame One-Click Setup ===" -ForegroundColor Yellow

$hasFfmpeg = [bool](Get-Command ffmpeg -ErrorAction SilentlyContinue)
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
$hasPython = [bool](Get-Command python -ErrorAction SilentlyContinue)
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)

if (-not $hasPython) {
    throw "Python 3.10+ is required. Install it from https://python.org or via: winget install Python.Python.3.12"
}
if (-not $hasFfmpeg) {
    Write-Warning "ffmpeg not found on PATH. Install it with: winget install Gyan.FFmpeg"
} else {
    Write-Host "[ok] ffmpeg detected" -ForegroundColor Green
}

$hasAmd = $false
try {
    $gpuNames = (Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }) -join " "
    if ($gpuNames -match "AMD|Radeon") { $hasAmd = $true }
} catch {}

$resolvedMode = if ($Mode -eq "auto") {
    if ($hasNvidia) { "nvidia" } elseif ($hasAmd) { "amd" } else { "igpu" }
} elseif ($Mode -eq "cuda") {
    "nvidia"
} else {
    $Mode
}

Write-Host "Setup mode: $resolvedMode" -ForegroundColor Cyan

if ($resolvedMode -eq "nvidia" -or $resolvedMode -eq "amd") {
    if ($hasUv) {
        $env:UV_CACHE_DIR = Join-Path $Repo ".mythicframe\uv-cache"
        $env:UV_LINK_MODE = "copy"
        Write-Host "[ok] uv wheel cache enabled at $env:UV_CACHE_DIR" -ForegroundColor DarkGreen
    }
    $venvDir = Join-Path $Repo ".venv"
    if (-not (Test-Path -LiteralPath $venvDir)) {
        if ($hasUv) {
            & uv venv $venvDir
        } else {
            & python -m venv $venvDir
        }
    }
    $venvPy = Join-Path $venvDir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPy)) {
        throw "Virtual environment python not found at $venvPy"
    }

    if ($resolvedMode -eq "nvidia") {
        Write-Host "Installing Apache-2.0 NVIDIA CUDA stack (PyTorch cu130 + Diffusers + HF Hub)..." -ForegroundColor Cyan
        if ($hasUv) {
            & uv pip install --python $venvPy torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
            & uv pip install --python $venvPy diffusers==0.43.0 transformers==5.27.1 accelerate safetensors huggingface_hub pillow "imageio[ffmpeg]" comfy-kitchen==0.2.44 peft==0.22.0 gguf==0.19.0
        } else {
            & $venvPy -m pip install --upgrade pip
            & $venvPy -m pip install torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
            & $venvPy -m pip install diffusers==0.43.0 transformers==5.27.1 accelerate safetensors huggingface_hub pillow "imageio[ffmpeg]" comfy-kitchen==0.2.44 peft==0.22.0 gguf==0.19.0
        }

        # Optional: NVIDIA RTX Video Super Resolution (about 540 MB, NVIDIA's own licence). Without it, clips are enlarged by FFmpeg.
        if ($hasUv) { & uv pip install --python $venvPy nvidia-vfx==0.2.0.0 } else { & $venvPy -m pip install nvidia-vfx==0.2.0.0 }
        if ($LASTEXITCODE -ne 0) { Write-Host "[skip] RTX upscaling could not be installed; basic resizing is used instead." -ForegroundColor Yellow }

        # cache-dit is not used, and installing it from PyPI can replace the CUDA build of PyTorch with a
        # CPU-only one. Remove it from installs made by v2.6.3 and earlier.
        if (Test-Path -Path (Join-Path $venvDir "Lib\site-packages\cache_dit-*.dist-info")) {
            if ($hasUv) { & uv pip uninstall --python $venvPy cache-dit } else { & $venvPy -m pip uninstall -y cache-dit }
        }

        & $venvPy -c "import torch, torchvision, sys; from diffusers import DiffusionPipeline; print('[check] torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) {
            throw "GPU check failed: PyTorch/Diffusers in $venvDir cannot use the NVIDIA GPU. See the output above; update the NVIDIA driver or delete .venv and re-run setup.ps1."
        }
        Write-Host "[ok] PyTorch can use the GPU" -ForegroundColor Green
        Write-Host "Note: For SageAttention Windows wheels, install matching your PyTorch/CUDA tuple from thu-ml/SageAttention." -ForegroundColor Gray
    } else {
        Write-Host "Installing AMD Radeon stack (DirectML + Diffusers + HF Hub)..." -ForegroundColor Cyan
        if ($hasUv) {
            & uv pip install --python $venvPy torch-directml diffusers transformers accelerate safetensors huggingface_hub pillow "imageio[ffmpeg]"
        } else {
            & $venvPy -m pip install --upgrade pip
            & $venvPy -m pip install torch-directml diffusers transformers accelerate safetensors huggingface_hub pillow "imageio[ffmpeg]"
        }
        Write-Host "Tip: For fastest AMD RDNA2/3/4 & Radeon iGPU GGUF speed, also drop stable-diffusion.cpp (sd-cli Vulkan build) on PATH." -ForegroundColor Gray
    }
} else {
    Write-Host "[ok] iGPU/CPU/Vulkan mode uses zero extra Python packages (stdlib + ffmpeg)." -ForegroundColor Green
    Write-Host "Optional: drop stable-diffusion.cpp (sd-cli Vulkan build) onto PATH for local AMD/Intel GGUF AI generation." -ForegroundColor Gray
}

if (-not $SkipExe) {
    $buildExe = Join-Path $Repo "desktop\build_exe.ps1"
    if (Test-Path -LiteralPath $buildExe) {
        & $buildExe
    }
}

if ($CreateShortcut) {
    $installShortcut = Join-Path $Repo "desktop\install_shortcut.ps1"
    if (Test-Path -LiteralPath $installShortcut) {
        & $installShortcut
    }
}

if (-not (Get-Command sd-cli -ErrorAction SilentlyContinue) -and -not (Test-Path -LiteralPath (Join-Path $Repo "tools\sd-cpp\sd-cli.exe"))) {
    Write-Host "Optional: photo models that are .gguf files need sd-cli (stable-diffusion.cpp, MIT licence, free)." -ForegroundColor Gray
    Write-Host "  Get it from https://github.com/leejet/stable-diffusion.cpp/releases and unzip it into tools\sd-cpp. Everything else works without it." -ForegroundColor Gray
}

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Green
Write-Host "Launch app : .\MythicFrame.exe  (or .\mythicframe.bat)"
if ($resolvedMode -eq "cuda") {
    Write-Host "Benchmark  : .\.venv\Scripts\python.exe -m bench.spike --mode cuda --model <model-path-or-repo-id> --matrix"
} else {
    Write-Host "Smoke test : python -m unittest discover -s tests -v"
}
