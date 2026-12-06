# Windows setup for CPU Wav2Lip spike. Run from this directory.
# Requires: Python 3.10, ffmpeg, git, curl (or Invoke-WebRequest fallback).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "== checks =="
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { throw "ffmpeg not found on PATH" }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "git not found on PATH" }

$py = $null
try { & py -3.10 -c "import sys; print(sys.executable)" | Out-Null; $py = "py -3.10" } catch {}
if (-not $py) { throw "Python 3.10 not found. Install with: winget install Python.Python.3.10" }
Write-Host "Using $py"

Write-Host "== clone =="
if (-not (Test-Path Wav2Lip)) { git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git }
if (-not (Test-Path GFPGAN))  { git clone --depth 1 https://github.com/TencentARC/GFPGAN.git }

Write-Host "== python deps (CPU only) =="
if (-not (Test-Path .venv)) { & py -3.10 -m venv .venv }
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install "numpy<2" "librosa==0.9.2" "numba==0.56.4" opencv-python mediapipe torch torchvision --index-url https://download.pytorch.org/whl/cpu
try { & $venvPy -m pip install -r Wav2Lip/requirements.txt } catch { Write-Warning "Wav2Lip requirements had issues; continuing" }
& $venvPy -m pip install basicsr facexlib gfpgan

Write-Host "== weights =="
New-Item -ItemType Directory -Force -Path Wav2Lip/checkpoints, Wav2Lip/face_detection/detection/sfd, models | Out-Null
function Get-IfMissing($url, $out) {
  if (Test-Path $out) { Write-Host "exists: $out"; return }
  Write-Host "downloading $out"
  curl.exe -L -o $out $url
}
Get-IfMissing "https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2Lip/wav2lip_gan.pth" "Wav2Lip/checkpoints/wav2lip_gan.pth"
Get-IfMissing "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/s3fd.pth" "Wav2Lip/face_detection/detection/sfd/s3fd.pth"
Get-IfMissing "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth" "models/GFPGANv1.3.pth"

Write-Host ""
Write-Host "If any download 404s, grab the file manually from the repo README and drop it at the path above."
Write-Host "Then run:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python demo.py --photo face.jpg --audio line.wav --max-seconds 15"
