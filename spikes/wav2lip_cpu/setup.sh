#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "== checks =="
command -v ffmpeg >/dev/null || { echo "need ffmpeg: sudo apt install ffmpeg"; exit 1; }
python3 -c 'import sys; assert sys.version_info[:2] in ((3,9),(3,10)), "use python 3.9 or 3.10"'

echo "== clone =="
[ -d Wav2Lip ] || git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git
[ -d GFPGAN ]  || git clone --depth 1 https://github.com/TencentARC/GFPGAN.git

echo "== python deps (CPU only) =="
python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q "numpy<2" "librosa==0.9.2" "numba==0.56.4" opencv-python mediapipe \
  torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -q -r Wav2Lip/requirements.txt || true
pip install -q basicsr facexlib gfpgan

echo "== weights =="
mkdir -p Wav2Lip/checkpoints Wav2Lip/face_detection/detection/sfd models
CKPT=Wav2Lip/checkpoints/wav2lip_gan.pth
[ -f "$CKPT" ] || curl -L -o "$CKPT" \
  https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2Lip/wav2lip_gan.pth
SFD=Wav2Lip/face_detection/detection/sfd/s3fd.pth
[ -f "$SFD" ] || curl -L -o "$SFD" \
  https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/s3fd.pth
[ -f models/GFPGANv1.3.pth ] || curl -L -o models/GFPGANv1.3.pth \
  https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth

echo
echo "If any download 404s, grab the file manually from the repo's README and"
echo "drop it at the path above. Then run:"
echo "  python demo.py --photo face.jpg --audio line.wav"
