# Wav2Lip CPU Spike — Notes

## Purpose
Concept proof for **Remote Spot** direction (`photo + audio -> mp4`) on **no-GPU / integrated graphics** hardware. This is **not** the main Face_Mecha pipeline.

## Fit with project docs
- `business.md`: useful as a concept demo for "photo in, mp4 out", but output is concept-grade; not broadcast and unlikely to pass the blind recognisability gate.
- `renderer.md`: **not** the R2 NeuralRenderer. Wav2Lip is audio-driven lip sync; renderer.md calls for a tracker-driven portrait renderer that warps source-photo pixels from live smoothed `bs/head`.
- `finalized.md`: live tracker/puppeteering (M0-M3) remains the core live-agent path.

## Constraints
- **Python 3.9 or 3.10 required** by the pinned deps (`numpy<2`, `numba==0.56.4`, `librosa==0.9.2`). Main repo uses Python 3.14.
- **CPU only** - expect slow renders (15s clip can take minutes; 60s can be overnight).
- **Quality** - 96px mouth region; concept-grade. GFPGAN `--restore` helps but doesn't make it broadcast.
- **Isolated env** - use `spikes/wav2lip_cpu/.venv`; do not install into main repo env.
- **Model licensing** - audit Wav2Lip/GFPGAN licenses before any commercial/public use.

## Windows quick start
```powershell
cd spikes/wav2lip_cpu
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\Activate.ps1
python demo.py --photo face.jpg --audio line.wav --max-seconds 15
```

If setup.sh is preferred, use Git Bash/WSL.
