# CPU talking-head demo

Photo + audio in, mp4 out. No GPU, no tracker, unattended.

## Run
    bash setup.sh
    . .venv/bin/activate
    python demo.py --photo face.jpg --audio line.wav --max-seconds 15
    python demo.py --photo face.jpg --audio line.wav --restore     # better, slow

## What to feed it
- Photo: frontal, even light, eyes open, mouth closed, no glasses, 1024px+.
- Audio: any format, clean, one speaker, no music bed.
- Start at `--max-seconds 15`. A 15s clip is minutes on CPU; 60s is an
  overnight job. Do not start with a minute.

## Limits
Wav2Lip is 96px on the mouth region. Output is concept-grade, not broadcast.
It proves the pipeline; it will not satisfy a creative director. Restore helps,
it does not fix it. Broadcast quality needs the GPU model later.

## If it looks wrong
- Mouth on the wrong face: Wav2Lip picked the wrong detection. Re-crop tighter.
- Soft everything: add `--restore`.
- Silent output: check ffmpeg is on PATH and the audio file actually has sound.
- `numpy` errors: you are on numpy 2.x. `pip install "numpy<2"`.
