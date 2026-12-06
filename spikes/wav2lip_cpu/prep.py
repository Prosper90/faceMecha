"""Prepare a portrait and an audio track for Wav2Lip. CPU only."""
import argparse, pathlib, subprocess, sys
import cv2, numpy as np, mediapipe as mp

SIDE_FACTOR = 2.2   # crop width = face width * this (head + shoulders)
OUT = 1080

def prep_photo(src: pathlib.Path, dst: pathlib.Path) -> None:
    img = cv2.imread(str(src))
    if img is None:
        sys.exit(f"cannot read {src}")
    h, w = img.shape[:2]
    det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.detections:
        sys.exit("no face found - use a frontal, well-lit portrait")
    d = res.detections[0]
    b = d.location_data.relative_bounding_box
    fx, fy, fw, fh = b.xmin * w, b.ymin * h, b.width * w, b.height * h
    side = max(fw, fh) * SIDE_FACTOR
    cx, cy = fx + fw / 2, fy + fh / 2 - fh * 0.15
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        sys.exit("crop failed - try a wider shot")
    crop = cv2.resize(crop, (OUT, OUT), interpolation=cv2.INTER_LANCZOS4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), crop)
    print(f"[prep] face crop -> {dst}")

def prep_audio(src: pathlib.Path, dst: pathlib.Path, max_s: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    af = "silenceremove=start_periods=1:start_threshold=-45dB,loudnorm=I=-16:TP=-1.5"
    cmd = ["ffmpeg", "-y", "-i", str(src), "-t", str(max_s), "-ac", "1", "-ar", "16000",
           "-af", af, str(dst)]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"[prep] audio -> {dst}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photo", required=True, type=pathlib.Path)
    p.add_argument("--audio", required=True, type=pathlib.Path)
    p.add_argument("--work", default="work", type=pathlib.Path)
    p.add_argument("--max-seconds", default=30.0, type=float)
    a = p.parse_args()
    prep_photo(a.photo, a.work / "face.png")
    prep_audio(a.audio, a.work / "audio.wav", a.max_seconds)
