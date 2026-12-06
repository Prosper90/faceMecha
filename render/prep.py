"""R1 source preparation: detect, reject, align, crop, upscale, matte, best-frame pick."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass
class PrepResult:
    ok: bool
    image: np.ndarray | None = None
    reason: str | None = None
    score: float = 0.0


def _laplacian_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _detect_face(image: np.ndarray):
    # Use mediapipe solutions FaceDetection if available; fallback to haar cascade.
    h, w = image.shape[:2]
    try:
        import mediapipe as mp
        fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        res = fd.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        fd.close()
        dets = []
        if res.detections:
            for d in res.detections:
                b = d.location_data.relative_bounding_box
                dets.append({
                    "bbox": [b.xmin * w, b.ymin * h, b.width * w, b.height * h],
                    "score": float(d.score[0]) if d.score else 0.0,
                    "keypoints": [(kp.x * w, kp.y * h) for kp in d.location_data.relative_keypoints],
                })
        return dets
    except Exception:
        pass
    # Haar fallback
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
    dets = []
    for (x, y, fw, fh) in faces:
        dets.append({"bbox": [float(x), float(y), float(fw), float(fh)], "score": 1.0, "keypoints": []})
    return dets


def _detect_glasses(image: np.ndarray, bbox) -> bool:
    x, y, fw, fh = [int(v) for v in bbox]
    h, w = image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + fw), min(h, y + fh)
    face = image[y0:y1, x0:x1]
    if face.size == 0:
        return False
    fh2, fw2 = face.shape[:2]
    # eye band: roughly upper-middle of face
    ey0, ey1 = int(fh2 * 0.2), int(fh2 * 0.55)
    band = face[ey0:ey1, int(fw2 * 0.05):int(fw2 * 0.95)]
    if band.size == 0:
        return False
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    # glasses often create dark frames / high edge density in eye band
    edges = cv2.Canny(gray, 60, 160)
    edge_ratio = float(edges.mean()) / 255.0
    dark_ratio = float((gray < 45).mean())
    # heuristic: strong horizontal edges across eye band
    horiz = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    horiz_score = float(np.abs(horiz).mean()) / 255.0
    # conservative: require strong edge+dark evidence to avoid false positives on natural eyes
    return edge_ratio > 0.11 and dark_ratio > 0.12 and horiz_score > 0.07


def _align_and_crop(image: np.ndarray, det: dict, out_short: int = 1024) -> np.ndarray:
    h, w = image.shape[:2]
    x, y, fw, fh = det["bbox"]
    kps = det.get("keypoints", [])
    angle = 0.0
    if len(kps) >= 2:
        # keypoints: right eye, left eye, nose tip, mouth, right ear, left ear
        re, le = kps[0], kps[1]
        dx, dy = le[0] - re[0], le[1] - re[1]
        angle = float(np.degrees(np.arctan2(dy, dx)))
    # Reserve headroom: head (hairline-to-chin, ~1.45*fh) should sit at ~65% of frame height.
    head_h = fh * 1.45
    side = max(head_h / 0.65, max(fw, fh) * 2.0)
    # Center vertically so full hairline and chin stay inside with headroom above.
    cy = y + fh * 0.42
    cx = x + fw / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        rotated = cv2.copyMakeBorder(rotated, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = rotated[y0:y1, x0:x1]
    if crop.size == 0:
        crop = image.copy()
    # upscale to at least 1024 on short edge
    ch, cw = crop.shape[:2]
    short = min(ch, cw)
    if short < out_short:
        scale = out_short / short
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LANCZOS4)
    return crop


def _matte_composite(image: np.ndarray) -> np.ndarray:
    # simple center-weighted matte to a neutral scene plate
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, int(h * 0.45)
    ax, ay = int(w * 0.42), int(h * 0.48)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (61, 61), 0)
    alpha = mask.astype(np.float32) / 255.0
    plate = np.full_like(image, 32)
    # subtle gradient plate
    grad = np.linspace(50, 20, h, dtype=np.uint8)[:, None]
    plate[:, :, :] = grad[:, :, None]
    out = (image.astype(np.float32) * alpha[..., None] + plate.astype(np.float32) * (1 - alpha[..., None]))
    return np.clip(out, 0, 255).astype(np.uint8)


def prepare_portrait(path: Path | str, *, matte: bool = True, out_short: int = 1024) -> PrepResult:
    p = Path(path)
    img = cv2.imread(str(p))
    if img is None:
        return PrepResult(ok=False, reason=f"cannot read image: {p}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = _laplacian_sharpness(gray)
    if sharp < 20.0:
        return PrepResult(ok=False, reason="image too blurred")
    dets = _detect_face(img)
    if not dets:
        return PrepResult(ok=False, reason="no face found")
    if len(dets) > 1:
        # pick most confident, but flag ambiguous if close
        dets = sorted(dets, key=lambda d: d["score"], reverse=True)
        if len(dets) > 1 and dets[1]["score"] > dets[0]["score"] * 0.8:
            return PrepResult(ok=False, reason="ambiguous face detection")
    det = max(dets, key=lambda d: d["score"])
    if _detect_glasses(img, det["bbox"]):
        return PrepResult(ok=False, reason="glasses detected; use a portrait without glasses")
    crop = _align_and_crop(img, det, out_short=out_short)
    if matte:
        crop = _matte_composite(crop)
    return PrepResult(ok=True, image=crop, score=sharp)


def pick_best_frame(paths: Sequence[Path | str]) -> PrepResult:
    best: PrepResult | None = None
    reasons = []
    for p in paths:
        r = prepare_portrait(p, matte=False)
        if r.ok:
            # frontalness proxy: face centered and sharpness
            if best is None or r.score > best.score:
                best = r
        else:
            reasons.append(f"{Path(p).name}: {r.reason}")
    if best is None:
        return PrepResult(ok=False, reason="; ".join(reasons) or "no valid frames")
    # return matted final
    # re-run to get matte version for the chosen source
    # find path by re-evaluating? easier: matte the best image
    if best.image is not None:
        best.image = _matte_composite(best.image)
    return best
