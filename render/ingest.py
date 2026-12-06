"""Expression set ingest (Form A: individual files, Form B: sprite sheet + manifest).

Per solution.md: neutral required, variants optional, never crash on missing variants.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SLOTS = ["neutral", "jaw", "blink", "smile", "brow"]
VARIANT_SLOTS = ["jaw", "blink", "smile", "brow"]
ALLOWED_EXTS = {".png", ".jpg", ".jpeg"}


@dataclass
class SlotStatus:
    slot: str
    status: str  # ok | missing | rejected
    reason: str | None = None
    path: str | None = None
    image: np.ndarray | None = None
    registration: dict[str, float] | None = None
    warning: str | None = None


@dataclass
class IngestResult:
    ok: bool
    reason: str | None = None
    slots: dict[str, SlotStatus] = field(default_factory=dict)
    registration: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_session(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "registration": self.registration,
            "slots": {
                k: {
                    "status": v.status,
                    "reason": v.reason,
                    "path": v.path,
                    "warning": v.warning,
                    "registration": v.registration,
                }
                for k, v in self.slots.items()
            },
        }


def _ensure_bgra(image: np.ndarray) -> np.ndarray:
    """Normalise image to BGRA (preserve alpha, add full opacity if missing)."""
    if image is None:
        return image
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 4:
        return image
    elif image.shape[2] == 3:
        alpha = np.full((image.shape[0], image.shape[1], 1), 255, dtype=image.dtype)
        image = np.concatenate([image, alpha], axis=2)
    return image


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _detect_faces(image: np.ndarray):
    h, w = image.shape[:2]
    try:
        import mediapipe as mp
        fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        res = fd.process(_to_rgb(image))
        fd.close()
        dets = []
        if res.detections:
            for d in res.detections:
                b = d.location_data.relative_bounding_box
                kps = [(kp.x * w, kp.y * h) for kp in d.location_data.relative_keypoints]
                dets.append({"bbox": [b.xmin * w, b.ymin * h, b.width * w, b.height * h], "keypoints": kps})
        return dets
    except Exception:
        pass
    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY) if image.shape[2] == 4 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
    return [{"bbox": [float(x), float(y), float(fw), float(fh)], "keypoints": []} for (x, y, fw, fh) in faces]


def _face_metrics(image: np.ndarray):
    dets = _detect_faces(image)
    if not dets:
        return None, "no face"
    if len(dets) > 1:
        return None, ">1 face"
    det = dets[0]
    kps = det.get("keypoints", [])
    h, w = image.shape[:2]
    bbox = det.get("bbox", [0, 0, w, h])
    if len(kps) >= 2:
        re, le = kps[0], kps[1]
        eye_mid = ((re[0] + le[0]) / 2.0, (re[1] + le[1]) / 2.0)
        iod = float(np.hypot(le[0] - re[0], le[1] - re[1]))
    else:
        x, y, fw, fh = bbox
        eye_mid = (x + fw / 2.0, y + fh * 0.38)
        iod = float(fw * 0.42)
    if iod <= 1e-6:
        iod = float(w) * 0.25
    return {"eye_mid": eye_mid, "iod": iod, "size": (w, h), "bbox": [float(v) for v in bbox]}, None


def _validate_image(path: Path, image: np.ndarray) -> tuple[bool, str | None, dict | None]:
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTS:
        return False, "wrong extension", None
    h, w = image.shape[:2]
    if min(h, w) < 512:
        return False, "<512px", None
    metrics, err = _face_metrics(image)
    if err:
        return False, err, None
    return True, None, metrics


def _dims_close(a: tuple[int, int], b: tuple[int, int], tol: float = 0.05) -> bool:
    aw, ah = a
    bw, bh = b
    return abs(aw - bw) / max(aw, bw, 1) <= tol and abs(ah - bh) / max(ah, bh, 1) <= tol


def _normalize_affine(metrics: dict) -> tuple[np.ndarray, tuple[int, int]]:
    # Canvas 1280x720 BGRA. Head at 42% of canvas height, centered horizontally, eye line at 40% from top.
    canvas_w, canvas_h = 1280, 720
    bbox = metrics.get("bbox")
    if bbox:
        _, _, _, fh = bbox
        head_h = max(float(fh) * 1.45, 1e-6)
    else:
        head_h = max(float(metrics["iod"]) * 3.2, 1e-6)
    target_head_h = canvas_h * 0.42
    scale = target_head_h / head_h
    eye_mid = metrics["eye_mid"]
    tx = canvas_w / 2.0 - scale * float(eye_mid[0])
    ty = canvas_h * 0.40 - scale * float(eye_mid[1])
    M = np.float32([[scale, 0.0, tx], [0.0, scale, ty]])
    return M, (canvas_w, canvas_h)


def _apply_affine_bgra(image: np.ndarray, M: np.ndarray, canvas_size: tuple[int, int]) -> np.ndarray:
    canvas_w, canvas_h = canvas_size
    # transparent border
    return cv2.warpAffine(
        image,
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _defringe_alpha(image_bgra: np.ndarray) -> np.ndarray:
    """Erode alpha 3x3 once then GaussianBlur 1.5 to kill matte fringe on transparent cutouts."""
    if image_bgra is None or image_bgra.shape[2] != 4:
        return image_bgra
    b, g, r, a = cv2.split(image_bgra)
    # Only defringe when there's real transparency (avoid damaging fully opaque images).
    if int(a.min()) >= 250:
        return image_bgra
    kernel = np.ones((3, 3), np.uint8)
    a = cv2.erode(a, kernel, iterations=1)
    a = cv2.GaussianBlur(a, (0, 0), 1.5)
    return cv2.merge([b, g, r, a])


def _registration(neutral_m: dict, variant_m: dict) -> dict[str, float]:
    # Compare against neutral's eye midpoint and interocular distance.
    # Store {dx, dy, scale} to apply to variant mesh position/scale.
    n_mid = neutral_m["eye_mid"]
    v_mid = variant_m["eye_mid"]
    n_iod = neutral_m["iod"]
    v_iod = variant_m["iod"]
    scale = float(n_iod / v_iod) if v_iod > 1e-6 else 1.0
    # after scaling variant, align to neutral eye mid (scale applied to offset)
    dx = float(n_mid[0] - scale * v_mid[0])
    dy = float(n_mid[1] - scale * v_mid[1])
    vw, vh = variant_m["size"]
    nw, nh = neutral_m["size"]
    return {"dx": dx, "dy": dy, "scale": scale, "imgW": float(vw), "imgH": float(vh), "neutralW": float(nw), "neutralH": float(nh)}


def _ingest_slots(slot_images: dict[str, tuple[Path, np.ndarray]]) -> IngestResult:
    result = IngestResult(ok=True, slots={s: SlotStatus(slot=s, status="missing") for s in SLOTS})

    if "neutral" not in slot_images:
        result.ok = False
        result.reason = "missing neutral"
        result.slots["neutral"] = SlotStatus(slot="neutral", status="rejected", reason="missing neutral")
        return result

    # Validate neutral (original) and compute normalisation affine from it.
    n_path, n_img_raw = slot_images["neutral"]
    n_img = _ensure_bgra(n_img_raw)
    n_ok, n_reason, n_metrics = _validate_image(n_path, n_img)
    if not n_ok:
        result.ok = False
        result.reason = n_reason
        result.slots["neutral"] = SlotStatus(slot="neutral", status="rejected", reason=n_reason, path=str(n_path))
        return result

    assert n_metrics is not None
    M, canvas_size = _normalize_affine(n_metrics)

    def _norm(img: np.ndarray) -> np.ndarray:
        return _defringe_alpha(_apply_affine_bgra(_ensure_bgra(img), M, canvas_size))

    # Normalise neutral and recompute metrics from normalised image.
    n_norm = _norm(n_img)
    n_metrics_norm, n_err = _face_metrics(n_norm)
    if n_err or n_metrics_norm is None:
        n_metrics_norm = {
            "eye_mid": (canvas_size[0] / 2.0, canvas_size[1] * 0.40),
            "iod": float(n_metrics["iod"]),
            "size": canvas_size,
            "bbox": [canvas_size[0] * 0.25, canvas_size[1] * 0.2, canvas_size[0] * 0.5, canvas_size[1] * 0.6],
        }
    nw, nh = n_metrics_norm["size"]
    n_cx, n_cy = n_metrics_norm["eye_mid"]
    n_reg = {"dx": 0.0, "dy": 0.0, "scale": 1.0, "imgW": float(nw), "imgH": float(nh), "faceCX": float(n_cx), "faceCY": float(n_cy)}
    result.slots["neutral"] = SlotStatus(slot="neutral", status="ok", path=str(n_path), image=n_norm, registration=n_reg)
    result.registration["neutral"] = n_reg

    # Validate + normalise variants; apply SAME affine.
    for slot in VARIANT_SLOTS:
        if slot not in slot_images:
            result.slots[slot] = SlotStatus(slot=slot, status="missing")
            continue
        v_path, v_img_raw = slot_images[slot]
        v_img = _ensure_bgra(v_img_raw)
        v_ok, v_reason, v_metrics = _validate_image(v_path, v_img)
        if not v_ok:
            result.ok = False
            result.reason = v_reason
            result.slots[slot] = SlotStatus(slot=slot, status="rejected", reason=v_reason, path=str(v_path))
            continue
        assert v_metrics is not None
        v_norm = _norm(v_img)
        v_metrics_norm, v_err = _face_metrics(v_norm)
        if v_err or v_metrics_norm is None:
            result.ok = False
            result.reason = v_err or "no face after normalisation"
            result.slots[slot] = SlotStatus(slot=slot, status="rejected", reason=result.reason, path=str(v_path))
            continue

        reg = _registration(n_metrics_norm, v_metrics_norm)
        warning = None
        iod_ratio = v_metrics_norm["iod"] / max(n_metrics_norm["iod"], 1e-6)
        if abs(iod_ratio - 1.0) > 0.25:
            warning = "poorly aligned"
        result.slots[slot] = SlotStatus(slot=slot, status="ok", path=str(v_path), image=v_norm, registration=reg, warning=warning)
        result.registration[slot] = reg

    # if any non-neutral slot rejected, whole set fails per "Reject the set..."
    if any(s.status == "rejected" and s.slot != "neutral" for s in result.slots.values()):
        result.ok = False
    return result


def ingest_form_a(paths: list[Path | str]) -> IngestResult:
    """Form A: individual files. Filenames are the contract."""
    slot_images: dict[str, tuple[Path, np.ndarray]] = {}
    for p in paths:
        path = Path(p)
        name = path.stem.lower()
        if name not in SLOTS:
            # ignore unknown files? spec only defines 5; be tolerant
            continue
        ext = path.suffix.lower()
        if ext not in ALLOWED_EXTS:
            result = IngestResult(ok=False, reason="wrong extension")
            result.slots = {s: SlotStatus(slot=s, status="missing") for s in SLOTS}
            result.slots[name] = SlotStatus(slot=name, status="rejected", reason="wrong extension", path=str(path))
            return result
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            result = IngestResult(ok=False, reason=f"cannot read {path.name}")
            result.slots = {s: SlotStatus(slot=s, status="missing") for s in SLOTS}
            result.slots[name] = SlotStatus(slot=name, status="rejected", reason=result.reason, path=str(path))
            return result
        slot_images[name] = (path, _ensure_bgra(img))
    # if neutral missing among provided
    if "neutral" not in slot_images:
        return _ingest_slots(slot_images)
    return _ingest_slots(slot_images)


def ingest_form_b(sheet_path: Path | str, manifest_path: Path | str | None = None) -> IngestResult:
    """Form B: one sprite sheet plus sheet.json alongside it."""
    sheet_path = Path(sheet_path)
    if manifest_path is None:
        manifest_path = sheet_path.with_name("sheet.json")
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return IngestResult(ok=False, reason="missing sheet.json", slots={s: SlotStatus(slot=s, status="missing") for s in SLOTS})
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return IngestResult(ok=False, reason="invalid sheet.json", slots={s: SlotStatus(slot=s, status="missing") for s in SLOTS})

    sheet_img = cv2.imread(str(sheet_path), cv2.IMREAD_UNCHANGED)
    if sheet_img is None:
        return IngestResult(ok=False, reason="cannot read sheet", slots={s: SlotStatus(slot=s, status="missing") for s in SLOTS})
    sheet_img = _ensure_bgra(sheet_img)

    cols = int(manifest.get("cols", 0))
    rows = int(manifest.get("rows", 0))
    slots = manifest.get("slots", [])
    if cols <= 0 or rows <= 0 or not isinstance(slots, list):
        return IngestResult(ok=False, reason="invalid sheet manifest", slots={s: SlotStatus(slot=s, status="missing") for s in SLOTS})

    h, w = sheet_img.shape[:2]
    cell_w = w // cols
    cell_h = h // rows
    slot_images: dict[str, tuple[Path, np.ndarray]] = {}
    for i, slot_name in enumerate(slots):
        if slot_name is None:
            continue
        if slot_name not in SLOTS:
            continue
        r = i // cols
        c = i % cols
        if r >= rows or c >= cols:
            continue
        cell = sheet_img[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w].copy()
        # write to a virtual path with .png ext for validation
        slot_images[slot_name] = (sheet_path.with_name(f"{slot_name}.png"), cell)

    return _ingest_slots(slot_images)
