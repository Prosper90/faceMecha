"""Simple CPU photo driver: warps source photo pixels by tracked coefficients.

This is a pragmatic CPU fallback (not a neural portrait model). It preserves
source pixels and applies 2D deformations for head/jaw/blink/brows.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .prep import prepare_portrait


class PhotoDriver:
    def __init__(self) -> None:
        self.source: Path | None = None
        self.base: np.ndarray | None = None
        self.face_box: tuple[int, int, int, int] | None = None  # x,y,w,h in base

    def load(self, source: Path) -> tuple[bool, str | None]:
        r = prepare_portrait(source, matte=True, out_short=1024)
        if not r.ok or r.image is None:
            return False, r.reason
        self.source = Path(source)
        self.base = r.image.copy()
        # rough face box in prepared image (centered by prep)
        h, w = self.base.shape[:2]
        self.face_box = (int(w * 0.2), int(h * 0.15), int(w * 0.6), int(h * 0.7))
        return True, None

    def render(self, bs: dict[str, float], head: list[float]) -> np.ndarray | None:
        if self.base is None:
            return None
        img = self.base.copy()
        h, w = img.shape[:2]
        x, y, fw, fh = self.face_box or (int(w * 0.2), int(h * 0.15), int(w * 0.6), int(h * 0.7))

        # Head rotation from matrix (column-major 4x4)
        yaw = pitch = roll = 0.0
        if isinstance(head, list) and len(head) == 16:
            # approximate Euler from rotation matrix
            r00, r10, r20 = head[0], head[1], head[2]
            r01, r11, r21 = head[4], head[5], head[6]
            r02, r12, r22 = head[8], head[9], head[10]
            pitch = float(np.degrees(np.arcsin(np.clip(-r20, -1, 1))))
            yaw = float(np.degrees(np.arctan2(r21, r22)))
            roll = float(np.degrees(np.arctan2(r10, r00)))

        # Apply global head transform around face center
        cx, cy = x + fw / 2, y + fh / 2
        M = cv2.getRotationMatrix2D((cx, cy), -roll * 0.3, 1.0)
        # small perspective-ish shift for yaw/pitch
        dx = np.clip(yaw, -30, 30) * 1.5
        dy = np.clip(pitch, -30, 30) * 1.2
        M[0, 2] += dx
        M[1, 2] += dy
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Blink: darken upper eyelid bands
        blink_l = float(bs.get("eyeBlinkLeft", bs.get("blinkLeft", 0.0)) or 0.0)
        blink_r = float(bs.get("eyeBlinkRight", bs.get("blinkRight", 0.0)) or 0.0)
        blink_l = max(0.0, min(1.0, blink_l))
        blink_r = max(0.0, min(1.0, blink_r))
        eye_y = y + int(fh * 0.35)
        eye_h = max(2, int(fh * 0.06))
        for side, blink in [("l", blink_l), ("r", blink_r)]:
            ex = x + int(fw * (0.22 if side == "l" else 0.58))
            ew = int(fw * 0.20)
            if blink > 0.05:
                overlay = img.copy()
                cv2.ellipse(overlay, (ex + ew // 2, eye_y), (ew // 2, max(2, int(eye_h * blink))), 0, 0, 360, (30, 30, 30), -1)
                img = cv2.addWeighted(overlay, 0.6 * blink, img, 1 - 0.6 * blink, 0)

        # Jaw open: warp lower face downward
        jaw = float(bs.get("jawOpen", bs.get("aa", 0.0)) or 0.0)
        jaw = max(0.0, min(1.0, jaw))
        if jaw > 0.02:
            mouth_y = y + int(fh * 0.72)
            mouth_h = int(fh * 0.22)
            y0 = max(0, mouth_y)
            y1 = min(h, mouth_y + mouth_h)
            x0 = max(0, x + int(fw * 0.25))
            x1 = min(w, x + int(fw * 0.75))
            region = img[y0:y1, x0:x1]
            if region.size > 0:
                shift = int(jaw * fh * 0.08)
                M2 = np.float32([[1, 0, 0], [0, 1, shift]])
                warped = cv2.warpAffine(region, M2, (region.shape[1], region.shape[0]), borderMode=cv2.BORDER_REFLECT)
                # blend warped mouth region
                alpha = np.linspace(0, 1, region.shape[0], dtype=np.float32).reshape(-1, 1, 1)
                alpha = np.clip(alpha * 1.5, 0, 1) * (0.7 * jaw)
                blended = (warped.astype(np.float32) * alpha + region.astype(np.float32) * (1 - alpha)).astype(np.uint8)
                img[y0:y1, x0:x1] = blended
                # darken mouth opening
                dark = img.copy()
                cv2.ellipse(dark, ((x0 + x1) // 2, y0 + int((y1 - y0) * 0.35)), (int((x1-x0)*0.22), max(2, int(jaw*fh*0.03))), 0, 0, 360, (20, 15, 15), -1)
                img = cv2.addWeighted(dark, 0.7 * jaw, img, 1 - 0.7 * jaw, 0)

        # Smile: lift mouth corners slightly
        smile = max(float(bs.get("mouthSmileLeft", 0.0) or 0.0), float(bs.get("mouthSmileRight", 0.0) or 0.0), float(bs.get("happy", 0.0) or 0.0))
        smile = max(0.0, min(1.0, smile))
        if smile > 0.05:
            my = y + int(fh * 0.78)
            for sx in [x + int(fw * 0.32), x + int(fw * 0.68)]:
                y0 = max(0, my - int(fh * 0.05))
                y1 = min(h, my + int(fh * 0.05))
                x0 = max(0, sx - int(fw * 0.05))
                x1 = min(w, sx + int(fw * 0.05))
                region = img[y0:y1, x0:x1]
                if region.size > 0:
                    shift = -int(smile * fh * 0.02)
                    M3 = np.float32([[1, 0, 0], [0, 1, shift]])
                    img[y0:y1, x0:x1] = cv2.warpAffine(region, M3, (region.shape[1], region.shape[0]), borderMode=cv2.BORDER_REFLECT)

        # Brow raise
        brow = max(float(bs.get("browOuterUpLeft", 0.0) or 0.0), float(bs.get("browOuterUpRight", 0.0) or 0.0))
        brow = max(0.0, min(1.0, brow))
        if brow > 0.05:
            by = y + int(fh * 0.26)
            for bx in [x + int(fw * 0.3), x + int(fw * 0.7)]:
                y0 = max(0, by - int(fh * 0.04))
                y1 = min(h, by + int(fh * 0.04))
                x0 = max(0, bx - int(fw * 0.08))
                x1 = min(w, bx + int(fw * 0.08))
                region = img[y0:y1, x0:x1]
                if region.size > 0:
                    shift = -int(brow * fh * 0.015)
                    M4 = np.float32([[1, 0, 0], [0, 1, shift]])
                    img[y0:y1, x0:x1] = cv2.warpAffine(region, M4, (region.shape[1], region.shape[0]), borderMode=cv2.BORDER_REFLECT)

        return img
