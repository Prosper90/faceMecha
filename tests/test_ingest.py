import json
from pathlib import Path

import cv2
import numpy as np

from render.ingest import ingest_form_a, ingest_form_b


def _face_img(size=(512, 512)):
    # use lena as a real face base
    lena = cv2.imread("eval/fixtures/lena.jpg")
    return cv2.resize(lena, size, interpolation=cv2.INTER_LINEAR)


def _write(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


def test_form_a_all_five_pass(tmp_path):
    base = _face_img((512, 512))
    paths = []
    for name in ["neutral", "jaw", "blink", "smile", "brow"]:
        img = base.copy()
        # tiny per-variant perturbation so they're not identical bytes
        cv2.putText(img, name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        paths.append(_write(tmp_path / f"{name}.png", img))
    r = ingest_form_a(paths)
    assert r.ok, r.reason
    for s in ["neutral", "jaw", "blink", "smile", "brow"]:
        assert r.slots[s].status == "ok"


def test_missing_neutral_fails(tmp_path):
    base = _face_img()
    paths = [_write(tmp_path / "jaw.png", base)]
    r = ingest_form_a(paths)
    assert not r.ok
    assert r.reason == "missing neutral"


def test_two_faces_rejected(tmp_path):
    face = _face_img((512, 512))
    two = np.hstack([face, face])  # 1024x512, two faces
    r = ingest_form_a([_write(tmp_path / "neutral.png", two)])
    assert not r.ok
    assert r.reason == ">1 face"


def test_normalizes_to_canvas_and_preserves_alpha(tmp_path):
    import numpy as np
    neutral = _face_img((1280, 720))
    jaw = _face_img((800, 1000))  # different source dims; ingest should normalise, not reject
    # add alpha to neutral to verify preservation
    neutral_rgba = cv2.cvtColor(neutral, cv2.COLOR_BGR2BGRA)
    neutral_rgba[:, :, 3] = 200
    r = ingest_form_a([
        _write(tmp_path / "neutral.png", neutral_rgba),
        _write(tmp_path / "jaw.png", jaw),
    ])
    assert r.ok, r.reason
    # normalised canvas 1280x720 BGRA
    assert r.slots["neutral"].image is not None
    assert r.slots["neutral"].image.shape == (720, 1280, 4)
    assert r.slots["jaw"].image.shape == (720, 1280, 4)
    # alpha channel present (not all opaque 255 after defringe is fine, but channel exists)
    assert r.slots["neutral"].image[:, :, 3].mean() > 0


def test_sheet_manifest_cuts_five_slots(tmp_path):
    base = _face_img((512, 512))
    cols, rows = 3, 2
    sheet = np.zeros((rows * 512, cols * 512, 3), dtype=np.uint8)
    slots = ["neutral", "jaw", "blink", "smile", "brow", None]
    for i, name in enumerate(slots):
        r0 = (i // cols) * 512
        c0 = (i % cols) * 512
        cell = base.copy()
        if name:
            cv2.putText(cell, name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        sheet[r0:r0+512, c0:c0+512] = cell
    sheet_path = _write(tmp_path / "sheet.png", sheet)
    manifest = {"sheet": "sheet.png", "cols": cols, "rows": rows, "slots": slots}
    (tmp_path / "sheet.json").write_text(json.dumps(manifest), encoding="utf-8")
    r = ingest_form_b(sheet_path, tmp_path / "sheet.json")
    assert r.ok, r.reason
    for s in ["neutral", "jaw", "blink", "smile", "brow"]:
        assert r.slots[s].status == "ok"
