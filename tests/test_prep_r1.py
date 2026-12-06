from pathlib import Path

import cv2

from render.prep import prepare_portrait


FIX = Path("eval/fixtures")


def test_no_face_rejected():
    r = prepare_portrait(FIX / "no_face.png")
    assert not r.ok
    assert r.reason and "no face" in r.reason.lower()


def test_blurred_rejected():
    r = prepare_portrait(FIX / "blurred.png")
    assert not r.ok
    assert r.reason and "blur" in r.reason.lower()


def test_glasses_rejected():
    r = prepare_portrait(FIX / "glasses.png")
    assert not r.ok
    assert r.reason and "glasses" in r.reason.lower()


def test_good_portrait_produces_1024():
    r = prepare_portrait(FIX / "lena.jpg")
    assert r.ok, r.reason
    assert r.image is not None
    h, w = r.image.shape[:2]
    assert min(h, w) >= 1024
