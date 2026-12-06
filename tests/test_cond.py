import cv2
import numpy as np

from track import track, smooth, on_dropout, calibrate, apply_calibration


def test_still_fixture_low_variance():
    cap = cv2.VideoCapture("eval/fixtures/face_2s.mp4")
    assert cap.isOpened(), "fixture clip missing"
    raw_series: list[dict[str, float]] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            bs, head, ok = track(frame)
            if ok:
                raw_series.append(bs)
    finally:
        cap.release()

    assert len(raw_series) > 10
    # calibrate on first ~1s (30 frames) as neutral capture
    cal = calibrate(raw_series[:30])

    smoothed: dict[str, float] = {}
    calibrated_series: list[dict[str, float]] = []
    dt = 1 / 30
    for bs in raw_series:
        step = {}
        for k, v in bs.items():
            prev = smoothed.get(k, v)
            step[k] = max(0.0, min(1.0, smooth(prev, v, dt)))
        smoothed = step
        calibrated_series.append(apply_calibration(step, cal))

    keys = calibrated_series[0].keys()
    for k in keys:
        vals = [s.get(k, 0.0) for s in calibrated_series]
        var = float(np.var(vals))
        assert var < 0.01, f"channel {k} variance {var:.6f} >= 0.01"


def test_dropout_never_snaps_to_zero():
    # held pose at full activation
    state = {"bs": {"jawOpen": 1.0, "mouthSmileLeft": 1.0, "eyeBlinkLeft": 1.0}, "head": [1] * 16}
    # 300 ms at 60 fps = 18 frames
    for i in range(18):
        state = on_dropout(state)
        for k, v in state["bs"].items():
            assert v >= 0.05, f"{k} dropped below 0.05 at frame {i+1}: {v}"
    # also ensure never snapped to exactly 0
    for k, v in state["bs"].items():
        assert v > 0.0, f"{k} snapped to 0"
