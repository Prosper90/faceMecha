import cv2

from track import track


def test_fixture_clip_tracks():
    cap = cv2.VideoCapture("eval/fixtures/face_2s.mp4")
    assert cap.isOpened(), "fixture clip missing"
    total = 0
    ok_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total += 1
            bs, head, ok = track(frame)
            if ok:
                ok_count += 1
                assert isinstance(bs, dict) and len(bs) > 0
                assert len(head) == 16
                assert all(0.0 <= v <= 1.0 for v in bs.values())
    finally:
        cap.release()
    assert total > 0
    ratio = ok_count / total
    assert ratio >= 0.95, f"ok ratio {ratio:.2%} < 95% ({ok_count}/{total})"
