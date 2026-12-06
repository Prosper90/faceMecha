import math

import numpy as np

from track import retarget
from rig.procedural import ProceduralRig


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)


def test_arkit_mapping():
    rig = ProceduralRig()
    bs = {
        "jawOpen": 0.7,
        "mouthSmileLeft": 0.4,
        "mouthSmileRight": 0.6,
        "mouthPucker": 0.3,
        "mouthFunnel": 0.2,
        "eyeBlinkLeft": 0.8,
        "eyeBlinkRight": 0.5,
        "browOuterUpLeft": 0.9,
        "browOuterUpRight": 0.1,
    }
    head = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    retarget(bs, head, rig)

    assert rig.get("aa") == 0.7
    assert rig.get("happy") == 0.6  # max of left/right
    assert rig.get("ou") == 0.3
    assert rig.get("oh") == 0.2
    assert rig.get("blinkLeft") == 0.8
    assert rig.get("blinkRight") == 0.5
    assert rig.get("blink") == 0.8  # max of both
    assert rig.get("browRaiseLeft") == 0.9
    assert rig.get("browRaiseRight") == 0.1


def test_clamped_and_no_nan():
    rig = ProceduralRig()
    bs = {
        "jawOpen": 2.5,
        "mouthSmileLeft": -1.0,
        "mouthSmileRight": float("nan"),
        "eyeBlinkLeft": 1.2,
        "eyeBlinkRight": -0.3,
    }
    head = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    retarget(bs, head, rig)

    for k, v in rig.targets.items():
        assert not is_nan(v), f"{k} is NaN"
        assert 0.0 <= v <= 1.0, f"{k} out of range: {v}"
    for x in rig.head_quat:
        assert not is_nan(x)
        assert abs(x) <= 1.1


def test_head_slerp():
    rig = ProceduralRig()
    # identity
    head_id = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    retarget({}, head_id, rig)
    q1 = list(rig.head_quat)
    # 90 deg rotation around Y in column-major
    c, s = 0.0, 1.0
    head_rot = [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]
    retarget({}, head_rot, rig)
    q2 = list(rig.head_quat)
    # should have moved but not snapped to target
    assert q1 != q2
    # target quat for 90deg Y is [0, sin(45deg), 0, cos(45deg)]
    target = [0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)]
    # q2 should be between q1 and target (slerp 0.25)
    dot_to_target = sum(a * b for a, b in zip(q2, target))
    dot_to_id = sum(a * b for a, b in zip(q2, [0, 0, 0, 1]))
    assert dot_to_target < 0.999, "snapped to target"
    assert dot_to_id < 0.999, "did not move"
