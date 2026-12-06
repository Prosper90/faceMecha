from render.driver import SheetDriver


def test_force_moves_only_own_opacity():
    d = SheetDriver()
    d.update({})  # all at rest
    d.set_force("jaw", True, 0.5)
    ops = d.update({"eyeBlinkLeft": 1.0, "mouthSmileLeft": 1.0, "browOuterUpLeft": 1.0})
    # jaw forced to 0.5 -> opacity min(1, 0.5*1.6)=0.8
    assert ops["jaw"] > 0
    # other channels should respond to live input, not to jaw force
    # but jaw itself should be driven by force, not live jawOpen
    d2 = SheetDriver()
    d2.set_force("jaw", True, 0.5)
    ops2 = d2.update({"jawOpen": 0.0})
    assert ops2["jaw"] == min(1.0, 0.5 * 1.6)
    # ensure others remain 0 when no input and not forced
    assert ops2["blink"] == 0.0
    assert ops2["smile"] == 0.0
    assert ops2["brow"] == 0.0


def test_all_four_zero_leaves_neutral_one():
    d = SheetDriver()
    ops = d.update({"jawOpen": 0, "eyeBlinkLeft": 0, "eyeBlinkRight": 0, "mouthSmileLeft": 0, "mouthSmileRight": 0, "browOuterUpLeft": 0, "browOuterUpRight": 0})
    assert ops["neutral"] == 1.0
    assert ops["jaw"] == 0.0
    assert ops["blink"] == 0.0
    assert ops["smile"] == 0.0
    assert ops["brow"] == 0.0


def test_sub_threshold_snaps_to_zero():
    d = SheetDriver()
    # very small coefficient -> gain*coeff < 0.02 should snap to 0
    ops = d.update({"jawOpen": 0.01})  # 0.01*1.6 = 0.016 < 0.02
    assert ops["jaw"] == 0.0
