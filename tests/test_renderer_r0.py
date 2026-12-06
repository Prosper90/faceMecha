from pathlib import Path

from render import select, ProceduralRenderer, RigRenderer, NeuralRenderer


def test_routes_images_to_neural():
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        r = select(Path(f"face{ext}"))
        assert isinstance(r, NeuralRenderer), ext
        assert r.kind() == "neural"


def test_routes_vrm_to_rig():
    r = select(Path("avatar.vrm"))
    assert isinstance(r, RigRenderer)
    assert r.kind() == "rig"


def test_none_falls_back_to_procedural():
    r = select(None)
    assert isinstance(r, ProceduralRenderer)
    assert r.kind() == "procedural"


def test_unknown_falls_back_to_procedural():
    r = select(Path("file.bmp"))
    assert isinstance(r, ProceduralRenderer)
    assert r.kind() == "procedural"


def test_never_raises():
    weird = [None, "", "noext", Path("."), Path("x.unknown"), 123, object()]
    for w in weird:
        r = select(w)  # type: ignore[arg-type]
        assert hasattr(r, "kind")
        assert r.kind() in {"neural", "rig", "procedural"}
