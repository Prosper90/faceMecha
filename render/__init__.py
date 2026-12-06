from pathlib import Path

from .neural import NeuralRenderer
from .procedural import ProceduralRenderer
from .rig import RigRenderer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VRM_EXTS = {".vrm"}


def select(source: Path | str | None) -> object:
    """Route by extension, fall back safely. Never raises."""
    try:
        if source is None:
            return ProceduralRenderer()
        p = Path(source)
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            r = NeuralRenderer()
        elif ext in VRM_EXTS:
            r = RigRenderer()
        else:
            return ProceduralRenderer()
        try:
            r.load(p)
        except Exception:
            return ProceduralRenderer()
        return r
    except Exception:
        return ProceduralRenderer()


__all__ = ["Renderer", "ProceduralRenderer", "RigRenderer", "NeuralRenderer", "select"]


# Re-export protocol for type checkers
try:
    from .base import Renderer
except Exception:
    pass
