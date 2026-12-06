from pathlib import Path


class RigRenderer:
    def __init__(self) -> None:
        self.source: Path | None = None

    def load(self, source: Path) -> None:
        self.source = Path(source)

    def drive(self, bs: dict[str, float], head: list[float]) -> None:
        pass

    def frame(self) -> bytes:
        return b""

    def kind(self) -> str:
        return "rig"
