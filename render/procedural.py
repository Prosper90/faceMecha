from pathlib import Path


class ProceduralRenderer:
    def __init__(self) -> None:
        self.source = None
        self.last_bs: dict[str, float] = {}
        self.last_head: list[float] = []

    def load(self, source: Path) -> None:
        self.source = Path(source)

    def drive(self, bs: dict[str, float], head: list[float]) -> None:
        self.last_bs = dict(bs)
        self.last_head = list(head)

    def frame(self) -> bytes:
        return b""

    def kind(self) -> str:
        return "procedural"
