from pathlib import Path


class NeuralRenderer:
    """Primary renderer: warp source photo pixels with driving signal.

    Stub for R0; real model integration is R2.
    """

    def __init__(self) -> None:
        self.source: Path | None = None

    def load(self, source: Path) -> None:
        self.source = Path(source)

    def drive(self, bs: dict[str, float], head: list[float]) -> None:
        # R2: drive portrait model from smoothed tracker stream
        pass

    def frame(self) -> bytes:
        # R2: return rendered frame bytes
        return b""

    def kind(self) -> str:
        return "neural"
