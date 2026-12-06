"""Procedural fallback head rig. Works with zero assets."""

from dataclasses import dataclass, field


@dataclass
class ProceduralRig:
    name: str = "procedural"
    targets: dict[str, float] = field(default_factory=dict)
    head_quat: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])

    def set(self, name: str, value: float) -> None:
        self.targets[name] = max(0.0, min(1.0, float(value)))

    def get(self, name: str) -> float:
        return self.targets.get(name, 0.0)
