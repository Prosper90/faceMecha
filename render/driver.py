"""Expression sheet driver logic (testable).

Per solution.md:
- neutral opacity 1, variants opacity 0 initially
- opacity = min(1, coefficient * gain), sub-threshold < 0.02 snaps to 0
- gains: jaw 1.6, blink 1.4, smile 0.9, brow 1.1
- per-channel slider (0-1) overrides live input, force toggle, current opacity readout
"""
from __future__ import annotations

from dataclasses import dataclass, field


GAINS = {
    "jaw": 1.6,
    "blink": 1.4,
    "smile": 0.9,
    "brow": 1.1,
}


def _snap(v: float) -> float:
    v = max(0.0, min(1.0, float(v)))
    return 0.0 if v < 0.02 else v


@dataclass
class ChannelState:
    gain: float
    opacity: float = 0.0
    forced: bool = False
    override: float = 0.0
    enabled: bool = True


class SheetDriver:
    def __init__(self) -> None:
        self.neutral_opacity: float = 1.0
        self.channels: dict[str, ChannelState] = {k: ChannelState(gain=g) for k, g in GAINS.items()}
        self.head: list[float] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    def set_enabled(self, channel: str, enabled: bool) -> None:
        if channel in self.channels:
            self.channels[channel].enabled = bool(enabled)
            if not enabled:
                self.channels[channel].opacity = 0.0

    def set_force(self, channel: str, forced: bool, value: float | None = None) -> None:
        ch = self.channels.get(channel)
        if not ch:
            return
        ch.forced = bool(forced)
        if value is not None:
            ch.override = max(0.0, min(1.0, float(value)))

    def set_override(self, channel: str, value: float) -> None:
        ch = self.channels.get(channel)
        if not ch:
            return
        ch.override = max(0.0, min(1.0, float(value)))

    def _coeff(self, bs: dict[str, float], channel: str) -> float:
        if channel == "jaw":
            return float(bs.get("jawOpen", 0.0) or 0.0)
        if channel == "blink":
            return max(float(bs.get("eyeBlinkLeft", 0.0) or 0.0), float(bs.get("eyeBlinkRight", 0.0) or 0.0))
        if channel == "smile":
            return float(bs.get("mouthSmileLeft", 0.0) or 0.0) + float(bs.get("mouthSmileRight", 0.0) or 0.0)
        if channel == "brow":
            return float(bs.get("browOuterUpLeft", 0.0) or 0.0) + float(bs.get("browOuterUpRight", 0.0) or 0.0)
        return 0.0

    def update(self, bs: dict[str, float] | None = None, head: list[float] | None = None) -> dict[str, float]:
        bs = bs or {}
        if head is not None:
            self.head = list(head)
        for name, ch in self.channels.items():
            if not ch.enabled:
                ch.opacity = 0.0
                continue
            coeff = ch.override if ch.forced else self._coeff(bs, name)
            ch.opacity = _snap(min(1.0, coeff * ch.gain))
        self.neutral_opacity = 1.0
        return self.opacities()

    def opacities(self) -> dict[str, float]:
        out = {"neutral": float(self.neutral_opacity)}
        for k, ch in self.channels.items():
            out[k] = float(ch.opacity)
        return out
