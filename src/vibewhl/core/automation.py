"""studio console-inspired breakpoint automation lanes for Volume, Pan, and Sends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.timeline import Timeline


@dataclass(frozen=True)
class AutomationPoint:
    """A single breakpoint `(beat, value)` on an AutomationLane."""

    beat: float
    value: float


@dataclass
class AutomationLane:
    """Breakpoint automation lane with linear, smoothstep (S-curve), or step interpolation."""

    points: list[AutomationPoint] = field(default_factory=list)
    curve: Literal["linear", "smooth", "step"] = "smooth"

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[float, float]],
        *,
        curve: Literal["linear", "smooth", "step"] = "smooth",
    ) -> AutomationLane:
        return cls(
            points=[AutomationPoint(beat=float(b), value=float(v)) for b, v in pairs],
            curve=curve,
        )

    def evaluate(self, timeline: Timeline, num_samples: int, default: float = 0.0) -> np.ndarray:
        """Sample the automation lane across `num_samples` as a float32 array."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if not self.points:
            return np.full(num_samples, float(default), dtype=np.float32)

        pts = sorted(self.points, key=lambda p: p.beat)
        if len(pts) == 1:
            return np.full(num_samples, float(pts[0].value), dtype=np.float32)

        xs = np.array([timeline.beats_to_samples(p.beat) for p in pts], dtype=np.float64)
        ys = np.array([p.value for p in pts], dtype=np.float64)
        idx = np.arange(num_samples, dtype=np.float64)

        if self.curve == "linear":
            return np.interp(idx, xs, ys).astype(np.float32)

        out = np.empty(num_samples, dtype=np.float64)
        out[idx <= xs[0]] = ys[0]
        out[idx >= xs[-1]] = ys[-1]

        for i in range(len(pts) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[i], ys[i + 1]
            mask = (idx >= x0) & (idx <= x1)
            if not np.any(mask):
                continue
            if self.curve == "step" or x1 <= x0:
                out[mask] = y0
            else:
                t = (idx[mask] - x0) / (x1 - x0)
                s = t * t * (3.0 - 2.0 * t)  # smoothstep S-curve
                out[mask] = y0 + s * (y1 - y0)

        return out.astype(np.float32)


def apply_volume_automation(
    buf: AudioBuffer,
    lane: AutomationLane,
    timeline: Timeline,
) -> AudioBuffer:
    """Apply a dB volume automation lane sample-accurately to `buf`."""
    if buf.num_samples == 0 or not lane.points:
        return AudioBuffer(buf.data.copy())
    db_curve = lane.evaluate(timeline, buf.num_samples, default=0.0)
    lin = (10.0 ** (db_curve / 20.0)).astype(np.float32)
    return AudioBuffer(buf.data * lin[np.newaxis, :])


def apply_pan_automation(
    buf: AudioBuffer,
    lane: AutomationLane,
    timeline: Timeline,
) -> AudioBuffer:
    """Apply a constant-power pan automation lane (`-1.0..+1.0`) sample-accurately to `buf`."""
    if buf.num_samples == 0 or not lane.points:
        return AudioBuffer(buf.data.copy())
    pan_curve = np.clip(lane.evaluate(timeline, buf.num_samples, default=0.0), -1.0, 1.0)
    angles = (pan_curve + 1.0) * (np.pi / 4.0)
    gl = (np.cos(angles) * np.sqrt(2.0)).astype(np.float32)
    gr = (np.sin(angles) * np.sqrt(2.0)).astype(np.float32)
    out = np.vstack([buf.data[0] * gl, buf.data[1] * gr])
    return AudioBuffer(out)
