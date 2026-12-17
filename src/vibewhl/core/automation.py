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

    def slice(self, start_beat: float, end_beat: float, timeline: Timeline | None = None) -> AutomationLane:
        """Return the lane over ``[start_beat, end_beat]``, rebased to beat zero."""
        if end_beat <= start_beat:
            return AutomationLane(curve=self.curve)
        if not self.points:
            return AutomationLane(curve=self.curve)
        tl = timeline or Timeline()
        pts = sorted(self.points, key=lambda point: point.beat)
        # Evaluate at boundaries and preserve every interior breakpoint.  A
        # single retained interior point is not enough to describe the slice.
        def value_at(beat: float) -> float:
            if len(pts) == 1 or beat <= pts[0].beat:
                return float(pts[0].value)
            if beat >= pts[-1].beat:
                return float(pts[-1].value)
            right = next(i for i, point in enumerate(pts) if point.beat >= beat)
            a, b = pts[right - 1], pts[right]
            if self.curve == "step":
                return float(a.value)
            xa, xb = tl.beats_to_samples(a.beat), tl.beats_to_samples(b.beat)
            x = tl.beats_to_samples(beat)
            t = 0.0 if xb == xa else (x - xa) / (xb - xa)
            if self.curve == "smooth":
                t = t * t * (3.0 - 2.0 * t)
            return float(a.value + t * (b.value - a.value))

        selected = [AutomationPoint(0.0, value_at(start_beat))]
        selected.extend(
            AutomationPoint(float(p.beat - start_beat), float(p.value))
            for p in pts if start_beat < p.beat < end_beat
        )
        selected.append(AutomationPoint(float(end_beat - start_beat), value_at(end_beat)))
        return AutomationLane(points=selected, curve=self.curve)


def apply_volume_automation(
    buf: AudioBuffer,
    lane: AutomationLane,
    timeline: Timeline,
) -> AudioBuffer:
    """Apply a dB volume automation lane sample-accurately to `buf`."""
    if buf.num_samples == 0 or not lane.points:
        return AudioBuffer(buf.data.copy())
    db_curve = lane.evaluate(timeline, buf.num_samples, default=0.0)
    if db_curve.size == 0:
        return AudioBuffer(buf.data.copy())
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
    if pan_curve.size == 0:
        return AudioBuffer(buf.data.copy())
    angles = (pan_curve + 1.0) * (np.pi / 4.0)
    gl = (np.cos(angles) * np.sqrt(2.0)).astype(np.float32)
    gr = (np.sin(angles) * np.sqrt(2.0)).astype(np.float32)
    out = np.vstack([buf.data[0] * gl, buf.data[1] * gr])
    return AudioBuffer(out)


def apply_width_automation(
    buf: AudioBuffer,
    lane: AutomationLane,
    timeline: Timeline,
) -> AudioBuffer:
    """Apply a mid/side width automation lane sample-accurately to `buf`."""
    if buf.num_samples == 0 or not lane.points:
        return AudioBuffer(buf.data.copy())
    width = np.clip(lane.evaluate(timeline, buf.num_samples, default=1.0), 0.0, 2.5)
    if width.size == 0:
        return AudioBuffer(buf.data.copy())
    mid = 0.5 * (buf.data[0] + buf.data[1])
    side = 0.5 * (buf.data[0] - buf.data[1]) * width.astype(np.float32)
    return AudioBuffer(np.vstack([mid + side, mid - side]).astype(np.float32))


def apply_gain_db_curve(buf: AudioBuffer, db_curve: np.ndarray) -> AudioBuffer:
    """Apply a sample-rate dB gain curve to `buf`."""
    if buf.num_samples == 0:
        return AudioBuffer(buf.data.copy())
    curve = np.asarray(db_curve, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        return AudioBuffer(buf.data.copy())
    if curve.size < buf.num_samples:
        curve = np.pad(curve, (0, buf.num_samples - curve.size), mode="edge")
    lin = np.power(10.0, curve[: buf.num_samples] / 20.0)
    return AudioBuffer((buf.data.astype(np.float64) * lin[np.newaxis, :]).astype(np.float32))


def apply_pan_curve(buf: AudioBuffer, pan_curve: np.ndarray) -> AudioBuffer:
    """Apply a sample-rate constant-power pan curve to `buf`."""
    if buf.num_samples == 0:
        return AudioBuffer(buf.data.copy())
    curve = np.asarray(pan_curve, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        return AudioBuffer(buf.data.copy())
    if curve.size < buf.num_samples:
        curve = np.pad(curve, (0, buf.num_samples - curve.size), mode="edge")
    pan = np.clip(curve[: buf.num_samples], -1.0, 1.0)
    angles = (pan + 1.0) * (np.pi / 4.0)
    gl = (np.cos(angles) * np.sqrt(2.0)).astype(np.float32)
    gr = (np.sin(angles) * np.sqrt(2.0)).astype(np.float32)
    return AudioBuffer(np.vstack([buf.data[0] * gl, buf.data[1] * gr]).astype(np.float32))


def apply_width_curve(buf: AudioBuffer, width_curve: np.ndarray) -> AudioBuffer:
    """Apply a sample-rate mid/side width curve to `buf`."""
    if buf.num_samples == 0:
        return AudioBuffer(buf.data.copy())
    curve = np.asarray(width_curve, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        return AudioBuffer(buf.data.copy())
    if curve.size < buf.num_samples:
        curve = np.pad(curve, (0, buf.num_samples - curve.size), mode="edge")
    width = np.clip(curve[: buf.num_samples], 0.0, 2.5)
    mid = 0.5 * (buf.data[0] + buf.data[1])
    side = 0.5 * (buf.data[0] - buf.data[1]) * width.astype(np.float32)
    return AudioBuffer(np.vstack([mid + side, mid - side]).astype(np.float32))
