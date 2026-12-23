"""studio console-inspired breakpoint automation lanes for Volume, Pan, and Sends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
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
    _smooth_source: tuple[tuple[AutomationPoint, ...], float, float] | None = field(
        default=None, repr=False, compare=False
    )
    _smooth_points_snapshot: tuple[AutomationPoint, ...] | None = field(
        default=None, repr=False, compare=False
    )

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

    def _uniform_smooth_shift(self) -> float | None:
        """Return beat shift if ``points`` still match the sliced snapshot (possibly shifted)."""
        if self._smooth_source is None or self._smooth_points_snapshot is None:
            return None
        snap = self._smooth_points_snapshot
        if len(self.points) != len(snap) or not snap:
            return None
        shift = float(self.points[0].beat) - float(snap[0].beat)
        for cur, orig in zip(self.points, snap, strict=True):
            if abs((float(cur.beat) - float(orig.beat)) - shift) > 1e-9:
                return None
            if abs(float(cur.value) - float(orig.value)) > 1e-9:
                return None
        return shift

    @staticmethod
    def _eval_smooth_at_positions(
        pts: tuple[AutomationPoint, ...] | list[AutomationPoint],
        timeline: Timeline,
        x_pos: np.ndarray,
    ) -> np.ndarray:
        if len(pts) == 1:
            return np.full(x_pos.shape, float(pts[0].value), dtype=np.float32)
        beats = np.array([p.beat for p in pts], dtype=np.float64)
        xs = timeline.beats_to_seconds_array(beats) * float(timeline.sample_rate)
        ys = np.array([p.value for p in pts], dtype=np.float64)
        idx = np.clip(np.searchsorted(xs, x_pos, side="right") - 1, 0, len(xs) - 2)
        x0 = xs[idx]
        x1 = xs[idx + 1]
        y0 = ys[idx]
        y1 = ys[idx + 1]
        dx = x1 - x0
        safe_dx = np.where(dx > 0.0, dx, 1.0)
        t = np.where(dx > 0.0, np.clip((x_pos - x0) / safe_dx, 0.0, 1.0), 0.0)
        s = t * t * (3.0 - 2.0 * t)
        out = np.where(dx > 0.0, y0 + s * (y1 - y0), y0)
        out[x_pos < xs[0]] = ys[0]
        out[x_pos > xs[-1]] = ys[-1]
        return out.astype(np.float32)

    def evaluate(self, timeline: Timeline, num_samples: int, default: float = 0.0) -> np.ndarray:
        """Sample the automation lane across `num_samples` as a float32 array."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if not self.points:
            return np.full(num_samples, float(default), dtype=np.float32)

        if self.curve == "smooth" and self._smooth_source is not None:
            shift = self._uniform_smooth_shift()
            if shift is not None:
                idx = np.arange(num_samples, dtype=np.float64)
                orig_pts, win_start, win_end = self._smooth_source
                sr = float(timeline.sample_rate)
                if not timeline.tempo_points:
                    spb = float(timeline.seconds_per_beat) * sr
                    x_lo = win_start * spb
                    x_hi = win_end * spb
                    x_orig = np.clip(idx + (win_start - shift) * spb, x_lo, x_hi)
                else:
                    b_local = timeline.seconds_to_beats_array(idx / sr)
                    b_orig = np.clip(b_local - shift + win_start, win_start, win_end)
                    x_orig = timeline.beats_to_seconds_array(b_orig) * sr
                return self._eval_smooth_at_positions(orig_pts, timeline, x_orig)

        pts = sorted(self.points, key=lambda p: p.beat)
        if len(pts) == 1:
            return np.full(num_samples, float(pts[0].value), dtype=np.float32)

        xs = np.array([timeline.beats_to_samples(p.beat) for p in pts], dtype=np.float64)
        ys = np.array([p.value for p in pts], dtype=np.float64)

        if self.curve == "linear":
            idx = np.arange(num_samples, dtype=np.float64)
            return np.interp(idx, xs, ys).astype(np.float32)

        out = np.empty(num_samples, dtype=np.float64)
        head_end = min(num_samples, max(0, int(np.floor(xs[0])) + 1))
        if head_end > 0:
            out[:head_end] = ys[0]
        tail_start = min(num_samples, max(0, int(np.ceil(xs[-1]))))
        if tail_start < num_samples:
            out[tail_start:] = ys[-1]

        for i in range(len(pts) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[i], ys[i + 1]
            i0 = max(0, int(np.ceil(x0)))
            # Step curves hold y0 on [x0, x1): the sample at x1 already belongs to y1.
            # (Including it here overwrote the tail with y0, applying the final step
            # point one sample late.) Smooth curves include the endpoint at y1.
            if self.curve == "step":
                i1 = min(num_samples, int(np.ceil(x1)))
            else:
                i1 = min(num_samples, int(np.floor(x1)) + 1)
            if i0 >= i1:
                continue
            if self.curve == "step" or x1 <= x0 or y0 == y1:
                out[i0:i1] = y0
            else:
                t = (np.arange(i0, i1, dtype=np.float64) - x0) / (x1 - x0)
                s = t * t * (3.0 - 2.0 * t)  # smoothstep S-curve
                out[i0:i1] = y0 + s * (y1 - y0)

        return out.astype(np.float32)

    def slice(self, start_beat: float, end_beat: float, timeline: Timeline | None = None) -> AutomationLane:
        """Return the lane over ``[start_beat, end_beat]``, rebased to beat zero."""
        if end_beat <= start_beat:
            return AutomationLane(curve=self.curve)
        if not self.points:
            return AutomationLane(curve=self.curve)
        tl = timeline or Timeline()

        smooth_source: tuple[tuple[AutomationPoint, ...], float, float] | None = None
        if self.curve == "smooth" and self._smooth_source is not None:
            shift = self._uniform_smooth_shift()
            if shift is not None:
                orig_pts, orig_start, orig_end = self._smooth_source
                new_start = min(orig_end, max(orig_start, orig_start + float(start_beat) - shift))
                new_end = min(orig_end, max(new_start, orig_start + float(end_beat) - shift))
                smooth_source = (orig_pts, new_start, new_end)
                eval_pts = list(orig_pts)
                query_offset = orig_start - shift
            else:
                eval_pts = sorted(self.points, key=lambda point: point.beat)
                smooth_source = (tuple(eval_pts), float(start_beat), float(end_beat))
                query_offset = 0.0
        else:
            eval_pts = sorted(self.points, key=lambda point: point.beat)
            if self.curve == "smooth":
                smooth_source = (tuple(eval_pts), float(start_beat), float(end_beat))
            query_offset = 0.0

        pts = sorted(self.points, key=lambda point: point.beat)

        def value_at(beat: float) -> float:
            q_beat = beat + query_offset
            if len(eval_pts) == 1 or q_beat <= eval_pts[0].beat:
                return float(eval_pts[0].value)
            if q_beat >= eval_pts[-1].beat:
                return float(eval_pts[-1].value)
            right = next(i for i, point in enumerate(eval_pts) if point.beat >= q_beat)
            a, b = eval_pts[right - 1], eval_pts[right]
            if self.curve == "step":
                if b.beat == q_beat:
                    last = right
                    while last + 1 < len(eval_pts) and eval_pts[last + 1].beat == q_beat:
                        last += 1
                    return float(eval_pts[last].value)
                return float(a.value)
            xa, xb = tl.beats_to_samples(a.beat), tl.beats_to_samples(b.beat)
            x = tl.beats_to_samples(q_beat)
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
        return AutomationLane(
            points=selected,
            curve=self.curve,
            _smooth_source=smooth_source,
            _smooth_points_snapshot=tuple(selected) if smooth_source is not None else None,
        )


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


def apply_width_curve(
    buf: AudioBuffer,
    width_curve: np.ndarray,
    *,
    mono_below_hz: float | None = None,
) -> AudioBuffer:
    """Apply a sample-rate mid/side width curve to `buf`.

    When ``mono_below_hz`` is specified, splits the signal with a causal
    4th-order Linkwitz-Riley (LR4) crossover at ``mono_below_hz``, sums the
    low band to mono so sub-bass remains phase-coherent, and applies the
    sample-rate stereo width curve only to the high band.
    """
    if buf.num_samples == 0:
        return AudioBuffer(buf.data.copy())
    curve = np.asarray(width_curve, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        return AudioBuffer(buf.data.copy())
    if curve.size < buf.num_samples:
        curve = np.pad(curve, (0, buf.num_samples - curve.size), mode="edge")
    width = np.clip(curve[: buf.num_samples], 0.0, 2.5)
    if mono_below_hz is None:
        mid = 0.5 * (buf.data[0] + buf.data[1])
        side = 0.5 * (buf.data[0] - buf.data[1]) * width.astype(np.float32)
        return AudioBuffer(np.vstack([mid + side, mid - side]).astype(np.float32))

    from scipy import signal

    fc = float(np.clip(mono_below_hz, 20.0, SAMPLE_RATE * 0.45))
    x = buf.data.astype(np.float64)
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    low = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, x, axis=1), axis=1)
    high = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, x, axis=1), axis=1)

    low_mid = 0.5 * (low[0] + low[1])
    low_mono = np.vstack([low_mid, low_mid])

    hi_mid = 0.5 * (high[0] + high[1])
    hi_side = 0.5 * (high[0] - high[1]) * width
    hi_wide = np.vstack([hi_mid + hi_side, hi_mid - hi_side])
    return AudioBuffer((low_mono + hi_wide).astype(np.float32))
