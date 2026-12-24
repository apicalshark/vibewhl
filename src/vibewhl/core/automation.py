"""studio console-inspired breakpoint automation lanes for Volume, Pan, and Sends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from vibewhl.core.buffer import (
    SAMPLE_RATE,
    AudioBuffer,
    PanLaw,
    PanMode,
    apply_stereo_pan_array,
)
from vibewhl.core.errors import ParameterValidationError, validate_finite_float
from vibewhl.core.timeline import Timeline

CurveType = Literal["linear", "smooth", "step", "exp", "log"]
_VALID_CURVES = frozenset({"linear", "smooth", "step", "exp", "log"})
_NORM_CURVE_K: float = 4.0
_NORM_CURVE_EXP_K_MINUS_1: float = float(np.expm1(_NORM_CURVE_K))


def _warp_tension(t: np.ndarray, tension: float) -> np.ndarray:
    """Apply power-warped tension in ``[-1.0, 1.0]`` to normalized progress ``t`` in ``[0, 1]``.

    Negative tension produces concave-up (slow-start) curves; positive tension produces
    concave-down (fast-start) curves; ``0.0`` is identity.
    """
    clamped = float(np.clip(tension, -1.0, 1.0))
    if clamped == 0.0:
        return t
    return np.power(np.clip(t, 0.0, 1.0), 2.0 ** (-2.0 * clamped))


def _eval_segment_values(
    t: np.ndarray,
    y0: float | np.ndarray,
    y1: float | np.ndarray,
    curve: CurveType,
    tension: float,
) -> np.ndarray:
    """Evaluate a single curve/tension mode over normalized progress ``t`` in ``[0, 1]``.

    For ``"exp"`` and ``"log"`` segments:
    - When both endpoints are strictly positive (``y0 > 0`` and ``y1 > 0``, plus
      ``y0 != y1`` for ``"log"``), exact positive-ratio exponential / logarithmic
      interpolation is used (preserving geometric midpoints for filter sweeps).
    - When either endpoint is ``<= 0``, normalized exponential shaping
      ``s_exp(u) = (exp(k * u) - 1) / (exp(k) - 1)`` and its exact inverse
      ``s_log(u) = log(1 + (exp(k) - 1) * u) / k`` are mapped onto
      ``y0 + s(u) * (y1 - y0)`` so dB fades, 0..1 mixes, and -1..+1 pan moves retain
      smooth non-linear curvature without NaN/Inf.
    """
    if curve == "step":
        return np.broadcast_to(np.asarray(y0, dtype=np.float64), t.shape).copy()

    u = _warp_tension(t, tension)
    if curve == "linear":
        return y0 + u * (y1 - y0)
    if curve == "smooth":
        s = u * u * (3.0 - 2.0 * u)
        return y0 + s * (y1 - y0)
    if curve == "exp":
        y0_arr = np.asarray(y0, dtype=np.float64)
        y1_arr = np.asarray(y1, dtype=np.float64)
        if y0_arr.ndim == 0 and y1_arr.ndim == 0:
            y0_f = float(y0_arr)
            y1_f = float(y1_arr)
            if y0_f > 0.0 and y1_f > 0.0:
                return y0_f * np.power(y1_f / y0_f, u)
            s_exp = np.expm1(_NORM_CURVE_K * u) / _NORM_CURVE_EXP_K_MINUS_1
            return y0_f + s_exp * (y1_f - y0_f)
        pos = (y0_arr > 0.0) & (y1_arr > 0.0)
        safe_y0 = np.where(pos, y0_arr, 1.0)
        safe_y1 = np.where(pos, y1_arr, 1.0)
        exp_vals = safe_y0 * np.power(safe_y1 / safe_y0, u)
        s_exp = np.expm1(_NORM_CURVE_K * u) / _NORM_CURVE_EXP_K_MINUS_1
        norm_vals = y0_arr + s_exp * (y1_arr - y0_arr)
        return np.where(pos, exp_vals, norm_vals)
    if curve == "log":
        y0_arr = np.asarray(y0, dtype=np.float64)
        y1_arr = np.asarray(y1, dtype=np.float64)
        if y0_arr.ndim == 0 and y1_arr.ndim == 0:
            y0_f = float(y0_arr)
            y1_f = float(y1_arr)
            if y0_f > 0.0 and y1_f > 0.0 and y0_f != y1_f:
                lin = y0_f + u * (y1_f - y0_f)
                s = (np.log(lin) - np.log(y0_f)) / (np.log(y1_f) - np.log(y0_f))
                return y0_f + s * (y1_f - y0_f)
            s_log = np.log1p(_NORM_CURVE_EXP_K_MINUS_1 * u) / _NORM_CURVE_K
            return y0_f + s_log * (y1_f - y0_f)
        pos = (y0_arr > 0.0) & (y1_arr > 0.0) & (y0_arr != y1_arr)
        safe_y0 = np.where(pos, y0_arr, 1.0)
        safe_y1 = np.where(pos, y1_arr, 2.0)
        lin_safe = safe_y0 + u * (safe_y1 - safe_y0)
        s = (np.log(lin_safe) - np.log(safe_y0)) / (np.log(safe_y1) - np.log(safe_y0))
        log_vals = safe_y0 + s * (safe_y1 - safe_y0)
        s_log = np.log1p(_NORM_CURVE_EXP_K_MINUS_1 * u) / _NORM_CURVE_K
        norm_vals = y0_arr + s_log * (y1_arr - y0_arr)
        return np.where(pos, log_vals, norm_vals)
    return y0 + u * (y1 - y0)


def _eval_scalar_segment(
    t: float,
    y0: float,
    y1: float,
    curve: CurveType,
    tension: float,
) -> float:
    """Evaluate a single scalar point on a segment ``[y0, y1]`` at normalized ``t``."""
    if curve == "step" or y0 == y1:
        return float(y0)
    t_arr = np.array([t], dtype=np.float64)
    return float(_eval_segment_values(t_arr, float(y0), float(y1), curve, tension)[0])


@dataclass(frozen=True)
class AutomationPoint:
    """A single breakpoint `(beat, value)` on an AutomationLane.

    Optional ``curve`` overrides the owning lane's fallback ``curve`` for the
    outgoing segment ``[beat, next_beat]``. For ``"exp"`` and ``"log"`` curves,
    strictly positive endpoint pairs use exact positive-ratio interpolation,
    while ranges touching zero or negative values use normalized exponential /
    logarithmic shaping mapped onto ``[y0, y1]``. Optional ``tension`` in
    ``[-1.0, 1.0]`` bends non-step outgoing segments (``0.0`` = neutral).
    """

    beat: float
    value: float
    curve: CurveType | None = None
    tension: float = 0.0

    def __post_init__(self) -> None:
        b = validate_finite_float("AutomationPoint.beat", self.beat)
        v = validate_finite_float("AutomationPoint.value", self.value)
        if self.curve is not None and self.curve not in _VALID_CURVES:
            raise ParameterValidationError(
                f"AutomationPoint.curve must be one of {sorted(_VALID_CURVES)} or None, "
                f"got {self.curve!r}",
                parameter="AutomationPoint.curve",
                value=self.curve,
                valid_range=", ".join(sorted(_VALID_CURVES)),
            )
        t = validate_finite_float(
            "AutomationPoint.tension",
            self.tension,
            min_value=-1.0,
            max_value=1.0,
        )
        object.__setattr__(self, "beat", b)
        object.__setattr__(self, "value", v)
        object.__setattr__(self, "tension", t)


@dataclass
class AutomationLane:
    """Breakpoint automation lane with per-segment curve and tension interpolation."""

    points: list[AutomationPoint] = field(default_factory=list)
    curve: CurveType = "smooth"
    _smooth_source: tuple[tuple[AutomationPoint, ...], float, float] | None = field(
        default=None, repr=False, compare=False
    )
    _smooth_points_snapshot: tuple[AutomationPoint, ...] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.curve not in _VALID_CURVES:
            raise ValueError(
                f"AutomationLane.curve must be one of {sorted(_VALID_CURVES)}, got {self.curve!r}"
            )

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[float, float]],
        *,
        curve: CurveType = "smooth",
    ) -> AutomationLane:
        return cls(
            points=[AutomationPoint(beat=float(b), value=float(v)) for b, v in pairs],
            curve=curve,
        )

    def shift(self, delta_beats: float) -> AutomationLane:
        """Return a new lane with all point beats shifted by ``delta_beats``,
        preserving per-point ``curve``, ``tension``, and sliced curve metadata."""
        delta = float(delta_beats)
        shifted_pts = [
            AutomationPoint(
                beat=float(p.beat) + delta,
                value=float(p.value),
                curve=p.curve,
                tension=p.tension,
            )
            for p in self.points
        ]
        return AutomationLane(
            points=shifted_pts,
            curve=self.curve,
            _smooth_source=self._smooth_source,
            _smooth_points_snapshot=self._smooth_points_snapshot,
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
            if (
                cur.curve != orig.curve
                or abs(float(cur.tension) - float(orig.tension)) > 1e-9
            ):
                return None
        return shift

    @staticmethod
    def _eval_smooth_at_positions(
        pts: tuple[AutomationPoint, ...] | list[AutomationPoint],
        timeline: Timeline,
        x_pos: np.ndarray,
        default_curve: CurveType = "smooth",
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

        seg_specs: list[tuple[CurveType, float]] = [
            (
                p.curve if p.curve is not None else default_curve,
                float(p.tension),
            )
            for p in pts[:-1]
        ]
        unique_specs = set(seg_specs)
        if len(unique_specs) == 1:
            spec_curve, spec_tension = next(iter(unique_specs))
            if spec_curve == "smooth" and spec_tension == 0.0:
                s = t * t * (3.0 - 2.0 * t)
                out = np.where(dx > 0.0, y0 + s * (y1 - y0), y0)
            else:
                vals = _eval_segment_values(t, y0, y1, spec_curve, spec_tension)
                out = np.where(dx > 0.0, vals, y0)
        else:
            out = np.empty(x_pos.shape, dtype=np.float64)
            spec_groups: dict[tuple[CurveType, float], list[int]] = {}
            for seg_i, spec in enumerate(seg_specs):
                spec_groups.setdefault(spec, []).append(seg_i)
            for (spec_curve, spec_tension), seg_indices in spec_groups.items():
                mask = np.isin(idx, seg_indices)
                if not np.any(mask):
                    continue
                vals = _eval_segment_values(
                    t[mask], y0[mask], y1[mask], spec_curve, spec_tension
                )
                out[mask] = np.where(dx[mask] > 0.0, vals, y0[mask])

        out[x_pos < xs[0]] = ys[0]
        last_curve = seg_specs[-1][0]
        if last_curve == "step" and xs[-1] > xs[-2]:
            out[x_pos >= xs[-1]] = ys[-1]
        else:
            out[x_pos > xs[-1]] = ys[-1]
        return out.astype(np.float32)

    def evaluate(
        self, timeline: Timeline, num_samples: int, default: float = 0.0
    ) -> np.ndarray:
        """Sample the automation lane across `num_samples` as a float32 array."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if not self.points:
            return np.full(num_samples, float(default), dtype=np.float32)

        if self._smooth_source is not None:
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
                return self._eval_smooth_at_positions(
                    orig_pts, timeline, x_orig, default_curve=self.curve
                )

        pts = sorted(self.points, key=lambda p: p.beat)
        if len(pts) == 1:
            return np.full(num_samples, float(pts[0].value), dtype=np.float32)

        xs = np.array(
            [timeline.beats_to_samples(p.beat) for p in pts], dtype=np.float64
        )
        ys = np.array([p.value for p in pts], dtype=np.float64)

        has_overrides = any(p.curve is not None or p.tension != 0.0 for p in pts[:-1])
        if self.curve == "linear" and not has_overrides:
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
            pt_curve = pts[i].curve
            seg_curve: CurveType = pt_curve if pt_curve is not None else self.curve
            seg_tension = float(pts[i].tension)
            i0 = max(0, int(np.ceil(x0)))
            # Step curves hold y0 on [x0, x1): the sample at x1 already belongs to y1.
            # Non-step curves include the endpoint at y1.
            if seg_curve == "step":
                i1 = min(num_samples, int(np.ceil(x1)))
            else:
                i1 = min(num_samples, int(np.floor(x1)) + 1)
            if i0 >= i1 or x1 <= x0:
                continue
            if seg_curve == "step" or y0 == y1:
                out[i0:i1] = y0
            else:
                t = (np.arange(i0, i1, dtype=np.float64) - x0) / (x1 - x0)
                out[i0:i1] = _eval_segment_values(t, y0, y1, seg_curve, seg_tension)

        return out.astype(np.float32)

    def insert_time(self, at_beat: float, delta_beats: float) -> AutomationLane:
        """Shift automation breakpoints at or after ``at_beat`` forward by ``delta_beats``."""
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if delta_b <= 0.0:
            return self
        from dataclasses import replace as _dc_replace

        self.points = [
            _dc_replace(pt, beat=float(pt.beat) + delta_b)
            if float(pt.beat) >= at_b - 1e-9
            else pt
            for pt in self.points
        ]
        self._smooth_source = None
        return self

    def delete_range(self, start_beat: float, end_beat: float) -> AutomationLane:
        """Remove breakpoints inside ``[start_beat, end_beat)`` and shift later breakpoints earlier."""
        s_b = float(start_beat)
        e_b = float(end_beat)
        delta_b = e_b - s_b
        if delta_b <= 0.0:
            return self
        from dataclasses import replace as _dc_replace

        kept: list[AutomationPoint] = []
        for pt in self.points:
            b = float(pt.beat)
            if s_b <= b < e_b:
                continue
            if b >= e_b - 1e-9:
                pt = _dc_replace(pt, beat=max(0.0, b - delta_b))
            kept.append(pt)
        self.points = kept
        self._smooth_source = None
        return self

    def slice(
        self, start_beat: float, end_beat: float, timeline: Timeline | None = None
    ) -> AutomationLane:
        """Return the lane over ``[start_beat, end_beat]``, rebased to beat zero."""
        if end_beat <= start_beat:
            return AutomationLane(curve=self.curve)
        if not self.points:
            return AutomationLane(curve=self.curve)
        tl = timeline or Timeline()

        def _needs_slice_source(lane_pts: list[AutomationPoint]) -> bool:
            if self.curve != "linear":
                return True
            return any(
                (p.curve is not None and p.curve != "linear") or p.tension != 0.0
                for p in lane_pts
            )

        smooth_source: tuple[tuple[AutomationPoint, ...], float, float] | None = None
        if self._smooth_source is not None:
            shift = self._uniform_smooth_shift()
            if shift is not None:
                orig_pts, orig_start, orig_end = self._smooth_source
                new_start = min(
                    orig_end, max(orig_start, orig_start + float(start_beat) - shift)
                )
                new_end = min(
                    orig_end, max(new_start, orig_start + float(end_beat) - shift)
                )
                smooth_source = (orig_pts, new_start, new_end)
                eval_pts = list(orig_pts)
                query_offset = orig_start - shift
            else:
                eval_pts = sorted(self.points, key=lambda point: point.beat)
                if _needs_slice_source(eval_pts):
                    smooth_source = (
                        tuple(eval_pts),
                        float(start_beat),
                        float(end_beat),
                    )
                query_offset = 0.0
        else:
            eval_pts = sorted(self.points, key=lambda point: point.beat)
            if _needs_slice_source(eval_pts):
                smooth_source = (tuple(eval_pts), float(start_beat), float(end_beat))
            query_offset = 0.0

        pts = sorted(self.points, key=lambda point: point.beat)

        def value_and_style_at(
            beat: float, *, outgoing: bool
        ) -> tuple[float, CurveType | None, float]:
            q_beat = beat + query_offset
            if len(eval_pts) == 1 or q_beat < eval_pts[0].beat:
                return float(eval_pts[0].value), None, 0.0
            if q_beat == eval_pts[0].beat:
                last = 0
                while last + 1 < len(eval_pts) and eval_pts[last + 1].beat == q_beat:
                    last += 1
                p0 = eval_pts[last] if outgoing else eval_pts[0]
                return (
                    float(p0.value),
                    (p0.curve if outgoing else None),
                    (p0.tension if outgoing else 0.0),
                )
            if q_beat >= eval_pts[-1].beat:
                return float(eval_pts[-1].value), None, 0.0

            right = next(i for i, point in enumerate(eval_pts) if point.beat >= q_beat)
            if eval_pts[right].beat == q_beat:
                last = right
                while last + 1 < len(eval_pts) and eval_pts[last + 1].beat == q_beat:
                    last += 1
                p_at = eval_pts[last]
                return (
                    float(p_at.value),
                    (p_at.curve if outgoing else None),
                    (p_at.tension if outgoing else 0.0),
                )

            a, b = eval_pts[right - 1], eval_pts[right]
            seg_curve: CurveType = a.curve if a.curve is not None else self.curve
            seg_tension = float(a.tension)
            if seg_curve == "step":
                return (
                    float(a.value),
                    (a.curve if outgoing else None),
                    (a.tension if outgoing else 0.0),
                )
            xa, xb = tl.beats_to_samples(a.beat), tl.beats_to_samples(b.beat)
            x = tl.beats_to_samples(q_beat)
            t = 0.0 if xb == xa else (x - xa) / (xb - xa)
            val = _eval_scalar_segment(
                t, float(a.value), float(b.value), seg_curve, seg_tension
            )
            return (
                val,
                (a.curve if outgoing else None),
                (a.tension if outgoing else 0.0),
            )

        start_val, start_curve, start_tension = value_and_style_at(
            start_beat, outgoing=True
        )
        end_val, _, _ = value_and_style_at(end_beat, outgoing=False)

        selected = [
            AutomationPoint(0.0, start_val, curve=start_curve, tension=start_tension)
        ]
        selected.extend(
            AutomationPoint(
                float(p.beat - start_beat),
                float(p.value),
                curve=p.curve,
                tension=p.tension,
            )
            for p in pts
            if start_beat < p.beat < end_beat
        )
        selected.append(AutomationPoint(float(end_beat - start_beat), end_val))
        return AutomationLane(
            points=selected,
            curve=self.curve,
            _smooth_source=smooth_source,
            _smooth_points_snapshot=tuple(selected)
            if smooth_source is not None
            else None,
        )

    def scale(self, factor: float, *, pivot: float = 0.0) -> AutomationLane:
        """Return a new lane with values scaled around ``pivot``."""
        f = validate_finite_float("AutomationLane.scale.factor", factor)
        piv = validate_finite_float("AutomationLane.scale.pivot", pivot)
        return AutomationLane(
            points=[
                AutomationPoint(
                    beat=p.beat,
                    value=piv + (p.value - piv) * f,
                    curve=p.curve,
                    tension=p.tension,
                )
                for p in self.points
            ],
            curve=self.curve,
        )

    def offset(self, delta: float) -> AutomationLane:
        """Return a new lane with ``delta`` added to every point value."""
        d = validate_finite_float("AutomationLane.offset.delta", delta)
        return AutomationLane(
            points=[
                AutomationPoint(
                    beat=p.beat,
                    value=p.value + d,
                    curve=p.curve,
                    tension=p.tension,
                )
                for p in self.points
            ],
            curve=self.curve,
        )

    def invert(
        self,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        pivot: float | None = None,
    ) -> AutomationLane:
        """Return a new lane with values mirrored around ``pivot`` or ``[min_value, max_value]``."""
        if not self.points:
            return AutomationLane(points=[], curve=self.curve)
        if pivot is not None:
            piv = validate_finite_float("AutomationLane.invert.pivot", pivot)
            sum_bounds = 2.0 * piv
        else:
            lo = (
                validate_finite_float("AutomationLane.invert.min_value", min_value)
                if min_value is not None
                else min(p.value for p in self.points)
            )
            hi = (
                validate_finite_float("AutomationLane.invert.max_value", max_value)
                if max_value is not None
                else max(p.value for p in self.points)
            )
            sum_bounds = lo + hi
        return AutomationLane(
            points=[
                AutomationPoint(
                    beat=p.beat,
                    value=sum_bounds - p.value,
                    curve=p.curve,
                    tension=p.tension,
                )
                for p in self.points
            ],
            curve=self.curve,
        )

    def remap(
        self,
        in_min: float,
        in_max: float,
        out_min: float,
        out_max: float,
        *,
        clamp: bool = False,
    ) -> AutomationLane:
        """Return a new lane linearly remapping values from ``[in_min, in_max]`` to ``[out_min, out_max]``."""
        lo_in = validate_finite_float("AutomationLane.remap.in_min", in_min)
        hi_in = validate_finite_float("AutomationLane.remap.in_max", in_max)
        lo_out = validate_finite_float("AutomationLane.remap.out_min", out_min)
        hi_out = validate_finite_float("AutomationLane.remap.out_max", out_max)
        span_in = hi_in - lo_in
        if abs(span_in) <= 1e-15:
            raise ParameterValidationError(
                f"AutomationLane.remap requires in_min != in_max, got {lo_in} and {hi_in}",
                parameter="AutomationLane.remap.in_max",
                value=hi_in,
            )
        span_out = hi_out - lo_out
        pts: list[AutomationPoint] = []
        for p in self.points:
            t = (p.value - lo_in) / span_in
            if clamp:
                t = max(0.0, min(1.0, t))
            pts.append(
                AutomationPoint(
                    beat=p.beat,
                    value=lo_out + t * span_out,
                    curve=p.curve,
                    tension=p.tension,
                )
            )
        return AutomationLane(points=pts, curve=self.curve)

    def clamp(
        self,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> AutomationLane:
        """Return a new lane with values clamped to ``[min_value, max_value]``."""
        lo = (
            validate_finite_float("AutomationLane.clamp.min_value", min_value)
            if min_value is not None
            else None
        )
        hi = (
            validate_finite_float("AutomationLane.clamp.max_value", max_value)
            if max_value is not None
            else None
        )
        if lo is not None and hi is not None and lo > hi:
            raise ParameterValidationError(
                f"AutomationLane.clamp requires min_value <= max_value, got {lo} > {hi}",
                parameter="AutomationLane.clamp.min_value",
                value=lo,
            )
        pts: list[AutomationPoint] = []
        for p in self.points:
            val = p.value
            if lo is not None and val < lo:
                val = lo
            if hi is not None and val > hi:
                val = hi
            pts.append(
                AutomationPoint(
                    beat=p.beat,
                    value=val,
                    curve=p.curve,
                    tension=p.tension,
                )
            )
        return AutomationLane(points=pts, curve=self.curve)

    def reverse(
        self,
        *,
        start_beat: float | None = None,
        end_beat: float | None = None,
    ) -> AutomationLane:
        """Return a new lane with points mirrored in time across ``[start_beat, end_beat]``."""
        if not self.points:
            return AutomationLane(points=[], curve=self.curve)
        pts = sorted(self.points, key=lambda p: p.beat)
        lo = (
            validate_finite_float("AutomationLane.reverse.start_beat", start_beat)
            if start_beat is not None
            else pts[0].beat
        )
        hi = (
            validate_finite_float("AutomationLane.reverse.end_beat", end_beat)
            if end_beat is not None
            else pts[-1].beat
        )
        n = len(pts)
        rev: list[AutomationPoint] = []
        for idx in range(n - 1, -1, -1):
            p = pts[idx]
            # Outgoing segment from reversed point idx corresponds to original segment [idx-1 -> idx].
            if idx > 0:
                seg_curve = pts[idx - 1].curve
                seg_tension = -float(pts[idx - 1].tension)
            else:
                seg_curve = p.curve
                seg_tension = float(p.tension)
            rev.append(
                AutomationPoint(
                    beat=lo + hi - p.beat,
                    value=p.value,
                    curve=seg_curve,
                    tension=seg_tension,
                )
            )
        return AutomationLane(points=rev, curve=self.curve)

    def stretch(
        self,
        factor: float,
        *,
        anchor_beat: float = 0.0,
    ) -> AutomationLane:
        """Return a new lane with beat positions scaled by ``factor`` around ``anchor_beat``."""
        f = validate_finite_float("AutomationLane.stretch.factor", factor)
        if f <= 0.0:
            raise ParameterValidationError(
                f"AutomationLane.stretch.factor must be > 0, got {f}",
                parameter="AutomationLane.stretch.factor",
                value=f,
                valid_range="> 0",
            )
        anchor = validate_finite_float(
            "AutomationLane.stretch.anchor_beat", anchor_beat
        )
        return AutomationLane(
            points=[
                AutomationPoint(
                    beat=anchor + (p.beat - anchor) * f,
                    value=p.value,
                    curve=p.curve,
                    tension=p.tension,
                )
                for p in self.points
            ],
            curve=self.curve,
        )

    def repeat(
        self,
        count: int,
        *,
        period_beats: float | None = None,
    ) -> AutomationLane:
        """Return a new lane repeating points ``count`` times spaced by ``period_beats``."""
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ParameterValidationError(
                f"AutomationLane.repeat.count must be an integer >= 1, got {count!r}",
                parameter="AutomationLane.repeat.count",
                value=count,
                valid_range=">= 1",
            )
        if not self.points:
            return AutomationLane(points=[], curve=self.curve)
        pts = sorted(self.points, key=lambda p: p.beat)
        if count == 1:
            return AutomationLane(
                points=[
                    AutomationPoint(p.beat, p.value, curve=p.curve, tension=p.tension)
                    for p in pts
                ],
                curve=self.curve,
            )
        period = (
            validate_finite_float("AutomationLane.repeat.period_beats", period_beats)
            if period_beats is not None
            else float(pts[-1].beat - pts[0].beat)
        )
        if period <= 0.0:
            raise ParameterValidationError(
                f"AutomationLane.repeat requires period_beats > 0, got {period}",
                parameter="AutomationLane.repeat.period_beats",
                value=period,
                valid_range="> 0",
            )
        out: list[AutomationPoint] = []
        for cycle in range(count):
            shift = cycle * period
            for p in pts:
                cand = AutomationPoint(
                    beat=p.beat + shift,
                    value=p.value,
                    curve=p.curve,
                    tension=p.tension,
                )
                if (
                    out
                    and abs(out[-1].beat - cand.beat) <= 1e-12
                    and abs(out[-1].value - cand.value) <= 1e-12
                ):
                    out[-1] = cand
                else:
                    out.append(cand)
        return AutomationLane(points=out, curve=self.curve)

    def thin(self, tolerance: float = 0.01) -> AutomationLane:
        """Return a new lane removing redundant interior breakpoints within ``tolerance``."""
        tol = validate_finite_float(
            "AutomationLane.thin.tolerance", tolerance, min_value=0.0
        )
        if len(self.points) <= 2:
            return AutomationLane(
                points=[
                    AutomationPoint(p.beat, p.value, curve=p.curve, tension=p.tension)
                    for p in sorted(self.points, key=lambda pt: pt.beat)
                ],
                curve=self.curve,
            )
        pts = sorted(self.points, key=lambda p: p.beat)
        keep = [False] * len(pts)
        keep[0] = True
        keep[-1] = True

        def _rdp(lo: int, hi: int) -> None:
            if hi - lo <= 1:
                return
            p0, p1 = pts[lo], pts[hi]
            seg_curve: CurveType = p0.curve if p0.curve is not None else self.curve
            seg_tension = float(p0.tension)
            dx = p1.beat - p0.beat
            max_err = -1.0
            max_idx = -1
            for i in range(lo + 1, hi):
                pi = pts[i]
                pi_curve = pi.curve if pi.curve is not None else self.curve
                if (
                    pi_curve != seg_curve
                    or abs(float(pi.tension) - seg_tension) > 1e-9
                    or pi_curve == "step"
                    or seg_curve == "step"
                ):
                    keep[i] = True
                    _rdp(lo, i)
                    _rdp(i, hi)
                    return
                t = 0.0 if dx <= 0.0 else (pi.beat - p0.beat) / dx
                expected = _eval_scalar_segment(
                    t, p0.value, p1.value, seg_curve, seg_tension
                )
                err = abs(pi.value - expected)
                if err > max_err:
                    max_err = err
                    max_idx = i
            if max_idx != -1 and max_err > tol:
                keep[max_idx] = True
                _rdp(lo, max_idx)
                _rdp(max_idx, hi)

        _rdp(0, len(pts) - 1)
        thinned = [
            AutomationPoint(p.beat, p.value, curve=p.curve, tension=p.tension)
            for p, k in zip(pts, keep, strict=True)
            if k
        ]
        return AutomationLane(points=thinned, curve=self.curve)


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
    *,
    mode: PanMode = "balance",
    pan_law: PanLaw = "-3db_compensated",
    pan_l: float | np.ndarray | None = None,
    pan_r: float | np.ndarray | None = None,
) -> AudioBuffer:
    """Apply a pan automation lane (`-1.0..+1.0`) sample-accurately to `buf`."""
    if buf.num_samples == 0 or not lane.points:
        return AudioBuffer(buf.data.copy())
    pan_curve = np.clip(
        lane.evaluate(timeline, buf.num_samples, default=0.0), -1.0, 1.0
    )
    if pan_curve.size == 0:
        return AudioBuffer(buf.data.copy())
    return AudioBuffer(
        apply_stereo_pan_array(
            buf.data,
            pan_curve,
            mode=mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
        )
    )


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
    return AudioBuffer(
        (buf.data.astype(np.float64) * lin[np.newaxis, :]).astype(np.float32)
    )


def apply_pan_curve(
    buf: AudioBuffer,
    pan_curve: np.ndarray,
    *,
    mode: PanMode = "balance",
    pan_law: PanLaw = "-3db_compensated",
    pan_l: float | np.ndarray | None = None,
    pan_r: float | np.ndarray | None = None,
) -> AudioBuffer:
    """Apply a sample-rate pan curve to `buf` with configurable mode and pan law."""
    if buf.num_samples == 0:
        return AudioBuffer(buf.data.copy())
    curve = np.asarray(pan_curve, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        return AudioBuffer(buf.data.copy())
    if curve.size < buf.num_samples:
        curve = np.pad(curve, (0, buf.num_samples - curve.size), mode="edge")
    return AudioBuffer(
        apply_stereo_pan_array(
            buf.data,
            curve[: buf.num_samples],
            mode=mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
        )
    )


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
