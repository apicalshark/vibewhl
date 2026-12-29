"""Musical timeline, tempo map, note, CC, and pitch-bend event primitives."""

from __future__ import annotations

import itertools
import math
from bisect import bisect_right
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.theory.events import NoteEvent, NoteExpression  # noqa: F401
from vibewhl.theory.meter import MeterMap


class CCEvent(BaseModel):
    """A timed MIDI Continuous Controller event (e.g. CC1 Mod, CC11 Expression, CC64 Sustain)."""

    controller: int = Field(ge=0, le=127, description="MIDI CC number (0..127)")
    value: int = Field(ge=0, le=127, description="MIDI CC value (0..127)")
    beat: float = Field(ge=0.0, description="Time in beats (0-indexed)")
    channel: int = Field(default=0, ge=0, le=15, description="MIDI channel (0..15)")


class PitchBendEvent(BaseModel):
    """A timed pitch-bend event in semitones relative to center."""

    semitones: float = Field(description="Pitch offset in semitones (e.g. -2.0..+2.0)")
    beat: float = Field(ge=0.0, description="Time in beats (0-indexed)")
    channel: int = Field(default=0, ge=0, le=15, description="MIDI channel (0..15)")
    bend_range: float = Field(
        default=2.0, gt=0.0, description="Synth pitch bend range in semitones"
    )


class AftertouchEvent(BaseModel):
    """A timed MIDI channel-pressure (aftertouch) event."""

    value: int = Field(
        ge=0, le=127, description="MIDI channel aftertouch value (0..127)"
    )
    beat: float = Field(ge=0.0, description="Time in beats (0-indexed)")
    channel: int = Field(default=0, ge=0, le=15, description="MIDI channel (0..15)")


class PolyAftertouchEvent(BaseModel):
    """A timed MIDI polyphonic key-pressure (polytouch) event."""

    note: int = Field(ge=0, le=127, description="MIDI note number (0..127)")
    value: int = Field(
        ge=0, le=127, description="MIDI polyphonic aftertouch value (0..127)"
    )
    beat: float = Field(ge=0.0, description="Time in beats (0-indexed)")
    channel: int = Field(default=0, ge=0, le=15, description="MIDI channel (0..15)")


def sustain_pedal_events(
    change_beats: Sequence[float],
    *,
    release_gap_beats: float = 0.05,
    channel: int = 0,
) -> list[CCEvent]:
    """Generate realistic piano sustain-pedal (CC64) re-pedaling events at chord changes."""
    events: list[CCEvent] = []
    for idx, b in enumerate(change_beats):
        if idx > 0:
            events.append(
                CCEvent(
                    controller=64,
                    value=0,
                    beat=max(0.0, b - release_gap_beats),
                    channel=channel,
                )
            )
        events.append(CCEvent(controller=64, value=127, beat=b, channel=channel))
    if change_beats:
        events.append(
            CCEvent(
                controller=64, value=0, beat=change_beats[-1] + 4.0, channel=channel
            )
        )
    return events


def expression_swell(
    start_beat: float,
    end_beat: float,
    *,
    start_val: int = 45,
    peak_val: int = 120,
    end_val: int | None = None,
    controller: int = 11,
    steps: int = 16,
    channel: int = 0,
) -> list[CCEvent]:
    """Generate a smooth orchestral CC1/CC11 crescendo (or hairpin swell if `end_val` is set)."""
    if steps < 2 or end_beat <= start_beat:
        return [
            CCEvent(
                controller=controller,
                value=int(np.clip(peak_val, 0, 127)),
                beat=start_beat,
                channel=channel,
            )
        ]
    ts = np.linspace(0.0, 1.0, steps)
    events: list[CCEvent] = []
    for t in ts:
        beat = start_beat + float(t) * (end_beat - start_beat)
        if end_val is None:
            # Smooth S-curve rise from start_val -> peak_val
            s = float(t * t * (3.0 - 2.0 * t))
            val = start_val + s * (peak_val - start_val)
        else:
            # Hairpin arch: start_val -> peak_val at midpoint -> end_val
            if t <= 0.5:
                u = float(t * 2.0)
                s = u * u * (3.0 - 2.0 * u)
                val = start_val + s * (peak_val - start_val)
            else:
                u = float((t - 0.5) * 2.0)
                s = u * u * (3.0 - 2.0 * u)
                val = peak_val + s * (end_val - peak_val)
        events.append(
            CCEvent(
                controller=controller,
                value=int(np.clip(round(val), 0, 127)),
                beat=beat,
                channel=channel,
            )
        )
    return events


def _beat_times_to_tempo_points(
    beat_times: Sequence[float],
    *,
    mode: Literal["step", "ramp"] = "step",
    start_beat: float = 0.0,
    min_bpm: float = 20.0,
    max_bpm: float = 300.0,
    beats_per_segment: int = 1,
) -> list[tuple[float, float]]:
    """Convert strictly increasing beat timestamps (seconds) into Timeline ``tempo_points``."""
    from vibewhl.core.errors import ParameterValidationError

    if mode not in ("step", "ramp"):
        raise ParameterValidationError(
            f"to_tempo_points() mode must be 'step' or 'ramp', got {mode!r}"
        )
    sb = float(start_beat)
    if not math.isfinite(sb) or sb < 0.0:
        raise ParameterValidationError(
            f"start_beat must be finite and >= 0, got {start_beat!r}"
        )
    lo_bpm = float(min_bpm)
    hi_bpm = float(max_bpm)
    if (
        not math.isfinite(lo_bpm)
        or not math.isfinite(hi_bpm)
        or lo_bpm <= 0.0
        or hi_bpm < lo_bpm
    ):
        raise ParameterValidationError(
            f"Invalid BPM bounds: min_bpm={min_bpm!r}, max_bpm={max_bpm!r}"
        )
    if (
        isinstance(beats_per_segment, bool)
        or not isinstance(beats_per_segment, int)
        or beats_per_segment < 1
    ):
        raise ParameterValidationError(
            f"beats_per_segment must be an int >= 1, got {beats_per_segment!r}"
        )

    times = [float(t) for t in beat_times]
    if len(times) < 2:
        raise ParameterValidationError(
            f"At least 2 beat timestamps are required, got {len(times)}"
        )
    for idx, t in enumerate(times):
        if not math.isfinite(t) or t < 0.0:
            raise ParameterValidationError(
                f"beat_times[{idx}] must be finite and >= 0, got {t!r}"
            )
        if idx > 0 and t <= times[idx - 1]:
            raise ParameterValidationError(
                f"beat_times must be strictly increasing; beat_times[{idx}]={t} <= beat_times[{idx - 1}]={times[idx - 1]}"
            )

    idxs = list(range(0, len(times), beats_per_segment))
    if idxs[-1] != len(times) - 1:
        idxs.append(len(times) - 1)

    segments: list[tuple[float, float, float]] = []
    if times[0] > 1e-9 and sb > 1e-9:
        lead_bpm = float(np.clip(60.0 * sb / times[0], lo_bpm, hi_bpm))
        segments.append((0.0, sb, lead_bpm))

    for i0, i1 in itertools.pairwise(idxs):
        db = float(i1 - i0)
        dt = times[i1] - times[i0]
        seg_bpm = float(np.clip(60.0 * db / dt, lo_bpm, hi_bpm))
        segments.append((sb + float(i0), sb + float(i1), seg_bpm))

    if mode == "step":
        pts: list[tuple[float, float]] = [(segments[0][0], segments[0][2])]
        prev_bpm = segments[0][2]
        for b0, _, seg_bpm in segments[1:]:
            if abs(seg_bpm - prev_bpm) > 1e-6:
                pts.append((b0, prev_bpm))
                pts.append((b0, seg_bpm))
                prev_bpm = seg_bpm
        return pts

    # mode == "ramp": piecewise-linear breakpoints
    ramp_pts: list[tuple[float, float]] = [(b0, seg_bpm) for b0, _, seg_bpm in segments]
    ramp_pts.append((segments[-1][1], segments[-1][2]))
    return ramp_pts


class Timeline(BaseModel):
    """Maps musical time (bars, beats) to exact seconds and sample indices.

    Supports both constant BPM (fast path) and optional piecewise-linear tempo ramps
    via `tempo_points=[(beat, bpm), ...]`.
    """

    bpm: float = Field(default=120.0, gt=0.0, le=60_000_000.0)
    beats_per_bar: int = Field(default=4, ge=1, le=255)
    sample_rate: int = Field(default=SAMPLE_RATE)

    @field_validator("sample_rate")
    @classmethod
    def _validate_sample_rate(cls, v: int) -> int:
        if v != SAMPLE_RATE:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                f"Timeline requires canonical sample_rate={SAMPLE_RATE}, got {v}.",
                parameter="sample_rate",
                value=v,
                hint=f"Use canonical sample_rate={SAMPLE_RATE}.",
            )
        return v

    tempo_points: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Optional sorted (beat, bpm) breakpoints for tempo ramps",
    )
    meter_map: MeterMap | None = Field(
        default=None,
        description="Optional piecewise time-signature map; preserves uniform beats_per_bar when None.",
    )
    _tempo_cache: tuple[list[float], list[float], list[float]] | None = PrivateAttr(
        default=None
    )

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name in ("bpm", "tempo_points"):
            object.__setattr__(self, "_tempo_cache", None)

    @property
    def seconds_per_beat(self) -> float:
        return 60.0 / self.bpm

    @property
    def seconds_per_bar(self) -> float:
        return self.seconds_per_beat * self.beats_per_bar

    def _get_tempo_cache(self) -> tuple[list[float], list[float], list[float]]:
        cache = self._tempo_cache
        if cache is not None:
            return cache
        pts = sorted(self.tempo_points, key=lambda p: p[0])
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, self.bpm))
        beat_knots: list[float] = [pts[0][0]]
        bpm_knots: list[float] = [pts[0][1]]
        cum_sec: list[float] = [0.0]
        sec = 0.0
        for i in range(len(pts) - 1):
            b0, bpm0 = pts[i]
            b1, bpm1 = pts[i + 1]
            seg_len = b1 - b0
            if seg_len > 0.0:
                if abs(bpm1 - bpm0) < 1e-6:
                    sec += seg_len * (60.0 / bpm0)
                else:
                    sec += seg_len * 60.0 * math.log(bpm1 / bpm0) / (bpm1 - bpm0)
            beat_knots.append(b1)
            bpm_knots.append(bpm1)
            cum_sec.append(sec)
        cache = (beat_knots, bpm_knots, cum_sec)
        object.__setattr__(self, "_tempo_cache", cache)
        return cache

    def beats_to_seconds(self, beats: float) -> float:
        if not self.tempo_points or beats <= 0.0:
            return beats * self.seconds_per_beat
        beat_knots, bpm_knots, cum_sec = self._get_tempo_cache()
        idx = bisect_right(beat_knots, beats) - 1
        if idx < 0:
            return beats * self.seconds_per_beat
        b0 = beat_knots[idx]
        bpm0 = bpm_knots[idx]
        sec = cum_sec[idx]
        seg_len = beats - b0
        if seg_len <= 0.0:
            return sec
        if idx + 1 < len(beat_knots):
            b1 = beat_knots[idx + 1]
            bpm1 = bpm_knots[idx + 1]
            frac = seg_len / max(1e-9, b1 - b0)
            bpm_end = bpm0 + frac * (bpm1 - bpm0)
            # Exact integral of 60 / bpm(b) for linear bpm(b)
            if abs(bpm_end - bpm0) < 1e-6:
                return sec + seg_len * (60.0 / bpm0)
            return sec + seg_len * 60.0 * math.log(bpm_end / bpm0) / (bpm_end - bpm0)
        return sec + seg_len * (60.0 / bpm0)

    def seconds_to_beats(self, seconds: float) -> float:
        """Exact inverse of :meth:`beats_to_seconds` (supports tempo ramps and steps)."""
        if not self.tempo_points or seconds <= 0.0:
            return seconds * (self.bpm / 60.0)
        beat_knots, bpm_knots, cum_sec = self._get_tempo_cache()
        idx = bisect_right(cum_sec, seconds) - 1
        if idx < 0:
            return seconds * (self.bpm / 60.0)
        b0 = beat_knots[idx]
        bpm0 = bpm_knots[idx]
        dt = seconds - cum_sec[idx]
        if dt <= 0.0:
            return b0
        if idx + 1 < len(beat_knots):
            b1 = beat_knots[idx + 1]
            bpm1 = bpm_knots[idx + 1]
            seg_len = b1 - b0
            if seg_len > 0.0 and abs(bpm1 - bpm0) >= 1e-6:
                slope = (bpm1 - bpm0) / seg_len
                return b0 + (bpm0 / slope) * math.expm1(dt * slope / 60.0)
        return b0 + dt * (bpm0 / 60.0)

    def beats_to_seconds_array(self, beats: np.ndarray) -> np.ndarray:
        """Vectorized :meth:`beats_to_seconds` returning ``float64`` seconds."""
        b = np.asarray(beats, dtype=np.float64)
        if not self.tempo_points:
            return b * self.seconds_per_beat
        if b.size == 0:
            return np.empty_like(b, dtype=np.float64)
        beat_knots, bpm_knots, cum_sec = self._get_tempo_cache()
        bk = np.asarray(beat_knots, dtype=np.float64)
        bp = np.asarray(bpm_knots, dtype=np.float64)
        cs = np.asarray(cum_sec, dtype=np.float64)

        slopes = np.zeros(len(bk), dtype=np.float64)
        if len(bk) > 1:
            slopes[:-1] = (bp[1:] - bp[:-1]) / np.maximum(1e-9, bk[1:] - bk[:-1])

        def _eval_pos(bp_val: np.ndarray) -> np.ndarray:
            idx = np.maximum(np.searchsorted(bk, bp_val, side="right") - 1, 0)
            bpm0 = bp[idx]
            sec = cs[idx]
            seg_len = bp_val - bk[idx]
            dbpm = seg_len * slopes[idx]
            ramp = np.abs(dbpm) >= 1e-6
            if np.all(ramp):
                return sec + seg_len * 60.0 * np.log((bpm0 + dbpm) / bpm0) / dbpm
            res = sec + seg_len * (60.0 / bpm0)
            if np.any(ramp):
                bpm0_r = bpm0[ramp]
                dbpm_r = dbpm[ramp]
                res[ramp] = (
                    sec[ramp]
                    + seg_len[ramp] * 60.0 * np.log((bpm0_r + dbpm_r) / bpm0_r) / dbpm_r
                )
            return res

        neg = b <= 0.0
        if not np.any(neg):
            return _eval_pos(b)
        out = np.empty_like(b, dtype=np.float64)
        out[neg] = b[neg] * self.seconds_per_beat
        pos = ~neg
        if np.any(pos):
            out[pos] = _eval_pos(b[pos])
        return out

    def bpm_at_beats_array(self, beats: np.ndarray) -> np.ndarray:
        """Vectorized instantaneous BPM at each beat position (supports ramps and steps)."""
        b = np.asarray(beats, dtype=np.float64)
        if not self.tempo_points:
            return np.full(b.shape, float(self.bpm), dtype=np.float64)
        if b.size == 0:
            return np.empty_like(b, dtype=np.float64)
        beat_knots, bpm_knots, _ = self._get_tempo_cache()
        bk = np.asarray(beat_knots, dtype=np.float64)
        bp = np.asarray(bpm_knots, dtype=np.float64)

        slopes = np.zeros(len(bk), dtype=np.float64)
        if len(bk) > 1:
            diffs = bk[1:] - bk[:-1]
            nonzero = diffs > 1e-9
            slopes[:-1] = np.where(
                nonzero, (bp[1:] - bp[:-1]) / np.where(nonzero, diffs, 1.0), 0.0
            )

        idx = np.searchsorted(bk, b, side="right") - 1
        before = idx < 0
        safe_idx = np.maximum(idx, 0)
        res = bp[safe_idx] + (b - bk[safe_idx]) * slopes[safe_idx]
        if np.any(before):
            res = np.where(before, float(self.bpm), res)
        return np.maximum(res, 1e-6)

    def seconds_to_beats_array(self, seconds: np.ndarray) -> np.ndarray:
        """Vectorized :meth:`seconds_to_beats` returning ``float64`` musical beats."""
        s = np.asarray(seconds, dtype=np.float64)
        if not self.tempo_points:
            return s * (self.bpm / 60.0)
        if s.size == 0:
            return np.empty_like(s, dtype=np.float64)
        beat_knots, bpm_knots, cum_sec = self._get_tempo_cache()
        bk = np.asarray(beat_knots, dtype=np.float64)
        bp = np.asarray(bpm_knots, dtype=np.float64)
        cs = np.asarray(cum_sec, dtype=np.float64)

        slopes = np.zeros(len(bk), dtype=np.float64)
        if len(bk) > 1:
            seg_lens = bk[1:] - bk[:-1]
            dbpms = bp[1:] - bp[:-1]
            valid = (seg_lens > 0.0) & (np.abs(dbpms) >= 1e-6)
            slopes[:-1] = np.where(valid, dbpms / np.where(valid, seg_lens, 1.0), 0.0)

        def _eval_pos(sp: np.ndarray) -> np.ndarray:
            idx = np.maximum(np.searchsorted(cs, sp, side="right") - 1, 0)
            b0 = bk[idx]
            bpm0 = bp[idx]
            dt = sp - cs[idx]
            slope = slopes[idx]
            ramp = slope != 0.0
            if np.all(ramp):
                return b0 + (bpm0 / slope) * np.expm1(dt * slope / 60.0)
            res = b0 + dt * (bpm0 / 60.0)
            if np.any(ramp):
                sl = slope[ramp]
                res[ramp] = b0[ramp] + (bpm0[ramp] / sl) * np.expm1(
                    dt[ramp] * sl / 60.0
                )
            return res

        neg = s <= 0.0
        if not np.any(neg):
            return _eval_pos(s)
        out = np.empty_like(s, dtype=np.float64)
        out[neg] = s[neg] * (self.bpm / 60.0)
        pos = ~neg
        if np.any(pos):
            out[pos] = _eval_pos(s[pos])
        return out

    def samples_to_beats(self, samples: float) -> float:
        return self.seconds_to_beats(float(samples) / float(self.sample_rate))

    def bars_to_beats(self, bars: float) -> float:
        """Convert bar count (supports fractional bars) to cumulative quarter-note beats."""
        from vibewhl.core.errors import ParameterValidationError

        if isinstance(bars, bool) or not math.isfinite(float(bars)):
            raise ParameterValidationError(
                f"bars must be a finite number, got {bars!r}",
                parameter="bars",
                value=bars,
                hint="Provide a finite bar count >= 0.",
            )
        if self.meter_map is None:
            return float(bars) * self.beats_per_bar
        if bars < 0:
            raise ParameterValidationError(
                f"bars must be >= 0, got {bars}",
                parameter="bars",
                value=bars,
                valid_range=">= 0",
                hint="Provide a non-negative bar count.",
            )
        whole_bar = int(bars)
        frac = float(bars) - whole_bar
        start = self.meter_map.bar_start_beat(whole_bar)
        if frac == 0.0:
            return start
        return start + frac * self.meter_map.meter_at_bar(whole_bar).beats_per_bar

    def _bars_to_beats(self, bars: float) -> float:
        return self.bars_to_beats(bars)

    def bar_beat_to_beats(self, bar: int, beat: float = 0.0) -> float:
        """Convert 0-indexed ``bar`` and quarter-note ``beat`` offset to cumulative beats."""
        if self.meter_map is None:
            return bar * self.beats_per_bar + beat
        return self.meter_map.bar_beat_to_beats(bar, beat)

    def beats_to_bar_beat(self, beats: float) -> tuple[int, float]:
        """Convert cumulative quarter-note ``beats`` to 0-indexed ``(bar, beat_in_bar)``."""
        if self.meter_map is None:
            bar = int(beats // self.beats_per_bar)
            return bar, beats - bar * self.beats_per_bar
        return self.meter_map.beats_to_bar_beat(beats)

    def bars_to_seconds(self, bars: float) -> float:
        return self.beats_to_seconds(self.bars_to_beats(bars))

    def seconds_to_samples(self, seconds: float) -> int:
        return round(seconds * self.sample_rate)

    @classmethod
    def from_beat_times(
        cls,
        beat_times: Sequence[float],
        *,
        mode: Literal["step", "ramp"] = "step",
        start_beat: float = 0.0,
        beats_per_bar: int = 4,
        min_bpm: float = 20.0,
        max_bpm: float = 300.0,
        beats_per_segment: int = 1,
        meter_map: MeterMap | None = None,
    ) -> Timeline:
        """Build a :class:`Timeline` whose tempo map tracks ``beat_times`` (seconds)."""
        pts = _beat_times_to_tempo_points(
            beat_times,
            mode=mode,
            start_beat=start_beat,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            beats_per_segment=beats_per_segment,
        )
        initial_bpm = float(pts[0][1])
        return cls(
            bpm=initial_bpm,
            beats_per_bar=beats_per_bar,
            tempo_points=pts,
            meter_map=meter_map,
        )

    @classmethod
    def from_audio(
        cls,
        source: Any,
        *,
        mode: Literal["step", "ramp"] = "step",
        start_beat: float = 0.0,
        beats_per_bar: int = 4,
        min_bpm: float = 20.0,
        max_bpm: float = 300.0,
        beats_per_segment: int = 1,
        meter_map: MeterMap | None = None,
        **detect_kwargs: Any,
    ) -> Timeline:
        """Detect beats from an ``AudioBuffer`` or audio path and return a beat-mapped ``Timeline``.

        Lazily imports ``detect_tempo`` (and ``librosa``) per ADR 0005.
        """
        from vibewhl.core._hooks import get_detect_tempo_handler

        res = get_detect_tempo_handler()(source, **detect_kwargs)
        pts = res.to_tempo_points(
            mode=mode,
            start_beat=start_beat,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            beats_per_segment=beats_per_segment,
        )
        return cls(
            bpm=float(pts[0][1]),
            beats_per_bar=beats_per_bar,
            tempo_points=pts,
            meter_map=meter_map,
        )

    def beats_to_samples(self, beats: float) -> int:
        return self.seconds_to_samples(self.beats_to_seconds(beats))

    def bars_to_samples(self, bars: float) -> int:
        return self.seconds_to_samples(self.bars_to_seconds(bars))

    def bar_beat_to_samples(self, bar: int, beat: float = 0.0) -> int:
        """Convert 0-indexed `bar` and `beat` offset to an exact sample index."""
        return self.beats_to_samples(self.bar_beat_to_beats(bar, beat))

    def note_start_seconds(self, note: NoteEvent) -> float:
        return self.beats_to_seconds(note.start_beat)

    def note_duration_seconds(self, note: NoteEvent) -> float:
        return self.beats_to_seconds(
            note.start_beat + note.duration_beats
        ) - self.beats_to_seconds(note.start_beat)

    def note_duration_samples(self, note: NoteEvent) -> int:
        return self.seconds_to_samples(self.note_duration_seconds(note))

    def insert_time(self, at_beat: float, delta_beats: float) -> Timeline:
        """Shift tempo points and meter changes at or after ``at_beat`` forward by ``delta_beats``."""
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if delta_b <= 0.0:
            return self
        if self.tempo_points:
            shifted: list[tuple[float, float]] = []
            for b, val in self.tempo_points:
                shifted.append((b + delta_b if b >= at_b - 1e-9 else b, val))
            self.tempo_points = shifted
        if self.meter_map is not None:
            self.meter_map = self.meter_map.insert_time(at_b, delta_b)
        return self

    def delete_range(self, start_beat: float, end_beat: float) -> Timeline:
        """Remove tempo points inside ``(start_beat, end_beat)`` and shift later points earlier."""
        s_b = float(start_beat)
        e_b = float(end_beat)
        delta_b = e_b - s_b
        if delta_b <= 0.0:
            return self
        if self.tempo_points:
            kept: list[tuple[float, float]] = []
            for b, val in self.tempo_points:
                if s_b < b < e_b:
                    continue
                kept.append((max(0.0, b - delta_b) if b >= e_b - 1e-9 else b, val))
            self.tempo_points = kept
        if self.meter_map is not None:
            self.meter_map = self.meter_map.delete_range(s_b, e_b)
        return self


def _build_timeline(
    *,
    bpm: float,
    beats_per_bar: int,
    tempo_points: Sequence[tuple[float, float]] = (),
    meter_map: MeterMap | None = None,
) -> Timeline:
    """Build a :class:`Timeline` from imported score/MIDI tempo and meter metadata."""
    return Timeline(
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        tempo_points=list(tempo_points),
        meter_map=meter_map,
    )
