"""Musical timeline, tempo map, note, CC, and pitch-bend event primitives."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.meter import MeterMap


class NoteExpression(BaseModel):
    """Optional per-note MPE-style expression curves.

    Each curve is a list of ``(beat_offset_from_note_start, value)`` points:
    ``pitch`` in cents offset, ``timbre``/``pressure`` normalized to ``0.0..1.0``.
    """

    pitch: list[tuple[float, float]] = Field(default_factory=list)
    timbre: list[tuple[float, float]] = Field(default_factory=list)
    pressure: list[tuple[float, float]] = Field(default_factory=list)


class NoteEvent(BaseModel):
    """A timed musical note instruction on a Track.

    Expressive fields are appended after the original five fields with
    defaults, preserving positional construction and existing JSON.
    ``chance``/``velocity_range`` are resolved deterministically (seeded)
    by ``Pattern.resolve_chance`` at render time; ``slide`` marks this note
    as a glide/portamento target from the previous note.
    """

    pitch: int = Field(
        ge=0, le=127, description="MIDI note number (0..127) or note name (e.g. 'C4')"
    )

    @field_validator("pitch", mode="before")
    @classmethod
    def _coerce_pitch(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip()
            if s.lstrip("+-").isdigit():
                return int(s)
            from vibewhl.theory.harmony import note_to_midi

            return note_to_midi(s)
        return v
    start_beat: float = Field(ge=0.0, description="Onset time in beats (0-indexed)")
    duration_beats: float = Field(gt=0.0, description="Duration in beats")
    velocity: int = Field(
        default=100, ge=0, le=127, description="MIDI velocity (0..127)"
    )
    channel: int = Field(
        default=0, ge=0, le=15, description="MIDI channel (0..15; 9=drums)"
    )
    fine_pitch_cents: float = Field(
        default=0.0,
        ge=-2400.0,
        le=2400.0,
        description="Per-note fine pitch offset in cents",
    )
    pan: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Per-note pan (-1.0 hard L .. +1.0 hard R)",
    )
    slide: bool = Field(
        default=False, description="Glide/portamento target from previous note"
    )
    porta: bool = Field(default=False, description="Portamento (legato glide) flag")
    chance: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Seeded probability 0.0..1.0 of sounding",
    )
    velocity_range: int = Field(
        default=0, ge=0, le=127, description="Max seeded +/- velocity deviation"
    )
    mod_x: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Free per-note modulation X (0.0..1.0)"
    )
    mod_y: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Free per-note modulation Y (0.0..1.0)"
    )
    expression: NoteExpression | None = Field(
        default=None, description="Optional per-note pitch/timbre/pressure curves"
    )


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
            raise ValueError(
                f"Timeline requires canonical sample_rate={SAMPLE_RATE}, got {v}."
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
        if self.meter_map is None:
            return float(bars) * self.beats_per_bar
        if bars < 0:
            raise ValueError(f"bars must be >= 0, got {bars}")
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

