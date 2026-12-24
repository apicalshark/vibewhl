"""Downspout MIDI, generative sequencing, modulation & audio-to-MIDI processors (30 processors).

Clean-room pure-Python/NumPy implementations of the MIT-licensed ``danja/downspout``
MIDI/control suite:
- 20 generative/algorithmic MIDI generators & sequencers
- 10 utility, routing, tuning, modulation & audio-to-MIDI processors

All processors are deterministic (seeded RNG where stochastic), lazy-import any
optional DSP helpers, and raise typed :class:`ParameterValidationError` errors.
"""

from __future__ import annotations

import itertools
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent

# ------------------------------------------------------------------ Shared MIDI Helpers

_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "whole_tone": (0, 2, 4, 6, 8, 10),
    "chromatic": tuple(range(12)),
}

_NOTE_PC: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}


def _clamp_pitch(pitch: float) -> int:
    return max(0, min(127, round(float(pitch))))


def _clamp_vel(vel: float) -> int:
    return max(1, min(127, round(float(vel))))


def _clamp_cc(val: float) -> int:
    return max(0, min(127, round(float(val))))


def _clamp_ch(ch: int) -> int:
    return max(0, min(15, int(ch)))


def _root_pc(root: int | str) -> int:
    if isinstance(root, int):
        return int(root) % 12
    token = str(root).strip().upper()
    if token in _NOTE_PC:
        return _NOTE_PC[token]
    raise ParameterValidationError(
        f"Unknown root note {root!r}. Expected MIDI int or note name (e.g. 'C', 'F#', 'Bb')."
    )


def _scale_pitches(
    root: int | str,
    scale: str,
    low: int = 36,
    high: int = 84,
) -> list[int]:
    pc = _root_pc(root)
    key = str(scale).strip().lower()
    if key not in _SCALE_INTERVALS:
        raise ParameterValidationError(
            f"Unknown scale {scale!r}. Valid: {sorted(_SCALE_INTERVALS)}"
        )
    pcs = {(pc + iv) % 12 for iv in _SCALE_INTERVALS[key]}
    lo = _clamp_pitch(low)
    hi = max(lo, _clamp_pitch(high))
    out = [p for p in range(lo, hi + 1) if (p % 12) in pcs]
    return out or [lo]


def _quantize_pitch_to_scale(pitch: int, scale_pitches: Sequence[int]) -> int:
    if not scale_pitches:
        return _clamp_pitch(pitch)
    return min(scale_pitches, key=lambda sp: (abs(sp - pitch), sp))


def _sort_notes(notes: Sequence[NoteEvent]) -> list[NoteEvent]:
    return sorted(
        (n.model_copy(deep=True) for n in notes),
        key=lambda e: (e.start_beat, e.pitch, e.channel),
    )


def _bjorklund(pulses: int, steps: int, rotation: int = 0) -> list[bool]:
    if steps <= 0:
        return []
    if pulses <= 0:
        return [False] * steps
    if pulses >= steps:
        return [True] * steps
    pat = [((i * pulses) % steps) < pulses for i in range(steps)]
    rot = int(rotation) % steps
    if rot:
        pat = pat[-rot:] + pat[:-rot]
    return pat


def _encode_vlq(value: int) -> bytes:
    val = max(0, int(value))
    buf = [val & 0x7F]
    val >>= 7
    while val:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    buf.reverse()
    return bytes(buf)


# ------------------------------------------------------------------ 1. ArpgenMidi


class ArpgenMidi:
    """Multi-pattern arpeggiator with octave span, direction, gate, and swing."""

    PATTERNS: tuple[str, ...] = (
        "up",
        "down",
        "up_down",
        "down_up",
        "converge",
        "diverge",
        "random",
        "as_played",
    )

    def __init__(
        self,
        *,
        pattern: str = "up",
        octaves: int = 2,
        step_beats: float = 0.25,
        gate: float = 0.8,
        swing: float = 0.0,
        seed: int = 42,
    ) -> None:
        pat = str(pattern).strip().lower()
        if pat not in self.PATTERNS:
            raise ParameterValidationError(
                f"ArpgenMidi pattern must be one of {self.PATTERNS}, got {pattern!r}"
            )
        self.pattern: str = pat
        self.octaves: int = max(1, min(4, int(octaves)))
        self.step_beats: float = max(0.03125, float(step_beats))
        self.gate: float = float(np.clip(gate, 0.05, 1.0))
        self.swing: float = float(np.clip(swing, 0.0, 0.5))
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        ordered = _sort_notes(notes)
        # Group simultaneous chord notes within 1/32 beat
        groups: list[list[NoteEvent]] = []
        for n in ordered:
            if not groups or (n.start_beat - groups[-1][0].start_beat) > 0.05:
                groups.append([n])
            else:
                groups[-1].append(n)

        out: list[NoteEvent] = []
        for grp in groups:
            t0 = min(n.start_beat for n in grp)
            t1 = max(n.start_beat + n.duration_beats for n in grp)
            vel = round(sum(n.velocity for n in grp) / len(grp))
            ch = grp[0].channel
            base_pitches = (
                [n.pitch for n in grp]
                if self.pattern == "as_played"
                else sorted({n.pitch for n in grp})
            )
            expanded: list[int] = []
            for oc in range(self.octaves):
                for p in base_pitches:
                    expanded.append(_clamp_pitch(p + 12 * oc))
            if self.pattern == "down":
                seq = list(reversed(expanded))
            elif self.pattern == "up_down":
                seq = (
                    expanded + list(reversed(expanded[1:-1]))
                    if len(expanded) > 2
                    else expanded
                )
            elif self.pattern == "down_up":
                rev = list(reversed(expanded))
                seq = rev + list(reversed(rev[1:-1])) if len(rev) > 2 else rev
            elif self.pattern == "converge":
                seq = []
                lo, hi = 0, len(expanded) - 1
                while lo <= hi:
                    seq.append(expanded[lo])
                    if lo != hi:
                        seq.append(expanded[hi])
                    lo += 1
                    hi -= 1
            elif self.pattern == "diverge":
                mid = len(expanded) // 2
                seq = sorted(expanded, key=lambda p: (abs(p - expanded[mid]), p))
            else:
                seq = expanded

            idx = 0
            t = t0
            while t < t1 - 1e-6:
                p = (
                    int(seq[int(rng.integers(0, len(seq)))])
                    if self.pattern == "random"
                    else seq[idx % len(seq)]
                )
                sw = (self.step_beats * self.swing) if (idx % 2 == 1) else 0.0
                start = t + sw
                dur = min(self.step_beats * self.gate, max(0.02, t1 - start))
                if start < t1 - 1e-6:
                    out.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=start,
                            duration_beats=dur,
                            velocity=_clamp_vel(vel),
                            channel=ch,
                        )
                    )
                idx += 1
                t = t0 + idx * self.step_beats
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 2. BassgenMidi


class BassgenMidi:
    """Style- and scale-aware generative bassline MIDI event generator."""

    STYLES: tuple[str, ...] = (
        "acid",
        "funk",
        "house",
        "dub",
        "walking",
        "pedal",
        "octave",
    )

    def __init__(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        style: str = "house",
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        step_beats: float = 0.25,
        density: float = 0.55,
        octave: int = 2,
        velocity: int = 104,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        st = str(style).strip().lower()
        if st not in self.STYLES:
            raise ParameterValidationError(
                f"BassgenMidi style must be one of {self.STYLES}, got {style!r}"
            )
        self.root: int | str = root
        self.scale: str = scale
        self.style: str = st
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.density: float = float(np.clip(density, 0.05, 1.0))
        self.octave: int = max(0, min(5, int(octave)))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        low = 12 * (self.octave + 1)
        sp = _scale_pitches(self.root, self.scale, low=low, high=low + 19)
        total_beats = self.bars * self.beats_per_bar
        generated: list[NoteEvent] = []
        idx = 0
        t = 0.0
        while t < total_beats - 1e-6:
            in_bar = idx % max(1, round(self.beats_per_bar / self.step_beats))
            is_downbeat = in_bar == 0
            trigger = is_downbeat or (float(rng.random()) < self.density)
            if self.style == "walking":
                trigger = (idx % 4) == 0
            elif self.style == "dub":
                trigger = is_downbeat or (
                    in_bar in (6, 10, 14) and float(rng.random()) < self.density + 0.2
                )
            elif self.style == "octave":
                trigger = (idx % 2) == 0

            if trigger:
                if self.style == "pedal":
                    pitch = sp[0]
                elif self.style == "octave":
                    pitch = sp[0] if (idx // 2) % 2 == 0 else _clamp_pitch(sp[0] + 12)
                elif self.style == "walking":
                    pitch = sp[(idx // 4) % len(sp)]
                elif is_downbeat:
                    pitch = sp[0]
                else:
                    weights = np.array(
                        [1.0 / (1.0 + 0.35 * i) for i in range(len(sp))],
                        dtype=np.float64,
                    )
                    weights /= np.sum(weights)
                    pitch = int(sp[int(rng.choice(len(sp), p=weights))])
                gate = (
                    0.95
                    if self.style in ("walking", "dub")
                    else (0.55 if self.style == "funk" else 0.78)
                )
                step_span = (
                    self.step_beats * 4.0
                    if self.style == "walking"
                    else self.step_beats
                )
                dur = min(step_span * gate, total_beats - t)
                accent = (
                    12
                    if (is_downbeat or (self.style == "acid" and in_bar % 3 == 0))
                    else 0
                )
                vel = _clamp_vel(self.velocity + accent + int(rng.integers(-6, 7)))
                if dur > 1e-4:
                    generated.append(
                        NoteEvent(
                            pitch=pitch,
                            start_beat=t,
                            duration_beats=dur,
                            velocity=vel,
                        )
                    )
            idx += 1
            t = idx * self.step_beats
        if self.merge:
            return _sort_notes([*notes, *generated])
        return _sort_notes(generated)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 3. CadenceMidi


class CadenceMidi:
    """Functional harmony / chord-progression cadence MIDI generator."""

    CADENCE_TYPES: tuple[str, ...] = (
        "authentic",
        "plagal",
        "deceptive",
        "half",
        "ii_v_i",
        "andalusian",
    )

    _DEGREE_SEQS: ClassVar[dict[str, tuple[int, ...]]] = {
        "authentic": (0, 3, 4, 0),
        "plagal": (0, 5, 3, 0),
        "deceptive": (0, 3, 4, 5),
        "half": (0, 5, 1, 4),
        "ii_v_i": (1, 4, 0, 0),
        "andalusian": (5, 4, 3, 2),
    }

    def __init__(
        self,
        *,
        root: int | str = "C",
        scale: str = "major",
        cadence: str = "ii_v_i",
        chord_beats: float = 2.0,
        voicing_size: int = 4,
        octave: int = 4,
        velocity: int = 88,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        cad = str(cadence).strip().lower()
        if cad not in self.CADENCE_TYPES:
            raise ParameterValidationError(
                f"CadenceMidi cadence must be one of {self.CADENCE_TYPES}, got {cadence!r}"
            )
        self.root: int | str = root
        self.scale: str = scale
        self.cadence: str = cad
        self.chord_beats: float = max(0.25, float(chord_beats))
        self.voicing_size: int = max(3, min(6, int(voicing_size)))
        self.octave: int = max(1, min(6, int(octave)))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        _ = seed
        base = 12 * (self.octave + 1)
        sp = _scale_pitches(self.root, self.scale, low=base - 12, high=base + 36)
        root_idx = min(range(len(sp)), key=lambda i: abs(sp[i] - base))
        degs = self._DEGREE_SEQS[self.cadence]
        out: list[NoteEvent] = []
        for c_idx, deg in enumerate(degs):
            start = c_idx * self.chord_beats
            dur = self.chord_beats * 0.94
            for v in range(self.voicing_size):
                idx = min(len(sp) - 1, root_idx + deg + 2 * v)
                out.append(
                    NoteEvent(
                        pitch=sp[idx],
                        start_beat=start,
                        duration_beats=dur,
                        velocity=_clamp_vel(self.velocity - v * 3),
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 4. ConductorMidi


class ConductorMidi:
    """Macro phrasing, velocity arc, and rubato/agogic dynamics conductor."""

    CURVES: tuple[str, ...] = ("arch", "crescendo", "decrescendo", "wave", "swell")

    def __init__(
        self,
        *,
        curve: str = "arch",
        phrase_beats: float = 8.0,
        dynamic_depth: float = 0.35,
        rubato_beats: float = 0.04,
        legato_scale: float = 1.0,
    ) -> None:
        cv = str(curve).strip().lower()
        if cv not in self.CURVES:
            raise ParameterValidationError(
                f"ConductorMidi curve must be one of {self.CURVES}, got {curve!r}"
            )
        self.curve: str = cv
        self.phrase_beats: float = max(0.5, float(phrase_beats))
        self.dynamic_depth: float = float(np.clip(dynamic_depth, 0.0, 0.85))
        self.rubato_beats: float = float(np.clip(rubato_beats, 0.0, 0.25))
        self.legato_scale: float = float(np.clip(legato_scale, 0.2, 2.0))

    def _shape(self, phase: float) -> float:
        if self.curve == "arch":
            return math.sin(math.pi * phase)
        if self.curve == "crescendo":
            return phase
        if self.curve == "decrescendo":
            return 1.0 - phase
        if self.curve == "wave":
            return 0.5 + 0.5 * math.sin(2.0 * math.pi * phase)
        return math.sin(math.pi * phase) ** 2

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        if not notes:
            return []
        out: list[NoteEvent] = []
        for n in notes:
            phase = (float(n.start_beat) % self.phrase_beats) / self.phrase_beats
            sh = self._shape(phase)
            vel_scale = (1.0 - 0.5 * self.dynamic_depth) + self.dynamic_depth * sh
            rubato = self.rubato_beats * math.sin(2.0 * math.pi * phase)
            new_start = max(0.0, float(n.start_beat) + rubato)
            new_dur = max(0.02, float(n.duration_beats) * self.legato_scale)
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": new_start,
                        "duration_beats": new_dur,
                        "velocity": _clamp_vel(float(n.velocity) * vel_scale),
                    },
                )
            )
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 5. CounterpointerMidi


class CounterpointerMidi:
    """Species counterpoint melodic line generator (1st, 2nd, 3rd, and 4th species)."""

    def __init__(
        self,
        *,
        root: int | str = "C",
        scale: str = "major",
        species: int = 1,
        above: bool = True,
        prefer_contrary: bool = True,
        merge: bool = True,
        seed: int = 42,
    ) -> None:
        sp = int(species)
        if sp not in (1, 2, 3, 4):
            raise ParameterValidationError(
                f"CounterpointerMidi species must be 1..4, got {species!r}"
            )
        self.root: int | str = root
        self.scale: str = scale
        self.species: int = sp
        self.above: bool = bool(above)
        self.prefer_contrary: bool = bool(prefer_contrary)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        _ = seed
        if not notes:
            return []
        cantus = _sort_notes(notes)
        sp = _scale_pitches(self.root, self.scale, low=24, high=108)
        consonant_intervals = (3, 4, 7, 8, 9, 12)
        cp: list[NoteEvent] = []
        prev_cf: int | None = None
        prev_cp: int | None = None

        for i, n in enumerate(cantus):
            sign = 1 if self.above else -1
            candidates = [
                _quantize_pitch_to_scale(n.pitch + sign * iv, sp)
                for iv in consonant_intervals
            ]
            candidates = sorted(set(candidates))
            if prev_cf is not None and prev_cp is not None and self.prefer_contrary:
                cf_dir = 1 if n.pitch > prev_cf else (-1 if n.pitch < prev_cf else 0)
                if cf_dir != 0:
                    contrary = [c for c in candidates if (c - prev_cp) * cf_dir <= 0]
                    if contrary:
                        candidates = contrary
            if prev_cp is not None:
                prev_val = prev_cp
                chosen = min(
                    candidates, key=lambda c: (abs(c - prev_val), abs(c - n.pitch))
                )
            else:
                chosen = candidates[len(candidates) // 2]

            subdivs = 1 if self.species == 1 else (2 if self.species in (2, 4) else 4)
            sub_dur = max(0.03, float(n.duration_beats) / subdivs)
            for s in range(subdivs):
                if s == 0:
                    p = chosen
                elif self.species == 4 and s == 1 and i + 1 < len(cantus):
                    # Syncopated suspension tying toward next cantus note
                    p = chosen
                else:
                    # Stepwise passing tone in scale
                    c_idx = min(range(len(sp)), key=lambda k: abs(sp[k] - chosen))
                    step_dir = 1 if (i + s) % 2 == 0 else -1
                    p = sp[max(0, min(len(sp) - 1, c_idx + step_dir))]
                start = float(n.start_beat) + s * sub_dur
                cp.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=start,
                        duration_beats=sub_dur * 0.94,
                        velocity=_clamp_vel(n.velocity * 0.88),
                        channel=n.channel,
                    )
                )
            prev_cf = n.pitch
            prev_cp = chosen

        if self.merge:
            return _sort_notes([*cantus, *cp])
        return _sort_notes(cp)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 6. DriftMidi


class DriftMidi:
    """Slow stochastic pitch, timing, and velocity evolutionary drift processor."""

    def __init__(
        self,
        *,
        pitch_drift: float = 0.25,
        timing_drift_beats: float = 0.03,
        velocity_drift: float = 10.0,
        root: int | str = "C",
        scale: str = "minor",
        seed: int = 42,
    ) -> None:
        self.pitch_drift: float = float(np.clip(pitch_drift, 0.0, 1.0))
        self.timing_drift_beats: float = float(np.clip(timing_drift_beats, 0.0, 0.25))
        self.velocity_drift: float = float(np.clip(velocity_drift, 0.0, 48.0))
        self.root: int | str = root
        self.scale: str = scale
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        sp = _scale_pitches(self.root, self.scale, low=24, high=108)
        walk_p = 0.0
        walk_t = 0.0
        walk_v = 0.0
        out: list[NoteEvent] = []
        for n in _sort_notes(notes):
            walk_p = 0.85 * walk_p + float(rng.normal(0.0, 1.4)) * self.pitch_drift
            walk_t = (
                0.85 * walk_t + float(rng.normal(0.0, 0.5)) * self.timing_drift_beats
            )
            walk_v = 0.85 * walk_v + float(rng.normal(0.0, 0.5)) * self.velocity_drift
            new_p = _quantize_pitch_to_scale(_clamp_pitch(n.pitch + round(walk_p)), sp)
            new_t = max(0.0, float(n.start_beat) + walk_t)
            new_v = _clamp_vel(float(n.velocity) + walk_v)
            out.append(
                n.model_copy(
                    deep=True,
                    update={"pitch": new_p, "start_beat": new_t, "velocity": new_v},
                )
            )
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 7. DrumgenMidi


class DrumgenMidi:
    """Multi-kit generative drum pattern MIDI generator (GM-mapped)."""

    STYLES: tuple[str, ...] = (
        "house",
        "breakbeat",
        "techno",
        "jazz",
        "halftime",
        "afro",
    )

    def __init__(
        self,
        *,
        style: str = "house",
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        density: float = 0.65,
        swing: float = 0.0,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        st = str(style).strip().lower()
        if st not in self.STYLES:
            raise ParameterValidationError(
                f"DrumgenMidi style must be one of {self.STYLES}, got {style!r}"
            )
        self.style: str = st
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.density: float = float(np.clip(density, 0.1, 1.0))
        self.swing: float = float(np.clip(swing, 0.0, 0.5))
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        total_steps = max(1, round(self.bars * self.beats_per_bar * 4.0))
        out: list[NoteEvent] = []
        for s in range(total_steps):
            m = s % 16
            sw = (0.25 * self.swing) if (s % 2 == 1) else 0.0
            t = s * 0.25 + sw
            # Kick (36)
            kick = (
                (m % 4 == 0)
                if self.style in ("house", "techno")
                else (
                    m in (0, 10)
                    if self.style == "breakbeat"
                    else (m == 0 if self.style == "halftime" else m in (0, 6, 12))
                )
            )
            if kick:
                out.append(
                    NoteEvent(
                        pitch=36,
                        start_beat=t,
                        duration_beats=0.2,
                        velocity=_clamp_vel(112 + int(rng.integers(-6, 7))),
                        channel=9,
                    )
                )
            # Snare (38)
            snare = (
                m in (4, 12)
                if self.style in ("house", "breakbeat", "techno")
                else (m == 8 if self.style == "halftime" else m in (4, 11, 14))
            )
            if snare:
                out.append(
                    NoteEvent(
                        pitch=38,
                        start_beat=t,
                        duration_beats=0.18,
                        velocity=_clamp_vel(104 + int(rng.integers(-8, 9))),
                        channel=9,
                    )
                )
            # Hi-hat (42 / 46)
            hat_prob = 0.95 if (m % 2 == 0) else (0.65 * self.density)
            if float(rng.random()) < hat_prob:
                open_hat = (self.style == "house" and m % 4 == 2) or (
                    self.style == "jazz" and m in (6, 14)
                )
                out.append(
                    NoteEvent(
                        pitch=46 if open_hat else 42,
                        start_beat=t,
                        duration_beats=0.22 if open_hat else 0.12,
                        velocity=_clamp_vel(
                            (86 if m % 2 == 0 else 62) + int(rng.integers(-6, 7))
                        ),
                        channel=9,
                    )
                )
            # Percussion (39 clap / 45 tom)
            if (
                self.density > 0.5
                and m in (3, 7, 15)
                and float(rng.random()) < self.density * 0.45
            ):
                out.append(
                    NoteEvent(
                        pitch=39 if m == 15 else 45,
                        start_beat=t,
                        duration_beats=0.15,
                        velocity=_clamp_vel(72 + int(rng.integers(-10, 11))),
                        channel=9,
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 8. GhostMidi


class GhostMidi:
    """Subtle syncopated ghost-note and grace-note injector."""

    def __init__(
        self,
        *,
        probability: float = 0.45,
        velocity_scale: float = 0.42,
        offset_beats: float = -0.125,
        pitch_offset: int = 0,
        seed: int = 42,
    ) -> None:
        self.probability: float = float(np.clip(probability, 0.0, 1.0))
        self.velocity_scale: float = float(np.clip(velocity_scale, 0.1, 0.9))
        self.offset_beats: float = float(np.clip(offset_beats, -0.5, 0.5))
        self.pitch_offset: int = max(-12, min(12, int(pitch_offset)))
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        out: list[NoteEvent] = [n.model_copy(deep=True) for n in notes]
        for n in notes:
            if float(rng.random()) <= self.probability:
                g_start = max(0.0, float(n.start_beat) + self.offset_beats)
                g_dur = max(0.03, min(0.15, float(n.duration_beats) * 0.5))
                out.append(
                    NoteEvent(
                        pitch=_clamp_pitch(n.pitch + self.pitch_offset),
                        start_beat=g_start,
                        duration_beats=g_dur,
                        velocity=_clamp_vel(float(n.velocity) * self.velocity_scale),
                        channel=n.channel,
                    )
                )
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 9. HarmonicAtlasMidi


class HarmonicAtlasMidi:
    """Tonnetz / Neo-Riemannian harmonic lattice navigator (P, L, R transforms)."""

    def __init__(
        self,
        *,
        root_midi: int = 60,
        minor: bool = False,
        path: str = "PLRPRL",
        chord_beats: float = 2.0,
        velocity: int = 86,
        merge: bool = False,
    ) -> None:
        clean_path = "".join(ch for ch in str(path).upper() if ch in ("P", "L", "R"))
        if not clean_path:
            raise ParameterValidationError(
                f"HarmonicAtlasMidi path must contain P, L, or R moves, got {path!r}"
            )
        self.root_midi: int = _clamp_pitch(root_midi)
        self.minor: bool = bool(minor)
        self.path: str = clean_path
        self.chord_beats: float = max(0.25, float(chord_beats))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)

    @staticmethod
    def _apply_plr(root: int, is_minor: bool, op: str) -> tuple[int, bool]:
        if op == "P":
            return root, not is_minor
        if op == "L":
            return (root + 4 if not is_minor else root - 4), not is_minor
        # R (Relative)
        return (root - 3 if not is_minor else root + 3), not is_minor

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        cur_root = self.root_midi
        cur_minor = self.minor
        out: list[NoteEvent] = []
        states: list[tuple[int, bool]] = [(cur_root, cur_minor)]
        for op in self.path:
            cur_root, cur_minor = self._apply_plr(cur_root, cur_minor, op)
            # Keep within comfortable voicing octave
            while cur_root < 48:
                cur_root += 12
            while cur_root > 72:
                cur_root -= 12
            states.append((cur_root, cur_minor))

        for idx, (r, is_min) in enumerate(states):
            start = idx * self.chord_beats
            dur = self.chord_beats * 0.95
            intervals = (0, 3, 7) if is_min else (0, 4, 7)
            for v_i, iv in enumerate(intervals):
                out.append(
                    NoteEvent(
                        pitch=_clamp_pitch(r + iv),
                        start_beat=start,
                        duration_beats=dur,
                        velocity=_clamp_vel(self.velocity - v_i * 4),
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 10. LifeformMidi


class LifeformMidi:
    """Conway's Game of Life cellular-automaton step sequencer."""

    def __init__(
        self,
        *,
        rows: int = 8,
        cols: int = 8,
        steps: int = 16,
        step_beats: float = 0.25,
        root: int | str = "C",
        scale: str = "pentatonic_minor",
        density: float = 0.35,
        velocity: int = 92,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        self.rows: int = max(4, min(16, int(rows)))
        self.cols: int = max(4, min(16, int(cols)))
        self.steps: int = max(1, min(128, int(steps)))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.root: int | str = root
        self.scale: str = scale
        self.density: float = float(np.clip(density, 0.05, 0.9))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    @staticmethod
    def _life_step(grid: np.ndarray) -> np.ndarray:
        neighbors = sum(
            np.roll(np.roll(grid, dr, axis=0), dc, axis=1)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        )
        return ((grid == 1) & ((neighbors == 2) | (neighbors == 3))) | (
            (grid == 0) & (neighbors == 3)
        )

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        grid = (rng.random((self.rows, self.cols)) < self.density).astype(np.int8)
        if int(np.sum(grid)) == 0:
            grid[0, 0] = grid[0, 1] = grid[1, 0] = 1
        sp = _scale_pitches(self.root, self.scale, low=48, high=84)
        out: list[NoteEvent] = []
        for s in range(self.steps):
            col = s % self.cols
            if s > 0 and col == 0:
                nxt = self._life_step(grid).astype(np.int8)
                if int(np.sum(nxt)) == 0:
                    nxt = (rng.random((self.rows, self.cols)) < self.density).astype(
                        np.int8
                    )
                grid = nxt
            t = s * self.step_beats
            for r in range(self.rows):
                if grid[r, col]:
                    p = sp[r % len(sp)]
                    out.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=t,
                            duration_beats=self.step_beats * 0.85,
                            velocity=_clamp_vel(self.velocity - (r % 4) * 5),
                        )
                    )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 11. MarkovMidi


class MarkovMidi:
    """First-order transition-matrix Markov chain melody/rhythm generator."""

    def __init__(
        self,
        *,
        steps: int = 16,
        step_beats: float = 0.25,
        root: int | str = "C",
        scale: str = "minor",
        temperature: float = 1.0,
        velocity: int = 96,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        self.steps: int = max(1, min(256, int(steps)))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.root: int | str = root
        self.scale: str = scale
        self.temperature: float = float(np.clip(temperature, 0.1, 4.0))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        sp = _scale_pitches(self.root, self.scale, low=55, high=79)
        if notes:
            ordered = _sort_notes(notes)
            vocab = sorted({n.pitch for n in ordered})
            idx_of = {p: i for i, p in enumerate(vocab)}
            mat = np.full((len(vocab), len(vocab)), 0.15, dtype=np.float64)
            for a, b in itertools.pairwise(ordered):
                mat[idx_of[a.pitch], idx_of[b.pitch]] += 1.0
        else:
            vocab = sp[:8]
            n_v = len(vocab)
            mat = np.zeros((n_v, n_v), dtype=np.float64)
            for i in range(n_v):
                for j in range(n_v):
                    mat[i, j] = math.exp(-abs(i - j) / 1.8)

        # Apply temperature scaling
        mat = np.power(np.maximum(mat, 1e-6), 1.0 / self.temperature)
        mat /= np.sum(mat, axis=1, keepdims=True)

        cur = 0
        out: list[NoteEvent] = []
        for s in range(self.steps):
            out.append(
                NoteEvent(
                    pitch=int(vocab[cur]),
                    start_beat=s * self.step_beats,
                    duration_beats=self.step_beats * 0.85,
                    velocity=_clamp_vel(self.velocity + int(rng.integers(-8, 9))),
                )
            )
            cur = int(rng.choice(len(vocab), p=mat[cur]))
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 12. MelevolveMidi


class MelevolveMidi:
    """Genetic-algorithm / evolutionary melody mutator."""

    def __init__(
        self,
        *,
        generations: int = 4,
        mutation_rate: float = 0.25,
        root: int | str = "C",
        scale: str = "minor",
        seed: int = 42,
    ) -> None:
        self.generations: int = max(1, min(32, int(generations)))
        self.mutation_rate: float = float(np.clip(mutation_rate, 0.0, 1.0))
        self.root: int | str = root
        self.scale: str = scale
        self.seed: int = int(seed)

    @staticmethod
    def _fitness(pitches: Sequence[int]) -> float:
        if len(pitches) < 2:
            return 1.0
        # Reward stepwise motion and moderate melodic range
        steps = [abs(b - a) for a, b in itertools.pairwise(pitches)]
        stepwise = sum(1.0 for d in steps if 1 <= d <= 4) / len(steps)
        span = max(pitches) - min(pitches)
        span_score = 1.0 - abs(span - 10.0) / 24.0
        return stepwise + max(0.0, span_score)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        ordered = _sort_notes(notes)
        sp = _scale_pitches(self.root, self.scale, low=36, high=96)
        pop_size = 6
        base = [n.pitch for n in ordered]
        population: list[list[int]] = [list(base)]
        for _ in range(pop_size - 1):
            cand = list(base)
            for i in range(len(cand)):
                if float(rng.random()) < self.mutation_rate:
                    delta = int(rng.integers(-4, 5))
                    cand[i] = _quantize_pitch_to_scale(
                        _clamp_pitch(cand[i] + delta), sp
                    )
            population.append(cand)

        for _ in range(self.generations):
            population.sort(key=self._fitness, reverse=True)
            elites = population[:2]
            next_pop = [list(e) for e in elites]
            while len(next_pop) < pop_size:
                p1, p2 = elites[0], elites[1]
                cut = int(rng.integers(0, max(1, len(base))))
                child = p1[:cut] + p2[cut:]
                for i in range(len(child)):
                    if float(rng.random()) < self.mutation_rate:
                        delta = int(rng.integers(-3, 4))
                        child[i] = _quantize_pitch_to_scale(
                            _clamp_pitch(child[i] + delta), sp
                        )
                next_pop.append(child)
            population = next_pop

        best = max(population, key=self._fitness)
        return [
            n.model_copy(deep=True, update={"pitch": p})
            for n, p in zip(ordered, best, strict=False)
        ]

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 13. MelgenMidi


class MelgenMidi:
    """Contour-driven generative melody composer."""

    CONTOURS: tuple[str, ...] = ("arch", "ascending", "descending", "wave", "zigzag")

    def __init__(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        contour: str = "arch",
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        step_beats: float = 0.5,
        density: float = 0.75,
        low_pitch: int = 60,
        high_pitch: int = 79,
        velocity: int = 94,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        ct = str(contour).strip().lower()
        if ct not in self.CONTOURS:
            raise ParameterValidationError(
                f"MelgenMidi contour must be one of {self.CONTOURS}, got {contour!r}"
            )
        self.root: int | str = root
        self.scale: str = scale
        self.contour: str = ct
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.density: float = float(np.clip(density, 0.1, 1.0))
        self.low_pitch: int = _clamp_pitch(low_pitch)
        self.high_pitch: int = max(self.low_pitch, _clamp_pitch(high_pitch))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def _contour_val(self, frac: float) -> float:
        if self.contour == "arch":
            return math.sin(math.pi * frac)
        if self.contour == "ascending":
            return frac
        if self.contour == "descending":
            return 1.0 - frac
        if self.contour == "wave":
            return 0.5 + 0.5 * math.sin(2.0 * math.pi * frac)
        return 1.0 - abs(((frac * 4.0) % 2.0) - 1.0)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        sp = _scale_pitches(
            self.root, self.scale, low=self.low_pitch, high=self.high_pitch
        )
        total_beats = self.bars * self.beats_per_bar
        n_steps = max(1, round(total_beats / self.step_beats))
        out: list[NoteEvent] = []
        for i in range(n_steps):
            if i == 0 or float(rng.random()) < self.density:
                frac = i / max(1, n_steps - 1)
                c = self._contour_val(frac)
                idx = round(c * (len(sp) - 1)) + int(rng.integers(-1, 2))
                idx = max(0, min(len(sp) - 1, idx))
                out.append(
                    NoteEvent(
                        pitch=sp[idx],
                        start_beat=i * self.step_beats,
                        duration_beats=self.step_beats * 0.85,
                        velocity=_clamp_vel(self.velocity + int(rng.integers(-8, 9))),
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 14. MnemosyneMidi


class MnemosyneMidi:
    """Motif memory / thematic recall and variation MIDI processor."""

    VARIATIONS: tuple[str, ...] = ("repeat", "transpose", "invert", "retrograde")

    def __init__(
        self,
        *,
        motif_length: int = 4,
        repeats: int = 2,
        variation: str = "transpose",
        transpose_semitones: int = 2,
        gap_beats: float = 0.0,
    ) -> None:
        var = str(variation).strip().lower()
        if var not in self.VARIATIONS:
            raise ParameterValidationError(
                f"MnemosyneMidi variation must be one of {self.VARIATIONS}, got {variation!r}"
            )
        self.motif_length: int = max(1, min(32, int(motif_length)))
        self.repeats: int = max(1, min(16, int(repeats)))
        self.variation: str = var
        self.transpose_semitones: int = max(-24, min(24, int(transpose_semitones)))
        self.gap_beats: float = max(0.0, float(gap_beats))

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        if not notes:
            return []
        ordered = _sort_notes(notes)
        motif = ordered[: self.motif_length]
        t0 = motif[0].start_beat
        span = max(n.start_beat + n.duration_beats for n in motif) - t0
        pivot = motif[0].pitch
        out = [n.model_copy(deep=True) for n in ordered]
        cursor = max(n.start_beat + n.duration_beats for n in ordered) + self.gap_beats

        for rep in range(1, self.repeats + 1):
            seq = list(reversed(motif)) if self.variation == "retrograde" else motif
            for idx, n in enumerate(seq):
                rel = (
                    (motif[idx].start_beat - t0)
                    if self.variation == "retrograde"
                    else (n.start_beat - t0)
                )
                if self.variation == "transpose":
                    p = _clamp_pitch(n.pitch + self.transpose_semitones * rep)
                elif self.variation == "invert":
                    p = _clamp_pitch(2 * pivot - n.pitch)
                else:
                    p = n.pitch
                out.append(
                    n.model_copy(
                        deep=True,
                        update={"pitch": p, "start_beat": cursor + rel},
                    )
                )
            cursor += span + self.gap_beats
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 15. OracleMidi


class OracleMidi:
    """Factor-oracle improvisational continuation MIDI generator."""

    def __init__(
        self,
        *,
        continuation_steps: int = 8,
        jump_probability: float = 0.35,
        step_beats: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.continuation_steps: int = max(1, min(128, int(continuation_steps)))
        self.jump_probability: float = float(np.clip(jump_probability, 0.0, 1.0))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.seed: int = int(seed)

    @staticmethod
    def _build_factor_oracle(
        symbols: Sequence[int],
    ) -> tuple[list[dict[int, int]], list[int]]:
        n = len(symbols)
        trans: list[dict[int, int]] = [{} for _ in range(n + 1)]
        suffix: list[int] = [-1] * (n + 1)
        for i, sym in enumerate(symbols):
            trans[i][sym] = i + 1
            k = suffix[i]
            while k != -1 and sym not in trans[k]:
                trans[k][sym] = i + 1
                k = suffix[k]
            suffix[i + 1] = 0 if k == -1 else trans[k][sym]
        return trans, suffix

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        ordered = _sort_notes(notes)
        pitches = [n.pitch for n in ordered]
        trans, suffix = self._build_factor_oracle(pitches)
        out = [n.model_copy(deep=True) for n in ordered]
        cursor = max(n.start_beat + n.duration_beats for n in ordered)
        state = len(pitches) % max(1, len(pitches))

        for _ in range(self.continuation_steps):
            if float(rng.random()) < self.jump_probability and suffix[state] >= 0:
                state = suffix[state]
            if trans[state]:
                next_sym = sorted(trans[state])[int(rng.integers(0, len(trans[state])))]
                state = trans[state][next_sym]
            else:
                state = int(rng.integers(0, len(pitches)))
                next_sym = pitches[state]
            ref = ordered[max(0, min(len(ordered) - 1, state - 1))]
            out.append(
                NoteEvent(
                    pitch=next_sym,
                    start_beat=cursor,
                    duration_beats=self.step_beats * 0.88,
                    velocity=ref.velocity,
                    channel=ref.channel,
                )
            )
            cursor += self.step_beats
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 16. PadseqMidi


class PadseqMidi:
    """Evolving chord-pad step sequencer with minimal-motion voice-leading."""

    def __init__(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        degrees: Sequence[int] = (0, 5, 3, 4),
        chord_beats: float = 4.0,
        voices: int = 4,
        octave: int = 4,
        velocity: int = 76,
        merge: bool = False,
    ) -> None:
        self.root: int | str = root
        self.scale: str = scale
        self.degrees: tuple[int, ...] = tuple(int(d) % 7 for d in degrees) or (0,)
        self.chord_beats: float = max(0.5, float(chord_beats))
        self.voices: int = max(2, min(6, int(voices)))
        self.octave: int = max(1, min(6, int(octave)))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        base = 12 * (self.octave + 1)
        sp = _scale_pitches(self.root, self.scale, low=base - 12, high=base + 36)
        root_idx = min(range(len(sp)), key=lambda i: abs(sp[i] - base))
        prev_voicing: list[int] | None = None
        out: list[NoteEvent] = []

        for step_i, deg in enumerate(self.degrees):
            raw = [
                sp[min(len(sp) - 1, root_idx + deg + 2 * v)] for v in range(self.voices)
            ]
            if prev_voicing is not None:
                # Minimal voice-leading via octave transposition per voice
                voiced: list[int] = []
                for p, target in zip(raw, prev_voicing, strict=False):
                    best = min(
                        (p - 12, p, p + 12),
                        key=lambda cand: abs(cand - target),
                    )
                    voiced.append(_clamp_pitch(best))
                voicing = sorted(voiced)
            else:
                voicing = raw
            prev_voicing = voicing
            start = step_i * self.chord_beats
            for v_i, p in enumerate(voicing):
                out.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=start,
                        duration_beats=self.chord_beats * 0.98,
                        velocity=_clamp_vel(self.velocity - v_i * 3),
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 17. PolymeterMidi


class PolymeterMidi:
    """Multi-lane Euclidean / polymetric polyrhythm MIDI generator."""

    def __init__(
        self,
        *,
        lane_steps: Sequence[int] = (5, 7, 11),
        lane_pulses: Sequence[int] = (3, 4, 5),
        lane_pitches: Sequence[int] = (60, 64, 67),
        step_beats: float = 0.25,
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        velocity: int = 92,
        merge: bool = False,
    ) -> None:
        if not lane_steps:
            raise ParameterValidationError(
                "PolymeterMidi lane_steps must be non-empty."
            )
        self.lane_steps: tuple[int, ...] = tuple(max(1, int(s)) for s in lane_steps)
        n = len(self.lane_steps)
        self.lane_pulses: tuple[int, ...] = tuple(
            max(1, min(self.lane_steps[i], int(lane_pulses[i % len(lane_pulses)])))
            for i in range(n)
        )
        self.lane_pitches: tuple[int, ...] = tuple(
            _clamp_pitch(lane_pitches[i % len(lane_pitches)]) for i in range(n)
        )
        self.step_beats: float = max(0.0625, float(step_beats))
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        total_steps = max(1, round((self.bars * self.beats_per_bar) / self.step_beats))
        masks = [
            _bjorklund(p, s)
            for p, s in zip(self.lane_pulses, self.lane_steps, strict=True)
        ]
        out: list[NoteEvent] = []
        for lane_i, mask in enumerate(masks):
            pitch = self.lane_pitches[lane_i]
            for s in range(total_steps):
                if mask[s % len(mask)]:
                    out.append(
                        NoteEvent(
                            pitch=pitch,
                            start_beat=s * self.step_beats,
                            duration_beats=self.step_beats * 0.8,
                            velocity=_clamp_vel(self.velocity - lane_i * 6),
                        )
                    )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 18. SproutMidi


class SproutMidi:
    """L-system (Lindenmayer grammar) fractal melody & rhythm generator."""

    def __init__(
        self,
        *,
        axiom: str = "A",
        rules: Mapping[str, str] | None = None,
        iterations: int = 4,
        root: int | str = "C",
        scale: str = "pentatonic_major",
        step_beats: float = 0.25,
        velocity: int = 90,
        merge: bool = False,
    ) -> None:
        self.axiom: str = str(axiom) or "A"
        self.rules: dict[str, str] = (
            dict(rules) if rules is not None else {"A": "AB", "B": "A+C-", "C": "B+"}
        )
        self.iterations: int = max(1, min(7, int(iterations)))
        self.root: int | str = root
        self.scale: str = scale
        self.step_beats: float = max(0.0625, float(step_beats))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)

    def _expand(self) -> str:
        text = self.axiom
        for _ in range(self.iterations):
            text = "".join(self.rules.get(ch, ch) for ch in text)
            if len(text) > 512:
                text = text[:512]
                break
        return text

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        sp = _scale_pitches(self.root, self.scale, low=48, high=84)
        idx = len(sp) // 2
        t = 0.0
        out: list[NoteEvent] = []
        for sym in self._expand():
            if sym == "+":
                idx = min(len(sp) - 1, idx + 1)
            elif sym == "-":
                idx = max(0, idx - 1)
            elif sym == "A":
                out.append(
                    NoteEvent(
                        pitch=sp[idx],
                        start_beat=t,
                        duration_beats=self.step_beats * 0.85,
                        velocity=self.velocity,
                    )
                )
                t += self.step_beats
            elif sym == "B":
                idx = (idx + 2) % len(sp)
                out.append(
                    NoteEvent(
                        pitch=sp[idx],
                        start_beat=t,
                        duration_beats=self.step_beats * 0.75,
                        velocity=_clamp_vel(self.velocity - 10),
                    )
                )
                t += self.step_beats
            elif sym == "C":
                t += self.step_beats * 0.5
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 19. WormsMidi


class WormsMidi:
    """2D pitch-time worm trajectory (ToneWorm) MIDI generator."""

    def __init__(
        self,
        *,
        worms: int = 2,
        steps: int = 16,
        step_beats: float = 0.25,
        root: int | str = "C",
        scale: str = "dorian",
        curvature: float = 0.45,
        velocity: int = 88,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        self.worms: int = max(1, min(6, int(worms)))
        self.steps: int = max(1, min(128, int(steps)))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.root: int | str = root
        self.scale: str = scale
        self.curvature: float = float(np.clip(curvature, 0.05, 1.5))
        self.velocity: int = _clamp_vel(velocity)
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        sp = _scale_pitches(self.root, self.scale, low=48, high=84)
        out: list[NoteEvent] = []
        for w in range(self.worms):
            y = float(rng.uniform(0.2, 0.8))
            angle = float(rng.uniform(-0.8, 0.8))
            for s in range(self.steps):
                angle += float(rng.normal(0.0, self.curvature))
                y += 0.14 * math.sin(angle)
                if y < 0.0:
                    y = -y
                    angle = -angle
                elif y > 1.0:
                    y = 2.0 - y
                    angle = -angle
                idx = max(0, min(len(sp) - 1, round(y * (len(sp) - 1))))
                out.append(
                    NoteEvent(
                        pitch=sp[idx],
                        start_beat=s * self.step_beats,
                        duration_beats=self.step_beats * 0.85,
                        velocity=_clamp_vel(self.velocity - w * 8),
                    )
                )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 20. XoxoloMidi


class XoxoloMidi:
    """x0x-style multi-lane accent, ratchet, and probability step sequencer."""

    def __init__(
        self,
        *,
        steps: int = 16,
        step_beats: float = 0.25,
        pitches: Sequence[int] = (36, 38, 42),
        patterns: Sequence[str] = (
            "X...x...X...x...",
            "....X.......X...",
            "x.x.x.x.x.x.x.r.",
        ),
        probability: float = 0.9,
        ratchet_count: int = 3,
        swing: float = 0.0,
        merge: bool = False,
        seed: int = 42,
    ) -> None:
        self.steps: int = max(1, min(64, int(steps)))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.pitches: tuple[int, ...] = tuple(_clamp_pitch(p) for p in pitches) or (36,)
        self.patterns: tuple[str, ...] = tuple(str(p) for p in patterns) or ("X...",)
        self.probability: float = float(np.clip(probability, 0.0, 1.0))
        self.ratchet_count: int = max(2, min(6, int(ratchet_count)))
        self.swing: float = float(np.clip(swing, 0.0, 0.5))
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        out: list[NoteEvent] = []
        for lane_i, pat in enumerate(self.patterns):
            if not pat:
                continue
            pitch = self.pitches[lane_i % len(self.pitches)]
            for s in range(self.steps):
                ch = pat[s % len(pat)]
                if ch in (".", " ", "-"):
                    continue
                if float(rng.random()) > self.probability:
                    continue
                sw = (self.step_beats * self.swing) if (s % 2 == 1) else 0.0
                base_t = s * self.step_beats + sw
                if ch.lower() == "r":
                    sub = self.step_beats / self.ratchet_count
                    for r in range(self.ratchet_count):
                        out.append(
                            NoteEvent(
                                pitch=pitch,
                                start_beat=base_t + r * sub,
                                duration_beats=sub * 0.8,
                                velocity=_clamp_vel(92 + r * 8),
                                channel=9,
                            )
                        )
                else:
                    vel = 118 if ch == "X" else 88
                    out.append(
                        NoteEvent(
                            pitch=pitch,
                            start_beat=base_t,
                            duration_beats=self.step_beats * 0.8,
                            velocity=vel,
                            channel=9,
                        )
                    )
        if self.merge:
            return _sort_notes([*notes, *out])
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 21. GaterMidi


class GaterMidi:
    """MIDI-controlled stereo audio/note router splitting even vs odd notes."""

    def __init__(
        self,
        *,
        even_channel: int = 0,
        odd_channel: int = 1,
        mode: str = "index",
    ) -> None:
        m = str(mode).strip().lower()
        if m not in ("index", "pitch"):
            raise ParameterValidationError(
                f"GaterMidi mode must be 'index' or 'pitch', got {mode!r}"
            )
        self.even_channel: int = _clamp_ch(even_channel)
        self.odd_channel: int = _clamp_ch(odd_channel)
        self.mode: str = m

    def split_notes(
        self, notes: Sequence[NoteEvent]
    ) -> tuple[list[NoteEvent], list[NoteEvent]]:
        even_list: list[NoteEvent] = []
        odd_list: list[NoteEvent] = []
        for idx, n in enumerate(_sort_notes(notes)):
            is_even = (idx % 2 == 0) if self.mode == "index" else (n.pitch % 2 == 0)
            if is_even:
                even_list.append(
                    n.model_copy(deep=True, update={"channel": self.even_channel})
                )
            else:
                odd_list.append(
                    n.model_copy(deep=True, update={"channel": self.odd_channel})
                )
        return even_list, odd_list

    def gate_audio(
        self,
        audio: AudioBuffer,
        notes: Sequence[NoteEvent],
        *,
        bpm: float = 120.0,
    ) -> AudioBuffer:
        """Route stereo audio left/right based on even vs odd MIDI note gates."""
        data = np.asarray(audio.data, dtype=np.float32)
        n_samp = data.shape[1]
        gate_l = np.zeros(n_samp, dtype=np.float32)
        gate_r = np.zeros(n_samp, dtype=np.float32)
        spb = float(audio.sample_rate) * 60.0 / max(20.0, float(bpm))
        even_notes, odd_notes = self.split_notes(notes)
        for grp, gate in ((even_notes, gate_l), (odd_notes, gate_r)):
            for n in grp:
                s0 = max(0, min(n_samp, round(n.start_beat * spb)))
                s1 = max(
                    s0, min(n_samp, round((n.start_beat + n.duration_beats) * spb))
                )
                if s1 > s0:
                    gate[s0:s1] = max(0.0, min(1.0, n.velocity / 127.0))
        out = np.stack([data[0] * gate_l, data[1] * gate_r], axis=0).astype(np.float32)
        return AudioBuffer(out, sample_rate=audio.sample_rate)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        even_n, odd_n = self.split_notes(notes)
        return _sort_notes([*even_n, *odd_n])

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 22. GremlinDriverMidi


class GremlinDriverMidi:
    """Chaotic/glitch modulation and parameter-jitter driver for Gremlin/synths."""

    def __init__(
        self,
        *,
        chaos: float = 0.6,
        cc_number: int = 74,
        rate_beats: float = 0.25,
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        jitter_semitones: int = 2,
        seed: int = 42,
    ) -> None:
        self.chaos: float = float(np.clip(chaos, 0.0, 1.0))
        self.cc_number: int = _clamp_cc(cc_number)
        self.rate_beats: float = max(0.0625, float(rate_beats))
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.jitter_semitones: int = max(0, min(12, int(jitter_semitones)))
        self.seed: int = int(seed)

    def generate_cc(self, *, seed: int | None = None) -> list[CCEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        r = 3.57 + 0.42 * self.chaos
        x = float(rng.uniform(0.15, 0.85))
        n_steps = max(1, round((self.bars * self.beats_per_bar) / self.rate_beats))
        events: list[CCEvent] = []
        for s in range(n_steps):
            x = r * x * (1.0 - x)
            events.append(
                CCEvent(
                    controller=self.cc_number,
                    value=_clamp_cc(x * 127.0),
                    beat=s * self.rate_beats,
                )
            )
        return events

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        if not notes:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        r = 3.57 + 0.42 * self.chaos
        x = float(rng.uniform(0.15, 0.85))
        out: list[NoteEvent] = []
        for n in _sort_notes(notes):
            x = r * x * (1.0 - x)
            p_jit = (
                round((x - 0.5) * 2.0 * self.jitter_semitones * self.chaos)
                if self.jitter_semitones > 0
                else 0
            )
            v_jit = round((x - 0.5) * 40.0 * self.chaos)
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "pitch": _clamp_pitch(n.pitch + p_jit),
                        "velocity": _clamp_vel(n.velocity + v_jit),
                    },
                )
            )
        return _sort_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 23. GroundMidi


class GroundMidi:
    """Bass-root / pedal-tone extractor and harmonic grounding processor."""

    def __init__(
        self,
        *,
        window_beats: float = 1.0,
        octave_shift: int = -1,
        velocity: int = 92,
        keep_input: bool = True,
    ) -> None:
        self.window_beats: float = max(0.125, float(window_beats))
        self.octave_shift: int = max(-3, min(1, int(octave_shift)))
        self.velocity: int = _clamp_vel(velocity)
        self.keep_input: bool = bool(keep_input)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        if not notes:
            return []
        ordered = _sort_notes(notes)
        t_end = max(n.start_beat + n.duration_beats for n in ordered)
        pedal: list[NoteEvent] = []
        t = 0.0
        while t < t_end - 1e-6:
            active = [
                n
                for n in ordered
                if n.start_beat < t + self.window_beats
                and (n.start_beat + n.duration_beats) > t
            ]
            if active:
                lowest = min(n.pitch for n in active)
                bass_p = _clamp_pitch(lowest + 12 * self.octave_shift)
                while bass_p > 52:
                    bass_p -= 12
                pedal.append(
                    NoteEvent(
                        pitch=_clamp_pitch(bass_p),
                        start_beat=t,
                        duration_beats=min(self.window_beats * 0.96, t_end - t),
                        velocity=self.velocity,
                    )
                )
            t += self.window_beats
        if self.keep_input:
            return _sort_notes([*ordered, *pedal])
        return _sort_notes(pedal)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 24. LumaMidi


class LumaMidi:
    """Brightness / spectral-centroid-to-MIDI/CC modulator."""

    def __init__(
        self,
        *,
        cc_number: int = 74,
        frame_size: int = 2048,
        hop_size: int = 1024,
        min_hz: float = 200.0,
        max_hz: float = 8000.0,
        channel: int = 0,
    ) -> None:
        self.cc_number: int = _clamp_cc(cc_number)
        self.frame_size: int = max(256, int(frame_size))
        self.hop_size: int = max(128, int(hop_size))
        self.min_hz: float = max(20.0, float(min_hz))
        self.max_hz: float = max(self.min_hz + 100.0, float(max_hz))
        self.channel: int = _clamp_ch(channel)

    def analyze_to_cc(self, audio: AudioBuffer, *, bpm: float = 120.0) -> list[CCEvent]:
        mono = np.mean(np.asarray(audio.data, dtype=np.float64), axis=0)
        n = mono.size
        if n < self.frame_size:
            mono = np.pad(mono, (0, self.frame_size - n))
            n = mono.size
        win = np.hanning(self.frame_size)
        freqs = np.fft.rfftfreq(self.frame_size, d=1.0 / float(audio.sample_rate))
        bps = max(20.0, float(bpm)) / 60.0
        events: list[CCEvent] = []
        pos = 0
        while pos + self.frame_size <= n:
            spec = np.abs(np.fft.rfft(mono[pos : pos + self.frame_size] * win))
            total = float(np.sum(spec))
            centroid = (
                float(np.sum(freqs * spec) / total) if total > 1e-9 else self.min_hz
            )
            norm = (math.log2(max(centroid, self.min_hz) / self.min_hz)) / max(
                1e-6, math.log2(self.max_hz / self.min_hz)
            )
            val = _clamp_cc(np.clip(norm, 0.0, 1.0) * 127.0)
            beat = (pos / float(audio.sample_rate)) * bps
            events.append(
                CCEvent(
                    controller=self.cc_number,
                    value=val,
                    beat=beat,
                    channel=self.channel,
                )
            )
            pos += self.hop_size
        return events

    def __call__(self, audio: AudioBuffer, *, bpm: float = 120.0) -> list[CCEvent]:
        return self.analyze_to_cc(audio, bpm=bpm)


# ------------------------------------------------------------------ 25. MMixMidi


class MMixMidi:
    """Probabilistic / weighted MIDI stream mixer and merger."""

    def __init__(
        self,
        *,
        keep_probability: float = 0.75,
        velocity_balance: float = 1.0,
        deduplicate_window_beats: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.keep_probability: float = float(np.clip(keep_probability, 0.0, 1.0))
        self.velocity_balance: float = float(np.clip(velocity_balance, 0.1, 2.0))
        self.deduplicate_window_beats: float = max(0.0, float(deduplicate_window_beats))
        self.seed: int = int(seed)

    def mix_streams(
        self,
        streams: Sequence[Sequence[NoteEvent]],
        weights: Sequence[float] | None = None,
        *,
        seed: int | None = None,
    ) -> list[NoteEvent]:
        if not streams:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        w = (
            [float(np.clip(weights[i], 0.0, 1.0)) for i in range(len(streams))]
            if weights is not None and len(weights) >= len(streams)
            else [self.keep_probability] * len(streams)
        )
        merged: list[NoteEvent] = []
        for s_idx, stream in enumerate(streams):
            prob = w[s_idx]
            for n in stream:
                if float(rng.random()) <= prob:
                    merged.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "velocity": _clamp_vel(
                                    float(n.velocity) * self.velocity_balance
                                )
                            },
                        )
                    )
        ordered = _sort_notes(merged)
        if self.deduplicate_window_beats <= 0.0:
            return ordered
        dedup: list[NoteEvent] = []
        for n in ordered:
            if (
                dedup
                and dedup[-1].pitch == n.pitch
                and abs(dedup[-1].start_beat - n.start_beat)
                <= self.deduplicate_window_beats
            ):
                continue
            dedup.append(n)
        return dedup

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.mix_streams([notes], weights=[self.keep_probability], seed=seed)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


# ------------------------------------------------------------------ 26. MidiScribe


class MidiScribe:
    """Non-destructive rolling-window MIDI capture and Type-0 ``.mid`` exporter."""

    def __init__(
        self,
        *,
        window_beats: float = 32.0,
        ticks_per_beat: int = 480,
        bpm: float = 120.0,
    ) -> None:
        self.window_beats: float = max(1.0, float(window_beats))
        self.ticks_per_beat: int = max(48, min(1920, int(ticks_per_beat)))
        self.bpm: float = max(20.0, min(300.0, float(bpm)))
        self._buffer: list[NoteEvent] = []

    def capture(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        """Append notes and trim anything older than ``window_beats`` from the latest beat."""
        self._buffer.extend(n.model_copy(deep=True) for n in notes)
        self._buffer = _sort_notes(self._buffer)
        if self._buffer:
            latest = max(n.start_beat + n.duration_beats for n in self._buffer)
            cutoff = latest - self.window_beats
            self._buffer = [
                n for n in self._buffer if (n.start_beat + n.duration_beats) >= cutoff
            ]
        return list(self._buffer)

    def get_window(self) -> list[NoteEvent]:
        return [n.model_copy(deep=True) for n in self._buffer]

    def clear(self) -> None:
        self._buffer.clear()

    def to_midi_bytes(self, notes: Sequence[NoteEvent] | None = None) -> bytes:
        """Encode captured (or supplied) notes as a standard SMF Type-0 ``.mid`` byte stream."""
        src = _sort_notes(self._buffer if notes is None else notes)
        tpb = self.ticks_per_beat
        raw_events: list[tuple[int, int, bytes]] = []
        # Tempo meta-event (FF 51 03 tt tt tt)
        us_per_beat = round(60_000_000.0 / self.bpm)
        raw_events.append((0, 0, b"\xff\x51\x03" + us_per_beat.to_bytes(3, "big")))
        t0 = src[0].start_beat if src else 0.0
        for n in src:
            on_tick = max(0, round((n.start_beat - t0) * tpb))
            off_tick = max(
                on_tick + 1, round((n.start_beat - t0 + n.duration_beats) * tpb)
            )
            ch = _clamp_ch(n.channel)
            raw_events.append(
                (
                    on_tick,
                    2,
                    bytes([0x90 | ch, _clamp_pitch(n.pitch), _clamp_vel(n.velocity)]),
                )
            )
            raw_events.append(
                (off_tick, 1, bytes([0x80 | ch, _clamp_pitch(n.pitch), 0]))
            )
        raw_events.sort(key=lambda e: (e[0], e[1]))
        track_body = bytearray()
        prev_tick = 0
        for tick, _, msg in raw_events:
            track_body.extend(_encode_vlq(tick - prev_tick))
            track_body.extend(msg)
            prev_tick = tick
        # End-of-track meta-event
        track_body.extend(b"\x00\xff\x2f\x00")
        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpb)
        track = b"MTrk" + struct.pack(">I", len(track_body)) + bytes(track_body)
        return header + track

    def export_midi(
        self, path: str | Path, notes: Sequence[NoteEvent] | None = None
    ) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.to_midi_bytes(notes))
        return dest


# ------------------------------------------------------------------ 27. MixgenMidi


class MixgenMidi:
    """Automated macro mix/CC curve generator across song sections."""

    SHAPES: tuple[str, ...] = ("ramp_up", "ramp_down", "arch", "step_sections", "wave")

    def __init__(
        self,
        *,
        cc_number: int = 7,
        shape: str = "arch",
        bars: float = 4.0,
        beats_per_bar: float = 4.0,
        step_beats: float = 0.5,
        min_value: int = 32,
        max_value: int = 120,
        channel: int = 0,
    ) -> None:
        sh = str(shape).strip().lower()
        if sh not in self.SHAPES:
            raise ParameterValidationError(
                f"MixgenMidi shape must be one of {self.SHAPES}, got {shape!r}"
            )
        self.cc_number: int = _clamp_cc(cc_number)
        self.shape: str = sh
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.step_beats: float = max(0.0625, float(step_beats))
        self.min_value: int = _clamp_cc(min_value)
        self.max_value: int = max(self.min_value, _clamp_cc(max_value))
        self.channel: int = _clamp_ch(channel)

    def _eval(self, frac: float) -> float:
        if self.shape == "ramp_up":
            return frac
        if self.shape == "ramp_down":
            return 1.0 - frac
        if self.shape == "arch":
            return math.sin(math.pi * frac)
        if self.shape == "step_sections":
            return (int(frac * 4.0) % 4) / 3.0
        return 0.5 + 0.5 * math.sin(2.0 * math.pi * frac)

    def generate_cc(self) -> list[CCEvent]:
        total_beats = self.bars * self.beats_per_bar
        n = max(2, round(total_beats / self.step_beats))
        out: list[CCEvent] = []
        for i in range(n):
            frac = i / max(1, n - 1)
            val = self.min_value + (self.max_value - self.min_value) * self._eval(frac)
            out.append(
                CCEvent(
                    controller=self.cc_number,
                    value=_clamp_cc(val),
                    beat=i * self.step_beats,
                    channel=self.channel,
                )
            )
        return out

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        if not notes:
            return []
        total_beats = self.bars * self.beats_per_bar
        out: list[NoteEvent] = []
        for n in _sort_notes(notes):
            frac = min(1.0, max(0.0, float(n.start_beat) / max(1e-6, total_beats)))
            scale = (
                self.min_value + (self.max_value - self.min_value) * self._eval(frac)
            ) / 127.0
            out.append(
                n.model_copy(
                    deep=True,
                    update={"velocity": _clamp_vel(float(n.velocity) * scale)},
                )
            )
        return out

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 28. PolyscribeAudioToMidi


class PolyscribeAudioToMidi:
    """Polyphonic FFT / harmonic-template audio-to-MIDI transcriber."""

    def __init__(
        self,
        *,
        frame_size: int = 4096,
        hop_size: int = 1024,
        min_midi: int = 36,
        max_midi: int = 84,
        max_polyphony: int = 4,
        threshold_db: float = -30.0,
        min_duration_beats: float = 0.1,
    ) -> None:
        self.frame_size: int = max(512, int(frame_size))
        self.hop_size: int = max(256, int(hop_size))
        self.min_midi: int = _clamp_pitch(min_midi)
        self.max_midi: int = max(self.min_midi, _clamp_pitch(max_midi))
        self.max_polyphony: int = max(1, min(12, int(max_polyphony)))
        self.threshold_db: float = float(threshold_db)
        self.min_duration_beats: float = max(0.02, float(min_duration_beats))

    def transcribe(self, audio: AudioBuffer, *, bpm: float = 120.0) -> list[NoteEvent]:
        mono = np.mean(np.asarray(audio.data, dtype=np.float64), axis=0)
        n = mono.size
        if n < self.frame_size:
            mono = np.pad(mono, (0, self.frame_size - n))
            n = mono.size
        sr = float(audio.sample_rate)
        win = np.hanning(self.frame_size)
        n_fft = self.frame_size * 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        nyq = sr * 0.5

        # Precompute harmonic-template frequencies for each candidate MIDI pitch
        pitches = list(range(self.min_midi, self.max_midi + 1))
        templates: list[list[tuple[float, float]]] = []
        for p in pitches:
            f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
            harm_freqs: list[tuple[float, float]] = []
            for h in range(1, 5):
                fh = f0 * h
                if 20.0 <= fh < nyq - 20.0:
                    harm_freqs.append((fh, 1.0 / h))
            templates.append(harm_freqs)

        thresh_lin = 10.0 ** (self.threshold_db / 20.0)
        bps = max(20.0, float(bpm)) / 60.0
        frame_dur_beats = (self.hop_size / sr) * bps

        active: dict[int, tuple[float, float]] = {}
        out: list[NoteEvent] = []
        pos = 0
        while pos + self.frame_size <= n:
            beat = (pos / sr) * bps
            mag = np.abs(np.fft.rfft(mono[pos : pos + self.frame_size] * win, n=n_fft))
            frame_peak = float(np.max(mag)) if mag.size else 0.0
            detected: dict[int, float] = {}
            if frame_peak > 1e-6:
                scores: list[tuple[float, int]] = []
                for p, harm_freqs in zip(pitches, templates, strict=True):
                    if not harm_freqs:
                        continue
                    f0_hz = harm_freqs[0][0]
                    f0_mag = float(np.interp(f0_hz, freqs, mag))
                    if f0_mag < frame_peak * thresh_lin:
                        continue
                    score = sum(
                        float(np.interp(fh, freqs, mag)) * w for fh, w in harm_freqs
                    )
                    scores.append((score, p))
                scores.sort(reverse=True)
                # Suppress octave/adjacent-semitone ghosts
                chosen: list[tuple[float, int]] = []
                for sc, p in scores:
                    if any(abs(p - cp) <= 1 for _, cp in chosen):
                        continue
                    chosen.append((sc, p))
                    if len(chosen) >= self.max_polyphony:
                        break
                max_sc = chosen[0][0] if chosen else 1.0
                for sc, p in chosen:
                    if sc >= max_sc * 0.28:
                        detected[p] = min(1.0, sc / max(1e-6, max_sc))

            # Close notes no longer active
            for p in list(active):
                if p not in detected:
                    start_b, peak_v = active.pop(p)
                    dur = beat - start_b
                    if dur >= self.min_duration_beats:
                        out.append(
                            NoteEvent(
                                pitch=p,
                                start_beat=start_b,
                                duration_beats=dur,
                                velocity=_clamp_vel(40 + 82 * peak_v),
                            )
                        )
            for p, v in detected.items():
                if p not in active:
                    active[p] = (beat, v)
                else:
                    s_b, pv = active[p]
                    active[p] = (s_b, max(pv, v))
            pos += self.hop_size

        end_beat = (n / sr) * bps
        for p, (start_b, peak_v) in active.items():
            dur = max(frame_dur_beats, end_beat - start_b)
            if dur >= self.min_duration_beats:
                out.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=start_b,
                        duration_beats=dur,
                        velocity=_clamp_vel(40 + 82 * peak_v),
                    )
                )
        return _sort_notes(out)

    def __call__(self, audio: AudioBuffer, *, bpm: float = 120.0) -> list[NoteEvent]:
        return self.transcribe(audio, bpm=bpm)


# ------------------------------------------------------------------ 29. RetuneMidi


class RetuneMidi:
    """Microtonal / Scala / Just Intonation / EDO pitch-bend & expression retuner."""

    SYSTEMS: tuple[str, ...] = ("edo", "just", "pythagorean", "scala")
    _JI_CENTS: tuple[float, ...] = (
        0.0,
        111.73,
        203.91,
        315.64,
        386.31,
        498.04,
        590.22,
        701.96,
        813.69,
        884.36,
        996.09,
        1088.27,
    )
    _PYTH_CENTS: tuple[float, ...] = (
        0.0,
        90.22,
        203.91,
        294.13,
        407.82,
        498.04,
        611.73,
        701.96,
        792.18,
        905.87,
        996.09,
        1109.78,
    )

    def __init__(
        self,
        *,
        system: str = "just",
        edo: int = 19,
        root_midi: int = 60,
        scala_cents: Sequence[float] | None = None,
        bend_range_semitones: float = 2.0,
    ) -> None:
        sys_name = str(system).strip().lower()
        if sys_name not in self.SYSTEMS:
            raise ParameterValidationError(
                f"RetuneMidi system must be one of {self.SYSTEMS}, got {system!r}"
            )
        self.system: str = sys_name
        self.edo: int = max(5, min(72, int(edo)))
        self.root_midi: int = _clamp_pitch(root_midi)
        self.scala_cents: tuple[float, ...] = (
            tuple(float(c) for c in scala_cents)
            if scala_cents is not None and len(scala_cents) > 0
            else self._JI_CENTS
        )
        self.bend_range_semitones: float = max(0.5, float(bend_range_semitones))

    def cents_offset(self, midi_pitch: int) -> float:
        """Compute microtonal detune offset in cents relative to 12-TET."""
        rel = int(midi_pitch) - self.root_midi
        if self.system == "edo":
            target_cents = rel * (1200.0 / self.edo)
            return target_cents - rel * 100.0
        table = (
            self._JI_CENTS
            if self.system == "just"
            else (
                self._PYTH_CENTS if self.system == "pythagorean" else self.scala_cents
            )
        )
        n = len(table)
        octaves, deg = divmod(rel, n)
        target_cents = octaves * 1200.0 + table[deg]
        return target_cents - rel * 100.0

    def pitch_bends_for_notes(self, notes: Sequence[NoteEvent]) -> list[PitchBendEvent]:
        bends: list[PitchBendEvent] = []
        for n in _sort_notes(notes):
            semis = float(
                np.clip(
                    self.cents_offset(n.pitch) / 100.0,
                    -self.bend_range_semitones,
                    self.bend_range_semitones,
                )
            )
            bends.append(
                PitchBendEvent(
                    semitones=semis,
                    beat=n.start_beat,
                    channel=n.channel,
                    bend_range=self.bend_range_semitones,
                )
            )
        return bends

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        out: list[NoteEvent] = []
        for n in _sort_notes(notes):
            cents = float(np.clip(self.cents_offset(n.pitch), -2400.0, 2400.0))
            out.append(n.model_copy(deep=True, update={"fine_pitch_cents": cents}))
        return out

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


# ------------------------------------------------------------------ 30. SidecarMidi


class SidecarMidi:
    """Companion harmony / counter-melody / CC follower track generator."""

    MODES: tuple[str, ...] = ("thirds", "fifths", "octaves", "shadow", "counter")

    def __init__(
        self,
        *,
        mode: str = "thirds",
        root: int | str = "C",
        scale: str = "minor",
        delay_beats: float = 0.0,
        velocity_scale: float = 0.78,
        keep_input: bool = True,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in self.MODES:
            raise ParameterValidationError(
                f"SidecarMidi mode must be one of {self.MODES}, got {mode!r}"
            )
        self.mode: str = m
        self.root: int | str = root
        self.scale: str = scale
        self.delay_beats: float = max(0.0, float(delay_beats))
        self.velocity_scale: float = float(np.clip(velocity_scale, 0.1, 1.2))
        self.keep_input: bool = bool(keep_input)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        if not notes:
            return []
        ordered = _sort_notes(notes)
        sp = _scale_pitches(self.root, self.scale, low=24, high=108)
        pivot = ordered[0].pitch
        companion: list[NoteEvent] = []
        for n in ordered:
            idx = min(range(len(sp)), key=lambda i: abs(sp[i] - n.pitch))
            if self.mode == "thirds":
                p = sp[min(len(sp) - 1, idx + 2)]
            elif self.mode == "fifths":
                p = sp[min(len(sp) - 1, idx + 4)]
            elif self.mode == "octaves":
                p = _clamp_pitch(n.pitch + 12)
            elif self.mode == "shadow":
                p = _clamp_pitch(n.pitch - 12)
            else:
                p = _quantize_pitch_to_scale(_clamp_pitch(2 * pivot - n.pitch), sp)
            companion.append(
                NoteEvent(
                    pitch=p,
                    start_beat=float(n.start_beat) + self.delay_beats,
                    duration_beats=n.duration_beats,
                    velocity=_clamp_vel(float(n.velocity) * self.velocity_scale),
                    channel=_clamp_ch(n.channel + 1 if self.keep_input else n.channel),
                )
            )
        if self.keep_input:
            return _sort_notes([*ordered, *companion])
        return _sort_notes(companion)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


__all__ = [
    "ArpgenMidi",
    "BassgenMidi",
    "CadenceMidi",
    "ConductorMidi",
    "CounterpointerMidi",
    "DriftMidi",
    "DrumgenMidi",
    "GaterMidi",
    "GhostMidi",
    "GremlinDriverMidi",
    "GroundMidi",
    "HarmonicAtlasMidi",
    "LifeformMidi",
    "LumaMidi",
    "MMixMidi",
    "MarkovMidi",
    "MelevolveMidi",
    "MelgenMidi",
    "MidiScribe",
    "MixgenMidi",
    "MnemosyneMidi",
    "OracleMidi",
    "PadseqMidi",
    "PolymeterMidi",
    "PolyscribeAudioToMidi",
    "RetuneMidi",
    "SidecarMidi",
    "SproutMidi",
    "WormsMidi",
    "XoxoloMidi",
]
