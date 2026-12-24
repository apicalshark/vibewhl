"""SWTD Audio Sequencer & Eurorack CV Control Engines (MPL-2.0).

Pure-Python/NumPy source-code ports of ``T0X1C`` and ``V0LT`` from
``swtdr34mz-afk`` (SWTD Audio, MPL-2.0 — compatible with GPL-3.0-or-later):

1. ``T0x1cSequencer`` (``T0X1C``) — OXI-One-inspired performance chord/step/generative
   MIDI sequencer with scale-snapped chord progressions (``Auto3``/``Auto4``/``Auto5``,
   triads, 7ths), Euclidean rhythm fill, accumulators, ratchets, deterministic
   mutation, and ``MidiFXChain`` compatibility.
2. ``V0ltControl`` (``V0LT``) — 8-jack Eurorack CV/gate/trigger/velocity/mod/clock/
   reset/LFO/envelope generator with 1 V/Oct calibration tables, safe/arm guard, and
   direct compatibility with ``vibewhl.core`` / ``AquanodeModularPatch``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import NoteEvent

__all__ = [
    "T0X1C_CHORD_TYPES",
    "T0X1C_DRUM_STYLES",
    "T0X1C_MODES",
    "T0X1C_PROGRESSIONS",
    "V0LT_LFO_SHAPES",
    "V0LT_MODES",
    "T0x1cSequencer",
    "V0ltControl",
    "V0ltJackConfig",
]

T0X1C_MODES: tuple[str, ...] = ("mono", "chord", "poly", "drum", "euclid")
T0X1C_CHORD_TYPES: tuple[str, ...] = (
    "auto3",
    "auto4",
    "auto5",
    "maj",
    "min",
    "dim",
    "aug",
    "sus2",
    "sus4",
    "maj7",
    "min7",
    "dom7",
)
T0X1C_DRUM_STYLES: tuple[str, ...] = ("techno", "house", "breaks", "sparse")
T0X1C_PROGRESSIONS: tuple[str, ...] = (
    "i_iv_v_i",
    "i_vi_iv_v",
    "ii_v_i_vi",
    "i_vii_vi_v",
    "i_iii_iv_v",
    "i_v_vi_iv",
)

V0LT_MODES: tuple[str, ...] = (
    "off",
    "pitch",
    "gate",
    "trig",
    "velo",
    "mod",
    "clock",
    "reset",
    "lfo",
    "env",
)
V0LT_LFO_SHAPES: tuple[str, ...] = (
    "sine",
    "tri",
    "ramp",
    "saw",
    "square",
    "sh",
    "drift",
)

_SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "chromatic": tuple(range(12)),
}

_FIXED_CHORDS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
}

_PROG_DEGREES: dict[str, tuple[int, ...]] = {
    "i_iv_v_i": (0, 3, 4, 0),
    "i_vi_iv_v": (0, 5, 3, 4),
    "ii_v_i_vi": (1, 4, 0, 5),
    "i_vii_vi_v": (0, 6, 5, 4),
    "i_iii_iv_v": (0, 2, 3, 4),
    "i_v_vi_iv": (0, 4, 5, 3),
}


def _euclid_pattern(hits: int, steps: int, rotate: int = 0) -> list[bool]:
    """Bjorklund / Bresenham Euclidean rhythm generator matching ``T0X1C/core/Gen.cpp``."""
    s = max(1, int(steps))
    h = max(0, min(s, int(hits)))
    pat = [((i * h) % s) < h for i in range(s)]
    if rotate % s != 0:
        r = rotate % s
        pat = pat[-r:] + pat[:-r]
    return pat


def _clamp_midi(v: int) -> int:
    return max(0, min(127, int(v)))


# ------------------------------------------------------------------ T0x1cSequencer


class T0x1cSequencer:
    """T0X1C: OXI-One-inspired performance chord, step, Euclidean & generative MIDI sequencer.

    Works both standalone (``seq.generate(bars=4)``) and as a ``MidiFXChain`` stage
    (``seq(notes)`` / ``MidiFXChain().t0x1c(...)``) where incoming notes can seed or
    be harmonized/sequenced by T0X1C's chord/accumulator/ratchet engine.
    """

    _DIV_BEATS: ClassVar[dict[str, float]] = {
        "1/4": 1.0,
        "1/8": 0.5,
        "1/16": 0.25,
        "1/32": 0.125,
    }

    def __init__(
        self,
        *,
        mode: str = "chord",
        root: int = 60,
        scale: str = "minor",
        steps: int = 16,
        hits: int = 7,
        rotate: int = 0,
        step_div: str = "1/16",
        chord_type: str = "auto3",
        progression: str = "i_vi_iv_v",
        drum_style: str = "techno",
        density: float = 0.65,
        ratchet: int = 1,
        accumulator: int = 0,
        mutate_amount: float = 0.0,
        gate: float = 0.75,
        velocity: int = 96,
        channel: int = 0,
        bars: int = 2,
        seed: int = 0,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in T0X1C_MODES:
            raise ParameterValidationError(
                f"T0x1cSequencer mode must be one of {T0X1C_MODES}, got {mode!r}",
                code="invalid_midi_fx_parameter",
            )
        sc = str(scale).strip().lower()
        if sc not in _SCALES:
            raise ParameterValidationError(
                f"T0x1cSequencer scale must be one of {tuple(_SCALES)}, got {scale!r}",
                code="invalid_midi_fx_parameter",
            )
        ct = str(chord_type).strip().lower()
        if ct not in T0X1C_CHORD_TYPES:
            raise ParameterValidationError(
                f"T0x1cSequencer chord_type must be one of {T0X1C_CHORD_TYPES}, got {chord_type!r}",
                code="invalid_midi_fx_parameter",
            )
        pr = str(progression).strip().lower()
        if pr not in T0X1C_PROGRESSIONS:
            raise ParameterValidationError(
                f"T0x1cSequencer progression must be one of {T0X1C_PROGRESSIONS}, got {progression!r}",
                code="invalid_midi_fx_parameter",
            )
        ds = str(drum_style).strip().lower()
        if ds not in T0X1C_DRUM_STYLES:
            raise ParameterValidationError(
                f"T0x1cSequencer drum_style must be one of {T0X1C_DRUM_STYLES}, got {drum_style!r}",
                code="invalid_midi_fx_parameter",
            )
        if step_div not in self._DIV_BEATS:
            raise ParameterValidationError(
                f"T0x1cSequencer step_div must be one of {tuple(self._DIV_BEATS)}, got {step_div!r}",
                code="invalid_midi_fx_parameter",
            )
        self.mode = m
        self.root = _clamp_midi(root)
        self.scale = sc
        self.steps = max(1, min(64, int(steps)))
        self.hits = max(1, min(self.steps, int(hits)))
        self.rotate = int(rotate)
        self.step_div = step_div
        self.chord_type = ct
        self.progression = pr
        self.drum_style = ds
        self.density = float(np.clip(density, 0.0, 1.0))
        self.ratchet = max(1, min(8, int(ratchet)))
        self.accumulator = max(-12, min(12, int(accumulator)))
        self.mutate_amount = float(np.clip(mutate_amount, 0.0, 1.0))
        self.gate = float(np.clip(gate, 0.05, 1.0))
        self.velocity = max(1, min(127, int(velocity)))
        self.channel = max(0, min(15, int(channel)))
        self.bars = max(1, min(32, int(bars)))
        self.seed = int(seed)

    def _scale_note(self, degree: int) -> int:
        ivs = _SCALES[self.scale]
        n = len(ivs)
        oct_shift, idx = divmod(degree, n)
        return _clamp_midi(self.root + 12 * oct_shift + ivs[idx])

    def _chord_notes(self, root_note: int, degree_idx: int) -> list[int]:
        if self.chord_type in _FIXED_CHORDS:
            return [
                _clamp_midi(root_note + iv) for iv in _FIXED_CHORDS[self.chord_type]
            ]
        count = (
            3
            if self.chord_type == "auto3"
            else (4 if self.chord_type == "auto4" else 5)
        )
        ivs = _SCALES[self.scale]
        if len(ivs) >= 7:
            return [self._scale_note(degree_idx + 2 * k) for k in range(count)]
        fallback = (0, 7, 12, 19, 24)
        return [_clamp_midi(root_note + fallback[k]) for k in range(count)]

    def generate(self, *, bars: int | None = None) -> list[NoteEvent]:
        """Generate a deterministic T0X1C MIDI pattern."""
        rng = np.random.default_rng(self.seed + 808)
        n_bars = self.bars if bars is None else max(1, int(bars))
        step_beats = self._DIV_BEATS[self.step_div]
        total_steps = max(1, round((n_bars * 4.0) / step_beats))
        events: list[NoteEvent] = []
        degs = _PROG_DEGREES[self.progression]

        if self.mode == "drum":
            # 4-lane GM drum pattern by style
            styles: dict[str, dict[int, tuple[int, int, int]]] = {
                "techno": {
                    36: (4, 16, 0),
                    38: (2, 16, 4),
                    42: (8, 16, 2),
                    46: (4, 16, 2),
                },
                "house": {
                    36: (4, 16, 0),
                    39: (2, 16, 4),
                    42: (4, 16, 2),
                    44: (8, 16, 0),
                },
                "breaks": {36: (5, 16, 0), 38: (3, 16, 4), 42: (11, 16, 1)},
                "sparse": {36: (3, 16, 0), 38: (2, 16, 6), 42: (5, 16, 2)},
            }
            for pitch, (h, s, rot) in styles[self.drum_style].items():
                pat = _euclid_pattern(h, s, rot)
                for st in range(total_steps):
                    if pat[st % s]:
                        if (
                            self.mutate_amount > 0.0
                            and float(rng.random()) < self.mutate_amount * 0.35
                        ):
                            continue
                        events.append(
                            NoteEvent(
                                pitch=pitch,
                                start_beat=st * step_beats,
                                duration_beats=step_beats * 0.5,
                                velocity=max(
                                    1,
                                    min(
                                        127, self.velocity + int(rng.integers(-10, 11))
                                    ),
                                ),
                                channel=9,
                            )
                        )
            return sorted(events, key=lambda e: (e.start_beat, e.pitch))

        pat = _euclid_pattern(self.hits, self.steps, self.rotate)
        accum_offset = 0
        for st in range(total_steps):
            bar_idx = int((st * step_beats) // 4.0)
            deg = degs[bar_idx % len(degs)]
            active = (
                pat[st % self.steps]
                if self.mode in ("euclid", "mono", "poly")
                else (st % 4 == 0)
            )
            if (
                self.mode == "mono"
                and not active
                and float(rng.random()) < self.density * 0.35
            ):
                active = True
            if not active:
                continue

            if self.mode == "chord":
                pitches = self._chord_notes(self._scale_note(deg), deg)
            elif self.mode == "poly":
                c_notes = self._chord_notes(self._scale_note(deg), deg)
                pitches = [c_notes[st % len(c_notes)], c_notes[(st + 1) % len(c_notes)]]
            else:
                step_deg = deg + (st % 5) + accum_offset
                if (
                    self.mutate_amount > 0.0
                    and float(rng.random()) < self.mutate_amount
                ):
                    step_deg += int(rng.integers(-2, 3))
                pitches = [self._scale_note(step_deg)]

            sub_dur = (step_beats * self.gate) / float(self.ratchet)
            for r in range(self.ratchet):
                b = st * step_beats + r * (step_beats / float(self.ratchet))
                for p in pitches:
                    events.append(
                        NoteEvent(
                            pitch=_clamp_midi(p),
                            start_beat=b,
                            duration_beats=max(0.03125, sub_dur),
                            velocity=max(1, min(127, self.velocity - 6 * r)),
                            channel=self.channel,
                        )
                    )
            if self.accumulator != 0:
                accum_offset = (accum_offset + self.accumulator) % 12

        return sorted(events, key=lambda e: (e.start_beat, e.pitch, e.channel))

    def process(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        """Apply T0X1C sequencing/harmonization to ``notes`` (or generate if empty)."""
        if not notes:
            return self.generate()
        if self.mode == "chord":
            out: list[NoteEvent] = []
            for idx, note in enumerate(notes):
                c_notes = self._chord_notes(note.pitch, idx % 7)
                for p in c_notes:
                    out.append(
                        note.model_copy(
                            update={"pitch": _clamp_midi(p)},
                            deep=True,
                        )
                    )
            return sorted(out, key=lambda e: (e.start_beat, e.pitch, e.channel))
        # Generate companion pattern aligned with input span
        max_beat = max(n.start_beat + n.duration_beats for n in notes)
        bars = max(1, math.ceil(max_beat / 4.0))
        gen = self.generate(bars=bars)
        return sorted(
            [*(n.model_copy(deep=True) for n in notes), *gen],
            key=lambda e: (e.start_beat, e.pitch, e.channel),
        )

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process(notes)


# ------------------------------------------------------------------ V0ltControl


@dataclass
class V0ltJackConfig:
    """Configuration for one of V0LT's 8 Eurorack CV/gate/clock/LFO/envelope jacks."""

    mode: str = "off"
    channel: int = 0
    voice: int = 0
    knob_a: float = 0.5
    knob_b: float = 0.5
    knob_c: float = 0.5
    switch_down: bool = False
    mute: bool = False
    lfo_shape: str = "sine"
    lfo_rate_hz: float = 1.0
    clock_div: float = 1.0

    def __post_init__(self) -> None:
        self.mode = str(self.mode).strip().lower()
        if self.mode not in V0LT_MODES:
            raise ParameterValidationError(
                f"V0ltJackConfig mode must be one of {V0LT_MODES}, got {self.mode!r}",
                code="invalid_cv_parameter",
            )
        self.lfo_shape = str(self.lfo_shape).strip().lower()
        if self.lfo_shape not in V0LT_LFO_SHAPES:
            raise ParameterValidationError(
                f"V0ltJackConfig lfo_shape must be one of {V0LT_LFO_SHAPES}, got {self.lfo_shape!r}",
                code="invalid_cv_parameter",
            )
        self.channel = max(0, min(16, int(self.channel)))
        self.voice = max(0, min(131, int(self.voice)))
        self.knob_a = float(np.clip(self.knob_a, 0.0, 1.0))
        self.knob_b = float(np.clip(self.knob_b, 0.0, 1.0))
        self.knob_c = float(np.clip(self.knob_c, 0.0, 1.0))
        self.lfo_rate_hz = max(0.01, min(40.0, float(self.lfo_rate_hz)))
        self.clock_div = max(0.0625, min(16.0, float(self.clock_div)))


@dataclass
class V0ltControl:
    """V0LT: 8-jack Eurorack CV/gate/clock/LFO/envelope generator.

    Produces calibrated voltage signals (or normalized ``-1..1`` CV arrays compatible
    with ``AquanodeModularPatch``) across 8 independent jacks. Respects V0LT's
    ``armed`` safety guard (outputs 0 V on all jacks when ``armed=False``).
    """

    jacks: list[V0ltJackConfig] = field(
        default_factory=lambda: [
            V0ltJackConfig(mode="pitch"),
            V0ltJackConfig(mode="gate"),
            V0ltJackConfig(mode="trig"),
            V0ltJackConfig(mode="velo"),
            V0ltJackConfig(mode="clock", clock_div=1.0),
            V0ltJackConfig(mode="reset"),
            V0ltJackConfig(mode="lfo", lfo_shape="sine", lfo_rate_hz=1.5),
            V0ltJackConfig(mode="env", knob_a=0.05, knob_b=0.35, knob_c=0.4),
        ]
    )
    fs_volts: float = 10.0
    root_note: int = 48
    armed: bool = True
    bpm: float = 120.0
    beats_per_bar: int = 4
    sample_rate: int = SAMPLE_RATE
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.jacks) != 8:
            raise ParameterValidationError(
                f"V0ltControl requires exactly 8 jacks, got {len(self.jacks)}",
                code="invalid_cv_parameter",
            )
        self.fs_volts = max(1.0, min(12.0, float(self.fs_volts)))
        self.root_note = _clamp_midi(self.root_note)
        self.armed = bool(self.armed)
        self.bpm = max(20.0, min(300.0, float(self.bpm)))
        self.beats_per_bar = max(1, min(16, int(self.beats_per_bar)))
        self.sample_rate = max(1, int(self.sample_rate))

    def render_jacks(
        self,
        num_samples: int,
        *,
        notes: Sequence[NoteEvent] = (),
        normalize: bool = True,
    ) -> np.ndarray:
        """Render all 8 jacks to a ``(8, num_samples)`` float32 CV array.

        When ``normalize=True`` (default, for ``AquanodeModularPatch`` compatibility),
        voltages are divided by ``fs_volts`` into ``[-1.0, 1.0]`` digital full scale.
        When ``armed=False``, all 8 jacks return ``0.0`` (V0LT SAFE mode).
        """
        n = max(0, int(num_samples))
        out = np.zeros((8, n), dtype=np.float32)
        if n == 0 or not self.armed:
            return out

        sr = float(self.sample_rate)
        t = np.arange(n, dtype=np.float64) / sr
        beats = t * (self.bpm / 60.0)
        rng = np.random.default_rng(self.seed + 909)

        # Sort notes chronologically for monophonic/voice extraction
        sorted_notes = sorted(notes, key=lambda e: (e.start_beat, e.pitch))

        for j_idx, cfg in enumerate(self.jacks):
            if cfg.mute or cfg.mode == "off":
                continue
            sig = np.zeros(n, dtype=np.float64)
            if cfg.mode == "pitch":
                for ev in sorted_notes:
                    s0 = max(0, round(ev.start_beat * (60.0 / self.bpm) * sr))
                    if s0 < n:
                        volts = float(ev.pitch - self.root_note) / 12.0
                        sig[s0:] = volts
            elif cfg.mode == "gate":
                level_v = 1.0 + 9.0 * cfg.knob_a
                for ev in sorted_notes:
                    s0 = max(0, round(ev.start_beat * (60.0 / self.bpm) * sr))
                    s1 = min(
                        n,
                        round(
                            (ev.start_beat + ev.duration_beats) * (60.0 / self.bpm) * sr
                        ),
                    )
                    if s0 < s1:
                        sig[s0:s1] = level_v
            elif cfg.mode == "trig":
                level_v = 1.0 + 9.0 * cfg.knob_a
                width_s = max(1, round((1.0 + 49.0 * cfg.knob_c) * 0.001 * sr))
                for ev in sorted_notes:
                    s0 = max(0, round(ev.start_beat * (60.0 / self.bpm) * sr))
                    s1 = min(n, s0 + width_s)
                    if s0 < s1:
                        sig[s0:s1] = level_v
            elif cfg.mode == "velo":
                range_v = 1.0 + 9.0 * cfg.knob_a
                for ev in sorted_notes:
                    s0 = max(0, round(ev.start_beat * (60.0 / self.bpm) * sr))
                    if s0 < n:
                        sig[s0:] = (float(ev.velocity) / 127.0) * range_v
            elif cfg.mode == "mod":
                range_v = 1.0 + 9.0 * cfg.knob_a
                sig[:] = cfg.knob_b * range_v
            elif cfg.mode == "clock":
                phase = np.remainder(beats * cfg.clock_div, 1.0)
                sig = np.where(phase < 0.25, 5.0, 0.0)
            elif cfg.mode == "reset":
                pulse_s = max(1, min(n, round(0.01 * sr)))
                sig[:pulse_s] = 5.0
            elif cfg.mode == "lfo":
                amp_v = 1.0 + 4.0 * cfg.knob_a
                ph = np.remainder(t * cfg.lfo_rate_hz, 1.0)
                if cfg.lfo_shape == "tri":
                    w = 1.0 - 4.0 * np.abs(ph - 0.5)
                elif cfg.lfo_shape == "ramp":
                    w = 2.0 * ph - 1.0
                elif cfg.lfo_shape == "saw":
                    w = 1.0 - 2.0 * ph
                elif cfg.lfo_shape == "square":
                    w = np.where(ph < 0.5, 1.0, -1.0)
                elif cfg.lfo_shape == "sh":
                    n_steps = max(2, int(cfg.lfo_rate_hz * n / sr) + 2)
                    vals = rng.uniform(-1.0, 1.0, n_steps)
                    idx = np.clip(
                        (t * cfg.lfo_rate_hz).astype(np.int64), 0, n_steps - 1
                    )
                    w = vals[idx]
                elif cfg.lfo_shape == "drift":
                    w = 0.6 * np.sin(2.0 * np.pi * cfg.lfo_rate_hz * t) + 0.4 * np.sin(
                        2.0 * np.pi * (cfg.lfo_rate_hz * 0.37) * t + 1.3
                    )
                else:
                    w = np.sin(2.0 * np.pi * cfg.lfo_rate_hz * t)
                sig = w * amp_v
            elif cfg.mode == "env":
                att_s = max(1, round((0.002 + 0.5 * cfg.knob_a) * sr))
                dec_s = max(1, round((0.02 + 1.5 * cfg.knob_b) * sr))
                sus = cfg.knob_c
                triggers = (
                    [
                        max(0, round(ev.start_beat * (60.0 / self.bpm) * sr))
                        for ev in sorted_notes
                    ]
                    if sorted_notes
                    else [0]
                )
                for s0 in triggers:
                    if s0 >= n:
                        continue
                    a_end = min(n, s0 + att_s)
                    if a_end > s0:
                        sig[s0:a_end] = np.maximum(
                            sig[s0:a_end], np.linspace(0.0, 5.0, a_end - s0)
                        )
                    d_end = min(n, a_end + dec_s)
                    if d_end > a_end:
                        sig[a_end:d_end] = np.maximum(
                            sig[a_end:d_end], np.linspace(5.0, 5.0 * sus, d_end - a_end)
                        )

            out[j_idx] = (sig / self.fs_volts if normalize else sig).astype(np.float32)

        return np.ascontiguousarray(out, dtype=np.float32)

    def generate(
        self,
        num_samples: int,
        *,
        jack: int = 6,
        notes: Sequence[NoteEvent] = (),
        start_sample: int = 0,
    ) -> np.ndarray:
        """Evaluate a single CV jack (0..7) as a 1D float32 array for ``AquanodeModularPatch``."""
        del start_sample
        j = int(jack)
        if j < 0 or j >= 8:
            raise ParameterValidationError(
                f"jack must be in [0, 7], got {jack!r}",
                code="invalid_cv_parameter",
            )
        return self.render_jacks(num_samples, notes=notes, normalize=True)[j]
