"""Arrangement-aware SessionPlayer accompaniment generators (Bass, Keyboard, Guitar, Drummer).

Layer 1 (`vibewhl.core`) deterministic accompaniment generators driven by
:class:`ArrangementContext` (``ChordLane`` + :class:`SectionProfile` dynamics).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.pattern import Pattern


@dataclass(frozen=True)
class SectionProfile:
    """Arrangement section dynamics profile controlling player energy, density, and fills."""

    name: str
    start_beat: float
    duration_beats: float
    energy: float = 0.7
    density: float = 0.6
    complexity: float = 0.5
    fill_at_end: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.start_beat)) or float(self.start_beat) < 0.0:
            raise ParameterValidationError(
                f"SectionProfile.start_beat must be finite and >= 0, got {self.start_beat}",
                parameter="start_beat",
                value=self.start_beat,
            )
        if (
            not math.isfinite(float(self.duration_beats))
            or float(self.duration_beats) <= 0.0
        ):
            raise ParameterValidationError(
                f"SectionProfile.duration_beats must be finite and > 0, got {self.duration_beats}",
                parameter="duration_beats",
                value=self.duration_beats,
            )
        for _fname in ("energy", "density", "complexity"):
            _fval = float(getattr(self, _fname))
            if not math.isfinite(_fval):
                raise ParameterValidationError(
                    f"SectionProfile.{_fname} must be finite, got {_fval}",
                    parameter=_fname,
                    value=_fval,
                )
        object.__setattr__(self, "energy", float(np.clip(self.energy, 0.0, 1.0)))
        object.__setattr__(self, "density", float(np.clip(self.density, 0.0, 1.0)))
        object.__setattr__(
            self, "complexity", float(np.clip(self.complexity, 0.0, 1.0))
        )

    @property
    def end_beat(self) -> float:
        return float(self.start_beat + self.duration_beats)


_DEFAULT_SECTION_PRESETS: dict[str, tuple[float, float, float]] = {
    "intro": (0.4, 0.4, 0.3),
    "verse": (0.6, 0.55, 0.45),
    "pre_chorus": (0.78, 0.72, 0.6),
    "chorus": (0.92, 0.85, 0.7),
    "drop": (0.98, 0.9, 0.75),
    "bridge": (0.65, 0.6, 0.65),
    "breakdown": (0.35, 0.3, 0.35),
    "outro": (0.42, 0.38, 0.3),
}


@dataclass
class ArrangementContext:
    """Shared harmonic and structural context consumed by :class:`SessionPlayer` subclasses."""

    chord_lane: Any | None = None
    sections: list[SectionProfile] = field(default_factory=list)
    tempo_bpm: float = 120.0
    beats_per_bar: float = 4.0
    total_beats: float | None = None
    groove_swing: float = 0.0
    key_root: int = 60  # MIDI C4
    scale_intervals: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.tempo_bpm)) or float(self.tempo_bpm) <= 0.0:
            raise ParameterValidationError(
                f"ArrangementContext.tempo_bpm must be finite and > 0, got {self.tempo_bpm}",
                parameter="tempo_bpm",
                value=self.tempo_bpm,
            )
        if (
            not math.isfinite(float(self.beats_per_bar))
            or float(self.beats_per_bar) <= 0.0
        ):
            raise ParameterValidationError(
                f"ArrangementContext.beats_per_bar must be finite and > 0, got {self.beats_per_bar}",
                parameter="beats_per_bar",
                value=self.beats_per_bar,
            )
        if self.total_beats is not None and (
            not math.isfinite(float(self.total_beats)) or float(self.total_beats) <= 0.0
        ):
            raise ParameterValidationError(
                f"ArrangementContext.total_beats must be finite and > 0, got {self.total_beats}",
                parameter="total_beats",
                value=self.total_beats,
            )
        if not math.isfinite(float(self.groove_swing)) or not (
            0.0 <= float(self.groove_swing) <= 1.0
        ):
            raise ParameterValidationError(
                f"ArrangementContext.groove_swing must be finite and in [0, 1], got {self.groove_swing}",
                parameter="groove_swing",
                value=self.groove_swing,
            )
        if not (0 <= int(self.key_root) <= 127):
            raise ParameterValidationError(
                f"ArrangementContext.key_root must be in 0..127, got {self.key_root}",
                parameter="key_root",
                value=self.key_root,
                valid_range="0..127",
            )

    @classmethod
    def from_playlist(
        cls,
        playlist: Any,
        *,
        tempo_bpm: float = 120.0,
        beats_per_bar: float = 4.0,
        total_beats: float | None = None,
        groove_swing: float = 0.0,
        key_root: int = 60,
        scale_intervals: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11),
    ) -> ArrangementContext:
        """Build an :class:`ArrangementContext` from a :class:`Playlist`'s chord lane and sections."""
        chord_lane = getattr(playlist, "chord_lane", None)
        raw_sections = getattr(playlist, "sections", None) or []
        profiles: list[SectionProfile] = []
        for sec in raw_sections:
            if isinstance(sec, SectionProfile):
                profiles.append(sec)
            else:
                sname = str(getattr(sec, "name", "section"))
                sb = float(getattr(sec, "start_beat", 0.0))
                dur = float(getattr(sec, "duration_beats", 0.0))
                if dur <= 0.0:
                    eb = float(getattr(sec, "end_beat", sb + beats_per_bar * 4.0))
                    dur = max(beats_per_bar, eb - sb)
                preset = _DEFAULT_SECTION_PRESETS.get(
                    sname.strip().lower(), (0.7, 0.6, 0.5)
                )
                profiles.append(
                    SectionProfile(
                        name=sname,
                        start_beat=sb,
                        duration_beats=dur,
                        energy=preset[0],
                        density=preset[1],
                        complexity=preset[2],
                    )
                )
        eff_total = total_beats
        if eff_total is None:
            candidates: list[float] = []
            if profiles:
                candidates.append(max(s.end_beat for s in profiles))
            if chord_lane is not None:
                blocks = getattr(chord_lane, "blocks", None) or []
                if blocks:
                    candidates.append(
                        max(
                            float(b.start_beat) + float(b.duration_beats)
                            for b in blocks
                        )
                    )
            pl_end = getattr(playlist, "end_beat", 0.0)
            if isinstance(pl_end, (int, float)) and pl_end > 0.0:
                candidates.append(float(pl_end))
            eff_total = max(candidates) if candidates else beats_per_bar * 4.0
        return cls(
            chord_lane=chord_lane,
            sections=profiles,
            tempo_bpm=float(tempo_bpm),
            beats_per_bar=float(beats_per_bar),
            total_beats=float(eff_total),
            groove_swing=float(groove_swing),
            key_root=int(key_root),
            scale_intervals=tuple(int(i) for i in scale_intervals),
        )

    def effective_total_beats(self) -> float:
        if self.total_beats is not None and self.total_beats > 0.0:
            return float(self.total_beats)
        candidates: list[float] = []
        if self.sections:
            candidates.append(max(s.end_beat for s in self.sections))
        if self.chord_lane is not None:
            blocks = getattr(self.chord_lane, "blocks", None) or []
            if blocks:
                candidates.append(
                    max(float(b.start_beat) + float(b.duration_beats) for b in blocks)
                )
        return max(candidates) if candidates else float(self.beats_per_bar * 4.0)

    def section_at(self, beat: float) -> SectionProfile:
        b = float(beat)
        for sec in self.sections:
            if sec.start_beat <= b < sec.end_beat:
                return sec
        return SectionProfile(
            name="default",
            start_beat=0.0,
            duration_beats=max(self.beats_per_bar, self.effective_total_beats()),
            energy=0.7,
            density=0.6,
            complexity=0.5,
            fill_at_end=False,
        )

    def chord_pitches_at(self, beat: float, *, base_octave: int = 4) -> list[int]:
        """Return sorted MIDI pitches for the active chord at ``beat``."""
        if self.chord_lane is not None and hasattr(self.chord_lane, "chord_at"):
            chord = self.chord_lane.chord_at(float(beat))
            if chord is not None:
                if hasattr(chord, "midi_notes"):
                    return sorted(int(p) for p in chord.midi_notes(octave=base_octave))
                if hasattr(chord, "pitches"):
                    raw = [int(p) for p in chord.pitches]
                    if raw:
                        shift = (base_octave - (raw[0] // 12 - 1)) * 12
                        return sorted(int(np.clip(p + shift, 24, 108)) for p in raw)
                if hasattr(chord, "root_pc") and hasattr(chord, "intervals"):
                    r_pc = int(chord.root_pc) % 12
                    base = (base_octave + 1) * 12 + r_pc
                    return sorted(
                        int(np.clip(base + int(iv), 24, 108)) for iv in chord.intervals
                    )
                if hasattr(chord, "root") and hasattr(chord, "intervals"):
                    r_pc = int(chord.root) % 12
                    base = (base_octave + 1) * 12 + r_pc
                    return sorted(
                        int(np.clip(base + int(iv), 24, 108)) for iv in chord.intervals
                    )
        # Fallback: tonic triad from key_root + scale_intervals
        root_pc = int(self.key_root) % 12
        base = (base_octave + 1) * 12 + root_pc
        ivs = self.scale_intervals or (0, 2, 4, 5, 7, 9, 11)
        triad = [ivs[0], ivs[2 % len(ivs)], ivs[4 % len(ivs)]]
        return [int(np.clip(base + iv, 24, 108)) for iv in triad]


@dataclass
class SessionPlayer:
    """Base class for deterministic, arrangement-aware accompaniment generators."""

    style: str = "pop"
    complexity: float = 0.5
    intensity: float = 0.7
    swing: float = 0.0
    humanize: float = 0.0
    seed: int = 42
    channel: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        self.style = str(self.style).strip().lower() or "pop"
        self.complexity = float(np.clip(self.complexity, 0.0, 1.0))
        self.intensity = float(np.clip(self.intensity, 0.0, 1.0))
        self.swing = float(np.clip(self.swing, 0.0, 0.5))
        self.humanize = float(np.clip(self.humanize, 0.0, 1.0))
        self.seed = int(self.seed)
        self.channel = int(np.clip(self.channel, 0, 15))

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def _apply_swing_and_humanize(
        self,
        beat: float,
        context: ArrangementContext,
        rng: np.random.Generator,
    ) -> float:
        sw = max(self.swing, context.groove_swing)
        out = float(beat)
        if sw > 1e-6:
            frac = out % 1.0
            if abs(frac - 0.5) < 0.06:
                out += sw * 0.25
        if self.humanize > 1e-6:
            out += float(rng.uniform(-0.025, 0.025)) * self.humanize
        return max(0.0, out)

    def _velocity(
        self,
        base: int,
        section: SectionProfile,
        rng: np.random.Generator,
    ) -> int:
        scale = 0.55 + 0.45 * (0.5 * self.intensity + 0.5 * section.energy)
        v = float(base) * scale
        if self.humanize > 1e-6:
            v += float(rng.uniform(-10.0, 10.0)) * self.humanize
        return int(np.clip(round(v), 15, 127))

    def generate(
        self,
        context: ArrangementContext,
        *,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
    ) -> Pattern:
        """Generate a :class:`Pattern` for the given :class:`ArrangementContext`."""
        raise NotImplementedError


@dataclass
class BassPlayer(SessionPlayer):
    """Arrangement-aware electric/synth bass accompaniment generator."""

    octave: int = 2
    follow_kick: bool = True

    def generate(
        self,
        context: ArrangementContext,
        *,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
    ) -> Pattern:
        rng = self._rng()
        total = (
            float(duration_beats)
            if duration_beats is not None
            else context.effective_total_beats()
        )
        bpb = max(1.0, float(context.beats_per_bar))
        pat = Pattern()
        n_bars = max(1, math.ceil(total / bpb))

        for bar in range(n_bars):
            bar_start = float(start_beat) + bar * bpb
            if bar_start - start_beat >= total - 1e-6:
                break
            sec = context.section_at(bar_start)
            eff_comp = 0.5 * self.complexity + 0.5 * sec.complexity
            chord = context.chord_pitches_at(bar_start, base_octave=self.octave)
            root = chord[0]
            fifth = root + 7
            octave_up = min(60, root + 12)
            next_chord = context.chord_pitches_at(
                bar_start + bpb, base_octave=self.octave
            )
            next_root = next_chord[0]

            if self.style in ("house", "edm"):
                step = 0.5
                steps = round(bpb / step)
                for s in range(steps):
                    pos = bar_start + s * step
                    if pos - start_beat >= total:
                        break
                    is_off = (s % 2) == 1
                    if not is_off and eff_comp < 0.35:
                        continue
                    pitch = (
                        octave_up
                        if (is_off and eff_comp > 0.55 and s % 4 == 3)
                        else root
                    )
                    pat.add_note(
                        pitch,
                        self._apply_swing_and_humanize(pos, context, rng),
                        0.42,
                        self._velocity(104 if is_off else 88, sec, rng),
                        channel=self.channel,
                    )
            elif self.style in ("funk", "disco"):
                grid = [0.0, 0.75, 1.5, 2.0, 2.75, 3.5]
                for idx, off in enumerate(grid):
                    if off >= bpb or (bar_start + off) - start_beat >= total:
                        continue
                    if idx % 2 == 1 and sec.density < 0.4:
                        continue
                    p = (
                        octave_up
                        if idx in (2, 5) and eff_comp > 0.45
                        else (fifth if idx == 4 else root)
                    )
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(bar_start + off, context, rng),
                        0.35,
                        self._velocity(108 if idx in (0, 3) else 90, sec, rng),
                        channel=self.channel,
                    )
            elif self.style in ("jazz", "walking"):
                walk = [
                    root,
                    chord[1] if len(chord) > 1 else root + 4,
                    fifth,
                    next_root - 1,
                ]
                for beat_i in range(int(bpb)):
                    pos = bar_start + beat_i
                    if pos - start_beat >= total:
                        break
                    p = walk[beat_i % len(walk)]
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(pos, context, rng),
                        0.92,
                        self._velocity(96 if beat_i % 2 == 0 else 86, sec, rng),
                        channel=self.channel,
                    )
            else:
                # Pop / Rock / Sub default: root-driven 8th or quarter grooves + passing tone
                step = 0.5 if (sec.energy >= 0.65 or eff_comp >= 0.6) else 1.0
                steps = round(bpb / step)
                for s in range(steps):
                    pos = bar_start + s * step
                    if pos - start_beat >= total:
                        break
                    if s == steps - 1 and eff_comp >= 0.45 and next_root != root:
                        p = next_root - 1 if next_root > root else next_root + 1
                    elif s == steps // 2 and eff_comp >= 0.35:
                        p = fifth
                    else:
                        p = root
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(pos, context, rng),
                        step * 0.88,
                        self._velocity(106 if s == 0 else 90, sec, rng),
                        channel=self.channel,
                    )
        return pat


def _voice_lead(
    prev_voicing: Sequence[int] | None, target_chord: Sequence[int]
) -> list[int]:
    """Invert ``target_chord`` to minimize L1 voice movement from ``prev_voicing``."""
    if not target_chord:
        return []
    if not prev_voicing:
        return sorted(int(p) for p in target_chord)
    prev_center = float(np.mean(prev_voicing))
    voiced: list[int] = []
    for p in target_chord:
        pc = int(p) % 12
        best = p
        best_dist = 999.0
        for oct_base in range(36, 96, 12):
            cand = oct_base + pc
            d = abs(cand - prev_center)
            if d < best_dist:
                best_dist = d
                best = cand
        voiced.append(best)
    return sorted(set(voiced))


@dataclass
class KeyboardPlayer(SessionPlayer):
    """Arrangement-aware piano/keys/pad accompaniment generator with voice leading."""

    octave: int = 4

    def generate(
        self,
        context: ArrangementContext,
        *,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
    ) -> Pattern:
        rng = self._rng()
        total = (
            float(duration_beats)
            if duration_beats is not None
            else context.effective_total_beats()
        )
        bpb = max(1.0, float(context.beats_per_bar))
        pat = Pattern()
        n_bars = max(1, math.ceil(total / bpb))
        prev_voicing: list[int] | None = None

        for bar in range(n_bars):
            bar_start = float(start_beat) + bar * bpb
            if bar_start - start_beat >= total - 1e-6:
                break
            sec = context.section_at(bar_start)
            raw_chord = context.chord_pitches_at(bar_start, base_octave=self.octave)
            voicing = _voice_lead(prev_voicing, raw_chord)
            prev_voicing = voicing

            if self.style == "pad":
                dur = min(bpb, total - (bar_start - start_beat))
                for p in voicing:
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(bar_start, context, rng),
                        max(0.25, dur * 0.98),
                        self._velocity(84, sec, rng),
                        channel=self.channel,
                    )
            elif self.style == "arp":
                step = 0.25 if sec.density >= 0.7 else 0.5
                steps = round(bpb / step)
                for s in range(steps):
                    pos = bar_start + s * step
                    if pos - start_beat >= total:
                        break
                    p = voicing[s % len(voicing)]
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(pos, context, rng),
                        step * 0.9,
                        self._velocity(92 if s % 4 == 0 else 78, sec, rng),
                        channel=self.channel,
                    )
            else:
                # Comping rhythm driven by section energy & style
                hits = (
                    [0.0, 1.0, 2.0, 3.0]
                    if sec.energy >= 0.7
                    else (
                        [0.0, 1.5, 2.5]
                        if self.style in ("funk", "jazz")
                        else [0.0, 2.0]
                    )
                )
                for idx, off in enumerate(hits):
                    if off >= bpb or (bar_start + off) - start_beat >= total:
                        continue
                    next_off = hits[idx + 1] if idx + 1 < len(hits) else bpb
                    dur = (
                        min(next_off - off, total - (bar_start + off - start_beat))
                        * 0.88
                    )
                    for p in voicing:
                        pat.add_note(
                            p,
                            self._apply_swing_and_humanize(
                                bar_start + off, context, rng
                            ),
                            max(0.12, dur),
                            self._velocity(96 if idx == 0 else 82, sec, rng),
                            channel=self.channel,
                        )
        return pat


@dataclass
class GuitarPlayer(SessionPlayer):
    """Arrangement-aware acoustic/electric guitar accompaniment with realistic strum micro-offsets."""

    octave: int = 3
    strum_spread_beats: float = 0.03

    def generate(
        self,
        context: ArrangementContext,
        *,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
    ) -> Pattern:
        rng = self._rng()
        total = (
            float(duration_beats)
            if duration_beats is not None
            else context.effective_total_beats()
        )
        bpb = max(1.0, float(context.beats_per_bar))
        pat = Pattern()
        n_bars = max(1, math.ceil(total / bpb))
        spread = max(0.0, float(self.strum_spread_beats))

        for bar in range(n_bars):
            bar_start = float(start_beat) + bar * bpb
            if bar_start - start_beat >= total - 1e-6:
                break
            sec = context.section_at(bar_start)
            chord = context.chord_pitches_at(bar_start, base_octave=self.octave)
            if self.style == "power":
                voicing = [chord[0], chord[0] + 7, chord[0] + 12]
            else:
                voicing = list(chord)
                if len(voicing) < 4:
                    voicing.append(voicing[0] + 12)

            if self.style == "arpeggio":
                step = 0.5
                steps = round(bpb / step)
                for s in range(steps):
                    pos = bar_start + s * step
                    if pos - start_beat >= total:
                        break
                    p = voicing[s % len(voicing)]
                    pat.add_note(
                        p,
                        self._apply_swing_and_humanize(pos, context, rng),
                        step * 1.4,
                        self._velocity(88 if s % 2 == 0 else 76, sec, rng),
                        channel=self.channel,
                    )
            else:
                # Classic D - D U - U D U strum grid
                pattern_grid: list[tuple[float, bool]] = [
                    (0.0, True),
                    (1.0, True),
                    (1.5, False),
                    (2.5, False),
                    (3.0, True),
                    (3.5, False),
                ]
                for off, is_down in pattern_grid:
                    if off >= bpb or (bar_start + off) - start_beat >= total:
                        continue
                    if not is_down and sec.density < 0.45:
                        continue
                    notes_order = voicing if is_down else list(reversed(voicing))
                    n_str = max(1, len(notes_order))
                    dur = 0.22 if self.style == "muted" else 0.46
                    for si, p in enumerate(notes_order):
                        micro = (si / max(1, n_str - 1)) * spread if n_str > 1 else 0.0
                        pat.add_note(
                            p,
                            self._apply_swing_and_humanize(
                                bar_start + off + micro, context, rng
                            ),
                            dur,
                            self._velocity(98 if is_down else 82, sec, rng),
                            channel=self.channel,
                        )
        return pat


@dataclass
class DrummerPlayer(SessionPlayer):
    """Arrangement-aware GM drum kit player with section dynamics, crashes, and automatic fills."""

    channel: int = 9  # GM percussion channel 10 (0-indexed 9)

    def generate(
        self,
        context: ArrangementContext,
        *,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
    ) -> Pattern:
        rng = self._rng()
        total = (
            float(duration_beats)
            if duration_beats is not None
            else context.effective_total_beats()
        )
        bpb = max(1.0, float(context.beats_per_bar))
        pat = Pattern()
        n_bars = max(1, math.ceil(total / bpb))
        prev_sec_name: str | None = None

        for bar in range(n_bars):
            bar_start = float(start_beat) + bar * bpb
            if bar_start - start_beat >= total - 1e-6:
                break
            sec = context.section_at(bar_start)
            is_new_section = prev_sec_name is not None and sec.name != prev_sec_name
            prev_sec_name = sec.name
            is_section_end = sec.fill_at_end and (
                (bar_start + bpb) >= sec.end_beat - 1e-4 or bar == n_bars - 1
            )

            # Crash cymbal on new section downbeats or bar 0 of high-energy sections
            if (
                is_new_section or (bar == 0 and sec.energy >= 0.75)
            ) and bar_start - start_beat < total:
                pat.add_note(
                    49,
                    self._apply_swing_and_humanize(bar_start, context, rng),
                    0.5,
                    self._velocity(108, sec, rng),
                    channel=self.channel,
                )

            # Kick & snare backbone by style
            if self.style in ("house", "edm"):
                kicks = [float(b) for b in range(int(bpb))]
                snares = [1.0, 3.0]
            elif self.style in ("hiphop", "halftime"):
                kicks = [0.0, 1.75, 2.5]
                snares = [2.0]
            elif self.style == "funk":
                kicks = [0.0, 0.75, 2.5]
                snares = [1.0, 3.0]
            else:
                kicks = [0.0, 2.5] if sec.energy >= 0.6 else [0.0, 2.0]
                snares = [1.0, 3.0]

            for k_off in kicks:
                if k_off < bpb and (bar_start + k_off) - start_beat < total:
                    pat.add_note(
                        36,
                        self._apply_swing_and_humanize(bar_start + k_off, context, rng),
                        0.25,
                        self._velocity(112 if k_off == 0.0 else 100, sec, rng),
                        channel=self.channel,
                    )
            for s_off in snares:
                if s_off < bpb and (bar_start + s_off) - start_beat < total:
                    pat.add_note(
                        38,
                        self._apply_swing_and_humanize(bar_start + s_off, context, rng),
                        0.25,
                        self._velocity(106, sec, rng),
                        channel=self.channel,
                    )

            # Hi-hat pattern scaled by section density/energy
            hat_step = 0.25 if (sec.density >= 0.78 and self.complexity >= 0.6) else 0.5
            n_hats = round(bpb / hat_step)
            for h_i in range(n_hats):
                h_off = h_i * hat_step
                if (bar_start + h_off) - start_beat >= total:
                    break
                if is_section_end and h_off >= bpb - 1.0:
                    continue
                is_open = sec.energy >= 0.8 and h_i == n_hats - 1
                pat.add_note(
                    46 if is_open else 42,
                    self._apply_swing_and_humanize(bar_start + h_off, context, rng),
                    0.2,
                    self._velocity(92 if h_i % 2 == 0 else 74, sec, rng),
                    channel=self.channel,
                )

            # Bar-end fill on section boundary
            if is_section_end and bpb >= 2.0:
                fill_pitches = (38, 50, 47, 45)
                for f_i, f_pitch in enumerate(fill_pitches):
                    f_off = bpb - 1.0 + f_i * 0.25
                    if (bar_start + f_off) - start_beat < total:
                        pat.add_note(
                            f_pitch,
                            self._apply_swing_and_humanize(
                                bar_start + f_off, context, rng
                            ),
                            0.22,
                            self._velocity(96 + f_i * 4, sec, rng),
                            channel=self.channel,
                        )
        return pat


__all__ = [
    "ArrangementContext",
    "BassPlayer",
    "DrummerPlayer",
    "GuitarPlayer",
    "KeyboardPlayer",
    "SectionProfile",
    "SessionPlayer",
]
