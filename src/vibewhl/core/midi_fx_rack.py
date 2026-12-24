"""MidiFXRack (parallel zone routing + 8 macros), MPE processors, and chord-aware session players (E8)."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core._hooks import get_midi_fx_factory
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent


def _default_midi_fx_chain() -> Any:
    return get_midi_fx_factory()()


@dataclass
class MidiFXRackChain:
    """Single parallel branch inside a :class:`MidiFXRack` with key/velocity/selector zone filtering."""

    name: str
    midi_fx: Any = field(default_factory=_default_midi_fx_chain)
    low_note: int = 0
    high_note: int = 127
    low_vel: int = 1
    high_vel: int = 127
    selector_min: float = 0.0
    selector_max: float = 127.0
    enabled: bool = True

    def matches_selector(self, selector: float) -> bool:
        return self.selector_min <= float(selector) <= self.selector_max

    def filter_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return [
            n
            for n in notes
            if self.low_note <= int(n.pitch) <= self.high_note
            and self.low_vel <= int(n.velocity) <= self.high_vel
        ]


@dataclass(frozen=True)
class MidiMacroMapping:
    """Maps a macro knob (0..7) normalized value [0, 1] to a chain stage parameter range."""

    macro_index: int
    chain_name: str
    stage: int | str
    param: str
    min_value: float
    max_value: float


class MidiFXRack:
    """Parallel MIDI FX rack with key/velocity/chain-selector zones and 8 macro knobs."""

    NUM_MACROS = 8

    def __init__(
        self,
        chains: Sequence[MidiFXRackChain] | None = None,
        *,
        name: str = "midi_fx_rack",
        chain_selector: float = 0.0,
        macros: Sequence[float] | None = None,
        seed: int = 0,
    ) -> None:
        self.name = str(name)
        self.chains: list[MidiFXRackChain] = list(chains or [])
        self.chain_selector = float(chain_selector)
        self.seed = int(seed)
        self.macros: list[float] = [0.0] * self.NUM_MACROS
        if macros is not None:
            for i, v in enumerate(macros[: self.NUM_MACROS]):
                self.macros[i] = float(np.clip(float(v), 0.0, 1.0))
        self.macro_mappings: list[MidiMacroMapping] = []

    def add_chain(
        self,
        name: str,
        midi_fx: Any = None,
        *,
        low_note: int = 0,
        high_note: int = 127,
        low_vel: int = 1,
        high_vel: int = 127,
        selector_min: float = 0.0,
        selector_max: float = 127.0,
        enabled: bool = True,
    ) -> MidiFXRack:
        self.chains.append(
            MidiFXRackChain(
                name=str(name),
                midi_fx=midi_fx if midi_fx is not None else _default_midi_fx_chain(),
                low_note=int(low_note),
                high_note=int(high_note),
                low_vel=int(low_vel),
                high_vel=int(high_vel),
                selector_min=float(selector_min),
                selector_max=float(selector_max),
                enabled=bool(enabled),
            )
        )
        return self

    def map_macro(
        self,
        macro_index: int,
        chain_name: str,
        stage: int | str,
        param: str,
        min_value: float,
        max_value: float,
    ) -> MidiFXRack:
        idx = int(macro_index)
        if idx < 0 or idx >= self.NUM_MACROS:
            raise ParameterValidationError(
                f"MidiFXRack macro_index must be in 0..{self.NUM_MACROS - 1}, got {macro_index}"
            )
        self.macro_mappings.append(
            MidiMacroMapping(
                macro_index=idx,
                chain_name=str(chain_name),
                stage=stage,
                param=str(param),
                min_value=float(min_value),
                max_value=float(max_value),
            )
        )
        return self

    def set_macro(self, macro_index: int, value: float) -> MidiFXRack:
        idx = int(macro_index)
        if idx < 0 or idx >= self.NUM_MACROS:
            raise ParameterValidationError(
                f"MidiFXRack macro_index must be in 0..{self.NUM_MACROS - 1}, got {macro_index}"
            )
        self.macros[idx] = float(np.clip(float(value), 0.0, 1.0))
        return self

    def clone(self) -> MidiFXRack:
        return copy.deepcopy(self)

    def _apply_macros_to_chain(self, chain: MidiFXRackChain) -> Any:
        cloned = chain.midi_fx.clone()
        for m in self.macro_mappings:
            if m.chain_name != chain.name:
                continue
            val = m.min_value + self.macros[m.macro_index] * (m.max_value - m.min_value)
            stages = cloned.stages
            target_idx: int | None = None
            if isinstance(m.stage, int):
                if 0 <= m.stage < len(stages):
                    target_idx = m.stage
            else:
                for i, st in enumerate(stages):
                    if st.name == m.stage or st.method_name == m.stage:
                        target_idx = i
                        break
            if target_idx is not None:
                stages[target_idx].params[m.param] = val
        return cloned

    def process(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
        key_resolver: Callable[[float], Any] | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        eff_seed = self.seed if seed is None else int(seed)
        out_notes: list[NoteEvent] = []
        out_cc: list[CCEvent] = []
        out_bends: list[PitchBendEvent] = []
        for idx, chain in enumerate(self.chains):
            if not chain.enabled or not chain.matches_selector(self.chain_selector):
                continue
            branch_in = chain.filter_notes(notes)
            eff_fx = self._apply_macros_to_chain(chain)
            bn, bcc, bb = eff_fx.process(
                branch_in,
                cc_events,
                pitch_bends,
                seed=eff_seed + idx * 97,
                key_resolver=key_resolver,
            )
            out_notes.extend(bn)
            out_cc.extend(bcc)
            out_bends.extend(bb)
        out_notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        out_cc.sort(key=lambda e: (e.beat, e.channel, e.controller))
        out_bends.sort(key=lambda e: (e.beat, e.channel))
        return out_notes, out_cc, out_bends

    def inspect(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "chain_selector": self.chain_selector,
            "macros": list(self.macros),
            "chains": [
                {
                    "name": c.name,
                    "enabled": c.enabled,
                    "low_note": c.low_note,
                    "high_note": c.high_note,
                    "low_vel": c.low_vel,
                    "high_vel": c.high_vel,
                    "stages": len(c.midi_fx),
                }
                for c in self.chains
            ],
        }


# ------------------------------------------------------------------ MPE Expression Processors


def apply_mpe_expression(
    notes: Sequence[NoteEvent],
    *,
    pitch_bend_scale: float = 1.0,
    pitch_bend_offset: float = 0.0,
    timbre_scale: float = 1.0,
    timbre_offset: float = 0.0,
    pressure_scale: float = 1.0,
    pressure_offset: float = 0.0,
    pan_spread: float = 0.0,
    assign_mpe_channels: bool = False,
) -> list[NoteEvent]:
    """Scale/offset per-note MPE expression fields and optionally round-robin MPE member channels (2..15)."""
    out: list[NoteEvent] = []
    pb_scale = float(pitch_bend_scale)
    pb_off_cents = float(pitch_bend_offset) * 100.0
    t_scale = float(timbre_scale)
    t_off = float(timbre_offset)
    p_scale = float(pressure_scale)
    p_off = float(pressure_offset)
    for idx, n in enumerate(notes):
        base = n.expression if n.expression is not None else NoteExpression()
        new_pitch = [
            (float(t), round(float(v) * pb_scale + pb_off_cents, 4))
            for t, v in base.pitch
        ]
        if not new_pitch and abs(pb_off_cents) > 1e-6:
            new_pitch = [(0.0, round(pb_off_cents, 4))]
        new_timbre = [
            (float(t), round(float(np.clip(float(v) * t_scale + t_off, 0.0, 1.0)), 5))
            for t, v in base.timbre
        ]
        if not new_timbre and abs(t_off) > 1e-6:
            new_timbre = [(0.0, round(float(np.clip(t_off, 0.0, 1.0)), 5))]
        new_pressure = [
            (float(t), round(float(np.clip(float(v) * p_scale + p_off, 0.0, 1.0)), 5))
            for t, v in base.pressure
        ]
        if not new_pressure and abs(p_off) > 1e-6:
            new_pressure = [(0.0, round(float(np.clip(p_off, 0.0, 1.0)), 5))]

        fine_cents = float(
            np.clip(
                float(n.fine_pitch_cents) * pb_scale + pb_off_cents, -2400.0, 2400.0
            )
        )
        pan_val = float(n.pan)
        if abs(float(pan_spread)) > 1e-9:
            norm_p = ((int(n.pitch) - 60) / 24.0) * float(pan_spread)
            pan_val = float(np.clip(pan_val + norm_p, -1.0, 1.0))
        new_expr = NoteExpression(
            pitch=new_pitch,
            timbre=new_timbre,
            pressure=new_pressure,
        )
        ch = (1 + (idx % 14)) if assign_mpe_channels else int(n.channel)
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "expression": new_expr,
                    "fine_pitch_cents": round(fine_cents, 4),
                    "pan": round(pan_val, 5),
                    "channel": ch,
                },
            )
        )
    return out


# ------------------------------------------------------------------ Chord/Section-Aware Session Players


def _section_intensity(sections_lane: Any | None, beat: float) -> float:
    """Return a [0.4, 1.2] musical intensity multiplier derived from section name."""
    if sections_lane is None:
        return 1.0
    sec = None
    if hasattr(sections_lane, "section_at"):
        sec = sections_lane.section_at(beat)
    elif hasattr(sections_lane, "sections"):
        for s in sections_lane.sections:
            if float(s.start_beat) <= beat < float(s.end_beat):
                sec = s
                break
    if sec is None:
        return 1.0
    nm = str(getattr(sec, "name", "")).lower()
    if any(k in nm for k in ("chorus", "drop", "climax", "hook")):
        return 1.15
    if any(k in nm for k in ("intro", "outro", "break", "ambient")):
        return 0.65
    if "bridge" in nm or "pre" in nm:
        return 0.9
    return 1.0


def session_bass_player(
    chord_lane: Any,
    *,
    sections_lane: Any | None = None,
    bars: int = 4,
    beats_per_bar: int = 4,
    style: str = "driving",
    octave: int = 2,
    velocity: int = 96,
    seed: int = 0,
) -> list[NoteEvent]:
    """Generate a chord- and section-aware bassline from ``chord_lane``."""
    rng = np.random.default_rng(int(seed))
    total_beats = float(bars) * float(beats_per_bar)
    step = 0.5 if style in ("driving", "octaves", "walking") else 1.0
    notes: list[NoteEvent] = []
    b = 0.0
    idx = 0
    while b < total_beats - 1e-6:
        chord = (
            chord_lane.chord_at(b)
            if chord_lane is not None and hasattr(chord_lane, "chord_at")
            else None
        )
        if chord is not None and hasattr(chord, "midi_notes"):
            pcs = [int(p) % 12 for p in chord.midi_notes(octave=octave)]
            root = (octave + 1) * 12 + (pcs[0] if pcs else 0)
            fifth = root + 7
        else:
            root = (octave + 1) * 12
            fifth = root + 7
        intens = _section_intensity(sections_lane, b)
        pitch = root
        if style == "octaves" and idx % 2 == 1:
            pitch = root + 12
        elif style == "walking" and idx % 4 == 2:
            pitch = fifth
        elif style == "walking" and idx % 4 == 3:
            pitch = root + (2 if rng.random() > 0.5 else -1)
        vel = int(
            np.clip(round(velocity * intens * (1.05 if idx % 4 == 0 else 0.9)), 20, 127)
        )
        notes.append(
            NoteEvent(
                pitch=max(24, min(60, int(pitch))),
                start_beat=round(b, 6),
                duration_beats=round(step * 0.85, 6),
                velocity=vel,
            )
        )
        b += step
        idx += 1
    return notes


def session_keyboard_player(
    chord_lane: Any,
    *,
    sections_lane: Any | None = None,
    bars: int = 4,
    beats_per_bar: int = 4,
    style: str = "comp",
    octave: int = 4,
    velocity: int = 84,
    seed: int = 0,
) -> list[NoteEvent]:
    """Generate chord voicings / rhythmic comping from ``chord_lane`` and optional ``sections_lane``."""
    total_beats = float(bars) * float(beats_per_bar)
    notes: list[NoteEvent] = []
    step = 2.0 if style == "pad" else (1.0 if style == "comp" else 0.5)
    b = 0.0
    idx = 0
    while b < total_beats - 1e-6:
        chord = (
            chord_lane.chord_at(b)
            if chord_lane is not None and hasattr(chord_lane, "chord_at")
            else None
        )
        if chord is not None and hasattr(chord, "midi_notes"):
            pitches = [int(p) for p in chord.midi_notes(octave=octave)]
        else:
            pitches = [60, 64, 67]
        intens = _section_intensity(sections_lane, b)
        if style == "arp":
            p = pitches[idx % len(pitches)]
            vel = int(np.clip(round(velocity * intens), 20, 127))
            notes.append(
                NoteEvent(
                    pitch=max(36, min(96, p)),
                    start_beat=round(b, 6),
                    duration_beats=round(step * 0.9, 6),
                    velocity=vel,
                )
            )
        else:
            vel = int(np.clip(round(velocity * intens), 20, 127))
            for k, p in enumerate(pitches):
                notes.append(
                    NoteEvent(
                        pitch=max(36, min(96, p)),
                        start_beat=round(b + k * 0.01, 6),
                        duration_beats=round(step * 0.92, 6),
                        velocity=vel,
                    )
                )
        b += step
        idx += 1
    return notes


def session_drummer_player(
    *,
    sections_lane: Any | None = None,
    bars: int = 4,
    beats_per_bar: int = 4,
    style: str = "pop",
    velocity: int = 104,
    seed: int = 0,
) -> list[NoteEvent]:
    """Generate a section-aware drum groove (kick=36, snare=38, hat=42, crash=49)."""
    total_beats = float(bars) * float(beats_per_bar)
    notes: list[NoteEvent] = []
    for bar in range(int(bars)):
        bar_start = float(bar * beats_per_bar)
        intens = _section_intensity(sections_lane, bar_start)
        if bar == 0 or intens > 1.05:
            notes.append(
                NoteEvent(
                    pitch=49,
                    start_beat=bar_start,
                    duration_beats=0.5,
                    velocity=int(np.clip(round(velocity * 0.9), 30, 127)),
                )
            )
        # Kick & snare
        for beat_in_bar in range(int(beats_per_bar)):
            b = bar_start + float(beat_in_bar)
            if b >= total_beats:
                break
            if (
                style == "four_on_floor"
                or beat_in_bar == 0
                or (beat_in_bar == 2 and style == "pop")
            ):
                notes.append(
                    NoteEvent(
                        pitch=36,
                        start_beat=b,
                        duration_beats=0.25,
                        velocity=int(np.clip(round(velocity * intens), 30, 127)),
                    )
                )
            if beat_in_bar in (1, 3):
                notes.append(
                    NoteEvent(
                        pitch=38,
                        start_beat=b,
                        duration_beats=0.25,
                        velocity=int(np.clip(round(velocity * 0.95 * intens), 30, 127)),
                    )
                )
        # Hi-hats
        hat_step = 0.25 if (style == "trap" or intens > 1.05) else 0.5
        hb = bar_start
        h_idx = 0
        while hb < min(total_beats, bar_start + beats_per_bar) - 1e-6:
            h_vel = int(
                np.clip(
                    round(velocity * (0.78 if h_idx % 2 == 0 else 0.58) * intens),
                    20,
                    127,
                )
            )
            notes.append(
                NoteEvent(
                    pitch=42,
                    start_beat=round(hb, 6),
                    duration_beats=0.15,
                    velocity=h_vel,
                )
            )
            hb += hat_step
            h_idx += 1
    notes.sort(key=lambda e: (e.start_beat, e.pitch))
    return notes


__all__ = [
    "MidiFXRack",
    "MidiFXRackChain",
    "MidiMacroMapping",
    "apply_mpe_expression",
    "session_bass_player",
    "session_drummer_player",
    "session_keyboard_player",
]
