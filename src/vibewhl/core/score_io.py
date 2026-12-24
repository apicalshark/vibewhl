"""Pure-Python MusicXML (.musicxml, .mxl) and ABC (.abc) score import and export.

Uses only the Python standard library (``xml.etree.ElementTree``, ``zipfile``, ``re``,
``fractions``) plus existing ``vibewhl`` primitives—zero external score libraries.
"""

from __future__ import annotations

import math
import re
import stat
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_io import KeySignatureEvent, MidiData
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.theory.harmony import Key
from vibewhl.theory.meter import VALID_DENOMINATORS, MeterChange, MeterMap

__all__ = [
    "ScoreData",
    "export_abc",
    "export_lilypond",
    "export_musicxml",
    "export_score",
    "format_abc",
    "format_lilypond",
    "format_musicxml",
    "import_abc",
    "import_lilypond",
    "import_musicxml",
    "import_score",
    "parse_abc",
    "parse_lilypond",
    "parse_musicxml",
]

# Security limits for untrusted .mxl ZIP/XML archives (matching core/dawproject.py)
_MAX_MXL_MEMBERS = 2048
_MAX_MXL_ENTRY_BYTES = 16 * 1024 * 1024  # 16 MiB per archive entry
_MAX_MXL_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB cumulative uncompressed
_MAX_XML_BYTES = 16 * 1024 * 1024  # 16 MiB per XML document

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_STEP_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_PC_TO_MAJOR_FIFTHS: dict[int, int] = {
    0: 0,
    1: -5,
    2: 2,
    3: -3,
    4: 4,
    5: -1,
    6: 6,
    7: 1,
    8: -4,
    9: 3,
    10: -2,
    11: 5,
}
_PC_TO_MINOR_FIFTHS: dict[int, int] = {
    0: -3,
    1: 4,
    2: -1,
    3: -6,
    4: 1,
    5: -4,
    6: 3,
    7: -2,
    8: 5,
    9: 0,
    10: -5,
    11: 2,
}

_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")

_SHARP_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)
_FLAT_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)

_DYNAMIC_VELOCITY: dict[str, int] = {
    "ppp": 24,
    "pp": 40,
    "p": 55,
    "mp": 70,
    "mf": 85,
    "f": 100,
    "ff": 114,
    "fff": 124,
    "sfz": 118,
}

_BEAT_UNIT_QUARTERS: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
}

_SORTED_VALID_DENOMINATORS = tuple(sorted(VALID_DENOMINATORS))


@dataclass(frozen=True)
class ScoreData:
    """Structured symbolic score container bridging MusicXML/ABC and vibewhl primitives."""

    parts: dict[str, list[NoteEvent]]
    bpm: float = 120.0
    beats_per_bar: int = 4
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    key_signatures: list[tuple[float, Key]] = field(default_factory=list)
    meter_map: MeterMap | None = None
    title: str = ""
    composer: str = ""
    repeats: list[dict[str, Any]] = field(default_factory=list)
    voltas: list[dict[str, Any]] = field(default_factory=list)
    chord_symbols: list[tuple[float, str]] = field(default_factory=list)
    articulations: list[dict[str, Any]] = field(default_factory=list)
    hairpins: list[dict[str, Any]] = field(default_factory=list)
    ornaments: list[dict[str, Any]] = field(default_factory=list)
    lyrics: list[dict[str, Any]] = field(default_factory=list)

    def unroll_repeats(self) -> ScoreData:
        """Return a new ``ScoreData`` with structured ``repeats`` (and optional ``voltas``) unrolled into linear time."""
        if not self.repeats:
            return self
        sorted_reps = sorted(
            self.repeats, key=lambda r: float(r.get("start_beat", 0.0))
        )
        new_parts: dict[str, list[NoteEvent]] = {k: [] for k in self.parts}
        for part_name, notes in self.parts.items():
            out_notes: list[NoteEvent] = []
            offset = 0.0
            cursor = 0.0
            for rep in sorted_reps:
                rs = float(rep.get("start_beat", 0.0))
                re_b = float(rep.get("end_beat", rs))
                times = max(1, int(rep.get("times", 2)))
                if re_b <= rs:
                    continue
                # Emit notes before repeat
                for n in notes:
                    if cursor <= float(n.start_beat) < rs:
                        cp = n.model_copy(deep=True)
                        cp.start_beat = float(cp.start_beat) + offset
                        out_notes.append(cp)
                # Emit repeated region ``times`` times (respecting optional volta endings)
                span = re_b - rs
                seg_notes = [n for n in notes if rs <= float(n.start_beat) < re_b]
                rep_voltas = [
                    v
                    for v in self.voltas
                    if float(v.get("start_beat", -1.0)) >= rs
                    and float(v.get("end_beat", -1.0)) <= re_b + 1e-6
                ]
                for pass_idx in range(1, times + 1):
                    for n in seg_notes:
                        nb = float(n.start_beat)
                        skip = False
                        for v in rep_voltas:
                            vs = float(v["start_beat"])
                            ve = float(v["end_beat"])
                            endings = v.get("endings", (1,))
                            if vs <= nb < ve and pass_idx not in endings:
                                skip = True
                                break
                        if skip:
                            continue
                        cp = n.model_copy(deep=True)
                        cp.start_beat = nb + offset + (pass_idx - 1) * span
                        out_notes.append(cp)
                offset += (times - 1) * span
                cursor = re_b
            for n in notes:
                if float(n.start_beat) >= cursor:
                    cp = n.model_copy(deep=True)
                    cp.start_beat = float(cp.start_beat) + offset
                    out_notes.append(cp)
            out_notes.sort(key=lambda e: (e.start_beat, e.pitch))
            new_parts[part_name] = out_notes
        return ScoreData(
            parts=new_parts,
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            key_signatures=list(self.key_signatures),
            meter_map=self.meter_map,
            title=self.title,
            composer=self.composer,
            chord_symbols=list(self.chord_symbols),
            articulations=list(self.articulations),
            hairpins=list(self.hairpins),
            ornaments=list(self.ornaments),
            lyrics=list(self.lyrics),
        )

    def realize_expression(self) -> ScoreData:
        """Apply articulations (staccato/accent/tenuto/marcato) and hairpins (crescendo/diminuendo) to note velocities & durations."""
        if not self.articulations and not self.hairpins:
            return self
        new_parts: dict[str, list[NoteEvent]] = {}
        for part_name, notes in self.parts.items():
            realized: list[NoteEvent] = []
            for n in notes:
                cp = n.model_copy(deep=True)
                nb = float(cp.start_beat)
                for art in self.articulations:
                    if art.get("part") and art.get("part") != part_name:
                        continue
                    if abs(float(art.get("beat", -1.0)) - nb) < 1e-4:
                        kind = str(art.get("kind", "")).lower()
                        if kind == "staccato":
                            cp.duration_beats = max(
                                0.05, float(cp.duration_beats) * 0.5
                            )
                        elif kind == "accent":
                            cp.velocity = min(127, round(cp.velocity * 1.2))
                        elif kind == "marcato":
                            cp.velocity = min(127, round(cp.velocity * 1.25))
                            cp.duration_beats = max(
                                0.05, float(cp.duration_beats) * 0.75
                            )
                        elif kind == "tenuto":
                            cp.duration_beats = float(cp.duration_beats) * 1.0
                for hp in self.hairpins:
                    if hp.get("part") and hp.get("part") != part_name:
                        continue
                    hs = float(hp.get("start_beat", 0.0))
                    he = float(hp.get("end_beat", hs))
                    if he > hs and hs <= nb <= he:
                        t = (nb - hs) / (he - hs)
                        delta = float(hp.get("delta_velocity", 24.0))
                        kind = str(hp.get("kind", "crescendo")).lower()
                        if kind in ("diminuendo", "decrescendo"):
                            shift = -delta * t
                        else:
                            shift = delta * t
                        cp.velocity = max(1, min(127, round(cp.velocity + shift)))
                realized.append(cp)
            new_parts[part_name] = realized
        return ScoreData(
            parts=new_parts,
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            key_signatures=list(self.key_signatures),
            meter_map=self.meter_map,
            title=self.title,
            composer=self.composer,
            repeats=list(self.repeats),
            voltas=list(self.voltas),
            chord_symbols=list(self.chord_symbols),
            articulations=list(self.articulations),
            hairpins=list(self.hairpins),
            ornaments=list(self.ornaments),
            lyrics=list(self.lyrics),
        )

    def to_timeline(self) -> Timeline:
        """Build a ``Timeline`` preserving tempo marks and ``MeterMap`` changes."""
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            meter_map=self.meter_map,
        )

    def to_midi_data(self) -> MidiData:
        """Convert to ``MidiData`` with ``KeySignatureEvent``s and ``MeterMap``."""
        key_events: list[KeySignatureEvent] = []
        for beat, key in self.key_signatures:
            suffix = (
                "m" if key.mode.lower() in ("minor", "aeolian", "natural_minor") else ""
            )
            key_events.append(KeySignatureEvent(key=f"{key.tonic}{suffix}", beat=beat))
        return MidiData(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tracks={
                name: [n.model_copy(deep=True) for n in notes]
                for name, notes in self.parts.items()
            },
            tempo_points=list(self.tempo_points),
            key_signatures=key_events,
            meter_map=self.meter_map,
        )

    def to_patterns(self) -> dict[str, Pattern]:
        """Return a mapping of ``part_name -> Pattern``."""
        return {
            name: Pattern(
                notes=[n.model_copy(deep=True) for n in notes],
                name=name,
            )
            for name, notes in self.parts.items()
        }

    def to_pattern(self) -> Pattern:
        """Return a single ``Pattern`` (multi-track if the score has multiple parts)."""
        if len(self.parts) == 1:
            part_name, notes = next(iter(self.parts.items()))
            return Pattern(
                notes=[n.model_copy(deep=True) for n in notes],
                name=self.title or part_name,
            )
        return Pattern(
            notes=[],
            name=self.title,
            tracks={
                name: [n.model_copy(deep=True) for n in notes]
                for name, notes in self.parts.items()
            },
        )

    @classmethod
    def from_midi_data(
        cls,
        midi_data: MidiData,
        *,
        title: str = "",
        composer: str = "",
    ) -> ScoreData:
        """Construct ``ScoreData`` from a ``MidiData`` object."""
        keys: list[tuple[float, Key]] = []
        for ks in midi_data.key_signatures:
            keys.append((ks.beat, _parse_key_string(ks.key)))
        parts = {
            name: sorted(
                (n.model_copy(deep=True) for n in notes),
                key=lambda e: (e.start_beat, e.pitch, e.channel),
            )
            for name, notes in midi_data.tracks.items()
        }
        return cls(
            parts=parts,
            bpm=midi_data.bpm,
            beats_per_bar=midi_data.beats_per_bar,
            tempo_points=list(midi_data.tempo_points),
            key_signatures=keys,
            meter_map=midi_data.meter_map,
            title=title,
            composer=composer,
        )

    @classmethod
    def from_patterns(
        cls,
        patterns: Mapping[str, Pattern] | Pattern,
        *,
        timeline: Timeline | None = None,
        bpm: float | None = None,
        key: Key | str | None = None,
        title: str = "",
        composer: str = "",
    ) -> ScoreData:
        """Construct ``ScoreData`` from one ``Pattern`` or a dict of named ``Pattern``s."""
        parts: dict[str, list[NoteEvent]] = {}
        if isinstance(patterns, Pattern):
            if patterns.tracks:
                for tname, lane in patterns.tracks.items():
                    parts[tname] = sorted(
                        (n.model_copy(deep=True) for n in lane),
                        key=lambda e: (e.start_beat, e.pitch, e.channel),
                    )
            else:
                parts[patterns.name or "Part 1"] = patterns.sorted_notes()
        else:
            for pname, pat in patterns.items():
                parts[str(pname)] = pat.sorted_notes()

        eff_bpm = float(
            bpm
            if bpm is not None
            else (timeline.bpm if timeline is not None else 120.0)
        )
        eff_bpb = timeline.beats_per_bar if timeline is not None else 4
        tempo_pts = list(timeline.tempo_points) if timeline is not None else []
        meter_map = timeline.meter_map if timeline is not None else None
        key_sigs: list[tuple[float, Key]] = []
        if key is not None:
            key_sigs.append(
                (0.0, key if isinstance(key, Key) else _parse_key_string(key))
            )

        return cls(
            parts=parts,
            bpm=eff_bpm,
            beats_per_bar=eff_bpb,
            tempo_points=tempo_pts,
            key_signatures=key_sigs,
            meter_map=meter_map,
            title=title,
            composer=composer,
        )


def _coerce_score_data(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> ScoreData:
    if isinstance(source, ScoreData):
        eff_bpm = (
            float(bpm)
            if bpm is not None
            else (timeline.bpm if timeline is not None else source.bpm)
        )
        eff_meter = (
            timeline.meter_map
            if timeline is not None and timeline.meter_map is not None
            else source.meter_map
        )
        eff_tempo = (
            list(timeline.tempo_points)
            if timeline is not None and timeline.tempo_points
            else list(source.tempo_points)
        )
        eff_keys = list(source.key_signatures)
        if key is not None and not eff_keys:
            eff_keys.append(
                (0.0, key if isinstance(key, Key) else _parse_key_string(key))
            )
        return ScoreData(
            parts=source.parts,
            bpm=eff_bpm,
            beats_per_bar=timeline.beats_per_bar
            if timeline is not None
            else source.beats_per_bar,
            tempo_points=eff_tempo,
            key_signatures=eff_keys,
            meter_map=eff_meter,
            title=title or source.title,
            composer=composer or source.composer,
        )
    if isinstance(source, MidiData):
        sd = ScoreData.from_midi_data(source, title=title, composer=composer)
        return _coerce_score_data(sd, timeline=timeline, bpm=bpm, key=key)
    if isinstance(source, (Pattern, Mapping)):
        return ScoreData.from_patterns(
            source,
            timeline=timeline,
            bpm=bpm,
            key=key,
            title=title,
            composer=composer,
        )
    raise TypeError(
        f"Expected ScoreData, MidiData, Pattern, or Mapping[str, Pattern], got {type(source).__name__}"
    )


def _parse_key_string(text: str) -> Key:
    """Parse a key signature string like ``'C'``, ``'Am'``, ``'F# minor'``, ``'Bb major'``, ``'Ddor'``."""
    raw = text.strip()
    if not raw or raw.lower() == "none":
        return Key("C", "major")
    m = re.match(r"^([A-Ga-g])([#b]?)\s*(.*)$", raw)
    if not m:
        return Key("C", "major")
    tonic = m.group(1).upper() + m.group(2)
    rest = m.group(3).strip().lower()
    mode_map = {
        "": "major",
        "maj": "major",
        "major": "major",
        "ion": "major",
        "ionian": "major",
        "m": "minor",
        "min": "minor",
        "minor": "minor",
        "aeo": "minor",
        "aeolian": "minor",
        "dor": "dorian",
        "dorian": "dorian",
        "phr": "phrygian",
        "phrygian": "phrygian",
        "lyd": "lydian",
        "lydian": "lydian",
        "mix": "mixolydian",
        "mixolydian": "mixolydian",
        "loc": "locrian",
        "locrian": "locrian",
    }
    mode = mode_map.get(rest, "major")
    return Key(tonic=tonic, mode=mode)


_CHURCH_MODE_CANONICAL: dict[str, str] = {
    "major": "major",
    "ionian": "major",
    "dorian": "dorian",
    "phrygian": "phrygian",
    "lydian": "lydian",
    "mixolydian": "mixolydian",
    "minor": "minor",
    "aeolian": "minor",
    "natural_minor": "minor",
    "locrian": "locrian",
}

# Semitone offset of each church mode's tonic above its relative major tonic.
_CHURCH_MODE_SEMITONE_OFFSET: dict[str, int] = {
    "major": 0,
    "dorian": 2,
    "phrygian": 4,
    "lydian": 5,
    "mixolydian": 7,
    "minor": 9,
    "locrian": 11,
}

# Circle-of-fifths shift from the relative major tonic to each church mode tonic.
_CHURCH_MODE_FIFTHS_SHIFT: dict[str, int] = {
    "major": 0,
    "dorian": 2,
    "phrygian": 4,
    "lydian": -1,
    "mixolydian": 1,
    "minor": 3,
    "locrian": 5,
}

_LINE_OF_FIFTHS_TONICS: dict[int, str] = {
    -8: "Fb",
    -7: "Cb",
    -6: "Gb",
    -5: "Db",
    -4: "Ab",
    -3: "Eb",
    -2: "Bb",
    -1: "F",
    0: "C",
    1: "G",
    2: "D",
    3: "A",
    4: "E",
    5: "B",
    6: "F#",
    7: "C#",
    8: "G#",
    9: "D#",
    10: "A#",
}


def _is_diatonic_church_mode(mode: str) -> bool:
    return mode.strip().lower() in _CHURCH_MODE_CANONICAL


def _line_of_fifths_tonic(pos: int) -> str:
    while pos > 10:
        pos -= 12
    while pos < -8:
        pos += 12
    return _LINE_OF_FIFTHS_TONICS[pos]


def _key_to_fifths(key: Key) -> tuple[int, str]:
    """Convert a ``Key`` to MusicXML ``(fifths, mode)`` across all 7 church modes."""
    pc = key.tonic_pc
    mode_l = key.mode.strip().lower()
    canonical = _CHURCH_MODE_CANONICAL.get(mode_l)
    if canonical is not None:
        rel_major_pc = (pc - _CHURCH_MODE_SEMITONE_OFFSET[canonical]) % 12
        return _PC_TO_MAJOR_FIFTHS[rel_major_pc], canonical
    if "minor" in mode_l:
        return _PC_TO_MINOR_FIFTHS[pc], "minor"
    return _PC_TO_MAJOR_FIFTHS[pc], "major"


def _fifths_to_key(fifths: int, mode: str | None) -> Key:
    clamped = max(-7, min(7, int(fifths)))
    mode_l = (mode or "major").strip().lower()
    canonical = _CHURCH_MODE_CANONICAL.get(mode_l)
    if canonical is None:
        canonical = "minor" if "minor" in mode_l else "major"
    tonic = _line_of_fifths_tonic(clamped + _CHURCH_MODE_FIFTHS_SHIFT[canonical])
    return Key(tonic, canonical)


def _velocity_to_dynamic_name(velocity: int) -> str:
    """Map MIDI velocity (0..127) to the nearest standard MusicXML dynamic marking."""
    best_name = "mf"
    best_dist = 999
    for name, vel in _DYNAMIC_VELOCITY.items():
        if name == "sfz":
            continue
        dist = abs(velocity - vel)
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _audit_unsupported_note_fields(
    notes: list[NoteEvent],
    report: InterchangeReport,
    seen_issues: set[str],
    *,
    target_format: str,
) -> None:
    """Record explicit InterchangeReport issues for any NoteEvent fields not representable in target_format."""
    fmt_label = "MusicXML" if target_format == "musicxml" else "ABC"
    for n in notes:
        if target_format == "abc":
            if n.velocity != 90 and "velocity" not in seen_issues:
                seen_issues.add("velocity")
                report.add_dropped(
                    "dynamics",
                    "velocity",
                    "Per-note MIDI velocity is not encoded in ABC export.",
                )
            if n.channel != 0 and "channel" not in seen_issues:
                seen_issues.add("channel")
                report.add_dropped(
                    "channel",
                    "channel",
                    "Non-zero MIDI channel is not encoded in ABC export.",
                )
            if abs(n.fine_pitch_cents) > 1e-6 and "fine_pitch_cents" not in seen_issues:
                seen_issues.add("fine_pitch_cents")
                report.add_dropped(
                    "expression",
                    "fine_pitch_cents",
                    "Microtonal fine_pitch_cents is omitted in ABC export.",
                )
        if abs(n.pan) > 1e-6 and "pan" not in seen_issues:
            seen_issues.add("pan")
            report.add_dropped(
                "expression",
                "pan",
                f"Per-note pan is omitted in {fmt_label} export.",
            )
        if n.slide and "slide" not in seen_issues:
            seen_issues.add("slide")
            report.add_dropped(
                "expression",
                "slide",
                f"Per-note slide flag is omitted in {fmt_label} export.",
            )
        if n.porta and "porta" not in seen_issues:
            seen_issues.add("porta")
            report.add_dropped(
                "expression",
                "porta",
                f"Per-note porta flag is omitted in {fmt_label} export.",
            )
        if abs(n.chance - 1.0) > 1e-6 and "chance" not in seen_issues:
            seen_issues.add("chance")
            report.add_dropped(
                "expression",
                "chance",
                f"Per-note probability (chance) is omitted in {fmt_label} export.",
            )
        if n.velocity_range != 0 and "velocity_range" not in seen_issues:
            seen_issues.add("velocity_range")
            report.add_dropped(
                "expression",
                "velocity_range",
                f"Per-note velocity_range is omitted in {fmt_label} export.",
            )
        if abs(n.mod_x - 0.5) > 1e-6 and "mod_x" not in seen_issues:
            seen_issues.add("mod_x")
            report.add_dropped(
                "expression",
                "mod_x",
                f"Per-note mod_x is omitted in {fmt_label} export.",
            )
        if abs(n.mod_y - 0.5) > 1e-6 and "mod_y" not in seen_issues:
            seen_issues.add("mod_y")
            report.add_dropped(
                "expression",
                "mod_y",
                f"Per-note mod_y is omitted in {fmt_label} export.",
            )
        if n.expression is not None and "note_expression" not in seen_issues:
            seen_issues.add("note_expression")
            report.add_dropped(
                "expression",
                "NoteExpression",
                f"Per-note MPE expression curves are omitted in {fmt_label} export.",
            )


def _key_accidental_map(key: Key) -> dict[str, int]:
    """Return letter -> accidental semitone offset (-1, 0, +1) for a key signature."""
    fifths, _ = _key_to_fifths(key)
    acc: dict[str, int] = dict.fromkeys(_STEP_TO_SEMITONE, 0)
    if fifths > 0:
        for letter in _SHARP_ORDER[:fifths]:
            acc[letter] = 1
    elif fifths < 0:
        for letter in _FLAT_ORDER[:-fifths]:
            acc[letter] = -1
    return acc


def _midi_to_step_alter_octave(
    midi: int, *, prefer_flats: bool = False
) -> tuple[str, int, int]:
    octave = (int(midi) // 12) - 1
    pc = int(midi) % 12
    step, alter = (_FLAT_SPELLING if prefer_flats else _SHARP_SPELLING)[pc]
    return step, alter, octave


def _tempo_steps_to_timeline_points(
    tempos: list[tuple[float, float]],
) -> tuple[float, list[tuple[float, float]]]:
    """Convert discrete ``(beat, bpm)`` marks to stepwise ``Timeline.tempo_points``."""
    if not tempos:
        return 120.0, []
    ordered = sorted(tempos, key=lambda item: item[0])
    deduped: list[tuple[float, float]] = []
    for beat, bpm in ordered:
        if not math.isfinite(bpm) or bpm <= 0.0:
            continue
        if deduped and abs(deduped[-1][0] - beat) < 1e-9:
            deduped[-1] = (beat, bpm)
        else:
            deduped.append((beat, bpm))
    if not deduped:
        return 120.0, []
    first_beat, first_bpm = deduped[0]
    if first_beat > 1e-9:
        initial_bpm = 120.0
        pts: list[tuple[float, float]] = [
            (0.0, initial_bpm),
            (first_beat, initial_bpm),
            (first_beat, first_bpm),
        ]
    else:
        initial_bpm = first_bpm
        pts = [(0.0, first_bpm)]
    for beat, bpm in deduped[1:]:
        prev_bpm = pts[-1][1]
        if abs(bpm - prev_bpm) > 1e-6:
            pts.append((beat, prev_bpm))
            pts.append((beat, bpm))
    return initial_bpm, pts if len(pts) > 1 else []


def _extract_tempo_changes(score: ScoreData) -> dict[int, float]:
    """Map 0-indexed measure numbers to tempo marks (BPM) from ``ScoreData``."""
    marks: list[tuple[float, float]] = []
    if score.tempo_points:
        # Collapse stepwise pairs (b, prev), (b, new) into discrete (b, new) marks.
        for beat, bpm in score.tempo_points:
            if marks and abs(marks[-1][0] - beat) < 1e-6:
                marks[-1] = (beat, bpm)
            elif not marks or abs(marks[-1][1] - bpm) > 1e-6:
                marks.append((beat, bpm))
    else:
        marks.append((0.0, score.bpm))

    by_measure: dict[int, float] = {}
    mm = score.meter_map
    for beat, bpm in marks:
        if mm is not None:
            bar_idx, _ = mm.beats_to_bar_beat(max(0.0, beat))
        else:
            bpb = max(1, int(score.beats_per_bar))
            bar_idx = int(max(0.0, beat) // bpb)
        by_measure[bar_idx] = float(bpm)
    by_measure.setdefault(0, float(score.bpm))
    return by_measure


def _extract_key_changes(score: ScoreData) -> dict[int, Key]:
    """Map 0-indexed measure numbers to ``Key`` changes."""
    by_measure: dict[int, Key] = {}
    mm = score.meter_map
    for beat, key in score.key_signatures:
        if mm is not None:
            bar_idx, _ = mm.beats_to_bar_beat(max(0.0, beat))
        else:
            bpb = max(1, int(score.beats_per_bar))
            bar_idx = int(max(0.0, beat) // bpb)
        by_measure[bar_idx] = key
    by_measure.setdefault(0, Key("C", "major"))
    return by_measure


def _measure_boundaries(score: ScoreData) -> list[tuple[int, float, float, int, int]]:
    """Return ``[(bar_idx, start_beat, length_beats, numerator, denominator), ...]`` covering all notes."""
    max_end = 0.0
    for notes in score.parts.values():
        for n in notes:
            max_end = max(max_end, n.start_beat + n.duration_beats)
    if max_end <= 0.0:
        max_end = float(score.beats_per_bar)

    mm = score.meter_map
    measures: list[tuple[int, float, float, int, int]] = []
    bar_idx = 0
    cursor = 0.0
    while cursor < max_end - 1e-6 or bar_idx == 0:
        if mm is not None:
            mc = mm.meter_at_bar(bar_idx)
            num, den = mc.numerator, mc.denominator
            length = mc.beats_per_bar
        else:
            num, den = max(1, int(score.beats_per_bar)), 4
            length = float(num)
        measures.append((bar_idx, cursor, length, num, den))
        cursor += length
        bar_idx += 1
        if bar_idx > 100_000:
            break
    return measures


# ---------------------------------------------------------------------------
# Security helpers for .mxl ZIP & XML parsing (delegates to core/_archive_security.py)
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _validate_zip_member_path(member_path: str) -> str:
    """Validate an archive member path to reject directory traversal and absolute paths."""
    from vibewhl.core._archive_security import validate_zip_member_path

    return validate_zip_member_path(
        member_path,
        error_cls=ValueError,
        archive_label=".mxl archive",
    )


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
    total_budget_remaining: int,
) -> bytes:
    """Stream-read a ZIP member with symlink rejection and strict per-entry/cumulative byte caps."""
    from vibewhl.core._archive_security import read_zip_member_bounded

    return read_zip_member_bounded(
        zf,
        info,
        max_bytes=max_bytes,
        total_budget_remaining=total_budget_remaining,
        total_limit=_MAX_MXL_TOTAL_BYTES,
        error_cls=ValueError,
        archive_label=".mxl archive",
    )


def _parse_xml_bytes_safe(data: bytes, *, context: str) -> ET.Element:
    """Reject oversized XML and parser-level internal DTD/ENTITY/NOTATION declarations."""
    from vibewhl.core._archive_security import parse_xml_bytes_safe

    return parse_xml_bytes_safe(
        data,
        context=context,
        max_xml_bytes=_MAX_XML_BYTES,
        error_cls=ValueError,
        reject_all_doctype=False,
        wrap_parse_error=True,
    )


def _read_mxl_root_xml(path: Path) -> bytes:
    """Safely inspect and extract the root MusicXML document from a compressed ``.mxl`` archive."""
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(
            f"Invalid or unreadable .mxl archive {str(path)!r}: {exc}"
        ) from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > _MAX_MXL_MEMBERS:
            raise ValueError(
                f".mxl archive exceeds maximum member count ({len(infos)} > {_MAX_MXL_MEMBERS})."
            )
        if not infos:
            raise ValueError(f".mxl archive {str(path)!r} is empty.")

        by_path: dict[str, zipfile.ZipInfo] = {}
        cumulative_declared = 0
        for info in infos:
            if info.is_dir():
                continue
            canon = _validate_zip_member_path(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(
                    f"Symlink entry rejected in .mxl archive: {info.filename!r}"
                )
            cumulative_declared += info.file_size
            if cumulative_declared > _MAX_MXL_TOTAL_BYTES:
                raise ValueError(
                    f".mxl archive cumulative uncompressed size exceeds limit "
                    f"({_MAX_MXL_TOTAL_BYTES} bytes)."
                )
            by_path[canon] = info

        budget = _MAX_MXL_TOTAL_BYTES
        rootfile_path: str | None = None
        container_info = by_path.get("META-INF/container.xml")
        if container_info is not None:
            container_bytes = _read_zip_member_bounded(
                zf,
                container_info,
                max_bytes=min(_MAX_MXL_ENTRY_BYTES, _MAX_XML_BYTES),
                total_budget_remaining=budget,
            )
            budget -= len(container_bytes)
            container_root = _parse_xml_bytes_safe(
                container_bytes, context="META-INF/container.xml"
            )
            for el in container_root.iter():
                if _local_tag(el.tag) == "rootfile":
                    fp = el.attrib.get("full-path")
                    if fp:
                        rootfile_path = _validate_zip_member_path(fp)
                        break
            if rootfile_path is None:
                raise ValueError(
                    "META-INF/container.xml does not declare a <rootfile full-path='...'>."
                )
        else:
            xml_candidates = [
                p
                for p in by_path
                if not p.startswith("META-INF/")
                and p.lower().endswith((".musicxml", ".xml"))
            ]
            if len(xml_candidates) == 1:
                rootfile_path = xml_candidates[0]
            else:
                raise ValueError(
                    "Missing META-INF/container.xml and unable to uniquely identify MusicXML rootfile."
                )

        root_info = by_path.get(rootfile_path)
        if root_info is None:
            raise ValueError(
                f"Declared .mxl rootfile {rootfile_path!r} not found in archive."
            )
        return _read_zip_member_bounded(
            zf,
            root_info,
            max_bytes=min(_MAX_MXL_ENTRY_BYTES, _MAX_XML_BYTES),
            total_budget_remaining=budget,
        )


# ---------------------------------------------------------------------------
# MusicXML Import & Export
# ---------------------------------------------------------------------------


def _child(el: ET.Element, name: str) -> ET.Element | None:
    for c in el:
        if _local_tag(c.tag) == name:
            return c
    return None


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local_tag(c.tag) == name]


def _child_text(el: ET.Element, name: str) -> str | None:
    c = _child(el, name)
    if c is None or c.text is None:
        return None
    return c.text.strip()


def parse_musicxml(
    xml_input: str | bytes,
    *,
    format_name: str = "musicxml",
) -> tuple[ScoreData, InterchangeReport]:
    """Parse uncompressed MusicXML text or bytes into ``(ScoreData, InterchangeReport)``."""
    raw = xml_input.encode() if isinstance(xml_input, str) else xml_input
    root = _parse_xml_bytes_safe(raw, context=format_name)
    report = InterchangeReport(format=format_name, direction="import")

    root_tag = _local_tag(root.tag)
    if root_tag != "score-partwise":
        raise ValueError(
            f"Unsupported MusicXML root element <{root_tag}>; expected <score-partwise>."
        )

    title = ""
    work_el = _child(root, "work")
    if work_el is not None:
        title = _child_text(work_el, "work-title") or ""
    if not title:
        title = _child_text(root, "movement-title") or ""

    composer = ""
    ident_el = _child(root, "identification")
    if ident_el is not None:
        for creator in _children(ident_el, "creator"):
            if creator.attrib.get("type", "").lower() == "composer" and creator.text:
                composer = creator.text.strip()
                break

    # Log dropped engraving / page layout top-level elements.
    for layout_tag in ("defaults", "credit"):
        if _child(root, layout_tag) is not None:
            report.add_dropped(
                "layout",
                f"<{layout_tag}>",
                "Page layout and engraving metadata are not stored in vibewhl symbolic scores.",
            )

    part_names: dict[str, str] = {}
    part_channels: dict[str, int] = {}
    part_list = _child(root, "part-list")
    if part_list is not None:
        for sp in _children(part_list, "score-part"):
            pid = sp.attrib.get("id", f"P{len(part_names) + 1}")
            pname = _child_text(sp, "part-name") or pid
            part_names[pid] = pname
            for midi_inst in _children(sp, "midi-instrument"):
                ch_txt = _child_text(midi_inst, "midi-channel")
                if ch_txt is not None:
                    try:
                        part_channels[pid] = max(0, min(15, int(ch_txt) - 1))
                        break
                    except ValueError:
                        pass

    parts_out: dict[str, list[NoteEvent]] = {}
    tempo_marks: list[tuple[float, float]] = []
    key_sigs: list[tuple[float, Key]] = []
    meter_changes: dict[int, MeterChange] = {}
    seen_unsupported: set[tuple[str, str]] = set()

    def _log_once(kind: str, category: str, item: str, detail: str) -> None:
        key_pair = (category, item)
        if key_pair in seen_unsupported:
            return
        seen_unsupported.add(key_pair)
        if kind == "dropped":
            report.add_dropped(category, item, detail)
        else:
            report.add_approximated(category, item, detail)

    part_elements = _children(root, "part")
    if not part_elements:
        raise ValueError("MusicXML document contains no <part> elements.")

    for p_idx, part_el in enumerate(part_elements):
        pid = part_el.attrib.get("id", f"P{p_idx + 1}")
        pname = part_names.get(pid, pid)
        if pname in parts_out:
            pname = f"{pname}_{p_idx + 1}"

        divisions = 1.0
        measure_start_beat = 0.0
        cur_bpb = 4.0
        cur_velocity = 85
        part_channel = part_channels.get(pid, 0)
        has_explicit_channel = pid in part_channels
        part_notes: list[NoteEvent] = []
        # Active ties keyed by (midi_pitch, voice) -> index into part_notes
        active_ties: dict[tuple[int, str], int] = {}

        measures = _children(part_el, "measure")
        for m_idx, measure_el in enumerate(measures):
            is_pickup = (
                measure_el.attrib.get("implicit", "").strip().lower() == "yes"
                or measure_el.attrib.get("number", "").strip() == "0"
            )
            cursor = measure_start_beat
            last_note_start = measure_start_beat
            max_cursor_in_measure = measure_start_beat

            for child in measure_el:
                tag = _local_tag(child.tag)

                if tag == "print":
                    _log_once(
                        "dropped",
                        "layout",
                        "<print>",
                        "System/page break layout directives are ignored.",
                    )
                    continue

                if tag == "attributes":
                    div_txt = _child_text(child, "divisions")
                    if div_txt is not None:
                        try:
                            div_val = float(div_txt)
                            if div_val > 0.0:
                                divisions = div_val
                        except ValueError:
                            pass

                    key_el = _child(child, "key")
                    if key_el is not None and p_idx == 0:
                        fifths_txt = _child_text(key_el, "fifths")
                        mode_txt = _child_text(key_el, "mode")
                        if fifths_txt is not None:
                            try:
                                if (
                                    mode_txt is not None
                                    and mode_txt.strip()
                                    and not _is_diatonic_church_mode(mode_txt)
                                ):
                                    _log_once(
                                        "approximated",
                                        "key",
                                        f"mode={mode_txt}",
                                        f"Non-diatonic MusicXML mode {mode_txt!r} approximated to diatonic mode.",
                                    )
                                k = _fifths_to_key(int(fifths_txt), mode_txt)
                                key_sigs.append((round(cursor, 6), k))
                                report.add_converted(
                                    f"key:{k.tonic} {k.mode}@beat={cursor:.2f}"
                                )
                            except ValueError:
                                _log_once(
                                    "approximated",
                                    "key",
                                    f"fifths={fifths_txt}",
                                    "Unrecognized key fifths value.",
                                )

                    if not has_explicit_channel:
                        for clef_el in _children(child, "clef"):
                            sign_txt = (_child_text(clef_el, "sign") or "").lower()
                            if sign_txt == "percussion":
                                part_channel = 9
                                break

                    time_el = _child(child, "time")
                    if time_el is not None:
                        beats_txt = _child_text(time_el, "beats")
                        btype_txt = _child_text(time_el, "beat-type")
                        if beats_txt is not None and btype_txt is not None:
                            try:
                                num = max(1, int(beats_txt))
                                den = int(btype_txt)
                                if den not in VALID_DENOMINATORS:
                                    nearest = min(
                                        _SORTED_VALID_DENOMINATORS,
                                        key=lambda d: abs(d - den),
                                    )
                                    _log_once(
                                        "approximated",
                                        "meter",
                                        f"{num}/{den}",
                                        f"Unsupported meter denominator {den}; snapped to {nearest}.",
                                    )
                                    den = nearest
                                cur_bpb = num * (4.0 / den)
                                if p_idx == 0:
                                    meter_changes[m_idx] = MeterChange(
                                        bar=m_idx, numerator=num, denominator=den
                                    )
                                    report.add_converted(
                                        f"meter:{num}/{den}@bar={m_idx}"
                                    )
                            except ValueError:
                                _log_once(
                                    "approximated",
                                    "meter",
                                    f"{beats_txt}/{btype_txt}",
                                    "Non-integer time signature approximated.",
                                )
                    continue

                if tag == "sound":
                    tempo_attr = child.attrib.get("tempo")
                    if tempo_attr is not None and p_idx == 0:
                        try:
                            t_val = float(tempo_attr)
                            if math.isfinite(t_val) and t_val > 0.0:
                                tempo_marks.append((round(cursor, 6), t_val))
                                report.add_converted(
                                    f"tempo:{t_val:.2f}@beat={cursor:.2f}"
                                )
                        except ValueError:
                            pass
                    dyn_attr = child.attrib.get("dynamics")
                    if dyn_attr is not None:
                        try:
                            d_val = float(dyn_attr)
                            if math.isfinite(d_val) and d_val >= 0.0:
                                cur_velocity = max(0, min(127, round(d_val * 0.9)))
                        except ValueError:
                            pass
                    continue

                if tag == "direction":
                    sound_el = _child(child, "sound")
                    if sound_el is not None and p_idx == 0:
                        tempo_attr = sound_el.attrib.get("tempo")
                        if tempo_attr is not None:
                            try:
                                t_val = float(tempo_attr)
                                if math.isfinite(t_val) and t_val > 0.0:
                                    tempo_marks.append((round(cursor, 6), t_val))
                                    report.add_converted(
                                        f"tempo:{t_val:.2f}@beat={cursor:.2f}"
                                    )
                            except ValueError:
                                pass
                    for dt in _children(child, "direction-type"):
                        for sub in dt:
                            sub_tag = _local_tag(sub.tag)
                            if (
                                sub_tag == "metronome"
                                and p_idx == 0
                                and sound_el is None
                            ):
                                bu = _child_text(sub, "beat-unit") or "quarter"
                                pm = _child_text(sub, "per-minute")
                                if pm is not None:
                                    try:
                                        pm_val = float(pm)
                                        unit_q = _BEAT_UNIT_QUARTERS.get(
                                            bu.lower(), 1.0
                                        )
                                        if _child(sub, "beat-unit-dot") is not None:
                                            unit_q *= 1.5
                                        q_bpm = pm_val * unit_q
                                        if math.isfinite(q_bpm) and q_bpm > 0.0:
                                            tempo_marks.append(
                                                (round(cursor, 6), q_bpm)
                                            )
                                            report.add_converted(
                                                f"tempo:{q_bpm:.2f}@beat={cursor:.2f}"
                                            )
                                    except ValueError:
                                        pass
                            elif sub_tag == "dynamics":
                                for dyn in sub:
                                    dname = _local_tag(dyn.tag).lower()
                                    if dname in _DYNAMIC_VELOCITY:
                                        cur_velocity = _DYNAMIC_VELOCITY[dname]
                            elif sub_tag in (
                                "wedge",
                                "pedal",
                                "rehearsal",
                                "words",
                                "octave-shift",
                            ):
                                _log_once(
                                    "dropped",
                                    "direction",
                                    f"<{sub_tag}>",
                                    f"Score direction <{sub_tag}> is not represented in NoteEvent streams.",
                                )
                    if sound_el is not None:
                        dyn_attr = sound_el.attrib.get("dynamics")
                        if dyn_attr is not None:
                            try:
                                d_val = float(dyn_attr)
                                if math.isfinite(d_val) and d_val >= 0.0:
                                    cur_velocity = max(0, min(127, round(d_val * 0.9)))
                            except ValueError:
                                pass
                    continue

                if tag == "backup":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt is not None:
                        try:
                            cursor = max(
                                measure_start_beat, cursor - float(dur_txt) / divisions
                            )
                        except ValueError:
                            pass
                    continue

                if tag == "forward":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt is not None:
                        try:
                            cursor += float(dur_txt) / divisions
                            max_cursor_in_measure = max(max_cursor_in_measure, cursor)
                        except ValueError:
                            pass
                    continue

                if tag == "note":
                    if _child(child, "grace") is not None:
                        _log_once(
                            "dropped",
                            "ornaments",
                            "<grace>",
                            "Grace notes have zero notated duration and are omitted.",
                        )
                        continue

                    if _child(child, "lyric") is not None:
                        _log_once(
                            "dropped",
                            "lyrics",
                            "<lyric>",
                            "Lyric text syllables are not stored in vibewhl patterns.",
                        )

                    dur_txt = _child_text(child, "duration")
                    dur_beats = 0.0
                    if dur_txt is not None:
                        try:
                            dur_beats = float(dur_txt) / divisions
                        except ValueError:
                            dur_beats = 0.0

                    is_chord = _child(child, "chord") is not None
                    note_start = last_note_start if is_chord else cursor

                    if _child(child, "rest") is not None:
                        if not is_chord:
                            cursor += dur_beats
                            max_cursor_in_measure = max(max_cursor_in_measure, cursor)
                        continue

                    pitch_el = _child(child, "pitch")
                    unpitched_el = _child(child, "unpitched")
                    midi_pitch: int | None = None
                    channel = part_channel
                    fine_cents = 0.0
                    if pitch_el is not None:
                        step = (_child_text(pitch_el, "step") or "C").upper()
                        alter_txt = _child_text(pitch_el, "alter")
                        octave_txt = _child_text(pitch_el, "octave") or "4"
                        if alter_txt is not None:
                            alter_f = float(alter_txt)
                            if abs(alter_f - math.floor(alter_f) - 0.5) < 1e-9:
                                alter = (
                                    math.floor(alter_f)
                                    if alter_f >= 0.0
                                    else math.ceil(alter_f)
                                )
                            else:
                                alter = round(alter_f)
                            fine_cents = round((alter_f - alter) * 100.0, 4)
                        else:
                            alter = 0
                        octave = int(octave_txt)
                        midi_pitch = (
                            (octave + 1) * 12 + _STEP_TO_SEMITONE.get(step, 0) + alter
                        )
                        midi_pitch = max(0, min(127, midi_pitch))
                    elif unpitched_el is not None:
                        channel = 9
                        midi_pitch = 38
                        _log_once(
                            "approximated",
                            "percussion",
                            "<unpitched>",
                            "Unpitched percussion notes mapped to GM channel 9.",
                        )

                    # Inspect <notations> for unsupported markings (slurs, trills, fermatas, etc.).
                    notations_el = _child(child, "notations")
                    if notations_el is not None:
                        for nsub in notations_el:
                            ntag = _local_tag(nsub.tag)
                            if ntag == "tied":
                                continue
                            if ntag in (
                                "slur",
                                "fermata",
                                "glissando",
                                "slide",
                                "arpeggiate",
                            ):
                                _log_once(
                                    "dropped",
                                    "notations",
                                    f"<{ntag}>",
                                    f"Notation marking <{ntag}> is not represented in NoteEvent.",
                                )
                            elif ntag == "ornaments":
                                for orn in nsub:
                                    otag = _local_tag(orn.tag)
                                    _log_once(
                                        "dropped",
                                        "ornaments",
                                        f"<{otag}>",
                                        f"Ornament <{otag}> is not expanded during score import.",
                                    )
                            elif ntag == "articulations":
                                _log_once(
                                    "approximated",
                                    "articulations",
                                    "<articulations>",
                                    "Articulation markings are approximated as standard NoteEvents.",
                                )

                    voice = _child_text(child, "voice") or "1"
                    tie_types = {
                        t.attrib.get("type", "").lower()
                        for t in _children(child, "tie")
                    }
                    if notations_el is not None:
                        for t in _children(notations_el, "tied"):
                            tie_types.add(t.attrib.get("type", "").lower())

                    if midi_pitch is not None and dur_beats > 0.0:
                        tie_key = (midi_pitch, voice)
                        if "stop" in tie_types and tie_key in active_ties:
                            prev_idx = active_ties[tie_key]
                            prev_note = part_notes[prev_idx]
                            merged_dur = round(prev_note.duration_beats + dur_beats, 6)
                            part_notes[prev_idx] = prev_note.model_copy(
                                update={"duration_beats": merged_dur}
                            )
                            if "start" not in tie_types:
                                active_ties.pop(tie_key, None)
                        else:
                            new_note = NoteEvent(
                                pitch=midi_pitch,
                                start_beat=round(max(0.0, note_start), 6),
                                duration_beats=round(dur_beats, 6),
                                velocity=cur_velocity,
                                channel=channel,
                                fine_pitch_cents=fine_cents,
                            )
                            part_notes.append(new_note)
                            if "start" in tie_types:
                                active_ties[tie_key] = len(part_notes) - 1

                    if not is_chord:
                        last_note_start = cursor
                        cursor += dur_beats
                        max_cursor_in_measure = max(max_cursor_in_measure, cursor)

            # Advance measure start: pickup measures advance by actual content only.
            if is_pickup:
                if max_cursor_in_measure > measure_start_beat + 1e-9:
                    measure_start_beat = max_cursor_in_measure
            else:
                measure_start_beat = max(
                    measure_start_beat + cur_bpb, max_cursor_in_measure
                )

        part_notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        parts_out[pname] = part_notes
        report.add_converted(f"part:{pname} ({len(part_notes)} notes)")

    initial_bpm, tempo_points = _tempo_steps_to_timeline_points(tempo_marks)
    meter_map: MeterMap | None = None
    beats_per_bar = 4
    if meter_changes:
        if 0 not in meter_changes:
            meter_changes[0] = MeterChange(bar=0, numerator=4, denominator=4)
        ordered_mc = tuple(meter_changes[b] for b in sorted(meter_changes))
        meter_map = MeterMap(changes=ordered_mc)
        beats_per_bar = ordered_mc[0].numerator

    score = ScoreData(
        parts=parts_out,
        bpm=initial_bpm,
        beats_per_bar=beats_per_bar,
        tempo_points=tempo_points,
        key_signatures=key_sigs,
        meter_map=meter_map,
        title=title,
        composer=composer,
    )
    return score, report


def _ticks_to_note_type(ticks: int, divisions: int) -> tuple[str | None, bool]:
    """Map tick duration to MusicXML ``(type_name, dotted)`` if it matches a standard value."""
    candidates: tuple[tuple[str, float, bool], ...] = (
        ("whole", 4.0, False),
        ("half", 3.0, True),
        ("half", 2.0, False),
        ("quarter", 1.5, True),
        ("quarter", 1.0, False),
        ("eighth", 0.75, True),
        ("eighth", 0.5, False),
        ("16th", 0.375, True),
        ("16th", 0.25, False),
        ("32nd", 0.125, False),
    )
    for name, mult, dotted in candidates:
        if abs(ticks - round(mult * divisions)) <= 1:
            return name, dotted
    return None, False


def format_musicxml(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
    divisions: int = 480,
    format_name: str = "musicxml",
) -> tuple[str, InterchangeReport]:
    """Serialize a ``ScoreData`` / ``MidiData`` / ``Pattern`` to MusicXML string + ``InterchangeReport``."""
    score = _coerce_score_data(
        source, timeline=timeline, bpm=bpm, key=key, title=title, composer=composer
    )
    report = InterchangeReport(format=format_name, direction="export")
    div = max(1, int(divisions))

    root = ET.Element("score-partwise", {"version": "4.0"})
    if score.title:
        work_el = ET.SubElement(root, "work")
        ET.SubElement(work_el, "work-title").text = score.title
    ident_el = ET.SubElement(root, "identification")
    if score.composer:
        c_el = ET.SubElement(ident_el, "creator", {"type": "composer"})
        c_el.text = score.composer
    enc_el = ET.SubElement(ident_el, "encoding")
    ET.SubElement(enc_el, "software").text = "vibewhl"

    part_list = ET.SubElement(root, "part-list")
    part_items = list(score.parts.items()) or [("Part 1", [])]
    part_dominant_channels: list[int] = []
    for idx, (pname, raw_notes) in enumerate(part_items, start=1):
        sp = ET.SubElement(part_list, "score-part", {"id": f"P{idx}"})
        ET.SubElement(sp, "part-name").text = pname
        if raw_notes:
            ch_counts: dict[int, int] = {}
            for n in raw_notes:
                ch_counts[n.channel] = ch_counts.get(n.channel, 0) + 1
            dom_ch = max(ch_counts.items(), key=lambda item: item[1])[0]
        else:
            dom_ch = 0
        part_dominant_channels.append(dom_ch)
        mi = ET.SubElement(sp, "midi-instrument", {"id": f"P{idx}-I1"})
        ET.SubElement(mi, "midi-channel").text = str(dom_ch + 1)

    measures = _measure_boundaries(score)
    tempo_by_bar = _extract_tempo_changes(score)
    key_by_bar = _extract_key_changes(score)
    seen_export_issues: set[str] = set()

    for p_idx, (pname, raw_notes) in enumerate(part_items, start=1):
        part_el = ET.SubElement(root, "part", {"id": f"P{p_idx}"})
        part_ch = part_dominant_channels[p_idx - 1]
        distinct_chs = {n.channel for n in raw_notes}
        if len(distinct_chs) > 1 and f"mixed_ch:{pname}" not in seen_export_issues:
            seen_export_issues.add(f"mixed_ch:{pname}")
            report.add_approximated(
                "channel",
                f"mixed_channels:{pname}",
                f"Part {pname!r} has multiple MIDI channels; exported using dominant channel {part_ch}.",
            )
        _audit_unsupported_note_fields(
            raw_notes, report, seen_export_issues, target_format="musicxml"
        )

        # Pre-slice notes across bar boundaries with tie flags, velocity, and fine_pitch_cents.
        # Each entry: (start_tick_in_measure, dur_tick, pitch, tie_start, tie_stop, velocity, fine_cents)
        per_measure: list[list[tuple[int, int, int, bool, bool, int, float]]] = [
            [] for _ in range(len(measures))
        ]
        for note in raw_notes:
            n_start = float(note.start_beat)
            n_end = n_start + float(note.duration_beats)
            spans: list[tuple[int, int, int]] = []
            for m_idx, m_start, m_len, _, _ in measures:
                m_end = m_start + m_len
                if n_end <= m_start + 1e-9 or n_start >= m_end - 1e-9:
                    continue
                seg_start = max(n_start, m_start) - m_start
                seg_end = min(n_end, m_end) - m_start
                st_tick = round(seg_start * div)
                en_tick = round(seg_end * div)
                dur_tick = max(1, en_tick - st_tick)
                spans.append((m_idx, st_tick, dur_tick))
            for s_idx, (m_idx, st_tick, dur_tick) in enumerate(spans):
                tie_stop = s_idx > 0
                tie_start = s_idx < len(spans) - 1
                per_measure[m_idx].append(
                    (
                        st_tick,
                        dur_tick,
                        note.pitch,
                        tie_start,
                        tie_stop,
                        int(note.velocity),
                        float(note.fine_pitch_cents),
                    )
                )

        active_key = key_by_bar.get(0, Key("C", "major"))
        prev_meter: tuple[int, int] | None = None
        cur_vel: int | None = None

        for m_idx, _m_start, m_len, num, den in measures:
            m_el = ET.SubElement(part_el, "measure", {"number": str(m_idx + 1)})
            m_ticks = max(1, round(m_len * div))
            need_attr = (
                m_idx == 0
                or (num, den) != prev_meter
                or (m_idx in key_by_bar and m_idx > 0)
            )
            if need_attr:
                attr_el = ET.SubElement(m_el, "attributes")
                if m_idx == 0:
                    ET.SubElement(attr_el, "divisions").text = str(div)
                if m_idx == 0 or m_idx in key_by_bar:
                    active_key = key_by_bar.get(m_idx, active_key)
                    if (
                        not _is_diatonic_church_mode(active_key.mode)
                        and f"key_mode:{active_key.mode}" not in seen_export_issues
                    ):
                        seen_export_issues.add(f"key_mode:{active_key.mode}")
                        report.add_approximated(
                            "key",
                            f"{active_key.tonic} {active_key.mode}",
                            f"Non-diatonic mode {active_key.mode!r} approximated to diatonic fifths in MusicXML export.",
                        )
                    fifths, kmode = _key_to_fifths(active_key)
                    k_el = ET.SubElement(attr_el, "key")
                    ET.SubElement(k_el, "fifths").text = str(fifths)
                    ET.SubElement(k_el, "mode").text = kmode
                if prev_meter != (num, den):
                    t_el = ET.SubElement(attr_el, "time")
                    ET.SubElement(t_el, "beats").text = str(num)
                    ET.SubElement(t_el, "beat-type").text = str(den)
                    prev_meter = (num, den)
                if m_idx == 0:
                    clef_el = ET.SubElement(attr_el, "clef")
                    if part_ch == 9:
                        ET.SubElement(clef_el, "sign").text = "percussion"
                        ET.SubElement(clef_el, "line").text = "2"
                    else:
                        ET.SubElement(clef_el, "sign").text = "G"
                        ET.SubElement(clef_el, "line").text = "2"

            if p_idx == 1 and m_idx in tempo_by_bar:
                t_bpm = tempo_by_bar[m_idx]
                dir_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                dt_el = ET.SubElement(dir_el, "direction-type")
                met_el = ET.SubElement(dt_el, "metronome")
                ET.SubElement(met_el, "beat-unit").text = "quarter"
                ET.SubElement(met_el, "per-minute").text = f"{t_bpm:.2f}".rstrip(
                    "0"
                ).rstrip(".")
                ET.SubElement(
                    dir_el, "sound", {"tempo": f"{t_bpm:.4f}".rstrip("0").rstrip(".")}
                )

            fifths_now, _ = _key_to_fifths(active_key)
            prefer_flats = fifths_now < 0

            events = sorted(per_measure[m_idx], key=lambda x: (x[0], x[1], x[2]))
            cursor_tick = 0
            prev_start_tick = -1
            prev_dur_tick = -1

            for (
                st_tick,
                dur_tick,
                pitch,
                tie_start,
                tie_stop,
                vel,
                fine_cents,
            ) in events:
                if st_tick == prev_start_tick and dur_tick == prev_dur_tick:
                    is_chord = True
                else:
                    is_chord = False
                    if st_tick > cursor_tick:
                        gap = st_tick - cursor_tick
                        r_el = ET.SubElement(m_el, "note")
                        ET.SubElement(r_el, "rest")
                        ET.SubElement(r_el, "duration").text = str(gap)
                        rtype, rdotted = _ticks_to_note_type(gap, div)
                        if rtype is not None:
                            ET.SubElement(r_el, "type").text = rtype
                            if rdotted:
                                ET.SubElement(r_el, "dot")
                        cursor_tick = st_tick
                    elif st_tick < cursor_tick:
                        bk_el = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_el, "duration").text = str(
                            cursor_tick - st_tick
                        )
                        cursor_tick = st_tick

                if vel != cur_vel:
                    dyn_dir = ET.SubElement(m_el, "direction", {"placement": "below"})
                    dyn_dt = ET.SubElement(dyn_dir, "direction-type")
                    dyn_el = ET.SubElement(dyn_dt, "dynamics")
                    ET.SubElement(dyn_el, _velocity_to_dynamic_name(vel))
                    dyn_pct = f"{vel / 0.9:.4f}".rstrip("0").rstrip(".")
                    ET.SubElement(dyn_dir, "sound", {"dynamics": dyn_pct})
                    cur_vel = vel

                n_el = ET.SubElement(m_el, "note")
                if is_chord:
                    ET.SubElement(n_el, "chord")
                step, alter, octave = _midi_to_step_alter_octave(
                    pitch, prefer_flats=prefer_flats
                )
                p_el = ET.SubElement(n_el, "pitch")
                ET.SubElement(p_el, "step").text = step
                total_alter = alter + (fine_cents / 100.0)
                if abs(total_alter) > 1e-6:
                    if abs(total_alter - round(total_alter)) < 1e-6:
                        alter_str = str(round(total_alter))
                    else:
                        alter_str = f"{total_alter:.6f}".rstrip("0").rstrip(".")
                    ET.SubElement(p_el, "alter").text = alter_str
                ET.SubElement(p_el, "octave").text = str(octave)
                ET.SubElement(n_el, "duration").text = str(dur_tick)
                if tie_stop:
                    ET.SubElement(n_el, "tie", {"type": "stop"})
                if tie_start:
                    ET.SubElement(n_el, "tie", {"type": "start"})
                ntype, ndotted = _ticks_to_note_type(dur_tick, div)
                if ntype is not None:
                    ET.SubElement(n_el, "type").text = ntype
                    if ndotted:
                        ET.SubElement(n_el, "dot")
                if tie_start or tie_stop:
                    not_el = ET.SubElement(n_el, "notations")
                    if tie_stop:
                        ET.SubElement(not_el, "tied", {"type": "stop"})
                    if tie_start:
                        ET.SubElement(not_el, "tied", {"type": "start"})

                if not is_chord:
                    prev_start_tick = st_tick
                    prev_dur_tick = dur_tick
                    cursor_tick = st_tick + dur_tick

            if cursor_tick < m_ticks:
                rem = m_ticks - cursor_tick
                r_el = ET.SubElement(m_el, "note")
                ET.SubElement(r_el, "rest")
                ET.SubElement(r_el, "duration").text = str(rem)
                rtype, rdotted = _ticks_to_note_type(rem, div)
                if rtype is not None:
                    ET.SubElement(r_el, "type").text = rtype
                    if rdotted:
                        ET.SubElement(r_el, "dot")

        report.add_converted(f"part:{pname} ({len(raw_notes)} notes)")

    ET.indent(root, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"
    return xml_bytes.decode("utf-8"), report


def import_musicxml(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Import an uncompressed ``.musicxml``/``.xml`` or compressed ``.mxl`` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Score file not found: {str(p)!r}")
    if p.suffix.lower() == ".mxl":
        xml_bytes = _read_mxl_root_xml(p)
        return parse_musicxml(xml_bytes, format_name="mxl")
    raw = p.read_bytes()
    return parse_musicxml(raw, format_name="musicxml")


def export_musicxml(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    path: Path | str,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
    compressed: bool | None = None,
    divisions: int = 480,
) -> InterchangeReport:
    """Export a score to uncompressed ``.musicxml`` or compressed ``.mxl``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_mxl = (p.suffix.lower() == ".mxl") if compressed is None else bool(compressed)
    fmt = "mxl" if is_mxl else "musicxml"
    xml_str, report = format_musicxml(
        source,
        timeline=timeline,
        bpm=bpm,
        key=key,
        title=title,
        composer=composer,
        divisions=divisions,
        format_name=fmt,
    )
    if is_mxl:
        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<container>\n"
            "  <rootfiles>\n"
            '    <rootfile full-path="score.musicxml"/>\n'
            "  </rootfiles>\n"
            "</container>\n"
        )
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/container.xml", container_xml.encode())
            zf.writestr("score.musicxml", xml_str.encode())
    else:
        p.write_text(xml_str, encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# ABC Notation Import & Export
# ---------------------------------------------------------------------------

_ABC_INLINE_FIELD_RE = re.compile(r"\[([A-Za-z]):([^\]]+)\]")
_ABC_NOTE_RE = re.compile(r"(\^\^|\^|__|_|=)?([A-Ga-g])([,']*)(\d*(?:/\d*)*)?")
_ABC_REST_RE = re.compile(r"([zZx])(\d*(?:/\d*)*)?")
_ABC_TUPLET_RE = re.compile(r"\((\d)(?::(\d)(?::(\d))?)?")
_ABC_CHORD_RE = re.compile(r"\[([^\[\]:]+)\](\d*(?:/\d*)*)?")
_ABC_BARLINE_RE = re.compile(r"(?::\|\||\|:\||::|\|:|:\||\|\||\|\]|\[\||\|)")
_ABC_DECORATION_RE = re.compile(r"!([^!]+)!|\+([^+]+)\+")
_ABC_GUITAR_CHORD_RE = re.compile(r'"([^"]*)"')
_ABC_GRACE_RE = re.compile(r"\{([^}]*)\}")


def _parse_abc_duration(spec: str | None) -> Fraction:
    """Parse an ABC duration multiplier like ``''``, ``'2'``, ``'/'``, ``'/2'``, ``'3/2'``, ``'//'``."""
    if not spec:
        return Fraction(1, 1)
    if "/" not in spec:
        return Fraction(int(spec), 1)
    # Count slashes if shorthand like '/', '//' or '3/'
    if re.fullmatch(r"\d*/+", spec):
        num_str, slashes = spec.split("/", 1)
        num = int(num_str) if num_str else 1
        den = 2 ** (len(slashes) + 1)
        return Fraction(num, den)
    parts = spec.split("/", 1)
    num = int(parts[0]) if parts[0] else 1
    den = int(parts[1]) if parts[1] else 2
    return Fraction(num, max(1, den))


def _parse_abc_meter(value: str) -> tuple[int, int]:
    raw = value.strip()
    if raw == "C":
        return 4, 4
    if raw == "C|":
        return 2, 2
    if "/" in raw:
        parts = raw.split("/", 1)
        try:
            num = max(1, int(parts[0].strip()))
            den = int(parts[1].strip())
            if den not in VALID_DENOMINATORS:
                den = min(_SORTED_VALID_DENOMINATORS, key=lambda d: abs(d - den))
            return num, den
        except ValueError:
            return 4, 4
    return 4, 4


def _parse_abc_unit_length(value: str) -> Fraction:
    raw = value.strip()
    if "/" in raw:
        parts = raw.split("/", 1)
        try:
            return Fraction(
                max(1, int(parts[0].strip())), max(1, int(parts[1].strip()))
            )
        except ValueError:
            return Fraction(1, 8)
    return Fraction(1, 8)


def _parse_abc_tempo(value: str) -> float | None:
    # Strip quoted tempo labels like Q:"Allegro" 1/4=132
    cleaned = re.sub(r'"[^"]*"', "", value).strip()
    if not cleaned:
        return None
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+(?:\.\d+)?)", cleaned)
    if m:
        unit = Fraction(int(m.group(1)), int(m.group(2)))
        rate = float(m.group(3))
        # Convert to quarter-note BPM: rate * (unit / (1/4)) = rate * unit * 4
        return float(rate * float(unit) * 4.0)
    m_bare = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if m_bare:
        return float(m_bare.group(1))
    return None


def _abc_note_to_midi(
    acc_str: str | None,
    letter: str,
    octave_str: str,
    key_acc: dict[str, int],
    bar_acc: dict[tuple[str, int], int],
) -> int:
    is_lower = letter.islower()
    base_letter = letter.upper()
    octave = 5 if is_lower else 4
    octave += octave_str.count("'") - octave_str.count(",")

    if acc_str:
        acc_map = {"^^": 2, "^": 1, "=": 0, "_": -1, "__": -2}
        alter = acc_map[acc_str]
        bar_acc[(base_letter, octave)] = alter
    elif (base_letter, octave) in bar_acc:
        alter = bar_acc[(base_letter, octave)]
    else:
        alter = key_acc.get(base_letter, 0)

    midi = (octave + 1) * 12 + _STEP_TO_SEMITONE[base_letter] + alter
    return max(0, min(127, midi))


def parse_abc(abc_text: str) -> tuple[ScoreData, InterchangeReport]:
    """Parse ABC notation text into ``(ScoreData, InterchangeReport)``."""
    report = InterchangeReport(format="abc", direction="import")
    title = ""
    composer = ""
    cur_meter = (4, 4)
    unit_len: Fraction | None = None
    cur_key = Key("C", "major")
    tempo_marks: list[tuple[float, float]] = []
    key_sigs: list[tuple[float, Key]] = []
    meter_changes: dict[int, MeterChange] = {}
    voice_names: dict[str, str] = {}
    seen_issues: set[tuple[str, str]] = set()

    def _log_once(kind: str, category: str, item: str, detail: str) -> None:
        pair = (category, item)
        if pair in seen_issues:
            return
        seen_issues.add(pair)
        if kind == "dropped":
            report.add_dropped(category, item, detail)
        else:
            report.add_approximated(category, item, detail)

    lines = abc_text.splitlines()
    body_lines: list[str] = []
    in_body = False

    for raw_line in lines:
        # Strip inline comments (%)
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue
        if not in_body:
            if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
                field_id = line[0]
                val = line[2:].strip()
                if field_id == "T" and not title:
                    title = val
                elif field_id == "C" and not composer:
                    composer = val
                elif field_id == "M":
                    cur_meter = _parse_abc_meter(val)
                    meter_changes[0] = MeterChange(
                        bar=0, numerator=cur_meter[0], denominator=cur_meter[1]
                    )
                    report.add_converted(f"meter:{cur_meter[0]}/{cur_meter[1]}@bar=0")
                elif field_id == "L":
                    unit_len = _parse_abc_unit_length(val)
                elif field_id == "Q":
                    q_bpm = _parse_abc_tempo(val)
                    if q_bpm is not None and q_bpm > 0.0:
                        tempo_marks.append((0.0, q_bpm))
                        report.add_converted(f"tempo:{q_bpm:.2f}@beat=0.00")
                elif field_id == "V":
                    parts_v = val.split(None, 1)
                    vid = parts_v[0]
                    name_m = re.search(r'name="([^"]+)"', val)
                    voice_names[vid] = name_m.group(1) if name_m else vid
                elif field_id == "K":
                    cur_key = _parse_key_string(val)
                    key_sigs.append((0.0, cur_key))
                    report.add_converted(
                        f"key:{cur_key.tonic} {cur_key.mode}@beat=0.00"
                    )
                    in_body = True
                continue
            # If body starts without K: header
            in_body = True
            body_lines.append(line)
        else:
            if line.startswith(("w:", "W:")):
                _log_once(
                    "dropped",
                    "lyrics",
                    "w:",
                    "ABC lyric lines are not stored in vibewhl patterns.",
                )
                continue
            body_lines.append(line)

    if unit_len is None:
        meter_ratio = cur_meter[0] / cur_meter[1]
        unit_len = Fraction(1, 16) if meter_ratio < 0.75 else Fraction(1, 8)

    # Per-voice mutable state
    @dataclass
    class _VoiceState:
        name: str
        cursor: float = 0.0
        measure_start_cursor: float = 0.0
        measure_end_cursor: float = 0.0
        bar_idx: int = 0
        meter: tuple[int, int] = (4, 4)
        unit: Fraction = Fraction(1, 8)
        key: Key = field(default_factory=lambda: Key("C", "major"))
        key_acc: dict[str, int] = field(default_factory=dict)
        bar_acc: dict[tuple[str, int], int] = field(default_factory=dict)
        notes: list[NoteEvent] = field(default_factory=list)
        active_ties: dict[int, int] = field(default_factory=dict)
        pending_broken: str | None = None
        tuplet_remaining: int = 0
        tuplet_factor: Fraction = Fraction(1, 1)
        last_chord_indices: list[int] = field(default_factory=list)

    voices: dict[str, _VoiceState] = {}
    primary_voice_id: str | None = None

    def _get_voice(vid: str) -> _VoiceState:
        nonlocal primary_voice_id
        if primary_voice_id is None:
            primary_voice_id = vid
        if vid not in voices:
            voices[vid] = _VoiceState(
                name=voice_names.get(vid, vid),
                meter=cur_meter,
                unit=unit_len,
                key=cur_key,
                key_acc=_key_accidental_map(cur_key),
            )
        return voices[vid]

    cur_voice_id = next(iter(voice_names), "1")
    vs = _get_voice(cur_voice_id)

    def _apply_field(field_id: str, val: str, state: _VoiceState) -> _VoiceState:
        if field_id == "V":
            vid = val.split(None, 1)[0]
            name_m = re.search(r'name="([^"]+)"', val)
            if name_m:
                voice_names[vid] = name_m.group(1)
            target = _get_voice(vid)
            if name_m:
                target.name = name_m.group(1)
            return target
        if field_id == "M":
            m_pair = _parse_abc_meter(val)
            state.meter = m_pair
            if cur_voice_id == primary_voice_id:
                meter_changes[state.bar_idx] = MeterChange(
                    bar=state.bar_idx, numerator=m_pair[0], denominator=m_pair[1]
                )
                report.add_converted(
                    f"meter:{m_pair[0]}/{m_pair[1]}@bar={state.bar_idx}"
                )
        elif field_id == "L":
            state.unit = _parse_abc_unit_length(val)
        elif field_id == "K":
            k = _parse_key_string(val)
            state.key = k
            state.key_acc = _key_accidental_map(k)
            if cur_voice_id == primary_voice_id:
                key_sigs.append((round(state.cursor, 6), k))
                report.add_converted(f"key:{k.tonic} {k.mode}@beat={state.cursor:.2f}")
        elif field_id == "Q":
            q_bpm = _parse_abc_tempo(val)
            if q_bpm is not None and q_bpm > 0.0 and cur_voice_id == primary_voice_id:
                tempo_marks.append((round(state.cursor, 6), q_bpm))
                report.add_converted(f"tempo:{q_bpm:.2f}@beat={state.cursor:.2f}")
        return state

    for line in body_lines:
        # Standalone body header lines like V:2, M:3/4, K:Dm, Q:1/4=140
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            fid, fval = line[0], line[2:].strip()
            if fid == "V":
                cur_voice_id = fval.split(None, 1)[0]
            vs = _apply_field(fid, fval, vs)
            continue

        pos = 0
        n_len = len(line)
        while pos < n_len:
            ch = line[pos]
            if ch.isspace() or ch == "\\":
                pos += 1
                continue

            # Inline field [M:3/4], [K:G], [Q:1/4=120], [V:2], [L:1/16]
            m_if = _ABC_INLINE_FIELD_RE.match(line, pos)
            if m_if:
                fid, fval = m_if.group(1), m_if.group(2).strip()
                if fid == "V":
                    cur_voice_id = fval.split(None, 1)[0]
                vs = _apply_field(fid, fval, vs)
                pos = m_if.end()
                continue

            # Grace notes {...}
            m_gr = _ABC_GRACE_RE.match(line, pos)
            if m_gr:
                _log_once(
                    "dropped",
                    "ornaments",
                    "grace_notes",
                    "ABC grace notes {...} are omitted.",
                )
                pos = m_gr.end()
                continue

            # Decorations !trill! or +fermata+
            m_dec = _ABC_DECORATION_RE.match(line, pos)
            if m_dec:
                dec_name = m_dec.group(1) or m_dec.group(2) or "decoration"
                _log_once(
                    "dropped",
                    "ornaments",
                    f"!{dec_name}!",
                    f"ABC decoration !{dec_name}! is not represented in NoteEvent.",
                )
                pos = m_dec.end()
                continue

            # Guitar chord annotations "..."
            m_gc = _ABC_GUITAR_CHORD_RE.match(line, pos)
            if m_gc:
                _log_once(
                    "dropped",
                    "annotations",
                    "guitar_chords",
                    "ABC quoted chord/text annotations are omitted.",
                )
                pos = m_gc.end()
                continue

            # Voice overlay '&' (ABC v2.1: rewind cursor to start of current measure)
            if ch == "&":
                vs.measure_end_cursor = max(vs.measure_end_cursor, vs.cursor)
                vs.cursor = vs.measure_start_cursor
                vs.bar_acc.clear()
                vs.pending_broken = None
                vs.last_chord_indices = []
                pos += 1
                continue

            # Barlines
            m_bar = _ABC_BARLINE_RE.match(line, pos)
            if m_bar:
                bar_tok = m_bar.group(0)
                if ":" in bar_tok:
                    _log_once(
                        "approximated",
                        "repeats",
                        bar_tok,
                        "ABC repeat barlines are not unrolled during linear import.",
                    )
                vs.cursor = max(vs.cursor, vs.measure_end_cursor)
                vs.measure_start_cursor = vs.cursor
                vs.measure_end_cursor = vs.cursor
                vs.bar_acc.clear()
                if vs.cursor > 1e-9:
                    vs.bar_idx += 1
                pos = m_bar.end()
                continue

            # Tuplets (3, (2, etc.
            m_tup = _ABC_TUPLET_RE.match(line, pos)
            if m_tup:
                p_num = int(m_tup.group(1))
                q_default = 3 if p_num in (2, 4, 8) else 2
                q_num = int(m_tup.group(2)) if m_tup.group(2) else q_default
                r_num = int(m_tup.group(3)) if m_tup.group(3) else p_num
                vs.tuplet_remaining = r_num
                vs.tuplet_factor = Fraction(q_num, p_num)
                pos = m_tup.end()
                continue

            # Slurs ( and )
            if ch in ("(", ")"):
                _log_once(
                    "dropped",
                    "notations",
                    "slur",
                    "ABC slur markings (...) are not represented in NoteEvent.",
                )
                pos += 1
                continue

            # Single-char ornaments ~ . H L M O P S T u v
            if ch in ("~", "."):
                _log_once(
                    "dropped",
                    "ornaments",
                    ch,
                    f"ABC shorthand ornament {ch!r} is omitted.",
                )
                pos += 1
                continue

            # Tie '-'
            if ch == "-":
                for n_idx in vs.last_chord_indices:
                    n_obj = vs.notes[n_idx]
                    vs.active_ties[n_obj.pitch] = n_idx
                pos += 1
                continue

            # Broken rhythms > and <
            if ch in (">", "<"):
                vs.pending_broken = ch
                # Adjust the immediately preceding note/chord duration
                if vs.last_chord_indices:
                    scale = 1.5 if ch == ">" else 0.5
                    delta = 0.0
                    for n_idx in vs.last_chord_indices:
                        prev_n = vs.notes[n_idx]
                        new_dur = round(prev_n.duration_beats * scale, 6)
                        delta = new_dur - prev_n.duration_beats
                        vs.notes[n_idx] = prev_n.model_copy(
                            update={"duration_beats": max(1e-3, new_dur)}
                        )
                    vs.cursor += delta
                pos += 1
                continue

            # Chord stack [CEG]2 or [C2E4G]
            m_ch = _ABC_CHORD_RE.match(line, pos)
            if m_ch:
                inner = m_ch.group(1)
                outer_dur = _parse_abc_duration(m_ch.group(2))
                chord_notes_raw = list(_ABC_NOTE_RE.finditer(inner))
                if chord_notes_raw:
                    tuplet_scale = Fraction(1, 1)
                    if vs.tuplet_remaining > 0:
                        tuplet_scale = vs.tuplet_factor
                        vs.tuplet_remaining -= 1
                    broken_scale = 1.0
                    if vs.pending_broken is not None:
                        broken_scale = 0.5 if vs.pending_broken == ">" else 1.5
                        vs.pending_broken = None

                    first_dur_beats = (
                        float(
                            _parse_abc_duration(chord_notes_raw[0].group(4))
                            * outer_dur
                            * vs.unit
                            * 4
                            * tuplet_scale
                        )
                        * broken_scale
                    )

                    new_indices: list[int] = []
                    for nm in chord_notes_raw:
                        midi_p = _abc_note_to_midi(
                            nm.group(1),
                            nm.group(2),
                            nm.group(3),
                            vs.key_acc,
                            vs.bar_acc,
                        )
                        note_dur_beats = (
                            float(
                                _parse_abc_duration(nm.group(4))
                                * outer_dur
                                * vs.unit
                                * 4
                                * tuplet_scale
                            )
                            * broken_scale
                        )
                        if midi_p in vs.active_ties:
                            prev_idx = vs.active_ties.pop(midi_p)
                            prev_n = vs.notes[prev_idx]
                            vs.notes[prev_idx] = prev_n.model_copy(
                                update={
                                    "duration_beats": round(
                                        prev_n.duration_beats + note_dur_beats, 6
                                    )
                                }
                            )
                            new_indices.append(prev_idx)
                        else:
                            vs.notes.append(
                                NoteEvent(
                                    pitch=midi_p,
                                    start_beat=round(vs.cursor, 6),
                                    duration_beats=round(max(1e-3, note_dur_beats), 6),
                                    velocity=90,
                                    channel=0,
                                )
                            )
                            new_indices.append(len(vs.notes) - 1)
                    vs.last_chord_indices = new_indices
                    vs.cursor += first_dur_beats
                    vs.measure_end_cursor = max(vs.measure_end_cursor, vs.cursor)
                pos = m_ch.end()
                continue

            # Rest z, Z, x
            m_rest = _ABC_REST_RE.match(line, pos)
            if m_rest:
                r_sym = m_rest.group(1)
                r_dur = _parse_abc_duration(m_rest.group(2))
                if r_sym == "Z":
                    bar_beats = vs.meter[0] * (4.0 / vs.meter[1])
                    dur_beats = float(r_dur) * bar_beats
                    vs.bar_idx += round(float(r_dur))
                else:
                    dur_frac = r_dur * vs.unit * 4
                    if vs.tuplet_remaining > 0:
                        dur_frac *= vs.tuplet_factor
                        vs.tuplet_remaining -= 1
                    dur_beats = float(dur_frac)
                vs.pending_broken = None
                vs.last_chord_indices = []
                vs.cursor += dur_beats
                vs.measure_end_cursor = max(vs.measure_end_cursor, vs.cursor)
                if r_sym == "Z":
                    vs.measure_start_cursor = vs.cursor
                pos = m_rest.end()
                continue

            # Single note
            m_note = _ABC_NOTE_RE.match(line, pos)
            if m_note:
                midi_p = _abc_note_to_midi(
                    m_note.group(1),
                    m_note.group(2),
                    m_note.group(3),
                    vs.key_acc,
                    vs.bar_acc,
                )
                dur_frac = _parse_abc_duration(m_note.group(4)) * vs.unit * 4
                if vs.tuplet_remaining > 0:
                    dur_frac *= vs.tuplet_factor
                    vs.tuplet_remaining -= 1
                dur_beats = float(dur_frac)
                if vs.pending_broken is not None:
                    dur_beats *= 0.5 if vs.pending_broken == ">" else 1.5
                    vs.pending_broken = None

                if midi_p in vs.active_ties:
                    prev_idx = vs.active_ties.pop(midi_p)
                    prev_n = vs.notes[prev_idx]
                    vs.notes[prev_idx] = prev_n.model_copy(
                        update={
                            "duration_beats": round(
                                prev_n.duration_beats + dur_beats, 6
                            )
                        }
                    )
                    vs.last_chord_indices = [prev_idx]
                else:
                    vs.notes.append(
                        NoteEvent(
                            pitch=midi_p,
                            start_beat=round(vs.cursor, 6),
                            duration_beats=round(max(1e-3, dur_beats), 6),
                            velocity=90,
                            channel=0,
                        )
                    )
                    vs.last_chord_indices = [len(vs.notes) - 1]
                vs.cursor += dur_beats
                vs.measure_end_cursor = max(vs.measure_end_cursor, vs.cursor)
                pos = m_note.end()
                continue

            # Unrecognized character: skip safely
            pos += 1

    parts_out: dict[str, list[NoteEvent]] = {}
    for vid, vstate in voices.items():
        pname = vstate.name if vstate.name not in parts_out else f"{vstate.name}_{vid}"
        vstate.notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        parts_out[pname] = vstate.notes
        report.add_converted(f"part:{pname} ({len(vstate.notes)} notes)")

    initial_bpm, tempo_points = _tempo_steps_to_timeline_points(tempo_marks)
    meter_map: MeterMap | None = None
    beats_per_bar = cur_meter[0]
    if meter_changes:
        if 0 not in meter_changes:
            meter_changes[0] = MeterChange(
                bar=0, numerator=cur_meter[0], denominator=cur_meter[1]
            )
        ordered_mc = tuple(meter_changes[b] for b in sorted(meter_changes))
        meter_map = MeterMap(changes=ordered_mc)
        beats_per_bar = ordered_mc[0].numerator

    score = ScoreData(
        parts=parts_out,
        bpm=initial_bpm,
        beats_per_bar=beats_per_bar,
        tempo_points=tempo_points,
        key_signatures=key_sigs,
        meter_map=meter_map,
        title=title,
        composer=composer,
    )
    return score, report


def _format_abc_duration(beats: float, unit_beats: float) -> str:
    frac = Fraction(beats / unit_beats).limit_denominator(16)
    if frac == 1:
        return ""
    if frac.denominator == 1:
        return str(frac.numerator)
    if frac.numerator == 1:
        return f"/{frac.denominator}"
    return f"{frac.numerator}/{frac.denominator}"


def _format_abc_pitch(
    midi: int,
    key_acc: dict[str, int],
    bar_acc: dict[tuple[str, int], int],
    *,
    prefer_flats: bool,
) -> str:
    step, alter, octave = _midi_to_step_alter_octave(midi, prefer_flats=prefer_flats)
    expected = bar_acc.get((step, octave), key_acc.get(step, 0))
    prefix = ""
    if alter != expected:
        acc_str_map = {-2: "__", -1: "_", 0: "=", 1: "^", 2: "^^"}
        prefix = acc_str_map.get(alter, "")
        bar_acc[(step, octave)] = alter

    if octave <= 4:
        letter = step.upper()
        oct_mod = "," * (4 - octave)
    else:
        letter = step.lower()
        oct_mod = "'" * (octave - 5)
    return f"{prefix}{letter}{oct_mod}"


def _format_abc_key(key: Key) -> str:
    mode_l = key.mode.lower()
    if mode_l in ("minor", "aeolian", "natural_minor"):
        return f"{key.tonic}m"
    if mode_l == "major":
        return key.tonic
    return f"{key.tonic}{mode_l[:3]}"


def format_abc(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> tuple[str, InterchangeReport]:
    """Serialize a ``ScoreData`` / ``MidiData`` / ``Pattern`` to ABC v2.1 text + ``InterchangeReport``."""
    score = _coerce_score_data(
        source, timeline=timeline, bpm=bpm, key=key, title=title, composer=composer
    )
    report = InterchangeReport(format="abc", direction="export")

    measures = _measure_boundaries(score)
    tempo_by_bar = _extract_tempo_changes(score)
    key_by_bar = _extract_key_changes(score)
    first_num, first_den = measures[0][3], measures[0][4]
    first_key = key_by_bar.get(0, Key("C", "major"))
    unit_beats = 0.5  # L:1/8 -> 0.5 quarter-note beats per unit

    lines: list[str] = [
        "X:1",
        f"T:{score.title or 'Untitled'}",
    ]
    if score.composer:
        lines.append(f"C:{score.composer}")
    lines.append(f"M:{first_num}/{first_den}")
    lines.append("L:1/8")
    bpm_str = f"{tempo_by_bar.get(0, score.bpm):.2f}".rstrip("0").rstrip(".")
    lines.append(f"Q:1/4={bpm_str}")
    lines.append(f"K:{_format_abc_key(first_key)}")

    part_items = list(score.parts.items()) or [("Part 1", [])]
    multi_voice = len(part_items) > 1
    seen_export_issues: set[str] = set()

    if (
        not _is_diatonic_church_mode(first_key.mode)
        and f"key_mode:{first_key.mode}" not in seen_export_issues
    ):
        seen_export_issues.add(f"key_mode:{first_key.mode}")
        report.add_approximated(
            "key",
            f"{first_key.tonic} {first_key.mode}",
            f"Non-diatonic mode {first_key.mode!r} approximated to diatonic key signature in ABC export.",
        )

    for p_idx, (pname, raw_notes) in enumerate(part_items, start=1):
        if multi_voice:
            safe_name = pname.replace('"', "'")
            lines.append(f'V:{p_idx} name="{safe_name}"')

        _audit_unsupported_note_fields(
            raw_notes, report, seen_export_issues, target_format="abc"
        )

        # Slice notes across barlines with tie flags.
        per_measure: list[list[tuple[float, float, int, bool]]] = [
            [] for _ in range(len(measures))
        ]
        for note in raw_notes:
            n_start = float(note.start_beat)
            n_end = n_start + float(note.duration_beats)
            spans: list[tuple[int, float, float]] = []
            for m_idx, m_start, m_len, _, _ in measures:
                m_end = m_start + m_len
                if n_end <= m_start + 1e-6 or n_start >= m_end - 1e-6:
                    continue
                seg_start = max(n_start, m_start) - m_start
                seg_end = min(n_end, m_end) - m_start
                spans.append((m_idx, seg_start, max(0.0625, seg_end - seg_start)))
            for s_idx, (m_idx, seg_s, seg_d) in enumerate(spans):
                tie_out = s_idx < len(spans) - 1
                per_measure[m_idx].append((seg_s, seg_d, note.pitch, tie_out))

        active_key = first_key
        prev_meter = (first_num, first_den)
        bar_strs: list[str] = []

        for m_idx, _m_start, m_len, num, den in measures:
            prefix_tokens: list[str] = []
            if m_idx > 0 and (num, den) != prev_meter:
                prefix_tokens.append(f"[M:{num}/{den}]")
                prev_meter = (num, den)
            if m_idx > 0 and m_idx in key_by_bar:
                active_key = key_by_bar[m_idx]
                if (
                    not _is_diatonic_church_mode(active_key.mode)
                    and f"key_mode:{active_key.mode}" not in seen_export_issues
                ):
                    seen_export_issues.add(f"key_mode:{active_key.mode}")
                    report.add_approximated(
                        "key",
                        f"{active_key.tonic} {active_key.mode}",
                        f"Non-diatonic mode {active_key.mode!r} approximated to diatonic key signature in ABC export.",
                    )
                prefix_tokens.append(f"[K:{_format_abc_key(active_key)}]")
            if p_idx == 1 and m_idx > 0 and m_idx in tempo_by_bar:
                tb = f"{tempo_by_bar[m_idx]:.2f}".rstrip("0").rstrip(".")
                prefix_tokens.append(f"[Q:1/4={tb}]")

            key_acc = _key_accidental_map(active_key)
            fifths_now, _ = _key_to_fifths(active_key)
            prefer_flats = fifths_now < 0

            # Group simultaneous events that share exact start, duration, and tie flag
            # into chords, then partition unequal-duration chords and overlapping notes
            # into non-overlapping ABC v2.1 voice overlay lanes ('&').
            chord_groups: dict[
                tuple[int, int, bool], list[tuple[float, float, int, bool]]
            ] = {}
            for ev in per_measure[m_idx]:
                gkey = (round(ev[0] * 64), round(ev[1] * 64), ev[3])
                chord_groups.setdefault(gkey, []).append(ev)

            ordered_groups = sorted(
                chord_groups.values(),
                key=lambda grp: (grp[0][0], -grp[0][1], min(e[2] for e in grp)),
            )

            lanes: list[list[list[tuple[float, float, int, bool]]]] = []
            lane_ends: list[float] = []
            for grp in ordered_groups:
                ev_start = grp[0][0]
                ev_end = ev_start + grp[0][1]
                placed = False
                for l_idx, l_end in enumerate(lane_ends):
                    if ev_start >= l_end - 1e-4:
                        lanes[l_idx].append(grp)
                        lane_ends[l_idx] = ev_end
                        placed = True
                        break
                if not placed:
                    lanes.append([grp])
                    lane_ends.append(ev_end)

            if not lanes:
                empty_tokens = list(prefix_tokens)
                empty_tokens.append(f"z{_format_abc_duration(m_len, unit_beats)}")
                bar_strs.append(" ".join(empty_tokens))
                continue

            lane_strs: list[str] = []
            for l_idx, lane_groups in enumerate(lanes):
                bar_acc: dict[tuple[str, int], int] = {}
                tokens: list[str] = list(prefix_tokens) if l_idx == 0 else []
                cursor = 0.0
                for grp in lane_groups:
                    evs = sorted(grp, key=lambda x: x[2])
                    ev_start = evs[0][0]
                    ev_dur = evs[0][1]
                    if ev_start > cursor + 1e-4:
                        gap = ev_start - cursor
                        tokens.append(f"z{_format_abc_duration(gap, unit_beats)}")
                        cursor = ev_start
                    tie_suffix = "-" if evs[0][3] else ""
                    dur_tok = _format_abc_duration(ev_dur, unit_beats)
                    if len(evs) == 1:
                        p_tok = _format_abc_pitch(
                            evs[0][2], key_acc, bar_acc, prefer_flats=prefer_flats
                        )
                        tokens.append(f"{p_tok}{dur_tok}{tie_suffix}")
                    else:
                        inner = "".join(
                            _format_abc_pitch(
                                e[2], key_acc, bar_acc, prefer_flats=prefer_flats
                            )
                            for e in evs
                        )
                        tokens.append(f"[{inner}]{dur_tok}{tie_suffix}")
                    cursor = ev_start + ev_dur

                if l_idx == 0 and cursor < m_len - 1e-4:
                    rem = m_len - cursor
                    tokens.append(f"z{_format_abc_duration(rem, unit_beats)}")
                lane_strs.append(" ".join(tokens))

            bar_strs.append(" & ".join(lane_strs))

        lines.append(" | ".join(bar_strs) + " |]")
        report.add_converted(f"part:{pname} ({len(raw_notes)} notes)")

    return "\n".join(lines) + "\n", report


def import_abc(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Import an ABC notation ``.abc`` file into ``(ScoreData, InterchangeReport)``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ABC score file not found: {str(p)!r}")
    text = p.read_text(encoding="utf-8")
    return parse_abc(text)


def export_abc(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    path: Path | str,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> InterchangeReport:
    """Export a score to an ABC notation ``.abc`` file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    abc_str, report = format_abc(
        source,
        timeline=timeline,
        bpm=bpm,
        key=key,
        title=title,
        composer=composer,
    )
    p.write_text(abc_str, encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------


def _midi_to_lily_pitch(midi_pitch: int) -> str:
    """Convert MIDI pitch (0..127) to LilyPond absolute pitch token (e.g. 60 -> c')."""
    names = ("c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b")
    pc = int(midi_pitch) % 12
    octave = (int(midi_pitch) // 12) - 4  # middle C (60) -> octave 1 -> c'
    if octave > 0:
        oct_mark = "'" * octave
    elif octave < 0:
        oct_mark = "," * (-octave)
    else:
        oct_mark = ""
    return f"{names[pc]}{oct_mark}"


def _beats_to_lily_dur(beats: float) -> str:
    """Quantize beat duration to closest standard LilyPond duration token."""
    table = (
        (4.0, "1"),
        (3.0, "2."),
        (2.0, "2"),
        (1.5, "4."),
        (1.0, "4"),
        (0.75, "8."),
        (0.5, "8"),
        (0.375, "16."),
        (0.25, "16"),
        (0.125, "32"),
    )
    b = max(0.125, float(beats))
    best = min(table, key=lambda pair: abs(pair[0] - b))
    return best[1]


def format_lilypond(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> tuple[str, InterchangeReport]:
    """Serialize a score to a pure-Python LilyPond (``.ly``) document."""
    score = _coerce_score_data(
        source, timeline=timeline, bpm=bpm, key=key, title=title, composer=composer
    )
    report = InterchangeReport(format="lilypond", direction="export")
    lines: list[str] = ['\\version "2.24.0"', ""]
    if score.title or score.composer:
        lines.append("\\header {")
        if score.title:
            lines.append(f'  title = "{score.title}"')
        if score.composer:
            lines.append(f'  composer = "{score.composer}"')
        lines.append("}")
        lines.append("")
    lines.append("\\score {")
    lines.append("  <<")
    for part_name, notes in score.parts.items():
        tokens: list[str] = [
            f"\\tempo 4 = {round(score.bpm)}",
            f"\\time {int(score.beats_per_bar)}/4",
        ]
        sorted_notes = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
        cursor = 0.0
        idx = 0
        while idx < len(sorted_notes):
            sb = float(sorted_notes[idx].start_beat)
            if sb > cursor + 1e-3:
                tokens.append(f"r{_beats_to_lily_dur(sb - cursor)}")
                cursor = sb
            # Group simultaneous notes into a LilyPond chord <...>
            chord_group = [sorted_notes[idx]]
            idx += 1
            while (
                idx < len(sorted_notes)
                and abs(float(sorted_notes[idx].start_beat) - sb) < 1e-3
            ):
                chord_group.append(sorted_notes[idx])
                idx += 1
            dur_b = max(0.125, float(chord_group[0].duration_beats))
            dur_tok = _beats_to_lily_dur(dur_b)
            if len(chord_group) == 1:
                tokens.append(f"{_midi_to_lily_pitch(chord_group[0].pitch)}{dur_tok}")
            else:
                pitches = " ".join(_midi_to_lily_pitch(n.pitch) for n in chord_group)
                tokens.append(f"<{pitches}>{dur_tok}")
            cursor = sb + dur_b
        lines.append(f'    \\new Staff \\with {{ instrumentName = "{part_name}" }} {{')
        lines.append("      " + " ".join(tokens))
        lines.append("    }")
        report.add_converted(f"part:{part_name}:{len(sorted_notes)}_notes")
    lines.append("  >>")
    lines.append("  \\layout { }")
    lines.append("}")
    return "\n".join(lines) + "\n", report


def export_lilypond(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    path: Path | str,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> InterchangeReport:
    """Write a pure-Python LilyPond (``.ly``) file to ``path``."""
    text, report = format_lilypond(
        source, timeline=timeline, bpm=bpm, key=key, title=title, composer=composer
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return report


_LY_PITCH_RE = re.compile(r"^([a-g])(isis|eses|is|es)?([',]*)$")
_LY_NOTE_RE = re.compile(r"^(<[^>]+>|[a-gr](?:isis|eses|is|es)?[',]*)(\d+\.*)?")
_LY_STEP_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_LY_ACC_SEMI = {"": 0, "is": 1, "es": -1, "isis": 2, "eses": -2}


def _parse_lily_pitch(tok: str) -> int | None:
    m = _LY_PITCH_RE.match(tok.strip())
    if not m:
        return None
    step, acc, oct_str = m.group(1), m.group(2) or "", m.group(3) or ""
    octave = 4 + oct_str.count("'") - oct_str.count(",")
    midi = (octave - 1) * 12 + _LY_STEP_PC[step] + _LY_ACC_SEMI.get(acc, 0)
    return max(0, min(127, midi))


def _parse_lily_dur(dur_tok: str | None, last_beats: float) -> float:
    if not dur_tok:
        return last_beats
    dots = dur_tok.count(".")
    num_s = dur_tok.rstrip(".")
    if not num_s.isdigit():
        return last_beats
    base = 4.0 / max(1, int(num_s))
    add = base * 0.5
    for _ in range(dots):
        base += add
        add *= 0.5
    return base


def parse_lilypond(text: str) -> tuple[ScoreData, InterchangeReport]:
    """Parse a pure-Python subset of LilyPond (``.ly``) into ``ScoreData``."""
    report = InterchangeReport(format="lilypond", direction="import")
    title = ""
    composer = ""
    m_title = re.search(r'title\s*=\s*"([^"]*)"', text)
    if m_title:
        title = m_title.group(1)
    m_comp = re.search(r'composer\s*=\s*"([^"]*)"', text)
    if m_comp:
        composer = m_comp.group(1)

    bpm = 120.0
    m_tempo = re.search(r"\\tempo\s+\d+\s*=\s*(\d+(?:\.\d+)?)", text)
    if m_tempo:
        bpm = float(m_tempo.group(1))
    beats_per_bar = 4
    m_time = re.search(r"\\time\s+(\d+)/(\d+)", text)
    if m_time:
        beats_per_bar = max(
            1, round(int(m_time.group(1)) * (4.0 / int(m_time.group(2))))
        )

    # Extract staff blocks or fall back to full document body
    staff_matches = list(
        re.finditer(
            r'\\new\s+Staff(?:\s+\\with\s*\{\s*instrumentName\s*=\s*"([^"]*)"\s*\})?\s*\{([^{}]*)\}',
            text,
            flags=re.DOTALL,
        )
    )
    raw_parts: list[tuple[str, str]] = []
    if staff_matches:
        for i, sm in enumerate(staff_matches):
            pname = sm.group(1) or f"part_{i + 1}"
            raw_parts.append((pname, sm.group(2)))
    else:
        raw_parts.append(("part_1", text))

    parts: dict[str, list[NoteEvent]] = {}
    for pname, body in raw_parts:
        # Strip comments and simple LilyPond commands
        cleaned = re.sub(r"%[^\n]*", " ", body)
        cleaned = re.sub(
            r"\\(?:tempo\s+\d+\s*=\s*\d+(?:\.\d+)?|time\s+\d+/\d+|key\s+\w+\s+\\\w+|clef\s+\w+|version\s+\"[^\"]*\")",
            " ",
            cleaned,
        )
        # Tokenize chords <...> or whitespace-separated tokens
        tokens = re.findall(r"<[^>]+>\d*\.*|\S+", cleaned)
        notes: list[NoteEvent] = []
        cursor = 0.0
        last_dur = 1.0
        for tok in tokens:
            if tok.startswith(("\\", "{", "}", "<<", ">>", "|")):
                continue
            m = _LY_NOTE_RE.match(tok)
            if not m:
                continue
            head, dur_tok = m.group(1), m.group(2)
            dur = _parse_lily_dur(dur_tok, last_dur)
            last_dur = dur
            if head == "r":
                cursor += dur
                continue
            if head.startswith("<") and head.endswith(">"):
                for p_tok in head[1:-1].split():
                    midi = _parse_lily_pitch(p_tok)
                    if midi is not None:
                        notes.append(
                            NoteEvent(
                                pitch=midi,
                                start_beat=cursor,
                                duration_beats=dur,
                                velocity=96,
                            )
                        )
                cursor += dur
            else:
                midi = _parse_lily_pitch(head)
                if midi is not None:
                    notes.append(
                        NoteEvent(
                            pitch=midi,
                            start_beat=cursor,
                            duration_beats=dur,
                            velocity=96,
                        )
                    )
                    cursor += dur
        parts[pname] = notes
        report.add_converted(f"part:{pname}:{len(notes)}_notes")

    return (
        ScoreData(
            parts=parts,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            title=title,
            composer=composer,
        ),
        report,
    )


def import_lilypond(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Read and parse a LilyPond (``.ly``) file into ``ScoreData``."""
    return parse_lilypond(Path(path).read_text(encoding="utf-8"))


def import_score(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Import a ``.musicxml``, ``.xml``, ``.mxl``, ``.abc``, or ``.ly`` score file."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".musicxml", ".xml", ".mxl"):
        return import_musicxml(p)
    if suffix == ".abc":
        return import_abc(p)
    if suffix == ".ly":
        return import_lilypond(p)
    raise ValueError(
        f"Unsupported score file extension {suffix!r}; expected .musicxml, .xml, .mxl, .abc, or .ly."
    )


def export_score(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    path: Path | str,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
    **kwargs: Any,
) -> InterchangeReport:
    """Export a score to ``.musicxml``, ``.xml``, ``.mxl``, ``.abc``, or ``.ly`` based on file extension."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".musicxml", ".xml", ".mxl"):
        return export_musicxml(
            source,
            p,
            timeline=timeline,
            bpm=bpm,
            key=key,
            title=title,
            composer=composer,
            **kwargs,
        )
    if suffix == ".abc":
        return export_abc(
            source,
            p,
            timeline=timeline,
            bpm=bpm,
            key=key,
            title=title,
            composer=composer,
        )
    if suffix == ".ly":
        return export_lilypond(
            source,
            p,
            timeline=timeline,
            bpm=bpm,
            key=key,
            title=title,
            composer=composer,
        )
    raise ValueError(
        f"Unsupported score file extension {suffix!r}; expected .musicxml, .xml, .mxl, .abc, or .ly."
    )
