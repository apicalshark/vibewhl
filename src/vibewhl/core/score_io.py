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

from vibewhl.core._archive_security import (
    parse_xml_bytes_safe,
    read_zip_member_bounded,
    validate_zip_member_path,
)
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_io import KeySignatureEvent, MidiData
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import NoteEvent, Timeline, _build_timeline
from vibewhl.theory.harmony import Key
from vibewhl.theory.meter import VALID_DENOMINATORS, MeterChange, MeterMap

__all__ = [
    "ScoreData",
    "export_abc",
    "export_lilypond",
    "export_musescore",
    "export_musicxml",
    "export_score",
    "format_abc",
    "format_lilypond",
    "format_musescore",
    "format_musicxml",
    "import_abc",
    "import_lilypond",
    "import_musescore",
    "import_musicxml",
    "import_score",
    "parse_abc",
    "parse_lilypond",
    "parse_musescore",
    "parse_musicxml",
]

# Security limits for untrusted .mxl ZIP/XML archives (matching core/dawproject.py)
_MAX_MXL_MEMBERS = 2048
_MAX_MXL_ENTRY_BYTES = 16 * 1024 * 1024  # 16 MiB per archive entry
_MAX_MXL_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB cumulative uncompressed
_MAX_XML_BYTES = 16 * 1024 * 1024  # 16 MiB per XML document


def _read_file_bytes_bounded(
    path: Path,
    *,
    max_bytes: int = _MAX_XML_BYTES,
    label: str = "score file",
) -> bytes:
    """Read at most ``max_bytes`` from ``path``, failing fast before buffering oversized files."""
    st_size = path.stat().st_size
    if st_size > max_bytes:
        raise ParameterValidationError(
            f"{label} '{path}' is {st_size} bytes, exceeding maximum allowed size of {max_bytes} bytes.",
            parameter="path",
            value=str(path),
        )
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ParameterValidationError(
            f"{label} '{path}' exceeds maximum allowed size of {max_bytes} bytes.",
            parameter="path",
            value=str(path),
        )
    return data


def _validate_text_size_bounded(
    text: str,
    *,
    max_bytes: int = _MAX_XML_BYTES,
    label: str = "score text",
) -> None:
    """Reject text score inputs whose UTF-8 byte length exceeds ``max_bytes``."""
    if len(text) > max_bytes or len(text.encode("utf-8")) > max_bytes:
        raise ParameterValidationError(
            f"{label} exceeds maximum allowed size of {max_bytes} bytes.",
            parameter="text",
        )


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
_UNSET_COPY_ARG: Any = object()


def _assemble_imported_score(
    *,
    parts: dict[str, list[NoteEvent]],
    bpm: float,
    meter_changes: dict[int, MeterChange] | None = None,
    default_meter: tuple[int, int] = (4, 4),
    tempo_points: list[tuple[float, float]] | None = None,
    key_signatures: list[tuple[float, Key]] | None = None,
    title: str = "",
    composer: str = "",
    lyrics: list[dict[str, Any]] | None = None,
    part_transpositions: dict[str, dict[str, int]] | None = None,
    is_sounding_pitch: bool = True,
) -> ScoreData:
    """Assemble a ``ScoreData`` from parsed importer artifacts and meter changes."""
    meter_map: MeterMap | None = None
    beats_per_bar = int(default_meter[0])
    if meter_changes:
        mc = dict(meter_changes)
        if 0 not in mc:
            mc[0] = MeterChange(
                bar=0,
                numerator=int(default_meter[0]),
                denominator=int(default_meter[1]),
            )
        ordered_mc = tuple(mc[b] for b in sorted(mc))
        meter_map = MeterMap(changes=ordered_mc)
        beats_per_bar = ordered_mc[0].numerator
    return ScoreData(
        parts=parts,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        tempo_points=list(tempo_points) if tempo_points else [],
        key_signatures=list(key_signatures) if key_signatures else [],
        meter_map=meter_map,
        title=title,
        composer=composer,
        lyrics=list(lyrics) if lyrics else [],
        part_transpositions=(dict(part_transpositions) if part_transpositions else {}),
        is_sounding_pitch=is_sounding_pitch,
    )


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
    part_transpositions: dict[str, dict[str, int]] = field(default_factory=dict)
    is_sounding_pitch: bool = True

    def _apply_transposition(self, *, to_sounding: bool) -> ScoreData:
        if to_sounding == self.is_sounding_pitch or not self.part_transpositions:
            return self
        sign = 1 if to_sounding else -1
        new_parts: dict[str, list[NoteEvent]] = {}
        for part_name, notes in self.parts.items():
            tr = self.part_transpositions.get(part_name)
            semitones = (
                sign
                * (int(tr.get("chromatic", 0)) + 12 * int(tr.get("octave_change", 0)))
                if tr
                else 0
            )
            if semitones == 0:
                new_parts[part_name] = [n.model_copy(deep=True) for n in notes]
            else:
                shifted: list[NoteEvent] = []
                for n in notes:
                    cp = n.model_copy(deep=True)
                    cp.pitch = max(0, min(127, int(cp.pitch) + semitones))
                    shifted.append(cp)
                new_parts[part_name] = shifted
        return self._copy_with(parts=new_parts, is_sounding_pitch=to_sounding)

    def _copy_with(
        self,
        *,
        parts: dict[str, list[NoteEvent]] | None = None,
        bpm: float | None = None,
        beats_per_bar: int | None = None,
        tempo_points: list[tuple[float, float]] | None = None,
        key_signatures: list[tuple[float, Key]] | None = None,
        meter_map: Any = _UNSET_COPY_ARG,
        title: str | None = None,
        composer: str | None = None,
        repeats: list[Any] | None = None,
        voltas: list[Any] | None = None,
        chord_symbols: list[Any] | None = None,
        articulations: list[Any] | None = None,
        hairpins: list[Any] | None = None,
        ornaments: list[Any] | None = None,
        lyrics: list[dict[str, Any]] | None = None,
        part_transpositions: dict[str, dict[str, int]] | None = None,
        is_sounding_pitch: bool | None = None,
    ) -> ScoreData:
        """Return a new ``ScoreData`` cloning mutable metadata with selective overrides."""
        return ScoreData(
            parts=self.parts if parts is None else parts,
            bpm=self.bpm if bpm is None else bpm,
            beats_per_bar=(
                self.beats_per_bar if beats_per_bar is None else beats_per_bar
            ),
            tempo_points=(
                list(self.tempo_points) if tempo_points is None else tempo_points
            ),
            key_signatures=(
                list(self.key_signatures) if key_signatures is None else key_signatures
            ),
            meter_map=(self.meter_map if meter_map is _UNSET_COPY_ARG else meter_map),
            title=self.title if title is None else title,
            composer=self.composer if composer is None else composer,
            repeats=list(self.repeats) if repeats is None else repeats,
            voltas=list(self.voltas) if voltas is None else voltas,
            chord_symbols=(
                list(self.chord_symbols) if chord_symbols is None else chord_symbols
            ),
            articulations=(
                list(self.articulations) if articulations is None else articulations
            ),
            hairpins=list(self.hairpins) if hairpins is None else hairpins,
            ornaments=list(self.ornaments) if ornaments is None else ornaments,
            lyrics=[dict(ly) for ly in self.lyrics] if lyrics is None else lyrics,
            part_transpositions=(
                {k: dict(v) for k, v in self.part_transpositions.items()}
                if part_transpositions is None
                else part_transpositions
            ),
            is_sounding_pitch=(
                self.is_sounding_pitch
                if is_sounding_pitch is None
                else is_sounding_pitch
            ),
        )

    def to_sounding_pitch(self) -> ScoreData:
        """Return a ``ScoreData`` with transposing parts shifted to sounding (concert) pitch."""
        return self._apply_transposition(to_sounding=True)

    def to_written_pitch(self) -> ScoreData:
        """Return a ``ScoreData`` with transposing parts shifted to written pitch."""
        return self._apply_transposition(to_sounding=False)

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

        # Unroll lyrics in repeated regions (matching note repeat/volta expansion)
        new_lyrics: list[dict[str, Any]] = []
        if self.lyrics:
            l_offset = 0.0
            l_cursor = 0.0
            for rep in sorted_reps:
                rs = float(rep.get("start_beat", 0.0))
                re_b = float(rep.get("end_beat", rs))
                times = max(1, int(rep.get("times", 2)))
                if re_b <= rs:
                    continue
                for ly in self.lyrics:
                    lb = float(ly.get("beat", 0.0))
                    if l_cursor <= lb < rs:
                        cp_ly = dict(ly)
                        cp_ly["beat"] = round(lb + l_offset, 6)
                        new_lyrics.append(cp_ly)
                span = re_b - rs
                seg_lyrics = [
                    ly for ly in self.lyrics if rs <= float(ly.get("beat", 0.0)) < re_b
                ]
                rep_voltas = [
                    v
                    for v in self.voltas
                    if float(v.get("start_beat", -1.0)) >= rs
                    and float(v.get("end_beat", -1.0)) <= re_b + 1e-6
                ]
                for pass_idx in range(1, times + 1):
                    for ly in seg_lyrics:
                        lb = float(ly.get("beat", 0.0))
                        skip = False
                        for v in rep_voltas:
                            vs = float(v["start_beat"])
                            ve = float(v["end_beat"])
                            endings = v.get("endings", (1,))
                            if vs <= lb < ve and pass_idx not in endings:
                                skip = True
                                break
                        if skip:
                            continue
                        cp_ly = dict(ly)
                        cp_ly["beat"] = round(lb + l_offset + (pass_idx - 1) * span, 6)
                        new_lyrics.append(cp_ly)
                l_offset += (times - 1) * span
                l_cursor = re_b
            for ly in self.lyrics:
                lb = float(ly.get("beat", 0.0))
                if lb >= l_cursor:
                    cp_ly = dict(ly)
                    cp_ly["beat"] = round(lb + l_offset, 6)
                    new_lyrics.append(cp_ly)
            new_lyrics.sort(
                key=lambda x: (
                    str(x.get("part", "")),
                    int(x.get("verse", 1)),
                    float(x.get("beat", 0.0)),
                )
            )

        return self._copy_with(
            parts=new_parts,
            repeats=[],
            voltas=[],
            lyrics=new_lyrics,
        )

    def realize_expression(
        self,
        *,
        articulation_map: Any | None = None,
    ) -> ScoreData:
        """Apply articulations (staccato/accent/tenuto/marcato or ``articulation_map``) and hairpins to note velocities & durations."""
        has_note_arts = any(
            n.articulation is not None for notes in self.parts.values() for n in notes
        )
        if (
            not self.articulations
            and not self.hairpins
            and (articulation_map is None or not has_note_arts)
        ):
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
                        if (
                            articulation_map is not None
                            and articulation_map.get_rule(kind) is not None
                        ):
                            cp = cp.model_copy(update={"articulation": kind})
                        elif kind == "staccato":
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
            if articulation_map is not None:
                realized, _ = articulation_map.realize_events(realized)
            new_parts[part_name] = realized
        return self._copy_with(parts=new_parts)

    def to_timeline(self) -> Timeline:
        """Build a ``Timeline`` preserving tempo marks and ``MeterMap`` changes."""
        return _build_timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=self.tempo_points,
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
        return source._copy_with(
            bpm=eff_bpm,
            beats_per_bar=(
                timeline.beats_per_bar if timeline is not None else source.beats_per_bar
            ),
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
    raise TypeValidationError(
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
    _fmt_labels = {
        "musicxml": "MusicXML",
        "abc": "ABC",
        "lilypond": "LilyPond",
        "musescore": "MuseScore",
    }
    fmt_label = _fmt_labels.get(target_format, target_format)
    _default_vel = {"abc": 90, "lilypond": 96, "musescore": 85}
    for n in notes:
        if target_format in ("abc", "lilypond", "musescore"):
            dvel = _default_vel[target_format]
            if n.velocity != dvel and "velocity" not in seen_issues:
                seen_issues.add("velocity")
                report.add_dropped(
                    "dynamics",
                    "velocity",
                    f"Per-note MIDI velocity is not encoded in {fmt_label} export.",
                )
            ch_unsupported = (
                n.channel not in (0, 9)
                if target_format == "musescore"
                else n.channel != 0
            )
            if ch_unsupported and "channel" not in seen_issues:
                seen_issues.add("channel")
                report.add_dropped(
                    "channel",
                    "channel",
                    f"Non-zero MIDI channel is not encoded in {fmt_label} export.",
                )
            if abs(n.fine_pitch_cents) > 1e-6 and "fine_pitch_cents" not in seen_issues:
                seen_issues.add("fine_pitch_cents")
                report.add_dropped(
                    "expression",
                    "fine_pitch_cents",
                    f"Microtonal fine_pitch_cents is omitted in {fmt_label} export.",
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
        if n.articulation is not None and "note_articulation" not in seen_issues:
            seen_issues.add("note_articulation")
            report.add_dropped(
                "articulations",
                "NoteEvent.articulation",
                f"Per-note articulation ({n.articulation!r}) is omitted in {fmt_label} export.",
            )


def _audit_dropped_score_metadata(
    score: ScoreData,
    report: InterchangeReport,
    *,
    target_format: str,
) -> None:
    """Record explicit InterchangeReport drops for unsupported ScoreData metadata fields."""
    _fmt_labels = {
        "musicxml": "MusicXML",
        "abc": "ABC",
        "lilypond": "LilyPond",
        "musescore": "MuseScore",
    }
    fmt_label = _fmt_labels.get(target_format, target_format)

    # Tempo maps (mid-score tempo changes)
    if target_format in ("abc", "lilypond") and score.tempo_points:
        has_mid_tempo = any(
            float(b) > 1e-6 or abs(float(t) - float(score.bpm)) > 1e-4
            for b, t in score.tempo_points
        )
        if has_mid_tempo:
            report.add_dropped(
                "tempo",
                "tempo_points",
                f"Score tempo map ({len(score.tempo_points)} point(s)) is not encoded in {fmt_label} export.",
            )

    # Key signatures
    if target_format == "lilypond" and score.key_signatures:
        report.add_dropped(
            "key",
            "key_signatures",
            f"Key signature metadata ({len(score.key_signatures)} entry(s)) is not encoded in LilyPond export.",
        )
    elif (
        target_format == "abc"
        and score.key_signatures
        and (
            len(score.key_signatures) > 1
            or any(float(b) > 1e-6 for b, _ in score.key_signatures)
        )
    ):
        report.add_dropped(
            "key",
            "key_signatures",
            f"Mid-score key signature changes ({len(score.key_signatures)} entry(s)) are not encoded in ABC export.",
        )

    # Meter map changes
    if target_format == "lilypond" and score.meter_map is not None:
        changes = score.meter_map.changes
        if any(
            int(mc.bar) > 0
            or int(mc.denominator) != 4
            or int(mc.numerator) != int(score.beats_per_bar)
            for mc in changes
        ):
            report.add_dropped(
                "meter",
                "meter_map",
                f"MeterMap changes ({len(changes)} entry(s)) are not encoded in LilyPond export.",
            )

    # Lyrics
    if target_format == "lilypond" and score.lyrics:
        report.add_dropped(
            "lyrics",
            "lyrics",
            f"Score lyrics ({len(score.lyrics)} syllable(s)) are not encoded in LilyPond export.",
        )

    # Part transpositions & sounding pitch metadata
    if target_format in ("abc", "lilypond") and score.part_transpositions:
        report.add_dropped(
            "transposition",
            "part_transpositions",
            f"Part transposition metadata ({len(score.part_transpositions)} part(s)) is not encoded in {fmt_label} export.",
        )
    elif (
        target_format == "musescore"
        and score.part_transpositions
        and any(
            int(tr.get("octave_change", 0)) != 0
            for tr in score.part_transpositions.values()
        )
    ):
        report.add_dropped(
            "transposition",
            "part_transpositions.octave_change",
            "Part transposition octave_change is omitted in MuseScore export.",
        )
    if target_format in ("abc", "lilypond") and not score.is_sounding_pitch:
        report.add_dropped(
            "transposition",
            "is_sounding_pitch",
            f"Written-pitch score flag (is_sounding_pitch=False) is not encoded in {fmt_label} export.",
        )

    # Score-level markings not emitted by pure-Python score exporters
    for attr, category, label in (
        ("repeats", "repeats", "Repeat barlines"),
        ("voltas", "repeats", "Volta endings"),
        ("chord_symbols", "harmony", "Chord symbols"),
        ("articulations", "articulations", "Score articulations"),
        ("hairpins", "dynamics", "Dynamic hairpins"),
        ("ornaments", "ornaments", "Score ornaments"),
    ):
        items = getattr(score, attr, None)
        if items:
            report.add_dropped(
                category,
                attr,
                f"{label} ({len(items)} entry(s)) are not encoded in {fmt_label} export.",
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
        raise ParameterValidationError(
            f"Invalid or unreadable .mxl archive {str(path)!r}: {exc}"
        ) from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > _MAX_MXL_MEMBERS:
            raise ParameterValidationError(
                f".mxl archive exceeds maximum member count ({len(infos)} > {_MAX_MXL_MEMBERS})."
            )
        if not infos:
            raise ParameterValidationError(f".mxl archive {str(path)!r} is empty.")

        by_path: dict[str, zipfile.ZipInfo] = {}
        cumulative_declared = 0
        for info in infos:
            if info.is_dir():
                continue
            canon = _validate_zip_member_path(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ParameterValidationError(
                    f"Symlink entry rejected in .mxl archive: {info.filename!r}"
                )
            cumulative_declared += info.file_size
            if cumulative_declared > _MAX_MXL_TOTAL_BYTES:
                raise ParameterValidationError(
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
                raise ParameterValidationError(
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
                raise ParameterValidationError(
                    "Missing META-INF/container.xml and unable to uniquely identify MusicXML rootfile."
                )

        root_info = by_path.get(rootfile_path)
        if root_info is None:
            raise ParameterValidationError(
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
    sounding_pitch: bool = True,
) -> tuple[ScoreData, InterchangeReport]:
    """Parse uncompressed MusicXML text or bytes into ``(ScoreData, InterchangeReport)``."""
    raw = xml_input.encode() if isinstance(xml_input, str) else xml_input
    root = _parse_xml_bytes_safe(raw, context=format_name)
    report = InterchangeReport(format=format_name, direction="import")

    root_tag = _local_tag(root.tag)
    if root_tag != "score-partwise":
        raise ParameterValidationError(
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
    part_transpositions: dict[str, dict[str, int]] = {}
    lyrics_out: list[dict[str, Any]] = []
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
        raise ParameterValidationError("MusicXML document contains no <part> elements.")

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
        transpose_semitones = 0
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

                    transpose_el = _child(child, "transpose")
                    if transpose_el is not None:
                        chrom_txt = _child_text(transpose_el, "chromatic")
                        diat_txt = _child_text(transpose_el, "diatonic")
                        oct_txt = _child_text(transpose_el, "octave-change")
                        try:
                            chrom_v = int(chrom_txt) if chrom_txt is not None else 0
                            diat_v = int(diat_txt) if diat_txt is not None else 0
                            oct_v = int(oct_txt) if oct_txt is not None else 0
                        except ValueError:
                            chrom_v, diat_v, oct_v = 0, 0, 0
                        transpose_semitones = chrom_v + 12 * oct_v
                        if chrom_v != 0 or diat_v != 0 or oct_v != 0:
                            part_transpositions[pname] = {
                                "chromatic": chrom_v,
                                "diatonic": diat_v,
                                "octave_change": oct_v,
                            }
                            report.add_converted(
                                f"transpose:{pname} (chromatic={chrom_v}, diatonic={diat_v}, octave_change={oct_v})"
                            )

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

                    dur_txt = _child_text(child, "duration")
                    dur_beats = 0.0
                    if dur_txt is not None:
                        try:
                            dur_beats = float(dur_txt) / divisions
                        except ValueError:
                            dur_beats = 0.0

                    is_chord = _child(child, "chord") is not None
                    note_start = last_note_start if is_chord else cursor

                    for lyric_el in _children(child, "lyric"):
                        ly_text = _child_text(lyric_el, "text")
                        if ly_text:
                            syllabic = _child_text(lyric_el, "syllabic") or "single"
                            verse_raw = lyric_el.attrib.get("number", "1")
                            try:
                                verse_num = int(verse_raw)
                            except ValueError:
                                verse_num = 1
                            lyrics_out.append(
                                {
                                    "part": pname,
                                    "beat": round(note_start, 6),
                                    "text": ly_text,
                                    "syllabic": syllabic,
                                    "verse": verse_num,
                                }
                            )
                            report.add_converted(
                                f"lyric:{pname}@beat={note_start:.2f}:{ly_text}"
                            )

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
                        if sounding_pitch and transpose_semitones != 0:
                            midi_pitch += transpose_semitones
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
    score = _assemble_imported_score(
        parts=parts_out,
        bpm=initial_bpm,
        meter_changes=meter_changes,
        tempo_points=tempo_points,
        key_signatures=key_sigs,
        title=title,
        composer=composer,
        lyrics=lyrics_out,
        part_transpositions=part_transpositions,
        is_sounding_pitch=sounding_pitch,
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

    _audit_dropped_score_metadata(score, report, target_format="musicxml")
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
                    tr_meta = score.part_transpositions.get(pname)
                    if tr_meta:
                        tr_el = ET.SubElement(attr_el, "transpose")
                        ET.SubElement(tr_el, "diatonic").text = str(
                            int(tr_meta.get("diatonic", 0))
                        )
                        ET.SubElement(tr_el, "chromatic").text = str(
                            int(tr_meta.get("chromatic", 0))
                        )
                        oct_ch = int(tr_meta.get("octave_change", 0))
                        if oct_ch != 0:
                            ET.SubElement(tr_el, "octave-change").text = str(oct_ch)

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

                if not is_chord and not tie_stop and score.lyrics:
                    abs_beat = _m_start + (st_tick / float(div))
                    for ly in score.lyrics:
                        ly_part = ly.get("part")
                        if ly_part and ly_part != pname:
                            continue
                        if abs(float(ly.get("beat", -1.0)) - abs_beat) <= 1e-3:
                            ly_text = str(ly.get("text", "")).strip()
                            if not ly_text:
                                continue
                            verse_num = str(int(ly.get("verse", 1)))
                            ly_el = ET.SubElement(n_el, "lyric", {"number": verse_num})
                            syl = str(ly.get("syllabic", "single"))
                            if syl in ("single", "begin", "middle", "end"):
                                ET.SubElement(ly_el, "syllabic").text = syl
                            ET.SubElement(ly_el, "text").text = ly_text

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


def import_musicxml(
    path: Path | str,
    *,
    sounding_pitch: bool = True,
) -> tuple[ScoreData, InterchangeReport]:
    """Import an uncompressed ``.musicxml``/``.xml`` or compressed ``.mxl`` file."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"Score file not found: {str(p)!r}")
    if p.suffix.lower() == ".mxl":
        xml_bytes = _read_mxl_root_xml(p)
        return parse_musicxml(
            xml_bytes, format_name="mxl", sounding_pitch=sounding_pitch
        )
    raw = _read_file_bytes_bounded(p, max_bytes=_MAX_XML_BYTES, label="MusicXML file")
    return parse_musicxml(raw, format_name="musicxml", sounding_pitch=sounding_pitch)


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
        from vibewhl.core._archive_security import write_deterministic_zip

        write_deterministic_zip(
            p,
            [
                ("META-INF/container.xml", container_xml.encode("utf-8")),
                ("score.musicxml", xml_str.encode("utf-8")),
            ],
        )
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
    _validate_text_size_bounded(
        abc_text, max_bytes=_MAX_XML_BYTES, label="ABC score text"
    )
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
    lyrics_out: list[dict[str, Any]] = []
    last_line_note_start_idx: dict[str, int] = {}
    w_verse_counter: dict[str, int] = {}
    w_block_verse = 0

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
        # Preserve aligned (w:) and block (W:) ABC lyric lines
        if line.startswith("w:"):
            lyric_body = line[2:].strip()
            if lyric_body:
                verse_idx = w_verse_counter.get(cur_voice_id, 0) + 1
                w_verse_counter[cur_voice_id] = verse_idx
                start_idx = last_line_note_start_idx.get(cur_voice_id, 0)
                line_notes = vs.notes[start_idx:]
                # Split on whitespace and hyphens while preserving syllable boundaries
                raw_tokens = [
                    tok for tok in re.split(r"\s+", lyric_body) if tok and tok != "|"
                ]
                syllables: list[tuple[str, str]] = []
                for tok in raw_tokens:
                    if tok in ("*", "_", "-"):
                        syllables.append(("", "skip"))
                        continue
                    parts_syl = [p for p in tok.split("-") if p]
                    if len(parts_syl) <= 1:
                        syllables.append((tok.rstrip("-"), "single"))
                    else:
                        for s_i, s_txt in enumerate(parts_syl):
                            if s_i == 0:
                                s_kind = "begin"
                            elif s_i == len(parts_syl) - 1:
                                s_kind = "end"
                            else:
                                s_kind = "middle"
                            syllables.append((s_txt, s_kind))
                note_idx = 0
                for syl_text, syl_kind in syllables:
                    if syl_kind == "skip":
                        note_idx += 1
                        continue
                    beat_val = (
                        float(line_notes[note_idx].start_beat)
                        if note_idx < len(line_notes)
                        else float(vs.cursor)
                    )
                    lyrics_out.append(
                        {
                            "part": vs.name,
                            "beat": round(beat_val, 6),
                            "text": syl_text,
                            "syllabic": syl_kind,
                            "verse": verse_idx,
                        }
                    )
                    report.add_converted(
                        f"lyric:{vs.name}@beat={beat_val:.2f}:{syl_text}"
                    )
                    note_idx += 1
            continue

        if line.startswith("W:"):
            lyric_body = line[2:].strip()
            if lyric_body:
                w_block_verse += 1
                lyrics_out.append(
                    {
                        "part": vs.name,
                        "beat": round(float(vs.cursor), 6),
                        "text": lyric_body,
                        "syllabic": "line",
                        "verse": w_block_verse,
                    }
                )
                report.add_converted(f"lyric_block:{vs.name}:v{w_block_verse}")
            continue

        # Standalone body header lines like V:2, M:3/4, K:Dm, Q:1/4=140
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            fid, fval = line[0], line[2:].strip()
            if fid == "V":
                cur_voice_id = fval.split(None, 1)[0]
            vs = _apply_field(fid, fval, vs)
            continue

        last_line_note_start_idx[cur_voice_id] = len(vs.notes)
        w_verse_counter[cur_voice_id] = 0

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
    score = _assemble_imported_score(
        parts=parts_out,
        bpm=initial_bpm,
        meter_changes=meter_changes,
        default_meter=cur_meter,
        tempo_points=tempo_points,
        key_signatures=key_sigs,
        title=title,
        composer=composer,
        lyrics=lyrics_out,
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

    _audit_dropped_score_metadata(score, report, target_format="abc")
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
        if score.lyrics:
            part_lyrics = [
                ly
                for ly in score.lyrics
                if not ly.get("part") or ly.get("part") == pname
            ]
            by_verse: dict[int, list[dict[str, Any]]] = {}
            for ly in part_lyrics:
                by_verse.setdefault(int(ly.get("verse", 1)), []).append(ly)
            for verse_num in sorted(by_verse):
                v_items = sorted(
                    by_verse[verse_num], key=lambda item: float(item.get("beat", 0.0))
                )
                is_block = all(
                    str(item.get("syllabic", "")) == "line" for item in v_items
                )
                if is_block:
                    for item in v_items:
                        txt = str(item.get("text", "")).strip()
                        if txt:
                            lines.append(f"W: {txt}")
                else:
                    syl_tokens = [
                        str(item.get("text", "")).strip()
                        for item in v_items
                        if str(item.get("text", "")).strip()
                    ]
                    if syl_tokens:
                        lines.append("w: " + " ".join(syl_tokens))
        report.add_converted(f"part:{pname} ({len(raw_notes)} notes)")

    return "\n".join(lines) + "\n", report


def import_abc(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Import an ABC notation ``.abc`` file into ``(ScoreData, InterchangeReport)``."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"ABC score file not found: {str(p)!r}")
    text = _read_file_bytes_bounded(
        p, max_bytes=_MAX_XML_BYTES, label="ABC score file"
    ).decode("utf-8")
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
    _audit_dropped_score_metadata(score, report, target_format="lilypond")
    seen_export_issues: set[str] = set()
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
        _audit_unsupported_note_fields(
            notes, report, seen_export_issues, target_format="lilypond"
        )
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
    midi = octave * 12 + _LY_STEP_PC[step] + _LY_ACC_SEMI.get(acc, 0)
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
    _validate_text_size_bounded(
        text, max_bytes=_MAX_XML_BYTES, label="LilyPond score text"
    )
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
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"LilyPond score file not found: {str(p)!r}", path=str(p)
        )
    text = _read_file_bytes_bounded(
        p, max_bytes=_MAX_XML_BYTES, label="LilyPond score file"
    ).decode("utf-8")
    return parse_lilypond(text)


_MSCZ_DURATION_BEATS: dict[str, float] = {
    "long": 16.0,
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}


def parse_musescore(
    xml_input: str | bytes,
    *,
    format_name: str = "mscx",
    sounding_pitch: bool = True,
) -> tuple[ScoreData, InterchangeReport]:
    """Parse uncompressed MuseScore XML (``.mscx``) into ``(ScoreData, InterchangeReport)``.

    Clean-room pure-Python parser supporting MuseScore 3/4 ``<museScore>`` XML trees:
    metadata tags, parts & transposition, time/key signatures, tempo markings,
    tuplets, chords, tied notes, dynamics, and lyrics.
    """
    raw = xml_input.encode("utf-8") if isinstance(xml_input, str) else xml_input
    root = parse_xml_bytes_safe(
        raw,
        context=format_name,
        max_xml_bytes=_MAX_XML_BYTES,
        error_cls=ValueError,
        reject_all_doctype=False,
        wrap_parse_error=False,
    )
    report = InterchangeReport(format=format_name, direction="import")

    root_tag = _local_tag(root.tag)
    if root_tag != "museScore":
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Unsupported MuseScore root element <{root_tag}>; expected <museScore>.",
            parameter="musescore",
            value=root_tag,
        )

    score_el = _child(root, "Score")
    if score_el is None:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            "MuseScore document contains no <Score> element.",
            parameter="musescore",
        )

    title = ""
    composer = ""
    for meta_el in _children(score_el, "metaTag"):
        mname = meta_el.attrib.get("name", "")
        mval = (meta_el.text or "").strip()
        if mname == "workTitle" and mval and not title:
            title = mval
        elif mname == "composer" and mval and not composer:
            composer = mval

    # Map staff id -> (part_name, channel, transposition_dict)
    staff_meta: dict[str, tuple[str, int, dict[str, int]]] = {}
    staff_order_counter = 0
    for p_idx, part_el in enumerate(_children(score_el, "Part"), start=1):
        inst_el = _child(part_el, "Instrument")
        pname = (
            _child_text(part_el, "trackName")
            or (_child_text(inst_el, "longName") if inst_el is not None else None)
            or (_child_text(inst_el, "trackName") if inst_el is not None else None)
            or f"Part {p_idx}"
        )
        channel = 0
        tr_dict: dict[str, int] = {}
        if inst_el is not None:
            ch_el = _child(inst_el, "Channel")
            if ch_el is not None:
                prog_el = _child(ch_el, "program")
                if prog_el is not None and prog_el.attrib.get("value") == "128":
                    channel = 9
            chrom_txt = _child_text(inst_el, "transposeChromatic")
            diat_txt = _child_text(inst_el, "transposeDiatonic")
            if chrom_txt is not None or diat_txt is not None:
                try:
                    cv = int(chrom_txt) if chrom_txt is not None else 0
                    dv = int(diat_txt) if diat_txt is not None else 0
                except ValueError:
                    cv, dv = 0, 0
                if cv != 0 or dv != 0:
                    tr_dict = {
                        "chromatic": cv,
                        "diatonic": dv,
                        "octave_change": 0,
                    }
        part_staves = _children(part_el, "Staff")
        if not part_staves:
            staff_order_counter += 1
            staff_meta[str(staff_order_counter)] = (pname, channel, tr_dict)
        else:
            for st_el in part_staves:
                staff_order_counter += 1
                sid = st_el.attrib.get("id", str(staff_order_counter))
                staff_meta[sid] = (pname, channel, tr_dict)

    parts_out: dict[str, list[NoteEvent]] = {}
    part_transpositions: dict[str, dict[str, int]] = {}
    lyrics_out: list[dict[str, Any]] = []
    tempo_marks: list[tuple[float, float]] = []
    key_sigs: list[tuple[float, Key]] = []
    meter_changes: dict[int, MeterChange] = {}

    staff_elements = _children(score_el, "Staff")
    if not staff_elements:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            "MuseScore document contains no <Staff> elements.",
            parameter="musescore",
        )

    for s_idx, staff_el in enumerate(staff_elements):
        sid = staff_el.attrib.get("id", str(s_idx + 1))
        pname, part_channel, tr_dict = staff_meta.get(sid, (f"Staff {sid}", 0, {}))
        if tr_dict and pname not in part_transpositions:
            part_transpositions[pname] = dict(tr_dict)
            report.add_converted(
                f"transpose:{pname} (chromatic={tr_dict['chromatic']}, diatonic={tr_dict['diatonic']})"
            )

        transpose_semitones = (
            int(tr_dict.get("chromatic", 0)) + 12 * int(tr_dict.get("octave_change", 0))
            if tr_dict
            else 0
        )

        part_notes = parts_out.setdefault(pname, [])
        measure_start_beat = 0.0
        cur_bpb = 4.0
        cur_velocity = 85
        active_ties: dict[int, int] = {}

        for m_idx, measure_el in enumerate(_children(staff_el, "Measure")):
            voices = _children(measure_el, "voice")
            if not voices:
                voices = [measure_el]
            max_cursor_in_measure = measure_start_beat

            for v_el in voices:
                cursor = measure_start_beat
                tuplet_scale = 1.0

                for elem in v_el:
                    etag = _local_tag(elem.tag)

                    if etag == "TimeSig":
                        sn = _child_text(elem, "sigN")
                        sd = _child_text(elem, "sigD")
                        if sn is not None and sd is not None:
                            try:
                                num = max(1, int(sn))
                                den = int(sd)
                                if den not in VALID_DENOMINATORS:
                                    den = min(
                                        _SORTED_VALID_DENOMINATORS,
                                        key=lambda d: abs(d - den),
                                    )
                                cur_bpb = num * (4.0 / den)
                                if s_idx == 0:
                                    meter_changes[m_idx] = MeterChange(
                                        bar=m_idx, numerator=num, denominator=den
                                    )
                                    report.add_converted(
                                        f"meter:{num}/{den}@bar={m_idx}"
                                    )
                            except ValueError:
                                pass
                        continue

                    if etag == "KeySig":
                        acc_txt = _child_text(elem, "concertKey") or _child_text(
                            elem, "accidental"
                        )
                        if acc_txt is not None and s_idx == 0:
                            try:
                                k = _fifths_to_key(int(acc_txt), "major")
                                key_sigs.append((round(cursor, 6), k))
                                report.add_converted(
                                    f"key:{k.tonic} {k.mode}@beat={cursor:.2f}"
                                )
                            except ValueError:
                                pass
                        continue

                    if etag == "Tempo":
                        t_txt = _child_text(elem, "tempo")
                        if t_txt is not None and s_idx == 0:
                            try:
                                bps = float(t_txt)
                                bpm_val = bps * 60.0
                                if math.isfinite(bpm_val) and bpm_val > 0.0:
                                    tempo_marks.append((round(cursor, 6), bpm_val))
                                    report.add_converted(
                                        f"tempo:{bpm_val:.2f}@beat={cursor:.2f}"
                                    )
                            except ValueError:
                                pass
                        continue

                    if etag == "Dynamic":
                        sub = (_child_text(elem, "subtype") or "").lower()
                        if sub in _DYNAMIC_VELOCITY:
                            cur_velocity = _DYNAMIC_VELOCITY[sub]
                        continue

                    if etag == "Tuplet":
                        nn = _child_text(elem, "normalNotes")
                        an = _child_text(elem, "actualNotes")
                        try:
                            n_val = float(nn) if nn is not None else 2.0
                            a_val = float(an) if an is not None else 3.0
                            if n_val > 0.0 and a_val > 0.0:
                                tuplet_scale = n_val / a_val
                        except ValueError:
                            tuplet_scale = 1.0
                        continue

                    if etag == "endTuplet":
                        tuplet_scale = 1.0
                        continue

                    if etag == "Rest":
                        dt = (_child_text(elem, "durationType") or "quarter").lower()
                        if dt == "measure":
                            dur_b = cur_bpb
                        else:
                            dur_b = _MSCZ_DURATION_BEATS.get(dt, 1.0)
                            dots_txt = _child_text(elem, "dots")
                            if dots_txt:
                                try:
                                    dots_n = int(dots_txt)
                                    if dots_n == 1:
                                        dur_b *= 1.5
                                    elif dots_n == 2:
                                        dur_b *= 1.75
                                except ValueError:
                                    pass
                        dur_b *= tuplet_scale
                        cursor += dur_b
                        max_cursor_in_measure = max(max_cursor_in_measure, cursor)
                        continue

                    if etag == "Chord":
                        dt = (_child_text(elem, "durationType") or "quarter").lower()
                        dur_b = _MSCZ_DURATION_BEATS.get(dt, 1.0)
                        dots_txt = _child_text(elem, "dots")
                        if dots_txt:
                            try:
                                dots_n = int(dots_txt)
                                if dots_n == 1:
                                    dur_b *= 1.5
                                elif dots_n == 2:
                                    dur_b *= 1.75
                            except ValueError:
                                pass
                        dur_b *= tuplet_scale

                        for ly_el in _children(elem, "Lyrics"):
                            ly_text = _child_text(ly_el, "text")
                            if ly_text:
                                verse_txt = _child_text(ly_el, "no")
                                try:
                                    v_num = int(verse_txt) + 1 if verse_txt else 1
                                except ValueError:
                                    v_num = 1
                                syl = _child_text(ly_el, "syllabic") or "single"
                                lyrics_out.append(
                                    {
                                        "part": pname,
                                        "beat": round(cursor, 6),
                                        "text": ly_text,
                                        "syllabic": syl,
                                        "verse": v_num,
                                    }
                                )
                                report.add_converted(
                                    f"lyric:{pname}@beat={cursor:.2f}:{ly_text}"
                                )

                        for note_el in _children(elem, "Note"):
                            p_txt = _child_text(note_el, "pitch")
                            if p_txt is None:
                                continue
                            try:
                                midi_p = int(p_txt)
                            except ValueError:
                                continue
                            # MuseScore <pitch> is stored in sounding pitch; shift to written if requested
                            if not sounding_pitch and transpose_semitones != 0:
                                midi_p -= transpose_semitones
                            midi_p = max(0, min(127, midi_p))

                            has_tie_start = False
                            has_tie_stop = False
                            for sp in _children(note_el, "Spanner"):
                                if sp.attrib.get("type") == "Tie":
                                    if _child(sp, "Tie") is not None:
                                        has_tie_start = True
                                    if _child(sp, "prev") is not None:
                                        has_tie_stop = True
                            if _child(note_el, "Tie") is not None:
                                has_tie_start = True

                            if has_tie_stop and midi_p in active_ties:
                                prev_idx = active_ties[midi_p]
                                prev_n = part_notes[prev_idx]
                                part_notes[prev_idx] = prev_n.model_copy(
                                    update={
                                        "duration_beats": round(
                                            float(prev_n.duration_beats) + dur_b, 6
                                        )
                                    }
                                )
                                if not has_tie_start:
                                    active_ties.pop(midi_p, None)
                            else:
                                part_notes.append(
                                    NoteEvent(
                                        pitch=midi_p,
                                        start_beat=round(cursor, 6),
                                        duration_beats=round(max(1e-4, dur_b), 6),
                                        velocity=cur_velocity,
                                        channel=part_channel,
                                    )
                                )
                                if has_tie_start:
                                    active_ties[midi_p] = len(part_notes) - 1

                        cursor += dur_b
                        max_cursor_in_measure = max(max_cursor_in_measure, cursor)

            measure_start_beat = max(
                measure_start_beat + cur_bpb, max_cursor_in_measure
            )

    for pname, notes_list in parts_out.items():
        notes_list.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        report.add_converted(f"part:{pname} ({len(notes_list)} notes)")

    initial_bpm, tempo_points = _tempo_steps_to_timeline_points(tempo_marks)
    score = _assemble_imported_score(
        parts=parts_out,
        bpm=initial_bpm,
        meter_changes=meter_changes,
        tempo_points=tempo_points,
        key_signatures=key_sigs,
        title=title,
        composer=composer,
        lyrics=lyrics_out,
        part_transpositions=part_transpositions,
        is_sounding_pitch=sounding_pitch,
    )
    return score, report


def _read_mscz_root_xml(path: Path) -> bytes:
    """Safely extract the root ``.mscx`` XML bytes from a compressed ``.mscz`` archive."""
    from vibewhl.core.errors import ParameterValidationError

    if not zipfile.is_zipfile(path):
        raise ParameterValidationError(
            f"Invalid .mscz archive (not a ZIP file): {str(path)!r}",
            parameter="path",
            value=str(path),
        )
    with zipfile.ZipFile(path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_MXL_MEMBERS:
            raise ParameterValidationError(
                f".mscz archive exceeds maximum member limit ({len(infos)} > {_MAX_MXL_MEMBERS}).",
                parameter="members",
                value=len(infos),
            )
        by_canon: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            if info.is_dir():
                continue
            canon = validate_zip_member_path(
                info.filename, error_cls=ParameterValidationError, archive_label=".mscz"
            )
            by_canon[canon] = info

        total_budget = _MAX_MXL_TOTAL_BYTES
        root_mscx_path: str | None = None
        container_info = by_canon.get("META-INF/container.xml")
        if container_info is not None:
            container_bytes = read_zip_member_bounded(
                zf,
                container_info,
                max_bytes=_MAX_XML_BYTES,
                total_budget_remaining=total_budget,
                total_limit=_MAX_MXL_TOTAL_BYTES,
                error_cls=ParameterValidationError,
                archive_label=".mscz",
            )
            total_budget -= len(container_bytes)
            c_root = parse_xml_bytes_safe(
                container_bytes,
                context="META-INF/container.xml",
                max_xml_bytes=_MAX_XML_BYTES,
                error_cls=ParameterValidationError,
            )
            for rf in c_root.iter():
                if _local_tag(rf.tag) == "rootfile":
                    fp = rf.attrib.get("full-path", "").strip()
                    if fp and fp.lower().endswith(".mscx"):
                        root_mscx_path = validate_zip_member_path(
                            fp,
                            error_cls=ParameterValidationError,
                            archive_label=".mscz",
                        )
                        break

        if root_mscx_path is None:
            mscx_candidates = sorted(k for k in by_canon if k.lower().endswith(".mscx"))
            if not mscx_candidates:
                raise ParameterValidationError(
                    f".mscz archive {str(path)!r} contains no .mscx score XML file.",
                    parameter="path",
                    value=str(path),
                )
            root_mscx_path = mscx_candidates[0]

        if root_mscx_path not in by_canon:
            raise ParameterValidationError(
                f".mscz container references missing rootfile {root_mscx_path!r}.",
                parameter="rootfile",
                value=root_mscx_path,
            )
        return read_zip_member_bounded(
            zf,
            by_canon[root_mscx_path],
            max_bytes=_MAX_XML_BYTES,
            total_budget_remaining=total_budget,
            total_limit=_MAX_MXL_TOTAL_BYTES,
            error_cls=ParameterValidationError,
            archive_label=".mscz",
        )


def import_musescore(
    path: Path | str,
    *,
    sounding_pitch: bool = True,
) -> tuple[ScoreData, InterchangeReport]:
    """Import a MuseScore ``.mscz`` (compressed) or ``.mscx`` (XML) score file."""
    from vibewhl.core.errors import AssetNotFoundError, ParameterValidationError

    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(f"Score file not found: {str(p)!r}", path=str(p))
    suffix = p.suffix.lower()
    if suffix == ".mscz":
        xml_bytes = _read_mscz_root_xml(p)
        return parse_musescore(
            xml_bytes, format_name="mscz", sounding_pitch=sounding_pitch
        )
    if suffix == ".mscx":
        raw = _read_file_bytes_bounded(
            p, max_bytes=_MAX_XML_BYTES, label="MuseScore file"
        )
        return parse_musescore(raw, format_name="mscx", sounding_pitch=sounding_pitch)
    raise ParameterValidationError(
        f"Unsupported MuseScore file extension {suffix!r}; expected .mscz or .mscx.",
        parameter="path",
        value=str(p),
    )


def import_score(path: Path | str) -> tuple[ScoreData, InterchangeReport]:
    """Import a ``.musicxml``, ``.xml``, ``.mxl``, ``.abc``, ``.ly``, ``.mscz``, or ``.mscx`` score file."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".musicxml", ".xml", ".mxl"):
        return import_musicxml(p)
    if suffix == ".abc":
        return import_abc(p)
    if suffix == ".ly":
        return import_lilypond(p)
    if suffix in (".mscz", ".mscx"):
        return import_musescore(p)
    raise ParameterValidationError(
        f"Unsupported score file extension {suffix!r}; expected .musicxml, .xml, .mxl, .abc, .ly, .mscz, or .mscx."
    )


_MSCZ_EXPORT_DURATIONS: tuple[tuple[float, str, int], ...] = (
    (4.0, "whole", 0),
    (3.0, "half", 1),
    (2.0, "half", 0),
    (1.5, "quarter", 1),
    (1.0, "quarter", 0),
    (0.75, "eighth", 1),
    (0.5, "eighth", 0),
    (0.375, "16th", 1),
    (0.25, "16th", 0),
    (0.125, "32nd", 0),
)

_PC_TO_TPC: dict[int, int] = {
    0: 14,  # C
    1: 21,  # C#
    2: 16,  # D
    3: 11,  # Eb
    4: 18,  # E
    5: 13,  # F
    6: 20,  # F#
    7: 15,  # G
    8: 10,  # Ab
    9: 17,  # A
    10: 12,  # Bb
    11: 19,  # B
}


def _decompose_musescore_duration(beats: float) -> list[tuple[str, int, float]]:
    """Decompose a positive beat duration into standard MuseScore (durationType, dots, beats) chunks."""
    remaining = max(0.125, round(float(beats) * 8.0) / 8.0)
    chunks: list[tuple[str, int, float]] = []
    guard = 0
    while remaining >= 0.125 - 1e-6 and guard < 64:
        guard += 1
        matched = False
        for dur_b, dtype, dots in _MSCZ_EXPORT_DURATIONS:
            if remaining >= dur_b - 1e-6:
                chunks.append((dtype, dots, dur_b))
                remaining = round((remaining - dur_b) * 8.0) / 8.0
                matched = True
                break
        if not matched:
            chunks.append(("32nd", 0, 0.125))
            break
    return chunks or [("quarter", 0, 1.0)]


def format_musescore(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> tuple[str, InterchangeReport]:
    """Serialize ``source`` into pure-Python MuseScore 4 XML (``.mscx``).

    Returns ``(xml_text, InterchangeReport)``. No external binaries required.
    """
    score = _coerce_score_data(
        source,
        timeline=timeline,
        bpm=bpm,
        key=key,
        title=title,
        composer=composer,
    )
    report = InterchangeReport(format="mscx", direction="export")
    _audit_dropped_score_metadata(score, report, target_format="musescore")
    seen_export_issues: set[str] = set()

    root = ET.Element("museScore", {"version": "4.00"})
    score_el = ET.SubElement(root, "Score")

    if score.title:
        mt_title = ET.SubElement(score_el, "metaTag", {"name": "workTitle"})
        mt_title.text = score.title
    if score.composer:
        mt_comp = ET.SubElement(score_el, "metaTag", {"name": "composer"})
        mt_comp.text = score.composer

    part_items = list(score.parts.items())
    if not part_items:
        part_items = [("Part 1", [])]

    # Build meter schedule
    meter_by_bar: dict[int, tuple[int, int]] = {0: (int(score.beats_per_bar), 4)}
    if score.meter_map is not None:
        for mc in score.meter_map.changes:
            meter_by_bar[int(mc.bar)] = (int(mc.numerator), int(mc.denominator))

    max_beat = 0.0
    for _pname, pnotes in part_items:
        for n in pnotes:
            end_b = float(n.start_beat) + max(0.125, float(n.duration_beats))
            max_beat = max(max_beat, end_b)
    if max_beat <= 0.0:
        max_beat = float(meter_by_bar[0][0]) * (4.0 / float(meter_by_bar[0][1]))

    # Precompute bar boundaries [(bar_idx, start_beat, length_beats, num, den)]
    bars: list[tuple[int, float, float, int, int]] = []
    cur_beat = 0.0
    bar_idx = 0
    cur_num, cur_den = meter_by_bar[0]
    while cur_beat < max_beat - 1e-6 or bar_idx == 0:
        if bar_idx in meter_by_bar:
            cur_num, cur_den = meter_by_bar[bar_idx]
        bar_len = float(cur_num) * (4.0 / float(cur_den))
        bars.append((bar_idx, cur_beat, bar_len, cur_num, cur_den))
        cur_beat += bar_len
        bar_idx += 1
        if bar_idx > 4096:
            break

    # Key signature fifths by beat
    key_fifths_by_beat: list[tuple[float, int]] = []
    for k_beat, k_obj in score.key_signatures:
        fifths_val, _mode = _key_to_fifths(k_obj)
        key_fifths_by_beat.append((float(k_beat), int(fifths_val)))

    # Tempo events by beat
    tempo_by_beat: list[tuple[float, float]] = [(0.0, float(score.bpm))]
    for t_beat, t_bpm in score.tempo_points:
        if float(t_bpm) > 0.0:
            if abs(float(t_beat)) < 1e-6:
                tempo_by_beat[0] = (0.0, float(t_bpm))
            else:
                tempo_by_beat.append((float(t_beat), float(t_bpm)))

    # Emit <Part> definitions
    for idx, (pname, pnotes) in enumerate(part_items, start=1):
        part_el = ET.SubElement(score_el, "Part")
        ET.SubElement(part_el, "Staff", {"id": str(idx)})
        tn_el = ET.SubElement(part_el, "trackName")
        tn_el.text = pname
        inst_el = ET.SubElement(part_el, "Instrument")
        ln_el = ET.SubElement(inst_el, "longName")
        ln_el.text = pname
        tr_dict = score.part_transpositions.get(pname)
        if tr_dict:
            ch_v = int(tr_dict.get("chromatic", 0))
            di_v = int(tr_dict.get("diatonic", 0))
            if ch_v != 0:
                tc_el = ET.SubElement(inst_el, "transposeChromatic")
                tc_el.text = str(ch_v)
            if di_v != 0:
                td_el = ET.SubElement(inst_el, "transposeDiatonic")
                td_el.text = str(di_v)
        ch_el = ET.SubElement(inst_el, "Channel")
        is_drums = any(int(n.channel) == 9 for n in pnotes)
        ET.SubElement(ch_el, "program", {"value": "128" if is_drums else "0"})

    # Index lyrics by (part, quantized beat)
    lyrics_by_part_beat: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for ly in score.lyrics:
        lp = str(ly.get("part", part_items[0][0]))
        lb = round(float(ly.get("beat", 0.0)) * 8.0) / 8.0
        lyrics_by_part_beat.setdefault((lp, lb), []).append(ly)

    # Emit <Staff> content
    for idx, (pname, pnotes) in enumerate(part_items, start=1):
        _audit_unsupported_note_fields(
            pnotes, report, seen_export_issues, target_format="musescore"
        )
        staff_el = ET.SubElement(score_el, "Staff", {"id": str(idx)})
        sorted_notes = sorted(pnotes, key=lambda n: (float(n.start_beat), int(n.pitch)))
        emitted_notes = 0

        for b_idx, bar_start, bar_len, b_num, b_den in bars:
            bar_end = bar_start + bar_len
            measure_el = ET.SubElement(staff_el, "Measure")
            voice_el = ET.SubElement(measure_el, "voice")

            # TimeSig on bar 0 or whenever meter changes
            if b_idx == 0 or b_idx in meter_by_bar:
                ts_el = ET.SubElement(voice_el, "TimeSig")
                sn = ET.SubElement(ts_el, "sigN")
                sn.text = str(b_num)
                sd = ET.SubElement(ts_el, "sigD")
                sd.text = str(b_den)

            # KeySig on bar 0 or within bar
            if idx == 1:
                for kb, fifths in key_fifths_by_beat:
                    if bar_start - 1e-6 <= kb < bar_end - 1e-6:
                        ks_el = ET.SubElement(voice_el, "KeySig")
                        ck = ET.SubElement(ks_el, "concertKey")
                        ck.text = str(fifths)
                        break

            # Tempo on bar 0 or within bar
            if idx == 1:
                for tb, tbpm in tempo_by_beat:
                    if bar_start - 1e-6 <= tb < bar_end - 1e-6:
                        t_el = ET.SubElement(voice_el, "Tempo")
                        tv = ET.SubElement(t_el, "tempo")
                        tv.text = f"{tbpm / 60.0:.6f}"
                        tt = ET.SubElement(t_el, "text")
                        tt.text = f"q = {round(tbpm)}"
                        break

            # Collect note segments overlapping this bar (handle ties across barlines)
            segments_by_onset: dict[float, list[tuple[int, float, bool, bool]]] = {}
            for n in sorted_notes:
                ns = round(float(n.start_beat) * 8.0) / 8.0
                ne = (
                    round(
                        (float(n.start_beat) + max(0.125, float(n.duration_beats)))
                        * 8.0
                    )
                    / 8.0
                )
                if ne <= bar_start + 1e-6 or ns >= bar_end - 1e-6:
                    continue
                seg_start = max(bar_start, ns)
                seg_end = min(bar_end, ne)
                seg_dur = round((seg_end - seg_start) * 8.0) / 8.0
                if seg_dur < 0.125 - 1e-6:
                    continue
                tie_stop = ns < bar_start - 1e-6
                tie_start = ne > bar_end + 1e-6
                onset_rel = round((seg_start - bar_start) * 8.0) / 8.0
                segments_by_onset.setdefault(onset_rel, []).append(
                    (max(0, min(127, int(n.pitch))), seg_dur, tie_start, tie_stop)
                )

            if not segments_by_onset:
                rest_el = ET.SubElement(voice_el, "Rest")
                dt_el = ET.SubElement(rest_el, "durationType")
                dt_el.text = "measure"
                continue

            cursor_rel = 0.0
            for onset_rel in sorted(segments_by_onset):
                if onset_rel > cursor_rel + 1e-6:
                    gap = onset_rel - cursor_rel
                    for dtype, dots, chunk_b in _decompose_musescore_duration(gap):
                        rest_el = ET.SubElement(voice_el, "Rest")
                        dt_el = ET.SubElement(rest_el, "durationType")
                        dt_el.text = dtype
                        if dots:
                            d_el = ET.SubElement(rest_el, "dots")
                            d_el.text = str(dots)
                        cursor_rel = round((cursor_rel + chunk_b) * 8.0) / 8.0

                chord_items = segments_by_onset[onset_rel]
                # Use minimum duration among simultaneous notes so chord advances cleanly
                chord_dur = min(item[1] for item in chord_items)
                max_avail = round((bar_len - cursor_rel) * 8.0) / 8.0
                if max_avail <= 1e-6:
                    break
                chord_dur = min(chord_dur, max_avail)
                dur_chunks = _decompose_musescore_duration(chord_dur)
                abs_onset = round((bar_start + cursor_rel) * 8.0) / 8.0

                for c_idx, (dtype, dots, chunk_b) in enumerate(dur_chunks):
                    chord_el = ET.SubElement(voice_el, "Chord")
                    if dots:
                        d_el = ET.SubElement(chord_el, "dots")
                        d_el.text = str(dots)
                    dt_el = ET.SubElement(chord_el, "durationType")
                    dt_el.text = dtype

                    if c_idx == 0:
                        for ly in lyrics_by_part_beat.get((pname, abs_onset), ()):
                            ly_el = ET.SubElement(chord_el, "Lyrics")
                            verse_num = int(ly.get("verse", 1))
                            if verse_num > 1:
                                no_el = ET.SubElement(ly_el, "no")
                                no_el.text = str(verse_num - 1)
                            syl = str(ly.get("syllabic", "single"))
                            if syl and syl != "single":
                                sy_el = ET.SubElement(ly_el, "syllabic")
                                sy_el.text = syl
                            tx_el = ET.SubElement(ly_el, "text")
                            tx_el.text = str(ly.get("text", ""))

                    for pitch, _seg_dur, seg_tie_start, seg_tie_stop in chord_items:
                        note_el = ET.SubElement(chord_el, "Note")
                        is_tie_stop = (seg_tie_stop and c_idx == 0) or (c_idx > 0)
                        is_tie_start = (
                            seg_tie_start and c_idx == len(dur_chunks) - 1
                        ) or (c_idx < len(dur_chunks) - 1)
                        if is_tie_start:
                            sp_s = ET.SubElement(note_el, "Spanner", {"type": "Tie"})
                            ET.SubElement(sp_s, "Tie")
                            nxt = ET.SubElement(sp_s, "next")
                            ET.SubElement(nxt, "location")
                        if is_tie_stop:
                            sp_p = ET.SubElement(note_el, "Spanner", {"type": "Tie"})
                            prv = ET.SubElement(sp_p, "prev")
                            ET.SubElement(prv, "location")
                        p_el = ET.SubElement(note_el, "pitch")
                        p_el.text = str(pitch)
                        tpc_el = ET.SubElement(note_el, "tpc")
                        tpc_el.text = str(_PC_TO_TPC.get(pitch % 12, 14))
                        if not is_tie_stop:
                            emitted_notes += 1

                    cursor_rel = round((cursor_rel + chunk_b) * 8.0) / 8.0

            if bar_len - cursor_rel >= 0.125 - 1e-6:
                for dtype, dots, _chunk_b in _decompose_musescore_duration(
                    bar_len - cursor_rel
                ):
                    rest_el = ET.SubElement(voice_el, "Rest")
                    dt_el = ET.SubElement(rest_el, "durationType")
                    dt_el.text = dtype
                    if dots:
                        d_el = ET.SubElement(rest_el, "dots")
                        d_el.text = str(dots)

        report.add_converted(f"part:{pname} ({emitted_notes} notes)")

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
    return xml_text, report


def export_musescore(
    source: ScoreData | MidiData | Pattern | Mapping[str, Pattern],
    path: Path | str,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    key: Key | str | None = None,
    title: str = "",
    composer: str = "",
) -> InterchangeReport:
    """Export a score to pure-Python MuseScore ``.mscx`` (XML) or ``.mscz`` (ZIP container)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in (".mscx", ".mscz"):
        raise ParameterValidationError(
            f"Unsupported MuseScore output extension {suffix!r}; expected .mscx or .mscz.",
            parameter="path",
            value=str(p),
        )
    eff_title = title or (
        source.title if isinstance(source, ScoreData) and source.title else p.stem
    )
    xml_text, report = format_musescore(
        source,
        timeline=timeline,
        bpm=bpm,
        key=key,
        title=eff_title,
        composer=composer,
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".mscx":
        p.write_text(xml_text, encoding="utf-8")
        return report

    report.format = "mscz"
    inner_name = f"{p.stem}.mscx"
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<container>\n"
        "  <rootfiles>\n"
        f'    <rootfile full-path="{inner_name}"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    from vibewhl.core._archive_security import write_deterministic_zip

    write_deterministic_zip(
        p,
        [
            ("META-INF/container.xml", container_xml.encode("utf-8")),
            (inner_name, xml_text.encode("utf-8")),
        ],
    )
    return report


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
    """Export a score to ``.musicxml``, ``.xml``, ``.mxl``, ``.abc``, ``.ly``, ``.mscz``, or ``.mscx`` based on file extension."""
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
    if suffix in (".mscz", ".mscx"):
        return export_musescore(
            source,
            p,
            timeline=timeline,
            bpm=bpm,
            key=key,
            title=title,
            composer=composer,
        )
    raise ParameterValidationError(
        f"Unsupported score file extension {suffix!r}; expected .musicxml, .xml, .mxl, .abc, .ly, .mscz, or .mscx."
    )
