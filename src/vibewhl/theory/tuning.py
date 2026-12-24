"""Microtonal tuning systems, historical temperaments, world scales, and Scala .scl/.kbm I/O.

Pure-Python implementation with zero external binary dependencies.
Satisfies ``vibewhl.instruments._tuning.TuningProtocol``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from vibewhl.theory._errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)

__all__ = [
    "TUNING_PRESETS",
    "KeyboardMapping",
    "ParsedSCL",
    "TuningSystem",
    "parse_kbm",
    "parse_scl",
]

UnmappedPolicy = Literal["error", "12tet", "nearest"]

_A4_MIDI = 69
_A4_HZ = 440.0
_OCTAVE_CENTS = 1200.0


def _ratio_to_cents(ratio: float | Fraction | str) -> float:
    """Convert a positive frequency ratio (number, Fraction, or 'num/den') to cents."""
    if isinstance(ratio, str):
        text = ratio.strip()
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            value = int(num_s.strip()) / int(den_s.strip())
        else:
            value = float(text)
    elif isinstance(ratio, Fraction):
        value = ratio.numerator / ratio.denominator
    else:
        value = float(ratio)

    if not math.isfinite(value) or value <= 0.0:
        raise ParameterValidationError(
            f"Ratio must be finite and positive, got {ratio!r}"
        )
    return _OCTAVE_CENTS * math.log2(value)


def _twelve_tet_hz(midi_note: int, fine_pitch_cents: float = 0.0) -> float:
    """Standard 12-TET frequency anchored to A4 (MIDI 69) = 440.0 Hz."""
    return _A4_HZ * (
        2.0 ** (((midi_note - _A4_MIDI) * 100.0 + fine_pitch_cents) / _OCTAVE_CENTS)
    )


def _read_text_or_path(source: str | Path) -> str:
    """Load text from a Path or existing single-line file path, else return raw text."""
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    if isinstance(source, str):
        if "\n" not in source and "\r" not in source and len(source) <= 512:
            try:
                candidate = Path(source)
                if candidate.is_file():
                    return candidate.read_text(encoding="utf-8")
            except OSError:
                pass
        return source
    raise TypeValidationError(f"Expected str or Path, got {type(source).__name__}")


def _strip_scl_line(line: str) -> str:
    """Strip UTF-8 BOM and surrounding whitespace."""
    return line.lstrip("\ufeff").strip()


@dataclass(frozen=True)
class ParsedSCL:
    """Parsed representation of a Scala ``.scl`` scale file."""

    description: str
    cents: tuple[float, ...]
    note_count: int


@dataclass(frozen=True)
class KeyboardMapping:
    """Parsed representation of a Scala ``.kbm`` keyboard mapping file.

    Attributes:
        map_size: Size of the repeating key mapping cycle. ``0`` means an identity
            (linear) mapping across all MIDI notes.
        first_midi: Lowest MIDI note number retuned by the map.
        last_midi: Highest MIDI note number retuned by the map.
        middle_midi: MIDI note mapped to scale degree 0.
        reference_midi: MIDI note fixed to ``reference_hz``.
        reference_hz: Frequency in Hz at ``reference_midi``.
        formal_octave: Scale degree representing the formal octave/period.
            ``0`` means use the full scale length (``len(cents)``).
        mapping: Repeating sequence of length ``map_size`` containing scale
            degrees (integers) or ``None`` for unmapped keys (``'x'`` in ``.kbm``).
    """

    map_size: int
    first_midi: int
    last_midi: int
    middle_midi: int
    reference_midi: int
    reference_hz: float
    formal_octave: int
    mapping: tuple[int | None, ...]

    def __post_init__(self) -> None:
        if self.map_size < 0:
            raise ParameterValidationError(
                f"map_size must be >= 0, got {self.map_size}"
            )
        if not (0 <= self.first_midi <= 127):
            raise ParameterValidationError(
                f"first_midi must be in 0..127, got {self.first_midi}"
            )
        if not (0 <= self.last_midi <= 127):
            raise ParameterValidationError(
                f"last_midi must be in 0..127, got {self.last_midi}"
            )
        if self.first_midi > self.last_midi:
            raise ParameterValidationError(
                f"first_midi ({self.first_midi}) must be <= last_midi ({self.last_midi})"
            )
        if not (0 <= self.middle_midi <= 127):
            raise ParameterValidationError(
                f"middle_midi must be in 0..127, got {self.middle_midi}"
            )
        if not (0 <= self.reference_midi <= 127):
            raise ParameterValidationError(
                f"reference_midi must be in 0..127, got {self.reference_midi}"
            )
        if self.map_size > 0 and len(self.mapping) != self.map_size:
            raise ParameterValidationError(
                f"Expected {self.map_size} mapping entries, got {len(self.mapping)}"
            )
        if not math.isfinite(self.reference_hz) or self.reference_hz <= 0.0:
            raise ParameterValidationError(
                f"reference_hz must be finite and positive, got {self.reference_hz}"
            )
        if self.formal_octave < 0:
            raise ParameterValidationError(
                f"formal_octave must be >= 0, got {self.formal_octave}"
            )


def parse_scl(text: str) -> ParsedSCL:
    """Parse Scala ``.scl`` text following the official Scala specification.

    Rules handled:
    - Lines starting with ``!`` (after optional leading whitespace) are comments.
    - First non-comment line is the scale description (may be empty).
    - Second non-comment line is the note count (integer >= 0).
    - Each subsequent pitch line is either cents (contains ``'.'``) or a ratio
      (``'num/den'`` or integer ``'num'`` meaning ``'num/1'``).
    - Any trailing text after whitespace on a pitch line is ignored.
    """
    content_lines: list[str] = []
    for raw in text.splitlines():
        stripped = _strip_scl_line(raw)
        if stripped.startswith("!"):
            continue
        content_lines.append(stripped)

    if len(content_lines) < 2:
        raise ParameterValidationError(
            "Invalid .scl data: missing description or note count line"
        )

    description = content_lines[0]
    count_token = content_lines[1].split()[0] if content_lines[1] else ""
    try:
        note_count = int(count_token)
    except ValueError as exc:
        raise ParameterValidationError(
            f"Invalid .scl note count: {content_lines[1]!r}"
        ) from exc

    if note_count < 0:
        raise ParameterValidationError(
            f"Invalid .scl note count (must be >= 0): {note_count}"
        )

    pitch_lines = [line for line in content_lines[2:] if line]
    if len(pitch_lines) < note_count:
        raise ParameterValidationError(
            f"Invalid .scl data: declared {note_count} notes, found {len(pitch_lines)}"
        )

    cents_values: list[float] = []
    for idx in range(note_count):
        token = pitch_lines[idx].split()[0]
        if "." in token:
            try:
                value = float(token)
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Invalid .scl cents value at line {idx + 1}: {token!r}"
                ) from exc
            if not math.isfinite(value):
                raise ParameterValidationError(
                    f"Non-finite .scl cents value at line {idx + 1}: {token!r}"
                )
            cents_values.append(value)
        elif "/" in token:
            parts = token.split("/")
            if len(parts) != 2:
                raise ParameterValidationError(
                    f"Invalid .scl ratio at line {idx + 1}: {token!r}"
                )
            try:
                num = int(parts[0])
                den = int(parts[1])
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Invalid .scl ratio at line {idx + 1}: {token!r}"
                ) from exc
            if num <= 0 or den <= 0:
                raise ParameterValidationError(
                    f"Ratio components must be positive at line {idx + 1}: {token!r}"
                )
            cents_values.append(_OCTAVE_CENTS * math.log2(num / den))
        else:
            try:
                num = int(token)
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Invalid .scl integer ratio at line {idx + 1}: {token!r}"
                ) from exc
            if num <= 0:
                raise ParameterValidationError(
                    f"Integer ratio must be positive at line {idx + 1}: {token!r}"
                )
            cents_values.append(_OCTAVE_CENTS * math.log2(float(num)))

    return ParsedSCL(
        description=description, cents=tuple(cents_values), note_count=note_count
    )


def parse_kbm(text: str) -> KeyboardMapping:
    """Parse Scala ``.kbm`` keyboard mapping text following the official spec."""
    entries: list[str] = []
    for raw in text.splitlines():
        stripped = _strip_scl_line(raw)
        if not stripped or stripped.startswith("!"):
            continue
        entries.append(stripped.split()[0])

    if len(entries) < 7:
        raise ParameterValidationError(
            f"Invalid .kbm data: expected at least 7 header lines, got {len(entries)}"
        )

    try:
        map_size = int(entries[0])
        first_midi = int(entries[1])
        last_midi = int(entries[2])
        middle_midi = int(entries[3])
        reference_midi = int(entries[4])
        reference_hz = float(entries[5])
        formal_octave = int(entries[6])
    except ValueError as exc:
        raise ParameterValidationError(
            f"Invalid .kbm header values: {entries[:7]!r}"
        ) from exc

    if map_size == 0:
        return KeyboardMapping(
            map_size=0,
            first_midi=first_midi,
            last_midi=last_midi,
            middle_midi=middle_midi,
            reference_midi=reference_midi,
            reference_hz=reference_hz,
            formal_octave=formal_octave,
            mapping=(),
        )

    raw_map = entries[7:]
    if len(raw_map) < map_size:
        raise ParameterValidationError(
            f"Invalid .kbm data: declared map_size={map_size}, found {len(raw_map)} entries"
        )

    mapping: list[int | None] = []
    for idx in range(map_size):
        token = raw_map[idx]
        if token.lower() == "x":
            mapping.append(None)
        else:
            try:
                mapping.append(int(token))
            except ValueError as exc:
                raise ParameterValidationError(
                    f"Invalid .kbm degree entry at index {idx}: {token!r}"
                ) from exc

    return KeyboardMapping(
        map_size=map_size,
        first_midi=first_midi,
        last_midi=last_midi,
        middle_midi=middle_midi,
        reference_midi=reference_midi,
        reference_hz=reference_hz,
        formal_octave=formal_octave,
        mapping=tuple(mapping),
    )


def _quarter_comma_meantone_cents() -> tuple[float, ...]:
    """Generate 12-note quarter-comma meantone cents (Eb..G# chain of fifths)."""
    fifth = _OCTAVE_CENTS * math.log2(5.0**0.25)
    fifths_steps = (0, 7, 2, -3, 4, -1, 6, 1, 8, 3, -2, 5)
    values = [((step * fifth) % _OCTAVE_CENTS) for step in fifths_steps[1:]]
    values.sort()
    values.append(_OCTAVE_CENTS)
    return tuple(values)


_RAW_PRESETS: dict[str, tuple[str, tuple[float, ...]]] = {
    "12-TET": (
        "12-tone equal temperament",
        tuple(100.0 * i for i in range(1, 13)),
    ),
    "just_intonation": (
        "5-limit symmetric chromatic just intonation",
        tuple(
            _ratio_to_cents(r)
            for r in (
                "16/15",
                "9/8",
                "6/5",
                "5/4",
                "4/3",
                "45/32",
                "3/2",
                "8/5",
                "5/3",
                "9/5",
                "15/8",
                "2/1",
            )
        ),
    ),
    "pythagorean": (
        "3-limit 12-note Pythagorean tuning",
        tuple(
            _ratio_to_cents(r)
            for r in (
                "256/243",
                "9/8",
                "32/27",
                "81/64",
                "4/3",
                "729/512",
                "3/2",
                "128/81",
                "27/16",
                "16/9",
                "243/128",
                "2/1",
            )
        ),
    ),
    "meantone": (
        "Quarter-comma meantone (12-note, Eb..G#)",
        _quarter_comma_meantone_cents(),
    ),
    "24-TET": (
        "24-tone equal temperament (quarter-tone / Arabic maqam)",
        tuple(50.0 * i for i in range(1, 25)),
    ),
    "22-shruti": (
        "Indian classical 22-shruti system",
        tuple(
            _ratio_to_cents(r)
            for r in (
                "256/243",
                "16/15",
                "10/9",
                "9/8",
                "32/27",
                "6/5",
                "5/4",
                "81/64",
                "4/3",
                "27/20",
                "45/32",
                "729/512",
                "3/2",
                "128/81",
                "8/5",
                "5/3",
                "27/16",
                "16/9",
                "9/5",
                "15/8",
                "243/128",
                "2/1",
            )
        ),
    ),
    "pelog": (
        "7-tone Javanese/Balinese Pelog (typical ensemble approximation)",
        (120.0, 270.0, 540.0, 670.0, 785.0, 955.0, 1200.0),
    ),
    "pelog_5": (
        "5-tone Javanese Pelog subset (degrees 1-2-3-5-6)",
        (120.0, 270.0, 670.0, 785.0, 1200.0),
    ),
    "slendro": (
        "5-tone Javanese Slendro (equidistant 240-cent approximation; real gamelan varies)",
        (240.0, 480.0, 720.0, 960.0, 1200.0),
    ),
}

_PRESET_ALIASES: dict[str, str] = {
    "12-tet": "12-TET",
    "12_tet": "12-TET",
    "12tet": "12-TET",
    "equal": "12-TET",
    "ji": "just_intonation",
    "just": "just_intonation",
    "just_intonation": "just_intonation",
    "just-intonation": "just_intonation",
    "pyth": "pythagorean",
    "pythagorean": "pythagorean",
    "meantone": "meantone",
    "quarter_comma_meantone": "meantone",
    "qc_meantone": "meantone",
    "24-tet": "24-TET",
    "24_tet": "24-TET",
    "24tet": "24-TET",
    "quarter_tone": "24-TET",
    "quarter-tone": "24-TET",
    "arabic": "24-TET",
    "22-shruti": "22-shruti",
    "22_shruti": "22-shruti",
    "shruti": "22-shruti",
    "pelog": "pelog",
    "pelog_5": "pelog_5",
    "pelog-5": "pelog_5",
    "pelog5": "pelog_5",
    "slendro": "slendro",
}


def _normalize_cents(
    cents: Sequence[float],
    *,
    period_cents: float | None = None,
) -> tuple[float, ...]:
    """Normalize a sequence of cents into degrees 1..N ending with the period."""
    values = [float(c) for c in cents]
    if not values:
        raise ParameterValidationError("cents sequence must not be empty")
    for c in values:
        if not math.isfinite(c):
            raise ParameterValidationError(f"cents value must be finite, got {c!r}")

    if abs(values[0]) < 1e-12:
        values = values[1:]
        if not values:
            raise ParameterValidationError(
                "cents sequence must contain at least one interval above 0.0"
            )
        if period_cents is not None and abs(values[-1] - period_cents) > 1e-9:
            values.append(float(period_cents))
        elif period_cents is None and values[-1] < _OCTAVE_CENTS:
            values.append(_OCTAVE_CENTS)
    elif period_cents is not None and abs(values[-1] - period_cents) > 1e-9:
        values.append(float(period_cents))

    if values[-1] <= 0.0:
        raise ParameterValidationError(
            f"period cents must be positive, got {values[-1]!r}"
        )
    return tuple(values)


@dataclass(frozen=True)
class TuningSystem:
    """Immutable microtonal tuning system satisfying ``TuningProtocol``.

    ``cents`` stores scale degrees ``1..N`` in cents above degree 0 (which is
    implicitly ``0.0`` cents), with ``cents[-1]`` acting as the formal period
    (``1200.0`` for octave-repeating scales, or e.g. ``1901.955`` for 3/1
    Bohlen-Pierce).

    Unmapped ``.kbm`` keys obey ``unmapped_policy``:
    - ``"error"`` (default): raise ``ValueError``.
    - ``"12tet"``: fall back to standard 12-TET A4=440 Hz.
    - ``"nearest"``: map to the nearest mapped MIDI note within the mapping range
      (ties prefer the lower note).
    """

    name: str
    cents: tuple[float, ...]
    root_midi: int = 60
    reference_midi: int = _A4_MIDI
    reference_hz: float = _A4_HZ
    kbm: KeyboardMapping | None = None
    description: str = ""
    unmapped_policy: UnmappedPolicy = "error"

    def __post_init__(self) -> None:
        if not self.cents:
            raise ParameterValidationError("TuningSystem.cents must not be empty")
        if not all(math.isfinite(c) for c in self.cents):
            raise ParameterValidationError("All cents values must be finite")
        if self.cents[-1] <= 0.0:
            raise ParameterValidationError(
                f"Period cents must be positive, got {self.cents[-1]}"
            )
        if not math.isfinite(self.reference_hz) or self.reference_hz <= 0.0:
            raise ParameterValidationError(
                f"reference_hz must be finite and positive, got {self.reference_hz}"
            )
        if self.unmapped_policy not in ("error", "12tet", "nearest"):
            raise ParameterValidationError(
                f"Unknown unmapped_policy: {self.unmapped_policy!r}"
            )

    @property
    def steps_per_period(self) -> int:
        """Number of scale degrees per repeating period."""
        return len(self.cents)

    @property
    def period_cents(self) -> float:
        """Size of the formal period in cents (1200.0 for octave-repeating scales)."""
        return self.cents[-1]

    def _degree_to_cents(
        self, degree_offset: int, period_degree: int | None = None
    ) -> float:
        """Convert an integer scale-degree offset from degree 0 to cents."""
        n = (
            period_degree
            if (period_degree is not None and period_degree > 0)
            else len(self.cents)
        )
        period_idx, degree = divmod(degree_offset, n)
        if degree == 0:
            step_cents = 0.0
        elif degree - 1 < len(self.cents):
            step_cents = self.cents[degree - 1]
        else:
            extra_periods, rem = divmod(degree, len(self.cents))
            step_cents = extra_periods * self.period_cents + (
                0.0 if rem == 0 else self.cents[rem - 1]
            )
        return period_idx * self.period_cents + step_cents

    def _midi_to_degree_offset(self, midi_note: int) -> int | None:
        """Map a MIDI note number to a scale-degree offset from ``root_midi`` / ``middle_midi``."""
        note = int(midi_note)
        if self.kbm is None or self.kbm.map_size == 0:
            anchor = self.kbm.middle_midi if self.kbm is not None else self.root_midi
            return note - anchor

        if note < self.kbm.first_midi or note > self.kbm.last_midi:
            return None

        cycle, idx = divmod(note - self.kbm.middle_midi, self.kbm.map_size)
        degree = self.kbm.mapping[idx]
        if degree is None:
            return None

        period_deg = (
            self.kbm.formal_octave if self.kbm.formal_octave > 0 else len(self.cents)
        )
        return cycle * period_deg + degree

    def _resolve_cents_from_root(self, midi_note: int) -> tuple[float, bool]:
        """Return ``(cents_from_root, is_mapped)`` for ``midi_note``."""
        degree_offset = self._midi_to_degree_offset(midi_note)
        if degree_offset is None:
            return 0.0, False
        period_deg = (
            self.kbm.formal_octave
            if (self.kbm and self.kbm.formal_octave > 0)
            else None
        )
        return self._degree_to_cents(degree_offset, period_degree=period_deg), True

    def _nearest_mapped_midi(self, midi_note: int) -> int | None:
        """Find the closest mapped MIDI note within ``kbm`` bounds."""
        if self.kbm is None or self.kbm.map_size == 0:
            return midi_note
        if all(degree is None for degree in self.kbm.mapping):
            return None
        lo, hi = self.kbm.first_midi, self.kbm.last_midi
        if lo > hi:
            return None

        start = min(max(int(midi_note), lo), hi)
        if self._midi_to_degree_offset(start) is not None:
            return start

        for dist in range(1, self.kbm.map_size):
            lower = start - dist
            upper = start + dist
            if lower < lo and upper > hi:
                break
            if lower >= lo and self._midi_to_degree_offset(lower) is not None:
                return lower
            if upper <= hi and self._midi_to_degree_offset(upper) is not None:
                return upper
        return None

    def note_to_hz(self, midi_note: int, fine_pitch_cents: float = 0.0) -> float:
        """Convert a MIDI note number (and optional fine pitch in cents) to Hz."""
        note_cents, is_mapped = self._resolve_cents_from_root(midi_note)
        if not is_mapped:
            if self.unmapped_policy == "error":
                raise ParameterValidationError(
                    f"MIDI note {midi_note} is unmapped in tuning system {self.name!r}"
                )
            if self.unmapped_policy == "12tet":
                return _twelve_tet_hz(midi_note, fine_pitch_cents)
            nearest = self._nearest_mapped_midi(midi_note)
            if nearest is None:
                raise ParameterValidationError(
                    f"No mapped MIDI notes available in tuning system {self.name!r}"
                )
            note_cents, _ = self._resolve_cents_from_root(nearest)

        ref_midi = (
            self.kbm.reference_midi if self.kbm is not None else self.reference_midi
        )
        ref_hz = self.kbm.reference_hz if self.kbm is not None else self.reference_hz
        ref_cents, ref_mapped = self._resolve_cents_from_root(ref_midi)
        if not ref_mapped:
            anchor = self.kbm.middle_midi if self.kbm is not None else self.root_midi
            ref_cents = self._degree_to_cents(ref_midi - anchor)

        return ref_hz * (
            2.0 ** ((note_cents - ref_cents + fine_pitch_cents) / _OCTAVE_CENTS)
        )

    def midi_to_hz(self, midi_note: int, fine_pitch_cents: float = 0.0) -> float:
        """Alias for :meth:`note_to_hz`."""
        return self.note_to_hz(midi_note, fine_pitch_cents)

    def cents_offset(self, midi_note: int) -> float:
        """Return cents deviation of ``midi_note`` relative to 12-TET A4=440 Hz."""
        hz = self.note_to_hz(midi_note)
        tet_hz = _twelve_tet_hz(midi_note)
        return _OCTAVE_CENTS * math.log2(hz / tet_hz)

    def scale_frequencies(self, midi_notes: Sequence[int]) -> list[float]:
        """Return frequencies in Hz for a sequence of MIDI note numbers."""
        return [self.note_to_hz(int(m)) for m in midi_notes]

    @classmethod
    def preset(
        cls,
        name: str,
        *,
        root_midi: int = 60,
        reference_midi: int = _A4_MIDI,
        reference_hz: float = _A4_HZ,
    ) -> TuningSystem:
        """Instantiate a built-in tuning preset by canonical name or alias."""
        key = _PRESET_ALIASES.get(name.strip().lower())
        if key is None:
            available = ", ".join(sorted(_RAW_PRESETS.keys()))
            raise LookupValidationError(
                f"Unknown tuning preset {name!r}. Available presets: {available}"
            )
        description, cents = _RAW_PRESETS[key]
        return cls(
            name=key,
            cents=cents,
            root_midi=root_midi,
            reference_midi=reference_midi,
            reference_hz=reference_hz,
            description=description,
        )

    @classmethod
    def from_cents(
        cls,
        cents: Sequence[float],
        *,
        name: str = "custom_cents",
        period_cents: float | None = None,
        root_midi: int = 60,
        reference_midi: int = _A4_MIDI,
        reference_hz: float = _A4_HZ,
        description: str = "",
    ) -> TuningSystem:
        """Construct a ``TuningSystem`` from intervals given in cents."""
        normalized = _normalize_cents(cents, period_cents=period_cents)
        return cls(
            name=name,
            cents=normalized,
            root_midi=root_midi,
            reference_midi=reference_midi,
            reference_hz=reference_hz,
            description=description,
        )

    @classmethod
    def from_ratios(
        cls,
        ratios: Sequence[float | int | Fraction | str],
        *,
        name: str = "custom_ratios",
        period_ratio: float | Fraction | str | None = None,
        root_midi: int = 60,
        reference_midi: int = _A4_MIDI,
        reference_hz: float = _A4_HZ,
        description: str = "",
    ) -> TuningSystem:
        """Construct a ``TuningSystem`` from positive frequency ratios."""
        cents = [_ratio_to_cents(r) for r in ratios]
        period_c = _ratio_to_cents(period_ratio) if period_ratio is not None else None
        normalized = _normalize_cents(cents, period_cents=period_c)
        return cls(
            name=name,
            cents=normalized,
            root_midi=root_midi,
            reference_midi=reference_midi,
            reference_hz=reference_hz,
            description=description,
        )

    @classmethod
    def from_scl(
        cls,
        path_or_text: str | Path,
        *,
        kbm: str | Path | None = None,
        root_midi: int = 60,
        reference_midi: int = _A4_MIDI,
        reference_hz: float = _A4_HZ,
        name: str | None = None,
        unmapped_policy: UnmappedPolicy = "error",
    ) -> TuningSystem:
        """Construct a ``TuningSystem`` from a Scala ``.scl`` file or text string.

        Optionally applies a Scala ``.kbm`` keyboard mapping file or text string.
        When ``kbm`` is provided, its ``middle_midi``, ``reference_midi``, and
        ``reference_hz`` take precedence over the keyword arguments.
        """
        scl_text = _read_text_or_path(path_or_text)
        parsed = parse_scl(scl_text)
        if not parsed.cents:
            raise ParameterValidationError(
                "Cannot construct TuningSystem from a 0-note .scl scale"
            )

        parsed_kbm: KeyboardMapping | None = None
        if kbm is not None:
            kbm_text = _read_text_or_path(kbm)
            parsed_kbm = parse_kbm(kbm_text)
            root_midi = parsed_kbm.middle_midi
            reference_midi = parsed_kbm.reference_midi
            reference_hz = parsed_kbm.reference_hz

        resolved_name = name or (
            path_or_text.stem
            if isinstance(path_or_text, Path)
            else (parsed.description or "scala_custom")
        )
        return cls(
            name=resolved_name,
            cents=parsed.cents,
            root_midi=root_midi,
            reference_midi=reference_midi,
            reference_hz=reference_hz,
            kbm=parsed_kbm,
            description=parsed.description,
            unmapped_policy=unmapped_policy,
        )

    @classmethod
    def from_kbm(
        cls,
        scl_path_or_text: str | Path,
        kbm_path_or_text: str | Path,
        *,
        name: str | None = None,
        unmapped_policy: UnmappedPolicy = "error",
    ) -> TuningSystem:
        """Convenience constructor pairing a Scala ``.scl`` scale with a ``.kbm`` map."""
        return cls.from_scl(
            scl_path_or_text,
            kbm=kbm_path_or_text,
            name=name,
            unmapped_policy=unmapped_policy,
        )


TUNING_PRESETS: dict[str, TuningSystem] = {
    preset_name: TuningSystem.preset(preset_name) for preset_name in _RAW_PRESETS
}
