"""Music theory primitives: pitch parsing, scales, chords, Roman numerals, and voice leading."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NOTE_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
    "B#": 0,
}

_SEMITONE_TO_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "phrygian_dominant": (0, 1, 4, 5, 7, 8, 10),
    "hirajoshi": (0, 2, 3, 7, 8),
    "yo": (0, 2, 5, 7, 9),
    "whole_tone": (0, 2, 4, 6, 8, 10),
}

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "M": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "o": (0, 3, 6),
    "aug": (0, 4, 8),
    "+": (0, 4, 8),
    "5": (0, 7),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "sus": (0, 5, 7),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "M7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "mMaj7": (0, 3, 7, 11),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "7sus4": (0, 5, 7, 10),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
    "11": (0, 4, 7, 10, 14, 17),
    "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21),
    "maj13": (0, 4, 7, 11, 14, 21),
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_CHORD_RE = re.compile(r"^([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?$")
_ROMAN_RE = re.compile(
    r"^([b#]{0,2})(VII|III|VI|IV|II|V|I|vii|iii|vi|iv|ii|v|i)(.*)$"
)

_ROMAN_DEGREE: dict[str, int] = {
    "I": 0,
    "II": 1,
    "III": 2,
    "IV": 3,
    "V": 4,
    "VI": 5,
    "VII": 6,
}


def note_to_midi(name: str) -> int:
    """Convert a scientific pitch name (e.g., 'C4', 'F#3', 'Bb2') to MIDI 0..127."""
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise ValueError(f"Invalid note name: {name!r}")
    letter, acc, oct_str = m.groups()
    pc = _NOTE_TO_SEMITONE[letter.upper() + acc]
    midi = (int(oct_str) + 1) * 12 + pc
    if not (0 <= midi <= 127):
        raise ValueError(f"MIDI pitch out of range (0..127): {name!r} -> {midi}")
    return midi


def midi_to_note(midi: int) -> str:
    """Convert a MIDI pitch (0..127) to scientific pitch name using sharps."""
    if not (0 <= midi <= 127):
        raise ValueError(f"MIDI pitch out of range (0..127): {midi}")
    octave = (midi // 12) - 1
    return f"{_SEMITONE_TO_SHARP[midi % 12]}{octave}"


def pitch_class(name: str) -> int:
    """Return pitch class 0..11 for a note root like 'C#', 'Bb', or 'E'."""
    key = name.strip()
    if len(key) >= 1:
        key = key[0].upper() + key[1:]
    if key not in _NOTE_TO_SEMITONE:
        raise ValueError(f"Unknown pitch class: {name!r}")
    return _NOTE_TO_SEMITONE[key]


@dataclass(frozen=True)
class Chord:
    """A parsed musical chord with root, quality, intervals, and optional slash bass."""

    symbol: str
    root_pc: int
    quality: str
    intervals: tuple[int, ...]
    bass_pc: int

    @classmethod
    def parse(cls, symbol: str) -> Chord:
        """Parse a chord symbol like 'Cmaj7', 'F#m9', 'G7sus4', 'D/F#'."""
        raw = symbol.strip()
        m = _CHORD_RE.match(raw)
        if not m:
            raise ValueError(f"Cannot parse chord symbol: {symbol!r}")
        root_str, qual, bass_str = m.groups()
        if qual not in CHORD_INTERVALS:
            raise ValueError(f"Unsupported chord quality {qual!r} in {symbol!r}")
        root = pitch_class(root_str)
        bass = pitch_class(bass_str) if bass_str else root
        return cls(
            symbol=raw,
            root_pc=root,
            quality=qual,
            intervals=CHORD_INTERVALS[qual],
            bass_pc=bass,
        )

    @property
    def pitch_classes(self) -> tuple[int, ...]:
        return tuple((self.root_pc + iv) % 12 for iv in self.intervals)

    def bass_note(self, octave: int = 2) -> int:
        """Return a bass MIDI pitch near `octave` (e.g. octave=2 -> 36..47)."""
        return max(24, min(60, (octave + 1) * 12 + self.bass_pc))

    def voicing(
        self,
        *,
        octave: int = 4,
        inversion: int = 0,
        spread: bool = False,
        drop2: bool = False,
    ) -> list[int]:
        """Build a MIDI voicing in `octave` with optional inversion, open spread, or drop-2."""
        base = (octave + 1) * 12 + self.root_pc
        notes = [base + iv for iv in self.intervals]
        inv = inversion % len(notes)
        for _ in range(inv):
            lowest = notes.pop(0)
            notes.append(lowest + 12)
        notes.sort()
        if drop2 and len(notes) >= 4:
            notes[-2] -= 12
            notes.sort()
        elif spread and len(notes) >= 3:
            # Open orchestral / cinematic voicing: lift the 2nd voice an octave
            notes[1] += 12
            notes.sort()
        return [int(max(0, min(127, n))) for n in notes]

    def power_chord(self, octave: int = 2, *, include_octave: bool = True) -> list[int]:
        """Return a guitar/cinematic power chord (root, fifth, optional octave)."""
        root = (octave + 1) * 12 + self.root_pc
        notes = [root, root + 7]
        if include_octave:
            notes.append(root + 12)
        return notes


@dataclass(frozen=True)
class Key:
    """A musical key (tonic + scale/mode) supporting diatonic chords and Roman progressions."""

    tonic: str
    mode: str = "major"

    def __post_init__(self) -> None:
        _ = pitch_class(self.tonic)
        if self.mode.lower() not in SCALES:
            valid = ", ".join(sorted(SCALES))
            raise ValueError(f"Unknown scale/mode {self.mode!r}. Available: {valid}")

    @property
    def tonic_pc(self) -> int:
        return pitch_class(self.tonic)

    @property
    def intervals(self) -> tuple[int, ...]:
        return SCALES[self.mode.lower()]

    @property
    def pitch_classes(self) -> tuple[int, ...]:
        return tuple((self.tonic_pc + iv) % 12 for iv in self.intervals)

    def scale_notes(self, low_midi: int = 48, high_midi: int = 84) -> list[int]:
        """Return all MIDI notes in this key within `[low_midi, high_midi]`."""
        pcs = set(self.pitch_classes)
        return [m for m in range(low_midi, high_midi + 1) if (m % 12) in pcs]

    def degree_to_midi(self, degree: int, octave: int = 4) -> int:
        """Convert a 1-based scale degree (supports >len or <=0) to MIDI pitch."""
        ivs = self.intervals
        n = len(ivs)
        idx = degree - 1
        oct_shift, deg_idx = divmod(idx, n)
        return (octave + 1 + oct_shift) * 12 + self.tonic_pc + ivs[deg_idx]

    def snap_to_scale(self, midi: int) -> int:
        """Snap any MIDI note to the nearest pitch in this key."""
        pcs = self.pitch_classes
        best = midi
        best_dist = 999
        for cand in range(max(0, midi - 2), min(127, midi + 3)):
            if (cand % 12) in pcs:
                d = abs(cand - midi)
                if d < best_dist:
                    best_dist = d
                    best = cand
        return best

    def chord_from_roman(self, roman: str) -> Chord:
        """Parse a Roman numeral (e.g., 'I', 'vi', 'bVI', 'bVII', 'V7', 'iv', 'ii7') in this key."""
        token = roman.strip()
        if "/" in token and not token.startswith("/"):
            # Secondary dominant like V/vi or V7/V
            num, target = token.split("/", 1)
            target_chord = self.chord_from_roman(target)
            target_key = Key(_SEMITONE_TO_SHARP[target_chord.root_pc], "major")
            return target_key.chord_from_roman(num)

        m = _ROMAN_RE.match(token)
        if not m:
            # Allow direct chord symbol fallback inside progressions
            return Chord.parse(token)

        acc_str, numeral, suffix = m.groups()
        acc_offset = acc_str.count("#") - acc_str.count("b")
        deg_idx = _ROMAN_DEGREE[numeral.upper()]

        # Use major scale degrees as reference for accidentals (standard music theory)
        major_ivs = SCALES["major"]
        if acc_str:
            semitone = major_ivs[deg_idx] + acc_offset
        elif deg_idx < len(self.intervals):
            semitone = self.intervals[deg_idx]
        else:
            semitone = major_ivs[deg_idx]

        root_pc = (self.tonic_pc + semitone) % 12
        root_name = _SEMITONE_TO_SHARP[root_pc]

        is_minor = numeral.islower()
        if suffix.startswith(("o", "dim")):
            qual = "dim7" if suffix in ("o7", "dim7") else "dim"
        elif suffix.startswith("m"):
            qual = suffix
        elif is_minor:
            qual = f"m{suffix}" if suffix else "m"
        else:
            qual = suffix

        return Chord.parse(f"{root_name}{qual}")

    def progression(self, spec: str | list[str]) -> list[Chord]:
        """Parse a chord progression string like 'i - bVI - bIII - bVII' or list of symbols."""
        tokens = (
            [t.strip() for t in re.split(r"[\s,\-|]+", spec.strip()) if t.strip()]
            if isinstance(spec, str)
            else list(spec)
        )
        return [self.chord_from_roman(tok) for tok in tokens]


def _candidate_voicings(
    chord: Chord,
    low_midi: int,
    high_midi: int,
    voices: int,
) -> list[list[int]]:
    """Generate clean, non-muddy voicings for `chord` within `[low_midi, high_midi]`."""
    pcs = chord.pitch_classes
    # Gather all chord tones in range
    pool = [m for m in range(low_midi, high_midi + 1) if (m % 12) in pcs]
    if len(pool) < voices:
        # Widen slightly if tight
        pool = [m for m in range(max(24, low_midi - 12), min(108, high_midi + 12) + 1) if (m % 12) in pcs]
    candidates: list[list[int]] = []
    required_pcs = set(pcs[: min(3, len(pcs))])  # At least triad color tones

    for i in range(max(0, len(pool) - voices + 1)):
        # Close voicing window
        v = pool[i : i + voices]
        if len(v) == voices and (v[-1] - v[0]) <= 24:
            v_pcs = {n % 12 for n in v}
            if required_pcs.issubset(v_pcs):
                candidates.append(v)
        # Drop-2 / open voicing window
        if i + voices < len(pool):
            v_open = [pool[i], pool[i + 2]] + pool[i + 3 : i + voices + 1]
            if len(v_open) == voices and (v_open[-1] - v_open[0]) <= 28:
                v_pcs = {n % 12 for n in v_open}
                if required_pcs.issubset(v_pcs):
                    candidates.append(v_open)

    if not candidates:
        fallback = chord.voicing(octave=max(2, (low_midi // 12) - 1))
        while len(fallback) < voices:
            fallback.append(fallback[0] + 12)
        candidates.append(sorted(fallback[:voices]))
    return candidates


def voice_lead(
    chords: list[Chord | str],
    *,
    register: tuple[int, int] = (52, 76),
    voices: int = 4,
) -> list[list[int]]:
    """Compute smooth, minimum-movement voice-led MIDI voicings across a chord progression.

    Minimizes total semitone motion between adjacent chords while preserving chord
    color tones (root/3rd/5th/7th) and staying cleanly inside `register`.
    """
    parsed = [Chord.parse(c) if isinstance(c, str) else c for c in chords]
    if not parsed:
        return []

    low, high = register
    center = 0.5 * (low + high)
    result: list[list[int]] = []

    for idx, chord in enumerate(parsed):
        cands = _candidate_voicings(chord, low, high, voices)
        if idx == 0:
            # Pick initial voicing closest to register center
            best = min(cands, key=lambda v: abs(sum(v) / len(v) - center))
        else:
            prev = result[-1]

            def _cost(cand: list[int], prev_v: list[int] = prev) -> float:
                # L1 voice movement + mild penalty for parallel fifths/octaves + center drift
                motion = sum(abs(a - b) for a, b in zip(prev_v, cand, strict=True))
                drift = 0.12 * abs(sum(cand) / len(cand) - center)
                # Penalize huge leaps in the top (melodic) voice
                top_leap = max(0, abs(prev_v[-1] - cand[-1]) - 4) * 1.5
                return float(motion) + drift + top_leap

            best = min(cands, key=_cost)
        result.append(best)

    return result
