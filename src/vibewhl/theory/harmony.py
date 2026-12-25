"""Music theory primitives: pitch parsing, scales, chords, Harte notation, Roman numerals, modulations, and voice leading."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from vibewhl.theory._suggestions import format_unknown_name_error
from vibewhl.theory.tuning import TuningSystem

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

# Relative scale-degree interval map for Harte bass degrees (e.g. C:maj/3, A:min/b3, G:7/b7)
_DEGREE_TO_SEMITONE: dict[str, int] = {
    "1": 0,
    "b2": 1,
    "2": 2,
    "#2": 3,
    "b3": 3,
    "3": 4,
    "4": 5,
    "#4": 6,
    "b5": 6,
    "5": 7,
    "#5": 8,
    "b6": 8,
    "6": 9,
    "bb7": 9,
    "b7": 10,
    "7": 11,
    "b9": 1,
    "9": 2,
    "#9": 3,
    "11": 5,
    "#11": 6,
    "b13": 8,
    "13": 9,
}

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
    # Japanese & otaku/jazz scales
    "insen": (0, 1, 5, 7, 10),
    "iwato": (0, 1, 5, 6, 10),
    "ryukyu": (0, 4, 5, 7, 11),
    "lydian_dominant": (0, 2, 4, 6, 7, 9, 10),
    "altered": (0, 1, 3, 4, 6, 8, 10),
    "half_whole_dim": (0, 1, 3, 4, 6, 7, 9, 10),
    "whole_half_dim": (0, 2, 3, 5, 6, 8, 9, 11),
    # Arabic Maqamat (12-TET semitone approximations; pair with MAQAM_QUARTER_TONE_CENTS + TuningSystem)
    "hijaz": (0, 1, 4, 5, 7, 8, 10),
    "bayati": (0, 2, 3, 5, 7, 8, 10),
    "rast": (0, 2, 4, 5, 7, 9, 10),
    "saba": (0, 2, 3, 4, 7, 8, 10),
    "nahawand": (0, 2, 3, 5, 7, 8, 11),
    "kurd": (0, 1, 3, 5, 7, 8, 10),
    # Hindustani / Carnatic Thaats
    "bhairav": (0, 1, 4, 5, 7, 8, 11),
    "kalyan": (0, 2, 4, 6, 7, 9, 11),
    "kafi": (0, 2, 3, 5, 7, 9, 10),
    "asavari": (0, 2, 3, 5, 7, 8, 10),
    "todi": (0, 1, 3, 6, 7, 8, 11),
    "purvi": (0, 1, 4, 6, 7, 8, 11),
    "marwa": (0, 1, 4, 6, 7, 9, 11),
    "bhairavi": (0, 1, 3, 5, 7, 8, 10),
    # East Asian Pentatonics (Chinese Wusheng / 五聲音階)
    "gong": (0, 2, 4, 7, 9),
    "shang": (0, 2, 5, 7, 10),
    "jiao": (0, 3, 5, 8, 10),
    "zhi": (0, 2, 5, 7, 9),
    "yu": (0, 3, 5, 7, 10),
    # Balkan / Klezmer
    "freygish": (0, 1, 4, 5, 7, 8, 10),
    "ukrainian_dorian": (0, 2, 3, 6, 7, 9, 10),
    "misheberak": (0, 2, 3, 6, 7, 9, 10),
    # Bebop scales
    "bebop_dominant": (0, 2, 4, 5, 7, 9, 10, 11),
    "bebop_major": (0, 2, 4, 5, 7, 8, 9, 11),
    "bebop_dorian": (0, 2, 3, 4, 5, 7, 9, 10),
    "bebop_minor": (0, 2, 3, 5, 7, 8, 9, 10),
}

# Authentic 24-TET quarter-tone cents tables for Arabic maqamat.
# Pair with TuningSystem.from_cents(...) for microtonal playback.
MAQAM_QUARTER_TONE_CENTS: dict[str, tuple[float, ...]] = {
    "bayati": (0.0, 150.0, 300.0, 500.0, 700.0, 800.0, 1000.0),
    "rast": (0.0, 200.0, 350.0, 500.0, 700.0, 900.0, 1050.0),
    "saba": (0.0, 150.0, 300.0, 400.0, 700.0, 800.0, 1000.0),
    "hijaz": (0.0, 100.0, 400.0, 500.0, 700.0, 800.0, 1000.0),
    "nahawand": (0.0, 200.0, 300.0, 500.0, 700.0, 800.0, 1100.0),
    "kurd": (0.0, 100.0, 300.0, 500.0, 700.0, 800.0, 1000.0),
}

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    # Triads & power/suspended chords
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
    "1": (0,),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "sus": (0, 5, 7),
    "sus24": (0, 2, 5, 7),
    # 6th & 6/9 chords (pop/jazz + Harte shorthands)
    "6": (0, 4, 7, 9),
    "maj6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "min6": (0, 3, 7, 9),
    "6/9": (0, 4, 7, 9, 14),
    "69": (0, 4, 7, 9, 14),
    "maj6(9)": (0, 4, 7, 9, 14),
    "m6/9": (0, 3, 7, 9, 14),
    # 7th chords (pop/jazz + Harte/IdolSongsJp shorthands)
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "M7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10),
    "mMaj7": (0, 3, 7, 11),
    "minmaj7": (0, 3, 7, 11),
    "dim7": (0, 3, 6, 9),
    "o7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "hdim7": (0, 3, 6, 10),
    "ø": (0, 3, 6, 10),
    "ø7": (0, 3, 6, 10),
    "aug7": (0, 4, 8, 10),
    "7#5": (0, 4, 8, 10),
    "+7": (0, 4, 8, 10),
    "augM7": (0, 4, 8, 11),
    "maj7#5": (0, 4, 8, 11),
    "7b5": (0, 4, 6, 10),
    "7sus4": (0, 5, 7, 10),
    "sus4(b7)": (0, 5, 7, 10),
    # Altered & suspended dominants (common in J-Pop / anime / Vocaloid / Future Bass)
    "7b9": (0, 4, 7, 10, 13),
    "7#9": (0, 4, 7, 10, 15),
    "7alt": (0, 4, 7, 10, 13, 20),
    "7b9b13": (0, 4, 7, 10, 13, 20),
    "9sus4": (0, 5, 7, 10, 14),
    "13sus4": (0, 5, 7, 10, 14, 21),
    # Add & extended chords (9th / 11th / 13th)
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "add11": (0, 4, 7, 17),
    "madd11": (0, 3, 7, 17),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
    "min9": (0, 3, 7, 10, 14),
    "11": (0, 4, 7, 10, 14, 17),
    "maj11": (0, 4, 7, 11, 14, 17),
    "maj7#11": (0, 4, 7, 11, 18),
    "m11": (0, 3, 7, 10, 14, 17),
    "min11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21),
    "maj13": (0, 4, 7, 11, 14, 21),
    "m13": (0, 3, 7, 10, 14, 21),
    "min13": (0, 3, 7, 10, 14, 21),
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_CHORD_RE = re.compile(r"^([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?$")
_HARTE_RE = re.compile(r"^([A-G][#b]?):([^/\s]+)(?:/([#b]{0,2}\d+))?$")
_ROMAN_RE = re.compile(r"^([b#]{0,2})(VII|III|VI|IV|II|V|I|vii|iii|vi|iv|ii|v|i)(.*)$")
_BASS_DEGREE_RE = re.compile(r"^([b#]{0,2})([1-7])$")

_ROMAN_DEGREE: dict[str, int] = {
    "I": 0,
    "II": 1,
    "III": 2,
    "IV": 3,
    "V": 4,
    "VI": 5,
    "VII": 6,
}


def _normalize_chord_text(text: str) -> str:
    """Normalize common Unicode music symbols to ASCII equivalents."""
    s = text.strip()
    s = (
        s.replace("♭", "b")
        .replace("♯", "#")
        .replace("△", "maj")
        .replace("Δ", "maj")
        .replace("°", "o")
    )
    # Normalize parenthesized tensions like G7(b9) -> G7b9, E7(#5) -> E7#5, Bm7(b5) -> Bm7b5, Cm(maj7) -> CmMaj7
    s = s.replace("(maj7)", "Maj7").replace("(b9)", "b9").replace("(#9)", "#9")
    s = s.replace("(b5)", "b5").replace("(#5)", "#5").replace("(#11)", "#11")
    return s


def note_to_midi(name: str) -> int:
    """Convert a scientific pitch name (e.g., 'C4', 'F#3', 'Bb2') to MIDI 0..127."""
    m = _NOTE_RE.match(name.strip().replace("♭", "b").replace("♯", "#"))
    if not m:
        raise ValueError(
            f"Invalid note name: {name!r}. "
            "Expected scientific pitch like 'C4', 'F#3', or 'Bb2' (A-G, optional #/b, octave -1..9)."
        )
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
    key = name.strip().replace("♭", "b").replace("♯", "#")
    if len(key) >= 1:
        key = key[0].upper() + key[1:]
    if key not in _NOTE_TO_SEMITONE:
        raise ValueError(
            format_unknown_name_error(
                "pitch class",
                name,
                _NOTE_TO_SEMITONE,
                prefix=f"Unknown pitch class: {name!r}.",
                max_available=0,
                extra_hint="Expected a note root like 'C', 'F#', or 'Bb'.",
            )
        )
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
        """Parse a pop/jazz or Harte chord symbol (e.g., 'Cmaj7', 'F#m9', 'G7sus4', 'D/F#', 'C:min7', 'C:maj/3')."""
        raw = symbol.strip()
        norm = _normalize_chord_text(raw)

        # Harte shorthand syntax: root:quality(/bass_degree)
        if ":" in norm:
            hm = _HARTE_RE.match(norm)
            if not hm:
                raise ValueError(
                    f"Cannot parse Harte chord symbol: {symbol!r}. "
                    "Expected Harte syntax like 'C:maj', 'A:min7', or 'C:maj/3'."
                )
            root_str, qual, bass_deg = hm.groups()
            if qual not in CHORD_INTERVALS:
                raise ValueError(
                    format_unknown_name_error(
                        "Harte chord quality",
                        qual,
                        (k for k in CHORD_INTERVALS if k),
                        prefix=f"Unsupported Harte chord quality {qual!r} in {symbol!r}.",
                        max_available=10,
                    )
                )
            root = pitch_class(root_str)
            if bass_deg:
                if bass_deg not in _DEGREE_TO_SEMITONE:
                    raise ValueError(
                        format_unknown_name_error(
                            "Harte bass degree",
                            bass_deg,
                            _DEGREE_TO_SEMITONE,
                            prefix=f"Unsupported Harte bass degree {bass_deg!r} in {symbol!r}.",
                            max_available=12,
                        )
                    )
                bass = (root + _DEGREE_TO_SEMITONE[bass_deg]) % 12
            else:
                bass = root
            return cls(
                symbol=raw,
                root_pc=root,
                quality=qual,
                intervals=CHORD_INTERVALS[qual],
                bass_pc=bass,
            )

        m = _CHORD_RE.match(norm)
        if not m:
            raise ValueError(
                f"Cannot parse chord symbol: {symbol!r}. "
                "Expected a chord symbol like 'Cmaj7', 'F#m9', 'G7sus4', 'D/F#', or 'C:min7'."
            )
        root_str, qual, bass_str = m.groups()
        if qual not in CHORD_INTERVALS:
            raise ValueError(
                format_unknown_name_error(
                    "chord quality",
                    qual,
                    (k for k in CHORD_INTERVALS if k),
                    prefix=f"Unsupported chord quality {qual!r} in {symbol!r}.",
                    max_available=10,
                )
            )
        root = pitch_class(root_str)
        bass = pitch_class(bass_str) if bass_str else root
        return cls(
            symbol=raw,
            root_pc=root,
            quality=qual,
            intervals=CHORD_INTERVALS[qual],
            bass_pc=bass,
        )

    @classmethod
    def from_harte(cls, label: str) -> Chord | None:
        """Parse a Harte annotation label; returns `None` for no-chord (`'N'`) or unknown (`'X'`)."""
        token = label.strip()
        if not token or token in ("N", "X"):
            return None
        return cls.parse(token)

    @property
    def pitch_classes(self) -> tuple[int, ...]:
        return tuple((self.root_pc + iv) % 12 for iv in self.intervals)

    @property
    def is_slash(self) -> bool:
        return self.bass_pc != self.root_pc

    def guide_tone_pcs(self) -> set[int]:
        """Return pitch classes of the chord's essential guide tones (3rd/sus + 7th/6th)."""
        guides: set[int] = set()
        for iv in self.intervals:
            pc_iv = iv % 12
            # 3rds (m3=3, M3=4), suspended (sus2=2, sus4=5), and 7ths/6ths (6=9, b7=10, M7=11)
            if pc_iv in (2, 3, 4, 5, 9, 10, 11):
                guides.add((self.root_pc + iv) % 12)
        if not guides:
            guides.add(self.root_pc)
        return guides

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

    @classmethod
    def identify(
        cls,
        pitch_classes: Iterable[int | str],
        bass_pc: int | str | None = None,
        weights: Sequence[float] | Mapping[int, float] | None = None,
        *,
        qualities: Sequence[str] | None = None,
    ) -> Chord | None:
        """Identify the best-matching :class:`Chord` from pitch classes and optional weights.

        Scores canonical templates from :data:`CHORD_INTERVALS`, preferring simpler
        qualities on ties, and emits a slash bass when ``bass_pc`` differs from the
        detected root. Returns ``None`` when ``pitch_classes`` is empty or has zero
        total weight.
        """
        pc_names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        default_qualities: tuple[str, ...] = (
            "",
            "m",
            "dim",
            "aug",
            "sus4",
            "sus2",
            "5",
            "7",
            "maj7",
            "m7",
            "dim7",
            "m7b5",
            "mMaj7",
            "6",
            "m6",
            "7sus4",
            "add9",
            "madd9",
            "9",
            "maj9",
            "m9",
            "aug7",
            "augM7",
            "6/9",
            "11",
            "maj11",
            "m11",
            "13",
            "maj13",
            "m13",
        )
        cand_qualities = (
            tuple(q for q in qualities if q in CHORD_INTERVALS)
            if qualities is not None
            else default_qualities
        )
        if not cand_qualities:
            return None

        w = [0.0] * 12
        pcs_list = list(pitch_classes)

        def _to_pc(val: int | str) -> int:
            if isinstance(val, str):
                s = val.strip()
                if s and s[-1].isdigit():
                    return note_to_midi(s) % 12
                return pitch_class(s)
            return int(val) % 12

        if weights is None:
            for item in pcs_list:
                w[_to_pc(item)] += 1.0
        elif isinstance(weights, Mapping):
            if pcs_list:
                for item in pcs_list:
                    pc = _to_pc(item)
                    val = float(weights.get(pc, weights.get(item, 0.0)))  # type: ignore[arg-type]
                    if val > 0.0:
                        w[pc] += val
            else:
                for k, v in weights.items():
                    val = float(v)
                    if val > 0.0:
                        w[int(k) % 12] += val
        else:
            w_seq = [float(x) for x in weights]
            if len(w_seq) == 12 and (not pcs_list or len(pcs_list) != 12):
                for pc, val in enumerate(w_seq):
                    if val > 0.0:
                        w[pc] += val
            elif len(w_seq) == len(pcs_list):
                for item, val in zip(pcs_list, w_seq, strict=False):
                    if val > 0.0:
                        w[_to_pc(item)] += val
            elif len(w_seq) == 12:
                for pc, val in enumerate(w_seq):
                    if val > 0.0:
                        w[pc] += val
            else:
                for item in pcs_list:
                    w[_to_pc(item)] += 1.0

        total = sum(w)
        if total <= 1e-12:
            return None
        w_norm = [v / total for v in w]

        eff_bass: int | None = None
        if bass_pc is not None:
            eff_bass = _to_pc(bass_pc)

        best_score = -1e9
        best_root = 0
        best_qual = cand_qualities[0]

        for q_rank, qual in enumerate(cand_qualities):
            intervals = CHORD_INTERVALS[qual]
            rel_pcs = tuple(dict.fromkeys(iv % 12 for iv in intervals))
            n_tones = len(rel_pcs)
            for root_pc in range(12):
                tpl = {(root_pc + iv) % 12 for iv in rel_pcs}
                in_weight = sum(w_norm[pc] for pc in tpl)
                out_weight = 1.0 - in_weight
                present_ratio = sum(1 for pc in tpl if w_norm[pc] > 1e-6) / float(
                    n_tones
                )
                root_bonus = 0.05 if w_norm[root_pc] > 1e-6 else -0.15
                bass_bonus = 0.0
                if eff_bass is not None:
                    if eff_bass == root_pc:
                        bass_bonus = 0.08
                    elif eff_bass in tpl:
                        bass_bonus = 0.03
                    else:
                        bass_bonus = -0.04
                score = (
                    in_weight
                    + 0.5 * present_ratio
                    - 0.5 * out_weight
                    + root_bonus
                    + bass_bonus
                    - 0.005 * float(n_tones)
                    - 1e-4 * float(q_rank)
                )
                if score > best_score:
                    best_score = score
                    best_root = root_pc
                    best_qual = qual

        final_bass = eff_bass if eff_bass is not None else best_root
        sym = f"{pc_names[best_root]}{best_qual}"
        if final_bass != best_root:
            sym = f"{sym}/{pc_names[final_bass]}"
        return cls(
            symbol=sym,
            root_pc=best_root,
            quality=best_qual,
            intervals=CHORD_INTERVALS[best_qual],
            bass_pc=final_bass,
        )


@dataclass(frozen=True)
class ProgressionPreset:
    """A named harmonic progression template with Roman numerals and metadata."""

    name: str
    category: str
    mode: str
    romans: tuple[str, ...]
    description: str


PROGRESSION_PRESETS: dict[str, ProgressionPreset] = {
    # Royal Road (王道進行 / Ōdō / 4536) family
    "royal_road": ProgressionPreset(
        name="royal_road",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "V7", "iii7", "vi7"),
        description="Royal Road (王道進行 / 4536) 7th-chord form — core J-Pop, anime, and idol chorus loop.",
    ),
    "royal_road_triad": ProgressionPreset(
        name="royal_road_triad",
        category="jpop_anime",
        mode="major",
        romans=("IV", "V", "iii", "vi"),
        description="Royal Road (王道進行) basic triad form.",
    ),
    "royal_road_sec_dom": ProgressionPreset(
        name="royal_road_sec_dom",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "V7", "III7", "vi7"),
        description="Royal Road with secondary dominant III7 (V7/vi) pull into vi7.",
    ),
    "royal_road_modal": ProgressionPreset(
        name="royal_road_modal",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "iv7", "iii7", "vi7"),
        description="Royal Road with borrowed minor subdominant iv7 for bittersweet color.",
    ),
    "royal_road_b9": ProgressionPreset(
        name="royal_road_b9",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "V7b9", "iii7", "vi7"),
        description="Royal Road with altered V7b9 dominant tension.",
    ),
    "royal_road_slash_bass": ProgressionPreset(
        name="royal_road_slash_bass",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "V7/4", "iii7", "vi7"),
        description="Orchestral Royal Road using 3rd-inversion dominant (V7 over scale degree 4) for smooth 4-4-3-6 bass.",
    ),
    "royal_road_extended": ProgressionPreset(
        name="royal_road_extended",
        category="jpop_anime",
        mode="major",
        romans=("IVmaj7", "V7", "iii7", "vi7", "ii7", "V7", "Imaj7", "I7"),
        description="8-chord Royal Road descending-fifths turnaround resolving through ii7-V7-I.",
    ),
    # Komuro (小室進行 / 6451) & J-Core / Eurobeat family
    "komuro": ProgressionPreset(
        name="komuro",
        category="jpop_jcore",
        mode="major",
        romans=("vi", "IV", "V", "I"),
        description="Komuro progression (小室進行 / 6451) — driving 90s J-Pop, Eurobeat, and anime OP chorus.",
    ),
    "komuro_9th": ProgressionPreset(
        name="komuro_9th",
        category="jpop_jcore",
        mode="major",
        romans=("vi9", "IVmaj9", "V9", "Imaj9"),
        description="Komuro progression voiced with lush 9th extensions for modern synth/future bass.",
    ),
    "komuro_minor": ProgressionPreset(
        name="komuro_minor",
        category="jcore",
        mode="minor",
        romans=("i", "bVI", "bVII", "i"),
        description="Minor-key driving dance/trance/J-Core loop (i-bVI-bVII-i).",
    ),
    "jcore_turnaround": ProgressionPreset(
        name="jcore_turnaround",
        category="jcore",
        mode="major",
        romans=("III7", "vi7", "ii7", "V7"),
        description="High-energy J-Core / Happy Hardcore secondary-dominant turnaround.",
    ),
    # Marunouchi Sadistic / Just the Two of Us (丸サ進行 / 4361) family
    "marunouchi": ProgressionPreset(
        name="marunouchi",
        category="vocaloid_citypop",
        mode="major",
        romans=("IVmaj7", "III7", "vi7", "v7", "I7"),
        description="Marunouchi Sadistic / Just the Two of Us (丸サ進行) — double secondary-dominant loop for Vocaloid and City Pop.",
    ),
    "marunouchi_extended": ProgressionPreset(
        name="marunouchi_extended",
        category="vocaloid_citypop",
        mode="major",
        romans=("IVmaj7", "III7b9", "vi9", "v7", "I9"),
        description="Extended Marunouchi progression with III7b9 and 9th color tones.",
    ),
    # Canon & Anisong slash-bass / passing-diminished family
    "canon_slash": ProgressionPreset(
        name="canon_slash",
        category="jpop_anime",
        mode="major",
        romans=("I", "V/VII", "vi", "iii/V", "IV", "I/III", "ii7", "IV/V"),
        description="Japanese Canon progression (カノン進行) with descending scalar slash bass and IV/V (V9sus4) dominant suspension.",
    ),
    "anisong_passing_dim": ProgressionPreset(
        name="anisong_passing_dim",
        category="jpop_anime",
        mode="major",
        romans=("IV", "V", "#vdim7", "vi", "IV", "IV/V", "I"),
        description="Anisong/J-Rock chorus using ascending passing diminished (#vdim7 -> vi) and IV/V suspension.",
    ),
    "anisong_prechorus_pr": ProgressionPreset(
        name="anisong_prechorus_pr",
        category="jpop_anime",
        mode="major",
        romans=("ii7", "I/III", "IVmaj7", "#ivdim7", "bVI", "bVII"),
        description="Anime B-melo (pre-chorus) ascending bass into bVI-bVII preparing a +m3 (PR) chorus modulation to bIII.",
    ),
    # Touhou / ZUN & Heroic Minor family
    "touhou_zun": ProgressionPreset(
        name="touhou_zun",
        category="touhou_doujin",
        mode="minor",
        romans=("bVI", "bVII", "i", "i"),
        description="ZUN progression (ZUN進行) — signature Touhou / doujin danmaku minor cadence.",
    ),
    "touhou_circle_minor": ProgressionPreset(
        name="touhou_circle_minor",
        category="touhou_doujin",
        mode="minor",
        romans=("iv7", "bVII7", "bIIImaj7", "bVImaj7", "iiø7", "V7b9", "i"),
        description="Touhou-style minor circle-of-fifths sequence resolving through iiø7-V7b9-i.",
    ),
    "andalusian_heroic": ProgressionPreset(
        name="andalusian_heroic",
        category="jcore",
        mode="minor",
        romans=("i", "bVII", "bVI", "V7"),
        description="Andalusian / heroic minor descent (i-bVII-bVI-V7) for anime battle themes and Eurobeat.",
    ),
    # Kawaii Future Bass / Idol / Cadential idioms
    "kawaii_future_bass": ProgressionPreset(
        name="kawaii_future_bass",
        category="kawaii_future_bass",
        mode="major",
        romans=("IVmaj9", "V9sus4", "iii7", "vi9", "ii9", "V13sus4", "Imaj9"),
        description="Kawaii Future Bass / modern idol extended 9th & 13sus4 chord loop.",
    ),
    "backdoor_cadence": ProgressionPreset(
        name="backdoor_cadence",
        category="jpop_anime",
        mode="major",
        romans=("iv7", "bVII7", "Imaj7"),
        description="Backdoor cadence (iv7-bVII7-Imaj7) used in anime endings and City Pop.",
    ),
    "mario_cadence": ProgressionPreset(
        name="mario_cadence",
        category="jpop_anime",
        mode="major",
        romans=("bVI", "bVII", "I"),
        description="Aeolian bVI-bVII-I triumphant cadence (Mario / anisong fanfare).",
    ),
    "minor_line_cliche": ProgressionPreset(
        name="minor_line_cliche",
        category="jpop_anime",
        mode="major",
        romans=("vi", "vimMaj7", "vi7", "vi6"),
        description="Descending chromatic inner-voice line cliché over vi.",
    ),
}


def list_progressions(category: str | None = None) -> list[str]:
    """Return sorted progression preset names, optionally filtered by `category`."""
    if category is None:
        return sorted(PROGRESSION_PRESETS)
    cat = category.strip().lower()
    return sorted(k for k, v in PROGRESSION_PRESETS.items() if v.category == cat)


@dataclass(frozen=True)
class Key:
    """A musical key (tonic + scale/mode) supporting diatonic chords, modulations, Roman progressions, and optional microtonal tuning."""

    tonic: str
    mode: str = "major"
    tuning: TuningSystem | None = None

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

    def note_to_hz(self, midi: int, fine_pitch_cents: float = 0.0) -> float:
        """Resolve a MIDI pitch to Hz using ``self.tuning`` (or standard 12-TET when None)."""
        if self.tuning is not None:
            return self.tuning.note_to_hz(int(midi), fine_pitch_cents)
        return 440.0 * (
            2.0 ** (((float(midi) - 69.0) * 100.0 + float(fine_pitch_cents)) / 1200.0)
        )

    def scale_frequencies(self, low_midi: int = 48, high_midi: int = 84) -> list[float]:
        """Return Hz frequencies for all scale notes within ``[low_midi, high_midi]``."""
        return [self.note_to_hz(m) for m in self.scale_notes(low_midi, high_midi)]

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
        for cand in range(max(0, midi - 2), min(128, midi + 3)):
            if (cand % 12) in pcs:
                d = abs(cand - midi)
                if d < best_dist:
                    best_dist = d
                    best = cand
        return best

    def transpose_note_diatonic(self, midi: int, steps: int) -> int:
        """Transpose a single MIDI pitch by ``steps`` diatonic scale degrees in this key.

        Non-scale input notes are first snapped to the nearest in-scale pitch.
        Result is clamped to valid MIDI range ``0..127``.
        """
        snapped = self.snap_to_scale(int(midi))
        all_notes = self.scale_notes(0, 127)
        if not all_notes:
            return int(max(0, min(127, snapped)))
        idx = min(range(len(all_notes)), key=lambda i: abs(all_notes[i] - snapped))
        target_idx = max(0, min(len(all_notes) - 1, idx + int(steps)))
        return all_notes[target_idx]

    def transpose_diatonic(self, midi_notes: Sequence[int], steps: int) -> list[int]:
        """Transpose every note in ``midi_notes`` by ``steps`` diatonic scale degrees.

        Preserves diatonic chord/melody intervals (e.g. C-E-G +1 step in C major -> D-F-A).
        """
        all_notes = self.scale_notes(0, 127)
        if not all_notes:
            return [
                int(max(0, min(127, self.snap_to_scale(int(m))))) for m in midi_notes
            ]
        step_i = int(steps)
        out: list[int] = []
        for m in midi_notes:
            snapped = self.snap_to_scale(int(m))
            idx = min(range(len(all_notes)), key=lambda i: abs(all_notes[i] - snapped))
            target_idx = max(0, min(len(all_notes) - 1, idx + step_i))
            out.append(all_notes[target_idx])
        return out

    def _degree_root_pc(self, deg_str: str) -> int:
        """Resolve an Arabic scale degree (e.g. '3', '4', 'b7', '#4') to pitch class in this key."""
        m = _BASS_DEGREE_RE.match(deg_str.strip())
        if not m:
            raise ValueError(f"Invalid bass scale degree: {deg_str!r}")
        acc_str, deg_num = m.groups()
        acc_offset = acc_str.count("#") - acc_str.count("b")
        deg_idx = int(deg_num) - 1
        major_ivs = SCALES["major"]
        if acc_str:
            semi = major_ivs[deg_idx] + acc_offset
        elif deg_idx < len(self.intervals):
            semi = self.intervals[deg_idx]
        else:
            semi = major_ivs[deg_idx]
        return (self.tonic_pc + semi) % 12

    def chord_from_roman(self, roman: str) -> Chord:
        """Parse a Roman numeral (including secondary dominants and slash/on-chords) in this key.

        Disambiguation rules for `'/'`:
        - Direct chord symbols (`'C/E'`, `'Fmaj7/G'`, `'C:min7'`) are parsed directly via `Chord.parse`.
        - Explicit Arabic bass degrees (`'I/3'`, `'V7/4'`, `'IV/5'`) or `'on'` (`'IVonV'`) always build slash/on-chords.
        - Roman-over-Roman `'LHS/RHS'`:
          * Non-applied chord functions (`I/III`, `IV/V`, `IVmaj7/V`, `iii/V`, `vi/V`) and `V/VII` build slash/on-chords.
          * Applied functions (`V/vi`, `V7/V`, `V7/IV`, `ii7/IV`, `viio7/vi`) build secondary dominants / applied chords.
        """
        token = _normalize_chord_text(roman)

        # 1. Direct Harte or pop/jazz chord symbol (note letters A-G never collide with Roman I/V)
        if ":" in token or (token and token[0] in "ABCDEFG"):
            return Chord.parse(token)

        # 2. Explicit 'on' slash-chord syntax like 'IVonV' or 'V7onIV'
        if "on" in token and not token.startswith("on"):
            lhs, rhs = token.split("on", 1)
            upper = self.chord_from_roman(lhs)
            bass_pc = (
                self._degree_root_pc(rhs)
                if _BASS_DEGREE_RE.match(rhs.strip())
                else self.chord_from_roman(rhs).root_pc
            )
            bass_name = _SEMITONE_TO_SHARP[bass_pc]
            base_sym = upper.symbol.split("/", 1)[0]
            return Chord(
                symbol=f"{base_sym}/{bass_name}",
                root_pc=upper.root_pc,
                quality=upper.quality,
                intervals=upper.intervals,
                bass_pc=bass_pc,
            )

        # 3. Slash syntax: secondary dominant vs. slash/on-chord
        if "/" in token and not token.startswith("/"):
            lhs, rhs = token.split("/", 1)
            # Explicit Arabic bass degree (e.g. 'V7/4', 'I/3', 'IV/5') -> slash chord
            if _BASS_DEGREE_RE.match(rhs.strip()):
                upper = self.chord_from_roman(lhs)
                bass_pc = self._degree_root_pc(rhs)
                bass_name = _SEMITONE_TO_SHARP[bass_pc]
                base_sym = upper.symbol.split("/", 1)[0]
                return Chord(
                    symbol=f"{base_sym}/{bass_name}",
                    root_pc=upper.root_pc,
                    quality=upper.quality,
                    intervals=upper.intervals,
                    bass_pc=bass_pc,
                )

            lhs_m = _ROMAN_RE.match(lhs.strip())
            rhs_m = _ROMAN_RE.match(rhs.strip())
            if lhs_m and rhs_m:
                lhs_acc, lhs_num, _ = lhs_m.groups()
                _, rhs_num, _ = rhs_m.groups()
                is_applied_lhs = lhs_num in ("V", "vii", "ii") or (
                    lhs_acc == "b" and lhs_num == "II"
                )
                # V/VII is virtually always first-inversion V (G/B), not V of VII
                is_slash_override = lhs_num == "V" and rhs_num.upper() == "VII"
                if not is_applied_lhs or is_slash_override:
                    upper = self.chord_from_roman(lhs)
                    bass_pc = self.chord_from_roman(rhs).root_pc
                    bass_name = _SEMITONE_TO_SHARP[bass_pc]
                    base_sym = upper.symbol.split("/", 1)[0]
                    return Chord(
                        symbol=f"{base_sym}/{bass_name}",
                        root_pc=upper.root_pc,
                        quality=upper.quality,
                        intervals=upper.intervals,
                        bass_pc=bass_pc,
                    )

            # Secondary dominant / applied chord (e.g. V7/vi, V7/V, viio7/vi, ii7/IV)
            target_chord = self.chord_from_roman(rhs)
            target_key = Key(_SEMITONE_TO_SHARP[target_chord.root_pc], "major")
            return target_key.chord_from_roman(lhs)

        m = _ROMAN_RE.match(token)
        if not m:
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
        if suffix in ("ø", "ø7", "hdim7", "m7b5"):
            qual = "m7b5"
        elif suffix.startswith(("o", "dim")):
            qual = "dim7" if suffix in ("o7", "dim7") else "dim"
        elif suffix.startswith(("m", "min")):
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

    def named_progression(self, name: str) -> list[Chord]:
        """Realize a named preset from `PROGRESSION_PRESETS` in this key."""
        key_name = name.strip().lower()
        if key_name not in PROGRESSION_PRESETS:
            valid = ", ".join(sorted(PROGRESSION_PRESETS))
            raise KeyError(f"Unknown progression preset {name!r}. Available: {valid}")
        preset = PROGRESSION_PRESETS[key_name]
        return [self.chord_from_roman(tok) for tok in preset.romans]

    def modulate(self, kind: str | int) -> Key:
        """Return a modulated target `Key` using a semitone shift or named anime/J-Pop modulation.

        Supported named kinds:
        - `'truck_driver'` / `'half_step_up'` / `'last_sabi'` (+1 semitone, same mode)
        - `'whole_step_up'` (+2 semitones, same mode)
        - `'pr'` / `'chromatic_mediant_up'` (+3 semitones, e.g. C -> Eb, Li 2026 anime OP #1 modulation)
        - `'rp'` / `'chromatic_mediant_down'` (-3 semitones, e.g. C -> A, Li 2026 anime OP #2 modulation)
        - `'major_third_up'` (+4 semitones) / `'major_third_down'` (-4 semitones)
        - `'relative'` (major <-> relative minor)
        - `'parallel'` (major <-> parallel minor, same tonic)
        """
        if isinstance(kind, int):
            new_pc = (self.tonic_pc + kind) % 12
            return Key(_SEMITONE_TO_SHARP[new_pc], self.mode, tuning=self.tuning)

        k = kind.strip().lower()
        mode_l = self.mode.lower()
        if k in ("truck_driver", "half_step_up", "last_sabi"):
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc + 1) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k == "whole_step_up":
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc + 2) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k in ("pr", "chromatic_mediant_up"):
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc + 3) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k in ("rp", "chromatic_mediant_down"):
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc - 3) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k == "major_third_up":
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc + 4) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k == "major_third_down":
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc - 4) % 12],
                self.mode,
                tuning=self.tuning,
            )
        if k == "relative":
            if "minor" in mode_l or mode_l == "aeolian":
                return Key(
                    _SEMITONE_TO_SHARP[(self.tonic_pc + 3) % 12],
                    "major",
                    tuning=self.tuning,
                )
            return Key(
                _SEMITONE_TO_SHARP[(self.tonic_pc - 3) % 12],
                "minor",
                tuning=self.tuning,
            )
        if k == "parallel":
            if "minor" in mode_l or mode_l == "aeolian":
                return Key(self.tonic, "major", tuning=self.tuning)
            return Key(self.tonic, "minor", tuning=self.tuning)
        raise ValueError(f"Unknown modulation kind: {kind!r}")

    def modulation_pivot(self, kind: str | int) -> tuple[list[Chord], Key]:
        """Return `(pivot_chords, target_key)` using canonical anime/J-Pop modulation preparations."""
        target = self.modulate(kind)
        if isinstance(kind, int):
            return (
                [target.chord_from_roman("V9sus4"), target.chord_from_roman("V7")],
                target,
            )

        k = kind.strip().lower()
        if k in ("pr", "chromatic_mediant_up"):
            # Li (2026) MTO: bVI -> bVII (IV -> V of bIII)
            return (
                [self.chord_from_roman("bVI"), self.chord_from_roman("bVII")],
                target,
            )
        if k in ("rp", "chromatic_mediant_down"):
            # Li (2026) MTO: III7 (V7/VI) -> VI
            return ([self.chord_from_roman("III7")], target)
        if k in ("truck_driver", "half_step_up", "last_sabi", "whole_step_up"):
            # Classic J-Pop last-sabi lift: V9sus4 (IV/V) -> V7 of the new key
            return (
                [target.chord_from_roman("V9sus4"), target.chord_from_roman("V7")],
                target,
            )
        if k == "relative":
            if "minor" in target.mode.lower():
                return ([self.chord_from_roman("III7")], target)
            return (
                [target.chord_from_roman("IV/V"), target.chord_from_roman("V7")],
                target,
            )
        if k == "parallel":
            return ([self.chord_from_roman("iv7"), self.chord_from_roman("V7")], target)
        return (
            [target.chord_from_roman("V9sus4"), target.chord_from_roman("V7")],
            target,
        )

    def modal_interchange_chords(self) -> dict[str, Chord]:
        """Return curated borrowed / modal-interchange color chords for J-Pop, anime, and Vocaloid writing."""
        labels = (
            "iv",
            "iv7",
            "bVI",
            "bVImaj7",
            "bVII",
            "bVII7",
            "bIII",
            "bIIImaj7",
            "iiø7",
            "bII",
            "II7",
            "III7",
            "#ivdim7",
            "#vdim7",
        )
        out = {lbl: self.chord_from_roman(lbl) for lbl in labels}
        out["blackadder"] = blackadder_chord(self)
        return out


def _candidate_voicings(
    chord: Chord,
    low_midi: int,
    high_midi: int,
    voices: int,
    *,
    preserve_guide_tones: bool = True,
    respect_slash_bass: bool = False,
) -> list[list[int]]:
    """Generate clean, non-muddy voicings for `chord` within `[low_midi, high_midi]`."""
    pcs = chord.pitch_classes
    pool = [m for m in range(low_midi, high_midi + 1) if (m % 12) in pcs]
    if len(pool) < voices:
        pool = [
            m
            for m in range(max(24, low_midi - 12), min(108, high_midi + 12) + 1)
            if (m % 12) in pcs
        ]
    candidates: list[list[int]] = []

    if preserve_guide_tones and len(pcs) >= 4:
        # Prioritize root + guide tones (3rd/sus + 7th/6th); allow omitting 5th on 9th/11th/13th chords
        guides = chord.guide_tone_pcs()
        required_pcs = guides if len(guides) >= voices else (guides | {chord.root_pc})
        if len(required_pcs) > voices:
            required_pcs = set(list(guides)[:voices])
    else:
        required_pcs = set(pcs[: min(3, len(pcs))])

    def _is_valid(v: list[int]) -> bool:
        if len(v) != voices:
            return False
        if respect_slash_bass and (v[0] % 12) != chord.bass_pc:
            return False
        # Low-interval limit guard: avoid muddy tight intervals (<= major 3rd) below C3 (MIDI 48)
        if v[0] < 48 and len(v) >= 2 and (v[1] - v[0]) < 5:
            return False
        v_pcs = {n % 12 for n in v}
        return required_pcs.issubset(v_pcs)

    for i in range(max(0, len(pool) - voices + 1)):
        v = pool[i : i + voices]
        if len(v) == voices and (v[-1] - v[0]) <= 24 and _is_valid(v):
            candidates.append(v)
        if i + voices < len(pool):
            v_open = [pool[i], pool[i + 2]] + pool[i + 3 : i + voices + 1]
            if (
                len(v_open) == voices
                and (v_open[-1] - v_open[0]) <= 28
                and _is_valid(v_open)
            ):
                candidates.append(v_open)

    if not candidates:
        # Relaxed fallback that still honors slash bass when requested
        fallback = chord.voicing(octave=max(2, (low_midi // 12) - 1))
        if respect_slash_bass:
            bass_oct = max(2, (low_midi // 12) - 1)
            bass = chord.bass_note(octave=bass_oct)
            upper = [n for n in fallback if n > bass + 4]
            while len(upper) < voices - 1:
                upper.append((upper[-1] if upper else bass + 7) + 12)
            fallback = [bass] + sorted(upper[: voices - 1])
        else:
            while len(fallback) < voices:
                fallback.append(fallback[0] + 12)
            fallback = sorted(fallback[:voices])
        candidates.append([int(max(0, min(127, n))) for n in fallback])
    return candidates


def voice_lead(
    chords: Sequence[Chord | str],
    *,
    register: tuple[int, int] = (52, 76),
    voices: int = 4,
    preserve_guide_tones: bool = True,
    respect_slash_bass: bool = False,
    style: str = "close",
) -> list[list[int]]:
    """Compute smooth, minimum-movement voice-led MIDI voicings across a chord progression.

    Parameters
    ----------
    chords:
        Sequence of `Chord` objects or chord symbols.
    register:
        `(low_midi, high_midi)` pitch bounds for upper/all voices.
    voices:
        Total voices per chord.
    preserve_guide_tones:
        Prioritize retaining 3rd + 7th guide tones (dropping 5th before extensions when constrained).
    respect_slash_bass:
        Ensure `chord.bass_pc` is the lowest voice in every voicing.
    style:
        - `'close'` (default): compact keyboard/pad voice leading inside `register`.
        - `'anime_piano'`: isolated bass voice (`octave=2/3`, honoring slash bass) + smooth upper voices in `register`.
        - `'supersaw'`: wide bottom interval (bass + 5th/octave) + bright upper chord stack for J-Core / Future Bass.
    """
    parsed = [Chord.parse(c) if isinstance(c, str) else c for c in chords]
    if not parsed:
        return []

    st = style.strip().lower()
    if st in ("anime_piano", "supersaw") and voices >= 3:
        bass_octave = 2 if register[0] >= 48 else 1
        upper_voices = voices - 1
        upper_low = max(55, register[0]) if st == "supersaw" else max(52, register[0])
        upper_high = max(upper_low + 18, register[1])
        uppers = voice_lead(
            parsed,
            register=(upper_low, upper_high),
            voices=upper_voices,
            preserve_guide_tones=preserve_guide_tones,
            respect_slash_bass=False,
            style="close",
        )
        combined: list[list[int]] = []
        for chord, upper in zip(parsed, uppers, strict=True):
            bass = chord.bass_note(octave=bass_octave)
            while upper and upper[0] - bass < 7:
                upper = [n + 12 for n in upper]
            combined.append([int(bass)] + [int(max(0, min(127, n))) for n in upper])
        return combined

    low, high = register
    center = 0.5 * (low + high)
    result: list[list[int]] = []

    for idx, chord in enumerate(parsed):
        cands = _candidate_voicings(
            chord,
            low,
            high,
            voices,
            preserve_guide_tones=preserve_guide_tones,
            respect_slash_bass=respect_slash_bass,
        )
        if idx == 0:
            best = min(cands, key=lambda v: abs(sum(v) / len(v) - center))
        else:
            prev = result[-1]

            def _cost(cand: list[int], prev_v: list[int] = prev) -> float:
                motion = sum(abs(a - b) for a, b in zip(prev_v, cand, strict=True))
                drift = 0.12 * abs(sum(cand) / len(cand) - center)
                top_leap = max(0, abs(prev_v[-1] - cand[-1]) - 4) * 1.5
                return float(motion) + drift + top_leap

            best = min(cands, key=_cost)
        result.append(best)

    return result


_DOMINANT_QUALITIES: frozenset[str] = frozenset(
    {"7", "9", "11", "13", "7b9", "7#9", "7#5", "aug7", "+7", "7b5", "7alt", "7b9b13"}
)


def tritone_substitute(chord: Chord | str) -> Chord:
    """Return the tritone substitution (`root + 6` semitones) for a dominant chord (e.g. G7 -> C#7)."""
    c = Chord.parse(chord) if isinstance(chord, str) else chord
    new_root = (c.root_pc + 6) % 12
    qual = c.quality if c.quality in _DOMINANT_QUALITIES else "7"
    return Chord.parse(f"{_SEMITONE_TO_SHARP[new_root]}{qual}")


def blackadder_chord(key: Key) -> Chord:
    """Build the anime/J-Pop 'Blackadder' (fractional augmented / bVIaug7) chromatic tension chord."""
    root_pc = (key.tonic_pc + 8) % 12
    return Chord.parse(f"{_SEMITONE_TO_SHARP[root_pc]}aug7")


def insert_passing_diminished(
    chords: Sequence[Chord | str],
) -> list[tuple[Chord, float]]:
    """Insert chromatic passing `dim7` chords between adjacent chords separated by a whole step.

    Returns a list of `(Chord, duration_weight)` tuples where unmodified chords have weight `1.0`
    and split chords + inserted passing diminished chords each have weight `0.5`.
    """
    parsed = [Chord.parse(c) if isinstance(c, str) else c for c in chords]
    if not parsed:
        return []
    out: list[tuple[Chord, float]] = []
    for i, cur in enumerate(parsed):
        if i + 1 < len(parsed):
            nxt = parsed[i + 1]
            diff = (nxt.root_pc - cur.root_pc) % 12
            if diff == 2:
                # Ascending whole step (e.g. IV -> V -> #ivdim7, V -> vi -> #vdim7)
                pass_pc = (cur.root_pc + 1) % 12
                out.append((cur, 0.5))
                out.append((Chord.parse(f"{_SEMITONE_TO_SHARP[pass_pc]}dim7"), 0.5))
                continue
            if diff == 10:
                # Descending whole step (e.g. iii7 -> ii7 -> biiidim7)
                pass_pc = (cur.root_pc - 1) % 12
                out.append((cur, 0.5))
                out.append((Chord.parse(f"{_SEMITONE_TO_SHARP[pass_pc]}dim7"), 0.5))
                continue
        out.append((cur, 1.0))
    return out
