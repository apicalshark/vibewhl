"""Hybrid FL-inspired Playlist: Clips, Sections lane, and Chord Lane (ADR 0008).

Clean-room implementation: a Playlist lane is always bound to a named Track
(1 Track = 1 Stem invariant), PatternClips reference shared Patterns, and
`follow_chords` re-pitches notes non-destructively at expansion time
(nearest chord tone, ties down, gaps pass through unchanged).
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.meter import MeterMap
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.pattern import Pattern, slice_notes_to_window
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.core.warp import (
    WarpMarker,
    apply_warp_markers,
    build_tempo_sync_markers,
    pitch_shift_buffer,
    rebase_warp_markers,
    time_stretch_buffer,
    validate_warp_mode,
)
from vibewhl.theory.groove import GrooveTemplate, apply_groove
from vibewhl.theory.harmony import Chord, Key

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol


class Clip:
    """Base marker for playlist clips (PatternClip / AudioClip / AutomationClip)."""

    start_beat: float
    mute: bool

    @property
    def end_beat(self) -> float:  # overridden per subclass / via effective length
        return float(self.start_beat)


def _validate_start(name: str, value: float) -> float:
    v = float(value)
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


@dataclass
class PatternClip(Clip):
    """A placed instance of a reusable Pattern (shared unless cloned by the caller)."""

    pattern: Pattern | list[NoteEvent]
    start_beat: float
    length_beats: float | None = None
    offset_beats: float = 0.0
    transpose: int = 0
    gain_db: float = 0.0
    mute: bool = False
    follow_chords: bool = False
    seed: int = 0
    track_lane: str | None = None
    groove: str | GrooveTemplate | None = None
    groove_amount: float = 1.0
    groove_quantize: float = 0.0
    midi_fx: MidiFXChain | None = None

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("PatternClip.start_beat", self.start_beat)
        if isinstance(self.pattern, (list, tuple)):
            self.pattern = Pattern(notes=list(self.pattern))
        if self.length_beats is not None and float(self.length_beats) <= 0:
            raise ValueError(
                f"PatternClip.length_beats must be > 0, got {self.length_beats}"
            )
        if float(self.offset_beats) < 0:
            raise ValueError(
                f"PatternClip.offset_beats must be >= 0, got {self.offset_beats}"
            )

    @property
    def effective_length_beats(self) -> float:
        if self.length_beats is not None:
            return float(self.length_beats)
        return max(0.0, float(self.pattern.end_beat) - float(self.offset_beats))

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + self.effective_length_beats


def _seconds_to_beats(timeline: Timeline, seconds: float) -> float:
    """Invert Timeline.beats_to_seconds (monotonic; binary search)."""
    if seconds <= 0:
        return 0.0
    if not timeline.tempo_points:
        return seconds / timeline.seconds_per_beat
    lo, hi = 0.0, max(1.0, seconds / timeline.seconds_per_beat * 4.0)
    while timeline.beats_to_seconds(hi) < seconds:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if timeline.beats_to_seconds(mid) < seconds:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _apply_warp(
    buf: AudioBuffer,
    markers: list[tuple[float, float]],
    *,
    mode: str = "complex",
) -> AudioBuffer:
    """Pitch-preserving piecewise time warp with Hann overlap-add crossfades.

    Markers are ``(source_sec, dest_sec)`` on the trimmed segment.
    """
    return apply_warp_markers(buf, markers, mode=mode)


@dataclass
class AudioClip(Clip):
    """A placed audio segment with trim, fades/declick, gain, pan, elastic warp, and pitch/formant controls.

    ``stretch_rate`` follows ``instruments.sampler.time_stretch`` semantics:
    ``> 1.0`` plays faster (shorter, pitch-preserving). ``warp_markers``
    (when given) replace stretch with a piecewise-linear time remap; markers
    may be ``(source_sec, dest_sec)`` tuples (default) or beat-anchored
    :class:`~vibewhl.core.warp.WarpMarker` instances (or ``warp_units="beats"``).
    When ``tempo_sync=True``, the clip automatically conforms to ``Timeline.bpm``
    and piecewise ``Timeline.tempo_points`` ramps using ``source_bpm`` (auto-populated
    from bundled sample metadata when ``source`` is a bundled sample ID).
    ``length_beats`` (optional) pads/trims the rendered segment to that
    musical length. Fade/declick: a zero fade becomes a 1 ms micro-fade
    when ``declick=True``; with ``declick=False`` a zero fade is truly zero.
    """

    source: AudioBuffer | str | Path
    start_beat: float
    trim_start_sec: float = 0.0
    trim_end_sec: float | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    fade_in_ms: float = 2.0
    fade_out_ms: float = 4.0
    declick: bool = True
    stretch_rate: float = 1.0
    reverse: bool = False
    warp_markers: list[tuple[float, float] | WarpMarker] | None = None
    mute: bool = False
    length_beats: float | None = None
    source_bpm: float | None = None
    tempo_sync: bool = False
    warp_mode: str = "complex"
    transpose_semitones: float = 0.0
    detune_cents: float = 0.0
    formant_shift: float | None = None
    warp_units: Literal["seconds", "beats"] = "seconds"

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("AudioClip.start_beat", self.start_beat)
        if isinstance(self.source, (str, Path)):
            p = Path(self.source)
            if p.is_file():
                from vibewhl.instruments.sample_library import parse_bpm_from_name

                self.source = AudioBuffer.load_wav(p)
                if self.source_bpm is None:
                    self.source_bpm = parse_bpm_from_name(p.stem)
            else:
                from vibewhl.instruments.sample_library import (
                    load_sample,
                    resolve_sample,
                )

                entry = resolve_sample(str(self.source))
                self.source = load_sample(entry.id)
                if self.source_bpm is None and entry.bpm is not None:
                    self.source_bpm = entry.bpm
        if float(self.trim_start_sec) < 0:
            raise ValueError(
                f"AudioClip.trim_start_sec must be >= 0, got {self.trim_start_sec}"
            )
        if self.trim_end_sec is not None and float(self.trim_end_sec) <= float(
            self.trim_start_sec
        ):
            raise ValueError("AudioClip.trim_end_sec must be > trim_start_sec")
        if float(self.stretch_rate) <= 0:
            raise ValueError(
                f"AudioClip.stretch_rate must be > 0, got {self.stretch_rate}"
            )
        if self.source_bpm is not None and float(self.source_bpm) <= 0:
            raise ValueError(
                f"AudioClip.source_bpm must be > 0, got {self.source_bpm}"
            )
        self.warp_mode = validate_warp_mode(self.warp_mode)
        if self.warp_units not in ("seconds", "beats"):
            raise ValueError(
                f"AudioClip.warp_units must be 'seconds' or 'beats', got {self.warp_units!r}"
            )
        if self.warp_markers is not None:
            has_beat_obj = any(isinstance(m, WarpMarker) for m in self.warp_markers)
            if has_beat_obj:
                self.warp_units = "beats"
            normalized: list[tuple[float, float]] = []
            for m in self.warp_markers:
                if isinstance(m, WarpMarker):
                    normalized.append((float(m.source_sec), float(m.dest_beat)))
                else:
                    a, b = m
                    normalized.append((float(a), float(b)))
            self.warp_markers = normalized  # type: ignore[assignment]
        if float(self.fade_in_ms) < 0 or float(self.fade_out_ms) < 0:
            raise ValueError("AudioClip fades must be >= 0 ms")

    def _effective_source_bpm(self) -> float | None:
        """Return effective source BPM for tempo_sync, inferring from length_beats if needed."""
        if self.source_bpm is not None:
            return float(self.source_bpm)
        if self.tempo_sync and self.length_beats is not None and self._trimmed_seconds > 0.0:
            return float(self.length_beats) * 60.0 / self._trimmed_seconds
        return None

    def _resolve_warp_markers_seconds(
        self, timeline: Timeline
    ) -> list[tuple[float, float]] | None:
        """Convert explicit ``warp_markers`` into clip-relative ``(source_sec, dest_sec)``."""
        if not self.warp_markers:
            return None
        if self.warp_units == "beats":
            start_b = float(self.start_beat)
            start_s = timeline.beats_to_seconds(start_b)
            return [
                (
                    float(m[0]),
                    float(timeline.beats_to_seconds(start_b + float(m[1])) - start_s),
                )
                for m in self.warp_markers
            ]
        return [(float(m[0]), float(m[1])) for m in self.warp_markers]

    @property
    def _trimmed_seconds(self) -> float:
        assert isinstance(self.source, AudioBuffer)
        start = round(float(self.trim_start_sec) * SAMPLE_RATE)
        end = (
            self.source.num_samples
            if self.trim_end_sec is None
            else round(float(self.trim_end_sec) * SAMPLE_RATE)
        )
        return (
            max(
                0,
                min(end, self.source.num_samples) - min(start, self.source.num_samples),
            )
            / SAMPLE_RATE
        )

    def segment_duration_seconds(self, timeline: Timeline | None = None) -> float:
        tl = timeline or Timeline()
        if self.length_beats is not None:
            return tl.beats_to_seconds(
                float(self.start_beat) + float(self.length_beats)
            ) - tl.beats_to_seconds(float(self.start_beat))
        if self.warp_markers:
            sec_markers = self._resolve_warp_markers_seconds(tl)
            assert sec_markers is not None
            return float(sec_markers[-1][1])
        if self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is not None:
                natural_beats = self._trimmed_seconds * (src_bpm / 60.0)
                return tl.beats_to_seconds(
                    float(self.start_beat) + natural_beats
                ) - tl.beats_to_seconds(float(self.start_beat))
        return self._trimmed_seconds / float(self.stretch_rate)

    @property
    def end_beat(self) -> float:
        return self.end_beat_for(Timeline())

    def end_beat_for(self, timeline: Timeline) -> float:
        if self.length_beats is not None:
            return float(self.start_beat) + float(self.length_beats)
        if self.warp_markers and self.warp_units == "beats":
            return float(self.start_beat) + float(self.warp_markers[-1][1])
        if self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is not None:
                return float(self.start_beat) + self._trimmed_seconds * (src_bpm / 60.0)
        start_sec = timeline.beats_to_seconds(float(self.start_beat))
        return _seconds_to_beats(
            timeline, start_sec + self.segment_duration_seconds(timeline)
        )

    def render_segment(self, timeline: Timeline | None = None) -> AudioBuffer:
        """Render this clip's audio (trim/reverse/elastic-warp/pitch/gain/pan/fades), pre-placement."""
        assert isinstance(self.source, AudioBuffer)
        tl = timeline or Timeline()
        start = round(float(self.trim_start_sec) * SAMPLE_RATE)
        end = (
            self.source.num_samples
            if self.trim_end_sec is None
            else round(float(self.trim_end_sec) * SAMPLE_RATE)
        )
        start = max(0, min(start, self.source.num_samples))
        end = max(start, min(end, self.source.num_samples))
        seg = AudioBuffer(self.source.data[:, start:end].copy())
        if self.reverse:
            seg = AudioBuffer(seg.data[:, ::-1].copy())

        if self.warp_markers:
            sec_markers = self._resolve_warp_markers_seconds(tl)
            assert sec_markers is not None
            seg = _apply_warp(seg, sec_markers, mode=self.warp_mode)
        elif self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is None:
                raise ValueError(
                    "AudioClip with tempo_sync=True requires source_bpm "
                    "(or a BPM-tagged bundled sample or length_beats)"
                )
            trimmed_sec = seg.num_samples / float(SAMPLE_RATE)
            if trimmed_sec > 0.0:
                markers = build_tempo_sync_markers(
                    trimmed_sec, src_bpm, float(self.start_beat), tl
                )
                if len(markers) == 2:
                    natural_beats = trimmed_sec * (src_bpm / 60.0)
                    target_samples = tl.beats_to_samples(
                        float(self.start_beat) + natural_beats
                    ) - tl.beats_to_samples(float(self.start_beat))
                    rate = (
                        seg.num_samples / float(target_samples)
                        if target_samples > 0
                        else 1.0
                    )
                    seg = time_stretch_buffer(
                        seg,
                        rate=rate,
                        mode=self.warp_mode,
                        target_samples=max(0, target_samples),
                    )
                else:
                    seg = _apply_warp(seg, markers, mode=self.warp_mode)
        elif abs(float(self.stretch_rate) - 1.0) > 1e-9:
            seg = time_stretch_buffer(
                seg, rate=float(self.stretch_rate), mode=self.warp_mode
            )

        if (
            abs(float(self.transpose_semitones)) > 1e-4
            or abs(float(self.detune_cents)) > 1e-4
            or self.formant_shift is not None
        ):
            seg = pitch_shift_buffer(
                seg,
                float(self.transpose_semitones),
                detune_cents=float(self.detune_cents),
                formant_shift=self.formant_shift,
                warp_mode=self.warp_mode,
            )

        if self.length_beats is not None:
            target_samples = tl.beats_to_samples(
                float(self.start_beat) + float(self.length_beats)
            ) - tl.beats_to_samples(float(self.start_beat))
            seg = seg.pad_or_trim(target_samples)
        if abs(float(self.gain_db)) > 1e-12:
            seg = seg.apply_gain_db(float(self.gain_db))
        if abs(float(self.pan)) > 1e-12:
            seg = seg.apply_pan(float(self.pan))
        return _apply_declick_fades(seg, self)


@dataclass
class AutomationClip(Clip):
    """A placed AutomationLane. Lane points are clip-relative beats (0..length_beats).

    ``target`` is ``"volume"``/``"gain"`` (aliases incl. ``"volume_db"``),
    ``"pan"``, or the owning Track's name (volume). Applied to the track
    stem during Session render, after the track's own volume automation.
    """

    lane: AutomationLane
    target: str
    start_beat: float
    length_beats: float
    mute: bool = False

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("AutomationClip.start_beat", self.start_beat)
        if float(self.length_beats) <= 0:
            raise ValueError(
                f"AutomationClip.length_beats must be > 0, got {self.length_beats}"
            )

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.length_beats)


def _apply_declick_fades(seg: AudioBuffer, clip: AudioClip) -> AudioBuffer:
    if seg.num_samples == 0:
        return seg
    data = seg.data.copy()

    def _fade_len(ms: float) -> int:
        eff = float(ms)
        if eff <= 0 and clip.declick:
            eff = 1.0
        return min(seg.num_samples, round(eff * SAMPLE_RATE / 1000.0))

    fin = _fade_len(clip.fade_in_ms)
    if fin > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fin, dtype=np.float64) / float(fin))
        data[:, :fin] *= ramp[np.newaxis, :].astype(np.float32)
    fout = _fade_len(clip.fade_out_ms)
    if fout > 0:
        ramp = 0.5 - 0.5 * np.cos(
            np.pi * np.arange(fout, dtype=np.float64) / float(fout)
        )
        data[:, seg.num_samples - fout :] *= ramp[::-1][np.newaxis, :].astype(
            np.float32
        )
    return AudioBuffer(data)


# --------------------------------------------------------------------- Sections


@dataclass
class Section:
    """A named musical range on the Playlist."""

    name: str
    start_beat: float
    length_beats: float
    mute: bool = False

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("Section.start_beat", self.start_beat)
        if float(self.length_beats) <= 0:
            raise ValueError(
                f"Section.length_beats must be > 0, got {self.length_beats}"
            )

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.length_beats)


@dataclass
class SectionsLane:
    """Sorted lane of Sections (gaps allowed)."""

    sections: list[Section] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sections = sorted(self.sections, key=lambda s: s.start_beat)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.sections)

    def __len__(self) -> int:
        return len(self.sections)

    def __contains__(self, name: object) -> bool:
        return any(s.name == name for s in self.sections)

    def get(self, name: str) -> Section:
        for s in self.sections:
            if s.name == name:
                return s
        available = ", ".join(s.name for s in self.sections) or "(none)"
        raise KeyError(f"Unknown section '{name}'. Available: {available}")

    def add_section(
        self, name: str, start_beat: float, length_beats: float, *, mute: bool = False
    ) -> Section:
        if name in self:
            raise ValueError(f"Section '{name}' already exists")
        sec = Section(
            name=name,
            start_beat=float(start_beat),
            length_beats=float(length_beats),
            mute=mute,
        )
        self.sections.append(sec)
        self.sections.sort(key=lambda s: s.start_beat)
        return sec

    def duplicate_section(
        self, name: str, *, new_name: str | None = None, at_beat: float | None = None
    ) -> Section:
        """Copy section metadata (name uniquified) placed right after the original by default.

        Default placement is an *insert*: sections starting at/after the
        insertion point shift right by the copied length (bar-insert
        semantics). An explicit `at_beat` copies without shifting anything.
        """
        orig = self.get(name)
        base = new_name or f"{orig.name} copy"
        candidate, i = base, 2
        while candidate in self:
            candidate = f"{base} {i}"
            i += 1
        dest = float(orig.end_beat if at_beat is None else at_beat)
        if at_beat is None:
            for s in self.sections:
                if s.start_beat >= dest:
                    s.start_beat += orig.length_beats
        sec = Section(
            name=candidate,
            start_beat=dest,
            length_beats=orig.length_beats,
            mute=orig.mute,
        )
        self.sections.append(sec)
        self.sections.sort(key=lambda s: s.start_beat)
        return sec

    def mute_section(self, name: str, mute: bool = True) -> Section:
        sec = self.get(name)
        sec.mute = bool(mute)
        return sec

    def remove_section(self, name: str) -> Section:
        """Remove and return the named Section, raising KeyError if not found."""
        sec = self.get(name)
        self.sections.remove(sec)
        return sec

    def reorder_sections(self, order: list[str]) -> SectionsLane:
        """Reorder sections to `order` (every section once) and pack `start_beat` contiguously."""
        if set(order) != {s.name for s in self.sections} or len(order) != len(
            self.sections
        ):
            raise ValueError(
                f"reorder_sections order must list every section once; got {list(order)}, "
                f"sections are {[s.name for s in self.sections]}"
            )
        cursor = min((s.start_beat for s in self.sections), default=0.0)
        by_name = {s.name: s for s in self.sections}
        reordered = [by_name[n] for n in order]
        for sec in reordered:
            sec.start_beat = cursor
            cursor += sec.length_beats
        self.sections = reordered
        return self

    def slice_range(self, start_beat: float, end_beat: float) -> SectionsLane:
        """Sections intersecting ``[start_beat, end_beat)``, clipped and rebased to 0."""
        out: list[Section] = []
        for s in self.sections:
            lo = max(s.start_beat, float(start_beat))
            hi = min(s.end_beat, float(end_beat))
            if hi <= lo:
                continue
            out.append(
                Section(
                    name=s.name,
                    start_beat=lo - float(start_beat),
                    length_beats=hi - lo,
                    mute=s.mute,
                )
            )
        return SectionsLane(sections=out)

    def section_at(self, beat: float) -> Section | None:
        for s in self.sections:
            if s.start_beat <= beat < s.end_beat:
                return s
        return None

    def is_muted_at(self, beat: float) -> bool:
        sec = self.section_at(beat)
        return bool(sec is not None and sec.mute)


SectionLane = SectionsLane


# --------------------------------------------------------------------- Chord Lane


@dataclass
class ChordBlock:
    """One `(start_beat, duration_beats, Chord)` block on the Chord Lane."""

    start_beat: float
    duration_beats: float
    chord: Chord | str

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("ChordBlock.start_beat", self.start_beat)
        if float(self.duration_beats) <= 0:
            raise ValueError(
                f"ChordBlock.duration_beats must be > 0, got {self.duration_beats}"
            )
        if isinstance(self.chord, str):
            self.chord = Chord.parse(self.chord)

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.duration_beats)


@dataclass
class ChordLane:
    """Global harmonic timeline of non-overlapping-or-gapped chord blocks."""

    blocks: list[ChordBlock] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.blocks = sorted(self.blocks, key=lambda b: b.start_beat)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.blocks)

    def __len__(self) -> int:
        return len(self.blocks)

    def add_chord(
        self, start_beat: float, chord: Chord | str, duration_beats: float
    ) -> ChordBlock:
        block = ChordBlock(
            start_beat=float(start_beat),
            duration_beats=float(duration_beats),
            chord=chord,
        )
        self.blocks.append(block)
        self.blocks.sort(key=lambda b: b.start_beat)
        return block

    add_block = add_chord

    def remove_chord(self, chord: ChordBlock | float) -> ChordBlock:
        """Remove and return a ChordBlock by object, index (int), or beat position (float)."""
        if isinstance(chord, ChordBlock):
            for i, b in enumerate(self.blocks):
                if b is chord:
                    return self.blocks.pop(i)
            for i, b in enumerate(self.blocks):
                if b == chord:
                    return self.blocks.pop(i)
            raise ValueError("ChordBlock not found in ChordLane")
        if isinstance(chord, int) and not isinstance(chord, bool):
            return self.blocks.pop(chord)
        if isinstance(chord, float):
            for i, b in enumerate(self.blocks):
                if abs(b.start_beat - chord) <= 1e-9:
                    return self.blocks.pop(i)
            for i, b in enumerate(self.blocks):
                if b.start_beat <= chord < b.end_beat:
                    return self.blocks.pop(i)
            raise KeyError(f"No chord block found at beat {chord}")
        raise TypeError(
            f"remove_chord() expected ChordBlock, int index, or float beat, got {type(chord).__name__}"
        )

    remove_block = remove_chord

    def block_at(self, beat: float) -> ChordBlock | None:
        for b in self.blocks:
            if b.start_beat <= beat < b.end_beat:
                return b
        return None

    def chord_at(self, beat: float) -> Chord | None:
        block = self.block_at(beat)
        return None if block is None else block.chord  # type: ignore[return-value]

    @classmethod
    def from_harte_lab(
        cls,
        source: str | Path,
        *,
        bpm: float,
        offset_sec: float = 0.0,
    ) -> ChordLane:
        """Load a Harte-format `.lab` chord annotation file (e.g., IdolSongsJp or RWC-Pop) into a `ChordLane`.

        Accepts either a file path or raw multi-line `.lab` text (`start_sec end_sec chord_label`).
        No-chord (`N`) and unknown (`X`) segments are skipped automatically.
        """
        if bpm <= 0:
            raise ValueError(f"bpm must be > 0, got {bpm}")
        if isinstance(source, Path) or (
            isinstance(source, str) and "\n" not in source and Path(source).is_file()
        ):
            raw_text = Path(source).read_text(encoding="utf-8")
        else:
            raw_text = str(source)

        beats_per_sec = float(bpm) / 60.0
        lane = cls()
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            t0, t1, label = float(parts[0]), float(parts[1]), parts[2]
            chord = Chord.from_harte(label)
            if chord is None:
                continue
            start_b = max(0.0, (t0 - offset_sec) * beats_per_sec)
            end_b = max(start_b, (t1 - offset_sec) * beats_per_sec)
            dur_b = end_b - start_b
            if dur_b > 1e-6:
                lane.add_chord(start_b, chord, dur_b)
        return lane


def quantize_note_to_chord(note: NoteEvent, chord: Chord) -> NoteEvent:
    """Nearest chord tone to `note.pitch` (ties resolve down; octave preserved)."""
    pcs = set(chord.pitch_classes)
    if note.pitch % 12 in pcs:
        return note.model_copy(deep=True)
    best = min(
        (c for c in range(128) if c % 12 in pcs),
        key=lambda c: (abs(c - note.pitch), c),
    )
    return note.model_copy(deep=True, update={"pitch": int(best)})


# --------------------------------------------------------------------- Expansion / rendering helpers


def expand_pattern_clip(
    clip: PatternClip,
    chord_lane: ChordLane | None = None,
    *,
    follow_chords: bool = False,
    track_name: str | None = None,
    meter_map: MeterMap | None = None,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Absolute-beat notes/CC/bends for a PatternClip (transpose/gain/chance/follow applied)."""
    if clip.mute:
        return [], [], []
    assert isinstance(clip.pattern, Pattern)
    length = clip.effective_length_beats
    resolved = clip.pattern.resolve_chance(seed=clip.seed)
    lane_key = clip.track_lane or track_name
    if resolved.tracks:
        raw_notes = (
            resolved.tracks.get(lane_key, [])
            if lane_key is not None
            else list(resolved.notes)
        )
    else:
        raw_notes = resolved.notes
    notes = slice_notes_to_window(
        raw_notes, float(clip.offset_beats), float(clip.offset_beats) + length
    )
    scale = float(10.0 ** (float(clip.gain_db) / 20.0))
    out: list[NoteEvent] = []
    for n in notes:
        new_pitch = n.pitch + int(clip.transpose)
        if not 0 <= new_pitch <= 127:
            raise ValueError(
                f"PatternClip transpose {clip.transpose:+d} pushes pitch {n.pitch} out of 0..127"
            )
        vel = int(np.clip(round(n.velocity * scale), 0, 127))
        note = n.model_copy(
            deep=True,
            update={
                "start_beat": n.start_beat + float(clip.start_beat),
                "pitch": new_pitch,
                "velocity": vel,
                "chance": 1.0,
                "velocity_range": 0,
            },
        )
        if follow_chords and chord_lane is not None:
            chord = chord_lane.chord_at(note.start_beat)
            if chord is not None:
                note = quantize_note_to_chord(note, chord)
        out.append(note)
    lo, hi = float(clip.offset_beats), float(clip.offset_beats) + length
    cc = [
        e.model_copy(deep=True, update={"beat": e.beat - lo + float(clip.start_beat)})
        for e in resolved.cc_events
        if lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
    ]
    bends = [
        e.model_copy(deep=True, update={"beat": e.beat - lo + float(clip.start_beat)})
        for e in resolved.pitch_bends
        if lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
    ]
    if clip.groove is not None and out:
        out = apply_groove(
            out,
            clip.groove,
            meter_map=meter_map,
            quantize=clip.groove_quantize,
            global_amount=clip.groove_amount,
            seed=clip.seed,
        )
    out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    if clip.midi_fx is not None:
        effective_seed = (
            clip.midi_fx.seed
            if clip.seed == 0
            else int(clip.midi_fx.seed) + int(clip.seed)
        )
        out, cc, bends = clip.midi_fx.process(
            out,
            cc,
            bends,
            seed=effective_seed,
        )
    return out, cc, bends


def render_instrument_notes(
    instrument: Any,
    notes: list[NoteEvent],
    timeline: Timeline,
    total_beats: float,
    *,
    cc_events: list[CCEvent] | None = None,
    pitch_bends: list[PitchBendEvent] | None = None,
    param_automation: dict[str, Any] | None = None,
    strict_events: bool = False,
    tuning: TuningProtocol | Callable[[int], float] | None = None,
) -> AudioBuffer:
    """Call `instrument.render(...)` passing only the kwargs its signature accepts."""
    render = getattr(instrument, "render", None)
    if not callable(render):
        raise TypeError(
            f"Instrument {type(instrument).__name__} has no callable render(notes, ...)"
        )
    params = inspect.signature(render).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "timeline" in params or accepts_any:
        kwargs["timeline"] = timeline
    if "duration_beats" in params:
        kwargs["duration_beats"] = float(total_beats)
    elif "duration_seconds" in params or accepts_any:
        kwargs["duration_seconds"] = timeline.beats_to_seconds(float(total_beats))
    omitted: list[str] = []
    if cc_events:
        if "cc_events" in params or accepts_any:
            kwargs["cc_events"] = list(cc_events)
        else:
            omitted.append("cc_events")
    if pitch_bends:
        if "pitch_bends" in params or accepts_any:
            kwargs["pitch_bends"] = list(pitch_bends)
        else:
            omitted.append("pitch_bends")
    if param_automation:
        if "param_automation" in params or accepts_any:
            kwargs["param_automation"] = dict(param_automation)
        else:
            omitted.append("param_automation")
    if ("tuning" in params or accepts_any) and tuning is not None:
        kwargs["tuning"] = tuning

    if omitted:
        inst_name = type(instrument).__name__
        joined = ", ".join(omitted)
        msg = (
            f"{inst_name}.render() does not accept {joined}; "
            f"dropping unsupported expressive event(s)."
        )
        if strict_events:
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
    buf = render(notes, **kwargs)
    if not isinstance(buf, AudioBuffer):
        raise TypeError(
            f"Instrument.render returned {type(buf).__name__}, expected AudioBuffer"
        )
    return buf


def clip_summary(clip: Clip, timeline: Timeline | None = None) -> dict[str, Any]:
    """Read-only structured summary of one clip (for Session.inspect())."""
    base: dict[str, Any] = {
        "type": type(clip).__name__,
        "start_beat": float(clip.start_beat),
        "mute": bool(clip.mute),
    }
    if isinstance(clip, PatternClip):
        assert isinstance(clip.pattern, Pattern)
        base.update(
            {
                "end_beat": float(clip.end_beat),
                "length_beats": float(clip.effective_length_beats),
                "offset_beats": float(clip.offset_beats),
                "transpose": int(clip.transpose),
                "gain_db": float(clip.gain_db),
                "follow_chords": bool(clip.follow_chords),
                "pattern_name": clip.pattern.name,
                "num_notes": len(clip.pattern),
                "groove": clip.groove.name
                if isinstance(clip.groove, GrooveTemplate)
                else clip.groove,
                "groove_amount": float(clip.groove_amount),
                "groove_quantize": float(clip.groove_quantize),
                "midi_fx_stages": [
                    st.name for st in (clip.midi_fx.stages if clip.midi_fx is not None else [])
                ],
            }
        )
    elif isinstance(clip, AudioClip):
        base.update(
            {
                "end_beat": float(clip.end_beat_for(timeline or Timeline())),
                "trim_start_sec": float(clip.trim_start_sec),
                "trim_end_sec": clip.trim_end_sec,
                "gain_db": float(clip.gain_db),
                "pan": float(clip.pan),
                "fade_in_ms": float(clip.fade_in_ms),
                "fade_out_ms": float(clip.fade_out_ms),
                "declick": bool(clip.declick),
                "stretch_rate": float(clip.stretch_rate),
                "reverse": bool(clip.reverse),
                "source_bpm": float(clip.source_bpm)
                if clip.source_bpm is not None
                else None,
                "tempo_sync": bool(clip.tempo_sync),
                "warp_mode": str(clip.warp_mode),
                "warp_units": str(clip.warp_units),
                "num_warp_markers": len(clip.warp_markers)
                if clip.warp_markers
                else 0,
                "transpose_semitones": float(clip.transpose_semitones),
                "detune_cents": float(clip.detune_cents),
                "formant_shift": float(clip.formant_shift)
                if clip.formant_shift is not None
                else None,
            }
        )
    elif isinstance(clip, AutomationClip):
        base.update(
            {
                "end_beat": float(clip.end_beat),
                "length_beats": float(clip.length_beats),
                "target": clip.target,
            }
        )
    return base


def _copy_clip_shifted(clip: Clip, new_start: float) -> Clip:
    return dataclasses.replace(clip, start_beat=float(new_start))


@dataclass(frozen=True)
class KeyMarker:
    """A timeline key/scale change taking effect at ``start_beat``."""

    start_beat: float
    tonic: str
    mode: str = "major"
    label: str = ""
    tuning: Any = None

    def __post_init__(self) -> None:
        if float(self.start_beat) < 0.0:
            raise ValueError(
                f"KeyMarker.start_beat must be >= 0, got {self.start_beat}"
            )
        # Validate tonic and mode eagerly
        _ = Key(self.tonic, self.mode, tuning=self.tuning)

    @property
    def key(self) -> Key:
        return Key(self.tonic, self.mode, tuning=self.tuning)


@dataclass
class KeyMap:
    """Sorted timeline map of key/mode changes (mid-song modulations)."""

    markers: list[KeyMarker] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.markers.sort(key=lambda m: float(m.start_beat))

    def __len__(self) -> int:
        return len(self.markers)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.markers)

    def add(
        self,
        start_beat: float,
        tonic: str,
        mode: str = "major",
        *,
        label: str = "",
        tuning: Any = None,
    ) -> KeyMarker:
        marker = KeyMarker(
            start_beat=float(start_beat),
            tonic=tonic,
            mode=mode,
            label=label,
            tuning=tuning,
        )
        self.markers = [
            m for m in self.markers if abs(m.start_beat - marker.start_beat) > 1e-9
        ]
        self.markers.append(marker)
        self.markers.sort(key=lambda m: float(m.start_beat))
        return marker

    def modulate_at(
        self,
        start_beat: float,
        semitones: int,
        *,
        mode: str | None = None,
        label: str = "",
    ) -> KeyMarker:
        """Insert a key marker modulated by ``semitones`` from the active key before ``start_beat``."""
        sb = float(start_beat)
        if sb < 0.0:
            raise ValueError(f"KeyMarker.start_beat must be >= 0, got {start_beat}")
        if sb == 0.0 and any(abs(m.start_beat) <= 1e-9 for m in self.markers):
            raise ValueError(
                "Cannot call modulate_at(0.0, ...) when a marker already exists at beat 0.0; "
                "use add(0.0, ...) to replace the initial key."
            )
        prev = self.key_at(max(0.0, sb - 1e-6))
        if prev is None:
            raise ValueError(
                "Cannot call modulate_at() on an empty KeyMap; add an initial key first."
            )
        modulated = prev.modulate(semitones)
        new_key = (
            Key(modulated.tonic, mode, tuning=modulated.tuning)
            if mode is not None
            else modulated
        )
        return self.add(
            sb, new_key.tonic, new_key.mode, label=label, tuning=new_key.tuning
        )

    def key_at(self, beat: float) -> Key | None:
        """Return the active ``Key`` at ``beat`` (or None if no marker at/before ``beat``)."""
        active: KeyMarker | None = None
        for m in self.markers:
            if m.start_beat <= float(beat) + 1e-9:
                active = m
            else:
                break
        return active.key if active is not None else None


# --------------------------------------------------------------------- Playlist


def _resolve_add_clip_args(
    track_name: str | Clip | None,
    clip: Clip | str | None,
    track: str | None,
    *,
    method_name: str = "add_clip",
) -> tuple[str, Clip]:
    """Normalize `(track_name, clip)` and `(clip, track=...)` arguments for `add_clip`.

    Deprecates reversed positional `(clip, track_name)` and rejects conflicting
    or mistyped inputs with clear `TypeError` messages.
    """
    resolved_track: str | None = None
    resolved_clip: Clip | None = None

    if isinstance(track_name, Clip):
        resolved_clip = track_name
        if clip is not None and track is not None:
            raise TypeError(
                f"{method_name}() received multiple values for track name "
                "(both positional and keyword 'track=')"
            )
        if track is not None:
            if not isinstance(track, str):
                raise TypeError(
                    f"{method_name}() expected 'track' to be a str, got {type(track).__name__}"
                )
            resolved_track = track
        elif isinstance(clip, str):
            warnings.warn(
                f"Passing (clip, track_name) positionally to {method_name}() is deprecated; "
                f"use {method_name}(track_name, clip) or {method_name}(clip, track=...) instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            resolved_track = clip
        elif clip is None:
            raise TypeError(
                f"{method_name}(clip, track=...) requires a track name via 'track=' "
                f"or {method_name}(track_name, clip)"
            )
        else:
            raise TypeError(
                f"{method_name}() expected track name (str) or 'track=' keyword, "
                f"got {type(clip).__name__}"
            )
    elif track_name is None:
        if track is None:
            raise TypeError(
                f"{method_name}() requires a track name via {method_name}(track_name, clip) "
                f"or {method_name}(clip, track=...)"
            )
        if not isinstance(track, str):
            raise TypeError(
                f"{method_name}() expected 'track' to be a str, got {type(track).__name__}"
            )
        if not isinstance(clip, Clip):
            raise TypeError(
                f"{method_name}() expected a Clip, got {type(clip).__name__}"
            )
        resolved_track = track
        resolved_clip = clip
    elif isinstance(track_name, str):
        if track is not None:
            raise TypeError(
                f"{method_name}() received multiple values for track name "
                "(both positional 'track_name' and keyword 'track=')"
            )
        if not isinstance(clip, Clip):
            raise TypeError(
                f"{method_name}() expected a Clip, got {type(clip).__name__}"
            )
        resolved_track = track_name
        resolved_clip = clip
    else:
        raise TypeError(
            f"{method_name}() expected 'track_name' (str) or Clip as first argument, "
            f"got {type(track_name).__name__}"
        )

    return resolved_track, resolved_clip


@dataclass
class Playlist:
    """Arrangement container: clips per Track, a Sections lane, and a Chord Lane."""

    clips_by_track: dict[str, list[Clip]] = field(default_factory=dict)
    sections: SectionsLane | list[Section] = field(default_factory=SectionsLane)
    chord_lane: ChordLane | list[ChordBlock] = field(default_factory=ChordLane)
    key_map: KeyMap | list[KeyMarker] = field(default_factory=KeyMap)

    def __post_init__(self) -> None:
        if isinstance(self.sections, list):
            self.sections = SectionsLane(sections=list(self.sections))
        if isinstance(self.chord_lane, list):
            self.chord_lane = ChordLane(blocks=list(self.chord_lane))
        if isinstance(self.key_map, list):
            self.key_map = KeyMap(markers=list(self.key_map))
        for name in self.clips_by_track:
            self.clips_by_track[name].sort(key=lambda c: float(c.start_beat))

    @property
    def chordlane(self) -> ChordLane:  # deprecated alias spelling
        warnings.warn(
            "Playlist.chordlane is deprecated; use Playlist.chord_lane instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.chord_lane  # type: ignore[return-value]

    @chordlane.setter
    def chordlane(self, value: ChordLane) -> None:
        warnings.warn(
            "Playlist.chordlane is deprecated; use Playlist.chord_lane instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.chord_lane = value

    # -- clips ------------------------------------------------------------
    def add_clip(
        self,
        track_name: str | Clip | None = None,
        clip: Clip | str | None = None,
        *,
        track: str | None = None,
    ) -> Clip:
        """Place `clip` on `track_name`'s lane.

        Canonical forms::

            playlist.add_clip("lead", clip)
            playlist.add_clip(clip, track="lead")
        """
        resolved_track, resolved_clip = _resolve_add_clip_args(
            track_name, clip, track, method_name="Playlist.add_clip"
        )
        lst = self.clips_by_track.setdefault(resolved_track, [])
        lst.append(resolved_clip)
        lst.sort(key=lambda c: float(c.start_beat))
        return resolved_clip

    def clips_for(self, track_name: str) -> list[Clip]:
        return list(self.clips_by_track.get(track_name, []))

    def remove_clip(
        self, track_name: str | Clip, clip: Clip | int | str | None = None
    ) -> Clip:
        """Remove and return `clip` (object or index) from `track_name`'s lane."""
        if isinstance(track_name, Clip):
            if not isinstance(clip, str):
                raise TypeError(
                    "remove_clip(clip, track_name) requires the track name as second argument"
                )
            track_name, clip = clip, track_name  # type: ignore[assignment]
        if track_name not in self.clips_by_track:
            raise KeyError(f"Unknown track '{track_name}' in Playlist")
        lst = self.clips_by_track[track_name]
        if isinstance(clip, int) and not isinstance(clip, bool):
            return lst.pop(clip)
        if isinstance(clip, Clip):
            for i, c in enumerate(lst):
                if c is clip:
                    return lst.pop(i)
            for i, c in enumerate(lst):
                if c == clip:
                    return lst.pop(i)
            raise ValueError(f"Clip not found on track '{track_name}'")
        raise TypeError(
            f"remove_clip() expected a Clip or int index, got {type(clip).__name__}"
        )

    def clear_clips(self, track_name: str | None = None) -> int:
        """Remove all clips for `track_name` (or all tracks if None); returns count removed."""
        if track_name is None:
            removed = sum(len(lst) for lst in self.clips_by_track.values())
            for lst in self.clips_by_track.values():
                lst.clear()
            return removed
        lst = self.clips_by_track.get(track_name)
        if lst is None:
            return 0
        removed = len(lst)
        lst.clear()
        return removed

    def all_clips(self) -> list[tuple[str, Clip]]:
        out: list[tuple[str, Clip]] = []
        for track, clips in self.clips_by_track.items():
            out.extend((track, c) for c in clips)
        out.sort(key=lambda tc: (float(tc[1].start_beat), tc[0]))
        return out

    # -- sections / chords --------------------------------------------------
    def add_section(
        self, name: str, start_beat: float, length_beats: float, *, mute: bool = False
    ) -> Section:
        return self.sections.add_section(name, start_beat, length_beats, mute=mute)  # type: ignore[attr-defined]

    def add_chord(
        self, start_beat: float, chord: Chord | str, duration_beats: float
    ) -> ChordBlock:
        return self.chord_lane.add_chord(start_beat, chord, duration_beats)  # type: ignore[attr-defined]

    def chord_at(self, beat: float) -> Chord | None:
        return self.chord_lane.chord_at(beat)  # type: ignore[attr-defined]

    def add_key_marker(
        self, start_beat: float, tonic: str, mode: str = "major", *, label: str = ""
    ) -> KeyMarker:
        return self.key_map.add(start_beat, tonic, mode, label=label)  # type: ignore[attr-defined]

    def key_at(self, beat: float) -> Key | None:
        return self.key_map.key_at(beat)  # type: ignore[attr-defined]

    def mute_section(self, name: str, mute: bool = True) -> Section:
        return self.sections.mute_section(name, mute=mute)  # type: ignore[attr-defined]

    def remove_section(self, name: str, *, remove_clips: bool = False) -> Section:
        """Remove and return the named Section; optionally drop clips/chords in its beat range."""
        sec = self.sections.remove_section(name)  # type: ignore[attr-defined]
        if remove_clips:
            lo, hi = float(sec.start_beat), float(sec.end_beat)
            for clips in self.clips_by_track.values():
                clips[:] = [c for c in clips if not (lo <= float(c.start_beat) < hi)]
            chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
            chord_lane.blocks = [
                b for b in chord_lane.blocks if not (lo <= b.start_beat < hi)
            ]
        return sec

    def remove_chord(self, chord: ChordBlock | float) -> ChordBlock:
        """Remove and return a ChordBlock from the ChordLane."""
        return self.chord_lane.remove_chord(chord)  # type: ignore[attr-defined]

    def duplicate_section(
        self, name: str, *, new_name: str | None = None, at_beat: float | None = None
    ) -> Section:
        """Duplicate a section *with its clips and chord blocks* to right after it (or `at_beat`).

        Default placement inserts (later content shifts right by the section
        length, mirroring SectionsLane); explicit `at_beat` copies in place.
        """
        lane: SectionsLane = self.sections  # type: ignore[assignment]
        orig = lane.get(name)
        orig_start, orig_end = float(orig.start_beat), float(orig.end_beat)
        new_sec = lane.duplicate_section(name, new_name=new_name, at_beat=at_beat)
        delta = new_sec.start_beat - orig_start
        insert_shift = float(orig.length_beats) if at_beat is None else 0.0
        for clips in self.clips_by_track.values():
            for c in clips:
                if insert_shift and float(c.start_beat) >= orig_end:
                    c.start_beat = float(c.start_beat) + insert_shift
            copies = [
                _copy_clip_shifted(c, float(c.start_beat) + delta)
                for c in clips
                if orig_start <= float(c.start_beat) < orig_end
            ]
            if copies:
                clips.extend(copies)
                clips.sort(key=lambda c: float(c.start_beat))
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        if insert_shift:
            for b in chord_lane.blocks:
                if b.start_beat >= orig_end:
                    b.start_beat += insert_shift
        chord_lane.blocks.extend(
            ChordBlock(
                start_beat=b.start_beat + delta,
                duration_beats=b.duration_beats,
                chord=b.chord,
            )
            for b in list(chord_lane.blocks)
            if orig_start <= b.start_beat < orig_end
        )
        chord_lane.blocks.sort(key=lambda b: b.start_beat)
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            updated_km: list[KeyMarker] = []
            for m in key_map.markers:
                if insert_shift and m.start_beat >= orig_end:
                    updated_km.append(
                        dataclasses.replace(m, start_beat=m.start_beat + insert_shift)
                    )
                else:
                    updated_km.append(m)
            for m in list(key_map.markers):
                if orig_start <= m.start_beat < orig_end:
                    updated_km.append(
                        dataclasses.replace(m, start_beat=m.start_beat + delta)
                    )
            updated_km.sort(key=lambda m: m.start_beat)
            key_map.markers = updated_km
        return new_sec

    def reorder_sections(self, order: list[str]) -> SectionsLane:
        """Reorder sections and move their clips/chord blocks with them (gaps collapse)."""
        lane: SectionsLane = self.sections  # type: ignore[assignment]
        old_starts = {s.name: s.start_beat for s in lane.sections}
        old_lengths = {s.name: s.length_beats for s in lane.sections}
        lane.reorder_sections(
            list(order)
        )  # validates full coverage and packs start_beat
        new_starts = {s.name: s.start_beat for s in lane.sections}

        def _remap(beat: float) -> float:
            for sec_name, old_start in old_starts.items():
                if old_start <= beat < old_start + old_lengths[sec_name]:
                    return beat + (new_starts[sec_name] - old_start)
            return beat

        for clips in self.clips_by_track.values():
            for c in clips:
                c.start_beat = _remap(float(c.start_beat))
            clips.sort(key=lambda c: float(c.start_beat))
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        for b in chord_lane.blocks:
            b.start_beat = _remap(b.start_beat)
        chord_lane.blocks.sort(key=lambda b: b.start_beat)
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            key_map.markers = sorted(
                (
                    dataclasses.replace(m, start_beat=_remap(m.start_beat))
                    for m in key_map.markers
                ),
                key=lambda m: m.start_beat,
            )
        return lane

    def slice_range(
        self,
        start_beat: float,
        end_beat: float,
        timeline: Timeline | None = None,
        *,
        preserve_warp: bool = False,
    ) -> Playlist:
        """New Playlist containing only ``[start_beat, end_beat)``, rebased to beat 0.

        Pattern clips are rebaked from their expanded notes; audio clips are
        re-trimmed (beat->second conversion uses `timeline`, default 120 BPM).
        """
        tl = timeline or Timeline()
        ws, we = float(start_beat), float(end_beat)
        if we <= ws:
            raise ValueError(f"slice_range requires end > start, got [{ws}, {we})")
        out = Playlist(sections=self.sections.slice_range(ws, we))  # type: ignore[attr-defined]
        for track, clips in self.clips_by_track.items():
            for clip in clips:
                if clip.mute:
                    continue
                cs = float(clip.start_beat)
                ce = (
                    float(clip.end_beat_for(tl))
                    if isinstance(clip, AudioClip)
                    else float(clip.end_beat)
                )
                lo, hi = max(cs, ws), min(ce, we)
                if hi <= lo:
                    continue
                if isinstance(clip, PatternClip):
                    notes, cc, bends = expand_pattern_clip(
                        clip,
                        chord_lane=self.chord_lane,  # type: ignore[arg-type]
                        follow_chords=clip.follow_chords,
                        track_name=track,
                        meter_map=tl.meter_map,
                    )
                    sliced = slice_notes_to_window(notes, lo, hi)
                    sliced_cc = [
                        e.model_copy(deep=True, update={"beat": e.beat - lo})
                        for e in cc
                        if lo <= e.beat < hi
                    ]
                    sliced_bends = [
                        e.model_copy(deep=True, update={"beat": e.beat - lo})
                        for e in bends
                        if lo <= e.beat < hi
                    ]
                    new_pattern = Pattern(
                        notes=sliced,
                        name=clip.pattern.name
                        if isinstance(clip.pattern, Pattern)
                        else "",
                        cc_events=sliced_cc,
                        pitch_bends=sliced_bends,
                    )
                    out.add_clip(
                        track,
                        PatternClip(
                            pattern=new_pattern,
                            start_beat=lo - ws,
                            length_beats=hi - lo,
                            follow_chords=False,
                        ),
                    )
                elif isinstance(clip, AudioClip):
                    assert isinstance(clip.source, AudioBuffer)
                    if clip.warp_markers:
                        if clip.warp_units == "beats":
                            rel_lo_b = max(0.0, lo - cs)
                            rel_hi_b = max(rel_lo_b, hi - cs)
                            src_lo, src_hi, rebased = rebase_warp_markers(
                                clip.warp_markers, rel_lo_b, rel_hi_b
                            )
                            if len(rebased) < 2 or src_hi <= src_lo:
                                continue
                            src_dur = clip.source.duration_seconds
                            base_trim = float(clip.trim_start_sec)
                            trim_end0 = min(src_dur, base_trim + clip._trimmed_seconds)
                            if clip.reverse:
                                new_trim_start = max(0.0, trim_end0 - src_hi)
                                new_trim_end = min(src_dur, trim_end0 - src_lo)
                            else:
                                new_trim_start = max(0.0, base_trim + src_lo)
                                new_trim_end = min(src_dur, base_trim + src_hi)
                            if new_trim_end <= new_trim_start:
                                continue
                            out.add_clip(
                                track,
                                dataclasses.replace(
                                    clip,
                                    start_beat=lo - ws,
                                    trim_start_sec=new_trim_start,
                                    trim_end_sec=new_trim_end,
                                    warp_markers=rebased,
                                    warp_units="beats",
                                    length_beats=hi - lo,
                                ),
                            )
                            continue
                        if preserve_warp:
                            clip_start_sec = tl.beats_to_seconds(cs)
                            rel_start_sec = max(
                                0.0, tl.beats_to_seconds(lo) - clip_start_sec
                            )
                            rel_end_sec = max(
                                rel_start_sec, tl.beats_to_seconds(hi) - clip_start_sec
                            )
                            src_lo, src_hi, rebased = rebase_warp_markers(
                                clip.warp_markers, rel_start_sec, rel_end_sec
                            )
                            if len(rebased) < 2 or src_hi <= src_lo:
                                continue
                            src_dur = clip.source.duration_seconds
                            base_trim = float(clip.trim_start_sec)
                            trim_end0 = min(src_dur, base_trim + clip._trimmed_seconds)
                            if clip.reverse:
                                new_trim_start = max(0.0, trim_end0 - src_hi)
                                new_trim_end = min(src_dur, trim_end0 - src_lo)
                            else:
                                new_trim_start = max(0.0, base_trim + src_lo)
                                new_trim_end = min(src_dur, base_trim + src_hi)
                            if new_trim_end <= new_trim_start:
                                continue
                            out.add_clip(
                                track,
                                dataclasses.replace(
                                    clip,
                                    start_beat=lo - ws,
                                    trim_start_sec=new_trim_start,
                                    trim_end_sec=new_trim_end,
                                    warp_markers=rebased,
                                    warp_units="seconds",
                                    length_beats=hi - lo,
                                ),
                            )
                            continue
                        rendered = clip.render_segment(tl)
                        clip_start_sec = tl.beats_to_seconds(cs)
                        rel_start_sec = max(
                            0.0, tl.beats_to_seconds(lo) - clip_start_sec
                        )
                        rel_end_sec = max(
                            rel_start_sec, tl.beats_to_seconds(hi) - clip_start_sec
                        )
                        s0 = max(
                            0,
                            min(
                                rendered.num_samples,
                                round(rel_start_sec * SAMPLE_RATE),
                            ),
                        )
                        s1 = max(
                            s0,
                            min(
                                rendered.num_samples,
                                round(rel_end_sec * SAMPLE_RATE),
                            ),
                        )
                        if s1 <= s0:
                            continue
                        sliced_buf = AudioBuffer(rendered.data[:, s0:s1].copy())
                        out.add_clip(
                            track,
                            AudioClip(
                                source=sliced_buf,
                                start_beat=lo - ws,
                                trim_start_sec=0.0,
                                trim_end_sec=None,
                                gain_db=0.0,
                                pan=0.0,
                                fade_in_ms=0.0,
                                fade_out_ms=0.0,
                                declick=False,
                                stretch_rate=1.0,
                                reverse=False,
                                warp_markers=None,
                                mute=False,
                                length_beats=None,
                            ),
                        )
                        continue
                    if clip.tempo_sync:
                        src_bpm = clip._effective_source_bpm()
                        if src_bpm is None:
                            raise ValueError(
                                "AudioClip with tempo_sync=True requires source_bpm to slice"
                            )
                        natural_beats = clip._trimmed_seconds * (src_bpm / 60.0)
                        audible_end_beat = cs + natural_beats
                        audible_hi = min(hi, audible_end_beat)
                        if audible_hi <= lo:
                            continue
                        sec_per_src_beat = 60.0 / src_bpm
                        pre_src = (lo - cs) * sec_per_src_beat
                        post_src = (audible_end_beat - audible_hi) * sec_per_src_beat
                        src_dur = clip.source.duration_seconds
                        source_end_sec = (
                            float(clip.trim_start_sec) + clip._trimmed_seconds
                        )
                        trim_end0 = min(src_dur, source_end_sec)
                        if clip.reverse:
                            trim_start = max(
                                0.0, float(clip.trim_start_sec) + post_src
                            )
                            trim_end = min(src_dur, trim_end0 - pre_src)
                        else:
                            trim_start = max(0.0, float(clip.trim_start_sec) + pre_src)
                            trim_end = min(src_dur, trim_end0 - post_src)
                        if trim_end <= trim_start:
                            continue
                        new_clip = dataclasses.replace(
                            clip,
                            start_beat=lo - ws,
                            trim_start_sec=trim_start,
                            trim_end_sec=trim_end,
                            warp_markers=None,
                            source_bpm=src_bpm,
                            length_beats=hi - lo,
                        )
                        out.add_clip(track, new_clip)
                        continue
                    source_end_sec = float(clip.trim_start_sec) + clip._trimmed_seconds
                    audible_end_sec = tl.beats_to_seconds(
                        cs
                    ) + clip._trimmed_seconds / float(clip.stretch_rate)
                    audible_end_beat = _seconds_to_beats(tl, audible_end_sec)
                    audible_hi = min(hi, audible_end_beat)
                    if audible_hi <= lo:
                        continue
                    pre_src = (
                        tl.beats_to_seconds(lo) - tl.beats_to_seconds(cs)
                    ) * float(clip.stretch_rate)
                    post_src = (
                        tl.beats_to_seconds(audible_end_beat)
                        - tl.beats_to_seconds(audible_hi)
                    ) * float(clip.stretch_rate)
                    src_dur = clip.source.duration_seconds
                    trim_end0 = min(src_dur, source_end_sec)
                    if clip.reverse:
                        trim_start = max(0.0, float(clip.trim_start_sec) + post_src)
                        trim_end = min(src_dur, trim_end0 - pre_src)
                    else:
                        trim_start = max(0.0, float(clip.trim_start_sec) + pre_src)
                        trim_end = min(src_dur, trim_end0 - post_src)
                    if trim_end <= trim_start:
                        continue
                    new_clip = dataclasses.replace(
                        clip,
                        start_beat=lo - ws,
                        trim_start_sec=trim_start,
                        trim_end_sec=trim_end,
                        warp_markers=None,
                        length_beats=hi - lo,
                    )
                    out.add_clip(track, new_clip)
                elif isinstance(clip, AutomationClip):
                    rel_lo = lo - cs
                    lane = clip.lane.slice(rel_lo, rel_lo + (hi - lo), tl)
                    out.add_clip(
                        track,
                        AutomationClip(
                            lane=lane,
                            target=clip.target,
                            start_beat=lo - ws,
                            length_beats=hi - lo,
                        ),
                    )
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        for b in chord_lane.blocks:
            lo, hi = max(b.start_beat, ws), min(b.end_beat, we)
            if hi > lo:
                out.chord_lane.add_chord(lo - ws, b.chord, hi - lo)  # type: ignore[attr-defined]
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            active_at_ws = key_map.key_at(ws)
            has_exact_ws = any(abs(m.start_beat - ws) <= 1e-9 for m in key_map.markers)
            if active_at_ws is not None and not has_exact_ws:
                out.key_map.add(
                    0.0,
                    active_at_ws.tonic,
                    active_at_ws.mode,
                    tuning=active_at_ws.tuning,
                )  # type: ignore[attr-defined]
            for m in key_map.markers:
                if ws - 1e-9 <= m.start_beat < we:
                    out.key_map.add(  # type: ignore[attr-defined]
                        max(0.0, m.start_beat - ws),
                        m.tonic,
                        m.mode,
                        label=m.label,
                        tuning=m.tuning,
                    )
        return out

    # -- standalone track rendering -----------------------------------------
    def render_audio_clips(
        self,
        track_name: str,
        timeline: Timeline,
        total_samples: int,
        *,
        clips: list[Clip] | None = None,
    ) -> AudioBuffer:
        """Sum a track's AudioClips into a placed buffer (standalone Playlist use)."""
        use = [
            c
            for c in (self.clips_for(track_name) if clips is None else clips)
            if isinstance(c, AudioClip)
        ]
        buf = AudioBuffer.silence(total_samples)
        for clip in use:
            if clip.mute or self.sections.is_muted_at(float(clip.start_beat)):  # type: ignore[attr-defined]
                continue
            seg = clip.render_segment(timeline)
            buf = buf.mix(
                seg, offset_samples=timeline.beats_to_samples(float(clip.start_beat))
            )
        return buf.pad_or_trim(total_samples)


def build_anime_structure(
    key: Key,
    *,
    form: str = "tv_size",
    sabi_progression: str = "royal_road",
    verse_progression: str = "komuro",
    prechorus_progression: str = "anisong_prechorus_pr",
    modulation: str | None = "pr",
    chords_per_bar: float = 1.0,
    beats_per_bar: float = 4.0,
) -> tuple[SectionsLane, ChordLane]:
    """Generate a canonical anime OP / J-Pop / idol `(SectionsLane, ChordLane)` skeleton.

    Forms:
    - `'tv_size'`: 48-bar 90s TV-size OP (Intro 4 -> A-melo 16 -> B-melo 8 -> Sabi 16 -> Outro 4).
    - `'full'`: 116-bar full arrangement including D-melo, Ochisabi, and +1 semitone Last Sabi lift.
    """
    if chords_per_bar <= 0 or beats_per_bar <= 0:
        raise ValueError("chords_per_bar and beats_per_bar must be > 0")

    sections = SectionsLane()
    chords = ChordLane()
    chord_dur = beats_per_bar / chords_per_bar

    def _fill_section(
        name: str, start_beat: float, bars: int, prog: list[Chord]
    ) -> float:
        length_beats = bars * beats_per_bar
        sections.add_section(name, start_beat, length_beats)
        n_slots = round(bars * chords_per_bar)
        for i in range(n_slots):
            chords.add_chord(start_beat + i * chord_dur, prog[i % len(prog)], chord_dur)
        return start_beat + length_beats

    sabi_key = key.modulate(modulation) if modulation else key
    pivot_chords = key.modulation_pivot(modulation)[0] if modulation else []

    a_prog = key.named_progression(verse_progression)
    b_base = key.named_progression(prechorus_progression)
    sabi_prog = sabi_key.named_progression(sabi_progression)
    intro_prog = sabi_prog[:4]

    # Build B-melo with optional modulation pivot in the tail slots
    def _make_b_melo(bars: int) -> list[Chord]:
        n_slots = round(bars * chords_per_bar)
        seq = [b_base[i % len(b_base)] for i in range(n_slots)]
        if pivot_chords and len(pivot_chords) < n_slots:
            seq[-len(pivot_chords) :] = pivot_chords
        return seq

    cursor = 0.0
    form_l = form.strip().lower()
    if form_l == "tv_size":
        cursor = _fill_section("intro", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo", cursor, 16, a_prog)
        cursor = _fill_section("b_melo", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi", cursor, 16, sabi_prog)
        _fill_section(
            "outro",
            cursor,
            4,
            sabi_key.named_progression("backdoor_cadence")
            + [sabi_key.chord_from_roman("Imaj7")],
        )
        return sections, chords

    if form_l == "full":
        last_key = sabi_key.modulate("truck_driver")
        last_pivots, _ = sabi_key.modulation_pivot("truck_driver")
        last_sabi_prog = last_key.named_progression(sabi_progression)
        d_prog = key.named_progression("marunouchi")

        ochisabi_slots = round(8 * chords_per_bar)
        ochi_seq = [sabi_prog[i % len(sabi_prog)] for i in range(ochisabi_slots)]
        if len(last_pivots) < ochisabi_slots:
            ochi_seq[-len(last_pivots) :] = last_pivots

        cursor = _fill_section("intro", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo_1", cursor, 16, a_prog)
        cursor = _fill_section("b_melo_1", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi_1", cursor, 16, sabi_prog)
        cursor = _fill_section("interlude", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo_2", cursor, 8, a_prog)
        cursor = _fill_section("b_melo_2", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi_2", cursor, 16, sabi_prog)
        cursor = _fill_section("d_melo", cursor, 8, d_prog)
        cursor = _fill_section("ochisabi", cursor, 8, ochi_seq)
        cursor = _fill_section("last_sabi", cursor, 16, last_sabi_prog)
        _fill_section(
            "outro",
            cursor,
            4,
            last_key.named_progression("mario_cadence")
            + [last_key.chord_from_roman("Imaj7")],
        )
        return sections, chords

    raise ValueError(f"Unknown anime form {form!r}. Available: 'tv_size', 'full'")
