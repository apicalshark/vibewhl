"""Standard MIDI (.mid) import and export (Type-1 multi-track MIDI)."""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

import mido

from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.theory.meter import VALID_DENOMINATORS, MeterChange, MeterMap

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session
    from vibewhl.core.playlist import Playlist

_BasePath = type(Path())


class MidiExportResult(_BasePath):  # type: ignore[misc,valid-type]
    """A ``Path`` pointing to an exported MIDI file, carrying its ``InterchangeReport``."""

    report: InterchangeReport

    def __new__(
        cls,
        path: str | Path,
        *,
        report: InterchangeReport,
    ) -> Self:
        obj = super().__new__(cls, path)
        obj.report = report
        return obj

    def __init__(
        self,
        path: str | Path,
        *,
        report: InterchangeReport,
    ) -> None:
        if sys.version_info >= (3, 12):
            super().__init__(path)
        self.report = report

    @property
    def path(self) -> Path:
        """Plain ``pathlib.Path`` view of the exported MIDI file."""
        return Path(self)


_MIDI_TEMPO_MIN_US = 1
_MIDI_TEMPO_MAX_US = 0xFFFFFF  # 24-bit Standard MIDI set_tempo max (~3.576 BPM)
_MAX_MIDI_TEMPO_EVENTS = 100_000
_SORTED_VALID_DENOMINATORS = tuple(sorted(VALID_DENOMINATORS))
_PITCHWHEEL_MIN = -8192
_PITCHWHEEL_MAX = 8191


@dataclass(frozen=True)
class ProgramChangeEvent:
    """A timed MIDI Program Change event (patch/instrument selection)."""

    program: int
    beat: float = 0.0
    channel: int = 0

    def __post_init__(self) -> None:
        program = int(self.program)
        beat = float(self.beat)
        channel = int(self.channel)
        if not (0 <= program <= 127):
            raise ValueError(f"MIDI program must be in 0..127, got {self.program!r}")
        if not math.isfinite(beat) or beat < 0.0:
            raise ValueError(
                f"ProgramChangeEvent beat must be finite and >= 0, got {self.beat!r}"
            )
        if not (0 <= channel <= 15):
            raise ValueError(f"MIDI channel must be in 0..15, got {self.channel!r}")
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "beat", beat)
        object.__setattr__(self, "channel", channel)


@dataclass(frozen=True)
class KeySignatureEvent:
    """A timed MIDI Key Signature meta-event (e.g. ``'C'``, ``'Am'``, ``'F#m'``)."""

    key: str
    beat: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(
                f"KeySignatureEvent key must be a non-empty string, got {self.key!r}"
            )
        beat = float(self.beat)
        if not math.isfinite(beat) or beat < 0.0:
            raise ValueError(
                f"KeySignatureEvent beat must be finite and >= 0, got {self.beat!r}"
            )
        object.__setattr__(self, "key", self.key.strip())
        object.__setattr__(self, "beat", beat)


def _bpm_to_midi_tempo(bpm: float) -> int:
    """Convert BPM to a valid 24-bit MIDI `set_tempo` value (microseconds per beat)."""
    if not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"MIDI tempo BPM must be finite and positive, got {bpm!r}")
    try:
        tempo_us = int(mido.bpm2tempo(bpm))
    except OverflowError as exc:
        min_bpm = mido.tempo2bpm(_MIDI_TEMPO_MAX_US)
        max_bpm = mido.tempo2bpm(_MIDI_TEMPO_MIN_US)
        raise ValueError(
            f"BPM {bpm!r} overflows Standard MIDI representable range "
            f"[{_MIDI_TEMPO_MIN_US}, {_MIDI_TEMPO_MAX_US}] "
            f"(~{min_bpm:.3f}..{max_bpm:.1f} BPM)"
        ) from exc
    if not (_MIDI_TEMPO_MIN_US <= tempo_us <= _MIDI_TEMPO_MAX_US):
        min_bpm = mido.tempo2bpm(_MIDI_TEMPO_MAX_US)
        max_bpm = mido.tempo2bpm(_MIDI_TEMPO_MIN_US)
        raise ValueError(
            f"BPM {bpm!r} converts to {tempo_us} us/beat, outside Standard MIDI "
            f"representable range [{_MIDI_TEMPO_MIN_US}, {_MIDI_TEMPO_MAX_US}] "
            f"(~{min_bpm:.3f}..{max_bpm:.1f} BPM)"
        )
    return tempo_us


def _midi_pitchwheel_to_semitones(pitch: int, bend_range: float) -> float:
    """Convert signed 14-bit MIDI pitchwheel value [-8192, 8191] to semitones."""
    p = max(_PITCHWHEEL_MIN, min(_PITCHWHEEL_MAX, int(pitch)))
    norm = p / 8191.0 if p >= 0 else p / 8192.0
    return norm * bend_range


def _semitones_to_midi_pitchwheel_checked(
    semitones: float, bend_range: float
) -> tuple[int, bool]:
    """Convert semitones to signed 14-bit MIDI pitchwheel value and return ``(value, was_clamped)``."""
    if not math.isfinite(semitones):
        raise ValueError(f"PitchBendEvent semitones must be finite, got {semitones!r}")
    if not math.isfinite(bend_range) or bend_range <= 0.0:
        raise ValueError(
            f"PitchBendEvent bend_range must be finite and > 0, got {bend_range!r}"
        )
    norm = semitones / bend_range
    raw = round(norm * 8191.0) if norm >= 0.0 else round(norm * 8192.0)
    clamped = max(_PITCHWHEEL_MIN, min(_PITCHWHEEL_MAX, int(raw)))
    was_clamped = (
        raw < _PITCHWHEEL_MIN
        or raw > _PITCHWHEEL_MAX
        or abs(semitones) > bend_range + 1e-9
    )
    return clamped, was_clamped


def _normalize_meter_pair(
    numerator: int,
    denominator: int,
    *,
    beat: float,
    strict_meter: bool,
    report: InterchangeReport | None = None,
) -> tuple[int, int]:
    """Validate (or safely fall back) a MIDI time signature numerator/denominator pair."""
    num = int(numerator)
    den = int(denominator)
    if num < 1 or den not in VALID_DENOMINATORS:
        if strict_meter:
            raise ValueError(
                f"Unsupported MIDI time signature {num}/{den} at beat {beat:.3f}; "
                f"numerator must be >= 1 and denominator must be in {list(_SORTED_VALID_DENOMINATORS)}"
            )
        orig_num, orig_den = num, den
        num = max(1, num)
        if den <= 0:
            den = 4
        else:
            den = min(_SORTED_VALID_DENOMINATORS, key=lambda d: abs(d - den))
        if report is not None:
            report.add_approximated(
                "meter",
                f"time_signature@{beat:.3f}",
                f"Unsupported MIDI time signature {orig_num}/{orig_den} approximated as {num}/{den}.",
            )
    return num, den


def _midi_time_signatures_to_meter_map(
    raw_meters: list[tuple[int, int, float, int, int]],
    *,
    strict_meter: bool = True,
    report: InterchangeReport | None = None,
) -> tuple[int, MeterMap | None]:
    """Reconstruct `(initial_beats_per_bar, MeterMap)` from MIDI `time_signature` messages.

    Mid-bar `time_signature` meta-messages snap deterministically to the nearest bar
    boundary; if multiple changes snap to the same bar, the later message wins without
    raising duplicate-bar `MeterMap` validation errors.
    """
    if not raw_meters:
        return 4, None

    raw_meters.sort(key=lambda item: (item[0], item[1]))
    deduped: list[tuple[int, float, int, int]] = []
    for tick, _, beat, num, den in raw_meters:
        v_num, v_den = _normalize_meter_pair(
            num, den, beat=beat, strict_meter=strict_meter, report=report
        )
        if deduped and deduped[-1][0] == tick:
            deduped[-1] = (tick, beat, v_num, v_den)
        else:
            deduped.append((tick, beat, v_num, v_den))

    first_tick, _first_beat, first_num, first_den = deduped[0]
    changes_by_bar: dict[int, MeterChange] = {}
    if first_tick == 0:
        initial_numerator = first_num
        current_bar = 0
        current_beat = 0.0
        current_bpb = first_num * (4.0 / first_den)
        changes_by_bar[0] = MeterChange(
            bar=0, numerator=first_num, denominator=first_den
        )
        remaining = deduped[1:]
    else:
        initial_numerator = 4
        current_bar = 0
        current_beat = 0.0
        current_bpb = 4.0
        changes_by_bar[0] = MeterChange(bar=0, numerator=4, denominator=4)
        remaining = deduped

    for _, beat, num, den in remaining:
        delta_beats = max(0.0, beat - current_beat)
        exact_bars = delta_beats / current_bpb
        bars_elapsed = max(0, round(exact_bars))
        target_bar = current_bar + bars_elapsed
        if report is not None and abs(exact_bars - bars_elapsed) > 1e-6:
            report.add_approximated(
                "meter",
                f"time_signature@{beat:.3f}",
                f"Mid-bar time signature {num}/{den} at beat {beat:.3f} snapped to bar {target_bar}.",
            )
        changes_by_bar[target_bar] = MeterChange(
            bar=target_bar, numerator=num, denominator=den
        )
        if target_bar == 0:
            initial_numerator = num
        current_bar = target_bar
        current_beat = beat
        current_bpb = num * (4.0 / den)

    ordered = tuple(changes_by_bar[b] for b in sorted(changes_by_bar))
    return initial_numerator, MeterMap(changes=ordered)


def _coerce_program_change(
    item: ProgramChangeEvent | tuple[float, int] | tuple[float, int, int],
) -> ProgramChangeEvent:
    if isinstance(item, ProgramChangeEvent):
        return item
    if isinstance(item, tuple):
        if len(item) == 2:
            beat, program = item
            return ProgramChangeEvent(program=int(program), beat=float(beat), channel=0)
        if len(item) == 3:
            beat, program, channel = item
            return ProgramChangeEvent(
                program=int(program), beat=float(beat), channel=int(channel)
            )
    raise TypeError(
        f"Expected ProgramChangeEvent or (beat, program[, channel]) tuple, got {item!r}"
    )


def _coerce_key_signature(
    item: KeySignatureEvent | tuple[float, str],
) -> KeySignatureEvent:
    if isinstance(item, KeySignatureEvent):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        beat, key = item
        return KeySignatureEvent(key=str(key), beat=float(beat))
    raise TypeError(f"Expected KeySignatureEvent or (beat, key) tuple, got {item!r}")


@dataclass(frozen=True)
class MidiData:
    """Parsed MIDI file content mapped to vibewhl musical beats."""

    bpm: float
    beats_per_bar: int
    tracks: dict[str, list[NoteEvent]]
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    cc_events: dict[str, list[CCEvent]] = field(default_factory=dict)
    pitch_bends: dict[str, list[PitchBendEvent]] = field(default_factory=dict)
    program_changes: dict[str, list[ProgramChangeEvent]] = field(default_factory=dict)
    key_signatures: list[KeySignatureEvent] = field(default_factory=list)
    meter_map: MeterMap | None = None
    markers: list[tuple[float, str]] = field(default_factory=list)
    report: InterchangeReport = field(
        default_factory=lambda: InterchangeReport(format="midi", direction="import")
    )

    def to_timeline(self) -> Timeline:
        """Build a `Timeline` preserving imported stepwise tempo and meter changes."""
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            meter_map=self.meter_map,
        )

    def to_patterns(self) -> dict[str, Pattern]:
        """Build per-track `Pattern` instances containing imported notes, CC, and pitch bends."""
        track_names: list[str] = list(self.tracks.keys())
        for extra in (self.cc_events, self.pitch_bends):
            for name in extra:
                if name not in self.tracks and name not in track_names:
                    track_names.append(name)
        return {
            name: Pattern(
                notes=[n.model_copy(deep=True) for n in self.tracks.get(name, ())],
                name=name,
                cc_events=[
                    e.model_copy(deep=True) for e in self.cc_events.get(name, ())
                ],
                pitch_bends=[
                    e.model_copy(deep=True) for e in self.pitch_bends.get(name, ())
                ],
            )
            for name in track_names
        }


def _midi_tempo_steps_to_timeline_points(
    raw_tempos: list[tuple[int, int, float, float]],
) -> tuple[float, list[tuple[float, float]]]:
    """Convert discrete MIDI `set_tempo` events to stepwise `Timeline.tempo_points`.

    `Timeline.tempo_points` is piecewise-linear, so each MIDI tempo step at beat `b`
    is encoded as a zero-length pair `(b, prev_bpm), (b, new_bpm)` to hold `prev_bpm`
    flat up to `b` and jump instantaneously at `b`.
    """
    if not raw_tempos:
        return 120.0, []

    raw_tempos.sort(key=lambda item: (item[0], item[1]))
    deduped: list[tuple[float, float]] = []
    for _, _, beat, tempo_bpm in raw_tempos:
        if deduped and abs(deduped[-1][0] - beat) < 1e-12:
            deduped[-1] = (beat, tempo_bpm)
        else:
            deduped.append((beat, tempo_bpm))

    first_beat, first_bpm = deduped[0]
    if first_beat > 0.0:
        initial_bpm = 120.0
        pts: list[tuple[float, float]] = [
            (0.0, initial_bpm),
            (first_beat, initial_bpm),
            (first_beat, first_bpm),
        ]
    else:
        initial_bpm = first_bpm
        pts = [(0.0, first_bpm)]

    for beat, tempo_bpm in deduped[1:]:
        prev_bpm = pts[-1][1]
        if tempo_bpm != prev_bpm:
            pts.append((beat, prev_bpm))
            pts.append((beat, tempo_bpm))

    return initial_bpm, pts


def _timeline_points_to_midi_tempos(
    bpm: float,
    tempo_points: Sequence[tuple[float, float]] | None,
    *,
    tempo_step_beats: float = 0.25,
    report: InterchangeReport | None = None,
) -> list[tuple[float, float]]:
    """Convert `Timeline.tempo_points` (steps and linear ramps) to discrete MIDI tempo events.

    Stepwise jumps `(b, bpm0), (b, bpm1)` emit the target tempo at `b`. Linear ramps
    between `(b0, bpm0)` and `(b1, bpm1)` are sampled every `tempo_step_beats` plus
    the ramp endpoint `(b1, bpm1)`.
    """
    _bpm_to_midi_tempo(bpm)
    if not tempo_points:
        return [(0.0, float(bpm))]

    if not math.isfinite(tempo_step_beats) or tempo_step_beats <= 0.0:
        raise ValueError(
            f"tempo_step_beats must be finite and positive, got {tempo_step_beats!r}"
        )

    validated: list[tuple[float, float]] = []
    for b, t in tempo_points:
        bf = float(b)
        tf = float(t)
        if not math.isfinite(bf):
            raise ValueError(f"MIDI tempo point beat must be finite, got {b!r}")
        _bpm_to_midi_tempo(tf)
        validated.append((max(0.0, bf), tf))

    pts = sorted(validated, key=lambda p: p[0])
    if pts[0][0] > 0.0:
        pts.insert(0, (0.0, float(bpm)))

    step = max(1e-3, float(tempo_step_beats))
    discrete: list[tuple[float, float]] = [pts[0]]

    for i in range(len(pts) - 1):
        b0, bpm0 = pts[i]
        b1, bpm1 = pts[i + 1]
        if b1 <= b0 + 1e-9:
            discrete.append((b1, bpm1))
        elif abs(bpm1 - bpm0) < 1e-6:
            continue
        else:
            span = b1 - b0
            interior_steps = max(0, math.ceil((span - 1e-9) / step) - 1)
            if len(discrete) + interior_steps + 1 > _MAX_MIDI_TEMPO_EVENTS:
                raise ValueError(
                    f"MIDI tempo ramp from beat {b0} to {b1} at step {step} beats "
                    f"exceeds maximum {_MAX_MIDI_TEMPO_EVENTS} tempo events"
                )
            if report is not None:
                report.add_approximated(
                    "tempo",
                    f"tempo_ramp:{b0:.3f}->{b1:.3f}",
                    f"Linear tempo ramp ({bpm0:.2f} -> {bpm1:.2f} BPM) discretized at {step:.3f}-beat steps.",
                )
            for k in range(1, interior_steps + 1):
                b = b0 + k * step
                if b >= b1 - 1e-9:
                    break
                frac = (b - b0) / span
                discrete.append((b, bpm0 + frac * (bpm1 - bpm0)))
            discrete.append((b1, bpm1))

    return discrete


def import_midi(
    path: str | Path,
    *,
    bend_range: float = 2.0,
    strict_meter: bool = True,
) -> MidiData:
    """Import a Standard MIDI File (`.mid`) into per-track note, expression, and meter data.

    Parameters
    ----------
    path:
        Path to the `.mid` file.
    bend_range:
        Pitch-bend range in semitones used to convert 14-bit MIDI `pitchwheel` values
        into `PitchBendEvent.semitones` (default ``2.0``).
    strict_meter:
        When ``True`` (default), unsupported MIDI time-signature denominators outside
        ``{1, 2, 4, 8, 16, 32}`` raise ``ValueError``. When ``False``, invalid values
        fall back safely to the nearest supported denominator.
    """
    bend_range_f = float(bend_range)
    if not math.isfinite(bend_range_f) or bend_range_f <= 0.0:
        raise ValueError(f"bend_range must be finite and positive, got {bend_range!r}")

    report = InterchangeReport(format="midi", direction="import")
    mid = mido.MidiFile(str(path))
    tpb = max(1, int(mid.ticks_per_beat))
    raw_tempos: list[tuple[int, int, float, float]] = []
    raw_meters: list[tuple[int, int, float, int, int]] = []
    raw_keys: list[tuple[int, int, float, str]] = []
    raw_markers: list[tuple[int, int, float, str]] = []
    tempo_seq = 0
    meter_seq = 0
    key_seq = 0
    marker_seq = 0

    tracks: dict[str, list[NoteEvent]] = {}
    cc_events: dict[str, list[CCEvent]] = {}
    pitch_bends: dict[str, list[PitchBendEvent]] = {}
    program_changes: dict[str, list[ProgramChangeEvent]] = {}

    for idx, track in enumerate(mid.tracks):
        abs_ticks = 0
        track_name = f"track_{idx}"
        active: dict[tuple[int, int], deque[tuple[float, int]]] = {}
        notes: list[NoteEvent] = []
        track_cc: list[CCEvent] = []
        track_bends: list[PitchBendEvent] = []
        track_programs: list[ProgramChangeEvent] = []
        pending_dropped: list[tuple[str, str, str]] = []
        pending_approx: list[tuple[str, str, str]] = []

        for msg in track:
            abs_ticks += int(msg.time)
            beat = abs_ticks / float(tpb)
            if msg.is_meta:
                if msg.type == "set_tempo":
                    raw_tempos.append(
                        (abs_ticks, tempo_seq, beat, float(mido.tempo2bpm(msg.tempo)))
                    )
                    tempo_seq += 1
                elif msg.type == "time_signature":
                    raw_meters.append(
                        (
                            abs_ticks,
                            meter_seq,
                            beat,
                            int(msg.numerator),
                            int(msg.denominator),
                        )
                    )
                    meter_seq += 1
                elif msg.type == "key_signature":
                    raw_keys.append((abs_ticks, key_seq, beat, str(msg.key)))
                    key_seq += 1
                elif msg.type == "marker":
                    raw_markers.append((abs_ticks, marker_seq, beat, str(msg.text)))
                    marker_seq += 1
                elif msg.type == "track_name":
                    if msg.name.strip():
                        track_name = msg.name.strip()
                elif msg.type != "end_of_track":
                    pending_dropped.append(
                        (
                            "meta",
                            f"{msg.type}@{beat:.3f}",
                            f"Unsupported MIDI meta message '{msg.type}' was ignored during import.",
                        )
                    )
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                key = (int(msg.channel), int(msg.note))
                active.setdefault(key, deque()).append((beat, int(msg.velocity)))
            elif msg.type == "note_off" or (
                msg.type == "note_on" and msg.velocity == 0
            ):
                key = (int(msg.channel), int(msg.note))
                queue = active.get(key)
                if queue:
                    start_b, vel = queue.popleft()
                    if not queue:
                        del active[key]
                    dur_b = max(1.0 / 32.0, beat - start_b)
                    notes.append(
                        NoteEvent(
                            pitch=key[1],
                            start_beat=start_b,
                            duration_beats=dur_b,
                            velocity=vel,
                            channel=key[0],
                        )
                    )
            elif msg.type == "control_change":
                track_cc.append(
                    CCEvent(
                        controller=int(msg.control),
                        value=int(msg.value),
                        beat=beat,
                        channel=int(msg.channel),
                    )
                )
            elif msg.type == "pitchwheel":
                track_bends.append(
                    PitchBendEvent(
                        semitones=_midi_pitchwheel_to_semitones(
                            int(msg.pitch), bend_range_f
                        ),
                        beat=beat,
                        channel=int(msg.channel),
                        bend_range=bend_range_f,
                    )
                )
            elif msg.type == "program_change":
                track_programs.append(
                    ProgramChangeEvent(
                        program=int(msg.program),
                        beat=beat,
                        channel=int(msg.channel),
                    )
                )
            elif msg.type == "sysex":
                pending_dropped.append(
                    (
                        "sysex",
                        f"sysex@{beat:.3f}",
                        f"MIDI SysEx message ({len(msg.data)} bytes) is not supported and was dropped.",
                    )
                )
            else:
                pending_dropped.append(
                    (
                        "midi_message",
                        f"{msg.type}@{beat:.3f}",
                        f"Unsupported MIDI message '{msg.type}' was dropped during import.",
                    )
                )

        # Flush any unclosed note_on events at end_of_track, clamped to >= 1/32 beat.
        track_end_beat = abs_ticks / float(tpb)
        for (ch, pitch), queue in active.items():
            while queue:
                start_b, vel = queue.popleft()
                dur_b = max(1.0 / 32.0, track_end_beat - start_b)
                notes.append(
                    NoteEvent(
                        pitch=pitch,
                        start_beat=start_b,
                        duration_beats=dur_b,
                        velocity=vel,
                        channel=ch,
                    )
                )
                pending_approx.append(
                    (
                        "notes",
                        f"ch{ch}:note{pitch}@{start_b:.3f}",
                        (
                            f"Unclosed note_on at beat {start_b:.3f} flushed at track end beat "
                            f"{track_end_beat:.3f} (duration {dur_b:.4f} beats)."
                        ),
                    )
                )

        final_name = track_name
        if notes or track_cc or track_bends or track_programs:
            notes.sort(key=lambda n: (n.start_beat, n.pitch, n.channel))
            suffix = 1
            while final_name in tracks:
                suffix += 1
                final_name = f"{track_name}_{suffix}"
            tracks[final_name] = notes
            report.add_converted(f"track:{final_name} ({len(notes)} notes)")
            if track_cc:
                track_cc.sort(key=lambda e: (e.beat, e.channel, e.controller))
                cc_events[final_name] = track_cc
                report.add_converted(f"cc:{final_name} ({len(track_cc)} events)")
            if track_bends:
                track_bends.sort(key=lambda e: (e.beat, e.channel))
                pitch_bends[final_name] = track_bends
                report.add_converted(
                    f"pitch_bends:{final_name} ({len(track_bends)} events)"
                )
            if track_programs:
                track_programs.sort(key=lambda e: (e.beat, e.channel, e.program))
                program_changes[final_name] = track_programs
                report.add_converted(
                    f"program_changes:{final_name} ({len(track_programs)} events)"
                )

        for cat, item_suffix, detail in pending_approx:
            report.add_approximated(cat, f"{final_name}:{item_suffix}", detail)
        for cat, item_suffix, detail in pending_dropped:
            report.add_dropped(cat, f"{final_name}:{item_suffix}", detail)

    bpm, tempo_points = _midi_tempo_steps_to_timeline_points(raw_tempos)
    if tempo_points:
        report.add_converted(f"tempo_map:{len(tempo_points)}_points")
    beats_per_bar, meter_map = _midi_time_signatures_to_meter_map(
        raw_meters, strict_meter=strict_meter, report=report
    )
    if meter_map is not None:
        report.add_converted(f"meter_map:{len(meter_map.changes)}_changes")

    raw_keys.sort(key=lambda item: (item[0], item[1]))
    deduped_keys: list[tuple[int, float, str]] = []
    for tick, _, beat, key_str in raw_keys:
        if deduped_keys and deduped_keys[-1][0] == tick:
            deduped_keys[-1] = (tick, beat, key_str)
        else:
            deduped_keys.append((tick, beat, key_str))
    key_signatures = [KeySignatureEvent(key=k, beat=b) for _, b, k in deduped_keys]
    if key_signatures:
        report.add_converted(f"key_signatures:{len(key_signatures)}")

    raw_markers.sort(key=lambda item: (item[0], item[1]))
    markers = [(b, lbl) for _, _, b, lbl in raw_markers]
    if markers:
        report.add_converted(f"markers:{len(markers)}")

    return MidiData(
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        tracks=tracks,
        tempo_points=tempo_points,
        cc_events=cc_events,
        pitch_bends=pitch_bends,
        program_changes=program_changes,
        key_signatures=key_signatures,
        meter_map=meter_map,
        markers=markers,
        report=report,
    )


def _normalize_per_track_events(
    events: Mapping[str, Sequence] | Sequence | None,
    default_track: str,
) -> dict[str, list]:
    if events is None:
        return {}
    if isinstance(events, Mapping):
        return {str(k): list(v) for k, v in events.items()}
    return {default_track: list(events)}


def _merge_event_maps(
    base: dict[str, list],
    extra: dict[str, list],
) -> dict[str, list]:
    merged: dict[str, list] = {k: list(v) for k, v in base.items()}
    for name, items in extra.items():
        merged.setdefault(name, []).extend(items)
    return merged


def _record_dropped_note_features(
    track_name: str,
    notes: Sequence[NoteEvent],
    report: InterchangeReport,
) -> None:
    """Record per-note expressive fields that Standard MIDI cannot represent."""
    counts: dict[str, int] = {
        "fine_pitch_cents": 0,
        "pan": 0,
        "slide": 0,
        "porta": 0,
        "mod_x": 0,
        "mod_y": 0,
        "NoteExpression": 0,
    }
    for note in notes:
        if abs(float(note.fine_pitch_cents)) > 1e-9:
            counts["fine_pitch_cents"] += 1
        if abs(float(note.pan)) > 1e-9:
            counts["pan"] += 1
        if bool(note.slide):
            counts["slide"] += 1
        if bool(note.porta):
            counts["porta"] += 1
        if abs(float(note.mod_x) - 0.5) > 1e-9:
            counts["mod_x"] += 1
        if abs(float(note.mod_y) - 0.5) > 1e-9:
            counts["mod_y"] += 1
        if note.expression is not None:
            counts["NoteExpression"] += 1

    for feature, count in counts.items():
        if count > 0:
            report.add_dropped(
                "note_expression",
                f"{track_name}:{feature}",
                f"Per-note '{feature}' on {count} note(s) is not representable in Standard MIDI and was dropped.",
            )


def _extract_playlist_midi_data(
    playlist: Playlist,
    *,
    meter_map: MeterMap | None,
    report: InterchangeReport,
) -> tuple[
    dict[str, list[NoteEvent]],
    dict[str, list[CCEvent]],
    dict[str, list[PitchBendEvent]],
    list[KeySignatureEvent] | None,
]:
    from vibewhl.core.playlist import (
        AudioClip,
        AutomationClip,
        PatternClip,
        expand_pattern_clip,
    )

    tracks_notes: dict[str, list[NoteEvent]] = {}
    tracks_cc: dict[str, list[CCEvent]] = {}
    tracks_bends: dict[str, list[PitchBendEvent]] = {}

    for track_name, clips in playlist.clips_by_track.items():
        notes: list[NoteEvent] = []
        cc_list: list[CCEvent] = []
        bend_list: list[PitchBendEvent] = []
        for clip in clips:
            if getattr(clip, "mute", False):
                continue
            if playlist.sections.is_muted_at(float(clip.start_beat)):
                continue
            if isinstance(clip, PatternClip):
                n, cc, bends = expand_pattern_clip(
                    clip,
                    chord_lane=playlist.chord_lane if clip.follow_chords else None,
                    follow_chords=bool(clip.follow_chords),
                    key_map=playlist.key_map,
                    follow_key=bool(clip.follow_key),
                    key_mode=clip.key_mode,
                    track_name=track_name,
                    meter_map=meter_map,
                )
                notes.extend(n)
                cc_list.extend(cc)
                bend_list.extend(bends)
            elif isinstance(clip, AudioClip):
                report.add_dropped(
                    "audio",
                    f"{track_name}:AudioClip@{float(clip.start_beat):.3f}",
                    "Standard MIDI cannot represent AudioClip audio lanes.",
                )
            elif isinstance(clip, AutomationClip):
                report.add_dropped(
                    "automation",
                    f"{track_name}:AutomationClip@{float(clip.start_beat):.3f}",
                    "Standard MIDI export does not convert AutomationClip parameter curves.",
                )
        if notes or cc_list or bend_list:
            notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            tracks_notes[track_name] = notes
            if cc_list:
                cc_list.sort(key=lambda e: (e.beat, e.channel, e.controller))
                tracks_cc[track_name] = cc_list
            if bend_list:
                bend_list.sort(key=lambda e: (e.beat, e.channel))
                tracks_bends[track_name] = bend_list

    derived_keys = _derive_key_signatures(playlist.key_map, report)
    return tracks_notes, tracks_cc, tracks_bends, (derived_keys or None)


def _derive_key_signatures(
    key_map: Any,
    report: InterchangeReport,
    *,
    max_beat: float | None = None,
) -> list[KeySignatureEvent]:
    """Convert ``KeyMap`` markers into Standard MIDI key-signature events."""
    derived_keys: list[KeySignatureEvent] = []
    for marker in key_map.markers:
        if max_beat is not None and float(marker.start_beat) >= max_beat:
            continue
        mode_l = marker.mode.strip().lower()
        if mode_l in ("major", "ionian"):
            key_str = marker.tonic
        elif mode_l in ("minor", "aeolian", "natural_minor"):
            key_str = f"{marker.tonic}m"
        else:
            report.add_dropped(
                "key_signature",
                f"key_marker:{marker.tonic} {marker.mode}@{float(marker.start_beat):.3f}",
                f"MIDI key_signature meta message only supports major/minor, not mode '{marker.mode}'.",
            )
            continue
        try:
            mido.MetaMessage("key_signature", key=key_str, time=0)
        except ValueError:
            report.add_dropped(
                "key_signature",
                f"key_marker:{key_str}@{float(marker.start_beat):.3f}",
                f"Key signature '{key_str}' is not valid in Standard MIDI.",
            )
            continue
        derived_keys.append(
            KeySignatureEvent(key=key_str, beat=float(marker.start_beat))
        )
    return derived_keys


@runtime_checkable
class _ExportableSession(Protocol):
    """Structural protocol for Session-like objects supporting MIDI export."""

    def export_midi(
        self,
        path: str | Path,
        *,
        ticks_per_beat: int = ...,
        tempo_step_beats: float = ...,
        key_signatures: Any = ...,
        program_changes: Any = ...,
        report: Any = ...,
    ) -> Path: ...


def export_midi(
    tracks: Mapping[str, Sequence[NoteEvent] | Pattern]
    | Sequence[NoteEvent]
    | Pattern
    | Playlist
    | Session,
    path: str | Path,
    *,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    ticks_per_beat: int = 480,
    tempo_points: Sequence[tuple[float, float]] | None = None,
    tempo_step_beats: float = 0.25,
    cc_events: Mapping[str, Sequence[CCEvent]] | Sequence[CCEvent] | None = None,
    pitch_bends: Mapping[str, Sequence[PitchBendEvent]]
    | Sequence[PitchBendEvent]
    | None = None,
    program_changes: Mapping[
        str,
        Sequence[ProgramChangeEvent | tuple[float, int] | tuple[float, int, int]],
    ]
    | Sequence[ProgramChangeEvent | tuple[float, int] | tuple[float, int, int]]
    | None = None,
    key_signatures: Sequence[KeySignatureEvent | tuple[float, str]] | None = None,
    meter_map: MeterMap | None = None,
    markers: Sequence[tuple[float, str]] | None = None,
    report: InterchangeReport | None = None,
) -> Path:
    """Export notes, Patterns, a Playlist, or a Session to a Type-1 MIDI file."""
    from vibewhl.core.playlist import Playlist

    active_report = (
        report
        if report is not None
        else InterchangeReport(format="midi", direction="export")
    )

    if isinstance(tracks, _ExportableSession):
        pc_map = (
            _normalize_per_track_events(program_changes, "track_0")
            if program_changes is not None
            else None
        )
        return tracks.export_midi(
            path,
            ticks_per_beat=ticks_per_beat,
            tempo_step_beats=tempo_step_beats,
            key_signatures=key_signatures,
            program_changes=pc_map,
            report=active_report,
        )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tpb = max(24, int(ticks_per_beat))

    embedded_cc: dict[str, list[CCEvent]] = {}
    embedded_bends: dict[str, list[PitchBendEvent]] = {}
    resolved_keys = key_signatures

    if isinstance(tracks, Playlist):
        track_notes, embedded_cc, embedded_bends, pl_keys = _extract_playlist_midi_data(
            tracks, meter_map=meter_map, report=active_report
        )
        if resolved_keys is None and pl_keys is not None:
            resolved_keys = pl_keys
        default_track = next(iter(track_notes), "track_0")
    elif isinstance(tracks, Pattern):
        if tracks.is_multitrack:
            track_notes = {str(k): list(v) for k, v in tracks.tracks.items()}
            if tracks.notes:
                base_name = tracks.name or "track_0"
                track_notes.setdefault(base_name, []).extend(tracks.notes)
            default_track = next(iter(track_notes), tracks.name or "track_0")
        else:
            default_track = tracks.name or "track_0"
            track_notes = {default_track: list(tracks.notes)}
        if tracks.cc_events:
            embedded_cc[default_track] = list(tracks.cc_events)
        if tracks.pitch_bends:
            embedded_bends[default_track] = list(tracks.pitch_bends)
    elif isinstance(tracks, Mapping):
        track_notes = {}
        for k, v in tracks.items():
            name = str(k)
            if isinstance(v, Pattern):
                if v.notes or not v.tracks:
                    track_notes[name] = list(v.notes)
                elif name in v.tracks:
                    track_notes[name] = list(v.tracks[name])
                else:
                    merged_lane: list[NoteEvent] = []
                    for lane in v.tracks.values():
                        merged_lane.extend(lane)
                    merged_lane.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                    track_notes[name] = merged_lane
                if v.cc_events:
                    embedded_cc.setdefault(name, []).extend(v.cc_events)
                if v.pitch_bends:
                    embedded_bends.setdefault(name, []).extend(v.pitch_bends)
            else:
                track_notes[name] = list(v)
        default_track = next(iter(track_notes), "track_0")
    else:
        default_track = "track_0"
        track_notes = {default_track: list(tracks)}

    cc_by_track = _merge_event_maps(
        embedded_cc, _normalize_per_track_events(cc_events, default_track)
    )
    bends_by_track = _merge_event_maps(
        embedded_bends, _normalize_per_track_events(pitch_bends, default_track)
    )
    programs_by_track = _normalize_per_track_events(program_changes, default_track)

    ordered_track_names: list[str] = list(track_notes.keys())
    for extra_map in (cc_by_track, bends_by_track, programs_by_track):
        for name in extra_map:
            if name not in track_notes:
                track_notes[name] = []
                ordered_track_names.append(name)

    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # Conductor track: merge time_signature (prio 0), key_signature (prio 1), set_tempo (prio 2)
    meta_track = mido.MidiTrack()
    meta_events: list[tuple[int, int, int, mido.MetaMessage]] = []
    meta_seq = 0

    if meter_map is not None:
        for mc in meter_map.changes:
            tick = max(0, round(meter_map.bar_start_beat(mc.bar) * tpb))
            meta_events.append(
                (
                    tick,
                    0,
                    meta_seq,
                    mido.MetaMessage(
                        "time_signature",
                        numerator=int(mc.numerator),
                        denominator=int(mc.denominator),
                        time=0,
                    ),
                )
            )
            meta_seq += 1
        active_report.add_converted(f"meter_map:{len(meter_map.changes)}_changes")
    else:
        meta_events.append(
            (
                0,
                0,
                meta_seq,
                mido.MetaMessage(
                    "time_signature",
                    numerator=int(beats_per_bar),
                    denominator=4,
                    time=0,
                ),
            )
        )
        meta_seq += 1

    if resolved_keys:
        for item in resolved_keys:
            ks = _coerce_key_signature(item)
            tick = max(0, round(ks.beat * tpb))
            meta_events.append(
                (
                    tick,
                    1,
                    meta_seq,
                    mido.MetaMessage("key_signature", key=ks.key, time=0),
                )
            )
            meta_seq += 1
        active_report.add_converted(f"key_signatures:{len(resolved_keys)}")

    discrete_tempos = _timeline_points_to_midi_tempos(
        bpm,
        tempo_points,
        tempo_step_beats=tempo_step_beats,
        report=active_report,
    )
    tick_tempos: list[tuple[int, int]] = []
    for beat_pos, beat_bpm in discrete_tempos:
        tick = max(0, round(beat_pos * tpb))
        tempo_us = _bpm_to_midi_tempo(beat_bpm)
        if tick_tempos and tick_tempos[-1][0] == tick:
            tick_tempos[-1] = (tick, tempo_us)
        elif not tick_tempos or tick_tempos[-1][1] != tempo_us:
            tick_tempos.append((tick, tempo_us))

    for tick, tempo_us in tick_tempos:
        meta_events.append(
            (
                tick,
                2,
                meta_seq,
                mido.MetaMessage("set_tempo", tempo=tempo_us, time=0),
            )
        )
        meta_seq += 1
    if tick_tempos:
        active_report.add_converted(f"tempo_map:{len(tick_tempos)}_events")

    if markers:
        for m_beat, m_label in markers:
            tick = max(0, round(float(m_beat) * tpb))
            meta_events.append(
                (
                    tick,
                    3,
                    meta_seq,
                    mido.MetaMessage("marker", text=str(m_label), time=0),
                )
            )
            meta_seq += 1
        active_report.add_converted(f"markers:{len(markers)}")

    meta_events.sort(key=lambda item: (item[0], item[1], item[2]))
    prev_meta_tick = 0
    for tick, _, _, msg in meta_events:
        delta = max(0, tick - prev_meta_tick)
        meta_track.append(msg.copy(time=delta))
        prev_meta_tick = tick
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    # Channel tracks: deterministic priority at identical ticks:
    # 0: note_off, 1: program_change, 2: control_change, 3: pitchwheel, 4: note_on
    for name in ordered_track_names:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=str(name), time=0))
        events: list[tuple[int, int, int, mido.Message]] = []
        ev_seq = 0

        for raw_pc in programs_by_track.get(name, ()):
            pc = _coerce_program_change(raw_pc)
            tick = max(0, round(pc.beat * tpb))
            events.append(
                (
                    tick,
                    1,
                    ev_seq,
                    mido.Message(
                        "program_change",
                        channel=pc.channel & 0x0F,
                        program=max(0, min(127, pc.program)),
                    ),
                )
            )
            ev_seq += 1

        for cc in cc_by_track.get(name, ()):
            tick = max(0, round(float(cc.beat) * tpb))
            events.append(
                (
                    tick,
                    2,
                    ev_seq,
                    mido.Message(
                        "control_change",
                        channel=int(cc.channel) & 0x0F,
                        control=max(0, min(127, int(cc.controller))),
                        value=max(0, min(127, int(cc.value))),
                    ),
                )
            )
            ev_seq += 1

        for pb in bends_by_track.get(name, ()):
            tick = max(0, round(float(pb.beat) * tpb))
            pitch_val, was_clamped = _semitones_to_midi_pitchwheel_checked(
                float(pb.semitones), float(pb.bend_range)
            )
            if was_clamped:
                active_report.add_approximated(
                    "pitch_bend",
                    f"{name}:ch{int(pb.channel) & 0x0F}@{float(pb.beat):.3f}",
                    f"Pitch bend {float(pb.semitones):+.3f} semitones exceeds bend_range "
                    f"±{float(pb.bend_range):.3f} and was clamped.",
                )
            events.append(
                (
                    tick,
                    3,
                    ev_seq,
                    mido.Message(
                        "pitchwheel",
                        channel=int(pb.channel) & 0x0F,
                        pitch=pitch_val,
                    ),
                )
            )
            ev_seq += 1

        notes_for_track = track_notes.get(name, ())
        _record_dropped_note_features(name, notes_for_track, active_report)
        for note in notes_for_track:
            s_tick = max(0, round(note.start_beat * tpb))
            e_tick = max(
                s_tick + 1, round((note.start_beat + note.duration_beats) * tpb)
            )
            ch = int(note.channel) & 0x0F
            pitch = max(0, min(127, int(note.pitch)))
            vel = max(1, min(127, int(note.velocity)))
            events.append(
                (
                    s_tick,
                    4,
                    ev_seq,
                    mido.Message("note_on", channel=ch, note=pitch, velocity=vel),
                )
            )
            ev_seq += 1
            events.append(
                (
                    e_tick,
                    0,
                    ev_seq,
                    mido.Message("note_off", channel=ch, note=pitch, velocity=0),
                )
            )
            ev_seq += 1

        events.sort(key=lambda item: (item[0], item[1], item[2]))
        prev_tick = 0
        for tick, _, _, msg in events:
            delta = max(0, tick - prev_tick)
            tr.append(msg.copy(time=delta))
            prev_tick = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)
        active_report.add_converted(f"track:{name} ({len(notes_for_track)} notes)")

    mid.save(str(out))
    return out
