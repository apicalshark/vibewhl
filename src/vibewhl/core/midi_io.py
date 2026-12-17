"""Standard MIDI (.mid) import and export (Type-1 multi-track MIDI)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mido

from vibewhl.core.timeline import NoteEvent, Timeline

_MIDI_TEMPO_MIN_US = 1
_MIDI_TEMPO_MAX_US = 0xFFFFFF  # 24-bit Standard MIDI set_tempo max (~3.576 BPM)


def _bpm_to_midi_tempo(bpm: float) -> int:
    """Convert BPM to a valid 24-bit MIDI `set_tempo` value (microseconds per beat)."""
    if not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"MIDI tempo BPM must be finite and positive, got {bpm!r}")
    tempo_us = int(mido.bpm2tempo(bpm))
    if not (_MIDI_TEMPO_MIN_US <= tempo_us <= _MIDI_TEMPO_MAX_US):
        min_bpm = mido.tempo2bpm(_MIDI_TEMPO_MAX_US)
        max_bpm = mido.tempo2bpm(_MIDI_TEMPO_MIN_US)
        raise ValueError(
            f"BPM {bpm!r} converts to {tempo_us} us/beat, outside Standard MIDI "
            f"representable range [{_MIDI_TEMPO_MIN_US}, {_MIDI_TEMPO_MAX_US}] "
            f"(~{min_bpm:.3f}..{max_bpm:.1f} BPM)"
        )
    return tempo_us


@dataclass(frozen=True)
class MidiData:
    """Parsed MIDI file content mapped to vibewhl musical beats."""

    bpm: float
    beats_per_bar: int
    tracks: dict[str, list[NoteEvent]]
    tempo_points: list[tuple[float, float]] = field(default_factory=list)

    def to_timeline(self) -> Timeline:
        """Build a `Timeline` preserving imported stepwise tempo changes."""
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
        )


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
    for tick, _, beat, tempo_bpm in raw_tempos:
        if deduped and abs(deduped[-1][0] - beat) < 1e-12:
            deduped[-1] = (beat, tempo_bpm)
        else:
            deduped.append((beat, tempo_bpm))

    first_beat, first_bpm = deduped[0]
    if first_beat > 0.0:
        initial_bpm = 120.0
        pts: list[tuple[float, float]] = [(0.0, initial_bpm), (first_beat, initial_bpm), (first_beat, first_bpm)]
    else:
        initial_bpm = first_bpm
        pts = [(0.0, first_bpm)]

    for beat, tempo_bpm in deduped[1:]:
        prev_bpm = pts[-1][1]
        if abs(tempo_bpm - prev_bpm) > 1e-6:
            pts.append((beat, prev_bpm))
            pts.append((beat, tempo_bpm))

    return initial_bpm, pts


def _timeline_points_to_midi_tempos(
    bpm: float,
    tempo_points: Sequence[tuple[float, float]] | None,
    *,
    tempo_step_beats: float = 0.25,
) -> list[tuple[float, float]]:
    """Convert `Timeline.tempo_points` (steps and linear ramps) to discrete MIDI tempo events.

    Stepwise jumps `(b, bpm0), (b, bpm1)` emit the target tempo at `b`. Linear ramps
    between `(b0, bpm0)` and `(b1, bpm1)` are sampled every `tempo_step_beats` plus
    the ramp endpoint `(b1, bpm1)`.
    """
    if not tempo_points:
        return [(0.0, float(bpm))]

    pts = sorted(((max(0.0, float(b)), float(t)) for b, t in tempo_points), key=lambda p: p[0])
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
            k = 1
            while True:
                b = b0 + k * step
                if b >= b1 - 1e-9:
                    break
                frac = (b - b0) / (b1 - b0)
                discrete.append((b, bpm0 + frac * (bpm1 - bpm0)))
                k += 1
            discrete.append((b1, bpm1))

    return discrete


def import_midi(path: str | Path) -> MidiData:
    """Import a Standard MIDI File (`.mid`) into per-track `NoteEvent` lists."""
    mid = mido.MidiFile(str(path))
    tpb = max(1, int(mid.ticks_per_beat))
    beats_per_bar = 4
    raw_tempos: list[tuple[int, int, float, float]] = []
    tempo_seq = 0
    tracks: dict[str, list[NoteEvent]] = {}

    for idx, track in enumerate(mid.tracks):
        abs_ticks = 0
        track_name = f"track_{idx}"
        active: dict[tuple[int, int], tuple[float, int]] = {}
        notes: list[NoteEvent] = []

        for msg in track:
            abs_ticks += int(msg.time)
            beat = abs_ticks / float(tpb)
            if msg.is_meta:
                if msg.type == "set_tempo":
                    raw_tempos.append((abs_ticks, tempo_seq, beat, float(mido.tempo2bpm(msg.tempo))))
                    tempo_seq += 1
                elif msg.type == "time_signature":
                    beats_per_bar = int(msg.numerator)
                elif msg.type == "track_name" and msg.name.strip():
                    track_name = msg.name.strip()
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                active[(int(msg.channel), int(msg.note))] = (beat, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (int(msg.channel), int(msg.note))
                if key in active:
                    start_b, vel = active.pop(key)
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

        if notes:
            notes.sort(key=lambda n: (n.start_beat, n.pitch))
            final_name = track_name
            suffix = 1
            while final_name in tracks:
                suffix += 1
                final_name = f"{track_name}_{suffix}"
            tracks[final_name] = notes

    bpm, tempo_points = _midi_tempo_steps_to_timeline_points(raw_tempos)
    return MidiData(bpm=bpm, beats_per_bar=beats_per_bar, tracks=tracks, tempo_points=tempo_points)


def export_midi(
    tracks: Mapping[str, Sequence[NoteEvent]] | Sequence[NoteEvent],
    path: str | Path,
    *,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    ticks_per_beat: int = 480,
    tempo_points: Sequence[tuple[float, float]] | None = None,
    tempo_step_beats: float = 0.25,
) -> Path:
    """Export one or more `NoteEvent` tracks to a Type-1 Standard MIDI File (`.mid`)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tpb = max(24, int(ticks_per_beat))

    if isinstance(tracks, Mapping):
        track_items = list(tracks.items())
    else:
        track_items = [("track_0", list(tracks))]

    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)

    # Conductor track for tempo and time signature
    meta_track = mido.MidiTrack()
    meta_track.append(
        mido.MetaMessage("time_signature", numerator=int(beats_per_bar), denominator=4, time=0)
    )
    discrete_tempos = _timeline_points_to_midi_tempos(
        bpm, tempo_points, tempo_step_beats=tempo_step_beats
    )
    tick_tempos: list[tuple[int, int]] = []
    for beat_pos, beat_bpm in discrete_tempos:
        tick = max(0, round(beat_pos * tpb))
        tempo_us = _bpm_to_midi_tempo(beat_bpm)
        if tick_tempos and tick_tempos[-1][0] == tick:
            tick_tempos[-1] = (tick, tempo_us)
        elif not tick_tempos or tick_tempos[-1][1] != tempo_us:
            tick_tempos.append((tick, tempo_us))

    prev_meta_tick = 0
    for tick, tempo_us in tick_tempos:
        delta = max(0, tick - prev_meta_tick)
        meta_track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=delta))
        prev_meta_tick = tick
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    for name, notes in track_items:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=str(name), time=0))
        events: list[tuple[int, int, mido.Message]] = []
        for note in notes:
            s_tick = max(0, round(note.start_beat * tpb))
            e_tick = max(s_tick + 1, round((note.start_beat + note.duration_beats) * tpb))
            ch = int(note.channel) & 0x0F
            pitch = max(0, min(127, int(note.pitch)))
            vel = max(1, min(127, int(note.velocity)))
            # Sort note_off (priority 0) before note_on (priority 1) at identical ticks
            events.append((s_tick, 1, mido.Message("note_on", channel=ch, note=pitch, velocity=vel)))
            events.append((e_tick, 0, mido.Message("note_off", channel=ch, note=pitch, velocity=0)))

        events.sort(key=lambda item: (item[0], item[1]))
        prev_tick = 0
        for tick, _, msg in events:
            delta = max(0, tick - prev_tick)
            tr.append(msg.copy(time=delta))
            prev_tick = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    mid.save(str(out))
    return out
