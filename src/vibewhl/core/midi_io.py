"""Standard MIDI (.mid) import and export (Type-1 multi-track MIDI)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mido

from vibewhl.core.timeline import NoteEvent


@dataclass(frozen=True)
class MidiData:
    """Parsed MIDI file content mapped to vibewhl musical beats."""

    bpm: float
    beats_per_bar: int
    tracks: dict[str, list[NoteEvent]]


def import_midi(path: str | Path) -> MidiData:
    """Import a Standard MIDI File (`.mid`) into per-track `NoteEvent` lists."""
    mid = mido.MidiFile(str(path))
    tpb = max(1, int(mid.ticks_per_beat))
    bpm = 120.0
    beats_per_bar = 4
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
                    bpm = float(mido.tempo2bpm(msg.tempo))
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

    return MidiData(bpm=bpm, beats_per_bar=beats_per_bar, tracks=tracks)


def export_midi(
    tracks: Mapping[str, Sequence[NoteEvent]] | Sequence[NoteEvent],
    path: str | Path,
    *,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    ticks_per_beat: int = 480,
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
    meta_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    meta_track.append(
        mido.MetaMessage("time_signature", numerator=int(beats_per_bar), denominator=4, time=0)
    )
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
