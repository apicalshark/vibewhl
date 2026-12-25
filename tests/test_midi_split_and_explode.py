"""Unit tests for Pattern MIDI split helpers and Session explode helpers."""

from __future__ import annotations

import pytest

from vibewhl.assembly.session import Session
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.instruments import DEFAULT_DRUM_MAP, WavetableSynth


def test_pattern_split_by_pitch_and_channel_deep_copy_and_controllers() -> None:
    pat = Pattern(
        name="drums",
        notes=[
            NoteEvent(
                pitch=42, start_beat=0.5, duration_beats=0.25, velocity=90, channel=0
            ),
            NoteEvent(
                pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=0
            ),
            NoteEvent(
                pitch=38, start_beat=1.0, duration_beats=0.5, velocity=100, channel=1
            ),
        ],
        cc_events=[
            CCEvent(beat=0.25, controller=74, value=80, channel=0),
            CCEvent(beat=1.25, controller=1, value=64, channel=1),
        ],
        pitch_bends=[
            PitchBendEvent(beat=0.75, semitones=1.0, channel=0),
            PitchBendEvent(beat=1.5, semitones=-1.0, channel=1),
        ],
        length_beats=4.0,
    )

    by_pitch = pat.split_by_pitch()
    assert list(by_pitch.keys()) == [36, 38, 42]
    assert by_pitch[36].name == "drums_C2"
    assert by_pitch[36].length_beats == 4.0
    assert len(by_pitch[36].cc_events) == 1 and by_pitch[36].cc_events[0].channel == 0
    assert len(by_pitch[36].pitch_bends) == 1
    assert len(by_pitch[38].cc_events) == 1 and by_pitch[38].cc_events[0].channel == 1
    assert len(by_pitch[38].pitch_bends) == 1

    # Deep copy check: mutating split event must not mutate source pattern
    by_pitch[36].notes[0].velocity = 12
    assert pat.notes[1].velocity == 110

    # Custom pitch_names and include_controllers=False
    named = pat.split_by_pitch(pitch_names={36: "kick"}, include_controllers=False)
    assert named[36].name == "drums_kick"
    assert named[36].cc_events == []
    assert named[36].pitch_bends == []

    # split_by_channel
    by_ch = pat.split_by_channel()
    assert list(by_ch.keys()) == [0, 1]
    assert by_ch[0].name == "drums_ch1"
    assert by_ch[1].name == "drums_ch2"
    assert [n.pitch for n in by_ch[0].notes] == [36, 42]
    assert [n.pitch for n in by_ch[1].notes] == [38]
    assert len(by_ch[0].cc_events) == 1 and by_ch[0].cc_events[0].controller == 74
    assert len(by_ch[1].cc_events) == 1 and by_ch[1].cc_events[0].controller == 1
    assert by_ch[0].length_beats == 4.0

    # Multitrack lane selection and missing track error
    mt = Pattern(name="mt", length_beats=2.0)
    mt.add_note(60, 0.0, 0.5, track="a")
    mt.add_note(64, 0.5, 0.5, track="a")
    assert list(mt.split_by_pitch(track="a").keys()) == [60, 64]
    with pytest.raises(LookupValidationError):
        mt.split_by_pitch(track="missing")


def test_session_explode_pattern_gm_drums_instruments_and_overwrite() -> None:
    drum_pat = Pattern(
        name="beat",
        notes=[
            NoteEvent(
                pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110, channel=9
            ),
            NoteEvent(
                pitch=38, start_beat=1.0, duration_beats=0.5, velocity=100, channel=9
            ),
            NoteEvent(
                pitch=42, start_beat=0.5, duration_beats=0.25, velocity=85, channel=9
            ),
        ],
        length_beats=4.0,
    )

    s = Session(bpm=120.0, bars=1)
    # 1. Default GM ch 9 drum names + callable factory
    tracks = s.explode_pattern(
        drum_pat,
        by="pitch",
        instrument=lambda pitch: WavetableSynth("saw" if pitch == 36 else "tri"),
    )
    assert list(tracks.keys()) == [36, 38, 42]
    assert f"beat_{DEFAULT_DRUM_MAP[36]}" in s.tracks
    assert f"beat_{DEFAULT_DRUM_MAP[38]}" in s.tracks
    assert f"beat_{DEFAULT_DRUM_MAP[42]}" in s.tracks

    # 2. overwrite=False raises ValueError on collision
    with pytest.raises(ValueError, match="already exists"):
        s.explode_pattern(drum_pat, by="pitch", instrument=WavetableSynth("saw"))

    # 3. Mapping + None instrument support with overwrite=True
    tracks2 = s.explode_pattern(
        drum_pat,
        by="pitch",
        instrument={36: WavetableSynth("saw")},
        overwrite=True,
    )
    assert tracks2[36].instrument is not None
    assert tracks2[38].instrument is None

    # 4. Invalid by value raises ParameterValidationError
    with pytest.raises(ParameterValidationError):
        s.explode_pattern(drum_pat, by="invalid")  # type: ignore[arg-type]


def test_session_explode_track_pitch_and_channel() -> None:
    s = Session(bpm=120.0, bars=1)
    pat = Pattern(
        name="keys",
        notes=[
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100, channel=0
            ),
            NoteEvent(
                pitch=64, start_beat=1.0, duration_beats=1.0, velocity=100, channel=1
            ),
        ],
        length_beats=4.0,
    )
    s.add_bus("keys_bus")
    s.add_track("keys", instrument=WavetableSynth("saw"), pattern=pat, bus="keys_bus")

    exploded = s.explode_track("keys", by="channel")
    assert list(exploded.keys()) == [0, 1]
    assert "keys_ch1" in s.tracks and "keys_ch2" in s.tracks
    assert s.tracks["keys"].mute is True
    assert s.tracks["keys_ch1"].bus == "keys_bus"
    assert s.tracks["keys_ch1"].instrument is not None

    with pytest.raises(LookupValidationError):
        s.explode_track("nonexistent")
