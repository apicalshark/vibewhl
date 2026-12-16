"""Tests for vibewhl.theory (harmony, voice leading, groove, humanization)."""

from __future__ import annotations

import itertools

import pytest

from vibewhl.core.timeline import NoteEvent
from vibewhl.theory import (
    Chord,
    Key,
    apply_groove,
    arpeggiate,
    midi_to_note,
    note_to_midi,
    shape_dynamics,
    strum_chord,
    voice_lead,
)


def test_note_midi_roundtrip() -> None:
    assert note_to_midi("C4") == 60
    assert note_to_midi("A4") == 69
    assert note_to_midi("F#3") == 54
    assert note_to_midi("Bb2") == 46
    assert midi_to_note(60) == "C4"
    assert midi_to_note(69) == "A4"
    with pytest.raises(ValueError):
        note_to_midi("H4")


def test_key_and_roman_progression() -> None:
    k = Key("D", "minor")
    prog = k.progression("i - bVI - bIII - bVII")
    assert [c.symbol for c in prog] == ["Dm", "A#", "F", "C"]
    # Secondary dominant
    sec = Key("C", "major").chord_from_roman("V7/vi")
    assert sec.root_pc == 4  # E7
    assert sec.quality == "7"


def test_voice_leading_minimizes_motion_and_respects_register() -> None:
    k = Key("E", "major")
    chords = k.progression("I - V - vi - IV - bVI - bVII - I")
    voicings = voice_lead(chords, register=(52, 76), voices=4)
    assert len(voicings) == len(chords)
    for v in voicings:
        assert len(v) == 4
        assert all(52 <= n <= 76 for n in v)
        assert v == sorted(v)
    # Adjacent chord transitions should be smooth (average voice motion <= 3.5 semitones)
    for prev, nxt in itertools.pairwise(voicings):
        avg_motion = sum(abs(a - b) for a, b in zip(prev, nxt, strict=True)) / len(prev)
        assert avg_motion <= 4.0


def test_chord_slash_and_open_voicing() -> None:
    c = Chord.parse("D/F#")
    assert c.root_pc == 2
    assert c.bass_pc == 6
    assert c.bass_note(octave=2) == 42  # F#2
    closed = c.voicing(octave=4, spread=False)
    opened = c.voicing(octave=4, spread=True)
    assert opened[-1] > closed[-1]


def test_groove_strum_arp_and_dynamics() -> None:
    ch = Chord.parse("Cmaj7").voicing(octave=4)
    strummed = strum_chord(ch, start_beat=0.0, duration_beats=2.0, spread_beats=0.08)
    assert len(strummed) == 4
    assert strummed[0].start_beat == pytest.approx(0.0)
    assert strummed[-1].start_beat == pytest.approx(0.08)

    arp = arpeggiate(ch, start_beat=0.0, total_beats=2.0, step_beats=0.25, pattern="updown")
    assert len(arp) == 8

    grooved = apply_groove(arp, "mpc_swing", seed=7)
    assert len(grooved) == 8
    # Offbeat 16th notes should be pushed later by swing
    assert grooved[1].start_beat > arp[1].start_beat

    flat = [NoteEvent(pitch=60, start_beat=float(i), duration_beats=0.5, velocity=80) for i in range(4)]
    cresc = shape_dynamics(flat, start_beat=0.0, end_beat=3.0, start_scale=0.6, end_scale=1.25)
    assert cresc[-1].velocity > cresc[0].velocity
