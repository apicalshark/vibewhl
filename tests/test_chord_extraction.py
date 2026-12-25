"""Unit tests for direct chroma & MIDI chord extraction (Task 7)."""

from __future__ import annotations

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import AudioClip, ChordLane, Playlist
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.transcription import extract_chords_from_audio
from vibewhl.theory.harmony import Chord


def _synth_chord_progression(
    chords_midi: list[tuple[list[int], float]],
) -> AudioBuffer:
    parts: list[np.ndarray] = []
    for pitches, dur_sec in chords_midi:
        n = round(dur_sec * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
        sig = np.zeros(n, dtype=np.float32)
        for p in pitches:
            freq = 440.0 * (2.0 ** ((p - 69) / 12.0))
            sig += (0.2 / len(pitches)) * (
                np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(4.0 * np.pi * freq * t)
            )
        parts.append(sig.astype(np.float32))
    mono = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return AudioBuffer(np.vstack([mono, mono]))


def test_chord_identify_triads_sevenths_ties_and_slash_bass() -> None:
    c_maj = Chord.identify([0, 4, 7])
    assert c_maj is not None
    assert c_maj.symbol == "C"
    assert c_maj.root_pc == 0 and c_maj.quality == "" and c_maj.bass_pc == 0

    a_min = Chord.identify([9, 0, 4], bass_pc=9)
    assert a_min is not None
    assert a_min.symbol == "Am"

    c_maj7 = Chord.identify([0, 4, 7, 11], bass_pc=0)
    assert c_maj7 is not None
    assert c_maj7.symbol == "Cmaj7"

    # Slash bass when bass_pc differs from root
    c_over_e = Chord.identify([0, 4, 7], bass_pc=4)
    assert c_over_e is not None
    assert c_over_e.symbol == "C/E"
    assert c_over_e.root_pc == 0 and c_over_e.bass_pc == 4

    # Empty input returns None
    assert Chord.identify([]) is None
    assert Chord.identify([0, 4, 7], weights=[0.0, 0.0, 0.0]) is None


def test_midi_pattern_to_chord_lane_and_playlist_helper() -> None:
    pat = Pattern(name="prog", length_beats=8.0)
    # Bar 1 (beats 0..4): C major (C3, E4, G4)
    for p in (48, 64, 67):
        pat.add_note(
            NoteEvent(pitch=p, start_beat=0.0, duration_beats=4.0, velocity=100)
        )
    # Bar 2 (beats 4..8): A minor (A2, C4, E4)
    for p in (45, 60, 64):
        pat.add_note(
            NoteEvent(pitch=p, start_beat=4.0, duration_beats=4.0, velocity=100)
        )

    lane = pat.to_chord_lane(beat_resolution=1.0)
    assert len(lane) == 2
    assert lane.blocks[0].chord.symbol == "C"
    assert lane.blocks[0].duration_beats == 4.0
    assert lane.blocks[1].chord.symbol == "Am"
    assert lane.blocks[1].start_beat == 4.0

    # Empty pattern returns empty ChordLane with zero warnings
    assert len(ChordLane.from_pattern(Pattern())) == 0


def test_extract_chords_from_audio_and_clip_and_silence() -> None:
    # Silent & empty buffers return empty ChordLane with zero warnings
    assert len(extract_chords_from_audio(AudioBuffer.silence(48000))) == 0
    assert len(extract_chords_from_audio(AudioBuffer.silence(0))) == 0

    # Synthesize C major (2s = 4 beats @ 120 BPM) followed by G major (2s = 4 beats)
    prog_buf = _synth_chord_progression(
        [
            ([48, 60, 64, 67], 2.0),  # C major
            ([43, 55, 59, 62], 2.0),  # G major
        ]
    )
    tl = Timeline(bpm=120.0)
    lane = ChordLane.from_audio(prog_buf, timeline=tl, beat_resolution=1.0)
    assert len(lane) >= 2
    assert lane.blocks[0].chord.root_pc == 0 and lane.blocks[0].chord.quality == ""
    assert lane.blocks[-1].chord.root_pc == 7 and lane.blocks[-1].chord.quality == ""

    # AudioClip.extract_chords offsets by start_beat; Playlist.extract_chords_from_clip
    pl = Playlist()
    clip = AudioClip(prog_buf, start_beat=4.0)
    pl.add_clip("keys", clip)
    clip_lane = pl.extract_chords_from_clip("keys", 0, timeline=tl, apply=True)
    assert clip_lane.blocks[0].start_beat >= 4.0
    assert pl.chords is clip_lane
