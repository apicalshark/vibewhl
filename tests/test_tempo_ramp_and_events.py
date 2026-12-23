"""Tests for tempo-ramp note durations, WavetableSynth CC, MeltySynth banks, and dropped-event warnings."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.playlist import render_instrument_notes
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.wavetable import WavetableSynth


def _ramp_timeline() -> Timeline:
    """60 -> 120 BPM ramp from beat 0 to beat 4; 120 BPM thereafter."""
    return Timeline(bpm=60.0, tempo_points=[(0.0, 60.0), (4.0, 120.0)])


def _active_sample_count(
    buf: AudioBuffer, start_idx: int, threshold: float = 1e-4
) -> int:
    tail = np.max(np.abs(buf.data[:, start_idx:]), axis=0)
    nz = np.flatnonzero(tail > threshold)
    return int(nz[-1]) + 1 if nz.size > 0 else 0


def test_timeline_note_duration_samples_on_tempo_ramp() -> None:
    tl = _ramp_timeline()
    note = NoteEvent(pitch=60, start_beat=4.0, duration_beats=2.0, velocity=100)
    assert tl.note_duration_seconds(note) == pytest.approx(1.0, abs=1e-6)
    assert tl.note_duration_samples(note) == SAMPLE_RATE
    # Verify beats_to_samples(2.0) would have been stretched (~77849)
    assert tl.beats_to_samples(note.duration_beats) > 70000


def test_sample_instrument_tempo_ramp_duration() -> None:
    tl = _ramp_timeline()
    # Constant-amplitude 3-second buffer so note duration is directly observable
    src = AudioBuffer(np.full((2, SAMPLE_RATE * 3), 0.5, dtype=np.float32))
    inst = SampleInstrument(
        src,
        root_note=60,
        attack_s=0.0,
        decay_s=0.0,
        sustain=1.0,
        release_s=0.0,
    )
    note = NoteEvent(pitch=60, start_beat=4.0, duration_beats=2.0, velocity=127)
    buf = inst.render([note], timeline=tl, duration_beats=10.0)
    start_idx = tl.beats_to_samples(note.start_beat)
    active = _active_sample_count(buf, start_idx)
    expected = tl.seconds_to_samples(tl.note_duration_seconds(note))
    assert expected == 48000
    assert abs(active - expected) <= 1


def test_beat_slicer_tempo_ramp_duration() -> None:
    tl = _ramp_timeline()
    # 1 slice of 3 seconds of constant 0.5 signal (tiny fade_ms so edges are crisp)
    src = AudioBuffer(np.full((2, SAMPLE_RATE * 3), 0.5, dtype=np.float32))
    slicer = BeatSlicer(src, num_slices=1, base_note=48, fade_ms=0.01)
    note = NoteEvent(pitch=48, start_beat=4.0, duration_beats=2.0, velocity=127)
    buf = slicer.render([note], timeline=tl, duration_beats=10.0)
    start_idx = tl.beats_to_samples(note.start_beat)
    active = _active_sample_count(buf, start_idx)
    expected = tl.seconds_to_samples(tl.note_duration_seconds(note))
    assert expected == 48000
    assert abs(active - expected) <= 1


def test_wavetable_synth_tempo_ramp_duration() -> None:
    tl = _ramp_timeline()
    synth = WavetableSynth(
        "saw",
        attack_s=0.001,
        decay_s=0.0,
        sustain=1.0,
        release_s=0.0,
        cutoff_hz=18000.0,
        resonance=0.707,
    )
    note = NoteEvent(pitch=60, start_beat=4.0, duration_beats=2.0, velocity=127)
    buf = synth.render([note], timeline=tl, duration_beats=10.0)
    start_idx = tl.beats_to_samples(note.start_beat)
    # After note_n samples, amp_env drops to 0 (with tiny filter ring-down < 20 samples)
    expected = tl.seconds_to_samples(tl.note_duration_seconds(note))
    assert expected == 48000
    # Energy should be strong right before expected end and silent well after
    before_rms = float(
        np.sqrt(
            np.mean(
                buf.data[:, start_idx + expected - 2000 : start_idx + expected] ** 2
            )
        )
    )
    after_rms = float(
        np.sqrt(
            np.mean(
                buf.data[:, start_idx + expected + 512 : start_idx + expected + 4096]
                ** 2
            )
        )
    )
    assert before_rms > 0.05
    assert after_rms < 1e-4

    # With a 1-sample-free DC-like check: check exact gate length using un-resonant high cutoff
    # At 18kHz Butterworth Q=0.707, impulse response decays below 1e-3 in ~10 samples.
    # More importantly, verify active samples are nowhere near the buggy 77849.
    active = _active_sample_count(buf, start_idx, threshold=1e-2)
    assert abs(active - expected) <= 16
    # Verify exact sample count via non-zero gate window vs expected
    assert tl.note_duration_samples(note) == 48000


def test_wavetable_synth_cc64_sustain_via_render_instrument_notes() -> None:
    tl = Timeline(bpm=120.0)
    synth = WavetableSynth(
        "saw", attack_s=0.005, decay_s=0.0, sustain=1.0, release_s=0.02
    )
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=110)]
    cc_sustain = [
        CCEvent(controller=64, value=127, beat=0.0, channel=0),
        CCEvent(controller=64, value=0, beat=2.0, channel=0),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dry = render_instrument_notes(synth, notes, tl, total_beats=3.0)
        wet = render_instrument_notes(
            synth, notes, tl, total_beats=3.0, cc_events=cc_sustain
        )

    assert len(caught) == 0, (
        f"Unexpected warnings for WavetableSynth cc_events: {caught}"
    )
    max_abs_diff = float(np.max(np.abs(wet.data - dry.data)))
    assert max_abs_diff > 0.05

    # Between beat 1.0 and 1.8 (0.5s..0.9s), dry should be silent while wet is still sustaining
    s0 = tl.beats_to_samples(1.0)
    s1 = tl.beats_to_samples(1.8)
    dry_rms = float(np.sqrt(np.mean(dry.data[:, s0:s1] ** 2)))
    wet_rms = float(np.sqrt(np.mean(wet.data[:, s0:s1] ** 2)))
    assert dry_rms < 1e-4
    assert wet_rms > 0.05

    # Inferred duration (duration_beats=None) also extends to cover CC64 pedal release
    inferred_dry = synth.render(notes, timeline=tl)
    inferred_wet = synth.render(notes, timeline=tl, cc_events=cc_sustain)
    assert inferred_wet.num_samples > inferred_dry.num_samples
    assert inferred_wet.num_samples >= tl.beats_to_samples(2.0)


def test_wavetable_synth_cc11_expression_and_cc7_volume() -> None:
    tl = Timeline(bpm=120.0)
    synth = WavetableSynth(
        "saw", attack_s=0.005, decay_s=0.0, sustain=1.0, release_s=0.02
    )
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)]

    dry = synth.render(notes, timeline=tl, duration_beats=2.0)
    half_cc11 = synth.render(
        notes,
        timeline=tl,
        duration_beats=2.0,
        cc_events=[CCEvent(controller=11, value=64, beat=0.0, channel=0)],
    )
    half_cc7 = synth.render(
        notes,
        timeline=tl,
        duration_beats=2.0,
        cc_events=[CCEvent(controller=7, value=64, beat=0.0, channel=0)],
    )
    # Channel 1 CC should NOT affect channel 0 notes
    other_ch = synth.render(
        notes,
        timeline=tl,
        duration_beats=2.0,
        cc_events=[CCEvent(controller=11, value=0, beat=0.0, channel=1)],
    )

    dry_rms = float(np.sqrt(np.mean(dry.data**2)))
    cc11_rms = float(np.sqrt(np.mean(half_cc11.data**2)))
    cc7_rms = float(np.sqrt(np.mean(half_cc7.data**2)))

    assert cc11_rms / dry_rms == pytest.approx(64.0 / 127.0, rel=1e-2)
    assert cc7_rms / dry_rms == pytest.approx(64.0 / 127.0, rel=1e-2)
    assert np.allclose(dry.data, other_ch.data, atol=1e-6)


def test_soundfont_meltysynth_sends_bank_select_before_program_change(
    tmp_path: Path,
) -> None:
    fake_sf2 = tmp_path / "dummy.sf2"
    fake_sf2.write_bytes(b"RIFF")

    sf = SoundFont(fake_sf2, backend="meltysynth")
    sf._sf = MagicMock()

    recorded_midi: list[tuple[int, int, int, int]] = []

    class _FakeSynth:
        def __init__(self, soundfont: object, settings: object) -> None:
            pass

        def process_midi_message(
            self, channel: int, command: int, data1: int, data2: int
        ) -> None:
            recorded_midi.append((channel, command, data1, data2))

        def note_on(self, channel: int, key: int, velocity: int) -> None:
            pass

        def note_off(self, channel: int, key: int) -> None:
            pass

        def render(self, left: object, right: object) -> None:
            pass

    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100, channel=0)
    ]

    with patch("vibewhl.instruments.soundfont.ms.Synthesizer", _FakeSynth):
        # Test banks={0: 1} without explicit programs (CC0 MSB + CC32 LSB + Program Change)
        sf.render(notes, timeline=tl, duration_beats=1.0, banks={0: 1})
        assert recorded_midi[:3] == [
            (0, 0xB0, 0x00, 1),  # CC0 Bank Select MSB = 1
            (0, 0xB0, 0x20, 0),  # CC32 Bank Select LSB = 0
            (0, 0xC0, 0, 0),  # Program Change = 0
        ]

        # Test banks + programs together, including drum channel 9 bank 128
        recorded_midi.clear()
        sf.render(
            notes,
            timeline=tl,
            duration_beats=1.0,
            programs={0: 5, 9: 0},
            banks={0: 2, 9: 128},
        )
        assert recorded_midi == [
            (0, 0xB0, 0x00, 2),
            (0, 0xB0, 0x20, 0),
            (0, 0xC0, 5, 0),
            (
                9,
                0xB0,
                0x00,
                0,
            ),  # 128 - 128 = 0 because MeltySynth adds 128 on percussion ch 9
            (9, 0xB0, 0x20, 0),
            (9, 0xC0, 0, 0),
        ]


def test_render_instrument_notes_warns_and_strict_mode() -> None:
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    src = AudioBuffer(np.full((2, SAMPLE_RATE), 0.25, dtype=np.float32))
    sampler = SampleInstrument(src, root_note=60)
    kit = DrumKit()

    cc = [CCEvent(controller=64, value=127, beat=0.0)]
    pbs = [PitchBendEvent(semitones=1.0, beat=0.25)]
    auto = {"cutoff_hz": np.full(SAMPLE_RATE, 1000.0, dtype=np.float32)}

    class _MinimalInstrument:
        def render(self, notes, *, timeline=None, duration_beats=None):
            n = max(
                1,
                round(
                    (duration_beats or 1.0)
                    * 60.0
                    / (timeline.bpm if timeline else 120.0)
                    * SAMPLE_RATE
                ),
            )
            return AudioBuffer(np.zeros((2, n), dtype=np.float32))

    minimal = _MinimalInstrument()

    # Non-empty cc_events on an instrument without cc_events support emits UserWarning
    with pytest.warns(UserWarning, match=r"_MinimalInstrument.*cc_events"):
        render_instrument_notes(minimal, notes, tl, total_beats=1.0, cc_events=cc)

    # Multiple unsupported expressive args all named in warning
    with pytest.warns(
        UserWarning,
        match=r"_MinimalInstrument.*cc_events.*pitch_bends.*param_automation",
    ):
        render_instrument_notes(
            minimal,
            notes,
            tl,
            total_beats=1.0,
            cc_events=cc,
            pitch_bends=pbs,
            param_automation=auto,
        )

    # Empty or None expressive args must NOT emit any warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_instrument_notes(
            minimal,
            notes,
            tl,
            total_beats=1.0,
            cc_events=[],
            pitch_bends=[],
            param_automation={},
        )
        render_instrument_notes(
            sampler,
            notes,
            tl,
            total_beats=1.0,
            cc_events=[],
            pitch_bends=[],
            param_automation={},
        )
        render_instrument_notes(
            kit,
            notes,
            tl,
            total_beats=1.0,
            cc_events=None,
            pitch_bends=None,
            param_automation=None,
        )
    assert len(caught) == 0

    # strict_events=True raises ValueError instead of warning
    with pytest.raises(ValueError, match=r"_MinimalInstrument.*cc_events"):
        render_instrument_notes(
            minimal,
            notes,
            tl,
            total_beats=1.0,
            cc_events=cc,
            strict_events=True,
        )
    with pytest.raises(ValueError, match=r"_MinimalInstrument.*pitch_bends"):
        render_instrument_notes(
            minimal,
            notes,
            tl,
            total_beats=1.0,
            pitch_bends=pbs,
            strict_events=True,
        )
