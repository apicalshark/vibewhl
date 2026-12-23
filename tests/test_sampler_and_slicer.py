"""Tests for SampleInstrument (AudioFileProcessor), BeatSlicer (SlicerT), and stretch."""

from __future__ import annotations

import math

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sampler import (
    BeatSlicer,
    SampleInstrument,
    reverse_buffer,
    time_stretch,
)


def test_sample_instrument_pitched_and_looped_bundled() -> None:
    inst = SampleInstrument(
        "basses/bass_acid01", root_note=48, loop=True, release_s=0.05
    )
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=55, start_beat=1.0, duration_beats=1.0, velocity=110),
        NoteEvent(pitch=60, start_beat=2.0, duration_beats=1.0, velocity=105),
    ]
    buf = inst.render(notes, timeline=tl, duration_beats=4.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(4.0)
    assert buf.peak_dbfs() > -20.0

    # Reverse check
    rev = reverse_buffer(inst.buffer)
    assert np.allclose(rev.data[:, 0], inst.buffer.data[:, -1])


def test_beat_slicer_grid_and_transient_modes() -> None:
    slicer_grid = BeatSlicer("beats/break01", num_slices=8, base_note=48)
    assert len(slicer_grid.slices) == 8

    tl = Timeline(bpm=120.0)
    # Rearrange slices in reverse order
    notes = [
        NoteEvent(
            pitch=48 + (7 - i), start_beat=i * 0.5, duration_beats=0.5, velocity=100
        )
        for i in range(8)
    ]
    chopped = slicer_grid.render(notes, timeline=tl, duration_beats=4.0)
    assert chopped.num_samples == tl.beats_to_samples(4.0)
    assert chopped.peak_dbfs() > -20.0

    # Transient auto-slicing mode
    slicer_auto = BeatSlicer("beats/break01")
    assert len(slicer_auto.slices) >= 2


def test_time_stretch_changes_duration() -> None:
    inst = SampleInstrument("beats/break01")
    stretched = time_stretch(inst.buffer, rate=1.25)
    expected = round(inst.buffer.num_samples / 1.25)
    assert abs(stretched.num_samples - expected) < 2048
    assert stretched.peak_dbfs() > -20.0


def test_sample_instrument_plus_48_semitone_pitch_accuracy() -> None:
    """SampleInstrument renders a +48 semitone shift within 0.01 semitones of target pitch."""
    dur_s = 2.0
    t = np.arange(round(dur_s * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    # 250 Hz sine shifted +48 semitones (x16) -> 4000 Hz
    sig = (0.7 * np.sin(2.0 * np.pi * 250.0 * t)).astype(np.float32)
    buf_in = AudioBuffer(np.vstack([sig, sig]))

    inst = SampleInstrument(
        buf_in, root_note=60, loop=False, attack_s=0.001, release_s=0.005
    )
    tl = Timeline(bpm=120.0)
    out = inst.render(
        [NoteEvent(pitch=108, start_beat=0.0, duration_beats=0.25, velocity=127)],
        timeline=tl,
        duration_seconds=0.12,
    )
    seg = out.data[0, 500:4596].astype(np.float64)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    k = int(np.argmax(spec))
    # Parabolic interpolation around peak bin for sub-Hz precision
    if 0 < k < len(spec) - 1:
        y0, y1, y2 = (
            np.log(spec[k - 1] + 1e-15),
            np.log(spec[k] + 1e-15),
            np.log(spec[k + 1] + 1e-15),
        )
        delta = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    else:
        delta = 0.0
    measured_hz = (k + delta) * SAMPLE_RATE / len(seg)
    err_semitones = abs(12.0 * math.log2(measured_hz / 4000.0))
    assert err_semitones < 0.01, (
        f"+48st pitch error {err_semitones:.4f} st (measured {measured_hz:.2f} Hz)"
    )


def test_sample_instrument_loop_crossfade_eliminates_ramp_seam_jump() -> None:
    """Looped ramp waveform uses raised-cosine crossfade with zero hard seam jump (vs 1.6000 jump)."""
    ramp = np.linspace(-0.8, 0.8, 2400, dtype=np.float32)
    buf_in = AudioBuffer(np.vstack([ramp, ramp]))
    inst = SampleInstrument(
        buf_in, root_note=60, loop=True, attack_s=0.001, release_s=0.005
    )
    tl = Timeline(bpm=120.0)
    out = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=127)],
        timeline=tl,
        duration_seconds=0.2,
    )
    # Inspect across multiple loop boundaries (past initial attack)
    interior = out.data[0, 200:7200]
    max_step = float(np.max(np.abs(np.diff(interior))))
    assert max_step < 0.05, (
        f"Loop seam discontinuity too large: max_step={max_step:.4f}"
    )
