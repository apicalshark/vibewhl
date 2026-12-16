"""Tests for SampleInstrument (AudioFileProcessor), BeatSlicer (SlicerT), and stretch."""

from __future__ import annotations

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.sampler import (
    BeatSlicer,
    SampleInstrument,
    reverse_buffer,
    time_stretch,
)


def test_sample_instrument_pitched_and_looped_bundled() -> None:
    inst = SampleInstrument("basses/bass_acid01", root_note=48, loop=True, release_s=0.05)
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
        NoteEvent(pitch=48 + (7 - i), start_beat=i * 0.5, duration_beats=0.5, velocity=100)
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
