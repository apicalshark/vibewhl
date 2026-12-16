"""Tests for expanded built-in Faust synths and WavetableSynth."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.wavetable import WavetableSynth

NEW_SYNTH_PRESETS = [
    # vibewhl catalog
    "sub_bass",
    "dark_pad",
    "synth_strings",
    "music_box",
    "analog_brass",
    "fm_bass",
    "marimba",
    "kalimba",
    "chiptune",
    "glass_pad",
    "saw_lead",
    # classic synths
    "triple_osc",
    "organic",
    "nes",
    "sid",
    "monstro",
    "bit_invader",
]


@pytest.mark.parametrize("preset", NEW_SYNTH_PRESETS)
def test_new_faust_synth_preset_compiles_and_renders(preset: str) -> None:
    assert preset in SYNTH_PRESETS
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.0, velocity=100),
        NoteEvent(pitch=55, start_beat=0.5, duration_beats=1.0, velocity=100),
    ]
    buf = Synth(preset).render(notes, timeline=tl, duration_beats=2.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(2.0)
    assert np.all(np.isfinite(buf.data))
    assert buf.peak_dbfs() > -45.0, f"Silent render for synth preset '{preset}'"


def test_vibe_daw_preset_aliases_resolve() -> None:
    for alias in ("epiano", "pluck_guitar", "bass808", "reese", "pad", "strings", "bell", "lead", "choir"):
        assert alias in SYNTH_PRESETS


def test_sample_wavetable_synth_morph_and_render() -> None:
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.5, velocity=110),
        NoteEvent(pitch=52, start_beat=0.0, duration_beats=1.5, velocity=100),
        NoteEvent(pitch=55, start_beat=0.0, duration_beats=1.5, velocity=100),
    ]
    wt = WavetableSynth("moog", wavetable_b="saw", morph=0.4, unison_detune_cents=12.0)
    buf = wt.render(notes, timeline=tl, duration_beats=2.0)
    assert buf.sample_rate == SAMPLE_RATE
    assert buf.num_samples == tl.beats_to_samples(2.0)
    assert buf.peak_dbfs() > -25.0
