"""Tests for DrumSynth .ds renderer, vibewhl 32 procedural kits, Kicker, Sfxr, and DrumKit."""

from __future__ import annotations

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.drum_kit import (
    DRUM_PRESETS,
    DrumKit,
    design_sound,
    render_drum_preset,
    render_kicker,
    render_sfxr,
)
from vibewhl.instruments.drumsynth import render_drumsynth
from vibewhl.instruments.sample_library import list_samples, load_sample


def test_drumsynth_renders_diverse_sample_patches() -> None:
    ds_entries = list_samples(kind="drumsynth")
    assert len(ds_entries) >= 750

    # Sample 12 patches evenly across the 764 bundled DrumSynth patches (808, 909, acoustic, etc.)
    step = max(1, len(ds_entries) // 12)
    sample_entries = ds_entries[::step][:12]
    for entry in sample_entries:
        buf = render_drumsynth(entry.path)
        assert buf.sample_rate == SAMPLE_RATE
        assert buf.shape[0] == 2
        assert buf.num_samples >= 256
        assert np.all(np.isfinite(buf.data))
        assert buf.peak_dbfs() > -30.0, f"Silent DrumSynth render for {entry.id}"

    # Verify load_sample dispatches .ds patches seamlessly
    via_lib = load_sample(sample_entries[0].id)
    assert via_lib.num_samples == render_drumsynth(sample_entries[0].path).num_samples


def test_all_32_vibe_presets_render_cleanly() -> None:
    assert len(DRUM_PRESETS) == 32
    for preset_id in DRUM_PRESETS:
        buf = render_drum_preset(preset_id)
        assert buf.sample_rate == SAMPLE_RATE
        assert buf.shape[0] == 2
        assert buf.num_samples > 100
        assert buf.peak_dbfs() > -12.0, f"Low peak for {preset_id}"


def test_design_sound_kicker_and_sfxr() -> None:
    custom_kick = design_sound("kick", pitch_start=200.0, pitch_end=45.0, drive=0.4)
    assert custom_kick.peak_dbfs() > -6.0

    kicker = render_kicker(start_freq_hz=180.0, end_freq_hz=42.0, decay_ms=350.0, distortion=0.35)
    assert kicker.num_samples > 10000
    assert kicker.peak_dbfs() > -6.0

    for preset in ("pickup", "laser", "explosion", "powerup", "hit", "jump", "blip"):
        sfx = render_sfxr(preset)  # type: ignore[arg-type]
        assert sfx.num_samples > 1000
        assert sfx.peak_dbfs() > -6.0


def test_drum_kit_renders_mixed_vibe_and_sample_beat() -> None:
    kit = DrumKit(
        {
            36: "b-kick-punchy",
            38: "drums/snare01",
            42: "b-hat-tight",
            39: "b-clap-wide",
        }
    )
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=115),
        NoteEvent(pitch=42, start_beat=0.5, duration_beats=0.25, velocity=85),
        NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=110),
        NoteEvent(pitch=39, start_beat=1.0, duration_beats=0.5, velocity=95),
        NoteEvent(pitch=36, start_beat=2.0, duration_beats=0.5, velocity=120),
        NoteEvent(pitch=38, start_beat=3.0, duration_beats=0.5, velocity=110),
    ]
    buf = kit.render(notes, timeline=tl, duration_beats=4.0)
    assert buf.num_samples == tl.beats_to_samples(4.0)
    assert buf.peak_dbfs() > -12.0
