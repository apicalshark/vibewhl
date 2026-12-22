"""Tests for DrumSynth .ds renderer, vibewhl 32 procedural kits, Kicker, Sfxr, and DrumKit."""

from __future__ import annotations

from pathlib import Path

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
    assert len(DRUM_PRESETS) >= 32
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


def test_drumsynth_static_and_modulated_filter_paths(tmp_path: Path) -> None:
    # Static filter envelope (FilterEnv constant -> static single-pass fast path)
    static_ds = tmp_path / "static_filt.ds"
    static_ds.write_text(
        """[General]
Version=DrumSynth v2.0
Tuning=0
Stretch=100
Level=0
Filter=1
HighPass=0
Resonance=35
FilterEnv=0,40 10000,40

[Tone]
On=1
Level=128
F1=220
F2=80
Droop=20
Phase=0
Envelope=0,100 6000,0

[Noise]
On=1
Level=90
Slope=0
Envelope=0,100 4000,0
""",
        encoding="utf-8",
    )
    buf_static = render_drumsynth(static_ds, seed=7)
    assert buf_static.shape[0] == 2
    assert np.all(np.isfinite(buf_static.data))
    assert buf_static.peak_dbfs() > -24.0

    # Modulated filter envelope (fast sweep -> 256-sample vectorized block path)
    mod_ds = tmp_path / "mod_filt.ds"
    mod_ds.write_text(
        """[General]
Version=DrumSynth v2.0
Tuning=0
Stretch=100
Level=0
Filter=1
HighPass=0
Resonance=55
FilterEnv=0,95 4500,10 12000,5

[Tone]
On=1
Level=128
F1=260
F2=75
Droop=25
Phase=0
Envelope=0,100 10000,0

[Noise]
On=1
Level=110
Slope=0
Envelope=0,100 8000,0
""",
        encoding="utf-8",
    )
    buf_mod = render_drumsynth(mod_ds, seed=7)
    assert buf_mod.shape[0] == 2
    assert np.all(np.isfinite(buf_mod.data))
    assert buf_mod.peak_dbfs() > -24.0

    # Early portion should be brighter than late portion on downward filter sweep
    def _centroid(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64)))
        freqs = np.fft.rfftfreq(x.size, 1.0 / SAMPLE_RATE)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    early_c = _centroid(buf_mod.data[0, :2048])
    late_c = _centroid(buf_mod.data[0, 4096:8192])
    assert early_c > late_c * 1.4


def test_drum_kit_lazy_default_pad_init_and_eager_custom_validation(monkeypatch: object) -> None:
    import pytest

    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.instruments import drum_kit as dk_mod
    from vibewhl.instruments.drum_kit import DEFAULT_DRUM_MAP

    synthesized: list[str] = []
    orig_resolve = dk_mod._resolve_pad_buffer

    def _tracking_resolve(source: object) -> AudioBuffer:
        if isinstance(source, str):
            synthesized.append(source)
        return orig_resolve(source)  # type: ignore[arg-type]

    monkeypatch.setattr(dk_mod, "_resolve_pad_buffer", _tracking_resolve)  # type: ignore[attr-defined]

    # Default DrumKit() must not synthesize any pads during __init__
    kit = DrumKit()
    assert synthesized == []

    # Rendering only kick (36) and snare (38) synthesizes only those two pads
    tl = Timeline(bpm=120.0)
    buf = kit.render(
        [
            NoteEvent(pitch=36, start_beat=0.0, duration_beats=0.5, velocity=110),
            NoteEvent(pitch=38, start_beat=1.0, duration_beats=0.5, velocity=105),
        ],
        timeline=tl,
        duration_beats=2.0,
    )
    assert buf.peak_dbfs() > -12.0
    assert len(synthesized) == 2

    # Overriding a lazy pad via set_pad must not be clobbered on later materialization
    custom_hat = AudioBuffer(np.full((2, 256), 0.42, dtype=np.float32))
    kit.set_pad(42, custom_hat)
    assert len(synthesized) == 2

    # Accessing pads / pad_configs materializes all remaining DEFAULT_DRUM_MAP entries
    all_pads = kit.pads
    assert set(all_pads) == set(DEFAULT_DRUM_MAP)
    assert all_pads[42].num_samples == 256
    assert np.allclose(all_pads[42].data, 0.42)
    assert len(synthesized) == len(DEFAULT_DRUM_MAP) - 1
    assert set(kit.pad_configs) == set(DEFAULT_DRUM_MAP)

    # Custom pads passed to DrumKit(pads=...) still validate eagerly in __init__
    with pytest.raises(ValueError, match="cannot be empty"):
        DrumKit(pads={36: []})

