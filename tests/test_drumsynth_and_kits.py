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
from vibewhl.instruments.drumsynth import _osc_wave, render_drumsynth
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

    kicker = render_kicker(
        start_freq_hz=180.0, end_freq_hz=42.0, decay_ms=350.0, distortion=0.35
    )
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


def _worst_alias_dbc(sig: np.ndarray, f0: float, sr: int = SAMPLE_RATE) -> float:
    """Measure the worst non-harmonic aliased spur in dBc below `f0`."""
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    fund_idx = int(np.argmin(np.abs(freqs - f0)))
    fund_db = 20.0 * np.log10(max(float(spec[fund_idx]), 1e-12))
    mask = (freqs > 20.0) & (freqs < sr * 0.49)
    k = 1
    while k * f0 < sr * 0.5:
        mask &= np.abs(freqs - k * f0) > 40.0
        k += 1
    spur_db = 20.0 * np.log10(max(float(np.max(spec[mask])), 1e-12))
    return spur_db - fund_db


def test_drumsynth_polyblep_osc_aliasing_and_edge_cases() -> None:
    n = 32768
    for f0 in (2500.0, 4013.0):
        dt = f0 / SAMPLE_RATE
        phase = 2.0 * np.pi * dt * np.arange(n, dtype=np.float64)
        # 4x oversampled non-sine waveforms suppress worst aliases well below -50 dBc
        for wave_type in (1, 2, 3, 4):
            assert _worst_alias_dbc(_osc_wave(phase, wave_type, dt), f0) < -50.0

    f0 = 4013.0
    dt = f0 / SAMPLE_RATE
    phase = 2.0 * np.pi * dt * np.arange(n, dtype=np.float64)

    # Omitting dt falls back to phase differences with matching suppression
    for wave_type in (1, 2, 3, 4):
        y_dt = _osc_wave(phase, wave_type, dt)
        y_fallback = _osc_wave(phase, wave_type)
        assert np.allclose(y_dt, y_fallback, atol=1e-10)

    # Extreme dt (>= 0.5), zero/negative dt, FM phase modulation, and short arrays stay finite
    fm_phase = phase + 3.0 * np.sin(phase * 1.7)
    for wave_type in (1, 2, 3, 4):
        assert np.all(np.isfinite(_osc_wave(phase, wave_type, 0.8)))
        assert np.all(np.isfinite(_osc_wave(phase, wave_type, 0.0)))
        assert np.all(np.isfinite(_osc_wave(phase, wave_type, -0.6)))
        assert np.all(np.isfinite(_osc_wave(fm_phase, wave_type)))
        assert _osc_wave(np.array([], dtype=np.float64), wave_type).size == 0
        assert np.all(
            np.isfinite(_osc_wave(np.array([0.5], dtype=np.float64), wave_type))
        )


def test_drumsynth_overtone_2500hz_sawtooth_aliasing_regression(tmp_path: Path) -> None:
    saw_patch = tmp_path / "overtone_saw_2500hz.ds"
    saw_patch.write_text(
        "[General]\nVersion=DrumSynth v2.0\nTuning=0\nStretch=100\nLevel=0\nFilter=0\n"
        "[Tone]\nOn=0\n"
        "[Overtones]\nOn=1\nLevel=128\nF1=2500\nF2=2500\nWave1=3\nWave2=0\n"
        "Method=0\nParam=0\nTrack1=0\nTrack2=0\n"
        "Envelope1=0,100 44100,100 44101,0\nEnvelope2=0,0 44100,0\n"
        "[Distortion]\nOn=0\n",
        encoding="latin-1",
    )
    buf = render_drumsynth(saw_patch)
    mid = buf.data[0, 2000:34768]
    # 1x 2-point PolyBLEP measured -28.52 dBc at 2500 Hz; 4x OS suppresses below -50 dBc (Check 9)
    assert _worst_alias_dbc(mid, 2500.0) < -50.0


def test_drumsynth_4x_oversampled_drive_and_lofi_preservation(tmp_path: Path) -> None:
    drive_patch = tmp_path / "drive_2500hz.ds"
    drive_patch.write_text(
        "[General]\nVersion=DrumSynth v2.0\nTuning=0\nStretch=100\nLevel=0\nFilter=0\n"
        "[Tone]\nOn=1\nLevel=128\nF1=2500\nF2=2500\nDroop=0\nPhase=0\n"
        "Envelope=0,100 44100,100 44101,0\n"
        "[Distortion]\nOn=1\nClipping=24\nBits=0\nRate=0\n",
        encoding="latin-1",
    )
    buf = render_drumsynth(drive_patch)
    mid = buf.data[0, 2000:34768]
    # 1x tanh produces -22.48 dBc alias spurs at 2500 Hz / 24 dB clip; 4x OS suppresses below -55 dBc
    assert _worst_alias_dbc(mid, 2500.0) < -55.0

    # Short patch with bits + rate decimation keeps exact length and finite samples
    lofi_patch = tmp_path / "short_lofi.ds"
    lofi_patch.write_text(
        "[General]\nVersion=DrumSynth v2.0\n"
        "[Tone]\nOn=1\nLevel=128\nF1=440\nF2=120\nEnvelope=0,100 100,0\n"
        "[Distortion]\nOn=1\nClipping=18\nBits=6\nRate=3\n",
        encoding="latin-1",
    )
    lofi_buf = render_drumsynth(lofi_patch)
    assert lofi_buf.shape == (2, int(0.05 * SAMPLE_RATE))
    assert np.all(np.isfinite(lofi_buf.data))
    assert lofi_buf.peak_dbfs() > -12.0


def test_drumsynth_persample_filter_sweep_no_750hz_sideband(tmp_path: Path) -> None:
    lp_patch = tmp_path / "filter_lp.ds"
    lp_patch.write_text(
        "[General]\nVersion=DrumSynth v2.0\nTuning=0\nStretch=100\nLevel=0\n"
        "Filter=1\nHighPass=0\nResonance=85\nFilterEnv=0,100 22050,5 44100,90\n"
        "[Tone]\nOn=1\nLevel=128\nF1=1000\nF2=1000\nDroop=0\nPhase=0\n"
        "Envelope=0,100 44100,100\n"
        "[Distortion]\nOn=0\n",
        encoding="latin-1",
    )
    buf = render_drumsynth(lp_patch)
    seg = buf.data[0, 2000:34768]
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SAMPLE_RATE)
    carrier_db = 20.0 * np.log10(
        max(float(spec[np.argmin(np.abs(freqs - 1000.0))]), 1e-12)
    )
    sb_lo_db = 20.0 * np.log10(
        max(float(np.max(spec[(freqs > 230.0) & (freqs < 270.0)])), 1e-12)
    )
    sb_hi_db = 20.0 * np.log10(
        max(float(np.max(spec[(freqs > 1730.0) & (freqs < 1770.0)])), 1e-12)
    )
    # 64-sample block updates produced -25.64 dBc 750 Hz sidebands; per-sample eliminates them
    assert (sb_lo_db - carrier_db) < -60.0
    assert (sb_hi_db - carrier_db) < -60.0

    # High-pass resonant sweep also renders cleanly
    hp_patch = tmp_path / "filter_hp.ds"
    hp_patch.write_text(
        lp_patch.read_text(encoding="latin-1").replace("HighPass=0", "HighPass=1"),
        encoding="latin-1",
    )
    hp_buf = render_drumsynth(hp_patch)
    assert np.all(np.isfinite(hp_buf.data))
    assert hp_buf.peak_dbfs() > -12.0


def test_drumsynth_stereo_width_spread_and_centered_tone(tmp_path: Path) -> None:
    layered = tmp_path / "layered.ds"
    layered.write_text(
        "[General]\nVersion=DrumSynth v2.0\n"
        "[Tone]\nOn=1\nLevel=128\nF1=120\nF2=55\nEnvelope=0,100 4410,0\n"
        "[Noise]\nOn=1\nLevel=100\nSlope=20\nEnvelope=0,100 4410,0\n"
        "[Overtones]\nOn=1\nLevel=90\nF1=500\nF2=830\nWave1=3\nWave2=4\n"
        "Method=0\nParam=50\nEnvelope1=0,100 4410,0\nEnvelope2=0,100 4410,0\n"
        "[NoiseBand]\nOn=1\nLevel=100\nF=2000\ndF=40\nEnvelope=0,100 4410,0\n"
        "[NoiseBand2]\nOn=1\nLevel=100\nF=6500\ndF=60\nEnvelope=0,100 4410,0\n",
        encoding="latin-1",
    )
    mono = render_drumsynth(layered, stereo_width=0.0, seed=7)
    wide = render_drumsynth(layered, stereo_width=0.8, seed=7)
    wide_repeat = render_drumsynth(layered, stereo_width=0.8, seed=7)
    clamped_lo = render_drumsynth(layered, stereo_width=-0.5, seed=7)
    clamped_hi = render_drumsynth(layered, stereo_width=2.0, seed=7)
    full = render_drumsynth(layered, stereo_width=1.0, seed=7)

    assert float(np.max(np.abs(mono.data[0] - mono.data[1]))) == 0.0
    assert float(np.max(np.abs(wide.data[0] - wide.data[1]))) > 0.05
    assert np.array_equal(wide.data, wide_repeat.data)
    assert np.array_equal(mono.data, clamped_lo.data)
    assert np.array_equal(full.data, clamped_hi.data)

    # Tone-only patch remains mono-centered even at stereo_width=1.0
    tone_only = tmp_path / "tone_only.ds"
    tone_only.write_text(
        "[General]\nVersion=DrumSynth v2.0\n"
        "[Tone]\nOn=1\nLevel=128\nF1=140\nF2=48\nEnvelope=0,100 4410,0\n",
        encoding="latin-1",
    )
    tone_buf = render_drumsynth(tone_only, stereo_width=1.0, seed=7)
    assert float(np.max(np.abs(tone_buf.data[0] - tone_buf.data[1]))) == 0.0
