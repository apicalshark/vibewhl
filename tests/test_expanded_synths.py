"""Tests for expanded built-in Faust synths and WavetableSynth."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.effects import (
    _rbj_section_coeffs,
    _timevarying_biquad_kernel,
    _timevarying_biquad_run,
)
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.wavetable import WavetableSynth, _apply_resonant_lowpass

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
    for alias in (
        "epiano",
        "pluck_guitar",
        "bass808",
        "reese",
        "pad",
        "strings",
        "bell",
        "lead",
        "choir",
    ):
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


def _sideband_snr_db(
    sig: np.ndarray,
    center_hz: float,
    *,
    half_width_hz: float = 12.0,
    bg_span_hz: float = 60.0,
) -> float:
    """Measure narrowband peak SNR (dB) around `center_hz` relative to adjacent local floor."""
    n = sig.size
    win = np.hanning(n)
    mag = np.abs(np.fft.rfft(sig.astype(np.float64) * win)) + 1e-15
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    peak_mask = np.abs(freqs - center_hz) <= half_width_hz
    bg_mask = (np.abs(freqs - center_hz) > half_width_hz) & (
        np.abs(freqs - center_hz) <= bg_span_hz
    )
    peak_val = float(np.max(mag[peak_mask]))
    floor_val = float(np.median(mag[bg_mask]))
    return float(20.0 * np.log10(peak_val / floor_val))


def test_wavetable_resonant_filter_sweep_has_no_zipper_sidebands() -> None:
    """Per-sample biquad sweep eliminates 375 Hz (128-sample block) zipper sidebands."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f0 = 1000.0
    sine = (0.5 * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
    stereo = np.vstack([sine, sine])
    fc_curve = np.geomspace(5000.0, 350.0, n)

    out = _apply_resonant_lowpass(stereo, fc_curve, resonance_q=10.0)
    assert out.shape == stereo.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    # Block stepping at 128 samples injects strong sidebands at f0 +/- 375 Hz.
    for sb_hz in (f0 - 375.0, f0 + 375.0):
        snr = _sideband_snr_db(out[0], sb_hz)
        assert snr < 12.0, (
            f"Detected 375 Hz zipper sideband at {sb_hz} Hz: {snr:.1f} dB SNR"
        )

    # Max resonance (Q=14.0) and mismatched cutoff_curve_hz lengths remain finite and well-shaped.
    out_max_q = _apply_resonant_lowpass(stereo, fc_curve, resonance_q=14.0)
    assert np.all(np.isfinite(out_max_q))
    out_short = _apply_resonant_lowpass(stereo, fc_curve[: n // 2], resonance_q=8.0)
    out_long = _apply_resonant_lowpass(
        stereo, np.concatenate([fc_curve, fc_curve[:100]]), resonance_q=8.0
    )
    assert out_short.shape == stereo.shape and np.all(np.isfinite(out_short))
    assert out_long.shape == stereo.shape and np.all(np.isfinite(out_long))

    # Python fallback kernel matches JIT-compiled _timevarying_biquad_run.
    small_n = 256
    coeffs = _rbj_section_coeffs(fc_curve[:small_n], 0, 10.0)
    stacked = tuple(c[np.newaxis, :] for c in coeffs)
    jit_y = _timevarying_biquad_run(stereo[:, :small_n], stacked)
    py_y = _timevarying_biquad_kernel(
        np.ascontiguousarray(stereo[:, :small_n], dtype=np.float64),
        *[np.ascontiguousarray(c, dtype=np.float64) for c in stacked],
    )
    assert np.allclose(jit_y, py_y, atol=1e-12)


def test_wavetable_synth_resonant_envelope_and_mod_sweeps() -> None:
    """WavetableSynth renders finite, non-silent audio under high-Q envelope and cutoff sweeps."""
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=48, start_beat=0.0, duration_beats=2.0, velocity=110)]
    wt = WavetableSynth(
        "saw",
        cutoff_hz=300.0,
        resonance=14.0,
        env_amount=4.0,
        flt_attack_s=0.01,
        flt_decay_s=0.4,
        flt_sustain=0.05,
    )
    buf = wt.render(notes, timeline=tl, duration_beats=2.5)
    assert np.all(np.isfinite(buf.data))
    assert buf.peak_dbfs() > -30.0

    mod_curve = np.geomspace(4500.0, 250.0, tl.beats_to_samples(2.5), dtype=np.float32)
    buf_mod = wt.render(
        notes,
        timeline=tl,
        duration_beats=2.5,
        param_automation={"cutoff_hz": mod_curve},
    )
    assert np.all(np.isfinite(buf_mod.data))
    assert buf_mod.peak_dbfs() > -30.0
