"""Tests for extended built-in FX processors on FXChain."""

from __future__ import annotations

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import note_value_to_seconds


def _test_tone(seconds: float = 0.5, freq_hz: float = 220.0) -> AudioBuffer:
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = 0.35 * np.sin(2.0 * np.pi * freq_hz * t) + 0.15 * np.sin(
        2.0 * np.pi * (freq_hz * 3.0) * t
    )
    return AudioBuffer(np.vstack([sig, sig * 0.9]).astype(np.float32))


def test_note_value_to_seconds() -> None:
    assert abs(note_value_to_seconds("4n", 120.0) - 0.5) < 1e-6
    assert abs(note_value_to_seconds("8n.", 120.0) - 0.375) < 1e-6
    assert abs(note_value_to_seconds("16n", 120.0) - 0.125) < 1e-6


def test_all_expanded_fx_stages_process_cleanly() -> None:
    src = _test_tone()
    chains = [
        FXChain().bitcrusher(bits=6.0, sample_rate_div=4, mix=0.7),
        FXChain().phaser(rate_hz=0.8, depth=0.6, mix=0.5),
        FXChain().tremolo(rate_hz=6.0, depth=0.6, stereo_phase_deg=90.0),
        FXChain().flanger(rate_hz=0.5, depth_ms=3.0, mix=0.5),
        FXChain().lofi(wow=0.4, tone=0.4, noise=0.2),
        FXChain().resonant_filter(mode="lowpass", cutoff_hz=600.0, q=2.5),
        FXChain().resonant_filter(mode="highpass", cutoff_hz=400.0, q=1.2),
        FXChain().resonant_filter(mode="bandpass", cutoff_hz=660.0, q=2.0),
        FXChain().eq3(low_db=3.0, mid_db=-2.0, high_db=2.5),
        FXChain().tempo_delay("8n.", bpm=120.0, mix=0.3),
        FXChain().bass_booster(freq_hz=120.0, gain_db=6.0),
        FXChain().waveshaper(drive=0.6, mode="tanh"),
        FXChain().waveshaper(drive=0.5, mode="fold"),
        FXChain().slew_distortion(max_slew=0.1, drive=1.5),
        FXChain().lomm(depth=0.6),
        FXChain().dispersion(freq_hz=700.0, stages=8),
        FXChain().frequency_shifter(shift_hz=12.0, mix=0.5),
        FXChain().stereo_matrix(ll=0.0, lr=1.0, rl=1.0, rr=0.0),
        FXChain().multitap_echo(
            taps_ms=(80.0, 160.0, 240.0), gains=(0.5, 0.35, 0.2), mix=0.4
        ),
    ]
    for chain in chains:
        out = chain(src)
        assert out.num_samples == src.num_samples
        assert np.all(np.isfinite(out.data))
        assert out.peak_dbfs() > -40.0


def test_stereo_matrix_channel_swap() -> None:
    src = _test_tone()
    swapped = FXChain().stereo_matrix(ll=0.0, lr=1.0, rl=1.0, rr=0.0)(src)
    assert np.allclose(swapped.data[0], src.data[1], atol=1e-5)
    assert np.allclose(swapped.data[1], src.data[0], atol=1e-5)
