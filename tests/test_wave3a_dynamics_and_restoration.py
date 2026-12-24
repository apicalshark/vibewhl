"""Regression tests for Wave 3A: #3 Stereo-linked dynamics & clipper guard, #8 Restoration transparency."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, FXChain
from vibewhl.core.dsp import measure_true_peak_dbtp
from vibewhl.fx.effects import soft_clipper
from vibewhl.fx.restoration import de_reverb, spectral_denoise


def _asymmetric_sine(freq_hz: float = 200.0, dur: float = 0.5) -> AudioBuffer:
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # L = -3.01 dBFS (amp ~0.707), R = -27.01 dBFS (amp ~0.0446) -> 24 dB L/R difference
    left = (0.7071 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    right = (0.0446 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def _lr_balance_db(buf: AudioBuffer, start_frac: float = 0.25) -> float:
    s0 = int(buf.num_samples * start_frac)
    rms_l = float(np.sqrt(np.mean(buf.data[0, s0:].astype(np.float64) ** 2))) + 1e-18
    rms_r = float(np.sqrt(np.mean(buf.data[1, s0:].astype(np.float64) ** 2))) + 1e-18
    return float(20.0 * np.log10(rms_l / rms_r))


def test_stereo_linked_compressor_and_noise_gate_preserve_balance_and_support_dual_mono() -> (
    None
):
    buf = _asymmetric_sine()
    in_bal = _lr_balance_db(buf)

    # Default stereo_link=1.0 -> < 0.05 dB balance shift
    comp = FXChain().compressor(
        threshold_db=-20.0, ratio=8.0, attack_ms=5.0, release_ms=60.0
    )
    out_comp = comp.process(buf)
    assert abs(_lr_balance_db(out_comp) - in_bal) < 0.05

    gate = FXChain().noise_gate(
        threshold_db=-12.0, ratio=10.0, attack_ms=1.0, release_ms=50.0
    )
    out_gate = gate.process(buf)
    assert abs(_lr_balance_db(out_gate) - in_bal) < 0.05

    # Explicit stereo_link=0.0 -> dual mono shifts balance noticeably
    comp_dm = FXChain().compressor(
        threshold_db=-20.0, ratio=8.0, attack_ms=5.0, release_ms=60.0, stereo_link=0.0
    )
    out_comp_dm = comp_dm.process(buf)
    assert abs(_lr_balance_db(out_comp_dm) - in_bal) > 3.0

    # Aliases via FXStage.get_param / set_param
    st = comp.get_stage(0)
    assert st.get_param("threshold") == pytest.approx(-20.0)
    st.set_param("threshold", -15.0)
    assert st.get_param("threshold_db") == pytest.approx(-15.0)


def test_stereo_compressor_and_gate_chunked_streaming_matches_full_buffer() -> None:
    buf = _asymmetric_sine(dur=1.0)
    for chain_fn in (
        lambda: FXChain().compressor(
            threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=80.0
        ),
        lambda: FXChain().noise_gate(
            threshold_db=-24.0, ratio=8.0, attack_ms=2.0, release_ms=60.0
        ),
    ):
        full = chain_fn().process(buf, reset=True)
        stream_chain = chain_fn()
        stream_chain.reset()
        parts = []
        for s0 in range(0, buf.num_samples, 2048):
            chunk = AudioBuffer(buf.data[:, s0 : s0 + 2048].copy())
            parts.append(stream_chain.process(chunk, reset=False).data)
        chunked = np.concatenate(parts, axis=1)
        assert float(np.max(np.abs(full.data - chunked))) < 1e-4


@pytest.mark.parametrize("freq_hz", [5000.0, 11025.0, 12000.0])
@pytest.mark.parametrize("phase", [0.0, float(np.pi / 4.0)])
def test_soft_clipper_true_peak_guard_enforces_ceiling(
    freq_hz: float, phase: float
) -> None:
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # +6 dBFS sine (amp ~2.0)
    sig = (2.0 * np.sin(2.0 * np.pi * freq_hz * t + phase)).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))

    out = soft_clipper(buf, ceiling_db=-1.0, drive_db=0.0, oversample=4)
    assert out.peak_dbfs() <= -0.95
    assert measure_true_peak_dbtp(out) <= -0.95

    out_chain = (
        FXChain().clipper(ceiling_db=-1.0, drive_db=6.0, oversample=4).process(buf)
    )
    assert out_chain.peak_dbfs() <= -0.95
    assert measure_true_peak_dbtp(out_chain) <= -0.95


def test_restoration_preserves_clean_sustained_sine_and_chord_within_0_5_db() -> None:
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sine = (0.3 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    chord = (
        0.15 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.15 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.15 * np.sin(2.0 * np.pi * 392.00 * t)
    ).astype(np.float32)

    mid = slice(SAMPLE_RATE // 2, (3 * SAMPLE_RATE) // 2)
    for sig in (sine, chord):
        buf = AudioBuffer(np.vstack([sig, sig]))
        in_rms = float(np.sqrt(np.mean(buf.data[:, mid].astype(np.float64) ** 2)))

        for proc in (spectral_denoise, de_reverb):
            out = proc(buf)
            assert out.shape == buf.shape
            assert np.all(np.isfinite(out.data))
            out_rms = float(np.sqrt(np.mean(out.data[:, mid].astype(np.float64) ** 2)))
            drop_db = abs(20.0 * np.log10((out_rms + 1e-18) / (in_rms + 1e-18)))
            assert drop_db <= 0.5, (
                f"{proc.__name__} dropped clean signal by {drop_db:.2f} dB"
            )


def test_spectral_denoise_continuous_noisy_chord_preserves_harmonics_and_reduces_noise() -> (
    None
):
    rng = np.random.default_rng(7)
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    chord = (
        0.18 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.18 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.18 * np.sin(2.0 * np.pi * 392.00 * t)
    )
    noise = rng.normal(0.0, 0.03, size=n)
    sig = (chord + noise).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig]))
    out = spectral_denoise(buf)

    mid = slice(SAMPLE_RATE // 2, (3 * SAMPLE_RATE) // 2)
    freqs = np.fft.rfftfreq(SAMPLE_RATE, d=1.0 / SAMPLE_RATE)
    spec_in = np.abs(np.fft.rfft(buf.data[0, mid].astype(np.float64)))
    spec_out = np.abs(np.fft.rfft(out.data[0, mid].astype(np.float64)))

    # Chord fundamentals preserved within 1.5 dB
    for f0 in (261.63, 329.63, 392.00):
        idx = int(np.argmin(np.abs(freqs - f0)))
        diff_db = abs(20.0 * np.log10((spec_out[idx] + 1e-12) / (spec_in[idx] + 1e-12)))
        assert diff_db <= 1.5

    # Broadband noise band (2000..8000 Hz, away from harmonics) reduced
    nb = (freqs >= 2000.0) & (freqs <= 8000.0)
    noise_in = float(np.sqrt(np.mean(spec_in[nb] ** 2)))
    noise_out = float(np.sqrt(np.mean(spec_out[nb] ** 2)))
    assert noise_out < noise_in * 0.7
