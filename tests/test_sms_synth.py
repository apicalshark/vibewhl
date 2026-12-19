"""Unit tests for Spectral Modeling Synthesis (`vibewhl.core.sms_synth`)."""

from __future__ import annotations

import numpy as np

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    analyze_joint_stereo_sms,
    analyze_multires_sms,
    analyze_sms,
    mrstft_mel_loss,
    stereo_metrics,
    synthesize_joint_stereo_sms,
    synthesize_multires_sms,
    synthesize_sms,
)


def _make_stereo_test_signal(dur_s: float = 1.0) -> AudioBuffer:
    n = round(dur_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(7)
    bass = 0.35 * np.sin(2.0 * np.pi * 110.0 * t)
    chord_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 2640.0 * t)
    chord_r = 0.25 * np.sin(2.0 * np.pi * 554.37 * t) + 0.15 * np.sin(2.0 * np.pi * 3520.0 * t)
    burst = rng.standard_normal(n) * np.exp(-((t - 0.5) ** 2) / (2 * 0.015**2)) * 0.2
    return AudioBuffer(np.vstack([bass + chord_l + burst, bass + chord_r + burst]).astype(np.float32))


def test_sms_roundtrip_harmonic_and_noise() -> None:
    src = _make_stereo_test_signal(1.0)
    model = analyze_sms(src, n_fft=2048, hop_length=256, n_partials=64, n_noise_bands=48)
    resyn = synthesize_sms(model, seed=123, gl_iters=16)

    assert resyn.data.shape == src.data.shape
    assert np.all(np.isfinite(resyn.data))
    loss = mrstft_mel_loss(resyn, src, fft_sizes=(512, 1024))
    assert loss["l_m"] < 0.9
    assert loss["l_s"] < 0.9
    assert loss["total"] < 1.4
    sm_src = stereo_metrics(src)["sm_db"]
    sm_res = stereo_metrics(resyn)["sm_db"]
    assert abs(sm_res - sm_src) < 2.5


def test_multires_sms_roundtrip() -> None:
    src = _make_stereo_test_signal(1.0)
    model = analyze_multires_sms(
        src,
        crossover_hz=1200.0,
        low_n_fft=4096,
        low_hop=512,
        low_partials=64,
        low_noise_bands=32,
        high_n_fft=512,
        high_hop=128,
        high_partials=48,
        high_noise_bands=48,
    )
    resyn = synthesize_multires_sms(model, seed=321, low_gl_iters=16, high_gl_iters=16)

    assert resyn.data.shape == src.data.shape
    assert np.all(np.isfinite(resyn.data))
    loss = mrstft_mel_loss(resyn, src, fft_sizes=(512, 1024, 2048))
    assert loss["l_m"] < 1.0
    assert loss["l_s"] < 1.0
    assert loss["total"] < 1.5
    sm_src = stereo_metrics(src)["sm_db"]
    sm_res = stereo_metrics(resyn)["sm_db"]
    assert abs(sm_res - sm_src) < 2.0


def test_joint_stereo_sms_roundtrip() -> None:
    src = _make_stereo_test_signal(1.0)
    model = analyze_joint_stereo_sms(
        src,
        n_fft=1024,
        hop_length=128,
        n_partials=128,
        n_noise_bands=96,
        n_spatial_bands=96,
    )
    resyn = synthesize_joint_stereo_sms(model, seed=170, gl_iters=24, ms_alpha=0.65)

    assert resyn.data.shape == src.data.shape
    assert np.all(np.isfinite(resyn.data))
    loss = mrstft_mel_loss(resyn, src, fft_sizes=(512, 1024, 2048))
    assert loss["total"] < 0.85
    assert loss["l_lr"] < 0.85
    assert loss["l_m"] < 0.85
    assert loss["l_s"] < 0.85
    sm_src = stereo_metrics(src)["sm_db"]
    sm_res = stereo_metrics(resyn)["sm_db"]
    assert abs(sm_res - sm_src) < 1.0
