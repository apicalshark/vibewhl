"""Unit tests for Spectral Modeling Synthesis (`vibewhl.core.sms_synth`)."""

from __future__ import annotations

import numpy as np

from vibewhl import SAMPLE_RATE, AudioBuffer
from vibewhl.analysis import (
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
    chord_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(
        2.0 * np.pi * 2640.0 * t
    )
    chord_r = 0.25 * np.sin(2.0 * np.pi * 554.37 * t) + 0.15 * np.sin(
        2.0 * np.pi * 3520.0 * t
    )
    burst = rng.standard_normal(n) * np.exp(-((t - 0.5) ** 2) / (2 * 0.015**2)) * 0.2
    return AudioBuffer(
        np.vstack([bass + chord_l + burst, bass + chord_r + burst]).astype(np.float32)
    )


def test_sms_roundtrip_harmonic_and_noise() -> None:
    src = _make_stereo_test_signal(1.0)
    model = analyze_sms(
        src, n_fft=2048, hop_length=256, n_partials=64, n_noise_bands=48
    )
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


def test_float32_stft_plan_matches_scipy() -> None:
    from scipy import signal

    from vibewhl.core.sms_synth import _Float32STFTPlan

    rng = np.random.default_rng(1234)
    for n_samples, n_fft, hop in [
        (4096, 1024, 128),
        (4096, 512, 128),
        (6000, 1024, 300),
        (3000, 1023, 128),
    ]:
        x = rng.standard_normal(n_samples).astype(np.float32)
        _, _, z_ref = signal.stft(
            x, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop
        )
        _, y_ref = signal.istft(
            z_ref, fs=SAMPLE_RATE, window="hann", nperseg=n_fft, noverlap=n_fft - hop
        )

        plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop, n_samples=n_samples)
        z_plan = plan.stft(x)
        y_plan = plan.istft(z_plan)

        assert z_plan.dtype == np.complex64
        assert y_plan.dtype == np.float32
        assert z_plan.shape == z_ref.shape
        assert y_plan.shape == (n_samples,)
        assert np.max(np.abs(z_plan - z_ref.astype(np.complex64))) < 1e-6
        assert np.max(np.abs(y_plan - y_ref[:n_samples].astype(np.float32))) < 1e-5

        # Batched stereo matches mono exactly
        x_stereo = np.stack([x, -0.5 * x], axis=0)
        z_stereo = plan.stft(x_stereo)
        y_stereo = plan.istft(z_stereo)
        assert z_stereo.shape == (2, *z_ref.shape)
        assert y_stereo.shape == (2, n_samples)
        np.testing.assert_allclose(z_stereo[0], z_plan, atol=1e-6)
        np.testing.assert_allclose(z_stereo[1], -0.5 * z_plan, atol=1e-6)
        np.testing.assert_allclose(y_stereo[0], y_plan, atol=1e-6)


def test_sms_short_buffer_and_clamped_hop() -> None:
    rng = np.random.default_rng(99)
    n_samples = 300  # shorter than n_fft=1024
    raw = (0.25 * rng.standard_normal((2, n_samples))).astype(np.float32)
    buf = AudioBuffer(raw)

    sms_model = analyze_sms(
        buf, n_fft=1024, hop_length=2048, n_partials=16, n_noise_bands=16
    )
    assert sms_model.mid.n_samples == n_samples
    assert sms_model.mid.hop_length == 1024
    sms_out = synthesize_sms(sms_model, seed=11, gl_iters=4)
    assert sms_out.data.shape == (2, n_samples)
    assert np.all(np.isfinite(sms_out.data))

    joint_model = analyze_joint_stereo_sms(
        buf,
        n_fft=1024,
        hop_length=2048,
        n_partials=16,
        n_noise_bands=16,
        n_spatial_bands=16,
    )
    assert joint_model.left.n_samples == n_samples
    assert joint_model.left.hop_length == 1024
    joint_out = synthesize_joint_stereo_sms(joint_model, seed=11, gl_iters=4)
    assert joint_out.data.shape == (2, n_samples)
    assert np.all(np.isfinite(joint_out.data))


def test_joint_stereo_reuses_single_batched_stft(monkeypatch) -> None:
    from vibewhl.core.sms_synth import _Float32STFTPlan

    src = _make_stereo_test_signal(0.5)
    calls: list[tuple[int, ...]] = []
    orig_stft = _Float32STFTPlan.stft

    def _counting_stft(self: _Float32STFTPlan, x: np.ndarray) -> np.ndarray:
        calls.append(tuple(np.asarray(x).shape))
        return orig_stft(self, x)

    monkeypatch.setattr(_Float32STFTPlan, "stft", _counting_stft)
    joint_model = analyze_joint_stereo_sms(
        src,
        n_fft=1024,
        hop_length=128,
        n_partials=64,
        n_noise_bands=48,
        n_spatial_bands=48,
    )

    assert len(calls) == 1
    assert calls[0] == (2, src.num_samples)

    # Verify M/S models derived by STFT linearity match analyze_sms
    sms_model = analyze_sms(
        src, n_fft=1024, hop_length=128, n_partials=64, n_noise_bands=48
    )
    assert joint_model.mid.target_rms == sms_model.mid.target_rms
    assert joint_model.side.target_rms == sms_model.side.target_rms
    np.testing.assert_allclose(
        joint_model.mid.peak_amps, sms_model.mid.peak_amps, rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        joint_model.side.peak_amps, sms_model.side.peak_amps, rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        joint_model.mid.noise_band_env,
        sms_model.mid.noise_band_env,
        rtol=1e-3,
        atol=1e-4,
    )

    # Deterministic synthesis for identical seeds
    out_a = synthesize_joint_stereo_sms(joint_model, seed=77, gl_iters=6)
    out_b = synthesize_joint_stereo_sms(joint_model, seed=77, gl_iters=6)
    np.testing.assert_array_equal(out_a.data, out_b.data)
