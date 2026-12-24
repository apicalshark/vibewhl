"""Unit, accuracy, silence, and performance regression tests for anti-denormal DSP wrappers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TypeVar

import numpy as np
import pytest
from scipy import signal

from vibewhl.core.analysis import AudioAnalyzer
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    ANTI_DENORMAL_OFFSET,
    SILENCE_FLUSH_THRESHOLD,
    flush_subnormals,
    prepare_loudness_frames,
    safe_lfilter,
    safe_sosfilt,
    safe_sosfiltfilt,
)
from vibewhl.fx.master import (
    _apply_3band_mbc,
    _measure_integrated_lufs,
    apply_3band_mbc,
    apply_tape_warmth,
    apply_ultrasonic_lowpass,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.fx.saturation import multiband_saturator


def _make_sparse_stereo(duration_s: float = 30.0, pulse_s: float = 0.1) -> np.ndarray:
    """Create a stereo (2, N) float32 buffer with an initial pulse followed by digital silence."""
    n = round(duration_s * SAMPLE_RATE)
    n_pulse = min(n, round(pulse_s * SAMPLE_RATE))
    data = np.zeros((2, n), dtype=np.float32)
    t = np.arange(n_pulse, dtype=np.float64) / SAMPLE_RATE
    # Smoothly windowed musical chord pulse to avoid hard-edge clicks.
    env = np.hanning(n_pulse) if n_pulse >= 4 else np.ones(n_pulse)
    sig_l = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.20 * np.sin(2.0 * np.pi * 120.0 * t)
    ) * env
    sig_r = (
        0.31 * np.sin(2.0 * np.pi * 440.0 * t + 0.25)
        + 0.20 * np.sin(2.0 * np.pi * 120.0 * t)
    ) * env
    data[0, :n_pulse] = sig_l.astype(np.float32)
    data[1, :n_pulse] = sig_r.astype(np.float32)
    return data


def _make_dense_stereo(duration_s: float = 30.0) -> np.ndarray:
    """Create a stereo (2, N) float32 buffer with continuous audio across the full duration."""
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_l = 0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(
        2.0 * np.pi * 120.0 * t
    )
    sig_r = 0.22 * np.sin(2.0 * np.pi * 440.0 * t + 0.25) + 0.15 * np.sin(
        2.0 * np.pi * 120.0 * t
    )
    return np.vstack([sig_l, sig_r]).astype(np.float32)


def test_wrappers_do_not_mutate_caller_arrays() -> None:
    x_raw = _make_sparse_stereo(duration_s=0.5, pulse_s=0.05)
    x_copy = x_raw.copy()
    sos = signal.butter(2, 200.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    b, a = signal.butter(2, 200.0, btype="lowpass", fs=SAMPLE_RATE, output="ba")

    _ = safe_sosfilt(sos, x_raw, axis=1)
    assert np.array_equal(x_raw, x_copy)

    _ = safe_lfilter(b, a, x_raw, axis=1)
    assert np.array_equal(x_raw, x_copy)

    _ = safe_sosfiltfilt(sos, x_raw, axis=1)
    assert np.array_equal(x_raw, x_copy)

    frames = x_raw.T.copy()
    frames_copy = frames.copy()
    prepared = prepare_loudness_frames(frames)
    assert np.array_equal(frames, frames_copy)
    assert prepared.dtype == np.float64

    flushed = flush_subnormals(x_raw)
    assert np.array_equal(x_raw, x_copy)
    assert flushed is not x_raw


def test_wrappers_preserve_exact_digital_silence() -> None:
    zeros_2d = np.zeros((2, 4096), dtype=np.float64)
    zeros_1d = np.zeros(4096, dtype=np.float64)

    for btype, freq in [
        ("lowpass", 200.0),
        ("highpass", 200.0),
        ("bandpass", [300.0, 2000.0]),
    ]:
        sos = signal.butter(2, freq, btype=btype, fs=SAMPLE_RATE, output="sos")
        y_2d = safe_sosfilt(sos, zeros_2d, axis=1)
        assert np.all(y_2d == 0.0)

        y_1d = safe_sosfilt(sos, zeros_1d)
        assert np.all(y_1d == 0.0)

        y_ff = safe_sosfiltfilt(sos, zeros_2d, axis=1)
        assert np.all(y_ff == 0.0)

    a_dc = float(np.exp(-2.0 * np.pi * 10.0 / SAMPLE_RATE))
    b_dc = [1.0 - a_dc]
    a_poly = [1.0, -a_dc]
    assert np.all(safe_lfilter(b_dc, a_poly, zeros_2d, axis=1) == 0.0)

    zi = signal.lfilter_zi(b_dc, a_poly)[:, np.newaxis] * zeros_2d[:, :1]
    y_zi, zf = safe_lfilter(b_dc, a_poly, zeros_2d, axis=1, zi=zi)
    assert np.all(y_zi == 0.0)
    assert zf.shape == zi.shape


def test_flush_subnormals_preserves_nan_and_inf() -> None:
    arr = np.array(
        [0.0, 1e-30, -1e-24, 1e-19, -0.5, np.nan, np.inf, -np.inf], dtype=np.float64
    )
    out = flush_subnormals(arr, threshold=SILENCE_FLUSH_THRESHOLD)
    assert out[0] == 0.0
    assert out[1] == 0.0
    assert out[2] == 0.0
    assert out[3] == 1e-19
    assert out[4] == -0.5
    assert math.isnan(out[5])
    assert math.isinf(out[6]) and out[6] > 0
    assert math.isinf(out[7]) and out[7] < 0


def test_prepare_loudness_frames_pads_short_inputs_and_adds_offset() -> None:
    short = np.zeros((1000, 2), dtype=np.float32)
    out = prepare_loudness_frames(short, min_frames=19200)
    assert out.shape == (19200, 2)
    assert out.dtype == np.float64
    assert np.all(out == ANTI_DENORMAL_OFFSET)


@pytest.mark.parametrize("sparse", [False, True])
def test_wrappers_numerical_equivalence_within_1e6(sparse: bool) -> None:
    x = (
        _make_sparse_stereo(duration_s=1.0, pulse_s=0.1).astype(np.float64)
        if sparse
        else _make_dense_stereo(duration_s=1.0).astype(np.float64)
    )

    sos_lp = signal.butter(2, 200.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, 200.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_bp = signal.butter(
        2, [300.0, 2400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )

    for sos in (sos_lp, sos_hp, sos_bp):
        ref = signal.sosfilt(sos, x, axis=1)
        got = safe_sosfilt(sos, x, axis=1)
        assert float(np.max(np.abs(got - ref))) < 1e-6

    ref_ff = signal.sosfiltfilt(sos_lp, x, axis=1)
    got_ff = safe_sosfiltfilt(sos_lp, x, axis=1)
    assert float(np.max(np.abs(got_ff - ref_ff))) < 1e-6

    b, a = signal.butter(2, 800.0, btype="lowpass", fs=SAMPLE_RATE, output="ba")
    ref_lf = signal.lfilter(b, a, x, axis=1)
    got_lf = safe_lfilter(b, a, x, axis=1)
    assert float(np.max(np.abs(got_lf - ref_lf))) < 1e-6


def test_pure_silence_dsp_stages_return_exact_silence_and_neg_inf_lufs() -> None:
    for n_samples in (0, 1024, SAMPLE_RATE):
        silent = AudioBuffer.silence(n_samples)
        lufs = _measure_integrated_lufs(silent)
        assert lufs == float("-inf")

        mbc = apply_3band_mbc(silent)
        assert np.all(mbc.data == 0.0)

        widened = silent.apply_width(1.25, mono_below_hz=120.0)
        assert np.all(widened.data == 0.0)

        warmed = apply_tape_warmth(silent, warmth=0.25)
        assert np.all(warmed.data == 0.0)

        cleaned = apply_ultrasonic_lowpass(silent)
        assert np.all(cleaned.data == 0.0)

        sat = multiband_saturator(silent, style="tube", drive_db=6.0)
        assert np.all(sat.data == 0.0)

    report = AudioAnalyzer().analyze(AudioBuffer.silence(SAMPLE_RATE))
    assert report.integrated_lufs == -120.0
    assert report.sub_bass_stereo_width == 0.0
    assert report.sub_bass_correlation == 0.0


def test_master_bus_sparse_audio_satisfies_adr_0003() -> None:
    # 500 ms musical phrase followed by 9.5 s silence -> target -14.0 LUFS, -1.0 dBTP.
    sparse = AudioBuffer(_make_sparse_stereo(duration_s=10.0, pulse_s=0.5))
    mastered = master_bus(sparse, target_lufs=-14.0, ceiling_dbtp=-1.0, look="balanced")

    lufs = _measure_integrated_lufs(mastered)
    tp_8x = measure_true_peak_dbtp(mastered, oversample=8, quality="VHQ")

    assert abs(lufs - (-14.0)) <= 0.15, f"Expected -14.0 +/- 0.15 LUFS, got {lufs:.3f}"
    assert tp_8x <= -1.0, f"Expected <= -1.0 dBTP at 8x VHQ, got {tp_8x:.3f}"


_T = TypeVar("_T")


def _min_thread_time(
    fn: Callable[[], _T],
    *,
    repeats: int = 3,
) -> tuple[float, _T]:
    """Return ``(min_thread_time_s, result)`` across ``repeats`` runs.

    Uses ``time.thread_time()`` so OS scheduler preemption under ``pytest -n auto``
    does not inflate measurements, and takes the minimum across multiple runs to
    filter single-sample cache/GC spikes. A genuine subnormal stall is deterministic
    on every run and consumes CPU cycles on the calling thread.
    """
    t0 = time.thread_time()
    result = fn()
    best = time.thread_time() - t0
    for _ in range(repeats - 1):
        t0 = time.thread_time()
        result = fn()
        elapsed = time.thread_time() - t0
        best = min(best, elapsed)
    return best, result


def test_sparse_30s_no_subnormal_slowdown() -> None:
    """Verify sparse (100ms pulse + 9.9s silence) has no subnormal stall vs dense audio."""
    dense_arr = _make_dense_stereo(duration_s=10.0)
    sparse_arr = _make_sparse_stereo(duration_s=10.0, pulse_s=0.1)
    dense_buf = AudioBuffer(dense_arr)
    sparse_buf = AudioBuffer(sparse_arr)

    # Warm up SciPy / pyloudnorm / pedalboard paths on a tiny slice.
    warm = AudioBuffer(dense_arr[:, :SAMPLE_RATE])
    _ = _apply_3band_mbc(warm.data, ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5)
    _ = warm.apply_width(1.1, mono_below_hz=120.0)
    _ = _measure_integrated_lufs(warm)

    # 1. _apply_3band_mbc (previously 14.3x slower on sparse)
    t_mbc_dense, _ = _min_thread_time(
        lambda: _apply_3band_mbc(dense_arr, ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5)
    )
    t_mbc_sparse, _ = _min_thread_time(
        lambda: _apply_3band_mbc(sparse_arr, ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5)
    )
    assert t_mbc_sparse <= max(t_mbc_dense * 2.0, 0.25), (
        f"_apply_3band_mbc subnormal slowdown: sparse={t_mbc_sparse:.3f}s vs dense={t_mbc_dense:.3f}s"
    )

    # 2. AudioBuffer.apply_width (previously >10x slower on sparse)
    t_width_dense, _ = _min_thread_time(
        lambda: dense_buf.apply_width(1.1, mono_below_hz=120.0)
    )
    t_width_sparse, _ = _min_thread_time(
        lambda: sparse_buf.apply_width(1.1, mono_below_hz=120.0)
    )
    assert t_width_sparse <= max(t_width_dense * 2.0, 0.15), (
        f"apply_width subnormal slowdown: sparse={t_width_sparse:.3f}s vs dense={t_width_dense:.3f}s"
    )

    # 3. _measure_integrated_lufs (previously ~8-9x slower on sparse)
    t_lufs_dense, _ = _min_thread_time(lambda: _measure_integrated_lufs(dense_buf))
    t_lufs_sparse, _ = _min_thread_time(lambda: _measure_integrated_lufs(sparse_buf))
    assert t_lufs_sparse <= max(t_lufs_dense * 2.0, 0.15), (
        f"_measure_integrated_lufs subnormal slowdown: sparse={t_lufs_sparse:.3f}s vs dense={t_lufs_dense:.3f}s"
    )

    # 4. master_bus on sparse vs dense (previously 7.8x slower on sparse)
    t_mb_dense, _ = _min_thread_time(
        lambda: master_bus(
            dense_buf, target_lufs=-20.0, ceiling_dbtp=-1.0, look="balanced"
        )
    )
    t_mb_sparse, mastered_sparse = _min_thread_time(
        lambda: master_bus(
            sparse_buf, target_lufs=-20.0, ceiling_dbtp=-1.0, look="balanced"
        )
    )
    assert t_mb_sparse <= max(t_mb_dense * 2.0, 0.5), (
        f"master_bus subnormal slowdown: sparse={t_mb_sparse:.3f}s vs dense={t_mb_dense:.3f}s"
    )
    assert abs(_measure_integrated_lufs(mastered_sparse) - (-20.0)) <= 0.15
    assert measure_true_peak_dbtp(mastered_sparse, oversample=8, quality="VHQ") <= -1.0
