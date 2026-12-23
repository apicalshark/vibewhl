"""Regression tests for master_bus performance, early exit, true-peak checks, and look filters."""

from __future__ import annotations

import warnings

import numpy as np
import pyloudnorm as pyln
import pytest

import vibewhl.fx.master as master_mod
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.master import (
    MASTER_LOOKS,
    _apply_3band_mbc,
    _apply_master_look,
    master_bus,
    measure_true_peak_dbtp,
)


def _broadband_mix(duration_s: float = 4.0, seed: int = 7) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = (
        0.18 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 350.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 2500.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 8000.0 * t)
        + 0.02 * rng.standard_normal(n)
    ).astype(np.float32)
    right = (
        0.18 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 2800.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 9000.0 * t)
        + 0.02 * rng.standard_normal(n)
    ).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def test_sparse_clamped_32s_buffer_exits_early_instead_of_16_iters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 32s sparse buffer clamped at +54.0 dB exits after the clamped pass, not 16 passes."""
    n = 32 * SAMPLE_RATE
    sparse = np.zeros((2, n), dtype=np.float32)
    t_burst = np.arange(480, dtype=np.float32) / SAMPLE_RATE
    sparse[:, :480] = 1e-4 * np.sin(2.0 * np.pi * 440.0 * t_burst)
    buf = AudioBuffer(sparse)

    tp_calls = 0
    orig_tp = master_mod.measure_true_peak_dbtp

    def _spy_tp(*args: object, **kwargs: object) -> float:
        nonlocal tp_calls
        tp_calls += 1
        return orig_tp(*args, **kwargs)

    lufs_calls = 0
    orig_lufs = pyln.Meter.integrated_loudness

    def _spy_lufs(self: pyln.Meter, data: np.ndarray) -> float:
        nonlocal lufs_calls
        lufs_calls += 1
        return float(orig_lufs(self, data))

    monkeypatch.setattr(master_mod, "measure_true_peak_dbtp", _spy_tp)
    monkeypatch.setattr(pyln.Meter, "integrated_loudness", _spy_lufs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = master_bus(buf, target_lufs=-14.0, ceiling_dbtp=-1.0, max_iters=16)

    assert out.shape == (2, n)
    assert out.data.dtype == np.float32
    assert any(issubclass(w.category, UserWarning) for w in caught)
    # Initial measurement (up to 2 calls for sub-gate fallback) + at most 2 clamped passes
    assert lufs_calls <= 5, f"Expected early clamped exit, got {lufs_calls} LUFS calls"
    assert tp_calls == 1, f"Expected single post-loop true-peak check, got {tp_calls}"
    assert orig_tp(out) <= -1.0


def test_lower_gain_clamp_exits_early_and_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loud buffer targeting an unreachable quiet loudness exits immediately at -36.0 dB."""
    buf = _broadband_mix(duration_s=2.0)

    lufs_calls = 0
    orig_lufs = pyln.Meter.integrated_loudness

    def _spy_lufs(self: pyln.Meter, data: np.ndarray) -> float:
        nonlocal lufs_calls
        lufs_calls += 1
        return float(orig_lufs(self, data))

    monkeypatch.setattr(pyln.Meter, "integrated_loudness", _spy_lufs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = master_bus(buf, target_lufs=-60.0, ceiling_dbtp=-1.0, max_iters=16)

    assert any(issubclass(w.category, UserWarning) for w in caught)
    # Initial measurement + 1 clamped pass at -36.0 dB
    assert lufs_calls <= 3, f"Expected early lower-clamp exit, got {lufs_calls} LUFS calls"
    assert measure_true_peak_dbtp(out) <= -1.0


@pytest.mark.parametrize(
    ("target_lufs", "look_name"),
    [(-14.0, "warm_tape"), (-7.0, "loud")],
)
def test_measure_true_peak_runs_once_on_typical_mixes(
    monkeypatch: pytest.MonkeyPatch,
    target_lufs: float,
    look_name: str,
) -> None:
    """Typical mixes skip in-loop oversampling and run one 4x VHQ post-loop check."""
    buf = _broadband_mix(duration_s=3.0)
    calls: list[tuple[int, str]] = []
    orig_tp = master_mod.measure_true_peak_dbtp

    def _spy_tp(b: AudioBuffer, oversample: int = 4, quality: str = "VHQ") -> float:
        calls.append((oversample, quality))
        return orig_tp(b, oversample=oversample, quality=quality)

    monkeypatch.setattr(master_mod, "measure_true_peak_dbtp", _spy_tp)

    mastered = master_bus(buf, target_lufs=target_lufs, ceiling_dbtp=-1.0, look=look_name)
    assert calls == [(4, "VHQ")], f"Expected one 4x VHQ call, got {calls}"

    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
    assert abs(lufs - target_lufs) <= 0.15
    assert orig_tp(mastered) <= -1.0


def test_high_frequency_signal_respects_ceiling_and_tolerance() -> None:
    """Dense high-frequency content remains <= ceiling_dbtp and within tolerance_lufs."""
    n = 3 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    hf = (
        0.25 * np.sin(2.0 * np.pi * 14500.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 17200.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 19100.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([hf, -hf]))

    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    for target_lufs in (-10.0, -6.0):
        mastered = master_bus(buf, target_lufs=target_lufs, ceiling_dbtp=-1.0, tolerance_lufs=0.15)
        tp = measure_true_peak_dbtp(mastered, oversample=4, quality="VHQ")
        lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
        assert tp <= -1.0, f"target={target_lufs}: true peak {tp:.3f} exceeded -1.0 dBTP"
        assert abs(lufs - target_lufs) <= 0.15, f"target={target_lufs}: got {lufs:.3f} LUFS"


def test_post_loop_trim_triggers_at_most_one_corrective_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a post-loop trim breaks tolerance_lufs, at most one corrective pass restores LUFS."""
    buf = _broadband_mix(duration_s=3.0)
    orig_tp = master_mod.measure_true_peak_dbtp
    tp_calls: list[int] = []
    overshoot_injected = False

    def _simulated_overshoot_tp(b: AudioBuffer, oversample: int = 4, quality: str = "VHQ") -> float:
        nonlocal overshoot_injected
        tp_calls.append(oversample)
        if not overshoot_injected:
            overshoot_injected = True
            return -0.2  # Simulated +0.8 dB overshoot above -1.0 dBTP ceiling
        return orig_tp(b, oversample=oversample, quality=quality)

    monkeypatch.setattr(master_mod, "measure_true_peak_dbtp", _simulated_overshoot_tp)

    mastered = master_bus(buf, target_lufs=-12.0, ceiling_dbtp=-1.0, tolerance_lufs=0.15)
    assert len(tp_calls) <= 6, f"Expected bounded staged true-peak checks, got {tp_calls}"

    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
    assert abs(lufs - (-12.0)) <= 0.15, f"Corrective pass missed target: {lufs:.3f} LUFS"
    assert orig_tp(mastered) <= -1.0


def test_apply_3band_mbc_exact_identity_and_lr4_crossover_summing() -> None:
    """_apply_3band_mbc preserves exact identity at ratios=1.0 and cached causal LR4 unity magnitude."""
    buf = _broadband_mix(duration_s=1.0)

    # Exact identity when all ratios == 1.0
    ident = _apply_3band_mbc(buf.data, ratio_lo=1.0, ratio_mid=1.0, ratio_hi=1.0)
    assert ident.dtype == np.float32
    assert np.array_equal(ident, buf.data)

    # Cached stacked LR4 crossover decomposition sums with unity magnitude (allpass-compensated).
    x = buf.data.astype(np.float64)
    b_lo_raw = master_mod._lr4_lp(x, 200.0)
    rest = master_mod._lr4_hp(x, 200.0)
    b_mid = master_mod._lr4_lp(rest, 4000.0)
    b_hi = master_mod._lr4_hp(rest, 4000.0)
    b_lo = master_mod._lr4_allpass(b_lo_raw, 4000.0)
    summed = b_lo + b_mid + b_hi
    in_rms = float(np.sqrt(np.mean(x[:, SAMPLE_RATE // 4 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(summed[:, SAMPLE_RATE // 4 :] ** 2)))
    assert abs(20.0 * np.log10(out_rms / in_rms)) < 0.05

    # Short and non-multiple-of-16 buffer lengths remain finite and preserve shape
    for length in (32, 128, 513):
        short_data = buf.data[:, :length].copy()
        out = _apply_3band_mbc(short_data, ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5)
        assert out.shape == (2, length)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))


@pytest.mark.parametrize("look_name", sorted(MASTER_LOOKS))
def test_apply_master_look_invariants_and_determinism(look_name: str) -> None:
    """All MasterLook presets preserve canonical float32 buffer invariants and determinism."""
    buf = _broadband_mix(duration_s=1.5)
    look = MASTER_LOOKS[look_name]

    out1 = _apply_master_look(buf, look)
    out2 = _apply_master_look(buf, look)

    assert out1.shape == buf.shape
    assert out1.data.dtype == np.float32
    assert out1.data.flags["C_CONTIGUOUS"]
    assert out1.sample_rate == SAMPLE_RATE
    assert np.all(np.isfinite(out1.data))
    assert np.array_equal(out1.data, out2.data)
