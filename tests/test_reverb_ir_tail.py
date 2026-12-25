"""Unit tests for matrix-coupled 4-channel IR normalization and reverb tail preservation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.reverb import _load_ir_channels, convolve_reverb, generate_ir


def _hard_left_impulse(num_samples: int = 4096) -> AudioBuffer:
    data = np.zeros((2, num_samples), dtype=np.float32)
    data[0, 0] = 1.0
    return AudioBuffer(data)


def _short_burst(duration_sec: float = 0.50) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    env = np.exp(-t * 10.0).astype(np.float32)
    sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * env).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]))


def test_4ch_ir_pooled_normalization_preserves_20db_stereo_separation(
    tmp_path: Path,
) -> None:
    """Loading a 4-channel IR with -20 dB cross-feed preserves +20.00 dB wet L/R separation."""
    ir_len = 2048
    t = np.arange(ir_len, dtype=np.float32) / SAMPLE_RATE
    env = np.exp(-t * 25.0).astype(np.float32)
    rng = np.random.default_rng(1234)

    direct = rng.standard_normal(ir_len).astype(np.float32) * env
    direct /= float(np.sqrt(np.sum(direct.astype(np.float64) ** 2)))
    cross_gain = 10.0 ** (-20.0 / 20.0)  # -20.00 dB = 0.1

    # [LL, LR, RL, RR] with identical normalized envelope scaled by -20 dB on LR/RL
    ir_4ch = np.stack(
        [
            direct,
            direct * cross_gain,
            direct * cross_gain,
            direct,
        ],
        axis=1,
    ).astype(np.float32)

    ir_path = tmp_path / "true_stereo_20db.wav"
    sf.write(ir_path, ir_4ch, SAMPLE_RATE, subtype="FLOAT")

    out = convolve_reverb(
        _hard_left_impulse(ir_len * 2),
        ir_path=ir_path,
        mix=1.0,
        hp_hz=0.0,
        lp_hz=20000.0,
    )
    rms_l = float(np.sqrt(np.mean(out.data[0].astype(np.float64) ** 2)))
    rms_r = float(np.sqrt(np.mean(out.data[1].astype(np.float64) ** 2)))
    sep_db = 20.0 * np.log10(rms_l / rms_r)

    assert abs(sep_db - 20.0) <= 0.05, (
        f"Expected +20.00 dB (+/- 0.05 dB) wet L/R separation, got {sep_db:.3f} dB"
    )


def test_4ch_ir_wet_rms_matches_generated_true_stereo_calibration(
    tmp_path: Path,
) -> None:
    """Wet RMS level of a loaded 4-channel IR matches _generate_ir_cached(true_stereo=True) within +/- 0.5 dB."""
    gen_ir = generate_ir(
        "concert_hall", rt60_sec=1.2, pre_delay_ms=10.0, true_stereo=True
    )
    assert gen_ir.shape[0] == 4

    # Scale by an arbitrary factor before writing to WAV to verify normalization recovers identical level
    ir_path = tmp_path / "scaled_generated_4ch.wav"
    sf.write(ir_path, (gen_ir * 0.25).T, SAMPLE_RATE, subtype="FLOAT")

    src = _short_burst(0.50)
    out_gen = convolve_reverb(
        src,
        preset="concert_hall",
        rt60_sec=1.2,
        pre_delay_ms=10.0,
        mix=1.0,
        hp_hz=0.0,
        lp_hz=20000.0,
        true_stereo=True,
    )
    out_loaded = convolve_reverb(
        src,
        ir_path=ir_path,
        mix=1.0,
        hp_hz=0.0,
        lp_hz=20000.0,
    )

    rms_gen = float(np.sqrt(np.mean(out_gen.data.astype(np.float64) ** 2)))
    rms_loaded = float(np.sqrt(np.mean(out_loaded.data.astype(np.float64) ** 2)))
    diff_db = 20.0 * np.log10(rms_loaded / rms_gen)

    assert abs(diff_db) <= 0.5, (
        f"Loaded 4ch IR RMS differed from generated true_stereo IR by {diff_db:.3f} dB"
    )


def test_4ch_zero_and_near_zero_ir_do_not_produce_nan_or_inf(tmp_path: Path) -> None:
    """Zero-energy and near-zero 4-channel IRs (norm <= 1e-12) produce finite output without div-by-zero."""
    for label, amp in [("zero", 0.0), ("tiny", 1e-15)]:
        ir_data = np.full((256, 4), amp, dtype=np.float32)
        ir_path = tmp_path / f"ir_{label}.wav"
        sf.write(ir_path, ir_data, SAMPLE_RATE, subtype="FLOAT")

        loaded = _load_ir_channels(ir_path)
        assert loaded.shape == (4, 256)
        assert np.all(np.isfinite(loaded))

        out = convolve_reverb(
            _short_burst(0.10),
            ir_path=ir_path,
            mix=1.0,
            hp_hz=0.0,
            lp_hz=20000.0,
        )
        assert np.all(np.isfinite(out.data))
        assert float(np.max(np.abs(out.data))) <= 1e-10


def test_2ch_and_mono_ir_normalization_unchanged(tmp_path: Path) -> None:
    """2-channel and mono-duplicated IRs retain per-channel unit L2 normalization."""
    rng = np.random.default_rng(99)
    ch0 = rng.standard_normal(512).astype(np.float32) * 0.8
    ch1 = rng.standard_normal(512).astype(np.float32) * 0.2
    path_2ch = tmp_path / "stereo_2ch.wav"
    sf.write(path_2ch, np.stack([ch0, ch1], axis=1), SAMPLE_RATE, subtype="FLOAT")

    loaded_2ch = _load_ir_channels(path_2ch)
    assert loaded_2ch.shape == (2, 512)
    for ch in range(2):
        norm = float(np.sqrt(np.sum(loaded_2ch[ch].astype(np.float64) ** 2)))
        assert abs(norm - 1.0) < 1e-5

    path_mono = tmp_path / "mono_1ch.wav"
    sf.write(path_mono, ch0, SAMPLE_RATE, subtype="FLOAT")
    loaded_mono = _load_ir_channels(path_mono)
    assert loaded_mono.shape == (2, 512)
    assert np.allclose(loaded_mono[0], loaded_mono[1])
    assert (
        abs(float(np.sqrt(np.sum(loaded_mono[0].astype(np.float64) ** 2))) - 1.0) < 1e-5
    )


def test_preserve_tail_returns_full_convolution_length_and_zero_lost_energy() -> None:
    """preserve_tail=True on a 0.50 s buffer returns n + m - 1 samples with full decay energy."""
    n = round(0.50 * SAMPLE_RATE)
    # Impulse at t = 0.45 s (near end of a 0.50 s phrase)
    hit = np.zeros((2, n), dtype=np.float32)
    hit[:, round(0.45 * SAMPLE_RATE)] = 1.0
    buf = AudioBuffer(hit)

    ir = generate_ir("concert_hall", rt60_sec=2.0, true_stereo=True)
    m = ir.shape[1]

    out_full = convolve_reverb(
        buf,
        preset="concert_hall",
        rt60_sec=2.0,
        mix=1.0,
        hp_hz=0.0,
        lp_hz=20000.0,
        preserve_tail=True,
    )
    out_trunc = convolve_reverb(
        buf,
        preset="concert_hall",
        rt60_sec=2.0,
        mix=1.0,
        hp_hz=0.0,
        lp_hz=20000.0,
    )

    assert out_trunc.num_samples == n
    assert out_full.num_samples == n + m - 1
    assert np.all(np.isfinite(out_full.data))
    # First n - fade_n samples match the truncated version; truncated version fades cleanly to 0.0
    fade_n = round(15.0 * 0.001 * SAMPLE_RATE)
    assert np.allclose(
        out_full.data[:, : n - fade_n], out_trunc.data[:, : n - fade_n], atol=1e-6
    )
    assert float(np.max(np.abs(out_trunc.data[:, -1]))) == 0.0
    # Tail beyond n retains > 90% of decay energy that truncation discarded
    tail_energy = float(np.sum(out_full.data[:, n:].astype(np.float64) ** 2))
    total_energy = float(np.sum(out_full.data.astype(np.float64) ** 2))
    assert tail_energy / total_energy > 0.90

    # Dry signal is zero-padded beyond n when dry > 0 and wet == 0
    out_dry_only = convolve_reverb(
        buf,
        preset="concert_hall",
        rt60_sec=2.0,
        mix=0.0,
        preserve_tail=True,
    )
    assert out_dry_only.num_samples == n + m - 1
    assert np.array_equal(out_dry_only.data[:, :n], buf.data)
    assert float(np.max(np.abs(out_dry_only.data[:, n:]))) == 0.0


def test_bounded_tail_sec_extends_length_and_applies_smooth_cosine_fadeout() -> None:
    """tail_sec=1.0 returns n + 48000 samples with a smooth cosine fade-out to 0.0 at final sample."""
    buf = _short_burst(0.50)
    n = buf.num_samples

    out_bounded = convolve_reverb(
        buf,
        preset="concert_hall",
        tail_sec=1.0,
        mix=1.0,
        hp_hz=250.0,
        lp_hz=7500.0,
    )
    assert out_bounded.num_samples == n + SAMPLE_RATE
    assert np.all(np.isfinite(out_bounded.data))
    # Final sample must reach exact 0.0
    assert float(np.max(np.abs(out_bounded.data[:, -1]))) == 0.0
    # Smooth decay into 0.0: last 2 ms RMS is much lower than the 20 ms window before fade-out
    pre_fade_rms = float(
        np.sqrt(np.mean(out_bounded.data[:, -2000:-800].astype(np.float64) ** 2))
    )
    end_rms = float(np.sqrt(np.mean(out_bounded.data[:, -96:].astype(np.float64) ** 2)))
    assert pre_fade_rms > 1e-4
    assert end_rms < pre_fade_rms * 0.25

    # tail_sec larger than IR length caps at n + m - 1 without truncating
    ir = generate_ir("tight_room", true_stereo=True)
    m = ir.shape[1]
    out_capped = convolve_reverb(buf, preset="tight_room", tail_sec=10.0, mix=1.0)
    out_full = convolve_reverb(buf, preset="tight_room", preserve_tail=True, mix=1.0)
    assert out_capped.num_samples == n + m - 1
    assert np.allclose(out_capped.data, out_full.data, atol=1e-6)

    # tail_sec=0.0 preserves input length n
    out_zero = convolve_reverb(buf, preset="concert_hall", tail_sec=0.0)
    assert out_zero.num_samples == n


def test_negative_or_non_finite_tail_sec_raises_value_error() -> None:
    """Negative or non-finite tail_sec raises ValueError in convolve_reverb and FXChain."""
    buf = _short_burst(0.10)
    for bad in (-0.1, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="tail_sec"):
            convolve_reverb(buf, preset="tight_room", tail_sec=bad)
        with pytest.raises(ValueError, match="tail_sec"):
            FXChain().convolution_reverb(preset="tight_room", tail_sec=bad)

    # Even on an empty buffer, negative tail_sec must raise ValueError
    with pytest.raises(ValueError, match="tail_sec"):
        convolve_reverb(AudioBuffer.silence(0), preset="tight_room", tail_sec=-0.5)


def test_fxchain_convolution_reverb_forwards_preserve_tail_and_tail_sec() -> None:
    """FXChain.convolution_reverb forwards preserve_tail and tail_sec while keeping fixed-length default."""
    buf = _short_burst(0.25)
    n = buf.num_samples
    ir = generate_ir("tight_room", true_stereo=True)
    m = ir.shape[1]

    out_default = (
        FXChain().convolution_reverb(preset="tight_room", mix=0.5 / 1.5).process(buf)
    )
    assert out_default.num_samples == n

    out_full = (
        FXChain()
        .convolution_reverb(preset="tight_room", mix=0.5 / 1.5, preserve_tail=True)
        .process(buf)
    )
    assert out_full.num_samples == n + m - 1

    out_bounded = (
        FXChain()
        .convolution_reverb(preset="concert_hall", mix=0.5 / 1.5, tail_sec=0.5)
        .process(buf)
    )
    assert out_bounded.num_samples == n + SAMPLE_RATE // 2
    assert float(np.max(np.abs(out_bounded.data[:, -1]))) == 0.0


@pytest.mark.parametrize(
    ("fx_cls", "kwargs"),
    [
        ("AmboFX", {"mix": 1.0, "decay_s": 1.5}),
        ("FrescoFX", {"mix": 1.0, "decay_s": 1.5}),
        ("HeavyverbFX", {"mix": 1.0, "decay_s": 1.8}),
        ("LightverbFX", {"mix": 1.0, "decay_s": 1.2}),
        ("OrchidFX", {"mix": 1.0, "decay_s": 1.5}),
        (
            "LoopdelayFX",
            {"mix": 1.0, "delay_l_ms": 120.0, "delay_r_ms": 180.0, "feedback": 0.6},
        ),
    ],
)
def test_downspout_reverbs_and_loopdelay_tail_extension_and_default_fadeout(
    fx_cls: str, kwargs: dict[str, float]
) -> None:
    """Downspout reverbs & LoopdelayFX support default wet fade-out, preserve_tail, and tail_sec."""
    import vibewhl.fx.downspout_space_time as dst

    cls = getattr(dst, fx_cls)
    n = round(0.40 * SAMPLE_RATE)
    hit = np.zeros((2, n), dtype=np.float32)
    hit[:, round(0.32 * SAMPLE_RATE)] = 0.8
    buf = AudioBuffer(hit)

    # 1. Default fixed-length call fades wet signal smoothly to 0.0 at final sample
    out_def = cls(**kwargs).process(buf)
    assert out_def.num_samples == n
    assert np.all(np.isfinite(out_def.data))
    assert float(np.max(np.abs(out_def.data[:, -1]))) == 0.0

    # 2. preserve_tail=True extends output beyond n with audible tail energy
    out_full = cls(**kwargs, preserve_tail=True).process(buf)
    assert out_full.num_samples > n
    assert np.all(np.isfinite(out_full.data))
    assert float(np.max(np.abs(out_full.data[:, n:]))) > 1e-4

    # 3. Explicit tail_sec=0.5 extends by ~0.5 s and fades to 0.0
    out_half = cls(**kwargs, tail_sec=0.5).process(buf)
    assert out_half.num_samples == n + round(0.5 * SAMPLE_RATE)
    assert float(np.max(np.abs(out_half.data[:, -1]))) == 0.0

    # 4. tail_sec=0.0 keeps length n
    out_zero = cls(**kwargs, tail_sec=0.0).process(buf)
    assert out_zero.num_samples == n

    # 5. Negative or non-finite tail_sec raises ValueError
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tail_sec"):
            cls(**kwargs, tail_sec=bad)
