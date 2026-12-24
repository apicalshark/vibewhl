"""Tests for FXChain noise_gate, limiter, clipper, and multiband_compressor stages."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import SAMPLE_RATE, AudioBuffer, FXChain, measure_true_peak_dbtp
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.fx.effects import MultibandBand, lomm, multiband_compressor, soft_clipper


def _band_rms_db(x: np.ndarray, f_lo: float, f_hi: float) -> float:
    win = np.hanning(len(x))
    spec = np.fft.rfft(x.astype(np.float64) * win)
    freqs = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    rms = float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2)))
    return 20.0 * float(np.log10(max(rms, 1e-12)))


def test_fxchain_noise_gate_attenuates_quiet_floor_and_passes_loud_transients() -> None:
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Quiet background hum (-46 dBFS ~= 0.005) with a loud burst (-6 dBFS ~= 0.5) in [0.5s, 1.0s]
    sig = 0.005 * np.sin(2.0 * np.pi * 220.0 * t)
    s0, s1 = int(0.5 * SAMPLE_RATE), int(1.0 * SAMPLE_RATE)
    sig[s0:s1] = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[s0:s1])
    buf = AudioBuffer(np.vstack([sig, sig]))

    chain = FXChain().noise_gate(
        threshold_db=-24.0, ratio=10.0, attack_ms=1.0, release_ms=40.0
    )
    out = chain.process(buf)

    assert out.shape == buf.shape
    assert out.data.dtype == np.float32
    assert out.sample_rate == SAMPLE_RATE

    # Quiet tail (1.4s..1.9s) must be strongly attenuated while loud burst middle (0.6s..0.9s) passes intact
    quiet_in = float(
        np.sqrt(
            np.mean(buf.data[:, int(1.4 * SAMPLE_RATE) : int(1.9 * SAMPLE_RATE)] ** 2)
        )
    )
    quiet_out = float(
        np.sqrt(
            np.mean(out.data[:, int(1.4 * SAMPLE_RATE) : int(1.9 * SAMPLE_RATE)] ** 2)
        )
    )
    loud_in = float(
        np.sqrt(
            np.mean(buf.data[:, int(0.6 * SAMPLE_RATE) : int(0.9 * SAMPLE_RATE)] ** 2)
        )
    )
    loud_out = float(
        np.sqrt(
            np.mean(out.data[:, int(0.6 * SAMPLE_RATE) : int(0.9 * SAMPLE_RATE)] ** 2)
        )
    )

    assert 20.0 * np.log10(max(quiet_out, 1e-12) / quiet_in) < -12.0
    assert abs(20.0 * np.log10(loud_out / loud_in)) < 0.5

    # FXStage bypass, mix, and parameter inspection/mutation
    slot = chain.get_stage("noise_gate")
    assert slot.get_param("threshold_db") == pytest.approx(-24.0)
    assert slot.get_param("threshold") == pytest.approx(-24.0)
    slot.set_enabled(False)
    assert np.array_equal(chain.process(buf).data, buf.data)
    slot.set_enabled(True).set_mix(0.0)
    assert np.array_equal(chain.process(buf).data, buf.data)
    slot.set_mix(1.0).set_param("threshold_db", -12.0)
    assert slot.get_param("threshold_db") == pytest.approx(-12.0)


def test_fxchain_limiter_enforces_true_peak_ceiling_on_dense_stereo() -> None:
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Dense hot stereo mix with percussive transients well above 0 dBFS
    fade = np.minimum(1.0, np.arange(n, dtype=np.float32) / 480.0)
    left = fade * (
        0.8 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.6 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
        + 0.5 * np.sin(2.0 * np.pi * 2500.0 * t + 0.7)
    )
    right = fade * (
        0.8 * np.sin(2.0 * np.pi * 110.0 * t + 0.2)
        + 0.6 * np.sin(2.0 * np.pi * 550.0 * t + 1.1)
        + 0.5 * np.sin(2.0 * np.pi * 3200.0 * t + 0.4)
    )
    for beat_s in (0.4, 0.9, 1.4):
        idx = int(beat_s * SAMPLE_RATE)
        env = np.exp(-np.arange(2400, dtype=np.float32) / 300.0)
        pulse = (
            0.9
            * env
            * np.sin(
                2.0 * np.pi * 90.0 * np.arange(2400, dtype=np.float32) / SAMPLE_RATE
            )
        )
        left[idx : idx + 2400] += pulse
        right[idx : idx + 2400] += pulse

    buf = AudioBuffer(np.vstack([left, right]))
    assert measure_true_peak_dbtp(buf) > 5.0

    chain = FXChain().limiter(
        ceiling_db=-1.0, release_ms=80.0, lookahead_ms=5.0, true_peak=True
    )
    out = chain.process(buf)
    out_sample_peak = (
        FXChain()
        .limiter(ceiling_db=-1.0, release_ms=80.0, lookahead_ms=5.0, true_peak=False)
        .process(buf)
    )

    assert out.shape == buf.shape
    assert out.data.dtype == np.float32
    assert out.sample_rate == SAMPLE_RATE
    sample_peak_dbfs = 20.0 * float(
        np.log10(max(float(np.max(np.abs(out.data))), 1e-12))
    )
    tp = measure_true_peak_dbtp(out, oversample=4, quality="VHQ")
    tp_no_isp = measure_true_peak_dbtp(out_sample_peak, oversample=4, quality="VHQ")
    assert sample_peak_dbfs <= -1.0, (
        f"Expected sample peak <= -1.0 dBFS, got {sample_peak_dbfs:.3f}"
    )
    assert tp <= -0.99, (
        f"Expected true peak <= -1.0 dBTP (within FIR tol), got {tp:.3f} dBTP"
    )
    assert tp <= tp_no_isp

    slot = chain.get_stage("limiter")
    assert slot.get_param("ceiling_db") == pytest.approx(-1.0)
    assert slot.get_param("ceiling") == pytest.approx(-1.0)
    slot.set_enabled(False)
    assert np.array_equal(chain.process(buf).data, buf.data)


def test_fxchain_clipper_bounds_peaks_and_oversampling_reduces_aliasing() -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # High-frequency driven sine: 7 kHz * 3rd harmonic = 21 kHz, 5th harmonic = 35 kHz (aliases to 13 kHz)
    # 7th harmonic = 49 kHz (aliases to 1 kHz)
    f0 = 7000.0
    sig = 1.8 * np.sin(2.0 * np.pi * f0 * t)
    buf = AudioBuffer(np.vstack([sig, sig]))

    out_os1 = (
        FXChain().clipper(ceiling_db=-1.0, drive_db=6.0, oversample=1).process(buf)
    )
    out_os2 = (
        FXChain().clipper(ceiling_db=-1.0, drive_db=6.0, oversample=2).process(buf)
    )
    out_os4 = (
        FXChain().clipper(ceiling_db=-1.0, drive_db=6.0, oversample=4).process(buf)
    )

    ceil_lin = float(10.0 ** (-1.0 / 20.0))
    assert float(np.max(np.abs(out_os1.data))) <= ceil_lin + 1e-5
    for out in (out_os1, out_os2, out_os4):
        assert out.shape == buf.shape
        assert out.data.dtype == np.float32
        assert out.sample_rate == SAMPLE_RATE
        # Heavily driven (~3.6 peak) input is smoothly bounded near ceiling (allowing bandlimited Gibbs ringing)
        assert float(np.max(np.abs(out.data))) <= 1.05

    # Measure aliased energy in the 500 Hz..6000 Hz region (no harmonics of 7 kHz belong there)
    # Trim edges to avoid resampling filter transient
    s0, s1 = 4096, n - 4096
    alias_os1 = _band_rms_db(out_os1.data[0, s0:s1], 500.0, 6000.0)
    alias_os2 = _band_rms_db(out_os2.data[0, s0:s1], 500.0, 6000.0)
    alias_os4 = _band_rms_db(out_os4.data[0, s0:s1], 500.0, 6000.0)

    assert alias_os2 < alias_os1 - 10.0, (
        f"2x OS alias={alias_os2:.1f} dB vs 1x={alias_os1:.1f} dB"
    )
    assert alias_os4 < alias_os2 - 6.0, (
        f"4x OS alias={alias_os4:.1f} dB vs 2x={alias_os2:.1f} dB"
    )

    # Dry mix=0.0 passthrough and invalid oversample validation
    dry = soft_clipper(buf, ceiling_db=-3.0, drive_db=12.0, oversample=2, mix=0.0)
    assert np.array_equal(dry.data, buf.data)

    with pytest.raises(ValueError, match="oversample"):
        soft_clipper(buf, oversample=3)
    with pytest.raises(ValueError, match="oversample"):
        FXChain().clipper(oversample=16)
    with pytest.raises(ValueError, match="oversample"):
        soft_clipper(buf, oversample=True)  # type: ignore[arg-type]
    # 8x oversampling is now supported via validate_oversample
    out_os8 = (
        FXChain().clipper(ceiling_db=-1.0, drive_db=6.0, oversample=8).process(buf)
    )
    assert out_os8.shape == buf.shape
    assert np.all(np.isfinite(out_os8.data))


@pytest.mark.parametrize(
    "crossovers",
    [
        (250.0,),
        (200.0, 4000.0),
        (120.0, 800.0, 4500.0),
    ],
)
def test_multiband_compressor_identity_when_ratios_one_and_zero_makeup(
    crossovers: tuple[float, ...],
) -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = (
        0.35 * np.sin(2.0 * np.pi * 70.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 500.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 2200.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 9000.0 * t)
    )
    right = (
        0.3 * np.sin(2.0 * np.pi * 90.0 * t + 0.5)
        + 0.25 * np.sin(2.0 * np.pi * 650.0 * t + 0.2)
        + 0.2 * np.sin(2.0 * np.pi * 3000.0 * t + 0.8)
        + 0.15 * np.sin(2.0 * np.pi * 10500.0 * t + 0.1)
    )
    buf = AudioBuffer(np.vstack([left, right]))

    chain = FXChain().multiband_compressor(
        crossover_hz=crossovers,
        ratio=1.0,
        makeup_db=0.0,
    )
    out = chain.process(buf)

    assert out.shape == buf.shape
    assert out.data.dtype == np.float32
    assert out.sample_rate == SAMPLE_RATE
    assert np.allclose(out.data, buf.data, atol=1e-5)


def test_multiband_compressor_band_isolation_makeup_and_bypass() -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Three well-separated tones: 65 Hz (sub), 800 Hz (mid), 7500 Hz (high)
    sig = (
        0.5 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 800.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 7500.0 * t)
    )
    buf = AudioBuffer(np.vstack([sig, sig]))

    # Compress only sub-bass below 140 Hz, boost mid makeup by +3 dB, leave highs untouched
    chain = FXChain().multiband_compressor(
        crossover_hz=(140.0, 2800.0),
        bands=[
            MultibandBand(
                threshold_db=-24.0,
                ratio=8.0,
                attack_ms=5.0,
                release_ms=60.0,
                makeup_db=0.0,
            ),
            MultibandBand(
                threshold_db=-6.0,
                ratio=1.0,
                attack_ms=10.0,
                release_ms=80.0,
                makeup_db=3.0,
            ),
            MultibandBand(
                threshold_db=-24.0,
                ratio=8.0,
                attack_ms=5.0,
                release_ms=60.0,
                bypass=True,
            ),
        ],
    )
    out = chain.process(buf)

    s0, s1 = int(0.2 * SAMPLE_RATE), int(0.8 * SAMPLE_RATE)
    sub_in = _band_rms_db(buf.data[0, s0:s1], 40.0, 100.0)
    sub_out = _band_rms_db(out.data[0, s0:s1], 40.0, 100.0)
    mid_in = _band_rms_db(buf.data[0, s0:s1], 600.0, 1000.0)
    mid_out = _band_rms_db(out.data[0, s0:s1], 600.0, 1000.0)
    hi_in = _band_rms_db(buf.data[0, s0:s1], 6500.0, 8500.0)
    hi_out = _band_rms_db(out.data[0, s0:s1], 6500.0, 8500.0)

    # Sub compressed significantly (> 6 dB reduction)
    assert sub_out - sub_in < -6.0
    # Mid boosted by ~+3 dB
    assert abs((mid_out - mid_in) - 3.0) < 0.35
    # High band bypassed -> completely unaffected (< 0.1 dB change)
    assert abs(hi_out - hi_in) < 0.1


def test_multiband_compressor_validates_crossovers_and_band_configs() -> None:
    buf = AudioBuffer.silence(1024)

    # Wrong number of crossovers (0 or 4)
    with pytest.raises(ValueError, match="2 to 4 bands"):
        multiband_compressor(buf, crossover_hz=())
    with pytest.raises(ValueError, match="2 to 4 bands"):
        multiband_compressor(buf, crossover_hz=(100.0, 500.0, 2000.0, 8000.0))

    # Non-increasing or duplicate crossovers
    with pytest.raises(ValueError, match="strictly increasing"):
        multiband_compressor(buf, crossover_hz=(1000.0, 500.0))
    with pytest.raises(ValueError, match="strictly increasing"):
        FXChain().multiband_compressor(crossover_hz=(500.0, 500.0))

    # Out of Nyquist bounds
    with pytest.raises(ValueError, match="strictly within"):
        multiband_compressor(buf, crossover_hz=(0.0, 2000.0))
    with pytest.raises(ValueError, match="strictly within"):
        multiband_compressor(buf, crossover_hz=(200.0, 24000.0))

    # Mismatched band / sequence lengths
    with pytest.raises(ValueError, match="expected 3 bands"):
        multiband_compressor(
            buf, crossover_hz=(200.0, 4000.0), bands=[MultibandBand(), MultibandBand()]
        )
    with pytest.raises(ValueError, match="must have 3 values"):
        multiband_compressor(buf, crossover_hz=(200.0, 4000.0), ratio=(2.0, 3.0))

    # Invalid per-band numeric values & unknown dict keys
    with pytest.raises(ValueError, match="ratio must be >= 1.0"):
        multiband_compressor(buf, crossover_hz=(200.0,), ratio=(0.5, 2.0))
    with pytest.raises(ValueError, match="attack_ms must be > 0"):
        multiband_compressor(buf, crossover_hz=(200.0,), attack_ms=(0.0, 10.0))
    with pytest.raises(ValueError, match="release_ms must be > 0"):
        multiband_compressor(buf, crossover_hz=(200.0,), release_ms=(-5.0, 50.0))
    with pytest.raises(ValueError, match="unknown keys"):
        multiband_compressor(buf, crossover_hz=(200.0,), bands=[{"bogus": 1.0}, {}])


def test_zero_length_buffers_and_drum_bus_chain_and_backward_compat() -> None:
    empty = AudioBuffer.silence(0)
    chain = (
        FXChain()
        .noise_gate(threshold_db=-35.0)
        .multiband_compressor(crossover_hz=(150.0, 3000.0), ratio=(3.0, 2.0, 2.5))
        .clipper(ceiling_db=-1.0, drive_db=2.0, oversample=2)
        .limiter(ceiling_db=-1.0, true_peak=True)
    )
    empty_out = chain.process(empty)
    assert empty_out.shape == (2, 0)
    assert empty_out.data.dtype == np.float32
    assert empty_out.sample_rate == SAMPLE_RATE

    # Standalone zero-length checks
    assert soft_clipper(empty).shape == (2, 0)
    assert multiband_compressor(empty).shape == (2, 0)

    # Backward compatibility of lomm() and trance_gate()
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    buf = AudioBuffer(np.vstack([tone, tone]))
    assert lomm(buf, depth=0.5).shape == buf.shape
    assert FXChain().trance_gate(bpm=128.0, note="16n").process(buf).shape == buf.shape

    # Effect catalog exposes all 4 new stages
    cat = effect_catalog()
    for stage_name in ("noise_gate", "limiter", "clipper", "multiband_compressor"):
        assert stage_name in cat
        assert cat[stage_name]["category"] == "dynamics"
