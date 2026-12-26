"""Regression tests for shared oversampling and DC-block rollout (Wave 3 #4)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import dc_block
from vibewhl.fx.downspout_dynamics_mix import TreatmentFX
from vibewhl.fx.downspout_filters_spectral import BassopsFX, InfraFX, LadderFX
from vibewhl.fx.downspout_space_time import DamianoFX, LoopdelayFX
from vibewhl.fx.swtd_fx_dynamics_drive import BlutdruckFX
from vibewhl.fx.swtd_fx_space_color import (
    BandsalatFX,
    GlanzstueckFX,
    SchlafwagenFX,
    TiefgarageFX,
)


def _sine_buf(
    freq_hz: float, duration_s: float = 0.5, amp_db: float = -3.0
) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    amp = 10.0 ** (amp_db / 20.0)
    x = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([x, x], axis=0))


def _max_non_harmonic_alias_dbc(
    signal: np.ndarray,
    fundamental_hz: float,
    sr: int = SAMPLE_RATE,
    min_freq_hz: float = 60.0,
) -> float:
    """Measure peak non-harmonic energy (aliasing) relative to fundamental in dBc."""
    # Trim 50% start and 10% end to ensure delay feedback / filter startup has settled
    n = signal.shape[-1]
    start = max(64, n // 2)
    end = n - max(64, n // 10)
    seg = signal[0, start:end].astype(np.float64)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / float(sr))

    # Fundamental peak within +/- 40 Hz
    fund_mask = np.abs(freqs - fundamental_hz) <= 40.0
    fund_mag = float(np.max(spec[fund_mask]))
    assert fund_mag > 1e-6, "Fundamental tone missing from spectrum"

    # Mask out DC / intentional sub-bass and true harmonics k*f0 < Nyquist
    keep = freqs >= min_freq_hz
    k = 1
    while k * fundamental_hz < 0.5 * sr:
        keep &= np.abs(freqs - k * fundamental_hz) > 60.0
        k += 1

    alias_mag = float(np.max(spec[keep])) if np.any(keep) else 0.0
    return float(20.0 * np.log10(max(alias_mag, 1e-12) / fund_mag))


@pytest.mark.parametrize(
    ("name", "fx_factory", "min_freq_hz"),
    [
        (
            "BlutdruckFX",
            lambda: BlutdruckFX(input_db=18.0, grit=0.9, mix=1.0, oversample=4),
            60.0,
        ),
        (
            "SchlafwagenFX",
            lambda: SchlafwagenFX(peak=0.2, tube=0.9, mix=1.0, oversample=4),
            60.0,
        ),
        (
            "BandsalatFX",
            lambda: BandsalatFX(
                wow=0.0,
                flutter=0.0,
                dropouts=0.0,
                hiss=0.0,
                age=0.0,
                crunch=0.9,
                mix=1.0,
            ),
            60.0,
        ),
        (
            "TiefgarageFX",
            lambda: TiefgarageFX(sub=0.8, drive=0.9, mix=1.0),
            600.0,
        ),
        (
            "GlanzstueckFX",
            lambda: GlanzstueckFX(
                shine=0.8, warmth=0.8, oddeven=0.7, mix=1.0, oversample=4
            ),
            60.0,
        ),
        (
            "LadderFX",
            lambda: LadderFX(
                cutoff_hz=18000.0, resonance=0.0, drive=0.9, mix=1.0, oversample=4
            ),
            60.0,
        ),
        (
            "TreatmentFX",
            lambda: TreatmentFX(
                hp_hz=20.0,
                lp_hz=18000.0,
                wow_depth_ms=0.0,
                saturation=0.9,
                noise_level=0.0,
                mix=1.0,
                oversample=4,
            ),
            60.0,
        ),
        (
            "BassopsFX",
            lambda: BassopsFX(
                crossover_hz=500.0, sub_gain_db=12.0, tightness=0.9, mix=1.0
            ),
            60.0,
        ),
        (
            "InfraFX",
            lambda: InfraFX(amount=0.8, cutoff_hz=300.0, drive=4.0, mix=1.0),
            600.0,
        ),
        (
            "LoopdelayFX",
            lambda: LoopdelayFX(
                delay_l_ms=10.0,
                delay_r_ms=10.0,
                feedback=0.25,
                lp_hz=18000.0,
                drive=4.0,
                mix=1.0,
                oversample=4,
            ),
            60.0,
        ),
        (
            "DamianoFX",
            lambda: DamianoFX(
                delay_ms=10.0, spread=0.0, feedback=0.25, warmth=0.9, mix=1.0
            ),
            60.0,
        ),
    ],
)
def test_oversampled_fx_aliasing_below_minus_70_dbc(
    name: str, fx_factory, min_freq_hz: float
) -> None:
    buf = _sine_buf(5000.0, duration_s=0.6, amp_db=-3.0)
    fx = fx_factory()
    out = fx.process(buf)
    assert out.data.dtype == np.float32
    assert np.all(np.isfinite(out.data))
    alias_dbc = _max_non_harmonic_alias_dbc(out.data, 5000.0, min_freq_hz=min_freq_hz)
    assert alias_dbc < -70.0, f"{name} aliasing {alias_dbc:.1f} dBc >= -70 dBc"


@pytest.mark.parametrize(
    ("name", "fx_factory"),
    [
        ("BlutdruckFX", lambda: BlutdruckFX(input_db=18.0, grit=0.9, mix=1.0)),
        ("SchlafwagenFX", lambda: SchlafwagenFX(peak=0.3, tube=0.9, mix=1.0)),
    ],
)
def test_asymmetric_fx_dc_offset_silence_and_signal(name: str, fx_factory) -> None:
    fx = fx_factory()
    n = int(0.5 * SAMPLE_RATE)

    # Silence DC must stay below -100 dBFS (1e-5)
    silence = AudioBuffer(np.zeros((2, n), dtype=np.float32))
    out_sil = fx.process(silence)
    sil_dc = float(np.max(np.abs(np.mean(out_sil.data, axis=1))))
    sil_dc_db = 20.0 * np.log10(max(sil_dc, 1e-12))
    assert sil_dc_db < -100.0, f"{name} silence DC {sil_dc_db:.1f} dBFS >= -100 dBFS"

    # Driven 200 Hz signal steady-state DC (second half) must stay below -60 dBFS
    sig = _sine_buf(200.0, duration_s=0.6, amp_db=-3.0)
    out_sig = fx.process(sig)
    steady = out_sig.data[:, out_sig.data.shape[1] // 2 :]
    sig_dc = float(np.max(np.abs(np.mean(steady, axis=1))))
    sig_dc_db = 20.0 * np.log10(max(sig_dc, 1e-12))
    assert sig_dc_db < -60.0, f"{name} signal DC {sig_dc_db:.1f} dBFS >= -60 dBFS"


@pytest.mark.parametrize(
    ("name", "fx_factory"),
    [
        ("BlutdruckFX", lambda: BlutdruckFX(input_db=6.0, grit=0.5, mix=0.5)),
        ("SchlafwagenFX", lambda: SchlafwagenFX(peak=0.2, tube=0.5, mix=0.5)),
    ],
)
def test_post_blend_dc_block_preserves_20hz_parallel_gain(
    name: str, fx_factory
) -> None:
    """Post-blend dc_block avoids phase cancellation at 20 Hz when mix=0.5."""
    sig = _sine_buf(20.0, duration_s=1.0, amp_db=-12.0)
    out = fx_factory().process(sig)
    steady_in = sig.data[0, SAMPLE_RATE // 2 :]
    steady_out = out.data[0, SAMPLE_RATE // 2 :]
    in_rms = float(np.sqrt(np.mean(steady_in**2)))
    out_rms = float(np.sqrt(np.mean(steady_out**2)))
    ratio_db = 20.0 * np.log10(max(out_rms, 1e-12) / max(in_rms, 1e-12))
    # 10 Hz 1-pole HP at 20 Hz has ~-1 dB attenuation; parallel mix shouldn't null it
    assert ratio_db > -6.0, f"{name} 20 Hz mix=0.5 dropped by {ratio_db:.2f} dB"


def test_shared_dc_block_helper() -> None:
    n = SAMPLE_RATE
    x = np.full((2, n), 0.25, dtype=np.float32)
    y = dc_block(x, sample_rate=SAMPLE_RATE)
    assert y.dtype == np.float32
    assert y.shape == x.shape
    # Second half should have DC strongly attenuated (< -60 dBFS)
    tail_dc = float(np.max(np.abs(np.mean(y[:, n // 2 :], axis=1))))
    assert tail_dc < 1e-3
