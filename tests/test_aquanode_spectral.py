"""Unit tests for Aquanode 12-Plugin Spectral Suite and EcoSee bioacoustic analyzer."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from vibewhl.assembly import effect_catalog
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx import (
    CepstralMorph,
    EcoSee,
    EcoSeeResult,
    SpecDiff,
    SpectralCompare,
    SpectralCompress,
    SpectralEdit,
    SpectralEnhance,
    SpectralFilter,
    SpectralGate,
    SpectralLatency,
    SpectralLock,
    SpectralMorph,
    SpectralResolve,
    SpectralSmoothe,
    SpectralStereoize,
)


def _make_harmonic_buffer(f0_hz: float = 220.0, duration_s: float = 0.2) -> AudioBuffer:
    n = round(duration_s * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.0 * t)
    sig_l = (
        0.35
        * env
        * (
            np.sin(2.0 * math.pi * f0_hz * t)
            + 0.45 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
            + 0.25 * np.sin(2.0 * math.pi * 5.0 * f0_hz * t)
        )
    )
    sig_r = (
        0.35
        * env
        * (
            np.sin(2.0 * math.pi * (f0_hz + 1.5) * t)
            + 0.4 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
        )
    )
    return AudioBuffer(np.vstack([sig_l, sig_r]).astype(np.float32))


SPECTRAL_PROCESSORS = [
    SpectralCompare(mode="match", amount=0.6),
    SpectralCompare(mode="diff", amount=0.5),
    SpectralCompress(threshold_db=-20.0, ratio=4.0),
    SpectralEdit(tilt_db=3.0, bin_shift=2, low_cut_hz=80.0, high_cut_hz=12000.0),
    SpectralEnhance(amount=0.7),
    SpectralFilter(mode="brickwall_lp", cutoff_hz=3000.0),
    SpectralFilter(mode="comb", cutoff_hz=400.0),
    SpectralGate(threshold_db=-24.0),
    SpectralLatency(max_delay_frames=8),
    SpectralLock(position=0.3),
    SpectralMorph(morph=0.5),
    CepstralMorph(morph=0.6),
    SpectralSmoothe(time_smooth=0.6, freq_smooth_bins=5),
    SpectralResolve(sharpness=0.7),
    SpectralStereoize(width=0.8),
    SpecDiff(sensitivity=1.2),
]


@pytest.mark.parametrize(
    "processor",
    SPECTRAL_PROCESSORS,
    ids=[
        f"{type(p).__name__}_{getattr(p, 'mode', 'default')}"
        for p in SPECTRAL_PROCESSORS
    ],
)
def test_spectral_suite_contract_and_determinism(processor) -> None:
    buf = _make_harmonic_buffer(220.0, 0.15)
    out1 = processor(buf)
    out2 = processor.process(buf)

    assert isinstance(out1, AudioBuffer)
    assert out1.sample_rate == SAMPLE_RATE
    assert out1.data.dtype == np.float32
    assert out1.data.shape == buf.data.shape
    assert np.all(np.isfinite(out1.data))
    np.testing.assert_array_equal(out1.data, out2.data)

    empty = processor(AudioBuffer.silence(0))
    assert empty.num_samples == 0


def test_two_buffer_spectral_morph_and_compare() -> None:
    a = _make_harmonic_buffer(180.0, 0.15)
    b = _make_harmonic_buffer(520.0, 0.15)
    morphed = SpectralMorph(morph=0.5, phase_source="blend")(a, target=b)
    ceps = CepstralMorph(morph=0.6)(a, target=b)
    matched = SpectralCompare(mode="match", amount=0.8)(a, reference=b)

    for out in (morphed, ceps, matched):
        assert out.data.shape == a.data.shape
        assert np.all(np.isfinite(out.data))
        assert float(np.max(np.abs(out.data))) > 1e-4

    with pytest.raises(ParameterValidationError):
        SpectralFilter(mode="invalid_filter_mode")


def test_ecosee_bioacoustic_metrics() -> None:
    n = int(0.3 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)

    # Biophony-dominant signal (modulated 3.5-4.9 kHz bird-like chirps)
    bio_wave = (
        0.5
        * (0.5 + 0.5 * np.sin(2.0 * math.pi * 12.0 * t))
        * np.sin(
            2.0 * math.pi * 4200.0 * t + (700.0 / 6.0) * np.sin(2.0 * math.pi * 6.0 * t)
        )
    )
    bio_buf = AudioBuffer(np.vstack([bio_wave, bio_wave]).astype(np.float32))

    # Anthrophony-dominant signal (steady 1.3 kHz mechanical hum)
    anthro_wave = 0.5 * np.sin(2.0 * math.pi * 1300.0 * t)
    anthro_buf = AudioBuffer(np.vstack([anthro_wave, anthro_wave]).astype(np.float32))

    eco = EcoSee()
    bio_res = eco.analyze(bio_buf)
    anthro_res = eco(anthro_buf)

    assert isinstance(bio_res, EcoSeeResult)
    assert bio_res.ndsi > 0.5
    assert anthro_res.ndsi < -0.5
    assert bio_res.biophony_ratio > anthro_res.biophony_ratio
    assert anthro_res.anthrophony_ratio > bio_res.anthrophony_ratio
    assert bio_res.aci >= 0.0
    assert bio_res.adi >= 0.0
    assert 0.0 <= bio_res.spectral_entropy <= 1.0
    assert json.loads(json.dumps(bio_res.to_dict())) == bio_res.to_dict()

    empty_res = eco.analyze(AudioBuffer.silence(0))
    assert empty_res.aci == 0.0
    assert empty_res.ndsi == 0.0

    ec = effect_catalog()
    for name in (
        "SpectralMorph",
        "CepstralMorph",
        "SpectralLock",
        "SpecDiff",
        "EcoSee",
    ):
        assert name in ec
