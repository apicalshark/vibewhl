"""Tests for Wave 3C (#15): linear-phase EQ and reference Match EQ."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

import vibewhl.instruments  # noqa: F401 - registers genre palette resolver
from vibewhl.assembly.catalog import effect_catalog
from vibewhl.core.analysis import compare_to_reference
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import (
    FX_STAGE_REGISTRY,
    FXChain,
    build_master_chain,
    build_master_look_chain,
    linear_phase_eq,
    master_bus,
    match_eq,
)


def _pink_noise_buf(
    duration_sec: float = 2.0, seed: int = 42, amp: float = 0.25
) -> AudioBuffer:
    rng = np.random.default_rng(seed)
    n = round(duration_sec * SAMPLE_RATE)
    white = rng.standard_normal((2, n))
    spec = np.fft.rfft(white, axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale[np.newaxis, :], n=n, axis=1)
    pink /= max(float(np.max(np.abs(pink))), 1e-9)
    return AudioBuffer((pink * amp).astype(np.float32))


def _sine_buf(
    freq_hz: float, duration_sec: float = 0.5, amp: float = 0.4
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([s, s]))


class TestRegistrationAndCatalog:
    def test_stages_registered_and_discoverable(self) -> None:
        assert "linear_phase_eq" in FXChain.stage_method_names()
        assert "match_eq" in FXChain.stage_method_names()
        assert "linear_phase_eq" in FX_STAGE_REGISTRY
        assert "match_eq" in FX_STAGE_REGISTRY
        cat_names = set(effect_catalog())
        assert "linear_phase_eq" in cat_names
        assert "match_eq" in cat_names

    def test_validate_passes(self) -> None:
        chain = (
            FXChain()
            .linear_phase_eq(
                bands=[{"type": "peak", "freq_hz": 1000.0, "gain_db": 3.0}]
            )
            .match_eq(genre="anime_pop", amount=0.5)
        )
        assert chain.validate() == []


class TestLinearPhaseEQ:
    def test_unity_reconstruction_exact(self) -> None:
        n = 8192
        imp = np.zeros((2, n), dtype=np.float32)
        imp[:, n // 2] = 1.0
        buf = AudioBuffer(imp)
        out = linear_phase_eq(
            buf, bands=[{"type": "peak", "freq_hz": 1000.0, "gain_db": 0.0}]
        )
        err = float(np.max(np.abs(out.data - buf.data)))
        assert err < 1e-6

    def test_impulse_response_is_symmetric_zero_phase(self) -> None:
        n = 16384
        mid = n // 2
        imp = np.zeros((2, n), dtype=np.float32)
        imp[:, mid] = 1.0
        buf = AudioBuffer(imp)
        out = (
            FXChain()
            .linear_phase_eq(
                bands=[
                    {"type": "peak", "freq_hz": 1000.0, "gain_db": 6.0, "q": 1.5},
                    {"type": "low_shelf", "freq_hz": 120.0, "gain_db": -3.0},
                ],
                taps=2049,
            )
            .process(buf)
        )
        ir = out.data[0].astype(np.float64)
        pre = ir[mid - 1024 : mid]
        post = ir[mid + 1 : mid + 1025][::-1]
        assert float(np.max(np.abs(pre - post))) < 1e-5
        pre_energy = float(np.sum(pre**2))
        post_energy = float(np.sum(post**2))
        assert abs(pre_energy - post_energy) / max(pre_energy, 1e-12) < 1e-5

    def test_band_gain_accuracy_at_center(self) -> None:
        dry = _sine_buf(1000.0, duration_sec=0.5)
        out = linear_phase_eq(
            dry,
            bands=[{"type": "peak", "freq_hz": 1000.0, "gain_db": 6.0, "q": 1.5}],
        )
        rms_in = float(np.sqrt(np.mean(dry.data[:, 4096:] ** 2)))
        rms_out = float(np.sqrt(np.mean(out.data[:, 4096:] ** 2)))
        gain_db = 20.0 * float(np.log10(rms_out / rms_in))
        assert abs(gain_db - 6.0) < 0.25

    def test_mid_side_targeting(self) -> None:
        # Pure side signal (L = +s, R = -s): mode="mid" leaves it untouched, mode="side" boosts it
        s = _sine_buf(1000.0, duration_sec=0.4).data[0]
        side_only = AudioBuffer(np.stack([s, -s]))
        out_mid = linear_phase_eq(
            side_only,
            bands=[{"type": "peak", "freq_hz": 1000.0, "gain_db": 6.0, "q": 1.0}],
            mode="mid",
        )
        out_side = linear_phase_eq(
            side_only,
            bands=[{"type": "peak", "freq_hz": 1000.0, "gain_db": 6.0, "q": 1.0}],
            mode="side",
        )
        assert float(np.max(np.abs(out_mid.data - side_only.data))) < 1e-5
        rms_in = float(np.sqrt(np.mean(side_only.data[:, 4096:] ** 2)))
        rms_out = float(np.sqrt(np.mean(out_side.data[:, 4096:] ** 2)))
        assert 20.0 * float(np.log10(rms_out / rms_in)) > 5.0

    def test_parallel_blend_no_phase_cancellation_notch(self) -> None:
        # Blending dry + linear_phase_eq(-12 dB at 1 kHz) should be ~0.626 (-4.1 dB),
        # whereas minimum-phase IIR + dry can cancel more deeply around transition frequencies.
        dry = _sine_buf(1000.0, duration_sec=0.5)
        chain = FXChain.parallel(
            [
                FXChain(),
                FXChain().linear_phase_eq(
                    bands=[
                        {"type": "peak", "freq_hz": 1000.0, "gain_db": 6.0, "q": 1.5}
                    ]
                ),
            ],
            weights=[0.5, 0.5],
        )
        out = chain.process(dry)
        expected_gain = 0.5 * (1.0 + 10.0 ** (6.0 / 20.0))
        expected_db = 20.0 * float(np.log10(expected_gain))
        rms_in = float(np.sqrt(np.mean(dry.data[:, 4096:] ** 2)))
        rms_out = float(np.sqrt(np.mean(out.data[:, 4096:] ** 2)))
        actual_db = 20.0 * float(np.log10(rms_out / rms_in))
        assert abs(actual_db - expected_db) < 0.2


class TestMatchEQ:
    def test_match_eq_against_reference_buffer_and_wav_and_comparison(
        self, tmp_path: Path
    ) -> None:
        ref = _pink_noise_buf(duration_sec=2.0, seed=10)
        # Skew the mix heavily (+9 dB low shelf, -8 dB high shelf)
        skewed = (
            FXChain()
            .low_shelf(200.0, 9.0)
            .high_shelf(4000.0, -8.0)
            .process(_pink_noise_buf(duration_sec=2.0, seed=11))
        )
        before = compare_to_reference(skewed, reference=ref)
        before_err = float(np.mean(np.abs(before.third_octave_deltas_db)))

        # 1. Match against AudioBuffer
        matched = (
            FXChain()
            .match_eq(
                reference=ref,
                amount=0.85,
                smoothing_oct=0.33,
                max_boost_db=10.0,
                max_cut_db=-10.0,
            )
            .process(skewed)
        )
        after = compare_to_reference(matched, reference=ref)
        after_err = float(np.mean(np.abs(after.third_octave_deltas_db)))
        assert after_err < before_err * 0.5
        assert after.checks["tonal_balance"] == "pass"

        # 2. Match against WAV path
        ref_wav = tmp_path / "ref.wav"
        sf.write(ref_wav, ref.data.T, SAMPLE_RATE, subtype="PCM_24")
        matched_wav = match_eq(
            skewed, reference=ref_wav, amount=0.85, max_boost_db=10.0, max_cut_db=-10.0
        )
        assert float(np.max(np.abs(matched_wav.data - matched.data))) < 1e-2

        # 3. Match against precomputed ReferenceComparison
        matched_comp = match_eq(
            skewed, comparison=before, amount=0.85, max_boost_db=10.0, max_cut_db=-10.0
        )
        assert float(np.max(np.abs(matched_comp.data - matched.data))) < 1e-6

    def test_match_eq_amount_zero_exact_null_and_minimum_phase(self) -> None:
        ref = _pink_noise_buf(duration_sec=1.0, seed=1)
        mix = _pink_noise_buf(duration_sec=1.0, seed=2)
        out_zero = match_eq(mix, reference=ref, amount=0.0)
        assert np.array_equal(out_zero.data, mix.data)

        out_min = match_eq(mix, reference=ref, amount=0.5, phase_mode="minimum")
        assert out_min.num_samples == mix.num_samples
        assert np.all(np.isfinite(out_min.data))

    def test_match_eq_genre_and_silence_safety(self) -> None:
        mix = _pink_noise_buf(duration_sec=1.0, seed=7)
        out = FXChain().match_eq(genre="anime_pop", amount=0.5).process(mix)
        assert out.num_samples == mix.num_samples
        assert np.all(np.isfinite(out.data))

        silent = AudioBuffer.silence(4096)
        out_silent = match_eq(silent, genre="anime_pop", amount=0.8)
        assert np.all(out_silent.data == 0.0)


class TestLinearPhaseMasteringLook:
    def test_build_master_look_chain_linear_phase(self) -> None:
        chain = build_master_look_chain("balanced", linear_phase=True)
        assert any(s.name == "linear_phase_eq" for s in chain._stages)
        buf = _pink_noise_buf(duration_sec=1.5, seed=99)
        out = chain.process(buf)
        assert out.num_samples == buf.num_samples
        assert np.all(np.isfinite(out.data))

        full_chain = build_master_chain("balanced", linear_phase=True)
        assert any(s.name == "linear_phase_eq" for s in full_chain._stages)
        mastered = master_bus(
            full_chain.process(buf), target_lufs=-14.0, ceiling_dbtp=-1.0
        )
        assert np.all(np.isfinite(mastered.data))
