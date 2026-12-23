"""Regression tests for Wave 3B (#9): phase-aligned dry routing & sample-accurate modulation DSP."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx import FXChain
from vibewhl.fx.modular import FrequencySplitFX


def _sine_buf(
    freq_hz: float, duration_sec: float = 1.0, amp: float = 0.5
) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([sig, sig]))


def _rms_db(buf: AudioBuffer, skip: int = 4096) -> float:
    data = buf.data[:, skip:]
    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
    return 20.0 * float(np.log10(max(rms, 1e-12)))


class TestPhaseAlignedFrequencySplitDryRouting:
    """LR4 FrequencySplitFX dry/wet blending must not produce phase-cancellation notches."""

    @pytest.mark.parametrize("crossovers", [[500.0], [250.0, 2500.0]])
    def test_frequency_split_direct_mix_flat_at_crossovers(
        self, crossovers: list[float]
    ) -> None:
        rack = FrequencySplitFX(
            crossovers=crossovers,
            chains=[None] * (len(crossovers) + 1),
            mix=0.5,
            linear_phase=False,
        )
        for freq in crossovers:
            dry = _sine_buf(freq, duration_sec=0.5)
            out = rack.process(dry)
            diff_db = abs(_rms_db(out) - _rms_db(dry))
            assert diff_db < 0.1, (
                f"Expected < 0.1 dB error at crossover {freq} Hz (crossovers={crossovers}), "
                f"got {diff_db:.3f} dB"
            )

    @pytest.mark.parametrize("crossovers", [[500.0], [250.0, 2500.0]])
    def test_fxchain_frequency_split_stage_mix_flat_at_crossovers(
        self, crossovers: list[float]
    ) -> None:
        chain = FXChain().frequency_split(
            crossovers=crossovers,
            chains=[None] * (len(crossovers) + 1),
            mix=0.5,
            linear_phase=False,
        )
        for freq in crossovers:
            dry = _sine_buf(freq, duration_sec=0.5)
            out = chain.process(dry)
            diff_db = abs(_rms_db(out) - _rms_db(dry))
            assert diff_db < 0.1, (
                f"Expected < 0.1 dB error via FXChain stage mix at {freq} Hz, got {diff_db:.3f} dB"
            )

    def test_fxchain_frequency_split_modulated_mix_flat_at_crossover(self) -> None:
        chain = FXChain().frequency_split(
            crossovers=[500.0],
            chains=[None, None],
            mix=1.0,
            linear_phase=False,
        )
        dry = _sine_buf(500.0, duration_sec=0.5)
        n = dry.num_samples
        mix_curve = np.full(n, 0.5, dtype=np.float32)
        out = chain.process(dry, param_curves={0: {"stage_mix": mix_curve}})
        diff_db = abs(_rms_db(out) - _rms_db(dry))
        assert diff_db < 0.1


class TestSampleAccurateModulationDSP:
    """Per-sample modulation paths eliminate block-rate zipper noise and match static stages."""

    @staticmethod
    def _zipper_spur_dbc(
        sig: np.ndarray,
        hop_rates_hz: tuple[float, ...] = (93.75, 187.5, 375.0, 750.0),
    ) -> float:
        """Measure max spectral energy near legacy block-rate sideband frequencies relative to carrier."""
        x = sig[4096:].astype(np.float64)
        win = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * win))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
        carrier_peak = float(np.max(spec))
        if carrier_peak <= 1e-12:
            return -200.0
        max_spur = 1e-15
        for rate in hop_rates_hz:
            for target in (1000.0 + rate, 1000.0 - rate):
                mask = np.abs(freqs - target) <= 3.0
                if np.any(mask):
                    max_spur = max(max_spur, float(np.max(spec[mask])))
        return 20.0 * float(np.log10(max_spur / carrier_peak))

    @pytest.mark.parametrize(
        ("stage_setup", "param_name", "lo", "hi"),
        [
            (lambda c: c.gain(0.0), "gain_db", -6.0, 6.0),
            (lambda c: c.lowpass(2000.0), "cutoff_hz", 800.0, 4000.0),
            (lambda c: c.highpass(400.0), "cutoff_hz", 200.0, 1200.0),
            (lambda c: c.peak_eq(1000.0, 6.0, 1.5), "cutoff_hz", 600.0, 2000.0),
            (lambda c: c.peak_eq(1000.0, 6.0, 1.5), "gain_db", -6.0, 6.0),
            (lambda c: c.low_shelf(400.0, 4.0), "gain_db", -6.0, 6.0),
            (lambda c: c.high_shelf(1500.0, 4.0), "gain_db", -6.0, 6.0),
            (
                lambda c: c.resonant_filter(mode="lowpass", cutoff_hz=1500.0, q=2.0),
                "cutoff_hz",
                600.0,
                3500.0,
            ),
        ],
    )
    def test_modulated_sweep_has_no_zipper_sidebands(
        self,
        stage_setup,
        param_name: str,
        lo: float,
        hi: float,
    ) -> None:
        buf = _sine_buf(1000.0, duration_sec=1.0, amp=0.4)
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        mid = 0.5 * (lo + hi)
        amp = 0.5 * (hi - lo)
        curve = (mid + amp * np.sin(2.0 * np.pi * 2.0 * t)).astype(np.float32)

        chain = stage_setup(FXChain())
        out = chain.process(buf, param_curves={0: {param_name: curve}})
        assert np.all(np.isfinite(out.data))
        spur_dbc = self._zipper_spur_dbc(out.data[0])
        assert spur_dbc < -90.0, (
            f"Zipper sideband {spur_dbc:.1f} dBc >= -90 dBc for {param_name}"
        )

    @pytest.mark.parametrize(
        ("stage_setup", "param_name", "val"),
        [
            (lambda c: c.gain(-3.0), "gain_db", -3.0),
            (lambda c: c.lowpass(1500.0), "cutoff_hz", 1500.0),
            (lambda c: c.highpass(600.0), "cutoff_hz", 600.0),
            (lambda c: c.peak_eq(1200.0, 5.0, 2.0), "cutoff_hz", 1200.0),
            (lambda c: c.low_shelf(500.0, 4.0), "gain_db", 4.0),
            (lambda c: c.high_shelf(2000.0, -4.0), "gain_db", -4.0),
            (
                lambda c: c.resonant_filter(mode="lowpass", cutoff_hz=1400.0, q=1.5),
                "cutoff_hz",
                1400.0,
            ),
        ],
    )
    def test_tiny_variation_matches_static_stage(
        self,
        stage_setup,
        param_name: str,
        val: float,
    ) -> None:
        """A near-constant varying curve through the per-sample fast path matches static output."""
        buf = _sine_buf(1000.0, duration_sec=0.4, amp=0.4)
        n = buf.num_samples
        curve = np.linspace(val, val + 1e-4, n, dtype=np.float32)

        chain = stage_setup(FXChain())
        static_out = chain.process(buf)
        mod_out = chain.process(buf, param_curves={0: {param_name: curve}})

        diff = float(np.max(np.abs(static_out.data[:, 4096:] - mod_out.data[:, 4096:])))
        assert diff < 2e-3, (
            f"Static vs per-sample modulated mismatch {diff:.5f} for {param_name}"
        )

    def test_fallback_pedalboard_stage_modulated_smooth(self) -> None:
        buf = _sine_buf(440.0, duration_sec=0.5, amp=0.4)
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        depth_curve = (0.3 + 0.2 * np.sin(2.0 * np.pi * 2.0 * t)).astype(np.float32)

        chain = FXChain().phaser(rate_hz=1.0, depth=0.3)
        out = chain.process(buf, param_curves={0: {"depth": depth_curve}})
        assert out.num_samples == n
        assert np.all(np.isfinite(out.data))
        assert float(np.max(np.abs(out.data))) > 0.05
