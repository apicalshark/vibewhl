"""Tests for shared polyphase oversampling helper and post-blend DC blocking."""

from __future__ import annotations

import numpy as np
import pytest
import soxr
from scipy.signal.windows import blackmanharris

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.amp_cab import guitar_amp
from vibewhl.fx.chain import FXChain
from vibewhl.fx.console import console_strip
from vibewhl.fx.dynamics import optical_leveler
from vibewhl.fx.effects import slew_distortion, soft_clipper, tape_delay, waveshaper
from vibewhl.fx.master import MasterLook, _apply_master_look
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.reverb import analog_saturate
from vibewhl.fx.routing import parallel_saturate
from vibewhl.fx.saturation import (
    _oversampled_saturate,
    _oversampled_saturate_bands,
    _split_lr4,
    multiband_saturator,
)


def _sine(
    freq_hz: float,
    duration_sec: float = 1.0,
    *,
    db_fs: float = -3.0,
    phase: float = 0.0,
) -> AudioBuffer:
    n = round(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    amp = float(10.0 ** (db_fs / 20.0))
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t + phase)
    return AudioBuffer(np.vstack([sig, sig]).astype(np.float32))


def _total_aliasing_dbc(buf: AudioBuffer, f0: float = 5000.0) -> float:
    """Measure total inharmonic aliasing energy relative to fundamental (dBc) on a 5 kHz sine."""
    x = buf.data[0].astype(np.float64)
    # Trim edges to exclude filter/resampler settling transients.
    trim = min(4096, len(x) // 6)
    seg = x[trim:-trim] if trim > 0 else x
    win = blackmanharris(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    power = spec * spec
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / float(SAMPLE_RATE))

    fund_mask = np.abs(freqs - f0) <= 60.0
    fund_power = float(np.sum(power[fund_mask]))
    assert fund_power > 1e-12, "Fundamental missing from FFT"

    # Exclude DC (< 60 Hz), fundamental, and true integer harmonics below Nyquist (2*f0, 3*f0, 4*f0).
    exclude = freqs < 60.0
    k = 1
    while k * f0 < SAMPLE_RATE * 0.5:
        exclude |= np.abs(freqs - k * f0) <= 60.0
        k += 1

    alias_power = float(np.sum(power[~exclude]))
    return float(10.0 * np.log10(max(alias_power, 1e-30) / fund_power))


def _measure_20hz_phasor(buf: AudioBuffer, freq_hz: float = 20.0) -> complex:
    """Extract complex steady-state phasor at `freq_hz` over an integer number of cycles."""
    x = buf.data[0].astype(np.float64)
    # Skip first 0.5 s so 10 Hz causal HPF reaches steady state, then measure 1.0 s (20 exact cycles).
    start = SAMPLE_RATE // 2
    length = SAMPLE_RATE
    seg = x[start : start + length]
    t = np.arange(length, dtype=np.float64) / float(SAMPLE_RATE)
    return complex(np.mean(seg * np.exp(-1j * 2.0 * np.pi * freq_hz * t)))


class TestAliasingSuppression:
    """5 kHz -3 dBFS sine FFT benchmark across all seven nonlinear processors."""

    @pytest.mark.parametrize(
        ("name", "fn"),
        [
            (
                "analog_saturate",
                lambda b, os: analog_saturate(b, drive_db=6.0, mix=0.35, oversample=os),
            ),
            (
                "console_strip",
                lambda b, os: console_strip(
                    b, ratio=1.0, threshold_db=0.0, warmth=0.5, oversample=os
                ),
            ),
            (
                "optical_leveler",
                lambda b, os: optical_leveler(
                    b, harmonics=0.5, makeup_db=6.0, oversample=os
                ),
            ),
            (
                "parallel_saturate",
                lambda b, os: parallel_saturate(
                    b, drive_db=14.0, mix=0.25, oversample=os
                ),
            ),
            (
                "master_tape_warmth",
                lambda b, os: _apply_master_look(
                    b,
                    MasterLook(
                        "tape_only",
                        deharsh_2800_db=0.0,
                        mb_ratio_lo=1.0,
                        mb_ratio_mid=1.0,
                        mb_ratio_hi=1.0,
                        tape_warmth=0.45,
                    ),
                    oversample=os,
                ),
            ),
            (
                "waveshaper_tanh",
                lambda b, os: waveshaper(
                    b, drive=0.5, mode="tanh", mix=1.0, oversample=os
                ),
            ),
            (
                "waveshaper_fold",
                lambda b, os: waveshaper(
                    b, drive=0.5, mode="fold", mix=1.0, oversample=os
                ),
            ),
        ],
    )
    def test_smooth_nonlinearities_below_minus_100_dbc(self, name: str, fn) -> None:
        src = _sine(5000.0, 1.0, db_fs=-3.0)
        out_4x = fn(src, 4)
        out_1x = fn(src, 1)

        alias_4x = _total_aliasing_dbc(out_4x, 5000.0)
        alias_1x = _total_aliasing_dbc(out_1x, 5000.0)

        assert alias_4x < -100.0, f"{name}: 4x aliasing {alias_4x:.2f} dBc >= -100 dBc"
        assert alias_1x > alias_4x + 20.0, (
            f"{name}: expected 1x ({alias_1x:.2f} dBc) to alias substantially more than 4x ({alias_4x:.2f} dBc)"
        )

    @pytest.mark.parametrize(
        ("name", "fn"),
        [
            (
                "waveshaper_asym",
                lambda b, os: waveshaper(
                    b, drive=0.5, mode="asym", mix=1.0, oversample=os
                ),
            ),
            (
                "waveshaper_hard",
                lambda b, os: waveshaper(
                    b, drive=0.5, mode="hard", mix=1.0, oversample=os
                ),
            ),
        ],
    )
    def test_piecewise_nonlinearities_reduce_aliasing_by_at_least_30_db(
        self, name: str, fn
    ) -> None:
        src = _sine(5000.0, 1.0, db_fs=-3.0)
        out_4x = fn(src, 4)
        out_1x = fn(src, 1)

        alias_4x = _total_aliasing_dbc(out_4x, 5000.0)
        alias_1x = _total_aliasing_dbc(out_1x, 5000.0)
        reduction_db = alias_1x - alias_4x

        assert reduction_db >= 30.0, (
            f"{name}: 4x vs 1x reduction {reduction_db:.2f} dB < 30 dB "
            f"(1x={alias_1x:.2f} dBc, 4x={alias_4x:.2f} dBc)"
        )

    def test_slew_distortion_reduces_aliasing_monotonically(self) -> None:
        src = _sine(5000.0, 1.0, db_fs=-3.0)
        a1 = _total_aliasing_dbc(
            slew_distortion(src, max_slew=0.15, drive=1.5, oversample=1), 5000.0
        )
        a2 = _total_aliasing_dbc(
            slew_distortion(src, max_slew=0.15, drive=1.5, oversample=2), 5000.0
        )
        a4 = _total_aliasing_dbc(
            slew_distortion(src, max_slew=0.15, drive=1.5, oversample=4), 5000.0
        )
        a8 = _total_aliasing_dbc(
            slew_distortion(src, max_slew=0.15, drive=1.5, oversample=8), 5000.0
        )
        assert a1 - a4 >= 10.0, (
            f"slew_distortion 4x vs 1x reduction too small: {a1 - a4:.2f} dB"
        )
        assert a1 > a2 > a4 > a8

    @pytest.mark.parametrize(
        ("name", "fn"),
        [
            (
                "fxchain_distortion_12db",
                lambda b: FXChain().distortion(drive_db=12.0).process(b),
            ),
            (
                "fxchain_distortion_24db",
                lambda b: FXChain().distortion(drive_db=24.0).process(b),
            ),
            ("slew_distortion_default", lambda b: slew_distortion(b)),
            (
                "guitar_amp_modern_high_gain",
                lambda b: guitar_amp(b, model="modern_high_gain"),
            ),
            (
                "guitar_amp_british_crunch",
                lambda b: guitar_amp(b, model="british_crunch"),
            ),
            ("guitar_amp_bass_tube", lambda b: guitar_amp(b, model="bass_tube")),
            (
                "multiband_saturator_transistor",
                lambda b: multiband_saturator(b, style="transistor"),
            ),
            (
                "multiband_saturator_fuzz",
                lambda b: multiband_saturator(b, style="fuzz"),
            ),
            (
                "waveshaper_tanh_default",
                lambda b: waveshaper(b, drive=0.5, mode="tanh"),
            ),
            (
                "waveshaper_hard_default",
                lambda b: waveshaper(b, drive=0.5, mode="hard"),
            ),
            (
                "waveshaper_asym_default",
                lambda b: waveshaper(b, drive=0.5, mode="asym"),
            ),
            (
                "waveshaper_tanh_high_drive",
                lambda b: waveshaper(b, drive=6.0, mode="tanh"),
            ),
            (
                "waveshaper_hard_high_drive",
                lambda b: waveshaper(b, drive=6.0, mode="hard"),
            ),
            ("soft_clipper_default", lambda b: soft_clipper(b)),
            ("soft_clipper_12db", lambda b: soft_clipper(b, drive_db=12.0)),
        ],
    )
    def test_all_seven_nonlinear_fx_below_minus_70_dbc(self, name: str, fn) -> None:
        src = _sine(5000.0, 1.0, db_fs=-3.0)
        out = fn(src)
        alias_dbc = _total_aliasing_dbc(out, 5000.0)
        assert alias_dbc < -70.0, f"{name}: aliasing {alias_dbc:.2f} dBc >= -70.0 dBc"

    def test_tape_delay_4x_oversampling_below_minus_70_dbc(self) -> None:
        src = _sine(5000.0, 1.5, db_fs=-3.0)
        out = tape_delay(
            src,
            delay_seconds=0.05,
            feedback=0.45,
            wow=0.0,
            flutter=0.0,
            saturation=1.0,
            mix=1.0,
        )
        # Measure settled steady-state region after echo feedback builds up.
        settled = AudioBuffer(out.data[:, SAMPLE_RATE // 2 :])
        alias_dbc = _total_aliasing_dbc(settled, 5000.0)
        assert alias_dbc < -70.0, (
            f"tape_delay saturation=1.0: aliasing {alias_dbc:.2f} dBc >= -70.0 dBc"
        )


class TestSubBassPhaseAlignmentAndDCBlock:
    """20 Hz small-signal dry/wet blend phase & gain alignment and DC offset removal."""

    def test_analog_saturate_20hz_blend_phase_and_gain(self) -> None:
        src = _sine(20.0, 2.0, db_fs=-40.0)
        out_half = analog_saturate(src, drive_db=6.0, mix=0.5)
        out_full = analog_saturate(src, drive_db=6.0, mix=1.0)

        p_half = _measure_20hz_phasor(out_half, 20.0)
        p_full = _measure_20hz_phasor(out_full, 20.0)

        phase_diff_deg = abs(float(np.angle(p_half / p_full, deg=True)))
        gain_err_db = abs(float(20.0 * np.log10(abs(p_half) / abs(p_full))))

        assert phase_diff_deg < 1.0, (
            f"analog_saturate 20 Hz phase diff {phase_diff_deg:.3f} deg >= 1 deg"
        )
        assert gain_err_db < 0.1, (
            f"analog_saturate 20 Hz gain error {gain_err_db:.4f} dB >= 0.1 dB"
        )

    @pytest.mark.parametrize("warmth", [0.5, -0.5])
    def test_console_strip_20hz_warmth_blend_phase_and_gain(
        self, warmth: float
    ) -> None:
        src = _sine(20.0, 2.0, db_fs=-40.0)
        out_partial = console_strip(src, ratio=1.0, threshold_db=0.0, warmth=warmth)
        out_full = console_strip(src, ratio=1.0, threshold_db=0.0, warmth=1.0)

        p_part = _measure_20hz_phasor(out_partial, 20.0)
        p_full = _measure_20hz_phasor(out_full, 20.0)

        phase_diff_deg = abs(float(np.angle(p_part / p_full, deg=True)))
        gain_err_db = abs(float(20.0 * np.log10(abs(p_part) / abs(p_full))))

        assert phase_diff_deg < 1.0, (
            f"console_strip warmth={warmth} 20 Hz phase diff {phase_diff_deg:.3f} deg >= 1 deg"
        )
        assert gain_err_db < 0.1, (
            f"console_strip warmth={warmth} 20 Hz gain error {gain_err_db:.4f} dB >= 0.1 dB"
        )

    def test_waveshaper_asym_20hz_blend_phase_and_dc_removal(self) -> None:
        src = _sine(20.0, 2.0, db_fs=-40.0)
        out_half = waveshaper(src, drive=0.25, mode="asym", mix=0.5)
        out_full = waveshaper(src, drive=0.25, mode="asym", mix=1.0)
        p_half = _measure_20hz_phasor(out_half, 20.0)
        p_full = _measure_20hz_phasor(out_full, 20.0)
        phase_diff_deg = abs(float(np.angle(p_half / p_full, deg=True)))
        assert phase_diff_deg < 1.0

        # Loud signal DC offset should be removed post-blend.
        loud = _sine(440.0, 1.0, db_fs=-3.0)
        for out in (
            analog_saturate(loud, drive_db=12.0, mix=0.5),
            console_strip(loud, ratio=1.0, threshold_db=0.0, warmth=0.8),
            waveshaper(loud, drive=1.0, mode="asym", mix=0.5),
        ):
            dc = abs(float(np.mean(out.data[:, SAMPLE_RATE // 2 :])))
            assert dc < 1e-3, f"Residual DC too large: {dc:.6f}"


class TestSlewInvariance:
    """Slew-rate invariance across oversampling factors 1, 2, 4, 8."""

    def test_slew_distortion_1khz_triangle_slope_invariant(self) -> None:
        n = SAMPLE_RATE // 2
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        # 1 kHz unit-amplitude triangle wave (slope = +/- 4000 units/sec = 0.0833/sample at 48 kHz).
        tri = 2.0 * np.abs(2.0 * (t * 1000.0 - np.floor(t * 1000.0 + 0.5))) - 1.0
        buf = AudioBuffer(np.vstack([tri, tri]).astype(np.float32))

        slopes: dict[int, float] = {}
        for factor in (1, 2, 4, 8):
            out = slew_distortion(
                buf, max_slew=0.05, drive=2.0, mix=1.0, oversample=factor
            )
            seg = out.data[0, 4096:-4096].astype(np.float64)
            # Measure steady slew-limited ramp slope as median of |diff| * SAMPLE_RATE.
            slopes[factor] = float(np.median(np.abs(np.diff(seg))) * SAMPLE_RATE)

        ref = slopes[1]
        for factor in (2, 4, 8):
            rel_err = abs(slopes[factor] - ref) / ref
            assert rel_err < 0.02, (
                f"slew_distortion slope mismatch at oversample={factor}: "
                f"{slopes[factor]:.1f} vs 1x {ref:.1f} ({rel_err * 100:.2f}%)"
            )


class TestEdgeTransientsSilenceAndValidation:
    """Edge-transient safety, silence short-circuiting, validation, and FXChain wiring."""

    def test_reflection_padding_avoids_edge_transients(self) -> None:
        # Constant DC 0.5 must stay flat at both boundaries without ringing.
        n = 4096
        dc = np.full((2, n), 0.5, dtype=np.float64)
        out_dc = oversampled_process(dc, lambda s: s, oversample=4)
        assert out_dc.shape == (2, n)
        assert float(np.max(np.abs(out_dc - 0.5))) < 1e-5

        # Non-zero-phase sine wave must not produce boundary clicks.
        src = _sine(1000.0, 0.25, db_fs=-3.0, phase=np.pi / 2.0)
        out_sine = oversampled_process(
            src.data.astype(np.float64), lambda s: s, oversample=4
        )
        assert out_sine.shape == src.data.shape
        edge_err = max(
            float(np.max(np.abs(out_sine[:, :16] - src.data[:, :16]))),
            float(np.max(np.abs(out_sine[:, -16:] - src.data[:, -16:]))),
        )
        assert edge_err < 1e-2, f"Boundary transient detected: edge_err={edge_err:.5f}"

    def test_silence_short_circuits_to_exact_silence(self) -> None:
        silent = AudioBuffer.silence(2048)
        called = False

        def _should_not_run(sig: np.ndarray) -> np.ndarray:
            nonlocal called
            called = True
            return sig

        res = oversampled_process(
            silent.data.astype(np.float64), _should_not_run, oversample=4
        )
        assert not called
        assert np.all(res == 0.0)

        for out in (
            waveshaper(silent, mode="tanh"),
            waveshaper(silent, mode="hard"),
            waveshaper(silent, mode="asym"),
            slew_distortion(silent),
            soft_clipper(silent),
            guitar_amp(silent, model="modern_high_gain"),
            tape_delay(silent, saturation=1.0),
            FXChain().distortion(drive_db=18.0).process(silent),
            analog_saturate(silent),
            console_strip(silent, warmth=0.5),
            optical_leveler(silent, harmonics=0.5),
            parallel_saturate(silent),
            multiband_saturator(silent),
        ):
            assert np.all(out.data == 0.0)

    def test_edge_jump_ratios_and_post_burst_dc_decay_all_seven_fx(self) -> None:
        # 1. Edge-jump ratio on a continuous 1 kHz sine should remain near 1.0 (no boundary clicks).
        src = _sine(1000.0, 0.25, db_fs=-3.0)
        for name, out in (
            ("fxchain_distortion", FXChain().distortion(drive_db=12.0).process(src)),
            ("soft_clipper", soft_clipper(src, drive_db=6.0)),
            ("waveshaper_hard", waveshaper(src, drive=0.5, mode="hard")),
            ("waveshaper_asym", waveshaper(src, drive=0.5, mode="asym")),
            ("slew_distortion", slew_distortion(src)),
            ("guitar_amp", guitar_amp(src, model="modern_high_gain")),
            ("multiband_saturator", multiband_saturator(src, style="transistor")),
            ("tape_delay", tape_delay(src, delay_seconds=0.05, saturation=1.0)),
        ):
            diffs = np.abs(np.diff(out.data[0].astype(np.float64)))
            interior = float(np.max(diffs[64:-64]))
            tail_edge = float(np.max(diffs[-16:]))
            ratio = tail_edge / max(interior, 1e-12)
            assert ratio < 1.25, f"{name}: boundary jump ratio {ratio:.3f} >= 1.25"

        # 2. Post-burst silent tail must decay without lingering DC offset.
        burst_len = SAMPLE_RATE // 4
        tail_len = SAMPLE_RATE
        burst = _sine(440.0, 0.25, db_fs=-3.0).data
        padded = np.zeros((2, burst_len + tail_len), dtype=np.float32)
        padded[:, :burst_len] = burst
        burst_buf = AudioBuffer(padded)
        for name, out in (
            (
                "fxchain_distortion",
                FXChain().distortion(drive_db=18.0).process(burst_buf),
            ),
            ("soft_clipper", soft_clipper(burst_buf, drive_db=12.0)),
            ("waveshaper_asym", waveshaper(burst_buf, drive=1.0, mode="asym")),
            ("slew_distortion", slew_distortion(burst_buf)),
            ("guitar_amp", guitar_amp(burst_buf, model="modern_high_gain")),
            (
                "multiband_saturator_transistor",
                multiband_saturator(burst_buf, style="transistor"),
            ),
            ("multiband_saturator_fuzz", multiband_saturator(burst_buf, style="fuzz")),
            (
                "tape_delay",
                tape_delay(burst_buf, delay_seconds=0.05, feedback=0.3, saturation=1.0),
            ),
        ):
            tail_dc = abs(float(np.mean(out.data[:, -SAMPLE_RATE // 4 :])))
            assert tail_dc < 1e-3, (
                f"{name}: post-burst tail DC residue {tail_dc:.6f} >= 1e-3"
            )

    def test_short_and_empty_buffers(self) -> None:
        for n in (0, 1, 16):
            arr = np.full((2, n), 0.25, dtype=np.float64)
            out = oversampled_process(arr, np.tanh, oversample=4)
            assert out.shape == (2, n)
            assert np.all(np.isfinite(out))

    @pytest.mark.parametrize("bad", [0, -2, 3, 5, 16, True, False, 2.5])
    def test_invalid_oversample_raises_value_error(self, bad) -> None:
        buf = _sine(1000.0, 0.05)
        with pytest.raises(ValueError, match="oversample"):
            validate_oversample(bad)
        with pytest.raises(ValueError, match="oversample"):
            waveshaper(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            slew_distortion(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            analog_saturate(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            console_strip(buf, warmth=0.5, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            optical_leveler(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            parallel_saturate(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            multiband_saturator(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            soft_clipper(buf, oversample=bad)
        with pytest.raises(ValueError, match="oversample"):
            guitar_amp(buf, oversample=bad)

    def test_fxchain_builders_accept_and_forward_oversample(self) -> None:
        src = _sine(5000.0, 0.25, db_fs=-3.0)
        chain_4x = (
            FXChain()
            .saturate(drive_db=6.0, mix=0.35, oversample=4)
            .waveshaper(drive=0.5, mode="tanh", mix=1.0, oversample=4)
            .slew_distortion(max_slew=0.15, drive=1.5, mix=1.0, oversample=4)
            .clipper(ceiling_db=-1.0, drive_db=6.0, oversample=4)
            .distortion(drive_db=12.0)
            .guitar_amp(model="british_crunch", oversample=4)
            .tape_delay(delay_seconds=0.05, saturation=0.5)
            .console_strip(ratio=1.0, threshold_db=0.0, warmth=0.5, oversample=4)
            .optical_leveler(harmonics=0.3, oversample=4)
            .multiband_saturator(style="tube", drive_db=6.0, oversample=4)
        )
        out = chain_4x.process(src)
        assert out.shape == src.shape
        assert np.all(np.isfinite(out.data))


class TestFloat32FramesFirstAndBatchedMultiband:
    """Tests for float32 frames-major oversampling and 8-channel batched multiband."""

    @pytest.mark.parametrize("factor", [1, 4])
    def test_frames_first_and_channel_first_equivalence_and_layout(
        self, factor: int
    ) -> None:
        src = _sine(1000.0, 0.25, db_fs=-3.0)
        seen_cf: list[tuple[tuple[int, ...], np.dtype, bool]] = []
        seen_ff: list[tuple[tuple[int, ...], np.dtype, bool]] = []

        def _cb_cf(sig: np.ndarray) -> np.ndarray:
            seen_cf.append((sig.shape, sig.dtype, sig.flags.c_contiguous))
            return np.tanh(sig * np.float32(2.0))

        def _cb_ff(sig: np.ndarray) -> np.ndarray:
            seen_ff.append((sig.shape, sig.dtype, sig.flags.c_contiguous))
            return np.tanh(sig * np.float32(2.0))

        out_cf = oversampled_process(
            src.data, _cb_cf, oversample=factor, frames_first=False
        )
        out_ff = oversampled_process(
            src.data, _cb_ff, oversample=factor, frames_first=True
        )

        assert out_cf.dtype == np.float32
        assert out_ff.dtype == np.float32
        assert out_cf.flags.c_contiguous
        assert out_ff.flags.c_contiguous
        assert out_cf.shape == src.data.shape
        assert out_ff.shape == src.data.shape

        # Channel-first receives (2, M), frames-first receives (M, 2), both C-contiguous float32.
        assert len(seen_cf) == 1
        assert len(seen_ff) == 1
        assert seen_cf[0][0][0] == 2
        assert seen_ff[0][0][1] == 2
        assert seen_cf[0][0] == (seen_ff[0][0][1], seen_ff[0][0][0])
        assert seen_cf[0][1] == np.float32
        assert seen_ff[0][1] == np.float32
        assert seen_cf[0][2] is True
        assert seen_ff[0][2] is True

        np.testing.assert_allclose(out_ff, out_cf, rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("style", ["tube", "tape", "transistor", "fuzz"])
    @pytest.mark.parametrize("auto_gain", [True, False])
    def test_batched_multiband_matches_per_band_including_silent_bands(
        self, style: str, auto_gain: bool
    ) -> None:
        rng = np.random.default_rng(123)
        n = SAMPLE_RATE // 4
        x = (rng.standard_normal((2, n)) * 0.25).astype(np.float64)
        bands = _split_lr4(x, (120.0, 800.0, 4000.0))
        # Explicitly silence one band to verify per-band silence gating in batched mode.
        bands[1] = np.zeros_like(bands[1])

        batched = _oversampled_saturate_bands(
            bands,
            style=style,
            drive_db=8.0,
            oversample=4,
            auto_gain=auto_gain,
        )
        per_band = [
            _oversampled_saturate(
                band,
                style=style,
                drive_db=8.0,
                oversample=4,
                auto_gain=auto_gain,
            )
            for band in bands
        ]

        assert len(batched) == len(per_band) == 4
        assert np.all(batched[1] == 0.0)
        for idx, (b_out, p_out) in enumerate(zip(batched, per_band, strict=True)):
            assert b_out.dtype == np.float32
            np.testing.assert_allclose(
                b_out,
                p_out,
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"Mismatch in band {idx} for style={style}, auto_gain={auto_gain}",
            )

    def test_multiband_saturator_uses_single_8ch_soxr_pair(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(7)
        buf = AudioBuffer(
            (rng.standard_normal((2, SAMPLE_RATE // 4)) * 0.2).astype(np.float32)
        )
        calls: list[tuple[tuple[int, ...], np.dtype, int, int]] = []
        orig_resample = soxr.resample

        def _spy_resample(
            arr: np.ndarray, in_rate: int, out_rate: int, *args, **kwargs
        ) -> np.ndarray:
            calls.append((arr.shape, arr.dtype, in_rate, out_rate))
            return orig_resample(arr, in_rate, out_rate, *args, **kwargs)

        monkeypatch.setattr(soxr, "resample", _spy_resample)

        out = multiband_saturator(
            buf, style="tube", drive_db=6.0, oversample=4, auto_gain=True
        )
        assert out.shape == buf.shape
        assert out.data.dtype == np.float32
        assert len(calls) == 2
        # First call: 8-channel float32 upsample; second call: 8-channel float32 downsample.
        assert calls[0][0][1] == 8
        assert calls[0][1] == np.float32
        assert calls[0][2] == SAMPLE_RATE
        assert calls[0][3] == SAMPLE_RATE * 4
        assert calls[1][0][1] == 8
        assert calls[1][1] == np.float32
        assert calls[1][2] == SAMPLE_RATE * 4
        assert calls[1][3] == SAMPLE_RATE
