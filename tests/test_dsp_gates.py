"""Automated fxparity-style black-box DSP & regression gates (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    Session,
    Timeline,
    master_bus,
)
from vibewhl.analysis import analyze_audio
from vibewhl.fx.effects import automated_filter
from vibewhl.fx.master import MASTER_LOOKS
from vibewhl.fx.reverb import convolve_reverb
from vibewhl.fx.saturation import multiband_saturator


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.25) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    w = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([w, w]))


def _measure_rt60_edc(ir_mono: np.ndarray) -> float:
    """Measure RT60 from an impulse response via ISO 3382 Schroeder EDC (T30: -5 to -35 dB)."""
    energy = ir_mono.astype(np.float64) ** 2
    edc = np.cumsum(energy[::-1])[::-1]
    if edc[0] <= 1e-20:
        return 0.0
    edc_db = 10.0 * np.log10(np.maximum(edc / edc[0], 1e-12))
    idx_5 = int(np.argmax(edc_db <= -5.0))
    idx_35 = int(np.argmax(edc_db <= -35.0))
    if idx_35 <= idx_5:
        return 0.0
    return 2.0 * float(idx_35 - idx_5) / float(SAMPLE_RATE)


def _measure_aliasing_dbc(buf: AudioBuffer, f0_hz: float) -> float:
    """Measure max inharmonic foldback energy below 0.9 * f0_hz relative to fundamental (dBc)."""
    x = buf.data[0].astype(np.float64)
    # Trim edges to avoid filter startup transients
    trim = min(len(x) // 8, 4096)
    x = x[trim : len(x) - trim]
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)

    fund_mask = np.abs(freqs - f0_hz) <= 50.0
    fund_power = float(np.sum(spec[fund_mask] ** 2))
    # Any energy between 200 Hz and 0.9 * f0_hz is purely aliased foldback (no sub-harmonics exist)
    alias_mask = (freqs >= 200.0) & (freqs <= 0.9 * f0_hz)
    alias_power = float(np.sum(spec[alias_mask] ** 2))
    if fund_power <= 1e-20:
        return -120.0
    return float(10.0 * np.log10(max(alias_power, 1e-20) / fund_power))


def test_gate_convolution_reverb_rt60_edc_decay() -> None:
    """Black-box Schroeder EDC gate: convolution reverb decay tracks requested RT60."""
    n = 4 * SAMPLE_RATE
    imp = np.zeros((2, n), dtype=np.float32)
    imp[:, 0] = 1.0
    imp_buf = AudioBuffer(imp)

    short_ir = convolve_reverb(
        imp_buf,
        preset="concert_hall",
        rt60_sec=0.8,
        pre_delay_ms=0.0,
        wet=1.0,
        dry=0.0,
        hp_hz=0.0,
        lp_hz=20000.0,
    )
    long_ir = convolve_reverb(
        imp_buf,
        preset="concert_hall",
        rt60_sec=2.0,
        pre_delay_ms=0.0,
        wet=1.0,
        dry=0.0,
        hp_hz=0.0,
        lp_hz=20000.0,
    )

    rt60_short = _measure_rt60_edc(short_ir.data[0])
    rt60_long = _measure_rt60_edc(long_ir.data[0])

    assert 0.45 <= rt60_short <= 1.25, f"Short RT60 out of bounds: {rt60_short:.2f}s"
    assert 1.35 <= rt60_long <= 2.75, f"Long RT60 out of bounds: {rt60_long:.2f}s"
    assert rt60_long > rt60_short * 1.6, (
        f"RT60 did not scale: short={rt60_short:.2f}s, long={rt60_long:.2f}s"
    )


def test_gate_oversampled_saturation_thd_and_antialiasing() -> None:
    """Black-box THD & anti-aliasing gate: oversampled multiband_saturator beats naive clipping."""
    f0 = 7000.0
    src = _sine(f0, 1.0, amp=0.55)

    # Oversampled clean-room multiband saturator (4x soxr)
    sat = multiband_saturator(
        src,
        style="tube",
        drive_db=10.0,
        oversample=4,
    )
    rep_sat = analyze_audio(sat)
    assert rep_sat.has_nan_or_inf is False
    assert rep_sat.click_count == 0

    # Verify harmonics are actually generated (2*f0 = 14 kHz)
    x = sat.data[0].astype(np.float64)[4096:-4096]
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
    fund_e = float(np.sum(spec[np.abs(freqs - f0) <= 50.0] ** 2))
    harm_e = float(
        np.sum(
            spec[(np.abs(freqs - 2 * f0) <= 50.0) | (np.abs(freqs - 3 * f0) <= 50.0)]
            ** 2
        )
    )
    assert harm_e > fund_e * 1e-5, (
        "Expected measurable harmonic distortion from multiband_saturator"
    )

    # Anti-aliasing ceiling: foldback below 6.3 kHz must stay well below naive hard clipping
    alias_sat_dbc = _measure_aliasing_dbc(sat, f0)
    naive_clip = AudioBuffer(np.clip(src.data * 8.0, -0.5, 0.5).astype(np.float32))
    alias_naive_dbc = _measure_aliasing_dbc(naive_clip, f0)

    assert alias_naive_dbc > -25.0, (
        f"Aliasing detector failed to catch naive clip: {alias_naive_dbc:.1f} dBc"
    )
    assert alias_sat_dbc < -40.0, (
        f"Oversampled saturation aliasing too high: {alias_sat_dbc:.1f} dBc"
    )
    assert alias_sat_dbc < alias_naive_dbc - 20.0


def test_gate_click_free_automation_and_audioclip_fades(tmp_path) -> None:
    """Black-box click gate: automated_filter, AutomationLane, and AudioClip fades are click-free."""
    tl = Timeline(bpm=120.0, beats_per_bar=4)
    src = _sine(330.0, 2.0, amp=0.35)

    # 1. automated_filter sweep
    cutoff_lane = AutomationLane.from_pairs([(0.0, 400.0), (2.0, 6000.0), (4.0, 400.0)])
    swept = automated_filter(src, mode="lowpass", cutoff_lane=cutoff_lane, timeline=tl)
    rep_filt = analyze_audio(swept)
    assert rep_filt.click_count == 0
    assert rep_filt.max_sample_jump < 0.25

    # 2. Session AutomationLane volume + pan sweep
    sess = Session(bpm=120.0, bars=1, title="click_free_auto")
    sess.add_track(
        "pad",
        audio=src,
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -12.0), (2.0, 0.0), (4.0, -6.0)]
        ),
        pan_automation=AutomationLane.from_pairs([(0.0, -0.8), (2.0, 0.8), (4.0, 0.0)]),
    )
    bundle = sess.render(tmp_path / "auto", target_lufs=-14.0)
    rep_auto = analyze_audio(bundle.mix)
    assert rep_auto.click_count == 0
    assert rep_auto.has_nan_or_inf is False

    # 3. AudioClip with declick=True smooths a non-zero boundary cut
    dc_block = AudioBuffer(np.full((2, SAMPLE_RATE // 2), 0.5, dtype=np.float32))
    clip_declick = AudioClip(
        source=dc_block, start_beat=0.0, fade_in_ms=0.0, fade_out_ms=0.0, declick=True
    )
    rendered_declick = clip_declick.render_segment(tl)
    # Pad with silence to expose start/end boundary jumps
    padded = AudioBuffer(
        np.hstack(
            [
                np.zeros((2, 1024), dtype=np.float32),
                rendered_declick.data,
                np.zeros((2, 1024), dtype=np.float32),
            ]
        )
    )
    rep_clip = analyze_audio(padded)
    assert rep_clip.click_count == 0
    assert rep_clip.max_sample_jump < 0.05


@pytest.mark.parametrize("look_name", sorted(MASTER_LOOKS.keys()))
def test_gate_master_looks_loudness_and_true_peak_compliance(look_name: str) -> None:
    """Every MASTER_LOOK hits target LUFS, <= ceiling dBTP, finite, zero clicks."""
    n = 4 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Broadband musical mix proxy (sub + chord + bright top + mild stereo spread)
    sig_l = (
        0.20 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 261.6 * t)
        + 0.10 * np.sin(2.0 * np.pi * 523.3 * t)
        + 0.06 * np.sin(2.0 * np.pi * 3200.0 * t)
    ).astype(np.float32)
    sig_r = (
        0.20 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 329.6 * t)
        + 0.10 * np.sin(2.0 * np.pi * 659.3 * t)
        + 0.06 * np.sin(2.0 * np.pi * 3400.0 * t)
    ).astype(np.float32)
    mix = AudioBuffer(np.vstack([sig_l, sig_r]))

    mastered = master_bus(mix, target_lufs=-11.0, ceiling_dbtp=-1.0, look=look_name)
    rep = analyze_audio(mastered)

    assert rep.has_nan_or_inf is False
    assert abs(rep.integrated_lufs - (-11.0)) <= 0.5, (
        f"Look '{look_name}' missed LUFS target: {rep.integrated_lufs:.2f}"
    )
    assert rep.true_peak_dbtp <= -0.95, (
        f"Look '{look_name}' breached true-peak ceiling: {rep.true_peak_dbtp:.2f} dBTP"
    )
    assert rep.dc_offset_max < 1e-2
    assert rep.click_count == 0


def test_gate_catches_injected_clicks_dc_and_true_peak_breaches() -> None:
    """Negative gate check: AudioAnalyzer reliably flags injected faults."""
    base = _sine(440.0, 1.0, amp=0.2)

    # Injected click
    clicked_arr = base.data.copy()
    clicked_arr[0, SAMPLE_RATE // 2] += 0.9
    clicked = AudioBuffer(clicked_arr)
    assert analyze_audio(clicked).click_count >= 1

    # Injected DC offset
    dc_bad = AudioBuffer((base.data + np.float32(0.12)).astype(np.float32))
    assert analyze_audio(dc_bad).dc_offset_max > 0.1

    # True-peak breach (> -1.0 dBTP)
    hot = _sine(440.0, 1.0, amp=0.98)
    assert analyze_audio(hot).true_peak_dbtp > -1.0
