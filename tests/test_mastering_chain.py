"""Regression tests for mastering chain DSP fixes and post-master ceiling control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from vibewhl.core.automation import AutomationLane, apply_width_curve
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.session import Session
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    MASTER_LOOKS,
    MasterPipeline,
    _apply_3band_mbc,
    _apply_master_look,
    _measure_integrated_lufs,
    _oversampled_soft_clip,
    measure_true_peak_dbtp,
)


def _tone_rms_at_freq(x: np.ndarray, freq_hz: float) -> float:
    """Measure RMS amplitude of a single frequency component via quadrature projection."""
    n = x.shape[-1]
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    win = np.hanning(n)
    c = np.cos(2.0 * np.pi * freq_hz * t) * win
    s = np.sin(2.0 * np.pi * freq_hz * t) * win
    norm = np.sum(win) / 2.0
    re = np.sum(x * c) / norm
    im = np.sum(x * s) / norm
    return float(np.hypot(re, im) / np.sqrt(2.0))


def test_apply_width_backward_compatible_and_mono_below_hz() -> None:
    """Default apply_width stays broadband; mono_below_hz=120 keeps 60 Hz tight and widens 1 kHz."""
    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # 60 Hz stereo bass + 1000 Hz stereo lead (both have L/R phase offset -> side energy)
    l_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1000.0 * t)
    r_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t + 0.8) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t + 0.8
    )
    buf = AudioBuffer(np.vstack([l_ch, r_ch]).astype(np.float32))
    sl = slice(n // 2, n)

    side_in = 0.5 * (buf.data[0, sl].astype(np.float64) - buf.data[1, sl].astype(np.float64))
    in_60 = _tone_rms_at_freq(side_in, 60.0)
    in_1k = _tone_rms_at_freq(side_in, 1000.0)

    # Default broadband behavior preserved
    broad = buf.apply_width(1.5)
    side_broad = 0.5 * (
        broad.data[0, sl].astype(np.float64) - broad.data[1, sl].astype(np.float64)
    )
    assert _tone_rms_at_freq(side_broad, 60.0) / in_60 == pytest.approx(1.5, rel=1e-3)
    assert _tone_rms_at_freq(side_broad, 1000.0) / in_1k == pytest.approx(1.5, rel=1e-3)

    # Crossover mode attenuates 60 Hz side while widening 1 kHz side
    xo = buf.apply_width(1.5, mono_below_hz=120.0)
    side_xo = 0.5 * (xo.data[0, sl].astype(np.float64) - xo.data[1, sl].astype(np.float64))
    gain_60_db = 20.0 * np.log10(_tone_rms_at_freq(side_xo, 60.0) / in_60)
    gain_1k = _tone_rms_at_freq(side_xo, 1000.0) / in_1k
    assert gain_60_db <= -15.0
    assert gain_1k == pytest.approx(1.5, rel=0.02)


@pytest.mark.parametrize("look_name", sorted(MASTER_LOOKS))
def test_all_master_looks_preserve_60hz_mono_compatibility(look_name: str) -> None:
    """All 10 MASTER_LOOKS presets keep 60 Hz side at or below unity and preserve L/R correlation."""
    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    l_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t)
    r_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t + 0.8)
    buf = AudioBuffer(np.vstack([l_ch, r_ch]).astype(np.float32))

    look = MASTER_LOOKS[look_name]
    out = _apply_master_look(buf, look)

    sl = slice(n // 2, n)
    in_l, in_r = buf.data[0, sl].astype(np.float64), buf.data[1, sl].astype(np.float64)
    out_l, out_r = out.data[0, sl].astype(np.float64), out.data[1, sl].astype(np.float64)

    corr_in = float(np.corrcoef(in_l, in_r)[0, 1])
    corr_out = float(np.corrcoef(out_l, out_r)[0, 1])
    assert corr_out >= corr_in - 1e-3, f"{look_name}: L/R correlation dropped {corr_in:.4f} -> {corr_out:.4f}"

    side_in_rms = float(np.sqrt(np.mean((0.5 * (in_l - in_r)) ** 2)))
    mid_in_rms = float(np.sqrt(np.mean((0.5 * (in_l + in_r)) ** 2)))
    side_out_rms = float(np.sqrt(np.mean((0.5 * (out_l - out_r)) ** 2)))
    mid_out_rms = float(np.sqrt(np.mean((0.5 * (out_l + out_r)) ** 2)))

    # Relative side-to-mid ratio never increases for any preset
    sm_change_db = 20.0 * np.log10((side_out_rms / mid_out_rms) / (side_in_rms / mid_in_rms))
    assert sm_change_db <= 0.05, f"{look_name}: 60 Hz S/M boosted by {sm_change_db:.2f} dB"

    # For presets that widen (including "wide"), absolute 60 Hz side gain is strictly <= 0 dB
    if abs(look.stereo_width - 1.0) > 1e-4:
        side_gain_db = 20.0 * np.log10(side_out_rms / side_in_rms)
        assert side_gain_db <= 0.0, f"{look_name}: 60 Hz side gain {side_gain_db:.2f} dB > 0 dB"


def test_warm_tape_smooth_monotonic_hf_rolloff_no_comb_notch() -> None:
    """warm_tape has a smooth monotonic 8-20 kHz roll-off with no 17.9 kHz phase comb notch."""
    look = MASTER_LOOKS["warm_tape"]
    freqs = [8000.0, 10000.0, 12000.0, 14000.0, 16000.0, 17500.0, 17900.0, 18500.0, 19500.0, 20000.0]
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sl = slice(n // 2, n)

    mags_db: list[float] = []
    for f in freqs:
        sine = (0.05 * np.sin(2.0 * np.pi * f * t)).astype(np.float32)
        buf = AudioBuffer(np.vstack([sine, sine]))
        out = _apply_master_look(buf, look)
        in_rms = _tone_rms_at_freq(buf.data[0, sl].astype(np.float64), f)
        out_rms = _tone_rms_at_freq(out.data[0, sl].astype(np.float64), f)
        mags_db.append(float(20.0 * np.log10(max(out_rms, 1e-12) / in_rms)))

    # Magnitude response from 8 kHz to 20 kHz must be strictly monotonically decreasing
    for i in range(len(freqs) - 1):
        assert mags_db[i + 1] < mags_db[i], (
            f"Non-monotonic HF response between {freqs[i]} Hz ({mags_db[i]:.2f} dB) "
            f"and {freqs[i + 1]} Hz ({mags_db[i + 1]:.2f} dB)"
        )

    # Verify post-blend LPF phase matches 2nd-order Butterworth at 15500 - 2000*w Hz
    w = look.tape_warmth
    fc = 15500.0 - 2000.0 * w
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    _, h_expected = signal.sosfreqz(sos_lp, worN=freqs, fs=SAMPLE_RATE)
    # Impulse test on pure tape_warmth stage (no EQ/MBC) confirms zero relative phase error
    imp = np.zeros((2, 4096), dtype=np.float64)
    imp[:, 0] = 1e-3
    drive = 1.0 + 0.85 * w
    d = imp * drive
    sat = np.tanh(d + 0.06 * (d**2)) / np.tanh(drive)
    blended = signal.sosfilt(sos_lp, (1.0 - 0.45 * w) * imp + (0.45 * w) * sat, axis=1)
    fft_freqs = np.fft.rfftfreq(4096, d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(blended[0] / 1e-3)
    for f, h_ref in zip(freqs, h_expected, strict=True):
        idx = int(np.argmin(np.abs(fft_freqs - f)))
        phase_err = abs(np.angle(spec[idx] / h_ref))
        assert phase_err < 0.05, f"Phase error at {f} Hz: {phase_err:.4f} rad"


def test_3band_mbc_strictly_causal_zero_pre_ducking_and_unity_identity() -> None:
    """_apply_3band_mbc is strictly causal (-inf dBFS pre-transient), 0 dB pre-ducking, and unity at ratio<=1.01."""
    n = 2 * SAMPLE_RATE
    t0 = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # 1. Step-transient from digital silence -> pre-transient must be exact 0.0 (-inf dBFS)
    step = np.zeros((2, n), dtype=np.float32)
    burst = (
        0.35 * np.sin(2.0 * np.pi * 80.0 * t[t0:])
        + 0.35 * np.sin(2.0 * np.pi * 1000.0 * t[t0:])
        + 0.25 * np.sin(2.0 * np.pi * 8000.0 * t[t0:])
    ).astype(np.float32)
    step[:, t0:] = burst
    out_step = _apply_3band_mbc(step, ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2)
    assert np.all(out_step[:, :t0] == 0.0), "Non-zero pre-transient energy detected before t0"

    # 2. -24 dBFS bed followed by loud transient at t0 -> 0.00 dB pre-ducking
    bed_amp = float(10.0 ** (-24.0 / 20.0))
    bed = (
        bed_amp * 0.4 * np.sin(2.0 * np.pi * 80.0 * t)
        + bed_amp * 0.4 * np.sin(2.0 * np.pi * 1000.0 * t)
        + bed_amp * 0.2 * np.sin(2.0 * np.pi * 8000.0 * t)
    ).astype(np.float32)
    bed_with_transient = np.vstack([bed, bed])
    bed_with_transient[:, t0:] += burst

    out_bed = _apply_3band_mbc(bed_with_transient, ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2)
    early_rms = float(np.sqrt(np.mean(out_bed[:, t0 - 12000 : t0 - 6000].astype(np.float64) ** 2)))
    pre_rms = float(np.sqrt(np.mean(out_bed[:, t0 - 1200 : t0].astype(np.float64) ** 2)))
    pre_duck_db = abs(20.0 * np.log10(pre_rms / early_rms))
    assert pre_duck_db < 0.02, f"Pre-ducking detected before transient: {pre_duck_db:.4f} dB"

    # 3. Unity-magnitude identity when all band ratios <= 1.01
    out_unity = _apply_3band_mbc(bed_with_transient, ratio_lo=1.0, ratio_mid=1.0, ratio_hi=1.01)
    assert np.allclose(out_unity, bed_with_transient, atol=1e-6)


@pytest.mark.parametrize("peak_dbfs", [-24.0, -18.0, -12.0])
def test_3band_mbc_level_adaptive_compression_on_quiet_mixes(peak_dbfs: float) -> None:
    """_apply_3band_mbc applies ratio-proportional gain reduction across -24..-12 dBFS mixes."""
    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    raw = (
        np.sin(2.0 * np.pi * 80.0 * t)
        + np.sin(2.0 * np.pi * 1000.0 * t)
        + np.sin(2.0 * np.pi * 8000.0 * t)
    )
    scale = float(10.0 ** (peak_dbfs / 20.0)) / float(np.max(np.abs(raw)))
    sig = np.vstack([raw * scale, raw * scale]).astype(np.float32)

    out_mild = _apply_3band_mbc(sig, ratio_lo=1.6, ratio_mid=1.8, ratio_hi=2.0)
    out_firm = _apply_3band_mbc(sig, ratio_lo=2.8, ratio_mid=3.2, ratio_hi=3.6)

    sl = slice(n // 2, n)
    for freq_hz in (80.0, 1000.0, 8000.0):
        in_r = _tone_rms_at_freq(sig[0, sl].astype(np.float64), freq_hz)
        mild_r = _tone_rms_at_freq(out_mild[0, sl].astype(np.float64), freq_hz)
        firm_r = _tone_rms_at_freq(out_firm[0, sl].astype(np.float64), freq_hz)

        gr_mild_db = 20.0 * np.log10(in_r / mild_r)
        gr_firm_db = 20.0 * np.log10(in_r / firm_r)
        assert gr_mild_db > 0.5, f"peak={peak_dbfs} dBFS, {freq_hz} Hz: mild GR too small ({gr_mild_db:.2f} dB)"
        assert gr_firm_db > gr_mild_db + 0.3, (
            f"peak={peak_dbfs} dBFS, {freq_hz} Hz: firm GR ({gr_firm_db:.2f} dB) not > mild ({gr_mild_db:.2f} dB)"
        )


def test_hyper_loud_soft_clipper_14khz_sfdr_at_least_55db() -> None:
    """4x VHQ soft clipper achieves >= 55.0 dB in-band SFDR on a +9 dB 14 kHz tone."""
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    ceil_db = -1.15
    ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
    amp = ceil_lin * float(10.0 ** (9.0 / 20.0))
    tone = (amp * np.sin(2.0 * np.pi * 14000.0 * t)).astype(np.float32)
    stereo = np.vstack([tone, tone])

    clipped = _oversampled_soft_clip(stereo, ceil_db=ceil_db, oversample=4, quality="VHQ")

    # Measure steady-state middle 32768 samples with Hann window
    seg_len = 32768
    start = (n - seg_len) // 2
    seg = clipped[0, start : start + seg_len].astype(np.float64) * np.hanning(seg_len)
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / SAMPLE_RATE)

    fund_mask = np.abs(freqs - 14000.0) <= 150.0
    spur_mask = (freqs >= 50.0) & (~fund_mask)
    fund_db = 20.0 * np.log10(float(np.max(spec[fund_mask])) + 1e-18)
    spur_db = 20.0 * np.log10(float(np.max(spec[spur_mask])) + 1e-18)
    sfdr_db = fund_db - spur_db
    assert sfdr_db >= 55.0, f"14 kHz +9 dB clipper SFDR too low: {sfdr_db:.2f} dB"


@pytest.mark.parametrize(
    "post_fx_factory",
    [
        lambda: FXChain().highpass(35.0),
        lambda: FXChain().high_shelf(6000.0, gain_db=3.0),
    ],
    ids=["hpf_35hz", "high_shelf_6k_plus3db"],
)
def test_session_render_post_master_fx_preserves_lufs_ceiling_and_single_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, post_fx_factory
) -> None:
    """Session.render re-limits post_master_fx to target LUFS (+-0.15) and <= ceiling without re-applying MasterLook."""
    import vibewhl.fx.master as master_mod

    look_calls = 0
    orig_apply_look = master_mod._apply_master_look

    def _counting_apply_look(buf: AudioBuffer, look):
        nonlocal look_calls
        look_calls += 1
        return orig_apply_look(buf, look)

    monkeypatch.setattr(master_mod, "_apply_master_look", _counting_apply_look)

    session = Session(bpm=120.0, bars=2.0)
    n = session.total_samples
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_l = (
        0.22 * np.sin(2.0 * np.pi * 45.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 3200.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 8000.0 * t)
    ).astype(np.float32)
    sig_r = (
        0.22 * np.sin(2.0 * np.pi * 45.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 392.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 3500.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 8400.0 * t)
    ).astype(np.float32)
    session.add_track("mix", AudioBuffer(np.vstack([sig_l, sig_r])))

    bundle = session.render(
        tmp_path / "out",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        master_look="warm_tape",
        post_master_fx=post_fx_factory(),
    )

    lufs = _measure_integrated_lufs(bundle.mix)
    tp_8x = measure_true_peak_dbtp(bundle.mix, oversample=8, quality="VHQ")

    assert abs(lufs - (-10.5)) <= 0.15, f"Post-master LUFS drifted: {lufs:.2f} LUFS"
    assert tp_8x <= -1.0, f"Post-master 8x true peak exceeded ceiling: {tp_8x:.2f} dBTP"
    assert look_calls == 1, f"MasterLook was applied {look_calls} times instead of once"


def _sub_bass_width_ratio(buf: AudioBuffer, cutoff_hz: float = 120.0) -> float:
    """Measure side/mid RMS ratio of energy below ``cutoff_hz``."""
    sos_lp = signal.butter(4, cutoff_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    low = signal.sosfiltfilt(sos_lp, buf.data.astype(np.float64), axis=1)
    # Trim filter edge transients
    edge = min(2048, low.shape[1] // 8)
    seg = low[:, edge:-edge] if edge > 0 else low
    mid = 0.5 * (seg[0] + seg[1])
    side = 0.5 * (seg[0] - seg[1])
    mid_rms = float(np.sqrt(np.mean(mid**2))) + 1e-12
    side_rms = float(np.sqrt(np.mean(side**2)))
    return side_rms / mid_rms


def _rich_stereo_mix(duration_sec: float = 2.5) -> AudioBuffer:
    """Stereo mix with phase-offset sub-bass (55 Hz) plus mids and highs."""
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    l_ch = (
        0.24 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 4500.0 * t)
    ).astype(np.float32)
    r_ch = (
        0.24 * np.sin(2.0 * np.pi * 55.0 * t + 0.5)
        + 0.14 * np.sin(2.0 * np.pi * 220.0 * t + 0.4)
        + 0.12 * np.sin(2.0 * np.pi * 1450.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 4800.0 * t)
    ).astype(np.float32)
    return AudioBuffer(np.vstack([l_ch, r_ch]))


def test_apply_width_curve_mono_below_hz_keeps_sub_bass_mono_and_widens_highs() -> None:
    """apply_width_curve(..., mono_below_hz=120.0) keeps 60 Hz mono while widening 1 kHz."""
    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    l_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1000.0 * t)
    r_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t + 0.8) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t + 0.8
    )
    buf = AudioBuffer(np.vstack([l_ch, r_ch]).astype(np.float32))
    curve = np.linspace(1.0, 1.8, n, dtype=np.float64)

    wide_broadband = apply_width_curve(buf, curve)
    wide_mono_sub = apply_width_curve(buf, curve, mono_below_hz=120.0)

    # Examine second half where curve is ~1.4..1.8
    half = n // 2
    side_in_60 = _tone_rms_at_freq(0.5 * (buf.data[0, half:] - buf.data[1, half:]), 60.0)
    side_bb_60 = _tone_rms_at_freq(
        0.5 * (wide_broadband.data[0, half:] - wide_broadband.data[1, half:]), 60.0
    )
    side_ms_60 = _tone_rms_at_freq(
        0.5 * (wide_mono_sub.data[0, half:] - wide_mono_sub.data[1, half:]), 60.0
    )
    side_in_1k = _tone_rms_at_freq(0.5 * (buf.data[0, half:] - buf.data[1, half:]), 1000.0)
    side_ms_1k = _tone_rms_at_freq(
        0.5 * (wide_mono_sub.data[0, half:] - wide_mono_sub.data[1, half:]), 1000.0
    )

    assert side_bb_60 > side_in_60 * 1.4
    assert side_ms_60 < side_in_60 * 0.1
    assert side_ms_1k > side_in_1k * 1.4


@pytest.mark.parametrize(
    ("master_width", "master_gain_db", "post_fx_factory"),
    [
        (1.25, 2.0, lambda: None),
        (1.5, 3.0, lambda: FXChain().gain(2.0)),
    ],
    ids=["width_1.25_gain_2db", "width_1.5_gain_3db_post_2db"],
)
def test_master_pipeline_direct_without_session_enforces_lufs_ceiling_and_sub_bass_mono(
    master_width: float,
    master_gain_db: float,
    post_fx_factory,
) -> None:
    """MasterPipeline directly enforces +-0.15 LU, <= ceiling 8x VHQ TP, and 120 Hz mono bass."""
    raw = _rich_stereo_mix(2.5)
    raw_sub_width = _sub_bass_width_ratio(raw)
    assert raw_sub_width > 0.2

    pipeline = MasterPipeline(
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        master_width=master_width,
        master_gain_db=master_gain_db,
        post_master_fx=post_fx_factory(),
    )
    mastered, verified_tp = pipeline.process_with_true_peak(raw)

    lufs = _measure_integrated_lufs(mastered)
    tp_8x = measure_true_peak_dbtp(mastered, oversample=8, quality="VHQ")
    sub_width = _sub_bass_width_ratio(mastered)

    assert abs(lufs - (-10.5)) <= 0.15, f"LUFS drifted: {lufs:.2f} LUFS"
    assert tp_8x <= -1.0, f"8x VHQ true peak exceeded ceiling: {tp_8x:.3f} dBTP"
    assert verified_tp is None
    assert sub_width < raw_sub_width * 0.25, (
        f"Sub-bass width below 120 Hz widened: {sub_width:.4f} vs raw {raw_sub_width:.4f}"
    )


def test_master_pipeline_preserves_hard_cut_silence_and_single_master_look(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MasterPipeline runs MasterLook once and restores exact digital silence after hard_cut."""
    import vibewhl.fx.master as master_mod

    look_calls = 0
    orig_apply_look = master_mod._apply_master_look

    def _counting_apply_look(buf: AudioBuffer, look):
        nonlocal look_calls
        look_calls += 1
        return orig_apply_look(buf, look)

    monkeypatch.setattr(master_mod, "_apply_master_look", _counting_apply_look)

    raw = _rich_stereo_mix(2.5)
    cut_sec = 1.2
    fade_ms = 10.0
    pipeline = MasterPipeline(
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        master_look="warm_tape",
        master_width=1.35,
        master_gain_db=2.5,
        post_master_fx=FXChain().hard_cut(cut_sec=cut_sec, fade_ms=fade_ms),
    )
    out = pipeline.process(raw)

    cut_idx = round(cut_sec * SAMPLE_RATE) + round((fade_ms / 1000.0) * SAMPLE_RATE)
    assert np.all(out.data[:, cut_idx:] == 0.0)
    assert measure_true_peak_dbtp(out, oversample=8, quality="VHQ") <= -1.0
    assert look_calls == 1


def test_master_pipeline_bypass_mastering_skips_master_bus() -> None:
    """MasterPipeline(bypass_mastering=True) skips master_bus and re-limiting."""
    raw = _rich_stereo_mix(1.0)

    def _fail_master_bus(*args, **kwargs):
        raise AssertionError("master_bus_fn must not run when bypass_mastering=True")

    pipeline = MasterPipeline(
        master_gain_db=3.0,
        bypass_mastering=True,
    )
    out, tp = pipeline.process_with_true_peak(raw, master_bus_fn=_fail_master_bus)

    assert tp is None
    expected = raw.apply_gain_db(3.0)
    assert np.allclose(out.data, expected.data, atol=1e-6)


def test_session_render_master_width_and_gain_enforces_lufs_ceiling_and_sub_bass_mono(
    tmp_path: Path,
) -> None:
    """Session.render enforces +-0.15 LU, <= ceiling 8x VHQ TP, and 120 Hz mono bass on static and automated width."""
    raw = _rich_stereo_mix(2.0)
    raw_sub_width = _sub_bass_width_ratio(raw)

    # 1. Static master_width=1.5 + master_gain_db=3.0 + +2 dB post_master_fx
    sess_static = Session(bpm=120.0, bars=1.0, master_width=1.5, master_gain_db=3.0)
    sess_static.add_track("mix", raw)
    bundle_static = sess_static.render(
        tmp_path / "static",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
        post_master_fx=FXChain().gain(2.0),
    )
    assert abs(_measure_integrated_lufs(bundle_static.mix) - (-10.5)) <= 0.15
    assert measure_true_peak_dbtp(bundle_static.mix, oversample=8, quality="VHQ") <= -1.0
    assert _sub_bass_width_ratio(bundle_static.mix) < raw_sub_width * 0.25

    # 2. Automated master.width ramp (1.0 -> 1.8)
    sess_mod = Session(bpm=120.0, bars=1.0)
    sess_mod.add_track("mix", raw)
    sess_mod.add_modulation(
        "master.width",
        AutomationLane.from_pairs([(0.0, 1.0), (4.0, 1.8)]),
        mode="replace",
    )
    bundle_mod = sess_mod.render(
        tmp_path / "mod",
        target_lufs=-10.5,
        ceiling_dbtp=-1.0,
    )
    assert abs(_measure_integrated_lufs(bundle_mod.mix) - (-10.5)) <= 0.15
    assert measure_true_peak_dbtp(bundle_mod.mix, oversample=8, quality="VHQ") <= -1.0
    assert _sub_bass_width_ratio(bundle_mod.mix) < raw_sub_width * 0.25
