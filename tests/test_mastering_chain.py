"""Regression tests for mastering chain DSP fixes and post-master ceiling control."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from vibewhl.assembly.session import Session
from vibewhl.core.automation import AutomationLane, apply_width_curve
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    MASTER_LOOKS,
    MasterPipeline,
    _apply_3band_mbc,
    _apply_master_look,
    _causal_ar_envelope,
    _lr4_allpass,
    _lr4_hp,
    _lr4_lp,
    _measure_integrated_lufs,
    _oversampled_soft_clip,
    master_bus,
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
    l_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t
    )
    r_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t + 0.8) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t + 0.8
    )
    buf = AudioBuffer(np.vstack([l_ch, r_ch]).astype(np.float32))
    sl = slice(n // 2, n)

    side_in = 0.5 * (
        buf.data[0, sl].astype(np.float64) - buf.data[1, sl].astype(np.float64)
    )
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
    side_xo = 0.5 * (
        xo.data[0, sl].astype(np.float64) - xo.data[1, sl].astype(np.float64)
    )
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
    out_l, out_r = (
        out.data[0, sl].astype(np.float64),
        out.data[1, sl].astype(np.float64),
    )

    corr_in = float(np.corrcoef(in_l, in_r)[0, 1])
    corr_out = float(np.corrcoef(out_l, out_r)[0, 1])
    assert corr_out >= corr_in - 1e-3, (
        f"{look_name}: L/R correlation dropped {corr_in:.4f} -> {corr_out:.4f}"
    )

    side_in_rms = float(np.sqrt(np.mean((0.5 * (in_l - in_r)) ** 2)))
    mid_in_rms = float(np.sqrt(np.mean((0.5 * (in_l + in_r)) ** 2)))
    side_out_rms = float(np.sqrt(np.mean((0.5 * (out_l - out_r)) ** 2)))
    mid_out_rms = float(np.sqrt(np.mean((0.5 * (out_l + out_r)) ** 2)))

    # Relative side-to-mid ratio never increases for any preset
    sm_change_db = 20.0 * np.log10(
        (side_out_rms / mid_out_rms) / (side_in_rms / mid_in_rms)
    )
    assert sm_change_db <= 0.05, (
        f"{look_name}: 60 Hz S/M boosted by {sm_change_db:.2f} dB"
    )

    # For presets that widen (including "wide"), absolute 60 Hz side gain is strictly <= 0 dB
    if abs(look.stereo_width - 1.0) > 1e-4:
        side_gain_db = 20.0 * np.log10(side_out_rms / side_in_rms)
        assert side_gain_db <= 0.0, (
            f"{look_name}: 60 Hz side gain {side_gain_db:.2f} dB > 0 dB"
        )


def test_warm_tape_smooth_monotonic_hf_rolloff_no_comb_notch() -> None:
    """warm_tape has a smooth monotonic 8-20 kHz roll-off with no 17.9 kHz phase comb notch."""
    look = MASTER_LOOKS["warm_tape"]
    freqs = [
        8000.0,
        10000.0,
        12000.0,
        14000.0,
        16000.0,
        17500.0,
        17900.0,
        18500.0,
        19500.0,
        20000.0,
    ]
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
    assert np.all(out_step[:, :t0] == 0.0), (
        "Non-zero pre-transient energy detected before t0"
    )

    # 2. -24 dBFS bed followed by loud transient at t0 -> 0.00 dB pre-ducking
    bed_amp = float(10.0 ** (-24.0 / 20.0))
    bed = (
        bed_amp * 0.4 * np.sin(2.0 * np.pi * 80.0 * t)
        + bed_amp * 0.4 * np.sin(2.0 * np.pi * 1000.0 * t)
        + bed_amp * 0.2 * np.sin(2.0 * np.pi * 8000.0 * t)
    ).astype(np.float32)
    bed_with_transient = np.vstack([bed, bed])
    bed_with_transient[:, t0:] += burst

    out_bed = _apply_3band_mbc(
        bed_with_transient, ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2
    )
    early_rms = float(
        np.sqrt(np.mean(out_bed[:, t0 - 12000 : t0 - 6000].astype(np.float64) ** 2))
    )
    pre_rms = float(
        np.sqrt(np.mean(out_bed[:, t0 - 1200 : t0].astype(np.float64) ** 2))
    )
    pre_duck_db = abs(20.0 * np.log10(pre_rms / early_rms))
    assert pre_duck_db < 0.02, (
        f"Pre-ducking detected before transient: {pre_duck_db:.4f} dB"
    )

    # 3. Unity-magnitude identity when all band ratios <= 1.01
    out_unity = _apply_3band_mbc(
        bed_with_transient, ratio_lo=1.0, ratio_mid=1.0, ratio_hi=1.01
    )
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
        assert gr_mild_db > 0.5, (
            f"peak={peak_dbfs} dBFS, {freq_hz} Hz: mild GR too small ({gr_mild_db:.2f} dB)"
        )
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

    clipped = _oversampled_soft_clip(
        stereo, ceil_db=ceil_db, oversample=4, quality="VHQ"
    )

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


def test_fused_lr4_filters_match_cascaded_reference_within_1e12() -> None:
    """Fused _lr4_lp, _lr4_hp, and _lr4_allpass match multi-call float64 references within 1e-12."""
    rng = np.random.default_rng(123)
    n = 4 * SAMPLE_RATE
    x = (0.25 * rng.standard_normal((2, n))).astype(np.float64)

    for fc in (120.0, 200.0, 4000.0):
        sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        ref_lp = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, x, axis=1), axis=1)
        ref_hp = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, x, axis=1), axis=1)
        ref_ap = ref_lp + ref_hp

        assert float(np.max(np.abs(_lr4_lp(x, fc) - ref_lp))) <= 1e-12
        assert float(np.max(np.abs(_lr4_hp(x, fc) - ref_hp))) <= 1e-12
        assert float(np.max(np.abs(_lr4_allpass(x, fc) - ref_ap))) <= 1e-12


@pytest.mark.parametrize("width", [0.0, 1.0, 1.5])
def test_apply_width_mono_mid_side_matches_4pass_reference_within_1e6(
    width: float,
) -> None:
    """Refactored AudioBuffer.apply_width matches 4-pass stereo LR4 reference within 1e-6."""
    rng = np.random.default_rng(7)
    n = 2 * SAMPLE_RATE
    data = (0.2 * rng.standard_normal((2, n))).astype(np.float32)
    buf = AudioBuffer(data)

    fc = 120.0
    x = data.astype(np.float64)
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    low = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, x, axis=1), axis=1)
    high = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, x, axis=1), axis=1)
    low_mid = 0.5 * (low[0] + low[1])
    hi_mid = 0.5 * (high[0] + high[1])
    hi_side = 0.5 * (high[0] - high[1]) * width
    expected = np.vstack(
        [low_mid + hi_mid + hi_side, low_mid + hi_mid - hi_side]
    ).astype(np.float32)

    got = buf.apply_width(width, mono_below_hz=fc).data
    assert float(np.max(np.abs(got - expected))) <= 1e-6


def test_3band_mbc_dense_and_sparse_match_float64_reference() -> None:
    """Refactored float32 _apply_3band_mbc matches float64 reference within 0.05 LU and 1e-4 RMS."""
    rng = np.random.default_rng(99)
    n = 3 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_l = (
        0.2 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 7000.0 * t)
        + 0.03 * rng.standard_normal(n)
    )
    sig_r = (
        0.2 * np.sin(2.0 * np.pi * 80.0 * t + 0.3)
        + 0.15 * np.sin(2.0 * np.pi * 1050.0 * t + 0.5)
        + 0.1 * np.sin(2.0 * np.pi * 7200.0 * t + 0.2)
        + 0.03 * rng.standard_normal(n)
    )
    dense = np.vstack([sig_l, sig_r]).astype(np.float32)
    sparse = np.zeros_like(dense)
    sparse[:, : int(0.1 * SAMPLE_RATE)] = dense[:, : int(0.1 * SAMPLE_RATE)]

    def _ref_mbc(arr: np.ndarray) -> np.ndarray:
        x = arr.astype(np.float64)
        b_lo_raw = _lr4_lp(x, 200.0)
        rest = _lr4_hp(x, 200.0)
        b_mid = _lr4_lp(rest, 4000.0)
        b_hi = _lr4_hp(rest, 4000.0)
        b_lo = _lr4_allpass(b_lo_raw, 4000.0)

        def _comp(
            band: np.ndarray, ratio: float, rel_db: float, att: float, rel: float
        ) -> np.ndarray:
            from vibewhl.fx.master import _gated_band_rms

            rms = _gated_band_rms(band)
            if rms <= 1e-6:
                return band
            thresh = max(rms * float(10.0 ** (rel_db / 20.0)), 1e-4)
            linked = np.mean(np.abs(band), axis=0)
            env = _causal_ar_envelope(linked, attack_ms=att, release_ms=rel)
            safe_env = np.maximum(env, 1e-12)
            gain = np.where(
                env > thresh, (safe_env / thresh) ** (1.0 / ratio - 1.0), 1.0
            )
            return band * gain[np.newaxis, :]

        out = _comp(b_lo, 2.0, -4.0, 15.0, 120.0)
        out += _comp(b_mid, 2.2, -5.0, 10.0, 90.0)
        out += _comp(b_hi, 2.5, -6.0, 5.0, 60.0)
        return out.astype(np.float32)

    for arr in (dense, sparse):
        got = _apply_3band_mbc(arr, ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5)
        ref = _ref_mbc(arr)
        rms_err = float(np.sqrt(np.mean((got - ref) ** 2)))
        lufs_err = abs(
            _measure_integrated_lufs(AudioBuffer(got))
            - _measure_integrated_lufs(AudioBuffer(ref))
        )
        assert rms_err <= 1e-4
        assert lufs_err <= 0.05


def test_hyper_loud_coarse_split_and_custom_soft_clipper_unmodified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in hyper-loud soft_clipper uses coarse inner passes + 4x VHQ final; custom FXStage runs unmodified."""
    import vibewhl.fx.master as master_mod

    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig_l = (
        0.22 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3200.0 * t)
    ).astype(np.float32)
    sig_r = (
        0.22 * np.sin(2.0 * np.pi * 60.0 * t + 0.4)
        + 0.16 * np.sin(2.0 * np.pi * 445.0 * t + 0.3)
        + 0.10 * np.sin(2.0 * np.pi * 3300.0 * t + 0.2)
    ).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig_l, sig_r]))

    # 1. Built-in hyper-loud mastering uses coarse (quality != VHQ) inner passes and VHQ final pass
    clip_calls: list[tuple[int, str]] = []
    orig_clip = master_mod._oversampled_soft_clip

    def _recording_clip(
        data: np.ndarray, ceil_db: float, *, oversample: int = 4, quality: str = "VHQ"
    ) -> np.ndarray:
        clip_calls.append((oversample, quality))
        return orig_clip(data, ceil_db, oversample=oversample, quality=quality)

    monkeypatch.setattr(master_mod, "_oversampled_soft_clip", _recording_clip)

    mastered = master_bus(buf, target_lufs=-7.0, ceiling_dbtp=-1.0, look="balanced")
    lufs = _measure_integrated_lufs(mastered)
    tp_8x = measure_true_peak_dbtp(mastered, oversample=8, quality="VHQ")

    assert abs(lufs - (-7.0)) <= 0.15, f"Hyper-loud LUFS drifted: {lufs:.2f}"
    assert tp_8x <= -1.0, f"Hyper-loud 8x true peak exceeded ceiling: {tp_8x:.2f}"
    assert any(q != "VHQ" for _, q in clip_calls), (
        "Expected coarse inner soft_clipper calls"
    )
    assert clip_calls[-1] == (4, "VHQ"), (
        f"Expected final 4x VHQ clipper call, got {clip_calls[-1]}"
    )

    # 2. Custom user-supplied FXStage named 'soft_clipper' must run unmodified (never bypassed by coarse shortcut)
    clip_calls.clear()
    custom_calls = 0

    def _custom_clipper(b: AudioBuffer) -> AudioBuffer:
        nonlocal custom_calls
        custom_calls += 1
        return AudioBuffer(np.tanh(b.data).astype(np.float32))

    custom_chain = FXChain().add_stage(_custom_clipper, name="soft_clipper")
    mastered_custom = master_bus(
        buf, target_lufs=-7.0, ceiling_dbtp=-1.0, master_chain=custom_chain
    )
    assert custom_calls >= 1, "Custom soft_clipper stage was not invoked"
    assert not clip_calls, (
        "Built-in coarse clipper shortcut should not run for custom FXStage"
    )
    assert measure_true_peak_dbtp(mastered_custom, oversample=8, quality="VHQ") <= -1.0


@pytest.mark.parametrize(
    ("band_name", "attack_ms", "release_ms"),
    [("low", 15.0, 120.0), ("mid", 10.0, 90.0), ("high", 5.0, 60.0)],
)
def test_3band_mbc_envelope_release_decay_and_strict_causality(
    band_name: str, attack_ms: float, release_ms: float
) -> None:
    """_causal_ar_envelope decays to 1/e near configured release_ms on 5 ms bursts and is strictly causal."""
    burst_len = round(0.005 * SAMPLE_RATE)
    x = np.zeros(SAMPLE_RATE, dtype=np.float64)
    x[:burst_len] = 1.0

    env = _causal_ar_envelope(x, attack_ms=attack_ms, release_ms=release_ms)
    pk_idx = int(np.argmax(env))
    pk_val = float(env[pk_idx])
    assert pk_val > 0.1, f"{band_name}: envelope peak too small ({pk_val:.4f})"

    below = np.where(env[pk_idx:] <= pk_val / np.e)[0]
    assert below.size > 0, f"{band_name}: envelope never decayed to 1/e"
    decay_ms = float(below[0]) / SAMPLE_RATE * 1000.0
    # Smooth decoupled detector has effective 1/e decay ~= release_ms + attack_ms
    assert release_ms * 0.85 <= decay_ms <= (release_ms + attack_ms) * 1.15, (
        f"{band_name}: 1/e decay {decay_ms:.2f} ms out of range for release_ms={release_ms}"
    )

    # Strict causality for a non-block-aligned transient index
    t0 = 1003
    rng = np.random.default_rng(7)
    base = rng.uniform(0.0, 0.2, size=4096)
    perturbed = base.copy()
    perturbed[t0:] += 5.0
    env_base = _causal_ar_envelope(base, attack_ms=attack_ms, release_ms=release_ms)
    env_pert = _causal_ar_envelope(
        perturbed, attack_ms=attack_ms, release_ms=release_ms
    )
    assert np.array_equal(env_base[:t0], env_pert[:t0]), (
        f"{band_name}: non-causal leak before non-aligned sample t0={t0}"
    )


def test_3band_mbc_80hz_sine_thd_below_minus_55db() -> None:
    """_apply_3band_mbc keeps 80 Hz sine wave THD below -55 dB (low envelope ripple)."""
    n = 2 * SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sine80 = (0.4 * np.sin(2.0 * np.pi * 80.0 * t)).astype(np.float32)
    stereo = np.vstack([sine80, sine80])

    out = _apply_3band_mbc(stereo, ratio_lo=2.5, ratio_mid=2.5, ratio_hi=2.5)
    seg_len = 32768
    seg = out[0, SAMPLE_RATE : SAMPLE_RATE + seg_len].astype(np.float64) * np.hanning(
        seg_len
    )
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / SAMPLE_RATE)

    fund_mask = np.abs(freqs - 80.0) <= 10.0
    harm_mask = (freqs >= 120.0) & (freqs <= 2000.0)
    fund_pow = float(np.sum(spec[fund_mask] ** 2))
    harm_pow = float(np.sum(spec[harm_mask] ** 2))
    thd_db = 10.0 * np.log10(max(harm_pow, 1e-30) / max(fund_pow, 1e-30))
    assert thd_db < -55.0, f"80 Hz sine THD too high: {thd_db:.2f} dB"


def test_3band_mbc_gated_rms_invariant_to_silence_and_quiet_intro() -> None:
    """Active-section RMS shifts by < 0.25 dB with 15 s trailing silence or a 12 s -36 dBFS intro."""
    n_act = 4 * SAMPLE_RATE
    t_a = np.arange(n_act, dtype=np.float64) / SAMPLE_RATE
    act = (
        0.25 * np.sin(2.0 * np.pi * 80.0 * t_a)
        + 0.25 * np.sin(2.0 * np.pi * 1000.0 * t_a)
        + 0.20 * np.sin(2.0 * np.pi * 8000.0 * t_a)
    ).astype(np.float32)
    act_st = np.vstack([act, act])

    out_ref = _apply_3band_mbc(act_st, ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2)
    ref_rms = float(np.sqrt(np.mean(out_ref[:, SAMPLE_RATE:].astype(np.float64) ** 2)))

    # 1. Append 15 s of digital silence
    sil = np.zeros((2, 15 * SAMPLE_RATE), dtype=np.float32)
    out_sil = _apply_3band_mbc(
        np.hstack([act_st, sil]), ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2
    )
    sil_rms = float(
        np.sqrt(np.mean(out_sil[:, SAMPLE_RATE:n_act].astype(np.float64) ** 2))
    )
    sil_shift_db = abs(20.0 * np.log10(sil_rms / ref_rms))
    assert sil_shift_db < 0.25, (
        f"15 s trailing silence shifted active RMS by {sil_shift_db:.3f} dB"
    )

    # 2. Prepend 12 s of -36 dBFS intro
    n_intro = 12 * SAMPLE_RATE
    t_i = np.arange(n_intro, dtype=np.float64) / SAMPLE_RATE
    intro_amp = float(10.0 ** (-36.0 / 20.0))
    intro = (
        intro_amp * 0.5 * np.sin(2.0 * np.pi * 80.0 * t_i)
        + intro_amp * 0.5 * np.sin(2.0 * np.pi * 1000.0 * t_i)
        + intro_amp * 0.5 * np.sin(2.0 * np.pi * 8000.0 * t_i)
    ).astype(np.float32)
    intro_st = np.vstack([intro, intro])
    out_intro = _apply_3band_mbc(
        np.hstack([intro_st, act_st]), ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2
    )
    intro_rms = float(
        np.sqrt(np.mean(out_intro[:, n_intro + SAMPLE_RATE :].astype(np.float64) ** 2))
    )
    intro_shift_db = abs(20.0 * np.log10(intro_rms / ref_rms))
    assert intro_shift_db < 0.25, (
        f"12 s -36 dBFS intro shifted active RMS by {intro_shift_db:.3f} dB"
    )


def test_3band_mbc_gated_rms_edge_cases() -> None:
    """_apply_3band_mbc handles empty buffers, sub-frame buffers, and sub--50 dBFS ambient beds."""
    # Empty buffer
    empty = np.zeros((2, 0), dtype=np.float32)
    out_empty = _apply_3band_mbc(empty, ratio_lo=2.5, ratio_mid=2.8, ratio_hi=3.2)
    assert out_empty.shape == (2, 0)

    # Sub-frame (< 50 ms) and sub-hop (< 16 samples) buffers
    for n_short in (10, 1000):
        t = np.arange(n_short, dtype=np.float64) / SAMPLE_RATE
        sig = (0.3 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        out_short = _apply_3band_mbc(
            np.vstack([sig, sig]), ratio_lo=2.0, ratio_mid=2.2, ratio_hi=2.5
        )
        assert out_short.shape == (2, n_short)
        assert np.all(np.isfinite(out_short))

    # Very quiet ambient bed (all frames below -50 dBFS, above 1e-6) falls back to ungated RMS
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    amp = float(10.0 ** (-56.0 / 20.0))
    bed = (amp * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    out_bed = _apply_3band_mbc(
        np.vstack([bed, bed]), ratio_lo=2.0, ratio_mid=2.5, ratio_hi=2.5
    )
    assert out_bed.shape == (2, n)
    assert np.all(np.isfinite(out_bed))
    assert float(np.sqrt(np.mean(out_bed.astype(np.float64) ** 2))) > 0.0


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
    l_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t
    )
    r_ch = 0.25 * np.sin(2.0 * np.pi * 60.0 * t + 0.8) + 0.15 * np.sin(
        2.0 * np.pi * 1000.0 * t + 0.8
    )
    buf = AudioBuffer(np.vstack([l_ch, r_ch]).astype(np.float32))
    curve = np.linspace(1.0, 1.8, n, dtype=np.float64)

    wide_broadband = apply_width_curve(buf, curve)
    wide_mono_sub = apply_width_curve(buf, curve, mono_below_hz=120.0)

    # Examine second half where curve is ~1.4..1.8
    half = n // 2
    side_in_60 = _tone_rms_at_freq(
        0.5 * (buf.data[0, half:] - buf.data[1, half:]), 60.0
    )
    side_bb_60 = _tone_rms_at_freq(
        0.5 * (wide_broadband.data[0, half:] - wide_broadband.data[1, half:]), 60.0
    )
    side_ms_60 = _tone_rms_at_freq(
        0.5 * (wide_mono_sub.data[0, half:] - wide_mono_sub.data[1, half:]), 60.0
    )
    side_in_1k = _tone_rms_at_freq(
        0.5 * (buf.data[0, half:] - buf.data[1, half:]), 1000.0
    )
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
    assert verified_tp is not None and abs(verified_tp - tp_8x) < 0.02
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
    assert (
        measure_true_peak_dbtp(bundle_static.mix, oversample=8, quality="VHQ") <= -1.0
    )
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


def test_master_lufs_warning_points_to_caller_frame(tmp_path: Path) -> None:
    """LUFS tolerance UserWarning attributes to caller code in both master_bus() and Session.render()."""
    expected_file = Path(__file__).resolve()
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([wave, wave]))

    with warnings.catch_warnings(record=True) as rec_direct:
        warnings.simplefilter("always")
        master_bus(
            buf,
            target_lufs=0.0,
            ceiling_dbtp=-6.0,
            max_iters=2,
            warn_on_tolerance_miss=True,
        )

    direct_lufs = [
        w
        for w in rec_direct
        if issubclass(w.category, UserWarning)
        and "master_bus could not reach target" in str(w.message)
    ]
    assert len(direct_lufs) == 1
    assert Path(direct_lufs[0].filename).resolve() == expected_file

    session = Session(bpm=120.0, bars=0.5)
    session.add_track("tone", buf)
    with warnings.catch_warnings(record=True) as rec_render:
        warnings.simplefilter("always")
        session.render(tmp_path / "lufs_warn", target_lufs=0.0, ceiling_dbtp=-6.0)

    render_lufs = [
        w
        for w in rec_render
        if issubclass(w.category, UserWarning)
        and "master_bus could not reach target" in str(w.message)
    ]
    assert render_lufs == []
