"""Clean-room stompbox, creative delay, step filter, and analog media FX stages (#26)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _get_jit_kernel,
    oversampled_process,
    resample_grain_kaiser_sinc,
    safe_sosfilt,
    safe_sosfiltfilt,
    validate_oversample,
)
from vibewhl.fx.validation import validate_hz, validate_range, validate_time

STOMPBOX_DRIVE_MODELS: frozenset[str] = frozenset({"overdrive", "distortion", "fuzz"})
AUTO_WAH_MODES: frozenset[str] = frozenset({"bandpass", "lowpass"})

_RATE_BEATS: dict[str, float] = {
    "1n": 4.0,
    "2n": 2.0,
    "4n": 1.0,
    "8n": 0.5,
    "8t": 1.0 / 3.0,
    "16n": 0.25,
    "16t": 1.0 / 6.0,
    "32n": 0.125,
}


def _svf_modulated_filter_kernel(
    x: np.ndarray,
    fc_clip: np.ndarray,
    inv_q: float,
    is_bandpass: bool,
    sr: float,
) -> np.ndarray:
    """Per-sample time-varying 2-pole SVF recurrence kernel (lazily Numba-compiled)."""
    n = x.shape[1]
    out = np.empty((2, n), dtype=np.float64)
    pi_over_sr = math.pi / sr
    for ch in range(2):
        ic1 = 0.0
        ic2 = 0.0
        for i in range(n):
            g = math.tan(pi_over_sr * fc_clip[i])
            a1 = 1.0 / (1.0 + g * (g + inv_q))
            a2 = g * a1
            a3 = g * a2
            v0 = x[ch, i]
            v3 = v0 - ic2
            v1 = a1 * ic1 + a2 * v3
            v2 = ic2 + a2 * ic1 + a3 * v3
            ic1 = 2.0 * v1 - ic1
            ic2 = 2.0 * v2 - ic2
            out[ch, i] = v1 if is_bandpass else v2
    return out


def _svf_modulated_filter(
    x: np.ndarray,
    cutoff_hz: np.ndarray,
    resonance: float,
    mode: str = "bandpass",
) -> np.ndarray:
    """Per-sample time-varying resonant 2-pole SVF (lowpass or bandpass) on (2, N) float64."""
    q = max(0.5, float(resonance))
    inv_q = 1.0 / q
    fc_clip = np.ascontiguousarray(
        np.clip(cutoff_hz, 40.0, 0.42 * SAMPLE_RATE), dtype=np.float64
    )
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    kernel = _get_jit_kernel(_svf_modulated_filter_kernel)
    return np.asarray(
        kernel(x_c, fc_clip, inv_q, mode == "bandpass", float(SAMPLE_RATE)),
        dtype=np.float64,
    )


def auto_wah(
    buf: AudioBuffer,
    *,
    sensitivity: float = 0.65,
    min_hz: float = 300.0,
    max_hz: float = 3200.0,
    resonance: float = 4.0,
    attack_ms: float = 8.0,
    release_ms: float = 120.0,
    mode: Literal["bandpass", "lowpass"] = "bandpass",
    mix: float = 1.0,
) -> AudioBuffer:
    """Envelope-following resonant auto-wah pedal."""
    sens = validate_range("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
    f_lo = validate_hz("min_hz", min_hz)
    f_hi = validate_hz("max_hz", max_hz)
    if f_hi <= f_lo:
        raise ValueError("auto_wah max_hz must be greater than min_hz")
    res = validate_range("resonance", resonance, min_value=0.5, max_value=16.0)
    att = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
    rel = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
    mode_key = str(mode).strip().lower()
    if mode_key not in AUTO_WAH_MODES:
        raise ValueError(
            f"auto_wah mode must be one of {sorted(AUTO_WAH_MODES)}, got {mode!r}"
        )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    hop = 64
    n_blk = (n + hop - 1) // hop
    pad = n_blk * hop - n
    peak = np.maximum(np.abs(dry[0]), np.abs(dry[1]))
    if pad:
        peak = np.pad(peak, (0, pad))
    blk = peak.reshape(n_blk, hop).max(axis=1)

    dt = hop / float(SAMPLE_RATE)
    att_c = math.exp(-dt / max(1e-4, att * 1e-3))
    rel_c = math.exp(-dt / max(1e-4, rel * 1e-3))
    env = np.empty(n_blk, dtype=np.float64)
    y = 0.0
    for i in range(n_blk):
        v = float(blk[i])
        y = att_c * y + (1.0 - att_c) * v if v > y else rel_c * y + (1.0 - rel_c) * v
        env[i] = y

    norm = np.clip(env * (1.0 + 4.0 * sens), 0.0, 1.0)
    centers = (np.arange(n_blk, dtype=np.float64) + 0.5) * hop
    mod = np.interp(np.arange(n, dtype=np.float64), centers, norm)
    fc = f_lo * np.power(f_hi / f_lo, mod)
    wet = _svf_modulated_filter(dry, fc, res, mode=mode_key)
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def wah_wah(
    buf: AudioBuffer,
    *,
    position: float = 0.5,
    min_hz: float = 350.0,
    max_hz: float = 2600.0,
    resonance: float = 5.0,
    lfo_rate_hz: float = 0.0,
    lfo_depth: float = 0.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Resonant pedal wah-wah with static pedal position and optional LFO sweep."""
    pos = validate_range("position", position, min_value=0.0, max_value=1.0)
    f_lo = validate_hz("min_hz", min_hz)
    f_hi = validate_hz("max_hz", max_hz)
    if f_hi <= f_lo:
        raise ValueError("wah_wah max_hz must be greater than min_hz")
    res = validate_range("resonance", resonance, min_value=0.5, max_value=16.0)
    rate = validate_range(
        "lfo_rate_hz", lfo_rate_hz, min_value=0.0, max_value=12.0, unit="Hz"
    )
    depth = validate_range("lfo_depth", lfo_depth, min_value=0.0, max_value=1.0)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    if rate > 0.0 and depth > 0.0:
        sweep = np.clip(pos + 0.5 * depth * np.sin(2.0 * np.pi * rate * t), 0.0, 1.0)
    else:
        sweep = np.full(n, pos, dtype=np.float64)
    fc = f_lo * np.power(f_hi / f_lo, sweep)
    wet = _svf_modulated_filter(dry, fc, res, mode="bandpass")
    out = (1.0 - m) * dry + m * (0.35 * dry + 0.85 * wet)
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def _octaver_polyblep_kernel(
    filt: np.ndarray,
    env: np.ndarray,
    prev_filt: float,
    count_init: int,
    do_s1: bool,
    do_s2: bool,
    out_s1: np.ndarray,
    out_s2: np.ndarray,
) -> tuple[float, int]:
    """Fused fractional zero-crossing PolyBLEP flip-flop divider (lazily Numba-compiled)."""
    n = filt.shape[0]
    pf = prev_filt
    cnt = count_init
    st1 = 1.0 if (cnt & 1) == 0 else -1.0
    st2 = 1.0 if (cnt & 2) == 0 else -1.0
    for i in range(n):
        f_cur = float(filt[i])
        if pf < 0.0 and f_cur >= 0.0:
            cnt += 1
            new_st1 = 1.0 if (cnt & 1) == 0 else -1.0
            new_st2 = 1.0 if (cnt & 2) == 0 else -1.0
            denom = f_cur - pf
            d = (-pf / denom) if abs(denom) > 1e-12 else 0.5
            if d < 0.0:
                d = 0.0
            elif d > 1.0:
                d = 1.0
            one_m_d2 = (1.0 - d) * (1.0 - d)
            d2 = d * d
            if do_s1:
                step1 = new_st1 - st1
                if step1 != 0.0 and i > 0:
                    out_s1[i - 1] += np.float32(0.5 * step1 * one_m_d2)
                st1 = new_st1
                out_s1[i] = np.float32(st1 - 0.5 * step1 * d2)
            if do_s2:
                step2 = new_st2 - st2
                if step2 != 0.0 and i > 0:
                    out_s2[i - 1] += np.float32(0.5 * step2 * one_m_d2)
                st2 = new_st2
                out_s2[i] = np.float32(st2 - 0.5 * step2 * d2)
        else:
            if do_s1:
                out_s1[i] = np.float32(st1)
            if do_s2:
                out_s2[i] = np.float32(st2)
        pf = f_cur
    if do_s1:
        for i in range(n):
            out_s1[i] = out_s1[i] * env[i] * np.float32(1.4)
    if do_s2:
        for i in range(n):
            out_s2[i] = out_s2[i] * env[i] * np.float32(1.4)
    return pf, cnt


def _octaver_polyblep_numpy(
    filt: np.ndarray,
    env: np.ndarray,
    prev_filt: float,
    count_init: int,
    do_s1: bool,
    do_s2: bool,
    out_s1: np.ndarray,
    out_s2: np.ndarray,
) -> tuple[float, int]:
    """Vectorized NumPy fallback for fractional zero-crossing PolyBLEP flip-flop."""
    n = filt.shape[0]
    if n == 0:
        return prev_filt, count_init
    pos = filt >= np.float32(0.0)
    rising = np.empty(n, dtype=bool)
    rising[0] = (prev_filt < 0.0) and bool(pos[0])
    if n > 1:
        rising[1:] = pos[1:] & ~pos[:-1]
    count = count_init + np.cumsum(rising, dtype=np.int32)
    rising_idx = np.flatnonzero(rising)
    if rising_idx.size > 0:
        f0 = np.where(
            rising_idx > 0, filt[np.maximum(0, rising_idx - 1)], np.float32(prev_filt)
        )
        f1 = filt[rising_idx]
        denom = f1.astype(np.float64) - f0.astype(np.float64)
        d = np.where(
            np.abs(denom) > 1e-12,
            -f0.astype(np.float64) / np.where(np.abs(denom) > 1e-12, denom, 1.0),
            0.5,
        )
        d = np.clip(d, 0.0, 1.0)
        one_m_d2 = (0.5 * (1.0 - d) * (1.0 - d)).astype(np.float32)
        d2 = (0.5 * d * d).astype(np.float32)
        prev_cnt = np.where(
            rising_idx > 0, count[np.maximum(0, rising_idx - 1)], count_init
        )
        curr_cnt = count[rising_idx]
        valid_prev = rising_idx > 0
        prev_pos = rising_idx[valid_prev] - 1
    else:
        one_m_d2 = np.empty(0, dtype=np.float32)
        d2 = np.empty(0, dtype=np.float32)
        prev_cnt = np.empty(0, dtype=np.int32)
        curr_cnt = np.empty(0, dtype=np.int32)
        valid_prev = np.empty(0, dtype=bool)
        prev_pos = np.empty(0, dtype=np.intp)

    for do_flag, bit_mask, dst in ((do_s1, 1, out_s1), (do_s2, 2, out_s2)):
        if not do_flag:
            continue
        dst[:] = np.where((count & bit_mask) == 0, np.float32(1.0), np.float32(-1.0))
        if rising_idx.size > 0:
            p_st = np.where(
                (prev_cnt & bit_mask) == 0, np.float32(1.0), np.float32(-1.0)
            )
            c_st = np.where(
                (curr_cnt & bit_mask) == 0, np.float32(1.0), np.float32(-1.0)
            )
            step = c_st - p_st
            if prev_pos.size > 0:
                dst[prev_pos] += step[valid_prev] * one_m_d2[valid_prev]
            dst[rising_idx] -= step * d2
        dst *= env
        dst *= np.float32(1.4)
    return float(filt[-1]), int(count[-1])


def octaver(
    buf: AudioBuffer,
    *,
    sub1_level: float = 0.6,
    sub2_level: float = 0.2,
    up1_level: float = 0.0,
    dry_level: float = 1.0,
    tone_hz: float = 1200.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Analog-style sub-1 (-1 oct), sub-2 (-2 oct), and octave-up (+1 oct) pedal."""
    s1 = validate_range("sub1_level", sub1_level, min_value=0.0, max_value=2.0)
    s2 = validate_range("sub2_level", sub2_level, min_value=0.0, max_value=2.0)
    u1 = validate_range("up1_level", up1_level, min_value=0.0, max_value=2.0)
    dl = validate_range("dry_level", dry_level, min_value=0.0, max_value=2.0)
    tone = validate_range(
        "tone_hz", tone_hz, min_value=200.0, max_value=8000.0, unit="Hz"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data
    mono_in = (np.float32(0.5) * (dry[0] + dry[1]))[np.newaxis, :]
    os_factor = 4
    os_sr = float(SAMPLE_RATE * os_factor)

    def _octaver_os(sig: np.ndarray) -> np.ndarray:
        from vibewhl.core.dsp import adaa1_abs

        # sig has shape (1, N_os) holding the upsampled float32 mono signal.
        # Stream in L2-friendly chunks carrying exact filter/flip-flop/ADAA1 state
        # so peak working memory is O(1) while preserving <= -70 dBc anti-aliasing.
        m_os = np.ascontiguousarray(sig[0], dtype=np.float32)
        n_os = m_os.size
        wet_m = np.zeros(n_os, dtype=np.float32)
        chunk_sz = 65536

        do_sub = s1 > 0.0 or s2 > 0.0
        do_s1 = s1 > 0.0
        do_s2 = s2 > 0.0
        if do_sub:
            sos_lp = signal.butter(
                2, min(0.45, tone / (0.5 * os_sr)), btype="lowpass", output="sos"
            )
            sos_env = signal.butter(
                1, 35.0 / (0.5 * os_sr), btype="lowpass", output="sos"
            )
            zi_in = np.zeros((sos_lp.shape[0], 2), dtype=np.float64)
            zi_env = np.zeros((sos_env.shape[0], 2), dtype=np.float64)
            zi_s1 = np.zeros((sos_lp.shape[0], 2), dtype=np.float64)
            zi_s2 = np.zeros((sos_lp.shape[0], 2), dtype=np.float64)
            sq1_buf = np.empty(min(chunk_sz, max(1, n_os)), dtype=np.float32)
            sq2_buf = np.empty(min(chunk_sz, max(1, n_os)), dtype=np.float32)
            polyblep_fn = _get_jit_kernel(_octaver_polyblep_kernel)
            if polyblep_fn is _octaver_polyblep_kernel:
                polyblep_fn = _octaver_polyblep_numpy
            prev_filt = 0.0
            flip_cnt = 0

        if u1 > 0.0:
            sos_hp = signal.butter(
                2, 120.0 / (0.5 * os_sr), btype="highpass", output="sos"
            )
            zi_hp = np.zeros((sos_hp.shape[0], 2), dtype=np.float64)
            prev_m = np.float32(0.0)

        for c0 in range(0, n_os, chunk_sz):
            c1 = min(n_os, c0 + chunk_sz)
            clen = c1 - c0
            x_c = m_os[c0:c1]

            if do_sub:
                filt_f64, zi_in = signal.sosfilt(
                    sos_lp, x_c.astype(np.float64), zi=zi_in
                )
                env_f64, zi_env = signal.sosfilt(sos_env, np.abs(filt_f64), zi=zi_env)
                filt_c = filt_f64.astype(np.float32)
                env_c = env_f64.astype(np.float32)
                sq1_c = sq1_buf[:clen]
                sq2_c = sq2_buf[:clen]
                prev_filt, flip_cnt = polyblep_fn(
                    filt_c, env_c, prev_filt, flip_cnt, do_s1, do_s2, sq1_c, sq2_c
                )
                if do_s1:
                    sub1_c, zi_s1 = signal.sosfilt(
                        sos_lp, sq1_c.astype(np.float64), zi=zi_s1
                    )
                    wet_m[c0:c1] += np.float32(s1) * sub1_c.astype(np.float32)
                if do_s2:
                    sub2_c, zi_s2 = signal.sosfilt(
                        sos_lp, sq2_c.astype(np.float64), zi=zi_s2
                    )
                    wet_m[c0:c1] += np.float32(s2) * sub2_c.astype(np.float32)

            if u1 > 0.0:
                if c0 == 0:
                    rect_c = adaa1_abs(x_c, axis=0)
                else:
                    # 1-sample overlap preserves exact ADAA1 boundary derivative
                    x_ext = np.empty(clen + 1, dtype=np.float32)
                    x_ext[0] = prev_m
                    x_ext[1:] = x_c
                    rect_c = adaa1_abs(x_ext, axis=0)[1:]
                prev_m = x_c[-1]
                up_c, zi_hp = signal.sosfilt(
                    sos_hp, rect_c.astype(np.float64), zi=zi_hp
                )
                wet_m[c0:c1] += np.float32(u1) * up_c.astype(np.float32)

        return wet_m[np.newaxis, :]

    wet_os = oversampled_process(mono_in, _octaver_os, oversample=os_factor)
    out = np.empty_like(dry)
    dry_gain = np.float32((1.0 - m) + m * dl)
    wet_gain = np.float32(m)
    np.multiply(dry, dry_gain, out=out)
    out += wet_gain * wet_os
    np.clip(out, np.float32(-4.0), np.float32(4.0), out=out)
    return AudioBuffer(out)


def stompbox_drive(
    buf: AudioBuffer,
    *,
    model: Literal["overdrive", "distortion", "fuzz"] = "overdrive",
    drive: float = 0.5,
    tone: float = 0.5,
    level_db: float = 0.0,
    oversample: int = 4,
    mix: float = 1.0,
) -> AudioBuffer:
    """Oversampled stompbox overdrive, distortion, and fuzz pedal."""
    model_key = str(model).strip().lower()
    if model_key not in STOMPBOX_DRIVE_MODELS:
        raise ValueError(
            f"stompbox_drive model must be one of {sorted(STOMPBOX_DRIVE_MODELS)}, got {model!r}"
        )
    drv = validate_range("drive", drive, min_value=0.0, max_value=1.0)
    tn = validate_range("tone", tone, min_value=0.0, max_value=1.0)
    lvl = validate_range(
        "level_db", level_db, min_value=-24.0, max_value=24.0, unit="dB"
    )
    factor = validate_oversample(oversample)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    gain = float(
        1.5
        + drv
        * (
            14.0
            if model_key == "overdrive"
            else 28.0
            if model_key == "distortion"
            else 45.0
        )
    )

    eff_factor = max(factor, 8) if factor >= 2 else factor
    os_sr = float(SAMPLE_RATE * eff_factor)
    inter_sos = (
        signal.butter(
            4,
            min(0.45, (0.42 * float(SAMPLE_RATE)) / (0.5 * os_sr)),
            btype="lowpass",
            output="sos",
        )
        if eff_factor >= 2
        else None
    )

    from vibewhl.core.dsp import adaa1_abs, adaa1_tanh

    def _shaper(sig: np.ndarray) -> np.ndarray:
        g = np.float32(gain)
        x = sig * g
        if model_key == "overdrive":
            # Two-stage inter-stage-filtered ADAA1 tanh + smooth even-harmonic asymmetry
            s1 = adaa1_tanh(x, axis=0)
            if inter_sos is not None:
                s1 = safe_sosfilt(inter_sos, s1.astype(np.float64), axis=0).astype(
                    np.float32
                )
            asym = np.float32(0.18) * adaa1_tanh(s1 * s1, axis=0)
            if inter_sos is not None:
                asym = safe_sosfilt(inter_sos, asym.astype(np.float64), axis=0).astype(
                    np.float32
                )
            return adaa1_tanh(s1 + asym, axis=0)
        if model_key == "distortion":
            # Two-stage inter-stage-filtered ADAA1 saturation in 8x
            s1 = adaa1_tanh(x * np.float32(1.4), axis=0)
            if inter_sos is not None:
                s1 = safe_sosfilt(inter_sos, s1.astype(np.float64), axis=0).astype(
                    np.float32
                )
            return np.float32(0.98) * adaa1_tanh(s1 * np.float32(1.18), axis=0)
        # Silicon fuzz: two-stage inter-stage-filtered ADAA1 saturation with ADAA1 octave-up asymmetry
        s1 = adaa1_tanh(x * np.float32(1.6), axis=0)
        if inter_sos is not None:
            s1 = safe_sosfilt(inter_sos, s1.astype(np.float64), axis=0).astype(
                np.float32
            )
        rect_bias = np.float32(0.35) * adaa1_abs(s1, axis=0)
        return adaa1_tanh(s1 * np.float32(1.5) + rect_bias, axis=0) * np.float32(0.85)

    wet_f32 = oversampled_process(
        dry, _shaper, oversample=eff_factor, frames_first=True
    )
    # Remove asymmetric-clipping DC offset before post-clip tone shaping
    sos_dc = signal.butter(
        2, 15.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos"
    )
    wet = safe_sosfilt(sos_dc, wet_f32.astype(np.float64), axis=1)
    # Post-clip tone lowpass
    tone_hz = 1200.0 * (8.0**tn)
    sos_lp = signal.butter(
        2, min(0.46, tone_hz / (0.5 * SAMPLE_RATE)), btype="lowpass", output="sos"
    )
    wet = safe_sosfilt(sos_lp, wet, axis=1)
    # Compensate output level + user level_db
    comp = (10.0 ** (lvl / 20.0)) / (1.0 + 0.35 * drv)
    wet *= comp
    out = (1.0 - m) * dry.astype(np.float64) + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def granular_delay(
    buf: AudioBuffer,
    *,
    delay_ms: float = 250.0,
    grain_ms: float = 60.0,
    density: float = 34.0,
    pitch_semitones: float = 0.0,
    feedback: float = 0.4,
    spread: float = 0.7,
    seed: int = 42,
    mix: float = 0.45,
) -> AudioBuffer:
    """Deterministic seeded granular feedback delay cloud."""
    d_ms = validate_range(
        "delay_ms", delay_ms, min_value=20.0, max_value=2000.0, unit="ms"
    )
    g_ms = validate_range(
        "grain_ms", grain_ms, min_value=10.0, max_value=400.0, unit="ms"
    )
    dens = validate_range("density", density, min_value=1.0, max_value=60.0)
    semi = validate_range(
        "pitch_semitones", pitch_semitones, min_value=-24.0, max_value=24.0
    )
    fb = validate_range("feedback", feedback, min_value=0.0, max_value=0.92)
    spr = validate_range("spread", spread, min_value=0.0, max_value=1.0)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    rng = np.random.default_rng(int(seed))
    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    delay_samp = round(d_ms * 1e-3 * SAMPLE_RATE)
    grain_samp = max(32, round(g_ms * 1e-3 * SAMPLE_RATE))
    # Enforce >= 2x overlap-add density (hop <= grain_samp // 2) for smooth Hann OLA
    hop_samp = min(
        max(16, round(float(SAMPLE_RATE) / dens)),
        max(16, grain_samp // 2),
    )
    ratio = 2.0 ** (semi / 12.0)
    win = np.hanning(grain_samp)

    wet = np.zeros((2, n), dtype=np.float64)
    src = dry.copy()
    pad_len = 64
    for _pass in range(2 if fb > 0.05 else 1):
        gain_pass = 1.0 if _pass == 0 else fb
        pass_buf = np.zeros((2, n), dtype=np.float64)
        win_sum = np.zeros(n, dtype=np.float64)
        src_padded = np.ascontiguousarray(
            np.pad(
                src.astype(np.float32), ((0, 0), (pad_len, pad_len)), mode="constant"
            ),
            dtype=np.float32,
        )
        pos = 0
        while pos < n:
            read_center = (
                pos
                - delay_samp
                + int(rng.integers(-grain_samp // 4, grain_samp // 4 + 1))
            )
            if 0 <= read_center < n - 4:
                idx_src = read_center + np.arange(grain_samp, dtype=np.float64) * ratio
                valid = (idx_src >= 0) & (idx_src < n - 1)
                if np.any(valid):
                    resampled = resample_grain_kaiser_sinc(
                        src_padded, pad_len, n, float(read_center), grain_samp, ratio
                    ).astype(np.float64, copy=False)
                    gl = resampled[0] * win * valid
                    gr = resampled[1] * win * valid
                    pan = float(rng.uniform(-spr, spr))
                    p_l = math.cos((pan + 1.0) * math.pi * 0.25)
                    p_r = math.sin((pan + 1.0) * math.pi * 0.25)
                    end = min(n, pos + grain_samp)
                    seg = end - pos
                    pass_buf[0, pos:end] += p_l * gl[:seg]
                    pass_buf[1, pos:end] += p_r * gr[:seg]
                    win_sum[pos:end] += win[:seg]
            pos += hop_samp
        norm = np.maximum(win_sum, 1.0)
        pass_buf /= norm[np.newaxis, :]
        wet += gain_pass * pass_buf
        src = wet.copy()

    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def reverse_delay(
    buf: AudioBuffer,
    *,
    delay_ms: float = 320.0,
    feedback: float = 0.35,
    crossfade_ms: float = 20.0,
    high_cut_hz: float = 7000.0,
    mix: float = 0.45,
) -> AudioBuffer:
    """Windowed reverse-chunk feedback delay."""
    d_ms = validate_range(
        "delay_ms", delay_ms, min_value=20.0, max_value=2000.0, unit="ms"
    )
    fb = validate_range("feedback", feedback, min_value=0.0, max_value=0.92)
    cf_ms = validate_range(
        "crossfade_ms", crossfade_ms, min_value=2.0, max_value=100.0, unit="ms"
    )
    hi_hz = validate_hz("high_cut_hz", high_cut_hz)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    chunk = max(64, round(d_ms * 1e-3 * SAMPLE_RATE))
    cf = min(chunk // 4, max(4, round(cf_ms * 1e-3 * SAMPLE_RATE)))
    win = np.ones(chunk, dtype=np.float64)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, cf)))
    win[:cf] = ramp
    win[-cf:] = ramp[::-1]

    wet = np.zeros((2, n), dtype=np.float64)
    cur = dry.copy()
    gain = 1.0
    for _ in range(4):
        if gain < 1e-3:
            break
        nxt = np.zeros((2, n), dtype=np.float64)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            seg = cur[:, s:e]
            seg_len = e - s
            rev = seg[:, ::-1] * win[:seg_len][np.newaxis, :]
            dst_s = s + chunk
            if dst_s < n:
                dst_e = min(n, dst_s + seg_len)
                copy_len = dst_e - dst_s
                nxt[:, dst_s:dst_e] += rev[:, :copy_len]
        wet += gain * nxt
        cur = nxt
        gain *= fb

    if hi_hz < 20000.0:
        sos = signal.butter(
            2, min(0.46, hi_hz / (0.5 * SAMPLE_RATE)), btype="lowpass", output="sos"
        )
        wet = safe_sosfilt(sos, wet, axis=1)
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def _bbd_delay_read_kernel(
    tap_filt: np.ndarray,
    nxt: np.ndarray,
    wet: np.ndarray,
    base_d: float,
    mod_amp: float,
    omega: float,
    gain: float,
) -> None:
    """Fused stereo modulated fractional-delay read + wet accumulate (lazily Numba-compiled)."""
    n = tap_filt.shape[1]
    n_m1 = float(n - 1)
    max_i0 = n - 2 if n >= 2 else 0
    g_f32 = np.float32(gain)
    for i in range(n):
        ang = omega * float(i)
        # Left channel (sin)
        rd0 = float(i) - (base_d + mod_amp * math.sin(ang))
        if rd0 >= 0.0 and rd0 < n_m1:
            i0 = int(rd0)
            i0 = min(i0, max_i0)
            frac = rd0 - float(i0)
            val0 = np.float32(
                (1.0 - frac) * float(tap_filt[0, i0])
                + frac * float(tap_filt[0, i0 + 1])
            )
        else:
            val0 = np.float32(0.0)
        nxt[0, i] = val0
        wet[0, i] += g_f32 * val0

        # Right channel (cos)
        rd1 = float(i) - (base_d + mod_amp * math.cos(ang))
        if rd1 >= 0.0 and rd1 < n_m1:
            i1 = int(rd1)
            i1 = min(i1, max_i0)
            frac1 = rd1 - float(i1)
            val1 = np.float32(
                (1.0 - frac1) * float(tap_filt[1, i1])
                + frac1 * float(tap_filt[1, i1 + 1])
            )
        else:
            val1 = np.float32(0.0)
        nxt[1, i] = val1
        wet[1, i] += g_f32 * val1


def _bbd_delay_read_numpy(
    tap_filt: np.ndarray,
    nxt: np.ndarray,
    wet: np.ndarray,
    base_d: float,
    mod_amp: float,
    omega: float,
    gain: float,
) -> None:
    """Chunked float32 NumPy fallback for modulated fractional-delay read."""
    n = tap_filt.shape[1]
    if n < 2:
        nxt.fill(np.float32(0.0))
        return
    chunk_sz = 65536
    g_f32 = np.float32(gain)
    for c0 in range(0, n, chunk_sz):
        c1 = min(n, c0 + chunk_sz)
        idx = np.arange(c0, c1, dtype=np.float64)
        ang = omega * idx
        for ch, trig in ((0, np.sin(ang)), (1, np.cos(ang))):
            rd = idx - (base_d + mod_amp * trig)
            valid = (rd >= 0.0) & (rd < n - 1)
            i0 = np.clip(rd.astype(np.intp), 0, n - 2)
            frac = np.clip(rd - i0, 0.0, 1.0).astype(np.float32)
            val = np.where(
                valid,
                (np.float32(1.0) - frac) * tap_filt[ch, i0]
                + frac * tap_filt[ch, i0 + 1],
                np.float32(0.0),
            )
            nxt[ch, c0:c1] = val
            wet[ch, c0:c1] += g_f32 * val


def bbd_delay(
    buf: AudioBuffer,
    *,
    delay_ms: float = 280.0,
    feedback: float = 0.45,
    mod_rate_hz: float = 0.6,
    mod_depth_ms: float = 1.5,
    clock_noise: float = 0.002,
    tone_hz: float = 3200.0,
    seed: int = 42,
    mix: float = 0.4,
) -> AudioBuffer:
    """Analog Bucket-Brigade Device delay with dark LPF, chorus modulation, and subtle clock noise."""
    d_ms = validate_range(
        "delay_ms", delay_ms, min_value=5.0, max_value=1200.0, unit="ms"
    )
    fb = validate_range("feedback", feedback, min_value=0.0, max_value=0.92)
    m_rate = validate_range(
        "mod_rate_hz", mod_rate_hz, min_value=0.05, max_value=10.0, unit="Hz"
    )
    m_dep = validate_range(
        "mod_depth_ms", mod_depth_ms, min_value=0.0, max_value=10.0, unit="ms"
    )
    c_noise = validate_range("clock_noise", clock_noise, min_value=0.0, max_value=0.05)
    tone = validate_range(
        "tone_hz", tone_hz, min_value=600.0, max_value=12000.0, unit="Hz"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    from vibewhl.core.dsp import adaa1_tanh, oversampled_saturate

    rng = np.random.default_rng(int(seed))
    dry = buf.data
    n = buf.num_samples
    sos_lp = signal.butter(
        2, min(0.45, tone / (0.5 * SAMPLE_RATE)), btype="lowpass", output="sos"
    )

    base_d = d_ms * 1e-3 * SAMPLE_RATE
    mod_amp = m_dep * 1e-3 * SAMPLE_RATE
    omega = 2.0 * math.pi * m_rate / float(SAMPLE_RATE)

    read_fn = _get_jit_kernel(_bbd_delay_read_kernel)
    if read_fn is _bbd_delay_read_kernel:
        read_fn = _bbd_delay_read_numpy

    wet = np.zeros((2, n), dtype=np.float32)
    tap_sig = dry.copy()
    nxt = np.empty((2, n), dtype=np.float32)
    chunk_sz = 65536
    gain = 1.0
    for _ in range(6):
        if gain < 1e-3:
            break
        # Stream LPF in float32 chunks with float64 biquad state
        zi_lp = np.zeros((sos_lp.shape[0], 2, 2), dtype=np.float64)
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            lp_c, zi_lp = signal.sosfilt(
                sos_lp, tap_sig[:, c0:c1].astype(np.float64), axis=1, zi=zi_lp
            )
            tap_sig[:, c0:c1] = lp_c.astype(np.float32) * np.float32(1.15)
        # Chunked 2x oversampled ADAA1 tanh with 256-sample halo so peak memory stays O(1)
        halo = 256
        prev_halo: np.ndarray | None = None
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            h1 = min(n, c1 + halo)
            next_halo = tap_sig[:, max(0, c1 - halo) : c1].copy() if c1 < n else None
            if prev_halo is not None:
                seg_in = np.concatenate((prev_halo, tap_sig[:, c0:h1]), axis=1)
                trim0 = prev_halo.shape[1]
            else:
                seg_in = tap_sig[:, c0:h1]
                trim0 = 0
            sat_seg = oversampled_saturate(
                seg_in,
                lambda up: adaa1_tanh(up, axis=-1),
                oversample=2,
                sample_rate=SAMPLE_RATE,
                frames_first=False,
            )
            clen = c1 - c0
            tap_sig[:, c0:c1] = sat_seg[:, trim0 : trim0 + clen] * np.float32(0.92)
            prev_halo = next_halo
        read_fn(tap_sig, nxt, wet, base_d, mod_amp, omega, gain)
        tap_sig, nxt = nxt, tap_sig
        gain *= fb

    del tap_sig, nxt

    if c_noise > 0.0:
        zi_n = np.zeros((sos_lp.shape[0], 2, 2), dtype=np.float64)
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            noise_c = rng.standard_normal((2, c1 - c0)) * c_noise
            filt_n, zi_n = signal.sosfilt(sos_lp, noise_c, axis=1, zi=zi_n)
            wet[:, c0:c1] += filt_n.astype(np.float32)

    wet *= np.float32(m)
    wet += np.float32(1.0 - m) * dry
    np.clip(wet, np.float32(-4.0), np.float32(4.0), out=wet)
    return AudioBuffer(wet)


def step_filter(
    buf: AudioBuffer,
    *,
    bpm: float = 120.0,
    steps: Sequence[float] = (0.25, 0.75, 0.4, 0.9, 0.3, 0.8, 0.5, 1.0),
    rate: str = "16n",
    min_hz: float = 220.0,
    max_hz: float = 5500.0,
    resonance: float = 3.5,
    glide: float = 0.15,
    mix: float = 1.0,
) -> AudioBuffer:
    """Tempo-synced stepped resonant lowpass filter sequencer."""
    bpm_val = validate_range("bpm", bpm, min_value=20.0, max_value=300.0, unit="BPM")
    step_vals = [float(np.clip(float(s), 0.0, 1.0)) for s in steps]
    if not step_vals:
        raise ValueError("step_filter steps must be non-empty")
    rate_key = str(rate).strip().lower()
    if rate_key not in _RATE_BEATS:
        raise ValueError(
            f"step_filter rate must be one of {sorted(_RATE_BEATS)}, got {rate!r}"
        )
    f_lo = validate_hz("min_hz", min_hz)
    f_hi = validate_hz("max_hz", max_hz)
    if f_hi <= f_lo:
        raise ValueError("step_filter max_hz must be greater than min_hz")
    res = validate_range("resonance", resonance, min_value=0.5, max_value=14.0)
    gld = validate_range("glide", glide, min_value=0.0, max_value=1.0)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    step_sec = (_RATE_BEATS[rate_key] * 60.0) / bpm_val
    step_samples = max(64.0, step_sec * SAMPLE_RATE)
    idx = np.arange(n, dtype=np.float64)
    step_idx = (idx / step_samples).astype(np.int64) % len(step_vals)
    target = np.asarray(step_vals, dtype=np.float64)[step_idx]
    if gld > 0.0:
        # Exponential smoothing across step transitions
        tau = max(1.0, gld * step_samples * 0.4)
        a = math.exp(-1.0 / tau)
        b_arr = np.array([1.0 - a], dtype=np.float64)
        a_arr = np.array([1.0, -a], dtype=np.float64)
        zi = signal.lfilter_zi(b_arr, a_arr) * target[0]
        target, _ = signal.lfilter(b_arr, a_arr, target, zi=zi)

    fc = f_lo * np.power(f_hi / f_lo, np.clip(target, 0.0, 1.0))
    wet = _svf_modulated_filter(dry, fc, res, mode="lowpass")
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


def tape_machine(
    buf: AudioBuffer,
    *,
    speed_ips: float = 15.0,
    drive: float = 0.35,
    saturation: float = 0.4,
    wow_depth: float = 0.15,
    flutter_depth: float = 0.1,
    hiss_db: float = -65.0,
    head_bump_db: float = 1.5,
    oversample: int = 4,
    seed: int = 42,
    mix: float = 1.0,
) -> AudioBuffer:
    """Analog magnetic tape machine with oversampled saturation, head bump, wow/flutter, and hiss."""
    ips = validate_range("speed_ips", speed_ips, min_value=3.75, max_value=30.0)
    drv = validate_range("drive", drive, min_value=0.0, max_value=1.0)
    sat = validate_range("saturation", saturation, min_value=0.0, max_value=1.0)
    wow = validate_range("wow_depth", wow_depth, min_value=0.0, max_value=1.0)
    flt = validate_range("flutter_depth", flutter_depth, min_value=0.0, max_value=1.0)
    hiss = validate_range(
        "hiss_db", hiss_db, min_value=-120.0, max_value=-18.0, unit="dB"
    )
    bump = validate_range(
        "head_bump_db", head_bump_db, min_value=0.0, max_value=9.0, unit="dB"
    )
    factor = validate_oversample(oversample)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    rng = np.random.default_rng(int(seed))
    dry = buf.data.astype(np.float64)
    n = buf.num_samples

    # Speed-dependent HF roll-off and head bump center frequency
    hf_hz = float(np.clip(6500.0 + (ips / 30.0) * 13500.0, 6500.0, 20000.0))
    bump_hz = float(np.clip(45.0 + (ips / 15.0) * 35.0, 40.0, 140.0))

    # Oversampled tape hysteresis-style soft saturation
    gain_in = 1.0 + drv * 3.5 + sat * 2.0

    def _tape_nl(sig: np.ndarray) -> np.ndarray:
        x = sig * np.float32(gain_in)
        return np.tanh(x + np.float32(0.08 * sat) * (x * x)) / np.float32(
            math.tanh(gain_in) + 1e-6
        )

    wet = oversampled_process(
        buf.data, _tape_nl, oversample=factor, frames_first=True
    ).astype(np.float64)

    # Remove asymmetric saturation DC offset
    sos_dc = signal.butter(
        2, 15.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos"
    )
    wet = safe_sosfilt(sos_dc, wet, axis=1)

    # RMS-matched saturation makeup compensation to preserve nominal gain staging
    dry_rms = math.sqrt(float(np.mean(dry * dry)))
    wet_rms = math.sqrt(float(np.mean(wet * wet)))
    if dry_rms > 1e-7 and wet_rms > 1e-7:
        comp = float(np.clip(dry_rms / wet_rms, 0.25, 4.0))
        wet *= comp

    # Zero-phase head bump peaking boost + HF tape roll-off (phase-aligned with dry)
    if bump > 0.05:
        from vibewhl.core._biquad import rbj_peaking_coeffs

        # sosfiltfilt runs forward + backward, doubling peaking dB; halve bump on that path
        eff_bump = bump * 0.5 if n > 15 else bump
        b0, b1, b2, a1, a2 = rbj_peaking_coeffs(
            np.array([bump_hz]), np.array([eff_bump]), np.array([1.2])
        )
        sos_bump = np.array(
            [[b0[0], b1[0], b2[0], 1.0, a1[0], a2[0]]], dtype=np.float64
        )
        if n > 15:
            wet = safe_sosfiltfilt(sos_bump, wet, axis=1)
        else:
            wet = safe_sosfilt(sos_bump, wet, axis=1)
    sos_hf = signal.butter(
        2, min(0.46, hf_hz / (0.5 * SAMPLE_RATE)), btype="lowpass", output="sos"
    )
    if n > 15:
        wet = safe_sosfiltfilt(sos_hf, wet, axis=1)
    else:
        wet = safe_sosfilt(sos_hf, wet, axis=1)

    # Zero-mean wow (slow ~0.7 Hz) and flutter (faster ~6.5 Hz) delay modulation
    # so wet/dry blending incurs zero bulk lag.
    if (wow > 0.0 or flt > 0.0) and n > 1:
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        d_samp = wow * 1.75e-3 * SAMPLE_RATE * np.sin(
            2.0 * np.pi * 0.72 * t
        ) + flt * 0.225e-3 * SAMPLE_RATE * np.sin(2.0 * np.pi * 6.4 * t + 0.8)
        rd = np.clip(np.arange(n, dtype=np.float64) - d_samp, 0.0, n - 1.0001)
        i0 = rd.astype(np.int64)
        frac = rd - i0
        for ch in range(2):
            wet[ch] = (1.0 - frac) * wet[ch, i0] + frac * wet[ch, i0 + 1]

    # Deterministic tape hiss
    if hiss > -119.0:
        hiss_lin = 10.0 ** (hiss / 20.0)
        noise = rng.standard_normal((2, n)) * hiss_lin
        wet += safe_sosfilt(sos_hf, noise, axis=1)

    out = (1.0 - m) * dry + m * wet
    # Smooth soft-knee ceiling strictly below 0 dBFS
    knee = 0.88
    ceil = 0.985
    headroom = ceil - knee
    abs_out = np.abs(out)
    over = abs_out > knee
    if np.any(over):
        excess = np.maximum(0.0, abs_out - knee)
        soft = np.sign(out) * (knee + headroom * np.tanh(excess / headroom))
        out = np.where(over, soft, out)
    return AudioBuffer(np.clip(out, -ceil, ceil).astype(np.float32))


def vinyl_emulator(
    buf: AudioBuffer,
    *,
    wear: float = 0.35,
    crackle: float = 0.3,
    dust: float = 0.25,
    warp_depth: float = 0.15,
    rumble_db: float = -48.0,
    rpm: float = 33.33,
    seed: int = 42,
    mix: float = 1.0,
) -> AudioBuffer:
    """Deterministic vinyl record emulator with wear EQ, crackle/dust impulses, warp, and rumble."""
    wr = validate_range("wear", wear, min_value=0.0, max_value=1.0)
    crk = validate_range("crackle", crackle, min_value=0.0, max_value=1.0)
    dst = validate_range("dust", dust, min_value=0.0, max_value=1.0)
    wrp = validate_range("warp_depth", warp_depth, min_value=0.0, max_value=1.0)
    rmb = validate_range(
        "rumble_db", rumble_db, min_value=-120.0, max_value=-12.0, unit="dB"
    )
    rpm_v = validate_range("rpm", rpm, min_value=16.0, max_value=78.0)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    rng = np.random.default_rng(int(seed))
    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    wet = dry.copy()

    # Record wear bandwidth shaping (gentle HPF + wear-dependent LPF)
    lp_hz = float(np.clip(17500.0 - wr * 11500.0, 3500.0, 18000.0))
    sos_hp = signal.butter(
        2, 32.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos"
    )
    sos_lp = signal.butter(
        2, lp_hz / (0.5 * SAMPLE_RATE), btype="lowpass", output="sos"
    )
    wet = safe_sosfilt(sos_lp, safe_sosfilt(sos_hp, wet, axis=1), axis=1)

    # Turntable warp at RPM rotation rate
    if wrp > 0.0:
        rot_hz = rpm_v / 60.0
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        d_samp = (
            wrp * 4.0e-3 * SAMPLE_RATE * (0.5 + 0.5 * np.sin(2.0 * np.pi * rot_hz * t))
        )
        rd = np.clip(np.arange(n, dtype=np.float64) - d_samp, 0.0, n - 1.0001)
        i0 = rd.astype(np.int64)
        frac = rd - i0
        for ch in range(2):
            wet[ch] = (1.0 - frac) * wet[ch, i0] + frac * wet[ch, i0 + 1]

    # Deterministic crackle & dust impulses
    if crk > 0.0 or dst > 0.0:
        artifact = np.zeros((2, n), dtype=np.float64)
        n_crackle = round((n / float(SAMPLE_RATE)) * (18.0 * crk))
        if n_crackle > 0:
            pos = rng.integers(0, n, size=n_crackle)
            amp = (
                rng.uniform(0.015, 0.075, size=n_crackle)
                * crk
                * rng.choice([-1.0, 1.0], size=n_crackle)
            )
            artifact[0, pos] += amp
            artifact[1, pos] += amp * rng.uniform(0.6, 1.0, size=n_crackle)
        n_dust = round((n / float(SAMPLE_RATE)) * (55.0 * dst))
        if n_dust > 0:
            pos = rng.integers(0, n, size=n_dust)
            amp = (
                rng.uniform(0.003, 0.018, size=n_dust)
                * dst
                * rng.choice([-1.0, 1.0], size=n_dust)
            )
            artifact[0, pos] += amp
            artifact[1, pos] += amp * rng.uniform(0.5, 1.0, size=n_dust)
        sos_crk = signal.butter(
            1, 1800.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos"
        )
        wet += safe_sosfilt(sos_crk, artifact, axis=1)

    # Low-frequency motor rumble
    if rmb > -119.0:
        rmb_lin = 10.0 ** (rmb / 20.0)
        raw_rmb = rng.standard_normal((2, n)) * rmb_lin
        sos_rmb = signal.butter(
            2, 55.0 / (0.5 * SAMPLE_RATE), btype="lowpass", output="sos"
        )
        wet += safe_sosfilt(sos_rmb, raw_rmb, axis=1)

    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(np.clip(out, -4.0, 4.0).astype(np.float32))


__all__ = [
    "AUTO_WAH_MODES",
    "STOMPBOX_DRIVE_MODELS",
    "auto_wah",
    "bbd_delay",
    "granular_delay",
    "octaver",
    "reverse_delay",
    "step_filter",
    "stompbox_drive",
    "tape_machine",
    "vinyl_emulator",
    "wah_wah",
]
