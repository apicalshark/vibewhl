"""Clean-room LA-2A-style program-dependent optical leveler (Phase 2C)."""

from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _get_jit_kernel,
    oversample_pad_length,
    oversampled_process,
    safe_lfilter,
    validate_oversample,
)
from vibewhl.core.params import Param


def _optical_detector_loop_impl(
    blk_peak: np.ndarray,
    att: float,
    rel_fast: float,
    rel_slow: float,
    threshold_db: float,
    slope: float,
    ff_slope: float,
    knee_db: float,
) -> np.ndarray:
    n_blocks = blk_peak.shape[0]
    gain_db_blk = np.empty(n_blocks, dtype=np.float64)
    env_fast = 0.0
    env_slow = 0.0
    prev_gain = 1.0
    half_knee = knee_db * 0.5
    inv_2knee = 1.0 / (2.0 * knee_db)
    one_m_att = 1.0 - att
    one_m_rf = 1.0 - rel_fast
    one_m_rs = 1.0 - rel_slow
    for i in range(n_blocks):
        in_peak = float(blk_peak[i])
        det = in_peak * prev_gain
        if det > env_fast:
            env_fast = att * env_fast + one_m_att * det
        else:
            env_fast = rel_fast * env_fast + one_m_rf * det
        if det > env_slow:
            env_slow = att * env_slow + one_m_att * det
        else:
            env_slow = rel_slow * env_slow + one_m_rs * det

        env = 0.62 * env_fast + 0.38 * env_slow
        lvl_db = 20.0 * math.log10(max(1e-12, env))
        over = lvl_db - threshold_db
        if over <= -half_knee:
            target_gr = 0.0
        elif over < half_knee:
            d = over + half_knee
            target_gr = -slope * d * d * inv_2knee
        else:
            target_gr = -slope * over

        in_lvl_db = 20.0 * math.log10(max(1e-12, in_peak))
        in_over = in_lvl_db - threshold_db
        if in_over > -half_knee:
            if in_over < half_knee:
                d_in = in_over + half_knee
                max_gr = -ff_slope * d_in * d_in * inv_2knee
            else:
                max_gr = -ff_slope * in_over
            target_gr = max(target_gr, max_gr)

        gain_db_blk[i] = target_gr
        prev_gain = 10.0 ** (target_gr * 0.05)
    return gain_db_blk


def _maximizer_release_loop_impl(
    req_gr: np.ndarray,
    att_c: float,
    fast_rel: float,
    slow_rel: float,
) -> np.ndarray:
    n_blocks = req_gr.shape[0]
    g_blk = np.empty(n_blocks, dtype=np.float32)
    g_fast = 1.0
    g_slow = 1.0
    one_m_att = 1.0 - att_c
    one_m_fast = 1.0 - fast_rel
    one_m_slow = 1.0 - slow_rel
    for i in range(n_blocks):
        tgt = float(req_gr[i])
        if tgt < g_fast:
            g_fast = att_c * g_fast + one_m_att * tgt
        else:
            g_fast = fast_rel * g_fast + one_m_fast * tgt
        if tgt < g_slow:
            g_slow = att_c * g_slow + one_m_att * tgt
        else:
            g_slow = slow_rel * g_slow + one_m_slow * tgt
        blended = 0.7 * g_fast + 0.3 * g_slow
        g_blk[i] = np.float32(min(blended, tgt))
    return g_blk


OPTICAL_LEVELER_MODES: frozenset[str] = frozenset({"compress", "limit", "comp"})


def validate_optical_leveler_params(*, mode: str = "compress") -> str:
    """Validate and normalize ``optical_leveler`` mode."""
    mode_key = str(mode).strip().lower()
    if mode_key not in OPTICAL_LEVELER_MODES:
        raise ValueError(
            f"optical_leveler mode must be 'compress' or 'limit', got {mode!r}"
        )
    return mode_key


def optical_leveler(
    buf: AudioBuffer,
    *,
    threshold_db: Annotated[
        float, Param(unit="dB", description="Optical leveler threshold")
    ] = -18.0,
    ratio: Annotated[
        float, Param(min=1.0, unit="ratio", description="Compression ratio")
    ] = 3.0,
    attack_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Opto cell attack time")
    ] = 10.0,
    release_ms: Annotated[
        float, Param(min=0.0, unit="ms", description="Fast initial release time")
    ] = 120.0,
    slow_release_ms: Annotated[
        float,
        Param(min=0.0, unit="ms", description="Program-dependent slow tail release"),
    ] = 1500.0,
    makeup_db: Annotated[
        float, Param(unit="dB", description="Output makeup gain")
    ] = 0.0,
    mode: Literal["compress", "limit"] = "compress",
    mix: Annotated[
        float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet parallel mix")
    ] = 1.0,
    harmonics: Annotated[
        float,
        Param(
            min=0.0,
            max=0.5,
            unit="ratio",
            description="Tube/transformer harmonic sheen",
        ),
    ] = 0.15,
    oversample: Annotated[
        int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")
    ] = 4,
    sidechain: AudioBuffer | None = None,
) -> AudioBuffer:
    """Feedback optical leveler with two-stage program-dependent release.

    - ``mode='compress'`` uses ``ratio`` (soft 4 dB knee); ``mode='limit'``
      enforces a steeper brick-like ratio of at least 12:1 with fast attack.
    - The opto cell is modelled with two coupled envelope states: a fast
      release capacitor and a slow release capacitor. Mixed together they
      produce the characteristic fast initial release followed by a long
      program-dependent tail.
    - Small feedback-waveform asymmetry adds gentle even/odd harmonics before
      the make-up stage, and ``mix`` blends dry/wet parallel compression.
    """
    from scipy import signal

    factor = validate_oversample(oversample)
    mode_key = validate_optical_leveler_params(mode=mode)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if float(mix) <= 0.0:
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    dry = np.ascontiguousarray(buf.data, dtype=np.float32)

    det_x = (
        np.ascontiguousarray(sidechain.pad_or_trim(n).data, dtype=np.float32)
        if sidechain is not None
        else dry
    )
    hop = 48  # 1 ms control blocks
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    abs_sig = np.maximum(np.abs(det_x[0]), np.abs(det_x[1]))
    if pad_len:
        abs_sig = np.pad(abs_sig, (0, pad_len))
    blk_peak = np.ascontiguousarray(
        abs_sig.reshape(n_blocks, hop).max(axis=1), dtype=np.float64
    )

    dt = hop / float(SAMPLE_RATE)
    eff_attack = float(attack_ms)
    eff_ratio = float(ratio)
    if mode_key == "limit":
        eff_ratio = max(eff_ratio, 12.0)
        eff_attack = min(eff_attack, 2.0)

    att = float(np.exp(-dt / max(1e-6, eff_attack * 0.001)))
    rel_fast = float(np.exp(-dt / max(1e-6, float(release_ms) * 0.001)))
    rel_slow = float(np.exp(-dt / max(1e-6, float(slow_release_ms) * 0.001)))
    # The detector observes the already-compressed output. Convert the desired
    # input/output slope into the feedback-domain slope (ratio - 1), and cap
    # each block's target gain reduction by the closed-loop steady-state bound
    # (1 - 1/ratio) so discrete 1-block feedback lag cannot overshoot at startup.
    slope = max(0.0, eff_ratio - 1.0)
    ff_slope = max(0.0, 1.0 - 1.0 / max(1.0, eff_ratio))
    knee_db = 4.0

    detector_fn = _get_jit_kernel(_optical_detector_loop_impl)
    gain_db_blk = detector_fn(
        blk_peak,
        att,
        rel_fast,
        rel_slow,
        float(threshold_db),
        slope,
        ff_slope,
        knee_db,
    )

    max_abs_gr_db = float(np.max(np.abs(gain_db_blk))) if n_blocks > 0 else 0.0
    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    gain_db = np.interp(np.arange(n, dtype=np.float64), centers, gain_db_blk)
    gain = np.power(10.0, (gain_db + float(makeup_db)) / 20.0).astype(
        np.float32, copy=False
    )
    x = dry * gain[np.newaxis, :]

    # Program-dependent subtle optical harmonic coloration (bypassed when harmonics
    # are disabled or gain reduction is effectively zero).
    if harmonics and abs(float(harmonics)) > 1e-9 and max_abs_gr_db > 1e-6:
        h = float(np.clip(harmonics, 0.0, 0.5))
        # Only colour where the opto cell is actively compressing.
        gr_norm = np.clip(np.abs(gain_db) / 12.0, 0.0, 1.0).astype(
            np.float32, copy=False
        )
        pad = oversample_pad_length(n, factor)
        gr_padded = np.pad(gr_norm, (pad, pad), mode="reflect") if pad else gr_norm
        gr_x = np.arange(len(gr_padded), dtype=np.float64)

        h32 = np.float32(h)

        def _harmonics(sig: np.ndarray) -> np.ndarray:
            m_len = sig.shape[0]
            if factor == 1 or m_len == len(gr_padded):
                gr_up = gr_padded
            else:
                gr_up = np.interp(
                    np.arange(m_len, dtype=np.float64) / float(factor),
                    gr_x,
                    gr_padded,
                ).astype(np.float32)
            t_sig = np.tanh(sig)
            even = np.float32(0.15) * (t_sig * t_sig)
            return (
                h32
                * gr_up[:, np.newaxis]
                * (np.tanh(sig * np.float32(1.2)) - sig + even)
            )

        color = oversampled_process(
            x,
            _harmonics,
            oversample=factor,
            frames_first=True,
        )
        # Remove DC locally with a 10 Hz one-pole blocker (steady-state initialized);
        # a whole-buffer mean subtraction leaves constant DC on silent tails.
        a_dc = float(np.exp(-2.0 * np.pi * 10.0 / float(SAMPLE_RATE)))
        zi = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
        lp_color, _ = safe_lfilter(
            [1.0 - a_dc],
            [1.0, -a_dc],
            color,
            axis=1,
            zi=zi[:, np.newaxis] * color[:, :1],
        )
        color = (color - lp_color).astype(np.float32, copy=False)
        x = x + color

    m = np.float32(np.clip(mix, 0.0, 1.0))
    out = (np.float32(1.0) - m) * dry + m * x
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))


MAXIMIZER_CHARACTERS: frozenset[str] = frozenset({"transparent", "punchy", "modern"})


def upward_compressor(
    buf: AudioBuffer,
    *,
    threshold_db: float = -30.0,
    ratio: float = 2.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    max_boost_db: float = 12.0,
    floor_db: float = -72.0,
    knee_db: float = 4.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Upward compressor that lifts quiet passages below ``threshold_db`` up to ``max_boost_db``."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(float(mix), 0.0, 1.0))
    if m <= 0.0 or float(ratio) <= 1.0 or float(max_boost_db) <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    hop = 48
    n_blocks = (n + hop - 1) // hop
    pad = n_blocks * hop - n
    sig = np.maximum(np.abs(dry[0]), np.abs(dry[1]))
    if pad:
        sig = np.pad(sig, (0, pad))
    blk_rms = np.sqrt(np.mean(sig.reshape(n_blocks, hop) ** 2, axis=1))

    dt = hop / float(SAMPLE_RATE)
    att_c = float(np.exp(-dt / max(1e-6, float(attack_ms) * 1e-3)))
    rel_c = float(np.exp(-dt / max(1e-6, float(release_ms) * 1e-3)))
    slope = 1.0 - 1.0 / max(1.0, float(ratio))
    thresh = float(threshold_db)
    floor = float(floor_db)
    cap = float(max_boost_db)
    knee = max(0.0, float(knee_db))
    half_k = 0.5 * knee

    env = 0.0
    boost_db = np.zeros(n_blocks, dtype=np.float64)
    for i in range(n_blocks):
        v = float(blk_rms[i])
        env = (
            att_c * env + (1.0 - att_c) * v
            if v > env
            else rel_c * env + (1.0 - rel_c) * v
        )
        lvl_db = 20.0 * float(np.log10(max(env, 1e-12)))
        if lvl_db <= floor:
            g = 0.0
        else:
            under = thresh - lvl_db
            if knee > 1e-9:
                if under <= -half_k:
                    g = 0.0
                elif under < half_k:
                    g = slope * ((under + half_k) ** 2) / (2.0 * knee)
                else:
                    g = slope * under
            else:
                g = slope * under if under > 0.0 else 0.0
            # Fade boost smoothly near noise floor to avoid lifting silence
            floor_fade = float(np.clip((lvl_db - floor) / 12.0, 0.0, 1.0))
            g = min(cap, g) * floor_fade
        boost_db[i] = g

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    gain = np.power(
        10.0, np.interp(np.arange(n, dtype=np.float64), centers, boost_db) / 20.0
    )
    wet = dry * gain[np.newaxis, :]
    out = (1.0 - m) * dry + m * wet
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return AudioBuffer(out.astype(np.float32))


def _maximizer_apply_gain_interp_kernel(
    x_ch: np.ndarray,
    g_blk: np.ndarray,
    hop: int,
    ceil_lin: float,
) -> np.ndarray:
    """O(1) uniform-grid float32 linear gain interpolation fused with instantaneous ceiling cap."""
    n = x_ch.shape[0]
    n_blk = g_blk.shape[0]
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    inv_hop = 1.0 / float(hop)
    half_hop = 0.5 * float(hop)
    last_blk = n_blk - 1
    ceil_f = np.float32(ceil_lin)
    for i in range(n):
        pos = (float(i) - half_hop) * inv_hop
        if pos <= 0.0:
            g = float(g_blk[0])
        elif pos >= float(last_blk):
            g = float(g_blk[last_blk])
        else:
            idx = int(pos)
            frac = pos - float(idx)
            g = float(g_blk[idx]) * (1.0 - frac) + float(g_blk[idx + 1]) * frac
        v = x_ch[i]
        av = -v if v < np.float32(0.0) else v
        if av > np.float32(1e-12):
            cap = ceil_f / av
            if cap < np.float32(g):
                g_f = cap
            else:
                g_f = np.float32(g)
        else:
            g_f = np.float32(g)
        out[i] = v * g_f
    return out


def _maximizer_apply_gain_interp_stereo_kernel(
    x_f32: np.ndarray,
    g_blk: np.ndarray,
    hop: int,
    ceil_lin: float,
) -> np.ndarray:
    """Stereo-linked O(1) uniform-grid float32 gain interpolation fused with per-channel cap."""
    n = x_f32.shape[1]
    n_blk = g_blk.shape[0]
    out = np.empty((2, n), dtype=np.float32)
    if n == 0:
        return out
    inv_hop = 1.0 / float(hop)
    half_hop = 0.5 * float(hop)
    last_blk = n_blk - 1
    ceil_f = np.float32(ceil_lin)
    for i in range(n):
        pos = (float(i) - half_hop) * inv_hop
        if pos <= 0.0:
            g = float(g_blk[0])
        elif pos >= float(last_blk):
            g = float(g_blk[last_blk])
        else:
            idx = int(pos)
            frac = pos - float(idx)
            g = float(g_blk[idx]) * (1.0 - frac) + float(g_blk[idx + 1]) * frac
        g_f = np.float32(g)
        for ch in range(2):
            v = x_f32[ch, i]
            av = -v if v < np.float32(0.0) else v
            if av > np.float32(1e-12):
                cap = ceil_f / av
                out[ch, i] = v * (min(g_f, cap))
            else:
                out[ch, i] = v * g_f
    return out


def _maximizer_limit_core(
    x: np.ndarray,
    *,
    sr: int,
    ceil_lin: float,
    release_ms: float,
    lookahead_ms: float,
    char: str,
    link: float,
) -> np.ndarray:
    """Stereo lookahead dual-stage release brickwall limiter core at sample rate ``sr``."""
    from scipy.ndimage import maximum_filter1d

    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    n = x_f32.shape[1]
    if n == 0:
        return x_f32.copy()
    la_samples = max(1, round(float(np.clip(lookahead_ms, 0.5, 20.0)) * 1e-3 * sr))

    al = np.abs(x_f32[0])
    ar = np.abs(x_f32[1])
    linked_abs = np.maximum(al, ar)

    # Centered lookahead peak window (single filter pass when fully stereo-linked)
    win = max(3, la_samples * 2 + 1)
    win_clamped = min(n, win)
    if link >= 1.0 - 1e-6:
        peak_l = maximum_filter1d(linked_abs, size=win_clamped)
        peak_r = peak_l
    else:
        link32 = np.float32(link)
        one_m_link32 = np.float32(1.0 - link)
        det_l = link32 * linked_abs + one_m_link32 * al
        det_r = link32 * linked_abs + one_m_link32 * ar
        peak_l = maximum_filter1d(det_l, size=win_clamped)
        peak_r = maximum_filter1d(det_r, size=win_clamped)

    # Character-tuned dual-stage release constants
    rel_scale = {"transparent": 1.0, "punchy": 0.55, "modern": 0.75}[char]
    eff_rel_ms = max(5.0, float(release_ms) * rel_scale)
    hop = max(16, round(16 * (sr / float(SAMPLE_RATE))))
    n_blocks = (n + hop - 1) // hop
    pad = n_blocks * hop - n
    dt = hop / float(sr)
    fast_rel = float(np.exp(-dt / (eff_rel_ms * 0.35 * 1e-3)))
    slow_rel = float(np.exp(-dt / (eff_rel_ms * 2.2 * 1e-3)))
    att_c = float(np.exp(-dt / max(1e-5, la_samples / float(sr) * 0.5)))

    release_fn = _get_jit_kernel(_maximizer_release_loop_impl)
    ceil32 = np.float32(ceil_lin)
    eps32 = np.float32(1e-12)
    one32 = np.float32(1.0)

    if link >= 1.0 - 1e-6:
        p_pad = np.pad(peak_l, (0, pad), mode="edge") if pad else peak_l
        p_blk = p_pad.reshape(n_blocks, hop).max(axis=1)
        req_gr = np.ascontiguousarray(
            np.minimum(one32, ceil32 / np.maximum(p_blk, eps32)), dtype=np.float32
        )
        g_blk = np.ascontiguousarray(
            release_fn(req_gr, att_c, fast_rel, slow_rel), dtype=np.float32
        )
        stereo_interp = _get_jit_kernel(_maximizer_apply_gain_interp_stereo_kernel)
        return np.asarray(
            stereo_interp(x_f32, g_blk, int(hop), float(ceil_lin)), dtype=np.float32
        )

    out = np.empty_like(x_f32)
    ch_interp = _get_jit_kernel(_maximizer_apply_gain_interp_kernel)
    for ch_idx, peak_ch in ((0, peak_l), (1, peak_r)):
        p_pad = np.pad(peak_ch, (0, pad), mode="edge") if pad else peak_ch
        p_blk = p_pad.reshape(n_blocks, hop).max(axis=1)
        req_gr = np.ascontiguousarray(
            np.minimum(one32, ceil32 / np.maximum(p_blk, eps32)), dtype=np.float32
        )
        g_blk = np.ascontiguousarray(
            release_fn(req_gr, att_c, fast_rel, slow_rel), dtype=np.float32
        )
        out[ch_idx] = ch_interp(x_f32[ch_idx], g_blk, int(hop), float(ceil_lin))
    return out


def adaptive_maximizer(
    buf: AudioBuffer,
    *,
    threshold_db: float = -1.0,
    ceiling_db: float = -1.0,
    release_ms: float = 80.0,
    lookahead_ms: float = 4.0,
    character: Literal["transparent", "punchy", "modern"] = "transparent",
    transient_emphasis: float = 0.0,
    true_peak: bool = True,
    stereo_link: float = 1.0,
    verify_true_peak: bool = True,
) -> AudioBuffer:
    """Lookahead adaptive brickwall maximizer with program-dependent dual-stage release."""
    from scipy import signal

    char = str(character).strip().lower()
    if char not in MAXIMIZER_CHARACTERS:
        raise ValueError(
            f"maximizer character must be one of {sorted(MAXIMIZER_CHARACTERS)}, got {character!r}"
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    n = buf.num_samples
    x = np.ascontiguousarray(buf.data, dtype=np.float32)
    drive_db = float(ceiling_db) - float(threshold_db)
    if drive_db > 0.0:
        x = x * np.float32(10.0 ** (drive_db / 20.0))

    ceil_lin = float(10.0 ** (float(ceiling_db) / 20.0))

    # Optional transient emphasis before limiting using fast-vs-slow one-pole envelopes
    # so sharp attacks yield a positive crest while steady tones stay near zero.
    te = float(np.clip(transient_emphasis, 0.0, 1.0))
    if te > 1e-6:
        abs_mono = np.maximum(np.abs(x[0]), np.abs(x[1])).astype(np.float64)
        alpha_fast = float(1.0 - np.exp(-1.0 / max(1.0, 0.001 * SAMPLE_RATE)))
        alpha_slow = float(1.0 - np.exp(-1.0 / max(1.0, 0.025 * SAMPLE_RATE)))
        fast_env = signal.lfilter([alpha_fast], [1.0, -(1.0 - alpha_fast)], abs_mono)
        slow_env = signal.lfilter([alpha_slow], [1.0, -(1.0 - alpha_slow)], abs_mono)
        crest = np.clip((fast_env - slow_env) / np.maximum(slow_env, 1e-6), 0.0, 2.0)
        x = (x * (1.0 + 0.35 * te * crest).astype(np.float32)[np.newaxis, :]).astype(
            np.float32, copy=False
        )

    link = float(np.clip(stereo_link, 0.0, 1.0))

    if true_peak and n > 1:
        from vibewhl.core.dsp import measure_true_peak_dbtp, oversampled_process

        os_factor = 4
        # Small 0.08 dB margin absorbs decimation-filter Gibbs ripple so 4x VHQ true
        # peak stays at or below ceiling_db without mix-wide post-hoc attenuation.
        ceil_os = ceil_lin * float(10.0 ** (-0.08 / 20.0))
        tracked_os_peak = 0.0

        def _os_limit(frames_os: np.ndarray) -> np.ndarray:
            nonlocal tracked_os_peak
            # frames_os is (N_os, 2) float32; keep oversampled buffer in float32
            limited_os = _maximizer_limit_core(
                frames_os.T,
                sr=SAMPLE_RATE * os_factor,
                ceil_lin=ceil_os,
                release_ms=release_ms,
                lookahead_ms=lookahead_ms,
                char=char,
                link=link,
            )
            if limited_os.size:
                c_pk = max(float(limited_os.max()), float(-limited_os.min()))
                tracked_os_peak = max(tracked_os_peak, c_pk)
            return np.ascontiguousarray(limited_os.T, dtype=np.float32)

        out_f32 = oversampled_process(
            x,
            _os_limit,
            oversample=os_factor,
            frames_first=True,
        )
        res = AudioBuffer(np.ascontiguousarray(out_f32, dtype=np.float32))
        if verify_true_peak:
            # Reuse tracked 4x oversampled peak: only run a second 4x VHQ verification
            # resample if sample peak or oversampled peak is close to ceiling_db.
            sample_pk = max(float(res.data.max()), float(-res.data.min()))
            safe_margin_lin = ceil_lin * float(10.0 ** (-0.06 / 20.0))
            if sample_pk > safe_margin_lin or tracked_os_peak > ceil_lin * 0.995:
                tp = measure_true_peak_dbtp(res, oversample=4, quality="VHQ")
                if np.isfinite(tp) and tp > float(ceiling_db):
                    res = res.apply_gain_db((float(ceiling_db) - 0.01) - tp)
        return res

    out = _maximizer_limit_core(
        x,
        sr=SAMPLE_RATE,
        ceil_lin=ceil_lin,
        release_ms=release_ms,
        lookahead_ms=lookahead_ms,
        char=char,
        link=link,
    )
    return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))
