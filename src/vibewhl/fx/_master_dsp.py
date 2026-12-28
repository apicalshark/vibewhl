"""Leaf mastering DSP primitives and master_bus hook storage.

Extracted out of ``vibewhl.fx.master`` so ``vibewhl.fx.chain`` can wrap
``apply_3band_mbc``, ``apply_tape_warmth``, ``apply_ultrasonic_lowpass``,
``apply_soft_clipper``, and ``master_bus`` without forming a cycle with
``vibewhl.fx.master``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    ANTI_DENORMAL_OFFSET,
    SILENCE_FLUSH_THRESHOLD,
    oversampled_process,
    safe_sosfilt,
    validate_oversample,
)
from vibewhl.core.errors import DSPExecutionError

_MASTER_BUS_FN: Callable[..., AudioBuffer] | None = None
_SOFT_CLIP_RESOLVER: Callable[[], Callable[..., np.ndarray]] | None = None

__all__ = [
    "_apply_3band_mbc",
    "_causal_ar_envelope",
    "_gated_band_rms",
    "_lr4_allpass",
    "_lr4_hp",
    "_lr4_lp",
    "_oversampled_soft_clip",
    "apply_3band_mbc",
    "apply_soft_clipper",
    "apply_tape_warmth",
    "apply_ultrasonic_lowpass",
    "get_master_bus",
    "register_master_bus",
    "register_soft_clip_resolver",
]


def register_master_bus(fn: Callable[..., AudioBuffer]) -> None:
    """Register the ``master_bus`` callable (populated by ``vibewhl.fx``)."""
    global _MASTER_BUS_FN
    _MASTER_BUS_FN = fn


def register_soft_clip_resolver(
    resolver: Callable[[], Callable[..., np.ndarray]],
) -> None:
    """Register a resolver for ``_oversampled_soft_clip`` (populated by ``vibewhl.fx.master``)."""
    global _SOFT_CLIP_RESOLVER
    _SOFT_CLIP_RESOLVER = resolver


def get_master_bus() -> Callable[..., AudioBuffer]:
    """Return the registered ``master_bus`` callable."""
    if _MASTER_BUS_FN is None:
        raise DSPExecutionError(
            "master_bus handler is not registered; import vibewhl.fx first."
        )
    return _MASTER_BUS_FN


@lru_cache(maxsize=64)
def _lr4_lp_sos(fc: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Cached 2-section SOS for causal 4th-order Linkwitz-Riley low-pass."""
    from scipy import signal

    sos = signal.butter(
        2, float(fc), btype="lowpass", fs=int(sample_rate), output="sos"
    )
    return np.ascontiguousarray(np.vstack((sos, sos)), dtype=np.float64)


@lru_cache(maxsize=64)
def _lr4_hp_sos(fc: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Cached 2-section SOS for causal 4th-order Linkwitz-Riley high-pass."""
    from scipy import signal

    sos = signal.butter(
        2, float(fc), btype="highpass", fs=int(sample_rate), output="sos"
    )
    return np.ascontiguousarray(np.vstack((sos, sos)), dtype=np.float64)


@lru_cache(maxsize=64)
def _lr4_allpass_sos(fc: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Cached 1-section SOS for causal LR4 all-pass phase compensator."""
    from scipy import signal

    sec = signal.butter(
        2, float(fc), btype="lowpass", fs=int(sample_rate), output="sos"
    )[0]
    a0, a1, a2 = sec[3], sec[4], sec[5]
    return np.array([[a2, a1, a0, 1.0, a1, a2]], dtype=np.float64)


@lru_cache(maxsize=64)
def _lr4_lp_allpass_sos(
    lo_cut: float, hi_cut: float, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Cached fused 3-section SOS combining LR4 low-pass at lo_cut with all-pass at hi_cut."""
    return np.ascontiguousarray(
        np.vstack(
            (
                _lr4_lp_sos(lo_cut, sample_rate),
                _lr4_allpass_sos(hi_cut, sample_rate),
            )
        ),
        dtype=np.float64,
    )


def _lr4_lp(
    x: np.ndarray,
    fc: float,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley low-pass (stacked 2-section SOS)."""
    return safe_sosfilt(
        _lr4_lp_sos(float(fc)),
        x,
        axis=1,
        offset=offset,
        flush_threshold=flush_threshold,
    )


def _lr4_hp(
    x: np.ndarray,
    fc: float,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley high-pass (stacked 2-section SOS)."""
    return safe_sosfilt(
        _lr4_hp_sos(float(fc)),
        x,
        axis=1,
        offset=offset,
        flush_threshold=flush_threshold,
    )


def _lr4_allpass(
    x: np.ndarray,
    fc: float,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray:
    """Causal LR4 all-pass phase compensator matching a split at ``fc``."""
    return safe_sosfilt(
        _lr4_allpass_sos(float(fc)),
        x,
        axis=1,
        offset=offset,
        flush_threshold=flush_threshold,
    )


def _causal_ar_envelope(
    linked: np.ndarray, *, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Strictly causal decoupled attack/release envelope follower at 16-sample block rate."""
    n = int(linked.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)

    hop = 16  # 0.333 ms @ 48 kHz
    n_blocks = (n + hop - 1) // hop
    full_blocks = n // hop
    rem = n - full_blocks * hop

    blk = np.empty(n_blocks, dtype=np.float64)
    if full_blocks > 0:
        blk[:full_blocks] = (
            linked[: full_blocks * hop].reshape(full_blocks, hop).mean(axis=1)
        )
    if rem > 0:
        blk[full_blocks] = float(linked[full_blocks * hop :].mean())

    fs_blk = SAMPLE_RATE / float(hop)
    a_att = float(
        np.exp(-1.0 / max(1e-3, (max(0.1, float(attack_ms)) / 1000.0) * fs_blk))
    )
    a_rel = float(
        np.exp(-1.0 / max(1e-3, (max(0.1, float(release_ms)) / 1000.0) * fs_blk))
    )
    b_att = 1.0 - a_att
    b_rel = 1.0 - a_rel

    # Smooth decoupled peak detector (Giannoulis et al., JAES 2012):
    # y1 tracks peaks with instant attack and smooth release; yl smooths y1 at attack_ms.
    from vibewhl.core.dsp import _decoupled_ar_envelope_blocks

    env_blk = _decoupled_ar_envelope_blocks(blk, a_att, b_att, a_rel, b_rel)

    # Strictly causal piecewise-linear reconstruction: block b ramps from env_blk[b-2]
    # to env_blk[b-1] so sample k depends only on samples < (k // hop) * hop <= k.
    knots = np.empty(n_blocks + 1, dtype=np.float64)
    knots[0] = 0.0
    knots[1] = 0.0
    if n_blocks >= 2:
        knots[2:] = env_blk[:-1]
    out = np.empty(n, dtype=np.float64)
    ramp = np.arange(hop, dtype=np.float64) * (1.0 / hop)
    if full_blocks > 0:
        out_2d = out[: full_blocks * hop].reshape(full_blocks, hop)
        k0 = knots[:full_blocks, None]
        k1 = knots[1 : full_blocks + 1, None]
        np.subtract(k1, k0, out=out_2d[:, :1])
        out_2d[:] = k0 + out_2d[:, :1] * ramp[None, :]
    if rem > 0:
        k0_r = knots[full_blocks]
        k1_r = knots[full_blocks + 1]
        out[full_blocks * hop :] = k0_r + (k1_r - k0_r) * ramp[:rem]
    return out


def _gated_band_rms(band: np.ndarray) -> float:
    """Estimate active-frame RMS of a stereo band using a 2-stage (-50 dBFS / -10 dB) gate."""
    n = int(band.shape[1])
    if n == 0:
        return 0.0

    ungated_rms = float(np.sqrt(np.mean(band**2)))
    frame_len = max(
        1, round(0.050 * SAMPLE_RATE)
    )  # 50 ms frames (2400 samples @ 48 kHz)
    if n < frame_len:
        return ungated_rms

    full_frames = n // frame_len
    rem = n - full_frames * frame_len
    n_frames = full_frames + (1 if rem > 0 else 0)
    frame_ms = np.empty(n_frames, dtype=np.float64)
    if full_frames > 0:
        head = band[:, : full_frames * frame_len].reshape(
            band.shape[0], full_frames, frame_len
        )
        frame_ms[:full_frames] = np.mean(head**2, axis=(0, 2))
    if rem > 0:
        frame_ms[full_frames] = float(np.mean(band[:, full_frames * frame_len :] ** 2))
    return _gated_rms_from_frame_ms(frame_ms, ungated_rms, n, frame_len)


def _gated_rms_from_frame_ms(
    frame_ms: np.ndarray, ungated_rms: float, n_samples: int, frame_len: int
) -> float:
    """Compute 2-stage (-50 dBFS / -10 dB) gated RMS from pre-accumulated 50 ms frame MS."""
    if n_samples == 0:
        return 0.0
    if n_samples < frame_len or frame_ms.size == 0:
        return ungated_rms
    abs_gate_sq = float(10.0 ** (-50.0 / 20.0)) ** 2
    active_ms = frame_ms[frame_ms > abs_gate_sq]
    if active_ms.size == 0:
        return ungated_rms
    active_rms = float(np.sqrt(np.mean(active_ms)))
    rel_gate_sq = (active_rms * float(10.0 ** (-10.0 / 20.0))) ** 2
    gated_ms = active_ms[active_ms > rel_gate_sq]
    if gated_ms.size == 0:
        return active_rms
    return float(np.sqrt(np.mean(gated_ms)))


def _fused_lr4_3band_ms_kernel(
    data: np.ndarray,
    sos_lo_ap: np.ndarray,
    sos_hp_lo: np.ndarray,
    sos_lp_hi: np.ndarray,
    sos_hp_hi: np.ndarray,
    frame_len: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
]:
    """Single-pass 3-band LR4 crossover + 50 ms stereo frame MS accumulation."""
    n = data.shape[1]
    b_lo = np.empty((2, n), dtype=np.float32)
    b_mid = np.empty((2, n), dtype=np.float32)
    b_hi = np.empty((2, n), dtype=np.float32)

    full_frames = n // frame_len
    rem = n - full_frames * frame_len
    n_frames = full_frames + (1 if rem > 0 else 0)
    ms_lo = np.zeros(n_frames, dtype=np.float64)
    ms_mid = np.zeros(n_frames, dtype=np.float64)
    ms_hi = np.zeros(n_frames, dtype=np.float64)

    # Extract SOS coefficients into local scalars for register allocation
    l0_b0, l0_b1, l0_b2, _, l0_a1, l0_a2 = sos_lo_ap[0]
    l1_b0, l1_b1, l1_b2, _, l1_a1, l1_a2 = sos_lo_ap[1]
    l2_b0, l2_b1, l2_b2, _, l2_a1, l2_a2 = sos_lo_ap[2]
    hl0_b0, hl0_b1, hl0_b2, _, hl0_a1, hl0_a2 = sos_hp_lo[0]
    hl1_b0, hl1_b1, hl1_b2, _, hl1_a1, hl1_a2 = sos_hp_lo[1]
    m0_b0, m0_b1, m0_b2, _, m0_a1, m0_a2 = sos_lp_hi[0]
    m1_b0, m1_b1, m1_b2, _, m1_a1, m1_a2 = sos_lp_hi[1]
    h0_b0, h0_b1, h0_b2, _, h0_a1, h0_a2 = sos_hp_hi[0]
    h1_b0, h1_b1, h1_b2, _, h1_a1, h1_a2 = sos_hp_hi[1]
    tot_lo = tot_mid = tot_hi = 0.0
    for ch in range(2):
        z00 = z01 = z10 = z11 = z20 = z21 = 0.0
        z30 = z31 = z40 = z41 = 0.0
        z50 = z51 = z60 = z61 = 0.0
        z70 = z71 = z80 = z81 = 0.0
        f_idx = f_cnt = 0
        acc_lo = acc_mid = acc_hi = 0.0
        for i in range(n):
            x = float(data[ch, i]) + (1e-200 if (i & 31) == 0 else 0.0)

            y = l0_b0 * x + z00
            z00 = l0_b1 * x - l0_a1 * y + z01
            z01 = l0_b2 * x - l0_a2 * y
            y2 = l1_b0 * y + z10
            z10 = l1_b1 * y - l1_a1 * y2 + z11
            z11 = l1_b2 * y - l1_a2 * y2
            ylo = l2_b0 * y2 + z20
            z20 = l2_b1 * y2 - l2_a1 * ylo + z21
            z21 = l2_b2 * y2 - l2_a2 * ylo

            r1 = hl0_b0 * x + z30
            z30 = hl0_b1 * x - hl0_a1 * r1 + z31
            z31 = hl0_b2 * x - hl0_a2 * r1
            rest = hl1_b0 * r1 + z40
            z40 = hl1_b1 * r1 - hl1_a1 * rest + z41
            z41 = hl1_b2 * r1 - hl1_a2 * rest

            m1 = m0_b0 * rest + z50
            z50 = m0_b1 * rest - m0_a1 * m1 + z51
            z51 = m0_b2 * rest - m0_a2 * m1
            ymid = m1_b0 * m1 + z60
            z60 = m1_b1 * m1 - m1_a1 * ymid + z61
            z61 = m1_b2 * m1 - m1_a2 * ymid

            h1 = h0_b0 * rest + z70
            z70 = h0_b1 * rest - h0_a1 * h1 + z71
            z71 = h0_b2 * rest - h0_a2 * h1
            yhi = h1_b0 * h1 + z80
            z80 = h1_b1 * h1 - h1_a1 * yhi + z81
            z81 = h1_b2 * h1 - h1_a2 * yhi

            flo = np.float32(ylo)
            fmid = np.float32(ymid)
            fhi = np.float32(yhi)
            b_lo[ch, i] = flo
            b_mid[ch, i] = fmid
            b_hi[ch, i] = fhi

            dlo = float(flo)
            dmid = float(fmid)
            dhi = float(fhi)
            acc_lo += dlo * dlo
            acc_mid += dmid * dmid
            acc_hi += dhi * dhi

            f_cnt += 1
            if f_cnt == frame_len:
                inv_denom = 1.0 / (2.0 * frame_len)
                ms_lo[f_idx] += acc_lo * inv_denom
                ms_mid[f_idx] += acc_mid * inv_denom
                ms_hi[f_idx] += acc_hi * inv_denom
                tot_lo += acc_lo
                tot_mid += acc_mid
                tot_hi += acc_hi
                acc_lo = 0.0
                acc_mid = 0.0
                acc_hi = 0.0
                f_cnt = 0
                f_idx += 1

        if f_cnt > 0:
            inv_denom = 1.0 / (2.0 * f_cnt)
            ms_lo[f_idx] += acc_lo * inv_denom
            ms_mid[f_idx] += acc_mid * inv_denom
            ms_hi[f_idx] += acc_hi * inv_denom
            tot_lo += acc_lo
            tot_mid += acc_mid
            tot_hi += acc_hi

    inv_tot = 1.0 / (2.0 * n) if n > 0 else 0.0
    return (
        b_lo,
        b_mid,
        b_hi,
        ms_lo,
        ms_mid,
        ms_hi,
        np.sqrt(tot_lo * inv_tot),
        np.sqrt(tot_mid * inv_tot),
        np.sqrt(tot_hi * inv_tot),
    )


def _fused_comp_band_kernel(
    band: np.ndarray,
    thresh: float,
    ratio_exp: float,
    a_att: float,
    b_att: float,
    a_rel: float,
    b_rel: float,
    hop: int,
) -> None:
    """Single-pass fused linked detector, block-rate causal AR envelope, and knot-interpolated gain."""
    n = band.shape[1]
    if n == 0:
        return
    inv_thresh = 1.0 / thresh
    inv_hop = 1.0 / float(hop)
    y1 = 0.0
    yl = 0.0
    k1 = 0.0
    g0 = 1.0
    g1 = 1.0

    start = 0
    while start < n:
        end = min(start + hop, n)
        c_len = end - start

        # Block mean of stereo-linked |L|, |R|
        s = 0.0
        for i in range(start, end):
            s += 0.5 * (abs(float(band[0, i])) + abs(float(band[1, i])))
        v = s / float(c_len)

        # Apply strictly causal linear gain ramp between block knots (g0 -> g1)
        if g0 < 1.0 or g1 < 1.0:
            dg = (g1 - g0) * inv_hop
            for j in range(c_len):
                g = np.float32(g0 + dg * j)
                band[0, start + j] = np.float32(band[0, start + j] * g)
                band[1, start + j] = np.float32(band[1, start + j] * g)

        # Advance decoupled AR peak detector and compute next knot gain once per block
        y1_rel = a_rel * y1 + b_rel * v
        y1 = max(y1_rel, v)
        yl = a_att * yl + b_att * y1
        k1 = yl
        g0 = g1
        g1 = np.exp(np.log(k1 * inv_thresh) * ratio_exp) if k1 > thresh else 1.0
        start = end


def _apply_3band_mbc(
    data: np.ndarray,
    *,
    ratio_lo: float,
    ratio_mid: float,
    ratio_hi: float,
    thresh_lo: float | None = None,
    thresh_mid: float | None = None,
    thresh_hi: float | None = None,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> np.ndarray:
    """3-band multiband compression with causal allpass-compensated LR4 crossovers (200/4000 Hz).

    Splits stereo audio causally using 4th-order Linkwitz-Riley crossovers with
    all-pass phase compensation on the low band so the summed bands have exact
    unity magnitude. Envelopes are stereo-linked and strictly causal
    (zero pre-ringing or pre-ducking), and per-band thresholds are computed
    relative to each band's gated active-frame RMS level so quiet and hot mixes
    receive consistent multiband compression regardless of silence or quiet intros.
    """
    if data.shape[1] == 0 or (
        ratio_lo <= 1.01 and ratio_mid <= 1.01 and ratio_hi <= 1.01
    ):
        return data.astype(np.float32, copy=True)

    from vibewhl.core._denormal import _get_jit_kernel

    n = int(data.shape[1])
    lo_cut = float(np.clip(low_hz, 30.0, 2000.0))
    hi_cut = float(np.clip(high_hz, max(lo_cut + 100.0, 500.0), 18000.0))

    sos_lo_ap = _lr4_lp_allpass_sos(lo_cut, hi_cut)
    sos_hp_lo = _lr4_hp_sos(lo_cut)
    sos_lp_hi = _lr4_lp_sos(hi_cut)
    sos_hp_hi = _lr4_hp_sos(hi_cut)

    frame_len = max(1, round(0.050 * SAMPLE_RATE))
    xover_kernel = _get_jit_kernel(_fused_lr4_3band_ms_kernel)
    (
        b_lo,
        b_mid,
        b_hi,
        ms_lo,
        ms_mid,
        ms_hi,
        ungated_lo,
        ungated_mid,
        ungated_hi,
    ) = xover_kernel(data, sos_lo_ap, sos_hp_lo, sos_lp_hi, sos_hp_hi, frame_len)

    comp_kernel = _get_jit_kernel(_fused_comp_band_kernel)
    hop = 16
    fs_blk = SAMPLE_RATE / float(hop)

    def _comp_band_inplace(
        band: np.ndarray,
        frame_ms: np.ndarray,
        ungated_rms: float,
        ratio: float,
        rel_thresh_db: float,
        attack_ms: float,
        release_ms: float,
        abs_thresh: float | None = None,
    ) -> None:
        if ratio <= 1.01:
            return
        band_rms = _gated_rms_from_frame_ms(frame_ms, ungated_rms, n, frame_len)
        if band_rms <= 1e-6:
            return
        if abs_thresh is not None and abs_thresh > 0.0:
            thresh = min(
                float(abs_thresh),
                max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4),
            )
        else:
            thresh = max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4)
        a_att = float(
            np.exp(-1.0 / max(1e-3, (max(0.1, float(attack_ms)) / 1000.0) * fs_blk))
        )
        a_rel = float(
            np.exp(-1.0 / max(1e-3, (max(0.1, float(release_ms)) / 1000.0) * fs_blk))
        )
        comp_kernel(
            band,
            float(thresh),
            float(1.0 / float(ratio) - 1.0),
            a_att,
            1.0 - a_att,
            a_rel,
            1.0 - a_rel,
            hop,
        )

    _comp_band_inplace(
        b_lo,
        ms_lo,
        ungated_lo,
        ratio_lo,
        rel_thresh_db=-4.0,
        attack_ms=15.0,
        release_ms=120.0,
        abs_thresh=thresh_lo,
    )
    _comp_band_inplace(
        b_mid,
        ms_mid,
        ungated_mid,
        ratio_mid,
        rel_thresh_db=-5.0,
        attack_ms=10.0,
        release_ms=90.0,
        abs_thresh=thresh_mid,
    )
    b_lo += b_mid
    _comp_band_inplace(
        b_hi,
        ms_hi,
        ungated_hi,
        ratio_hi,
        rel_thresh_db=-6.0,
        attack_ms=5.0,
        release_ms=60.0,
        abs_thresh=thresh_hi,
    )
    b_lo += b_hi
    return b_lo


def apply_3band_mbc(
    buf: AudioBuffer,
    *,
    ratio_lo: float = 2.0,
    ratio_mid: float = 2.2,
    ratio_hi: float = 2.5,
    thresh_lo: float = 0.22,
    thresh_mid: float = 0.18,
    thresh_hi: float = 0.12,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> AudioBuffer:
    """Apply 3-band causal LR4 multiband compression to an AudioBuffer."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    out = _apply_3band_mbc(
        buf.data,
        ratio_lo=ratio_lo,
        ratio_mid=ratio_mid,
        ratio_hi=ratio_hi,
        thresh_lo=thresh_lo,
        thresh_mid=thresh_mid,
        thresh_hi=thresh_hi,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


def _tape_blend_lp_dc_kernel(
    dry: np.ndarray,
    sat: np.ndarray,
    dry_w: float,
    wet_w: float,
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
    a_dc: float,
) -> np.ndarray:
    """Fused float32 blend + 2nd-order Butterworth LP + 5 Hz DC blocker."""
    n = dry.shape[1]
    out = np.empty((2, n), dtype=np.float32)
    b_dc = 1.0 - a_dc
    for ch in range(2):
        z0 = 0.0
        z1 = 0.0
        # Initialize DC tracker from first post-LP sample (matching lfilter_zi * y[0])
        x0 = dry_w * float(dry[ch, 0]) + wet_w * float(sat[ch, 0])
        lp_dc = b0 * x0
        for i in range(n):
            x = dry_w * float(dry[ch, i]) + wet_w * float(sat[ch, i])
            y = b0 * x + z0
            z0 = b1 * x - a1 * y + z1
            z1 = b2 * x - a2 * y
            lp_dc = a_dc * lp_dc + b_dc * y
            out[ch, i] = np.float32(y - lp_dc)
    return out


def apply_tape_warmth(
    buf: AudioBuffer, *, warmth: float = 0.0, oversample: int = 4
) -> AudioBuffer:
    """Apply oversampled even-harmonic warm tape saturation with HF roll-off and DC blocker."""
    from scipy import signal

    from vibewhl.core._denormal import _get_jit_kernel

    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if warmth <= 1e-4:
        return AudioBuffer(buf.data.copy())
    w = float(np.clip(warmth, 0.0, 1.0))
    drive = np.float32(1.0 + 0.85 * w)
    inv_norm = np.float32(1.0 / float(np.tanh(float(drive))))
    c06 = np.float32(0.06)

    def _tape_sat(sig: np.ndarray) -> np.ndarray:
        chunk = 65536
        for start in range(0, sig.shape[0], chunk):
            sl = sig[start : start + chunk]
            d = sl * drive
            sq = d * d
            sq *= c06
            d += sq
            np.tanh(d, out=d)
            d *= inv_norm
            sl[...] = d
        return sig

    sat = oversampled_process(
        buf.data,
        _tape_sat,
        oversample=factor,
        quality="MQ",
        frames_first=True,
        chunk_size=65536,
    )
    sos_lp = signal.butter(
        2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos"
    )
    b0, b1, b2, _, a1, a2 = (float(v) for v in sos_lp[0])
    a_dc = float(np.exp(-2.0 * np.pi * 5.0 / SAMPLE_RATE))
    dry_w = 1.0 - 0.45 * w
    wet_w = 0.45 * w
    kernel = _get_jit_kernel(_tape_blend_lp_dc_kernel)
    out = np.asarray(
        kernel(buf.data, sat, dry_w, wet_w, b0, b1, b2, a1, a2, a_dc),
        dtype=np.float32,
    )
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


def apply_ultrasonic_lowpass(
    buf: AudioBuffer,
    *,
    cutoff_hz: float = 18500.0,
    order: int = 4,
) -> AudioBuffer:
    """Apply a Butterworth ultrasonic lowpass filter to clean dense HF peaks."""
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 1000.0, SAMPLE_RATE * 0.49))
    ord_i = max(1, round(float(order)))
    sos = signal.butter(ord_i, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    cleaned = safe_sosfilt(sos, buf.data.astype(np.float64), axis=1).astype(np.float32)
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def apply_soft_clipper(
    buf: AudioBuffer,
    *,
    ceiling_db: float = -0.9,
    oversample: int = 4,
    drive_db: float = 0.0,
) -> AudioBuffer:
    """Apply reflection-padded oversampled tanh soft-clipping to tame peaks without aliasing."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    data = buf.data
    if abs(float(drive_db)) > 1e-6:
        data = (data * np.float32(10.0 ** (float(drive_db) / 20.0))).astype(np.float32)
    os_factor = max(1, round(float(oversample)))
    clip_fn = (
        _SOFT_CLIP_RESOLVER()
        if _SOFT_CLIP_RESOLVER is not None
        else _oversampled_soft_clip
    )
    cleaned = clip_fn(
        data, float(ceiling_db) - 0.25, oversample=os_factor, quality="VHQ"
    )
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def _oversampled_soft_clip(
    data: np.ndarray,
    ceil_db: float,
    *,
    oversample: int = 4,
    quality: str = "VHQ",
) -> np.ndarray:
    """Oversampled tanh soft clipper with reflection edge padding to suppress aliasing."""
    frames_ch = np.ascontiguousarray(data.T, dtype=np.float32)
    n = frames_ch.shape[0]
    if n == 0:
        return data.astype(np.float32, copy=True)
    os_factor = int(max(1, oversample))
    pad = int(min(4096, max(0, n - 1))) if os_factor > 1 and n > 1 else 0
    if pad:
        frames_ch = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    if os_factor > 1:
        os_frames = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality=quality,
        )
    else:
        os_frames = frames_ch.copy()
    ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
    os_frames *= np.float32(1.0 / max(1e-6, ceil_lin))
    np.tanh(os_frames, out=os_frames)
    os_frames *= np.float32(ceil_lin)
    if os_factor > 1:
        down = soxr.resample(
            os_frames,
            SAMPLE_RATE * os_factor,
            SAMPLE_RATE,
            quality=quality,
        )
        if pad:
            down = down[pad : pad + n]
    else:
        down = os_frames
    if down.shape[0] < n:
        down = np.pad(down, ((0, n - down.shape[0]), (0, 0)))
    return np.ascontiguousarray(down[:n].T, dtype=np.float32)
