"""Pure-Python vocal DSP stages: channel vocoder, scale-quantized pitch correction, and formant shifting."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    ANTI_DENORMAL_OFFSET,
    SILENCE_FLUSH_THRESHOLD,
    _get_jit_kernel,
)
from vibewhl.theory.harmony import SCALES, pitch_class

_ENV_HOP: int = 16
_ENV_HOP_WEIGHTS_F64: np.ndarray = np.arange(_ENV_HOP, dtype=np.float64) / float(
    _ENV_HOP
)
_ENV_HOP_WEIGHTS_F32: np.ndarray = np.arange(_ENV_HOP, dtype=np.float32) / np.float32(
    _ENV_HOP
)
_SAW_TABLE_SIZE: int = 8192
_SAW_TABLE_MASK: int = _SAW_TABLE_SIZE - 1


def _soft_ceiling(out: np.ndarray) -> AudioBuffer:
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))


def _attack_release_envelope_blocks(
    rectified: np.ndarray, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Compute `(2, n_blocks)` block-rate asymmetric attack/release envelope at `hop = 16`."""
    n = rectified.shape[1]
    if n == 0:
        return np.zeros((rectified.shape[0], 0), dtype=np.float64)

    hop = _ENV_HOP
    n_full, rem = divmod(n, hop)
    n_blocks = n_full + (1 if rem > 0 else 0)
    n_ch = rectified.shape[0]
    blocks = np.empty((n_ch, n_blocks), dtype=np.float64)
    if n_full > 0:
        blocks[:, :n_full] = (
            rectified[:, : n_full * hop]
            .reshape(n_ch, n_full, hop)
            .mean(axis=2, dtype=np.float64)
        )
    if rem > 0:
        pad_len = hop - rem
        tail = rectified[:, n_full * hop :]
        blocks[:, n_full] = (
            tail.sum(axis=1, dtype=np.float64)
            + float(pad_len) * tail[:, -1].astype(np.float64)
        ) / float(hop)

    fs_blk = SAMPLE_RATE / float(hop)
    a_att = float(np.exp(-1.0 / max(1e-3, (max(0.2, attack_ms) * 1e-3) * fs_blk)))
    a_rel = float(np.exp(-1.0 / max(1e-3, (max(1.0, release_ms) * 1e-3) * fs_blk)))

    from vibewhl.core.dsp import _asymmetric_ar_envelope_blocks

    return _asymmetric_ar_envelope_blocks(blocks, a_att, a_rel)


def _upsample_block_envelope(
    env_blk: np.ndarray, n: int, *, dtype: Any = np.float64
) -> np.ndarray:
    """Vectorized uniform-grid linear upsampling over `hop = 16`, matching `np.interp`."""
    n_ch = env_blk.shape[0]
    if n == 0:
        return np.zeros((n_ch, 0), dtype=dtype)

    n_blocks = env_blk.shape[1]
    out = np.empty((n_ch, n), dtype=dtype)
    full_samples = (n_blocks - 1) * _ENV_HOP
    if full_samples > 0:
        eb = env_blk.astype(dtype, copy=False)
        weights = _ENV_HOP_WEIGHTS_F32 if dtype == np.float32 else _ENV_HOP_WEIGHTS_F64
        diff = eb[:, 1:] - eb[:, :-1]
        interp = (
            eb[:, :-1, np.newaxis]
            + diff[:, :, np.newaxis] * weights[np.newaxis, np.newaxis, :]
        )
        out[:, :full_samples] = interp.reshape(n_ch, full_samples)
    # Clamp the final partial (or last full) block to the final block value, matching np.interp.
    out[:, full_samples:] = env_blk[:, -1:].astype(dtype, copy=False)
    return out


def _attack_release_envelope(
    rectified: np.ndarray, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Fast block-rate asymmetric attack/release envelope follower for `(2, N)` rectified audio."""
    n = rectified.shape[1]
    if n == 0:
        return np.zeros_like(rectified)

    env_blk = _attack_release_envelope_blocks(rectified, attack_ms, release_ms)
    return _upsample_block_envelope(env_blk, n, dtype=np.float64)


_DEFAULT_CEPSTRAL_ORDER: int = max(32, round(SAMPLE_RATE / 480.0))


def _cepstral_lifter(fft_size: int, cepstral_order: int) -> np.ndarray:
    """Build a symmetric Gaussian low-quefrency lifter window for real-cepstrum envelope extraction."""
    order = max(8, min(fft_size // 4, int(cepstral_order)))
    q = np.minimum(np.arange(fft_size), fft_size - np.arange(fft_size)).astype(
        np.float64
    )
    return np.exp(-0.5 * (q / float(order)) ** 2)


def _cepstral_envelope(
    log_mag: np.ndarray, lifter: np.ndarray, fft_size: int
) -> np.ndarray:
    """Extract smooth log-magnitude spectral envelope via real cepstrum along axis 0."""
    cep = np.fft.irfft(log_mag, n=fft_size, axis=0)
    if log_mag.ndim == 2:
        return np.fft.rfft(cep * lifter[:, np.newaxis], n=fft_size, axis=0).real
    return np.fft.rfft(cep * lifter, n=fft_size, axis=0).real


@functools.lru_cache(maxsize=64)
def _build_bandlimited_saw_table_cached(freq_key: float) -> np.ndarray:
    """Synthesize a cached power-of-two bandlimited sawtooth wavetable via `np.fft.irfft`."""
    nyquist_limit = 0.48 * SAMPLE_RATE
    k_max = min(int(np.floor(nyquist_limit / freq_key)), _SAW_TABLE_SIZE // 2 - 1)
    if k_max < 1:
        return np.zeros(_SAW_TABLE_SIZE + 1, dtype=np.float32)

    k = np.arange(1, k_max + 1, dtype=np.float64)
    weights = 1.0 / k
    # Mild raised-cosine roll-off on the top 10% of harmonics reduces Gibbs ringing without aliasing.
    if k_max >= 8:
        taper_start = max(1, int(np.floor(k_max * 0.9)))
        taper_span = max(1, k_max - taper_start + 1)
        taper_mask = k > taper_start
        u = (k[taper_mask] - taper_start) / float(taper_span)
        weights[taper_mask] *= 0.5 * (1.0 + np.cos(np.pi * u))

    spec = np.zeros(_SAW_TABLE_SIZE // 2 + 1, dtype=np.complex128)
    # irfft(1j * (M / pi) * w)[m] = (-2 / pi) * sum_k w_k * sin(2 * pi * k * m / M)
    spec[1 : k_max + 1] = 1j * (float(_SAW_TABLE_SIZE) / np.pi) * weights
    raw_table = np.fft.irfft(spec, n=_SAW_TABLE_SIZE)

    table = np.empty(_SAW_TABLE_SIZE + 1, dtype=np.float32)
    table[:_SAW_TABLE_SIZE] = raw_table
    table[_SAW_TABLE_SIZE] = table[0]
    return table


def _build_bandlimited_saw_table(freq_hz: float) -> np.ndarray:
    """Synthesize a power-of-two bandlimited sawtooth wavetable via `np.fft.irfft`."""
    return _build_bandlimited_saw_table_cached(round(float(freq_hz), 6))


def _synthesize_saw_stack_kernel(
    tbl_base: np.ndarray,
    tbl_l1: np.ndarray,
    tbl_l2: np.ndarray,
    tbl_r1: np.ndarray,
    tbl_r2: np.ndarray,
    inc_base: float,
    inc_l1: float,
    inc_l2: float,
    inc_r1: float,
    inc_r2: float,
    num_samples: int,
) -> np.ndarray:
    """Synthesize the 6-oscillator detuned stereo sawtooth vocoder carrier in a single pass."""
    out = np.empty((2, num_samples), dtype=np.float32)
    size = float(_SAW_TABLE_SIZE)
    scale = np.float32(1.0 / 3.0)
    p0 = 0.0
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    p4 = 0.0
    for i in range(num_samples):
        i0 = int(p0)
        f0 = p0 - i0
        v0 = tbl_base[i0] + f0 * (tbl_base[i0 + 1] - tbl_base[i0])

        i1 = int(p1)
        f1 = p1 - i1
        v1 = tbl_l1[i1] + f1 * (tbl_l1[i1 + 1] - tbl_l1[i1])

        i2 = int(p2)
        f2 = p2 - i2
        v2 = tbl_l2[i2] + f2 * (tbl_l2[i2 + 1] - tbl_l2[i2])

        i3 = int(p3)
        f3 = p3 - i3
        v3 = tbl_r1[i3] + f3 * (tbl_r1[i3 + 1] - tbl_r1[i3])

        i4 = int(p4)
        f4 = p4 - i4
        v4 = tbl_r2[i4] + f4 * (tbl_r2[i4 + 1] - tbl_r2[i4])

        out[0, i] = np.float32(v0 + v1 + v2) * scale
        out[1, i] = np.float32(v3 + v0 + v4) * scale

        p0 += inc_base
        if p0 >= size:
            p0 -= size
        p1 += inc_l1
        if p1 >= size:
            p1 -= size
        p2 += inc_l2
        if p2 >= size:
            p2 -= size
        p3 += inc_r1
        if p3 >= size:
            p3 -= size
        p4 += inc_r2
        if p4 >= size:
            p4 -= size
    return out


def _bandlimited_saw(freq_hz: float, t: np.ndarray) -> np.ndarray:
    """Synthesize an alias-free bandlimited sawtooth wave via an `irfft` wavetable."""
    n = t.size
    if n == 0 or freq_hz <= 0.0:
        return np.zeros(n, dtype=np.float32)

    nyquist_limit = 0.48 * SAMPLE_RATE
    if int(np.floor(nyquist_limit / freq_hz)) < 1:
        return np.zeros(n, dtype=np.float32)

    table = _build_bandlimited_saw_table(freq_hz)
    cycles = freq_hz * t
    phase = (cycles - np.floor(cycles)) * float(_SAW_TABLE_SIZE)
    idx = np.floor(phase).astype(np.intp) & _SAW_TABLE_MASK
    frac = (phase - np.floor(phase)).astype(np.float32)
    return table[idx] + frac * (table[idx + 1] - table[idx])


def _synthesize_vocoder_carrier(
    mode: Literal["saw", "noise", "saw_noise"],
    num_samples: int,
    carrier_freq_hz: float,
) -> np.ndarray:
    """Synthesize a rich harmonically dense bandlimited internal stereo carrier."""
    if num_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    rng = np.random.default_rng(0x70C0DE)

    if mode == "noise":
        return rng.uniform(-0.7, 0.7, size=(2, num_samples)).astype(np.float32)

    # Rich detuned stereo bandlimited sawtooth stack (octave + detune richness for vocoding).
    f0 = float(np.clip(carrier_freq_hz, 40.0, 2000.0))
    f_l1 = f0 * 1.004
    f_l2 = f0 * 2.002
    f_r1 = f0 * 0.996
    f_r2 = f0 * 1.998

    kernel = _get_jit_kernel(_synthesize_saw_stack_kernel)
    if kernel is not _synthesize_saw_stack_kernel:
        phase_scale = float(_SAW_TABLE_SIZE) / float(SAMPLE_RATE)
        carrier = np.asarray(
            kernel(
                _build_bandlimited_saw_table(f0),
                _build_bandlimited_saw_table(f_l1),
                _build_bandlimited_saw_table(f_l2),
                _build_bandlimited_saw_table(f_r1),
                _build_bandlimited_saw_table(f_r2),
                f0 * phase_scale,
                f_l1 * phase_scale,
                f_l2 * phase_scale,
                f_r1 * phase_scale,
                f_r2 * phase_scale,
                int(num_samples),
            ),
            dtype=np.float32,
        )
    else:
        t = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
        saw_base = _bandlimited_saw(f0, t)
        saw_l = saw_base + _bandlimited_saw(f_l1, t) + _bandlimited_saw(f_l2, t)
        saw_r = _bandlimited_saw(f_r1, t) + saw_base + _bandlimited_saw(f_r2, t)
        carrier = np.vstack([saw_l, saw_r]) * np.float32(1.0 / 3.0)

    if mode == "saw_noise":
        nz = rng.uniform(-1.0, 1.0, size=(2, num_samples)).astype(np.float32)
        carrier = np.float32(0.85) * carrier + np.float32(0.15) * nz
    return carrier


_VOCODER_CHUNK_SIZE: int = 65536
_VOCODER_CHUNK_OVERLAP: int = 2048


@functools.lru_cache(maxsize=64)
def _design_vocoder_filters_f64_cached(
    edges_key: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Design and cache float64 outer bandpass & interior LR4 lowpass SOS + steady-state zi."""
    from scipy import signal

    sos_hi = signal.butter(
        4, float(edges_key[-1]), btype="lowpass", fs=SAMPLE_RATE, output="sos"
    )
    sos_lo = signal.butter(
        4, float(edges_key[0]), btype="highpass", fs=SAMPLE_RATE, output="sos"
    )
    sos_bp = np.ascontiguousarray(np.vstack([sos_hi, sos_lo]), dtype=np.float64)
    zi_bp = np.ascontiguousarray(signal.sosfilt_zi(sos_bp), dtype=np.float64)

    n_lps = max(0, len(edges_key) - 2)
    sos_lps = np.empty((n_lps, 6), dtype=np.float64)
    zi_lps = np.empty((n_lps, 2), dtype=np.float64)
    for k, fc in enumerate(reversed(edges_key[1:-1])):
        s = signal.butter(2, float(fc), btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sos_lps[k] = s[0]
        zi_lps[k] = signal.sosfilt_zi(s)[0]
    return sos_bp, zi_bp, sos_lps, zi_lps


def _design_vocoder_filters(edges: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Design outer bandpass SOS and interior LR4 lowpass SOS sections in float64, cast to float32."""
    edges_key = tuple(round(float(e), 6) for e in edges)
    sos_bp_f64, _zi_bp, sos_lps_f64, _zi_lps = _design_vocoder_filters_f64_cached(
        edges_key
    )
    sos_bp = sos_bp_f64.astype(np.float32)
    sos_lps = [
        sos_lps_f64[k : k + 1].astype(np.float32) for k in range(sos_lps_f64.shape[0])
    ]
    return sos_bp, sos_lps


def _vocoder_mod_chunk_kernel(
    x_full: np.ndarray,
    in0: int,
    chunk_len: int,
    valid_start: int,
    valid_len: int,
    pad_left: int,
    pad_right: int,
    sos_bp: np.ndarray,
    zi_bp: np.ndarray,
    sos_lps: np.ndarray,
    zi_lps: np.ndarray,
    dither: float,
    flush_thresh: float,
    blk_offset: int,
    hop: int,
    out_rect_blocks: np.ndarray,
) -> None:
    """Zero-phase overlapping-chunk LR4 analysis + block-rate envelope accumulation (dual-channel ILP)."""
    n_bp = sos_bp.shape[0]
    n_lps = sos_lps.shape[0]
    n_bands = n_lps + 1

    rem_l = np.empty(chunk_len, dtype=np.float32)
    rem_r = np.empty(chunk_len, dtype=np.float32)
    lp_l = np.empty(chunk_len, dtype=np.float32)
    lp_r = np.empty(chunk_len, dtype=np.float32)
    rpad_max = max(pad_right, 1)
    rpad_l = np.empty(rpad_max, dtype=np.float64)
    rpad_r = np.empty(rpad_max, dtype=np.float64)

    n_full_blk = valid_len // hop
    rem_samps = valid_len - n_full_blk * hop
    inv_hop = 1.0 / float(hop)
    lp_pad_l = min(9, chunk_len - 1) if pad_left > 0 else 0
    lp_pad_r = min(9, chunk_len - 1) if pad_right > 0 else 0

    x0_l = float(x_full[0, in0]) + dither
    x0_r = float(x_full[1, in0]) + dither
    xn_l = float(x_full[0, in0 + chunk_len - 1]) + dither
    xn_r = float(x_full[1, in0 + chunk_len - 1]) + dither
    for i in range(chunk_len):
        rem_l[i] = np.float32(float(x_full[0, in0 + i]) + dither)
        rem_r[i] = np.float32(float(x_full[1, in0 + i]) + dither)

    # 1. Outer bandpass zero-phase SOS (dual-channel ILP, float64 state, float32 chunk buffers)
    for s in range(n_bp):
        b0 = sos_bp[s, 0]
        b1 = sos_bp[s, 1]
        b2 = sos_bp[s, 2]
        a1 = sos_bp[s, 4]
        a2 = sos_bp[s, 5]
        zi0 = zi_bp[s, 0]
        zi1 = zi_bp[s, 1]
        if s == 0:
            xs_l = (
                2.0 * x0_l - (float(x_full[0, in0 + pad_left]) + dither)
                if pad_left > 0
                else x0_l
            )
            xs_r = (
                2.0 * x0_r - (float(x_full[1, in0 + pad_left]) + dither)
                if pad_left > 0
                else x0_r
            )
        else:
            xs_l = float(rem_l[0])
            xs_r = float(rem_r[0])
        z0_l = zi0 * xs_l
        z1_l = zi1 * xs_l
        z0_r = zi0 * xs_r
        z1_r = zi1 * xs_r
        if pad_left > 0 and s == 0:
            for p in range(pad_left, 0, -1):
                xv_l = 2.0 * x0_l - (float(x_full[0, in0 + p]) + dither)
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = 2.0 * x0_r - (float(x_full[1, in0 + p]) + dither)
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            rem_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            rem_r[i] = np.float32(yv_r)
        if pad_right > 0:
            if s == 0:
                for p in range(pad_right):
                    xv_l = 2.0 * xn_l - (
                        float(x_full[0, in0 + chunk_len - 2 - p]) + dither
                    )
                    yv_l = b0 * xv_l + z0_l
                    z0_l = b1 * xv_l - a1 * yv_l + z1_l
                    z1_l = b2 * xv_l - a2 * yv_l
                    rpad_l[p] = yv_l
                    xv_r = 2.0 * xn_r - (
                        float(x_full[1, in0 + chunk_len - 2 - p]) + dither
                    )
                    yv_r = b0 * xv_r + z0_r
                    z0_r = b1 * xv_r - a1 * yv_r + z1_r
                    z1_r = b2 * xv_r - a2 * yv_r
                    rpad_r[p] = yv_r
            else:
                for p in range(pad_right):
                    xv_l = rpad_l[p]
                    yv_l = b0 * xv_l + z0_l
                    z0_l = b1 * xv_l - a1 * yv_l + z1_l
                    z1_l = b2 * xv_l - a2 * yv_l
                    rpad_l[p] = yv_l
                    xv_r = rpad_r[p]
                    yv_r = b0 * xv_r + z0_r
                    z0_r = b1 * xv_r - a1 * yv_r + z1_r
                    z1_r = b2 * xv_r - a2 * yv_r
                    rpad_r[p] = yv_r

    for s in range(n_bp):
        b0 = sos_bp[s, 0]
        b1 = sos_bp[s, 1]
        b2 = sos_bp[s, 2]
        a1 = sos_bp[s, 4]
        a2 = sos_bp[s, 5]
        zi0 = zi_bp[s, 0]
        zi1 = zi_bp[s, 1]
        xe_l = (
            rpad_l[pad_right - 1]
            if (pad_right > 0 and s == 0)
            else float(rem_l[chunk_len - 1])
        )
        xe_r = (
            rpad_r[pad_right - 1]
            if (pad_right > 0 and s == 0)
            else float(rem_r[chunk_len - 1])
        )
        z0_l = zi0 * xe_l
        z1_l = zi1 * xe_l
        z0_r = zi0 * xe_r
        z1_r = zi1 * xe_r
        if pad_right > 0 and s == 0:
            for p in range(pad_right - 1, -1, -1):
                xv_l = rpad_l[p]
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = rpad_r[p]
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len - 1, -1, -1):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            rem_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            rem_r[i] = np.float32(yv_r)

    for i in range(chunk_len):
        rem_l[i] = np.float32(float(rem_l[i]) + dither)
        rem_r[i] = np.float32(float(rem_r[i]) + dither)

    # 2. Telescoping LR4 interior lowpass splits (dual-channel ILP)
    band_idx = n_bands - 1
    for k in range(n_lps):
        b0 = sos_lps[k, 0]
        b1 = sos_lps[k, 1]
        b2 = sos_lps[k, 2]
        a1 = sos_lps[k, 4]
        a2 = sos_lps[k, 5]
        zi0 = zi_lps[k, 0]
        zi1 = zi_lps[k, 1]

        x0_l = float(rem_l[0])
        x0_r = float(rem_r[0])
        xn_l = float(rem_l[chunk_len - 1])
        xn_r = float(rem_r[chunk_len - 1])
        xs_l = 2.0 * x0_l - float(rem_l[lp_pad_l]) if lp_pad_l > 0 else x0_l
        xs_r = 2.0 * x0_r - float(rem_r[lp_pad_l]) if lp_pad_l > 0 else x0_r
        z0_l = zi0 * xs_l
        z1_l = zi1 * xs_l
        z0_r = zi0 * xs_r
        z1_r = zi1 * xs_r
        if lp_pad_l > 0:
            for p in range(lp_pad_l, 0, -1):
                xv_l = 2.0 * x0_l - float(rem_l[p])
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = 2.0 * x0_r - float(rem_r[p])
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            lp_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            lp_r[i] = np.float32(yv_r)
        if lp_pad_r > 0:
            for p in range(lp_pad_r):
                xv_l = 2.0 * xn_l - float(rem_l[chunk_len - 2 - p])
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                rpad_l[p] = yv_l
                xv_r = 2.0 * xn_r - float(rem_r[chunk_len - 2 - p])
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
                rpad_r[p] = yv_r
            xe_l = rpad_l[lp_pad_r - 1]
            xe_r = rpad_r[lp_pad_r - 1]
        else:
            xe_l = float(lp_l[chunk_len - 1])
            xe_r = float(lp_r[chunk_len - 1])
        z0_l = zi0 * xe_l
        z1_l = zi1 * xe_l
        z0_r = zi0 * xe_r
        z1_r = zi1 * xe_r
        if lp_pad_r > 0:
            for p in range(lp_pad_r - 1, -1, -1):
                xv_l = rpad_l[p]
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = rpad_r[p]
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len - 1, -1, -1):
            xv_l = float(lp_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            lp_l[i] = np.float32(yv_l)
            xv_r = float(lp_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            lp_r[i] = np.float32(yv_r)

        for b in range(n_full_blk):
            base = valid_start + b * hop
            acc_l = 0.0
            acc_r = 0.0
            for j in range(hop):
                bl = float(rem_l[base + j]) - float(lp_l[base + j])
                abl = -bl if bl < 0.0 else bl
                if abl >= flush_thresh:
                    acc_l += abl
                br = float(rem_r[base + j]) - float(lp_r[base + j])
                abr = -br if br < 0.0 else br
                if abr >= flush_thresh:
                    acc_r += abr
            out_rect_blocks[band_idx, 0, blk_offset + b] = acc_l * inv_hop
            out_rect_blocks[band_idx, 1, blk_offset + b] = acc_r * inv_hop
        if rem_samps > 0:
            base = valid_start + n_full_blk * hop
            acc_l = 0.0
            acc_r = 0.0
            last_l = 0.0
            last_r = 0.0
            for j in range(rem_samps):
                bl = float(rem_l[base + j]) - float(lp_l[base + j])
                abl = -bl if bl < 0.0 else bl
                if abl < flush_thresh:
                    abl = 0.0
                acc_l += abl
                last_l = abl
                br = float(rem_r[base + j]) - float(lp_r[base + j])
                abr = -br if br < 0.0 else br
                if abr < flush_thresh:
                    abr = 0.0
                acc_r += abr
                last_r = abr
            pad_f = float(hop - rem_samps)
            out_rect_blocks[band_idx, 0, blk_offset + n_full_blk] = (
                acc_l + pad_f * last_l
            ) * inv_hop
            out_rect_blocks[band_idx, 1, blk_offset + n_full_blk] = (
                acc_r + pad_f * last_r
            ) * inv_hop

        tmp_l = rem_l
        rem_l = lp_l
        lp_l = tmp_l
        tmp_r = rem_r
        rem_r = lp_r
        lp_r = tmp_r
        band_idx -= 1

    # 3. Lowest band (band_idx == 0)
    for b in range(n_full_blk):
        base = valid_start + b * hop
        acc_l = 0.0
        acc_r = 0.0
        for j in range(hop):
            bl = float(rem_l[base + j])
            abl = -bl if bl < 0.0 else bl
            if abl >= flush_thresh:
                acc_l += abl
            br = float(rem_r[base + j])
            abr = -br if br < 0.0 else br
            if abr >= flush_thresh:
                acc_r += abr
        out_rect_blocks[0, 0, blk_offset + b] = acc_l * inv_hop
        out_rect_blocks[0, 1, blk_offset + b] = acc_r * inv_hop
    if rem_samps > 0:
        base = valid_start + n_full_blk * hop
        acc_l = 0.0
        acc_r = 0.0
        last_l = 0.0
        last_r = 0.0
        for j in range(rem_samps):
            bl = float(rem_l[base + j])
            abl = -bl if bl < 0.0 else bl
            if abl < flush_thresh:
                abl = 0.0
            acc_l += abl
            last_l = abl
            br = float(rem_r[base + j])
            abr = -br if br < 0.0 else br
            if abr < flush_thresh:
                abr = 0.0
            acc_r += abr
            last_r = abr
        pad_f = float(hop - rem_samps)
        out_rect_blocks[0, 0, blk_offset + n_full_blk] = (
            acc_l + pad_f * last_l
        ) * inv_hop
        out_rect_blocks[0, 1, blk_offset + n_full_blk] = (
            acc_r + pad_f * last_r
        ) * inv_hop


def _vocoder_car_chunk_kernel(
    x_full: np.ndarray,
    in0: int,
    chunk_len: int,
    valid_start: int,
    valid_len: int,
    pad_left: int,
    pad_right: int,
    sos_bp: np.ndarray,
    zi_bp: np.ndarray,
    sos_lps: np.ndarray,
    zi_lps: np.ndarray,
    dither: float,
    flush_thresh: float,
    blk_offset: int,
    hop: int,
    shifted_env_blocks: np.ndarray,
    wet_out: np.ndarray,
    c0: int,
) -> None:
    """Zero-phase overlapping-chunk LR4 carrier split + fused block-envelope upsample & accumulate."""
    n_bp = sos_bp.shape[0]
    n_lps = sos_lps.shape[0]
    n_bands = n_lps + 1
    n_total_blocks = shifted_env_blocks.shape[2]

    rem_l = np.empty(chunk_len, dtype=np.float32)
    rem_r = np.empty(chunk_len, dtype=np.float32)
    lp_l = np.empty(chunk_len, dtype=np.float32)
    lp_r = np.empty(chunk_len, dtype=np.float32)
    wet_l = np.zeros(valid_len, dtype=np.float32)
    wet_r = np.zeros(valid_len, dtype=np.float32)
    rpad_max = max(pad_right, 1)
    rpad_l = np.empty(rpad_max, dtype=np.float64)
    rpad_r = np.empty(rpad_max, dtype=np.float64)

    n_full_blk = valid_len // hop
    rem_samps = valid_len - n_full_blk * hop
    inv_hop = 1.0 / float(hop)
    lp_pad_l = min(9, chunk_len - 1) if pad_left > 0 else 0
    lp_pad_r = min(9, chunk_len - 1) if pad_right > 0 else 0

    x0_l = float(x_full[0, in0]) + dither
    x0_r = float(x_full[1, in0]) + dither
    xn_l = float(x_full[0, in0 + chunk_len - 1]) + dither
    xn_r = float(x_full[1, in0 + chunk_len - 1]) + dither
    for i in range(chunk_len):
        rem_l[i] = np.float32(float(x_full[0, in0 + i]) + dither)
        rem_r[i] = np.float32(float(x_full[1, in0 + i]) + dither)

    # 1. Outer bandpass zero-phase SOS (dual-channel ILP)
    for s in range(n_bp):
        b0 = sos_bp[s, 0]
        b1 = sos_bp[s, 1]
        b2 = sos_bp[s, 2]
        a1 = sos_bp[s, 4]
        a2 = sos_bp[s, 5]
        zi0 = zi_bp[s, 0]
        zi1 = zi_bp[s, 1]
        if s == 0:
            xs_l = (
                2.0 * x0_l - (float(x_full[0, in0 + pad_left]) + dither)
                if pad_left > 0
                else x0_l
            )
            xs_r = (
                2.0 * x0_r - (float(x_full[1, in0 + pad_left]) + dither)
                if pad_left > 0
                else x0_r
            )
        else:
            xs_l = float(rem_l[0])
            xs_r = float(rem_r[0])
        z0_l = zi0 * xs_l
        z1_l = zi1 * xs_l
        z0_r = zi0 * xs_r
        z1_r = zi1 * xs_r
        if pad_left > 0 and s == 0:
            for p in range(pad_left, 0, -1):
                xv_l = 2.0 * x0_l - (float(x_full[0, in0 + p]) + dither)
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = 2.0 * x0_r - (float(x_full[1, in0 + p]) + dither)
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            rem_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            rem_r[i] = np.float32(yv_r)
        if pad_right > 0:
            if s == 0:
                for p in range(pad_right):
                    xv_l = 2.0 * xn_l - (
                        float(x_full[0, in0 + chunk_len - 2 - p]) + dither
                    )
                    yv_l = b0 * xv_l + z0_l
                    z0_l = b1 * xv_l - a1 * yv_l + z1_l
                    z1_l = b2 * xv_l - a2 * yv_l
                    rpad_l[p] = yv_l
                    xv_r = 2.0 * xn_r - (
                        float(x_full[1, in0 + chunk_len - 2 - p]) + dither
                    )
                    yv_r = b0 * xv_r + z0_r
                    z0_r = b1 * xv_r - a1 * yv_r + z1_r
                    z1_r = b2 * xv_r - a2 * yv_r
                    rpad_r[p] = yv_r
            else:
                for p in range(pad_right):
                    xv_l = rpad_l[p]
                    yv_l = b0 * xv_l + z0_l
                    z0_l = b1 * xv_l - a1 * yv_l + z1_l
                    z1_l = b2 * xv_l - a2 * yv_l
                    rpad_l[p] = yv_l
                    xv_r = rpad_r[p]
                    yv_r = b0 * xv_r + z0_r
                    z0_r = b1 * xv_r - a1 * yv_r + z1_r
                    z1_r = b2 * xv_r - a2 * yv_r
                    rpad_r[p] = yv_r

    for s in range(n_bp):
        b0 = sos_bp[s, 0]
        b1 = sos_bp[s, 1]
        b2 = sos_bp[s, 2]
        a1 = sos_bp[s, 4]
        a2 = sos_bp[s, 5]
        zi0 = zi_bp[s, 0]
        zi1 = zi_bp[s, 1]
        xe_l = (
            rpad_l[pad_right - 1]
            if (pad_right > 0 and s == 0)
            else float(rem_l[chunk_len - 1])
        )
        xe_r = (
            rpad_r[pad_right - 1]
            if (pad_right > 0 and s == 0)
            else float(rem_r[chunk_len - 1])
        )
        z0_l = zi0 * xe_l
        z1_l = zi1 * xe_l
        z0_r = zi0 * xe_r
        z1_r = zi1 * xe_r
        if pad_right > 0 and s == 0:
            for p in range(pad_right - 1, -1, -1):
                xv_l = rpad_l[p]
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = rpad_r[p]
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len - 1, -1, -1):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            rem_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            rem_r[i] = np.float32(yv_r)

    for i in range(chunk_len):
        rem_l[i] = np.float32(float(rem_l[i]) + dither)
        rem_r[i] = np.float32(float(rem_r[i]) + dither)

    # 2. Telescoping LR4 interior lowpass splits + fused branchless upsample & accumulate
    band_idx = n_bands - 1
    for k in range(n_lps):
        b0 = sos_lps[k, 0]
        b1 = sos_lps[k, 1]
        b2 = sos_lps[k, 2]
        a1 = sos_lps[k, 4]
        a2 = sos_lps[k, 5]
        zi0 = zi_lps[k, 0]
        zi1 = zi_lps[k, 1]

        x0_l = float(rem_l[0])
        x0_r = float(rem_r[0])
        xn_l = float(rem_l[chunk_len - 1])
        xn_r = float(rem_r[chunk_len - 1])
        xs_l = 2.0 * x0_l - float(rem_l[lp_pad_l]) if lp_pad_l > 0 else x0_l
        xs_r = 2.0 * x0_r - float(rem_r[lp_pad_l]) if lp_pad_l > 0 else x0_r
        z0_l = zi0 * xs_l
        z1_l = zi1 * xs_l
        z0_r = zi0 * xs_r
        z1_r = zi1 * xs_r
        if lp_pad_l > 0:
            for p in range(lp_pad_l, 0, -1):
                xv_l = 2.0 * x0_l - float(rem_l[p])
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = 2.0 * x0_r - float(rem_r[p])
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len):
            xv_l = float(rem_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            lp_l[i] = np.float32(yv_l)
            xv_r = float(rem_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            lp_r[i] = np.float32(yv_r)
        if lp_pad_r > 0:
            for p in range(lp_pad_r):
                xv_l = 2.0 * xn_l - float(rem_l[chunk_len - 2 - p])
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                rpad_l[p] = yv_l
                xv_r = 2.0 * xn_r - float(rem_r[chunk_len - 2 - p])
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
                rpad_r[p] = yv_r
            xe_l = rpad_l[lp_pad_r - 1]
            xe_r = rpad_r[lp_pad_r - 1]
        else:
            xe_l = float(lp_l[chunk_len - 1])
            xe_r = float(lp_r[chunk_len - 1])
        z0_l = zi0 * xe_l
        z1_l = zi1 * xe_l
        z0_r = zi0 * xe_r
        z1_r = zi1 * xe_r
        if lp_pad_r > 0:
            for p in range(lp_pad_r - 1, -1, -1):
                xv_l = rpad_l[p]
                yv_l = b0 * xv_l + z0_l
                z0_l = b1 * xv_l - a1 * yv_l + z1_l
                z1_l = b2 * xv_l - a2 * yv_l
                xv_r = rpad_r[p]
                yv_r = b0 * xv_r + z0_r
                z0_r = b1 * xv_r - a1 * yv_r + z1_r
                z1_r = b2 * xv_r - a2 * yv_r
        for i in range(chunk_len - 1, -1, -1):
            xv_l = float(lp_l[i])
            yv_l = b0 * xv_l + z0_l
            z0_l = b1 * xv_l - a1 * yv_l + z1_l
            z1_l = b2 * xv_l - a2 * yv_l
            lp_l[i] = np.float32(yv_l)
            xv_r = float(lp_r[i])
            yv_r = b0 * xv_r + z0_r
            z0_r = b1 * xv_r - a1 * yv_r + z1_r
            z1_r = b2 * xv_r - a2 * yv_r
            lp_r[i] = np.float32(yv_r)

        for b in range(n_full_blk):
            b_idx = blk_offset + b
            e0_l = shifted_env_blocks[band_idx, 0, b_idx]
            e0_r = shifted_env_blocks[band_idx, 1, b_idx]
            if b_idx < n_total_blocks - 1:
                de_l = (shifted_env_blocks[band_idx, 0, b_idx + 1] - e0_l) * inv_hop
                de_r = (shifted_env_blocks[band_idx, 1, b_idx + 1] - e0_r) * inv_hop
            else:
                de_l = 0.0
                de_r = 0.0
            base = b * hop
            vbase = valid_start + base
            ev_l = e0_l
            ev_r = e0_r
            for j in range(hop):
                wet_l[base + j] += np.float32(
                    (float(rem_l[vbase + j]) - float(lp_l[vbase + j])) * ev_l
                )
                wet_r[base + j] += np.float32(
                    (float(rem_r[vbase + j]) - float(lp_r[vbase + j])) * ev_r
                )
                ev_l += de_l
                ev_r += de_r
        if rem_samps > 0:
            e_last_l = shifted_env_blocks[band_idx, 0, n_total_blocks - 1]
            e_last_r = shifted_env_blocks[band_idx, 1, n_total_blocks - 1]
            base = n_full_blk * hop
            vbase = valid_start + base
            for j in range(rem_samps):
                wet_l[base + j] += np.float32(
                    (float(rem_l[vbase + j]) - float(lp_l[vbase + j])) * e_last_l
                )
                wet_r[base + j] += np.float32(
                    (float(rem_r[vbase + j]) - float(lp_r[vbase + j])) * e_last_r
                )

        tmp_l = rem_l
        rem_l = lp_l
        lp_l = tmp_l
        tmp_r = rem_r
        rem_r = lp_r
        lp_r = tmp_r
        band_idx -= 1

    # 3. Lowest band (band_idx == 0)
    for b in range(n_full_blk):
        b_idx = blk_offset + b
        e0_l = shifted_env_blocks[0, 0, b_idx]
        e0_r = shifted_env_blocks[0, 1, b_idx]
        if b_idx < n_total_blocks - 1:
            de_l = (shifted_env_blocks[0, 0, b_idx + 1] - e0_l) * inv_hop
            de_r = (shifted_env_blocks[0, 1, b_idx + 1] - e0_r) * inv_hop
        else:
            de_l = 0.0
            de_r = 0.0
        base = b * hop
        vbase = valid_start + base
        ev_l = e0_l
        ev_r = e0_r
        for j in range(hop):
            wet_l[base + j] += np.float32(float(rem_l[vbase + j]) * ev_l)
            wet_r[base + j] += np.float32(float(rem_r[vbase + j]) * ev_r)
            ev_l += de_l
            ev_r += de_r
    if rem_samps > 0:
        e_last_l = shifted_env_blocks[0, 0, n_total_blocks - 1]
        e_last_r = shifted_env_blocks[0, 1, n_total_blocks - 1]
        base = n_full_blk * hop
        vbase = valid_start + base
        for j in range(rem_samps):
            wet_l[base + j] += np.float32(float(rem_l[vbase + j]) * e_last_l)
            wet_r[base + j] += np.float32(float(rem_r[vbase + j]) * e_last_r)

    for i in range(valid_len):
        wl = wet_l[i]
        wr = wet_r[i]
        wet_out[0, c0 + i] = (
            wl if (wl >= flush_thresh or wl <= -flush_thresh) else np.float32(0.0)
        )
        wet_out[1, c0 + i] = (
            wr if (wr >= flush_thresh or wr <= -flush_thresh) else np.float32(0.0)
        )


def _iter_lr4_vocoder_bands_rev(
    x: np.ndarray,
    sos_bp: np.ndarray,
    sos_lps: list[np.ndarray],
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream telescoping zero-phase LR4 bands from highest to lowest without retaining all bands."""
    from scipy import signal

    n_bands = len(sos_lps) + 1
    use_filtfilt = x.shape[1] > 27
    dither = np.float32(ANTI_DENORMAL_OFFSET)
    flush_thresh = np.float32(SILENCE_FLUSH_THRESHOLD)

    def _apply_sos(sig: np.ndarray, sos: np.ndarray) -> np.ndarray:
        if use_filtfilt:
            return signal.sosfiltfilt(sos, sig, axis=1)
        return signal.sosfilt(sos, sig, axis=1)

    # Add anti-denormal DC bias before outer bandpass to prevent float32 subnormal stalls on silent tails.
    work = np.array(x, dtype=np.float32, copy=True)
    work += dither
    rem = _apply_sos(work, sos_bp)
    # Re-apply tiny DC bias after the HPF stage so all interior LP passes stay subnormal-free;
    # subtracting rem - lp cancels this bias in every upper band, and the lowest band is flushed below.
    rem += dither

    band_idx = n_bands - 1
    for sos_lp in sos_lps:
        lp = _apply_sos(rem, sos_lp)
        band = rem - lp
        np.copyto(band, 0.0, where=np.abs(band) < flush_thresh)
        yield band_idx, band
        rem = lp
        band_idx -= 1

    np.copyto(rem, 0.0, where=np.abs(rem) < flush_thresh)
    yield 0, rem


def _lr4_vocoder_bands(x: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Split ``x`` into ``len(edges) - 1`` constant-sum bands via a telescoping zero-phase LR4 tree.

    Matches the O(N_bands) telescoping zero-phase LR4 pattern in ``effects._lr4_split_bands``:
    each interior split is ``band = rem - LP4(rem, fc); rem = LP4(rem, fc)`` so the returned bands
    sum identically to the bandlimited signal across ``[edges[0], edges[-1]]`` with flat passband.
    """
    sos_bp, sos_lps = _design_vocoder_filters(edges)
    bands: list[np.ndarray | None] = [None] * (len(edges) - 1)
    for idx, band in _iter_lr4_vocoder_bands_rev(x, sos_bp, sos_lps):
        bands[idx] = band
    return [b for b in bands if b is not None]


def vocoder(
    buf: AudioBuffer,
    *,
    carrier: AudioBuffer | Literal["saw", "noise", "saw_noise"] = "saw",
    bands: int = 24,
    low_hz: float = 80.0,
    high_hz: float = 8000.0,
    attack_ms: float = 5.0,
    release_ms: float = 30.0,
    formant_shift_bands: float = 0.0,
    carrier_freq_hz: float = 110.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """16-to-32-band Linkwitz-Riley (LR4) channel vocoder with per-band attack/release followers.

    Args:
        buf: Modulator signal (e.g. vocal/speech) as canonical `(2, N)` float32 48 kHz buffer.
        carrier: External `AudioBuffer` carrier or internal `"saw"`, `"noise"`, `"saw_noise"`.
        bands: Number of log-spaced bandpass filter bands (typically `16..32`, valid `4..64`).
        low_hz: Lowest filterbank edge frequency in Hz.
        high_hz: Highest filterbank edge frequency in Hz.
        attack_ms: Envelope follower attack time in ms.
        release_ms: Envelope follower release time in ms.
        formant_shift_bands: Shift modulator envelopes across carrier bands (fractional supported).
        carrier_freq_hz: Fundamental frequency for internal `"saw"` / `"saw_noise"` carriers.
        mix: Dry/wet blend in `0.0..1.0`.
    """

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    n_bands = int(bands)
    if not (4 <= n_bands <= 64):
        raise ValueError(f"vocoder bands must be between 4 and 64, got {bands}")

    f_lo = float(np.clip(low_hz, 40.0, SAMPLE_RATE * 0.2))
    f_hi = float(np.clip(high_hz, f_lo * 2.0, SAMPLE_RATE * 0.45))

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    mod = buf.data.astype(np.float32, copy=False)

    # Resolve carrier
    if isinstance(carrier, AudioBuffer):
        if carrier.num_samples == 0:
            car = np.zeros((2, n), dtype=np.float32)
        elif carrier.num_samples < n:
            car = np.pad(
                carrier.data.astype(np.float32, copy=False),
                ((0, 0), (0, n - carrier.num_samples)),
            )
        else:
            car = carrier.data[:, :n].astype(np.float32, copy=False)
    elif isinstance(carrier, str):
        car_mode = carrier.strip().lower()
        if car_mode not in ("saw", "noise", "saw_noise"):
            raise ValueError(
                f"Unknown vocoder carrier '{carrier}'. Valid: AudioBuffer, 'saw', 'noise', 'saw_noise'"
            )
        car = _synthesize_vocoder_carrier(car_mode, n, carrier_freq_hz)  # type: ignore[arg-type]
    else:
        raise TypeError(
            f"vocoder carrier must be an AudioBuffer or str, got {type(carrier).__name__}"
        )

    mod_rms = float(np.sqrt(np.mean(mod * mod, dtype=np.float64)))
    car_rms = float(np.sqrt(np.mean(car * car, dtype=np.float64)))
    if mod_rms <= 1e-12 or car_rms <= 1e-12:
        wet = np.zeros((2, n), dtype=np.float32)
        return _soft_ceiling(mod * np.float32(1.0 - m) + wet * np.float32(m))

    edges = np.geomspace(f_lo, f_hi, n_bands + 1)
    edges_key = tuple(round(float(e), 6) for e in edges)
    n_blocks = (n + _ENV_HOP - 1) // _ENV_HOP

    mod_kernel = _get_jit_kernel(_vocoder_mod_chunk_kernel)
    car_kernel = _get_jit_kernel(_vocoder_car_chunk_kernel)
    use_jit_streaming = (
        n > 27
        and mod_kernel is not _vocoder_mod_chunk_kernel
        and car_kernel is not _vocoder_car_chunk_kernel
    )

    if use_jit_streaming:
        sos_bp_f64, zi_bp_f64, sos_lps_f64, zi_lps_f64 = (
            _design_vocoder_filters_f64_cached(edges_key)
        )
        mod_c = np.ascontiguousarray(mod, dtype=np.float32)
        car_c = np.ascontiguousarray(car, dtype=np.float32)
        rect_blocks = np.zeros((n_bands, 2, n_blocks), dtype=np.float64)

        bp_pad = min(3 * (2 * sos_bp_f64.shape[0] + 1), n - 1)
        chunk_sz = _VOCODER_CHUNK_SIZE
        ov = _VOCODER_CHUNK_OVERLAP

        # Pass 1: overlapping-chunk LR4 modulator split + block-rate rectified means
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            in0 = max(0, c0 - ov)
            in1 = min(n, c1 + ov)
            valid_start = c0 - in0
            valid_len = c1 - c0
            pad_l = min(bp_pad, (in1 - in0) - 1) if in0 == 0 else 0
            pad_r = min(bp_pad, (in1 - in0) - 1) if in1 == n else 0
            mod_kernel(
                mod_c,
                in0,
                in1 - in0,
                valid_start,
                valid_len,
                pad_l,
                pad_r,
                sos_bp_f64,
                zi_bp_f64,
                sos_lps_f64,
                zi_lps_f64,
                float(ANTI_DENORMAL_OFFSET),
                float(SILENCE_FLUSH_THRESHOLD),
                c0 // _ENV_HOP,
                _ENV_HOP,
                rect_blocks,
            )

        # Asymmetric attack/release envelope per band at block rate
        fs_blk = SAMPLE_RATE / float(_ENV_HOP)
        a_att = float(np.exp(-1.0 / max(1e-3, (max(0.2, attack_ms) * 1e-3) * fs_blk)))
        a_rel = float(np.exp(-1.0 / max(1e-3, (max(1.0, release_ms) * 1e-3) * fs_blk)))
        from vibewhl.core.dsp import _asymmetric_ar_envelope_blocks

        mod_env_blocks = np.empty((n_bands, 2, n_blocks), dtype=np.float64)
        for b_idx in range(n_bands):
            mod_env_blocks[b_idx] = _asymmetric_ar_envelope_blocks(
                rect_blocks[b_idx], a_att, a_rel
            )

        shift = float(formant_shift_bands)
        if shift == 0.0:
            shifted_env_blocks = mod_env_blocks
        else:
            shifted_env_blocks = np.zeros_like(mod_env_blocks)
            for k in range(n_bands):
                src_idx = k - shift
                idx0 = int(np.floor(src_idx))
                frac = src_idx - idx0
                if 0 <= idx0 < n_bands:
                    shifted_env_blocks[k] += (1.0 - frac) * mod_env_blocks[idx0]
                if 0 <= idx0 + 1 < n_bands:
                    shifted_env_blocks[k] += frac * mod_env_blocks[idx0 + 1]

        # Pass 2: overlapping-chunk LR4 carrier split + fused upsample & wet accumulation
        wet = np.zeros((2, n), dtype=np.float32)
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            in0 = max(0, c0 - ov)
            in1 = min(n, c1 + ov)
            valid_start = c0 - in0
            valid_len = c1 - c0
            pad_l = min(bp_pad, (in1 - in0) - 1) if in0 == 0 else 0
            pad_r = min(bp_pad, (in1 - in0) - 1) if in1 == n else 0
            car_kernel(
                car_c,
                in0,
                in1 - in0,
                valid_start,
                valid_len,
                pad_l,
                pad_r,
                sos_bp_f64,
                zi_bp_f64,
                sos_lps_f64,
                zi_lps_f64,
                float(ANTI_DENORMAL_OFFSET),
                float(SILENCE_FLUSH_THRESHOLD),
                c0 // _ENV_HOP,
                _ENV_HOP,
                shifted_env_blocks,
                wet,
                c0,
            )
    else:
        sos_bp, sos_lps = _design_vocoder_filters(edges)

        # Pass 1: stream modulator bands and store only decimated block-rate envelopes (16x smaller).
        mod_env_blocks = np.empty((n_bands, 2, n_blocks), dtype=np.float64)
        for band_idx, m_band in _iter_lr4_vocoder_bands_rev(mod, sos_bp, sos_lps):
            mod_env_blocks[band_idx] = _attack_release_envelope_blocks(
                np.abs(m_band), attack_ms, release_ms
            )

        # Apply fractional formant shift at block rate instead of sample rate.
        shift = float(formant_shift_bands)
        if shift == 0.0:
            shifted_env_blocks = mod_env_blocks
        else:
            shifted_env_blocks = np.zeros_like(mod_env_blocks)
            for k in range(n_bands):
                src_idx = k - shift
                idx0 = int(np.floor(src_idx))
                frac = src_idx - idx0
                if 0 <= idx0 < n_bands:
                    shifted_env_blocks[k] += (1.0 - frac) * mod_env_blocks[idx0]
                if 0 <= idx0 + 1 < n_bands:
                    shifted_env_blocks[k] += frac * mod_env_blocks[idx0 + 1]

        # Pass 2: stream carrier bands, upsample each band's shifted envelope, and accumulate wet output.
        wet = np.zeros((2, n), dtype=np.float32)
        for band_idx, c_band in _iter_lr4_vocoder_bands_rev(car, sos_bp, sos_lps):
            env_blk = shifted_env_blocks[band_idx]
            if not np.any(env_blk):
                continue
            env_k = _upsample_block_envelope(env_blk, n, dtype=np.float32)
            wet += c_band * env_k

    # Level-match wet output RMS to modulator RMS so vocoded track sits cleanly in the mix.
    wet_rms = float(np.sqrt(np.mean(wet * wet, dtype=np.float64)))
    if wet_rms > 1e-12:
        wet *= np.float32(mod_rms / wet_rms)

    return _soft_ceiling(mod * np.float32(1.0 - m) + wet * np.float32(m))


def _nearest_scale_midi(midi_val: float, allowed_pcs: set[int]) -> float:
    """Return the nearest integer MIDI pitch whose pitch class is in `allowed_pcs`."""
    center = round(midi_val)
    best_note = float(center)
    best_dist = 1e9
    for cand in range(center - 12, center + 13):
        if (cand % 12) in allowed_pcs:
            dist = abs(cand - midi_val)
            if dist < best_dist:
                best_dist = dist
                best_note = float(cand)
    return best_note


def _hann_lobe(u: np.ndarray | float) -> np.ndarray:
    """Normalized zero-phase DTFT main-lobe response of a periodic Hann window: ``sinc(u) / (1 - u^2)``."""
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u_arr)
    near_one = np.abs(np.abs(u_arr) - 1.0) < 1e-6
    out[near_one] = 0.5
    mask = ~near_one
    um = u_arr[mask]
    out[mask] = np.sinc(um) / (1.0 - um * um)
    return out


def _voiced_crossfade_mask(
    voiced_frames: np.ndarray,
    num_samples: int,
    hop_length: int,
    crossfade_ms: float = 8.0,
) -> np.ndarray:
    """Build a sample-level `[0, 1]` blend mask with short raised-cosine voiced/unvoiced crossfades."""
    if num_samples == 0:
        return np.zeros(0, dtype=np.float64)
    n_frames = voiced_frames.size
    if n_frames == 0:
        return np.zeros(num_samples, dtype=np.float64)

    # Map frame-level voiced flags to sample positions centered at each STFT hop.
    sample_idx = np.arange(num_samples, dtype=np.float64)
    frame_idx = np.clip(
        np.rint(sample_idx / float(hop_length)).astype(np.int64), 0, n_frames - 1
    )
    raw_mask = voiced_frames[frame_idx].astype(np.float64)

    # Smooth transitions with a short Hann (raised-cosine) moving average kernel.
    xfade_samples = max(3, round(crossfade_ms * 1e-3 * SAMPLE_RATE))
    if xfade_samples % 2 == 0:
        xfade_samples += 1
    if xfade_samples >= num_samples:
        return raw_mask

    kernel = np.hanning(xfade_samples + 2)[1:-1]
    kernel /= float(np.sum(kernel))
    pad = xfade_samples // 2
    padded = np.pad(raw_mask, (pad, pad), mode="edge")
    return np.clip(np.convolve(padded, kernel, mode="valid")[:num_samples], 0.0, 1.0)


_PHASE_LOCK_OFFSETS: np.ndarray = np.arange(-2, 3, dtype=np.int64)
_SIDELOBE_OFFSETS: np.ndarray = np.arange(-3, 4, dtype=np.int64)


def _synthesize_shifted_peaks_frame(
    *,
    in_mag: np.ndarray,
    in_zp_phase: np.ndarray,
    inst_omega: np.ndarray,
    env_log: np.ndarray,
    prev_out_zp_phase: np.ndarray,
    r: float,
    t: int,
    prev_was_shifted: bool,
    n_fft: int,
    hop_length: int,
    bin_indices: np.ndarray,
    lobe_radius: int,
    suppress_sidelobes: bool = False,
    formant_ratio: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Vectorized per-frame STFT peak synthesis with identity phase locking and Hann main-lobe scatter."""
    n_bins = in_mag.shape[0]
    max_mag = float(np.max(in_mag))
    peak_thresh = max_mag * 1e-4

    center = in_mag[2:-2]
    is_peak_inner = (
        (center >= in_mag[1:-3])
        & (center > in_mag[3:-1])
        & (center >= in_mag[:-4])
        & (center > in_mag[4:])
        & (center > peak_thresh)
    )
    peaks = np.flatnonzero(is_peak_inner) + 2
    if peaks.size == 0:
        return None, prev_out_zp_phase

    if suppress_sidelobes:
        idx7 = np.clip(
            peaks[:, np.newaxis] + _SIDELOBE_OFFSETS[np.newaxis, :], 0, n_bins - 1
        )
        local_max = np.max(in_mag[idx7], axis=1)
        peaks = peaks[in_mag[peaks] >= 0.05 * local_max]
        if peaks.size == 0:
            return None, prev_out_zp_phase

    p_f = peaks.astype(np.float64)
    k_src_f = np.clip(
        inst_omega[peaks] * (float(n_fft) / (2.0 * np.pi)), p_f - 0.55, p_f + 0.55
    )
    k_dst_f = k_src_f * r
    p_dst = np.rint(k_dst_f).astype(np.int64)

    valid = (p_dst >= 1) & (p_dst < n_bins - 1)
    if not np.any(valid):
        return np.zeros(n_bins, dtype=np.complex128), prev_out_zp_phase.copy()

    peaks = peaks[valid]
    p_f = p_f[valid]
    k_src_f = k_src_f[valid]
    k_dst_f = k_dst_f[valid]
    p_dst = p_dst[valid]

    dst_w_p = k_dst_f * (2.0 * np.pi / float(n_fft))
    if (not prev_was_shifted) or t == 0:
        phi_raw = in_zp_phase[peaks]
    else:
        phi_raw = prev_out_zp_phase[p_dst] + dst_w_p * float(hop_length)

    c_phi = np.cos(phi_raw)
    s_phi = np.sin(phi_raw)
    phi_dst = np.arctan2(s_phi, c_phi)

    w_p = _hann_lobe(p_f - k_src_f)
    amp_p = in_mag[peaks] / np.maximum(w_p, 0.25)

    env_src = np.interp(k_src_f, bin_indices, env_log)
    if formant_ratio != 1.0:
        env_lookup = np.clip(k_dst_f / formant_ratio, 0.0, float(n_bins - 1))
    else:
        env_lookup = k_dst_f
    env_dst = np.interp(env_lookup, bin_indices, env_log)
    env_gain = np.exp(np.clip(env_dst - env_src, -3.5, 3.5))
    scale = amp_p * env_gain

    offsets = np.arange(-lobe_radius, lobe_radius + 1, dtype=np.int64)
    dst_k_2d = p_dst[:, np.newaxis] + offsets[np.newaxis, :]
    in_bounds = (dst_k_2d >= 1) & (dst_k_2d <= n_bins - 2)
    lobe_2d = scale[:, np.newaxis] * _hann_lobe(
        dst_k_2d.astype(np.float64) - k_dst_f[:, np.newaxis]
    )
    lobe_2d = np.where(in_bounds, lobe_2d, 0.0)

    dst_idx_flat = np.where(in_bounds, dst_k_2d, 0).ravel()
    out_re = np.zeros(n_bins, dtype=np.float64)
    out_im = np.zeros(n_bins, dtype=np.float64)
    np.add.at(out_re, dst_idx_flat, (lobe_2d * c_phi[:, np.newaxis]).ravel())
    np.add.at(out_im, dst_idx_flat, (lobe_2d * s_phi[:, np.newaxis]).ravel())
    out_re[0] = 0.0
    out_im[0] = 0.0
    out_zp = out_re + 1j * out_im

    next_out_zp_phase = prev_out_zp_phase.copy()
    ph_bins = p_dst[:, np.newaxis] + _PHASE_LOCK_OFFSETS[np.newaxis, :]
    ph_valid = (ph_bins >= 1) & (ph_bins < n_bins - 1)
    phi_broadcast = np.broadcast_to(phi_dst[:, np.newaxis], ph_bins.shape)
    next_out_zp_phase[ph_bins[ph_valid]] = phi_broadcast[ph_valid]
    return out_zp, next_out_zp_phase


def _track_f0_downsampled(
    mono: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    n_fft: int,
    hop_length: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Track F0 with ``librosa.pyin`` on an adaptively downsampled 12-16 kHz signal."""
    # Lazy imports after vibewhl.__init__ has already imported dawdreamer (ADR 0005).
    import librosa
    import soxr

    eff_fmin = float(max(30.0, fmin))
    eff_fmax = float(min(SAMPLE_RATE * 0.4, fmax))

    # Adaptive 16 kHz analysis rate, scaling up when fmax is high.
    if eff_fmax <= 2000.0:
        analysis_sr = 16000
    else:
        analysis_sr = min(SAMPLE_RATE, max(16000, math.ceil(eff_fmax * 4.0)))

    mono_f32 = np.ascontiguousarray(mono, dtype=np.float32)
    if analysis_sr < SAMPLE_RATE:
        mono_ds = np.ascontiguousarray(
            soxr.resample(mono_f32, SAMPLE_RATE, analysis_sr, quality="HQ"),
            dtype=np.float32,
        )
    else:
        mono_ds = mono_f32

    scale_ratio = float(analysis_sr) / float(SAMPLE_RATE)
    ds_hop = max(64, round(hop_length * scale_ratio))
    min_frame_for_fmin = math.ceil(3.0 * float(analysis_sr) / eff_fmin)
    raw_frame = max(round(n_fft * scale_ratio), min_frame_for_fmin)
    ds_frame = 1024
    while ds_frame < raw_frame and ds_frame < n_fft:
        ds_frame <<= 1
    ds_frame = min(ds_frame, max(512, mono_ds.size))

    f0_ds, voiced_flag_ds, _ = librosa.pyin(
        mono_ds,
        fmin=eff_fmin,
        fmax=min(eff_fmax, analysis_sr * 0.45),
        sr=analysis_sr,
        frame_length=ds_frame,
        hop_length=ds_hop,
        resolution=0.1,
    )

    voiced_raw = (
        np.asarray(voiced_flag_ds, dtype=bool) & np.isfinite(f0_ds) & (f0_ds > 0.0)
    )
    if f0_ds.size == 0 or not np.any(voiced_raw):
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=bool)

    # Interpolate back to the 48 kHz STFT frame grid without pulling edge F0s toward zero.
    voiced_indices = np.flatnonzero(voiced_raw)
    f0_filled = np.interp(
        np.arange(f0_ds.size, dtype=np.float64),
        voiced_indices.astype(np.float64),
        f0_ds[voiced_indices].astype(np.float64),
    )

    if f0_ds.size != n_frames:
        idx_src = np.linspace(0.0, max(0, f0_ds.size - 1), n_frames)
        f0_aligned = np.interp(
            idx_src, np.arange(f0_ds.size, dtype=np.float64), f0_filled
        )
        voiced = (
            np.interp(
                idx_src,
                np.arange(voiced_raw.size, dtype=np.float64),
                voiced_raw.astype(np.float64),
            )
            >= 0.5
        )
    else:
        f0_aligned = f0_filled
        voiced = voiced_raw

    f0_aligned = np.where(voiced, f0_aligned, 0.0)
    return f0_aligned, voiced


def _synthesize_shifted_peaks_frames_kernel(
    stft_re: np.ndarray,
    stft_im: np.ndarray,
    mags: np.ndarray,
    in_zp_phase_all: np.ndarray,
    inst_omega_all: np.ndarray,
    env_smooth: np.ndarray,
    zp_sign: np.ndarray,
    ratios: np.ndarray,
    active: np.ndarray,
    n_fft: int,
    hop_length: int,
    lobe_radius: int,
    suppress_sidelobes: bool,
    formant_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """JIT-compiled frame loop for peak detection, IPL, cepstral envelope, and Hann-lobe scatter."""
    n_bins = stft_re.shape[0]
    n_frames = stft_re.shape[1]
    out_re_all = np.zeros((n_bins, n_frames), dtype=np.float64)
    out_im_all = np.zeros((n_bins, n_frames), dtype=np.float64)
    if n_frames == 0:
        return out_re_all, out_im_all

    prev_phase = np.empty(n_bins, dtype=np.float64)
    next_phase = np.empty(n_bins, dtype=np.float64)
    for k in range(n_bins):
        prev_phase[k] = in_zp_phase_all[k, 0]
    prev_was_shifted = False

    peaks_buf = np.empty(n_bins, dtype=np.int64)
    frame_re = np.empty(n_bins, dtype=np.float64)
    frame_im = np.empty(n_bins, dtype=np.float64)

    pi = math.pi
    two_pi = 2.0 * pi
    bin_scale = float(n_fft) / two_pi
    omega_scale = two_pi / float(n_fft)
    hop_f = float(hop_length)
    max_bin_f = float(n_bins - 1)

    for t in range(n_frames):
        r = ratios[t]
        if (not active[t]) or abs(r - 1.0) < 1e-4:
            for k in range(n_bins):
                out_re_all[k, t] = stft_re[k, t]
                out_im_all[k, t] = stft_im[k, t]
                prev_phase[k] = in_zp_phase_all[k, t]
            prev_was_shifted = False
            continue

        max_mag = 0.0
        for k in range(n_bins):
            mv = mags[k, t]
            max_mag = max(max_mag, mv)
        if max_mag <= 1e-12:
            for k in range(n_bins):
                prev_phase[k] = 0.0
            prev_was_shifted = False
            continue

        peak_thresh = max_mag * 1e-4
        n_peaks = 0
        for k in range(2, n_bins - 2):
            c = mags[k, t]
            if (
                c > peak_thresh
                and c >= mags[k - 1, t]
                and c > mags[k + 1, t]
                and c >= mags[k - 2, t]
                and c > mags[k + 2, t]
            ):
                if suppress_sidelobes:
                    lo = k - 3 if k >= 3 else 0
                    hi = k + 3 if k + 3 < n_bins else n_bins - 1
                    local_max = c
                    for j in range(lo, hi + 1):
                        mj = mags[j, t]
                        local_max = max(local_max, mj)
                    if c < 0.05 * local_max:
                        continue
                peaks_buf[n_peaks] = k
                n_peaks += 1

        if n_peaks == 0:
            for k in range(n_bins):
                out_re_all[k, t] = stft_re[k, t]
                out_im_all[k, t] = stft_im[k, t]
                prev_phase[k] = in_zp_phase_all[k, t]
            prev_was_shifted = False
            continue

        for k in range(n_bins):
            frame_re[k] = 0.0
            frame_im[k] = 0.0
            next_phase[k] = prev_phase[k]

        for idx in range(n_peaks):
            p = peaks_buf[idx]
            p_f = float(p)
            k_src_f = inst_omega_all[p, t] * bin_scale
            if k_src_f < p_f - 0.55:
                k_src_f = p_f - 0.55
            elif k_src_f > p_f + 0.55:
                k_src_f = p_f + 0.55

            k_dst_f = k_src_f * r
            p_dst = int(np.rint(k_dst_f))
            if p_dst < 1 or p_dst >= n_bins - 1:
                continue

            dst_w_p = k_dst_f * omega_scale
            if (not prev_was_shifted) or t == 0:
                phi_raw = in_zp_phase_all[p, t]
            else:
                phi_raw = prev_phase[p_dst] + dst_w_p * hop_f

            c_phi = math.cos(phi_raw)
            s_phi = math.sin(phi_raw)
            phi_dst = math.atan2(s_phi, c_phi)

            u0 = p_f - k_src_f
            au0 = -u0 if u0 < 0.0 else u0
            if abs(au0 - 1.0) < 1e-6:
                w_p = 0.5
            elif au0 < 1e-12:
                w_p = 1.0
            else:
                w_p = math.sin(pi * u0) / (pi * u0 * (1.0 - u0 * u0))
            w_p = max(w_p, 0.25)
            amp_p = mags[p, t] / w_p

            # Linear interpolation of cepstral log-envelope at k_src_f and env_lookup
            ks_c = k_src_f
            if ks_c < 0.0:
                ks_c = 0.0
            elif ks_c > max_bin_f:
                ks_c = max_bin_f
            i0 = int(ks_c)
            i1 = i0 + 1 if i0 + 1 < n_bins else n_bins - 1
            fr = ks_c - float(i0)
            env_src = env_smooth[i0, t] + fr * (env_smooth[i1, t] - env_smooth[i0, t])

            env_lookup = k_dst_f / formant_ratio if formant_ratio != 1.0 else k_dst_f
            if env_lookup < 0.0:
                env_lookup = 0.0
            elif env_lookup > max_bin_f:
                env_lookup = max_bin_f
            j0 = int(env_lookup)
            j1 = j0 + 1 if j0 + 1 < n_bins else n_bins - 1
            fr2 = env_lookup - float(j0)
            env_dst = env_smooth[j0, t] + fr2 * (env_smooth[j1, t] - env_smooth[j0, t])

            de = env_dst - env_src
            if de < -3.5:
                de = -3.5
            elif de > 3.5:
                de = 3.5
            scale = amp_p * math.exp(de)
            sc_re = scale * c_phi
            sc_im = scale * s_phi

            for dk in range(-lobe_radius, lobe_radius + 1):
                dst_k = p_dst + dk
                if 1 <= dst_k <= n_bins - 2:
                    u = float(dst_k) - k_dst_f
                    au = -u if u < 0.0 else u
                    if abs(au - 1.0) < 1e-6:
                        lv = 0.5
                    elif au < 1e-12:
                        lv = 1.0
                    else:
                        lv = math.sin(pi * u) / (pi * u * (1.0 - u * u))
                    frame_re[dst_k] += lv * sc_re
                    frame_im[dst_k] += lv * sc_im

            for off in range(-2, 3):
                pb = p_dst + off
                if 1 <= pb < n_bins - 1:
                    next_phase[pb] = phi_dst

        for k in range(n_bins):
            zs = zp_sign[k]
            out_re_all[k, t] = frame_re[k] * zs
            out_im_all[k, t] = frame_im[k] * zs
            prev_phase[k] = next_phase[k]
        prev_was_shifted = True

    return out_re_all, out_im_all


def _synthesize_shifted_peaks_frames(
    stft_mat: np.ndarray,
    mags: np.ndarray,
    in_zp_phase_all: np.ndarray,
    inst_omega_all: np.ndarray,
    env_smooth: np.ndarray,
    zp_sign: np.ndarray,
    bin_indices: np.ndarray,
    ratios: np.ndarray,
    active: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    lobe_radius: int,
    suppress_sidelobes: bool,
    formant_ratio: float,
) -> np.ndarray:
    """Run peak-shifted STFT synthesis via JIT kernel with vectorized NumPy fallback."""
    kernel = _get_jit_kernel(_synthesize_shifted_peaks_frames_kernel)
    if kernel is not _synthesize_shifted_peaks_frames_kernel:
        out_re, out_im = kernel(
            np.ascontiguousarray(stft_mat.real, dtype=np.float64),
            np.ascontiguousarray(stft_mat.imag, dtype=np.float64),
            np.ascontiguousarray(mags, dtype=np.float64),
            np.ascontiguousarray(in_zp_phase_all, dtype=np.float64),
            np.ascontiguousarray(inst_omega_all, dtype=np.float64),
            np.ascontiguousarray(env_smooth, dtype=np.float64),
            np.ascontiguousarray(zp_sign, dtype=np.float64),
            np.ascontiguousarray(ratios, dtype=np.float64),
            np.ascontiguousarray(active, dtype=np.bool_),
            int(n_fft),
            int(hop_length),
            int(lobe_radius),
            bool(suppress_sidelobes),
            float(formant_ratio),
        )
        return out_re + 1j * out_im

    n_bins, n_frames = stft_mat.shape
    out_stft = np.zeros_like(stft_mat)
    prev_out_zp_phase = in_zp_phase_all[:, 0].copy()
    prev_was_shifted = False

    for t in range(n_frames):
        frame = stft_mat[:, t]
        in_mag = mags[:, t]
        in_zp_phase = in_zp_phase_all[:, t]

        r = float(ratios[t])
        if (not bool(active[t])) or abs(r - 1.0) < 1e-4:
            out_stft[:, t] = frame
            prev_out_zp_phase = in_zp_phase.copy()
            prev_was_shifted = False
            continue

        max_mag = float(np.max(in_mag))
        if max_mag <= 1e-12:
            out_stft[:, t] = 0.0
            prev_out_zp_phase = np.zeros(n_bins, dtype=np.float64)
            prev_was_shifted = False
            continue

        out_zp, next_out_zp_phase = _synthesize_shifted_peaks_frame(
            in_mag=in_mag,
            in_zp_phase=in_zp_phase,
            inst_omega=inst_omega_all[:, t],
            env_log=env_smooth[:, t],
            prev_out_zp_phase=prev_out_zp_phase,
            r=r,
            t=t,
            prev_was_shifted=prev_was_shifted,
            n_fft=n_fft,
            hop_length=hop_length,
            bin_indices=bin_indices,
            lobe_radius=lobe_radius,
            suppress_sidelobes=suppress_sidelobes,
            formant_ratio=formant_ratio,
        )
        if out_zp is None:
            out_stft[:, t] = frame
            prev_out_zp_phase = in_zp_phase.copy()
            prev_was_shifted = False
            continue

        out_stft[:, t] = out_zp * zp_sign
        prev_out_zp_phase = next_out_zp_phase
        prev_was_shifted = True

    return out_stft


def _phase_vocoder_frame_shift(
    ch_data: np.ndarray,
    shift_ratios: np.ndarray,
    voiced_mask: np.ndarray,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
    cepstral_order: int = _DEFAULT_CEPSTRAL_ORDER,
) -> np.ndarray:
    """Shift voiced STFT frames with identity phase locking, cepstral formant preservation, and V/UV crossfades."""
    from scipy import signal

    n = ch_data.size
    _, _, stft_mat = signal.stft(
        ch_data,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )
    n_bins, n_frames = stft_mat.shape

    # Align frame-level pitch curves to exact STFT frame count.
    if shift_ratios.size != n_frames:
        idx_src = np.linspace(0.0, max(0, shift_ratios.size - 1), n_frames)
        ratios = np.interp(idx_src, np.arange(shift_ratios.size), shift_ratios)
        voiced = (
            np.interp(
                idx_src, np.arange(voiced_mask.size), voiced_mask.astype(np.float64)
            )
            >= 0.5
        )
    else:
        ratios = shift_ratios.copy()
        voiced = voiced_mask.copy()

    # Extend voiced shift ratios 2 frames past voiced boundaries so the wet stream stays
    # coherent across the time-domain voiced/unvoiced crossfade window.
    active = voiced.copy()
    ext_ratios = ratios.copy()
    for t in range(1, n_frames):
        if (not active[t]) and voiced[t - 1]:
            active[t] = True
            ext_ratios[t] = ext_ratios[t - 1]
    for t in range(n_frames - 2, -1, -1):
        if (not active[t]) and voiced[t + 1]:
            active[t] = True
            ext_ratios[t] = ext_ratios[t + 1]

    bin_indices = np.arange(n_bins, dtype=np.float64)
    omega_nom = 2.0 * np.pi * bin_indices / float(n_fft)
    expected_adv = omega_nom * float(hop_length)
    # Zero-phase window centering factor (-1)^k converts causal Hann STFT lobes to constant phase.
    zp_sign = np.where((np.arange(n_bins) & 1) == 0, 1.0, -1.0)
    lifter = _cepstral_lifter(n_fft, cepstral_order)

    # Precompute relative-floored cepstral envelopes with a zero-Nyquist 5-frame temporal
    # smoother so inter-harmonic valley flicker does not modulate harmonic amplitudes.
    mags = np.abs(stft_mat)
    frame_peaks = np.maximum(np.max(mags, axis=0, keepdims=True), 1e-12)
    log_mags = np.log(np.maximum(mags, frame_peaks * 1e-4))
    env_logs = _cepstral_envelope(log_mags, lifter, n_fft)
    if n_frames >= 2:
        t_kernel = np.array([0.125, 0.25, 0.25, 0.25, 0.125], dtype=np.float64)
        padded_env = np.pad(env_logs, ((0, 0), (2, 2)), mode="edge")
        env_smooth = (
            t_kernel[0] * padded_env[:, :-4]
            + t_kernel[1] * padded_env[:, 1:-3]
            + t_kernel[2] * padded_env[:, 2:-2]
            + t_kernel[3] * padded_env[:, 3:-1]
            + t_kernel[4] * padded_env[:, 4:]
        )
    else:
        env_smooth = env_logs

    in_phases = np.angle(stft_mat)
    inst_omega_all = np.empty_like(mags)
    inst_omega_all[:, 0] = omega_nom
    if n_frames > 1:
        dphi = in_phases[:, 1:] - in_phases[:, :-1] - expected_adv[:, np.newaxis]
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        inst_omega_all[:, 1:] = omega_nom[:, np.newaxis] + dphi / float(hop_length)
    in_zp_phase_all = np.angle(stft_mat * zp_sign[:, np.newaxis])

    out_stft = _synthesize_shifted_peaks_frames(
        stft_mat,
        mags,
        in_zp_phase_all,
        inst_omega_all,
        env_smooth,
        zp_sign,
        bin_indices,
        ext_ratios,
        active,
        n_fft=n_fft,
        hop_length=hop_length,
        lobe_radius=8,
        suppress_sidelobes=True,
        formant_ratio=1.0,
    )

    _, recon = signal.istft(
        out_stft,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        input_onesided=True,
        boundary=True,
    )
    if recon.size < n:
        recon = np.pad(recon, (0, n - recon.size))
    recon = recon[:n]

    # Smoothly crossfade between shifted wet signal and dry bypass at voiced/unvoiced boundaries.
    v_blend = _voiced_crossfade_mask(voiced, n, hop_length, crossfade_ms=8.0)
    return ch_data * (1.0 - v_blend) + recon * v_blend


def pitch_correct(
    buf: AudioBuffer,
    *,
    key: str = "C",
    scale: str = "major",
    retune_speed: float = 0.8,
    humanize: float = 0.0,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking.

    Tracks fundamental pitch via `librosa.pyin`, quantizes voiced frames to the
    nearest pitch in the chosen `vibewhl.theory` scale, and shifts voiced frames
    via a phase-locked STFT vocoder with cepstral formant preservation while
    crossfading cleanly across unvoiced consonants.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        key: Root pitch class (e.g. `"C"`, `"F#"`, `"Bb"`).
        scale: Scale name from `vibewhl.theory.harmony.SCALES` or `"chromatic"`.
        retune_speed: Correction strength/speed in `0.0..1.0` (`1.0` = hard snap).
        humanize: Natural pitch-variation preservation in `0.0..1.0`.
        fmin: Minimum tracked F0 in Hz.
        fmax: Maximum tracked F0 in Hz.
        mix: Dry/wet blend in `0.0..1.0`.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    root_pc = pitch_class(key)
    scale_key = scale.strip().lower()
    if scale_key == "chromatic":
        intervals: tuple[int, ...] = tuple(range(12))
    elif scale_key in SCALES:
        intervals = SCALES[scale_key]
    else:
        valid = ", ".join(sorted([*SCALES.keys(), "chromatic"]))
        raise ValueError(f"Unknown scale '{scale}'. Valid: {valid}")

    allowed_pcs = {(root_pc + iv) % 12 for iv in intervals}

    speed = float(np.clip(retune_speed, 0.0, 1.0))
    hum = float(np.clip(humanize, 0.0, 1.0))
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0 or speed <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    n_fft = 2048
    hop_length = 512
    if n < n_fft:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
    if float(np.sqrt(np.mean(mono**2))) <= 1e-6:
        return AudioBuffer(buf.data.copy())

    expected_frames = n // hop_length + 1
    f0, voiced = _track_f0_downsampled(
        mono,
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        hop_length=hop_length,
        n_frames=expected_frames,
    )

    n_frames = f0.size
    if not np.any(voiced):
        return AudioBuffer(buf.data.copy())

    # Compute per-frame target semitone shifts for voiced frames.
    raw_shifts = np.zeros(n_frames, dtype=np.float64)
    for t in range(n_frames):
        if voiced[t]:
            midi_val = 69.0 + 12.0 * np.log2(float(f0[t]) / 440.0)
            target_midi = _nearest_scale_midi(midi_val, allowed_pcs)
            delta = target_midi - midi_val
            # Humanize eases off gentle micro-vibrato/drift near the target note.
            if hum > 0.0:
                deadzone = 0.15 * hum
                if abs(delta) <= deadzone:
                    delta = 0.0
                else:
                    delta = (
                        np.sign(delta) * (abs(delta) - deadzone) * (1.0 - 0.35 * hum)
                    )
            raw_shifts[t] = delta * speed

    # Smooth shift trajectory across consecutive voiced frames based on retune_speed.
    smooth_alpha = float(np.clip(1.0 - speed * 0.85, 0.0, 0.88))
    shifts = raw_shifts.copy()
    if smooth_alpha > 1e-4:
        for t in range(1, n_frames):
            if voiced[t] and voiced[t - 1]:
                shifts[t] = (
                    smooth_alpha * shifts[t - 1] + (1.0 - smooth_alpha) * raw_shifts[t]
                )

    # Clamp maximum pitch shift to +/-6 semitones for artifact-free vocal correction.
    shifts = np.clip(shifts, -6.0, 6.0)
    ratios = np.where(voiced, 2.0 ** (shifts / 12.0), 1.0)

    wet_l = _phase_vocoder_frame_shift(
        dry[0], ratios, voiced, n_fft=n_fft, hop_length=hop_length
    )
    wet_r = _phase_vocoder_frame_shift(
        dry[1], ratios, voiced, n_fft=n_fft, hop_length=hop_length
    )
    wet = np.vstack([wet_l, wet_r])

    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def formant_shift(
    buf: AudioBuffer,
    *,
    semitones: float = 0.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    cepstral_order: int = _DEFAULT_CEPSTRAL_ORDER,
    mix: float = 1.0,
) -> AudioBuffer:
    """Shift vocal/instrument formants independently of fundamental pitch via cepstral envelope warping.

    Separates each STFT frame's log-magnitude spectrum into a smooth vocal-tract
    spectral envelope (low-quefrency real cepstrum) and fine harmonic excitation,
    warps the envelope along the frequency axis by `2**(semitones/12)`, and
    recombines with the original fine harmonic structure and phase.

    Args:
        buf: Canonical `(2, N)` float32 48 kHz input buffer.
        semitones: Formant shift amount in semitones (positive = brighter/smaller vocal tract,
            negative = deeper/larger vocal tract).
        n_fft: STFT FFT size (default `2048`).
        hop_length: STFT hop length in samples (default `512`).
        cepstral_order: Low-quefrency lifter cutoff separating formants from pitch harmonics
            (defaults to ~2.08 ms quefrency, 100 samples at 48 kHz).
        mix: Dry/wet blend in `0.0..1.0`.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    semi = float(np.clip(semitones, -12.0, 12.0))
    if m <= 0.0 or abs(semi) < 1e-4:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    fft_size = max(256, int(n_fft))
    hop = max(64, min(fft_size // 2, int(hop_length)))

    dry = buf.data.astype(np.float64)
    if float(np.sqrt(np.mean(dry**2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Pad very short buffers to at least one full FFT window.
    padded = np.pad(dry, ((0, 0), (0, max(0, fft_size - n)))) if n < fft_size else dry

    lifter = _cepstral_lifter(fft_size, cepstral_order)

    ratio = 2.0 ** (semi / 12.0)
    n_bins = fft_size // 2 + 1
    dst_bins = np.arange(n_bins, dtype=np.float64)
    src_bins = dst_bins / ratio
    # Clamp source bin coordinates into valid range; attenuate extrapolated top gently.
    src_clamped = np.clip(src_bins, 0.0, float(n_bins - 1))
    out_of_range = src_bins > float(n_bins - 1)

    wet_channels: list[np.ndarray] = []
    for ch in range(2):
        _, _, z = signal.stft(
            padded[ch],
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=fft_size,
            noverlap=fft_size - hop,
            boundary="zeros",
            padded=True,
        )
        mag = np.abs(z)
        phase = np.angle(z)
        log_mag = np.log(np.maximum(mag, 1e-7))

        # Extract smooth spectral envelope via real cepstrum
        env_log = _cepstral_envelope(log_mag, lifter, fft_size)
        fine_log = log_mag - env_log

        # Vectorized linear interpolation of spectral envelope along frequency axis
        idx0 = np.floor(src_clamped).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, n_bins - 1)
        frac = (src_clamped - idx0)[:, np.newaxis]
        warped_env = (1.0 - frac) * env_log[idx0, :] + frac * env_log[idx1, :]
        if np.any(out_of_range):
            # Gentle roll-off for frequencies mapped above Nyquist when shifting down
            excess = np.maximum(0.0, src_bins[out_of_range] - float(n_bins - 1))
            warped_env[out_of_range, :] -= np.minimum(6.0, excess[:, np.newaxis] * 0.05)

        # Clamp envelope delta to avoid extreme resonant spikes
        delta_env = np.clip(warped_env - env_log, -3.5, 3.5)
        new_mag = np.exp(fine_log + env_log + delta_env)
        z_new = new_mag * np.exp(1j * phase)

        _, recon = signal.istft(
            z_new,
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=fft_size,
            noverlap=fft_size - hop,
            input_onesided=True,
            boundary=True,
        )
        if recon.size < n:
            recon = np.pad(recon, (0, n - recon.size))
        wet_channels.append(recon[:n])

    wet = np.vstack(wet_channels)
    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def _diatonic_step_shift(
    midi_val: float,
    scale_steps: int,
    root_pc: int,
    scale_intervals: tuple[int, ...],
) -> float:
    """Compute semitone shift for ``scale_steps`` diatonic degrees from ``midi_val``."""
    n_deg = len(scale_intervals)
    # Find nearest scale degree
    best_idx = 0
    best_oct = round(midi_val / 12.0)
    best_dist = 1e9
    center_oct = math.floor(midi_val / 12.0)
    for oct_i in range(center_oct - 1, center_oct + 2):
        for deg_i, iv in enumerate(scale_intervals):
            cand = oct_i * 12 + root_pc + iv
            d = abs(cand - midi_val)
            if d < best_dist:
                best_dist = d
                best_idx = deg_i
                best_oct = oct_i
    total_deg = best_idx + int(scale_steps)
    target_oct = best_oct + (total_deg // n_deg)
    target_deg = total_deg % n_deg
    target_midi = float(target_oct * 12 + root_pc + scale_intervals[target_deg])
    return float(np.clip(target_midi - midi_val, -24.0, 24.0))


def _synthesize_harmonizer_voice(
    stft_mat: np.ndarray,
    mags: np.ndarray,
    env_smooth: np.ndarray,
    inst_omega_all: np.ndarray,
    zp_sign: np.ndarray,
    bin_indices: np.ndarray,
    shift_ratios: np.ndarray,
    voiced: np.ndarray,
    *,
    formant_shift_st: float,
    n_fft: int,
    hop_length: int,
    n_samples: int,
) -> np.ndarray:
    """Synthesize one pitch-shifted + formant-shifted voice from a shared STFT/cepstral analysis."""
    from scipy import signal

    formant_ratio = 2.0 ** (float(np.clip(formant_shift_st, -12.0, 12.0)) / 12.0)

    in_zp_phase_all = np.angle(stft_mat * zp_sign[:, np.newaxis])
    out_stft = _synthesize_shifted_peaks_frames(
        stft_mat,
        mags,
        in_zp_phase_all,
        inst_omega_all,
        env_smooth,
        zp_sign,
        bin_indices,
        shift_ratios,
        voiced,
        n_fft=n_fft,
        hop_length=hop_length,
        lobe_radius=6,
        suppress_sidelobes=False,
        formant_ratio=formant_ratio,
    )

    _, recon = signal.istft(
        out_stft,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        input_onesided=True,
        boundary=True,
    )
    if recon.size < n_samples:
        recon = np.pad(recon, (0, n_samples - recon.size))
    return recon[:n_samples]


def vocal_harmonizer(
    buf: AudioBuffer,
    *,
    voices: tuple[int | float, ...] | list[int | float] = (3, -3),
    mode: Literal["diatonic", "chromatic"] = "diatonic",
    key: str = "C",
    scale: str = "major",
    pans: tuple[float, ...] | list[float] | None = None,
    gains_db: tuple[float, ...] | list[float] | None = None,
    formant_shifts: tuple[float, ...] | list[float] | None = None,
    humanize_ms: float = 8.0,
    humanize_cents: float = 6.0,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    mix: float = 0.5,
    seed: int = 42,
) -> AudioBuffer:
    """Multi-voice (1..4) diatonic/chromatic vocal harmonizer sharing a single-pass STFT/cepstral analysis.

    Supports +/-24 semitone harmony shifts with per-voice pan, gain_db, formant shift,
    and micro-timing/detune humanization, while keeping ``pitch_correct``'s +/-6 st clamp untouched.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    voice_list = [float(v) for v in voices]
    if not (1 <= len(voice_list) <= 4):
        raise ValueError(
            f"vocal_harmonizer requires 1..4 voices, got {len(voice_list)}"
        )
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("diatonic", "chromatic"):
        raise ValueError(
            f"vocal_harmonizer mode must be 'diatonic' or 'chromatic', got {mode!r}"
        )

    root_pc = pitch_class(key)
    scale_key = scale.strip().lower()
    if scale_key == "chromatic":
        scale_intervals: tuple[int, ...] = tuple(range(12))
    elif scale_key in SCALES:
        scale_intervals = SCALES[scale_key]
    else:
        valid = ", ".join(sorted([*SCALES.keys(), "chromatic"]))
        raise ValueError(f"Unknown scale '{scale}'. Valid: {valid}")

    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    n_voices = len(voice_list)
    default_pans = (
        [0.0]
        if n_voices == 1
        else list(np.linspace(-0.7, 0.7, n_voices, dtype=np.float64))
    )
    voice_pans = (
        [float(np.clip(p, -1.0, 1.0)) for p in pans]
        if pans is not None
        else default_pans
    )
    voice_gains = (
        [float(g) for g in gains_db] if gains_db is not None else [-3.0] * n_voices
    )
    voice_formants = (
        [float(f) for f in formant_shifts]
        if formant_shifts is not None
        else [0.0] * n_voices
    )
    if (
        len(voice_pans) != n_voices
        or len(voice_gains) != n_voices
        or len(voice_formants) != n_voices
    ):
        raise ValueError(
            "pans, gains_db, and formant_shifts must match the number of voices"
        )

    n = buf.num_samples
    n_fft = 2048
    hop_length = 512
    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
    if n < n_fft or float(np.sqrt(np.mean(mono**2))) <= 1e-6:
        return AudioBuffer(buf.data.copy())

    # Single-pass shared STFT + cepstral envelope + instantaneous frequency analysis
    _, _, stft_mat = signal.stft(
        mono,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )
    n_bins, n_frames = stft_mat.shape
    bin_indices = np.arange(n_bins, dtype=np.float64)
    omega_nom = 2.0 * np.pi * bin_indices / float(n_fft)
    expected_adv = omega_nom * float(hop_length)
    zp_sign = np.where((np.arange(n_bins) & 1) == 0, 1.0, -1.0)
    mags = np.abs(stft_mat)
    frame_peaks = np.maximum(np.max(mags, axis=0, keepdims=True), 1e-12)
    log_mags = np.log(np.maximum(mags, frame_peaks * 1e-4))
    lifter = _cepstral_lifter(n_fft, _DEFAULT_CEPSTRAL_ORDER)
    env_smooth = _cepstral_envelope(log_mags, lifter, n_fft)

    phases = np.angle(stft_mat)
    inst_omega_all = np.empty_like(phases)
    inst_omega_all[:, 0] = omega_nom
    if n_frames > 1:
        dphi = phases[:, 1:] - phases[:, :-1] - expected_adv[:, np.newaxis]
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        inst_omega_all[:, 1:] = omega_nom[:, np.newaxis] + dphi / float(hop_length)

    if mode_norm == "diatonic":
        f0_aligned, voiced = _track_f0_downsampled(
            mono,
            fmin=fmin,
            fmax=fmax,
            n_fft=n_fft,
            hop_length=hop_length,
            n_frames=n_frames,
        )
        midi_frames = np.where(
            voiced & (f0_aligned > 0.0),
            69.0 + 12.0 * np.log2(np.maximum(f0_aligned, 1e-6) / 440.0),
            60.0,
        )
    else:
        voiced = np.ones(n_frames, dtype=bool)
        midi_frames = np.full(n_frames, 60.0, dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    hum_ms = max(0.0, float(humanize_ms))
    hum_cents = max(0.0, float(humanize_cents))
    wet = np.zeros((2, n), dtype=np.float64)

    for v_val, pan_v, gain_db_v, fmt_v in zip(
        voice_list, voice_pans, voice_gains, voice_formants, strict=True
    ):
        detune_st = (
            float(rng.uniform(-hum_cents, hum_cents)) / 100.0
            if hum_cents > 0.0
            else 0.0
        )
        if mode_norm == "diatonic":
            step_int = round(v_val)
            shifts = np.array(
                [
                    _diatonic_step_shift(
                        float(midi_frames[t]), step_int, root_pc, scale_intervals
                    )
                    + detune_st
                    if voiced[t]
                    else 0.0
                    for t in range(n_frames)
                ],
                dtype=np.float64,
            )
        else:
            clamped_st = float(np.clip(v_val + detune_st, -24.0, 24.0))
            shifts = np.full(n_frames, clamped_st, dtype=np.float64)
        shifts = np.clip(shifts, -24.0, 24.0)
        ratios = np.where(voiced, 2.0 ** (shifts / 12.0), 1.0)
        sig = _synthesize_harmonizer_voice(
            stft_mat,
            mags,
            env_smooth,
            inst_omega_all,
            zp_sign,
            bin_indices,
            ratios,
            voiced,
            formant_shift_st=fmt_v,
            n_fft=n_fft,
            hop_length=hop_length,
            n_samples=n,
        )
        # Optional humanize micro-delay
        if hum_ms > 0.0:
            delay_samps = round(float(rng.uniform(0.0, hum_ms)) * 1e-3 * SAMPLE_RATE)
            if 0 < delay_samps < n:
                sig = np.concatenate(
                    [np.zeros(delay_samps, dtype=np.float64), sig[:-delay_samps]]
                )
        gain_lin = 10.0 ** (gain_db_v / 20.0)
        angle = (pan_v + 1.0) * (math.pi * 0.25)
        wet[0] += sig * (gain_lin * math.cos(angle))
        wet[1] += sig * (gain_lin * math.sin(angle))

    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def vocal_doubler(
    buf: AudioBuffer,
    *,
    voices: Literal[2, 4] = 2,
    delay_ms: float = 20.0,
    detune_cents: float = 12.0,
    mod_rate_hz: float = 0.65,
    formant_offset: float = 0.0,
    spread: float = 0.85,
    wet_hp_hz: float = 180.0,
    wet_lp_hz: float = 12000.0,
    mix: float = 0.45,
) -> AudioBuffer:
    """Automatic Double Tracking (ADT) vocal doubler without ``librosa`` dependency.

    Generates 2 or 4 decorrelated stereo double voices using modulated 5..45 ms
    fractional delays, 0..35 cents pitch detune, optional cepstral formant offset,
    stereo spread, and wet HP/LP filtering.
    """
    from scipy import signal

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    n_voices = int(voices)
    if n_voices not in (2, 4):
        raise ValueError(f"vocal_doubler voices must be 2 or 4, got {voices!r}")
    d_ms = float(np.clip(delay_ms, 5.0, 45.0))
    det_c = float(np.clip(detune_cents, 0.0, 35.0))
    rate = float(np.clip(mod_rate_hz, 0.05, 8.0))
    sp = float(np.clip(spread, 0.0, 1.0))
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])

    # Optional formant offset applied once to wet source
    if abs(float(formant_offset)) > 1e-3 and n >= 256:
        fmt_buf = formant_shift(
            AudioBuffer(np.vstack([mono, mono]).astype(np.float32)),
            semitones=float(np.clip(formant_offset, -12.0, 12.0)),
            mix=1.0,
        )
        wet_src = 0.5 * (
            fmt_buf.data[0].astype(np.float64) + fmt_buf.data[1].astype(np.float64)
        )
    else:
        wet_src = mono

    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    idx = np.arange(n, dtype=np.float64)

    delay_mults: tuple[float, ...]
    pans: tuple[float, ...]
    phases: tuple[float, ...]
    rate_mults: tuple[float, ...]
    if n_voices == 2:
        delay_mults = (0.85, 1.15)
        pans = (-sp, sp)
        phases = (0.0, math.pi * 0.67)
        rate_mults = (0.93, 1.09)
    else:
        delay_mults = (0.65, 0.92, 1.12, 1.38)
        pans = (-sp, -0.45 * sp, 0.45 * sp, sp)
        phases = (0.0, math.pi * 0.5, math.pi * 1.1, math.pi * 1.65)
        rate_mults = (0.81, 0.97, 1.13, 1.29)

    # Convert detune_cents into sinusoidal delay modulation amplitude:
    # df/f = -d(delay)/dt = 2*pi*f_mod*A_sec => A_sec = (2^(cents/1200) - 1) / (2*pi*f_mod)
    det_ratio = (2.0 ** (det_c / 1200.0)) - 1.0
    wet = np.zeros((2, n), dtype=np.float64)
    norm_gain = 1.0 / math.sqrt(float(n_voices))

    for dm, pan_v, ph, rm in zip(delay_mults, pans, phases, rate_mults, strict=True):
        f_v = rate * rm
        base_delay_samps = np.clip(d_ms * dm, 5.0, 45.0) * 1e-3 * SAMPLE_RATE
        mod_amp_samps = min(
            base_delay_samps * 0.45,
            (det_ratio / max(1e-4, 2.0 * math.pi * f_v)) * SAMPLE_RATE,
        )
        d_samps = base_delay_samps + mod_amp_samps * np.sin(
            2.0 * math.pi * f_v * t + ph
        )
        pos = idx - d_samps
        i0 = np.floor(pos).astype(np.int64)
        frac = pos - i0
        v0 = np.where((i0 >= 0) & (i0 < n), wet_src[np.clip(i0, 0, n - 1)], 0.0)
        v1 = np.where(
            (i0 + 1 >= 0) & (i0 + 1 < n), wet_src[np.clip(i0 + 1, 0, n - 1)], 0.0
        )
        voice_sig = (1.0 - frac) * v0 + frac * v1

        angle = (pan_v + 1.0) * (math.pi * 0.25)
        wet[0] += voice_sig * (norm_gain * math.cos(angle))
        wet[1] += voice_sig * (norm_gain * math.sin(angle))

    # Wet HP/LP filtering
    hp = float(np.clip(wet_hp_hz, 20.0, 4000.0))
    lp = float(np.clip(wet_lp_hz, max(hp * 1.5, 500.0), SAMPLE_RATE * 0.45))
    sos_hp = signal.butter(2, hp, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_lp = signal.butter(2, lp, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_hp, wet, axis=1)
    wet = signal.sosfilt(sos_lp, wet, axis=1)

    return _soft_ceiling(dry * (1.0 - m) + wet * m)
