"""Pure-Python vocal DSP stages: channel vocoder, scale-quantized pitch correction, and formant shifting."""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    ANTI_DENORMAL_OFFSET,
    SILENCE_FLUSH_THRESHOLD,
    _get_jit_kernel,
    istft_f32,
    stft_f32,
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


def _soft_ceiling(
    out: np.ndarray,
    *,
    knee: float = 4.0,
    ceiling: float = 5.0,
) -> AudioBuffer:
    arr = np.nan_to_num(
        np.asarray(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    knee_f = np.float32(knee)
    headroom = np.float32(max(1e-6, float(ceiling) - float(knee)))
    mag = np.abs(arr)
    over = mag > knee_f
    if np.any(over):
        arr = arr.copy()
        arr[over] = np.sign(arr[over]) * (
            knee_f + headroom * np.tanh((mag[over] - knee_f) / headroom)
        )
    return AudioBuffer(np.ascontiguousarray(arr, dtype=np.float32))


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


_DEFAULT_CEPSTRAL_ORDER: int = max(32, round(SAMPLE_RATE / 480.0))


def _cepstral_lifter(fft_size: int, cepstral_order: int) -> np.ndarray:
    """Build a symmetric Gaussian low-quefrency lifter window for real-cepstrum envelope extraction."""
    order = max(8, min(fft_size // 4, int(cepstral_order)))
    q = np.minimum(np.arange(fft_size), fft_size - np.arange(fft_size)).astype(
        np.float64
    )
    return np.exp(-0.5 * (q / float(order)) ** 2)


def _cepstral_envelope(
    log_mag: np.ndarray, lifter: np.ndarray, fft_size: int, *, axis: int = 0
) -> np.ndarray:
    """Extract smooth log-magnitude spectral envelope via real cepstrum along ``axis``."""
    from scipy import fft as sp_fft

    cep = sp_fft.irfft(log_mag, n=fft_size, axis=axis)
    lifter_typed = lifter.astype(cep.dtype, copy=False)
    if log_mag.ndim == 2:
        if axis in (1, -1):
            cep = cep * lifter_typed[np.newaxis, :]
        else:
            cep = cep * lifter_typed[:, np.newaxis]
    else:
        cep = cep * lifter_typed
    return sp_fft.rfft(cep, n=fft_size, axis=axis).real.astype(
        log_mag.dtype, copy=False
    )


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


def _vocoder_lr4_chunk_kernel(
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
    is_modulator: bool,
    blocks_buf: np.ndarray,
    wet_out: np.ndarray,
    c0: int,
) -> None:
    """Zero-phase overlapping-chunk LR4 split for modulator analysis or carrier synthesis."""
    n_bp = sos_bp.shape[0]
    n_lps = sos_lps.shape[0]
    n_bands = n_lps + 1
    n_total_blocks = blocks_buf.shape[2]

    rem_l = np.empty(chunk_len, dtype=np.float32)
    rem_r = np.empty(chunk_len, dtype=np.float32)
    lp_l = np.empty(chunk_len, dtype=np.float32)
    lp_r = np.empty(chunk_len, dtype=np.float32)
    wet_alloc = 1 if is_modulator else valid_len
    wet_l = np.zeros(wet_alloc, dtype=np.float32)
    wet_r = np.zeros(wet_alloc, dtype=np.float32)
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

        if is_modulator:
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
                blocks_buf[band_idx, 0, blk_offset + b] = acc_l * inv_hop
                blocks_buf[band_idx, 1, blk_offset + b] = acc_r * inv_hop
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
                blocks_buf[band_idx, 0, blk_offset + n_full_blk] = (
                    acc_l + pad_f * last_l
                ) * inv_hop
                blocks_buf[band_idx, 1, blk_offset + n_full_blk] = (
                    acc_r + pad_f * last_r
                ) * inv_hop
        else:
            for b in range(n_full_blk):
                b_idx = blk_offset + b
                e0_l = blocks_buf[band_idx, 0, b_idx]
                e0_r = blocks_buf[band_idx, 1, b_idx]
                if b_idx < n_total_blocks - 1:
                    de_l = (blocks_buf[band_idx, 0, b_idx + 1] - e0_l) * inv_hop
                    de_r = (blocks_buf[band_idx, 1, b_idx + 1] - e0_r) * inv_hop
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
                e_last_l = blocks_buf[band_idx, 0, n_total_blocks - 1]
                e_last_r = blocks_buf[band_idx, 1, n_total_blocks - 1]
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
    if is_modulator:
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
            blocks_buf[0, 0, blk_offset + b] = acc_l * inv_hop
            blocks_buf[0, 1, blk_offset + b] = acc_r * inv_hop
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
            blocks_buf[0, 0, blk_offset + n_full_blk] = (
                acc_l + pad_f * last_l
            ) * inv_hop
            blocks_buf[0, 1, blk_offset + n_full_blk] = (
                acc_r + pad_f * last_r
            ) * inv_hop
    else:
        for b in range(n_full_blk):
            b_idx = blk_offset + b
            e0_l = blocks_buf[0, 0, b_idx]
            e0_r = blocks_buf[0, 1, b_idx]
            if b_idx < n_total_blocks - 1:
                de_l = (blocks_buf[0, 0, b_idx + 1] - e0_l) * inv_hop
                de_r = (blocks_buf[0, 1, b_idx + 1] - e0_r) * inv_hop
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
            e_last_l = blocks_buf[0, 0, n_total_blocks - 1]
            e_last_r = blocks_buf[0, 1, n_total_blocks - 1]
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
    sidechain: AudioBuffer | None = None,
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

    eff_carrier: AudioBuffer | Literal["saw", "noise", "saw_noise"] = (
        sidechain if sidechain is not None else carrier
    )
    # Resolve carrier
    if isinstance(eff_carrier, AudioBuffer):
        if eff_carrier.num_samples == 0:
            car = np.zeros((2, n), dtype=np.float32)
        elif eff_carrier.num_samples < n:
            car = np.pad(
                eff_carrier.data.astype(np.float32, copy=False),
                ((0, 0), (0, n - eff_carrier.num_samples)),
            )
        else:
            car = eff_carrier.data[:, :n].astype(np.float32, copy=False)
    elif isinstance(eff_carrier, str):
        car_mode = eff_carrier.strip().lower()
        if car_mode not in ("saw", "noise", "saw_noise"):
            raise ValueError(
                f"Unknown vocoder carrier '{eff_carrier}'. Valid: AudioBuffer, 'saw', 'noise', 'saw_noise'"
            )
        car = _synthesize_vocoder_carrier(car_mode, n, carrier_freq_hz)  # type: ignore[arg-type]
    else:
        raise TypeError(
            f"vocoder carrier must be an AudioBuffer or str, got {type(eff_carrier).__name__}"
        )

    mod_rms = float(np.sqrt(np.mean(mod * mod, dtype=np.float64)))
    car_rms = float(np.sqrt(np.mean(car * car, dtype=np.float64)))
    if mod_rms <= 1e-12 or car_rms <= 1e-12:
        wet = np.zeros((2, n), dtype=np.float32)
        return _soft_ceiling(
            mod * np.float32(1.0 - m) + wet * np.float32(m),
            knee=0.90,
            ceiling=0.995,
        )

    edges = np.geomspace(f_lo, f_hi, n_bands + 1)
    edges_key = tuple(round(float(e), 6) for e in edges)
    n_blocks = (n + _ENV_HOP - 1) // _ENV_HOP

    lr4_kernel = _get_jit_kernel(_vocoder_lr4_chunk_kernel)
    use_jit_streaming = n > 27 and lr4_kernel is not _vocoder_lr4_chunk_kernel

    if use_jit_streaming:
        sos_bp_f64, zi_bp_f64, sos_lps_f64, zi_lps_f64 = (
            _design_vocoder_filters_f64_cached(edges_key)
        )
        mod_c = np.ascontiguousarray(mod, dtype=np.float32)
        car_c = np.ascontiguousarray(car, dtype=np.float32)
        rect_blocks = np.ascontiguousarray(
            np.zeros((n_bands, 2, n_blocks), dtype=np.float64)
        )
        dummy_wet = np.ascontiguousarray(np.empty((2, 1), dtype=np.float32))

        bp_pad = min(3 * (2 * sos_bp_f64.shape[0] + 1), n - 1)
        chunk_sz = _VOCODER_CHUNK_SIZE
        ov = _VOCODER_CHUNK_OVERLAP
        chunks = list(range(0, n, chunk_sz))

        def _run_pass1_chunk(c0: int) -> None:
            c1 = min(n, c0 + chunk_sz)
            in0 = max(0, c0 - ov)
            in1 = min(n, c1 + ov)
            valid_start = c0 - in0
            valid_len = c1 - c0
            pad_l = min(bp_pad, (in1 - in0) - 1) if in0 == 0 else 0
            pad_r = min(bp_pad, (in1 - in0) - 1) if in1 == n else 0
            lr4_kernel(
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
                True,
                rect_blocks,
                dummy_wet,
                c0,
            )

        # Pass 1: overlapping-chunk LR4 modulator split + block-rate rectified means
        if len(chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor

            # Warm JIT compilation on first chunk before dispatching parallel nogil workers
            _run_pass1_chunk(chunks[0])
            with ThreadPoolExecutor(max_workers=min(4, len(chunks) - 1)) as pool:
                list(pool.map(_run_pass1_chunk, chunks[1:]))
        else:
            for c0 in chunks:
                _run_pass1_chunk(c0)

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
            shifted_env_blocks = np.ascontiguousarray(mod_env_blocks, dtype=np.float64)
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
            shifted_env_blocks = np.ascontiguousarray(
                shifted_env_blocks, dtype=np.float64
            )

        # Pass 2: overlapping-chunk LR4 carrier split + fused upsample & wet accumulation
        wet = np.ascontiguousarray(np.zeros((2, n), dtype=np.float32))

        def _run_pass2_chunk(c0: int) -> None:
            c1 = min(n, c0 + chunk_sz)
            in0 = max(0, c0 - ov)
            in1 = min(n, c1 + ov)
            valid_start = c0 - in0
            valid_len = c1 - c0
            pad_l = min(bp_pad, (in1 - in0) - 1) if in0 == 0 else 0
            pad_r = min(bp_pad, (in1 - in0) - 1) if in1 == n else 0
            lr4_kernel(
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
                False,
                shifted_env_blocks,
                wet,
                c0,
            )

        if len(chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
                list(pool.map(_run_pass2_chunk, chunks))
        else:
            for c0 in chunks:
                _run_pass2_chunk(c0)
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

    # Level-match wet output RMS to modulator RMS, peak-bounded to ~ -0.5 dBFS.
    wet_rms = float(np.sqrt(np.mean(wet * wet, dtype=np.float64)))
    wet_peak = float(np.max(np.abs(wet)))
    if wet_rms > 1e-12 and wet_peak > 1e-12:
        peak_target = 0.944  # ~ -0.5 dBFS
        makeup = min(mod_rms / wet_rms, peak_target / wet_peak)
        wet *= np.float32(makeup)

    return _soft_ceiling(
        mod * np.float32(1.0 - m) + wet * np.float32(m),
        knee=0.90,
        ceiling=0.995,
    )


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

    v_bool = np.asarray(voiced_frames, dtype=bool)
    first_val = 1.0 if bool(v_bool[0]) else 0.0

    # Fast path: constant voiced or unvoiced across entire buffer
    if n_frames == 1 or bool(np.all(v_bool == v_bool[0])):
        return np.full(num_samples, first_val, dtype=np.float64)

    xfade_samples = max(3, round(crossfade_ms * 1e-3 * SAMPLE_RATE))
    if xfade_samples % 2 == 0:
        xfade_samples += 1

    # Locate exact sample indices where np.rint(i / hop_length) crosses from f-1 to f
    t_frames = np.flatnonzero(v_bool[1:] != v_bool[:-1]) + 1
    hop_f = float(hop_length)
    transitions: list[tuple[int, float]] = []
    for f_raw in t_frames:
        f = int(f_raw)
        # Nominal boundary is (f - 0.5) * hop_length; verify exact banker's rounding point
        cand = max(0, int((f - 0.5) * hop_f) - 1)
        while cand < num_samples and round(cand / hop_f) < f:
            cand += 1
        if 0 < cand < num_samples:
            delta = 1.0 if bool(v_bool[f]) else -1.0
            transitions.append((cand, delta))

    # Build piecewise-constant raw mask via slice fills (O(N), zero index arrays)
    out = np.empty(num_samples, dtype=np.float64)
    cur_pos = 0
    cur_val = first_val
    for s_idx, delta in transitions:
        out[cur_pos:s_idx] = cur_val
        cur_pos = s_idx
        cur_val += delta
    out[cur_pos:] = cur_val

    if xfade_samples >= num_samples or not transitions:
        return out

    # Exact linear decomposition: convolving a step at s with symmetric Hann kernel of
    # length 2*pad+1 equals step(i - s) + diff_ramp[i - (s - pad)] on [s - pad, s + pad].
    kernel = np.hanning(xfade_samples + 2)[1:-1]
    kernel /= float(np.sum(kernel))
    pad = xfade_samples // 2
    diff_ramp = np.cumsum(kernel)
    diff_ramp[pad:] -= 1.0

    for s_idx, delta in transitions:
        w0 = s_idx - pad
        w1 = s_idx + pad + 1
        lo = max(w0, 0)
        hi = min(w1, num_samples)
        out[lo:hi] += delta * diff_ramp[lo - w0 : hi - w0]

    np.clip(out, 0.0, 1.0, out=out)
    return out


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
    normalize_energy: bool = False,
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
    if normalize_energy:
        in_e = float(np.sum(in_mag[1:-1] ** 2))
        out_e = float(np.sum(out_re[1:-1] ** 2 + out_im[1:-1] ** 2))
        if in_e > 1e-24 and out_e > 1e-24:
            e_gain = min(8.0, max(0.25, math.sqrt(in_e / out_e)))
            out_re *= e_gain
            out_im *= e_gain
    out_zp = out_re + 1j * out_im

    next_out_zp_phase = prev_out_zp_phase.copy()
    ph_bins = p_dst[:, np.newaxis] + _PHASE_LOCK_OFFSETS[np.newaxis, :]
    ph_valid = (ph_bins >= 1) & (ph_bins < n_bins - 1)
    phi_broadcast = np.broadcast_to(phi_dst[:, np.newaxis], ph_bins.shape)
    next_out_zp_phase[ph_bins[ph_valid]] = phi_broadcast[ph_valid]
    return out_zp, next_out_zp_phase


def _refine_f0_yin_parabolic(
    mono_ds: np.ndarray,
    f0_ds: np.ndarray,
    voiced_raw: np.ndarray,
    *,
    analysis_sr: int,
    ds_frame: int,
    ds_hop: int,
    eff_fmin: float,
    eff_fmax: float,
) -> np.ndarray:
    """Refine coarse pYIN F0 estimates using local parabolic YIN trough interpolation."""
    refined = f0_ds.astype(np.float64, copy=True)
    half_frame = ds_frame // 2
    max_f = min(eff_fmax, analysis_sr * 0.45)
    min_tau_global = max(2, math.floor(analysis_sr / max_f))
    max_tau_global = min(ds_frame - 2, math.ceil(analysis_sr / eff_fmin))
    if max_tau_global <= min_tau_global + 2:
        return refined

    voiced_idx = np.flatnonzero(voiced_raw)
    if voiced_idx.size == 0:
        return refined

    x_f64 = np.asarray(mono_ds, dtype=np.float64)
    # Pad so centered frames never need boundary branches
    pad_len = half_frame + 1
    x_pad = np.pad(x_f64, (pad_len, pad_len), mode="constant")

    for fi in voiced_idx:
        f_coarse = float(refined[fi])
        if f_coarse <= 0.0 or not math.isfinite(f_coarse):
            continue
        tau_est = float(analysis_sr) / f_coarse
        # Search +/-0.35 semitones (+2 lags margin) around the 0.25-semitone pYIN bin
        tau_lo = max(min_tau_global, math.floor(tau_est * (2.0 ** (-0.35 / 12.0))) - 2)
        tau_hi = min(max_tau_global, math.ceil(tau_est * (2.0 ** (0.35 / 12.0))) + 2)
        if tau_hi <= tau_lo + 2:
            continue

        center = int(fi) * ds_hop + pad_len
        start = center - half_frame
        w = min(half_frame, ds_frame - tau_hi - 1)
        if w < 16:
            continue

        base = x_pad[start : start + w]
        n_lags = tau_hi - tau_lo + 1
        diffs = np.empty(n_lags, dtype=np.float64)
        for li in range(n_lags):
            tau = tau_lo + li
            d = base - x_pad[start + tau : start + tau + w]
            diffs[li] = float(np.dot(d, d))

        best_li = int(np.argmin(diffs))
        if 0 < best_li < n_lags - 1:
            y0 = diffs[best_li - 1]
            y1 = diffs[best_li]
            y2 = diffs[best_li + 1]
            denom = 2.0 * (y0 - 2.0 * y1 + y2)
            if denom > 1e-18 and y0 >= y1 and y2 >= y1:
                delta = (y0 - y2) / denom
                if delta < -0.5:
                    delta = -0.5
                elif delta > 0.5:
                    delta = 0.5
                tau_ref = float(tau_lo + best_li) + delta
            else:
                tau_ref = float(tau_lo + best_li)
        else:
            tau_ref = float(tau_lo + best_li)

        if tau_ref > 0.0:
            f_ref = float(analysis_sr) / tau_ref
            # Guard against octave/subharmonic jumps: stay within +/-0.5 semitones of coarse pYIN
            ratio = f_ref / f_coarse
            if eff_fmin <= f_ref <= max_f and (2.0 ** (-0.5 / 12.0)) <= ratio <= (
                2.0 ** (0.5 / 12.0)
            ):
                refined[fi] = f_ref
    return refined


_F0_CACHE_MAX_SIZE = 16
_F0_CACHE_LOCK = threading.Lock()
_F0_CACHE: dict[
    tuple[bytes, int, float, float, int, int, int], tuple[np.ndarray, np.ndarray]
] = {}


def _zero_phase_from_angles(phases: np.ndarray, *, axis: int = 0) -> np.ndarray:
    """Shift odd frequency-bin phases by pi wrapped to (-pi, pi] without calling np.angle."""
    zp = phases.copy()
    pi_val = np.float32(np.pi) if zp.dtype == np.float32 else np.pi
    zero_val = np.float32(0.0) if zp.dtype == np.float32 else 0.0
    if zp.ndim == 2 and axis in (1, -1):
        odd = zp[:, 1::2]
        zp[:, 1::2] = np.where(odd > zero_val, odd - pi_val, odd + pi_val)
    else:
        odd = zp[1::2]
        zp[1::2] = np.where(odd > zero_val, odd - pi_val, odd + pi_val)
    return zp


def _yin_cmnd_and_viterbi_kernel(
    diff_mat: np.ndarray,
    frame_rms: np.ndarray,
    rms_thresh: float,
    min_tau: int,
    max_tau: int,
    analysis_sr: float,
    eff_fmin: float,
    n_pitch: int,
    bins_per_semitone: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute YIN CMND observation log-likelihoods and decode F0 via Viterbi HMM."""
    n_frames = diff_mat.shape[0]
    n_states = n_pitch + 1
    uv_state = n_pitch

    # Precompute pitch-grid frequencies in Hz
    grid_hz = np.empty(n_pitch, dtype=np.float64)
    inv_bps = 1.0 / bins_per_semitone
    for s in range(n_pitch):
        grid_hz[s] = eff_fmin * (2.0 ** (float(s) * inv_bps / 12.0))

    # Build per-frame observation log-probabilities
    obs = np.full((n_frames, n_states), -18.0, dtype=np.float64)
    cmnd = np.empty(max_tau + 1, dtype=np.float64)
    log2_fmin = math.log(eff_fmin) / math.log(2.0)
    log2_scale = 12.0 * bins_per_semitone / math.log(2.0)

    for fi in range(n_frames):
        if frame_rms[fi] < rms_thresh:
            obs[fi, uv_state] = 0.0
            continue

        # Cumulative mean normalized difference (CMND)
        cmnd[0] = 1.0
        running = 0.0
        for tau in range(1, max_tau + 1):
            d_val = diff_mat[fi, tau]
            d_val = max(d_val, 0.0)
            running += d_val
            if running > 1e-18:
                cmnd[tau] = d_val * float(tau) / running
            else:
                cmnd[tau] = 1.0

        # Extract local minima in [min_tau, max_tau]
        best_cmnd = 1.0
        found_cand = False
        for tau in range(min_tau, max_tau + 1):
            c_cur = cmnd[tau]
            best_cmnd = min(best_cmnd, c_cur)
            left_ok = tau == min_tau or c_cur <= cmnd[tau - 1]
            right_ok = tau == max_tau or c_cur < cmnd[tau + 1]
            if left_ok and right_ok and c_cur < 0.45:
                # Parabolic sub-lag refinement
                tau_f = float(tau)
                if min_tau < tau < max_tau:
                    y0 = cmnd[tau - 1]
                    y1 = c_cur
                    y2 = cmnd[tau + 1]
                    denom = 2.0 * (y0 - 2.0 * y1 + y2)
                    if denom > 1e-18 and y0 >= y1 and y2 >= y1:
                        delta = (y0 - y2) / denom
                        if delta < -0.5:
                            delta = -0.5
                        elif delta > 0.5:
                            delta = 0.5
                        tau_f += delta
                f_cand = analysis_sr / tau_f
                if f_cand >= eff_fmin:
                    s_pos = (math.log(f_cand) / math.log(2.0) - log2_fmin) * (
                        12.0 * bins_per_semitone
                    )
                    s_idx = int(round(s_pos))  # noqa: RUF046
                    if 0 <= s_idx < n_pitch:
                        # Favor deep troughs; slight bias toward shorter lag (higher f0)
                        # prevents subharmonic octave locking on periodic tones.
                        score = -c_cur / 0.08 - 0.15 * float(tau - min_tau) / float(
                            max(1, max_tau - min_tau)
                        )
                        # Spread slightly onto immediate +/-1 neighbors for smooth Viterbi tracking
                        obs[fi, s_idx] = max(obs[fi, s_idx], score)
                        if s_idx > 0 and (score - 1.5) > obs[fi, s_idx - 1]:
                            obs[fi, s_idx - 1] = score - 1.5
                        if s_idx + 1 < n_pitch and (score - 1.5) > obs[fi, s_idx + 1]:
                            obs[fi, s_idx + 1] = score - 1.5
                        found_cand = True

        # Voiced vs unvoiced log-likelihood balance
        if not found_cand or best_cmnd >= 0.42:
            obs[fi, uv_state] = 0.0
        else:
            # When best_cmnd is small (e.g. <0.15), voiced strongly beats unvoiced.
            # Around best_cmnd ~ 0.30, unvoiced becomes competitive.
            obs[fi, uv_state] = -3.8 * (0.35 - best_cmnd) / 0.35

    # Viterbi decoding over n_pitch voiced states + 1 unvoiced state
    max_jump = int(round(12.0 * bins_per_semitone))  # noqa: RUF046
    dp_prev = np.empty(n_states, dtype=np.float64)
    dp_curr = np.empty(n_states, dtype=np.float64)
    backptr = np.zeros((n_frames, n_states), dtype=np.int32)

    for s in range(n_states):
        dp_prev[s] = obs[0, s]

    stay_uv = -0.05
    switch_v_to_uv = -2.2
    switch_uv_to_v = -2.2
    pitch_step_pen = 0.45 / bins_per_semitone  # penalty per bin of pitch jump
    # Precompute small quadratic + linear pitch transition cost
    trans_pen = np.empty(max_jump + 1, dtype=np.float64)
    for d in range(max_jump + 1):
        semis_d = float(d) * inv_bps
        trans_pen[d] = -0.35 * semis_d - 0.04 * semis_d * semis_d

    # Unused variable guard for numba
    _ = log2_scale + pitch_step_pen

    for fi in range(1, n_frames):
        # Best previous voiced state for voiced -> unvoiced transition
        best_v_score = -1e30
        best_v_idx = 0
        for s in range(n_pitch):
            if dp_prev[s] > best_v_score:
                best_v_score = dp_prev[s]
                best_v_idx = s

        # Unvoiced state update
        from_uv = dp_prev[uv_state] + stay_uv
        from_v = best_v_score + switch_v_to_uv
        if from_uv >= from_v:
            dp_curr[uv_state] = from_uv + obs[fi, uv_state]
            backptr[fi, uv_state] = uv_state
        else:
            dp_curr[uv_state] = from_v + obs[fi, uv_state]
            backptr[fi, uv_state] = best_v_idx

        # Voiced state updates (banded within +/- max_jump + uv -> v entry)
        uv_entry = dp_prev[uv_state] + switch_uv_to_v
        for s in range(n_pitch):
            best_sc = uv_entry
            best_p = uv_state
            lo = s - max_jump
            lo = max(lo, 0)
            hi = s + max_jump
            if hi >= n_pitch:
                hi = n_pitch - 1
            for p in range(lo, hi + 1):
                d = s - p if s >= p else p - s
                sc = dp_prev[p] + trans_pen[d]
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            dp_curr[s] = best_sc + obs[fi, s]
            backptr[fi, s] = best_p

        for s in range(n_states):
            dp_prev[s] = dp_curr[s]

    # Backtrack optimal state sequence
    best_last = 0
    best_last_sc = dp_prev[0]
    for s in range(1, n_states):
        if dp_prev[s] > best_last_sc:
            best_last_sc = dp_prev[s]
            best_last = s

    f0_out = np.zeros(n_frames, dtype=np.float64)
    voiced_out = np.zeros(n_frames, dtype=np.bool_)
    cur_s = best_last
    for fi in range(n_frames - 1, -1, -1):
        if cur_s != uv_state:
            f0_out[fi] = grid_hz[cur_s]
            voiced_out[fi] = True
        else:
            f0_out[fi] = 0.0
            voiced_out[fi] = False
        cur_s = int(backptr[fi, cur_s])

    return f0_out, voiced_out


def _track_f0_downsampled(
    mono: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    n_fft: int,
    hop_length: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Track F0 with native YIN CMND + Viterbi HMM + parabolic YIN refinement on a downsampled signal."""
    import hashlib

    from scipy import fft as sp_fft

    eff_fmin = float(max(30.0, fmin))
    eff_fmax = float(min(SAMPLE_RATE * 0.4, fmax))
    mono_f32 = np.ascontiguousarray(mono, dtype=np.float32)

    cache_key = (
        hashlib.blake2b(mono_f32.tobytes(), digest_size=16).digest(),
        int(mono_f32.size),
        eff_fmin,
        eff_fmax,
        int(n_fft),
        int(hop_length),
        int(n_frames),
    )
    with _F0_CACHE_LOCK:
        cached = _F0_CACHE.get(cache_key)
        if cached is not None:
            # Refresh LRU recency in insertion-ordered dict
            _F0_CACHE[cache_key] = _F0_CACHE.pop(cache_key)
            return cached[0].copy(), cached[1].copy()

    import soxr

    # Adaptive 16 kHz analysis rate, scaling up when fmax is high.
    if eff_fmax <= 2000.0:
        analysis_sr = 16000
    else:
        analysis_sr = min(SAMPLE_RATE, max(16000, math.ceil(eff_fmax * 4.0)))

    if analysis_sr < SAMPLE_RATE:
        mono_ds = np.ascontiguousarray(
            soxr.resample(mono_f32, SAMPLE_RATE, analysis_sr, quality="HQ"),
            dtype=np.float32,
        )
    else:
        mono_ds = mono_f32

    scale_ratio = float(analysis_sr) / float(SAMPLE_RATE)
    ds_hop = max(128, round(hop_length * scale_ratio) * 2)
    min_frame_for_fmin = math.ceil(3.0 * float(analysis_sr) / eff_fmin)
    raw_frame = max(round(n_fft * scale_ratio), min_frame_for_fmin)
    ds_frame = 1024
    while ds_frame < raw_frame and ds_frame < n_fft:
        ds_frame <<= 1
    ds_frame = min(ds_frame, max(512, mono_ds.size))

    max_f = min(eff_fmax, analysis_sr * 0.45)
    min_tau = max(2, math.floor(float(analysis_sr) / max_f))
    max_tau = min(ds_frame // 2, math.ceil(float(analysis_sr) / eff_fmin))
    w_len = ds_frame - max_tau - 1

    if w_len < 16 or max_tau <= min_tau + 1 or mono_ds.size == 0:
        res_f0 = np.zeros(n_frames, dtype=np.float64)
        res_voiced = np.zeros(n_frames, dtype=bool)
        with _F0_CACHE_LOCK:
            _F0_CACHE[cache_key] = (res_f0.copy(), res_voiced.copy())
            if len(_F0_CACHE) > _F0_CACHE_MAX_SIZE:
                _F0_CACHE.pop(next(iter(_F0_CACHE)))
        return res_f0, res_voiced

    # Centered framing matching librosa.pyin frame grid
    half_frame = ds_frame // 2
    n_ds_frames = 1 + mono_ds.size // ds_hop
    pad_right = max(
        half_frame, (n_ds_frames - 1) * ds_hop + ds_frame - half_frame - mono_ds.size
    )
    x_pad = np.pad(mono_ds.astype(np.float64), (half_frame, pad_right), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(x_pad, ds_frame)[::ds_hop][
        :n_ds_frames
    ]
    actual_ds_frames = frames.shape[0]

    # Batched FFT YIN difference function d(tau) = E0 + E(tau) - 2 * R(tau)
    nfft_yin = 1 << math.ceil(math.log2(ds_frame + w_len))
    diff_mat = np.empty((actual_ds_frames, max_tau + 1), dtype=np.float64)
    frame_rms = np.empty(actual_ds_frames, dtype=np.float64)
    chunk_sz = 128
    for c0 in range(0, actual_ds_frames, chunk_sz):
        c1 = min(actual_ds_frames, c0 + chunk_sz)
        blk = np.ascontiguousarray(frames[c0:c1], dtype=np.float64)
        blk_w = blk[:, :w_len]
        sq = blk * blk
        csum = np.empty((c1 - c0, ds_frame + 1), dtype=np.float64)
        csum[:, 0] = 0.0
        np.cumsum(sq, axis=1, out=csum[:, 1:])
        e0 = csum[:, w_len : w_len + 1]
        frame_rms[c0:c1] = np.sqrt(np.maximum(e0[:, 0] / float(w_len), 0.0))
        # Energy of shifted windows [tau : tau + w_len] for tau in 0..max_tau
        e_tau = csum[:, w_len : w_len + max_tau + 1] - csum[:, : max_tau + 1]
        f_full = sp_fft.rfft(blk, n=nfft_yin, axis=1)
        f_w = sp_fft.rfft(blk_w, n=nfft_yin, axis=1)
        acf = sp_fft.irfft(f_full * np.conj(f_w), n=nfft_yin, axis=1)[:, : max_tau + 1]
        diff_mat[c0:c1] = np.maximum(e0 + e_tau - 2.0 * acf, 0.0)

    peak_rms = float(np.max(frame_rms)) if frame_rms.size > 0 else 0.0
    rms_thresh = max(1e-5, peak_rms * 0.01)  # -40 dB relative silence gate

    bins_per_semitone = 4.0  # 0.25-semitone resolution
    n_pitch = max(
        2, math.ceil(12.0 * math.log2(max_f / eff_fmin) * bins_per_semitone) + 1
    )

    viterbi_kernel = _get_jit_kernel(_yin_cmnd_and_viterbi_kernel)
    f0_ds, voiced_raw = viterbi_kernel(
        diff_mat,
        frame_rms,
        float(rms_thresh),
        int(min_tau),
        int(max_tau),
        float(analysis_sr),
        float(eff_fmin),
        int(n_pitch),
        float(bins_per_semitone),
    )
    f0_ds = np.asarray(f0_ds, dtype=np.float64)
    voiced_raw = np.asarray(voiced_raw, dtype=bool) & np.isfinite(f0_ds) & (f0_ds > 0.0)

    if f0_ds.size == 0 or not np.any(voiced_raw):
        res_f0 = np.zeros(n_frames, dtype=np.float64)
        res_voiced = np.zeros(n_frames, dtype=bool)
        with _F0_CACHE_LOCK:
            _F0_CACHE[cache_key] = (res_f0.copy(), res_voiced.copy())
            if len(_F0_CACHE) > _F0_CACHE_MAX_SIZE:
                _F0_CACHE.pop(next(iter(_F0_CACHE)))
        return res_f0, res_voiced

    f0_ds = _refine_f0_yin_parabolic(
        mono_ds,
        f0_ds,
        voiced_raw,
        analysis_sr=analysis_sr,
        ds_frame=ds_frame,
        ds_hop=ds_hop,
        eff_fmin=eff_fmin,
        eff_fmax=eff_fmax,
    )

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
    with _F0_CACHE_LOCK:
        _F0_CACHE[cache_key] = (f0_aligned.copy(), voiced.copy())
        if len(_F0_CACHE) > _F0_CACHE_MAX_SIZE:
            _F0_CACHE.pop(next(iter(_F0_CACHE)))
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
    out_buf: np.ndarray,
    n_fft: int,
    hop_length: int,
    lobe_radius: int,
    suppress_sidelobes: bool,
    formant_ratio: float,
    normalize_energy: bool,
) -> np.ndarray:
    """JIT-compiled frame-major ``(n_frames, n_bins)`` float32 loop with float64 phase accumulators."""
    n_frames = stft_re.shape[0]
    n_bins = stft_re.shape[1]
    if n_frames == 0:
        return out_buf

    prev_phase = np.empty(n_bins, dtype=np.float64)
    next_phase = np.empty(n_bins, dtype=np.float64)
    for k in range(n_bins):
        prev_phase[k] = float(in_zp_phase_all[0, k])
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
    c_zero = np.complex64(0.0 + 0.0j)

    for t in range(n_frames):
        r = float(ratios[t])
        if (not active[t]) or abs(r - 1.0) < 1e-4:
            for k in range(n_bins):
                out_buf[t, k] = np.complex64(
                    complex(float(stft_re[t, k]), float(stft_im[t, k]))
                )
                prev_phase[k] = float(in_zp_phase_all[t, k])
            prev_was_shifted = False
            continue

        max_mag = 0.0
        for k in range(n_bins):
            mv = float(mags[t, k])
            max_mag = max(max_mag, mv)
        if max_mag <= 1e-12:
            for k in range(n_bins):
                out_buf[t, k] = c_zero
                prev_phase[k] = 0.0
            prev_was_shifted = False
            continue

        peak_thresh = max_mag * 1e-4
        n_peaks = 0
        for k in range(2, n_bins - 2):
            c = float(mags[t, k])
            if (
                c > peak_thresh
                and c >= float(mags[t, k - 1])
                and c > float(mags[t, k + 1])
                and c >= float(mags[t, k - 2])
                and c > float(mags[t, k + 2])
            ):
                if suppress_sidelobes:
                    lo = k - 3 if k >= 3 else 0
                    hi = k + 3 if k + 3 < n_bins else n_bins - 1
                    local_max = c
                    for j in range(lo, hi + 1):
                        mj = float(mags[t, j])
                        local_max = max(local_max, mj)
                    if c < 0.05 * local_max:
                        continue
                peaks_buf[n_peaks] = k
                n_peaks += 1

        if n_peaks == 0:
            for k in range(n_bins):
                out_buf[t, k] = np.complex64(
                    complex(float(stft_re[t, k]), float(stft_im[t, k]))
                )
                prev_phase[k] = float(in_zp_phase_all[t, k])
            prev_was_shifted = False
            continue

        for k in range(n_bins):
            frame_re[k] = 0.0
            frame_im[k] = 0.0
            next_phase[k] = prev_phase[k]

        for idx in range(n_peaks):
            p = peaks_buf[idx]
            p_f = float(p)
            k_src_f = float(inst_omega_all[t, p]) * bin_scale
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
                phi_raw = float(in_zp_phase_all[t, p])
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
            amp_p = float(mags[t, p]) / w_p

            # Linear interpolation of cepstral log-envelope at k_src_f and env_lookup
            ks_c = k_src_f
            if ks_c < 0.0:
                ks_c = 0.0
            elif ks_c > max_bin_f:
                ks_c = max_bin_f
            i0 = int(ks_c)
            i1 = i0 + 1 if i0 + 1 < n_bins else n_bins - 1
            fr = ks_c - float(i0)
            es0 = float(env_smooth[t, i0])
            env_src = es0 + fr * (float(env_smooth[t, i1]) - es0)

            env_lookup = k_dst_f / formant_ratio if formant_ratio != 1.0 else k_dst_f
            if env_lookup < 0.0:
                env_lookup = 0.0
            elif env_lookup > max_bin_f:
                env_lookup = max_bin_f
            j0 = int(env_lookup)
            j1 = j0 + 1 if j0 + 1 < n_bins else n_bins - 1
            fr2 = env_lookup - float(j0)
            ed0 = float(env_smooth[t, j0])
            env_dst = ed0 + fr2 * (float(env_smooth[t, j1]) - ed0)

            de = env_dst - env_src
            if de < -3.5:
                de = -3.5
            elif de > 3.5:
                de = 3.5
            scale = amp_p * math.exp(de)
            sc_re = scale * c_phi
            sc_im = scale * s_phi

            u0 = float(p_dst) - k_dst_f
            sin_u0 = math.sin(pi * u0)
            for dk in range(-lobe_radius, lobe_radius + 1):
                dst_k = p_dst + dk
                if 1 <= dst_k <= n_bins - 2:
                    u = u0 + float(dk)
                    au = -u if u < 0.0 else u
                    if abs(au - 1.0) < 1e-6:
                        lv = 0.5
                    elif au < 1e-12:
                        lv = 1.0
                    else:
                        sign_dk = 1.0 if (dk & 1) == 0 else -1.0
                        lv = (sign_dk * sin_u0) / (pi * u * (1.0 - u * u))
                    frame_re[dst_k] += lv * sc_re
                    frame_im[dst_k] += lv * sc_im

            for off in range(-2, 3):
                pb = p_dst + off
                if 1 <= pb < n_bins - 1:
                    next_phase[pb] = phi_dst

        e_gain = 1.0
        if normalize_energy:
            in_e = 0.0
            out_e = 0.0
            for k in range(1, n_bins - 1):
                mv = float(mags[t, k])
                in_e += mv * mv
                out_e += frame_re[k] * frame_re[k] + frame_im[k] * frame_im[k]
            if in_e > 1e-24 and out_e > 1e-24:
                g = math.sqrt(in_e / out_e)
                if g < 0.25:
                    g = 0.25
                elif g > 8.0:
                    g = 8.0
                e_gain = g

        for k in range(n_bins):
            zs = float(zp_sign[k]) * e_gain
            out_buf[t, k] = np.complex64(complex(frame_re[k] * zs, frame_im[k] * zs))
            prev_phase[k] = next_phase[k]
        prev_was_shifted = True

    return out_buf


def _synthesize_shifted_peaks_frames(
    stft_re: np.ndarray,
    stft_im: np.ndarray,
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
    normalize_energy: bool = False,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Run peak-shifted STFT synthesis on frame-major ``(n_frames, n_bins)`` float32 arrays."""
    n_frames, n_bins = stft_re.shape
    if out_buf is None or out_buf.shape != (n_frames, n_bins):
        out_stft = np.empty((n_frames, n_bins), dtype=np.complex64)
    else:
        out_stft = out_buf

    kernel = _get_jit_kernel(_synthesize_shifted_peaks_frames_kernel)
    if kernel is not _synthesize_shifted_peaks_frames_kernel:
        return kernel(
            stft_re,
            stft_im,
            mags,
            in_zp_phase_all,
            inst_omega_all,
            env_smooth,
            zp_sign,
            np.ascontiguousarray(ratios, dtype=np.float64),
            np.ascontiguousarray(active, dtype=np.bool_),
            out_stft,
            int(n_fft),
            int(hop_length),
            int(lobe_radius),
            bool(suppress_sidelobes),
            float(formant_ratio),
            bool(normalize_energy),
        )

    out_stft.fill(np.complex64(0.0 + 0.0j))
    if n_frames == 0:
        return out_stft

    prev_out_zp_phase = in_zp_phase_all[0].astype(np.float64, copy=True)
    prev_was_shifted = False

    for t in range(n_frames):
        in_mag = mags[t]
        in_zp_phase = in_zp_phase_all[t]

        r = float(ratios[t])
        if (not bool(active[t])) or abs(r - 1.0) < 1e-4:
            out_stft[t] = stft_re[t] + np.complex64(1j) * stft_im[t]
            prev_out_zp_phase = in_zp_phase.astype(np.float64, copy=True)
            prev_was_shifted = False
            continue

        max_mag = float(np.max(in_mag))
        if max_mag <= 1e-12:
            out_stft[t] = np.complex64(0.0 + 0.0j)
            prev_out_zp_phase = np.zeros(n_bins, dtype=np.float64)
            prev_was_shifted = False
            continue

        out_zp, next_out_zp_phase = _synthesize_shifted_peaks_frame(
            in_mag=in_mag.astype(np.float64, copy=False),
            in_zp_phase=in_zp_phase.astype(np.float64, copy=False),
            inst_omega=inst_omega_all[t].astype(np.float64, copy=False),
            env_log=env_smooth[t].astype(np.float64, copy=False),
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
            normalize_energy=normalize_energy,
        )
        if out_zp is None:
            out_stft[t] = stft_re[t] + np.complex64(1j) * stft_im[t]
            prev_out_zp_phase = in_zp_phase.astype(np.float64, copy=True)
            prev_was_shifted = False
            continue

        out_stft[t] = (out_zp * zp_sign).astype(np.complex64, copy=False)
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
    crossfade_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shift voiced STFT frames with identity phase locking, cepstral formant preservation, and V/UV crossfades."""
    ch_f32 = np.asarray(ch_data, dtype=np.float32)
    n = ch_f32.size
    stft_3d, _ = stft_f32(
        ch_f32[np.newaxis, :],
        n_fft=n_fft,
        hop=hop_length,
        scipy_scaling=True,
    )
    stft_fm = stft_3d[0]  # (n_frames, n_bins) complex64
    n_frames, n_bins = stft_fm.shape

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
    omega_nom = (2.0 * np.pi * bin_indices / float(n_fft)).astype(np.float32)
    expected_adv = (omega_nom * np.float32(hop_length)).astype(np.float32)
    # Zero-phase window centering factor (-1)^k converts causal Hann STFT lobes to constant phase.
    zp_sign = np.where((np.arange(n_bins) & 1) == 0, np.float32(1.0), np.float32(-1.0))
    lifter = _cepstral_lifter(n_fft, cepstral_order)

    # Frame-major C-contiguous (n_frames, n_bins) float32 views (no transpose needed)
    stft_re = np.ascontiguousarray(stft_fm.real, dtype=np.float32)
    stft_im = np.ascontiguousarray(stft_fm.imag, dtype=np.float32)
    mags = np.abs(stft_fm).astype(np.float32, copy=False)
    in_phases = np.angle(stft_fm).astype(np.float32, copy=False)
    del stft_3d, stft_fm

    # Precompute relative-floored cepstral envelopes with a zero-Nyquist 5-frame temporal
    # smoother so inter-harmonic valley flicker does not modulate harmonic amplitudes.
    frame_peaks = np.maximum(np.max(mags, axis=1, keepdims=True), np.float32(1e-12))
    log_mags = np.log(np.maximum(mags, frame_peaks * np.float32(1e-4)))
    env_logs = _cepstral_envelope(log_mags, lifter, n_fft, axis=1)
    del log_mags
    if n_frames >= 2:
        t_kernel = np.array([0.125, 0.25, 0.25, 0.25, 0.125], dtype=np.float32)
        padded_env = np.pad(env_logs, ((2, 2), (0, 0)), mode="edge")
        env_smooth = np.ascontiguousarray(
            t_kernel[0] * padded_env[:-4]
            + t_kernel[1] * padded_env[1:-3]
            + t_kernel[2] * padded_env[2:-2]
            + t_kernel[3] * padded_env[3:-1]
            + t_kernel[4] * padded_env[4:],
            dtype=np.float32,
        )
        del padded_env, env_logs
    else:
        env_smooth = np.ascontiguousarray(env_logs, dtype=np.float32)

    inst_omega_all = np.empty((n_frames, n_bins), dtype=np.float32)
    inst_omega_all[0] = omega_nom
    if n_frames > 1:
        two_pi_f32 = np.float32(2.0 * np.pi)
        inv_two_pi_f32 = np.float32(1.0 / (2.0 * np.pi))
        inv_hop_f32 = np.float32(1.0 / float(hop_length))
        dphi = in_phases[1:] - in_phases[:-1] - expected_adv[np.newaxis, :]
        dphi -= two_pi_f32 * np.round(dphi * inv_two_pi_f32)
        inst_omega_all[1:] = omega_nom[np.newaxis, :] + dphi * inv_hop_f32
        del dphi
    in_zp_phase_all = _zero_phase_from_angles(in_phases, axis=1)
    del in_phases

    out_stft = _synthesize_shifted_peaks_frames(
        stft_re,
        stft_im,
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

    recon = istft_f32(
        out_stft[np.newaxis, :, :], n, n_fft, hop_length, scipy_scaling=True
    )[0]

    # Smoothly crossfade between shifted wet signal and dry bypass at voiced/unvoiced boundaries.
    if crossfade_mask is not None and crossfade_mask.size == n:
        v_blend = crossfade_mask.astype(np.float32, copy=False)
    else:
        v_blend = _voiced_crossfade_mask(
            voiced, n, hop_length, crossfade_ms=8.0
        ).astype(np.float32, copy=False)
    return ch_f32 * (np.float32(1.0) - v_blend) + recon * v_blend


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

    dry = buf.data.astype(np.float32, copy=False)
    mono = np.float32(0.5) * (dry[0] + dry[1])
    if float(np.sqrt(np.mean(mono * mono, dtype=np.float64))) <= 1e-6:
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

    # Vectorized per-frame target semitone shifts for voiced frames.
    raw_shifts = np.zeros(n_frames, dtype=np.float64)
    v_idx = np.flatnonzero(voiced)
    if v_idx.size > 0:
        midi_v = 69.0 + 12.0 * np.log2(f0[v_idx] / 440.0)
        allowed_sorted = np.array(sorted(allowed_pcs), dtype=np.float64)
        scale_grid = (
            np.arange(-2, 13, dtype=np.float64)[:, np.newaxis] * 12.0
            + allowed_sorted[np.newaxis, :]
        ).ravel()
        pos = np.searchsorted(scale_grid, midi_v)
        hi_i = np.minimum(pos, scale_grid.size - 1)
        lo_i = np.maximum(pos - 1, 0)
        d_lo = np.abs(midi_v - scale_grid[lo_i])
        d_hi = np.abs(scale_grid[hi_i] - midi_v)
        target_v = np.where(d_lo <= d_hi, scale_grid[lo_i], scale_grid[hi_i])
        delta_v = target_v - midi_v
        if hum > 0.0:
            deadzone = 0.15 * hum
            abs_d = np.abs(delta_v)
            delta_v = np.where(
                abs_d <= deadzone,
                0.0,
                np.sign(delta_v) * (abs_d - deadzone) * (1.0 - 0.35 * hum),
            )
        raw_shifts[v_idx] = delta_v * speed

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

    # Compute voiced/unvoiced crossfade mask once in float32 and reuse across stereo channels.
    shared_xfade = _voiced_crossfade_mask(
        voiced, n, hop_length, crossfade_ms=8.0
    ).astype(np.float32, copy=False)

    if np.allclose(dry[0], dry[1], rtol=0.0, atol=1e-6):
        wet_l = _phase_vocoder_frame_shift(
            dry[0],
            ratios,
            voiced,
            n_fft=n_fft,
            hop_length=hop_length,
            crossfade_mask=shared_xfade,
        )
        wet_r = wet_l
    elif n >= 4096:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_l = pool.submit(
                _phase_vocoder_frame_shift,
                dry[0],
                ratios,
                voiced,
                n_fft=n_fft,
                hop_length=hop_length,
                crossfade_mask=shared_xfade,
            )
            f_r = pool.submit(
                _phase_vocoder_frame_shift,
                dry[1],
                ratios,
                voiced,
                n_fft=n_fft,
                hop_length=hop_length,
                crossfade_mask=shared_xfade,
            )
            wet_l = f_l.result()
            wet_r = f_r.result()
    else:
        wet_l = _phase_vocoder_frame_shift(
            dry[0],
            ratios,
            voiced,
            n_fft=n_fft,
            hop_length=hop_length,
            crossfade_mask=shared_xfade,
        )
        wet_r = _phase_vocoder_frame_shift(
            dry[1],
            ratios,
            voiced,
            n_fft=n_fft,
            hop_length=hop_length,
            crossfade_mask=shared_xfade,
        )
    wet = np.vstack([wet_l, wet_r])

    m32 = np.float32(m)
    return _soft_ceiling(dry * (np.float32(1.0) - m32) + wet * m32)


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
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    m = float(np.clip(mix, 0.0, 1.0))
    semi = float(np.clip(semitones, -12.0, 12.0))
    if m <= 0.0 or abs(semi) < 1e-4:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    fft_size = max(256, int(n_fft))
    hop = max(64, min(fft_size // 2, int(hop_length)))

    dry = buf.data.astype(np.float32, copy=False)
    if float(np.sqrt(np.mean(dry * dry, dtype=np.float64))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Pad very short buffers to at least one full FFT window.
    padded = np.pad(dry, ((0, 0), (0, max(0, fft_size - n)))) if n < fft_size else dry

    nfft = 2 * fft_size
    lifter_f32 = _cepstral_lifter(nfft, cepstral_order).astype(np.float32)

    ratio = 2.0 ** (semi / 12.0)
    n_bins = nfft // 2 + 1
    dst_bins = np.arange(n_bins, dtype=np.float64)
    src_bins = dst_bins / ratio
    # Clamp source bin coordinates into valid range; attenuate extrapolated top gently.
    src_clamped = np.clip(src_bins, 0.0, float(n_bins - 1))
    out_of_range = src_bins > float(n_bins - 1)
    idx0 = np.floor(src_clamped).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_bins - 1)
    frac = (src_clamped - idx0).astype(np.float32)[np.newaxis, np.newaxis, :]
    one_minus_frac = np.float32(1.0) - frac
    if np.any(out_of_range):
        excess_rolloff: np.ndarray | None = np.minimum(
            np.float32(6.0),
            np.maximum(0.0, src_bins[out_of_range] - float(n_bins - 1)).astype(
                np.float32
            )[np.newaxis, np.newaxis, :]
            * np.float32(0.025),
        )
    else:
        excess_rolloff = None

    from vibewhl.core.dsp import (
        cepstral_lifter_f32,
        condition_stft_mask,
        process_stft_chunks_f32,
    )

    def _formant_chunk(
        spec_chunk: np.ndarray,
        _start_frame: int,
        _n_frames: int,
        _fft: int,
        _h: int,
    ) -> np.ndarray:
        log_mag = np.abs(spec_chunk)
        np.maximum(log_mag, np.float32(1e-7), out=log_mag)
        np.log(log_mag, out=log_mag)

        # Extract smooth spectral envelope via real cepstrum along frequency axis (-1)
        env_log = cepstral_lifter_f32(log_mag, lifter_f32, n=nfft)
        del log_mag

        # Vectorized linear interpolation of spectral envelope along frequency axis
        warped_env = one_minus_frac * env_log[..., idx0] + frac * env_log[..., idx1]
        if excess_rolloff is not None:
            # Gentle roll-off for frequencies mapped above Nyquist when shifting down
            warped_env[..., out_of_range] -= excess_rolloff

        # Apply time-limited warped cepstral gain directly in complex64
        warped_env -= env_log
        del env_log
        np.clip(warped_env, np.float32(-3.5), np.float32(3.5), out=warped_env)
        np.exp(warped_env, out=warped_env)
        gain_mask = condition_stft_mask(
            warped_env, max_ir_half_len=fft_size // 2, n_fft=nfft
        )
        del warped_env
        spec_chunk *= gain_mask
        return spec_chunk

    wet_padded = process_stft_chunks_f32(
        padded,
        _formant_chunk,
        n_fft=fft_size,
        hop=hop,
        chunk_frames=128,
        zero_pad=2,
        scipy_scaling=True,
        clamp_fft=False,
        clamp_hop=False,
    )
    wet = wet_padded[:, :n]
    return _soft_ceiling(dry * np.float32(1.0 - m) + wet * np.float32(m))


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
    steps_int = int(scale_steps)
    if steps_int > 0:
        deg_offset = steps_int - 1
    elif steps_int < 0:
        deg_offset = steps_int + 1
    else:
        deg_offset = 0
    total_deg = best_idx + deg_offset
    target_oct = best_oct + (total_deg // n_deg)
    target_deg = total_deg % n_deg
    target_midi = float(target_oct * 12 + root_pc + scale_intervals[target_deg])
    return float(np.clip(target_midi - midi_val, -24.0, 24.0))


def _synthesize_harmonizer_voice(
    stft_re: np.ndarray,
    stft_im: np.ndarray,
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
    in_zp_phase_all: np.ndarray,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize one pitch-shifted + formant-shifted voice from a shared STFT/cepstral analysis."""
    formant_ratio = 2.0 ** (float(np.clip(formant_shift_st, -12.0, 12.0)) / 12.0)

    out_stft = _synthesize_shifted_peaks_frames(
        stft_re,
        stft_im,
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
        normalize_energy=True,
        out_buf=out_buf,
    )

    return istft_f32(
        out_stft[np.newaxis, :, :], n_samples, n_fft, hop_length, scipy_scaling=True
    )[0]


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
    dry = buf.data.astype(np.float32, copy=False)
    mono = np.float32(0.5) * (dry[0] + dry[1])
    if n < n_fft or float(np.sqrt(np.mean(mono * mono, dtype=np.float64))) <= 1e-6:
        return AudioBuffer(buf.data.copy())

    # Single-pass shared STFT + cepstral envelope + instantaneous frequency analysis (frame-major float32)
    stft_3d, _ = stft_f32(
        mono[np.newaxis, :],
        n_fft=n_fft,
        hop=hop_length,
        scipy_scaling=True,
    )
    stft_fm = stft_3d[0]  # (n_frames, n_bins) complex64
    n_frames, n_bins = stft_fm.shape
    bin_indices = np.arange(n_bins, dtype=np.float64)
    omega_nom = (2.0 * np.pi * bin_indices / float(n_fft)).astype(np.float32)
    expected_adv = (omega_nom * np.float32(hop_length)).astype(np.float32)
    zp_sign = np.where((np.arange(n_bins) & 1) == 0, np.float32(1.0), np.float32(-1.0))

    stft_re = np.ascontiguousarray(stft_fm.real, dtype=np.float32)
    stft_im = np.ascontiguousarray(stft_fm.imag, dtype=np.float32)
    mags = np.abs(stft_fm).astype(np.float32, copy=False)
    phases = np.angle(stft_fm).astype(np.float32, copy=False)
    del stft_3d, stft_fm

    frame_peaks = np.maximum(np.max(mags, axis=1, keepdims=True), np.float32(1e-12))
    log_mags = np.log(np.maximum(mags, frame_peaks * np.float32(1e-4)))
    lifter = _cepstral_lifter(n_fft, _DEFAULT_CEPSTRAL_ORDER)
    env_smooth = np.ascontiguousarray(
        _cepstral_envelope(log_mags, lifter, n_fft, axis=1), dtype=np.float32
    )
    del log_mags

    in_zp_phase_all = _zero_phase_from_angles(phases, axis=1)
    inst_omega_all = np.empty((n_frames, n_bins), dtype=np.float32)
    inst_omega_all[0] = omega_nom
    if n_frames > 1:
        two_pi_f32 = np.float32(2.0 * np.pi)
        inv_two_pi_f32 = np.float32(1.0 / (2.0 * np.pi))
        inv_hop_f32 = np.float32(1.0 / float(hop_length))
        dphi = phases[1:] - phases[:-1] - expected_adv[np.newaxis, :]
        dphi -= two_pi_f32 * np.round(dphi * inv_two_pi_f32)
        inst_omega_all[1:] = omega_nom[np.newaxis, :] + dphi * inv_hop_f32
        del dphi
    del phases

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
    wet = np.zeros((2, n), dtype=np.float32)
    out_buf = np.empty((n_frames, n_bins), dtype=np.complex64)

    diatonic_grid: np.ndarray | None = None
    diatonic_v_idx: np.ndarray | None = None
    diatonic_nearest_idx: np.ndarray | None = None
    if mode_norm == "diatonic":
        iv_arr = np.asarray(scale_intervals, dtype=np.float64)
        diatonic_grid = (
            np.arange(-4, 15, dtype=np.float64)[:, np.newaxis] * 12.0
            + float(root_pc)
            + iv_arr[np.newaxis, :]
        ).ravel()
        diatonic_v_idx = np.flatnonzero(voiced)
        if diatonic_v_idx.size > 0:
            mv = midi_frames[diatonic_v_idx]
            pos = np.searchsorted(diatonic_grid, mv)
            hi_i = np.minimum(pos, diatonic_grid.size - 1)
            lo_i = np.maximum(pos - 1, 0)
            diatonic_nearest_idx = np.where(
                np.abs(mv - diatonic_grid[lo_i]) <= np.abs(diatonic_grid[hi_i] - mv),
                lo_i,
                hi_i,
            )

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
            if step_int > 0:
                deg_offset = step_int - 1
            elif step_int < 0:
                deg_offset = step_int + 1
            else:
                deg_offset = 0
            shifts = np.zeros(n_frames, dtype=np.float64)
            if (
                diatonic_grid is not None
                and diatonic_v_idx is not None
                and diatonic_nearest_idx is not None
                and diatonic_v_idx.size > 0
            ):
                tgt_idx = np.clip(
                    diatonic_nearest_idx + deg_offset, 0, diatonic_grid.size - 1
                )
                raw_st = np.clip(
                    diatonic_grid[tgt_idx] - midi_frames[diatonic_v_idx], -24.0, 24.0
                )
                shifts[diatonic_v_idx] = raw_st + detune_st
        else:
            clamped_st = float(np.clip(v_val + detune_st, -24.0, 24.0))
            shifts = np.full(n_frames, clamped_st, dtype=np.float64)
        shifts = np.clip(shifts, -24.0, 24.0)
        ratios = np.where(voiced, 2.0 ** (shifts / 12.0), 1.0)
        sig = _synthesize_harmonizer_voice(
            stft_re,
            stft_im,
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
            in_zp_phase_all=in_zp_phase_all,
            out_buf=out_buf,
        )
        # Optional humanize micro-delay
        if hum_ms > 0.0:
            delay_samps = round(float(rng.uniform(0.0, hum_ms)) * 1e-3 * SAMPLE_RATE)
            if 0 < delay_samps < n:
                sig = np.concatenate(
                    [np.zeros(delay_samps, dtype=np.float32), sig[:-delay_samps]]
                )
        gain_lin = 10.0 ** (gain_db_v / 20.0)
        angle = (pan_v + 1.0) * (math.pi * 0.25)
        wet[0] += sig * np.float32(gain_lin * math.cos(angle))
        wet[1] += sig * np.float32(gain_lin * math.sin(angle))

    return _soft_ceiling(dry * np.float32(1.0 - m) + wet * np.float32(m))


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
    dry = buf.data.astype(np.float32, copy=False)
    mono = np.float32(0.5) * (dry[0] + dry[1])

    # Optional formant offset applied once to wet source
    if abs(float(formant_offset)) > 1e-3 and n >= 256:
        fmt_buf = formant_shift(
            AudioBuffer(np.vstack([mono, mono])),
            semitones=float(np.clip(formant_offset, -12.0, 12.0)),
            mix=1.0,
        )
        wet_src = np.float32(0.5) * (fmt_buf.data[0] + fmt_buf.data[1])
        del fmt_buf
    else:
        wet_src = mono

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
    wet = np.zeros((2, n), dtype=np.float32)
    norm_gain = 1.0 / math.sqrt(float(n_voices))

    # Process modulated fractional delays in bounded blocks to keep peak memory low
    block_size = 65536
    for dm, pan_v, ph, rm in zip(delay_mults, pans, phases, rate_mults, strict=True):
        f_v = rate * rm
        base_delay_samps = np.clip(d_ms * dm, 5.0, 45.0) * 1e-3 * SAMPLE_RATE
        mod_amp_samps = min(
            base_delay_samps * 0.45,
            (det_ratio / max(1e-4, 2.0 * math.pi * f_v)) * SAMPLE_RATE,
        )
        angle = (pan_v + 1.0) * (math.pi * 0.25)
        gain_l = np.float32(norm_gain * math.cos(angle))
        gain_r = np.float32(norm_gain * math.sin(angle))
        omega = 2.0 * math.pi * f_v / float(SAMPLE_RATE)

        for b0 in range(0, n, block_size):
            b1 = min(n, b0 + block_size)
            idx_b = np.arange(b0, b1, dtype=np.float64)
            d_samps = base_delay_samps + mod_amp_samps * np.sin(omega * idx_b + ph)
            pos = idx_b - d_samps
            i0 = np.floor(pos).astype(np.int64)
            frac = (pos - i0).astype(np.float32)
            v0 = np.where(
                (i0 >= 0) & (i0 < n), wet_src[np.clip(i0, 0, n - 1)], np.float32(0.0)
            )
            v1 = np.where(
                (i0 + 1 >= 0) & (i0 + 1 < n),
                wet_src[np.clip(i0 + 1, 0, n - 1)],
                np.float32(0.0),
            )
            voice_sig = (np.float32(1.0) - frac) * v0 + frac * v1
            wet[0, b0:b1] += voice_sig * gain_l
            wet[1, b0:b1] += voice_sig * gain_r

    # Wet HP/LP filtering
    hp = float(np.clip(wet_hp_hz, 20.0, 4000.0))
    lp = float(np.clip(wet_lp_hz, max(hp * 1.5, 500.0), SAMPLE_RATE * 0.45))
    sos_hp = signal.butter(2, hp, btype="highpass", fs=SAMPLE_RATE, output="sos")
    sos_lp = signal.butter(2, lp, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    wet = signal.sosfilt(sos_hp, wet, axis=1).astype(np.float32, copy=False)
    wet = signal.sosfilt(sos_lp, wet, axis=1).astype(np.float32, copy=False)

    return _soft_ceiling(dry * np.float32(1.0 - m) + wet * np.float32(m))
