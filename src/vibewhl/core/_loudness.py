"""Shared ITU-R BS.1770 integrated LUFS and 8x soxr VHQ true-peak helpers.

Leaf module in Layer 1 (`vibewhl.core`) so both ``buffer.py`` and ``dsp.py`` can
share the exact same loudness and true-peak measurement code without circular imports.
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import soxr

from vibewhl.core._denormal import ANTI_DENORMAL_OFFSET, prepare_loudness_frames
from vibewhl.core.errors import ParameterValidationError

_DEFAULT_SAMPLE_RATE = 48000
NormalizeMode = Literal["peak", "lufs", "rms", "true_peak"]
_VALID_NORMALIZE_MODES: tuple[str, ...] = ("peak", "lufs", "rms", "true_peak")


@lru_cache(maxsize=16)
def _bs1770_deman_sos(sample_rate: int) -> np.ndarray:
    """Return exact ITU-R BS.1770-4 DeMan K-weighting 2-section SOS matrix."""
    sr = float(sample_rate)
    # Stage 1: high_shelf_DeMan (G=3.99984385397, Q=0.7071752369554193, fc=1681.9744509555319)
    k1 = float(np.tan(np.pi * 1681.9744509555319 / sr))
    vh = float(np.power(10.0, 3.99984385397 / 20.0))
    vb = float(np.power(vh, 0.499666774155))
    q1 = 0.7071752369554193
    a0_1 = 1.0 + k1 / q1 + k1 * k1
    s1 = [
        (vh + vb * k1 / q1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q1 + k1 * k1) / a0_1,
        1.0,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q1 + k1 * k1) / a0_1,
    ]
    # Stage 2: high_pass_DeMan (Q=0.5003270373253953, fc=38.13547087613982)
    k2 = float(np.tan(np.pi * 38.13547087613982 / sr))
    q2 = 0.5003270373253953
    a0_2 = 1.0 + k2 / q2 + k2 * k2
    s2 = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q2 + k2 * k2) / a0_2,
    ]
    return np.array([s1, s2], dtype=np.float64)


def _bs1770_integrated_loudness_2d(data: np.ndarray, sample_rate: int) -> float:
    """Vectorized ITU-R BS.1770-4 DeMan integrated loudness on canonical `(C, N)` arrays."""
    from scipy import signal

    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_ch, n_orig = arr.shape
    sr_int = int(sample_rate)
    min_frames = max(19200, int(np.ceil(0.4 * sr_int)))
    n = max(n_orig, min_frames)

    t_g = 0.4
    step = 0.25
    sr = float(sr_int)
    t_sec = n / sr
    num_blocks = int(np.round((t_sec - t_g) / (t_g * step))) + 1
    if num_blocks <= 0:
        return float("-inf")

    sos = _bs1770_deman_sos(sr_int)
    inv_block = 1.0 / (t_g * sr)

    if sr_int % 10 == 0:
        hop = sr_int // 10
        full_hops = n // hop
        rem = n - full_hops * hop
        needed_hops = num_blocks + 3
        total_hops = min(needed_hops, full_hops + (1 if rem > 0 else 0))
        hop_energy = np.zeros((n_ch, needed_hops), dtype=np.float64)
        zi = np.zeros((sos.shape[0], n_ch, 2), dtype=np.float64)

        chunk_hops = max(1, 65536 // hop)
        h_idx = 0
        while h_idx < full_hops and h_idx < total_hops:
            m_hops = min(chunk_hops, full_hops - h_idx, total_hops - h_idx)
            s0 = h_idx * hop
            s1 = s0 + m_hops * hop
            if s1 <= n_orig:
                chunk = np.asarray(arr[:, s0:s1], dtype=np.float64)
                chunk += ANTI_DENORMAL_OFFSET
            else:
                chunk = np.full((n_ch, s1 - s0), ANTI_DENORMAL_OFFSET, dtype=np.float64)
                if s0 < n_orig:
                    chunk[:, : n_orig - s0] += arr[:, s0:n_orig]
            filt, zi = signal.sosfilt(sos, chunk, axis=1, zi=zi)
            hops_view = filt.reshape(n_ch, m_hops, hop)
            hop_energy[:, h_idx : h_idx + m_hops] = np.einsum(
                "chi,chi->ch", hops_view, hops_view
            )
            h_idx += m_hops

        if rem > 0 and full_hops < needed_hops:
            s0 = full_hops * hop
            if n <= n_orig:
                tail = np.asarray(arr[:, s0:n], dtype=np.float64)
                tail += ANTI_DENORMAL_OFFSET
            else:
                tail = np.full((n_ch, rem), ANTI_DENORMAL_OFFSET, dtype=np.float64)
                if s0 < n_orig:
                    tail[:, : n_orig - s0] += arr[:, s0:n_orig]
            filt_tail, _ = signal.sosfilt(sos, tail, axis=1, zi=zi)
            hop_energy[:, full_hops] = np.einsum("ci,ci->c", filt_tail, filt_tail)

        z = (
            hop_energy[:, :num_blocks]
            + hop_energy[:, 1 : num_blocks + 1]
            + hop_energy[:, 2 : num_blocks + 2]
            + hop_energy[:, 3 : num_blocks + 3]
        ) * inv_block
    else:
        if n_orig < min_frames:
            x64 = np.full((n_ch, min_frames), ANTI_DENORMAL_OFFSET, dtype=np.float64)
            x64[:, :n_orig] += arr
        else:
            x64 = np.asarray(arr, dtype=np.float64) + ANTI_DENORMAL_OFFSET
        filtered = signal.sosfilt(sos, x64, axis=1)
        j = np.arange(num_blocks, dtype=np.float64)
        lo = (t_g * (j * step) * sr).astype(np.intp)
        hi = np.minimum((t_g * (j * step + 1.0) * sr).astype(np.intp), n)
        z = np.empty((n_ch, num_blocks), dtype=np.float64)
        for k in range(num_blocks):
            seg = filtered[:, lo[k] : hi[k]]
            z[:, k] = np.einsum("ci,ci->c", seg, seg) * inv_block

    gains = np.array([1.0, 1.0, 1.0, 1.41, 1.41][:n_ch], dtype=np.float64)[:, None]
    z_weighted = z * gains
    block_sum = np.sum(z_weighted, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        l_j = -0.691 + 10.0 * np.log10(block_sum)

    abs_mask = l_j >= -70.0
    if not np.any(abs_mask):
        return float("-inf")

    z_avg_abs = np.mean(z_weighted[:, abs_mask], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma_r = -0.691 + 10.0 * np.log10(float(np.sum(z_avg_abs))) - 10.0

    rel_mask = (l_j > gamma_r) & (l_j > -70.0)
    if not np.any(rel_mask):
        return float("-inf")

    z_avg_rel = np.mean(z_weighted[:, rel_mask], axis=1)
    total = float(np.sum(z_avg_rel))
    if total <= 0.0:
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(total))


def _extract_stereo_array(buf_or_arr: Any) -> tuple[np.ndarray, int]:
    """Return ``(data_2xN, sample_rate)`` from an ``AudioBuffer`` or raw ndarray."""
    if hasattr(buf_or_arr, "data") and hasattr(buf_or_arr, "sample_rate"):
        return np.asarray(buf_or_arr.data, dtype=np.float32), int(
            buf_or_arr.sample_rate
        )
    arr = np.asarray(buf_or_arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    return arr, _DEFAULT_SAMPLE_RATE


def _to_frames_channels(data: np.ndarray) -> np.ndarray:
    """Convert canonical ``(2, N)`` float32 array to ``(N, 2)`` C-contiguous float32."""
    return np.ascontiguousarray(data.T, dtype=np.float32)


def measure_integrated_lufs_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    meter: Any | None = None,
) -> float:
    """Integrated LUFS (ITU-R BS.1770, DeMan) tolerant of short and sub-gate audio."""
    if data.size == 0 or data.shape[-1] == 0:
        return float("-inf")
    peak = max(float(data.max()), float(-data.min()))
    if peak <= 1e-12:
        return float("-inf")
    if meter is None:
        pyln_mod = sys.modules.get("pyloudnorm")
        if pyln_mod is not None:
            meter_cls = getattr(pyln_mod, "Meter", None)
            il_fn = (
                getattr(meter_cls, "integrated_loudness", None)
                if meter_cls is not None
                else None
            )
            if (
                meter_cls is not None
                and il_fn is not None
                and getattr(il_fn, "__module__", "") != "pyloudnorm.meter"
            ):
                meter = meter_cls(sample_rate)
    if meter is not None:
        frames = prepare_loudness_frames(_to_frames_channels(data))
        val = float(meter.integrated_loudness(frames))
        if np.isfinite(val):
            return val
        scale = 0.5 / peak
        scaled = (data.astype(np.float64) * scale).astype(np.float32)
        s_frames = prepare_loudness_frames(_to_frames_channels(scaled))
        val2 = float(meter.integrated_loudness(s_frames))
        if not np.isfinite(val2):
            return val2
        return val2 - 20.0 * float(np.log10(scale))

    val = _bs1770_integrated_loudness_2d(data, sample_rate)
    if np.isfinite(val):
        return val
    # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
    scale = 0.5 / peak
    scaled = (data.astype(np.float64) * scale).astype(np.float32)
    val2 = _bs1770_integrated_loudness_2d(scaled, sample_rate)
    if not np.isfinite(val2):
        return val2
    return val2 - 20.0 * float(np.log10(scale))


def _bs1770_integrated_loudness_sequence_2d(
    arrays: list[np.ndarray],
    sample_rate: int,
    *,
    scale: float = 1.0,
) -> float:
    """Streaming ITU-R BS.1770-4 DeMan integrated loudness across a sequence of ``(C, N_i)`` arrays."""
    from scipy import signal

    if not arrays:
        return float("-inf")
    n_ch = int(arrays[0].shape[0])
    n_orig = sum(int(a.shape[1]) for a in arrays)
    sr_int = int(sample_rate)
    min_frames = max(19200, int(np.ceil(0.4 * sr_int)))
    n = max(n_orig, min_frames)

    t_g = 0.4
    step = 0.25
    sr = float(sr_int)
    t_sec = n / sr
    num_blocks = int(np.round((t_sec - t_g) / (t_g * step))) + 1
    if num_blocks <= 0:
        return float("-inf")

    if sr_int % 10 != 0:
        concat = np.concatenate(arrays, axis=1)
        if scale != 1.0:
            concat = (concat.astype(np.float64) * scale).astype(np.float32)
        return _bs1770_integrated_loudness_2d(concat, sr_int)

    sos = _bs1770_deman_sos(sr_int)
    inv_block = 1.0 / (t_g * sr)
    hop = sr_int // 10
    needed_hops = num_blocks + 3
    hop_energy = np.zeros((n_ch, needed_hops), dtype=np.float64)
    zi = np.zeros((sos.shape[0], n_ch, 2), dtype=np.float64)

    hop_buf = np.empty((n_ch, hop), dtype=np.float64)
    hop_fill = 0
    hop_idx = 0
    chunk_samples = max(hop, (65536 // hop) * hop)

    def _feed_segment(seg64: np.ndarray) -> None:
        nonlocal hop_fill, hop_idx, zi
        pos = 0
        seg_len = seg64.shape[1]
        while pos < seg_len and hop_idx < needed_hops:
            if hop_fill > 0:
                take = min(hop - hop_fill, seg_len - pos)
                hop_buf[:, hop_fill : hop_fill + take] = seg64[:, pos : pos + take]
                hop_fill += take
                pos += take
                if hop_fill == hop:
                    filt_h, zi = signal.sosfilt(sos, hop_buf, axis=1, zi=zi)
                    hop_energy[:, hop_idx] = np.einsum("ci,ci->c", filt_h, filt_h)
                    hop_idx += 1
                    hop_fill = 0
                continue

            avail_hops = min((seg_len - pos) // hop, needed_hops - hop_idx)
            if avail_hops > 0:
                m_hops = min(avail_hops, chunk_samples // hop)
                s1 = pos + m_hops * hop
                filt, zi = signal.sosfilt(sos, seg64[:, pos:s1], axis=1, zi=zi)
                hops_view = filt.reshape(n_ch, m_hops, hop)
                hop_energy[:, hop_idx : hop_idx + m_hops] = np.einsum(
                    "chi,chi->ch", hops_view, hops_view
                )
                hop_idx += m_hops
                pos = s1
            else:
                rem = seg_len - pos
                hop_buf[:, :rem] = seg64[:, pos:seg_len]
                hop_fill = rem
                pos = seg_len

    for arr in arrays:
        a_len = int(arr.shape[1])
        if a_len == 0:
            continue
        p = 0
        while p < a_len and hop_idx < needed_hops:
            end = min(p + chunk_samples, a_len)
            seg = np.asarray(arr[:, p:end], dtype=np.float64)
            if scale != 1.0:
                seg = seg * scale
            seg = seg + ANTI_DENORMAL_OFFSET
            _feed_segment(seg)
            p = end

    if n > n_orig and hop_idx < needed_hops:
        pad_rem = n - n_orig
        while pad_rem > 0 and hop_idx < needed_hops:
            step_n = min(pad_rem, chunk_samples)
            pad_seg = np.full((n_ch, step_n), ANTI_DENORMAL_OFFSET, dtype=np.float64)
            _feed_segment(pad_seg)
            pad_rem -= step_n

    if hop_fill > 0 and hop_idx < needed_hops:
        filt_tail, _ = signal.sosfilt(sos, hop_buf[:, :hop_fill], axis=1, zi=zi)
        hop_energy[:, hop_idx] = np.einsum("ci,ci->c", filt_tail, filt_tail)

    z = (
        hop_energy[:, :num_blocks]
        + hop_energy[:, 1 : num_blocks + 1]
        + hop_energy[:, 2 : num_blocks + 2]
        + hop_energy[:, 3 : num_blocks + 3]
    ) * inv_block

    gains = np.array([1.0, 1.0, 1.0, 1.41, 1.41][:n_ch], dtype=np.float64)[:, None]
    z_weighted = z * gains
    block_sum = np.sum(z_weighted, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        l_j = -0.691 + 10.0 * np.log10(block_sum)

    abs_mask = l_j >= -70.0
    if not np.any(abs_mask):
        return float("-inf")

    z_avg_abs = np.mean(z_weighted[:, abs_mask], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma_r = -0.691 + 10.0 * np.log10(float(np.sum(z_avg_abs))) - 10.0

    rel_mask = (l_j > gamma_r) & (l_j > -70.0)
    if not np.any(rel_mask):
        return float("-inf")

    z_avg_rel = np.mean(z_weighted[:, rel_mask], axis=1)
    total = float(np.sum(z_avg_rel))
    if total <= 0.0:
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(total))


def measure_integrated_lufs_sequence(
    arrays: list[np.ndarray] | tuple[np.ndarray, ...],
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
) -> float:
    """Measure ITU-R BS.1770-4 integrated LUFS across concatenated arrays without allocating a joined buffer."""
    non_empty: list[np.ndarray] = []
    peak = 0.0
    for a in arrays:
        arr = np.asarray(a)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.size == 0 or arr.shape[1] == 0:
            continue
        non_empty.append(arr)
        p = max(float(arr.max()), float(-arr.min()))
        peak = max(peak, p)
    if not non_empty or peak <= 1e-12:
        return float("-inf")
    val = _bs1770_integrated_loudness_sequence_2d(non_empty, sample_rate)
    if np.isfinite(val):
        return val
    scale = 0.5 / peak
    val2 = _bs1770_integrated_loudness_sequence_2d(non_empty, sample_rate, scale=scale)
    if not np.isfinite(val2):
        return val2
    return val2 - 20.0 * float(np.log10(scale))


_TRUE_PEAK_CHUNK_SAMPLES = 131_072


def measure_true_peak_dbtp_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    oversample: int = 8,
    quality: str = "VHQ",
) -> float:
    """Compute reflection-padded oversampled true peak in dBTP using soxr.

    Processes long buffers in overlapping chunks so 8x VHQ oversampling uses
    bounded (~9 MiB) peak RAM even on multi-minute compositions.
    """
    if data.size == 0 or data.shape[-1] == 0:
        return -np.inf
    raw = np.asarray(data, dtype=np.float32)
    sample_peak = max(float(raw.max()), float(-raw.min()))
    if sample_peak <= 1e-12:
        return -120.0
    n = raw.shape[1]
    if oversample <= 1:
        peak = max(float(raw.max()), float(-raw.min()))
        if peak <= 1e-12:
            return -120.0
        return float(20.0 * np.log10(peak))

    pad = int(min(512, max(0, n - 1))) if n > 1 else 0
    if n <= _TRUE_PEAK_CHUNK_SAMPLES:
        if pad:
            frames_ch = np.empty((n + 2 * pad, 2), dtype=np.float32)
            frames_ch[pad : pad + n, 0] = raw[0]
            frames_ch[pad : pad + n, 1] = raw[1]
            frames_ch[:pad, 0] = raw[0, pad:0:-1]
            frames_ch[:pad, 1] = raw[1, pad:0:-1]
            frames_ch[pad + n :, 0] = (
                raw[0, n - 2 : n - 2 - pad : -1]
                if n - 2 - pad >= 0
                else raw[0, n - 2 :: -1]
            )
            frames_ch[pad + n :, 1] = (
                raw[1, n - 2 : n - 2 - pad : -1]
                if n - 2 - pad >= 0
                else raw[1, n - 2 :: -1]
            )
        else:
            frames_ch = _to_frames_channels(raw)
        os_audio = soxr.resample(
            frames_ch,
            sample_rate,
            sample_rate * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
        peak = max(float(os_audio.max()), float(-os_audio.min()))
    else:
        import os
        from concurrent.futures import ThreadPoolExecutor

        chunk_sz = _TRUE_PEAK_CHUNK_SAMPLES
        # Pre-screen chunks by local sample peak (descending) so the loudest chunk establishes
        # the global true peak immediately; any chunk whose sample peak * 3.0 (+9.5 dB margin,
        # above the 2.86x worst-case L1 norm of soxr 8x VHQ) cannot beat `peak` is skipped.
        chunk_bounds: list[tuple[float, int, int]] = []
        for start in range(0, n, chunk_sz):
            end = min(start + chunk_sz, n)
            c_slice = raw[:, start:end]
            c_smax = max(float(c_slice.max()), float(-c_slice.min()))
            chunk_bounds.append((c_smax, start, end))
        chunk_bounds.sort(key=lambda item: item[0], reverse=True)

        def _measure_chunk(start: int, end: int) -> float:
            c_len = end - start
            # Left context: real audio samples if available, else reflection pad at start
            if start >= pad:
                left_pad = pad
                l_slice = raw[:, start - pad : start].T
            else:
                left_pad = pad
                l_slice = np.empty((pad, 2), dtype=np.float32)
                if start > 0:
                    l_slice[pad - start :, 0] = raw[0, :start]
                    l_slice[pad - start :, 1] = raw[1, :start]
                need = pad - start
                l_slice[:need, 0] = raw[0, need:0:-1]
                l_slice[:need, 1] = raw[1, need:0:-1]
            # Right context: real audio samples if available, else reflection pad at end
            if end + pad <= n:
                right_pad = pad
                r_slice = raw[:, end : end + pad].T
            else:
                right_pad = pad
                r_slice = np.empty((pad, 2), dtype=np.float32)
                avail = n - end
                if avail > 0:
                    r_slice[:avail, 0] = raw[0, end:n]
                    r_slice[:avail, 1] = raw[1, end:n]
                need = pad - avail
                r_slice[avail:, 0] = (
                    raw[0, n - 2 : n - 2 - need : -1]
                    if n - 2 - need >= 0
                    else raw[0, n - 2 :: -1]
                )
                r_slice[avail:, 1] = (
                    raw[1, n - 2 : n - 2 - need : -1]
                    if n - 2 - need >= 0
                    else raw[1, n - 2 :: -1]
                )
            frames_ch = np.empty((left_pad + c_len + right_pad, 2), dtype=np.float32)
            frames_ch[:left_pad] = l_slice
            frames_ch[left_pad : left_pad + c_len, 0] = raw[0, start:end]
            frames_ch[left_pad : left_pad + c_len, 1] = raw[1, start:end]
            frames_ch[left_pad + c_len :] = r_slice
            os_chunk = soxr.resample(
                frames_ch,
                sample_rate,
                sample_rate * oversample,
                quality=quality,
            )
            os_valid = os_chunk[
                left_pad * oversample : len(os_chunk) - right_pad * oversample
            ]
            return max(float(os_valid.max()), float(-os_valid.min()))

        # Measure the loudest chunk first to establish a tight pruning bound immediately.
        _, first_start, first_end = chunk_bounds[0]
        peak = _measure_chunk(first_start, first_end)

        remaining = [
            (start, end)
            for c_smax, start, end in chunk_bounds[1:]
            if c_smax * 3.0 > peak
        ]
        if len(remaining) == 1:
            peak = max(peak, _measure_chunk(remaining[0][0], remaining[0][1]))
        elif len(remaining) > 1:
            workers = min(4, os.cpu_count() or 1, len(remaining))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for c_peak in pool.map(
                        lambda bounds: _measure_chunk(bounds[0], bounds[1]),
                        remaining,
                    ):
                        peak = max(peak, c_peak)
            else:
                for start, end in remaining:
                    c_peak = _measure_chunk(start, end)
                    peak = max(peak, c_peak)

    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def _measure_integrated_lufs(candidate: Any, meter: Any | None = None) -> float:
    """Integrated LUFS tolerant of short (<400 ms) and sub-gate (<-70 LUFS) audio."""
    data, sr = _extract_stereo_array(candidate)
    return measure_integrated_lufs_array(data, sample_rate=sr, meter=meter)


def measure_true_peak_dbtp(
    buf: Any, oversample: int = 8, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation."""
    data, sr = _extract_stereo_array(buf)
    return measure_true_peak_dbtp_array(
        data, sample_rate=sr, oversample=oversample, quality=quality
    )


def validate_normalize_mode(mode: str) -> NormalizeMode:
    """Validate and return canonical normalization mode."""
    if mode not in _VALID_NORMALIZE_MODES:
        raise ParameterValidationError(
            f"Invalid normalize mode {mode!r}; expected one of: {', '.join(_VALID_NORMALIZE_MODES)}"
        )
    return mode  # type: ignore[return-value]


def measure_level_db_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    mode: NormalizeMode = "peak",
) -> float:
    """Measure canonical ``(2, N)`` array level in dB for ``peak``, ``rms``, ``lufs``, or ``true_peak``.

    Returns ``-inf`` for empty or digital-silent arrays (peak ``<= 1e-12``).
    """
    v_mode = validate_normalize_mode(mode)
    if data.size == 0 or data.shape[-1] == 0:
        return float("-inf")
    peak = max(float(data.max()), float(-data.min()))
    if peak <= 1e-12:
        return float("-inf")
    if v_mode == "peak":
        return float(20.0 * np.log10(peak))
    if v_mode == "rms":
        rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
        if rms <= 1e-12:
            return float("-inf")
        return float(20.0 * np.log10(rms))
    if v_mode == "lufs":
        return measure_integrated_lufs_array(data, sample_rate)
    return measure_true_peak_dbtp_array(data, sample_rate, oversample=8, quality="VHQ")


def compute_normalize_gain_db_array(
    data: np.ndarray,
    target_db: float,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    mode: NormalizeMode = "peak",
    max_true_peak_dbtp: float | None = None,
) -> float | None:
    """Compute gain in dB required to normalize ``data`` to ``target_db`` with optional TP cap.

    Returns ``None`` when ``data`` is empty or silent (non-finite measured level).
    """
    v_mode = validate_normalize_mode(mode)
    tgt = float(target_db)
    if not math.isfinite(tgt):
        raise ParameterValidationError(f"target_db must be finite, got {target_db!r}")
    tp_cap: float | None = None
    if max_true_peak_dbtp is not None:
        tp_cap = float(max_true_peak_dbtp)
        if not math.isfinite(tp_cap):
            raise ParameterValidationError(
                f"max_true_peak_dbtp must be finite, got {max_true_peak_dbtp!r}"
            )
    measured = measure_level_db_array(data, sample_rate, mode=v_mode)
    if not math.isfinite(measured):
        return None
    gain_db = tgt - measured
    if tp_cap is not None:
        cur_tp = (
            measured
            if v_mode == "true_peak"
            else measure_true_peak_dbtp_array(
                data, sample_rate, oversample=8, quality="VHQ"
            )
        )
        if math.isfinite(cur_tp) and cur_tp + gain_db > tp_cap:
            gain_db = tp_cap - cur_tp
    return float(gain_db)


def measure_dialogue_gated_lkfs_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    speech_band_hz: tuple[float, float] = (300.0, 3400.0),
    speech_ratio_threshold: float = 0.25,
    absolute_gate_db: float = -70.0,
) -> float:
    """Measure speech-activity dialogue-gated LKFS (ITU-R BS.1770-4 K-weighted).

    Streams audio in bounded chunks with denormal protection, accumulating
    400 ms overlapping blocks (100 ms hop) by speech-band (300–3400 Hz) energy
    ratio and applying the -70 LKFS absolute gate + -10 LU relative gate.
    """
    if data.size == 0 or data.shape[-1] == 0:
        return float("-inf")
    sr = int(sample_rate)
    arr_in = np.asarray(data)
    is_mono = arr_in.ndim == 1
    n = arr_in.shape[0] if is_mono else arr_in.shape[1]
    win = max(64, round(0.4 * sr))
    hop = max(32, round(0.1 * sr))
    if n < win:
        return measure_integrated_lufs_array(data, sr)

    from scipy import signal as _sig

    nyq = 0.5 * sr
    lo = max(20.0, min(float(speech_band_hz[0]), nyq * 0.9))
    hi = max(lo + 50.0, min(float(speech_band_hz[1]), nyq * 0.95))
    sos_sp = _sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    sos_hp = _sig.butter(2, 38.0, btype="highpass", fs=sr, output="sos")

    n_hops = n // hop
    hop_kw = np.empty(n_hops, dtype=np.float64)
    hop_tot = np.empty(n_hops, dtype=np.float64)
    hop_sp = np.empty(n_hops, dtype=np.float64)

    zi_sp = np.zeros((sos_sp.shape[0], 2), dtype=np.float64)
    zi_hp = np.zeros((sos_hp.shape[0], 2, 2), dtype=np.float64)
    anti_denorm = 1e-24
    hops_per_chunk = 16
    chunk_len = hops_per_chunk * hop
    h_out = 0

    for s0 in range(0, n_hops * hop, chunk_len):
        h_cnt = min(hops_per_chunk, n_hops - h_out)
        s1 = s0 + h_cnt * hop
        if is_mono:
            ch0 = np.asarray(arr_in[s0:s1], dtype=np.float64)
            stereo_c = np.stack((ch0, ch0), axis=0)
            mono_c = ch0
        else:
            stereo_c = np.asarray(arr_in[:, s0:s1], dtype=np.float64)
            mono_c = 0.5 * (stereo_c[0] + stereo_c[1])

        sp_c, zi_sp = _sig.sosfilt(sos_sp, mono_c + anti_denorm, zi=zi_sp)
        kw_c, zi_hp = _sig.sosfilt(sos_hp, stereo_c + anti_denorm, axis=1, zi=zi_hp)
        # Flush subnormal filter states between chunks to prevent x86 stalls on silent tails
        zi_sp = np.where(np.abs(zi_sp) < 1e-20, 0.0, zi_sp)
        zi_hp = np.where(np.abs(zi_hp) < 1e-20, 0.0, zi_hp)

        kw_2d = (kw_c[0] * kw_c[0] + kw_c[1] * kw_c[1]).reshape(h_cnt, hop)
        tot_2d = (mono_c * mono_c).reshape(h_cnt, hop)
        sp_2d = (sp_c * sp_c).reshape(h_cnt, hop)

        hop_kw[h_out : h_out + h_cnt] = np.sum(kw_2d, axis=1)
        hop_tot[h_out : h_out + h_cnt] = np.sum(tot_2d, axis=1)
        hop_sp[h_out : h_out + h_cnt] = np.sum(sp_2d, axis=1)
        h_out += h_cnt

    win_hops = max(1, round(win / hop))
    if n_hops < win_hops:
        return measure_integrated_lufs_array(data, sr)
    cs_kw = np.concatenate(([0.0], np.cumsum(hop_kw)))
    cs_tot = np.concatenate(([0.0], np.cumsum(hop_tot)))
    cs_sp = np.concatenate(([0.0], np.cumsum(hop_sp)))
    denom = float(win_hops * hop)
    e_kw = (cs_kw[win_hops:] - cs_kw[:-win_hops]) / denom
    e_tot = (cs_tot[win_hops:] - cs_tot[:-win_hops]) / denom
    e_sp = (cs_sp[win_hops:] - cs_sp[:-win_hops]) / denom

    lkfs_blocks = -0.691 + 10.0 * np.log10(np.maximum(e_kw, 1e-18))
    sp_ratio = e_sp / np.maximum(e_tot, 1e-18)

    abs_mask = (lkfs_blocks > float(absolute_gate_db)) & (
        sp_ratio >= float(speech_ratio_threshold)
    )
    if not np.any(abs_mask):
        abs_mask = lkfs_blocks > float(absolute_gate_db)
        if not np.any(abs_mask):
            return float("-inf")

    mean_abs = float(np.mean(e_kw[abs_mask]))
    rel_thresh = -0.691 + 10.0 * math.log10(max(mean_abs, 1e-18)) - 10.0
    rel_mask = abs_mask & (lkfs_blocks >= rel_thresh)
    if not np.any(rel_mask):
        rel_mask = abs_mask

    gated_mean = float(np.mean(e_kw[rel_mask]))
    if gated_mean <= 1e-18:
        return float("-inf")
    return float(-0.691 + 10.0 * math.log10(gated_mean))


def measure_noise_floor_dbfs_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    window_ms: float = 200.0,
    percentile: float = 10.0,
) -> float:
    """Estimate quiet-window RMS noise floor (dBFS) for ACX/broadcast QC (chunked float32)."""
    if data.size == 0 or data.shape[-1] == 0:
        return -120.0
    arr_in = np.asarray(data)
    is_mono = arr_in.ndim == 1
    n = arr_in.shape[0] if is_mono else arr_in.shape[1]
    win = max(32, round(float(window_ms) * 1e-3 * int(sample_rate)))
    hop = max(16, win // 2)
    if n <= win:
        if is_mono:
            c = np.asarray(arr_in, dtype=np.float32)
            mean_p = float(np.dot(c, c)) / float(n)
        else:
            c0 = np.asarray(arr_in[0], dtype=np.float32)
            c1 = np.asarray(arr_in[1], dtype=np.float32)
            mean_p = 0.5 * (float(np.dot(c0, c0)) + float(np.dot(c1, c1))) / float(n)
        rms = math.sqrt(max(mean_p, 1e-12))
        return max(-120.0, float(20.0 * math.log10(rms)))

    n_hops = n // hop
    hop_sums = np.empty(n_hops, dtype=np.float64)
    hops_per_chunk = max(1, 65536 // hop)
    chunk_len = hops_per_chunk * hop
    h_out = 0
    for s0 in range(0, n_hops * hop, chunk_len):
        h_cnt = min(hops_per_chunk, n_hops - h_out)
        s1 = s0 + h_cnt * hop
        if is_mono:
            c = np.asarray(arr_in[s0:s1], dtype=np.float32).reshape(h_cnt, hop)
            hop_sums[h_out : h_out + h_cnt] = np.sum(c * c, axis=1, dtype=np.float64)
        else:
            c0 = np.asarray(arr_in[0, s0:s1], dtype=np.float32).reshape(h_cnt, hop)
            c1 = np.asarray(arr_in[1, s0:s1], dtype=np.float32).reshape(h_cnt, hop)
            hop_sums[h_out : h_out + h_cnt] = 0.5 * (
                np.sum(c0 * c0, axis=1, dtype=np.float64)
                + np.sum(c1 * c1, axis=1, dtype=np.float64)
            )
        h_out += h_cnt

    if n_hops < 2:
        rms = math.sqrt(max(float(hop_sums[0]) / float(hop), 1e-12))
        return max(-120.0, float(20.0 * math.log10(rms)))
    means = (hop_sums[:-1] + hop_sums[1:]) / float(2 * hop)
    rms_blocks = np.sqrt(np.maximum(means, 1e-12))
    q_rms = float(np.percentile(rms_blocks, float(np.clip(percentile, 0.0, 100.0))))
    if q_rms <= 1e-6:
        return -120.0
    return max(-120.0, float(20.0 * math.log10(q_rms)))


__all__ = [
    "NormalizeMode",
    "_measure_integrated_lufs",
    "compute_normalize_gain_db_array",
    "measure_dialogue_gated_lkfs_array",
    "measure_integrated_lufs_array",
    "measure_level_db_array",
    "measure_noise_floor_dbfs_array",
    "measure_true_peak_dbtp",
    "measure_true_peak_dbtp_array",
    "validate_normalize_mode",
]
