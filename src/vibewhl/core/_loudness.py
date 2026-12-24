"""Shared ITU-R BS.1770 integrated LUFS and 8x soxr VHQ true-peak helpers.

Leaf module in Layer 1 (`vibewhl.core`) so both ``buffer.py`` and ``dsp.py`` can
share the exact same loudness and true-peak measurement code without circular imports.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Any

import numpy as np
import soxr

from vibewhl.core._denormal import ANTI_DENORMAL_OFFSET, prepare_loudness_frames

_DEFAULT_SAMPLE_RATE = 48000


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

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_ch, n = arr.shape
    min_frames = max(19200, int(np.ceil(0.4 * sample_rate)))
    if n < min_frames:
        padded = np.full((n_ch, min_frames), ANTI_DENORMAL_OFFSET, dtype=np.float64)
        padded[:, :n] += arr
        x64 = padded
        n = min_frames
    else:
        x64 = arr + ANTI_DENORMAL_OFFSET

    sos = _bs1770_deman_sos(int(sample_rate))
    filtered = signal.sosfilt(sos, x64, axis=1)

    t_g = 0.4
    step = 0.25
    sr = float(sample_rate)
    t_sec = n / sr
    num_blocks = int(np.round((t_sec - t_g) / (t_g * step))) + 1
    if num_blocks <= 0:
        return float("-inf")

    j = np.arange(num_blocks, dtype=np.float64)
    lo = (t_g * (j * step) * sr).astype(np.intp)
    hi = np.minimum((t_g * (j * step + 1.0) * sr).astype(np.intp), n)

    sq = filtered * filtered
    cs = np.empty((n_ch, n + 1), dtype=np.float64)
    cs[:, 0] = 0.0
    np.cumsum(sq, axis=1, out=cs[:, 1:])

    inv_block = 1.0 / (t_g * sr)
    z = (cs[:, hi] - cs[:, lo]) * inv_block  # (n_ch, num_blocks)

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
    peak = float(np.max(np.abs(data)))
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


def measure_true_peak_dbtp_array(
    data: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    oversample: int = 8,
    quality: str = "VHQ",
) -> float:
    """Compute reflection-padded oversampled true peak in dBTP using soxr."""
    if data.size == 0 or data.shape[-1] == 0:
        return -np.inf
    raw = np.asarray(data, dtype=np.float32)
    n = raw.shape[1]
    pad = int(min(512, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    if oversample > 1:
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
    else:
        os_audio = raw
    peak = max(float(os_audio.max()), float(-os_audio.min()))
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


__all__ = [
    "_measure_integrated_lufs",
    "measure_integrated_lufs_array",
    "measure_true_peak_dbtp",
    "measure_true_peak_dbtp_array",
]
