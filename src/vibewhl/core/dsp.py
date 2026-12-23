"""Shared leaf DSP, biquad, metering, and time-stretch helpers.

Lives in Layer 1 (`vibewhl.core.dsp`) so `core`, `fx`, and `instruments` can
share time-varying RBJ biquad filters, oversampled true-peak metering,
integrated LUFS measurement, and pitch-preserving time-stretching without
upward or private cross-layer imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyloudnorm as pyln
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

_JIT_KERNEL_CACHE: dict[str, Any] = {}

__all__ = [
    "_get_jit_kernel",
    "_measure_integrated_lufs",
    "_rbj_section_coeffs",
    "_timevarying_biquad_kernel",
    "_timevarying_biquad_run",
    "measure_true_peak_dbtp",
    "rbj_section_coeffs",
    "time_stretch",
    "timevarying_biquad_run",
]


def _get_jit_kernel(fn: Any) -> Any:
    """Lazily compile a module-level kernel once with Numba (cached), or fall back to Python."""
    key = fn.__qualname__
    cached = _JIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import numba
    except ImportError:
        _JIT_KERNEL_CACHE[key] = fn
        return fn
    compiled = numba.njit(cache=True)(fn)
    _JIT_KERNEL_CACHE[key] = compiled
    return compiled


def rbj_section_coeffs(
    fc_per_sample: np.ndarray, kind: int, q_val: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RBJ coefficient arrays. kind: 0=LP2, 1=HP2, 2=BP2, 3=LP1, 4=HP1, 5=BRF2."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    if kind in (3, 4):  # first-order sections via bilinear transform (prewarped)
        k = np.tan(w0 * 0.5)
        denom = 1.0 + k
        a1 = (k - 1.0) / denom
        if kind == 3:
            b0 = k / denom
            b1 = b0.copy()
        else:
            b0 = 1.0 / denom
            b1 = -b0
        b2 = np.zeros_like(fc)
        a2 = np.zeros_like(fc)
        return b0, b1, b2, a1, a2
    alpha = np.sin(w0) / (2.0 * max(0.05, float(q_val)))
    a0 = 1.0 + alpha
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0
    if kind == 0:
        b0 = ((1.0 - cos_w0) * 0.5) / a0
        b1 = (1.0 - cos_w0) / a0
        b2 = b0
    elif kind == 1:
        b0 = ((1.0 + cos_w0) * 0.5) / a0
        b1 = (-(1.0 + cos_w0)) / a0
        b2 = b0
    elif kind == 5:
        b0 = 1.0 / a0
        b1 = (-2.0 * cos_w0) / a0
        b2 = b0
    else:
        b0 = alpha / a0
        b1 = np.zeros_like(fc)
        b2 = -alpha / a0
    return b0, b1, b2, a1, a2


_rbj_section_coeffs = rbj_section_coeffs


def _timevarying_biquad_kernel(x_in, b0s_, b1s_, b2s_, a1s_, a2s_):
    n = x_in.shape[1]
    nsec = b0s_.shape[0]
    y = np.empty((2, n), dtype=np.float64)
    x1 = np.zeros((2, nsec), dtype=np.float64)
    x2 = np.zeros((2, nsec), dtype=np.float64)
    y1 = np.zeros((2, nsec), dtype=np.float64)
    y2 = np.zeros((2, nsec), dtype=np.float64)
    for i in range(n):
        for ch in range(2):
            v = x_in[ch, i]
            for s in range(nsec):
                out = (
                    b0s_[s, i] * v
                    + b1s_[s, i] * x1[ch, s]
                    + b2s_[s, i] * x2[ch, s]
                    - a1s_[s, i] * y1[ch, s]
                    - a2s_[s, i] * y2[ch, s]
                )
                x2[ch, s] = x1[ch, s]
                x1[ch, s] = v
                y2[ch, s] = y1[ch, s]
                y1[ch, s] = out
                v = out
            y[ch, i] = v
    return y


def timevarying_biquad_run(
    x: np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Cascade of per-sample-coefficient DF-I biquads; state carried, never reset."""
    b0s, b1s, b2s, a1s, a2s = [np.ascontiguousarray(c, dtype=np.float64) for c in coeffs]
    kernel = _get_jit_kernel(_timevarying_biquad_kernel)
    return kernel(np.ascontiguousarray(x, dtype=np.float64), b0s, b1s, b2s, a1s, a2s)


_timevarying_biquad_run = timevarying_biquad_run


def _measure_integrated_lufs(
    candidate: AudioBuffer, meter: pyln.Meter | None = None
) -> float:
    """Integrated LUFS tolerant of short (<400 ms) and sub-gate (<-70 LUFS) audio."""
    if meter is None:
        meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    frames = candidate.to_frames_channels()
    if frames.shape[0] < 19200:  # pyloudnorm block size; pad with silence
        frames = np.pad(frames, ((0, 19200 - frames.shape[0]), (0, 0)))
    val = float(meter.integrated_loudness(frames))
    if np.isfinite(val):
        return val
    peak = float(np.max(np.abs(candidate.data))) if candidate.num_samples else 0.0
    if peak <= 1e-12:
        return val  # true silence: -inf
    # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
    scale = 0.5 / peak
    scaled = (candidate.data.astype(np.float64) * scale).astype(np.float32)
    s_frames = AudioBuffer(scaled).to_frames_channels()
    if s_frames.shape[0] < 19200:
        s_frames = np.pad(s_frames, ((0, 19200 - s_frames.shape[0]), (0, 0)))
    val2 = float(meter.integrated_loudness(s_frames))
    if not np.isfinite(val2):
        return val2
    return val2 - 20.0 * float(np.log10(scale))


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 8, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation.

    The signal is reflection-padded before resampling (and the pad trimmed after)
    so soxr's zero-boundary step cannot manufacture spurious edge peaks
    (e.g. constant DC 0.9 previously read +0.18 dBTP instead of -0.92).
    """
    if buf.num_samples == 0:
        return -np.inf
    raw = buf.data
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
            frames_ch = buf.to_frames_channels()
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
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


def time_stretch(buf: AudioBuffer, rate: float) -> AudioBuffer:
    """Pitch-preserving time stretch (`rate > 1.0` speeds up, `rate < 1.0` slows down)."""
    if rate <= 0.0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if buf.num_samples == 0 or abs(rate - 1.0) < 1e-4:
        return AudioBuffer(buf.data.copy())
    import librosa

    left = librosa.effects.time_stretch(buf.data[0].astype(np.float32), rate=float(rate))
    right = librosa.effects.time_stretch(buf.data[1].astype(np.float32), rate=float(rate))
    length = min(len(left), len(right))
    return AudioBuffer(np.vstack([left[:length], right[:length]]).astype(np.float32))
