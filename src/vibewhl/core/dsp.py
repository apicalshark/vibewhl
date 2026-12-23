"""Shared leaf DSP, anti-denormal IIR wrappers, biquad, metering, and time-stretch helpers.

Lives in Layer 1 (`vibewhl.core.dsp`) so `core`, `fx`, and `instruments` can
share anti-denormal filter wrappers, time-varying RBJ biquad filters,
oversampled true-peak metering, integrated LUFS measurement, and
pitch-preserving time-stretching without upward or private cross-layer imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import pyloudnorm as pyln
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

# -480 dBFS: far above float64 subnormal boundary (~2.225e-308), yet far below
# float32 precision (~1e-7), 24-bit PCM (-144 dBFS), and BS.1770 (-70 LUFS).
ANTI_DENORMAL_OFFSET: float = 1e-24

# -400 dBFS: safely flushes filter residuals from ANTI_DENORMAL_OFFSET back to
# exact digital silence (0.0) while remaining 256 dB below 24-bit PCM noise.
SILENCE_FLUSH_THRESHOLD: float = 1e-20

_JIT_KERNEL_CACHE: dict[str, Any] = {}

WarpMode = Literal["beats", "tones", "texture", "complex", "repitch"]
VALID_WARP_MODES: tuple[str, ...] = ("beats", "tones", "texture", "complex", "repitch")

_RUBBERBAND_WARP_PRESETS: dict[str, dict[str, Any]] = {
    "beats": {
        "transient_mode": "crisp",
        "transient_detector": "percussive",
        "use_long_fft_window": False,
        "retain_phase_continuity": True,
        "preserve_formants": False,
    },
    "tones": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
    "texture": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": False,
        "preserve_formants": False,
    },
    "complex": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "use_long_fft_window": None,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
}

__all__ = [
    "ANTI_DENORMAL_OFFSET",
    "SILENCE_FLUSH_THRESHOLD",
    "VALID_WARP_MODES",
    "WarpMode",
    "_get_jit_kernel",
    "_measure_integrated_lufs",
    "_rbj_section_coeffs",
    "_timevarying_biquad_kernel",
    "_timevarying_biquad_run",
    "_varispeed_stretch",
    "flush_subnormals",
    "measure_true_peak_dbtp",
    "prepare_loudness_frames",
    "rbj_section_coeffs",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
    "time_stretch",
    "timevarying_biquad_run",
]


def flush_subnormals(
    x: np.ndarray,
    *,
    threshold: float = SILENCE_FLUSH_THRESHOLD,
    in_place: bool = False,
) -> np.ndarray:
    """Zero out tiny residual values with ``|x| < threshold``.

    Preserves ``NaN`` and ``Inf`` values and avoids mutating caller-owned
    arrays unless ``in_place=True``.
    """
    arr = np.asarray(x)
    if threshold <= 0.0 or arr.size == 0:
        return arr if in_place else arr.copy()
    if in_place:
        np.copyto(arr, 0.0, where=np.abs(arr) < threshold)
        return arr
    return np.where(np.abs(arr) < threshold, 0.0, arr)


@overload
def safe_sosfilt(
    sos: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
    zi: None = None,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray: ...


@overload
def safe_sosfilt(
    sos: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
    zi: np.ndarray = ...,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]: ...


def safe_sosfilt(
    sos: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
    zi: np.ndarray | None = None,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> Any:
    """Anti-denormal wrapper around ``scipy.signal.sosfilt``.

    Does not mutate ``x``. Returns ``y`` when ``zi is None`` or ``(y, zf)``
    when ``zi`` is provided, matching ``scipy.signal.sosfilt``.
    """
    from scipy import signal

    x64 = np.asarray(x, dtype=np.float64) + offset
    if zi is None:
        y = signal.sosfilt(sos, x64, axis=axis)
        if flush_threshold > 0.0 and y.size > 0:
            y = np.where(np.abs(y) < flush_threshold, 0.0, y)
        return y

    y, zf = signal.sosfilt(sos, x64, axis=axis, zi=zi)
    if flush_threshold > 0.0 and y.size > 0:
        y = np.where(np.abs(y) < flush_threshold, 0.0, y)
    return y, zf


@overload
def safe_lfilter(
    b: np.ndarray | Sequence[float],
    a: np.ndarray | Sequence[float],
    x: np.ndarray,
    axis: int = -1,
    zi: None = None,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray: ...


@overload
def safe_lfilter(
    b: np.ndarray | Sequence[float],
    a: np.ndarray | Sequence[float],
    x: np.ndarray,
    axis: int = -1,
    zi: np.ndarray = ...,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]: ...


def safe_lfilter(
    b: np.ndarray | Sequence[float],
    a: np.ndarray | Sequence[float],
    x: np.ndarray,
    axis: int = -1,
    zi: np.ndarray | None = None,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> Any:
    """Anti-denormal wrapper around ``scipy.signal.lfilter``.

    Does not mutate ``x``. Returns ``y`` when ``zi is None`` or ``(y, zf)``
    when ``zi`` is provided, matching ``scipy.signal.lfilter``.
    """
    from scipy import signal

    x64 = np.asarray(x, dtype=np.float64) + offset
    if zi is None:
        y = signal.lfilter(b, a, x64, axis=axis)
        if flush_threshold > 0.0 and y.size > 0:
            y = np.where(np.abs(y) < flush_threshold, 0.0, y)
        return y

    y, zf = signal.lfilter(b, a, x64, axis=axis, zi=zi)
    if flush_threshold > 0.0 and y.size > 0:
        y = np.where(np.abs(y) < flush_threshold, 0.0, y)
    return y, zf


def safe_sosfiltfilt(
    sos: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
    padtype: str | None = "odd",
    padlen: int | None = None,
    *,
    offset: float = ANTI_DENORMAL_OFFSET,
    flush_threshold: float = SILENCE_FLUSH_THRESHOLD,
) -> np.ndarray:
    """Anti-denormal wrapper around ``scipy.signal.sosfiltfilt``.

    Does not mutate ``x``.
    """
    from scipy import signal

    x64 = np.asarray(x, dtype=np.float64) + offset
    y = signal.sosfiltfilt(sos, x64, axis=axis, padtype=padtype, padlen=padlen)
    if flush_threshold > 0.0 and y.size > 0:
        y = np.where(np.abs(y) < flush_threshold, 0.0, y)
    return y


def prepare_loudness_frames(
    frames: np.ndarray,
    *,
    min_frames: int = 19200,
    offset: float = ANTI_DENORMAL_OFFSET,
) -> np.ndarray:
    """Prepare ``(N, C)`` frames for ``pyloudnorm`` without subnormal stalls.

    Converts frames to ``float64`` (without mutating the caller's array),
    zero-pads to ``min_frames`` (default 400 ms at 48 kHz) when shorter than
    the BS.1770 gating block size, and adds a tiny anti-denormal offset
    (``1e-24``, ``-480 dBFS``) so ``pyloudnorm``'s internal K-weighting
    filters stay in normal IEEE 754 range during silent tails.

    Callers should perform any true-silence checks (e.g. ``peak <= 1e-12``)
    before calling this helper.
    """
    arr = np.asarray(frames, dtype=np.float64)
    if min_frames > 0 and arr.shape[0] < min_frames:
        pad_width = [(0, min_frames - arr.shape[0])] + [(0, 0)] * (arr.ndim - 1)
        arr = np.pad(arr, pad_width)
    return arr + offset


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
    peak = float(np.max(np.abs(candidate.data))) if candidate.num_samples else 0.0
    if peak <= 1e-12:
        return float("-inf")
    if meter is None:
        meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    frames = prepare_loudness_frames(candidate.to_frames_channels())
    val = float(meter.integrated_loudness(frames))
    if np.isfinite(val):
        return val
    # Sub-gate but non-silent: measure a gained-up copy and subtract the gain.
    scale = 0.5 / peak
    scaled = (candidate.data.astype(np.float64) * scale).astype(np.float32)
    s_frames = prepare_loudness_frames(AudioBuffer(scaled).to_frames_channels())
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


def _varispeed_stretch(buf: AudioBuffer, rate: float | np.ndarray) -> AudioBuffer:
    """Stereo-linked varispeed (repitch) stretching using soxr or continuous interpolation."""
    n = buf.num_samples
    if n == 0:
        return AudioBuffer(buf.data.copy())
    if isinstance(rate, np.ndarray):
        if rate.size == 0:
            return AudioBuffer.silence(0)
        if float(np.max(rate) - np.min(rate)) < 1e-6:
            rate = float(rate[0])
        else:
            inv_rate = 1.0 / rate.astype(np.float64)
            cum_out = np.empty(n + 1, dtype=np.float64)
            cum_out[0] = 0.0
            np.cumsum(inv_rate, out=cum_out[1:])
            out_len = max(1, round(float(cum_out[-1])))
            out_grid = np.arange(out_len, dtype=np.float64)
            src_edges = np.arange(n + 1, dtype=np.float64)
            src_pos = np.clip(np.interp(out_grid, cum_out, src_edges), 0.0, float(n - 1))
            base_idx = np.arange(n, dtype=np.float64)
            out = np.vstack(
                [
                    np.interp(src_pos, base_idx, buf.data[ch].astype(np.float64))
                    for ch in range(2)
                ]
            )
            return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))

    scalar_rate = float(rate)
    target_len = max(1, round(n / scalar_rate))
    if n < 4 or target_len < 2:
        src_pos = np.linspace(0.0, float(n - 1), num=target_len, dtype=np.float64)
        base_idx = np.arange(n, dtype=np.float64)
        out = np.vstack(
            [
                np.interp(src_pos, base_idx, buf.data[ch].astype(np.float64))
                for ch in range(2)
            ]
        )
        return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))

    frames = buf.to_frames_channels()
    resampled = soxr.resample(
        frames,
        float(SAMPLE_RATE) * scalar_rate,
        float(SAMPLE_RATE),
        quality="HQ",
    )
    if resampled.ndim == 1:
        resampled = np.column_stack([resampled, resampled])
    return AudioBuffer.from_frames_channels(np.ascontiguousarray(resampled, dtype=np.float32))


def time_stretch(
    buf: AudioBuffer,
    rate: float | np.ndarray,
    mode: str = "complex",
) -> AudioBuffer:
    """Time-stretch `buf` (`rate > 1.0` speeds up, `rate < 1.0` slows down).

    Backed by the stereo-linked Rubber Band engine in ``pedalboard.time_stretch``
    for pitch-preserving modes (``"beats"``, ``"tones"``, ``"texture"``,
    ``"complex"``), ``core.warp.time_stretch_buffer`` for ``"complex_pro"``,
    and ``soxr`` varispeed resampling for ``"repitch"``.
    ``rate`` may be a positive scalar or a 1-D ``np.ndarray`` matching
    ``buf.num_samples`` for continuous time-varying stretch curves.
    """
    if mode == "complex_pro":
        if not isinstance(rate, np.ndarray):
            from vibewhl.core.warp import time_stretch_buffer

            return time_stretch_buffer(buf, float(rate), mode="complex_pro")
        mode = "complex"

    if mode not in VALID_WARP_MODES:
        raise ValueError(f"mode must be one of {VALID_WARP_MODES}, got {mode!r}")

    if isinstance(rate, np.ndarray):
        rate_arr = np.asarray(rate, dtype=np.float64)
        if rate_arr.ndim != 1 or rate_arr.shape[0] != buf.num_samples:
            raise ValueError(
                f"rate array must be 1-D with length {buf.num_samples}, got shape {rate_arr.shape}"
            )
        if buf.num_samples == 0:
            return AudioBuffer(buf.data.copy())
        if not np.all(np.isfinite(rate_arr)) or np.any(rate_arr <= 0.0):
            raise ValueError("rate array values must be finite and > 0")
        if bool(np.all(np.abs(rate_arr - 1.0) < 1e-4)):
            return AudioBuffer(buf.data.copy())
        stretch_arg: float | np.ndarray = (
            float(rate_arr[0])
            if float(np.max(rate_arr) - np.min(rate_arr)) < 1e-6
            else rate_arr
        )
    else:
        scalar_rate = float(rate)
        if not math.isfinite(scalar_rate) or scalar_rate <= 0.0:
            raise ValueError(f"rate must be > 0, got {rate}")
        if buf.num_samples == 0 or abs(scalar_rate - 1.0) < 1e-4:
            return AudioBuffer(buf.data.copy())
        stretch_arg = scalar_rate

    if mode == "repitch":
        return _varispeed_stretch(buf, stretch_arg)

    if buf.num_samples < 256:
        return _varispeed_stretch(buf, stretch_arg)

    import pedalboard

    preset = _RUBBERBAND_WARP_PRESETS[mode]
    stereo_in = np.ascontiguousarray(buf.data, dtype=np.float32)
    out = pedalboard.time_stretch(
        stereo_in,
        samplerate=float(SAMPLE_RATE),
        stretch_factor=stretch_arg,
        high_quality=True,
        **preset,
    )
    out = np.asarray(out, dtype=np.float32)
    if out.ndim != 2 or out.shape[0] != 2 or out.shape[1] == 0:
        return _varispeed_stretch(buf, stretch_arg)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))
