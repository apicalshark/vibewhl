"""Pure-Python anti-denormal wrappers for recursive IIR filters and loudness metering.

Recursive IIR filters (``scipy.signal.sosfilt``, ``scipy.signal.lfilter``,
``scipy.signal.sosfiltfilt``, and ``pyloudnorm``'s internal K-weighting stages)
decay exponentially into IEEE 754 subnormal numbers (``< 2.225e-308`` in
``float64``) during silent audio tails. On x86 CPUs, subnormal arithmetic
triggers microcode assists that can slow filtering by 10x--50x.

Adding a tiny ``float64`` anti-denormal DC bias (``1e-24``, equal to
``-480 dBFS``) before recursive filtering keeps all filter delay states well
inside the normal IEEE 754 range, and flushing tiny output residuals below
``1e-20`` (``-400 dBFS``) preserves exact digital silence (``0.0``) on silent
inputs and tails without mutating caller-owned NumPy arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload

import numpy as np

# -480 dBFS: far above float64 subnormal boundary (~2.225e-308), yet far below
# float32 precision (~1e-7), 24-bit PCM (-144 dBFS), and BS.1770 (-70 LUFS).
ANTI_DENORMAL_OFFSET: float = 1e-24

# -400 dBFS: safely flushes filter residuals from ANTI_DENORMAL_OFFSET back to
# exact digital silence (0.0) while remaining 256 dB below 24-bit PCM noise.
SILENCE_FLUSH_THRESHOLD: float = 1e-20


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


__all__ = [
    "ANTI_DENORMAL_OFFSET",
    "SILENCE_FLUSH_THRESHOLD",
    "flush_subnormals",
    "prepare_loudness_frames",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
]
