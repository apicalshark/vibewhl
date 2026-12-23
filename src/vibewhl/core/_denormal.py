"""Pure-Python anti-denormal wrappers for recursive IIR filters and loudness metering.

Lives in a zero-internal-dependency leaf module (``vibewhl.core._denormal``) so
``core.buffer``, ``core.dsp``, ``fx``, and ``instruments`` can share anti-denormal
filtering without circular imports.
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

__all__ = [
    "ANTI_DENORMAL_OFFSET",
    "SILENCE_FLUSH_THRESHOLD",
    "flush_subnormals",
    "prepare_loudness_frames",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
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
    """Anti-denormal wrapper around ``scipy.signal.sosfilt``."""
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
    """Anti-denormal wrapper around ``scipy.signal.lfilter``."""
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
    """Anti-denormal wrapper around ``scipy.signal.sosfiltfilt``."""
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
    """Prepare ``(N, C)`` frames for ``pyloudnorm`` without subnormal stalls."""
    arr = np.asarray(frames, dtype=np.float64)
    if min_frames > 0 and arr.shape[0] < min_frames:
        pad_width = [(0, min_frames - arr.shape[0])] + [(0, 0)] * (arr.ndim - 1)
        arr = np.pad(arr, pad_width)
    return arr + offset
