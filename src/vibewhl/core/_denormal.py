"""Pure-Python anti-denormal wrappers for recursive IIR filters and loudness metering.

Lives in a zero-internal-dependency leaf module (``vibewhl.core._denormal``) so
``core.buffer``, ``core.dsp``, ``fx``, and ``instruments`` can share anti-denormal
filtering without circular imports.
"""

from __future__ import annotations

import threading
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
    "_get_jit_kernel",
    "flush_subnormals",
    "prepare_loudness_frames",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
]

_JIT_KERNEL_CACHE: dict[str, Any] = {}
_JIT_LOCK = threading.Lock()


def _get_jit_kernel(fn: Any) -> Any:
    """Lazily compile a module-level kernel once with Numba (cached), or fall back to Python."""
    key = f"{fn.__module__}.{fn.__qualname__}"
    cached = _JIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    with _JIT_LOCK:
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


_DENORMAL_CHUNK_SIZE: int = 32768


def _axis_slice(ndim: int, axis: int, start: int, stop: int) -> tuple[slice, ...]:
    sl = [slice(None)] * ndim
    sl[axis] = slice(start, stop)
    return tuple(sl)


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

    x_arr = np.asarray(x)
    if offset == 0.0 and flush_threshold <= 0.0:
        x64 = np.asarray(x_arr, dtype=np.float64)
        if zi is None:
            return signal.sosfilt(sos, x64, axis=axis)
        return signal.sosfilt(sos, x64, axis=axis, zi=zi)

    if x_arr.size == 0:
        x64 = np.asarray(x_arr, dtype=np.float64)
        if zi is None:
            return signal.sosfilt(sos, x64, axis=axis)
        return signal.sosfilt(sos, x64, axis=axis, zi=zi)

    axis_norm = axis % x_arr.ndim
    n = x_arr.shape[axis_norm]
    if n <= _DENORMAL_CHUNK_SIZE:
        x64 = np.array(x_arr, dtype=np.float64, copy=True)
        if offset != 0.0:
            x64 += offset
        if zi is None:
            y = signal.sosfilt(sos, x64, axis=axis_norm)
            if flush_threshold > 0.0:
                np.copyto(y, 0.0, where=np.abs(y) < flush_threshold)
            return y
        y, zf = signal.sosfilt(sos, x64, axis=axis_norm, zi=zi)
        if flush_threshold > 0.0:
            np.copyto(y, 0.0, where=np.abs(y) < flush_threshold)
        return y, zf

    sos_arr = np.asarray(sos)
    out_dtype = np.result_type(np.float64, x_arr.dtype, sos_arr.dtype)
    out = np.empty(x_arr.shape, dtype=out_dtype)

    if zi is None:
        zi_shape = list(x_arr.shape)
        zi_shape[axis_norm] = 2
        state: np.ndarray = np.zeros([sos_arr.shape[0], *zi_shape], dtype=out_dtype)
    else:
        state = np.array(zi, dtype=out_dtype, copy=True)

    chunk_shape = list(x_arr.shape)
    chunk_shape[axis_norm] = _DENORMAL_CHUNK_SIZE
    chunk_buf = np.empty(chunk_shape, dtype=out_dtype)
    abs_buf = np.empty(chunk_shape, dtype=np.float64) if flush_threshold > 0.0 else None

    ndim = x_arr.ndim
    for start in range(0, n, _DENORMAL_CHUNK_SIZE):
        stop = min(start + _DENORMAL_CHUNK_SIZE, n)
        c_len = stop - start
        src_sl = _axis_slice(ndim, axis_norm, start, stop)
        dst_sl = _axis_slice(ndim, axis_norm, 0, c_len)
        cb = chunk_buf[dst_sl]
        np.copyto(cb, x_arr[src_sl])
        if offset != 0.0:
            cb += offset
        y_chunk, state = signal.sosfilt(sos_arr, cb, axis=axis_norm, zi=state)
        if abs_buf is not None:
            ab = abs_buf[dst_sl]
            np.abs(y_chunk, out=ab)
            np.copyto(y_chunk, 0.0, where=ab < flush_threshold)
        out[src_sl] = y_chunk

    if zi is None:
        return out
    return out, state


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

    x_arr = np.asarray(x)
    if offset == 0.0 and flush_threshold <= 0.0:
        x64 = np.asarray(x_arr, dtype=np.float64)
        if zi is None:
            return signal.lfilter(b, a, x64, axis=axis)
        return signal.lfilter(b, a, x64, axis=axis, zi=zi)

    if x_arr.size == 0:
        x64 = np.asarray(x_arr, dtype=np.float64)
        if zi is None:
            return signal.lfilter(b, a, x64, axis=axis)
        return signal.lfilter(b, a, x64, axis=axis, zi=zi)

    axis_norm = axis % x_arr.ndim
    n = x_arr.shape[axis_norm]
    if n <= _DENORMAL_CHUNK_SIZE:
        x64 = np.array(x_arr, dtype=np.float64, copy=True)
        if offset != 0.0:
            x64 += offset
        if zi is None:
            y = signal.lfilter(b, a, x64, axis=axis_norm)
            if flush_threshold > 0.0:
                np.copyto(y, 0.0, where=np.abs(y) < flush_threshold)
            return y
        y, zf = signal.lfilter(b, a, x64, axis=axis_norm, zi=zi)
        if flush_threshold > 0.0:
            np.copyto(y, 0.0, where=np.abs(y) < flush_threshold)
        return y, zf

    b_arr = np.asarray(b)
    a_arr = np.asarray(a)
    order = max(len(a_arr), len(b_arr)) - 1
    out_dtype = np.result_type(np.float64, x_arr.dtype, b_arr.dtype, a_arr.dtype)
    out = np.empty(x_arr.shape, dtype=out_dtype)

    if zi is None:
        if order > 0:
            zi_shape = list(x_arr.shape)
            zi_shape[axis_norm] = order
            state: np.ndarray | None = np.zeros(zi_shape, dtype=out_dtype)
        else:
            state = None
    else:
        state = np.array(zi, dtype=out_dtype, copy=True)

    chunk_shape = list(x_arr.shape)
    chunk_shape[axis_norm] = _DENORMAL_CHUNK_SIZE
    chunk_buf = np.empty(chunk_shape, dtype=out_dtype)
    abs_buf = np.empty(chunk_shape, dtype=np.float64) if flush_threshold > 0.0 else None

    ndim = x_arr.ndim
    for start in range(0, n, _DENORMAL_CHUNK_SIZE):
        stop = min(start + _DENORMAL_CHUNK_SIZE, n)
        c_len = stop - start
        src_sl = _axis_slice(ndim, axis_norm, start, stop)
        dst_sl = _axis_slice(ndim, axis_norm, 0, c_len)
        cb = chunk_buf[dst_sl]
        np.copyto(cb, x_arr[src_sl])
        if offset != 0.0:
            cb += offset
        if state is not None:
            y_chunk, state = signal.lfilter(b_arr, a_arr, cb, axis=axis_norm, zi=state)
        else:
            y_chunk = signal.lfilter(b_arr, a_arr, cb, axis=axis_norm)
        if abs_buf is not None:
            ab = abs_buf[dst_sl]
            np.abs(y_chunk, out=ab)
            np.copyto(y_chunk, 0.0, where=ab < flush_threshold)
        out[src_sl] = y_chunk

    if zi is None:
        return out
    return out, state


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
