"""Shared polyphase oversampling helper for nonlinear FX processors."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE

VALID_OVERSAMPLE_FACTORS: tuple[int, ...] = (1, 2, 4, 8)
_SILENCE_RMS_THRESHOLD: float = 1e-12
_DEFAULT_MAX_PAD_SAMPLES: int = 1024


def validate_oversample(oversample: int) -> int:
    """Validate that `oversample` is one of the supported integer factors (1, 2, 4, 8)."""
    if type(oversample) is bool or not np.issubdtype(type(oversample), np.integer):
        raise ValueError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}"
        )
    factor = int(oversample)
    if factor not in VALID_OVERSAMPLE_FACTORS:
        raise ValueError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}"
        )
    return factor


def oversample_pad_length(
    num_samples: int,
    oversample: int,
    *,
    max_pad: int = _DEFAULT_MAX_PAD_SAMPLES,
) -> int:
    """Return the symmetric reflection-padding length (at 1x rate) used before resampling."""
    if oversample <= 1 or num_samples <= 1:
        return 0
    return int(min(max_pad, num_samples - 1))


def oversampled_process(
    x: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
) -> np.ndarray:
    """Process a stereo `(2, N)` buffer through a nonlinear callback with `soxr` oversampling.

    - Supports `oversample` in `(1, 2, 4, 8)` (`1` runs `fn` directly at 1x sample rate).
    - Short-circuits silent inputs (RMS <= 1e-12) to exact zeros without resampling.
    - Reflection-pads buffer edges before upsampling and trims after downsampling to
      prevent `soxr` boundary click transients, returning the exact input length `N`.
    """
    factor = validate_oversample(oversample)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (channels, frames) array, got shape {arr.shape}")
    n = arr.shape[1]
    if n == 0:
        return np.empty_like(arr, dtype=np.float64)

    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= _SILENCE_RMS_THRESHOLD:
        return np.zeros_like(arr, dtype=np.float64)

    if factor == 1:
        out = np.asarray(fn(arr), dtype=np.float64)
        return np.ascontiguousarray(out, dtype=np.float64)

    pad = oversample_pad_length(n, factor)
    work = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect") if pad else arr

    up_frames = soxr.resample(
        np.ascontiguousarray(work.T, dtype=np.float64),
        sample_rate,
        sample_rate * factor,
        quality=quality,
    )
    up_ch = np.ascontiguousarray(up_frames.T, dtype=np.float64)
    shaped = np.asarray(fn(up_ch), dtype=np.float64)
    down_frames = soxr.resample(
        np.ascontiguousarray(shaped.T, dtype=np.float64),
        sample_rate * factor,
        sample_rate,
        quality=quality,
    )
    down_ch = down_frames.T.astype(np.float64, copy=False)

    start = pad
    end = pad + n
    if down_ch.shape[1] < end:
        down_ch = np.pad(down_ch, ((0, 0), (0, end - down_ch.shape[1])))
    return np.ascontiguousarray(down_ch[:, start:end], dtype=np.float64)
