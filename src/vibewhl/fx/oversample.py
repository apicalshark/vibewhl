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


def _rms_float64(arr: np.ndarray) -> float:
    """Compute RMS using float64 scalar accumulation without allocating temporaries."""
    if arr.size == 0:
        return 0.0
    energy = float(np.einsum("ij,ij->", arr, arr, dtype=np.float64))
    return float(np.sqrt(energy / float(arr.size)))


def oversampled_process(
    x: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
    frames_first: bool = False,
) -> np.ndarray:
    """Process a `(channels, frames)` buffer through a nonlinear callback with `soxr` oversampling.

    - Operates in canonical `float32` buffers (matching ADR 0001) and supports any 2D
      `(channels, frames)` layout, including batched multi-band `(num_bands * 2, N)` inputs.
    - Supports `oversample` in `(1, 2, 4, 8)` (`1` runs `fn` directly at 1x sample rate).
    - Short-circuits silent inputs (RMS <= 1e-12, accumulated in `float64`) to exact zeros
      without resampling.
    - When `frames_first=True`, invokes `fn` directly on the contiguous `(frames, channels)`
      `float32` buffer produced by `soxr.resample`, avoiding full-rate transpose copies.
    - Reflection-pads buffer edges before upsampling and trims after downsampling to
      prevent `soxr` boundary click transients, returning the exact input length `N`.
    """
    factor = validate_oversample(oversample)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (channels, frames) array, got shape {arr.shape}")
    n = arr.shape[1]
    if arr.size == 0:
        return np.empty_like(arr, dtype=np.float32)

    if _rms_float64(arr) <= _SILENCE_RMS_THRESHOLD:
        return np.zeros_like(arr, dtype=np.float32)

    if factor == 1:
        if frames_first:
            frames_in = np.ascontiguousarray(arr.T, dtype=np.float32)
            out_frames = np.asarray(fn(frames_in), dtype=np.float32)
            return np.ascontiguousarray(out_frames.T, dtype=np.float32)
        out = np.asarray(fn(arr), dtype=np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)

    pad = oversample_pad_length(n, factor)
    if pad:
        work_frames = np.ascontiguousarray(
            np.pad(arr.T, ((pad, pad), (0, 0)), mode="reflect"),
            dtype=np.float32,
        )
    else:
        work_frames = np.ascontiguousarray(arr.T, dtype=np.float32)

    up_frames = soxr.resample(
        work_frames,
        sample_rate,
        sample_rate * factor,
        quality=quality,
    )
    if frames_first:
        shaped_frames = np.asarray(fn(up_frames), dtype=np.float32)
        if not shaped_frames.flags.c_contiguous:
            shaped_frames = np.ascontiguousarray(shaped_frames, dtype=np.float32)
    else:
        up_ch = np.ascontiguousarray(up_frames.T, dtype=np.float32)
        shaped_ch = np.asarray(fn(up_ch), dtype=np.float32)
        shaped_frames = np.ascontiguousarray(shaped_ch.T, dtype=np.float32)

    down_frames = soxr.resample(
        shaped_frames,
        sample_rate * factor,
        sample_rate,
        quality=quality,
    )

    start = pad
    end = pad + n
    if down_frames.shape[0] < end:
        down_frames = np.pad(down_frames, ((0, end - down_frames.shape[0]), (0, 0)))
    return np.ascontiguousarray(down_frames[start:end].T, dtype=np.float32)
