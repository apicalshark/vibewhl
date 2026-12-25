"""Shared adaptive Kaiser FIR design and reflect-padded convolution core for EQ processors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import oaconvolve

from vibewhl.core.buffer import SAMPLE_RATE


def adaptive_taps_for_bands(
    base_taps: int,
    bands: Sequence[Any] | None,
    transition_oct: float | None = None,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> int:
    """Increase odd FIR tap count when narrow low-end bands require finer frequency resolution.

    Supports both ``linear_phase_eq`` dict band specs and ``ParametricEQBand`` objects
    across all 9 parametric EQ shapes. ``base_taps`` acts as a minimum floor, capped at 32769.
    """
    needed = max(33, int(base_taps))
    if not bands:
        return needed | 1
    fs = float(sample_rate)
    for spec in bands:
        if isinstance(spec, dict):
            raw_freq = spec.get("freq_hz", spec.get("cutoff_hz"))
            btype = str(
                spec.get("type", spec.get("kind", spec.get("shape", "")))
            ).lower()
            raw_q = spec.get("q", None)
            raw_order = spec.get("order", 2)
            enabled = spec.get("enabled", True)
        else:
            raw_freq = getattr(spec, "freq_hz", None)
            btype = str(getattr(spec, "shape", "")).lower()
            raw_q = getattr(spec, "q", None)
            raw_order = getattr(spec, "order", 2)
            enabled = getattr(spec, "enabled", True)

        if not enabled or raw_freq is None:
            continue
        try:
            freq_hz = float(raw_freq)
        except (TypeError, ValueError):
            continue
        if freq_hz <= 0.0:
            continue

        if btype in ("peak", "bell", "bandpass", "notch"):
            q = max(0.05, float(raw_q) if raw_q is not None else 1.0)
            bw_hz = freq_hz / q
            est = int(np.ceil(12.0 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)
        elif btype in ("highpass", "lowpass", "low_cut", "high_cut"):
            if transition_oct is not None:
                bw_hz = freq_hz * max(0.05, (2.0 ** float(transition_oct)) - 1.0)
            else:
                order = max(1.0, float(raw_order))
                bw_hz = freq_hz / (0.5 * order)
            est = int(np.ceil(3.5 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)
        elif btype in ("low_shelf", "high_shelf", "tilt_shelf"):
            q = max(0.05, float(raw_q) if raw_q is not None else 0.707)
            bw_hz = freq_hz / q
            est = int(np.ceil(3.0 * fs / max(bw_hz, 4.0)))
            needed = max(needed, est)

    needed = min(32769, max(33, needed))
    if needed % 2 == 0:
        needed += 1
    return needed


def design_linear_phase_fir(mag_response: np.ndarray, taps: int) -> np.ndarray:
    """Build a symmetric zero-phase FIR kernel of odd length ``taps`` using a Kaiser window."""
    nfft = (mag_response.size - 1) * 2
    ir_full = irfft(mag_response, n=nfft)
    half = taps // 2
    ir_centered = np.concatenate([ir_full[-half:], ir_full[: half + 1]])
    window = np.kaiser(taps, beta=8.6)
    return (ir_centered * window).astype(np.float64)


def design_minimum_phase_fir(mag_response: np.ndarray, taps: int) -> np.ndarray:
    """Build a causal minimum-phase FIR kernel of length ``taps`` via real cepstrum + Kaiser taper."""
    nfft = (mag_response.size - 1) * 2
    log_mag = np.log(np.maximum(mag_response, 1e-6))
    cepstrum = irfft(log_mag, n=nfft)
    win = np.zeros(nfft, dtype=np.float64)
    win[0] = 1.0
    win[1 : nfft // 2] = 2.0
    if nfft % 2 == 0:
        win[nfft // 2] = 1.0
    min_phase_spec = np.exp(rfft(cepstrum * win, n=nfft))
    ir_full = irfft(min_phase_spec, n=nfft)
    kernel = ir_full[:taps].copy()
    taper_len = max(16, taps // 8)
    taper = np.kaiser(2 * taper_len, beta=8.6)[taper_len:]
    kernel[-taper_len:] *= taper
    return kernel.astype(np.float64)


def apply_fir_channel(
    x: np.ndarray, kernel: np.ndarray, *, zero_phase: bool
) -> np.ndarray:
    """Convolve a 1D signal with ``kernel`` using reflect padding to prevent edge clicks."""
    n = x.size
    if n == 0:
        return x.copy()
    klen = kernel.size
    if zero_phase:
        half = klen // 2
        pad_len = min(half, max(0, n - 1))
        if pad_len > 0:
            x_pad = (
                np.pad(x, (pad_len, pad_len), mode="reflect")
                if n > 1
                else np.pad(x, (pad_len, pad_len), mode="edge")
            )
        else:
            x_pad = x
        if pad_len < half:
            extra = half - pad_len
            x_pad = np.pad(x_pad, (extra, extra), mode="constant")
        conv = oaconvolve(x_pad, kernel, mode="same")
        return conv[half : half + n]
    pad_len = min(klen - 1, max(0, n - 1))
    if pad_len > 0:
        x_pad = np.pad(x, (pad_len, 0), mode="reflect")
    else:
        x_pad = x
    conv = oaconvolve(x_pad, kernel, mode="full")
    return conv[pad_len : pad_len + n]
