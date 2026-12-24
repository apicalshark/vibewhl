"""Shared RBJ Audio EQ Cookbook biquad coefficient builders (internal leaf module)."""

from __future__ import annotations

from typing import Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE

BiquadFilterType = Literal[
    "lowpass", "highpass", "bandpass", "notch", "peak", "low_shelf", "high_shelf"
]
_GAIN_FILTER_TYPES = frozenset({"peak", "low_shelf", "high_shelf"})


def rbj_biquad_coeffs(
    filter_type: BiquadFilterType,
    fc_hz: float,
    *,
    q: float = 0.7071067811865476,
    gain_db: float = 0.0,
    slope: float = 1.0,
    fs: float = SAMPLE_RATE,
    fc_min: float = 20.0,
    fc_max_ratio: float = 0.45,
    q_min: float = 0.1,
    q_max: float | None = None,
    bypass_db: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute normalized RBJ biquad coefficients ``(b0, b1, b2, a1, a2)`` with ``a0 == 1``."""
    if (
        filter_type in _GAIN_FILTER_TYPES
        and bypass_db is not None
        and abs(gain_db) < bypass_db
    ):
        return (1.0, 0.0, 0.0, 0.0, 0.0)

    fc = float(np.clip(fc_hz, fc_min, fs * fc_max_ratio))
    q_val = max(q_min, float(q))
    if q_max is not None:
        q_val = min(q_max, q_val)

    w0 = 2.0 * np.pi * fc / fs
    cos_w0 = float(np.cos(w0))
    sin_w0 = float(np.sin(w0))

    if filter_type in ("lowpass", "highpass", "bandpass", "notch"):
        alpha = sin_w0 / (2.0 * q_val)
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
        if filter_type == "lowpass":
            b1 = 1.0 - cos_w0
            b0 = b2 = b1 * 0.5
        elif filter_type == "highpass":
            b0 = b2 = (1.0 + cos_w0) * 0.5
            b1 = -(1.0 + cos_w0)
        elif filter_type == "bandpass":
            b0, b1, b2 = alpha, 0.0, -alpha
        else:
            b0, b1, b2 = 1.0, -2.0 * cos_w0, 1.0
    elif filter_type == "peak":
        a_lin = 10.0 ** (float(gain_db) / 40.0)
        alpha = sin_w0 / (2.0 * q_val)
        b0, b1, b2 = 1.0 + alpha * a_lin, -2.0 * cos_w0, 1.0 - alpha * a_lin
        a0, a1, a2 = 1.0 + alpha / a_lin, -2.0 * cos_w0, 1.0 - alpha / a_lin
    elif filter_type in ("low_shelf", "high_shelf"):
        a_lin = 10.0 ** (float(gain_db) / 40.0)
        alpha = (
            sin_w0
            * 0.5
            * float(
                np.sqrt(max(1e-6, (a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0))
            )
        )
        two_sqrt_a_alpha = 2.0 * float(np.sqrt(a_lin)) * alpha
        ap1, am1 = a_lin + 1.0, a_lin - 1.0
        sign = 1.0 if filter_type == "high_shelf" else -1.0
        am1_cos, ap1_cos = sign * am1 * cos_w0, sign * ap1 * cos_w0
        b0 = a_lin * (ap1 + am1_cos + two_sqrt_a_alpha)
        b1 = -2.0 * sign * a_lin * (am1 + ap1_cos)
        b2 = a_lin * (ap1 + am1_cos - two_sqrt_a_alpha)
        a0 = ap1 - am1_cos + two_sqrt_a_alpha
        a1 = 2.0 * sign * (am1 - ap1_cos)
        a2 = ap1 - am1_cos - two_sqrt_a_alpha
    else:
        raise ValueError(f"Unknown RBJ biquad filter type {filter_type!r}.")

    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def coeffs_to_ba(
    coeffs: tuple[float, float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Format normalized ``(b0, b1, b2, a1, a2)`` as a ``(b, a)`` tuple."""
    b0, b1, b2, a1, a2 = coeffs
    return np.array([b0, b1, b2], dtype=np.float64), np.array(
        [1.0, a1, a2], dtype=np.float64
    )


def coeffs_to_sos_row(coeffs: tuple[float, float, float, float, float]) -> np.ndarray:
    """Format normalized ``(b0, b1, b2, a1, a2)`` as a 1D 6-element SOS row."""
    b0, b1, b2, a1, a2 = coeffs
    return np.array([b0, b1, b2, 1.0, a1, a2], dtype=np.float64)


def coeffs_to_sos(
    coeffs: tuple[float, float, float, float, float], *, sections: int = 1
) -> np.ndarray:
    """Format normalized ``(b0, b1, b2, a1, a2)`` as a 2D ``(sections, 6)`` SOS array."""
    b0, b1, b2, a1, a2 = coeffs
    row = np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)
    return row if sections <= 1 else np.repeat(row, sections, axis=0)


def _rbj_section_coeffs(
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
        b0 = (k / denom) if kind == 3 else (1.0 / denom)
        b1 = b0.copy() if kind == 3 else -b0
        zeros = np.zeros_like(fc)
        return b0, b1, zeros, a1, zeros.copy()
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


def rbj_section_coeffs_var_q(
    fc_per_sample: np.ndarray, kind: int, q_per_sample: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RBJ section coefficients with per-sample Q. kind: 0=LP2, 1=HP2, 2=BP2, 3=LP1, 4=HP1, 5=BRF2."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    if kind in (3, 4):
        k = np.tan(w0 * 0.5)
        denom = 1.0 + k
        a1 = (k - 1.0) / denom
        b0 = (k / denom) if kind == 3 else (1.0 / denom)
        b1 = b0.copy() if kind == 3 else -b0
        zeros = np.zeros_like(fc)
        return b0, b1, zeros, a1, zeros.copy()
    q = np.maximum(0.05, np.asarray(q_per_sample, dtype=np.float64))
    alpha = np.sin(w0) / (2.0 * q)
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


def rbj_peaking_coeffs(
    fc_per_sample: np.ndarray,
    gain_db_per_sample: np.ndarray,
    q_per_sample: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-sample RBJ peaking EQ coefficients matching Pedalboard PeakFilter."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    q = np.maximum(0.05, np.asarray(q_per_sample, dtype=np.float64))
    gain_db = np.asarray(gain_db_per_sample, dtype=np.float64)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    amp = np.power(10.0, gain_db / 40.0)
    a0 = 1.0 + alpha / amp
    b0 = (1.0 + alpha * amp) / a0
    b1 = (-2.0 * cos_w0) / a0
    b2 = (1.0 - alpha * amp) / a0
    a1 = b1
    a2 = (1.0 - alpha / amp) / a0
    return b0, b1, b2, a1, a2


def rbj_low_shelf_coeffs(
    fc_per_sample: np.ndarray,
    gain_db_per_sample: np.ndarray,
    q_per_sample: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-sample RBJ/JUCE low-shelf coefficients matching Pedalboard LowShelfFilter."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    q = np.maximum(0.05, np.asarray(q_per_sample, dtype=np.float64))
    gain_db = np.asarray(gain_db_per_sample, dtype=np.float64)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    amp = np.power(10.0, gain_db / 40.0)
    two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha
    a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    b0 = (amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0
    b1 = (2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)) / a0
    b2 = (amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0
    a1 = (-2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)) / a0
    a2 = ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0
    return b0, b1, b2, a1, a2


def rbj_high_shelf_coeffs(
    fc_per_sample: np.ndarray,
    gain_db_per_sample: np.ndarray,
    q_per_sample: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-sample RBJ/JUCE high-shelf coefficients matching Pedalboard HighShelfFilter."""
    fc = np.clip(np.asarray(fc_per_sample, dtype=np.float64), 20.0, SAMPLE_RATE * 0.45)
    q = np.maximum(0.05, np.asarray(q_per_sample, dtype=np.float64))
    gain_db = np.asarray(gain_db_per_sample, dtype=np.float64)
    w0 = 2.0 * np.pi * fc / SAMPLE_RATE
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    amp = np.power(10.0, gain_db / 40.0)
    two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha
    a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    b0 = (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0
    b1 = (-2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)) / a0
    b2 = (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0
    a1 = (2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)) / a0
    a2 = ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0
    return b0, b1, b2, a1, a2
