"""Shared fail-fast numeric parameter validation for ``vibewhl.fx``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE

NYQUIST_HZ: float = float(SAMPLE_RATE) / 2.0

MIN_EQ_GAIN_DB: float = -60.0
MAX_EQ_GAIN_DB: float = 60.0
MIN_GAIN_DB: float = -120.0
MAX_GAIN_DB: float = 96.0
MIN_DRIVE_DB: float = -60.0
MAX_DRIVE_DB: float = 60.0
MIN_THRESHOLD_DB: float = -120.0
MAX_THRESHOLD_DB: float = 24.0
MIN_OVERSAMPLE: int = 1
MAX_OVERSAMPLE: int = 8


def _format_interval(
    min_value: float | None,
    max_value: float | None,
    *,
    min_inclusive: bool,
    max_inclusive: bool,
    unit: str = "",
) -> str:
    left = "[" if (min_value is not None and min_inclusive) else "("
    right = "]" if (max_value is not None and max_inclusive) else ")"
    lo = "-inf" if min_value is None else f"{min_value:g}"
    hi = "+inf" if max_value is None else f"{max_value:g}"
    suffix = f" {unit}" if unit else ""
    return f"{left}{lo}, {hi}{right}{suffix}"


def _coerce_finite_float(name: str, value: Any, range_desc: str | None = None) -> float:
    if isinstance(value, bool):
        if range_desc:
            raise ValueError(
                f"{name} must be a finite number in {range_desc}, got {value!r}"
            )
        raise ValueError(f"{name} must be a finite number, got {value!r}")  # noqa: TRY004
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        if range_desc:
            raise ValueError(
                f"{name} must be a finite number in {range_desc}, got {value!r}"
            ) from exc
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(val):
        if range_desc:
            raise ValueError(
                f"{name} must be a finite number in {range_desc}, got {value!r}"
            )
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def validate_finite(name: str, value: Any, *, unit: str = "") -> float:
    """Validate that ``value`` is a finite real number."""
    range_desc = f"(-inf, +inf) {unit}".strip() if unit else "(-inf, +inf)"
    return _coerce_finite_float(name, value, range_desc)


def validate_range(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
    unit: str = "",
) -> float:
    """Validate that ``value`` is finite and within the specified numeric interval."""
    range_desc = _format_interval(
        min_value,
        max_value,
        min_inclusive=min_inclusive,
        max_inclusive=max_inclusive,
        unit=unit,
    )
    val = _coerce_finite_float(name, value, range_desc)
    if min_value is not None:
        if min_inclusive and val < min_value:
            raise ValueError(f"{name} must be in {range_desc}, got {value!r}")
        if not min_inclusive and val <= min_value:
            raise ValueError(f"{name} must be in {range_desc}, got {value!r}")
    if max_value is not None:
        if max_inclusive and val > max_value:
            raise ValueError(f"{name} must be in {range_desc}, got {value!r}")
        if not max_inclusive and val >= max_value:
            raise ValueError(f"{name} must be in {range_desc}, got {value!r}")
    return val


def validate_hz(
    name: str,
    value: Any,
    *,
    min_hz: float = 0.0,
    max_hz: float = NYQUIST_HZ,
    allow_zero: bool = False,
) -> float:
    """Validate a frequency in Hz strictly below Nyquist."""
    return validate_range(
        name,
        value,
        min_value=min_hz,
        max_value=max_hz,
        min_inclusive=allow_zero,
        max_inclusive=False,
        unit="Hz",
    )


def validate_db(
    name: str,
    value: Any,
    *,
    min_db: float = MIN_EQ_GAIN_DB,
    max_db: float = MAX_EQ_GAIN_DB,
) -> float:
    """Validate a decibel gain/threshold value within safe finite bounds."""
    return validate_range(
        name,
        value,
        min_value=min_db,
        max_value=max_db,
        min_inclusive=True,
        max_inclusive=True,
        unit="dB",
    )


def validate_drive_db(
    name: str,
    value: Any,
    *,
    min_db: float = MIN_DRIVE_DB,
    max_db: float = MAX_DRIVE_DB,
) -> float:
    """Validate a saturation/distortion drive amount in dB."""
    return validate_db(name, value, min_db=min_db, max_db=max_db)


def validate_ratio(
    name: str,
    value: Any,
    *,
    min_ratio: float = 1.0,
    max_ratio: float | None = None,
) -> float:
    """Validate a compressor/dynamics ratio at or above ``min_ratio`` (default ``1.0``)."""
    return validate_range(
        name,
        value,
        min_value=min_ratio,
        max_value=max_ratio,
        min_inclusive=True,
        max_inclusive=max_ratio is not None,
    )


def validate_bpm(name: str, value: Any) -> float:
    """Validate a strictly positive finite tempo in BPM."""
    return validate_range(
        name,
        value,
        min_value=0.0,
        max_value=None,
        min_inclusive=False,
        max_inclusive=False,
        unit="BPM",
    )


def validate_time(
    name: str,
    value: Any,
    *,
    allow_zero: bool = True,
    unit: str = "",
) -> float:
    """Validate a non-negative (or strictly positive) finite time constant."""
    return validate_range(
        name,
        value,
        min_value=0.0,
        max_value=None,
        min_inclusive=allow_zero,
        max_inclusive=False,
        unit=unit,
    )


def validate_positive(name: str, value: Any, *, unit: str = "") -> float:
    """Validate a strictly positive finite number."""
    return validate_range(
        name,
        value,
        min_value=0.0,
        max_value=None,
        min_inclusive=False,
        max_inclusive=False,
        unit=unit,
    )


def validate_non_negative(name: str, value: Any, *, unit: str = "") -> float:
    """Validate a non-negative finite number."""
    return validate_range(
        name,
        value,
        min_value=0.0,
        max_value=None,
        min_inclusive=True,
        max_inclusive=False,
        unit=unit,
    )


def validate_int_range(
    name: str,
    value: Any,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Validate an integer parameter within ``[min_value, max_value]``."""
    range_desc = f"[{min_value}, {max_value}]"
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in {range_desc}, got {value!r}")  # noqa: TRY004
    ival = int(value)
    if ival < min_value or ival > max_value:
        raise ValueError(f"{name} must be an integer in {range_desc}, got {value!r}")
    return ival
