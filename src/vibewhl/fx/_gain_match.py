"""Loudness- and RMS-based gain matching helpers for bias-free FX auditioning."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.dsp import _measure_integrated_lufs
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)

GainMatchMethod = Literal["lufs", "rms"]
_VALID_GAIN_MATCH_METHODS: frozenset[str] = frozenset({"lufs", "rms"})


def _rms_dbfs(data: np.ndarray) -> float:
    if data.size == 0:
        return float("-inf")
    ms = float(np.mean(np.square(data, dtype=np.float64)))
    if ms <= 1e-20:
        return float("-inf")
    return 10.0 * math.log10(ms)


def compute_gain_match_db(
    dry: AudioBuffer,
    wet: AudioBuffer,
    *,
    method: GainMatchMethod = "lufs",
    silence_floor_db: float = -70.0,
    max_boost_db: float = 24.0,
    max_cut_db: float = 24.0,
) -> float:
    """Compute the gain offset (dB) required to match ``wet`` loudness to ``dry``.

    Uses ITU-R BS.1770 integrated LUFS when ``method='lufs'`` and automatically
    falls back to RMS for short buffers where gated LUFS is undefined. Returns
    ``0.0`` when either signal is silent (below ``silence_floor_db``).
    """
    if not isinstance(dry, AudioBuffer):
        raise TypeValidationError(
            f"dry must be an AudioBuffer, got {type(dry).__name__}",
            parameter="dry",
            expected_type="AudioBuffer",
            actual_type=type(dry).__name__,
        )
    if not isinstance(wet, AudioBuffer):
        raise TypeValidationError(
            f"wet must be an AudioBuffer, got {type(wet).__name__}",
            parameter="wet",
            expected_type="AudioBuffer",
            actual_type=type(wet).__name__,
        )
    if not isinstance(method, str):
        raise TypeValidationError(
            f"gain_match method must be a string ('lufs' or 'rms'), got {type(method).__name__}",
            parameter="method",
            expected_type="str",
            actual_type=type(method).__name__,
        )
    m = method.strip().lower()
    if m not in _VALID_GAIN_MATCH_METHODS:
        raise ParameterValidationError(
            f"gain_match method must be 'lufs' or 'rms', got {method!r}",
            parameter="method",
            value=method,
        )
    floor = validate_finite_float("silence_floor_db", silence_floor_db)
    boost_lim = validate_finite_float("max_boost_db", max_boost_db, min_value=0.0)
    cut_lim = validate_finite_float("max_cut_db", max_cut_db, min_value=0.0)

    if dry.num_samples == 0 or wet.num_samples == 0:
        return 0.0

    n = min(dry.num_samples, wet.num_samples)
    dry_ref = (
        dry
        if dry.num_samples == n
        else AudioBuffer(dry.data[:, :n].copy(), sample_rate=dry.sample_rate)
    )
    wet_ref = (
        wet
        if wet.num_samples == n
        else AudioBuffer(wet.data[:, :n].copy(), sample_rate=wet.sample_rate)
    )

    delta_db: float | None = None
    if m == "lufs":
        dry_lufs = float(_measure_integrated_lufs(dry_ref))
        wet_lufs = float(_measure_integrated_lufs(wet_ref))
        if (
            math.isfinite(dry_lufs)
            and math.isfinite(wet_lufs)
            and dry_lufs >= floor
            and wet_lufs >= floor
        ):
            delta_db = dry_lufs - wet_lufs

    if delta_db is None:
        dry_rms = _rms_dbfs(dry_ref.data)
        wet_rms = _rms_dbfs(wet_ref.data)
        if (
            not math.isfinite(dry_rms)
            or not math.isfinite(wet_rms)
            or dry_rms < floor
            or wet_rms < floor
        ):
            return 0.0
        delta_db = dry_rms - wet_rms

    lo = -cut_lim
    hi = boost_lim
    return float(max(lo, min(hi, delta_db)))


def apply_gain_match(
    dry: AudioBuffer,
    wet: AudioBuffer,
    *,
    method: GainMatchMethod = "lufs",
    silence_floor_db: float = -70.0,
    max_boost_db: float = 24.0,
    max_cut_db: float = 24.0,
) -> AudioBuffer:
    """Return ``wet`` gain-matched to ``dry`` loudness without modifying silence."""
    delta_db = compute_gain_match_db(
        dry,
        wet,
        method=method,
        silence_floor_db=silence_floor_db,
        max_boost_db=max_boost_db,
        max_cut_db=max_cut_db,
    )
    if abs(delta_db) < 1e-4:
        return wet
    return wet.apply_gain_db(delta_db)


__all__ = [
    "GainMatchMethod",
    "apply_gain_match",
    "compute_gain_match_db",
]
