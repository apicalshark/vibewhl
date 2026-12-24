"""Shared polyphase oversampling helper for nonlinear FX processors.

Canonical implementation lives in :mod:`vibewhl.core.dsp` (Layer 1) so both
``fx`` and ``instruments`` can share it without cross-layer coupling. This
module re-exports the public symbols for backward compatibility.
"""

from __future__ import annotations

from vibewhl.core.dsp import (
    _DEFAULT_MAX_PAD_SAMPLES,
    _SILENCE_RMS_THRESHOLD,
    VALID_OVERSAMPLE_FACTORS,
    _rms_float64,
    oversample_pad_length,
    oversampled_process,
    validate_oversample,
)

__all__ = [
    "VALID_OVERSAMPLE_FACTORS",
    "_DEFAULT_MAX_PAD_SAMPLES",
    "_SILENCE_RMS_THRESHOLD",
    "_rms_float64",
    "oversample_pad_length",
    "oversampled_process",
    "validate_oversample",
]
