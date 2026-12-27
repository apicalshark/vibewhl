"""Shared polyphase oversampling helper for nonlinear FX processors.

Canonical implementation lives in :mod:`vibewhl.core.dsp` (Layer 1) so both
``fx`` and ``instruments`` can share it without cross-layer coupling. This
module re-exports the public symbols for backward compatibility.
"""

from __future__ import annotations

import warnings

from vibewhl.core.dsp import (
    _DEFAULT_MAX_PAD_SAMPLES,
    _SILENCE_RMS_THRESHOLD,
    VALID_OVERSAMPLE_FACTORS,
    _rms_float64,
    oversample_pad_length,
    oversampled_process,
    validate_oversample,
)
from vibewhl.core.errors import VibewhlDeprecationWarning

warnings.warn(
    "Importing from 'vibewhl.fx.oversample' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.core.dsp' or 'vibewhl.core' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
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
