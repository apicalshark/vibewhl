"""Downward compatibility re-export of canonical meter primitives from ``vibewhl.theory.meter``."""

from __future__ import annotations

import warnings

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.theory.meter import (
    VALID_DENOMINATORS,
    AccentLevel,
    MeterChange,
    MeterChangeInput,
    MeterMap,
    PolymeterOverlay,
    default_accent_grouping,
)

warnings.warn(
    "Importing from 'vibewhl.core.meter' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.theory.meter' or 'vibewhl.theory' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "VALID_DENOMINATORS",
    "AccentLevel",
    "MeterChange",
    "MeterChangeInput",
    "MeterMap",
    "PolymeterOverlay",
    "default_accent_grouping",
]
