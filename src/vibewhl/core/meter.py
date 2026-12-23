"""Downward compatibility re-export of canonical meter primitives from ``vibewhl.theory.meter``."""

from __future__ import annotations

from vibewhl.theory.meter import (
    VALID_DENOMINATORS,
    AccentLevel,
    MeterChange,
    MeterChangeInput,
    MeterMap,
    PolymeterOverlay,
    default_accent_grouping,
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
