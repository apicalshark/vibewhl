"""Re-export of core meter primitives (`MeterChange`, `MeterMap`, `PolymeterOverlay`).

The canonical implementation lives in ``vibewhl.core.meter`` so ``vibewhl.core.timeline``
can embed ``MeterMap`` without introducing a circular dependency on ``vibewhl.theory``.
"""

from __future__ import annotations

from vibewhl.core.meter import (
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
