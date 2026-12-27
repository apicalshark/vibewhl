"""Deprecated compatibility shim for ``vibewhl.fx.modular``."""

from __future__ import annotations

import warnings

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.fx.modular import (
    FrequencySplitFX,
    MidSideFX,
    channel_utility,
    haas_delay,
    mid_side_eq,
    multiband_imager,
    track_utility,
)

warnings.warn(
    "Importing from 'vibewhl.fx.racks' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.fx.modular' or 'vibewhl.fx' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "FrequencySplitFX",
    "MidSideFX",
    "channel_utility",
    "haas_delay",
    "mid_side_eq",
    "multiband_imager",
    "track_utility",
]
