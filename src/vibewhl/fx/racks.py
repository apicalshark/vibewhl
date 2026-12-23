"""Deprecated compatibility shim for ``vibewhl.fx.modular``."""

from __future__ import annotations

import warnings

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
    "Importing from 'vibewhl.fx.racks' is deprecated; import from 'vibewhl.fx.modular' "
    "or 'vibewhl.fx' instead.",
    DeprecationWarning,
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
