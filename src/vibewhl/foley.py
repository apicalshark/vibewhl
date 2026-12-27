"""Procedural foley, risers, impacts, and cartoon SFX generators.

Deprecated compatibility shim: import directly from ``vibewhl.instruments`` instead.
Scheduled for removal in v0.4.0 (ADR 0011).
"""

import warnings

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.instruments.foley import (
    FOLEY_PRESETS,
    bed_squeak,
    boing,
    cartoon_pop,
    clock_tick,
    coin_pendulum,
    metal_friction_riser,
    pitch_up_sweep,
    power_down_glitch,
    quiz_correct,
    quiz_wrong,
    render_foley,
    reverse_crash,
    reverse_suck,
    slide_whistle,
    sparkle_chime,
    squeaky_toy,
    water_drop,
    white_noise_downlifter,
    white_noise_riser,
)

warnings.warn(
    "Importing from 'vibewhl.foley' is deprecated and will be removed in v0.4.0; "
    "import directly from 'vibewhl.instruments' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "FOLEY_PRESETS",
    "bed_squeak",
    "boing",
    "cartoon_pop",
    "clock_tick",
    "coin_pendulum",
    "metal_friction_riser",
    "pitch_up_sweep",
    "power_down_glitch",
    "quiz_correct",
    "quiz_wrong",
    "render_foley",
    "reverse_crash",
    "reverse_suck",
    "slide_whistle",
    "sparkle_chime",
    "squeaky_toy",
    "water_drop",
    "white_noise_downlifter",
    "white_noise_riser",
]
