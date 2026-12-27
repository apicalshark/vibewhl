"""Genre palettes, arrangement helpers, and genre-specific DSP/theory utilities.

Deprecated compatibility shim: import from ``vibewhl.instruments`` (palettes,
banks, world synths, hardcore kick), ``vibewhl.core`` (``build_anime_structure``),
``vibewhl.fx`` (genre FX), or ``vibewhl.theory`` (genre theory/groove helpers).
Scheduled for removal in v0.4.0 (ADR 0011).
"""

import warnings

from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.playlist import build_anime_structure
from vibewhl.fx.effects import (
    future_bass_wobble,
    stutter_glitch,
    tape_stop,
    trance_gate,
)
from vibewhl.instruments.drum_kit import synth_hardcore_kick
from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    GenrePalette,
    configure_genre_console,
    ensure_genre_banks,
    get_genre_palette,
    plan_genre_banks,
)
from vibewhl.theory import (
    MAQAM_QUARTER_TONE_CENTS,
    anime_piano_comp,
    blackadder_chord,
    jrock_strum_16th,
)

warnings.warn(
    "Importing from 'vibewhl.genres' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.instruments', 'vibewhl.core', 'vibewhl.fx', or 'vibewhl.theory' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "GENRE_PALETTES",
    "MAQAM_QUARTER_TONE_CENTS",
    "WORLD_SYNTH_PRESETS",
    "GenrePalette",
    "anime_piano_comp",
    "blackadder_chord",
    "build_anime_structure",
    "configure_genre_console",
    "ensure_genre_banks",
    "future_bass_wobble",
    "get_genre_palette",
    "jrock_strum_16th",
    "plan_genre_banks",
    "stutter_glitch",
    "synth_hardcore_kick",
    "tape_stop",
    "trance_gate",
]
