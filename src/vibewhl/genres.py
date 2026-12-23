"""Deprecated compatibility shim for genre palettes and genre-specific utilities.

Import from ``vibewhl.instruments``, ``vibewhl.core``, ``vibewhl.fx``, or
``vibewhl.theory`` instead. Scheduled for removal in ``v0.4.0``.
"""

from __future__ import annotations

import warnings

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
    "import from 'vibewhl.instruments' (or 'vibewhl.core', 'vibewhl.fx', "
    "'vibewhl.theory' for non-instrument helpers) instead.",
    DeprecationWarning,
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
