"""Role-to-preset mapper and Piano Roll note helpers.

Layer 1 (`vibewhl.core.workflow`): pure role mapping and note utilities.
``create_studio_session`` lives in ``vibewhl.assembly.workflow`` and is
resolved lazily here for backward compatibility.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vibewhl.core.midi_fx import chop_notes, flam_notes
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import NoteEvent

__all__ = [
    "RoleSpec",
    "chop_notes",
    "flam_notes",
    "humanize_notes",
    "preset_for_role",
]


@dataclass(frozen=True)
class RoleSpec:
    """Recommended instrument, channel FX chain, bus, and pan for a musical role."""

    role: str
    synth_preset: str
    chain_preset: str
    bus: str
    pan: float = 0.0


_ROLE_MAP: tuple[tuple[tuple[str, ...], RoleSpec], ...] = (
    (
        ("sub", "808"),
        RoleSpec("sub", "sub_bass", "sub_glue", "bass", 0.0),
    ),
    (
        ("reese",),
        RoleSpec("reese", "lynx_reese", "round_low", "bass", 0.0),
    ),
    (
        ("bass",),
        RoleSpec("bass", "grit_saw_bass", "round_low", "bass", 0.0),
    ),
    (
        ("piano", "keys", "epiano", "rhodes"),
        RoleSpec("keys", "rave_piano", "glass_keys", "keys", -0.12),
    ),
    (
        ("pad", "strings", "choir", "juno"),
        RoleSpec("pad", "lynx_pad", "soft_felt", "keys", 0.0),
    ),
    (
        ("bell", "celesta", "music_box", "mallet", "marimba", "glock"),
        RoleSpec("bell", "lynx_bell", "glass_keys", "leads", 0.16),
    ),
    (
        ("pluck", "arp", "chip"),
        RoleSpec("pluck", "lynx_pluck", "wide_stage", "leads", 0.14),
    ),
    (
        ("guitar", "gtr"),
        RoleSpec("guitar", "overdrive_guitar", "growl", "keys", 0.0),
    ),
    (
        ("supersaw", "saw", "lead", "melody", "vocal"),
        RoleSpec("lead", "lynx_lead", "wide_stage", "leads", 0.15),
    ),
)


def preset_for_role(channel_name: str) -> RoleSpec:
    """Map a musical track/channel name to a smooth anti-harshness RoleSpec."""
    low = channel_name.strip().lower()
    for keywords, spec in _ROLE_MAP:
        if any(k in low for k in keywords):
            return spec
    return RoleSpec("lead", "lynx_lead", "wide_stage", "leads", 0.0)


def humanize_notes(
    notes: Sequence[NoteEvent],
    *,
    timing_beats: float = 0.015,
    velocity_range: int = 8,
    seed: int = 42,
) -> list[NoteEvent]:
    """Deprecated: use ``Pattern.humanize(...)`` or ``apply_groove(...)`` instead."""
    warnings.warn(
        "humanize_notes() is deprecated; use Pattern.humanize("
        "timing_beats=..., velocity_range=..., seed=...) or apply_groove() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return (
        Pattern(notes=list(notes))
        .humanize(
            timing_beats=timing_beats,
            velocity_range=velocity_range,
            seed=seed,
        )
        .notes
    )


def __getattr__(name: str) -> Any:
    if name == "create_studio_session":
        mod = importlib.import_module("vibewhl.assembly.workflow")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
