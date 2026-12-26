"""Leaf musical note event primitives (`NoteEvent`, `NoteExpression`).

Canonical location in Layer 0 (`vibewhl.theory.events`) so `vibewhl.theory.groove`
and `vibewhl.core.timeline` can share the exact same `NoteEvent` model without
introducing an upward `theory -> core` dependency.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

__all__ = [
    "NoteEvent",
    "NoteExpression",
]


class NoteExpression(BaseModel):
    """Optional per-note MPE-style expression curves.

    Each curve is a list of ``(beat_offset_from_note_start, value)`` points:
    ``pitch`` in cents offset, ``timbre``/``pressure`` normalized to ``0.0..1.0``.
    """

    pitch: list[tuple[float, float]] = Field(default_factory=list)
    timbre: list[tuple[float, float]] = Field(default_factory=list)
    pressure: list[tuple[float, float]] = Field(default_factory=list)


class NoteEvent(BaseModel):
    """A timed musical note instruction on a Track.

    Expressive fields are appended after the original five fields with
    defaults, preserving positional construction and existing JSON.
    ``chance``/``velocity_range`` are resolved deterministically (seeded)
    by ``Pattern.resolve_chance`` at render time; ``slide`` marks this note
    as a glide/portamento target from the previous note.
    """

    pitch: int = Field(
        ge=0, le=127, description="MIDI note number (0..127) or note name (e.g. 'C4')"
    )

    @field_validator("pitch", mode="before")
    @classmethod
    def _coerce_pitch(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip()
            if s.lstrip("+-").isdigit():
                return int(s)
            from vibewhl.theory.harmony import note_to_midi

            return note_to_midi(s)
        return v

    start_beat: float = Field(ge=0.0, description="Onset time in beats (0-indexed)")
    duration_beats: float = Field(gt=0.0, description="Duration in beats")
    velocity: int = Field(
        default=100, ge=0, le=127, description="MIDI velocity (0..127)"
    )
    channel: int = Field(
        default=0, ge=0, le=15, description="MIDI channel (0..15; 9=drums)"
    )
    fine_pitch_cents: float = Field(
        default=0.0,
        ge=-2400.0,
        le=2400.0,
        description="Per-note fine pitch offset in cents",
    )
    pan: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Per-note pan (-1.0 hard L .. +1.0 hard R)",
    )
    slide: bool = Field(
        default=False, description="Glide/portamento target from previous note"
    )
    porta: bool = Field(default=False, description="Portamento (legato glide) flag")
    chance: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Seeded probability 0.0..1.0 of sounding",
    )
    velocity_range: int = Field(
        default=0, ge=0, le=127, description="Max seeded +/- velocity deviation"
    )
    mod_x: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Free per-note modulation X (0.0..1.0)"
    )
    mod_y: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Free per-note modulation Y (0.0..1.0)"
    )
    expression: NoteExpression | None = Field(
        default=None, description="Optional per-note pitch/timbre/pressure curves"
    )
    articulation: str | None = Field(
        default=None,
        description="Optional articulation name (e.g. 'staccato', 'legato', 'pizzicato')",
    )
