"""Serializable JSON preset schemas for instruments, FX chains, and note clips.

Layer 1 (`vibewhl.core.presets`): defines pure Pydantic schemas and pure
pattern/note helpers with zero eager imports of `fx` or `instruments` backends.
Runtime FX stage validation is registered downward from `vibewhl.fx.chain` via
``register_fx_stage_validator()``. Multi-backend builders live in
``vibewhl.assembly.presets`` (and ``vibewhl.fx.presets`` for FX chains).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent

PresetKind = Literal[
    "synth",
    "drum_kit",
    "sampler",
    "wavetable",
    "fx_chain",
    "clip",
    "sfz",
    "sfz_instrument",
    "soundfont",
    "pattern",
    "beat_slicer",
]

_FX_STAGE_VALIDATOR: Callable[[FXStageSpec], None] | None = None


def register_fx_stage_validator(validator: Callable[[FXStageSpec], None]) -> None:
    """Register the runtime validator for ``FXStageSpec`` (called by ``vibewhl.fx.chain``)."""
    global _FX_STAGE_VALIDATOR
    _FX_STAGE_VALIDATOR = validator


class FXStageSpec(BaseModel):
    """Single serializable FXChain stage invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    mix: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_stage_and_params(self) -> FXStageSpec:
        if _FX_STAGE_VALIDATOR is not None:
            _FX_STAGE_VALIDATOR(self)
        return self


class NoteSpec(BaseModel):
    """Serializable NoteEvent (mirrors NoteEvent fields incl. Phase 1A expression)."""

    pitch: int = Field(ge=0, le=127)
    start_beat: float = Field(ge=0.0)
    duration_beats: float = Field(gt=0.0)
    velocity: int = Field(default=100, ge=0, le=127)
    channel: int = Field(default=0, ge=0, le=15)
    fine_pitch_cents: float = Field(default=0.0, ge=-2400.0, le=2400.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    slide: bool = False
    porta: bool = False
    chance: float = Field(default=1.0, ge=0.0, le=1.0)
    velocity_range: int = Field(default=0, ge=0, le=127)
    mod_x: float = Field(default=0.5, ge=0.0, le=1.0)
    mod_y: float = Field(default=0.5, ge=0.0, le=1.0)
    expression: NoteExpression | None = None


class CCSpec(BaseModel):
    """Serializable CCEvent."""

    controller: int = Field(ge=0, le=127)
    value: int = Field(ge=0, le=127)
    beat: float = Field(ge=0.0)
    channel: int = Field(default=0, ge=0, le=15)


class PitchBendSpec(BaseModel):
    """Serializable PitchBendEvent."""

    semitones: float
    beat: float = Field(ge=0.0)
    channel: int = Field(default=0, ge=0, le=15)
    bend_range: float = Field(default=2.0, gt=0.0)


class Preset(BaseModel):
    """Portable JSON preset capturing a sound, FX chain, or MIDI clip."""

    name: str
    kind: PresetKind
    tags: list[str] = Field(default_factory=list)
    instrument: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    pads: dict[int, str] = Field(default_factory=dict)
    effects: list[FXStageSpec] = Field(default_factory=list)
    notes: list[NoteSpec] = Field(default_factory=list)
    cc_events: list[CCSpec] = Field(default_factory=list)
    pitch_bends: list[PitchBendSpec] = Field(default_factory=list)
    length_beats: float | None = Field(default=None, ge=0.0)


def save_preset(preset: Preset, path: str | Path) -> Path:
    """Write a `Preset` to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_preset(path: str | Path) -> Preset:
    """Read and validate a `Preset` from JSON."""
    return Preset.model_validate_json(Path(path).read_text(encoding="utf-8"))


def preset_from_instrument(
    instrument: Any,
    name: str | None = None,
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Serialize any playable vibewhl instrument into a lossless JSON-serializable `Preset`."""
    to_preset_fn = getattr(instrument, "to_preset", None)
    if not callable(to_preset_fn):
        raise TypeError(
            f"Instrument {type(instrument).__name__} does not implement to_preset()"
        )
    return to_preset_fn(name=name, tags=tags)


def notes_from_preset(preset: Preset) -> list[NoteEvent]:
    """Convert a clip preset's notes into `NoteEvent` instances (expression fields preserved)."""
    return [NoteEvent(**n.model_dump()) for n in preset.notes]


def pattern_from_preset(preset: Preset) -> Pattern:
    """Build a `Pattern` from a kind='pattern' (or 'clip') Preset, lanes included."""
    return Pattern(
        notes=notes_from_preset(preset),
        name=preset.name,
        cc_events=[CCEvent(**e.model_dump()) for e in preset.cc_events],
        pitch_bends=[PitchBendEvent(**e.model_dump()) for e in preset.pitch_bends],
        length_beats=preset.length_beats,
    )


def preset_from_pattern(
    pattern: Pattern, name: str | None = None, *, tags: list[str] | None = None
) -> Preset:
    """Capture a `Pattern` as a small, reusable kind='pattern' Preset (JSON round-trippable)."""
    return Preset(
        name=name or pattern.name or "pattern",
        kind="pattern",
        tags=list(tags or []),
        notes=[NoteSpec(**n.model_dump()) for n in pattern.notes],
        cc_events=[CCSpec(**e.model_dump()) for e in pattern.cc_events],
        pitch_bends=[PitchBendSpec(**e.model_dump()) for e in pattern.pitch_bends],
        length_beats=pattern.length_beats,
    )


_COMPAT_ASSEMBLY_EXPORTS: frozenset[str] = frozenset(
    {
        "_build_chain_from_specs",
        "_fx_chain_to_specs",
        "build_fx_chain_from_preset",
        "build_instrument_from_preset",
        "fx_chain_to_specs",
        "preset_from_fx_chain",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COMPAT_ASSEMBLY_EXPORTS:
        mod = importlib.import_module("vibewhl.assembly.presets")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
