"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx.chain import ALLOWED_PRESET_STAGES, SUPPORTED_FX_STAGES, FXChain
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.wavetable import WavetableSynth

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


class FXStageSpec(BaseModel):
    """Single serializable FXChain method invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_stage_and_params(self) -> FXStageSpec:
        if self.type not in SUPPORTED_FX_STAGES:
            valid = ", ".join(sorted(SUPPORTED_FX_STAGES))
            raise ValueError(
                f"Unknown FXChain stage '{self.type}'. Supported stages: {valid}"
            )
        chain = FXChain()
        method = getattr(chain, self.type)
        try:
            method(**self.params)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{self.type}': {exc}"
            ) from exc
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


_STAGE_WRAPPER_PARAMS: frozenset[str] = frozenset({"enabled", "stage_mix", "mix"})


def _is_json_safe(value: Any) -> bool:
    """Return True if ``value`` is composed solely of JSON-safe primitives/containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _is_json_safe(v) for k, v in value.items())
    return False


def _validate_stage_params(
    stage_type: str,
    method: Any,
    params: Any,
    preset_name: str,
) -> dict[str, Any]:
    """Validate that preset FX stage params are JSON-safe and accepted by ``method``."""
    if not isinstance(params, Mapping):
        raise TypeError(
            f"Invalid params for FXChain stage '{stage_type}' in preset '{preset_name}': expected a mapping."
        )
    validated: dict[str, Any] = {}
    for key, value in params.items():
        if not isinstance(key, str):
            raise TypeError(
                f"Invalid parameter name {key!r} for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
        if not _is_json_safe(value):
            raise ValueError(
                f"Non-JSON-safe parameter '{key}' for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
        validated[key] = value

    if stage_type == "convolution_reverb" and validated.get("ir_path") is not None:
        raise ValueError(
            f"Disallowed parameter 'ir_path' for FXChain stage 'convolution_reverb' in preset '{preset_name}'; "
            "use 'preset' or 'ir_name' instead."
        )

    sig = inspect.signature(method)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_kw:
        accepted = set(sig.parameters) | _STAGE_WRAPPER_PARAMS
        unknown = sorted(set(validated) - accepted)
        if unknown:
            raise ValueError(
                f"Unexpected parameter(s) {unknown} for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
    return validated


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list."""
    chain = FXChain()
    for stage in preset.effects:
        stage_type = stage.type
        if not isinstance(stage_type, str) or stage_type.startswith("_") or stage_type not in ALLOWED_PRESET_STAGES:
            valid = ", ".join(sorted(SUPPORTED_FX_STAGES))
            raise ValueError(
                f"Unknown or disallowed FXChain stage '{stage_type}' in preset '{preset.name}'. "
                f"Supported stages: {valid}"
            )
        method = getattr(chain, stage_type)
        params = _validate_stage_params(stage_type, method, stage.params, preset.name)
        try:
            method(**params)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{stage_type}' "
                f"in preset '{preset.name}': {exc}"
            ) from exc
    return chain


def _preset_path(preset: Preset) -> str | None:
    if preset.instrument:
        return preset.instrument
    for key in ("path", "sfz_path", "sf2_path", "source"):
        if preset.params.get(key):
            return str(preset.params[key])
    return None


def build_instrument_from_preset(
    preset: Preset,
) -> Synth | DrumKit | SampleInstrument | BeatSlicer | WavetableSynth | SFZInstrument | SoundFont:
    """Instantiate a vibewhl instrument from a `Preset` (synth/drum/sampler/wavetable/sfz/soundfont)."""
    if preset.kind == "synth":
        return Synth(preset.instrument or "supersaw", params=preset.params)
    if preset.kind == "drum_kit":
        return DrumKit(dict(preset.pads) if preset.pads else None)
    if preset.kind == "sampler":
        if not preset.instrument:
            raise ValueError(f"Sampler preset '{preset.name}' requires `instrument` sample ID/path.")
        return SampleInstrument(preset.instrument, **preset.params)
    if preset.kind == "beat_slicer":
        source = _preset_path(preset)
        if not source:
            raise ValueError(f"BeatSlicer preset '{preset.name}' requires `instrument` sample ID/path.")
        slicer_params = {
            k: v for k, v in preset.params.items() if k not in ("path", "sfz_path", "sf2_path", "source")
        }
        return BeatSlicer(source, **slicer_params)
    if preset.kind == "wavetable":
        return WavetableSynth(preset.instrument or "moog", **preset.params)
    if preset.kind in ("sfz", "sfz_instrument"):
        path = _preset_path(preset)
        if not path:
            raise ValueError(
                f"SFZ preset '{preset.name}' requires `instrument` (path to .sfz) or params['sfz_path']."
            )
        return SFZInstrument(path)
    if preset.kind == "soundfont":
        path = _preset_path(preset)
        if not path:
            raise ValueError(
                f"SoundFont preset '{preset.name}' requires `instrument` (path to .sf2) or params['path']."
            )
        return SoundFont(path, backend=str(preset.params.get("backend", "auto")))
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern'."
    )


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


def preset_from_pattern(pattern: Pattern, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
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
