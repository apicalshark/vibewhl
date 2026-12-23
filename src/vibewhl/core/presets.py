"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx.chain import (
    ALLOWED_PRESET_STAGES,
    FX_STAGE_REGISTRY,
    SUPPORTED_FX_STAGES,
    FXChain,
)
from vibewhl.fx.master import MasterLook
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMSynth,
    SubtractiveSynth,
)
from vibewhl.instruments.sampler import BeatSlicer, MultiZoneSampler, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.wavetable import WavetableSynth

PresetKind = Literal[
    "synth",
    "subtractive",
    "fm",
    "drawbar_organ",
    "drum_kit",
    "sampler",
    "multi_zone_sampler",
    "wavetable",
    "granular",
    "fx_chain",
    "clip",
    "sfz",
    "sfz_instrument",
    "soundfont",
    "pattern",
    "beat_slicer",
]


@dataclass(frozen=True)
class _BranchFieldSpec:
    """Declarative descriptor for nested `FXChain` branch fields on rack FX stages."""

    kind: Literal["single", "list"]
    required_non_empty: bool = False


_NESTED_BRANCH_STAGE_FIELDS: dict[str, dict[str, _BranchFieldSpec]] = {
    "parallel": {"chains": _BranchFieldSpec("list", required_non_empty=True)},
    "frequency_split": {"chains": _BranchFieldSpec("list", required_non_empty=False)},
    "mid_side": {
        "mid_chain": _BranchFieldSpec("single"),
        "side_chain": _BranchFieldSpec("single"),
    },
}


def _validate_branch_entry(branch: Any, stage_type: str) -> FXChain | None:
    """Validate a single serialized/in-memory branch entry and return a dry-run placeholder."""
    if branch is None:
        return None
    if isinstance(branch, FXChain):
        return branch
    if isinstance(branch, list):
        for item in branch:
            if isinstance(item, dict):
                FXStageSpec.model_validate(item)
            elif not isinstance(item, FXStageSpec):
                raise TypeError(
                    f"Invalid parameters for FXChain stage '{stage_type}': "
                    f"unsupported branch item {type(item).__name__}"
                )
        return FXChain()
    raise TypeError(
        f"Invalid parameters for FXChain stage '{stage_type}': unsupported branch {type(branch).__name__}"
    )


def _rebuild_branch_entry(branch: Any, preset_name: str, stage_type: str) -> FXChain | None:
    """Recursively rebuild a serialized branch entry into an `FXChain | None`."""
    if branch is None:
        return None
    if isinstance(branch, FXChain):
        return branch
    if isinstance(branch, list):
        branch_specs = [
            FXStageSpec.model_validate(item) if isinstance(item, dict) else item
            for item in branch
        ]
        return _build_chain_from_specs(branch_specs, preset_name)
    raise ValueError(
        f"Unsupported {stage_type} branch entry in preset '{preset_name}': {type(branch).__name__}"
    )


class FXStageSpec(BaseModel):
    """Single serializable FXChain stage invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    mix: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_stage_and_params(self) -> FXStageSpec:
        if self.type not in SUPPORTED_FX_STAGES and self.type not in FX_STAGE_REGISTRY:
            valid = ", ".join(sorted(FX_STAGE_REGISTRY))
            raise ValueError(
                f"Unknown FXChain stage '{self.type}'. Supported stages: {valid}"
            )
        validation_params = dict(self.params)
        branch_fields = _NESTED_BRANCH_STAGE_FIELDS.get(self.type)
        if branch_fields is not None:
            for field_name, field_spec in branch_fields.items():
                raw_val = validation_params.get(field_name)
                if field_spec.kind == "list":
                    if raw_val is None:
                        if field_spec.required_non_empty:
                            raise ValueError(
                                f"Invalid parameters for FXChain stage '{self.type}': "
                                f"'{field_name}' must be a non-empty list"
                            )
                        continue
                    if not isinstance(raw_val, list):
                        raise ValueError(
                            f"Invalid parameters for FXChain stage '{self.type}': "
                            f"'{field_name}' must be a list"
                        )
                    if field_spec.required_non_empty and not raw_val:
                        raise ValueError(
                            f"Invalid parameters for FXChain stage '{self.type}': "
                            f"'{field_name}' must be a non-empty list"
                        )
                    validation_params[field_name] = [
                        _validate_branch_entry(branch, self.type) for branch in raw_val
                    ]
                else:
                    if field_name in validation_params:
                        validation_params[field_name] = _validate_branch_entry(raw_val, self.type)
        chain = FXChain()
        method = getattr(chain, self.type)
        try:
            method(**validation_params)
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
    tracks: dict[str, list[NoteSpec]] = Field(default_factory=dict)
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


def _serialize_stage_value(value: Any, stage_name: str, key: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, MasterLook):
        return value.name
    if isinstance(value, FXChain):
        return [spec.model_dump() for spec in _fx_chain_to_specs(value)]
    if isinstance(value, (list, tuple)):
        return [_serialize_stage_value(v, stage_name, key) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_stage_value(v, stage_name, key) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    raise ValueError(
        f"Cannot serialize parameter '{key}' of FXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset."
    )


def _fx_chain_to_specs(chain: FXChain) -> list[FXStageSpec]:
    specs: list[FXStageSpec] = []
    for stage in chain.stages:
        stage_type = stage.method_name
        if not stage_type or stage_type not in FX_STAGE_REGISTRY:
            raise ValueError(
                f"Cannot serialize unregistered FXChain stage '{stage.name}' to Preset. "
                "Use registered declarative FXChain stage methods."
            )
        serialized_params = {
            k: _serialize_stage_value(v, stage_type, k) for k, v in stage.params.items()
        }
        specs.append(
            FXStageSpec(
                type=stage_type,
                params=serialized_params,
                enabled=bool(stage.enabled),
                mix=float(stage.mix),
            )
        )
    return specs


def preset_from_fx_chain(
    chain: FXChain,
    name: str = "fx_chain",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture an ``FXChain`` as a lossless, JSON round-trippable ``kind='fx_chain'`` Preset."""
    return Preset(
        name=name,
        kind="fx_chain",
        tags=list(tags or []),
        effects=_fx_chain_to_specs(chain),
    )


def _build_chain_from_specs(specs: list[FXStageSpec], preset_name: str) -> FXChain:
    chain = FXChain()
    for stage in specs:
        stage_type = stage.type
        # Security allowlist: only registered FX_STAGE_REGISTRY stages are permitted.
        if (
            not isinstance(stage_type, str)
            or stage_type.startswith("_")
            or stage_type not in FX_STAGE_REGISTRY
            or (stage_type not in ALLOWED_PRESET_STAGES and stage_type not in FX_STAGE_REGISTRY)
        ):
            valid = ", ".join(sorted(FX_STAGE_REGISTRY))
            raise ValueError(
                f"Unknown or disallowed FXChain stage '{stage_type}' in preset '{preset_name}'. "
                f"Supported stages: {valid}"
            )
        method = getattr(chain, stage_type)
        branch_fields = _NESTED_BRANCH_STAGE_FIELDS.get(stage_type)
        if branch_fields is not None:
            if not isinstance(stage.params, Mapping):
                raise TypeError(
                    f"Invalid params for FXChain stage '{stage_type}' in preset '{preset_name}': expected a mapping."
                )
            sanitized_for_validation = dict(stage.params)
            rebuilt_branch_values: dict[str, Any] = {}
            for field_name, field_spec in branch_fields.items():
                if field_name not in stage.params:
                    continue
                raw_val = stage.params[field_name]
                sanitized_for_validation[field_name] = None
                if field_spec.kind == "list":
                    if raw_val is None:
                        if field_spec.required_non_empty:
                            raise ValueError(
                                f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                                f"'{field_name}' must be a non-empty list."
                            )
                        rebuilt_branch_values[field_name] = None
                    elif isinstance(raw_val, list):
                        if field_spec.required_non_empty and not raw_val:
                            raise ValueError(
                                f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                                f"'{field_name}' must be a non-empty list."
                            )
                        rebuilt_branch_values[field_name] = [
                            _rebuild_branch_entry(branch, preset_name, stage_type)
                            for branch in raw_val
                        ]
                    else:
                        raise ValueError(
                            f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                            f"'{field_name}' must be a list."
                        )
                else:
                    rebuilt_branch_values[field_name] = _rebuild_branch_entry(
                        raw_val, preset_name, stage_type
                    )
            params = _validate_stage_params(
                stage_type, method, sanitized_for_validation, preset_name
            )
            params.update(rebuilt_branch_values)
        else:
            params = _validate_stage_params(stage_type, method, stage.params, preset_name)

        before = len(chain.stages)
        try:
            method(**params)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{stage_type}' "
                f"in preset '{preset_name}': {exc}"
            ) from exc
        for slot in chain.stages[before:]:
            if "enabled" not in params:
                slot.enabled = bool(stage.enabled)
            if "stage_mix" not in params:
                slot.mix = float(stage.mix)
    return chain


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list, preserving enabled and mix."""
    return _build_chain_from_specs(preset.effects, preset.name)


def _preset_path(preset: Preset) -> str | None:
    if preset.instrument:
        return preset.instrument
    for key in ("path", "sfz_path", "sf2_path", "source"):
        if preset.params.get(key):
            return str(preset.params[key])
    return None


PlayableInstrument = (
    Synth
    | SubtractiveSynth
    | FMSynth
    | DrawbarOrgan
    | DrumKit
    | SampleInstrument
    | MultiZoneSampler
    | BeatSlicer
    | WavetableSynth
    | GranularSynth
    | SFZInstrument
    | SoundFont
)

_InstrumentPresetBuilder = Callable[[Preset, bool], PlayableInstrument]


def _build_synth_preset(preset: Preset, allow_custom_dsp: bool) -> Synth:
    return Synth.from_preset(preset, allow_custom_dsp=allow_custom_dsp)


def _wrap_simple_builder(
    builder: Callable[[Preset], PlayableInstrument],
) -> _InstrumentPresetBuilder:
    def _decode(preset: Preset, _allow_custom_dsp: bool) -> PlayableInstrument:
        return builder(preset)

    return _decode


_INSTRUMENT_PRESET_BUILDERS: dict[str, _InstrumentPresetBuilder] = {
    "synth": _build_synth_preset,
    "subtractive": _wrap_simple_builder(SubtractiveSynth.from_preset),
    "fm": _wrap_simple_builder(FMSynth.from_preset),
    "drawbar_organ": _wrap_simple_builder(DrawbarOrgan.from_preset),
    "drum_kit": _wrap_simple_builder(DrumKit.from_preset),
    "sampler": _wrap_simple_builder(SampleInstrument.from_preset),
    "multi_zone_sampler": _wrap_simple_builder(MultiZoneSampler.from_preset),
    "beat_slicer": _wrap_simple_builder(BeatSlicer.from_preset),
    "wavetable": _wrap_simple_builder(WavetableSynth.from_preset),
    "granular": _wrap_simple_builder(GranularSynth.from_preset),
    "sfz": _wrap_simple_builder(SFZInstrument.from_preset),
    "sfz_instrument": _wrap_simple_builder(SFZInstrument.from_preset),
    "soundfont": _wrap_simple_builder(SoundFont.from_preset),
}


def build_instrument_from_preset(
    preset: Preset,
    *,
    allow_custom_dsp: bool = False,
) -> PlayableInstrument:
    """Instantiate a vibewhl instrument from a `Preset` via the declarative codec registry."""
    builder = _INSTRUMENT_PRESET_BUILDERS.get(preset.kind)
    if builder is not None:
        return builder(preset, allow_custom_dsp)
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern'."
    )


def preset_from_instrument(
    instrument: PlayableInstrument,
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
    """Build a `Pattern` from a kind='pattern' (or 'clip') Preset, lanes and tracks included."""
    return Pattern(
        notes=notes_from_preset(preset),
        name=preset.name,
        cc_events=[CCEvent(**e.model_dump()) for e in preset.cc_events],
        pitch_bends=[PitchBendEvent(**e.model_dump()) for e in preset.pitch_bends],
        length_beats=preset.length_beats,
        tracks={
            track_name: [NoteEvent(**n.model_dump()) for n in lane]
            for track_name, lane in preset.tracks.items()
        },
    )


def preset_from_pattern(pattern: Pattern, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
    """Capture a `Pattern` as a small, reusable kind='pattern' Preset (JSON round-trippable)."""
    return Preset(
        name=name or pattern.name or "pattern",
        kind="pattern",
        tags=list(tags or []),
        notes=[NoteSpec(**n.model_dump()) for n in pattern.notes],
        tracks={
            track_name: [NoteSpec(**n.model_dump()) for n in lane]
            for track_name, lane in pattern.tracks.items()
        },
        cc_events=[CCSpec(**e.model_dump()) for e in pattern.cc_events],
        pitch_bends=[PitchBendSpec(**e.model_dump()) for e in pattern.pitch_bends],
        length_beats=pattern.length_beats,
    )
