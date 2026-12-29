"""Serializable JSON preset schemas for instruments, FX chains, and note clips.

Layer 1 (`vibewhl.core.presets`): defines pure Pydantic schemas and pure
pattern/note/MIDI-FX helpers with zero eager imports of `fx` or `instruments`
backends. Runtime FX stage validation is registered downward from
`vibewhl.fx.chain` via ``register_fx_stage_validator()``. Multi-backend builders
live in ``vibewhl.assembly.presets`` (and ``vibewhl.fx.presets`` for FX chains).
"""

from __future__ import annotations

import importlib
import inspect
import math
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent

if TYPE_CHECKING:
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.midi_fx_rack import MidiFXRack

MACRO_NAMES: tuple[str, ...] = tuple(f"macro_{i}" for i in range(1, 9))

PresetKind = Literal[
    "synth",
    "drum_kit",
    "drum_synth",
    "sampler",
    "wavetable",
    "fx_chain",
    "audio_effect_rack",
    "midi_fx_chain",
    "midi_fx_rack",
    "clip",
    "sfz",
    "sfz_instrument",
    "soundfont",
    "pattern",
    "beat_slicer",
    "instrument_rack",
    "granular",
    "multi_zone_sampler",
    "subtractive_synth",
    "subtractive",
    "fm_synth",
    "fm",
    "drawbar_organ",
    "physical_synth",
    "physical",
    "spectral_synth",
    "spectral",
    "electric_piano",
    "modular_synth",
    "studio_instrument",
    "channel_strip",
    "bus_strip",
]

_FX_STAGE_VALIDATOR: Callable[[FXStageSpec], None] | None = None


def register_fx_stage_validator(validator: Callable[[FXStageSpec], None]) -> None:
    """Register the runtime validator for ``FXStageSpec`` (called by ``vibewhl.fx.chain``)."""
    global _FX_STAGE_VALIDATOR
    _FX_STAGE_VALIDATOR = validator


def _is_json_safe(value: Any) -> bool:
    """Return True if ``value`` is composed solely of JSON-safe primitives/containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _is_json_safe(v) for k, v in value.items())
    return False


ALLOWED_MIDI_FX_STAGES: frozenset[str] = frozenset(
    {
        "arpeggiator",
        "chord_generator",
        "scale_quantizer",
        "velocity_processor",
        "note_length",
        "random_probability",
        "humanizer",
        "note_chop",
        "note_flam",
        "note_echo",
        "pitch_transpose",
        "note_filter",
        "cc_mapper",
        "euclidean_generator",
        "strum",
        "melody_generator",
        "chord_stacks",
        "rhythm_generator",
        "cc_modulator",
        "quantize",
        "groove",
        "mpe_expression",
        "note_adder",
        "midi_bloom",
        "midi_rain",
        "midi_stamp",
        "note_random",
        "super_midi",
        "euclid_seq",
        "step_seq",
        "arpgen",
        "bassgen",
        "cadence",
        "conductor",
        "counterpointer",
        "drift",
        "drumgen",
        "ghost",
        "harmonic_atlas",
        "lifeform",
        "markov",
        "melevolve",
        "melgen",
        "mnemosyne",
        "oracle",
        "padseq",
        "polymeter",
        "sprout",
        "worms",
        "xoxolo",
        "gater",
        "gremlin_driver",
        "ground",
        "m_mix",
        "mixgen",
        "retune",
        "sidecar",
        "t0x1c",
    }
)


class FXStageSpec(BaseModel):
    """Single serializable FXChain stage invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    mix: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_stage_and_params(self) -> FXStageSpec:
        if _FX_STAGE_VALIDATOR is None:
            from vibewhl.core._hooks import _ensure_hooks_bootstrapped

            _ensure_hooks_bootstrapped("fx")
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


class MidiFXStageSpec(BaseModel):
    """Single serializable built-in ``MidiFXChain`` stage invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    name: str | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def _validate_stage_and_params(self) -> MidiFXStageSpec:
        if self.type not in ALLOWED_MIDI_FX_STAGES:
            valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
            raise ParameterValidationError(
                f"Unknown or disallowed MidiFXChain stage '{self.type}'. Supported stages: {valid}",
                parameter="type",
                value=self.type,
                hint=f"Use a supported MidiFXChain stage: {valid}.",
            )
        if not _is_json_safe(self.params):
            raise ParameterValidationError(
                f"Non-JSON-safe parameters for MidiFXChain stage '{self.type}'.",
                parameter="params",
                hint="Ensure all parameter values are JSON-serializable finite scalars, lists, or dicts.",
            )
        from vibewhl.core._hooks import get_midi_fx_factory

        chain = get_midi_fx_factory()()
        method = getattr(chain, self.type)
        kwargs: dict[str, Any] = dict(self.params)
        kwargs["enabled"] = bool(self.enabled)
        if self.name is not None:
            kwargs["name"] = self.name
        sig = inspect.signature(method)
        if self.seed is not None and "seed" in sig.parameters:
            kwargs["seed"] = int(self.seed)
        try:
            method(**kwargs)
        except (TypeError, ValueError) as exc:
            raise ParameterValidationError(
                f"Invalid parameters for MidiFXChain stage '{self.type}': {exc}",
                parameter="params",
                value=self.params,
                hint=f"Check parameter names and ranges for MidiFXChain.{self.type}().",
            ) from exc
        return self


class MacroBindingSpec(BaseModel):
    """Serializable ``MacroBinding`` mapping a rack macro slot to a layer or rack target."""

    macro: str
    target: str
    layer: str | int | None = None
    min_value: float = 0.0
    max_value: float = 1.0
    curve: float = Field(default=1.0, gt=0.0)
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_macro(self) -> MacroBindingSpec:
        if self.macro not in MACRO_NAMES:
            raise LookupValidationError(
                f"Unknown macro slot '{self.macro}'. Expected one of: {', '.join(MACRO_NAMES)}",
                key=self.macro,
                valid_values=list(MACRO_NAMES),
                hint=f"Choose a macro slot from: {', '.join(MACRO_NAMES)}.",
            )
        if not self.target.strip():
            raise ParameterValidationError(
                "MacroBindingSpec.target must be non-empty",
                parameter="target",
                value=self.target,
                hint="Provide a non-empty parameter target path.",
            )
        return self


class RackLayerSpec(BaseModel):
    """Serializable ``RackLayer`` entry inside an ``instrument_rack`` Preset."""

    name: str
    instrument: Preset
    key_range: tuple[int, int] = (0, 127)
    velocity_range: tuple[int, int] = (0, 127)
    selector_range: tuple[int, int] = (0, 127)
    key_fade: tuple[float, float] = (0.0, 0.0)
    velocity_fade: tuple[float, float] = (0.0, 0.0)
    selector_fade: tuple[float, float] = (0.0, 0.0)
    midi_fx: list[MidiFXStageSpec] = Field(default_factory=list)
    midi_fx_seed: int = 0
    midi_fx_rack: Preset | None = None
    effects: list[FXStageSpec] = Field(default_factory=list)
    gain_db: float = 0.0
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    output_bus: str | None = None
    sends: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_zones(self) -> RackLayerSpec:
        for field_name in ("key_range", "velocity_range", "selector_range"):
            lo, hi = getattr(self, field_name)
            if not (0 <= lo <= hi <= 127):
                raise ParameterValidationError(
                    f"RackLayerSpec.{field_name} must satisfy 0 <= low <= high <= 127, got ({lo}, {hi})",
                    parameter=field_name,
                    value=(lo, hi),
                    valid_range="0 <= low <= high <= 127",
                )
        for field_name in ("key_fade", "velocity_fade", "selector_fade"):
            lo_f, hi_f = getattr(self, field_name)
            if (
                not math.isfinite(lo_f)
                or not math.isfinite(hi_f)
                or lo_f < 0.0
                or hi_f < 0.0
            ):
                raise ParameterValidationError(
                    f"RackLayerSpec.{field_name} values must be finite and >= 0.0, got ({lo_f}, {hi_f})",
                    parameter=field_name,
                    value=(lo_f, hi_f),
                    valid_range=">= 0.0 (finite)",
                )
        return self


class SendRouteSpec(BaseModel):
    """Serializable SendRoute specification preserving tap, mute, sidechain_only, and pan."""

    gain_db: float = 0.0
    tap: Literal["pre_fx", "pre_fader", "post_fader"] = "post_fader"
    mute: bool = False
    sidechain_only: bool = False
    pan: float | None = Field(default=None, ge=-1.0, le=1.0)
    pan_mode: Literal["balance", "stereo", "dual"] = "balance"
    pan_law: str | None = None
    pan_l: float | None = Field(default=None, ge=-1.0, le=1.0)
    pan_r: float | None = Field(default=None, ge=-1.0, le=1.0)


class MidiFXRackChainSpec(BaseModel):
    """Serializable parallel chain inside a MidiFXRack."""

    name: str
    midi_fx: list[MidiFXStageSpec] = Field(default_factory=list)
    midi_fx_seed: int = 0
    low_note: int = Field(default=0, ge=0, le=127)
    high_note: int = Field(default=127, ge=0, le=127)
    low_vel: int = Field(default=1, ge=0, le=127)
    high_vel: int = Field(default=127, ge=0, le=127)
    selector_min: float = Field(default=0.0, ge=0.0, le=127.0)
    selector_max: float = Field(default=127.0, ge=0.0, le=127.0)
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_zones(self) -> MidiFXRackChainSpec:
        from vibewhl.core.errors import ParameterValidationError

        if self.low_note > self.high_note:
            raise ParameterValidationError(
                f"MidiFXRackChainSpec low_note ({self.low_note}) > high_note ({self.high_note})",
                parameter="low_note",
                value=self.low_note,
            )
        if self.low_vel > self.high_vel:
            raise ParameterValidationError(
                f"MidiFXRackChainSpec low_vel ({self.low_vel}) > high_vel ({self.high_vel})",
                parameter="low_vel",
                value=self.low_vel,
            )
        if self.selector_min > self.selector_max:
            raise ParameterValidationError(
                f"MidiFXRackChainSpec selector_min ({self.selector_min}) > selector_max ({self.selector_max})",
                parameter="selector_min",
                value=self.selector_min,
            )
        return self


class MidiMacroMappingSpec(BaseModel):
    """Serializable macro knob mapping inside a MidiFXRack."""

    macro_index: int = Field(ge=0, le=7)
    chain_name: str
    stage: int | str
    param: str
    min_value: float
    max_value: float


class Preset(BaseModel):
    """Portable JSON preset capturing a sound, FX chain, instrument rack, or MIDI clip."""

    name: str
    kind: PresetKind
    tags: list[str] = Field(default_factory=list)
    instrument: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    pads: dict[int, str] = Field(default_factory=dict)
    effects: list[FXStageSpec] = Field(default_factory=list)
    layers: list[RackLayerSpec] = Field(default_factory=list)
    macros: dict[str, float] = Field(default_factory=dict)
    macro_bindings: list[MacroBindingSpec] = Field(default_factory=list)
    chain_selector: float = Field(default=0.0, ge=0.0, le=127.0)
    notes: list[NoteSpec] = Field(default_factory=list)
    tracks: dict[str, list[NoteSpec]] = Field(default_factory=dict)
    cc_events: list[CCSpec] = Field(default_factory=list)
    pitch_bends: list[PitchBendSpec] = Field(default_factory=list)
    length_beats: float | None = Field(default=None, ge=0.0)
    modulators: dict[str, dict[str, Any]] = Field(default_factory=dict)
    mod_routes: list[dict[str, Any]] = Field(default_factory=list)
    midi_fx: list[MidiFXStageSpec] = Field(default_factory=list)
    midi_fx_seed: int = 0
    midi_fx_chains: list[MidiFXRackChainSpec] = Field(default_factory=list)
    midi_macro_mappings: list[MidiMacroMappingSpec] = Field(default_factory=list)
    midi_macros: list[float] = Field(default_factory=list)


RackLayerSpec.model_rebuild()
Preset.model_rebuild()


def save_preset(preset: Preset, path: str | Path) -> Path:
    """Write a `Preset` to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_preset(path: str | Path) -> Preset:
    """Read and validate a `Preset` from JSON."""
    return Preset.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _serialize_midi_fx_value(value: Any, stage_name: str, key: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_midi_fx_value(v, stage_name, key) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _serialize_midi_fx_value(v, stage_name, key)
            for k, v in value.items()
        }
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    # Handle vibewhl.theory.Key instances in scale_quantizer cleanly.
    if hasattr(value, "tonic") and hasattr(value, "mode"):
        return f"{value.tonic} {value.mode}"
    if hasattr(value, "root") and hasattr(value, "mode"):
        return f"{value.root} {value.mode}"
    raise ParameterValidationError(
        f"Cannot serialize parameter '{key}' of MidiFXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset.",
        parameter=key,
        value=value,
        hint="Use JSON-serializable primitives, lists, dicts, or Key objects.",
    )


def _midi_fx_chain_to_specs(chain: MidiFXChain) -> list[MidiFXStageSpec]:
    specs: list[MidiFXStageSpec] = []
    for stage in chain.stages:
        stage_type = stage.method_name
        if (
            not stage._is_builtin
            or not stage_type
            or stage_type not in ALLOWED_MIDI_FX_STAGES
        ):
            raise ParameterValidationError(
                f"Cannot serialize custom or unregistered MidiFXChain stage '{stage.name}' to Preset. "
                "Use built-in declarative MidiFXChain stage methods.",
                parameter="stage",
                value=stage.name,
                hint="Replace custom Python callbacks with built-in MidiFXChain stage methods.",
            )
        serialized_params = {
            k: _serialize_midi_fx_value(v, stage_type, k)
            for k, v in stage.params.items()
        }
        specs.append(
            MidiFXStageSpec(
                type=stage_type,
                params=serialized_params,
                enabled=bool(stage.enabled),
                name=stage.name,
                seed=stage.seed,
            )
        )
    return specs


def _build_midi_fx_chain_from_specs(
    specs: list[MidiFXStageSpec],
    preset_name: str,
    *,
    seed: int = 0,
) -> MidiFXChain:
    from vibewhl.core._hooks import get_midi_fx_factory

    chain = get_midi_fx_factory()(seed=seed)
    for stage in specs:
        stage_type = stage.type
        if (
            not isinstance(stage_type, str)
            or stage_type.startswith("_")
            or stage_type not in ALLOWED_MIDI_FX_STAGES
        ):
            valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
            raise ParameterValidationError(
                f"Unknown or disallowed MidiFXChain stage '{stage_type}' in preset '{preset_name}'. "
                f"Supported stages: {valid}",
                parameter="type",
                value=stage_type,
                hint=f"Use a supported MidiFXChain stage: {valid}.",
            )
        if not _is_json_safe(stage.params):
            raise ParameterValidationError(
                f"Non-JSON-safe parameters for MidiFXChain stage '{stage_type}' in preset '{preset_name}'.",
                parameter="params",
            )
        method = getattr(chain, stage_type)
        sig = inspect.signature(method)
        kwargs: dict[str, Any] = dict(stage.params)
        kwargs["enabled"] = bool(stage.enabled)
        if stage.name is not None:
            kwargs["name"] = stage.name
        if stage.seed is not None and "seed" in sig.parameters:
            kwargs["seed"] = int(stage.seed)
        try:
            method(**kwargs)
        except (TypeError, ValueError) as exc:
            raise ParameterValidationError(
                f"Invalid parameters for MidiFXChain stage '{stage_type}' "
                f"in preset '{preset_name}': {exc}",
                parameter="params",
                value=stage.params,
            ) from exc
    return chain


def preset_from_midi_fx_chain(
    chain: MidiFXChain,
    name: str = "midi_fx_chain",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture a ``MidiFXChain`` as a lossless, JSON round-trippable ``kind='midi_fx_chain'`` Preset."""
    return chain.to_preset(name=name, tags=tags)


def build_midi_fx_chain_from_preset(preset: Preset) -> MidiFXChain:
    """Instantiate a ``MidiFXChain`` from a ``kind='midi_fx_chain'`` Preset."""
    if preset.kind != "midi_fx_chain":
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Expected kind='midi_fx_chain' Preset, got kind={preset.kind!r}.",
            parameter="kind",
            value=preset.kind,
        )
    from vibewhl.core._hooks import get_midi_fx_factory

    factory: Any = get_midi_fx_factory()
    chain_cls = factory if hasattr(factory, "from_preset") else type(factory())
    chain: MidiFXChain = chain_cls.from_preset(preset)
    return chain


def preset_from_midi_fx_rack(
    rack: MidiFXRack,
    name: str | None = None,
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture a ``MidiFXRack`` as a lossless, JSON round-trippable ``kind='midi_fx_rack'`` Preset."""
    return rack.to_preset(name=name, tags=tags)


def build_midi_fx_rack_from_preset(preset: Preset) -> MidiFXRack:
    """Instantiate a ``MidiFXRack`` from a ``kind='midi_fx_rack'`` Preset."""
    if preset.kind != "midi_fx_rack":
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Expected kind='midi_fx_rack' Preset, got kind={preset.kind!r}.",
            parameter="kind",
            value=preset.kind,
        )
    from vibewhl.core._hooks import get_midi_fx_rack_factory

    rack: MidiFXRack = get_midi_fx_rack_factory()(preset)
    return rack


def preset_from_instrument(
    instrument: Any,
    name: str | None = None,
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Serialize any playable vibewhl instrument into a lossless JSON-serializable `Preset`."""
    to_preset_fn = getattr(instrument, "to_preset", None)
    if not callable(to_preset_fn):
        raise TypeValidationError(
            f"Instrument {type(instrument).__name__} does not implement to_preset()",
            parameter="instrument",
            expected_type="instrument with to_preset()",
            actual_type=type(instrument).__name__,
            hint="Pass a playable vibewhl instrument that implements to_preset().",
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


def preset_from_pattern(
    pattern: Pattern, name: str | None = None, *, tags: list[str] | None = None
) -> Preset:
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


_COMPAT_SHIM_TARGETS: dict[str, str] = {
    "_build_chain_from_specs": "vibewhl.fx.presets",
    "_fx_chain_to_specs": "vibewhl.fx.presets",
    "_validate_preset_paths": "vibewhl.instruments._preset_validation",
    "_validate_preset_source": "vibewhl.instruments._preset_validation",
    "build_fx_chain_from_preset": "vibewhl.fx.presets",
    "build_instrument_from_preset": "vibewhl.assembly.presets",
    "fx_chain_to_specs": "vibewhl.fx.presets",
    "preset_from_fx_chain": "vibewhl.fx.presets",
}

_COMPAT_ASSEMBLY_EXPORTS: frozenset[str] = frozenset(_COMPAT_SHIM_TARGETS)


def __getattr__(name: str) -> Any:
    target_mod = _COMPAT_SHIM_TARGETS.get(name)
    if target_mod is not None:
        warnings.warn(
            f"Importing {name!r} from 'vibewhl.core.presets' is deprecated and will be removed in v0.4.0; "
            f"import it from {target_mod!r} instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        if target_mod == "vibewhl.fx.presets":
            mod = importlib.import_module("vibewhl.fx.presets")
        elif target_mod == "vibewhl.instruments._preset_validation":
            mod = importlib.import_module("vibewhl.instruments._preset_validation")
        else:
            mod = importlib.import_module("vibewhl.assembly.presets")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
