"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx.chain import (
    ALLOWED_PRESET_STAGES,
    FX_STAGE_REGISTRY,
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
from vibewhl.instruments.rack import MACRO_NAMES, InstrumentRack
from vibewhl.instruments.sampler import BeatSlicer, MultiZoneSampler, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.wavetable import WavetableSynth

PresetKind = Literal[
    "synth",
    "drum_kit",
    "sampler",
    "wavetable",
    "fx_chain",
    "midi_fx_chain",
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
    "fm_synth",
    "drawbar_organ",
]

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
        if (
            not isinstance(self.type, str)
            or self.type.startswith("_")
            or self.type not in FX_STAGE_REGISTRY
            or (self.type not in ALLOWED_PRESET_STAGES and self.type not in FX_STAGE_REGISTRY)
        ):
            valid = ", ".join(sorted(FX_STAGE_REGISTRY))
            raise ValueError(
                f"Unknown FXChain stage '{self.type}'. Supported stages: {valid}"
            )
        if self.type == "parallel":
            raw_chains = self.params.get("chains", [])
            if not isinstance(raw_chains, list) or not raw_chains:
                raise ValueError(
                    "Invalid parameters for FXChain stage 'parallel': 'chains' must be a non-empty list"
                )
            for branch in raw_chains:
                if branch is None or isinstance(branch, FXChain):
                    continue
                if isinstance(branch, list):
                    for item in branch:
                        if isinstance(item, dict):
                            FXStageSpec.model_validate(item)
                        elif not isinstance(item, FXStageSpec):
                            raise TypeError(
                                f"Invalid parameters for FXChain stage 'parallel': unsupported branch item {type(item).__name__}"
                            )
                else:
                    raise TypeError(
                        f"Invalid parameters for FXChain stage 'parallel': unsupported branch {type(branch).__name__}"
                    )
            return self
        chain = FXChain()
        method = getattr(chain, self.type)
        try:
            validated_params = _validate_stage_params(
                self.type, method, self.params, preset_name="<stage>"
            )
            method(**validated_params)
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
            raise ValueError(
                f"Unknown or disallowed MidiFXChain stage '{self.type}'. Supported stages: {valid}"
            )
        if not _is_json_safe(self.params):
            raise ValueError(
                f"Non-JSON-safe parameters for MidiFXChain stage '{self.type}'."
            )
        chain = MidiFXChain()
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
            raise ValueError(
                f"Invalid parameters for MidiFXChain stage '{self.type}': {exc}"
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
            raise ValueError(
                f"Unknown macro slot '{self.macro}'. Expected one of: {', '.join(MACRO_NAMES)}"
            )
        if not self.target.strip():
            raise ValueError("MacroBindingSpec.target must be non-empty")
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
    effects: list[FXStageSpec] = Field(default_factory=list)
    gain_db: float = 0.0
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False

    @model_validator(mode="after")
    def _validate_zones(self) -> RackLayerSpec:
        for field_name in ("key_range", "velocity_range", "selector_range"):
            lo, hi = getattr(self, field_name)
            if not (0 <= lo <= hi <= 127):
                raise ValueError(
                    f"RackLayerSpec.{field_name} must satisfy 0 <= low <= high <= 127, got ({lo}, {hi})"
                )
        for field_name in ("key_fade", "velocity_fade", "selector_fade"):
            lo_f, hi_f = getattr(self, field_name)
            if lo_f < 0.0 or hi_f < 0.0:
                raise ValueError(
                    f"RackLayerSpec.{field_name} values must be >= 0.0, got ({lo_f}, {hi_f})"
                )
        return self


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
    cc_events: list[CCSpec] = Field(default_factory=list)
    pitch_bends: list[PitchBendSpec] = Field(default_factory=list)
    length_beats: float | None = Field(default=None, ge=0.0)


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
        if stage_type == "parallel":
            raw_chains = stage.params.get("chains", [])
            rebuilt_branches: list[FXChain | None] = []
            for branch in raw_chains:
                if branch is None:
                    rebuilt_branches.append(None)
                elif isinstance(branch, FXChain):
                    rebuilt_branches.append(branch)
                elif isinstance(branch, list):
                    branch_specs = [
                        FXStageSpec.model_validate(item) if isinstance(item, dict) else item
                        for item in branch
                    ]
                    rebuilt_branches.append(_build_chain_from_specs(branch_specs, preset_name))
                else:
                    raise ValueError(
                        f"Unsupported parallel branch entry in preset '{preset_name}': {type(branch).__name__}"
                    )
            chain.parallel(
                rebuilt_branches,
                weights=stage.params.get("weights"),
                enabled=stage.enabled,
                mix=stage.mix,
            )
            continue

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


def _serialize_midi_fx_value(value: Any, stage_name: str, key: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_midi_fx_value(v, stage_name, key) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_midi_fx_value(v, stage_name, key) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    # Handle vibewhl.theory.Key instances in scale_quantizer cleanly.
    if hasattr(value, "tonic") and hasattr(value, "mode"):
        return f"{value.tonic} {value.mode}"
    if hasattr(value, "root") and hasattr(value, "mode"):
        return f"{value.root} {value.mode}"
    raise ValueError(
        f"Cannot serialize parameter '{key}' of MidiFXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset."
    )


def _midi_fx_chain_to_specs(chain: MidiFXChain) -> list[MidiFXStageSpec]:
    specs: list[MidiFXStageSpec] = []
    for stage in chain.stages:
        stage_type = stage.method_name
        if not stage._is_builtin or not stage_type or stage_type not in ALLOWED_MIDI_FX_STAGES:
            raise ValueError(
                f"Cannot serialize custom or unregistered MidiFXChain stage '{stage.name}' to Preset. "
                "Use built-in declarative MidiFXChain stage methods."
            )
        serialized_params = {
            k: _serialize_midi_fx_value(v, stage_type, k) for k, v in stage.params.items()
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
    chain = MidiFXChain(seed=seed)
    for stage in specs:
        stage_type = stage.type
        if (
            not isinstance(stage_type, str)
            or stage_type.startswith("_")
            or stage_type not in ALLOWED_MIDI_FX_STAGES
        ):
            valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
            raise ValueError(
                f"Unknown or disallowed MidiFXChain stage '{stage_type}' in preset '{preset_name}'. "
                f"Supported stages: {valid}"
            )
        if not _is_json_safe(stage.params):
            raise ValueError(
                f"Non-JSON-safe parameters for MidiFXChain stage '{stage_type}' in preset '{preset_name}'."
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
            raise ValueError(
                f"Invalid parameters for MidiFXChain stage '{stage_type}' "
                f"in preset '{preset_name}': {exc}"
            ) from exc
    return chain


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list, preserving enabled and mix."""
    return _build_chain_from_specs(preset.effects, preset.name)


_FALLBACK_PATH_KEYS: tuple[str, ...] = ("path", "sfz_path", "sf2_path", "source")


def _looks_like_filesystem_path(source: str) -> bool:
    """Return True if ``source`` uses filesystem path syntax rather than a registry/bundled ID."""
    stripped = source.strip()
    if not stripped:
        return True
    if stripped in (".", ".."):
        return True
    if stripped.startswith(("/", "\\", "~", "./", "../", ".\\", "..\\")):
        return True
    if "\\" in stripped:
        return True
    if PurePosixPath(stripped).is_absolute() or PureWindowsPath(stripped).drive:
        return True
    parts = stripped.split("/")
    return any(part in ("", ".", "..") for part in parts)


def _is_known_bundled_source(source: str, *, kind: PresetKind) -> bool:
    """Return True if ``source`` is a known bundled or registry identifier for ``kind``.

    Does not probe arbitrary filesystem paths with ``Path.exists()``.
    """
    from vibewhl.assets import SOUNDFONT_REGISTRY, list_starter_sfz
    from vibewhl.instruments.drum_kit import DRUM_PRESETS
    from vibewhl.instruments.sample_library import list_wavetables, resolve_sample

    if kind in ("sampler", "beat_slicer", "drum_kit"):
        if _looks_like_filesystem_path(source):
            return False
        if source in DRUM_PRESETS:
            return True
        try:
            resolve_sample(source)
            return True
        except (KeyError, ValueError):
            return False

    if kind == "wavetable":
        if _looks_like_filesystem_path(source):
            return False
        if source.lower() in list_wavetables():
            return True
        try:
            resolve_sample(source)
            return True
        except (KeyError, ValueError):
            return False

    if kind in ("sfz", "sfz_instrument"):
        starter_patches = list_starter_sfz()
        if not _looks_like_filesystem_path(source) and "/" not in source:
            starter_key = source.strip().lower().removesuffix(".sfz")
            if starter_key in starter_patches:
                return True
        bundled_paths = {p.resolve() for p in starter_patches.values()}
        return Path(source).expanduser().resolve() in bundled_paths

    if kind == "soundfont":
        if _looks_like_filesystem_path(source):
            return False
        return source in SOUNDFONT_REGISTRY

    return False


def _validate_preset_source(
    source: str,
    *,
    kind: PresetKind,
    preset_name: str,
    field_name: str,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> tuple[str, bool]:
    """Validate a single preset source string against path-gate and root-containment rules.

    Returns ``(validated_source, is_bundled)``.
    """
    is_bundled = _is_known_bundled_source(source, kind=kind)
    if is_bundled:
        if allow_external_paths and kind in ("sampler", "beat_slicer", "drum_kit", "wavetable"):
            return source, False
        return source, True

    if allow_external_paths:
        return source, False

    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve()
        candidate = Path(source).expanduser().resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(
                f"Preset '{preset_name}' ({kind}) field '{field_name}' references path "
                f"'{source}' outside allowed_root '{root}'; pass a path inside allowed_root "
                "or allow_external_paths=True for trusted presets."
            )
        return str(candidate), False

    raise ValueError(
        f"Preset '{preset_name}' ({kind}) field '{field_name}' references external or unknown "
        f"source '{source}'; only bundled/registry identifiers are permitted by default. "
        "Pass allowed_root=<dir> to confine local files to a directory, or "
        "allow_external_paths=True for trusted presets."
    )


def _validate_preset_paths(
    preset: Preset,
    *,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> None:
    """Validate every source/path field on a file-backed instrument ``Preset`` before any I/O."""
    kind = preset.kind
    if kind not in ("drum_kit", "sampler", "beat_slicer", "wavetable", "sfz", "sfz_instrument", "soundfont"):
        return

    if kind != "drum_kit" and preset.instrument:
        _validate_preset_source(
            preset.instrument,
            kind=kind,
            preset_name=preset.name,
            field_name="instrument",
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    for key in _FALLBACK_PATH_KEYS:
        val = preset.params.get(key)
        if val is not None and str(val).strip():
            _validate_preset_source(
                str(val),
                kind=kind,
                preset_name=preset.name,
                field_name=f"params.{key}",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )

    if kind == "wavetable":
        wt_b = preset.params.get("wavetable_b")
        if wt_b is not None and (not isinstance(wt_b, str) or wt_b.strip()):
            _validate_preset_source(
                str(wt_b),
                kind=kind,
                preset_name=preset.name,
                field_name="params.wavetable_b",
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )

    if kind == "drum_kit":
        for note_id, src in preset.pads.items():
            if src:
                _validate_preset_source(
                    str(src),
                    kind=kind,
                    preset_name=preset.name,
                    field_name=f"pads[{note_id}]",
                    allow_external_paths=allow_external_paths,
                    allowed_root=allowed_root,
                )
        pad_configs_data = preset.params.get("pad_configs")
        if isinstance(pad_configs_data, Mapping):
            for note_key, cfg in pad_configs_data.items():
                if not isinstance(cfg, Mapping):
                    continue
                layers_raw = cfg.get("layers") or []
                for idx, ly in enumerate(layers_raw):
                    if isinstance(ly, Mapping) and ly.get("source") is not None:
                        _validate_preset_source(
                            str(ly["source"]),
                            kind=kind,
                            preset_name=preset.name,
                            field_name=f"params.pad_configs[{note_key}].layers[{idx}].source",
                            allow_external_paths=allow_external_paths,
                            allowed_root=allowed_root,
                        )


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
    return MidiFXChain.from_preset(preset)


def _preset_path(preset: Preset) -> str | None:
    if preset.instrument:
        return preset.instrument
    for key in ("path", "sfz_path", "sf2_path", "source"):
        if preset.params.get(key):
            return str(preset.params[key])
    return None


def build_instrument_from_preset(
    preset: Preset,
    *,
    allow_custom_dsp: bool = False,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> (
    Synth
    | DrumKit
    | SampleInstrument
    | BeatSlicer
    | WavetableSynth
    | SFZInstrument
    | SoundFont
    | InstrumentRack
    | GranularSynth
    | MultiZoneSampler
    | SubtractiveSynth
    | FMSynth
    | DrawbarOrgan
):
    """Instantiate a vibewhl instrument from a `Preset` (lossless for all playable engines)."""
    if preset.kind == "synth":
        return Synth.from_preset(preset, allow_custom_dsp=allow_custom_dsp)
    if preset.kind == "drum_kit":
        return DrumKit.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "sampler":
        return SampleInstrument.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "beat_slicer":
        return BeatSlicer.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "wavetable":
        return WavetableSynth.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind in ("sfz", "sfz_instrument"):
        return SFZInstrument.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "soundfont":
        return SoundFont.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "instrument_rack":
        return InstrumentRack.from_preset(
            preset,
            allow_custom_dsp=allow_custom_dsp,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    if preset.kind == "granular":
        return GranularSynth.from_preset(preset)
    if preset.kind == "multi_zone_sampler":
        return MultiZoneSampler.from_preset(preset)
    if preset.kind == "subtractive_synth":
        return SubtractiveSynth.from_preset(preset)
    if preset.kind == "fm_synth":
        return FMSynth.from_preset(preset)
    if preset.kind == "drawbar_organ":
        return DrawbarOrgan.from_preset(preset)
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern' or build_midi_fx_chain_from_preset() for kind='midi_fx_chain'."
    )


def preset_from_instrument(
    instrument: (
        Synth
        | DrumKit
        | SampleInstrument
        | BeatSlicer
        | WavetableSynth
        | SFZInstrument
        | SoundFont
        | InstrumentRack
        | GranularSynth
        | MultiZoneSampler
        | SubtractiveSynth
        | FMSynth
        | DrawbarOrgan
    ),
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
