"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx.chain import FX_STAGE_REGISTRY, FXChain
from vibewhl.fx.master import MasterLook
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
    """Single serializable FXChain stage invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    mix: float = Field(default=1.0, ge=0.0, le=1.0)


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
        if stage.type == "parallel":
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

        if stage.type not in FX_STAGE_REGISTRY:
            method = getattr(chain, stage.type, None)
            if method is None or not callable(method):
                raise ValueError(f"Unknown FXChain stage '{stage.type}' in preset '{preset_name}'.")
            before = len(chain.stages)
            method(**stage.params)
            for slot in chain.stages[before:]:
                slot.enabled = bool(stage.enabled)
                slot.mix = float(stage.mix)
            continue

        method = getattr(chain, stage.type)
        before = len(chain.stages)
        method(**stage.params)
        for slot in chain.stages[before:]:
            slot.enabled = bool(stage.enabled)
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
