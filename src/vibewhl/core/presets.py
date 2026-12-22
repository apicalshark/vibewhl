"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import CCEvent, NoteEvent, NoteExpression, PitchBendEvent
from vibewhl.fx.chain import FXChain, valid_stage_methods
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


def _sanitize_preset_value(val: Any) -> Any:
    """Convert Path / numpy scalars / sequences into JSON-serializable Python primitives."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_preset_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_preset_value(v) for v in val]
    raise ValueError(f"FX stage parameter value of type {type(val).__name__} is not JSON-serializable.")


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list."""
    allowed = valid_stage_methods()
    chain = FXChain()
    for stage in preset.effects:
        if stage.type not in allowed:
            raise ValueError(
                f"Unknown or disallowed FXChain stage '{stage.type}' in preset '{preset.name}'."
            )
        method = getattr(chain, stage.type, None)
        if method is None or not callable(method):
            raise ValueError(f"Unknown FXChain stage '{stage.type}' in preset '{preset.name}'.")
        before = len(chain._stages)
        method(**stage.params)
        for slot in chain._stages[before:]:
            slot.set_enabled(stage.enabled)
            slot.set_mix(stage.mix)
    return chain


def preset_from_fx_chain(
    chain: FXChain,
    name: str = "fx_chain",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture an `FXChain` as a reusable kind='fx_chain' Preset (JSON round-trippable)."""
    allowed = valid_stage_methods()
    specs: list[FXStageSpec] = []
    for idx, stage in enumerate(chain.stages):
        method_name = stage.method_name
        if not method_name or method_name not in allowed:
            raise ValueError(
                f"FXChain stage {idx} ('{stage.name}') is not a serializable fluent FXChain stage method."
            )
        if method_name == "parallel":
            raise ValueError(
                f"FXChain stage {idx} ('parallel') contains nested chains and cannot be serialized to a flat FXStageSpec."
            )
        params = _sanitize_preset_value(dict(stage.params))
        specs.append(
            FXStageSpec(
                type=method_name,
                params=params,
                enabled=bool(stage.enabled),
                mix=float(stage.mix),
            )
        )
    return Preset(
        name=name,
        kind="fx_chain",
        tags=list(tags or []),
        effects=specs,
    )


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


def preset_from_instrument(
    instrument: Synth | DrumKit | SampleInstrument | BeatSlicer | WavetableSynth | SFZInstrument | SoundFont,
    name: str | None = None,
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture a supported vibewhl instrument as a reusable JSON-serializable `Preset`."""
    tag_list = list(tags or [])
    if isinstance(instrument, Synth):
        return Preset(
            name=name or instrument.preset,
            kind="synth",
            tags=tag_list,
            instrument=instrument.preset,
            params={str(k): float(v) for k, v in instrument.params.items()},
        )
    if isinstance(instrument, DrumKit):
        missing = sorted(set(instrument._pad_configs) - set(instrument._pad_sources))
        if missing:
            raise ValueError(
                f"Cannot export DrumKit to Preset: pads {missing} use non-serializable buffers, layers, or per-pad FX."
            )
        return Preset(
            name=name or "drum_kit",
            kind="drum_kit",
            tags=tag_list,
            pads={int(k): str(v) for k, v in instrument.pad_sources.items()},
        )
    if isinstance(instrument, SampleInstrument):
        if not instrument.source:
            raise ValueError(
                "Cannot export SampleInstrument built from an in-memory AudioBuffer without a source ID or path."
            )
        return Preset(
            name=name or Path(instrument.source).stem,
            kind="sampler",
            tags=tag_list,
            instrument=instrument.source,
            params={
                "root_note": instrument.root_note,
                "start_frac": instrument.start_frac,
                "end_frac": instrument.end_frac,
                "reverse": instrument.reverse,
                "loop": instrument.loop,
                "attack_s": instrument.attack_s,
                "decay_s": instrument.decay_s,
                "sustain": instrument.sustain,
                "release_s": instrument.release_s,
                "one_shot": instrument.one_shot,
            },
        )
    if isinstance(instrument, BeatSlicer):
        if not instrument.source:
            raise ValueError(
                "Cannot export BeatSlicer built from an in-memory AudioBuffer without a source ID or path."
            )
        params: dict[str, Any] = {
            "base_note": instrument.base_note,
            "fade_ms": instrument.fade_ms,
        }
        if instrument.num_slices is not None:
            params["num_slices"] = instrument.num_slices
        return Preset(
            name=name or Path(instrument.source).stem,
            kind="beat_slicer",
            tags=tag_list,
            instrument=instrument.source,
            params=params,
        )
    if isinstance(instrument, WavetableSynth):
        if instrument._source is None:
            raise ValueError(
                "Cannot export WavetableSynth built from an in-memory numpy array wavetable."
            )
        if instrument.wavetable_b is not None and instrument._source_b is None:
            raise ValueError(
                "Cannot export WavetableSynth with an in-memory numpy array secondary wavetable."
            )
        wt_params: dict[str, Any] = {
            "morph": instrument.morph,
            "unison_detune_cents": instrument.unison_detune_cents,
            "cutoff_hz": instrument.cutoff_hz,
            "resonance": instrument.resonance,
            "env_amount": instrument.env_amount,
            "attack_s": instrument.attack_s,
            "decay_s": instrument.decay_s,
            "sustain": instrument.sustain,
            "release_s": instrument.release_s,
            "flt_attack_s": instrument.flt_attack_s,
            "flt_decay_s": instrument.flt_decay_s,
            "flt_sustain": instrument.flt_sustain,
            "flt_release_s": instrument.flt_release_s,
        }
        if instrument._source_b is not None:
            wt_params["wavetable_b"] = instrument._source_b
        return Preset(
            name=name or Path(instrument._source).stem,
            kind="wavetable",
            tags=tag_list,
            instrument=instrument._source,
            params=wt_params,
        )
    if isinstance(instrument, SFZInstrument):
        return Preset(
            name=name or instrument.sfz_path.stem,
            kind="sfz",
            tags=tag_list,
            instrument=str(instrument.sfz_path),
        )
    if isinstance(instrument, SoundFont):
        return Preset(
            name=name or instrument.sf2_path.stem,
            kind="soundfont",
            tags=tag_list,
            instrument=str(instrument.sf2_path),
            params={"backend": instrument.backend},
        )
    raise ValueError(f"Unsupported instrument type '{type(instrument).__name__}' for preset export.")


def notes_from_preset(preset: Preset) -> list[NoteEvent]:
    """Convert a clip preset's notes into `NoteEvent` instances (expression fields preserved)."""
    return [NoteEvent(**n.model_dump()) for n in preset.notes]


def pattern_from_preset(preset: Preset) -> Pattern:
    """Build a `Pattern` from a kind='pattern' (or 'clip') Preset, lanes and multi-track notes included."""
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
