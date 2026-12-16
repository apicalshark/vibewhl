"""Serializable JSON presets for instruments, FX chains, and note clips (vibewhl port)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.wavetable import WavetableSynth

PresetKind = Literal["synth", "drum_kit", "sampler", "wavetable", "fx_chain", "clip"]


class FXStageSpec(BaseModel):
    """Single serializable FXChain method invocation."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class NoteSpec(BaseModel):
    """Serializable NoteEvent."""

    pitch: int
    start_beat: float
    duration_beats: float
    velocity: int = 100
    channel: int = 0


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


def save_preset(preset: Preset, path: str | Path) -> Path:
    """Write a `Preset` to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_preset(path: str | Path) -> Preset:
    """Read and validate a `Preset` from JSON."""
    return Preset.model_validate_json(Path(path).read_text(encoding="utf-8"))


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list."""
    chain = FXChain()
    for stage in preset.effects:
        method = getattr(chain, stage.type, None)
        if method is None or not callable(method):
            raise ValueError(f"Unknown FXChain stage '{stage.type}' in preset '{preset.name}'.")
        method(**stage.params)
    return chain


def build_instrument_from_preset(
    preset: Preset,
) -> Synth | DrumKit | SampleInstrument | BeatSlicer | WavetableSynth:
    """Instantiate a vibewhl instrument from a `Preset`."""
    if preset.kind == "synth":
        return Synth(preset.instrument or "supersaw", params=preset.params)
    if preset.kind == "drum_kit":
        return DrumKit(dict(preset.pads) if preset.pads else None)
    if preset.kind == "sampler":
        if not preset.instrument:
            raise ValueError(f"Sampler preset '{preset.name}' requires `instrument` sample ID/path.")
        return SampleInstrument(preset.instrument, **preset.params)
    if preset.kind == "wavetable":
        return WavetableSynth(preset.instrument or "moog", **preset.params)
    raise ValueError(f"Preset kind '{preset.kind}' does not define an instrument.")


def notes_from_preset(preset: Preset) -> list[NoteEvent]:
    """Convert a clip preset's notes into `NoteEvent` instances."""
    return [
        NoteEvent(
            pitch=n.pitch,
            start_beat=n.start_beat,
            duration_beats=n.duration_beats,
            velocity=n.velocity,
            channel=n.channel,
        )
        for n in preset.notes
    ]
