"""Assembly-layer preset builders aggregating all playable instruments and FX chains."""

from __future__ import annotations

from vibewhl.core.presets import (
    CCSpec,
    FXStageSpec,
    NoteSpec,
    PitchBendSpec,
    Preset,
    PresetKind,
    load_preset,
    notes_from_preset,
    pattern_from_preset,
    preset_from_instrument,
    preset_from_pattern,
    save_preset,
)
from vibewhl.fx.presets import (
    _build_chain_from_specs,
    _fx_chain_to_specs,
    build_fx_chain_from_preset,
    fx_chain_to_specs,
    preset_from_fx_chain,
)
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.wavetable import WavetableSynth

__all__ = [
    "CCSpec",
    "FXStageSpec",
    "NoteSpec",
    "PitchBendSpec",
    "Preset",
    "PresetKind",
    "_build_chain_from_specs",
    "_fx_chain_to_specs",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "fx_chain_to_specs",
    "load_preset",
    "notes_from_preset",
    "pattern_from_preset",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "preset_from_pattern",
    "save_preset",
]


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
) -> Synth | DrumKit | SampleInstrument | BeatSlicer | WavetableSynth | SFZInstrument | SoundFont:
    """Instantiate a vibewhl instrument from a `Preset` (lossless for all 7 playable engines)."""
    if preset.kind == "synth":
        return Synth.from_preset(preset, allow_custom_dsp=allow_custom_dsp)
    if preset.kind == "drum_kit":
        return DrumKit.from_preset(preset)
    if preset.kind == "sampler":
        return SampleInstrument.from_preset(preset)
    if preset.kind == "beat_slicer":
        return BeatSlicer.from_preset(preset)
    if preset.kind == "wavetable":
        return WavetableSynth.from_preset(preset)
    if preset.kind in ("sfz", "sfz_instrument"):
        return SFZInstrument.from_preset(preset)
    if preset.kind == "soundfont":
        return SoundFont.from_preset(preset)
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern'."
    )
