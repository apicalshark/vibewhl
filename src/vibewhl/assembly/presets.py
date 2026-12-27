"""Assembly-layer preset builders aggregating all playable instruments and FX chains."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

from vibewhl.core.presets import (
    ALLOWED_MIDI_FX_STAGES,
    CCSpec,
    FXStageSpec,
    MidiFXStageSpec,
    NoteSpec,
    PitchBendSpec,
    Preset,
    PresetKind,
    build_midi_fx_chain_from_preset,
    build_midi_fx_rack_from_preset,
    load_preset,
    notes_from_preset,
    pattern_from_preset,
    preset_from_instrument,
    preset_from_midi_fx_chain,
    preset_from_midi_fx_rack,
    preset_from_pattern,
    save_preset,
)
from vibewhl.fx.presets import (
    _build_chain_from_specs,
    _fx_chain_to_specs,
    build_effect_rack_from_preset,
    build_fx_chain_from_preset,
    fx_chain_to_specs,
    preset_from_effect_rack,
    preset_from_fx_chain,
)
from vibewhl.instruments._preset_validation import (
    _FALLBACK_PATH_KEYS,  # noqa: F401
    _is_known_bundled_source,  # noqa: F401
    _looks_like_filesystem_path,  # noqa: F401
    _validate_preset_paths,
    _validate_preset_source,
)
from vibewhl.instruments.aquanode_synths import _AquanodeBaseSynth
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.drum_synth import DrumSynth
from vibewhl.instruments.electric_piano import ElectricPianoEngine
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.granular import GranularSynth
from vibewhl.instruments.modular_synth import ModularSynth
from vibewhl.instruments.parameterized_synths import (
    DrawbarOrgan,
    FMSynth,
    SubtractiveSynth,
)
from vibewhl.instruments.physical_synth import PhysicalSynth
from vibewhl.instruments.rack import InstrumentRack
from vibewhl.instruments.sampler import BeatSlicer, MultiZoneSampler, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.spectral_synth import SpectralSynth
from vibewhl.instruments.wavetable import WavetableSynth

PlayableInstrument: TypeAlias = (
    Synth
    | _AquanodeBaseSynth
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
    | PhysicalSynth
    | SpectralSynth
    | DrumSynth
    | ElectricPianoEngine
    | ModularSynth
)

__all__ = [
    "ALLOWED_MIDI_FX_STAGES",
    "CCSpec",
    "FXStageSpec",
    "MidiFXStageSpec",
    "NoteSpec",
    "PitchBendSpec",
    "PlayableInstrument",
    "Preset",
    "PresetKind",
    "_build_chain_from_specs",
    "_fx_chain_to_specs",
    "_validate_preset_paths",
    "_validate_preset_source",
    "build_effect_rack_from_preset",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "build_midi_fx_chain_from_preset",
    "build_midi_fx_rack_from_preset",
    "fx_chain_to_specs",
    "load_preset",
    "notes_from_preset",
    "pattern_from_preset",
    "preset_from_effect_rack",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "preset_from_midi_fx_chain",
    "preset_from_midi_fx_rack",
    "preset_from_pattern",
    "save_preset",
]


_InstrumentPresetBuilder = Callable[
    [Preset, bool, bool, str | Path | None, bool], PlayableInstrument
]


def _wrap_simple_builder(
    builder: Callable[[Preset], PlayableInstrument],
) -> _InstrumentPresetBuilder:
    def _decode(
        preset: Preset,
        _allow_custom_dsp: bool,
        _allow_external_paths: bool,
        _allowed_root: str | Path | None,
        _allow_ffmpeg: bool,
    ) -> PlayableInstrument:
        return builder(preset)

    return _decode


def _wrap_path_gated_builder(
    builder: Callable[..., PlayableInstrument],
) -> _InstrumentPresetBuilder:
    def _decode(
        preset: Preset,
        _allow_custom_dsp: bool,
        allow_external_paths: bool,
        allowed_root: str | Path | None,
        _allow_ffmpeg: bool,
    ) -> PlayableInstrument:
        return builder(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

    return _decode


def _wrap_sfz_builder(
    preset: Preset,
    _allow_custom_dsp: bool,
    allow_external_paths: bool,
    allowed_root: str | Path | None,
    allow_ffmpeg: bool,
) -> PlayableInstrument:
    return SFZInstrument.from_preset(
        preset,
        allow_external_paths=allow_external_paths,
        allowed_root=allowed_root,
        allow_ffmpeg=allow_ffmpeg,
    )


_STUDIO_INSTRUMENT_MODULE_NAMES: frozenset[str] = frozenset(
    {
        "vibewhl.instruments.aquanode_synths",
        "vibewhl.instruments.aquanode_synths_ext",
        "vibewhl.instruments.aquanode_physical",
        "vibewhl.instruments.aquanode_drums",
        "vibewhl.instruments.downspout_physical_drums",
        "vibewhl.instruments.downspout_synths",
        "vibewhl.instruments.swtd_physical",
        "vibewhl.instruments.swtd_drums",
        "vibewhl.instruments.swtd_synths_analog",
        "vibewhl.instruments.swtd_synths_poly",
        "vibewhl.instruments.swtd_synths_digital",
    }
)


def _ensure_studio_instruments_loaded() -> None:
    """Statically import all 11 studio instrument modules so subclasses self-register."""
    from vibewhl.instruments import (  # noqa: F401
        aquanode_drums,
        aquanode_physical,
        aquanode_synths,
        aquanode_synths_ext,
        downspout_physical_drums,
        downspout_synths,
        swtd_drums,
        swtd_physical,
        swtd_synths_analog,
        swtd_synths_digital,
        swtd_synths_poly,
    )


def _wrap_studio_instrument_builder(
    preset: Preset,
    _allow_custom_dsp: bool,
    allow_external_paths: bool,
    allowed_root: str | Path | None,
    _allow_ffmpeg: bool,
) -> PlayableInstrument:
    from vibewhl.instruments.aquanode_synths import (
        _STUDIO_INSTRUMENT_CLASSES,
        _AquanodeBaseSynth,
    )

    engine_class = str(preset.params.get("engine_class", "")).strip()
    target_cls = _STUDIO_INSTRUMENT_CLASSES.get(engine_class)
    if target_cls is None:
        _ensure_studio_instruments_loaded()
        target_cls = _STUDIO_INSTRUMENT_CLASSES.get(engine_class)
    if target_cls is None:
        return _AquanodeBaseSynth.from_preset(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )
    return target_cls.from_preset(
        preset,
        allow_external_paths=allow_external_paths,
        allowed_root=allowed_root,
    )


_INSTRUMENT_PRESET_BUILDERS: dict[str, _InstrumentPresetBuilder] = {
    "synth": lambda p, dsp, _ext, _root, _ff: Synth.from_preset(
        p, allow_custom_dsp=dsp
    ),
    "drum_kit": _wrap_path_gated_builder(DrumKit.from_preset),
    "drum_synth": _wrap_simple_builder(DrumSynth.from_preset),
    "sampler": _wrap_path_gated_builder(SampleInstrument.from_preset),
    "beat_slicer": _wrap_path_gated_builder(BeatSlicer.from_preset),
    "wavetable": _wrap_path_gated_builder(WavetableSynth.from_preset),
    "sfz": _wrap_sfz_builder,
    "sfz_instrument": _wrap_sfz_builder,
    "soundfont": _wrap_path_gated_builder(SoundFont.from_preset),
    "instrument_rack": lambda p, dsp, ext, root, ff: InstrumentRack.from_preset(
        p,
        allow_custom_dsp=dsp,
        allow_external_paths=ext,
        allowed_root=root,
        allow_ffmpeg=ff,
    ),
    "granular": _wrap_path_gated_builder(GranularSynth.from_preset),
    "multi_zone_sampler": _wrap_path_gated_builder(MultiZoneSampler.from_preset),
    "subtractive_synth": _wrap_simple_builder(SubtractiveSynth.from_preset),
    "subtractive": _wrap_simple_builder(SubtractiveSynth.from_preset),
    "fm_synth": _wrap_simple_builder(FMSynth.from_preset),
    "fm": _wrap_simple_builder(FMSynth.from_preset),
    "drawbar_organ": _wrap_simple_builder(DrawbarOrgan.from_preset),
    "physical_synth": _wrap_simple_builder(PhysicalSynth.from_preset),
    "physical": _wrap_simple_builder(PhysicalSynth.from_preset),
    "spectral_synth": _wrap_path_gated_builder(SpectralSynth.from_preset),
    "spectral": _wrap_path_gated_builder(SpectralSynth.from_preset),
    "electric_piano": _wrap_simple_builder(ElectricPianoEngine.from_preset),
    "modular_synth": _wrap_simple_builder(ModularSynth.from_preset),
    "studio_instrument": _wrap_studio_instrument_builder,
}


def build_instrument_from_preset(
    preset: Preset,
    *,
    allow_custom_dsp: bool = False,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
    allow_ffmpeg: bool = False,
) -> PlayableInstrument:
    """Instantiate a vibewhl instrument from a `Preset` via the declarative codec registry."""
    builder = _INSTRUMENT_PRESET_BUILDERS.get(preset.kind)
    if builder is not None:
        return builder(
            preset,
            allow_custom_dsp,
            allow_external_paths,
            allowed_root,
            allow_ffmpeg,
        )
    raise ValueError(
        f"Preset kind '{preset.kind}' does not define an instrument; "
        "use pattern_from_preset() for kind='pattern' or build_midi_fx_chain_from_preset() for kind='midi_fx_chain'."
    )
