"""Deterministic instruments: SoundFont2, Faust synths, DrumSynth, Vibe kits, Sampler, Wavetable."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from vibewhl.core._hooks import (
    register_drumsynth_renderer as _register_drumsynth_renderer,
)
from vibewhl.core._hooks import (
    register_genre_palette_resolver as _register_genre_palette_resolver,
)
from vibewhl.core._hooks import (
    register_preset_key_providers as _register_preset_key_providers,
)
from vibewhl.core._hooks import (
    register_sample_library_handlers as _register_sample_library_handlers,
)


def _lazy_load_sample(name: str) -> Any:
    from vibewhl.instruments.sample_library import load_sample

    return load_sample(name)


def _lazy_resolve_sample(name: str) -> Any:
    from vibewhl.instruments.sample_library import resolve_sample

    return resolve_sample(name)


def _lazy_parse_bpm_from_name(name: str) -> float | None:
    from vibewhl.instruments.sample_library import parse_bpm_from_name

    return parse_bpm_from_name(name)


def _lazy_render_drumsynth(path: Any) -> Any:
    from vibewhl.instruments.drumsynth import render_drumsynth

    return render_drumsynth(path)


def _lazy_get_genre_palette(genre: str) -> Any:
    from vibewhl.instruments.genres import get_genre_palette

    return get_genre_palette(genre)


def _lazy_drum_preset_keys() -> frozenset[str]:
    from vibewhl.instruments.drum_kit import DRUM_PRESETS

    return frozenset(DRUM_PRESETS)


def _lazy_spectral_preset_keys() -> frozenset[str]:
    from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS

    return frozenset(SPECTRAL_PRESETS)


_register_sample_library_handlers(
    _lazy_load_sample,
    _lazy_resolve_sample,
    _lazy_parse_bpm_from_name,
)
_register_drumsynth_renderer(_lazy_render_drumsynth)
_register_genre_palette_resolver(_lazy_get_genre_palette)
_register_preset_key_providers(_lazy_drum_preset_keys, _lazy_spectral_preset_keys)

if TYPE_CHECKING:
    from vibewhl.instruments.aquanode_drums import (
        AQUA_DRUMKIT_ENGINES,
        DRUM808_VOICES,
        DRUM909_VOICES,
        SAMPLE_FOUNDRY_MODES,
        Acid303Synth,
        AquaDrumkitSynth,
        CoveGrooveSynth,
        Drum808Synth,
        Drum909Synth,
        DrumMorpherSynth,
        DrumResynthesizerSynth,
        FrequencyDrawerSynth,
        GrainFreezeSynth,
        GranulateSynth,
        MultipartSamplerSynth,
        PhraseMakerSynth,
        RawDataSynth,
        SampleFoundrySynth,
        SlicerSynth,
    )
    from vibewhl.instruments.aquanode_physical import (
        PIANO_VOICINGS,
        WIND_MODELS,
        AcousticGuitarSynth,
        BowedSynth,
        CelloSynth,
        ClarinetSynth,
        DrawbarOrganSynth,
        ElectricGuitarSynth,
        ElectricPianoSynth,
        PianoModelSynth,
        PluckHarpSynth,
        SitarSynth,
        StringsSectionSynth,
        WindSynth,
    )
    from vibewhl.instruments.aquanode_presets import (
        AlphaPreset,
        AquanodeMidiPattern,
        DX7Operator,
        DX7Patch,
        VitalPreset,
        VitalWavetable,
        extract_vital_wavetables,
        load_alpha_fxp,
        load_aquanode_midi_pattern,
        load_dx7_bank,
        load_vital_preset,
        parse_dx7_sysex,
        parse_fxp_preset,
        parse_vital_preset,
        vital_preset_to_synth_config,
    )
    from vibewhl.instruments.aquanode_synths import (
        DX7_ALGORITHMS,
        DX7_FACTORY_PATCHES,
        PHIZM_ARCHETYPES,
        TABLA_BOLS,
        TIDEBREEZE_WAVES,
        AliasSynth,
        AlphaBetaSynth,
        CombWeaveSynth,
        DropletsSynth,
        DX7Synth,
        FM12Synth,
        PhizmOscSynth,
        SampleFieldSynth,
        SoundscapeEcologySynth,
        TablaSynth,
        TidebreezeSynth,
    )
    from vibewhl.instruments.aquanode_synths_ext import (
        CZ_SHAPES,
        WARP_OSC_MODES,
        WAVETABLE_MORPH_MODES,
        AdditiveKeysSynth,
        AdditiveWavetableSynth,
        AM20Synth,
        AquanovaSynth,
        AquatiqueSynth,
        AquaVibrioSynth,
        ChordWavetableSynth,
        DualVCOSynth,
        FormantFMSynth,
        GrowlSynth,
        PhaseDistortSynth,
        PhizmoSynth,
        ReflexSynth,
        SoftPadSynth,
        SummerWindsSynth,
        SupersawSynth,
        SyncOscSynth,
        VirtualK5Synth,
        VitaSynth,
        WarpOscSynth,
        WavefoldSynth,
        WavetableMorphSynth,
    )
    from vibewhl.instruments.drum_kit import (
        DEFAULT_DRUM_MAP,
        DRUM_PRESETS,
        DrumKit,
        DrumPad,
        DrumPadLayer,
        design_sound,
        render_drum_preset,
        render_kicker,
        render_sfxr,
        synth_hardcore_kick,
    )
    from vibewhl.instruments.drum_synth import (
        DRUM_SYNTH_MODELS,
        DrumSynth,
        DrumSynthPatch,
        ds_patch,
    )
    from vibewhl.instruments.drumsynth import render_drumsynth
    from vibewhl.instruments.electric_piano import (
        ELECTRIC_PIANO_PRESETS,
        VALID_ELECTRIC_PIANO_MODELS,
        ElectricPianoEngine,
    )
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
    from vibewhl.instruments.faust_synths import (
        SYNTH_PRESETS,
        Synth,
        clear_faust_compile_cache,
        faust_compile_cache_stats,
    )
    from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
    from vibewhl.instruments.foley import (
        FOLEY_PRESETS,
        bed_squeak,
        boing,
        cartoon_pop,
        clock_tick,
        coin_pendulum,
        metal_friction_riser,
        pitch_up_sweep,
        power_down_glitch,
        quiz_correct,
        quiz_wrong,
        render_foley,
        reverse_crash,
        reverse_suck,
        slide_whistle,
        sparkle_chime,
        squeaky_toy,
        water_drop,
        white_noise_downlifter,
        white_noise_riser,
    )
    from vibewhl.instruments.genres import (
        GENRE_PALETTES,
        GenrePalette,
        ensure_genre_banks,
        get_genre_palette,
        plan_genre_banks,
    )
    from vibewhl.instruments.granular import GranularSynth
    from vibewhl.instruments.parameterized_synths import (
        DRAWBAR_NAMES,
        DRAWBAR_RATIOS,
        FM_ALGORITHMS,
        FM_PRESETS,
        ORGAN_PRESETS,
        SUBTRACTIVE_PRESETS,
        DrawbarOrgan,
        FMOperator,
        FMSynth,
        SubtractiveSynth,
        SynthModRoute,
    )
    from vibewhl.instruments.physical_synth import PHYSICAL_PRESETS, PhysicalSynth
    from vibewhl.instruments.protocol import (
        ExpressiveInstrumentMixin,
        InstrumentProtocol,
        MultiOutInstrumentProtocol,
        ParameterSpec,
    )
    from vibewhl.instruments.rack import (
        InstrumentRack,
        MacroBinding,
        RackLayer,
    )
    from vibewhl.instruments.sample_library import (
        SoundEntry,
        list_sample_categories,
        list_samples,
        list_wavetables,
        load_sample,
        load_wavetable,
        resolve_sample,
    )
    from vibewhl.instruments.sampler import (
        BeatSlicer,
        MultiZoneSampler,
        SampleInstrument,
        SampleZone,
        reverse_buffer,
        time_stretch,
    )
    from vibewhl.instruments.sfz import SFZInstrument, SFZRegion, parse_sfz
    from vibewhl.instruments.soundfont import SoundFont
    from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS, SpectralSynth
    from vibewhl.instruments.studio import StudioBundle
    from vibewhl.instruments.wavetable import WavetableBank, WavetableSynth

_LAZY_IMPORTS: dict[str, str] = {
    "AlphaPreset": "vibewhl.instruments.aquanode_presets",
    "AquanodeMidiPattern": "vibewhl.instruments.aquanode_presets",
    "DX7Operator": "vibewhl.instruments.aquanode_presets",
    "DX7Patch": "vibewhl.instruments.aquanode_presets",
    "VitalPreset": "vibewhl.instruments.aquanode_presets",
    "VitalWavetable": "vibewhl.instruments.aquanode_presets",
    "extract_vital_wavetables": "vibewhl.instruments.aquanode_presets",
    "load_alpha_fxp": "vibewhl.instruments.aquanode_presets",
    "load_aquanode_midi_pattern": "vibewhl.instruments.aquanode_presets",
    "load_dx7_bank": "vibewhl.instruments.aquanode_presets",
    "load_vital_preset": "vibewhl.instruments.aquanode_presets",
    "parse_dx7_sysex": "vibewhl.instruments.aquanode_presets",
    "parse_fxp_preset": "vibewhl.instruments.aquanode_presets",
    "parse_vital_preset": "vibewhl.instruments.aquanode_presets",
    "vital_preset_to_synth_config": "vibewhl.instruments.aquanode_presets",
    "DX7_ALGORITHMS": "vibewhl.instruments.aquanode_synths",
    "DX7_FACTORY_PATCHES": "vibewhl.instruments.aquanode_synths",
    "PHIZM_ARCHETYPES": "vibewhl.instruments.aquanode_synths",
    "TABLA_BOLS": "vibewhl.instruments.aquanode_synths",
    "TIDEBREEZE_WAVES": "vibewhl.instruments.aquanode_synths",
    "AliasSynth": "vibewhl.instruments.aquanode_synths",
    "AlphaBetaSynth": "vibewhl.instruments.aquanode_synths",
    "CombWeaveSynth": "vibewhl.instruments.aquanode_synths",
    "DX7Synth": "vibewhl.instruments.aquanode_synths",
    "DropletsSynth": "vibewhl.instruments.aquanode_synths",
    "FM12Synth": "vibewhl.instruments.aquanode_synths",
    "PhizmOscSynth": "vibewhl.instruments.aquanode_synths",
    "SampleFieldSynth": "vibewhl.instruments.aquanode_synths",
    "SoundscapeEcologySynth": "vibewhl.instruments.aquanode_synths",
    "TablaSynth": "vibewhl.instruments.aquanode_synths",
    "TidebreezeSynth": "vibewhl.instruments.aquanode_synths",
    "CZ_SHAPES": "vibewhl.instruments.aquanode_synths_ext",
    "WARP_OSC_MODES": "vibewhl.instruments.aquanode_synths_ext",
    "WAVETABLE_MORPH_MODES": "vibewhl.instruments.aquanode_synths_ext",
    "AM20Synth": "vibewhl.instruments.aquanode_synths_ext",
    "AdditiveKeysSynth": "vibewhl.instruments.aquanode_synths_ext",
    "AdditiveWavetableSynth": "vibewhl.instruments.aquanode_synths_ext",
    "AquaVibrioSynth": "vibewhl.instruments.aquanode_synths_ext",
    "AquanovaSynth": "vibewhl.instruments.aquanode_synths_ext",
    "AquatiqueSynth": "vibewhl.instruments.aquanode_synths_ext",
    "ChordWavetableSynth": "vibewhl.instruments.aquanode_synths_ext",
    "DualVCOSynth": "vibewhl.instruments.aquanode_synths_ext",
    "FormantFMSynth": "vibewhl.instruments.aquanode_synths_ext",
    "GrowlSynth": "vibewhl.instruments.aquanode_synths_ext",
    "PhaseDistortSynth": "vibewhl.instruments.aquanode_synths_ext",
    "PhizmoSynth": "vibewhl.instruments.aquanode_synths_ext",
    "ReflexSynth": "vibewhl.instruments.aquanode_synths_ext",
    "SoftPadSynth": "vibewhl.instruments.aquanode_synths_ext",
    "SummerWindsSynth": "vibewhl.instruments.aquanode_synths_ext",
    "SupersawSynth": "vibewhl.instruments.aquanode_synths_ext",
    "SyncOscSynth": "vibewhl.instruments.aquanode_synths_ext",
    "VirtualK5Synth": "vibewhl.instruments.aquanode_synths_ext",
    "VitaSynth": "vibewhl.instruments.aquanode_synths_ext",
    "WarpOscSynth": "vibewhl.instruments.aquanode_synths_ext",
    "WavefoldSynth": "vibewhl.instruments.aquanode_synths_ext",
    "WavetableMorphSynth": "vibewhl.instruments.aquanode_synths_ext",
    "PIANO_VOICINGS": "vibewhl.instruments.aquanode_physical",
    "WIND_MODELS": "vibewhl.instruments.aquanode_physical",
    "AcousticGuitarSynth": "vibewhl.instruments.aquanode_physical",
    "BowedSynth": "vibewhl.instruments.aquanode_physical",
    "CelloSynth": "vibewhl.instruments.aquanode_physical",
    "ClarinetSynth": "vibewhl.instruments.aquanode_physical",
    "DrawbarOrganSynth": "vibewhl.instruments.aquanode_physical",
    "ElectricGuitarSynth": "vibewhl.instruments.aquanode_physical",
    "ElectricPianoSynth": "vibewhl.instruments.aquanode_physical",
    "PianoModelSynth": "vibewhl.instruments.aquanode_physical",
    "PluckHarpSynth": "vibewhl.instruments.aquanode_physical",
    "SitarSynth": "vibewhl.instruments.aquanode_physical",
    "StringsSectionSynth": "vibewhl.instruments.aquanode_physical",
    "WindSynth": "vibewhl.instruments.aquanode_physical",
    "AQUA_DRUMKIT_ENGINES": "vibewhl.instruments.aquanode_drums",
    "DRUM808_VOICES": "vibewhl.instruments.aquanode_drums",
    "DRUM909_VOICES": "vibewhl.instruments.aquanode_drums",
    "SAMPLE_FOUNDRY_MODES": "vibewhl.instruments.aquanode_drums",
    "Acid303Synth": "vibewhl.instruments.aquanode_drums",
    "AquaDrumkitSynth": "vibewhl.instruments.aquanode_drums",
    "CoveGrooveSynth": "vibewhl.instruments.aquanode_drums",
    "Drum808Synth": "vibewhl.instruments.aquanode_drums",
    "Drum909Synth": "vibewhl.instruments.aquanode_drums",
    "DrumMorpherSynth": "vibewhl.instruments.aquanode_drums",
    "DrumResynthesizerSynth": "vibewhl.instruments.aquanode_drums",
    "FrequencyDrawerSynth": "vibewhl.instruments.aquanode_drums",
    "GrainFreezeSynth": "vibewhl.instruments.aquanode_drums",
    "GranulateSynth": "vibewhl.instruments.aquanode_drums",
    "MultipartSamplerSynth": "vibewhl.instruments.aquanode_drums",
    "PhraseMakerSynth": "vibewhl.instruments.aquanode_drums",
    "RawDataSynth": "vibewhl.instruments.aquanode_drums",
    "SampleFoundrySynth": "vibewhl.instruments.aquanode_drums",
    "SlicerSynth": "vibewhl.instruments.aquanode_drums",
    "DEFAULT_DRUM_MAP": "vibewhl.instruments.drum_kit",
    "DRUM_PRESETS": "vibewhl.instruments.drum_kit",
    "DRUM_SYNTH_MODELS": "vibewhl.instruments.drum_synth",
    "DrumKit": "vibewhl.instruments.drum_kit",
    "DrumPad": "vibewhl.instruments.drum_kit",
    "DrumPadLayer": "vibewhl.instruments.drum_kit",
    "DrumSynth": "vibewhl.instruments.drum_synth",
    "DrumSynthPatch": "vibewhl.instruments.drum_synth",
    "design_sound": "vibewhl.instruments.drum_kit",
    "ds_patch": "vibewhl.instruments.drum_synth",
    "render_drum_preset": "vibewhl.instruments.drum_kit",
    "render_kicker": "vibewhl.instruments.drum_kit",
    "render_sfxr": "vibewhl.instruments.drum_kit",
    "synth_hardcore_kick": "vibewhl.instruments.drum_kit",
    "render_drumsynth": "vibewhl.instruments.drumsynth",
    "ELECTRIC_PIANO_PRESETS": "vibewhl.instruments.electric_piano",
    "VALID_ELECTRIC_PIANO_MODELS": "vibewhl.instruments.electric_piano",
    "ElectricPianoEngine": "vibewhl.instruments.electric_piano",
    "SFX": "vibewhl.instruments.faust_sfx",
    "SFX_PRESETS": "vibewhl.instruments.faust_sfx",
    "SYNTH_PRESETS": "vibewhl.instruments.faust_synths",
    "Synth": "vibewhl.instruments.faust_synths",
    "clear_faust_compile_cache": "vibewhl.instruments.faust_synths",
    "faust_compile_cache_stats": "vibewhl.instruments.faust_synths",
    "WORLD_SYNTH_PRESETS": "vibewhl.instruments.faust_world",
    "FOLEY_PRESETS": "vibewhl.instruments.foley",
    "bed_squeak": "vibewhl.instruments.foley",
    "boing": "vibewhl.instruments.foley",
    "cartoon_pop": "vibewhl.instruments.foley",
    "clock_tick": "vibewhl.instruments.foley",
    "coin_pendulum": "vibewhl.instruments.foley",
    "metal_friction_riser": "vibewhl.instruments.foley",
    "pitch_up_sweep": "vibewhl.instruments.foley",
    "power_down_glitch": "vibewhl.instruments.foley",
    "quiz_correct": "vibewhl.instruments.foley",
    "quiz_wrong": "vibewhl.instruments.foley",
    "render_foley": "vibewhl.instruments.foley",
    "reverse_crash": "vibewhl.instruments.foley",
    "reverse_suck": "vibewhl.instruments.foley",
    "slide_whistle": "vibewhl.instruments.foley",
    "sparkle_chime": "vibewhl.instruments.foley",
    "squeaky_toy": "vibewhl.instruments.foley",
    "water_drop": "vibewhl.instruments.foley",
    "white_noise_downlifter": "vibewhl.instruments.foley",
    "white_noise_riser": "vibewhl.instruments.foley",
    "GENRE_PALETTES": "vibewhl.instruments.genres",
    "GenrePalette": "vibewhl.instruments.genres",
    "ensure_genre_banks": "vibewhl.instruments.genres",
    "get_genre_palette": "vibewhl.instruments.genres",
    "plan_genre_banks": "vibewhl.instruments.genres",
    "GranularSynth": "vibewhl.instruments.granular",
    "DRAWBAR_NAMES": "vibewhl.instruments.parameterized_synths",
    "DRAWBAR_RATIOS": "vibewhl.instruments.parameterized_synths",
    "FM_ALGORITHMS": "vibewhl.instruments.parameterized_synths",
    "FM_PRESETS": "vibewhl.instruments.parameterized_synths",
    "ORGAN_PRESETS": "vibewhl.instruments.parameterized_synths",
    "SUBTRACTIVE_PRESETS": "vibewhl.instruments.parameterized_synths",
    "DrawbarOrgan": "vibewhl.instruments.parameterized_synths",
    "FMOperator": "vibewhl.instruments.parameterized_synths",
    "FMSynth": "vibewhl.instruments.parameterized_synths",
    "SubtractiveSynth": "vibewhl.instruments.parameterized_synths",
    "SynthModRoute": "vibewhl.instruments.parameterized_synths",
    "PHYSICAL_PRESETS": "vibewhl.instruments.physical_synth",
    "PhysicalSynth": "vibewhl.instruments.physical_synth",
    "ExpressiveInstrumentMixin": "vibewhl.instruments.protocol",
    "InstrumentProtocol": "vibewhl.instruments.protocol",
    "MultiOutInstrumentProtocol": "vibewhl.instruments.protocol",
    "ParameterSpec": "vibewhl.instruments.protocol",
    "InstrumentRack": "vibewhl.instruments.rack",
    "MacroBinding": "vibewhl.instruments.rack",
    "RackLayer": "vibewhl.instruments.rack",
    "SoundEntry": "vibewhl.instruments.sample_library",
    "list_sample_categories": "vibewhl.instruments.sample_library",
    "list_samples": "vibewhl.instruments.sample_library",
    "list_wavetables": "vibewhl.instruments.sample_library",
    "load_sample": "vibewhl.instruments.sample_library",
    "load_wavetable": "vibewhl.instruments.sample_library",
    "resolve_sample": "vibewhl.instruments.sample_library",
    "BeatSlicer": "vibewhl.instruments.sampler",
    "MultiZoneSampler": "vibewhl.instruments.sampler",
    "SampleInstrument": "vibewhl.instruments.sampler",
    "SampleZone": "vibewhl.instruments.sampler",
    "reverse_buffer": "vibewhl.instruments.sampler",
    "time_stretch": "vibewhl.instruments.sampler",
    "SFZInstrument": "vibewhl.instruments.sfz",
    "SFZRegion": "vibewhl.instruments.sfz",
    "parse_sfz": "vibewhl.instruments.sfz",
    "SoundFont": "vibewhl.instruments.soundfont",
    "SPECTRAL_PRESETS": "vibewhl.instruments.spectral_synth",
    "SpectralSynth": "vibewhl.instruments.spectral_synth",
    "StudioBundle": "vibewhl.instruments.studio",
    "WavetableBank": "vibewhl.instruments.wavetable",
    "WavetableSynth": "vibewhl.instruments.wavetable",
}

__all__ = [
    "AQUA_DRUMKIT_ENGINES",
    "CZ_SHAPES",
    "DEFAULT_DRUM_MAP",
    "DRAWBAR_NAMES",
    "DRAWBAR_RATIOS",
    "DRUM808_VOICES",
    "DRUM909_VOICES",
    "DRUM_PRESETS",
    "DRUM_SYNTH_MODELS",
    "DX7_ALGORITHMS",
    "DX7_FACTORY_PATCHES",
    "ELECTRIC_PIANO_PRESETS",
    "FM_ALGORITHMS",
    "FM_PRESETS",
    "FOLEY_PRESETS",
    "GENRE_PALETTES",
    "ORGAN_PRESETS",
    "PHIZM_ARCHETYPES",
    "PHYSICAL_PRESETS",
    "PIANO_VOICINGS",
    "SAMPLE_FOUNDRY_MODES",
    "SFX",
    "SFX_PRESETS",
    "SPECTRAL_PRESETS",
    "SUBTRACTIVE_PRESETS",
    "SYNTH_PRESETS",
    "TABLA_BOLS",
    "TIDEBREEZE_WAVES",
    "VALID_ELECTRIC_PIANO_MODELS",
    "WARP_OSC_MODES",
    "WAVETABLE_MORPH_MODES",
    "WIND_MODELS",
    "WORLD_SYNTH_PRESETS",
    "AM20Synth",
    "Acid303Synth",
    "AcousticGuitarSynth",
    "AdditiveKeysSynth",
    "AdditiveWavetableSynth",
    "AliasSynth",
    "AlphaBetaSynth",
    "AlphaPreset",
    "AquaDrumkitSynth",
    "AquaVibrioSynth",
    "AquanodeMidiPattern",
    "AquanovaSynth",
    "AquatiqueSynth",
    "BeatSlicer",
    "BowedSynth",
    "CelloSynth",
    "ChordWavetableSynth",
    "ClarinetSynth",
    "CombWeaveSynth",
    "CoveGrooveSynth",
    "DX7Operator",
    "DX7Patch",
    "DX7Synth",
    "DrawbarOrgan",
    "DrawbarOrganSynth",
    "DropletsSynth",
    "Drum808Synth",
    "Drum909Synth",
    "DrumKit",
    "DrumMorpherSynth",
    "DrumPad",
    "DrumPadLayer",
    "DrumResynthesizerSynth",
    "DrumSynth",
    "DrumSynthPatch",
    "DualVCOSynth",
    "ElectricGuitarSynth",
    "ElectricPianoEngine",
    "ElectricPianoSynth",
    "ExpressiveInstrumentMixin",
    "FM12Synth",
    "FMOperator",
    "FMSynth",
    "FormantFMSynth",
    "FrequencyDrawerSynth",
    "GenrePalette",
    "GrainFreezeSynth",
    "GranularSynth",
    "GranulateSynth",
    "GrowlSynth",
    "InstrumentProtocol",
    "InstrumentRack",
    "MacroBinding",
    "MultiOutInstrumentProtocol",
    "MultiZoneSampler",
    "MultipartSamplerSynth",
    "ParameterSpec",
    "PhaseDistortSynth",
    "PhizmOscSynth",
    "PhizmoSynth",
    "PhraseMakerSynth",
    "PhysicalSynth",
    "PianoModelSynth",
    "PluckHarpSynth",
    "RackLayer",
    "RawDataSynth",
    "ReflexSynth",
    "SFZInstrument",
    "SFZRegion",
    "SampleFieldSynth",
    "SampleFoundrySynth",
    "SampleInstrument",
    "SampleZone",
    "SitarSynth",
    "SlicerSynth",
    "SoftPadSynth",
    "SoundEntry",
    "SoundFont",
    "SoundscapeEcologySynth",
    "SpectralSynth",
    "StringsSectionSynth",
    "StudioBundle",
    "SubtractiveSynth",
    "SummerWindsSynth",
    "SupersawSynth",
    "SyncOscSynth",
    "Synth",
    "SynthModRoute",
    "TablaSynth",
    "TidebreezeSynth",
    "VirtualK5Synth",
    "VitaSynth",
    "VitalPreset",
    "VitalWavetable",
    "WarpOscSynth",
    "WavefoldSynth",
    "WavetableBank",
    "WavetableMorphSynth",
    "WavetableSynth",
    "WindSynth",
    "bed_squeak",
    "boing",
    "cartoon_pop",
    "clear_faust_compile_cache",
    "clock_tick",
    "coin_pendulum",
    "design_sound",
    "ds_patch",
    "ensure_genre_banks",
    "extract_vital_wavetables",
    "faust_compile_cache_stats",
    "get_genre_palette",
    "list_sample_categories",
    "list_samples",
    "list_wavetables",
    "load_alpha_fxp",
    "load_aquanode_midi_pattern",
    "load_dx7_bank",
    "load_sample",
    "load_vital_preset",
    "load_wavetable",
    "metal_friction_riser",
    "parse_dx7_sysex",
    "parse_fxp_preset",
    "parse_sfz",
    "parse_vital_preset",
    "pitch_up_sweep",
    "plan_genre_banks",
    "power_down_glitch",
    "quiz_correct",
    "quiz_wrong",
    "render_drum_preset",
    "render_drumsynth",
    "render_foley",
    "render_kicker",
    "render_sfxr",
    "resolve_sample",
    "reverse_buffer",
    "reverse_crash",
    "reverse_suck",
    "slide_whistle",
    "sparkle_chime",
    "squeaky_toy",
    "synth_hardcore_kick",
    "time_stretch",
    "vital_preset_to_synth_config",
    "water_drop",
    "white_noise_downlifter",
    "white_noise_riser",
]


_DEPRECATED_ALIASES: dict[str, str] = {
    "configure_genre_console": "vibewhl.instruments.genres",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    alias_module = _DEPRECATED_ALIASES.get(name)
    if alias_module is not None:
        module = importlib.import_module(alias_module)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
