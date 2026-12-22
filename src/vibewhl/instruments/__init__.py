"""Deterministic instruments: SoundFont2, Faust synths, DrumSynth, Vibe kits, Sampler, Wavetable."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vibewhl.instruments.drum_kit import (
        DEFAULT_DRUM_MAP,
        DRUM_PRESETS,
        DrumKit,
        design_sound,
        render_drum_preset,
        render_kicker,
        render_sfxr,
        synth_hardcore_kick,
    )
    from vibewhl.instruments.drumsynth import render_drumsynth
    from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
    from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
    from vibewhl.instruments.foley import (
        FOLEY_PRESETS,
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
        squeaky_toy,
        white_noise_downlifter,
        white_noise_riser,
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
        SampleInstrument,
        reverse_buffer,
        time_stretch,
    )
    from vibewhl.instruments.sfz import SFZInstrument, parse_sfz
    from vibewhl.instruments.soundfont import SoundFont
    from vibewhl.instruments.studio import StudioBundle
    from vibewhl.instruments.wavetable import WavetableSynth

_LAZY_IMPORTS: dict[str, str] = {
    "DEFAULT_DRUM_MAP": "vibewhl.instruments.drum_kit",
    "DRUM_PRESETS": "vibewhl.instruments.drum_kit",
    "DrumKit": "vibewhl.instruments.drum_kit",
    "design_sound": "vibewhl.instruments.drum_kit",
    "render_drum_preset": "vibewhl.instruments.drum_kit",
    "render_kicker": "vibewhl.instruments.drum_kit",
    "render_sfxr": "vibewhl.instruments.drum_kit",
    "synth_hardcore_kick": "vibewhl.instruments.drum_kit",
    "render_drumsynth": "vibewhl.instruments.drumsynth",
    "SFX": "vibewhl.instruments.faust_sfx",
    "SFX_PRESETS": "vibewhl.instruments.faust_sfx",
    "SYNTH_PRESETS": "vibewhl.instruments.faust_synths",
    "Synth": "vibewhl.instruments.faust_synths",
    "WORLD_SYNTH_PRESETS": "vibewhl.instruments.faust_world",
    "FOLEY_PRESETS": "vibewhl.instruments.foley",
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
    "squeaky_toy": "vibewhl.instruments.foley",
    "white_noise_downlifter": "vibewhl.instruments.foley",
    "white_noise_riser": "vibewhl.instruments.foley",
    "SoundEntry": "vibewhl.instruments.sample_library",
    "list_sample_categories": "vibewhl.instruments.sample_library",
    "list_samples": "vibewhl.instruments.sample_library",
    "list_wavetables": "vibewhl.instruments.sample_library",
    "load_sample": "vibewhl.instruments.sample_library",
    "load_wavetable": "vibewhl.instruments.sample_library",
    "resolve_sample": "vibewhl.instruments.sample_library",
    "BeatSlicer": "vibewhl.instruments.sampler",
    "SampleInstrument": "vibewhl.instruments.sampler",
    "reverse_buffer": "vibewhl.instruments.sampler",
    "time_stretch": "vibewhl.instruments.sampler",
    "SFZInstrument": "vibewhl.instruments.sfz",
    "parse_sfz": "vibewhl.instruments.sfz",
    "SoundFont": "vibewhl.instruments.soundfont",
    "StudioBundle": "vibewhl.instruments.studio",
    "WavetableSynth": "vibewhl.instruments.wavetable",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "DEFAULT_DRUM_MAP",
    "DRUM_PRESETS",
    "FOLEY_PRESETS",
    "SFX",
    "SFX_PRESETS",
    "SYNTH_PRESETS",
    "WORLD_SYNTH_PRESETS",
    "BeatSlicer",
    "DrumKit",
    "SFZInstrument",
    "SampleInstrument",
    "SoundEntry",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "WavetableSynth",
    "boing",
    "cartoon_pop",
    "clock_tick",
    "coin_pendulum",
    "design_sound",
    "list_sample_categories",
    "list_samples",
    "list_wavetables",
    "load_sample",
    "load_wavetable",
    "metal_friction_riser",
    "parse_sfz",
    "pitch_up_sweep",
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
    "squeaky_toy",
    "synth_hardcore_kick",
    "time_stretch",
    "white_noise_downlifter",
    "white_noise_riser",
]
