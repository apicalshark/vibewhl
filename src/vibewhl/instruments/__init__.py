"""Deterministic instruments: SoundFont2, Faust synths, DrumSynth, Vibe kits, Sampler, Wavetable."""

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
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    InstrumentProtocol,
    ParameterSpec,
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
    "ExpressiveInstrumentMixin",
    "InstrumentProtocol",
    "ParameterSpec",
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
