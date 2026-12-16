"""Deterministic instruments: SoundFont2, Faust synths, DrumSynth, Vibe kits, Sampler, Wavetable."""

from vibewhl.instruments.drum_kit import (
    DEFAULT_DRUM_MAP,
    DRUM_PRESETS,
    DrumKit,
    design_sound,
    render_drum_preset,
    render_kicker,
    render_sfxr,
)
from vibewhl.instruments.drumsynth import render_drumsynth
from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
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
    "SFX",
    "SFX_PRESETS",
    "SYNTH_PRESETS",
    "BeatSlicer",
    "DrumKit",
    "SFZInstrument",
    "SampleInstrument",
    "SoundEntry",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "WavetableSynth",
    "design_sound",
    "list_sample_categories",
    "list_samples",
    "list_wavetables",
    "load_sample",
    "load_wavetable",
    "parse_sfz",
    "render_drum_preset",
    "render_drumsynth",
    "render_kicker",
    "render_sfxr",
    "resolve_sample",
    "reverse_buffer",
    "time_stretch",
]
