"""vibewhl: Headless pure-Python agentic DAW and procedural SFX engine."""

from __future__ import annotations

import importlib
import warnings
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any

# ADR 0005: Import dawdreamer before any module that loads numba/librosa
# to prevent LLVM runtime symbol clashes (SIGSEGV) on Linux.
import dawdreamer as _dawdreamer  # noqa: F401

try:
    __version__: str = _pkg_version("vibewhl")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.1.0"

from vibewhl.assets import (
    IR_REGISTRY,
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    get_starter_sfz,
    list_soundbanks,
    list_starter_sfz,
)
from vibewhl.core.analysis import AudioAnalysisReport, AudioAnalyzer, analyze_audio
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import effect_catalog, instrument_catalog
from vibewhl.core.interchange import InterchangeIssue, InterchangeReport
from vibewhl.core.midi_io import MidiData, export_midi, import_midi
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    MacroRoute,
    StepModulator,
    evaluate_modulator,
    note_value_to_beats,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    ChordBlock,
    ChordLane,
    Clip,
    KeyMap,
    KeyMarker,
    PatternClip,
    Playlist,
    Section,
    SectionsLane,
)
from vibewhl.core.presets import (
    CCSpec,
    FXStageSpec,
    NoteSpec,
    PitchBendSpec,
    Preset,
    build_fx_chain_from_preset,
    build_instrument_from_preset,
    load_preset,
    notes_from_preset,
    pattern_from_preset,
    preset_from_fx_chain,
    preset_from_instrument,
    preset_from_pattern,
    save_preset,
)
from vibewhl.core.session import (
    Bus,
    ModulationRoute,
    RenderBundle,
    SendRoute,
    Session,
    SidechainRoute,
    Track,
)
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    NoteExpression,
    PitchBendEvent,
    Timeline,
    expression_swell,
    sustain_pedal_events,
)
from vibewhl.core.workflow import (
    RoleSpec,
    chop_notes,
    create_studio_session,
    flam_notes,
    humanize_notes,
    preset_for_role,
)
from vibewhl.fx.chain import FXChain, FXStage, ParallelFX
from vibewhl.fx.console import console_strip
from vibewhl.fx.dynamics import optical_leveler
from vibewhl.fx.effects import dynamic_eq
from vibewhl.fx.master import (
    MASTER_LOOKS,
    MasterLook,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.fx.reverb import (
    convolve_reverb,
    generate_ir,
    shimmer_reverb,
    supermassive_reverb,
)
from vibewhl.fx.routing import (
    dynamic_vocal_pocket,
    multiband_sidechain_duck,
    parallel_saturate,
    sidechain_duck,
)
from vibewhl.fx.saturation import multiband_saturator
from vibewhl.fx.studio_chains import (
    CHANNEL_CHAIN_PRESETS,
    de_harsh_eq,
    ducked_dark_echo,
    get_channel_chain,
    goal_knob,
    transient_shaper,
)
from vibewhl.instruments.drum_kit import DRUM_PRESETS, DrumKit
from vibewhl.instruments.faust_sfx import SFX
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    GenrePalette,
    configure_genre_console,
    ensure_genre_banks,
    get_genre_palette,
)
from vibewhl.instruments.sample_library import (
    SoundEntry,
    list_sample_categories,
    list_samples,
    list_wavetables,
    load_sample,
    load_wavetable,
)
from vibewhl.instruments.sampler import (
    BeatSlicer,
    SampleInstrument,
    reverse_buffer,
    time_stretch,
)
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.studio import StudioBundle
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory import (
    PROGRESSION_PRESETS,
    RHYTHM_PATTERNS,
    TUNING_PRESETS,
    Chord,
    GrooveTemplate,
    Key,
    MeterChange,
    MeterMap,
    PolymeterOverlay,
    ProgressionPreset,
    RhythmPattern,
    TuningSystem,
    apply_groove,
    arpeggiate,
    extract_groove,
    list_progressions,
    midi_to_note,
    note_to_midi,
    render_rhythm_pattern,
    shape_dynamics,
    strum_chord,
    voice_lead,
)

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "DRUM_PRESETS",
    "GENRE_PALETTES",
    "IR_REGISTRY",
    "LFO",
    "MASTER_LOOKS",
    "PROGRESSION_PRESETS",
    "RHYTHM_PATTERNS",
    "SAMPLE_RATE",
    "SFX",
    "SYNTH_PRESETS",
    "TUNING_PRESETS",
    "WORLD_SYNTH_PRESETS",
    "ADSRModulator",
    "AudioAnalysisReport",
    "AudioAnalyzer",
    "AudioBuffer",
    "AudioClip",
    "AutomationClip",
    "AutomationLane",
    "AutomationPoint",
    "BeatSlicer",
    "Bus",
    "CCEvent",
    "CCSpec",
    "Chord",
    "ChordBlock",
    "ChordLane",
    "Clip",
    "DrumKit",
    "EnvelopeFollower",
    "FXChain",
    "FXStage",
    "FXStageSpec",
    "GenrePalette",
    "GrooveTemplate",
    "InterchangeIssue",
    "InterchangeReport",
    "Key",
    "KeyMap",
    "KeyMarker",
    "MacroKnob",
    "MacroRoute",
    "MasterLook",
    "MeterChange",
    "MeterMap",
    "MidiData",
    "ModulationRoute",
    "NoteEvent",
    "NoteExpression",
    "NoteSpec",
    "ParallelFX",
    "Pattern",
    "PatternClip",
    "PitchBendEvent",
    "PitchBendSpec",
    "Playlist",
    "PolymeterOverlay",
    "Preset",
    "ProgressionPreset",
    "RenderBundle",
    "RhythmPattern",
    "RoleSpec",
    "SFZInstrument",
    "SampleInstrument",
    "Section",
    "SectionsLane",
    "SendRoute",
    "Session",
    "SidechainRoute",
    "SoundEntry",
    "SoundFont",
    "StepModulator",
    "StudioBundle",
    "Synth",
    "Timeline",
    "Track",
    "TuningSystem",
    "WavetableSynth",
    "__version__",
    "analyze_audio",
    "apply_groove",
    "arpeggiate",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "chop_notes",
    "configure_genre_console",
    "console_strip",
    "convolve_reverb",
    "create_studio_session",
    "de_harsh_eq",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "effect_catalog",
    "ensure_genre_banks",
    "ensure_ir",
    "ensure_sfz_bank",
    "ensure_soundfont",
    "evaluate_modulator",
    "export_midi",
    "expression_swell",
    "extract_groove",
    "flam_notes",
    "generate_ir",
    "get_assets_dir",
    "get_channel_chain",
    "get_genre_palette",
    "get_starter_sfz",
    "goal_knob",
    "humanize_notes",
    "import_midi",
    "instrument_catalog",
    "list_progressions",
    "list_sample_categories",
    "list_samples",
    "list_soundbanks",
    "list_starter_sfz",
    "list_wavetables",
    "load_preset",
    "load_sample",
    "load_wavetable",
    "master_bus",
    "measure_true_peak_dbtp",
    "midi_to_note",
    "multiband_saturator",
    "multiband_sidechain_duck",
    "note_to_midi",
    "note_value_to_beats",
    "notes_from_preset",
    "optical_leveler",
    "parallel_saturate",
    "pattern_from_preset",
    "preset_for_role",
    "preset_from_fx_chain",
    "preset_from_instrument",
    "preset_from_pattern",
    "render_rhythm_pattern",
    "reverse_buffer",
    "save_preset",
    "shape_dynamics",
    "shimmer_reverb",
    "sidechain_duck",
    "strum_chord",
    "supermassive_reverb",
    "sustain_pedal_events",
    "time_stretch",
    "transient_shaper",
    "voice_lead",
]

# Legacy top-level symbols moved to explicit submodules (resolved with DeprecationWarning).
_DEPRECATED_EXPORTS: dict[str, tuple[str, str]] = {
    # Duplicate alias
    "SectionLane": ("vibewhl.core.playlist", "SectionsLane"),
    # Playlist genre helper
    "build_anime_structure": ("vibewhl.core.playlist", "build_anime_structure"),
    # Reverse-engineering internals
    "ProcessorNode": ("vibewhl.core.reverse_engineer", "ProcessorNode"),
    "ReverseEngineerResult": ("vibewhl.core.reverse_engineer", "ReverseEngineerResult"),
    "mrstft_mel_loss": ("vibewhl.core.reverse_engineer", "mrstft_mel_loss"),
    "reverse_engineer_mix": ("vibewhl.core.reverse_engineer", "reverse_engineer_mix"),
    "stereo_metrics": ("vibewhl.core.reverse_engineer", "stereo_metrics"),
    # SMS synthesis internals
    "JointStereoSMSModel": ("vibewhl.core.sms_synth", "JointStereoSMSModel"),
    "MultiResSMSModel": ("vibewhl.core.sms_synth", "MultiResSMSModel"),
    "SMSChannelModel": ("vibewhl.core.sms_synth", "SMSChannelModel"),
    "SMSModel": ("vibewhl.core.sms_synth", "SMSModel"),
    "analyze_joint_stereo_sms": ("vibewhl.core.sms_synth", "analyze_joint_stereo_sms"),
    "analyze_multires_sms": ("vibewhl.core.sms_synth", "analyze_multires_sms"),
    "analyze_sms": ("vibewhl.core.sms_synth", "analyze_sms"),
    "synthesize_joint_stereo_sms": ("vibewhl.core.sms_synth", "synthesize_joint_stereo_sms"),
    "synthesize_multires_sms": ("vibewhl.core.sms_synth", "synthesize_multires_sms"),
    "synthesize_sms": ("vibewhl.core.sms_synth", "synthesize_sms"),
    # Foley one-shots
    "FOLEY_PRESETS": ("vibewhl.instruments.foley", "FOLEY_PRESETS"),
    "bed_squeak": ("vibewhl.instruments.foley", "bed_squeak"),
    "boing": ("vibewhl.instruments.foley", "boing"),
    "cartoon_pop": ("vibewhl.instruments.foley", "cartoon_pop"),
    "clock_tick": ("vibewhl.instruments.foley", "clock_tick"),
    "coin_pendulum": ("vibewhl.instruments.foley", "coin_pendulum"),
    "metal_friction_riser": ("vibewhl.instruments.foley", "metal_friction_riser"),
    "pitch_up_sweep": ("vibewhl.instruments.foley", "pitch_up_sweep"),
    "power_down_glitch": ("vibewhl.instruments.foley", "power_down_glitch"),
    "quiz_correct": ("vibewhl.instruments.foley", "quiz_correct"),
    "quiz_wrong": ("vibewhl.instruments.foley", "quiz_wrong"),
    "render_foley": ("vibewhl.instruments.foley", "render_foley"),
    "reverse_crash": ("vibewhl.instruments.foley", "reverse_crash"),
    "reverse_suck": ("vibewhl.instruments.foley", "reverse_suck"),
    "slide_whistle": ("vibewhl.instruments.foley", "slide_whistle"),
    "sparkle_chime": ("vibewhl.instruments.foley", "sparkle_chime"),
    "squeaky_toy": ("vibewhl.instruments.foley", "squeaky_toy"),
    "water_drop": ("vibewhl.instruments.foley", "water_drop"),
    "white_noise_downlifter": ("vibewhl.instruments.foley", "white_noise_downlifter"),
    "white_noise_riser": ("vibewhl.instruments.foley", "white_noise_riser"),
    # Standalone FX helpers (also available via FXChain or vibewhl.fx)
    "auto_pan": ("vibewhl.fx.effects", "auto_pan"),
    "automated_filter": ("vibewhl.fx.effects", "automated_filter"),
    "future_bass_wobble": ("vibewhl.fx.effects", "future_bass_wobble"),
    "hard_cut": ("vibewhl.fx.effects", "hard_cut"),
    "stutter_glitch": ("vibewhl.fx.effects", "stutter_glitch"),
    "tape_stop": ("vibewhl.fx.effects", "tape_stop"),
    "trance_gate": ("vibewhl.fx.effects", "trance_gate"),
    "windowed_fx": ("vibewhl.fx.effects", "windowed_fx"),
    # Low-level procedural drum/synth helpers
    "design_sound": ("vibewhl.instruments.drum_kit", "design_sound"),
    "render_drum_preset": ("vibewhl.instruments.drum_kit", "render_drum_preset"),
    "render_drumsynth": ("vibewhl.instruments.drumsynth", "render_drumsynth"),
    "render_kicker": ("vibewhl.instruments.drum_kit", "render_kicker"),
    "render_sfxr": ("vibewhl.instruments.drum_kit", "render_sfxr"),
    "synth_hardcore_kick": ("vibewhl.instruments.drum_kit", "synth_hardcore_kick"),
    # Niche theory helpers
    "MAQAM_QUARTER_TONE_CENTS": ("vibewhl.theory", "MAQAM_QUARTER_TONE_CENTS"),
    "KeyboardMapping": ("vibewhl.theory", "KeyboardMapping"),
    "ParsedSCL": ("vibewhl.theory", "ParsedSCL"),
    "anime_piano_comp": ("vibewhl.theory", "anime_piano_comp"),
    "blackadder_chord": ("vibewhl.theory", "blackadder_chord"),
    "insert_passing_diminished": ("vibewhl.theory", "insert_passing_diminished"),
    "jrock_strum_16th": ("vibewhl.theory", "jrock_strum_16th"),
    "octave_bass": ("vibewhl.theory", "octave_bass"),
    "parse_kbm": ("vibewhl.theory", "parse_kbm"),
    "parse_scl": ("vibewhl.theory", "parse_scl"),
    "polyrhythm_events": ("vibewhl.theory", "polyrhythm_events"),
    "tritone_substitute": ("vibewhl.theory", "tritone_substitute"),
    "tuplet_events": ("vibewhl.theory", "tuplet_events"),
}


def __getattr__(name: str) -> Any:
    target = _DEPRECATED_EXPORTS.get(name)
    if target is not None:
        mod_path, attr_name = target
        hint = (
            f"Import '{attr_name}' from '{mod_path}' instead."
            if attr_name != name
            else f"Import '{name}' from '{mod_path}' instead."
        )
        warnings.warn(
            f"'vibewhl.{name}' is deprecated at the package root and will be removed in a future release. {hint}",
            DeprecationWarning,
            stacklevel=2,
        )
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'vibewhl' has no attribute {name!r}")
