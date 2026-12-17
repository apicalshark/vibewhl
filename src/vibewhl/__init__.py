"""vibewhl: Headless pure-Python agentic DAW and procedural SFX engine."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

# ADR 0005: Import dawdreamer before any module that loads numba/librosa
# to prevent LLVM runtime symbol clashes (SIGSEGV) on Linux.
import dawdreamer as _dawdreamer  # noqa: F401

try:
    __version__: str = _pkg_version("vibewhl")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.1.0"

from vibewhl.assets import (
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    get_starter_sfz,
    list_soundbanks,
    list_starter_sfz,
)
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import effect_catalog, instrument_catalog
from vibewhl.core.midi_io import MidiData, export_midi, import_midi
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    ChordBlock,
    ChordLane,
    Clip,
    PatternClip,
    Playlist,
    Section,
    SectionLane,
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
    preset_from_pattern,
    save_preset,
)
from vibewhl.core.session import Bus, RenderBundle, Session, SidechainRoute, Track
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
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import (
    auto_pan,
    automated_filter,
    dynamic_eq,
    hard_cut,
    stutter_glitch,
    tape_stop,
    trance_gate,
    windowed_fx,
)
from vibewhl.fx.master import (
    MASTER_LOOKS,
    MasterLook,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.fx.routing import dynamic_vocal_pocket, parallel_saturate, sidechain_duck
from vibewhl.fx.studio_chains import (
    CHANNEL_CHAIN_PRESETS,
    de_harsh_eq,
    ducked_dark_echo,
    get_channel_chain,
    goal_knob,
    transient_shaper,
)
from vibewhl.instruments.drum_kit import (
    DRUM_PRESETS,
    DrumKit,
    design_sound,
    render_drum_preset,
    render_kicker,
    render_sfxr,
    synth_hardcore_kick,
)
from vibewhl.instruments.drumsynth import render_drumsynth
from vibewhl.instruments.faust_sfx import SFX
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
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
    Chord,
    GrooveTemplate,
    Key,
    apply_groove,
    arpeggiate,
    midi_to_note,
    note_to_midi,
    shape_dynamics,
    strum_chord,
    voice_lead,
)

__all__ = [
    "CHANNEL_CHAIN_PRESETS",
    "DRUM_PRESETS",
    "FOLEY_PRESETS",
    "GENRE_PALETTES",
    "MASTER_LOOKS",
    "SAMPLE_RATE",
    "SFX",
    "SYNTH_PRESETS",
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
    "FXChain",
    "FXStageSpec",
    "GenrePalette",
    "GrooveTemplate",
    "Key",
    "MasterLook",
    "MidiData",
    "NoteEvent",
    "NoteExpression",
    "NoteSpec",
    "Pattern",
    "PatternClip",
    "PitchBendEvent",
    "PitchBendSpec",
    "Playlist",
    "Preset",
    "RenderBundle",
    "RoleSpec",
    "SFZInstrument",
    "SampleInstrument",
    "Section",
    "SectionLane",
    "SectionsLane",
    "Session",
    "SidechainRoute",
    "SoundEntry",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "Timeline",
    "Track",
    "WavetableSynth",
    "__version__",
    "apply_groove",
    "arpeggiate",
    "auto_pan",
    "automated_filter",
    "boing",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "cartoon_pop",
    "chop_notes",
    "clock_tick",
    "coin_pendulum",
    "configure_genre_console",
    "create_studio_session",
    "de_harsh_eq",
    "design_sound",
    "ducked_dark_echo",
    "dynamic_eq",
    "dynamic_vocal_pocket",
    "effect_catalog",
    "ensure_genre_banks",
    "ensure_sfz_bank",
    "ensure_soundfont",
    "export_midi",
    "expression_swell",
    "flam_notes",
    "get_assets_dir",
    "get_channel_chain",
    "get_genre_palette",
    "get_starter_sfz",
    "goal_knob",
    "hard_cut",
    "humanize_notes",
    "import_midi",
    "instrument_catalog",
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
    "metal_friction_riser",
    "midi_to_note",
    "note_to_midi",
    "notes_from_preset",
    "parallel_saturate",
    "pattern_from_preset",
    "pitch_up_sweep",
    "power_down_glitch",
    "preset_for_role",
    "preset_from_pattern",
    "quiz_correct",
    "quiz_wrong",
    "render_drum_preset",
    "render_drumsynth",
    "render_foley",
    "render_kicker",
    "render_sfxr",
    "reverse_buffer",
    "reverse_crash",
    "reverse_suck",
    "save_preset",
    "shape_dynamics",
    "sidechain_duck",
    "slide_whistle",
    "squeaky_toy",
    "strum_chord",
    "stutter_glitch",
    "sustain_pedal_events",
    "synth_hardcore_kick",
    "tape_stop",
    "time_stretch",
    "trance_gate",
    "transient_shaper",
    "voice_lead",
    "white_noise_downlifter",
    "white_noise_riser",
    "windowed_fx",
]
