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

from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    PatternClip,
    Playlist,
    Section,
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
    PitchBendEvent,
    Timeline,
)
from vibewhl.core.workflow import create_studio_session
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus, measure_true_peak_dbtp
from vibewhl.instruments.drum_kit import DrumKit
from vibewhl.instruments.faust_sfx import SFX
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.sampler import SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.studio import StudioBundle
from vibewhl.theory import (
    Chord,
    Key,
    apply_groove,
    midi_to_note,
    note_to_midi,
    voice_lead,
)

__all__ = [
    "SAMPLE_RATE",
    "SFX",
    "AudioBuffer",
    "AudioClip",
    "AutomationClip",
    "AutomationLane",
    "Bus",
    "CCEvent",
    "Chord",
    "DrumKit",
    "FXChain",
    "Key",
    "ModulationRoute",
    "NoteEvent",
    "Pattern",
    "PatternClip",
    "PitchBendEvent",
    "Playlist",
    "RenderBundle",
    "SFZInstrument",
    "SampleInstrument",
    "Section",
    "SendRoute",
    "Session",
    "SidechainRoute",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "Timeline",
    "Track",
    "__version__",
    "apply_groove",
    "create_studio_session",
    "master_bus",
    "measure_true_peak_dbtp",
    "midi_to_note",
    "note_to_midi",
    "voice_lead",
]

# Deprecated top-level re-exports retained for 0.3.1 backward compatibility.
# Each entry maps the legacy root symbol name to its canonical submodule.
_DEPRECATED_EXPORTS: dict[str, str] = {
    # vibewhl.foley
    "FOLEY_PRESETS": "vibewhl.foley",
    "bed_squeak": "vibewhl.foley",
    "boing": "vibewhl.foley",
    "cartoon_pop": "vibewhl.foley",
    "clock_tick": "vibewhl.foley",
    "coin_pendulum": "vibewhl.foley",
    "metal_friction_riser": "vibewhl.foley",
    "pitch_up_sweep": "vibewhl.foley",
    "power_down_glitch": "vibewhl.foley",
    "quiz_correct": "vibewhl.foley",
    "quiz_wrong": "vibewhl.foley",
    "render_foley": "vibewhl.foley",
    "reverse_crash": "vibewhl.foley",
    "reverse_suck": "vibewhl.foley",
    "slide_whistle": "vibewhl.foley",
    "sparkle_chime": "vibewhl.foley",
    "squeaky_toy": "vibewhl.foley",
    "water_drop": "vibewhl.foley",
    "white_noise_downlifter": "vibewhl.foley",
    "white_noise_riser": "vibewhl.foley",
    # vibewhl.genres
    "GENRE_PALETTES": "vibewhl.genres",
    "GenrePalette": "vibewhl.genres",
    "MAQAM_QUARTER_TONE_CENTS": "vibewhl.genres",
    "WORLD_SYNTH_PRESETS": "vibewhl.genres",
    "anime_piano_comp": "vibewhl.genres",
    "blackadder_chord": "vibewhl.genres",
    "build_anime_structure": "vibewhl.genres",
    "configure_genre_console": "vibewhl.genres",
    "ensure_genre_banks": "vibewhl.genres",
    "future_bass_wobble": "vibewhl.genres",
    "get_genre_palette": "vibewhl.genres",
    "jrock_strum_16th": "vibewhl.genres",
    "stutter_glitch": "vibewhl.genres",
    "synth_hardcore_kick": "vibewhl.genres",
    "tape_stop": "vibewhl.genres",
    "trance_gate": "vibewhl.genres",
    # vibewhl.analysis
    "AudioAnalysisReport": "vibewhl.analysis",
    "AudioAnalyzer": "vibewhl.analysis",
    "JointStereoSMSModel": "vibewhl.analysis",
    "MultiResSMSModel": "vibewhl.analysis",
    "ProcessorNode": "vibewhl.analysis",
    "ReverseEngineerResult": "vibewhl.analysis",
    "SMSChannelModel": "vibewhl.analysis",
    "SMSModel": "vibewhl.analysis",
    "analyze_audio": "vibewhl.analysis",
    "analyze_joint_stereo_sms": "vibewhl.analysis",
    "analyze_multires_sms": "vibewhl.analysis",
    "analyze_sms": "vibewhl.analysis",
    "mrstft_mel_loss": "vibewhl.analysis",
    "reverse_engineer_mix": "vibewhl.analysis",
    "stereo_metrics": "vibewhl.analysis",
    "synthesize_joint_stereo_sms": "vibewhl.analysis",
    "synthesize_multires_sms": "vibewhl.analysis",
    "synthesize_sms": "vibewhl.analysis",
    # vibewhl.assets
    "IR_REGISTRY": "vibewhl.assets",
    "ensure_ir": "vibewhl.assets",
    "ensure_sfz_bank": "vibewhl.assets",
    "ensure_soundfont": "vibewhl.assets",
    "get_assets_dir": "vibewhl.assets",
    "get_starter_sfz": "vibewhl.assets",
    "list_soundbanks": "vibewhl.assets",
    "list_starter_sfz": "vibewhl.assets",
    # vibewhl.core.*
    "AutomationPoint": "vibewhl.core.automation",
    "effect_catalog": "vibewhl.core.catalog",
    "instrument_catalog": "vibewhl.core.catalog",
    "InterchangeIssue": "vibewhl.core.interchange",
    "InterchangeReport": "vibewhl.core.interchange",
    "MidiData": "vibewhl.core.midi_io",
    "export_midi": "vibewhl.core.midi_io",
    "import_midi": "vibewhl.core.midi_io",
    "ADSRModulator": "vibewhl.core.modulation",
    "EnvelopeFollower": "vibewhl.core.modulation",
    "LFO": "vibewhl.core.modulation",
    "MacroKnob": "vibewhl.core.modulation",
    "MacroRoute": "vibewhl.core.modulation",
    "StepModulator": "vibewhl.core.modulation",
    "evaluate_modulator": "vibewhl.core.modulation",
    "note_value_to_beats": "vibewhl.core.modulation",
    "ChordBlock": "vibewhl.core.playlist",
    "ChordLane": "vibewhl.core.playlist",
    "Clip": "vibewhl.core.playlist",
    "KeyMap": "vibewhl.core.playlist",
    "KeyMarker": "vibewhl.core.playlist",
    "SectionLane": "vibewhl.core.playlist",
    "SectionsLane": "vibewhl.core.playlist",
    "CCSpec": "vibewhl.core.presets",
    "FXStageSpec": "vibewhl.core.presets",
    "NoteSpec": "vibewhl.core.presets",
    "PitchBendSpec": "vibewhl.core.presets",
    "Preset": "vibewhl.core.presets",
    "build_fx_chain_from_preset": "vibewhl.core.presets",
    "build_instrument_from_preset": "vibewhl.core.presets",
    "load_preset": "vibewhl.core.presets",
    "notes_from_preset": "vibewhl.core.presets",
    "pattern_from_preset": "vibewhl.core.presets",
    "preset_from_pattern": "vibewhl.core.presets",
    "save_preset": "vibewhl.core.presets",
    "NoteExpression": "vibewhl.core.timeline",
    "expression_swell": "vibewhl.core.timeline",
    "sustain_pedal_events": "vibewhl.core.timeline",
    "RoleSpec": "vibewhl.core.workflow",
    "chop_notes": "vibewhl.core.workflow",
    "flam_notes": "vibewhl.core.workflow",
    "humanize_notes": "vibewhl.core.workflow",
    "preset_for_role": "vibewhl.core.workflow",
    # vibewhl.fx.*
    "FXStage": "vibewhl.fx.chain",
    "ParallelFX": "vibewhl.fx.chain",
    "console_strip": "vibewhl.fx.console",
    "optical_leveler": "vibewhl.fx.dynamics",
    "auto_pan": "vibewhl.fx.effects",
    "automated_filter": "vibewhl.fx.effects",
    "dynamic_eq": "vibewhl.fx.effects",
    "hard_cut": "vibewhl.fx.effects",
    "windowed_fx": "vibewhl.fx.effects",
    "MASTER_LOOKS": "vibewhl.fx.master",
    "MasterLook": "vibewhl.fx.master",
    "convolve_reverb": "vibewhl.fx.reverb",
    "generate_ir": "vibewhl.fx.reverb",
    "shimmer_reverb": "vibewhl.fx.reverb",
    "supermassive_reverb": "vibewhl.fx.reverb",
    "dynamic_vocal_pocket": "vibewhl.fx.routing",
    "multiband_sidechain_duck": "vibewhl.fx.routing",
    "parallel_saturate": "vibewhl.fx.routing",
    "sidechain_duck": "vibewhl.fx.routing",
    "multiband_saturator": "vibewhl.fx.saturation",
    "CHANNEL_CHAIN_PRESETS": "vibewhl.fx.studio_chains",
    "de_harsh_eq": "vibewhl.fx.studio_chains",
    "ducked_dark_echo": "vibewhl.fx.studio_chains",
    "get_channel_chain": "vibewhl.fx.studio_chains",
    "goal_knob": "vibewhl.fx.studio_chains",
    "transient_shaper": "vibewhl.fx.studio_chains",
    # vibewhl.instruments.*
    "DRUM_PRESETS": "vibewhl.instruments.drum_kit",
    "design_sound": "vibewhl.instruments.drum_kit",
    "render_drum_preset": "vibewhl.instruments.drum_kit",
    "render_kicker": "vibewhl.instruments.drum_kit",
    "render_sfxr": "vibewhl.instruments.drum_kit",
    "render_drumsynth": "vibewhl.instruments.drumsynth",
    "SYNTH_PRESETS": "vibewhl.instruments.faust_synths",
    "SoundEntry": "vibewhl.instruments.sample_library",
    "list_sample_categories": "vibewhl.instruments.sample_library",
    "list_samples": "vibewhl.instruments.sample_library",
    "list_wavetables": "vibewhl.instruments.sample_library",
    "load_sample": "vibewhl.instruments.sample_library",
    "load_wavetable": "vibewhl.instruments.sample_library",
    "BeatSlicer": "vibewhl.instruments.sampler",
    "reverse_buffer": "vibewhl.instruments.sampler",
    "time_stretch": "vibewhl.instruments.sampler",
    "WavetableSynth": "vibewhl.instruments.wavetable",
    # vibewhl.theory
    "PROGRESSION_PRESETS": "vibewhl.theory",
    "RHYTHM_PATTERNS": "vibewhl.theory",
    "TUNING_PRESETS": "vibewhl.theory",
    "GrooveTemplate": "vibewhl.theory",
    "KeyboardMapping": "vibewhl.theory",
    "MeterChange": "vibewhl.theory",
    "MeterMap": "vibewhl.theory",
    "ParsedSCL": "vibewhl.theory",
    "PolymeterOverlay": "vibewhl.theory",
    "ProgressionPreset": "vibewhl.theory",
    "RhythmPattern": "vibewhl.theory",
    "TuningSystem": "vibewhl.theory",
    "arpeggiate": "vibewhl.theory",
    "extract_groove": "vibewhl.theory",
    "insert_passing_diminished": "vibewhl.theory",
    "list_progressions": "vibewhl.theory",
    "octave_bass": "vibewhl.theory",
    "parse_kbm": "vibewhl.theory",
    "parse_scl": "vibewhl.theory",
    "polyrhythm_events": "vibewhl.theory",
    "render_rhythm_pattern": "vibewhl.theory",
    "shape_dynamics": "vibewhl.theory",
    "strum_chord": "vibewhl.theory",
    "tritone_substitute": "vibewhl.theory",
    "tuplet_events": "vibewhl.theory",
}


def __getattr__(name: str) -> Any:
    """Resolve moved symbols with a DeprecationWarning naming the new submodule."""
    target_module = _DEPRECATED_EXPORTS.get(name)
    if target_module is not None:
        warnings.warn(
            f"Importing {name!r} from top-level 'vibewhl' is deprecated; "
            f"import it from {target_module!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        module = importlib.import_module(target_module)
        return getattr(module, name)
    raise AttributeError(f"module 'vibewhl' has no attribute {name!r}")
