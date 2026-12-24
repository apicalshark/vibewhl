"""vibewhl: Headless pure-Python agentic DAW and procedural SFX engine."""

from __future__ import annotations

import importlib
import logging
import sys
import warnings
from typing import TYPE_CHECKING, Any

_LLVM_SENSITIVE_ROOTS = frozenset({"numba", "llvmlite", "librosa"})


class _DawdreamerLLVMImportGuard:
    """ADR 0005 import guard: load dawdreamer before numba/llvmlite/librosa."""

    _vibewhl_llvm_guard = True

    def __init__(self) -> None:
        self._active = False

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: Any = None,
    ) -> None:
        if self._active or "dawdreamer" in sys.modules:
            return
        if fullname.partition(".")[0] in _LLVM_SENSITIVE_ROOTS:
            self._active = True
            try:
                importlib.import_module("dawdreamer")
            finally:
                self._active = False


def _install_llvm_import_guard() -> None:
    if not any(
        getattr(finder, "_vibewhl_llvm_guard", False) for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _DawdreamerLLVMImportGuard())


_install_llvm_import_guard()

_pkg_logger = logging.getLogger("vibewhl")
_pkg_logger.addHandler(logging.NullHandler())

_BOOTSTRAPPED_DOMAINS: set[str] = set()


def _bootstrap_hooks(domain: str) -> None:
    """Lazily import the owning subpackage to populate ``vibewhl.core._hooks`` on demand."""
    if domain in _BOOTSTRAPPED_DOMAINS:
        return
    if domain not in {"core", "fx", "instruments"}:
        return
    _BOOTSTRAPPED_DOMAINS.add(domain)
    try:
        if domain == "core":
            import vibewhl.core
        elif domain == "fx":
            import vibewhl.fx
        elif domain == "instruments":
            import vibewhl.instruments  # noqa: F401
    except Exception:
        _BOOTSTRAPPED_DOMAINS.discard(domain)
        raise


_pkg_logger._hook_bootstrapper = _bootstrap_hooks  # type: ignore[attr-defined]


if TYPE_CHECKING:
    __version__: str
    from vibewhl.assembly.session import (
        Bus,
        ModulationRoute,
        RenderBundle,
        SendRoute,
        Session,
        SidechainRoute,
        Track,
    )
    from vibewhl.assembly.workflow import create_studio_session
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.buffer import (
        SAMPLE_RATE,
        AudioBuffer,
    )
    from vibewhl.core.errors import (
        AssetNotFoundError,
        DSPExecutionError,
        LookupValidationError,
        MissingDependencyError,
        ParameterValidationError,
        SessionValidationError,
        TypeValidationError,
        VibewhlError,
    )
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import (
        AudioClip,
        AutomationClip,
        PatternClip,
        Playlist,
        Section,
    )
    from vibewhl.core.timeline import (
        CCEvent,
        NoteEvent,
        PitchBendEvent,
        Timeline,
    )
    from vibewhl.core.transcription import (
        audio_to_midi,
        extract_groove_from_audio,
    )
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.master import (
        master_bus,
        measure_true_peak_dbtp,
    )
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

_LAZY_IMPORTS: dict[str, str] = {
    "AssetNotFoundError": "vibewhl.core.errors",
    "AudioBuffer": "vibewhl.core.buffer",
    "AudioClip": "vibewhl.core.playlist",
    "AutomationClip": "vibewhl.core.playlist",
    "AutomationLane": "vibewhl.core.automation",
    "Bus": "vibewhl.assembly.session",
    "CCEvent": "vibewhl.core.timeline",
    "Chord": "vibewhl.theory",
    "DSPExecutionError": "vibewhl.core.errors",
    "DrumKit": "vibewhl.instruments.drum_kit",
    "FXChain": "vibewhl.fx.chain",
    "Key": "vibewhl.theory",
    "LookupValidationError": "vibewhl.core.errors",
    "MissingDependencyError": "vibewhl.core.errors",
    "ModulationRoute": "vibewhl.assembly.session",
    "NoteEvent": "vibewhl.core.timeline",
    "ParameterValidationError": "vibewhl.core.errors",
    "Pattern": "vibewhl.core.pattern",
    "PatternClip": "vibewhl.core.playlist",
    "PitchBendEvent": "vibewhl.core.timeline",
    "Playlist": "vibewhl.core.playlist",
    "RenderBundle": "vibewhl.assembly.session",
    "SAMPLE_RATE": "vibewhl.core.buffer",
    "SFX": "vibewhl.instruments.faust_sfx",
    "SFZInstrument": "vibewhl.instruments.sfz",
    "SampleInstrument": "vibewhl.instruments.sampler",
    "Section": "vibewhl.core.playlist",
    "SendRoute": "vibewhl.assembly.session",
    "Session": "vibewhl.assembly.session",
    "SessionValidationError": "vibewhl.core.errors",
    "SidechainRoute": "vibewhl.assembly.session",
    "SoundFont": "vibewhl.instruments.soundfont",
    "StudioBundle": "vibewhl.instruments.studio",
    "Synth": "vibewhl.instruments.faust_synths",
    "Timeline": "vibewhl.core.timeline",
    "Track": "vibewhl.assembly.session",
    "TypeValidationError": "vibewhl.core.errors",
    "VibewhlError": "vibewhl.core.errors",
    "apply_groove": "vibewhl.theory",
    "audio_to_midi": "vibewhl.core.transcription",
    "create_studio_session": "vibewhl.assembly.workflow",
    "extract_groove_from_audio": "vibewhl.core.transcription",
    "master_bus": "vibewhl.fx.master",
    "measure_true_peak_dbtp": "vibewhl.fx.master",
    "midi_to_note": "vibewhl.theory",
    "note_to_midi": "vibewhl.theory",
    "voice_lead": "vibewhl.theory",
}

__all__ = [
    "SAMPLE_RATE",
    "SFX",
    "AssetNotFoundError",
    "AudioBuffer",
    "AudioClip",
    "AutomationClip",
    "AutomationLane",
    "Bus",
    "CCEvent",
    "Chord",
    "DSPExecutionError",
    "DrumKit",
    "FXChain",
    "Key",
    "LookupValidationError",
    "MissingDependencyError",
    "ModulationRoute",
    "NoteEvent",
    "ParameterValidationError",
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
    "SessionValidationError",
    "SidechainRoute",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "Timeline",
    "Track",
    "TypeValidationError",
    "VibewhlError",
    "__version__",
    "apply_groove",
    "audio_to_midi",
    "create_studio_session",
    "extract_groove_from_audio",
    "master_bus",
    "measure_true_peak_dbtp",
    "midi_to_note",
    "note_to_midi",
    "voice_lead",
]

# Deprecated top-level re-exports retained for backward compatibility.
# Each entry maps the legacy root symbol name to its canonical submodule.
_DEPRECATED_EXPORTS: dict[str, str] = {
    "ADSRModulator": "vibewhl.core",
    "AMP_MODELS": "vibewhl.fx",
    "AssetPlanItem": "vibewhl.assets",
    "AudioAnalysisReport": "vibewhl.core",
    "AudioAnalyzer": "vibewhl.core",
    "AutomationPoint": "vibewhl.core",
    "BeatSlicer": "vibewhl.instruments",
    "CABINET_PRESETS": "vibewhl.fx",
    "CCSpec": "vibewhl.core",
    "CHANNEL_CHAIN_PRESETS": "vibewhl.fx",
    "ChordBlock": "vibewhl.core",
    "ChordLane": "vibewhl.core",
    "Clip": "vibewhl.core",
    "DRAWBAR_NAMES": "vibewhl.instruments",
    "DRAWBAR_RATIOS": "vibewhl.instruments",
    "DRUM_PRESETS": "vibewhl.instruments",
    "DitherMode": "vibewhl.core",
    "DrawbarOrgan": "vibewhl.instruments",
    "DrumPad": "vibewhl.instruments",
    "DrumPadLayer": "vibewhl.instruments",
    "EnvelopeFollower": "vibewhl.core",
    "ExportConfig": "vibewhl.core",
    "ExportFormat": "vibewhl.core",
    "ExportMetadata": "vibewhl.core",
    "ExpressiveInstrumentMixin": "vibewhl.instruments",
    "FMOperator": "vibewhl.instruments",
    "FMSynth": "vibewhl.instruments",
    "FM_ALGORITHMS": "vibewhl.instruments",
    "FM_PRESETS": "vibewhl.instruments",
    "FOLEY_PRESETS": "vibewhl.instruments",
    "FXStage": "vibewhl.fx",
    "FXStageDescriptor": "vibewhl.fx",
    "FXStageSpec": "vibewhl.core",
    "FX_STAGE_REGISTRY": "vibewhl.fx",
    "FrequencySplitFX": "vibewhl.fx",
    "GENRE_PALETTES": "vibewhl.instruments",
    "GOAL_KNOB_NAMES": "vibewhl.fx",
    "GenrePalette": "vibewhl.instruments",
    "GranularSynth": "vibewhl.instruments",
    "GrooveTemplate": "vibewhl.theory",
    "IR_REGISTRY": "vibewhl.assets",
    "ISO_THIRD_OCTAVE_CENTERS_HZ": "vibewhl.core",
    "InstrumentProtocol": "vibewhl.instruments",
    "InstrumentRegistry": "vibewhl.assembly",
    "InterchangeIssue": "vibewhl.core",
    "InterchangeReport": "vibewhl.core",
    "JointStereoSMSModel": "vibewhl.core",
    "KeyMap": "vibewhl.core",
    "KeyMarker": "vibewhl.core",
    "KeySignatureEvent": "vibewhl.core",
    "KeyboardMapping": "vibewhl.theory",
    "LFO": "vibewhl.core",
    "MAQAM_QUARTER_TONE_CENTS": "vibewhl.theory",
    "MASTER_LOOKS": "vibewhl.fx",
    "MacroKnob": "vibewhl.core",
    "MacroRoute": "vibewhl.core",
    "MasterLook": "vibewhl.fx",
    "MeterChange": "vibewhl.theory",
    "MeterMap": "vibewhl.theory",
    "MidSideFX": "vibewhl.fx",
    "MidiData": "vibewhl.core",
    "MidiFXChain": "vibewhl.core",
    "MidiFXStage": "vibewhl.core",
    "ModulationGraph": "vibewhl.core",
    "ModulatorRoute": "vibewhl.core",
    "MultiResSMSModel": "vibewhl.core",
    "MultiZoneSampler": "vibewhl.instruments",
    "MultibandBand": "vibewhl.fx",
    "NoteExpression": "vibewhl.core",
    "NoteSpec": "vibewhl.core",
    "ORGAN_PRESETS": "vibewhl.instruments",
    "OfflineAssetError": "vibewhl.assets",
    "PROGRESSION_PRESETS": "vibewhl.theory",
    "ParallelFX": "vibewhl.fx",
    "ParameterSpec": "vibewhl.core",
    "ParsedSCL": "vibewhl.theory",
    "PhaseHotspot": "vibewhl.core",
    "PitchBendSpec": "vibewhl.core",
    "PolymeterOverlay": "vibewhl.theory",
    "Preset": "vibewhl.core",
    "PreviewResult": "vibewhl.assembly",
    "ProcessorNode": "vibewhl.core",
    "ProgramChangeEvent": "vibewhl.core",
    "ProgressionPreset": "vibewhl.theory",
    "RHYTHM_PATTERNS": "vibewhl.theory",
    "ReferenceComparison": "vibewhl.core",
    "ReportDiff": "vibewhl.core",
    "ReverseEngineerResult": "vibewhl.core",
    "RhythmPattern": "vibewhl.theory",
    "RoleSpec": "vibewhl.core",
    "SFZRegion": "vibewhl.instruments",
    "SMSChannelModel": "vibewhl.core",
    "SMSModel": "vibewhl.core",
    "STUDIO_IR_DEFAULTS": "vibewhl.assets",
    "STUDIO_SFZ_DEFAULTS": "vibewhl.assets",
    "STUDIO_SOUNDFONT": "vibewhl.assets",
    "STUDIO_STARTER_PACK": "vibewhl.assets",
    "SUBTRACTIVE_PRESETS": "vibewhl.instruments",
    "SUPPORTED_FX_STAGES": "vibewhl.fx",
    "SYNTH_PRESETS": "vibewhl.instruments",
    "SampleZone": "vibewhl.instruments",
    "SectionLane": "vibewhl.core",
    "SectionsLane": "vibewhl.core",
    "SoundEntry": "vibewhl.instruments",
    "StemDiagnostics": "vibewhl.core",
    "StemMaskingEntry": "vibewhl.core",
    "StepModulator": "vibewhl.core",
    "StudioRoleSpec": "vibewhl.assets",
    "SubtractiveSynth": "vibewhl.instruments",
    "SynthModRoute": "vibewhl.instruments",
    "TUNING_PRESETS": "vibewhl.theory",
    "TuningSystem": "vibewhl.theory",
    "VCAGroup": "vibewhl.assembly",
    "ValidationIssue": "vibewhl.assembly",
    "ValidationReport": "vibewhl.assembly",
    "WORLD_SYNTH_PRESETS": "vibewhl.instruments",
    "WavetableSynth": "vibewhl.instruments",
    "analyze_audio": "vibewhl.core",
    "analyze_joint_stereo_sms": "vibewhl.core",
    "analyze_multires_sms": "vibewhl.core",
    "analyze_reference_timbre": "vibewhl.core",
    "analyze_sms": "vibewhl.core",
    "analyze_stems": "vibewhl.core",
    "anime_piano_comp": "vibewhl.theory",
    "apply_dither": "vibewhl.core",
    "arpeggiate": "vibewhl.theory",
    "auto_pan": "vibewhl.fx",
    "automated_filter": "vibewhl.fx",
    "bed_squeak": "vibewhl.instruments",
    "blackadder_chord": "vibewhl.theory",
    "boing": "vibewhl.instruments",
    "build_anime_structure": "vibewhl.core",
    "build_fx_chain_from_preset": "vibewhl.assembly",
    "build_instrument_from_preset": "vibewhl.assembly",
    "build_master_chain": "vibewhl.fx",
    "build_master_look_chain": "vibewhl.fx",
    "build_midi_fx_chain_from_preset": "vibewhl.assembly",
    "cabinet_ir": "vibewhl.fx",
    "cartoon_pop": "vibewhl.instruments",
    "channel_utility": "vibewhl.fx",
    "chop_notes": "vibewhl.core",
    "clear_faust_compile_cache": "vibewhl.instruments",
    "clock_tick": "vibewhl.instruments",
    "coin_pendulum": "vibewhl.instruments",
    "compare_reports": "vibewhl.core",
    "compare_to_reference": "vibewhl.core",
    "configure_genre_console": "vibewhl.instruments",
    "console_strip": "vibewhl.fx",
    "convolve_reverb": "vibewhl.fx",
    "create_http_client": "vibewhl.assets",
    "de_harsh_eq": "vibewhl.fx",
    "design_sound": "vibewhl.instruments",
    "ducked_dark_echo": "vibewhl.fx",
    "dynamic_eq": "vibewhl.fx",
    "dynamic_vocal_pocket": "vibewhl.fx",
    "effect_catalog": "vibewhl.assembly",
    "ensure_genre_banks": "vibewhl.instruments",
    "ensure_ir": "vibewhl.assets",
    "ensure_sfz_bank": "vibewhl.assets",
    "ensure_soundfont": "vibewhl.assets",
    "ensure_studio_pack": "vibewhl.assets",
    "estimate_pitch_key_tempo": "vibewhl.core",
    "evaluate_modulation_graph": "vibewhl.core",
    "evaluate_modulator": "vibewhl.core",
    "export_catalog": "vibewhl.assembly",
    "export_dawproject": "vibewhl.assembly",
    "export_midi": "vibewhl.core",
    "expression_swell": "vibewhl.core",
    "extract_groove": "vibewhl.theory",
    "faust_compile_cache_stats": "vibewhl.instruments",
    "flam_notes": "vibewhl.core",
    "formant_shift": "vibewhl.fx",
    "future_bass_wobble": "vibewhl.fx",
    "generate_cabinet_ir": "vibewhl.fx",
    "generate_ir": "vibewhl.fx",
    "get_assets_dir": "vibewhl.assets",
    "get_channel_chain": "vibewhl.fx",
    "get_genre_palette": "vibewhl.instruments",
    "get_instrument_registry": "vibewhl.assembly",
    "get_starter_sfz": "vibewhl.assets",
    "goal_knob": "vibewhl.fx",
    "guitar_amp": "vibewhl.fx",
    "haas_delay": "vibewhl.fx",
    "hard_cut": "vibewhl.fx",
    "humanize_notes": "vibewhl.core",
    "import_dawproject": "vibewhl.assembly",
    "import_midi": "vibewhl.core",
    "insert_passing_diminished": "vibewhl.theory",
    "instrument_catalog": "vibewhl.assembly",
    "is_ir_cached": "vibewhl.assets",
    "is_sfz_bank_cached": "vibewhl.assets",
    "jrock_strum_16th": "vibewhl.theory",
    "list_progressions": "vibewhl.theory",
    "list_sample_categories": "vibewhl.instruments",
    "list_samples": "vibewhl.instruments",
    "list_soundbanks": "vibewhl.assets",
    "list_starter_sfz": "vibewhl.assets",
    "list_wavetables": "vibewhl.instruments",
    "load_preset": "vibewhl.core",
    "load_sample": "vibewhl.instruments",
    "load_wavetable": "vibewhl.instruments",
    "metal_friction_riser": "vibewhl.instruments",
    "mid_side_eq": "vibewhl.fx",
    "midi_fx_catalog": "vibewhl.assembly",
    "mrstft_mel_loss": "vibewhl.core",
    "multiband_compressor": "vibewhl.fx",
    "multiband_imager": "vibewhl.fx",
    "multiband_saturator": "vibewhl.fx",
    "multiband_sidechain_duck": "vibewhl.fx",
    "note_value_to_beats": "vibewhl.core",
    "notes_from_preset": "vibewhl.core",
    "notes_to_gate_array": "vibewhl.core",
    "octave_bass": "vibewhl.theory",
    "optical_leveler": "vibewhl.fx",
    "parallel_saturate": "vibewhl.fx",
    "parse_kbm": "vibewhl.theory",
    "parse_scl": "vibewhl.theory",
    "pattern_from_preset": "vibewhl.core",
    "pitch_correct": "vibewhl.fx",
    "pitch_up_sweep": "vibewhl.instruments",
    "plan_assets": "vibewhl.assets",
    "plan_genre_banks": "vibewhl.instruments",
    "polyrhythm_events": "vibewhl.theory",
    "power_down_glitch": "vibewhl.instruments",
    "preset_for_role": "vibewhl.core",
    "preset_from_fx_chain": "vibewhl.assembly",
    "preset_from_instrument": "vibewhl.core",
    "preset_from_midi_fx_chain": "vibewhl.core",
    "preset_from_pattern": "vibewhl.core",
    "quiz_correct": "vibewhl.instruments",
    "quiz_wrong": "vibewhl.instruments",
    "read_audio_metadata": "vibewhl.core",
    "register_fx_stage": "vibewhl.fx",
    "render_drum_preset": "vibewhl.instruments",
    "render_drumsynth": "vibewhl.instruments",
    "render_foley": "vibewhl.instruments",
    "render_kicker": "vibewhl.instruments",
    "render_rhythm_pattern": "vibewhl.theory",
    "render_sfxr": "vibewhl.instruments",
    "reverse_buffer": "vibewhl.instruments",
    "reverse_crash": "vibewhl.instruments",
    "reverse_engineer_mix": "vibewhl.core",
    "reverse_suck": "vibewhl.instruments",
    "rotary_speaker": "vibewhl.fx",
    "save_preset": "vibewhl.core",
    "shape_dynamics": "vibewhl.theory",
    "shimmer_reverb": "vibewhl.fx",
    "sidechain_duck": "vibewhl.fx",
    "slide_whistle": "vibewhl.instruments",
    "soft_clipper": "vibewhl.fx",
    "soundbank_catalog": "vibewhl.assembly",
    "sparkle_chime": "vibewhl.instruments",
    "squeaky_toy": "vibewhl.instruments",
    "stereo_metrics": "vibewhl.core",
    "strum_chord": "vibewhl.theory",
    "stutter_glitch": "vibewhl.fx",
    "supermassive_reverb": "vibewhl.fx",
    "sustain_pedal_events": "vibewhl.core",
    "synth_hardcore_kick": "vibewhl.instruments",
    "synthesize_joint_stereo_sms": "vibewhl.core",
    "synthesize_multires_sms": "vibewhl.core",
    "synthesize_sms": "vibewhl.core",
    "tape_delay": "vibewhl.fx",
    "tape_stop": "vibewhl.fx",
    "time_stretch": "vibewhl.instruments",
    "trance_gate": "vibewhl.fx",
    "transient_shaper": "vibewhl.fx",
    "tritone_substitute": "vibewhl.theory",
    "tuplet_events": "vibewhl.theory",
    "validate_m4a_export_options": "vibewhl.core",
    "vibrato": "vibewhl.fx",
    "vocoder": "vibewhl.fx",
    "water_drop": "vibewhl.instruments",
    "white_noise_downlifter": "vibewhl.instruments",
    "white_noise_riser": "vibewhl.instruments",
    "windowed_fx": "vibewhl.fx",
}


def __getattr__(name: str) -> Any:
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as _pkg_version

        try:
            value = _pkg_version("vibewhl")
        except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
            value = "0.3.1"
        globals()["__version__"] = value
        return value
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name)
        value = getattr(module, name)
        globals()[name] = value
        return value
    target_module = _DEPRECATED_EXPORTS.get(name)
    if target_module is not None:
        warnings.warn(
            f"Importing {name!r} from top-level 'vibewhl' is deprecated; "
            f"import it from {target_module!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            module = importlib.import_module(target_module)
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
