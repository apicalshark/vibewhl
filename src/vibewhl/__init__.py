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
    if not any(getattr(finder, "_vibewhl_llvm_guard", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _DawdreamerLLVMImportGuard())


_install_llvm_import_guard()

logging.getLogger("vibewhl").addHandler(logging.NullHandler())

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
        VCAGroup,
    )
    from vibewhl.assembly.workflow import create_studio_session
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.buffer import (
        SAMPLE_RATE,
        AudioBuffer,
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
    from vibewhl.core.transcription import audio_to_midi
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
        extract_groove_from_audio,
        midi_to_note,
        note_to_midi,
        voice_lead,
    )

_LAZY_IMPORTS: dict[str, str] = {
    'AudioBuffer': 'vibewhl.core.buffer',
    'AudioClip': 'vibewhl.core.playlist',
    'AutomationClip': 'vibewhl.core.playlist',
    'AutomationLane': 'vibewhl.core.automation',
    'Bus': 'vibewhl.assembly.session',
    'CCEvent': 'vibewhl.core.timeline',
    'Chord': 'vibewhl.theory',
    'DrumKit': 'vibewhl.instruments.drum_kit',
    'FXChain': 'vibewhl.fx.chain',
    'Key': 'vibewhl.theory',
    'ModulationRoute': 'vibewhl.assembly.session',
    'NoteEvent': 'vibewhl.core.timeline',
    'Pattern': 'vibewhl.core.pattern',
    'PatternClip': 'vibewhl.core.playlist',
    'PitchBendEvent': 'vibewhl.core.timeline',
    'Playlist': 'vibewhl.core.playlist',
    'RenderBundle': 'vibewhl.assembly.session',
    'SAMPLE_RATE': 'vibewhl.core.buffer',
    'SFX': 'vibewhl.instruments.faust_sfx',
    'SFZInstrument': 'vibewhl.instruments.sfz',
    'SampleInstrument': 'vibewhl.instruments.sampler',
    'Section': 'vibewhl.core.playlist',
    'SendRoute': 'vibewhl.assembly.session',
    'Session': 'vibewhl.assembly.session',
    'SidechainRoute': 'vibewhl.assembly.session',
    'SoundFont': 'vibewhl.instruments.soundfont',
    'StudioBundle': 'vibewhl.instruments.studio',
    'Synth': 'vibewhl.instruments.faust_synths',
    'Timeline': 'vibewhl.core.timeline',
    'Track': 'vibewhl.assembly.session',
    'VCAGroup': 'vibewhl.assembly.session',
    'apply_groove': 'vibewhl.theory',
    'audio_to_midi': 'vibewhl.core.transcription',
    'create_studio_session': 'vibewhl.assembly.workflow',
    'extract_groove_from_audio': 'vibewhl.theory',
    'master_bus': 'vibewhl.fx.master',
    'measure_true_peak_dbtp': 'vibewhl.fx.master',
    'midi_to_note': 'vibewhl.theory',
    'note_to_midi': 'vibewhl.theory',
    'voice_lead': 'vibewhl.theory',
}

__all__ = [
    'SAMPLE_RATE',
    'SFX',
    'AudioBuffer',
    'AudioClip',
    'AutomationClip',
    'AutomationLane',
    'Bus',
    'CCEvent',
    'Chord',
    'DrumKit',
    'FXChain',
    'Key',
    'ModulationRoute',
    'NoteEvent',
    'Pattern',
    'PatternClip',
    'PitchBendEvent',
    'Playlist',
    'RenderBundle',
    'SFZInstrument',
    'SampleInstrument',
    'Section',
    'SendRoute',
    'Session',
    'SidechainRoute',
    'SoundFont',
    'StudioBundle',
    'Synth',
    'Timeline',
    'Track',
    'VCAGroup',
    '__version__',
    'apply_groove',
    'audio_to_midi',
    'create_studio_session',
    'extract_groove_from_audio',
    'master_bus',
    'measure_true_peak_dbtp',
    'midi_to_note',
    'note_to_midi',
    'voice_lead',
]

# Deprecated top-level re-exports retained for backward compatibility.
# Each entry maps the legacy root symbol name to its canonical submodule.
_DEPRECATED_EXPORTS: dict[str, str] = {
    'ADSRModulator': 'vibewhl.core.modulation',
    'AMP_MODELS': 'vibewhl.fx.amp_cab',
    'AssetPlanItem': 'vibewhl.assets',
    'AudioAnalysisReport': 'vibewhl.analysis',
    'AudioAnalyzer': 'vibewhl.analysis',
    'AutomationPoint': 'vibewhl.core.automation',
    'BeatSlicer': 'vibewhl.instruments.sampler',
    'CABINET_PRESETS': 'vibewhl.fx.amp_cab',
    'CCSpec': 'vibewhl.core.presets',
    'CHANNEL_CHAIN_PRESETS': 'vibewhl.fx.studio_chains',
    'ChordBlock': 'vibewhl.core.playlist',
    'ChordLane': 'vibewhl.core.playlist',
    'Clip': 'vibewhl.core.playlist',
    'DRAWBAR_NAMES': 'vibewhl.instruments.parameterized_synths',
    'DRAWBAR_RATIOS': 'vibewhl.instruments.parameterized_synths',
    'DRUM_PRESETS': 'vibewhl.instruments.drum_kit',
    'DitherMode': 'vibewhl.core.dither',
    'DrawbarOrgan': 'vibewhl.instruments.parameterized_synths',
    'DrumPad': 'vibewhl.instruments.drum_kit',
    'DrumPadLayer': 'vibewhl.instruments.drum_kit',
    'EnvelopeFollower': 'vibewhl.core.modulation',
    'ExportConfig': 'vibewhl.core.export',
    'ExportFormat': 'vibewhl.core.export',
    'ExportMetadata': 'vibewhl.core.export',
    'FMOperator': 'vibewhl.instruments.parameterized_synths',
    'FMSynth': 'vibewhl.instruments.parameterized_synths',
    'FM_ALGORITHMS': 'vibewhl.instruments.parameterized_synths',
    'FM_PRESETS': 'vibewhl.instruments.parameterized_synths',
    'FOLEY_PRESETS': 'vibewhl.foley',
    'FXStage': 'vibewhl.fx.chain',
    'FXStageDescriptor': 'vibewhl.fx.chain',
    'FX_STAGE_REGISTRY': 'vibewhl.fx.chain',
    'GOAL_KNOB_NAMES': 'vibewhl.fx.studio_chains',
    'register_fx_stage': 'vibewhl.fx.chain',
    'preset_from_fx_chain': 'vibewhl.assembly.presets',
    'preset_from_instrument': 'vibewhl.core.presets',
    'preset_from_midi_fx_chain': 'vibewhl.core.presets',
    'InstrumentRegistry': 'vibewhl.assembly.registry',
    'get_instrument_registry': 'vibewhl.assembly.registry',
    'ExpressiveInstrumentMixin': 'vibewhl.instruments.protocol',
    'InstrumentProtocol': 'vibewhl.instruments.protocol',
    'ParameterSpec': 'vibewhl.core.params',
    'FXStageSpec': 'vibewhl.core.presets',
    'FrequencySplitFX': 'vibewhl.fx.racks',
    'GENRE_PALETTES': 'vibewhl.genres',
    'GenrePalette': 'vibewhl.genres',
    'GranularSynth': 'vibewhl.instruments.granular',
    'GrooveTemplate': 'vibewhl.theory',
    'IR_REGISTRY': 'vibewhl.assets',
    'ISO_THIRD_OCTAVE_CENTERS_HZ': 'vibewhl.analysis',
    'InterchangeIssue': 'vibewhl.core.interchange',
    'InterchangeReport': 'vibewhl.core.interchange',
    'JointStereoSMSModel': 'vibewhl.analysis',
    'KeyMap': 'vibewhl.core.playlist',
    'KeyMarker': 'vibewhl.core.playlist',
    'KeySignatureEvent': 'vibewhl.core.midi_io',
    'KeyboardMapping': 'vibewhl.theory',
    'LFO': 'vibewhl.core.modulation',
    'MAQAM_QUARTER_TONE_CENTS': 'vibewhl.genres',
    'MASTER_LOOKS': 'vibewhl.fx.master',
    'MacroKnob': 'vibewhl.core.modulation',
    'MacroRoute': 'vibewhl.core.modulation',
    'MasterLook': 'vibewhl.fx.master',
    'MeterChange': 'vibewhl.theory',
    'MeterMap': 'vibewhl.theory',
    'MidSideFX': 'vibewhl.fx.racks',
    'MidiData': 'vibewhl.core.midi_io',
    'MidiFXChain': 'vibewhl.core.midi_fx',
    'MidiFXStage': 'vibewhl.core.midi_fx',
    'ModulationGraph': 'vibewhl.core.modulation',
    'export_dawproject': 'vibewhl.assembly.dawproject',
    'import_dawproject': 'vibewhl.assembly.dawproject',
    'ModulatorRoute': 'vibewhl.core.modulation',
    'evaluate_modulation_graph': 'vibewhl.core.modulation',
    'notes_to_gate_array': 'vibewhl.core.modulation',
    'MultiResSMSModel': 'vibewhl.analysis',
    'MultiZoneSampler': 'vibewhl.instruments.sampler',
    'MultibandBand': 'vibewhl.fx.effects',
    'NoteExpression': 'vibewhl.core.timeline',
    'NoteSpec': 'vibewhl.core.presets',
    'ORGAN_PRESETS': 'vibewhl.instruments.parameterized_synths',
    'OfflineAssetError': 'vibewhl.assets',
    'PROGRESSION_PRESETS': 'vibewhl.theory',
    'ParallelFX': 'vibewhl.fx.chain',
    'ParsedSCL': 'vibewhl.theory',
    'PhaseHotspot': 'vibewhl.analysis',
    'PitchBendSpec': 'vibewhl.core.presets',
    'PolymeterOverlay': 'vibewhl.theory',
    'Preset': 'vibewhl.core.presets',
    'PreviewResult': 'vibewhl.assembly.session',
    'ProcessorNode': 'vibewhl.analysis',
    'ProgramChangeEvent': 'vibewhl.core.midi_io',
    'ProgressionPreset': 'vibewhl.theory',
    'RHYTHM_PATTERNS': 'vibewhl.theory',
    'ReferenceComparison': 'vibewhl.analysis',
    'ReportDiff': 'vibewhl.analysis',
    'ReverseEngineerResult': 'vibewhl.analysis',
    'RhythmPattern': 'vibewhl.theory',
    'RoleSpec': 'vibewhl.core.workflow',
    'SFZRegion': 'vibewhl.instruments.sfz',
    'SMSChannelModel': 'vibewhl.analysis',
    'SMSModel': 'vibewhl.analysis',
    'STUDIO_IR_DEFAULTS': 'vibewhl.assets',
    'STUDIO_SFZ_DEFAULTS': 'vibewhl.assets',
    'STUDIO_SOUNDFONT': 'vibewhl.assets',
    'STUDIO_STARTER_PACK': 'vibewhl.assets',
    'SUBTRACTIVE_PRESETS': 'vibewhl.instruments.parameterized_synths',
    'SUPPORTED_FX_STAGES': 'vibewhl.fx.chain',
    'SYNTH_PRESETS': 'vibewhl.instruments.faust_synths',
    'SampleZone': 'vibewhl.instruments.sampler',
    'SectionLane': 'vibewhl.core.playlist',
    'SectionsLane': 'vibewhl.core.playlist',
    'SoundEntry': 'vibewhl.instruments.sample_library',
    'StemDiagnostics': 'vibewhl.analysis',
    'StemMaskingEntry': 'vibewhl.analysis',
    'StepModulator': 'vibewhl.core.modulation',
    'StudioRoleSpec': 'vibewhl.assets',
    'SubtractiveSynth': 'vibewhl.instruments.parameterized_synths',
    'SynthModRoute': 'vibewhl.instruments.parameterized_synths',
    'TUNING_PRESETS': 'vibewhl.theory',
    'TuningSystem': 'vibewhl.theory',
    'ValidationIssue': 'vibewhl.assembly.session',
    'ValidationReport': 'vibewhl.assembly.session',
    'WORLD_SYNTH_PRESETS': 'vibewhl.genres',
    'WavetableSynth': 'vibewhl.instruments.wavetable',
    'analyze_audio': 'vibewhl.analysis',
    'analyze_joint_stereo_sms': 'vibewhl.analysis',
    'analyze_multires_sms': 'vibewhl.analysis',
    'analyze_reference_timbre': 'vibewhl.analysis',
    'analyze_sms': 'vibewhl.analysis',
    'analyze_stems': 'vibewhl.analysis',
    'anime_piano_comp': 'vibewhl.genres',
    'apply_dither': 'vibewhl.core.dither',
    'arpeggiate': 'vibewhl.theory',
    'auto_pan': 'vibewhl.fx.effects',
    'automated_filter': 'vibewhl.fx.effects',
    'bed_squeak': 'vibewhl.foley',
    'blackadder_chord': 'vibewhl.genres',
    'boing': 'vibewhl.foley',
    'build_anime_structure': 'vibewhl.genres',
    'build_fx_chain_from_preset': 'vibewhl.assembly.presets',
    'build_instrument_from_preset': 'vibewhl.assembly.presets',
    'build_midi_fx_chain_from_preset': 'vibewhl.assembly.presets',
    'build_master_chain': 'vibewhl.fx.master',
    'build_master_look_chain': 'vibewhl.fx.master',
    'cabinet_ir': 'vibewhl.fx.amp_cab',
    'cartoon_pop': 'vibewhl.foley',
    'channel_utility': 'vibewhl.fx.racks',
    'chop_notes': 'vibewhl.core.workflow',
    'clear_faust_compile_cache': 'vibewhl.instruments.faust_synths',
    'clock_tick': 'vibewhl.foley',
    'coin_pendulum': 'vibewhl.foley',
    'compare_reports': 'vibewhl.analysis',
    'compare_to_reference': 'vibewhl.analysis',
    'configure_genre_console': 'vibewhl.genres',
    'console_strip': 'vibewhl.fx.console',
    'convolve_reverb': 'vibewhl.fx.reverb',
    'create_http_client': 'vibewhl.assets',
    'de_harsh_eq': 'vibewhl.fx.studio_chains',
    'design_sound': 'vibewhl.instruments.drum_kit',
    'ducked_dark_echo': 'vibewhl.fx.studio_chains',
    'dynamic_eq': 'vibewhl.fx.effects',
    'dynamic_vocal_pocket': 'vibewhl.fx.routing',
    'effect_catalog': 'vibewhl.assembly.catalog',
    'ensure_genre_banks': 'vibewhl.genres',
    'ensure_ir': 'vibewhl.assets',
    'ensure_sfz_bank': 'vibewhl.assets',
    'ensure_soundfont': 'vibewhl.assets',
    'ensure_studio_pack': 'vibewhl.assets',
    'estimate_pitch_key_tempo': 'vibewhl.analysis',
    'evaluate_modulator': 'vibewhl.core.modulation',
    'export_catalog': 'vibewhl.core.catalog',
    'export_midi': 'vibewhl.core.midi_io',
    'expression_swell': 'vibewhl.core.timeline',
    'extract_groove': 'vibewhl.theory',
    'faust_compile_cache_stats': 'vibewhl.instruments.faust_synths',
    'flam_notes': 'vibewhl.core.workflow',
    'formant_shift': 'vibewhl.fx.vocal_dsp',
    'future_bass_wobble': 'vibewhl.genres',
    'generate_cabinet_ir': 'vibewhl.fx.amp_cab',
    'generate_ir': 'vibewhl.fx.reverb',
    'get_assets_dir': 'vibewhl.assets',
    'get_channel_chain': 'vibewhl.fx.studio_chains',
    'get_genre_palette': 'vibewhl.genres',
    'get_starter_sfz': 'vibewhl.assets',
    'goal_knob': 'vibewhl.fx.studio_chains',
    'guitar_amp': 'vibewhl.fx.amp_cab',
    'haas_delay': 'vibewhl.fx.racks',
    'hard_cut': 'vibewhl.fx.effects',
    'humanize_notes': 'vibewhl.core.workflow',
    'import_midi': 'vibewhl.core.midi_io',
    'insert_passing_diminished': 'vibewhl.theory',
    'instrument_catalog': 'vibewhl.assembly.catalog',
    'is_ir_cached': 'vibewhl.assets',
    'is_sfz_bank_cached': 'vibewhl.assets',
    'jrock_strum_16th': 'vibewhl.genres',
    'list_progressions': 'vibewhl.theory',
    'list_sample_categories': 'vibewhl.instruments.sample_library',
    'list_samples': 'vibewhl.instruments.sample_library',
    'list_soundbanks': 'vibewhl.assets',
    'list_starter_sfz': 'vibewhl.assets',
    'list_wavetables': 'vibewhl.instruments.sample_library',
    'load_preset': 'vibewhl.core.presets',
    'load_sample': 'vibewhl.instruments.sample_library',
    'load_wavetable': 'vibewhl.instruments.sample_library',
    'metal_friction_riser': 'vibewhl.foley',
    'mid_side_eq': 'vibewhl.fx.racks',
    'midi_fx_catalog': 'vibewhl.core.catalog',
    'mrstft_mel_loss': 'vibewhl.analysis',
    'multiband_compressor': 'vibewhl.fx.effects',
    'multiband_imager': 'vibewhl.fx.racks',
    'multiband_saturator': 'vibewhl.fx.saturation',
    'multiband_sidechain_duck': 'vibewhl.fx.routing',
    'note_value_to_beats': 'vibewhl.core.modulation',
    'notes_from_preset': 'vibewhl.core.presets',
    'octave_bass': 'vibewhl.theory',
    'optical_leveler': 'vibewhl.fx.dynamics',
    'parallel_saturate': 'vibewhl.fx.routing',
    'parse_kbm': 'vibewhl.theory',
    'parse_scl': 'vibewhl.theory',
    'pattern_from_preset': 'vibewhl.core.presets',
    'pitch_correct': 'vibewhl.fx.vocal_dsp',
    'pitch_up_sweep': 'vibewhl.foley',
    'plan_assets': 'vibewhl.assets',
    'plan_genre_banks': 'vibewhl.genres',
    'polyrhythm_events': 'vibewhl.theory',
    'power_down_glitch': 'vibewhl.foley',
    'preset_for_role': 'vibewhl.core.workflow',
    'preset_from_pattern': 'vibewhl.core.presets',
    'quiz_correct': 'vibewhl.foley',
    'quiz_wrong': 'vibewhl.foley',
    'read_audio_metadata': 'vibewhl.core.export',
    'render_drum_preset': 'vibewhl.instruments.drum_kit',
    'render_drumsynth': 'vibewhl.instruments.drumsynth',
    'render_foley': 'vibewhl.foley',
    'render_kicker': 'vibewhl.instruments.drum_kit',
    'render_rhythm_pattern': 'vibewhl.theory',
    'render_sfxr': 'vibewhl.instruments.drum_kit',
    'reverse_buffer': 'vibewhl.instruments.sampler',
    'reverse_crash': 'vibewhl.foley',
    'reverse_engineer_mix': 'vibewhl.analysis',
    'reverse_suck': 'vibewhl.foley',
    'rotary_speaker': 'vibewhl.fx.effects',
    'save_preset': 'vibewhl.core.presets',
    'shape_dynamics': 'vibewhl.theory',
    'shimmer_reverb': 'vibewhl.fx.reverb',
    'sidechain_duck': 'vibewhl.fx.routing',
    'slide_whistle': 'vibewhl.foley',
    'soft_clipper': 'vibewhl.fx.effects',
    'soundbank_catalog': 'vibewhl.assembly.catalog',
    'sparkle_chime': 'vibewhl.foley',
    'squeaky_toy': 'vibewhl.foley',
    'stereo_metrics': 'vibewhl.analysis',
    'strum_chord': 'vibewhl.theory',
    'stutter_glitch': 'vibewhl.genres',
    'supermassive_reverb': 'vibewhl.fx.reverb',
    'sustain_pedal_events': 'vibewhl.core.timeline',
    'synth_hardcore_kick': 'vibewhl.genres',
    'synthesize_joint_stereo_sms': 'vibewhl.analysis',
    'synthesize_multires_sms': 'vibewhl.analysis',
    'synthesize_sms': 'vibewhl.analysis',
    'tape_delay': 'vibewhl.fx.effects',
    'tape_stop': 'vibewhl.genres',
    'time_stretch': 'vibewhl.instruments.sampler',
    'trance_gate': 'vibewhl.genres',
    'transient_shaper': 'vibewhl.fx.studio_chains',
    'tritone_substitute': 'vibewhl.theory',
    'tuplet_events': 'vibewhl.theory',
    'validate_m4a_export_options': 'vibewhl.core.buffer',
    'vibrato': 'vibewhl.fx.effects',
    'vocoder': 'vibewhl.fx.vocal_dsp',
    'water_drop': 'vibewhl.foley',
    'white_noise_downlifter': 'vibewhl.foley',
    'white_noise_riser': 'vibewhl.foley',
    'windowed_fx': 'vibewhl.fx.effects',
}


def __getattr__(name: str) -> Any:
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as _pkg_version

        try:
            value = _pkg_version("vibewhl")
        except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
            value = "0.1.0"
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
        module = importlib.import_module(target_module)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
