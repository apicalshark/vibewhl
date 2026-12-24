"""Core audio buffer, timeline, pattern/playlist, and multi-track session primitives."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

from vibewhl.core._hooks import (
    register_asset_resolver_handlers as _register_asset_resolver_handlers,
)
from vibewhl.core._hooks import (
    register_audio_to_midi_handler as _register_audio_to_midi_handler,
)
from vibewhl.core._hooks import (
    register_export_handler as _register_export_handler,
)
from vibewhl.core._hooks import (
    register_midi_fx_factory as _register_midi_fx_factory,
)
from vibewhl.core._hooks import (
    register_stream_reader_handlers as _register_stream_reader_handlers,
)


def _lazy_stream_read_all(
    path: Any,
    *,
    target_sample_rate: int = 48000,
    allow_ffmpeg: bool = False,
) -> Any:
    from vibewhl.core.stream import AudioStreamReader

    with AudioStreamReader(
        path,
        target_sample_rate=target_sample_rate,
        allow_ffmpeg=allow_ffmpeg,
    ) as reader:
        return reader.read_all()


def _lazy_is_m4a_or_aac(path: Any) -> bool:
    from vibewhl.core.stream import _is_m4a_or_aac_file

    return _is_m4a_or_aac_file(path)


def _lazy_export_buffer(buf: Any, path: Any, **kwargs: Any) -> Any:
    from vibewhl.core.buffer import _UNSET as _BUFFER_UNSET
    from vibewhl.core.export import _UNSET as _EXPORT_UNSET
    from vibewhl.core.export import export_buffer

    if kwargs.get("dither_seed") is _BUFFER_UNSET:
        kwargs["dither_seed"] = _EXPORT_UNSET
    return export_buffer(buf, path, **kwargs)


def _lazy_audio_to_midi(*args: Any, **kwargs: Any) -> Any:
    from vibewhl.core.transcription import audio_to_midi

    return audio_to_midi(*args, **kwargs)


def _lazy_midi_fx_factory(*, seed: int = 0) -> Any:
    from vibewhl.core.midi_fx import MidiFXChain

    return MidiFXChain(seed=seed)


def _lazy_resolve_asset_path(
    raw_path: Any,
    *,
    asset_type: str = "audio",
    source_surface: str = "",
    must_exist: bool = True,
) -> Any:
    from vibewhl.core._asset_resolver import resolve_asset_path

    return resolve_asset_path(
        raw_path,
        asset_type=asset_type,
        source_surface=source_surface,
        must_exist=must_exist,
    )


def _lazy_record_asset_trace(
    original_path: Any,
    resolved_path: Any,
    *,
    asset_type: str = "audio",
    status: Any = "ok",
    source_surface: str = "",
) -> None:
    from vibewhl.core._asset_resolver import record_asset_trace

    record_asset_trace(
        original_path,
        resolved_path,
        asset_type=asset_type,
        status=status,
        source_surface=source_surface,
    )


def _lazy_is_asset_audit_mode() -> bool:
    from vibewhl.core._asset_resolver import is_asset_audit_mode

    return is_asset_audit_mode()


_register_stream_reader_handlers(_lazy_stream_read_all, _lazy_is_m4a_or_aac)
_register_export_handler(_lazy_export_buffer)
_register_audio_to_midi_handler(_lazy_audio_to_midi)
_register_midi_fx_factory(_lazy_midi_fx_factory)
_register_asset_resolver_handlers(
    _lazy_resolve_asset_path,
    _lazy_record_asset_trace,
    _lazy_is_asset_audit_mode,
)

if TYPE_CHECKING:
    from vibewhl.core._asset_resolver import (
        ASSET_DIRS_ENV_VAR,
        MANIFEST_FILENAME,
        AssetProviderProtocol,
        AssetRecord,
        AssetReference,
        AssetResolverState,
        asset_resolver_context,
        compute_file_sha256,
        get_active_asset_resolver,
        is_asset_audit_mode,
        load_asset_manifest,
        looks_like_filesystem_path,
        record_asset_trace,
        resolve_asset_path,
    )
    from vibewhl.core._wav_chunks import read_wav_riff_chunks
    from vibewhl.core._wildcards import (
        ALLOWED_WILDCARDS,
        WildcardContext,
        format_bitdepth,
        has_wildcards,
        resolve_wildcard_template,
        sanitize_token_value,
    )
    from vibewhl.core.analysis import (
        ISO_THIRD_OCTAVE_CENTERS_HZ,
        AudioAnalysisReport,
        AudioAnalyzer,
        PhaseHotspot,
        ReferenceComparison,
        ReportDiff,
        StemDiagnostics,
        StemMaskingEntry,
        analyze_audio,
        analyze_stems,
        compare_reports,
        compare_to_reference,
        estimate_pitch_key_tempo,
    )
    from vibewhl.core.automation import (
        AutomationLane,
        AutomationPoint,
        apply_gain_db_curve,
        apply_pan_automation,
        apply_pan_curve,
        apply_volume_automation,
        apply_width_automation,
        apply_width_curve,
    )
    from vibewhl.core.buffer import (
        SAMPLE_RATE,
        AudioBuffer,
        validate_m4a_export,
        validate_m4a_export_options,
    )
    from vibewhl.core.catalog import (
        Param,
        parse_faust_hsliders,
    )
    from vibewhl.core.comping import (
        CompRegion,
        TakeLane,
        split_on_transients,
        strip_silence,
    )
    from vibewhl.core.dither import (
        DitherMode,
        StreamingDitherer,
        apply_dither,
    )
    from vibewhl.core.dsp import (
        ANTI_DENORMAL_OFFSET,
        SILENCE_FLUSH_THRESHOLD,
        flush_subnormals,
        prepare_loudness_frames,
        safe_lfilter,
        safe_sosfilt,
        safe_sosfiltfilt,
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
    from vibewhl.core.export import (
        BwfMetadata,
        CueMarker,
        ExportBatchItem,
        ExportConfig,
        ExportFormat,
        ExportMetadata,
        ExportResult,
        SamplerLoop,
        export_buffer,
        export_buffer_batch,
        read_audio_metadata,
    )
    from vibewhl.core.freeze import (
        FreezeMode,
        TrackFreezeState,
    )
    from vibewhl.core.interchange import (
        InterchangeIssue,
        InterchangeReport,
    )
    from vibewhl.core.midi_fx import (
        MidiFXChain,
        MidiFXStage,
    )
    from vibewhl.core.midi_io import (
        KeySignatureEvent,
        MidiData,
        MidiExportResult,
        ProgramChangeEvent,
        export_midi,
        import_midi,
    )
    from vibewhl.core.modulation import (
        LFO,
        ADSRModulator,
        EnvelopeFollower,
        ExpressionModulator,
        KeytrackModulator,
        MacroKnob,
        MacroRoute,
        MacroRouteDisabledError,
        ModulationGraph,
        ModulatorRoute,
        NoteRandomModulator,
        StepModulator,
        VelocityModulator,
        emit_midi_cc,
        emit_midi_pitch_bend,
        evaluate_modulation_graph,
        evaluate_modulator,
        note_value_to_beats,
        notes_to_gate_array,
    )
    from vibewhl.core.musical_analysis import (
        KeyEstimate,
        MusicalAnalysisReport,
        OnsetResult,
        TempoResult,
        analyze_musical,
        detect_key,
        detect_onsets,
        detect_tempo,
    )
    from vibewhl.core.params import ParameterSpec
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playback import (
        PlaybackResult,
        detect_playback_backends,
        play_audio,
    )
    from vibewhl.core.playlist import (
        AudioClip,
        AutomationClip,
        ChordBlock,
        ChordLane,
        Clip,
        ClipFXProtocol,
        KeyMap,
        KeyMarker,
        PatternClip,
        Playlist,
        Section,
        SectionLane,
        SectionsLane,
        build_anime_structure,
    )
    from vibewhl.core.presets import (
        CCSpec,
        FXStageSpec,
        MacroBindingSpec,
        MidiFXStageSpec,
        NoteSpec,
        PitchBendSpec,
        Preset,
        RackLayerSpec,
        build_midi_fx_chain_from_preset,
        load_preset,
        notes_from_preset,
        pattern_from_preset,
        preset_from_instrument,
        preset_from_midi_fx_chain,
        preset_from_pattern,
        save_preset,
    )
    from vibewhl.core.reverse_engineer import (
        ProcessorNode,
        ReverseEngineerResult,
        analyze_reference_timbre,
        mrstft_mel_loss,
        reverse_engineer_mix,
        stereo_metrics,
    )
    from vibewhl.core.score_io import (
        ScoreData,
        export_abc,
        export_musicxml,
        export_score,
        format_abc,
        format_musicxml,
        import_abc,
        import_musicxml,
        import_score,
        parse_abc,
        parse_musicxml,
    )
    from vibewhl.core.sms_synth import (
        JointStereoSMSModel,
        MultiResSMSModel,
        SMSChannelModel,
        SMSModel,
        analyze_joint_stereo_sms,
        analyze_multires_sms,
        analyze_sms,
        synthesize_joint_stereo_sms,
        synthesize_multires_sms,
        synthesize_sms,
    )
    from vibewhl.core.stems import (
        DRUM_CLASS_MIDI_NOTES,
        DrumClass,
        DrumHit,
        DrumTransientAnalysis,
        StemMode,
        StemSeparationBackend,
        StemSeparationResult,
        analyze_drum_transients,
        get_stem_backend,
        register_stem_backend,
        separate_stems,
    )
    from vibewhl.core.stream import (
        AudioStreamReader,
        AudioStreamWriter,
        read_audio_file,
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
    from vibewhl.core.transcription import (
        audio_to_midi,
        extract_groove_from_audio,
    )
    from vibewhl.core.validation import (
        ValidationIssue,
        ValidationReport,
    )
    from vibewhl.core.warp import (
        VALID_WARP_MODES,
        WarpMarker,
        apply_warp_markers,
        build_tempo_sync_markers,
        pitch_shift_buffer,
        rebase_warp_markers,
        time_stretch_buffer,
    )
    from vibewhl.core.workflow import (
        RoleSpec,
        chop_notes,
        flam_notes,
        preset_for_role,
    )
    from vibewhl.theory.meter import (
        VALID_DENOMINATORS,
        AccentLevel,
        MeterChange,
        MeterChangeInput,
        MeterMap,
        PolymeterOverlay,
        default_accent_grouping,
    )

_LAZY_IMPORTS: dict[str, str] = {
    "ADSRModulator": "vibewhl.core.modulation",
    "ClipFXProtocol": "vibewhl.core.playlist",
    "CompRegion": "vibewhl.core.comping",
    "TakeLane": "vibewhl.core.comping",
    "split_on_transients": "vibewhl.core.comping",
    "strip_silence": "vibewhl.core.comping",
    "ExpressionModulator": "vibewhl.core.modulation",
    "KeytrackModulator": "vibewhl.core.modulation",
    "NoteRandomModulator": "vibewhl.core.modulation",
    "VelocityModulator": "vibewhl.core.modulation",
    "ALLOWED_WILDCARDS": "vibewhl.core._wildcards",
    "ASSET_DIRS_ENV_VAR": "vibewhl.core._asset_resolver",
    "AssetProviderProtocol": "vibewhl.core._asset_resolver",
    "AssetRecord": "vibewhl.core._asset_resolver",
    "AssetReference": "vibewhl.core._asset_resolver",
    "AssetResolverState": "vibewhl.core._asset_resolver",
    "MANIFEST_FILENAME": "vibewhl.core._asset_resolver",
    "asset_resolver_context": "vibewhl.core._asset_resolver",
    "compute_file_sha256": "vibewhl.core._asset_resolver",
    "get_active_asset_resolver": "vibewhl.core._asset_resolver",
    "is_asset_audit_mode": "vibewhl.core._asset_resolver",
    "load_asset_manifest": "vibewhl.core._asset_resolver",
    "looks_like_filesystem_path": "vibewhl.core._asset_resolver",
    "record_asset_trace": "vibewhl.core._asset_resolver",
    "resolve_asset_path": "vibewhl.core._asset_resolver",
    "ANTI_DENORMAL_OFFSET": "vibewhl.core.dsp",
    "AccentLevel": "vibewhl.theory.meter",
    "AssetNotFoundError": "vibewhl.core.errors",
    "AudioAnalysisReport": "vibewhl.core.analysis",
    "AudioAnalyzer": "vibewhl.core.analysis",
    "AudioBuffer": "vibewhl.core.buffer",
    "AudioClip": "vibewhl.core.playlist",
    "AudioStreamReader": "vibewhl.core.stream",
    "AudioStreamWriter": "vibewhl.core.stream",
    "AutomationClip": "vibewhl.core.playlist",
    "AutomationLane": "vibewhl.core.automation",
    "AutomationPoint": "vibewhl.core.automation",
    "BwfMetadata": "vibewhl.core._wav_chunks",
    "CCEvent": "vibewhl.core.timeline",
    "CCSpec": "vibewhl.core.presets",
    "ChordBlock": "vibewhl.core.playlist",
    "ChordLane": "vibewhl.core.playlist",
    "Clip": "vibewhl.core.playlist",
    "CueMarker": "vibewhl.core._wav_chunks",
    "DSPExecutionError": "vibewhl.core.errors",
    "DitherMode": "vibewhl.core.dither",
    "EnvelopeFollower": "vibewhl.core.modulation",
    "ExportConfig": "vibewhl.core.export",
    "ExportFormat": "vibewhl.core.export",
    "ExportMetadata": "vibewhl.core.export",
    "ExportResult": "vibewhl.core.export",
    "FXStageSpec": "vibewhl.core.presets",
    "FreezeMode": "vibewhl.core.freeze",
    "ISO_THIRD_OCTAVE_CENTERS_HZ": "vibewhl.core.analysis",
    "InterchangeIssue": "vibewhl.core.interchange",
    "InterchangeReport": "vibewhl.core.interchange",
    "JointStereoSMSModel": "vibewhl.core.sms_synth",
    "KeyEstimate": "vibewhl.core.musical_analysis",
    "KeyMap": "vibewhl.core.playlist",
    "KeyMarker": "vibewhl.core.playlist",
    "KeySignatureEvent": "vibewhl.core.midi_io",
    "LFO": "vibewhl.core.modulation",
    "LookupValidationError": "vibewhl.core.errors",
    "MacroBindingSpec": "vibewhl.core.presets",
    "MacroKnob": "vibewhl.core.modulation",
    "MacroRoute": "vibewhl.core.modulation",
    "MacroRouteDisabledError": "vibewhl.core.modulation",
    "MeterChange": "vibewhl.theory.meter",
    "MeterChangeInput": "vibewhl.theory.meter",
    "MeterMap": "vibewhl.theory.meter",
    "MidiData": "vibewhl.core.midi_io",
    "MidiExportResult": "vibewhl.core.midi_io",
    "MidiFXChain": "vibewhl.core.midi_fx",
    "MidiFXStage": "vibewhl.core.midi_fx",
    "MidiFXStageSpec": "vibewhl.core.presets",
    "MissingDependencyError": "vibewhl.core.errors",
    "ModulationGraph": "vibewhl.core.modulation",
    "ModulatorRoute": "vibewhl.core.modulation",
    "MultiResSMSModel": "vibewhl.core.sms_synth",
    "MusicalAnalysisReport": "vibewhl.core.musical_analysis",
    "NoteEvent": "vibewhl.core.timeline",
    "NoteExpression": "vibewhl.core.timeline",
    "NoteSpec": "vibewhl.core.presets",
    "OnsetResult": "vibewhl.core.musical_analysis",
    "Param": "vibewhl.core.catalog",
    "ParameterSpec": "vibewhl.core.params",
    "ParameterValidationError": "vibewhl.core.errors",
    "Pattern": "vibewhl.core.pattern",
    "PatternClip": "vibewhl.core.playlist",
    "PhaseHotspot": "vibewhl.core.analysis",
    "PitchBendEvent": "vibewhl.core.timeline",
    "PitchBendSpec": "vibewhl.core.presets",
    "PlaybackResult": "vibewhl.core.playback",
    "Playlist": "vibewhl.core.playlist",
    "PolymeterOverlay": "vibewhl.theory.meter",
    "Preset": "vibewhl.core.presets",
    "ProcessorNode": "vibewhl.core.reverse_engineer",
    "ProgramChangeEvent": "vibewhl.core.midi_io",
    "RackLayerSpec": "vibewhl.core.presets",
    "ReferenceComparison": "vibewhl.core.analysis",
    "ReportDiff": "vibewhl.core.analysis",
    "ReverseEngineerResult": "vibewhl.core.reverse_engineer",
    "RoleSpec": "vibewhl.core.workflow",
    "SAMPLE_RATE": "vibewhl.core.buffer",
    "SILENCE_FLUSH_THRESHOLD": "vibewhl.core.dsp",
    "SMSChannelModel": "vibewhl.core.sms_synth",
    "SMSModel": "vibewhl.core.sms_synth",
    "SamplerLoop": "vibewhl.core._wav_chunks",
    "ScoreData": "vibewhl.core.score_io",
    "Section": "vibewhl.core.playlist",
    "SectionLane": "vibewhl.core.playlist",
    "SectionsLane": "vibewhl.core.playlist",
    "SessionValidationError": "vibewhl.core.errors",
    "StemDiagnostics": "vibewhl.core.analysis",
    "StemMaskingEntry": "vibewhl.core.analysis",
    "DRUM_CLASS_MIDI_NOTES": "vibewhl.core.stems",
    "DrumClass": "vibewhl.core.stems",
    "DrumHit": "vibewhl.core.stems",
    "DrumTransientAnalysis": "vibewhl.core.stems",
    "StemMode": "vibewhl.core.stems",
    "StemSeparationBackend": "vibewhl.core.stems",
    "StemSeparationResult": "vibewhl.core.stems",
    "StepModulator": "vibewhl.core.modulation",
    "StreamingDitherer": "vibewhl.core.dither",
    "TypeValidationError": "vibewhl.core.errors",
    "build_midi_fx_chain_from_preset": "vibewhl.core.presets",
    "ExportBatchItem": "vibewhl.core.export",
    "export_buffer": "vibewhl.core.export",
    "export_buffer_batch": "vibewhl.core.export",
    "TempoResult": "vibewhl.core.musical_analysis",
    "Timeline": "vibewhl.core.timeline",
    "TrackFreezeState": "vibewhl.core.freeze",
    "VALID_DENOMINATORS": "vibewhl.theory.meter",
    "VALID_WARP_MODES": "vibewhl.core.warp",
    "ValidationIssue": "vibewhl.core.validation",
    "ValidationReport": "vibewhl.core.validation",
    "VibewhlError": "vibewhl.core.errors",
    "WarpMarker": "vibewhl.core.warp",
    "WildcardContext": "vibewhl.core._wildcards",
    "analyze_audio": "vibewhl.core.analysis",
    "analyze_drum_transients": "vibewhl.core.stems",
    "analyze_joint_stereo_sms": "vibewhl.core.sms_synth",
    "analyze_multires_sms": "vibewhl.core.sms_synth",
    "analyze_musical": "vibewhl.core.musical_analysis",
    "analyze_reference_timbre": "vibewhl.core.reverse_engineer",
    "analyze_sms": "vibewhl.core.sms_synth",
    "analyze_stems": "vibewhl.core.analysis",
    "apply_dither": "vibewhl.core.dither",
    "apply_gain_db_curve": "vibewhl.core.automation",
    "apply_pan_automation": "vibewhl.core.automation",
    "apply_pan_curve": "vibewhl.core.automation",
    "apply_volume_automation": "vibewhl.core.automation",
    "apply_warp_markers": "vibewhl.core.warp",
    "apply_width_automation": "vibewhl.core.automation",
    "apply_width_curve": "vibewhl.core.automation",
    "audio_to_midi": "vibewhl.core.transcription",
    "build_anime_structure": "vibewhl.core.playlist",
    "build_tempo_sync_markers": "vibewhl.core.warp",
    "chop_notes": "vibewhl.core.workflow",
    "compare_reports": "vibewhl.core.analysis",
    "compare_to_reference": "vibewhl.core.analysis",
    "default_accent_grouping": "vibewhl.theory.meter",
    "detect_key": "vibewhl.core.musical_analysis",
    "detect_onsets": "vibewhl.core.musical_analysis",
    "detect_playback_backends": "vibewhl.core.playback",
    "detect_tempo": "vibewhl.core.musical_analysis",
    "emit_midi_cc": "vibewhl.core.modulation",
    "emit_midi_pitch_bend": "vibewhl.core.modulation",
    "estimate_pitch_key_tempo": "vibewhl.core.analysis",
    "evaluate_modulation_graph": "vibewhl.core.modulation",
    "evaluate_modulator": "vibewhl.core.modulation",
    "export_abc": "vibewhl.core.score_io",
    "export_midi": "vibewhl.core.midi_io",
    "export_musicxml": "vibewhl.core.score_io",
    "export_score": "vibewhl.core.score_io",
    "expression_swell": "vibewhl.core.timeline",
    "extract_groove_from_audio": "vibewhl.core.transcription",
    "flam_notes": "vibewhl.core.workflow",
    "flush_subnormals": "vibewhl.core.dsp",
    "format_abc": "vibewhl.core.score_io",
    "format_bitdepth": "vibewhl.core._wildcards",
    "format_musicxml": "vibewhl.core.score_io",
    "get_stem_backend": "vibewhl.core.stems",
    "has_wildcards": "vibewhl.core._wildcards",
    "import_abc": "vibewhl.core.score_io",
    "import_midi": "vibewhl.core.midi_io",
    "import_musicxml": "vibewhl.core.score_io",
    "import_score": "vibewhl.core.score_io",
    "load_preset": "vibewhl.core.presets",
    "mrstft_mel_loss": "vibewhl.core.reverse_engineer",
    "note_value_to_beats": "vibewhl.core.modulation",
    "notes_from_preset": "vibewhl.core.presets",
    "notes_to_gate_array": "vibewhl.core.modulation",
    "parse_abc": "vibewhl.core.score_io",
    "parse_faust_hsliders": "vibewhl.core.catalog",
    "parse_musicxml": "vibewhl.core.score_io",
    "pattern_from_preset": "vibewhl.core.presets",
    "pitch_shift_buffer": "vibewhl.core.warp",
    "play_audio": "vibewhl.core.playback",
    "prepare_loudness_frames": "vibewhl.core.dsp",
    "preset_for_role": "vibewhl.core.workflow",
    "preset_from_instrument": "vibewhl.core.presets",
    "preset_from_midi_fx_chain": "vibewhl.core.presets",
    "preset_from_pattern": "vibewhl.core.presets",
    "read_audio_file": "vibewhl.core.stream",
    "read_audio_metadata": "vibewhl.core.export",
    "read_wav_riff_chunks": "vibewhl.core._wav_chunks",
    "rebase_warp_markers": "vibewhl.core.warp",
    "register_stem_backend": "vibewhl.core.stems",
    "resolve_wildcard_template": "vibewhl.core._wildcards",
    "reverse_engineer_mix": "vibewhl.core.reverse_engineer",
    "safe_lfilter": "vibewhl.core.dsp",
    "safe_sosfilt": "vibewhl.core.dsp",
    "safe_sosfiltfilt": "vibewhl.core.dsp",
    "sanitize_token_value": "vibewhl.core._wildcards",
    "save_preset": "vibewhl.core.presets",
    "separate_stems": "vibewhl.core.stems",
    "stereo_metrics": "vibewhl.core.reverse_engineer",
    "sustain_pedal_events": "vibewhl.core.timeline",
    "synthesize_joint_stereo_sms": "vibewhl.core.sms_synth",
    "synthesize_multires_sms": "vibewhl.core.sms_synth",
    "synthesize_sms": "vibewhl.core.sms_synth",
    "time_stretch_buffer": "vibewhl.core.warp",
    "validate_m4a_export": "vibewhl.core.buffer",
    "validate_m4a_export_options": "vibewhl.core.buffer",
}

__all__ = [
    "ALLOWED_WILDCARDS",
    "ANTI_DENORMAL_OFFSET",
    "ASSET_DIRS_ENV_VAR",
    "DRUM_CLASS_MIDI_NOTES",
    "ISO_THIRD_OCTAVE_CENTERS_HZ",
    "LFO",
    "MANIFEST_FILENAME",
    "SAMPLE_RATE",
    "SILENCE_FLUSH_THRESHOLD",
    "VALID_DENOMINATORS",
    "VALID_WARP_MODES",
    "ADSRModulator",
    "AccentLevel",
    "AssetNotFoundError",
    "AssetProviderProtocol",
    "AssetRecord",
    "AssetReference",
    "AssetResolverState",
    "AudioAnalysisReport",
    "AudioAnalyzer",
    "AudioBuffer",
    "AudioClip",
    "AudioStreamReader",
    "AudioStreamWriter",
    "AutomationClip",
    "AutomationLane",
    "AutomationPoint",
    "BwfMetadata",
    "CCEvent",
    "CCSpec",
    "ChordBlock",
    "ChordLane",
    "Clip",
    "ClipFXProtocol",
    "CompRegion",
    "CueMarker",
    "DSPExecutionError",
    "DitherMode",
    "DrumClass",
    "DrumHit",
    "DrumTransientAnalysis",
    "EnvelopeFollower",
    "ExportBatchItem",
    "ExportConfig",
    "ExportFormat",
    "ExportMetadata",
    "ExportResult",
    "ExpressionModulator",
    "FXStageSpec",
    "FreezeMode",
    "InterchangeIssue",
    "InterchangeReport",
    "JointStereoSMSModel",
    "KeyEstimate",
    "KeyMap",
    "KeyMarker",
    "KeySignatureEvent",
    "KeytrackModulator",
    "LookupValidationError",
    "MacroBindingSpec",
    "MacroKnob",
    "MacroRoute",
    "MacroRouteDisabledError",
    "MeterChange",
    "MeterChangeInput",
    "MeterMap",
    "MidiData",
    "MidiExportResult",
    "MidiFXChain",
    "MidiFXStage",
    "MidiFXStageSpec",
    "MissingDependencyError",
    "ModulationGraph",
    "ModulatorRoute",
    "MultiResSMSModel",
    "MusicalAnalysisReport",
    "NoteEvent",
    "NoteExpression",
    "NoteRandomModulator",
    "NoteSpec",
    "OnsetResult",
    "Param",
    "ParameterSpec",
    "ParameterValidationError",
    "Pattern",
    "PatternClip",
    "PhaseHotspot",
    "PitchBendEvent",
    "PitchBendSpec",
    "PlaybackResult",
    "Playlist",
    "PolymeterOverlay",
    "Preset",
    "ProcessorNode",
    "ProgramChangeEvent",
    "RackLayerSpec",
    "ReferenceComparison",
    "ReportDiff",
    "ReverseEngineerResult",
    "RoleSpec",
    "SMSChannelModel",
    "SMSModel",
    "SamplerLoop",
    "ScoreData",
    "Section",
    "SectionLane",
    "SectionsLane",
    "SessionValidationError",
    "StemDiagnostics",
    "StemMaskingEntry",
    "StemMode",
    "StemSeparationBackend",
    "StemSeparationResult",
    "StepModulator",
    "StreamingDitherer",
    "TakeLane",
    "TempoResult",
    "Timeline",
    "TrackFreezeState",
    "TypeValidationError",
    "ValidationIssue",
    "ValidationReport",
    "VelocityModulator",
    "VibewhlError",
    "WarpMarker",
    "WildcardContext",
    "analyze_audio",
    "analyze_drum_transients",
    "analyze_joint_stereo_sms",
    "analyze_multires_sms",
    "analyze_musical",
    "analyze_reference_timbre",
    "analyze_sms",
    "analyze_stems",
    "apply_dither",
    "apply_gain_db_curve",
    "apply_pan_automation",
    "apply_pan_curve",
    "apply_volume_automation",
    "apply_warp_markers",
    "apply_width_automation",
    "apply_width_curve",
    "asset_resolver_context",
    "audio_to_midi",
    "build_anime_structure",
    "build_midi_fx_chain_from_preset",
    "build_tempo_sync_markers",
    "chop_notes",
    "compare_reports",
    "compare_to_reference",
    "compute_file_sha256",
    "default_accent_grouping",
    "detect_key",
    "detect_onsets",
    "detect_playback_backends",
    "detect_tempo",
    "emit_midi_cc",
    "emit_midi_pitch_bend",
    "estimate_pitch_key_tempo",
    "evaluate_modulation_graph",
    "evaluate_modulator",
    "export_abc",
    "export_buffer",
    "export_buffer_batch",
    "export_midi",
    "export_musicxml",
    "export_score",
    "expression_swell",
    "extract_groove_from_audio",
    "flam_notes",
    "flush_subnormals",
    "format_abc",
    "format_bitdepth",
    "format_musicxml",
    "get_active_asset_resolver",
    "get_stem_backend",
    "has_wildcards",
    "import_abc",
    "import_midi",
    "import_musicxml",
    "import_score",
    "is_asset_audit_mode",
    "load_asset_manifest",
    "load_preset",
    "looks_like_filesystem_path",
    "mrstft_mel_loss",
    "note_value_to_beats",
    "notes_from_preset",
    "notes_to_gate_array",
    "parse_abc",
    "parse_faust_hsliders",
    "parse_musicxml",
    "pattern_from_preset",
    "pitch_shift_buffer",
    "play_audio",
    "prepare_loudness_frames",
    "preset_for_role",
    "preset_from_instrument",
    "preset_from_midi_fx_chain",
    "preset_from_pattern",
    "read_audio_file",
    "read_audio_metadata",
    "read_wav_riff_chunks",
    "rebase_warp_markers",
    "record_asset_trace",
    "register_stem_backend",
    "resolve_asset_path",
    "resolve_wildcard_template",
    "reverse_engineer_mix",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
    "sanitize_token_value",
    "save_preset",
    "separate_stems",
    "split_on_transients",
    "stereo_metrics",
    "strip_silence",
    "sustain_pedal_events",
    "synthesize_joint_stereo_sms",
    "synthesize_multires_sms",
    "synthesize_sms",
    "time_stretch_buffer",
    "validate_m4a_export",
    "validate_m4a_export_options",
]


_DEPRECATED_ALIASES: dict[str, str] = {
    "humanize_notes": "vibewhl.core.workflow",
    "transcribe_drums": "vibewhl.core.musical_analysis",
    "transcribe_harmony": "vibewhl.core.musical_analysis",
    "transcribe_melody": "vibewhl.core.musical_analysis",
}

_DEPRECATED_EXPORTS: dict[str, str] = {
    "Bus": "vibewhl.assembly",
    "InstrumentRegistry": "vibewhl.assembly",
    "ModulationRoute": "vibewhl.assembly",
    "PreviewResult": "vibewhl.assembly",
    "RenderBundle": "vibewhl.assembly",
    "SendRoute": "vibewhl.assembly",
    "Session": "vibewhl.assembly",
    "SidechainRoute": "vibewhl.assembly",
    "Track": "vibewhl.assembly",
    "VCAGroup": "vibewhl.assembly",
    "effect_catalog": "vibewhl.assembly",
    "export_catalog": "vibewhl.assembly",
    "export_dawproject": "vibewhl.assembly",
    "get_instrument_registry": "vibewhl.assembly",
    "import_dawproject": "vibewhl.assembly",
    "instrument_catalog": "vibewhl.assembly",
    "midi_fx_catalog": "vibewhl.assembly",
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
    target_facade = _DEPRECATED_EXPORTS.get(name)
    if target_facade is not None:
        warnings.warn(
            f"Importing {name!r} from 'vibewhl.core' is deprecated and will be "
            f"removed in v0.4.0; import it from '{target_facade}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        module = importlib.import_module(target_facade)
        value = getattr(module, name)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
