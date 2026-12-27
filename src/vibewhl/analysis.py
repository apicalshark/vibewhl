"""Audio analysis, musical analysis, SMS spectral modeling, and mix reverse-engineering utilities.

Deprecated compatibility shim: import directly from ``vibewhl.core`` instead.
Scheduled for removal in v0.4.0 (ADR 0011).
"""

import warnings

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
from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.musical_analysis import (
    KeyEstimate,
    MusicalAnalysisReport,
    OnsetResult,
    TempoResult,
    analyze_musical,
    detect_key,
    detect_onsets,
    detect_tempo,
    transcribe_drums,
    transcribe_harmony,
    transcribe_melody,
)
from vibewhl.core.reverse_engineer import (
    ProcessorNode,
    ReverseEngineerResult,
    analyze_reference_timbre,
    mrstft_mel_loss,
    reverse_engineer_mix,
    stereo_metrics,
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
from vibewhl.core.transcription import audio_to_midi

warnings.warn(
    "Importing from 'vibewhl.analysis' is deprecated and will be removed in v0.4.0; "
    "import directly from 'vibewhl.core' instead.",
    VibewhlDeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "ISO_THIRD_OCTAVE_CENTERS_HZ",
    "AudioAnalysisReport",
    "AudioAnalyzer",
    "JointStereoSMSModel",
    "KeyEstimate",
    "MultiResSMSModel",
    "MusicalAnalysisReport",
    "OnsetResult",
    "PhaseHotspot",
    "ProcessorNode",
    "ReferenceComparison",
    "ReportDiff",
    "ReverseEngineerResult",
    "SMSChannelModel",
    "SMSModel",
    "StemDiagnostics",
    "StemMaskingEntry",
    "TempoResult",
    "analyze_audio",
    "analyze_joint_stereo_sms",
    "analyze_multires_sms",
    "analyze_musical",
    "analyze_reference_timbre",
    "analyze_sms",
    "analyze_stems",
    "audio_to_midi",
    "compare_reports",
    "compare_to_reference",
    "detect_key",
    "detect_onsets",
    "detect_tempo",
    "estimate_pitch_key_tempo",
    "mrstft_mel_loss",
    "reverse_engineer_mix",
    "stereo_metrics",
    "synthesize_joint_stereo_sms",
    "synthesize_multires_sms",
    "synthesize_sms",
    "transcribe_drums",
    "transcribe_harmony",
    "transcribe_melody",
]
