"""Audio analysis, SMS spectral modeling, and mix reverse-engineering utilities."""

from vibewhl.core.analysis import (
    AudioAnalysisReport,
    AudioAnalyzer,
    ReportDiff,
    analyze_audio,
    compare_reports,
)
from vibewhl.core.reverse_engineer import (
    ProcessorNode,
    ReverseEngineerResult,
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

__all__ = [
    "AudioAnalysisReport",
    "AudioAnalyzer",
    "JointStereoSMSModel",
    "MultiResSMSModel",
    "ProcessorNode",
    "ReportDiff",
    "ReverseEngineerResult",
    "SMSChannelModel",
    "SMSModel",
    "analyze_audio",
    "analyze_joint_stereo_sms",
    "analyze_multires_sms",
    "analyze_sms",
    "compare_reports",
    "mrstft_mel_loss",
    "reverse_engineer_mix",
    "stereo_metrics",
    "synthesize_joint_stereo_sms",
    "synthesize_multires_sms",
    "synthesize_sms",
]
