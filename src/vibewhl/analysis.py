"""Deprecated compatibility shim for audio analysis utilities.

Import from ``vibewhl.core`` instead. Scheduled for removal in ``v0.4.0``.
"""

from __future__ import annotations

import warnings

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

warnings.warn(
    "Importing from 'vibewhl.analysis' is deprecated and will be removed in v0.4.0; "
    "import from 'vibewhl.core' instead.",
    DeprecationWarning,
    stacklevel=2,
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
