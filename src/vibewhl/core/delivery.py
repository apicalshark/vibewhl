"""Delivery loudness presets, streaming loudness penalty analysis, and lossy codec preview.

Layer 1 (`vibewhl.core`) anchor for :class:`DeliveryPreset` and :data:`DELIVERY_PRESETS`
so both mastering (`vibewhl.fx.master`) and Control Room monitoring
(`vibewhl.fx.control_room`, `vibewhl.assembly`) share a single canonical source of truth.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from vibewhl.core._loudness import (
    measure_integrated_lufs_array,
    measure_true_peak_dbtp_array,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import (
    MissingDependencyError,
    ParameterValidationError,
    TypeValidationError,
)

LOSSY_PREVIEW_CODECS: tuple[str, ...] = ("mp3", "ogg", "opus", "m4a")
LossyPreviewCodec = Literal["mp3", "ogg", "opus", "m4a"]


@dataclass(frozen=True)
class DeliveryPreset:
    """Loudness and true-peak delivery target preset for streaming/broadcast/mastering."""

    name: str
    target_lufs: float
    ceiling_dbtp: float
    tolerance_lufs: float = 0.5
    description: str = ""


DELIVERY_PRESETS: dict[str, DeliveryPreset] = {
    "spotify": DeliveryPreset(
        name="spotify",
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        tolerance_lufs=0.5,
        description="Spotify / streaming standard (-14 LUFS, -1.0 dBTP)",
    ),
    "apple_music": DeliveryPreset(
        name="apple_music",
        target_lufs=-16.0,
        ceiling_dbtp=-1.0,
        tolerance_lufs=0.5,
        description="Apple Music Sound Check target (-16 LUFS, -1.0 dBTP)",
    ),
    "youtube": DeliveryPreset(
        name="youtube",
        target_lufs=-14.0,
        ceiling_dbtp=-1.0,
        tolerance_lufs=0.5,
        description="YouTube loudness normalization target (-14 LUFS, -1.0 dBTP)",
    ),
    "club": DeliveryPreset(
        name="club",
        target_lufs=-9.0,
        ceiling_dbtp=-0.5,
        tolerance_lufs=0.5,
        description="Club / DJ dancefloor master (-9 LUFS, -0.5 dBTP)",
    ),
    "ebu_r128": DeliveryPreset(
        name="ebu_r128",
        target_lufs=-23.0,
        ceiling_dbtp=-1.0,
        tolerance_lufs=0.5,
        description="EBU R128 European broadcast standard (-23 LUFS, -1.0 dBTP)",
    ),
    "atsc_a85": DeliveryPreset(
        name="atsc_a85",
        target_lufs=-24.0,
        ceiling_dbtp=-2.0,
        tolerance_lufs=0.5,
        description="ATSC A/85 North American broadcast standard (-24 LKFS, -2.0 dBTP)",
    ),
    "podcast_stereo": DeliveryPreset(
        name="podcast_stereo",
        target_lufs=-16.0,
        ceiling_dbtp=-1.5,
        tolerance_lufs=0.5,
        description="Stereo podcast delivery (-16 LUFS, -1.5 dBTP)",
    ),
    "cd_master": DeliveryPreset(
        name="cd_master",
        target_lufs=-9.5,
        ceiling_dbtp=-0.3,
        tolerance_lufs=0.5,
        description="Commercial CD master (-9.5 LUFS, -0.3 dBTP)",
    ),
}


def resolve_delivery_preset(preset: str | DeliveryPreset) -> DeliveryPreset:
    """Resolve a delivery preset name or :class:`DeliveryPreset` instance."""
    if isinstance(preset, DeliveryPreset):
        return preset
    if not isinstance(preset, str):
        raise TypeValidationError(
            f"delivery_preset must be a preset name or DeliveryPreset; got {type(preset).__name__}"
        )
    key = preset.strip().lower()
    if key in DELIVERY_PRESETS:
        return DELIVERY_PRESETS[key]
    valid = ", ".join(sorted(DELIVERY_PRESETS))
    raise ParameterValidationError(
        f"Unknown delivery_preset {preset!r}; expected one of: {valid}"
    )


def validate_lossy_codec(codec: str) -> LossyPreviewCodec:
    """Validate and normalize a lossy codec preview name."""
    norm = str(codec).strip().lower().lstrip(".")
    if norm not in LOSSY_PREVIEW_CODECS:
        raise ParameterValidationError(
            f"Unknown lossy codec {codec!r}; expected one of {LOSSY_PREVIEW_CODECS}",
            parameter="codec",
            value=codec,
        )
    return norm  # type: ignore[return-value]


@dataclass(frozen=True)
class LoudnessPenaltyReport:
    """Streaming/broadcast loudness normalization penalty analysis for one delivery preset."""

    preset: DeliveryPreset
    integrated_lufs: float
    true_peak_dbtp: float
    target_lufs: float
    ceiling_dbtp: float
    gain_db: float
    penalty_db: float
    post_lufs: float
    post_true_peak_dbtp: float
    exceeds_ceiling: bool
    within_tolerance: bool


def analyze_loudness_penalty(
    buf: AudioBuffer,
    preset: str | DeliveryPreset = "spotify",
    *,
    allow_boost: bool = False,
) -> LoudnessPenaltyReport:
    """Measure integrated LUFS / 8x true peak and compute streaming normalization gain."""
    dp = resolve_delivery_preset(preset)
    if buf.num_samples == 0:
        return LoudnessPenaltyReport(
            preset=dp,
            integrated_lufs=float("-inf"),
            true_peak_dbtp=float("-inf"),
            target_lufs=dp.target_lufs,
            ceiling_dbtp=dp.ceiling_dbtp,
            gain_db=0.0,
            penalty_db=0.0,
            post_lufs=float("-inf"),
            post_true_peak_dbtp=float("-inf"),
            exceeds_ceiling=False,
            within_tolerance=False,
        )

    lufs = float(measure_integrated_lufs_array(buf.data, buf.sample_rate))
    tp = float(measure_true_peak_dbtp_array(buf.data, buf.sample_rate))

    if not math.isfinite(lufs):
        return LoudnessPenaltyReport(
            preset=dp,
            integrated_lufs=lufs,
            true_peak_dbtp=tp,
            target_lufs=dp.target_lufs,
            ceiling_dbtp=dp.ceiling_dbtp,
            gain_db=0.0,
            penalty_db=0.0,
            post_lufs=lufs,
            post_true_peak_dbtp=tp,
            exceeds_ceiling=math.isfinite(tp) and tp > dp.ceiling_dbtp,
            within_tolerance=False,
        )

    raw_gain = dp.target_lufs - lufs
    if not allow_boost and raw_gain > 0.0:
        gain_db = 0.0
    else:
        gain_db = raw_gain

    if math.isfinite(tp) and gain_db > 0.0:
        max_headroom_gain = dp.ceiling_dbtp - tp
        if gain_db > max_headroom_gain:
            gain_db = max(0.0, max_headroom_gain)

    post_lufs = lufs + gain_db
    post_tp = tp + gain_db if math.isfinite(tp) else tp
    exceeds_ceiling = math.isfinite(post_tp) and post_tp > dp.ceiling_dbtp + 1e-6
    within_tol = abs(post_lufs - dp.target_lufs) <= dp.tolerance_lufs

    return LoudnessPenaltyReport(
        preset=dp,
        integrated_lufs=lufs,
        true_peak_dbtp=tp,
        target_lufs=dp.target_lufs,
        ceiling_dbtp=dp.ceiling_dbtp,
        gain_db=float(gain_db),
        penalty_db=float(gain_db),
        post_lufs=float(post_lufs),
        post_true_peak_dbtp=float(post_tp),
        exceeds_ceiling=exceeds_ceiling,
        within_tolerance=within_tol,
    )


def analyze_all_loudness_penalties(
    buf: AudioBuffer,
    presets: Sequence[str | DeliveryPreset] | None = None,
    *,
    allow_boost: bool = False,
) -> dict[str, LoudnessPenaltyReport]:
    """Analyze loudness normalization penalties across multiple delivery presets."""
    targets: Sequence[str | DeliveryPreset] = (
        tuple(DELIVERY_PRESETS.keys()) if presets is None else presets
    )
    reports: dict[str, LoudnessPenaltyReport] = {}
    for p in targets:
        rep = analyze_loudness_penalty(buf, p, allow_boost=allow_boost)
        reports[rep.preset.name] = rep
    return reports


def apply_streaming_normalization(
    buf: AudioBuffer,
    preset: str | DeliveryPreset = "spotify",
    *,
    allow_boost: bool = False,
) -> AudioBuffer:
    """Apply streaming loudness normalization gain for monitoring preview."""
    rep = analyze_loudness_penalty(buf, preset, allow_boost=allow_boost)
    if buf.num_samples == 0 or abs(rep.gain_db) <= 1e-9:
        return AudioBuffer(buf.data.copy())
    return buf.apply_gain_db(rep.gain_db)


@dataclass(frozen=True)
class CodecRoundtripReport:
    """Result of encoding/decoding through a lossy codec with lag-aligned residual analysis."""

    codec: LossyPreviewCodec
    bitrate: str
    decoded: AudioBuffer
    artifact_delta: AudioBuffer
    lag_samples: int
    pre_true_peak_dbtp: float
    post_true_peak_dbtp: float
    overshoot_db: float
    clipped_samples: int
    artifact_rms_db: float


def _estimate_lag_samples(ref: np.ndarray, dec: np.ndarray, max_lag: int) -> int:
    """Estimate sample lag of ``dec`` relative to ``ref`` via FFT cross-correlation.

    Positive lag means ``dec`` is delayed relative to ``ref`` (i.e. ``dec[lag:]`` aligns
    with ``ref``).
    """
    n_ref = ref.shape[1]
    n_dec = dec.shape[1]
    if n_ref == 0 or n_dec == 0:
        return 0
    r_mono = 0.5 * (ref[0].astype(np.float64) + ref[1].astype(np.float64))
    d_mono = 0.5 * (dec[0].astype(np.float64) + dec[1].astype(np.float64))
    if float(np.max(np.abs(r_mono))) <= 1e-12 or float(np.max(np.abs(d_mono))) <= 1e-12:
        return 0

    n_corr = n_ref + n_dec - 1
    n_fft = 1 << (n_corr - 1).bit_length()
    r_fft = np.fft.rfft(r_mono, n=n_fft)
    d_fft = np.fft.rfft(d_mono, n=n_fft)
    # xcorr[k] = sum_n d[n + k] * r[n]
    xcorr = np.fft.irfft(d_fft * np.conj(r_fft), n=n_fft)

    limit = min(max_lag, n_dec - 1, n_ref - 1)
    if limit <= 0:
        return 0

    pos_slice = xcorr[: limit + 1]
    neg_slice = xcorr[n_fft - limit :]
    pos_idx = int(np.argmax(pos_slice))
    neg_idx = int(np.argmax(neg_slice))
    if pos_slice[pos_idx] >= neg_slice[neg_idx]:
        return pos_idx
    return neg_idx - limit


def _shift_and_match_length(arr: np.ndarray, lag: int, target_len: int) -> np.ndarray:
    """Shift ``arr`` left by ``lag`` samples (right if negative) and crop/pad to ``target_len``."""
    out = np.zeros((arr.shape[0], target_len), dtype=np.float32)
    n_src = arr.shape[1]
    if lag >= 0:
        avail = min(target_len, max(0, n_src - lag))
        if avail > 0:
            out[:, :avail] = arr[:, lag : lag + avail]
    else:
        dst_off = -lag
        if dst_off < target_len:
            avail = min(target_len - dst_off, n_src)
            if avail > 0:
                out[:, dst_off : dst_off + avail] = arr[:, :avail]
    return out


def roundtrip_lossy_codec(
    buf: AudioBuffer,
    codec: str = "mp3",
    *,
    bitrate: str | int = "128k",
) -> CodecRoundtripReport:
    """Encode and decode ``buf`` through a lossy codec, aligning codec delay and measuring artifacts."""
    fmt = validate_lossy_codec(codec)
    bitrate_str = f"{bitrate}k" if isinstance(bitrate, int) else str(bitrate).strip()
    if not bitrate_str:
        bitrate_str = "128k"

    if fmt == "m4a" and shutil.which("ffmpeg") is None:
        raise MissingDependencyError(
            "Lossy M4A/AAC codec preview requires 'ffmpeg' on PATH, which is not installed."
        )

    if buf.num_samples == 0:
        empty = AudioBuffer.silence(0)
        return CodecRoundtripReport(
            codec=fmt,
            bitrate=bitrate_str,
            decoded=empty,
            artifact_delta=AudioBuffer.silence(0),
            lag_samples=0,
            pre_true_peak_dbtp=float("-inf"),
            post_true_peak_dbtp=float("-inf"),
            overshoot_db=0.0,
            clipped_samples=0,
            artifact_rms_db=float("-inf"),
        )

    from vibewhl.core.export import export_buffer
    from vibewhl.core.stream import read_audio_file

    pre_tp = float(measure_true_peak_dbtp_array(buf.data, buf.sample_rate))

    with tempfile.TemporaryDirectory(prefix="vibewhl_codec_preview_") as tmpdir:
        tmp_path = Path(tmpdir) / f"preview.{fmt}"
        export_buffer(
            buf,
            tmp_path,
            format=fmt,
            sample_rate=buf.sample_rate,
            bitrate=bitrate_str,
        )
        raw_decoded = read_audio_file(tmp_path, allow_ffmpeg=(fmt == "m4a"))

    max_lag = min(
        max(1, buf.num_samples - 1),
        max(4096, int(0.15 * buf.sample_rate)),
    )
    lag = _estimate_lag_samples(buf.data, raw_decoded.data, max_lag=max_lag)
    aligned_data = _shift_and_match_length(raw_decoded.data, lag, buf.num_samples)
    decoded_buf = AudioBuffer(aligned_data)

    delta_data = (aligned_data - buf.data).astype(np.float32, copy=False)
    delta_buf = AudioBuffer(delta_data)

    post_tp = float(
        measure_true_peak_dbtp_array(decoded_buf.data, decoded_buf.sample_rate)
    )
    if math.isfinite(pre_tp) and math.isfinite(post_tp):
        overshoot_db = float(post_tp - pre_tp)
    else:
        overshoot_db = 0.0

    clipped = int(np.count_nonzero(np.abs(decoded_buf.data) >= 1.0))
    rms = float(np.sqrt(np.mean(delta_data.astype(np.float64) ** 2)))
    artifact_rms_db = 20.0 * math.log10(rms) if rms > 1e-12 else float("-inf")

    return CodecRoundtripReport(
        codec=fmt,
        bitrate=bitrate_str,
        decoded=decoded_buf,
        artifact_delta=delta_buf,
        lag_samples=lag,
        pre_true_peak_dbtp=pre_tp,
        post_true_peak_dbtp=post_tp,
        overshoot_db=overshoot_db,
        clipped_samples=clipped,
        artifact_rms_db=artifact_rms_db,
    )


__all__ = [
    "DELIVERY_PRESETS",
    "LOSSY_PREVIEW_CODECS",
    "CodecRoundtripReport",
    "DeliveryPreset",
    "LossyPreviewCodec",
    "LoudnessPenaltyReport",
    "analyze_all_loudness_penalties",
    "analyze_loudness_penalty",
    "apply_streaming_normalization",
    "resolve_delivery_preset",
    "roundtrip_lossy_codec",
    "validate_lossy_codec",
]
