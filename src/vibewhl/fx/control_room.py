"""Non-printing Control Room monitoring DSP (speaker profiles, headphone cal, crossfeed, channel inspection).

All processors in this module are strictly for monitoring/auditioning and are
never printed by ``Session.render()``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core._denormal import safe_sosfilt
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError, validate_finite_float

SPEAKER_PROFILES: tuple[str, ...] = (
    "nearfield",
    "mono_cube",
    "laptop",
    "phone",
    "car",
    "club",
)

CHANNEL_MODES: tuple[str, ...] = (
    "stereo",
    "mono",
    "left",
    "right",
    "mid",
    "side",
    "polarity_flip",
)


@dataclass(frozen=True)
class HeadphoneCalBand:
    """Single parametric peaking EQ band for headphone calibration."""

    freq_hz: float
    gain_db: float
    q: float = 1.0

    def __post_init__(self) -> None:
        freq = validate_finite_float("HeadphoneCalBand.freq_hz", self.freq_hz)
        gain = validate_finite_float("HeadphoneCalBand.gain_db", self.gain_db)
        q_val = validate_finite_float("HeadphoneCalBand.q", self.q)
        if not (20.0 <= freq <= 22000.0):
            raise ParameterValidationError(
                f"HeadphoneCalBand.freq_hz must be in [20, 22000], got {freq}",
                parameter="freq_hz",
                value=freq,
            )
        if not (-24.0 <= gain <= 24.0):
            raise ParameterValidationError(
                f"HeadphoneCalBand.gain_db must be in [-24, 24], got {gain}",
                parameter="gain_db",
                value=gain,
            )
        if not (0.1 <= q_val <= 20.0):
            raise ParameterValidationError(
                f"HeadphoneCalBand.q must be in [0.1, 20.0], got {q_val}",
                parameter="q",
                value=q_val,
            )
        object.__setattr__(self, "freq_hz", freq)
        object.__setattr__(self, "gain_db", gain)
        object.__setattr__(self, "q", q_val)


def _peaking_biquad_sos(
    freq_hz: float, gain_db: float, q: float, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute a 1-section Audio EQ Cookbook peaking biquad SOS."""
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(freq_hz) / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, float(q)))
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64
    )


def _lowshelf_biquad_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute a 1-section Audio EQ Cookbook low-shelf biquad SOS."""
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(freq_hz) / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, float(q)))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
    a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64
    )


def _highshelf_biquad_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute a 1-section Audio EQ Cookbook high-shelf biquad SOS."""
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(freq_hz) / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, float(q)))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64
    )


def validate_speaker_profile(profile: str) -> str:
    """Validate and normalize a Control Room speaker translation profile name."""
    norm = str(profile).strip().lower()
    if norm not in SPEAKER_PROFILES:
        raise ParameterValidationError(
            f"Unknown speaker_profile {profile!r}; expected one of {SPEAKER_PROFILES}",
            parameter="speaker_profile",
            value=profile,
        )
    return norm


def validate_channel_mode(mode: str) -> str:
    """Validate and normalize a Control Room channel inspection mode."""
    norm = str(mode).strip().lower()
    if norm not in CHANNEL_MODES:
        raise ParameterValidationError(
            f"Unknown channel_mode {mode!r}; expected one of {CHANNEL_MODES}",
            parameter="channel_mode",
            value=mode,
        )
    return norm


def apply_speaker_profile(buf: AudioBuffer, profile: str = "nearfield") -> AudioBuffer:
    """Apply a translation-check speaker emulation profile to ``buf``."""
    prof = validate_speaker_profile(profile)
    if buf.num_samples == 0 or prof == "nearfield":
        return AudioBuffer(buf.data.copy())

    from scipy import signal

    sr = buf.sample_rate
    x = buf.data.astype(np.float64, copy=True)
    sections: list[np.ndarray] = []
    force_mono = False

    if prof == "mono_cube":
        # Auratone / Avantone single-driver midrange cube (180 Hz - 5.5 kHz, mono)
        sections.append(signal.butter(2, 180.0, btype="highpass", fs=sr, output="sos"))
        sections.append(signal.butter(2, 5500.0, btype="lowpass", fs=sr, output="sos"))
        sections.append(_peaking_biquad_sos(1400.0, 2.5, 1.1, sr))
        force_mono = True
    elif prof == "laptop":
        # Small laptop stereo speakers (no sub-bass, nasal upper-mid resonance)
        sections.append(signal.butter(3, 280.0, btype="highpass", fs=sr, output="sos"))
        sections.append(_peaking_biquad_sos(1800.0, 3.5, 1.4, sr))
        sections.append(_highshelf_biquad_sos(9000.0, -3.0, 0.7, sr))
    elif prof == "phone":
        # Smartphone micro-speaker (steep 400 Hz HPF, 2.5 kHz presence, 6.5 kHz LPF, mono)
        sections.append(signal.butter(4, 400.0, btype="highpass", fs=sr, output="sos"))
        sections.append(signal.butter(2, 6500.0, btype="lowpass", fs=sr, output="sos"))
        sections.append(_peaking_biquad_sos(2500.0, 4.5, 1.6, sr))
        force_mono = True
    elif prof == "car":
        # Car cabin acoustics (elevated sub/low-bass, lower-mid mud, soft highs)
        sections.append(_lowshelf_biquad_sos(110.0, 4.5, 0.7, sr))
        sections.append(_peaking_biquad_sos(450.0, -2.5, 1.0, sr))
        sections.append(_highshelf_biquad_sos(7500.0, -2.5, 0.7, sr))
    elif prof == "club":
        # Large club PA (heavy sub extension, 70 Hz punch, gentle loudness contour)
        sections.append(signal.butter(2, 30.0, btype="highpass", fs=sr, output="sos"))
        sections.append(_lowshelf_biquad_sos(95.0, 5.0, 0.75, sr))
        sections.append(_peaking_biquad_sos(2800.0, 1.5, 1.0, sr))
        sections.append(_highshelf_biquad_sos(10000.0, 1.5, 0.7, sr))

    if sections:
        sos = np.vstack(sections)
        x = safe_sosfilt(sos, x, axis=1)
    if force_mono:
        m = 0.5 * (x[0] + x[1])
        x[0] = m
        x[1] = m
    return AudioBuffer(x.astype(np.float32))


def apply_headphone_cal(
    buf: AudioBuffer, bands: Sequence[HeadphoneCalBand]
) -> AudioBuffer:
    """Apply parametric headphone calibration EQ bands to ``buf``."""
    if buf.num_samples == 0 or not bands:
        return AudioBuffer(buf.data.copy())
    sr = buf.sample_rate
    active = [
        _peaking_biquad_sos(b.freq_hz, b.gain_db, b.q, sr)
        for b in bands
        if abs(b.gain_db) >= 1e-6
    ]
    if not active:
        return AudioBuffer(buf.data.copy())
    sos = np.vstack(active)
    y = safe_sosfilt(sos, buf.data.astype(np.float64, copy=False), axis=1)
    return AudioBuffer(y.astype(np.float32))


def apply_binaural_crossfeed(
    buf: AudioBuffer,
    *,
    cutoff_hz: float = 700.0,
    feed_db: float = -4.5,
    delay_us: float = 250.0,
) -> AudioBuffer:
    """Apply BS2B-style binaural crossfeed for speaker-like headphone monitoring."""
    fc = validate_finite_float("cutoff_hz", cutoff_hz)
    fdb = validate_finite_float("feed_db", feed_db)
    dus = validate_finite_float("delay_us", delay_us)
    if not (200.0 <= fc <= 2000.0):
        raise ParameterValidationError(
            f"crossfeed cutoff_hz must be in [200, 2000], got {fc}",
            parameter="cutoff_hz",
            value=fc,
        )
    if not (-18.0 <= fdb <= -1.0):
        raise ParameterValidationError(
            f"crossfeed feed_db must be in [-18.0, -1.0], got {fdb}",
            parameter="feed_db",
            value=fdb,
        )
    if not (0.0 <= dus <= 1000.0):
        raise ParameterValidationError(
            f"crossfeed delay_us must be in [0, 1000], got {dus}",
            parameter="delay_us",
            value=dus,
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    from scipy import signal

    sr = buf.sample_rate
    n = buf.num_samples
    x = buf.data.astype(np.float64, copy=False)

    # Complementary M/S-neutral BS2B crossfeed:
    # Mid (L+R)/2 passes through untouched (0.00 dB comb notch and 0.00 dB HF drop),
    # while Side (L-R)/2 receives low-passed, ITD-delayed contralateral head-shadow
    # bleed so hard-panned signals get exact feed_db LF bleed with HF head shadow.
    diff = x[1] - x[0]
    sos_lp = signal.butter(1, fc, btype="lowpass", fs=sr, output="sos")
    bleed = safe_sosfilt(sos_lp, diff[np.newaxis, :], axis=1)[0]

    # Interaural time delay (ITD) in samples via linear interpolation
    delay_samps = (dus * 1e-6) * float(sr)
    if delay_samps > 1e-6 and n > 1:
        d_int = math.floor(delay_samps)
        frac = delay_samps - d_int
        delayed = np.zeros_like(bleed)
        if d_int < n:
            if frac <= 1e-6:
                delayed[d_int:] = bleed[: n - d_int]
            else:
                delayed[d_int:] = (1.0 - frac) * bleed[: n - d_int]
                if d_int + 1 < n:
                    delayed[d_int + 1 :] += frac * bleed[: n - d_int - 1]
        bleed = delayed

    feed_gain = 10.0 ** (fdb / 20.0)
    cross_scale = feed_gain / (1.0 + feed_gain)
    out = np.empty_like(x)
    out[0] = x[0] + cross_scale * bleed
    out[1] = x[1] - cross_scale * bleed
    return AudioBuffer(out.astype(np.float32))


def apply_channel_mode(buf: AudioBuffer, mode: str = "stereo") -> AudioBuffer:
    """Apply a Control Room channel inspection mode to ``buf``."""
    m = validate_channel_mode(mode)
    if buf.num_samples == 0 or m == "stereo":
        return AudioBuffer(buf.data.copy())
    left = buf.data[0]
    right = buf.data[1]
    out = np.empty_like(buf.data)
    if m == "mono":
        mono = (0.5 * (left + right)).astype(np.float32)
        out[0] = mono
        out[1] = mono
    elif m == "left":
        out[0] = left
        out[1] = left
    elif m == "right":
        out[0] = right
        out[1] = right
    elif m == "mid":
        mid = (0.5 * (left + right)).astype(np.float32)
        out[0] = mid
        out[1] = mid
    elif m == "side":
        side = (0.5 * (left - right)).astype(np.float32)
        out[0] = side
        out[1] = -side
    elif m == "polarity_flip":
        out[0] = -left
        out[1] = -right
    return AudioBuffer(out)


def apply_control_room_dsp(
    buf: AudioBuffer,
    *,
    speaker_profile: str = "nearfield",
    headphone_cal: Sequence[HeadphoneCalBand] | None = None,
    crossfeed: bool = False,
    crossfeed_cutoff_hz: float = 700.0,
    crossfeed_feed_db: float = -4.5,
    channel_mode: str = "stereo",
    mono: bool = False,
    dim_db: float = 0.0,
    fx: Any = None,
    loudness_target: Any = None,
    loudness_allow_boost: bool = False,
    codec_preview: str | None = None,
    codec_bitrate: str | int = "128k",
    codec_artifacts_only: bool = False,
    allow_ffmpeg: bool = False,
    gain_match: bool = False,
    dry_reference: AudioBuffer | None = None,
) -> AudioBuffer:
    """Run the full non-printing Control Room monitoring DSP chain on ``buf``."""
    cur = buf
    if fx is not None:
        cur = fx.process(cur)
    if loudness_target is not None:
        from vibewhl.core.delivery import apply_streaming_normalization

        cur = apply_streaming_normalization(
            cur, loudness_target, allow_boost=loudness_allow_boost
        )
    if codec_preview is not None:
        from vibewhl.core.delivery import roundtrip_lossy_codec

        report = roundtrip_lossy_codec(
            cur, codec_preview, bitrate=codec_bitrate, allow_ffmpeg=allow_ffmpeg
        )
        cur = report.artifact_delta if codec_artifacts_only else report.decoded
    if speaker_profile != "nearfield":
        cur = apply_speaker_profile(cur, speaker_profile)
    if headphone_cal:
        cur = apply_headphone_cal(cur, headphone_cal)
    if crossfeed:
        cur = apply_binaural_crossfeed(
            cur, cutoff_hz=crossfeed_cutoff_hz, feed_db=crossfeed_feed_db
        )
    eff_mode = "mono" if (mono and channel_mode == "stereo") else channel_mode
    if eff_mode != "stereo":
        cur = apply_channel_mode(cur, eff_mode)
    if not isinstance(gain_match, bool):
        from vibewhl.core.errors import TypeValidationError

        raise TypeValidationError(
            f"gain_match must be a bool, got {type(gain_match).__name__}",
            parameter="gain_match",
            expected_type="bool",
            actual_type=type(gain_match).__name__,
        )
    if gain_match:
        from vibewhl.fx._gain_match import apply_gain_match

        cur = apply_gain_match(dry_reference if dry_reference is not None else buf, cur)
    if abs(dim_db) > 1e-9:
        cur = cur.apply_gain_db(dim_db)
    return cur


from vibewhl.fx._gain_match import apply_gain_match, compute_gain_match_db

__all__ = [
    "CHANNEL_MODES",
    "SPEAKER_PROFILES",
    "HeadphoneCalBand",
    "apply_binaural_crossfeed",
    "apply_channel_mode",
    "apply_control_room_dsp",
    "apply_gain_match",
    "apply_headphone_cal",
    "apply_speaker_profile",
    "compute_gain_match_db",
    "validate_channel_mode",
    "validate_speaker_profile",
]
