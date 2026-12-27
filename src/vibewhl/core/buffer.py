"""Canonical 48 kHz, float32, stereo (2, N) AudioBuffer."""

from __future__ import annotations

import hashlib
import io
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

import numpy as np
import soundfile as sf
import soxr

from vibewhl.core._m4a import (
    _encode_m4a_frames,
    _measure_true_peak_linear,  # noqa: F401
    _parse_bitrate_kbps,  # noqa: F401
    _resolve_aac_cutoff_hz,  # noqa: F401
    _validate_m4a_options,  # noqa: F401
    compute_m4a_peak_trim_db,  # noqa: F401
    validate_m4a_export,  # noqa: F401
    validate_m4a_export_options,  # noqa: F401
)
from vibewhl.core.dither import (
    DitherMode,
    dither_for_subtype,
    normalize_dither_mode,
    subtype_bit_depth,
)
from vibewhl.core.errors import ParameterValidationError, TypeValidationError

if TYPE_CHECKING:
    from vibewhl.core.export import (
        ExportConfig,
        ExportFormat,
        ExportMetadata,
        ExportResult,
    )

SAMPLE_RATE: int = 48000
CHANNELS: int = 2
_MAX_AUDIO_SAMPLE_RATE: int = 768000
_LOAD_WAV_CHUNK_FRAMES: int = 65536
_UNCOMPRESSED_PCM_FORMATS: frozenset[str] = frozenset(
    {"WAV", "WAVEX", "AIFF", "AU", "RAW", "RF64", "W64"}
)
_UNCOMPRESSED_PCM_SUBTYPES: frozenset[str] = frozenset(
    {"PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}
)
_PAN_CHUNK_FRAMES: int = 65536
_UNSET: Any = object()

PanMode = Literal["balance", "stereo", "dual"]
PanLaw = Literal["0db", "-3db", "-3db_compensated", "-4.5db", "-6db"]
VALID_PAN_MODES: tuple[PanMode, ...] = ("balance", "stereo", "dual")
VALID_PAN_LAWS: tuple[PanLaw, ...] = (
    "0db",
    "-3db",
    "-3db_compensated",
    "-4.5db",
    "-6db",
)


def validate_pan_mode(mode: str) -> PanMode:
    """Validate and return a canonical stereo pan mode."""
    norm = str(mode).strip().lower()
    if norm not in VALID_PAN_MODES:
        valid = ", ".join(VALID_PAN_MODES)
        raise ParameterValidationError(
            f"Unknown pan_mode {mode!r}. Valid modes: {valid}"
        )
    return norm  # type: ignore[return-value]


def validate_pan_law(pan_law: str) -> PanLaw:
    """Validate and return a canonical pan law."""
    norm = str(pan_law).strip().lower()
    if norm not in VALID_PAN_LAWS:
        valid = ", ".join(VALID_PAN_LAWS)
        raise ParameterValidationError(
            f"Unknown pan_law {pan_law!r}. Valid pan laws: {valid}"
        )
    return norm  # type: ignore[return-value]


def _pan_law_gains_scalar(
    pan: float,
    pan_law: PanLaw,
    *,
    edge_unity: bool = False,
) -> tuple[float, float]:
    """Compute scalar ``(gain_l, gain_r)`` for ``pan`` in ``[-1, 1]``."""
    p = min(1.0, max(-1.0, float(pan)))
    angle = (p + 1.0) * (math.pi / 4.0)
    if pan_law == "-3db_compensated":
        if edge_unity:
            return math.cos(angle), math.sin(angle)
        s2 = math.sqrt(2.0)
        return math.cos(angle) * s2, math.sin(angle) * s2
    if pan_law == "-3db":
        return math.cos(angle), math.sin(angle)
    if pan_law == "0db":
        return min(1.0, 1.0 - p), min(1.0, 1.0 + p)
    u = 0.5 * (p + 1.0)
    if pan_law == "-6db":
        return 1.0 - u, u
    return math.sqrt(max(0.0, math.cos(angle) * (1.0 - u))), math.sqrt(
        max(0.0, math.sin(angle) * u)
    )


def _pan_law_gains(
    pan: np.ndarray,
    pan_law: PanLaw,
    *,
    edge_unity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized float32 ``(gain_l, gain_r)`` curves for ``pan`` in ``[-1, 1]``."""
    f1 = np.float32(1.0)
    p = np.clip(np.asarray(pan, dtype=np.float32), np.float32(-1.0), f1)
    angles = (p + f1) * np.float32(np.pi / 4.0)
    if pan_law == "-3db_compensated":
        if edge_unity:
            return np.cos(angles), np.sin(angles)
        s2 = np.float32(math.sqrt(2.0))
        return np.cos(angles) * s2, np.sin(angles) * s2
    if pan_law == "-3db":
        return np.cos(angles), np.sin(angles)
    if pan_law == "0db":
        return np.minimum(f1, f1 - p), np.minimum(f1, f1 + p)
    u = np.float32(0.5) * (p + f1)
    if pan_law == "-6db":
        return f1 - u, u
    f0 = np.float32(0.0)
    return np.sqrt(np.maximum(f0, np.cos(angles) * (f1 - u))), np.sqrt(
        np.maximum(f0, np.sin(angles) * u)
    )


def _validate_pan_curve_1d(raw: np.ndarray, err_msg: str) -> np.ndarray:
    """Validate finiteness and return clipped 1-D float32 pan curve."""
    arr = np.asarray(raw).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ParameterValidationError(err_msg)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def _slice_edge_padded_f32(arr: np.ndarray, c0: int, c1: int) -> np.ndarray:
    """Return slice ``[c0:c1]`` from 1-D float32 array with edge-padding beyond ``arr.size``."""
    m = arr.size
    if c1 <= m:
        return arr[c0:c1]
    if c0 >= m:
        return np.full(c1 - c0, arr[-1], dtype=np.float32)
    chunk = np.empty(c1 - c0, dtype=np.float32)
    avail = m - c0
    chunk[:avail] = arr[c0:m]
    chunk[avail:] = arr[-1]
    return chunk


def apply_stereo_pan_array(
    data: np.ndarray,
    pan: float | np.ndarray,
    *,
    mode: PanMode = "balance",
    pan_law: PanLaw = "-3db_compensated",
    pan_l: float | np.ndarray | None = None,
    pan_r: float | np.ndarray | None = None,
) -> np.ndarray:
    """Apply ``balance``, ``stereo``, or ``dual`` panning with ``pan_law`` to ``(2, N)`` audio."""
    v_mode = validate_pan_mode(mode)
    v_law = validate_pan_law(pan_law)
    n = int(data.shape[1])
    if n == 0:
        return np.ascontiguousarray(data.copy(), dtype=np.float32)

    pan_is_scalar = np.ndim(pan) == 0
    if pan_is_scalar:
        p_scalar = float(pan)
        if not math.isfinite(p_scalar):
            raise ParameterValidationError(f"pan must be finite, got {pan!r}")
        p_scalar = min(1.0, max(-1.0, p_scalar))

        if v_mode == "balance":
            gl_s, gr_s = _pan_law_gains_scalar(p_scalar, v_law, edge_unity=False)
            src_f32 = data.astype(np.float32, copy=False)
            out = np.empty((2, n), dtype=np.float32)
            np.multiply(src_f32[0], np.float32(gl_s), out=out[0])
            np.multiply(src_f32[1], np.float32(gr_s), out=out[1])
            return out

        if v_mode == "stereo":
            pl_s = 2.0 * p_scalar - 1.0 if p_scalar >= 0.0 else -1.0
            pr_s = 2.0 * p_scalar + 1.0 if p_scalar <= 0.0 else 1.0
            gll_s, glr_s = _pan_law_gains_scalar(pl_s, v_law, edge_unity=True)
            grl_s, grr_s = _pan_law_gains_scalar(pr_s, v_law, edge_unity=True)
            src_f32 = data.astype(np.float32, copy=False)
            out = np.empty((2, n), dtype=np.float32)
            out[0] = src_f32[0] * np.float32(gll_s) + src_f32[1] * np.float32(grl_s)
            out[1] = src_f32[0] * np.float32(glr_s) + src_f32[1] * np.float32(grr_s)
            return out

    if v_mode == "dual":
        pl_scalar_ok = pan_l is None or np.ndim(pan_l) == 0
        pr_scalar_ok = pan_r is None or np.ndim(pan_r) == 0
        if pl_scalar_ok and pr_scalar_ok:
            pl_val = -1.0 if pan_l is None else float(pan_l)
            pr_val = 1.0 if pan_r is None else float(pan_r)
            if not math.isfinite(pl_val) or not math.isfinite(pr_val):
                raise ParameterValidationError(
                    f"pan_l/pan_r must be finite, got ({pan_l!r}, {pan_r!r})"
                )
            gll_s, glr_s = _pan_law_gains_scalar(pl_val, v_law, edge_unity=True)
            grl_s, grr_s = _pan_law_gains_scalar(pr_val, v_law, edge_unity=True)
            src_f32 = data.astype(np.float32, copy=False)
            out = np.empty((2, n), dtype=np.float32)
            out[0] = src_f32[0] * np.float32(gll_s) + src_f32[1] * np.float32(grl_s)
            out[1] = src_f32[0] * np.float32(glr_s) + src_f32[1] * np.float32(grr_s)
            return out

    src_f32 = data.astype(np.float32, copy=False)
    left = src_f32[0]
    right = src_f32[1]

    if v_mode in ("balance", "stereo"):
        p_curve = _validate_pan_curve_1d(
            np.asarray(pan), "pan curve contains non-finite values"
        )
        if p_curve.size == 0:
            return np.ascontiguousarray(data.copy(), dtype=np.float32)

        out = np.empty((2, n), dtype=np.float32)
        if v_mode == "balance":
            for c0 in range(0, n, _PAN_CHUNK_FRAMES):
                c1 = min(n, c0 + _PAN_CHUNK_FRAMES)
                p_chunk = _slice_edge_padded_f32(p_curve, c0, c1)
                gl, gr = _pan_law_gains(p_chunk, v_law, edge_unity=False)
                np.multiply(left[c0:c1], gl, out=out[0, c0:c1])
                np.multiply(right[c0:c1], gr, out=out[1, c0:c1])
            return out

        f0 = np.float32(0.0)
        f1 = np.float32(1.0)
        fm1 = np.float32(-1.0)
        f2 = np.float32(2.0)
        for c0 in range(0, n, _PAN_CHUNK_FRAMES):
            c1 = min(n, c0 + _PAN_CHUNK_FRAMES)
            p_chunk = _slice_edge_padded_f32(p_curve, c0, c1)
            pl_eff = np.where(p_chunk >= f0, f2 * p_chunk - f1, fm1)
            pr_eff = np.where(p_chunk <= f0, f2 * p_chunk + f1, f1)
            gll, glr = _pan_law_gains(pl_eff, v_law, edge_unity=True)
            grl, grr = _pan_law_gains(pr_eff, v_law, edge_unity=True)
            lc = left[c0:c1]
            rc = right[c0:c1]
            out[0, c0:c1] = lc * gll + rc * grl
            out[1, c0:c1] = lc * glr + rc * grr
        return out

    if not pan_is_scalar:
        p_check = _validate_pan_curve_1d(
            np.asarray(pan), "pan curve contains non-finite values"
        )
        if p_check.size == 0:
            return np.ascontiguousarray(data.copy(), dtype=np.float32)

    def _resolve_dual_source(
        val: float | np.ndarray | None, default: float
    ) -> float | np.ndarray:
        if val is None:
            return default
        if np.ndim(val) == 0:
            fv = float(val)
            if not math.isfinite(fv):
                raise ParameterValidationError(
                    f"pan_l/pan_r must be finite, got {val!r}"
                )
            return min(1.0, max(-1.0, fv))
        arr_v = _validate_pan_curve_1d(
            np.asarray(val), "pan_l/pan_r curve contains non-finite values"
        )
        if arr_v.size == 0:
            return default
        return arr_v

    pl_src = _resolve_dual_source(pan_l, -1.0)
    pr_src = _resolve_dual_source(pan_r, 1.0)
    out = np.empty((2, n), dtype=np.float32)
    pl_scalar_gains = (
        tuple(
            np.float32(g) for g in _pan_law_gains_scalar(pl_src, v_law, edge_unity=True)
        )
        if isinstance(pl_src, float)
        else None
    )
    pr_scalar_gains = (
        tuple(
            np.float32(g) for g in _pan_law_gains_scalar(pr_src, v_law, edge_unity=True)
        )
        if isinstance(pr_src, float)
        else None
    )
    for c0 in range(0, n, _PAN_CHUNK_FRAMES):
        c1 = min(n, c0 + _PAN_CHUNK_FRAMES)
        if pl_scalar_gains is not None:
            gll_c: Any = pl_scalar_gains[0]
            glr_c: Any = pl_scalar_gains[1]
        else:
            assert isinstance(pl_src, np.ndarray)
            gll_c, glr_c = _pan_law_gains(
                _slice_edge_padded_f32(pl_src, c0, c1), v_law, edge_unity=True
            )
        if pr_scalar_gains is not None:
            grl_c: Any = pr_scalar_gains[0]
            grr_c: Any = pr_scalar_gains[1]
        else:
            assert isinstance(pr_src, np.ndarray)
            grl_c, grr_c = _pan_law_gains(
                _slice_edge_padded_f32(pr_src, c0, c1), v_law, edge_unity=True
            )
        lc = left[c0:c1]
        rc = right[c0:c1]
        out[0, c0:c1] = lc * gll_c + rc * grl_c
        out[1, c0:c1] = lc * glr_c + rc * grr_c
    return out


ClipGuard = Literal["warn", "limit", "raise", "none"]
FadeCurve = Literal["cosine", "linear", "equal_power", "exp"]
_VALID_CLIP_GUARDS: frozenset[str] = frozenset({"warn", "limit", "raise", "none"})
_VALID_FADE_CURVES: frozenset[str] = frozenset(
    {"cosine", "linear", "equal_power", "exp"}
)
_FLOAT_WAV_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE"})
_EXP_FADE_K: float = 4.0


def _validate_fade_curve(curve: str) -> FadeCurve:
    if curve not in _VALID_FADE_CURVES:
        valid = ", ".join(sorted(_VALID_FADE_CURVES))
        raise ParameterValidationError(
            f"Invalid fade curve {curve!r}; expected one of: {valid}"
        )
    return curve  # type: ignore[return-value]


from vibewhl.core.errors import validate_finite_float as _validate_finite_float


def _fade_ramp(num_samples: int, curve: FadeCurve = "cosine") -> np.ndarray:
    """Return a 1D float64 fade-in ramp in [0, 1) of length `num_samples`."""
    _validate_fade_curve(curve)
    if num_samples <= 0:
        return np.empty(0, dtype=np.float64)
    t = np.arange(num_samples, dtype=np.float64) / float(num_samples)
    if curve == "cosine":
        return 0.5 - 0.5 * np.cos(np.pi * t)
    if curve == "linear":
        return t
    if curve == "equal_power":
        return np.sin(0.5 * np.pi * t)
    return np.expm1(_EXP_FADE_K * t) / np.expm1(_EXP_FADE_K)


def _crossfade_ramps(
    num_samples: int, curve: FadeCurve = "equal_power"
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fade_out, fade_in)`` float32 ramps of length ``num_samples``."""
    _validate_fade_curve(curve)
    if num_samples <= 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    if num_samples == 1:
        t = np.array([0.5], dtype=np.float64)
    else:
        t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    if curve == "equal_power":
        fade_in = np.sin(0.5 * np.pi * t)
        fade_out = np.cos(0.5 * np.pi * t)
    elif curve == "linear":
        fade_in = t
        fade_out = 1.0 - t
    elif curve == "cosine":
        fade_in = 0.5 - 0.5 * np.cos(np.pi * t)
        fade_out = 0.5 + 0.5 * np.cos(np.pi * t)
    else:
        fade_in = np.expm1(_EXP_FADE_K * t) / np.expm1(_EXP_FADE_K)
        fade_out = fade_in[::-1].copy()
    return fade_out.astype(np.float32), fade_in.astype(np.float32)


def _validate_wav_export_options(
    clip_guard: str, dither: DitherMode | bool | str
) -> None:
    if not isinstance(clip_guard, str) or clip_guard not in _VALID_CLIP_GUARDS:
        valid = ", ".join(sorted(_VALID_CLIP_GUARDS))
        raise ParameterValidationError(
            f"Invalid clip_guard {clip_guard!r}; expected one of: {valid}"
        )
    normalize_dither_mode(dither)


def _resample_frames_reflect(
    frames_ch: np.ndarray,
    in_sr: int,
    out_sr: int,
    *,
    quality: str = "VHQ",
) -> np.ndarray:
    """Resample channel-last (N, C) frames with reflection padding to prevent edge ringing."""
    n = frames_ch.shape[0]
    if n == 0 or in_sr == out_sr:
        return np.ascontiguousarray(frames_ch, dtype=np.float32)

    target_len = max(1, round(n * out_sr / in_sr))
    if n <= 1:
        resampled = soxr.resample(
            np.ascontiguousarray(frames_ch, dtype=np.float32),
            in_sr,
            out_sr,
            quality=quality,
        )
        return np.ascontiguousarray(resampled[:target_len], dtype=np.float32)

    g = math.gcd(in_sr, out_sr)
    step_in = in_sr // g
    step_out = out_sr // g
    max_pad = min(8192, n - 1)
    if step_in <= max_pad:
        pad = (max_pad // step_in) * step_in
        out_pad = (pad // step_in) * step_out
    else:
        pad = max_pad
        out_pad = round(pad * out_sr / in_sr)

    work = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    resampled = soxr.resample(
        np.ascontiguousarray(work, dtype=np.float32),
        in_sr,
        out_sr,
        quality=quality,
    )
    end = out_pad + target_len
    if end > len(resampled):
        end = len(resampled)
        out_pad = max(0, end - target_len)
    return np.ascontiguousarray(resampled[out_pad:end], dtype=np.float32)


def prepare_resampled_frames(
    buffer: AudioBuffer,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Return ``(N, 2)`` ``float32`` frames resampled to ``sample_rate`` via reflection padding."""
    frames = buffer.to_frames_channels()
    if sample_rate != buffer.sample_rate and frames.shape[0] > 0:
        frames = _resample_frames_reflect(frames, buffer.sample_rate, sample_rate)
    return frames


def quantize_export_frames(
    frames: np.ndarray,
    *,
    subtype: str | None = None,
    clip_guard: ClipGuard = "warn",
    dither: DitherMode | bool = "auto",
    dither_seed: int | None = 0,
    context: str = "AudioBuffer.export",
    warn_stacklevel: int = 3,
) -> np.ndarray:
    """Apply clip guard and optional dithering to already-resampled ``(N, 2)`` frames.

    Preserves ``float64`` dithered frames for integer PCM ``soundfile`` writes.
    Skips ``clip_guard`` and dithering for floating-point lossless subtypes
    (``FLOAT``, ``DOUBLE``).
    """
    _validate_wav_export_options(clip_guard, dither)
    norm_dither = normalize_dither_mode(dither)
    subtype_upper = subtype.upper() if subtype is not None else None
    is_float_subtype = subtype_upper in _FLOAT_WAV_SUBTYPES

    out_frames = frames
    if not is_float_subtype and out_frames.size > 0:
        bits = subtype_bit_depth(subtype_upper) if subtype_upper is not None else None
        lsb = (1.0 / float(1 << (bits - 1))) if bits is not None else 0.0

        abs_frames = np.abs(out_frames)
        clipped_count = int(np.count_nonzero(abs_frames > 1.0))
        if clipped_count > 0:
            peak = float(np.max(abs_frames))
            peak_dbfs = float(20.0 * np.log10(peak))
            msg = (
                f"{context}: peak {peak_dbfs:+.2f} dBFS exceeds 0 dBFS "
                f"({clipped_count} clipped samples)"
            )
            if clip_guard == "warn":
                warnings.warn(msg, UserWarning, stacklevel=warn_stacklevel)
            elif clip_guard == "raise":
                raise ParameterValidationError(msg)
            elif clip_guard == "limit":
                if lsb > 0.0:
                    margin_lsb = 5.0 if norm_dither == "noise_shaped" else 2.0
                    ceil = min(1.0 - margin_lsb * lsb, 1.0 - 1e-5)
                elif subtype_upper is None:
                    # Leave 0.5 dB headroom for lossy codec (MP3/OGG/AAC) MDCT overshoot.
                    ceil = float(10.0 ** (-0.5 / 20.0))
                else:
                    ceil = 1.0 - 1e-5
                out_frames = (out_frames.astype(np.float64) * (ceil / peak)).astype(
                    np.float32
                )

        if subtype_upper is not None:
            out_frames = dither_for_subtype(
                out_frames,
                subtype=subtype_upper,
                mode=norm_dither,
                seed=dither_seed,
            )

    return out_frames


def prepare_export_frames(
    buffer: AudioBuffer,
    *,
    sample_rate: int = SAMPLE_RATE,
    subtype: str | None = None,
    clip_guard: ClipGuard = "warn",
    dither: DitherMode | bool = "auto",
    dither_seed: int | None = 0,
    context: str = "AudioBuffer.export",
    warn_stacklevel: int = 3,
) -> np.ndarray:
    """Shared fidelity pipeline: reflection-padded resample -> clip guard -> dither.

    Preserves ``float64`` dithered frames for integer PCM ``soundfile`` writes.
    Skips ``clip_guard`` and dithering for floating-point lossless subtypes
    (``FLOAT``, ``DOUBLE``).
    """
    _validate_wav_export_options(clip_guard, dither)
    resampled = prepare_resampled_frames(buffer, sample_rate=sample_rate)
    return quantize_export_frames(
        resampled,
        subtype=subtype,
        clip_guard=clip_guard,
        dither=dither,
        dither_seed=dither_seed,
        context=context,
        warn_stacklevel=warn_stacklevel + 1,
    )


def _apply_width_mono_below_kernel(
    data: np.ndarray,
    w: float,
    ap_b0: float,
    ap_b1: float,
    ap_b2: float,
    ap_a1: float,
    ap_a2: float,
    hp_b0: float,
    hp_b1: float,
    hp_b2: float,
    hp_a1: float,
    hp_a2: float,
) -> np.ndarray:
    """Single-pass fused M/S split, LR4 allpass on mid, LR4 HPF on side, and recombine."""
    n = data.shape[1]
    out = np.empty((2, n), dtype=np.float32)
    # Direct Form II Transposed states
    z_ap1 = 0.0
    z_ap2 = 0.0
    z_hp1_1 = 0.0
    z_hp1_2 = 0.0
    z_hp2_1 = 0.0
    z_hp2_2 = 0.0
    offset = 1e-24
    flush = 1e-20
    if w == 0.0:
        for i in range(n):
            m = 0.5 * (float(data[0, i]) + float(data[1, i])) + offset
            y_ap = ap_b0 * m + z_ap1
            z_ap1 = ap_b1 * m - ap_a1 * y_ap + z_ap2
            z_ap2 = ap_b2 * m - ap_a2 * y_ap
            if abs(y_ap) < flush:
                y_ap = 0.0
            v = np.float32(y_ap)
            out[0, i] = v
            out[1, i] = v
        return out
    for i in range(n):
        l_val = float(data[0, i])
        r_val = float(data[1, i])
        m = 0.5 * (l_val + r_val) + offset
        s = 0.5 * (l_val - r_val) + offset

        y_ap = ap_b0 * m + z_ap1
        z_ap1 = ap_b1 * m - ap_a1 * y_ap + z_ap2
        z_ap2 = ap_b2 * m - ap_a2 * y_ap
        if abs(y_ap) < flush:
            y_ap = 0.0

        y1 = hp_b0 * s + z_hp1_1
        z_hp1_1 = hp_b1 * s - hp_a1 * y1 + z_hp1_2
        z_hp1_2 = hp_b2 * s - hp_a2 * y1

        y_hp = hp_b0 * y1 + z_hp2_1
        z_hp2_1 = hp_b1 * y1 - hp_a1 * y_hp + z_hp2_2
        z_hp2_2 = hp_b2 * y1 - hp_a2 * y_hp
        if abs(y_hp) < flush:
            y_hp = 0.0

        s_scaled = y_hp * w
        out[0, i] = np.float32(y_ap + s_scaled)
        out[1, i] = np.float32(y_ap - s_scaled)
    return out


class AudioBuffer:
    """Canonical stereo audio buffer enforcing shape (2, N), float32, and 48000 Hz."""

    __slots__ = ("_data", "_frames_channels", "_sha256_hex")

    def __init__(self, data: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ParameterValidationError(
                f"AudioBuffer requires sample_rate={SAMPLE_RATE}, got {sample_rate}. "
                "Use AudioBuffer.from_array() to resample."
            )
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != CHANNELS:
            raise ParameterValidationError(
                f"AudioBuffer requires shape (2, N), got {arr.shape}. "
                "Use AudioBuffer.from_array() or from_frames_channels()."
            )
        if not np.all(np.isfinite(arr)):
            raise ParameterValidationError("AudioBuffer contains NaN or Inf samples.")
        buf = np.array(arr, dtype=np.float32, copy=True, order="C")
        buf.setflags(write=False)
        self._data: np.ndarray = buf
        self._frames_channels: np.ndarray | None = None
        self._sha256_hex: str | None = None

    @classmethod
    def _from_trusted(cls, data: np.ndarray) -> AudioBuffer:
        """Internal fast-path constructor for validated finite float32 (2, N) arrays."""
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != CHANNELS:
            raise ParameterValidationError(
                f"AudioBuffer requires shape (2, N), got {arr.shape}. "
                "Use AudioBuffer.from_array() or from_frames_channels()."
            )
        if not np.all(np.isfinite(arr)):
            raise ParameterValidationError("AudioBuffer contains NaN or Inf samples.")
        buf = np.ascontiguousarray(arr, dtype=np.float32)
        if not buf.flags.owndata:
            buf = buf.copy()
        buf.setflags(write=False)
        obj = cls.__new__(cls)
        obj._data = buf
        obj._frames_channels = None
        obj._sha256_hex = None
        return obj

    def content_sha256(self) -> str:
        """Return the SHA-256 hex digest of the buffer's float32 sample data (memoized)."""
        if self._sha256_hex is not None and not self._data.flags.writeable:
            return self._sha256_hex
        arr = np.ascontiguousarray(self._data, dtype=np.float32)
        digest = hashlib.sha256(memoryview(arr)).hexdigest()
        if not self._data.flags.writeable:
            self._sha256_hex = digest
        return digest

    @property
    def sample_rate(self) -> int:
        """Canonical buffer sample rate (always 48000 Hz)."""
        return SAMPLE_RATE

    def as_readonly(self) -> AudioBuffer:
        """Mark this buffer read-only in-place and return self for zero-copy sharing."""
        if self._data.flags.writeable:
            self._data.setflags(write=False)
        return self

    @property
    def data(self) -> np.ndarray:
        """Underlying C-contiguous float32 array of shape (2, num_samples)."""
        return self._data

    @property
    def shape(self) -> tuple[int, int]:
        return (self._data.shape[0], self._data.shape[1])

    @property
    def num_samples(self) -> int:
        return int(self._data.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.num_samples / float(self.sample_rate)

    def to_frames_channels(self, *, contiguous: bool = True) -> np.ndarray:
        """Return (N, 2) float32 view or C-contiguous copy for soundfile, pyloudnorm, and soxr.

        When ``contiguous=False``, returns a zero-copy transposed view ``self._data.T``.
        When ``contiguous=True`` (default) and the buffer is read-only, caches the
        contiguous transposed array so repeated exports and metering reuse it.
        """
        if not contiguous:
            return self._data.T
        if not self._data.flags.writeable and self._frames_channels is not None:
            return self._frames_channels
        arr = np.ascontiguousarray(self._data.T, dtype=np.float32)
        if not self._data.flags.writeable and self._data.nbytes <= 4 * 1024 * 1024:
            arr.setflags(write=False)
            self._frames_channels = arr
        return arr

    @classmethod
    def silence(cls, num_samples: int) -> AudioBuffer:
        """Create a silent stereo buffer of length `num_samples`."""
        if num_samples < 0:
            raise ParameterValidationError(
                f"num_samples must be >= 0, got {num_samples}"
            )
        return cls._from_trusted(np.zeros((CHANNELS, num_samples), dtype=np.float32))

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        channels_last: bool = False,
    ) -> AudioBuffer:
        """Normalize mono/stereo and arbitrary sample rates into canonical (2, N) float32 @ 48 kHz."""
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            frames_ch = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2:
            if channels_last:
                frames_ch = arr
            elif arr.shape[0] in (1, 2):
                frames_ch = arr.T
            elif arr.shape[1] in (1, 2):
                frames_ch = arr
            else:
                raise ParameterValidationError(
                    f"Cannot infer channel axis for shape {arr.shape}"
                )

            if frames_ch.shape[1] == 1:
                frames_ch = np.repeat(frames_ch, 2, axis=1)
            elif frames_ch.shape[1] != 2:
                raise ParameterValidationError(
                    f"Expected 1 or 2 channels, got {frames_ch.shape[1]}"
                )
        else:
            raise ParameterValidationError(
                f"Expected 1D or 2D audio array, got {arr.ndim}D"
            )

        if sample_rate != SAMPLE_RATE and frames_ch.shape[0] > 0:
            frames_ch = soxr.resample(
                np.ascontiguousarray(frames_ch, dtype=np.float32),
                sample_rate,
                SAMPLE_RATE,
                quality="VHQ",
            )

        out = np.ascontiguousarray(frames_ch.T, dtype=np.float32)
        if isinstance(data, np.ndarray) and (
            out is data or np.shares_memory(out, data)
        ):
            return cls(out)
        return cls._from_trusted(out)

    @classmethod
    def from_frames_channels(
        cls, data: np.ndarray, sample_rate: int = SAMPLE_RATE
    ) -> AudioBuffer:
        """Construct from a channel-last (N, C) array."""
        return cls.from_array(data, sample_rate=sample_rate, channels_last=True)

    @classmethod
    def _load_soundfile_bounded(
        cls,
        source: str | io.BytesIO,
        *,
        label: str,
        max_samples: int | None = None,
    ) -> AudioBuffer:
        """Open ``source`` once via ``sf.SoundFile`` and decode with optional ``max_samples`` cap."""
        if max_samples is not None and max_samples < 0:
            raise ParameterValidationError(
                f"max_samples must be >= 0, got {max_samples}"
            )

        with sf.SoundFile(source, "r") as f:
            sr = int(f.samplerate)
            channels = int(f.channels)
            if max_samples is None:
                frames_ch = f.read(dtype="float32", always_2d=True)
                return cls.from_frames_channels(frames_ch, sample_rate=sr)

            if sr <= 0 or sr > _MAX_AUDIO_SAMPLE_RATE:
                raise ParameterValidationError(
                    f"Audio file '{label}' has unsupported sample rate: {sr} Hz"
                )
            if channels not in (1, 2):
                raise ParameterValidationError(
                    f"Audio file '{label}' has unsupported channel count: "
                    f"{channels} (expected 1 or 2)"
                )
            if f.frames > 0:
                projected_frames = (f.frames * SAMPLE_RATE + sr - 1) // sr
                if projected_frames > max_samples:
                    raise ParameterValidationError(
                        f"Audio file '{label}' decoded sample count exceeds "
                        f"maximum allowed limit ({projected_frames} > {max_samples} "
                        f"samples at {SAMPLE_RATE} Hz)."
                    )

            max_raw_frames = (max_samples * sr) // SAMPLE_RATE
            chunks: list[np.ndarray] = []
            total_raw = 0

            is_uncompressed_pcm = (
                f.format in _UNCOMPRESSED_PCM_FORMATS
                and f.subtype in _UNCOMPRESSED_PCM_SUBTYPES
            )
            if is_uncompressed_pcm and 0 < f.frames <= max_raw_frames:
                block = f.read(f.frames, dtype="float32", always_2d=True)
                total_raw = block.shape[0]
                if total_raw > 0:
                    chunks.append(block)
                # 1-frame overflow check catches headers that under-report frame count
                extra = f.read(1, dtype="float32", always_2d=True)
                if extra.shape[0] > 0:
                    total_raw += extra.shape[0]
                    projected = (total_raw * SAMPLE_RATE + sr - 1) // sr
                    if total_raw > max_raw_frames or projected > max_samples:
                        raise ParameterValidationError(
                            f"Audio file '{label}' decoded sample count exceeds "
                            f"maximum allowed limit ({projected} > {max_samples} "
                            f"samples at {SAMPLE_RATE} Hz)."
                        )
                    chunks.append(extra)
                else:
                    frames_ch = (
                        chunks[0]
                        if chunks
                        else np.empty((0, channels), dtype=np.float32)
                    )
                    return cls.from_frames_channels(frames_ch, sample_rate=sr)

            while True:
                remaining = max_raw_frames - total_raw
                to_read = min(_LOAD_WAV_CHUNK_FRAMES, remaining + 1)
                block = f.read(to_read, dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                total_raw += block.shape[0]
                projected = (total_raw * SAMPLE_RATE + sr - 1) // sr
                if total_raw > max_raw_frames or projected > max_samples:
                    raise ParameterValidationError(
                        f"Audio file '{label}' decoded sample count exceeds "
                        f"maximum allowed limit ({projected} > {max_samples} "
                        f"samples at {SAMPLE_RATE} Hz)."
                    )
                chunks.append(block)

        if len(chunks) == 1:
            frames_ch = chunks[0]
        elif chunks:
            frames_ch = np.concatenate(chunks, axis=0)
        else:
            frames_ch = np.empty((0, channels), dtype=np.float32)
        return cls.from_frames_channels(frames_ch, sample_rate=sr)

    @classmethod
    def load_wav_bytes(
        cls,
        raw_bytes: bytes | bytearray | memoryview,
        *,
        max_samples: int | None = None,
        name: str = "<bytes>",
    ) -> AudioBuffer:
        """Decode an in-memory WAV/FLAC/OGG/AIFF byte buffer into a canonical AudioBuffer."""
        return cls._load_soundfile_bounded(
            io.BytesIO(raw_bytes), label=name, max_samples=max_samples
        )

    @classmethod
    def load_wav(
        cls,
        path: str | Path,
        *,
        max_samples: int | None = None,
        allow_ffmpeg: bool = False,
    ) -> AudioBuffer:
        """Read an audio file (WAV, FLAC, MP3, OGG, AIFF, or M4A) into a canonical AudioBuffer.

        When ``max_samples`` is provided, validates audio metadata in a single
        ``sf.SoundFile`` open and enforces ``max_samples`` frames at canonical
        ``SAMPLE_RATE`` (48 kHz).

        Pass ``allow_ffmpeg=True`` to opt into host ``ffmpeg`` decoding for
        ``.m4a``/``.aac`` files on platforms without native Pedalboard support
        (disabled by default per ADR 0012).
        """
        p = Path(path)
        path_str = str(p)
        if max_samples is None:
            if p.suffix.lower() in {".m4a", ".aac", ".mp4"}:
                from vibewhl.core._hooks import get_stream_reader_handlers

                stream_read_all, _ = get_stream_reader_handlers()
                return stream_read_all(
                    p,
                    target_sample_rate=SAMPLE_RATE,
                    allow_ffmpeg=allow_ffmpeg,
                )
            try:
                return cls._load_soundfile_bounded(
                    path_str, label=p.name, max_samples=None
                )
            except sf.LibsndfileError as sf_exc:
                if not p.is_file():
                    raise
                from vibewhl.core._hooks import get_stream_reader_handlers

                stream_read_all, is_m4a_or_aac = get_stream_reader_handlers()
                try:
                    return stream_read_all(
                        p,
                        target_sample_rate=SAMPLE_RATE,
                        allow_ffmpeg=allow_ffmpeg,
                    )
                except ValueError:
                    if not is_m4a_or_aac(p):
                        raise sf_exc from None
                    raise

        return cls._load_soundfile_bounded(
            path_str, label=p.name, max_samples=max_samples
        )

    def _prepare_wav_frames(
        self,
        label: str,
        subtype: str = "PCM_24",
        *,
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
    ) -> np.ndarray:
        _validate_wav_export_options(clip_guard, dither)
        return prepare_export_frames(
            self,
            sample_rate=self.sample_rate,
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
            context=f"AudioBuffer.save_wav({label!r}, subtype={subtype!r})",
            warn_stacklevel=4,
        )

    def save_wav_file(
        self,
        file: BinaryIO,
        subtype: str = "PCM_24",
        *,
        name: str = "<stream>",
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
    ) -> None:
        """Write stereo WAV directly to an open binary file object via soundfile."""
        frames = self._prepare_wav_frames(
            name,
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
        )
        sf.write(file, frames, self.sample_rate, subtype=subtype, format="WAV")

    def save_wav(
        self,
        path: str | Path,
        subtype: str = "PCM_24",
        *,
        clip_guard: ClipGuard = "warn",
        dither: DitherMode | bool = "auto",
        dither_seed: int | None = 0,
    ) -> Path:
        """Write stereo WAV via soundfile with optional clip guard and TPDF/noise-shaped dither."""
        out = Path(path)
        frames = prepare_export_frames(
            self,
            sample_rate=self.sample_rate,
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
            context=f"AudioBuffer.save_wav({out.name!r}, subtype={subtype!r})",
            warn_stacklevel=3,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), frames, self.sample_rate, subtype=subtype)
        return out

    def export(
        self,
        path: str | Path,
        *,
        format: ExportFormat | str | None = None,
        sample_rate: int = SAMPLE_RATE,
        bit_depth: int | str | None = None,
        quality: str | float | None = None,
        bitrate: str | int | None = None,
        dither: DitherMode | bool | None = None,
        dither_seed: int | None = _UNSET,
        clip_guard: ClipGuard | None = None,
        m4a_codec: str | None = None,
        m4a_max_peak_dbfs: float | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        config: ExportConfig | None = None,
    ) -> ExportResult:
        """Export stereo audio to WAV, FLAC, MP3, OGG, AIFF, or M4A.

        WAV, FLAC, MP3, OGG, and AIFF are written natively via ``soundfile``,
        ``pedalboard``, and ``soxr`` without requiring external binaries.
        M4A (AAC) remains optional via ``ffmpeg``.
        """
        from vibewhl.core._hooks import get_export_handler

        export_buffer = get_export_handler()
        return export_buffer(
            self,
            path,
            format=format,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            quality=quality,
            bitrate=bitrate,
            dither=dither,
            dither_seed=dither_seed,
            clip_guard=clip_guard,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            metadata=metadata,
            config=config,
        )

    def save_m4a(
        self,
        path: str | Path,
        *,
        bitrate: str = "320k",
        codec: str = "aac",
        max_peak_dbfs: float | None = None,
        cutoff_hz: int | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> Path:
        """Write stereo M4A (AAC) via ffmpeg with optional 8x true-peak headroom trim."""
        return _encode_m4a_frames(
            self.to_frames_channels(),
            path,
            sample_rate=self.sample_rate,
            bitrate=bitrate,
            codec=codec,
            max_peak_dbfs=max_peak_dbfs,
            cutoff_hz=cutoff_hz,
            tags=tags,
            warn_on_trim=True,
        )

    def apply_gain_db(self, gain_db: float) -> AudioBuffer:
        """Return a new AudioBuffer scaled by `gain_db`."""
        if not np.isfinite(gain_db):
            raise ParameterValidationError("AudioBuffer contains NaN or Inf samples.")
        try:
            linear = float(10.0 ** (gain_db / 20.0))
        except OverflowError as exc:
            if self.num_samples == 0 or not np.any(self._data):
                return AudioBuffer._from_trusted(self._data.copy())
            raise ParameterValidationError(
                "AudioBuffer contains NaN or Inf samples."
            ) from exc
        if linear <= 1.0:
            scaled = self._data * np.float32(linear)
            return AudioBuffer._from_trusted(scaled)
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = self._data * np.float32(linear)
        return AudioBuffer(scaled)

    def peak_dbfs(self) -> float:
        """Return sample peak level in dBFS (`-120.0` for digital silence)."""
        if self.num_samples == 0:
            return -120.0
        peak = float(np.max(np.abs(self._data)))
        return -120.0 if peak <= 1e-12 else float(20.0 * np.log10(peak))

    def rms_dbfs(self) -> float:
        """Return stereo RMS level in dBFS (`-120.0` for digital silence)."""
        if self.num_samples == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(self._data.astype(np.float64) ** 2)))
        return -120.0 if rms <= 1e-12 else float(20.0 * np.log10(rms))

    def apply_pan(
        self,
        pan: float,
        *,
        mode: PanMode = "balance",
        pan_law: PanLaw = "-3db_compensated",
        pan_l: float | None = None,
        pan_r: float | None = None,
    ) -> AudioBuffer:
        """Apply stereo panning (`-1.0` = hard L, `0.0` = center, `+1.0` = hard R).

        Supports ``mode="balance"`` (default), ``"stereo"`` (true stereo folding),
        and ``"dual"`` (independent ``pan_l`` / ``pan_r`` positioning), plus
        configurable ``pan_law`` (``"0db"``, ``"-3db"``, ``"-3db_compensated"``,
        ``"-4.5db"``, ``"-6db"``).
        """
        v_mode = validate_pan_mode(mode)
        v_law = validate_pan_law(pan_law)
        p_raw = float(pan)
        if not math.isfinite(p_raw):
            raise ParameterValidationError(f"pan must be finite, got {pan!r}")
        p = float(np.clip(p_raw, -1.0, 1.0))
        if (
            v_mode == "balance"
            and v_law in ("-3db_compensated", "0db")
            and abs(p) < 1e-6
        ):
            return AudioBuffer._from_trusted(self._data.copy())
        if v_mode == "stereo" and abs(p) < 1e-6:
            return AudioBuffer._from_trusted(self._data.copy())
        out = apply_stereo_pan_array(
            self._data,
            p,
            mode=v_mode,
            pan_law=v_law,
            pan_l=pan_l,
            pan_r=pan_r,
        )
        return AudioBuffer(out)

    def apply_width(
        self, width: float, *, mono_below_hz: float | None = None
    ) -> AudioBuffer:
        """Adjust Mid/Side stereo width (`0.0` = mono, `1.0` = original, `2.0` = wide).

        When ``mono_below_hz`` is specified, splits the signal with a causal
        4th-order Linkwitz-Riley (LR4) crossover at ``mono_below_hz``, sums the
        low band to mono so sub-bass remains phase-coherent, and applies stereo
        width scaling only to the high band.
        """
        w = float(np.clip(width, 0.0, 2.5))
        if self.num_samples == 0:
            return AudioBuffer._from_trusted(self._data.copy())
        if mono_below_hz is None:
            if abs(w - 1.0) < 1e-6:
                return AudioBuffer._from_trusted(self._data.copy())
            mid = 0.5 * (self._data[0] + self._data[1])
            side = 0.5 * (self._data[0] - self._data[1]) * w
            return AudioBuffer(np.vstack([mid + side, mid - side]))

        from scipy import signal

        from vibewhl.core._denormal import _get_jit_kernel

        fc = float(np.clip(mono_below_hz, 20.0, SAMPLE_RATE * 0.45))
        sec_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        a0, a1, a2 = float(sec_lp[0, 3]), float(sec_lp[0, 4]), float(sec_lp[0, 5])
        sec_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        hp_b0, hp_b1, hp_b2 = (
            float(sec_hp[0, 0]),
            float(sec_hp[0, 1]),
            float(sec_hp[0, 2]),
        )
        hp_a1, hp_a2 = float(sec_hp[0, 4]), float(sec_hp[0, 5])

        kernel = _get_jit_kernel(_apply_width_mono_below_kernel)
        out = kernel(
            self._data,
            w,
            a2,
            a1,
            a0,
            a1,
            a2,
            hp_b0,
            hp_b1,
            hp_b2,
            hp_a1,
            hp_a2,
        )
        return AudioBuffer._from_trusted(out)

    def pad_or_trim(self, num_samples: int) -> AudioBuffer:
        """Return a buffer of exact length `num_samples` (zero-padded or trimmed)."""
        if num_samples < 0:
            raise ParameterValidationError(
                f"num_samples must be >= 0, got {num_samples}"
            )
        if self.num_samples == num_samples:
            if not self._data.flags.writeable:
                return self
            return AudioBuffer._from_trusted(self._data.copy())
        if self.num_samples > num_samples:
            return AudioBuffer._from_trusted(self._data[:, :num_samples].copy())
        out = np.zeros((CHANNELS, num_samples), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        return AudioBuffer._from_trusted(out)

    def layer(
        self: AudioBuffer | list[AudioBuffer] | tuple[AudioBuffer, ...],
        other: AudioBuffer | None = None,
        *others: AudioBuffer,
        weights: list[float] | tuple[float, ...] | None = None,
        gains_db: list[float] | tuple[float, ...] | None = None,
        weight: float = 1.0,
        gain: float | None = None,
        gain_db: float = 0.0,
    ) -> AudioBuffer:
        """Weighted same-offset blend of equal-or-unequal length buffers (no auto-normalization).

        Forms (all equivalent for two buffers): ``AudioBuffer.layer([a, b], weights=[0.72, 0.38])``,
        ``AudioBuffer.layer(a, b, weights=[0.72, 0.38])``, ``a.layer(b, weights=[0.72, 0.38])``.
        Without ``weights``/``gains_db`` this buffer keeps weight ``1.0`` and each other buffer
        is scaled by ``gain`` (linear, default ``weight``) or ``gain_db`` (mix()-consistent).
        Shorter buffers are zero-padded to the longest; output length is that maximum.
        Replaces raw ``AudioBuffer(a.data * 0.72 + b.data * 0.38)`` NumPy blends.
        """
        buffers: list[AudioBuffer] = []
        if isinstance(self, (list, tuple)):
            for buf in self:
                if not isinstance(buf, AudioBuffer):
                    raise TypeValidationError(
                        f"layer() expected AudioBuffer, got {type(buf).__name__}"
                    )
                buffers.append(buf)
        elif isinstance(self, AudioBuffer):
            buffers.append(self)
        else:
            raise TypeValidationError(
                f"layer() expected AudioBuffer(s), got {type(self).__name__}"
            )
        for extra_buf in (other, *others):
            if extra_buf is None:
                continue
            if not isinstance(extra_buf, AudioBuffer):
                raise TypeValidationError(
                    f"layer() expected AudioBuffer, got {type(extra_buf).__name__}"
                )
            buffers.append(extra_buf)
        if not buffers:
            raise ParameterValidationError("layer() requires at least one AudioBuffer")
        if weights is not None and gains_db is not None:
            raise ParameterValidationError(
                "layer(): pass either weights or gains_db, not both"
            )
        if (weights is not None or gains_db is not None) and (
            abs(weight - 1.0) > 1e-12 or gain is not None or abs(gain_db) > 1e-12
        ):
            raise ParameterValidationError(
                "layer(): weight/gain/gain_db cannot be combined with weights or gains_db"
            )
        n = len(buffers)
        if weights is not None:
            if len(weights) != n:
                raise ParameterValidationError(
                    f"layer(): {len(weights)} weights for {n} buffers"
                )
            scales = [float(w) for w in weights]
        elif gains_db is not None:
            if len(gains_db) != n:
                raise ParameterValidationError(
                    f"layer(): {len(gains_db)} gains_db for {n} buffers"
                )
            scales = [float(10.0 ** (float(g) / 20.0)) for g in gains_db]
        else:
            other_scale = (
                float(gain)
                if gain is not None
                else float(weight) * float(10.0 ** (gain_db / 20.0))
            )
            scales = [1.0] + [other_scale] * (n - 1)
        total = max(b.num_samples for b in buffers)
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        for buf, scale in zip(buffers, scales, strict=True):
            if scale != 0.0 and buf.num_samples:
                out[:, : buf.num_samples] += buf.data * np.float32(scale)
        return AudioBuffer(out)

    def mix(
        self, other: AudioBuffer, offset_samples: int = 0, gain_db: float = 0.0
    ) -> AudioBuffer:
        """Sum `other` into a copy of this buffer starting at `offset_samples`."""
        if offset_samples < 0:
            raise ParameterValidationError(
                f"offset_samples must be >= 0, got {offset_samples}"
            )
        total = max(self.num_samples, offset_samples + other.num_samples)
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        scale = float(10.0 ** (gain_db / 20.0))
        end = offset_samples + other.num_samples
        out[:, offset_samples:end] += other.data * scale
        return AudioBuffer(out)

    def slice(
        self, start_sec: float = 0.0, end_sec: float | None = None
    ) -> AudioBuffer:
        """Return a new AudioBuffer sliced to ``[start_sec, end_sec)``."""
        start = _validate_finite_float("start_sec", start_sec, min_value=0.0)
        if end_sec is not None:
            end = _validate_finite_float("end_sec", end_sec, min_value=0.0)
            if end < start:
                raise ParameterValidationError(
                    f"end_sec ({end}) must be >= start_sec ({start})"
                )
            s1 = min(self.num_samples, round(end * self.sample_rate))
        else:
            s1 = self.num_samples
        s0 = min(self.num_samples, round(start * self.sample_rate))
        s1 = max(s0, s1)
        return AudioBuffer._from_trusted(self._data[:, s0:s1].copy())

    def fade_in(self, duration_ms: float, curve: FadeCurve = "cosine") -> AudioBuffer:
        """Return a new AudioBuffer with a fade-in of ``duration_ms`` using ``curve``."""
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        out = self._data.copy()
        n = min(self.num_samples, round(dur * self.sample_rate / 1000.0))
        if n > 0:
            ramp = _fade_ramp(n, curve).astype(np.float32)
            out[:, :n] *= ramp[np.newaxis, :]
        return AudioBuffer._from_trusted(out)

    def fade_out(self, duration_ms: float, curve: FadeCurve = "cosine") -> AudioBuffer:
        """Return a new AudioBuffer with a fade-out of ``duration_ms`` using ``curve``."""
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        out = self._data.copy()
        n = min(self.num_samples, round(dur * self.sample_rate / 1000.0))
        if n > 0:
            ramp = _fade_ramp(n, curve)[::-1].astype(np.float32)
            out[:, self.num_samples - n :] *= ramp[np.newaxis, :]
        return AudioBuffer._from_trusted(out)

    def concat(self, *others: AudioBuffer) -> AudioBuffer:
        """Return a new AudioBuffer concatenating ``self`` followed by ``others``."""
        for buf in others:
            if not isinstance(buf, AudioBuffer):
                raise TypeValidationError(
                    f"concat() expected AudioBuffer, got {type(buf).__name__}"
                )
        if not others:
            return AudioBuffer._from_trusted(self._data.copy())
        out = np.concatenate([self._data, *(b._data for b in others)], axis=1)
        return AudioBuffer._from_trusted(out)

    def crossfade(
        self,
        other: AudioBuffer,
        duration_ms: float,
        curve: FadeCurve = "equal_power",
    ) -> AudioBuffer:
        """Return a new AudioBuffer joining ``self`` into ``other`` with a crossfade."""
        if not isinstance(other, AudioBuffer):
            raise TypeValidationError(
                f"crossfade() expected AudioBuffer, got {type(other).__name__}"
            )
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        if self.num_samples == 0:
            return AudioBuffer._from_trusted(other._data.copy())
        if other.num_samples == 0:
            return AudioBuffer._from_trusted(self._data.copy())
        xfade = min(
            self.num_samples,
            other.num_samples,
            round(dur * self.sample_rate / 1000.0),
        )
        if xfade <= 0:
            return self.concat(other)
        total = self.num_samples + other.num_samples - xfade
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        head_len = self.num_samples - xfade
        if head_len > 0:
            out[:, :head_len] = self._data[:, :head_len]
        fade_out_ramp, fade_in_ramp = _crossfade_ramps(xfade, curve)
        out[:, head_len : self.num_samples] = (
            self._data[:, head_len:] * fade_out_ramp[np.newaxis, :]
            + other._data[:, :xfade] * fade_in_ramp[np.newaxis, :]
        )
        if other.num_samples > xfade:
            out[:, self.num_samples :] = other._data[:, xfade:]
        return AudioBuffer(out)

    def reverse(self) -> AudioBuffer:
        """Return a time-reversed copy of this AudioBuffer."""
        return AudioBuffer._from_trusted(self._data[:, ::-1].copy())

    def normalize(
        self,
        target_dbfs: float = -1.0,
        *,
        mode: Literal["peak", "lufs", "rms", "true_peak"] = "peak",
        target: float | None = None,
        max_true_peak_dbtp: float | None = None,
    ) -> AudioBuffer:
        """Return a normalized copy scaled by ``mode`` (silent buffers stay silent).

        Parameters
        ----------
        target_dbfs:
            Backward-compatible target level (dBFS / LUFS / dBTP) used when
            ``target`` is ``None``.
        mode:
            Normalization metric: ``"peak"`` (sample peak), ``"lufs"`` (ITU-R BS.1770
            integrated LUFS), ``"rms"`` (stereo RMS dBFS), or ``"true_peak"`` (8x soxr
            VHQ oversampled dBTP).
        target:
            Optional explicit target value overriding ``target_dbfs``.
        max_true_peak_dbtp:
            Optional 8x VHQ true-peak ceiling (dBTP); if the normalized result would
            exceed this ceiling, gain is reduced proportionally.
        """
        eff_target = _validate_finite_float(
            "target" if target is not None else "target_dbfs",
            target if target is not None else target_dbfs,
        )
        tp_cap = (
            _validate_finite_float("max_true_peak_dbtp", max_true_peak_dbtp)
            if max_true_peak_dbtp is not None
            else None
        )

        from vibewhl.core._loudness import compute_normalize_gain_db_array

        gain_db = compute_normalize_gain_db_array(
            self._data,
            eff_target,
            self.sample_rate,
            mode=mode,
            max_true_peak_dbtp=tp_cap,
        )
        if gain_db is None:
            return AudioBuffer._from_trusted(self._data.copy())
        scale = float(10.0 ** (gain_db / 20.0))
        out = (self._data.astype(np.float64) * scale).astype(np.float32)
        return AudioBuffer(out)

    def trim_silence(self, threshold_db: float = -60.0) -> AudioBuffer:
        """Return a new AudioBuffer with leading and trailing silence below ``threshold_db`` removed."""
        thresh_db = _validate_finite_float("threshold_db", threshold_db)
        if self.num_samples == 0:
            return AudioBuffer.silence(0)
        thresh_linear = float(10.0 ** (thresh_db / 20.0))
        active = np.max(np.abs(self._data), axis=0) > thresh_linear
        indices = np.flatnonzero(active)
        if indices.size == 0:
            return AudioBuffer.silence(0)
        start = int(indices[0])
        end = int(indices[-1]) + 1
        return AudioBuffer._from_trusted(self._data[:, start:end].copy())

    def split_on_silence(
        self,
        threshold_db: float = -60.0,
        min_silence_ms: float = 250.0,
        min_clip_ms: float = 50.0,
        keep_silence_ms: float = 20.0,
    ) -> list[AudioBuffer]:
        """Split this buffer into non-silent segments separated by silence runs.

        Parameters
        ----------
        threshold_db:
            Peak level (dBFS) below which samples are considered silent.
        min_silence_ms:
            Minimum contiguous silence duration (ms) required to split.
        min_clip_ms:
            Minimum active segment duration (ms) to keep.
        keep_silence_ms:
            Optional silence padding (ms) retained at each segment's start and end.
        """
        thresh_db = _validate_finite_float("threshold_db", threshold_db)
        min_sil = _validate_finite_float("min_silence_ms", min_silence_ms)
        min_clp = _validate_finite_float("min_clip_ms", min_clip_ms)
        keep_sil = _validate_finite_float("keep_silence_ms", keep_silence_ms)
        if min_sil <= 0.0:
            raise ParameterValidationError(
                f"min_silence_ms must be > 0, got {min_sil}",
                parameter="min_silence_ms",
                value=min_sil,
            )
        if min_clp < 0.0:
            raise ParameterValidationError(
                f"min_clip_ms must be >= 0, got {min_clp}",
                parameter="min_clip_ms",
                value=min_clp,
            )
        if keep_sil < 0.0:
            raise ParameterValidationError(
                f"keep_silence_ms must be >= 0, got {keep_sil}",
                parameter="keep_silence_ms",
                value=keep_sil,
            )
        n = self.num_samples
        if n == 0:
            return []

        thresh_linear = float(10.0 ** (thresh_db / 20.0))
        active = np.max(np.abs(self._data), axis=0) > thresh_linear
        if not np.any(active):
            return []

        min_sil_samples = max(1, round(min_sil * 1e-3 * self.sample_rate))
        min_clip_samples = max(1, round(min_clp * 1e-3 * self.sample_rate))
        keep_samples = round(keep_sil * 1e-3 * self.sample_rate)

        # Find contiguous silent runs using transitions
        padded = np.concatenate(([True], active, [True]))
        diff = np.diff(padded.astype(np.int8))
        # silent runs start where active goes True -> False (diff == -1)
        sil_starts = np.flatnonzero(diff == -1)
        sil_ends = np.flatnonzero(diff == 1)

        split_gaps: list[tuple[int, int]] = []
        for s_start, s_end in zip(sil_starts, sil_ends, strict=True):
            if int(s_end - s_start) >= min_sil_samples:
                split_gaps.append((int(s_start), int(s_end)))

        # Build active intervals between qualifying silent gaps
        raw_segments: list[tuple[int, int]] = []
        cursor = 0
        for g_start, g_end in split_gaps:
            if g_start > cursor:
                raw_segments.append((cursor, g_start))
            cursor = g_end
        if cursor < n:
            raw_segments.append((cursor, n))

        out: list[AudioBuffer] = []
        for seg_start, seg_end in raw_segments:
            # Trim leading/trailing silence inside this segment first
            seg_active = np.flatnonzero(active[seg_start:seg_end])
            if seg_active.size == 0:
                continue
            a_start = seg_start + int(seg_active[0])
            a_end = seg_start + int(seg_active[-1]) + 1
            if (a_end - a_start) < min_clip_samples:
                continue
            p_start = max(0, a_start - keep_samples)
            p_end = min(n, a_end + keep_samples)
            out.append(AudioBuffer._from_trusted(self._data[:, p_start:p_end].copy()))
        return out


def validate_audio_buffer(value: Any, *, parameter: str = "buf") -> AudioBuffer:
    """Validate that ``value`` is a canonical :class:`AudioBuffer` (never a raw ndarray)."""
    if not isinstance(value, AudioBuffer):
        raise TypeValidationError(
            f"{parameter} must be an AudioBuffer, got {type(value).__name__}. "
            "Wrap raw NumPy arrays with AudioBuffer(arr).",
            parameter=parameter,
        )
    return value
