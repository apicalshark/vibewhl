"""Unified multi-band Parametric EQ (zero-latency IIR, minimum-phase, linear-phase, dynamic, M/S/L/R).

Supports arbitrary band counts, 9 filter shapes (``bell``/``peak``, ``low_shelf``,
``high_shelf``, ``low_cut``/``highpass``, ``high_cut``/``lowpass``, ``notch``,
``bandpass``, ``tilt_shelf``, ``allpass``), per-band Stereo/Mid/Side/Left/Right
routing, bidirectional dynamic gain with optional external sidechain keying, and
selectable ``zero_latency``, ``minimum_phase``, or ``linear_phase`` phase modes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.fft import next_fast_len, rfftfreq
from scipy.signal import butter, sosfilt

from vibewhl.core._biquad import (
    rbj_high_shelf_coeffs,
    rbj_low_shelf_coeffs,
    rbj_peaking_coeffs,
)
from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError, TypeValidationError

ParametricEQShape = Literal[
    "bell",
    "peak",
    "low_shelf",
    "high_shelf",
    "low_cut",
    "highpass",
    "high_cut",
    "lowpass",
    "notch",
    "bandpass",
    "tilt_shelf",
    "allpass",
]
ParametricEQRouting = Literal["stereo", "mid", "side", "left", "right"]
ParametricEQPhaseMode = Literal["zero_latency", "minimum_phase", "linear_phase"]

_SHAPE_ALIASES: dict[str, str] = {
    "bell": "bell",
    "peak": "bell",
    "low_shelf": "low_shelf",
    "high_shelf": "high_shelf",
    "low_cut": "low_cut",
    "highpass": "low_cut",
    "hp": "low_cut",
    "high_cut": "high_cut",
    "lowpass": "high_cut",
    "lp": "high_cut",
    "notch": "notch",
    "bandpass": "bandpass",
    "bp": "bandpass",
    "tilt_shelf": "tilt_shelf",
    "tilt": "tilt_shelf",
    "allpass": "allpass",
    "ap": "allpass",
}
_VALID_ROUTINGS: tuple[str, ...] = ("stereo", "mid", "side", "left", "right")
_VALID_PHASE_MODES: tuple[str, ...] = ("zero_latency", "minimum_phase", "linear_phase")


@dataclass(frozen=True)
class ParametricEQBand:
    """Single band specification for :func:`parametric_eq`."""

    shape: str = "bell"
    freq_hz: float = 1000.0
    gain_db: float = 0.0
    q: float = 1.0
    order: int = 2
    routing: ParametricEQRouting = "stereo"
    enabled: bool = True
    dynamic_range_db: float = 0.0
    threshold_db: float = -18.0
    attack_ms: float = 10.0
    release_ms: float = 120.0
    external_sidechain: bool = False


def _normalize_band(
    spec: ParametricEQBand | Mapping[str, Any], idx: int
) -> ParametricEQBand:
    if isinstance(spec, ParametricEQBand):
        raw_shape = spec.shape
        freq_hz = spec.freq_hz
        gain_db = spec.gain_db
        q = spec.q
        order = spec.order
        routing = spec.routing
        enabled = spec.enabled
        dyn_range = spec.dynamic_range_db
        thresh = spec.threshold_db
        atk = spec.attack_ms
        rel = spec.release_ms
        ext_sc = spec.external_sidechain
    elif isinstance(spec, Mapping):
        raw_shape = spec.get("shape", spec.get("type", spec.get("kind", "bell")))
        freq_hz = spec.get("freq_hz", spec.get("cutoff_hz", 1000.0))
        gain_db = spec.get("gain_db", 0.0)
        q = spec.get(
            "q",
            0.707
            if str(raw_shape).lower() in ("low_shelf", "high_shelf", "tilt_shelf")
            else 1.0,
        )
        order = spec.get("order", 2)
        routing = spec.get("routing", spec.get("channel_mode", "stereo"))
        enabled = spec.get("enabled", True)
        dyn_range = spec.get("dynamic_range_db", spec.get("dyn_range_db", 0.0))
        thresh = spec.get("threshold_db", -18.0)
        atk = spec.get("attack_ms", 10.0)
        rel = spec.get("release_ms", 120.0)
        ext_sc = spec.get("external_sidechain", False)
    else:
        raise TypeValidationError(
            f"parametric_eq bands[{idx}] must be a ParametricEQBand or mapping, got {type(spec).__name__}"
        )

    shape_key = str(raw_shape).strip().lower()
    if shape_key not in _SHAPE_ALIASES:
        raise ParameterValidationError(
            f"parametric_eq bands[{idx}].shape={raw_shape!r} is unsupported. "
            f"Expected one of: {sorted(set(_SHAPE_ALIASES.values()))}"
        )
    norm_shape = _SHAPE_ALIASES[shape_key]
    routing_key = str(routing).strip().lower()
    if routing_key not in _VALID_ROUTINGS:
        raise ParameterValidationError(
            f"parametric_eq bands[{idx}].routing={routing!r} must be one of {_VALID_ROUTINGS}"
        )

    nyquist = 0.5 * float(SAMPLE_RATE)
    f_val = float(freq_hz)
    if not math.isfinite(f_val) or f_val < 5.0 or f_val >= nyquist - 1.0:
        raise ParameterValidationError(
            f"parametric_eq bands[{idx}].freq_hz={freq_hz!r} must be in [5.0, {nyquist - 1.0}]"
        )
    g_val = float(np.clip(float(gain_db), -48.0, 48.0))
    q_val = float(q)
    if not math.isfinite(q_val) or q_val < 0.05 or q_val > 50.0:
        raise ParameterValidationError(
            f"parametric_eq bands[{idx}].q={q!r} must be in [0.05, 50.0]"
        )
    ord_val = int(order)
    if ord_val < 1 or ord_val > 8:
        raise ParameterValidationError(
            f"parametric_eq bands[{idx}].order={order!r} must be in [1, 8]"
        )
    return ParametricEQBand(
        shape=norm_shape,
        freq_hz=f_val,
        gain_db=g_val,
        q=q_val,
        order=ord_val,
        routing=routing_key,  # type: ignore[arg-type]
        enabled=bool(enabled),
        dynamic_range_db=float(np.clip(float(dyn_range), -36.0, 36.0)),
        threshold_db=float(np.clip(float(thresh), -90.0, 6.0)),
        attack_ms=max(0.2, float(atk)),
        release_ms=max(2.0, float(rel)),
        external_sidechain=bool(ext_sc),
    )


def _rbj_notch_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return np.array(
        [
            [
                1.0 / a0,
                -2.0 * cos_w0 / a0,
                1.0 / a0,
                1.0,
                -2.0 * cos_w0 / a0,
                (1.0 - alpha) / a0,
            ]
        ],
        dtype=np.float64,
    )


def _rbj_bandpass_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return np.array(
        [[alpha / a0, 0.0, -alpha / a0, 1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0]],
        dtype=np.float64,
    )


def _rbj_allpass_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return np.array(
        [
            [
                (1.0 - alpha) / a0,
                -2.0 * cos_w0 / a0,
                (1.0 + alpha) / a0,
                1.0,
                -2.0 * cos_w0 / a0,
                (1.0 - alpha) / a0,
            ]
        ],
        dtype=np.float64,
    )


def _band_to_sos(
    band: ParametricEQBand, sr: int, gain_override_db: float | None = None
) -> np.ndarray | None:
    gain_db = band.gain_db if gain_override_db is None else float(gain_override_db)
    f_arr = np.array([band.freq_hz], dtype=np.float64)
    g_arr = np.array([gain_db], dtype=np.float64)
    q_arr = np.array([band.q], dtype=np.float64)
    if band.shape == "bell":
        if abs(gain_db) <= 1e-6:
            return None
        b0, b1, b2, a1, a2 = rbj_peaking_coeffs(f_arr, g_arr, q_arr)
        return np.array([[b0[0], b1[0], b2[0], 1.0, a1[0], a2[0]]], dtype=np.float64)
    if band.shape == "low_shelf":
        if abs(gain_db) <= 1e-6:
            return None
        b0, b1, b2, a1, a2 = rbj_low_shelf_coeffs(f_arr, g_arr, q_arr)
        return np.array([[b0[0], b1[0], b2[0], 1.0, a1[0], a2[0]]], dtype=np.float64)
    if band.shape == "high_shelf":
        if abs(gain_db) <= 1e-6:
            return None
        b0, b1, b2, a1, a2 = rbj_high_shelf_coeffs(f_arr, g_arr, q_arr)
        return np.array([[b0[0], b1[0], b2[0], 1.0, a1[0], a2[0]]], dtype=np.float64)
    if band.shape == "tilt_shelf":
        if abs(gain_db) <= 1e-6:
            return None
        half_g = np.array([0.5 * gain_db], dtype=np.float64)
        neg_half = np.array([-0.5 * gain_db], dtype=np.float64)
        q_t = np.array([min(band.q, 0.707)], dtype=np.float64)
        lb0, lb1, lb2, la1, la2 = rbj_low_shelf_coeffs(f_arr, neg_half, q_t)
        hb0, hb1, hb2, ha1, ha2 = rbj_high_shelf_coeffs(f_arr, half_g, q_t)
        return np.array(
            [
                [lb0[0], lb1[0], lb2[0], 1.0, la1[0], la2[0]],
                [hb0[0], hb1[0], hb2[0], 1.0, ha1[0], ha2[0]],
            ],
            dtype=np.float64,
        )
    if band.shape == "low_cut":
        return np.asarray(
            butter(
                band.order, band.freq_hz / (0.5 * sr), btype="highpass", output="sos"
            ),
            dtype=np.float64,
        )
    if band.shape == "high_cut":
        return np.asarray(
            butter(
                band.order, band.freq_hz / (0.5 * sr), btype="lowpass", output="sos"
            ),
            dtype=np.float64,
        )
    if band.shape == "notch":
        return _rbj_notch_sos(band.freq_hz, band.q, sr)
    if band.shape == "bandpass":
        return _rbj_bandpass_sos(band.freq_hz, band.q, sr)
    if band.shape == "allpass":
        return _rbj_allpass_sos(band.freq_hz, band.q, sr)
    return None


def _sos_mag_response(sos: np.ndarray, freqs_hz: np.ndarray, sr: int) -> np.ndarray:
    w = 2.0 * np.pi * freqs_hz / float(sr)
    ejw = np.exp(-1j * w)
    ej2w = ejw * ejw
    mag = np.ones_like(freqs_hz, dtype=np.float64)
    for row in sos:
        num = row[0] + row[1] * ejw + row[2] * ej2w
        den = row[3] + row[4] * ejw + row[5] * ej2w
        mag *= np.abs(num / np.maximum(np.abs(den), 1e-12))
    return mag


def _design_fir_from_mag(mag: np.ndarray, taps: int, phase_mode: str) -> np.ndarray:
    from vibewhl.fx._fir_core import design_linear_phase_fir, design_minimum_phase_fir

    if phase_mode == "linear_phase":
        return design_linear_phase_fir(mag, taps)
    return design_minimum_phase_fir(mag, taps)


def _apply_fir(sig: np.ndarray, ir: np.ndarray, phase_mode: str) -> np.ndarray:
    from vibewhl.fx._fir_core import apply_fir_channel

    return apply_fir_channel(sig, ir, zero_phase=(phase_mode == "linear_phase"))


def _envelope_follower_1d(
    sig: np.ndarray, attack_ms: float, release_ms: float, sr: int
) -> np.ndarray:
    rect = np.abs(sig.astype(np.float64, copy=False))
    atk = math.exp(-1.0 / max(1.0, attack_ms * 0.001 * sr))
    rel = math.exp(-1.0 / max(1.0, release_ms * 0.001 * sr))
    env = np.empty_like(rect)
    state = 0.0
    for i in range(rect.shape[0]):
        x = float(rect[i])
        coeff = atk if x > state else rel
        state = coeff * state + (1.0 - coeff) * x
        env[i] = state
    return env


def _detector_signal_for_band(
    detector: np.ndarray, band: ParametricEQBand, sr: int
) -> np.ndarray:
    """Shape-matched sidechain detector filter for dynamic EQ bands."""
    from scipy.signal import butter

    det = detector.astype(np.float64, copy=False)
    fc = float(np.clip(band.freq_hz, 20.0, 0.45 * sr))
    shape = band.shape
    if shape in ("low_shelf", "low_cut"):
        sos = butter(2, fc, btype="low", fs=sr, output="sos")
        return sosfilt(sos, det)
    if shape in ("high_shelf", "high_cut"):
        sos = butter(2, fc, btype="high", fs=sr, output="sos")
        return sosfilt(sos, det)
    if shape in ("bell", "notch", "bandpass"):
        bp_sos = _rbj_bandpass_sos(fc, max(0.35, band.q), sr)
        return sosfilt(bp_sos, det)
    # tilt_shelf and allpass use broadband energy detection
    return det


def _smooth_dynamic_gain_curve(
    gain_db_curve: np.ndarray, sr: int, *, zero_phase: bool
) -> np.ndarray:
    """Smooth dynamic gain trajectory to suppress rectifier ripple & 3rd-harmonic distortion."""
    from scipy.signal import butter, sosfiltfilt

    n = gain_db_curve.shape[0]
    if n < 16:
        return gain_db_curve
    # 12 Hz 2nd-order Butterworth suppresses 100 Hz rectifier ripple by >35 dB (causal)
    # or >70 dB (zero-phase) while preserving fast envelope transitions.
    fc = min(12.0, 0.25 * sr)
    sos = butter(2, fc, btype="low", fs=sr, output="sos")
    if zero_phase and n > 24:
        return sosfiltfilt(sos, gain_db_curve)
    # Initialize causal filter at initial gain so there is no startup step from 0 dB
    zi_val = float(gain_db_curve[0])
    shifted = gain_db_curve - zi_val
    return sosfilt(sos, shifted) + zi_val


def _dynamic_biquad_coeffs_for_band(
    band: ParametricEQBand,
    gain_db_curve: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Build per-sample RBJ biquad coefficient arrays ``(nsec, N)`` for ``timevarying_biquad_run``."""
    from vibewhl.core._biquad import (
        rbj_high_shelf_coeffs,
        rbj_low_shelf_coeffs,
        rbj_peaking_coeffs,
    )
    from vibewhl.core.buffer import SAMPLE_RATE

    n = gain_db_curve.shape[0]
    # Scale fc by SAMPLE_RATE / sr so w0 = 2*pi*fc_scaled/SAMPLE_RATE == 2*pi*freq_hz/sr
    fc_scaled = float(np.clip(band.freq_hz, 20.0, 0.45 * sr)) * (
        float(SAMPLE_RATE) / float(sr)
    )
    fc_arr = np.full(n, fc_scaled, dtype=np.float64)
    q_arr = np.full(n, max(0.05, float(band.q)), dtype=np.float64)

    if band.shape == "bell":
        b0, b1, b2, a1, a2 = rbj_peaking_coeffs(fc_arr, gain_db_curve, q_arr)
        return (
            b0[np.newaxis, :],
            b1[np.newaxis, :],
            b2[np.newaxis, :],
            a1[np.newaxis, :],
            a2[np.newaxis, :],
        )
    if band.shape == "low_shelf":
        b0, b1, b2, a1, a2 = rbj_low_shelf_coeffs(fc_arr, gain_db_curve, q_arr)
        return (
            b0[np.newaxis, :],
            b1[np.newaxis, :],
            b2[np.newaxis, :],
            a1[np.newaxis, :],
            a2[np.newaxis, :],
        )
    if band.shape == "high_shelf":
        b0, b1, b2, a1, a2 = rbj_high_shelf_coeffs(fc_arr, gain_db_curve, q_arr)
        return (
            b0[np.newaxis, :],
            b1[np.newaxis, :],
            b2[np.newaxis, :],
            a1[np.newaxis, :],
            a2[np.newaxis, :],
        )
    if band.shape == "tilt_shelf":
        lo = rbj_low_shelf_coeffs(fc_arr, -0.5 * gain_db_curve, q_arr)
        hi = rbj_high_shelf_coeffs(fc_arr, 0.5 * gain_db_curve, q_arr)
        return (
            np.vstack([lo[0], hi[0]]),
            np.vstack([lo[1], hi[1]]),
            np.vstack([lo[2], hi[2]]),
            np.vstack([lo[3], hi[3]]),
            np.vstack([lo[4], hi[4]]),
        )
    return None


def _run_timevarying_1d(
    sig_f64: np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    from vibewhl.core.dsp import timevarying_biquad_run

    pair = np.vstack([sig_f64, sig_f64])
    out_pair = timevarying_biquad_run(pair, coeffs)
    return out_pair[0]


def _apply_dynamic_band_1d(
    sig: np.ndarray,
    detector: np.ndarray,
    band: ParametricEQBand,
    sr: int,
    *,
    zero_phase: bool = False,
) -> np.ndarray:
    """Apply bidirectional dynamic EQ gain on a single channel via time-varying biquads."""
    sig_f64 = sig.astype(np.float64, copy=False)
    if sig_f64.size == 0:
        return sig_f64

    det_band = _detector_signal_for_band(detector, band, sr)
    if zero_phase:
        env_fwd = _envelope_follower_1d(det_band, band.attack_ms, band.release_ms, sr)
        env_rev = _envelope_follower_1d(
            det_band[::-1], band.attack_ms, band.release_ms, sr
        )[::-1]
        env = 0.5 * (env_fwd + env_rev)
    else:
        env = _envelope_follower_1d(det_band, band.attack_ms, band.release_ms, sr)

    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
    over_db = np.maximum(0.0, env_db - band.threshold_db)
    norm_act = np.tanh(over_db / 12.0)
    raw_gain_db = float(band.gain_db) + norm_act * float(band.dynamic_range_db)
    gain_db_curve = _smooth_dynamic_gain_curve(raw_gain_db, sr, zero_phase=zero_phase)

    if zero_phase:
        half_coeffs = _dynamic_biquad_coeffs_for_band(band, 0.5 * gain_db_curve, sr)
        if half_coeffs is not None:
            y_fwd = _run_timevarying_1d(sig_f64, half_coeffs)
            rev_coeffs = tuple(c[:, ::-1].copy() for c in half_coeffs)
            y_rev = _run_timevarying_1d(y_fwd[::-1].copy(), rev_coeffs)  # type: ignore[arg-type]
            return y_rev[::-1].copy()
    else:
        coeffs = _dynamic_biquad_coeffs_for_band(band, gain_db_curve, sr)
        if coeffs is not None:
            return _run_timevarying_1d(sig_f64, coeffs)

    # Non-gain shapes (low_cut/high_cut/notch/bandpass/allpass): apply static SOS
    # modulated by smooth linear activation without ever dropping static response.
    base_sos = _band_to_sos(band, sr, gain_override_db=band.gain_db)
    max_sos = _band_to_sos(
        band, sr, gain_override_db=band.gain_db + band.dynamic_range_db
    )
    if base_sos is None and max_sos is None:
        return sig_f64
    y_base = sosfilt(base_sos, sig_f64) if base_sos is not None else sig_f64
    y_max = sosfilt(max_sos, sig_f64) if max_sos is not None else sig_f64
    w = np.clip(norm_act, 0.0, 1.0)
    return (1.0 - w) * y_base + w * y_max


def _apply_channel_group(
    data: np.ndarray,
    det_data: np.ndarray,
    bands: list[ParametricEQBand],
    routing: str,
    phase_mode: str,
    taps: int,
    sr: int,
) -> np.ndarray:
    out = data.astype(np.float64, copy=True)
    if routing == "stereo":
        channels = [out[0], out[1]]
        det_channels = [det_data[0], det_data[1]]
    elif routing == "mid":
        mid = 0.5 * (out[0] + out[1])
        side = 0.5 * (out[0] - out[1])
        channels = [mid]
        det_channels = [0.5 * (det_data[0] + det_data[1])]
    elif routing == "side":
        mid = 0.5 * (out[0] + out[1])
        side = 0.5 * (out[0] - out[1])
        channels = [side]
        det_channels = [0.5 * (det_data[0] - det_data[1])]
    elif routing == "left":
        channels = [out[0]]
        det_channels = [det_data[0]]
    else:  # right
        channels = [out[1]]
        det_channels = [det_data[1]]

    static_bands = [b for b in bands if abs(b.dynamic_range_db) <= 1e-6]
    dynamic_bands = [b for b in bands if abs(b.dynamic_range_db) > 1e-6]

    if static_bands:
        if phase_mode == "zero_latency":
            sos_rows = []
            for b in static_bands:
                s = _band_to_sos(b, sr)
                if s is not None:
                    sos_rows.append(s)
            if sos_rows:
                sos_all = np.vstack(sos_rows)
                channels = [sosfilt(sos_all, ch) for ch in channels]
        else:
            from vibewhl.fx._fir_core import adaptive_taps_for_bands

            t_odd = adaptive_taps_for_bands(
                max(33, int(taps) | 1),
                static_bands,
                sample_rate=sr,
            )
            n_fft = next_fast_len(max(2048, t_odd * 4))
            if n_fft % 2 == 1:
                n_fft += 1
            freqs = rfftfreq(n_fft, d=1.0 / float(sr))
            mag = np.ones_like(freqs, dtype=np.float64)
            has_allpass = []
            has_lp_notch = []
            has_fir_bands = False
            for b in static_bands:
                if b.shape == "notch" and phase_mode == "linear_phase":
                    # A magnitude notch |H(f)| has a non-differentiable V-cusp at f0;
                    # zero-phase sosfiltfilt with bandwidth-matched Q gives exact zero
                    # phase and deep >60 dB attenuation at f0.
                    q_eff = max(0.05, float(b.q) * math.sqrt(math.sqrt(2.0) - 1.0))
                    nb = ParametricEQBand(
                        shape="notch",
                        freq_hz=b.freq_hz,
                        q=q_eff,
                    )
                    ns = _band_to_sos(nb, sr)
                    if ns is not None:
                        has_lp_notch.append(ns)
                    continue
                s = _band_to_sos(b, sr)
                if s is None:
                    continue
                if b.shape == "allpass":
                    has_allpass.append(s)
                else:
                    mag *= _sos_mag_response(s, freqs, sr)
                    has_fir_bands = True
            if has_fir_bands:
                ir = _design_fir_from_mag(mag, t_odd, phase_mode)
                channels = [_apply_fir(ch, ir, phase_mode) for ch in channels]
            if has_lp_notch:
                from scipy.signal import sosfiltfilt

                notch_sos = np.vstack(has_lp_notch)
                channels = [
                    sosfiltfilt(notch_sos, ch)
                    if ch.size > 12
                    else sosfilt(notch_sos, ch)
                    for ch in channels
                ]
            if has_allpass:
                ap_sos = np.vstack(has_allpass)
                channels = [sosfilt(ap_sos, ch) for ch in channels]

    is_linear_phase = phase_mode == "linear_phase"
    for b in dynamic_bands:
        channels = [
            _apply_dynamic_band_1d(ch, dch, b, sr, zero_phase=is_linear_phase)
            for ch, dch in zip(channels, det_channels)
        ]

    if routing == "stereo":
        out[0], out[1] = channels[0], channels[1]
    elif routing == "mid":
        out[0] = channels[0] + side
        out[1] = channels[0] - side
    elif routing == "side":
        out[0] = mid + channels[0]
        out[1] = mid - channels[0]
    elif routing == "left":
        out[0] = channels[0]
    else:
        out[1] = channels[0]
    return out


def parametric_eq(
    buf: AudioBuffer,
    bands: Sequence[ParametricEQBand | Mapping[str, Any]],
    *,
    phase_mode: ParametricEQPhaseMode = "zero_latency",
    taps: int = 1025,
    output_gain_db: float = 0.0,
    mix: float = 1.0,
    sidechain: AudioBuffer | None = None,
) -> AudioBuffer:
    """Apply a unified multi-band parametric EQ to ``buf``.

    Supports 9 filter shapes, per-band Stereo/M/S/L/R routing, bidirectional
    dynamic bands (with optional external ``sidechain`` key), and selectable
    ``zero_latency``, ``minimum_phase``, or ``linear_phase`` phase modes.
    """
    pm = str(phase_mode).strip().lower()
    if pm not in _VALID_PHASE_MODES:
        raise ParameterValidationError(
            f"parametric_eq phase_mode={phase_mode!r} must be one of {_VALID_PHASE_MODES}"
        )
    mix_f = float(np.clip(float(mix), 0.0, 1.0))
    out_gain_f = float(output_gain_db)
    if not math.isfinite(out_gain_f):
        raise ParameterValidationError(
            f"parametric_eq output_gain_db must be finite, got {output_gain_db!r}"
        )
    if buf.num_samples == 0 or not bands:
        return buf.apply_gain_db(out_gain_f) if abs(out_gain_f) > 1e-9 else buf

    norm_bands = [_normalize_band(b, i) for i, b in enumerate(bands)]
    active_bands = [b for b in norm_bands if b.enabled]
    if not active_bands:
        return buf.apply_gain_db(out_gain_f) if abs(out_gain_f) > 1e-9 else buf

    sr = int(buf.sample_rate)
    n = buf.num_samples
    dry = buf.data.astype(np.float64, copy=False)
    wet = dry.copy()
    sc_arr: np.ndarray | None = None
    if sidechain is not None:
        sc_arr = sidechain.pad_or_trim(n).data.astype(np.float64, copy=False)

    # Group contiguous/routing bands while preserving per-band external_sidechain
    for routing in _VALID_ROUTINGS:
        r_bands = [b for b in active_bands if b.routing == routing]
        if not r_bands:
            continue
        ext_bands = [b for b in r_bands if b.external_sidechain and sc_arr is not None]
        int_bands = [b for b in r_bands if b not in ext_bands]
        if int_bands:
            wet = _apply_channel_group(wet, wet, int_bands, routing, pm, taps, sr)
        if ext_bands and sc_arr is not None:
            wet = _apply_channel_group(wet, sc_arr, ext_bands, routing, pm, taps, sr)

    if abs(out_gain_f) > 1e-9:
        wet *= 10.0 ** (out_gain_f / 20.0)
    if mix_f < 1.0:
        wet = (1.0 - mix_f) * dry + mix_f * wet

    out_f32 = np.ascontiguousarray(wet[:CHANNELS], dtype=np.float32)
    return AudioBuffer(out_f32, sample_rate=sr)


__all__ = [
    "ParametricEQBand",
    "ParametricEQPhaseMode",
    "ParametricEQRouting",
    "ParametricEQShape",
    "parametric_eq",
]
