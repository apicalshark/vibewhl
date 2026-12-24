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
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import butter, oaconvolve, sosfilt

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
    n_fft = (len(mag) - 1) * 2
    if phase_mode == "linear_phase":
        h_full = irfft(mag, n=n_fft)
        h_centered = np.fft.fftshift(h_full)
        mid = n_fft // 2
        half = taps // 2
        ir = h_centered[mid - half : mid + half + 1].copy()
        ir *= np.blackman(taps)
        return ir.astype(np.float64)
    # Minimum-phase FIR via real cepstrum
    log_mag = np.log(np.maximum(mag, 1e-7))
    cep = irfft(log_mag, n=n_fft)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    if n_fft % 2 == 0:
        win[n_fft // 2] = 1.0
    min_spec = np.exp(rfft(cep * win, n=n_fft))
    ir = irfft(min_spec, n=n_fft)[:taps].copy()
    fade = max(8, taps // 16)
    ir[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    return ir.astype(np.float64)


def _apply_fir(sig: np.ndarray, ir: np.ndarray, phase_mode: str) -> np.ndarray:
    n = sig.shape[-1]
    if n == 0:
        return sig
    conv = oaconvolve(sig, ir, mode="full")
    if phase_mode == "linear_phase":
        delay = (len(ir) - 1) // 2
        return conv[delay : delay + n]
    return conv[:n]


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


def _apply_dynamic_band_1d(
    sig: np.ndarray,
    detector: np.ndarray,
    band: ParametricEQBand,
    sr: int,
) -> np.ndarray:
    """Apply bidirectional dynamic EQ gain on a single channel via smooth band-split modulation."""
    bp_sos = _rbj_bandpass_sos(band.freq_hz, max(0.35, band.q), sr)
    det_band = sosfilt(bp_sos, detector.astype(np.float64, copy=False))
    env = _envelope_follower_1d(det_band, band.attack_ms, band.release_ms, sr)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
    over_db = np.maximum(0.0, env_db - band.threshold_db)
    # Soft saturation of over-threshold level into [0, 1] scaled by dynamic_range_db
    norm_act = np.tanh(over_db / 12.0)
    dyn_gain_db = norm_act * band.dynamic_range_db
    # Blend static target and peak dynamic target via smooth sample-wise factor
    max_sos = _band_to_sos(
        band, sr, gain_override_db=band.gain_db + band.dynamic_range_db
    )
    if max_sos is None:
        return sig
    base_sos = _band_to_sos(band, sr, gain_override_db=band.gain_db)
    sig_f64 = sig.astype(np.float64, copy=False)
    y_base = sosfilt(base_sos, sig_f64) if base_sos is not None else sig_f64
    y_max = sosfilt(max_sos, sig_f64)
    w = np.clip(
        dyn_gain_db / band.dynamic_range_db
        if abs(band.dynamic_range_db) > 1e-6
        else 0.0,
        0.0,
        1.0,
    )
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
            t_odd = max(33, int(taps) | 1)
            n_fft = next_fast_len(max(2048, t_odd * 4))
            if n_fft % 2 == 1:
                n_fft += 1
            freqs = rfftfreq(n_fft, d=1.0 / float(sr))
            mag = np.ones_like(freqs, dtype=np.float64)
            has_allpass = []
            for b in static_bands:
                s = _band_to_sos(b, sr)
                if s is None:
                    continue
                if b.shape == "allpass":
                    has_allpass.append(s)
                else:
                    mag *= _sos_mag_response(s, freqs, sr)
            ir = _design_fir_from_mag(mag, t_odd, phase_mode)
            channels = [_apply_fir(ch, ir, phase_mode) for ch in channels]
            if has_allpass:
                ap_sos = np.vstack(has_allpass)
                channels = [sosfilt(ap_sos, ch) for ch in channels]

    for b in dynamic_bands:
        channels = [
            _apply_dynamic_band_1d(ch, dch, b, sr)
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
