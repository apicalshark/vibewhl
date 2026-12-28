"""Farina (2000) exponential log-sine-sweep impulse response capture and deconvolution."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.multichannel import MultichannelBuffer

__all__ = [
    "deconvolve_sine_sweep",
    "generate_log_sine_sweep",
]


def _validate_sweep_params(
    duration_s: float,
    f_start: float,
    f_end: float,
    sample_rate: int,
) -> tuple[float, float, float]:
    dur = float(duration_s)
    f1 = float(f_start)
    f2 = float(f_end)
    if not math.isfinite(dur) or dur <= 0.0:
        raise ParameterValidationError(
            f"duration_s must be finite and > 0, got {duration_s}",
            parameter="duration_s",
            value=duration_s,
        )
    nyq = 0.5 * float(sample_rate)
    if not math.isfinite(f1) or f1 <= 0.0 or f1 >= nyq:
        raise ParameterValidationError(
            f"f_start must be in (0, {nyq}), got {f_start}",
            parameter="f_start",
            value=f_start,
        )
    if not math.isfinite(f2) or f2 <= f1 or f2 > nyq:
        raise ParameterValidationError(
            f"f_end must satisfy f_start < f_end <= {nyq}, got {f_end}",
            parameter="f_end",
            value=f_end,
        )
    return dur, f1, f2


def _make_sweep_and_inverse(
    duration_s: float,
    f_start: float,
    f_end: float,
    amplitude_db: float,
    fade_in_ms: float,
    fade_out_ms: float,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    dur, f1, f2 = _validate_sweep_params(duration_s, f_start, f_end, sample_rate)
    if not math.isfinite(float(amplitude_db)):
        raise ParameterValidationError(
            f"amplitude_db must be finite, got {amplitude_db}",
            parameter="amplitude_db",
            value=amplitude_db,
        )
    if not math.isfinite(float(fade_in_ms)) or float(fade_in_ms) < 0.0:
        raise ParameterValidationError(
            f"fade_in_ms must be finite and >= 0, got {fade_in_ms}",
            parameter="fade_in_ms",
            value=fade_in_ms,
        )
    if not math.isfinite(float(fade_out_ms)) or float(fade_out_ms) < 0.0:
        raise ParameterValidationError(
            f"fade_out_ms must be finite and >= 0, got {fade_out_ms}",
            parameter="fade_out_ms",
            value=fade_out_ms,
        )
    n = max(16, round(dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    ln_ratio = math.log(f2 / f1)
    k = dur / ln_ratio
    phase = 2.0 * math.pi * f1 * k * (np.exp(t / k) - 1.0)
    amp = float(10.0 ** (float(amplitude_db) / 20.0))
    sweep = amp * np.sin(phase)

    fi = min(n // 2, max(0, round(float(fade_in_ms) * 1e-3 * sample_rate)))
    fo = min(n // 2, max(0, round(float(fade_out_ms) * 1e-3 * sample_rate)))
    if fi > 1:
        sweep[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))
    if fo > 1:
        sweep[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))

    # Farina inverse filter: time-reversed sweep modulated by exponential decay
    # compensating for +6 dB/octave time density of the log sweep.
    mod = np.exp(-t / k)
    inv = sweep[::-1] * mod
    # Scale inverse so convolving sweep * inv yields unit impulse peak
    from scipy.fft import irfft, next_fast_len, rfft

    nfft = int(next_fast_len(2 * n - 1))
    self_conv = irfft(rfft(sweep, n=nfft) * rfft(inv, n=nfft), n=nfft)
    peak_self = float(np.max(np.abs(self_conv)))
    if peak_self > 1e-12:
        inv = inv / peak_self
    return sweep, inv


def generate_log_sine_sweep(
    duration_s: float = 5.0,
    *,
    f_start: float = 20.0,
    f_end: float = 20000.0,
    amplitude_db: float = -6.0,
    fade_in_ms: float = 20.0,
    fade_out_ms: float = 20.0,
    silence_tail_s: float = 0.5,
) -> AudioBuffer:
    """Generate a Farina exponential log-sine sweep stimulus as a stereo ``AudioBuffer``."""
    if not math.isfinite(silence_tail_s) or silence_tail_s < 0.0:
        raise ParameterValidationError(
            f"silence_tail_s must be >= 0, got {silence_tail_s}",
            parameter="silence_tail_s",
            value=silence_tail_s,
        )
    sweep, _ = _make_sweep_and_inverse(
        duration_s,
        f_start,
        f_end,
        amplitude_db,
        fade_in_ms,
        fade_out_ms,
        SAMPLE_RATE,
    )
    tail_n = round(float(silence_tail_s) * SAMPLE_RATE)
    if tail_n > 0:
        sweep = np.concatenate([sweep, np.zeros(tail_n, dtype=np.float64)])
    stereo = np.stack([sweep, sweep], axis=0).astype(np.float32)
    return AudioBuffer(stereo)


def _deconvolve_stereo_array(
    rec_data: np.ndarray,
    inv: np.ndarray,
    *,
    ir_samples: int | None,
    align_onset: bool,
    trim_fade_out_ms: float,
    normalize: Literal["none", "peak", "l2"],
    target_peak_db: float,
) -> np.ndarray:
    from scipy.fft import irfft, next_fast_len, rfft

    n_rec = rec_data.shape[1]
    n_inv = inv.size
    linear_start = n_inv - 1
    raw_len = max(1, n_rec + n_inv - 1 - linear_start)
    nfft = int(next_fast_len(max(n_rec + n_inv - 1, linear_start + raw_len)))
    inv_fft = rfft(inv, n=nfft)

    # Linear IR starts at index (n_inv - 1); nonlinear harmonics appear before it.
    out_len = raw_len if ir_samples is None else max(1, min(raw_len, int(ir_samples)))

    full_ir = np.empty((2, raw_len), dtype=np.float64)
    for ch in range(2):
        conv = irfft(rfft(rec_data[ch].astype(np.float64), n=nfft) * inv_fft, n=nfft)
        full_ir[ch] = conv[linear_start : linear_start + raw_len]

    if align_onset:
        env = np.max(np.abs(full_ir), axis=0)
        peak_idx = int(np.argmax(env))
        # Search slightly before peak for true onset (> 10% of peak)
        onset_thresh = 0.1 * float(env[peak_idx])
        search_start = max(0, peak_idx - 256)
        above = np.flatnonzero(env[search_start : peak_idx + 1] >= onset_thresh)
        onset = search_start + int(above[0]) if above.size > 0 else peak_idx
        if onset > 0:
            shifted = np.zeros_like(full_ir)
            keep = raw_len - onset
            shifted[:, :keep] = full_ir[:, onset:]
            full_ir = shifted

    ir = full_ir[:, :out_len].copy()
    fo_n = min(out_len, max(0, round(float(trim_fade_out_ms) * 1e-3 * SAMPLE_RATE)))
    if fo_n > 1:
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo_n)))
        ir[:, -fo_n:] *= fade[None, :]

    if normalize == "peak":
        pk = float(np.max(np.abs(ir)))
        if pk > 1e-12:
            target_lin = float(10.0 ** (float(target_peak_db) / 20.0))
            ir *= target_lin / pk
    elif normalize == "l2":
        energy = float(np.sqrt(np.mean(np.sum(ir**2, axis=1))))
        if energy > 1e-12:
            ir /= energy

    return ir.astype(np.float32)


def deconvolve_sine_sweep(
    recorded: AudioBuffer,
    *,
    duration_s: float = 5.0,
    f_start: float = 20.0,
    f_end: float = 20000.0,
    amplitude_db: float = -6.0,
    fade_in_ms: float = 20.0,
    fade_out_ms: float = 20.0,
    ir_duration_s: float | None = None,
    align_onset: bool = True,
    trim_fade_out_ms: float = 10.0,
    normalize: Literal["none", "peak", "l2"] = "peak",
    target_peak_db: float = -1.0,
    recorded_right: AudioBuffer | None = None,
) -> AudioBuffer | MultichannelBuffer:
    """Deconvolve a recorded log-sine sweep into a linear impulse response.

    When ``recorded_right`` is provided (representing the stereo response to a
    right-channel sweep excitation), returns a 4-channel ``MultichannelBuffer``
    packed in true-stereo order ``[LL, LR, RL, RR]``.
    """
    validate_audio_buffer(recorded, parameter="recorded")
    if recorded.num_samples == 0:
        raise ParameterValidationError(
            "recorded audio buffer must not be empty.",
            parameter="recorded",
            value=recorded.num_samples,
        )
    if normalize not in ("none", "peak", "l2"):
        raise ParameterValidationError(
            f"normalize must be 'none', 'peak', or 'l2', got {normalize!r}",
            parameter="normalize",
            value=normalize,
        )
    if not math.isfinite(float(trim_fade_out_ms)) or float(trim_fade_out_ms) < 0.0:
        raise ParameterValidationError(
            f"trim_fade_out_ms must be finite and >= 0, got {trim_fade_out_ms}",
            parameter="trim_fade_out_ms",
            value=trim_fade_out_ms,
        )
    if not math.isfinite(float(target_peak_db)):
        raise ParameterValidationError(
            f"target_peak_db must be finite, got {target_peak_db}",
            parameter="target_peak_db",
            value=target_peak_db,
        )
    if ir_duration_s is not None and (
        not math.isfinite(ir_duration_s) or ir_duration_s <= 0.0
    ):
        raise ParameterValidationError(
            f"ir_duration_s must be > 0, got {ir_duration_s}",
            parameter="ir_duration_s",
            value=ir_duration_s,
        )
    if recorded_right is not None:
        validate_audio_buffer(recorded_right, parameter="recorded_right")
        if recorded_right.num_samples == 0:
            raise ParameterValidationError(
                "recorded_right audio buffer must not be empty.",
                parameter="recorded_right",
                value=recorded_right.num_samples,
            )

    _, inv = _make_sweep_and_inverse(
        duration_s,
        f_start,
        f_end,
        amplitude_db,
        fade_in_ms,
        fade_out_ms,
        SAMPLE_RATE,
    )
    ir_samples = (
        round(float(ir_duration_s) * SAMPLE_RATE) if ir_duration_s is not None else None
    )
    ir_left = _deconvolve_stereo_array(
        recorded.data,
        inv,
        ir_samples=ir_samples,
        align_onset=align_onset,
        trim_fade_out_ms=trim_fade_out_ms,
        normalize=normalize if recorded_right is None else "none",
        target_peak_db=target_peak_db,
    )
    if recorded_right is None:
        return AudioBuffer(ir_left)

    ir_right = _deconvolve_stereo_array(
        recorded_right.data,
        inv,
        ir_samples=ir_left.shape[1],
        align_onset=align_onset,
        trim_fade_out_ms=trim_fade_out_ms,
        normalize="none",
        target_peak_db=target_peak_db,
    )
    n_common = min(ir_left.shape[1], ir_right.shape[1])
    quad = np.vstack([ir_left[:, :n_common], ir_right[:, :n_common]]).astype(np.float32)
    if normalize == "peak":
        pk = float(np.max(np.abs(quad)))
        if pk > 1e-12:
            quad = (quad * float(10.0 ** (float(target_peak_db) / 20.0)) / pk).astype(
                np.float32
            )
    elif normalize == "l2":
        energy = float(np.sqrt(np.mean(np.sum(quad.astype(np.float64) ** 2, axis=1))))
        if energy > 1e-12:
            quad = (quad / energy).astype(np.float32)
    return MultichannelBuffer(quad, layout="true_stereo_ir", sample_rate=SAMPLE_RATE)
