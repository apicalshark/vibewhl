"""Shared leaf DSP, anti-denormal IIR wrappers, biquad, metering, and time-stretch helpers.

Lives in Layer 1 (`vibewhl.core.dsp`) so `core`, `fx`, and `instruments` can
share anti-denormal filter wrappers, time-varying RBJ biquad filters,
oversampled true-peak metering, integrated LUFS measurement, and
pitch-preserving time-stretching without upward or private cross-layer imports.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError

# -480 dBFS: far above float64 subnormal boundary (~2.225e-308), yet far below
# float32 precision (~1e-7), 24-bit PCM (-144 dBFS), and BS.1770 (-70 LUFS).
ANTI_DENORMAL_OFFSET: float = 1e-24

# -400 dBFS: safely flushes filter residuals from ANTI_DENORMAL_OFFSET back to
# exact digital silence (0.0) while remaining 256 dB below 24-bit PCM noise.
SILENCE_FLUSH_THRESHOLD: float = 1e-20

WarpMode = Literal["beats", "tones", "texture", "complex", "complex_pro", "repitch"]
VALID_WARP_MODES: tuple[str, ...] = (
    "beats",
    "tones",
    "texture",
    "complex",
    "complex_pro",
    "repitch",
)

_RUBBERBAND_WARP_PRESETS: dict[str, dict[str, Any]] = {
    "beats": {
        "transient_mode": "crisp",
        "transient_detector": "percussive",
        "use_long_fft_window": False,
        "retain_phase_continuity": True,
        "preserve_formants": False,
    },
    "tones": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
    "texture": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "use_long_fft_window": True,
        "retain_phase_continuity": False,
        "preserve_formants": False,
    },
    "complex": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "use_long_fft_window": None,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
    "complex_pro": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "use_long_fft_window": None,
        "retain_phase_continuity": True,
        "preserve_formants": True,
    },
}

__all__ = [
    "ANTI_DENORMAL_OFFSET",
    "MAX_AUTO_TAIL_SEC",
    "SILENCE_FLUSH_THRESHOLD",
    "TAIL_FADE_MS",
    "VALID_OVERSAMPLE_FACTORS",
    "VALID_WARP_MODES",
    "_JIT_KERNEL_CACHE",
    "_SINC_BETA",
    "_SINC_HALF_WIDTH",
    "_SINC_LUT_MAX",
    "_SINC_OVERSAMPLE",
    "WarpMode",
    "_asymmetric_ar_envelope_blocks",
    "_decoupled_ar_envelope_blocks",
    "_get_jit_kernel",
    "_get_kaiser_sinc_lut",
    "_measure_integrated_lufs",
    "_rbj_lowpass_sos",
    "_rbj_section_coeffs",
    "_rms_float64",
    "_timevarying_biquad_kernel",
    "_timevarying_biquad_run",
    "_varispeed_stretch",
    "adaa1_abs",
    "adaa1_asym_tanh",
    "adaa1_hard_clip",
    "adaa1_sin_fold",
    "adaa1_spline_fold",
    "adaa1_tanh",
    "adsr_envelope",
    "apply_onset_micro_ramp",
    "apply_pitch_bend_resample",
    "apply_tail_fade_out",
    "asymmetric_smooth_axis1",
    "cepstral_lifter_f32",
    "condition_stft_mask",
    "convolve_stereo_ir",
    "damped_fdn_comb_1d",
    "dc_block",
    "estimate_delay_tail_sec",
    "feedback_comb_1d",
    "flush_subnormals",
    "fractional_comb_filter",
    "fractional_delay_line",
    "istft_f32",
    "istft_stereo_f32",
    "istft_stereo_zp_f32",
    "karplus_strong_waveguide",
    "loop_with_crossfade",
    "measure_true_peak_dbtp",
    "normalize_stereo_array",
    "one_pole_highpass",
    "one_pole_lowpass",
    "oversample_pad_length",
    "oversampled_process",
    "oversampled_saturate",
    "pad_dry_to_length",
    "pitch_shift_overlap_add",
    "polyblep_hard_sync_saw_os",
    "polyblep_pulse_os",
    "polyblep_saw_os",
    "polyblep_square_os",
    "prepare_loudness_frames",
    "process_stft_chunks_f32",
    "rbj_section_coeffs",
    "resample_grain_kaiser_sinc",
    "resample_mono_bandlimited",
    "resolve_tail_samples",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
    "schroeder_allpass_1d",
    "smooth_stft_gain",
    "smooth_stft_gain_inplace",
    "stft_f32",
    "stft_peak_mag_f32",
    "stft_stereo_f32",
    "stft_stereo_zp_f32",
    "synth_decaying_modal_bank",
    "synth_harmonic_series_from_phase",
    "synth_harmonic_series_power_weights",
    "synth_organ_speech_bank",
    "synth_stereo_detuned_bank",
    "time_stretch",
    "timevarying_biquad_run",
    "timevarying_biquad_run_stateful",
    "validate_oversample",
    "validate_tail_sec",
]


def normalize_stereo_array(
    audio: AudioBuffer | np.ndarray,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Normalize ``AudioBuffer`` or 1-D/2-D audio array to stereo ``(2, N)``.

    Matches :meth:`AudioBuffer.from_array` channel-inference rules:
    - ``AudioBuffer`` -> ``audio.data``
    - 1-D ``(N,)`` -> duplicated to ``(2, N)``
    - 2-D ``(2, N)`` -> ``(2, N)``
    - 2-D ``(N, 2)`` -> transposed to ``(2, N)``
    - 2-D ``(1, N)`` or ``(N, 1)`` -> duplicated to ``(2, N)``
    Raises ``ValueError`` for other dimensions or channel counts.
    """
    if isinstance(audio, AudioBuffer):
        return audio.data.astype(dtype, copy=False)
    arr = np.asarray(audio, dtype=dtype)
    if arr.ndim == 1:
        return np.vstack([arr, arr])
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return arr
        if arr.shape[1] == 2:
            return arr.T
        if arr.shape[0] == 1:
            return np.vstack([arr[0], arr[0]])
        if arr.shape[1] == 1:
            mono = arr[:, 0]
            return np.vstack([mono, mono])
        raise ParameterValidationError(
            f"Expected mono or stereo 2-D audio array, got shape {arr.shape}",
            parameter="audio",
            value=arr.shape,
            hint="Pass a 1-D mono or 2-D stereo audio array of shape (2, N) or (N, 2).",
        )
    raise ParameterValidationError(
        f"Expected 1-D or 2-D audio array, got {arr.ndim}-D array with shape {arr.shape}",
        parameter="audio",
        value=arr.shape,
        hint="Pass a 1-D mono or 2-D stereo audio array.",
    )


from vibewhl.core._denormal import (
    _JIT_KERNEL_CACHE,
    _get_jit_kernel,
    flush_subnormals,
    prepare_loudness_frames,
    safe_lfilter,
    safe_sosfilt,
    safe_sosfiltfilt,
)


def _decoupled_ar_envelope_kernel(
    blk: np.ndarray,
    a_att: float,
    b_att: float,
    a_rel: float,
    b_rel: float,
) -> np.ndarray:
    n_blocks = blk.shape[0]
    env_blk = np.empty(n_blocks, dtype=np.float64)
    y1 = 0.0
    yl = 0.0
    for i in range(n_blocks):
        v = blk[i]
        y1_rel = a_rel * y1 + b_rel * v
        y1 = max(v, y1_rel)
        yl = a_att * yl + b_att * y1
        env_blk[i] = yl
    return env_blk


def _decoupled_ar_envelope_blocks(
    blk: np.ndarray,
    a_att: float,
    b_att: float,
    a_rel: float,
    b_rel: float,
) -> np.ndarray:
    """Run decoupled peak/attack-release block-rate envelope loop (JIT-compiled when available)."""
    kernel = _get_jit_kernel(_decoupled_ar_envelope_kernel)
    return np.asarray(
        kernel(
            np.ascontiguousarray(blk, dtype=np.float64),
            float(a_att),
            float(b_att),
            float(a_rel),
            float(b_rel),
        ),
        dtype=np.float64,
    )


def _asymmetric_ar_envelope_kernel(
    blocks: np.ndarray,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    n_ch = blocks.shape[0]
    n_blocks = blocks.shape[1]
    b_att = 1.0 - a_att
    b_rel = 1.0 - a_rel
    env_blk = np.empty((n_ch, n_blocks), dtype=np.float64)
    for ch in range(n_ch):
        y = 0.0
        for i in range(n_blocks):
            v = blocks[ch, i]
            if v > y:
                y = a_att * y + b_att * v
            else:
                y = a_rel * y + b_rel * v
            if y < 1e-30:
                y = 0.0
            env_blk[ch, i] = y
    return env_blk


def _sidechain_duck_1pole_kernel(
    tl: np.ndarray,
    tr: np.ndarray,
    kl: np.ndarray,
    kr: np.ndarray,
    thresh_db: float,
    ratio: float,
    att_coeff: float,
    rel_coeff: float,
) -> np.ndarray:
    """Thread-safe 1-pole sidechain ducking kernel matching co.compression_gain_mono."""
    n = tl.shape[0]
    out = np.empty((2, n), dtype=np.float32)
    slope = 1.0 / ratio - 1.0
    thresh_lin = 10.0 ** (thresh_db / 20.0)
    env = 0.0
    for i in range(n):
        key = 0.5 * (abs(float(kl[i])) + abs(float(kr[i])))
        if key > env:
            env = att_coeff * env + (1.0 - att_coeff) * key
        else:
            env = rel_coeff * env + (1.0 - rel_coeff) * key
        if env < 1e-30:
            env = 0.0
        if env > thresh_lin and slope < 0.0:
            over_db = 20.0 * math.log10(env) - thresh_db
            g = 10.0 ** (over_db * slope * 0.05)
        else:
            g = 1.0
        out[0, i] = np.float32(float(tl[i]) * g)
        out[1, i] = np.float32(float(tr[i]) * g)
    return out


def sidechain_duck_stereo(
    target: np.ndarray,
    trigger: np.ndarray,
    *,
    threshold_db: float = -24.0,
    ratio: float = 6.0,
    attack_ms: float = 5.0,
    release_ms: float = 120.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply thread-safe 1-pole sidechain ducking to canonical ``(2, N)`` stereo arrays."""
    t_arr = np.ascontiguousarray(target, dtype=np.float32)
    k_arr = np.ascontiguousarray(trigger, dtype=np.float32)
    n = t_arr.shape[1]
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)
    sr = float(sample_rate)
    att_coeff = math.exp(-1.0 / max(1e-6, float(attack_ms) * 0.001 * sr))
    rel_coeff = math.exp(-1.0 / max(1e-6, float(release_ms) * 0.001 * sr))
    kernel = _get_jit_kernel(_sidechain_duck_1pole_kernel)
    return np.asarray(
        kernel(
            t_arr[0],
            t_arr[1],
            k_arr[0],
            k_arr[1],
            float(threshold_db),
            float(ratio),
            att_coeff,
            rel_coeff,
        ),
        dtype=np.float32,
    )


def _asymmetric_ar_envelope_blocks(
    blocks: np.ndarray,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    """Run stereo asymmetric 1-pole block-rate envelope loop (JIT-compiled when available)."""
    kernel = _get_jit_kernel(_asymmetric_ar_envelope_kernel)
    return np.asarray(
        kernel(
            np.ascontiguousarray(blocks, dtype=np.float64),
            float(a_att),
            float(a_rel),
        ),
        dtype=np.float64,
    )


def _asymmetric_smooth_axis1_kernel(
    arr: np.ndarray,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    n_rows = arr.shape[0]
    n_cols = arr.shape[1]
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_cols == 0:
        return out
    b_att = 1.0 - a_att
    b_rel = 1.0 - a_rel
    for r in range(n_rows):
        prev = arr[r, 0]
        out[r, 0] = prev
        for t in range(1, n_cols):
            curr = arr[r, t]
            if curr > prev:
                prev = a_att * prev + b_att * curr
            else:
                prev = a_rel * prev + b_rel * curr
            out[r, t] = prev
    return out


def asymmetric_smooth_axis1(
    arr: np.ndarray,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    """Run 2-D asymmetric 1-pole smoothing along axis 1 (JIT-compiled when available)."""
    arr_c = np.ascontiguousarray(arr, dtype=np.float64)
    if arr_c.ndim != 2:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"asymmetric_smooth_axis1 expects 2-D array, got {arr_c.ndim}-D"
        )
    if arr_c.shape[1] <= 1:
        return arr_c.copy()
    kernel = _get_jit_kernel(_asymmetric_smooth_axis1_kernel)
    return np.asarray(kernel(arr_c, float(a_att), float(a_rel)), dtype=np.float64)


from vibewhl.core._biquad import _rbj_section_coeffs as rbj_section_coeffs

_rbj_section_coeffs = rbj_section_coeffs


def _timevarying_biquad_kernel(x_in, b0s_, b1s_, b2s_, a1s_, a2s_):
    n = x_in.shape[1]
    nsec = b0s_.shape[0]
    y = np.empty((2, n), dtype=np.float64)
    x1 = np.zeros((2, nsec), dtype=np.float64)
    x2 = np.zeros((2, nsec), dtype=np.float64)
    y1 = np.zeros((2, nsec), dtype=np.float64)
    y2 = np.zeros((2, nsec), dtype=np.float64)
    for i in range(n):
        for ch in range(2):
            v = x_in[ch, i]
            for s in range(nsec):
                out = (
                    b0s_[s, i] * v
                    + b1s_[s, i] * x1[ch, s]
                    + b2s_[s, i] * x2[ch, s]
                    - a1s_[s, i] * y1[ch, s]
                    - a2s_[s, i] * y2[ch, s]
                )
                x2[ch, s] = x1[ch, s]
                x1[ch, s] = v
                y2[ch, s] = y1[ch, s]
                y1[ch, s] = out
                v = out
            y[ch, i] = v
    return y


def _timevarying_biquad_stateful_kernel(
    x_in, b0s_, b1s_, b2s_, a1s_, a2s_, x1, x2, y1, y2
):
    n = x_in.shape[1]
    nsec = b0s_.shape[0]
    y = np.empty((2, n), dtype=np.float64)
    for i in range(n):
        for ch in range(2):
            v = x_in[ch, i]
            for s in range(nsec):
                out = (
                    b0s_[s, i] * v
                    + b1s_[s, i] * x1[ch, s]
                    + b2s_[s, i] * x2[ch, s]
                    - a1s_[s, i] * y1[ch, s]
                    - a2s_[s, i] * y2[ch, s]
                )
                x2[ch, s] = x1[ch, s]
                x1[ch, s] = v
                y2[ch, s] = y1[ch, s]
                y1[ch, s] = out
                v = out
            y[ch, i] = v
    return y


def timevarying_biquad_run_stateful(
    x: np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Stateful cascade of per-sample-coefficient DF-I biquads for chunked streaming."""
    b0s, b1s, b2s, a1s, a2s = [
        np.ascontiguousarray(c, dtype=np.float64) for c in coeffs
    ]
    nsec = b0s.shape[0]
    if state is None:
        x1 = np.zeros((2, nsec), dtype=np.float64)
        x2 = np.zeros((2, nsec), dtype=np.float64)
        y1 = np.zeros((2, nsec), dtype=np.float64)
        y2 = np.zeros((2, nsec), dtype=np.float64)
    else:
        x1, x2, y1, y2 = state
    kernel = _get_jit_kernel(_timevarying_biquad_stateful_kernel)
    y = kernel(
        np.ascontiguousarray(x, dtype=np.float64),
        b0s,
        b1s,
        b2s,
        a1s,
        a2s,
        x1,
        x2,
        y1,
        y2,
    )
    return y, (x1, x2, y1, y2)


def timevarying_biquad_run(
    x: np.ndarray,
    coeffs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Cascade of per-sample-coefficient DF-I biquads; state carried, never reset."""
    b0s, b1s, b2s, a1s, a2s = [
        np.ascontiguousarray(c, dtype=np.float64) for c in coeffs
    ]
    kernel = _get_jit_kernel(_timevarying_biquad_kernel)
    return kernel(np.ascontiguousarray(x, dtype=np.float64), b0s, b1s, b2s, a1s, a2s)


_timevarying_biquad_run = timevarying_biquad_run


from vibewhl.core._loudness import (
    _measure_integrated_lufs,
    measure_true_peak_dbtp,
)


def _varispeed_stretch(buf: AudioBuffer, rate: float | np.ndarray) -> AudioBuffer:
    """Stereo-linked varispeed (repitch) stretching using soxr or continuous interpolation."""
    n = buf.num_samples
    if n == 0:
        return AudioBuffer(buf.data.copy())
    if isinstance(rate, np.ndarray):
        if rate.size == 0:
            return AudioBuffer.silence(0)
        if float(np.max(rate) - np.min(rate)) < 1e-6:
            rate = float(rate[0])
        else:
            inv_rate = 1.0 / rate.astype(np.float64)
            cum_out = np.empty(n + 1, dtype=np.float64)
            cum_out[0] = 0.0
            np.cumsum(inv_rate, out=cum_out[1:])
            out_len = max(1, round(float(cum_out[-1])))
            out_grid = np.arange(out_len, dtype=np.float64)
            src_edges = np.arange(n + 1, dtype=np.float64)
            src_pos = np.clip(
                np.interp(out_grid, cum_out, src_edges), 0.0, float(n - 1)
            )
            if n < 4 or out_len < 2:
                base_idx = np.arange(n, dtype=np.float64)
                out = np.vstack(
                    [
                        np.interp(src_pos, base_idx, buf.data[ch].astype(np.float64))
                        for ch in range(2)
                    ]
                )
                return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))
            base_idx = np.arange(n, dtype=np.float64)
            inst_rates = np.maximum(
                np.interp(src_pos, base_idx, rate.astype(np.float64)),
                1e-6,
            )
            fc_scale = 0.90
            max_ratio = float(np.max(inst_rates))
            min_fc = min(1.0, fc_scale / max(1.0, max_ratio))
            eff_half = math.ceil(_SINC_HALF_WIDTH / max(min_fc, 0.25))
            padded = np.ascontiguousarray(
                np.pad(
                    buf.data.astype(np.float64, copy=False),
                    ((0, 0), (eff_half, eff_half)),
                    mode="edge",
                ),
                dtype=np.float64,
            )
            sinc_lut = _get_kaiser_sinc_lut()
            pos_v = np.ascontiguousarray(src_pos, dtype=np.float64)
            ratios_v = np.ascontiguousarray(inst_rates, dtype=np.float64)
            kernel = _get_jit_kernel(_kaiser_sinc_pitch_bend_kernel)
            if kernel is _kaiser_sinc_pitch_bend_kernel:
                out = _kaiser_sinc_pitch_bend_numpy(
                    padded, pos_v, ratios_v, eff_half, sinc_lut, fc_scale
                )
            else:
                out = np.asarray(
                    kernel(
                        padded,
                        pos_v,
                        ratios_v,
                        int(eff_half),
                        sinc_lut,
                        float(fc_scale),
                        float(_SINC_OVERSAMPLE),
                        int(_SINC_LUT_MAX),
                    ),
                    dtype=np.float32,
                )
            return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))

    scalar_rate = float(rate)
    target_len = max(1, round(n / scalar_rate))
    if n < 4 or target_len < 2:
        src_pos = np.linspace(0.0, float(n - 1), num=target_len, dtype=np.float64)
        base_idx = np.arange(n, dtype=np.float64)
        out = np.vstack(
            [
                np.interp(src_pos, base_idx, buf.data[ch].astype(np.float64))
                for ch in range(2)
            ]
        )
        return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))

    frames = buf.to_frames_channels()
    resampled = soxr.resample(
        frames,
        float(SAMPLE_RATE) * scalar_rate,
        float(SAMPLE_RATE),
        quality="HQ",
    )
    if resampled.ndim == 1:
        resampled = np.column_stack([resampled, resampled])
    return AudioBuffer.from_frames_channels(
        np.ascontiguousarray(resampled, dtype=np.float32)
    )


def time_stretch(
    buf: AudioBuffer,
    rate: float | np.ndarray,
    mode: str = "complex",
    *,
    high_quality: bool | None = None,
) -> AudioBuffer:
    """Time-stretch `buf` (`rate > 1.0` speeds up, `rate < 1.0` slows down).

    Backed by the stereo-linked Rubber Band engine in ``pedalboard.time_stretch``
    for pitch-preserving modes (``"beats"``, ``"tones"``, ``"texture"``,
    ``"complex"``), ``core.warp.time_stretch_buffer`` for ``"complex_pro"``,
    and ``soxr`` varispeed resampling for ``"repitch"``.
    ``rate`` may be a positive scalar or a 1-D ``np.ndarray`` matching
    ``buf.num_samples`` for continuous time-varying stretch curves.
    """
    if mode == "complex_pro":
        if not isinstance(rate, np.ndarray):
            from vibewhl.core.warp import time_stretch_buffer

            return time_stretch_buffer(
                buf, float(rate), mode="complex_pro", high_quality=high_quality
            )
        mode = "complex"

    if mode not in VALID_WARP_MODES:
        raise ParameterValidationError(
            f"mode must be one of {VALID_WARP_MODES}, got {mode!r}",
            parameter="mode",
            value=mode,
            hint=f"Choose a valid warp mode from: {', '.join(VALID_WARP_MODES)}.",
        )

    if isinstance(rate, np.ndarray):
        rate_arr = np.asarray(rate, dtype=np.float64)
        if rate_arr.ndim != 1 or rate_arr.shape[0] != buf.num_samples:
            raise ParameterValidationError(
                f"rate array must be 1-D with length {buf.num_samples}, got shape {rate_arr.shape}",
                parameter="rate",
                value=rate_arr.shape,
                hint="Provide a 1-D rate curve matching buf.num_samples.",
            )
        if buf.num_samples == 0:
            return AudioBuffer(buf.data.copy())
        if not np.all(np.isfinite(rate_arr)) or np.any(rate_arr <= 0.0):
            raise ParameterValidationError(
                "rate array values must be finite and > 0",
                parameter="rate",
                valid_range="> 0 (finite)",
                hint="Ensure every sample in the rate curve is finite and strictly positive.",
            )
        if bool(np.all(np.abs(rate_arr - 1.0) < 1e-4)):
            return AudioBuffer(buf.data.copy())
        stretch_arg: float | np.ndarray = (
            float(rate_arr[0])
            if float(np.max(rate_arr) - np.min(rate_arr)) < 1e-6
            else rate_arr
        )
    else:
        if isinstance(rate, bool):
            raise ParameterValidationError(
                f"rate must be a finite number > 0, got bool {rate!r}",
                parameter="rate",
                value=rate,
                valid_range="> 0 (finite)",
            )
        scalar_rate = float(rate)
        if not math.isfinite(scalar_rate) or scalar_rate <= 0.0:
            raise ParameterValidationError(
                f"rate must be > 0, got {rate}",
                parameter="rate",
                value=rate,
                valid_range="> 0 (finite)",
                hint="Pass a finite positive stretch rate (e.g., 0.5 for half-speed, 2.0 for double-speed).",
            )
        if buf.num_samples == 0 or abs(scalar_rate - 1.0) < 1e-4:
            return AudioBuffer(buf.data.copy())
        stretch_arg = scalar_rate

    if mode == "repitch":
        return _varispeed_stretch(buf, stretch_arg)

    if buf.num_samples < 256:
        return _varispeed_stretch(buf, stretch_arg)

    import pedalboard

    preset = dict(_RUBBERBAND_WARP_PRESETS[mode])
    eff_hq = bool(high_quality) if high_quality is not None else False
    if not eff_hq and preset.get("transient_mode") == "mixed":
        preset["transient_mode"] = "smooth"
    stereo_in = np.ascontiguousarray(buf.data, dtype=np.float32)
    out = pedalboard.time_stretch(
        stereo_in,
        samplerate=float(SAMPLE_RATE),
        stretch_factor=stretch_arg,
        high_quality=eff_hq,
        **preset,
    )
    out = np.asarray(out, dtype=np.float32)
    if out.ndim != 2 or out.shape[0] != 2 or out.shape[1] == 0:
        return _varispeed_stretch(buf, stretch_arg)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return AudioBuffer(np.ascontiguousarray(out, dtype=np.float32))


VALID_OVERSAMPLE_FACTORS: tuple[int, ...] = (1, 2, 4, 8)
_SILENCE_RMS_THRESHOLD: float = 1e-12
_DEFAULT_MAX_PAD_SAMPLES: int = 1024


def validate_oversample(oversample: int) -> int:
    """Validate that `oversample` is one of the supported integer factors (1, 2, 4, 8)."""
    if type(oversample) is bool or not np.issubdtype(type(oversample), np.integer):
        raise ParameterValidationError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}",
            parameter="oversample",
            value=oversample,
            hint=f"Pass one of the supported integer oversample factors: {VALID_OVERSAMPLE_FACTORS}.",
        )
    factor = int(oversample)
    if factor not in VALID_OVERSAMPLE_FACTORS:
        raise ParameterValidationError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}",
            parameter="oversample",
            value=oversample,
            hint=f"Pass one of the supported integer oversample factors: {VALID_OVERSAMPLE_FACTORS}.",
        )
    return factor


def oversample_pad_length(
    num_samples: int,
    oversample: int,
    *,
    max_pad: int = _DEFAULT_MAX_PAD_SAMPLES,
) -> int:
    """Return the symmetric reflection-padding length (at 1x rate) used before resampling."""
    if oversample <= 1 or num_samples <= 1:
        return 0
    return int(min(max_pad, num_samples - 1))


def _rms_float64(arr: np.ndarray) -> float:
    """Compute RMS using float64 scalar accumulation without allocating temporaries."""
    if arr.size == 0:
        return 0.0
    energy = float(np.einsum("ij,ij->", arr, arr, dtype=np.float64))
    return float(np.sqrt(energy / float(arr.size)))


def oversampled_process(
    x: np.ndarray,
    fn: Callable[..., Any],
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
    frames_first: bool = False,
    chunk_size: int | None = None,
    stateful: bool = False,
) -> np.ndarray:
    """Process a `(channels, frames)` buffer through a nonlinear callback with `soxr` oversampling.

    - Operates in canonical `float32` buffers (matching ADR 0001) and supports any 2D
      `(channels, frames)` layout, including batched multi-band `(num_bands * 2, N)` inputs.
    - Supports `oversample` in `(1, 2, 4, 8)` (`1` runs `fn` directly at 1x sample rate).
    - Short-circuits silent inputs (RMS <= 1e-12, accumulated in `float64`) to exact zeros
      without resampling.
    - When `frames_first=True`, invokes `fn` directly on the contiguous `(frames, channels)`
      `float32` buffer produced by `soxr.resample`, avoiding full-rate transpose copies.
    - When `chunk_size` is provided and `N > chunk_size`, streams reflection-padded chunks
      through paired `soxr.ResampleStream` instances directly into a pre-allocated
      `(channels, N)` `float32` array. When `stateful=True`, invokes `fn(chunk, state)`
      returning `(out_chunk, new_state)` so stateful nonlinearities (e.g. ADAA1 `x_prev`
      or inter-stage filter states) carry seamlessly across chunk boundaries.
    - Reflection-pads buffer edges before upsampling and trims after downsampling to
      prevent `soxr` boundary click transients, returning the exact input length `N`.
    """
    factor = validate_oversample(oversample)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ParameterValidationError(
            f"Expected 2D (channels, frames) array, got shape {arr.shape}",
            parameter="x",
            value=arr.shape,
            hint="Pass a 2-D audio array of shape (channels, frames).",
        )
    channels, n = arr.shape
    if arr.size == 0:
        return np.empty_like(arr, dtype=np.float32)

    if _rms_float64(arr) <= _SILENCE_RMS_THRESHOLD:
        return np.zeros_like(arr, dtype=np.float32)

    cb_state: Any = None

    def _invoke(buf_in: np.ndarray) -> np.ndarray:
        nonlocal cb_state
        if stateful:
            out_val, cb_state = fn(buf_in, cb_state)
            return np.asarray(out_val, dtype=np.float32)
        return np.asarray(fn(buf_in), dtype=np.float32)

    if factor == 1:
        if frames_first:
            frames_in = np.ascontiguousarray(arr.T, dtype=np.float32)
            out_frames = _invoke(frames_in)
            return np.ascontiguousarray(out_frames.T, dtype=np.float32)
        out = _invoke(arr)
        return np.ascontiguousarray(out, dtype=np.float32)

    pad = oversample_pad_length(n, factor)

    if chunk_size is not None and int(chunk_size) > 0 and n > int(chunk_size):
        step = int(chunk_size)
        up_stream = soxr.ResampleStream(
            sample_rate,
            sample_rate * factor,
            num_channels=channels,
            dtype=np.float32,
            quality=quality,
        )
        down_stream = soxr.ResampleStream(
            sample_rate * factor,
            sample_rate,
            num_channels=channels,
            dtype=np.float32,
            quality=quality,
        )
        out_arr = np.zeros((channels, n), dtype=np.float32)
        down_seen = 0
        start = pad
        end = pad + n

        def _consume_down(down_chunk: np.ndarray) -> None:
            nonlocal down_seen
            m = down_chunk.shape[0]
            if m == 0:
                return
            c0 = down_seen
            c1 = down_seen + m
            down_seen = c1
            ov0 = max(start, c0)
            ov1 = min(end, c1)
            if ov1 > ov0:
                out_arr[:, ov0 - start : ov1 - start] = down_chunk[
                    ov0 - c0 : ov1 - c0
                ].T

        def _feed_up(in_frames: np.ndarray, *, last: bool = False) -> None:
            up_chunk = up_stream.resample_chunk(in_frames, last=last)
            if up_chunk.shape[0] > 0:
                if frames_first:
                    shaped = _invoke(up_chunk)
                    if not shaped.flags.c_contiguous:
                        shaped = np.ascontiguousarray(shaped, dtype=np.float32)
                else:
                    up_ch = np.ascontiguousarray(up_chunk.T, dtype=np.float32)
                    shaped_ch = _invoke(up_ch)
                    shaped = np.ascontiguousarray(shaped_ch.T, dtype=np.float32)
                _consume_down(down_stream.resample_chunk(shaped, last=False))

        if pad > 0:
            head_src = arr[:, : min(n, pad + 1)].T
            left_pad = np.ascontiguousarray(
                np.pad(head_src, ((pad, 0), (0, 0)), mode="reflect")[:pad],
                dtype=np.float32,
            )
            _feed_up(left_pad, last=False)

        for c0 in range(0, n, step):
            c1 = min(n, c0 + step)
            chunk_in = np.ascontiguousarray(arr[:, c0:c1].T, dtype=np.float32)
            _feed_up(chunk_in, last=(pad == 0 and c1 == n))

        if pad > 0:
            tail_src = arr[:, max(0, n - pad - 1) :].T
            right_pad = np.ascontiguousarray(
                np.pad(tail_src, ((0, pad), (0, 0)), mode="reflect")[-pad:],
                dtype=np.float32,
            )
            _feed_up(right_pad, last=True)

        _consume_down(
            down_stream.resample_chunk(
                np.empty((0, channels), dtype=np.float32), last=True
            )
        )
        return out_arr

    # Automatic overlap-discard chunking for long buffers when chunk_size is omitted
    # and callback is stateless: keeps peak RAM bounded (~15-30 MiB even at 8x stereo)
    # while providing generous real-audio overlap so IIR filters and lookahead inside fn
    # settle cleanly with exact phase alignment and zero boundary clicks.
    if chunk_size is None and not stateful and n * factor * channels > 262_144:
        auto_step = max(
            16384, min(65536, 262_144 // max(1, factor * max(1, channels // 2)))
        )
        if n > auto_step:
            ov = max(pad, min(2048, n - 1))
            out_arr = np.empty((channels, n), dtype=np.float32)
            for c0 in range(0, n, auto_step):
                c1 = min(n, c0 + auto_step)
                c_len = c1 - c0
                # Build [left_ov | chunk | right_ov] in (frames, channels) float32
                work_chunk = np.empty((ov + c_len + ov, channels), dtype=np.float32)
                if c0 >= ov:
                    work_chunk[:ov] = arr[:, c0 - ov : c0].T
                else:
                    if c0 > 0:
                        work_chunk[ov - c0 : ov] = arr[:, :c0].T
                    need = ov - c0
                    head_src = arr[:, : min(n, need + 1)].T
                    work_chunk[:need] = np.pad(
                        head_src, ((need, 0), (0, 0)), mode="reflect"
                    )[:need]
                work_chunk[ov : ov + c_len] = arr[:, c0:c1].T
                if c1 + ov <= n:
                    work_chunk[ov + c_len :] = arr[:, c1 : c1 + ov].T
                else:
                    avail = n - c1
                    if avail > 0:
                        work_chunk[ov + c_len : ov + c_len + avail] = arr[:, c1:n].T
                    need = ov - avail
                    tail_src = arr[:, max(0, n - need - 1) :].T
                    work_chunk[ov + c_len + avail :] = np.pad(
                        tail_src, ((0, need), (0, 0)), mode="reflect"
                    )[-need:]

                up_chunk = soxr.resample(
                    work_chunk,
                    sample_rate,
                    sample_rate * factor,
                    quality=quality,
                )
                if frames_first:
                    shaped_chunk = _invoke(up_chunk)
                    if not shaped_chunk.flags.c_contiguous:
                        shaped_chunk = np.ascontiguousarray(
                            shaped_chunk, dtype=np.float32
                        )
                else:
                    up_ch = np.ascontiguousarray(up_chunk.T, dtype=np.float32)
                    shaped_ch = _invoke(up_ch)
                    shaped_chunk = np.ascontiguousarray(shaped_ch.T, dtype=np.float32)

                down_chunk = soxr.resample(
                    shaped_chunk,
                    sample_rate * factor,
                    sample_rate,
                    quality=quality,
                )
                if down_chunk.shape[0] < ov + c_len:
                    down_chunk = np.pad(
                        down_chunk,
                        ((0, ov + c_len - down_chunk.shape[0]), (0, 0)),
                    )
                out_arr[:, c0:c1] = down_chunk[ov : ov + c_len].T
            return out_arr

    if pad:
        work_frames = np.ascontiguousarray(
            np.pad(arr.T, ((pad, pad), (0, 0)), mode="reflect"),
            dtype=np.float32,
        )
    else:
        work_frames = np.ascontiguousarray(arr.T, dtype=np.float32)

    up_frames = soxr.resample(
        work_frames,
        sample_rate,
        sample_rate * factor,
        quality=quality,
    )
    if frames_first:
        shaped_frames = _invoke(up_frames)
        if not shaped_frames.flags.c_contiguous:
            shaped_frames = np.ascontiguousarray(shaped_frames, dtype=np.float32)
    else:
        up_ch = np.ascontiguousarray(up_frames.T, dtype=np.float32)
        shaped_ch = _invoke(up_ch)
        shaped_frames = np.ascontiguousarray(shaped_ch.T, dtype=np.float32)

    down_frames = soxr.resample(
        shaped_frames,
        sample_rate * factor,
        sample_rate,
        quality=quality,
    )

    start = pad
    end = pad + n
    if down_frames.shape[0] < end:
        down_frames = np.pad(down_frames, ((0, end - down_frames.shape[0]), (0, 0)))
    return np.ascontiguousarray(down_frames[start:end].T, dtype=np.float32)


_SINC_HALF_WIDTH = 16  # 32-tap Kaiser-windowed sinc kernel
_SINC_OVERSAMPLE = 512
_SINC_BETA = 10.5  # >100 dB stopband attenuation
_SINC_LUT_MAX = _SINC_HALF_WIDTH * _SINC_OVERSAMPLE
_SINC_LUT: np.ndarray | None = None


def _get_kaiser_sinc_lut() -> np.ndarray:
    """Lazily precompute an oversampled 1D Kaiser-windowed sinc LUT for ``x in [0, 16]``."""
    global _SINC_LUT
    if _SINC_LUT is None:
        from scipy import special

        n = _SINC_LUT_MAX + 2
        x = np.arange(n, dtype=np.float64) / float(_SINC_OVERSAMPLE)
        u = np.clip(x / float(_SINC_HALF_WIDTH), 0.0, 1.0)
        win = special.i0(_SINC_BETA * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / float(
            special.i0(_SINC_BETA)
        )
        lut = np.sinc(x) * win
        lut[_SINC_LUT_MAX:] = 0.0
        _SINC_LUT = lut
    return _SINC_LUT


def _kaiser_sinc_pitch_bend_kernel(
    padded: np.ndarray,
    pos: np.ndarray,
    ratios: np.ndarray,
    eff_half: int,
    sinc_lut: np.ndarray,
    fc_scale: float,
    sinc_oversample: float,
    sinc_lut_max: int,
) -> np.ndarray:
    """Scalar-accumulation 32-tap Kaiser-sinc pitch-bend kernel (lazily Numba-compiled)."""
    n_valid = pos.shape[0]
    out = np.empty((2, n_valid), dtype=np.float32)
    t_start = -eff_half + 1
    t_end = eff_half + 1
    for i in range(n_valid):
        p = pos[i]
        r = ratios[i]
        fc = fc_scale / r if r > 1.0 else 1.0
        fc = min(fc, 1.0)
        idx0 = math.floor(p)
        acc_l = 0.0
        acc_r = 0.0
        w_sum = 0.0
        for off in range(t_start, t_end):
            dt = abs(p - (idx0 + off)) * fc
            scaled = dt * sinc_oversample
            if scaled < sinc_lut_max:
                li = int(scaled)
                lf = scaled - li
                w = (sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li])) * fc
                ti = idx0 + off + eff_half
                acc_l += padded[0, ti] * w
                acc_r += padded[1, ti] * w
                w_sum += w
        if abs(w_sum) > 1e-12:
            inv_w = 1.0 / w_sum
            out[0, i] = np.float32(acc_l * inv_w)
            out[1, i] = np.float32(acc_r * inv_w)
        else:
            out[0, i] = np.float32(acc_l)
            out[1, i] = np.float32(acc_r)
    return out


def _kaiser_sinc_pitch_bend_numpy(
    padded: np.ndarray,
    pos: np.ndarray,
    ratios: np.ndarray,
    eff_half: int,
    sinc_lut: np.ndarray,
    fc_scale: float,
) -> np.ndarray:
    """Vectorized pure-NumPy fallback for Kaiser-sinc pitch-bend resampling."""
    n_valid = pos.shape[0]
    offsets = np.arange(-eff_half + 1, eff_half + 1, dtype=np.int64)
    out = np.zeros((2, n_valid), dtype=np.float32)
    block = 2048
    for start in range(0, n_valid, block):
        end = min(n_valid, start + block)
        p_blk = pos[start:end]
        r_blk = ratios[start:end]
        idx0 = np.floor(p_blk).astype(np.int64)
        fc = np.minimum(1.0, fc_scale / np.maximum(1.0, r_blk))[:, np.newaxis]
        tap_idx = idx0[:, np.newaxis] + offsets[np.newaxis, :] + eff_half
        dt = (
            np.abs(
                p_blk[:, np.newaxis] - (idx0[:, np.newaxis] + offsets[np.newaxis, :])
            )
            * fc
        )
        scaled = dt * float(_SINC_OVERSAMPLE)
        li = np.minimum(scaled.astype(np.int64), _SINC_LUT_MAX)
        lf = scaled - li
        in_range = scaled < _SINC_LUT_MAX
        weights = (
            np.where(
                in_range, sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li]), 0.0
            )
            * fc
        )
        w_sum = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(np.abs(w_sum) > 1e-12, weights / w_sum, weights)
        out[0, start:end] = np.sum(padded[0, tap_idx] * weights, axis=1).astype(
            np.float32
        )
        out[1, start:end] = np.sum(padded[1, tap_idx] * weights, axis=1).astype(
            np.float32
        )
    return out


def apply_pitch_bend_resample(
    stereo: np.ndarray,
    pb_semitones: np.ndarray,
    out_len: int,
) -> np.ndarray:
    """Resample ``stereo`` ``(2, M)`` with a time-varying pitch-bend curve in semitones.

    Uses ``soxr`` VHQ for constant pitch bends and a lazily JIT-compiled scalar-accumulation
    32-tap Kaiser-windowed sinc kernel (with pure-NumPy fallback) for time-varying curves.
    """
    in_len = stereo.shape[1]
    if in_len < 2 or out_len <= 0:
        return stereo[:, : max(0, min(in_len, out_len))].copy()

    pb_raw = np.asarray(pb_semitones, dtype=np.float64).reshape(-1)
    if pb_raw.size == 0:
        return stereo[:, : min(in_len, out_len)].copy()
    if pb_raw.size < out_len:
        pb = np.pad(pb_raw, (0, out_len - pb_raw.size), mode="edge")
    else:
        pb = pb_raw[:out_len]

    pb_min = float(np.min(pb))
    pb_max = float(np.max(pb))

    # Fast studio-grade path for constant pitch bend
    if (pb_max - pb_min) < 1e-4 and in_len >= 16:
        ratio = float(2.0 ** (pb_min / 12.0))
        if abs(ratio - 1.0) < 1e-6:
            return stereo[:, : min(in_len, out_len)].copy()
        src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
        shifted = soxr.resample(
            np.ascontiguousarray(stereo.T, dtype=np.float32),
            src_rate,
            float(SAMPLE_RATE),
            quality="VHQ",
        )
        n_out = min(shifted.shape[0], out_len)
        return np.ascontiguousarray(shifted[:n_out].T, dtype=np.float32)

    ratios = np.power(2.0, pb / 12.0)
    pos = np.cumsum(ratios) - ratios[0]
    valid_mask = pos < (in_len - 1)
    if not np.any(valid_mask):
        return np.zeros((2, out_len), dtype=np.float32)
    n_valid = int(np.argmax(~valid_mask)) if not np.all(valid_mask) else out_len

    fc_scale = 0.90
    max_ratio = float(np.max(ratios[:n_valid]))
    min_fc = min(1.0, fc_scale / max(1.0, max_ratio))
    eff_half = math.ceil(_SINC_HALF_WIDTH / max(min_fc, 0.25))

    padded = np.ascontiguousarray(
        np.pad(
            stereo.astype(np.float64, copy=False),
            ((0, 0), (eff_half, eff_half)),
            mode="edge",
        ),
        dtype=np.float64,
    )
    sinc_lut = _get_kaiser_sinc_lut()
    pos_v = np.ascontiguousarray(pos[:n_valid], dtype=np.float64)
    ratios_v = np.ascontiguousarray(ratios[:n_valid], dtype=np.float64)

    kernel = _get_jit_kernel(_kaiser_sinc_pitch_bend_kernel)
    if kernel is _kaiser_sinc_pitch_bend_kernel:
        return _kaiser_sinc_pitch_bend_numpy(
            padded, pos_v, ratios_v, eff_half, sinc_lut, fc_scale
        )
    return np.asarray(
        kernel(
            padded,
            pos_v,
            ratios_v,
            int(eff_half),
            sinc_lut,
            float(fc_scale),
            float(_SINC_OVERSAMPLE),
            int(_SINC_LUT_MAX),
        ),
        dtype=np.float32,
    )


def _kaiser_sinc_grain_kernel(
    padded_cf: np.ndarray,
    pad_len: int,
    src_start: float,
    eff_len: int,
    pitch_ratio: float,
    eff_half: int,
    fc: float,
    sinc_lut: np.ndarray,
    sinc_oversample: float,
    sinc_lut_max: int,
) -> np.ndarray:
    """32-tap Kaiser-windowed sinc LUT grain resampler (lazily Numba-compiled)."""
    out = np.empty((2, eff_len), dtype=np.float32)
    buf_len = padded_cf.shape[1]
    t_start = -eff_half + 1
    t_end = eff_half + 1
    for i in range(eff_len):
        p = src_start + i * pitch_ratio
        idx0 = math.floor(p)
        acc_l = 0.0
        acc_r = 0.0
        w_sum = 0.0
        for off in range(t_start, t_end):
            dt = abs(p - (idx0 + off)) * fc
            scaled = dt * sinc_oversample
            if scaled < sinc_lut_max:
                li = int(scaled)
                lf = scaled - li
                w = (sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li])) * fc
                ti = idx0 + off + pad_len
                if ti < 0:
                    ti = 0
                elif ti >= buf_len:
                    ti = buf_len - 1
                acc_l += float(padded_cf[0, ti]) * w
                acc_r += float(padded_cf[1, ti]) * w
                w_sum += w
        if abs(w_sum) > 1e-12:
            inv_w = 1.0 / w_sum
            out[0, i] = np.float32(acc_l * inv_w)
            out[1, i] = np.float32(acc_r * inv_w)
        else:
            out[0, i] = np.float32(acc_l)
            out[1, i] = np.float32(acc_r)
    return out


def _kaiser_sinc_grain_numpy(
    padded_cf: np.ndarray,
    pad_len: int,
    src_start: float,
    eff_len: int,
    pitch_ratio: float,
    eff_half: int,
    fc: float,
    sinc_lut: np.ndarray,
) -> np.ndarray:
    """Vectorized pure-NumPy fallback for 32-tap Kaiser-sinc grain resampling."""
    buf_len = padded_cf.shape[1]
    p = src_start + np.arange(eff_len, dtype=np.float64) * pitch_ratio
    idx0 = np.floor(p).astype(np.int64)
    offsets = np.arange(-eff_half + 1, eff_half + 1, dtype=np.int64)
    tap_idx = np.clip(
        idx0[:, np.newaxis] + offsets[np.newaxis, :] + pad_len, 0, buf_len - 1
    )
    dt = np.abs(p[:, np.newaxis] - (idx0[:, np.newaxis] + offsets[np.newaxis, :])) * fc
    scaled = dt * float(_SINC_OVERSAMPLE)
    li = np.minimum(scaled.astype(np.int64), _SINC_LUT_MAX)
    lf = scaled - li
    in_range = scaled < _SINC_LUT_MAX
    weights = (
        np.where(in_range, sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li]), 0.0)
        * fc
    )
    w_sum = np.sum(weights, axis=1, keepdims=True)
    weights = np.where(np.abs(w_sum) > 1e-12, weights / w_sum, weights)
    out = np.empty((2, eff_len), dtype=np.float32)
    out[0] = np.sum(padded_cf[0, tap_idx] * weights, axis=1).astype(np.float32)
    out[1] = np.sum(padded_cf[1, tap_idx] * weights, axis=1).astype(np.float32)
    return out


def resample_grain_kaiser_sinc(
    padded_cf: np.ndarray,
    pad_len: int,
    src_len: int,
    src_start: float,
    eff_len: int,
    pitch_ratio: float,
) -> np.ndarray:
    """Resample a stereo grain from ``padded_cf`` ``(2, src_len + 2*pad_len)`` via 32-tap Kaiser-sinc LUT."""
    if eff_len <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    # Unity-pitch fast path: direct copy only on exact integer offsets;
    # fractional offsets use the 32-tap Kaiser-sinc LUT with fc=1.0.
    if abs(pitch_ratio - 1.0) < 1e-6:
        i0 = math.floor(src_start)
        frac = src_start - i0
        s0 = max(0, min(padded_cf.shape[1] - 1, i0 + pad_len))
        s1 = min(padded_cf.shape[1], s0 + eff_len)
        take = s1 - s0
        if abs(frac) < 1e-6 and take == eff_len:
            return padded_cf[:, s0:s1].astype(np.float32, copy=True)
        fc = 1.0
    else:
        fc_scale = 0.84
        fc = min(1.0, fc_scale / max(1.0, float(pitch_ratio)))
    eff_half = math.ceil(_SINC_HALF_WIDTH / max(fc, 0.25))
    sinc_lut = _get_kaiser_sinc_lut()
    _ = src_len  # retained for signature clarity

    kernel = _get_jit_kernel(_kaiser_sinc_grain_kernel)
    if kernel is _kaiser_sinc_grain_kernel:
        return _kaiser_sinc_grain_numpy(
            padded_cf,
            int(pad_len),
            float(src_start),
            int(eff_len),
            float(pitch_ratio),
            int(eff_half),
            float(fc),
            sinc_lut,
        )
    return np.asarray(
        kernel(
            padded_cf,
            int(pad_len),
            float(src_start),
            int(eff_len),
            float(pitch_ratio),
            int(eff_half),
            float(fc),
            sinc_lut,
            float(_SINC_OVERSAMPLE),
            int(_SINC_LUT_MAX),
        ),
        dtype=np.float32,
    )


def _rbj_lowpass_sos(
    cutoff_hz: float,
    q: float = 0.707,
    *,
    fc_min: float = 25.0,
    q_min: float = 0.5,
    q_max: float = 14.0,
) -> np.ndarray:
    """Build a 2-pole RBJ low-pass SOS matrix with clamped cutoff and Q."""
    from vibewhl.core._biquad import coeffs_to_sos, rbj_biquad_coeffs

    return coeffs_to_sos(
        rbj_biquad_coeffs(
            "lowpass",
            cutoff_hz,
            q=q,
            fc_min=fc_min,
            q_min=q_min,
            q_max=q_max,
        )
    )


def adsr_envelope(
    total_samples: int,
    gate_samples: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float | None = None,
    release_samples: int | None = None,
    decay_curve: Literal["linear", "exp"] = "linear",
    release_curve: Literal["power", "exp"] = "power",
    min_attack_s: float = 0.0,
    min_decay_s: float = 0.0,
    min_release_s: float = 0.0,
    min_decay_samples: int = 1,
) -> np.ndarray:
    """Compute a click-free float32 ADSR amplitude envelope of length ``total_samples``."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    env = np.zeros(total_samples, dtype=np.float32)
    att_n = max(1, round(max(min_attack_s, attack_s) * SAMPLE_RATE))
    dec_n = max(min_decay_samples, round(max(min_decay_s, decay_s) * SAMPLE_RATE))
    sus = float(np.clip(sustain, 0.0, 1.0))

    gate_end = min(total_samples, max(0, gate_samples))
    a_end = min(gate_end, att_n)
    if a_end > 0:
        env[:a_end] = np.linspace(0.0, 1.0, a_end, dtype=np.float32)

    d_end = min(gate_end, a_end + dec_n)
    if d_end > a_end:
        if decay_curve == "exp":
            t = np.linspace(0.0, 1.0, d_end - a_end, dtype=np.float32)
            exp_norm = (1.0 - np.exp(-4.0 * t)) / np.float32(1.0 - math.exp(-4.0))
            env[a_end:d_end] = 1.0 - (1.0 - sus) * exp_norm
        else:
            env[a_end:d_end] = np.linspace(1.0, sus, d_end - a_end, dtype=np.float32)

    if gate_end > d_end:
        env[d_end:gate_end] = sus

    if release_samples is not None:
        rel_n = max(0, int(release_samples))
    else:
        rel_n = max(1, round(max(min_release_s, release_s or 0.0) * SAMPLE_RATE))

    rel_start_val = (
        float(env[gate_end - 1])
        if gate_end > 0
        else (sus if release_samples is not None else 0.0)
    )
    r_end = min(total_samples, gate_end + rel_n)
    if r_end > gate_end and rel_start_val > 0.0:
        seg_n = r_end - gate_end
        if release_curve == "exp":
            if rel_start_val > 1e-6:
                t = np.linspace(0.0, 1.0, seg_n, dtype=np.float32)
                exp_tail = math.exp(-5.0)
                rel_norm = (np.exp(-5.0 * t) - np.float32(exp_tail)) / np.float32(
                    1.0 - exp_tail
                )
                env[gate_end:r_end] = rel_start_val * rel_norm.astype(np.float32)
        else:
            lin = np.linspace(1.0, 0.0, seg_n, dtype=np.float32)
            env[gate_end:r_end] = rel_start_val * (lin * np.sqrt(lin))
    return env


def feedback_comb_1d(
    x: np.ndarray,
    delay_samples: int,
    feedback: float,
    feedforward: float = 0.0,
) -> np.ndarray:
    """Vectorized O(N) feedback/feedforward comb filter: y[n] = x[n] + ff*x[n-D] + fb*y[n-D]."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    d = max(1, int(delay_samples))
    fb = float(np.clip(feedback, -0.95, 0.95))
    ff = float(np.clip(feedforward, -1.0, 1.0))

    if d <= 8:
        from scipy.signal import lfilter

        b = np.zeros(d + 1, dtype=np.float64)
        a = np.zeros(d + 1, dtype=np.float64)
        b[0] = 1.0
        b[d] = ff
        a[0] = 1.0
        a[d] = -fb
        y = lfilter(b, a, arr)
        return flush_subnormals(y).astype(np.float32)

    y = arr.copy()
    if ff != 0.0 and d < n:
        y[d:] += ff * arr[:-d]
    if fb != 0.0 and d < n:
        for k in range(d, n, d):
            end = min(k + d, n)
            m = end - k
            y[k:end] += fb * y[k - d : k - d + m]
    return flush_subnormals(y).astype(np.float32)


def _schroeder_allpass_1d_kernel(
    arr: np.ndarray,
    d: int,
    g: float,
) -> np.ndarray:
    n = arr.shape[0]
    y = np.empty(n, dtype=np.float32)
    neg_g = -g
    limit = min(n, d)
    for i in range(limit):
        val = neg_g * arr[i]
        if abs(val) < 1e-30:
            val = 0.0
        y[i] = val
    for i in range(d, n):
        val = neg_g * arr[i] + arr[i - d] + g * float(y[i - d])
        if abs(val) < 1e-30:
            val = 0.0
        y[i] = val
    return y


def schroeder_allpass_1d(
    x: np.ndarray,
    delay_samples: int,
    gain: float,
) -> np.ndarray:
    """Vectorized O(N) Schroeder allpass filter: y[n] = -g*x[n] + x[n-D] + g*y[n-D]."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    d = max(1, int(delay_samples))
    g = float(np.clip(gain, -0.95, 0.95))

    kernel = _get_jit_kernel(_schroeder_allpass_1d_kernel)
    if kernel is not _schroeder_allpass_1d_kernel:
        return np.asarray(kernel(arr, d, g), dtype=np.float32)

    if d <= 8:
        from scipy.signal import lfilter

        b = np.zeros(d + 1, dtype=np.float64)
        a = np.zeros(d + 1, dtype=np.float64)
        b[0] = -g
        b[d] = 1.0
        a[0] = 1.0
        a[d] = -g
        y = lfilter(b, a, arr)
        return flush_subnormals(y).astype(np.float32)

    y = -g * arr
    if d < n:
        y[d:] += arr[:-d]
        if g != 0.0:
            for k in range(d, n, d):
                end = min(k + d, n)
                m = end - k
                y[k:end] += g * y[k - d : k - d + m]
    return flush_subnormals(y).astype(np.float32)


def _damped_fdn_comb_1d_kernel(
    arr: np.ndarray,
    d: int,
    g: float,
    a: float,
) -> np.ndarray:
    n = arr.shape[0]
    y = np.empty(n, dtype=np.float64)
    one_minus_a = 1.0 - a
    lp_state = 0.0
    limit = min(n, d)
    for i in range(limit):
        yi = arr[i]
        if abs(yi) < 1e-30:
            yi = 0.0
        y[i] = yi
    for i in range(d, n):
        lp_state = one_minus_a * y[i - d] + a * lp_state
        if abs(lp_state) < 1e-30:
            lp_state = 0.0
        yi = arr[i] + g * lp_state
        if abs(yi) < 1e-30:
            yi = 0.0
        y[i] = yi
    return y


def damped_fdn_comb_1d(
    x: np.ndarray,
    delay_samples: int,
    feedback: float,
    damp_a: float,
) -> np.ndarray:
    """Vectorized O(N) 1-pole damped FDN comb: (1 - a*z^-1)y = (1 - a*z^-1)x + g*(1-a)*z^-D*y."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    d = max(1, int(delay_samples))
    g = float(np.clip(feedback, 0.0, 0.9999))
    a = float(np.clip(damp_a, 0.0, 0.999999))

    if n <= d or g == 0.0:
        return flush_subnormals(arr.copy())

    kernel = _get_jit_kernel(_damped_fdn_comb_1d_kernel)
    if kernel is not _damped_fdn_comb_1d_kernel:
        return np.asarray(kernel(arr, d, g, a), dtype=np.float64)

    from scipy.signal import lfilter

    if d <= 8:
        a_poly = np.zeros(d + 2, dtype=np.float64)
        a_poly[0] = 1.0
        a_poly[1] = -a
        a_poly[d] -= g * (1.0 - a)
        b_poly = np.array([1.0, -a], dtype=np.float64)
        return flush_subnormals(lfilter(b_poly, a_poly, arr))

    y = arr.copy()

    b_lp = np.array([1.0 - a], dtype=np.float64)
    a_lp = np.array([1.0, -a], dtype=np.float64)
    zi = np.zeros(1, dtype=np.float64)
    lp_prev, zi = lfilter(b_lp, a_lp, y[:d], zi=zi)

    for k in range(d, n, d):
        end = min(k + d, n)
        m = end - k
        y[k:end] += g * lp_prev[:m]
        if end < n:
            lp_prev, zi = lfilter(b_lp, a_lp, y[k:end], zi=zi)
    return flush_subnormals(y)


def _hann_window_f32(fft: int, *, periodic: bool = False) -> np.ndarray:
    """Return a float32 Hann window (periodic when ``periodic=True``, symmetric otherwise)."""
    if periodic:
        return (
            0.5
            - 0.5
            * np.cos(
                2.0 * np.pi * np.arange(fft, dtype=np.float64) / float(max(1, fft))
            )
        ).astype(np.float32)
    return np.hanning(fft).astype(np.float32)


def stft_f32(
    x: np.ndarray,
    n_fft: int = 1024,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    zero_pad: int = 1,
    scipy_scaling: bool = False,
    clamp_fft: bool = False,
) -> tuple[np.ndarray, int]:
    """Chunked float32/complex64 multi-channel STFT ``(C, n_frames, n_bins)`` with Hann window.

    Supports arbitrary ``(C, N)`` float32 arrays (1-D ``(N,)`` is promoted to ``(1, N)``).
    When ``zero_pad > 1`` (e.g. ``zero_pad=2``), each Hann-windowed frame of length
    ``fft`` is zero-padded to ``nfft = fft * zero_pad`` prior to ``rfft``.
    When ``scipy_scaling=True``, uses a periodic Hann window scaled by ``1 / sum(win)``
    and right-pads the final frame to match ``scipy.signal.stft(..., window="hann",
    boundary="zeros", padded=True)`` magnitude conventions.
    """
    from scipy import fft as sp_fft

    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ParameterValidationError(
            f"stft_f32 expects a 1-D or 2-D (C, N) array, got {arr.ndim}-D"
        )
    n_ch, n = arr.shape
    if clamp_fft:
        fft = min(int(n_fft), max(64, 1 << int(math.log2(max(64, n)))))
        h = min(int(hop), max(16, fft // 4))
    else:
        fft = max(2, int(n_fft))
        h = max(1, min(int(hop), fft))
    zp = max(1, int(zero_pad))
    nfft = fft * zp
    pad = fft // 2
    padded = np.pad(arr, ((0, 0), (pad, pad)))
    if scipy_scaling:
        n_frames = max(1, 1 + (padded.shape[1] - fft + h - 1) // h)
    else:
        n_frames = max(1, 1 + (padded.shape[1] - fft) // h)
    need = (n_frames - 1) * h + fft
    if padded.shape[1] < need:
        padded = np.pad(padded, ((0, 0), (0, need - padded.shape[1])))
    win = _hann_window_f32(fft, periodic=scipy_scaling)
    if scipy_scaling:
        win_sum = float(np.sum(win, dtype=np.float64))
        if win_sum > 0.0:
            win = (win * np.float32(1.0 / win_sum)).astype(np.float32)
    n_bins = nfft // 2 + 1
    spec = np.empty((n_ch, n_frames, n_bins), dtype=np.complex64)
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, fft, axis=1)[
        :, ::h, :
    ]
    step = max(1, int(chunk_frames))
    win_buf = np.empty((n_ch, min(step, n_frames), fft), dtype=np.float32)
    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        m_chunk = end - start
        buf_slice = win_buf[:, :m_chunk, :]
        np.multiply(frames_view[:, start:end, :], win, out=buf_slice)
        spec[:, start:end, :] = sp_fft.rfft(
            buf_slice, n=nfft, axis=-1, overwrite_x=True
        )
    return spec, fft


def istft_f32(
    spec: np.ndarray,
    n_samples: int,
    fft: int,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    scipy_scaling: bool = False,
    clamp_hop: bool = False,
) -> np.ndarray:
    """Chunked float32/complex64 multi-channel ISTFT reconstruction ``(C, n_samples)`` via COLA.

    Supports arbitrary ``(C, n_frames, n_bins)`` complex spectra (2-D ``(n_frames, n_bins)``
    is treated as ``(1, n_frames, n_bins)``). Automatically handles zero-padded spectra
    produced by ``stft_f32(..., zero_pad=2)``.
    """
    from scipy import fft as sp_fft

    spec_c64 = np.asarray(spec, dtype=np.complex64)
    if spec_c64.ndim == 2:
        spec_c64 = spec_c64[np.newaxis, :, :]
    elif spec_c64.ndim != 3:
        raise ParameterValidationError(
            f"istft_f32 expects a 2-D or 3-D (C, n_frames, n_bins) array, got {spec_c64.ndim}-D"
        )
    n_ch, n_frames, n_bins = spec_c64.shape
    fft_i = max(2, int(fft))
    nfft = max(fft_i, (n_bins - 1) * 2)
    h = (
        min(int(hop), max(16, fft_i // 4))
        if clamp_hop
        else max(1, min(int(hop), fft_i))
    )
    pad = fft_i // 2
    total = (n_frames - 1) * h + fft_i
    win = _hann_window_f32(fft_i, periodic=scipy_scaling)
    win2 = win * win
    if scipy_scaling:
        win_sum = float(np.sum(win, dtype=np.float64))
        synth_win = (win * np.float32(win_sum)).astype(np.float32)
    else:
        synth_win = win
    out = np.zeros((n_ch, total), dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)

    step = max(1, int(chunk_frames))
    chunk_in = np.empty((n_ch, min(step, max(1, n_frames)), n_bins), dtype=np.complex64)
    if fft_i % h == 0:
        n_phases = fft_i // h
        for p in range(n_phases):
            cnt = (n_frames - p + n_phases - 1) // n_phases
            if cnt > 0:
                s0 = p * h
                norm_view = norm[s0 : s0 + cnt * fft_i].reshape(cnt, fft_i)
                norm_view += win2
        for start in range(0, n_frames, step):
            end = min(start + step, n_frames)
            m_chunk = end - start
            in_slice = chunk_in[:, :m_chunk, :]
            np.copyto(in_slice, spec_c64[:, start:end, :])
            frames = sp_fft.irfft(in_slice, n=nfft, axis=-1, overwrite_x=True)[
                :, :, :fft_i
            ]
            frames *= synth_win
            for p in range(min(n_phases, m_chunk)):
                sub = frames[:, p::n_phases, :]
                cnt = sub.shape[1]
                s0 = (start + p) * h
                out_view = out[:, s0 : s0 + cnt * fft_i].reshape(n_ch, cnt, fft_i)
                out_view += sub
    else:
        for start in range(0, n_frames, step):
            end = min(start + step, n_frames)
            m_chunk = end - start
            in_slice = chunk_in[:, :m_chunk, :]
            np.copyto(in_slice, spec_c64[:, start:end, :])
            frames = sp_fft.irfft(in_slice, n=nfft, axis=-1, overwrite_x=True)[
                :, :, :fft_i
            ]
            frames *= synth_win
            for j in range(m_chunk):
                s = (start + j) * h
                out[:, s : s + fft_i] += frames[:, j, :]
                norm[s : s + fft_i] += win2

    np.maximum(norm, np.float32(1e-8), out=norm)
    out /= norm[np.newaxis, :]
    cropped = out[:, pad : pad + n_samples]
    if cropped.shape[1] < n_samples:
        cropped = np.pad(cropped, ((0, 0), (0, n_samples - cropped.shape[1])))
    return np.ascontiguousarray(cropped, dtype=np.float32)


def stft_stereo_f32(
    x: np.ndarray,
    n_fft: int = 1024,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    zero_pad: int = 1,
    scipy_scaling: bool = False,
) -> tuple[np.ndarray, int]:
    """Chunked float32/complex64 stereo STFT ``(2, n_frames, n_bins)`` with Hann window.

    When ``zero_pad > 1`` (e.g. ``zero_pad=2``), each Hann-windowed frame of length
    ``fft`` is zero-padded to ``nfft = fft * zero_pad`` prior to ``rfft`` so linear
    spectral filtering avoids circular-convolution wrap-around. Returns ``(spec, fft)``
    where ``fft`` is the analysis/synthesis window length.
    """
    return stft_f32(
        x,
        n_fft=n_fft,
        hop=hop,
        chunk_frames=chunk_frames,
        zero_pad=zero_pad,
        scipy_scaling=scipy_scaling,
        clamp_fft=True,
    )


def istft_stereo_f32(
    spec: np.ndarray,
    n_samples: int,
    fft: int,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    scipy_scaling: bool = False,
) -> np.ndarray:
    """Chunked float32/complex64 stereo ISTFT reconstruction ``(2, n_samples)`` via COLA.

    Automatically handles zero-padded spectra produced by ``stft_stereo_f32(..., zero_pad=2)``
    by running ``irfft`` at ``nfft = max(fft, (spec.shape[-1] - 1) * 2)`` and windowing
    the valid ``[:fft]`` support before COLA overlap-add.
    """
    return istft_f32(
        spec,
        n_samples=n_samples,
        fft=fft,
        hop=hop,
        chunk_frames=chunk_frames,
        scipy_scaling=scipy_scaling,
        clamp_hop=True,
    )


def stft_stereo_zp_f32(
    x: np.ndarray,
    n_fft: int = 1024,
    hop: int | None = None,
    *,
    chunk_frames: int = 256,
) -> tuple[np.ndarray, int, int]:
    """2x zero-padded linear-convolution stereo STFT in native float32/complex64."""
    win_len = max(int(n_fft), 64)
    hop_len = max(1, win_len // 4) if hop is None else max(1, int(hop))
    spec, fft_win = stft_stereo_f32(
        x,
        n_fft=win_len,
        hop=hop_len,
        chunk_frames=chunk_frames,
        zero_pad=2,
    )
    return spec, fft_win, hop_len


def istft_stereo_zp_f32(
    spec: np.ndarray,
    n_samples: int,
    win_len: int,
    hop_len: int,
    *,
    chunk_frames: int = 256,
) -> np.ndarray:
    """Inverse 2x zero-padded stereo ISTFT matching :func:`stft_stereo_zp_f32`."""
    return istft_stereo_f32(
        spec,
        n_samples=n_samples,
        fft=win_len,
        hop=hop_len,
        chunk_frames=chunk_frames,
    )


def stft_peak_mag_f32(
    x: np.ndarray,
    n_fft: int = 1024,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    zero_pad: int = 1,
    scipy_scaling: bool = False,
    clamp_fft: bool = True,
) -> float:
    """Compute global peak STFT magnitude in bounded float32/complex64 chunks."""
    from scipy import fft as sp_fft

    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ParameterValidationError(
            f"stft_peak_mag_f32 expects a 1-D or 2-D (C, N) array, got {arr.ndim}-D"
        )
    n_ch, n = arr.shape
    if n == 0:
        return 0.0
    if clamp_fft:
        fft = min(int(n_fft), max(64, 1 << int(math.log2(max(64, n)))))
        h = min(int(hop), max(16, fft // 4))
    else:
        fft = max(2, int(n_fft))
        h = max(1, min(int(hop), fft))
    zp = max(1, int(zero_pad))
    nfft = fft * zp
    pad = fft // 2
    padded = np.pad(arr, ((0, 0), (pad, pad)))
    if scipy_scaling:
        n_frames = max(1, 1 + (padded.shape[1] - fft + h - 1) // h)
    else:
        n_frames = max(1, 1 + (padded.shape[1] - fft) // h)
    need = (n_frames - 1) * h + fft
    if padded.shape[1] < need:
        padded = np.pad(padded, ((0, 0), (0, need - padded.shape[1])))
    win = _hann_window_f32(fft, periodic=scipy_scaling)
    if scipy_scaling:
        win_sum = float(np.sum(win, dtype=np.float64))
        if win_sum > 0.0:
            win = (win * np.float32(1.0 / win_sum)).astype(np.float32)
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, fft, axis=1)[
        :, ::h, :
    ]
    step = max(1, int(chunk_frames))
    win_buf = np.empty((n_ch, min(step, n_frames), fft), dtype=np.float32)
    peak = 0.0
    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        m_chunk = end - start
        buf_slice = win_buf[:, :m_chunk, :]
        np.multiply(frames_view[:, start:end, :], win, out=buf_slice)
        spec_chunk = sp_fft.rfft(buf_slice, n=nfft, axis=-1, overwrite_x=True)
        c_max = float(np.max(np.abs(spec_chunk)))
        peak = max(peak, c_max)
    return peak


def process_stft_chunks_f32(
    x: np.ndarray,
    chunk_fn: Callable[[np.ndarray, int, int, int, int], np.ndarray],
    n_fft: int = 1024,
    hop: int = 256,
    *,
    chunk_frames: int = 256,
    zero_pad: int = 1,
    scipy_scaling: bool = False,
    clamp_fft: bool = True,
    clamp_hop: bool = True,
) -> np.ndarray:
    """Streaming bounded-memory float32/complex64 STFT -> ``chunk_fn`` -> COLA ISTFT.

    Processes ``chunk_frames`` frames at a time while maintaining continuous overlap-add
    framing and COLA normalization across the full signal, eliminating block-boundary
    seams and keeping peak spectral memory bounded regardless of buffer duration.

    ``chunk_fn(spec_chunk, start_frame, n_frames, fft, hop)`` receives a contiguous
    ``(C, m_chunk, n_bins)`` ``complex64`` slice and may mutate and return it in place.
    """
    from scipy import fft as sp_fft

    arr = np.asarray(x, dtype=np.float32)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ParameterValidationError(
            f"process_stft_chunks_f32 expects a 1-D or 2-D (C, N) array, got {arr.ndim}-D"
        )
    n_ch, n = arr.shape
    if n == 0:
        return np.zeros((0,) if was_1d else (n_ch, 0), dtype=np.float32)
    if clamp_fft:
        fft = min(int(n_fft), max(64, 1 << int(math.log2(max(64, n)))))
    else:
        fft = max(2, int(n_fft))
    if clamp_hop:
        h = min(int(hop), max(16, fft // 4))
    else:
        h = max(1, min(int(hop), fft))
    zp = max(1, int(zero_pad))
    nfft = fft * zp
    pad = fft // 2
    padded = np.pad(arr, ((0, 0), (pad, pad)))
    if scipy_scaling:
        n_frames = max(1, 1 + (padded.shape[1] - fft + h - 1) // h)
    else:
        n_frames = max(1, 1 + (padded.shape[1] - fft) // h)
    total = (n_frames - 1) * h + fft
    if padded.shape[1] < total:
        padded = np.pad(padded, ((0, 0), (0, total - padded.shape[1])))

    win = _hann_window_f32(fft, periodic=scipy_scaling)
    win2 = win * win
    if scipy_scaling:
        win_sum = float(np.sum(win, dtype=np.float64))
        if win_sum > 0.0:
            an_win = (win * np.float32(1.0 / win_sum)).astype(np.float32)
            synth_win = (win * np.float32(win_sum)).astype(np.float32)
        else:
            an_win = win
            synth_win = win
    else:
        an_win = win
        synth_win = win

    out = np.zeros((n_ch, total), dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, fft, axis=1)[
        :, ::h, :
    ]
    step = max(1, int(chunk_frames))
    win_buf = np.empty((n_ch, min(step, n_frames), fft), dtype=np.float32)

    even_phases = fft % h == 0
    if even_phases:
        n_phases = fft // h
        for p in range(n_phases):
            cnt = (n_frames - p + n_phases - 1) // n_phases
            if cnt > 0:
                s0 = p * h
                norm_view = norm[s0 : s0 + cnt * fft].reshape(cnt, fft)
                norm_view += win2

    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        m_chunk = end - start
        buf_slice = win_buf[:, :m_chunk, :]
        np.multiply(frames_view[:, start:end, :], an_win, out=buf_slice)
        spec_chunk = np.asarray(
            sp_fft.rfft(buf_slice, n=nfft, axis=-1, overwrite_x=True),
            dtype=np.complex64,
        )
        spec_out = np.asarray(
            chunk_fn(spec_chunk, start, n_frames, fft, h),
            dtype=np.complex64,
        )
        frames = sp_fft.irfft(spec_out, n=nfft, axis=-1, overwrite_x=True)[:, :, :fft]
        frames *= synth_win
        if even_phases:
            n_phases = fft // h
            for p in range(min(n_phases, m_chunk)):
                sub = frames[:, p::n_phases, :]
                cnt = sub.shape[1]
                s0 = (start + p) * h
                out_view = out[:, s0 : s0 + cnt * fft].reshape(n_ch, cnt, fft)
                out_view += sub
        else:
            for j in range(m_chunk):
                s = (start + j) * h
                out[:, s : s + fft] += frames[:, j, :]
                norm[s : s + fft] += win2

    del frames_view, padded, win_buf
    np.maximum(norm, np.float32(1e-8), out=norm)
    out /= norm[np.newaxis, :]
    del norm
    cropped = out[:, pad : pad + n]
    if cropped.shape[1] < n:
        cropped = np.pad(cropped, ((0, 0), (0, n - cropped.shape[1])))
    res = np.ascontiguousarray(cropped, dtype=np.float32)
    return res[0] if was_1d else res


def cepstral_lifter_f32(
    log_mag: np.ndarray,
    lifter: np.ndarray,
    *,
    n: int | None = None,
    chunk_frames: int = 256,
) -> np.ndarray:
    """Chunked native-float32 real-cepstrum liftering via ``scipy.fft.irfft`` / ``rfft``."""
    from scipy import fft as sp_fft

    arr = np.asarray(log_mag, dtype=np.float32)
    if arr.size == 0:
        return np.empty_like(arr, dtype=np.float32)
    lifter_f32 = np.asarray(lifter, dtype=np.float32)
    n_fft = int(n) if n is not None else (arr.shape[-1] - 1) * 2
    if arr.ndim == 1 or arr.shape[-2] <= chunk_frames:
        ceps = sp_fft.irfft(arr, n=n_fft, axis=-1)
        ceps *= lifter_f32
        return np.asarray(
            sp_fft.rfft(ceps, n=n_fft, axis=-1, overwrite_x=True).real,
            dtype=np.float32,
        )

    out = np.empty_like(arr, dtype=np.float32)
    n_frames = arr.shape[-2]
    step = max(1, int(chunk_frames))
    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        ceps = sp_fft.irfft(arr[..., start:end, :], n=n_fft, axis=-1)
        ceps *= lifter_f32
        out[..., start:end, :] = sp_fft.rfft(
            ceps, n=n_fft, axis=-1, overwrite_x=True
        ).real
    return out


def condition_stft_mask(
    mask: np.ndarray,
    *,
    max_ir_half_len: int | None = None,
    n_fft: int | None = None,
) -> np.ndarray:
    """Time-limit a frequency-domain STFT mask ``(..., n_bins)`` to prevent circular wrap-around.

    Transforms ``mask`` into the time domain via ``irfft``, applies a symmetric raised-cosine
    taper truncating the impulse response to ``|n| <= max_ir_half_len`` (default ``nfft // 4``),
    and transforms back via ``rfft``. Supports both real and complex Hermitian masks.
    Operates in bounded frame chunks in ``float32``/``complex64`` to avoid full-track
    ``float64`` memory spikes.
    """
    from scipy import fft as sp_fft

    is_complex = np.iscomplexobj(mask)
    arr = np.asarray(mask, dtype=np.complex64 if is_complex else np.float32)
    n_bins = arr.shape[-1]
    if n_bins <= 2:
        return arr.copy()
    nfft = int(n_fft) if n_fft is not None else (n_bins - 1) * 2
    half = (
        max(4, min(nfft // 2 - 1, int(max_ir_half_len)))
        if max_ir_half_len is not None
        else max(4, nfft // 4)
    )
    win = np.zeros(nfft, dtype=np.float32)
    win[0] = 1.0
    if half > 1:
        k = np.arange(1, half, dtype=np.float64)
        taper = (0.5 * (1.0 + np.cos(math.pi * k / float(half)))).astype(np.float32)
        win[1:half] = taper
        win[nfft - half + 1 :] = taper[::-1]

    out_dtype = np.complex64 if is_complex else np.float32
    if arr.ndim == 1:
        ir = sp_fft.irfft(arr, n=nfft, axis=-1)
        ir *= win
        cond = sp_fft.rfft(ir, n=nfft, axis=-1, overwrite_x=True)
        return (
            cond.astype(out_dtype, copy=False)
            if is_complex
            else cond.real.astype(np.float32, copy=False)
        )

    # Chunk along the frame axis (axis -2) so peak RAM stays bounded on long clips
    n_frames = arr.shape[-2]
    step = 256
    out = np.empty(arr.shape[:-1] + (nfft // 2 + 1,), dtype=out_dtype)
    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        ir = sp_fft.irfft(arr[..., start:end, :], n=nfft, axis=-1)
        ir *= win
        cond = sp_fft.rfft(ir, n=nfft, axis=-1, overwrite_x=True)
        if is_complex:
            out[..., start:end, :] = cond
        else:
            out[..., start:end, :] = cond.real
    return out


def _smooth_stft_gain_axis0_f32_kernel(
    arr: np.ndarray,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    """Zero-transpose contiguous float32 asymmetric 1-pole smoother along axis 0."""
    n_frames = arr.shape[0]
    n_bins = arr.shape[1]
    out = np.empty((n_frames, n_bins), dtype=np.float32)
    if n_frames == 0:
        return out
    for b in range(n_bins):
        out[0, b] = arr[0, b]
    a_att_f = np.float32(a_att)
    b_att_f = np.float32(1.0 - a_att)
    a_rel_f = np.float32(a_rel)
    b_rel_f = np.float32(1.0 - a_rel)
    for t in range(1, n_frames):
        for b in range(n_bins):
            prev = out[t - 1, b]
            curr = arr[t, b]
            # curr > prev -> release (increasing gain); curr <= prev -> attack (decreasing gain)
            if curr > prev:
                out[t, b] = a_rel_f * prev + b_rel_f * curr
            else:
                out[t, b] = a_att_f * prev + b_att_f * curr
    return out


def _smooth_stft_gain_axis0_stateful_f32_kernel(
    arr: np.ndarray,
    state: np.ndarray,
    initialized: bool,
    a_att: float,
    a_rel: float,
) -> None:
    """In-place contiguous float32 asymmetric 1-pole smoother along axis 0 with state carry."""
    n_frames = arr.shape[0]
    n_bins = arr.shape[1]
    if n_frames == 0:
        return
    a_att_f = np.float32(a_att)
    b_att_f = np.float32(1.0 - a_att)
    a_rel_f = np.float32(a_rel)
    b_rel_f = np.float32(1.0 - a_rel)
    start_t = 0
    if not initialized:
        for b in range(n_bins):
            state[b] = arr[0, b]
        start_t = 1
    for t in range(start_t, n_frames):
        for b in range(n_bins):
            prev = state[b]
            curr = arr[t, b]
            if curr > prev:
                val = a_rel_f * prev + b_rel_f * curr
            else:
                val = a_att_f * prev + b_att_f * curr
            arr[t, b] = val
            state[b] = val


def smooth_stft_gain_inplace(
    gain: np.ndarray,
    state: np.ndarray | None,
    *,
    attack_ms: float = 5.0,
    release_ms: float = 40.0,
    hop: int = 256,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """In-place stateful per-bin asymmetric temporal attack/release smoother across chunks.

    Mutates ``gain`` (2-D ``(n_frames, n_bins)`` or 3-D ``(C, n_frames, n_bins)`` float32)
    in place and returns ``(gain, next_state)`` where ``next_state`` has shape ``(n_bins,)``
    or ``(C, n_bins)`` for seamless state carry across STFT chunks.
    """
    arr = np.ascontiguousarray(gain, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ParameterValidationError(
            f"smooth_stft_gain_inplace expects 2-D or 3-D array, got {arr.ndim}-D"
        )
    initialized = state is not None
    if state is None:
        state_arr = np.zeros(
            (arr.shape[-1],) if arr.ndim == 2 else (arr.shape[0], arr.shape[-1]),
            dtype=np.float32,
        )
    else:
        state_arr = np.ascontiguousarray(state, dtype=np.float32)
    if arr.shape[-2] == 0:
        return arr, state_arr
    frame_sr = float(sample_rate) / float(max(1, int(hop)))
    a_att = math.exp(-1.0 / max(1e-3, (max(0.0, float(attack_ms)) * 0.001) * frame_sr))
    a_rel = math.exp(-1.0 / max(1e-3, (max(0.0, float(release_ms)) * 0.001) * frame_sr))
    kernel = _get_jit_kernel(_smooth_stft_gain_axis0_stateful_f32_kernel)
    if arr.ndim == 2:
        kernel(arr, state_arr, initialized, a_att, a_rel)
        return arr, state_arr
    for ch in range(arr.shape[0]):
        kernel(arr[ch], state_arr[ch], initialized, a_att, a_rel)
    return arr, state_arr


def smooth_stft_gain(
    gain: np.ndarray,
    *,
    attack_ms: float = 5.0,
    release_ms: float = 40.0,
    hop: int = 256,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Per-bin asymmetric temporal attack/release smoother along the STFT frame axis.

    Supports 2-D ``(n_frames, n_bins)`` and 3-D ``(C, n_frames, n_bins)`` gain masks.
    Decreasing gain transitions (gain reduction attack) use ``attack_ms``; increasing
    gain transitions (release/recovery) use ``release_ms``.
    Operates directly in contiguous ``float32`` without transposes or ``float64`` copies.
    """
    arr = np.ascontiguousarray(gain, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ParameterValidationError(
            f"smooth_stft_gain expects 2-D or 3-D array, got {arr.ndim}-D"
        )
    n_frames = arr.shape[-2]
    if n_frames <= 1:
        return arr.copy()
    frame_sr = float(sample_rate) / float(max(1, int(hop)))
    a_att = math.exp(-1.0 / max(1e-3, (max(0.0, float(attack_ms)) * 0.001) * frame_sr))
    a_rel = math.exp(-1.0 / max(1e-3, (max(0.0, float(release_ms)) * 0.001) * frame_sr))
    kernel = _get_jit_kernel(_smooth_stft_gain_axis0_f32_kernel)
    if arr.ndim == 2:
        return np.asarray(kernel(arr, a_att, a_rel), dtype=np.float32)
    c = arr.shape[0]
    out = np.empty_like(arr)
    for ch in range(c):
        out[ch] = kernel(arr[ch], a_att, a_rel)
    return out


def _decaying_modal_bank_kernel(
    n_samples: int,
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    decays_s: np.ndarray,
    phases: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float32)
    n_partials = freqs_hz.shape[0]
    two_pi_sr = 2.0 * np.pi / sample_rate
    inv_sr = 1.0 / sample_rate
    for p in range(n_partials):
        a0 = amps[p]
        if a0 == 0.0:
            continue
        w = freqs_hz[p] * two_pi_sr
        ph0 = phases[p]
        dec = decays_s[p]
        if dec > 0.0:
            step = np.exp(-inv_sr / dec)
            r_re = np.cos(w) * step
            r_im = np.sin(w) * step
            c_re = a0 * np.cos(ph0)
            c_im = a0 * np.sin(ph0)
            for i in range(n_samples):
                out[i] += np.float32(c_im)
                n_re = c_re * r_re - c_im * r_im
                n_im = c_re * r_im + c_im * r_re
                c_re = n_re
                c_im = n_im
        else:
            r_re = np.cos(w)
            r_im = np.sin(w)
            c_re = np.cos(ph0)
            c_im = np.sin(ph0)
            for i in range(n_samples):
                out[i] += np.float32(a0 * c_im)
                n_re = c_re * r_re - c_im * r_im
                n_im = c_re * r_im + c_im * r_re
                c_re = n_re
                c_im = n_im
                if (i & 4095) == 4095:
                    inv_m = 1.0 / np.sqrt(c_re * c_re + c_im * c_im)
                    c_re *= inv_m
                    c_im *= inv_m
    return out


def synth_decaying_modal_bank(
    n_samples: int,
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    decays_s: np.ndarray,
    phases: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize sum of exponentially decaying sinusoids via float64 phasor recurrence -> float32."""
    n = max(0, int(n_samples))
    if n == 0 or freqs_hz.size == 0:
        return np.zeros(n, dtype=np.float32)
    f64 = np.ascontiguousarray(freqs_hz, dtype=np.float64)
    a64 = np.ascontiguousarray(amps, dtype=np.float64)
    d64 = np.ascontiguousarray(decays_s, dtype=np.float64)
    p64 = np.ascontiguousarray(phases, dtype=np.float64)
    kernel = _get_jit_kernel(_decaying_modal_bank_kernel)
    if kernel is _decaying_modal_bank_kernel:
        # Vectorized NumPy fallback when Numba is unavailable
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        acc = np.zeros(n, dtype=np.float64)
        for p in range(f64.size):
            env = np.exp(-t / d64[p]) if d64[p] > 0.0 else 1.0
            acc += a64[p] * env * np.sin(2.0 * np.pi * f64[p] * t + p64[p])
        return acc.astype(np.float32)
    return np.asarray(
        kernel(n, f64, a64, d64, p64, float(sample_rate)), dtype=np.float32
    )


def _organ_speech_bank_kernel(
    n_samples: int,
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    tau_attack_s: np.ndarray,
    chiff_gain: np.ndarray,
    phases: np.ndarray,
    chiff_tau_s: float,
    sample_rate: float,
) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float32)
    n_partials = freqs_hz.shape[0]
    two_pi_sr = 2.0 * np.pi / sample_rate
    inv_sr = 1.0 / sample_rate
    chiff_step = np.exp(-inv_sr / chiff_tau_s) if chiff_tau_s > 0.0 else 0.0

    for p in range(n_partials):
        a0 = amps[p]
        if a0 == 0.0:
            continue
        w = freqs_hz[p] * two_pi_sr
        ph0 = phases[p]
        r_re = np.cos(w)
        r_im = np.sin(w)
        c_re = np.cos(ph0)
        c_im = np.sin(ph0)
        tau = tau_attack_s[p]
        cg = chiff_gain[p]
        if tau > 0.0:
            att_step = np.exp(-inv_sr / tau)
            att_rem = 1.0
            if cg != 0.0:
                ch_env = 1.0
                for i in range(n_samples):
                    env = a0 * (1.0 - att_rem) * (1.0 + cg * ch_env)
                    out[i] += np.float32(env * c_im)
                    att_rem *= att_step
                    ch_env *= chiff_step
                    n_re = c_re * r_re - c_im * r_im
                    n_im = c_re * r_im + c_im * r_re
                    c_re = n_re
                    c_im = n_im
                    if (i & 4095) == 4095:
                        inv_m = 1.0 / np.sqrt(c_re * c_re + c_im * c_im)
                        c_re *= inv_m
                        c_im *= inv_m
            else:
                for i in range(n_samples):
                    env = a0 * (1.0 - att_rem)
                    out[i] += np.float32(env * c_im)
                    att_rem *= att_step
                    n_re = c_re * r_re - c_im * r_im
                    n_im = c_re * r_im + c_im * r_re
                    c_re = n_re
                    c_im = n_im
                    if (i & 4095) == 4095:
                        inv_m = 1.0 / np.sqrt(c_re * c_re + c_im * c_im)
                        c_re *= inv_m
                        c_im *= inv_m
        else:
            for i in range(n_samples):
                out[i] += np.float32(a0 * c_im)
                n_re = c_re * r_re - c_im * r_im
                n_im = c_re * r_im + c_im * r_re
                c_re = n_re
                c_im = n_im
                if (i & 4095) == 4095:
                    inv_m = 1.0 / np.sqrt(c_re * c_re + c_im * c_im)
                    c_re *= inv_m
                    c_im *= inv_m
    return out


def synth_organ_speech_bank(
    n_samples: int,
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    tau_attack_s: np.ndarray,
    chiff_gain: np.ndarray,
    phases: np.ndarray,
    *,
    chiff_tau_s: float = 0.028,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize additive organ pipe partials with speech attack and chiff envelopes -> float32."""
    n = max(0, int(n_samples))
    if n == 0 or freqs_hz.size == 0:
        return np.zeros(n, dtype=np.float32)
    f64 = np.ascontiguousarray(freqs_hz, dtype=np.float64)
    a64 = np.ascontiguousarray(amps, dtype=np.float64)
    t64 = np.ascontiguousarray(tau_attack_s, dtype=np.float64)
    c64 = np.ascontiguousarray(chiff_gain, dtype=np.float64)
    p64 = np.ascontiguousarray(phases, dtype=np.float64)
    kernel = _get_jit_kernel(_organ_speech_bank_kernel)
    if kernel is _organ_speech_bank_kernel:
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        chiff_curve = np.exp(-t / float(chiff_tau_s))
        acc = np.zeros(n, dtype=np.float64)
        for p in range(f64.size):
            env = a64[p]
            if t64[p] > 0.0:
                env = env * (1.0 - np.exp(-t / t64[p]))
            if c64[p] != 0.0:
                env = env * (1.0 + c64[p] * chiff_curve)
            acc += env * np.sin(2.0 * np.pi * f64[p] * t + p64[p])
        return acc.astype(np.float32)
    return np.asarray(
        kernel(n, f64, a64, t64, c64, p64, float(chiff_tau_s), float(sample_rate)),
        dtype=np.float32,
    )


def _stereo_detuned_bank_kernel(
    n_samples: int,
    freqs_l: np.ndarray,
    freqs_r: np.ndarray,
    amps: np.ndarray,
    phases_l: np.ndarray,
    phases_r: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    out = np.zeros((2, n_samples), dtype=np.float32)
    n_partials = freqs_l.shape[0]
    two_pi_sr = 2.0 * np.pi / sample_rate
    for p in range(n_partials):
        a0 = amps[p]
        if a0 == 0.0:
            continue
        wl = freqs_l[p] * two_pi_sr
        wr = freqs_r[p] * two_pi_sr
        rl_re = np.cos(wl)
        rl_im = np.sin(wl)
        rr_re = np.cos(wr)
        rr_im = np.sin(wr)
        cl_re = np.cos(phases_l[p])
        cl_im = np.sin(phases_l[p])
        cr_re = np.cos(phases_r[p])
        cr_im = np.sin(phases_r[p])
        for i in range(n_samples):
            out[0, i] += np.float32(a0 * cl_im)
            out[1, i] += np.float32(a0 * cr_im)
            nl_re = cl_re * rl_re - cl_im * rl_im
            nl_im = cl_re * rl_im + cl_im * rl_re
            cl_re = nl_re
            cl_im = nl_im
            nr_re = cr_re * rr_re - cr_im * rr_im
            nr_im = cr_re * rr_im + cr_im * rr_re
            cr_re = nr_re
            cr_im = nr_im
            if (i & 4095) == 4095:
                inv_l = 1.0 / np.sqrt(cl_re * cl_re + cl_im * cl_im)
                cl_re *= inv_l
                cl_im *= inv_l
                inv_r = 1.0 / np.sqrt(cr_re * cr_re + cr_im * cr_im)
                cr_re *= inv_r
                cr_im *= inv_r
    return out


def synth_stereo_detuned_bank(
    n_samples: int,
    freqs_l: np.ndarray,
    freqs_r: np.ndarray,
    amps: np.ndarray,
    phases_l: np.ndarray,
    phases_r: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize stereo detuned additive phasor bank in one fused pass -> (2, N) float32."""
    n = max(0, int(n_samples))
    if n == 0 or freqs_l.size == 0:
        return np.zeros((2, n), dtype=np.float32)
    fl = np.ascontiguousarray(freqs_l, dtype=np.float64)
    fr = np.ascontiguousarray(freqs_r, dtype=np.float64)
    a64 = np.ascontiguousarray(amps, dtype=np.float64)
    pl = np.ascontiguousarray(phases_l, dtype=np.float64)
    pr = np.ascontiguousarray(phases_r, dtype=np.float64)
    kernel = _get_jit_kernel(_stereo_detuned_bank_kernel)
    if kernel is _stereo_detuned_bank_kernel:
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        out = np.zeros((2, n), dtype=np.float64)
        for p in range(fl.size):
            out[0] += a64[p] * np.sin(2.0 * np.pi * fl[p] * t + pl[p])
            out[1] += a64[p] * np.sin(2.0 * np.pi * fr[p] * t + pr[p])
        return out.astype(np.float32)
    return np.asarray(
        kernel(n, fl, fr, a64, pl, pr, float(sample_rate)), dtype=np.float32
    )


def _harmonic_series_from_phase_kernel(
    phase: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    n = phase.shape[0]
    n_h = weights.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        p = phase[i]
        s0 = 0.0
        s1 = np.sin(p)
        two_c = 2.0 * np.cos(p)
        acc = weights[0] * s1
        for h in range(1, n_h):
            s2 = two_c * s1 - s0
            acc += weights[h] * s2
            s0 = s1
            s1 = s2
        out[i] = np.float32(acc)
    return out


def synth_harmonic_series_from_phase(
    phase: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Evaluate sum_{h=1..H} weights[h-1] * sin(h * phase) via Chebyshev recurrence -> float32."""
    ph = np.ascontiguousarray(phase, dtype=np.float64).reshape(-1)
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    if ph.size == 0 or w.size == 0:
        return np.zeros(ph.size, dtype=np.float32)
    kernel = _get_jit_kernel(_harmonic_series_from_phase_kernel)
    if kernel is _harmonic_series_from_phase_kernel:
        acc = np.zeros(ph.size, dtype=np.float64)
        for h in range(w.size):
            acc += w[h] * np.sin((h + 1) * ph)
        return acc.astype(np.float32)
    return np.asarray(kernel(ph, w), dtype=np.float32)


def _harmonic_series_power_weights_kernel(
    phase: np.ndarray,
    exponents: np.ndarray,
    scale_weights: np.ndarray,
) -> np.ndarray:
    n = phase.shape[0]
    n_h = scale_weights.shape[0]
    out = np.empty(n, dtype=np.float32)
    log_k = np.empty(n_h, dtype=np.float64)
    for h in range(n_h):
        log_k[h] = np.log(float(h + 1))
    for i in range(n):
        p = phase[i]
        neg_exp = -exponents[i]
        s0 = 0.0
        s1 = np.sin(p)
        two_c = 2.0 * np.cos(p)
        acc = scale_weights[0] * s1
        for h in range(1, n_h):
            s2 = two_c * s1 - s0
            acc += scale_weights[h] * np.exp(neg_exp * log_k[h]) * s2
            s0 = s1
            s1 = s2
        out[i] = np.float32(acc)
    return out


def synth_harmonic_series_power_weights(
    phase: np.ndarray,
    exponents: np.ndarray,
    scale_weights: np.ndarray,
) -> np.ndarray:
    """Evaluate sum_{k=1..H} scale_weights[k-1] * k^(-exponents[i]) * sin(k * phase[i]) -> float32."""
    ph = np.ascontiguousarray(phase, dtype=np.float64).reshape(-1)
    ex = np.ascontiguousarray(exponents, dtype=np.float64).reshape(-1)
    sw = np.ascontiguousarray(scale_weights, dtype=np.float64).reshape(-1)
    if ph.size == 0 or sw.size == 0:
        return np.zeros(ph.size, dtype=np.float32)
    kernel = _get_jit_kernel(_harmonic_series_power_weights_kernel)
    if kernel is _harmonic_series_power_weights_kernel:
        acc = np.zeros(ph.size, dtype=np.float64)
        for h in range(sw.size):
            k = float(h + 1)
            acc += (sw[h] / (k**ex)) * np.sin(k * ph)
        return acc.astype(np.float32)
    return np.asarray(kernel(ph, ex, sw), dtype=np.float32)


def _harmonic_series_attack_from_phase_kernel(
    phase: np.ndarray,
    weights: np.ndarray,
    tau_attack_s: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    n = phase.shape[0]
    n_h = weights.shape[0]
    out = np.empty(n, dtype=np.float32)
    att_step = np.empty(n_h, dtype=np.float64)
    att_rem = np.empty(n_h, dtype=np.float64)
    inv_sr = 1.0 / sample_rate
    for h in range(n_h):
        tau = tau_attack_s[h]
        if tau > 0.0:
            att_step[h] = np.exp(-inv_sr / tau)
            att_rem[h] = 1.0
        else:
            att_step[h] = 0.0
            att_rem[h] = 0.0
    for i in range(n):
        p = phase[i]
        s0 = 0.0
        s1 = np.sin(p)
        two_c = 2.0 * np.cos(p)
        acc = weights[0] * (1.0 - att_rem[0]) * s1
        att_rem[0] *= att_step[0]
        for h in range(1, n_h):
            s2 = two_c * s1 - s0
            acc += weights[h] * (1.0 - att_rem[h]) * s2
            att_rem[h] *= att_step[h]
            s0 = s1
            s1 = s2
        out[i] = np.float32(acc)
    return out


def synth_harmonic_series_attack_from_phase(
    phase: np.ndarray,
    weights: np.ndarray,
    tau_attack_s: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Evaluate sum_{k=1..H} weights[k-1] * (1 - exp(-t/tau[k-1])) * sin(k * phase) -> float32."""
    ph = np.ascontiguousarray(phase, dtype=np.float64).reshape(-1)
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    taus = np.ascontiguousarray(tau_attack_s, dtype=np.float64).reshape(-1)
    if ph.size == 0 or w.size == 0:
        return np.zeros(ph.size, dtype=np.float32)
    kernel = _get_jit_kernel(_harmonic_series_attack_from_phase_kernel)
    if kernel is _harmonic_series_attack_from_phase_kernel:
        t = np.arange(ph.size, dtype=np.float64) / float(sample_rate)
        acc = np.zeros(ph.size, dtype=np.float64)
        for h in range(w.size):
            env = (1.0 - np.exp(-t / taus[h])) if taus[h] > 0.0 else 1.0
            acc += w[h] * env * np.sin((h + 1) * ph)
        return acc.astype(np.float32)
    return np.asarray(kernel(ph, w, taus, float(sample_rate)), dtype=np.float32)


def _harmonic_series_env_power_from_phase_kernel(
    phase: np.ndarray,
    env: np.ndarray,
    weights: np.ndarray,
    base_exp: float,
    step_exp: float,
) -> np.ndarray:
    n = phase.shape[0]
    n_h = weights.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        e = env[i]
        if e <= 0.0:
            out[i] = np.float32(0.0)
            continue
        e = min(e, 1.0)
        p = phase[i]
        e_cur = e**base_exp
        e_mul = e**step_exp
        s0 = 0.0
        s1 = np.sin(p)
        two_c = 2.0 * np.cos(p)
        acc = weights[0] * e_cur * s1
        for h in range(1, n_h):
            e_cur *= e_mul
            s2 = two_c * s1 - s0
            acc += weights[h] * e_cur * s2
            s0 = s1
            s1 = s2
        out[i] = np.float32(acc)
    return out


def synth_harmonic_series_env_power_from_phase(
    phase: np.ndarray,
    env: np.ndarray,
    weights: np.ndarray,
    *,
    base_exp: float = 0.7,
    step_exp: float = 0.22,
) -> np.ndarray:
    """Evaluate sum_{h=1..H} weights[h-1] * clip(env,0,1)^(base_exp+step_exp*(h-1)) * sin(h * phase) -> float32."""
    ph = np.ascontiguousarray(phase, dtype=np.float64).reshape(-1)
    ev = np.ascontiguousarray(env, dtype=np.float32).reshape(-1)
    w = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    if ph.size == 0 or w.size == 0:
        return np.zeros(ph.size, dtype=np.float32)
    kernel = _get_jit_kernel(_harmonic_series_env_power_from_phase_kernel)
    if kernel is _harmonic_series_env_power_from_phase_kernel:
        e_clip = np.clip(ev.astype(np.float64), 0.0, 1.0)
        acc = np.zeros(ph.size, dtype=np.float64)
        for h in range(w.size):
            acc += (
                w[h]
                * np.power(e_clip, float(base_exp) + float(step_exp) * h)
                * np.sin((h + 1) * ph)
            )
        return acc.astype(np.float32)
    return np.asarray(
        kernel(ph, ev, w, float(base_exp), float(step_exp)), dtype=np.float32
    )


def _warp_phase_f32_kernel(
    frac: np.ndarray,
    mode_id: int,
    amt: float,
) -> np.ndarray:
    n = frac.shape[0]
    out = np.empty(n, dtype=np.float32)
    if mode_id == 0:  # bend
        p = np.float32(0.5 + 3.5 * amt)
        eps = np.float32(1e-7)
        one = np.float32(1.0)
        for i in range(n):
            v = frac[i]
            if v < eps:
                v = eps
            elif v > one:
                v = one
            out[i] = v**p
    elif mode_id == 1:  # sync
        mult = np.float32(1.0 + 5.0 * amt)
        for i in range(n):
            v = frac[i] * mult
            out[i] = v - np.floor(v)
    elif mode_id == 2:  # asym
        pivot = 0.5 - 0.42 * amt
        if pivot < 0.06:
            pivot = 0.06
        elif pivot > 0.94:
            pivot = 0.94
        piv32 = np.float32(pivot)
        inv_l = np.float32(0.5 / pivot)
        inv_r = np.float32(0.5 / (1.0 - pivot))
        half = np.float32(0.5)
        for i in range(n):
            v = frac[i]
            if v < piv32:
                out[i] = v * inv_l
            else:
                out[i] = half + (v - piv32) * inv_r
    elif mode_id == 3:  # quantize
        steps = max(2.0, round(32.0 * (1.0 - 0.92 * amt)))
        st32 = np.float32(steps)
        inv_st = np.float32(1.0 / steps)
        for i in range(n):
            out[i] = np.floor(frac[i] * st32) * inv_st
    elif mode_id == 4:  # fold
        mult = np.float32((1.0 + 4.0 * amt) * 2.0)
        one = np.float32(1.0)
        two = np.float32(2.0)
        for i in range(n):
            v = frac[i] * mult
            r = v - np.floor(v * np.float32(0.5)) * two
            d = r - one
            out[i] = -d if d < np.float32(0.0) else d
    elif mode_id == 5:  # squeeze
        p = np.float32(1.0 + 3.0 * amt)
        half = np.float32(0.5)
        two = np.float32(2.0)
        for i in range(n):
            c = frac[i] - half
            if c < np.float32(0.0):
                out[i] = half - ((-two * c) ** p) * half
            elif c > np.float32(0.0):
                out[i] = half + ((two * c) ** p) * half
            else:
                out[i] = half
    elif mode_id == 6:  # pulse
        pw = 0.5 - 0.44 * amt
        if pw < 0.05:
            pw = 0.05
        elif pw > 0.95:
            pw = 0.95
        pw32 = np.float32(pw)
        q1 = np.float32(0.25)
        q3 = np.float32(0.75)
        for i in range(n):
            out[i] = q1 if frac[i] < pw32 else q3
    else:
        for i in range(n):
            out[i] = frac[i]
    return out


_WARP_MODE_IDS: dict[str, int] = {
    "bend": 0,
    "sync": 1,
    "asym": 2,
    "quantize": 3,
    "fold": 4,
    "squeeze": 5,
    "pulse": 6,
}


def warp_phase_f32(frac: np.ndarray, mode: str, amount: float) -> np.ndarray:
    """Single-pass float32 phase warper for Aquanode WarpOsc/VitaSynth modes."""
    f32 = np.ascontiguousarray(frac, dtype=np.float32).reshape(-1)
    if f32.size == 0:
        return f32.copy()
    amt = float(np.clip(amount, 0.0, 1.0))
    mode_id = _WARP_MODE_IDS.get(mode.lower(), -1)
    if mode_id < 0:
        return f32.copy()
    kernel = _get_jit_kernel(_warp_phase_f32_kernel)
    if kernel is _warp_phase_f32_kernel:
        # Vectorized float32 fallback
        if mode_id == 0:
            return np.power(
                np.clip(f32, np.float32(1e-7), np.float32(1.0)),
                np.float32(0.5 + 3.5 * amt),
            )
        if mode_id == 1:
            return np.remainder(f32 * np.float32(1.0 + 5.0 * amt), np.float32(1.0))
        if mode_id == 2:
            pivot = np.float32(np.clip(0.5 - 0.42 * amt, 0.06, 0.94))
            return np.where(
                f32 < pivot,
                np.float32(0.5) * f32 / pivot,
                np.float32(0.5)
                + np.float32(0.5) * (f32 - pivot) / (np.float32(1.0) - pivot),
            ).astype(np.float32, copy=False)
        if mode_id == 3:
            steps = np.float32(max(2.0, round(32.0 * (1.0 - 0.92 * amt))))
            return np.floor(f32 * steps) / steps
        if mode_id == 4:
            return np.abs(
                np.remainder(f32 * np.float32((1.0 + 4.0 * amt) * 2.0), np.float32(2.0))
                - np.float32(1.0)
            )
        if mode_id == 5:
            c = f32 - np.float32(0.5)
            return np.float32(0.5) + np.sign(c) * np.power(
                np.abs(np.float32(2.0) * c), np.float32(1.0 + 3.0 * amt)
            ) * np.float32(0.5)
        pw = np.float32(np.clip(0.5 - 0.44 * amt, 0.05, 0.95))
        return np.where(f32 < pw, np.float32(0.25), np.float32(0.75))
    return np.asarray(kernel(f32, mode_id, amt), dtype=np.float32)


def _max_abs_diff_f64_kernel(x: np.ndarray) -> float:
    n = x.shape[0]
    mx = 0.0
    for i in range(1, n):
        d = abs(x[i] - x[i - 1])
        mx = max(mx, d)
    return mx


def _max_abs_diff_f32_kernel(x: np.ndarray) -> float:
    n = x.shape[0]
    mx = 0.0
    for i in range(1, n):
        d = abs(float(x[i]) - float(x[i - 1]))
        mx = max(mx, d)
    return mx


def _lookup_table_f32_kernel(
    table: np.ndarray,
    phase_cycles: np.ndarray,
) -> np.ndarray:
    n = phase_cycles.shape[0]
    m = table.shape[0]
    mf = float(m)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        ph = float(phase_cycles[i])
        frac = ph - np.floor(ph)
        pos = frac * mf
        i0 = int(pos)
        if i0 >= m:
            i0 = m - 1
        elif i0 < 0:
            i0 = 0
        i1 = i0 + 1
        if i1 >= m:
            i1 = 0
        f = pos - float(i0)
        out[i] = np.float32((1.0 - f) * float(table[i0]) + f * float(table[i1]))
    return out


def lookup_table_f32(table: np.ndarray, phase_cycles: np.ndarray) -> np.ndarray:
    """Bandlimited mipmapped single-pass float32 wavetable lookup."""
    m = int(table.size)
    if phase_cycles.size == 0:
        return np.zeros(0, dtype=np.float32)
    use_tbl = table
    ph_c: np.ndarray
    if phase_cycles.size > 1 and m >= 16:
        if phase_cycles.dtype == np.float32:
            diff_k = _get_jit_kernel(_max_abs_diff_f32_kernel)
            ph_c = np.ascontiguousarray(phase_cycles, dtype=np.float32).reshape(-1)
            max_inc = (
                float(np.max(np.abs(np.diff(ph_c))))
                if diff_k is _max_abs_diff_f32_kernel
                else float(diff_k(ph_c))
            )
        else:
            diff_k = _get_jit_kernel(_max_abs_diff_f64_kernel)
            ph_c = np.ascontiguousarray(phase_cycles, dtype=np.float64).reshape(-1)
            max_inc = (
                float(np.max(np.abs(np.diff(ph_c))))
                if diff_k is _max_abs_diff_f64_kernel
                else float(diff_k(ph_c))
            )
        if max_inc > 1e-6:
            max_h = int(0.45 / max_inc)
            nyq_h = m // 2
            if max_h < nyq_h:
                spec = np.fft.rfft(table.astype(np.float64))
                if max_h < 1:
                    spec[1:] = 0.0
                else:
                    spec[max_h + 1 :] = 0.0
                use_tbl = np.fft.irfft(spec, n=m)
    else:
        ph_c = np.ascontiguousarray(
            phase_cycles,
            dtype=np.float32 if phase_cycles.dtype == np.float32 else np.float64,
        ).reshape(-1)
    tbl32 = np.ascontiguousarray(use_tbl, dtype=np.float32).reshape(-1)
    kernel = _get_jit_kernel(_lookup_table_f32_kernel)
    if kernel is _lookup_table_f32_kernel:
        pos = np.remainder(ph_c, 1.0) * float(m)
        fl = np.floor(pos)
        i0 = fl.astype(np.int64) % m
        i1 = (i0 + 1) % m
        f = (pos - fl).astype(np.float32)
        return ((np.float32(1.0) - f) * tbl32[i0] + f * tbl32[i1]).astype(
            np.float32, copy=False
        )
    return np.asarray(kernel(tbl32, ph_c), dtype=np.float32)


def _zdf_svf_bandpass_kernel(
    x: np.ndarray,
    fc: np.ndarray,
    inv_q: float,
    sr: float,
) -> np.ndarray:
    n_ch = x.shape[0]
    n = x.shape[1]
    out = np.empty((n_ch, n), dtype=np.float64)
    pi_over_sr = math.pi / sr
    for ch in range(n_ch):
        ic1 = 0.0
        ic2 = 0.0
        for i in range(n):
            g = math.tan(pi_over_sr * fc[i])
            a1 = 1.0 / (1.0 + g * (g + inv_q))
            a2 = g * a1
            a3 = g * a2
            v0 = x[ch, i]
            v3 = v0 - ic2
            v1 = a1 * ic1 + a2 * v3
            v2 = ic2 + a2 * ic1 + a3 * v3
            ic1 = 2.0 * v1 - ic1
            ic2 = 2.0 * v2 - ic2
            out[ch, i] = v1
    return out


def zdf_svf_bandpass_modulated(
    x: np.ndarray,
    cutoff_hz: np.ndarray,
    q: float,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Per-sample zero-delay-feedback SVF bandpass filter on ``(C, N)`` audio."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    fc = np.ascontiguousarray(
        np.clip(cutoff_hz, 20.0, 0.44 * float(sample_rate)), dtype=np.float64
    )
    inv_q = 1.0 / max(0.25, float(q))
    kernel = _get_jit_kernel(_zdf_svf_bandpass_kernel)
    return np.asarray(kernel(arr, fc, inv_q, float(sample_rate)), dtype=np.float64)


def _cascaded_allpass1_kernel(
    x: np.ndarray,
    a_coeffs: np.ndarray,
    stages: int,
) -> np.ndarray:
    n_ch = x.shape[0]
    n = x.shape[1]
    out = np.empty((n_ch, n), dtype=np.float64)
    for ch in range(n_ch):
        x_prev = np.zeros(stages, dtype=np.float64)
        y_prev = np.zeros(stages, dtype=np.float64)
        for i in range(n):
            val = x[ch, i]
            a = a_coeffs[ch, i]
            for st in range(stages):
                y = -a * val + x_prev[st] + a * y_prev[st]
                x_prev[st] = val
                y_prev[st] = y
                val = y
            out[ch, i] = val
    return out


def cascaded_allpass1_modulated(
    x: np.ndarray,
    a_coeffs: np.ndarray,
    stages: int,
) -> np.ndarray:
    """Per-sample time-varying cascaded 1st-order allpass filter on ``(C, N)`` audio."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    ac = np.asarray(a_coeffs, dtype=np.float64)
    if ac.ndim == 1:
        ac = np.broadcast_to(ac[np.newaxis, :], arr.shape)
    ac = np.ascontiguousarray(np.clip(ac, -0.99, 0.99), dtype=np.float64)
    st = max(1, int(stages))
    kernel = _get_jit_kernel(_cascaded_allpass1_kernel)
    return np.asarray(kernel(arr, ac, st), dtype=np.float64)


# ------------------------------------------------------------------ DC Block, Oversampled Saturation & Onset Ramps


def dc_block(
    x: np.ndarray,
    *,
    cutoff_hz: float = 10.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """10 Hz one-pole highpass DC blocker matching ``fx/reverb.py`` post-blend pattern.

    Supports 1-D ``(N,)`` and 2-D ``(C, N)`` arrays; initializes filter state from
    the first sample so static DC offsets are cancelled from sample 0 without an
    initial transient.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    is_1d = arr.ndim == 1
    work = arr[np.newaxis, :] if is_1d else arr
    if work.shape[1] == 0:
        return np.zeros_like(arr, dtype=np.float32)

    from scipy.signal import lfilter_zi

    fc = float(np.clip(cutoff_hz, 1.0, 0.25 * float(sample_rate)))
    a_dc = float(math.exp(-2.0 * math.pi * fc / float(sample_rate)))
    b_lp = np.array([1.0 - a_dc], dtype=np.float64)
    a_lp = np.array([1.0, -a_dc], dtype=np.float64)
    zi_dc = lfilter_zi(b_lp, a_lp)
    lp_out, _ = safe_lfilter(
        b_lp,
        a_lp,
        work,
        axis=1,
        zi=zi_dc[np.newaxis, :] * work[:, :1],
    )
    out = flush_subnormals(work - lp_out).astype(np.float32)
    return out[0] if is_1d else out


def oversampled_saturate(
    x: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
    frames_first: bool = True,
    chunk_size: int | None = 65536,
    linear_threshold: float = 0.0,
) -> np.ndarray:
    """Convenience wrapper over :func:`oversampled_process` supporting 1-D and 2-D arrays.

    Short-circuits on exact silence (peak <= 1e-12) and optionally bypasses
    oversampling when peak amplitude is within ``linear_threshold``.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return np.empty_like(arr, dtype=np.float32)
    peak = max(float(arr.max()), float(-arr.min()))
    if peak <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    is_1d = arr.ndim == 1
    if linear_threshold > 0.0 and peak <= linear_threshold:
        out_lin = np.asarray(fn(arr), dtype=np.float32)
        return np.ascontiguousarray(out_lin, dtype=np.float32)
    work = arr[np.newaxis, :] if is_1d else arr
    out = oversampled_process(
        work,
        fn,
        oversample=oversample,
        sample_rate=sample_rate,
        quality=quality,
        frames_first=frames_first,
        chunk_size=chunk_size,
    )
    return out[0] if is_1d else out


# ------------------------------------------------------------------ ADAA1 Nonlinear Primitives


_ADAA1_DELTA_EPS: float = 1e-5
_LN2: float = math.log(2.0)

_ADAA1_KIND_HARD_CLIP: int = 0
_ADAA1_KIND_TANH: int = 1
_ADAA1_KIND_ASYM_TANH: int = 2
_ADAA1_KIND_SIN_FOLD: int = 3
_ADAA1_KIND_ABS: int = 4
_ADAA1_KIND_SPLINE_FOLD: int = 5


def _adaa1_builtin_2d_kernel(
    x: np.ndarray,
    out: np.ndarray,
    prev_x: np.ndarray,
    kind: int,
    p1: float,
    p2: float,
    eps: float,
    axis0: bool,
) -> None:
    """Fused single-pass ADAA1 kernel operating directly on float32 arrays with float64 registers."""
    ln2 = 0.6931471805599453
    if axis0:
        n_time = x.shape[0]
        n_ch = x.shape[1]
    else:
        n_ch = x.shape[0]
        n_time = x.shape[1]

    for c in range(n_ch):
        px = float(prev_x[c])
        # Compute initial antiderivative F1(px)
        if kind == 0:  # hard_clip: p1=lim, p2=0.5*lim^2
            ap = abs(px)
            pf1 = 0.5 * px * px if ap <= p1 else p1 * ap - p2
        elif kind == 1:  # tanh
            ap = abs(px)
            pf1 = ap + math.log1p(math.exp(-2.0 * ap)) - ln2
        elif kind == 2:  # asym_tanh: p1=pg, p2=ng
            if px >= 0.0:
                u = px * p1
                au = abs(u)
                pf1 = (au + math.log1p(math.exp(-2.0 * au)) - ln2) / p1
            else:
                u = px * p2
                au = abs(u)
                pf1 = (au + math.log1p(math.exp(-2.0 * au)) - ln2) / p2
        elif kind == 3:  # sin_fold
            pf1 = -math.cos(px)
        elif kind == 4:  # abs
            pf1 = 0.5 * px * abs(px)
        else:  # spline_fold (period-4 triangle + cubic polynomial)
            r = (px + 1.0) - 4.0 * math.floor((px + 1.0) * 0.25) - 1.0
            if r <= 1.0:
                t2 = r * r
                pf1 = 0.75 * t2 - 0.125 * t2 * t2
            else:
                tr = 2.0 - r
                t2 = tr * tr
                pf1 = 1.25 - (0.75 * t2 - 0.125 * t2 * t2)

        for i in range(n_time):
            xi = float(x[i, c]) if axis0 else float(x[c, i])
            if kind == 0:
                ax_v = abs(xi)
                f1 = 0.5 * xi * xi if ax_v <= p1 else p1 * ax_v - p2
            elif kind == 1:
                ax_v = abs(xi)
                f1 = ax_v + math.log1p(math.exp(-2.0 * ax_v)) - ln2
            elif kind == 2:
                if xi >= 0.0:
                    u = xi * p1
                    au = abs(u)
                    f1 = (au + math.log1p(math.exp(-2.0 * au)) - ln2) / p1
                else:
                    u = xi * p2
                    au = abs(u)
                    f1 = (au + math.log1p(math.exp(-2.0 * au)) - ln2) / p2
            elif kind == 3:
                f1 = -math.cos(xi)
            elif kind == 4:
                f1 = 0.5 * xi * abs(xi)
            else:
                r = (xi + 1.0) - 4.0 * math.floor((xi + 1.0) * 0.25) - 1.0
                if r <= 1.0:
                    t2 = r * r
                    f1 = 0.75 * t2 - 0.125 * t2 * t2
                else:
                    tr = 2.0 - r
                    t2 = tr * tr
                    f1 = 1.25 - (0.75 * t2 - 0.125 * t2 * t2)

            dx = xi - px
            if abs(dx) <= eps:
                mid = 0.5 * (xi + px)
                if kind == 0:
                    if mid > p1:
                        y_val = p1
                    elif mid < -p1:
                        y_val = -p1
                    else:
                        y_val = mid
                elif kind == 1:
                    y_val = math.tanh(mid)
                elif kind == 2:
                    y_val = math.tanh(mid * p1) if mid >= 0.0 else math.tanh(mid * p2)
                elif kind == 3:
                    y_val = math.sin(mid)
                elif kind == 4:
                    y_val = abs(mid)
                else:
                    rm = (mid + 1.0) - 4.0 * math.floor((mid + 1.0) * 0.25) - 1.0
                    tm = rm if rm <= 1.0 else (2.0 - rm)
                    y_val = 1.5 * tm - 0.5 * tm * tm * tm
            else:
                y_val = (f1 - pf1) / dx

            if axis0:
                out[i, c] = y_val
            else:
                out[c, i] = y_val
            px = xi
            pf1 = f1

        prev_x[c] = px


def _adaa1_builtin_dispatch(
    x: np.ndarray,
    kind: int,
    p1: float,
    p2: float,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    eps: float = _ADAA1_DELTA_EPS,
    return_state: bool = False,
) -> Any:
    """Dispatch built-in ADAA1 nonlinearities through the fused Numba single-pass kernel."""
    raw = np.asarray(x)
    if raw.size == 0:
        empty = np.empty_like(raw, dtype=np.float32)
        return (empty, x_prev) if return_state else empty
    ax = axis % raw.ndim
    n = raw.shape[ax]
    if n == 0:
        empty = np.empty_like(raw, dtype=np.float32)
        return (empty, x_prev) if return_state else empty

    if raw.ndim == 1:
        x_in = np.ascontiguousarray(raw, dtype=np.float32).reshape(n, 1)
        out_2d = np.empty((n, 1), dtype=np.float32)
        if x_prev is not None:
            px_arr = np.array(
                [float(np.asarray(x_prev).reshape(-1)[0])], dtype=np.float64
            )
        else:
            px_arr = np.array([float(x_in[0, 0])], dtype=np.float64)
        kernel = _get_jit_kernel(_adaa1_builtin_2d_kernel)
        kernel(x_in, out_2d, px_arr, kind, p1, p2, float(eps), True)
        y = out_2d.reshape(n)
        if return_state:
            return y, np.float64(px_arr[0])
        return y

    if raw.ndim == 2:
        axis0 = ax == 0
        x_in = np.ascontiguousarray(raw, dtype=np.float32)
        out_2d = np.empty_like(x_in, dtype=np.float32)
        n_ch = x_in.shape[1] if axis0 else x_in.shape[0]
        if x_prev is not None:
            px_arr = np.broadcast_to(
                np.asarray(x_prev, dtype=np.float64), (n_ch,)
            ).copy()
        else:
            px_arr = (
                x_in[0, :].astype(np.float64, copy=True)
                if axis0
                else x_in[:, 0].astype(np.float64, copy=True)
            )
        kernel = _get_jit_kernel(_adaa1_builtin_2d_kernel)
        kernel(x_in, out_2d, px_arr, kind, p1, p2, float(eps), axis0)
        if return_state:
            return out_2d, px_arr
        return out_2d

    # General N-D fallback: move time axis to 0 and flatten trailing channels
    x_view = np.moveaxis(raw, ax, 0)
    orig_trail = x_view.shape[1:]
    n_ch = int(np.prod(orig_trail))
    x_in = np.ascontiguousarray(x_view, dtype=np.float32).reshape(n, n_ch)
    out_2d = np.empty((n, n_ch), dtype=np.float32)
    if x_prev is not None:
        px_arr = (
            np.broadcast_to(np.asarray(x_prev, dtype=np.float64), orig_trail)
            .reshape(n_ch)
            .copy()
        )
    else:
        px_arr = x_in[0, :].astype(np.float64, copy=True)
    kernel = _get_jit_kernel(_adaa1_builtin_2d_kernel)
    kernel(x_in, out_2d, px_arr, kind, p1, p2, float(eps), True)
    y = np.ascontiguousarray(
        np.moveaxis(out_2d.reshape(x_view.shape), 0, ax), dtype=np.float32
    )
    if return_state:
        return y, px_arr.reshape(orig_trail)
    return y


def _adaa1_eval(
    x: np.ndarray,
    f_fn: Callable[[np.ndarray], np.ndarray],
    f1_fn: Callable[[np.ndarray], np.ndarray],
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    eps: float = _ADAA1_DELTA_EPS,
    return_state: bool = False,
) -> Any:
    """Evaluate 1st-order Antiderivative Anti-Aliasing (ADAA1) along ``axis``.

    Processes in bounded time chunks with reusable scratch buffers, computes
    ``f1_fn`` once per sample, and evaluates the fallback ``f_fn`` only on
    masked near-zero delta samples while preserving float64 antiderivative
    difference accuracy.
    """
    raw = np.asarray(x)
    if raw.size == 0:
        empty = np.empty_like(raw, dtype=np.float32)
        return (empty, x_prev) if return_state else empty
    ax = axis % raw.ndim
    n = raw.shape[ax]
    if n == 0:
        empty = np.empty_like(raw, dtype=np.float32)
        return (empty, x_prev) if return_state else empty

    # View with time axis moved to axis 0; allocate output directly in float32
    x_view = np.moveaxis(raw, ax, 0)
    out_t = np.empty(x_view.shape, dtype=np.float32)

    chunk_sz = min(65536, n)
    if x_prev is not None:
        prev_x = np.asarray(x_prev, dtype=np.float64)
        prev_f1 = np.asarray(f1_fn(prev_x), dtype=np.float64)
    else:
        prev_x = np.asarray(x_view[0], dtype=np.float64)
        prev_f1 = np.asarray(f1_fn(prev_x), dtype=np.float64)

    # Pre-allocate reusable chunk scratch buffers to avoid per-chunk allocations.
    buf_shape = (chunk_sz, *x_view.shape[1:])
    dx_buf = np.empty(buf_shape, dtype=np.float64)
    df1_buf = np.empty(buf_shape, dtype=np.float64)

    for c0 in range(0, n, chunk_sz):
        c1 = min(n, c0 + chunk_sz)
        m = c1 - c0
        xc = np.asarray(x_view[c0:c1], dtype=np.float64)
        f1_c = np.asarray(f1_fn(xc), dtype=np.float64)

        dx = dx_buf[:m]
        df1 = df1_buf[:m]
        dx[0] = xc[0] - prev_x
        df1[0] = f1_c[0] - prev_f1
        if m > 1:
            np.subtract(xc[1:], xc[:-1], out=dx[1:])
            np.subtract(f1_c[1:], f1_c[:-1], out=df1[1:])

        small = np.abs(dx) <= eps
        if np.any(small):
            # 0.5 * (xc + x_prev) == xc - 0.5 * dx (zero xp_s buffer allocation)
            mid_small = xc[small] - 0.5 * dx[small]
            dx[small] = 1.0
            np.divide(df1, dx, out=df1)
            df1[small] = f_fn(mid_small)
        else:
            np.divide(df1, dx, out=df1)

        out_t[c0:c1] = df1
        prev_x = xc[-1].copy()
        prev_f1 = f1_c[-1].copy()

    y = np.ascontiguousarray(np.moveaxis(out_t, 0, ax), dtype=np.float32)
    if return_state:
        return y, prev_x
    return y


def _f1_log_cosh(u: np.ndarray) -> np.ndarray:
    """Overflow-free float64 antiderivative ``log(cosh(u))`` of ``tanh(u)``."""
    au = np.abs(u)
    return au + np.log1p(np.exp(-2.0 * au)) - _LN2


def adaa1_hard_clip(
    x: np.ndarray,
    limit: float = 1.0,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA symmetric hard clipper ``clip(x, -limit, limit)``."""
    lim = max(1e-6, float(limit))
    half_lim2 = 0.5 * lim * lim
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_HARD_CLIP,
        lim,
        half_lim2,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


def adaa1_tanh(
    x: np.ndarray,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA hyperbolic tangent soft clipper ``tanh(x)``."""
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_TANH,
        0.0,
        0.0,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


def adaa1_asym_tanh(
    x: np.ndarray,
    pos_gain: float = 1.15,
    neg_gain: float = 0.85,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA asymmetric hyperbolic tangent (``tanh(pos_gain*x)`` / ``tanh(neg_gain*x)``)."""
    pg = max(1e-6, float(pos_gain))
    ng = max(1e-6, float(neg_gain))
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_ASYM_TANH,
        pg,
        ng,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


def adaa1_sin_fold(
    x: np.ndarray,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA sinusoidal wavefolder ``sin(x)`` (antiderivative ``-cos(x)``)."""
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_SIN_FOLD,
        0.0,
        0.0,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


def adaa1_abs(
    x: np.ndarray,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA full-wave rectifier ``|x|`` (antiderivative ``0.5 * x * |x|``)."""
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_ABS,
        0.0,
        0.0,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


def adaa1_spline_fold(
    x: np.ndarray,
    *,
    axis: int = -1,
    x_prev: np.ndarray | None = None,
    return_state: bool = False,
) -> Any:
    """First-order ADAA cubic-spline triangle wavefolder ``1.5*tri(x) - 0.5*tri(x)^3``.

    Uses the exact period-4 analytic antiderivative of the unit-amplitude
    triangle wave composed with the smooth cubic spline ``1.5*t - 0.5*t^3``.
    """
    return _adaa1_builtin_dispatch(
        x,
        _ADAA1_KIND_SPLINE_FOLD,
        0.0,
        0.0,
        axis=axis,
        x_prev=x_prev,
        return_state=return_state,
    )


# ------------------------------------------------------------------ Shared Looping & Bandlimited Mono Resampling


def loop_with_crossfade(
    src: np.ndarray,
    target_len: int,
    *,
    loop_start: int = 0,
    loop_end: int | None = None,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Loop 1-D mono ``(N,)`` or 2-D ``(C, N)`` array to ``target_len`` with smooth crossfades."""
    arr = np.asarray(src, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        work = arr[np.newaxis, :]
    elif arr.ndim == 2:
        work = arr
    else:
        raise ParameterValidationError(
            f"loop_with_crossfade expects 1-D or 2-D array, got {arr.ndim}-D"
        )
    channels, src_len = work.shape
    tlen = max(0, int(target_len))
    if src_len == 0 or tlen <= 0:
        empty = np.zeros((channels, tlen), dtype=np.float32)
        return empty[0] if is_1d else empty

    ls = max(0, min(int(loop_start), max(0, src_len - 2)))
    le_raw = src_len if loop_end is None or loop_end <= ls else int(loop_end)
    le = max(min(src_len, ls + 2), min(le_raw, src_len))
    if tlen <= le:
        res = work[:, :tlen].copy()
        return res[0] if is_1d else res

    loop_seg = work[:, ls:le]
    loop_len = loop_seg.shape[1]
    if loop_len <= 0:
        res = np.zeros((channels, tlen), dtype=np.float32)
        return res[0] if is_1d else res

    max_xf = loop_len // 4 if loop_len >= 8 else loop_len // 2
    xf = max(0, min(int(crossfade_samples), max_xf))
    out = np.zeros((channels, tlen), dtype=np.float32)
    head = min(le, tlen)
    out[:, :head] = work[:, :head]
    pos = head

    if xf > 1:
        pre_c = min(xf, ls)
        use_pre_loop = False
        if pre_c >= 2:
            boundary_jump = float(np.max(np.abs(work[:, ls] - work[:, ls - 1])))
            local_diffs = np.abs(np.diff(loop_seg[:, : min(loop_len, 64)], axis=1))
            local_step = float(np.median(local_diffs)) if local_diffs.size > 0 else 0.0
            local_max = float(np.max(local_diffs)) if local_diffs.size > 0 else 0.0
            use_pre_loop = boundary_jump <= max(4.0 * local_max, 8.0 * local_step, 1e-4)

        if use_pre_loop:
            pre_loop = work[:, ls - pre_c : ls]
            fade_in = (
                0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, pre_c, dtype=np.float32)))
            )[np.newaxis, :]
            fade_out = 1.0 - fade_in
            while pos < tlen:
                if pos >= pre_c:
                    out[:, pos - pre_c : pos] = (
                        out[:, pos - pre_c : pos] * fade_out + pre_loop * fade_in
                    )
                take = min(loop_len, tlen - pos)
                if take <= 0:
                    break
                out[:, pos : pos + take] = loop_seg[:, :take]
                pos += take
        else:
            fade_in = (
                0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
            )[np.newaxis, :]
            fade_out = 1.0 - fade_in
            stride = max(1, loop_len - xf)
            while pos < tlen:
                c = min(xf, pos)
                if c > 0:
                    out[:, pos - c : pos] = (
                        out[:, pos - c : pos] * fade_out[:, :c]
                        + loop_seg[:, :c] * fade_in[:, :c]
                    )
                rem_need = tlen - pos
                copy_n = min(stride, rem_need)
                if copy_n > 0:
                    out[:, pos : pos + copy_n] = loop_seg[:, xf : xf + copy_n]
                pos += max(1, copy_n)
    else:
        while pos < tlen:
            take = min(loop_len, tlen - pos)
            out[:, pos : pos + take] = loop_seg[:, :take]
            pos += take

    return out[0] if is_1d else out


def resample_mono_bandlimited(
    mono: np.ndarray,
    rate: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
) -> np.ndarray:
    """Bandlimited mono varispeed resampling using ``soxr`` (``rate > 1`` pitches up/shortens)."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    n_in = arr.size
    if n_in == 0:
        return np.empty(0, dtype=np.float32)
    eff_rate = max(0.0625, min(16.0, float(rate)))
    if abs(eff_rate - 1.0) < 1e-6:
        return arr.copy()
    n_out = max(1, round(float(n_in) / eff_rate))
    if n_in < 4 or n_out < 2:
        x_old = np.linspace(0.0, 1.0, n_in, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)
    resamp = soxr.resample(
        arr,
        float(sample_rate) * eff_rate,
        float(sample_rate),
        quality=quality,
    )
    return np.ascontiguousarray(resamp, dtype=np.float32).reshape(-1)


def apply_onset_micro_ramp(
    x: np.ndarray,
    *,
    ramp_ms: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a smooth raised-cosine onset micro-ramp starting at exact 0.0.

    Supports 1-D ``(N,)`` and 2-D ``(C, N)`` arrays; returns a float32 copy with
    sample 0 multiplied by 0.0 to eliminate step-discontinuity clicks.
    """
    arr = np.array(x, dtype=np.float32, copy=True)
    n = arr.shape[-1]
    if n == 0:
        return arr
    ramp_n = min(n, max(2, round(float(ramp_ms) * 0.001 * float(sample_rate))))
    if ramp_n <= 1:
        arr[..., 0] = np.float32(0.0)
        return arr
    u = np.linspace(0.0, math.pi, ramp_n, dtype=np.float64)
    ramp = (0.5 * (1.0 - np.cos(u))).astype(np.float32)
    ramp[0] = np.float32(0.0)
    ramp[-1] = np.float32(1.0)
    if arr.ndim == 1:
        arr[:ramp_n] *= ramp
    else:
        arr[:, :ramp_n] *= ramp[np.newaxis, :]
    return arr


# ------------------------------------------------------------------ Tail-Handling Utilities


_MAX_TAIL_SEC: float = 16.0
MAX_AUTO_TAIL_SEC: float = 30.0
TAIL_FADE_MS: float = 15.0


def validate_tail_sec(tail_sec: float | None) -> float | None:
    """Validate optional ``tail_sec`` duration (must be finite and non-negative)."""
    if tail_sec is None:
        return None
    val = float(tail_sec)
    if not math.isfinite(val) or val < 0.0:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"tail_sec must be a non-negative finite duration in seconds; got {tail_sec}"
        )
    return val


def estimate_delay_tail_sec(
    delay_seconds: float,
    feedback: float,
    *,
    max_sec: float = _MAX_TAIL_SEC,
) -> float:
    """Estimate bounded deterministic -60 dB decay tail for a feedback delay."""
    d = max(0.0, float(delay_seconds))
    if d <= 0.0:
        return 0.0
    fb = float(np.clip(feedback, 0.0, 0.99))
    if fb <= 1e-6:
        return min(float(max_sec), d)
    repeats = math.ceil(-3.0 / math.log10(fb))
    return min(float(max_sec), max(d, repeats * d))


def resolve_tail_samples(
    n: int,
    *,
    natural_tail_samples: int,
    preserve_tail: bool,
    tail_sec: float | None,
    is_iir: bool = False,
    sample_rate: int = SAMPLE_RATE,
    max_tail_sec: float = _MAX_TAIL_SEC,
) -> tuple[int, bool]:
    """Resolve ``(out_len, apply_fade)`` for a reverb or delay processor.

    - ``tail_sec`` (if not ``None``) must be finite and non-negative; it extends
      output by ``min(max_tail_sec, tail_sec)`` seconds (or up to ``n + nat`` for
      FIR convolution) and applies a wet fade-out whenever truncated.
    - ``preserve_tail=True`` extends output by up to ``min(nat, max_tail_sec * sr)``.
    - Default (``preserve_tail=False`` and ``tail_sec=None``) keeps length ``n``
      and flags ``apply_fade=True`` whenever a non-zero tail is truncated.
    """
    if tail_sec is not None:
        val = float(tail_sec)
        if not math.isfinite(val) or val < 0.0:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                f"tail_sec must be a non-negative finite duration in seconds; got {tail_sec}"
            )
        capped = min(val, float(max_tail_sec))
        tail_samps = round(capped * float(sample_rate))
        if is_iir:
            return n + tail_samps, (natural_tail_samples > 0)
        full_len = n + max(0, int(natural_tail_samples))
        out_len = min(full_len, n + tail_samps)
        return out_len, (out_len < full_len)
    nat = min(
        max(0, int(natural_tail_samples)),
        round(float(max_tail_sec) * float(sample_rate)),
    )
    if preserve_tail:
        if is_iir:
            return n + nat, (nat > 0)
        full_len = n + max(0, int(natural_tail_samples))
        out_len = min(full_len, n + nat)
        return out_len, (out_len < full_len)
    return n, (natural_tail_samples > 0)


def pad_dry_to_length(dry: np.ndarray, out_len: int) -> np.ndarray:
    """Zero-pad ``(C, N)`` dry audio to ``out_len`` if ``out_len > N``."""
    n = dry.shape[1]
    if out_len <= n:
        return dry
    out = np.zeros((dry.shape[0], out_len), dtype=dry.dtype)
    out[:, :n] = dry
    return out


def apply_tail_fade_out(
    arr: np.ndarray,
    *,
    fade_ms: float = 15.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a raised-cosine fade-out reaching exact 0.0 at the final sample."""
    n = arr.shape[-1]
    if n == 0:
        return arr
    if not arr.flags.writeable:
        arr = arr.copy()
    fade_len = min(max(1, round(float(fade_ms) * 0.001 * float(sample_rate))), n)
    if fade_len == 1:
        arr[..., -1] = 0.0
        return arr
    u = np.linspace(0.0, math.pi, fade_len, dtype=np.float64)
    ramp = (0.5 * (1.0 + np.cos(u))).astype(arr.dtype)
    ramp[-1] = 0.0
    if arr.ndim == 1:
        arr[-fade_len:] *= ramp
    else:
        arr[:, -fade_len:] *= ramp[np.newaxis, :]
    return arr


# ------------------------------------------------------------------ Fractional-Delay Waveguide & Comb


def _karplus_strong_waveguide_kernel(
    excitation: np.ndarray,
    n_samples: int,
    d_int: int,
    lp_a: float,
    damping: float,
    c_ap: float,
    flush_thresh: float,
) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float64)
    buf_len = d_int + 2
    ring = np.zeros(buf_len, dtype=np.float64)
    ex_len = excitation.shape[0]
    w_idx = 0
    lp_prev = 0.0
    ap_x_prev = 0.0
    ap_y_prev = 0.0
    one_minus_a = 1.0 - lp_a
    for i in range(n_samples):
        r_idx = w_idx - d_int
        if r_idx < 0:
            r_idx += buf_len
        delayed = ring[r_idx]
        # 1st-order Thiran allpass fractional delay
        ap_out = c_ap * delayed + ap_x_prev - c_ap * ap_y_prev
        ap_x_prev = delayed
        ap_y_prev = ap_out
        if abs(ap_y_prev) < flush_thresh:
            ap_y_prev = 0.0
        # 1-zero loop lowpass + damping
        lp_out = (one_minus_a * ap_out + lp_a * lp_prev) * damping
        lp_prev = ap_out
        if abs(lp_out) < flush_thresh:
            lp_out = 0.0
        val = lp_out
        if i < ex_len:
            val += excitation[i]
        ring[w_idx] = val
        w_idx += 1
        if w_idx >= buf_len:
            w_idx = 0
        out[i] = val
    return out


def karplus_strong_waveguide(
    excitation: np.ndarray,
    freq_hz: float,
    *,
    n_samples: int,
    damping: float = 0.996,
    brightness: float = 0.5,
    sample_rate: int = SAMPLE_RATE,
    onset_fade_ms: float = 1.5,
) -> np.ndarray:
    """Fractional-delay Karplus-Strong waveguide with Thiran allpass and loop-LP phase compensation.

    - Exact loop delay ``sample_rate / freq_hz`` compensated for the 1-zero loop
      lowpass phase delay and split into integer delay ``D`` plus fractional
      Thiran allpass offset ``eta in [0.5, 1.5)``.
    - Flushes subnormals and applies a raised-cosine onset fade-in starting at ``out[0] == 0.0``.
    """
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    ex = np.ascontiguousarray(np.asarray(excitation, dtype=np.float64).reshape(-1))
    f0 = float(np.clip(freq_hz, 20.0, 0.42 * float(sample_rate)))
    damp = float(np.clip(damping, 0.5, 0.9999))
    bright = float(np.clip(brightness, 0.0, 1.0))
    lp_a = 0.5 * (1.0 - bright)

    # Exact phase delay of 1-zero lowpass H(z) = (1 - lp_a) + lp_a * z^-1 at w0
    w0 = 2.0 * math.pi * f0 / float(sample_rate)
    phase_delay_lp = (
        math.atan2(lp_a * math.sin(w0), (1.0 - lp_a) + lp_a * math.cos(w0)) / w0
        if w0 > 1e-9
        else lp_a
    )
    total_delay = float(sample_rate) / f0
    rem_delay = max(1.5, total_delay - phase_delay_lp)
    d_int = max(1, math.floor(rem_delay - 0.5))
    eta = rem_delay - float(d_int)
    c_ap = (1.0 - eta) / (1.0 + eta)

    kernel = _get_jit_kernel(_karplus_strong_waveguide_kernel)
    raw = np.asarray(
        kernel(ex, n, d_int, lp_a, damp, c_ap, float(SILENCE_FLUSH_THRESHOLD)),
        dtype=np.float64,
    )
    out = flush_subnormals(raw).astype(np.float32)
    if onset_fade_ms > 0.0:
        out = apply_onset_micro_ramp(
            out, ramp_ms=onset_fade_ms, sample_rate=sample_rate
        )
    return out


def _fractional_comb_1d_kernel(
    x: np.ndarray,
    d_int: int,
    c_ap: float,
    feedback: float,
    feedforward: float,
    flush_thresh: float,
) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    buf_len = d_int + 2
    ring_x = np.zeros(buf_len, dtype=np.float64)
    ring_y = np.zeros(buf_len, dtype=np.float64)
    w_idx = 0
    apx_x_prev = 0.0
    apx_y_prev = 0.0
    apy_x_prev = 0.0
    apy_y_prev = 0.0
    use_ap = abs(c_ap) > 1e-12
    for i in range(n):
        r_idx = w_idx - d_int
        if r_idx < 0:
            r_idx += buf_len
        dx = ring_x[r_idx]
        dy = ring_y[r_idx]
        if use_ap:
            dx_f = c_ap * dx + apx_x_prev - c_ap * apx_y_prev
            apx_x_prev = dx
            apx_y_prev = dx_f
            if abs(apx_y_prev) < flush_thresh:
                apx_y_prev = 0.0
            dy_f = c_ap * dy + apy_x_prev - c_ap * apy_y_prev
            apy_x_prev = dy
            apy_y_prev = dy_f
            if abs(apy_y_prev) < flush_thresh:
                apy_y_prev = 0.0
        else:
            dx_f = dx
            dy_f = dy
        xi = x[i]
        yi = xi + feedforward * dx_f + feedback * dy_f
        if abs(yi) < flush_thresh:
            yi = 0.0
        ring_x[w_idx] = xi
        ring_y[w_idx] = yi
        w_idx += 1
        if w_idx >= buf_len:
            w_idx = 0
        out[i] = yi
    return out


def fractional_comb_filter(
    x: np.ndarray,
    delay_samples: float,
    feedback: float,
    *,
    feedforward: float = 0.0,
) -> np.ndarray:
    """Fractional-delay tuned comb filter supporting 1-D ``(N,)`` and 2-D ``(C, N)`` arrays."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    is_1d = arr.ndim == 1
    work = arr[np.newaxis, :] if is_1d else arr
    fb = float(np.clip(feedback, -0.98, 0.98))
    ff = float(np.clip(feedforward, -1.0, 1.0))
    delay_f = max(1.0, float(delay_samples))
    nearest = round(delay_f)
    if abs(delay_f - nearest) < 1e-6 or delay_f < 1.5:
        d_int = max(1, int(nearest))
        c_ap = 0.0
    else:
        d_int = max(1, math.floor(delay_f - 0.5))
        eta = delay_f - float(d_int)
        c_ap = (1.0 - eta) / (1.0 + eta)
    kernel = _get_jit_kernel(_fractional_comb_1d_kernel)
    out = np.empty_like(work, dtype=np.float32)
    for ch in range(work.shape[0]):
        ch_in = np.ascontiguousarray(work[ch], dtype=np.float64)
        res = np.asarray(
            kernel(ch_in, d_int, c_ap, fb, ff, float(SILENCE_FLUSH_THRESHOLD)),
            dtype=np.float64,
        )
        out[ch] = flush_subnormals(res).astype(np.float32)
    return out[0] if is_1d else out


# ------------------------------------------------------------------ 4x Oversampled PolyBLEP Oscillators


def _polyblep_residual(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    m1 = t < dt
    if np.any(m1):
        x = t[m1] / np.maximum(dt[m1], 1e-12)
        out[m1] = x + x - x * x - 1.0
    m2 = t > (1.0 - dt)
    if np.any(m2):
        x = (t[m2] - 1.0) / np.maximum(dt[m2], 1e-12)
        out[m2] = x * x + x + x + 1.0
    return out


def _expand_os_param(val: float | np.ndarray, n_base: int, factor: int) -> np.ndarray:
    n_os = n_base * factor
    if np.ndim(val) == 0:
        return np.full(n_os, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.size == n_os:
        return arr
    if arr.size == n_base:
        if factor == 1 or n_base <= 1:
            return np.resize(arr, n_os)
        xp = np.arange(n_base, dtype=np.float64)
        xq = np.linspace(0.0, float(n_base - 1), n_os, dtype=np.float64)
        return np.interp(xq, xp, arr)
    xp = np.linspace(0.0, 1.0, max(1, arr.size), dtype=np.float64)
    xq = np.linspace(0.0, 1.0, n_os, dtype=np.float64)
    return np.interp(xq, xp, arr)


def _polyblep_square_bank_os_kernel(
    freqs: np.ndarray,
    weights: np.ndarray,
    n_os: int,
    sr_os: float,
) -> np.ndarray:
    """Fuse multi-oscillator weighted oversampled PolyBLEP square bank into one pass."""
    out = np.zeros(n_os, dtype=np.float32)
    n_osc = freqs.shape[0]
    inv_sr_os = 1.0 / sr_os
    for k in range(n_osc):
        w = weights[k]
        if w == 0.0:
            continue
        dt = freqs[k] * inv_sr_os
        if dt < 1e-12:
            dt = 1e-12
        elif dt > 0.49:
            dt = 0.49
        inv_dt = 1.0 / dt
        one_m_dt = 1.0 - dt
        ph = 0.0
        for i in range(n_os):
            t = ph
            y = 1.0 if t < 0.5 else -1.0
            if t < dt:
                x = t * inv_dt
                y += x + x - x * x - 1.0
            elif t > one_m_dt:
                x = (t - 1.0) * inv_dt
                y += x * x + x + x + 1.0
            t2 = t - 0.5
            if t2 < 0.0:
                t2 += 1.0
            if t2 < dt:
                x = t2 * inv_dt
                y -= x + x - x * x - 1.0
            elif t2 > one_m_dt:
                x = (t2 - 1.0) * inv_dt
                y -= x * x + x + x + 1.0
            out[i] += np.float32(y * w)
            ph += dt
            if ph >= 1.0:
                ph -= 1.0
    return out


def polyblep_square_bank_os(
    freqs_hz: list[float] | tuple[float, ...] | np.ndarray,
    n_samples: int,
    *,
    weights: list[float] | tuple[float, ...] | np.ndarray | None = None,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Sum multiple (optionally weighted) oversampled PolyBLEP square oscillators before one decimation pass."""
    n_base = max(0, int(n_samples))
    if n_base == 0:
        return np.zeros(0, dtype=np.float32)
    f_arr = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).reshape(-1))
    if f_arr.size == 0:
        return np.zeros(n_base, dtype=np.float32)
    if weights is None:
        w_arr = np.ones(f_arr.size, dtype=np.float64)
    else:
        w_arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64).reshape(-1))
        if w_arr.size != f_arr.size:
            raise ParameterValidationError(
                f"polyblep_square_bank_os weights length ({w_arr.size}) must match freqs_hz ({f_arr.size})"
            )
    factor = validate_oversample(oversample)
    sr_os = float(sample_rate * factor)
    n_os = n_base * factor
    kernel = _get_jit_kernel(_polyblep_square_bank_os_kernel)
    if kernel is not _polyblep_square_bank_os_kernel:
        out_os = kernel(f_arr, w_arr, n_os, sr_os)
        return _decimate_os_1d(out_os, n_base, factor, sample_rate)
    acc = np.zeros(n_os, dtype=np.float64)
    idx = np.arange(n_os, dtype=np.float64)
    for f_hz, w in zip(f_arr, w_arr, strict=True):
        if w == 0.0:
            continue
        dt = float(np.clip(f_hz / sr_os, 1e-12, 0.49))
        t = np.remainder(idx * dt, 1.0)
        dt_arr = np.full(n_os, dt, dtype=np.float64)
        y = np.where(t < 0.5, 1.0, -1.0)
        y += _polyblep_residual(t, dt_arr)
        y -= _polyblep_residual(np.remainder(t - 0.5, 1.0), dt_arr)
        acc += y * float(w)
    return _decimate_os_1d(acc, n_base, factor, sample_rate)


def _decimate_os_1d(
    sig_os: np.ndarray, n_base: int, factor: int, sr: int
) -> np.ndarray:
    if factor <= 1:
        return sig_os[:n_base].astype(np.float32, copy=False)
    down = soxr.resample(
        np.ascontiguousarray(sig_os, dtype=np.float32),
        sr * factor,
        sr,
        quality="HQ",
    )
    if down.shape[0] < n_base:
        down = np.pad(down, (0, n_base - down.shape[0]))
    return np.ascontiguousarray(down[:n_base], dtype=np.float32)


def _polyblep_saw_os_scalar_kernel(
    dt: float,
    n_os: int,
    phase0: float,
) -> np.ndarray:
    out = np.empty(n_os, dtype=np.float32)
    ph = phase0 - math.floor(phase0)
    if dt <= 1e-12:
        val = np.float32(2.0 * ph - 1.0)
        for i in range(n_os):
            out[i] = val
        return out
    inv_dt = 1.0 / dt
    one_m_dt = 1.0 - dt
    for i in range(n_os):
        t = ph
        y = 2.0 * t - 1.0
        if t < dt:
            x = t * inv_dt
            y -= x + x - x * x - 1.0
        elif t > one_m_dt:
            x = (t - 1.0) * inv_dt
            y -= x * x + x + x + 1.0
        out[i] = np.float32(y)
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


def _polyblep_saw_os_array_kernel(
    dt_arr: np.ndarray,
    phase0: float,
) -> np.ndarray:
    n_os = dt_arr.shape[0]
    out = np.empty(n_os, dtype=np.float32)
    ph = phase0 - math.floor(phase0)
    for i in range(n_os):
        dt = dt_arr[i]
        t = ph
        y = 2.0 * t - 1.0
        if dt > 1e-12:
            if t < dt:
                x = t / dt
                y -= x + x - x * x - 1.0
            elif t > 1.0 - dt:
                x = (t - 1.0) / dt
                y -= x * x + x + x + 1.0
        out[i] = np.float32(y)
        ph += dt
        if ph >= 1.0:
            ph -= math.floor(ph)
    return out


def polyblep_saw_os(
    freq_hz: float | np.ndarray,
    n_samples: int,
    *,
    oversample: int = 4,
    phase0: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """4x oversampled PolyBLEP sawtooth oscillator with ``soxr`` decimation -> ``(N,)`` float32."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    factor = validate_oversample(oversample)
    sr_os = float(sample_rate * factor)
    n_os = n * factor
    if np.ndim(freq_hz) == 0:
        dt_val = float(np.clip(float(freq_hz), 0.0, 0.48 * sr_os)) / sr_os
        kernel_s = _get_jit_kernel(_polyblep_saw_os_scalar_kernel)
        if kernel_s is not _polyblep_saw_os_scalar_kernel:
            raw = kernel_s(dt_val, n_os, float(phase0))
            return _decimate_os_1d(raw, n, factor, sample_rate)
    f_os = np.clip(_expand_os_param(freq_hz, n, factor), 0.0, 0.48 * sr_os)
    dt = np.ascontiguousarray(f_os / sr_os, dtype=np.float64)
    kernel_a = _get_jit_kernel(_polyblep_saw_os_array_kernel)
    if kernel_a is not _polyblep_saw_os_array_kernel:
        raw = kernel_a(dt, float(phase0))
        return _decimate_os_1d(raw, n, factor, sample_rate)
    phase = (float(phase0) + np.cumsum(dt) - dt) % 1.0
    raw = 2.0 * phase - 1.0 - _polyblep_residual(phase, dt)
    return _decimate_os_1d(raw, n, factor, sample_rate)


def _polyblep_pulse_os_scalar_kernel(
    dt: float,
    pw: float,
    n_os: int,
    phase0: float,
) -> np.ndarray:
    out = np.empty(n_os, dtype=np.float32)
    ph = phase0 - math.floor(phase0)
    if dt <= 1e-12:
        val = np.float32(1.0 if ph < pw else -1.0)
        for i in range(n_os):
            out[i] = val
        return out
    inv_dt = 1.0 / dt
    one_m_dt = 1.0 - dt
    for i in range(n_os):
        t = ph
        y = 1.0 if t < pw else -1.0
        if t < dt:
            x = t * inv_dt
            y += x + x - x * x - 1.0
        elif t > one_m_dt:
            x = (t - 1.0) * inv_dt
            y += x * x + x + x + 1.0
        t2 = t - pw
        if t2 < 0.0:
            t2 += 1.0
        if t2 < dt:
            x = t2 * inv_dt
            y -= x + x - x * x - 1.0
        elif t2 > one_m_dt:
            x = (t2 - 1.0) * inv_dt
            y -= x * x + x + x + 1.0
        out[i] = np.float32(y)
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


def _polyblep_pulse_os_array_kernel(
    dt_arr: np.ndarray,
    pw_arr: np.ndarray,
    phase0: float,
) -> np.ndarray:
    n_os = dt_arr.shape[0]
    out = np.empty(n_os, dtype=np.float32)
    ph = phase0 - math.floor(phase0)
    for i in range(n_os):
        dt = dt_arr[i]
        pw = pw_arr[i]
        t = ph
        y = 1.0 if t < pw else -1.0
        if dt > 1e-12:
            if t < dt:
                x = t / dt
                y += x + x - x * x - 1.0
            elif t > 1.0 - dt:
                x = (t - 1.0) / dt
                y += x * x + x + x + 1.0
            t2 = t - pw
            if t2 < 0.0:
                t2 += 1.0
            if t2 < dt:
                x = t2 / dt
                y -= x + x - x * x - 1.0
            elif t2 > 1.0 - dt:
                x = (t2 - 1.0) / dt
                y -= x * x + x + x + 1.0
        out[i] = np.float32(y)
        ph += dt
        if ph >= 1.0:
            ph -= math.floor(ph)
    return out


def polyblep_pulse_os(
    freq_hz: float | np.ndarray,
    n_samples: int,
    *,
    duty: float | np.ndarray = 0.5,
    oversample: int = 4,
    phase0: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """4x oversampled PolyBLEP variable-duty pulse oscillator with ``soxr`` decimation."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    factor = validate_oversample(oversample)
    sr_os = float(sample_rate * factor)
    n_os = n * factor
    if np.ndim(freq_hz) == 0 and np.ndim(duty) == 0:
        dt_val = float(np.clip(float(freq_hz), 0.0, 0.48 * sr_os)) / sr_os
        pw_val = float(np.clip(float(duty), 0.02, 0.98))
        kernel_s = _get_jit_kernel(_polyblep_pulse_os_scalar_kernel)
        if kernel_s is not _polyblep_pulse_os_scalar_kernel:
            raw = kernel_s(dt_val, pw_val, n_os, float(phase0))
            return _decimate_os_1d(raw, n, factor, sample_rate)
    f_os = np.clip(_expand_os_param(freq_hz, n, factor), 0.0, 0.48 * sr_os)
    pw_os = np.ascontiguousarray(
        np.clip(_expand_os_param(duty, n, factor), 0.02, 0.98), dtype=np.float64
    )
    dt = np.ascontiguousarray(f_os / sr_os, dtype=np.float64)
    kernel_a = _get_jit_kernel(_polyblep_pulse_os_array_kernel)
    if kernel_a is not _polyblep_pulse_os_array_kernel:
        raw = kernel_a(dt, pw_os, float(phase0))
        return _decimate_os_1d(raw, n, factor, sample_rate)
    phase = (float(phase0) + np.cumsum(dt) - dt) % 1.0
    raw = np.where(phase < pw_os, 1.0, -1.0)
    raw = raw + _polyblep_residual(phase, dt)
    raw = raw - _polyblep_residual((phase - pw_os) % 1.0, dt)
    return _decimate_os_1d(raw, n, factor, sample_rate)


def polyblep_square_os(
    freq_hz: float | np.ndarray,
    n_samples: int,
    *,
    oversample: int = 4,
    phase0: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """4x oversampled PolyBLEP 50% duty square oscillator with ``soxr`` decimation."""
    return polyblep_pulse_os(
        freq_hz,
        n_samples,
        duty=0.5,
        oversample=oversample,
        phase0=phase0,
        sample_rate=sample_rate,
    )


def _hard_sync_saw_kernel(
    m_dt: np.ndarray,
    s_dt: np.ndarray,
) -> np.ndarray:
    n = m_dt.shape[0]
    out = np.empty(n, dtype=np.float64)
    pm = 0.0
    ps = 0.0
    pending_blep = 0.0
    just_reset = False
    for i in range(n):
        dm = m_dt[i]
        ds = s_dt[i]
        pm_next = pm + dm
        ps_next = ps + ds
        val = 2.0 * ps - 1.0 + pending_blep
        pending_blep = 0.0
        # Standard PolyBLEP at slave wrap (skip post-wrap if just reset; skip pre-wrap if master resets this step)
        if not just_reset and ps < ds and ds > 1e-12:
            x = ps / ds
            val -= x + x - x * x - 1.0
        elif pm_next < 1.0 and ps > 1.0 - ds and ds > 1e-12:
            x = (ps - 1.0) / ds
            val -= x * x + x + x + 1.0
        just_reset = False
        if pm_next >= 1.0:
            # Master wrapped: reset slave phase proportionally to sub-sample offset
            frac = (pm_next - 1.0) / max(dm, 1e-12)
            alpha = 1.0 - frac
            ps_raw = ps + ds * alpha
            if ps_raw > 1.0 + 1e-9:
                # Slave wrapped before master reset within this sample interval
                s_frac = (ps_raw - 1.0) / max(ds, 1e-12)
                val -= s_frac * s_frac
                ps_at_reset = ps_raw - math.floor(ps_raw)
            else:
                ps_at_reset = min(1.0, ps_raw)
            # Complete 2-sample PolyBLEP for downward step of height 2 * ps_at_reset
            val -= ps_at_reset * (frac * frac)
            pending_blep = ps_at_reset * (alpha * alpha)
            just_reset = True
            pm = pm_next - math.floor(pm_next)
            ps = (frac * ds) % 1.0
        else:
            pm = pm_next
            ps = ps_next - math.floor(ps_next)
        out[i] = val
    return out


def polyblep_hard_sync_saw_os(
    master_freq_hz: float | np.ndarray,
    slave_freq_hz: float | np.ndarray,
    n_samples: int,
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """4x oversampled hard-sync PolyBLEP sawtooth oscillator with ``soxr`` decimation."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    factor = validate_oversample(oversample)
    sr_os = float(sample_rate * factor)
    mf = np.clip(_expand_os_param(master_freq_hz, n, factor), 0.0, 0.48 * sr_os)
    sf = np.clip(_expand_os_param(slave_freq_hz, n, factor), 0.0, 0.48 * sr_os)
    kernel = _get_jit_kernel(_hard_sync_saw_kernel)
    raw = np.asarray(
        kernel(
            np.ascontiguousarray(mf / sr_os, dtype=np.float64),
            np.ascontiguousarray(sf / sr_os, dtype=np.float64),
        ),
        dtype=np.float64,
    )
    return _decimate_os_1d(raw, n, factor, sample_rate)


def one_pole_lowpass(
    x: np.ndarray,
    cutoff_hz: float,
    sr: int = SAMPLE_RATE,
    *,
    min_cutoff_hz: float = 20.0,
) -> np.ndarray:
    """One-pole exponential low-pass filter along the last axis (float32 output)."""
    from scipy.signal import lfilter

    fc = float(np.clip(cutoff_hz, min_cutoff_hz, 0.45 * sr))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    b = np.array([1.0 - a], dtype=np.float64)
    a_coef = np.array([1.0, -a], dtype=np.float64)
    return lfilter(b, a_coef, np.asarray(x, dtype=np.float64), axis=-1).astype(
        np.float32
    )


def one_pole_highpass(
    x: np.ndarray,
    cutoff_hz: float,
    sr: int = SAMPLE_RATE,
    *,
    min_cutoff_hz: float = 20.0,
) -> np.ndarray:
    """Complementary one-pole high-pass filter along the last axis (float32 output)."""
    return (x - one_pole_lowpass(x, cutoff_hz, sr, min_cutoff_hz=min_cutoff_hz)).astype(
        np.float32
    )


def fractional_delay_line(
    x: np.ndarray,
    delay_samples: float | np.ndarray,
    *,
    frac_dtype: Any = np.float64,
    output_dtype: Any = np.float32,
) -> np.ndarray:
    """Vectorized linear-interpolated fractional delay line on 1-D ``(N,)`` or 2-D ``(C, N)`` audio."""
    n = x.shape[-1]
    if n == 0:
        return np.zeros_like(x, dtype=output_dtype)
    idx = np.arange(n, dtype=np.float64) - np.asarray(delay_samples, dtype=np.float64)
    i0 = np.floor(idx).astype(np.int64)
    frac = (idx - i0).astype(frac_dtype, copy=False)
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    c0 = np.clip(i0, 0, n - 1)
    c1 = np.clip(i0 + 1, 0, n - 1)
    if x.ndim == 1:
        y0 = np.where(valid0, x[c0], 0.0)
        y1 = np.where(valid1, x[c1], 0.0)
        return ((1.0 - frac) * y0 + frac * y1).astype(output_dtype, copy=False)
    out = np.zeros_like(x, dtype=output_dtype)
    for ch in range(x.shape[0]):
        y0 = np.where(valid0, x[ch, c0], 0.0)
        y1 = np.where(valid1, x[ch, c1], 0.0)
        out[ch] = ((1.0 - frac) * y0 + frac * y1).astype(output_dtype, copy=False)
    return out


def _pitch_shift_ola_kernel(
    arr: np.ndarray,
    win: np.ndarray,
    r: float,
    grain: int,
    hop: int,
    min_chunk_len: int,
    norm_floor: float,
) -> np.ndarray:
    """Compiled float32 overlap-add pitch-shift kernel with float64 index precision."""
    n_ch = arr.shape[0]
    n = arr.shape[1]
    out = np.zeros((n_ch, n), dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)
    n_minus_1 = float(n - 1)
    n_max = n - 1
    pos = 0
    while pos < n:
        end = pos + grain
        end = min(end, n)
        length = end - pos
        if min_chunk_len > 0 and length < min_chunk_len:
            break
        for k in range(length):
            src = float(pos) + float(k) * r
            if src < 0.0:
                src = 0.0
            elif src > n_minus_1:
                src = n_minus_1
            i0 = int(src)
            i1 = i0 + 1
            i1 = min(i1, n_max)
            f = np.float32(src - float(i0))
            one_m_f = np.float32(1.0) - f
            w = win[k]
            dst = pos + k
            for ch in range(n_ch):
                seg = one_m_f * arr[ch, i0] + f * arr[ch, i1]
                out[ch, dst] += seg * w
            norm[dst] += w
        pos += hop
    nf = np.float32(norm_floor)
    for i in range(n):
        d = norm[i]
        d = max(d, nf)
        inv_d = np.float32(1.0) / d
        for ch in range(n_ch):
            out[ch, i] *= inv_d
    return out


def pitch_shift_overlap_add(
    x: np.ndarray,
    *,
    semitones: float | None = None,
    ratio: float | None = None,
    grain_size: int = 2048,
    min_grain: int = 256,
    min_samples: int = 16,
    norm_floor: float = 1e-6,
    work_dtype: Any = np.float32,
    min_chunk_len: int = 0,
    power_of_two_grain: bool = True,
    ratio_tol: float = 1e-4,
) -> np.ndarray:
    """Deterministic time-preserving granular overlap-add pitch shift on 1-D or 2-D audio."""
    n = x.shape[-1]
    if ratio is not None:
        r = float(ratio)
        if n < min_samples or abs(r - 1.0) < ratio_tol:
            return x.astype(np.float32, copy=True)
    else:
        st = 0.0 if semitones is None else float(semitones)
        if n < min_samples or abs(st) < ratio_tol:
            return x.astype(np.float32, copy=True)
        r = 2.0 ** (st / 12.0)

    if power_of_two_grain:
        grain = min(
            int(grain_size),
            max(int(min_grain), 1 << int(math.log2(max(int(min_grain), n // 4)))),
        )
    else:
        grain = min(int(grain_size), max(int(min_grain), n // 4))
    hop = max(32, grain // 4)
    is_1d = x.ndim == 1
    arr = np.ascontiguousarray(x[np.newaxis, :] if is_1d else x, dtype=np.float32)
    win = np.hanning(grain).astype(np.float32)

    kernel = _get_jit_kernel(_pitch_shift_ola_kernel)
    if kernel is not _pitch_shift_ola_kernel:
        res = np.asarray(
            kernel(
                arr,
                win,
                float(r),
                int(grain),
                int(hop),
                int(min_chunk_len),
                float(norm_floor),
            ),
            dtype=np.float32,
        )
        return res[0] if is_1d else res

    # Vectorized NumPy fallback when Numba is unavailable
    out = np.zeros_like(arr, dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)
    grid = np.arange(grain, dtype=np.float64) * r
    for pos in range(0, n, hop):
        end = min(n, pos + grain)
        length = end - pos
        if min_chunk_len > 0 and length < min_chunk_len:
            break
        src_idx = np.clip(pos + grid[:length], 0.0, float(n - 1))
        i0 = np.floor(src_idx).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        f = (src_idx - i0).astype(np.float32, copy=False)
        w = win[:length]
        seg = (np.float32(1.0) - f) * arr[:, i0] + f * arr[:, i1]
        out[:, pos:end] += seg * w[np.newaxis, :]
        norm[pos:end] += w
    norm = np.maximum(norm, np.float32(norm_floor))
    res = (out / norm[np.newaxis, :]).astype(np.float32, copy=False)
    return res[0] if is_1d else res


def convolve_stereo_ir(
    dry: np.ndarray,
    ir: np.ndarray,
    *,
    out_len: int | None = None,
    apply_fade: bool = False,
    sr: int = SAMPLE_RATE,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """FFT-convolve stereo ``dry`` with stereo ``ir``, optionally applying a tail fade-out."""
    from scipy.signal import fftconvolve

    n = dry.shape[1]
    target_n = n if out_len is None else max(1, int(out_len))
    full_n = n + max(0, ir.shape[1] - 1)
    out = np.zeros((2, target_n), dtype=np.float32)
    for ch in range(2):
        conv = fftconvolve(
            dry[ch].astype(np.float64), ir[ch].astype(np.float64), mode="full"
        )
        take = min(target_n, conv.shape[0])
        out[ch, :take] = conv[:take].astype(np.float32)
    if apply_fade and target_n < full_n:
        out = apply_tail_fade_out(out, sample_rate=sr, fade_ms=fade_ms)
    return out


def _supersaw_7voice_f32_kernel(
    freqs: np.ndarray,
    phases_a: np.ndarray,
    phases_b: np.ndarray,
    pan_l: np.ndarray,
    pan_r: np.ndarray,
    morph_b: float,
    inv_sr: float,
    n_samples: int,
) -> np.ndarray:
    out = np.zeros((2, n_samples), dtype=np.float32)
    n_v = freqs.shape[0]
    w_a = 1.0 - morph_b
    w_b = morph_b
    for v in range(n_v):
        f = float(freqs[v])
        dt_a = f * inv_sr
        if dt_a < 1e-6:
            dt_a = 1e-6
        elif dt_a > 0.49:
            dt_a = 0.49
        dt_b = 2.0 * f * inv_sr
        if dt_b < 1e-6:
            dt_b = 1e-6
        elif dt_b > 0.49:
            dt_b = 0.49
        inv_dt_a = 1.0 / dt_a
        inv_dt_b = 1.0 / dt_b
        pa = float(phases_a[v])
        pb = float(phases_b[v])
        gl = float(pan_l[v])
        gr = float(pan_r[v])
        for i in range(n_samples):
            # 2nd-order PolyBLEP saw A
            blep_a = 0.0
            if pa < dt_a:
                x = pa * inv_dt_a
                blep_a = x + x - x * x - 1.0
            elif pa > 1.0 - dt_a:
                x = (pa - 1.0) * inv_dt_a
                blep_a = x * x + x + x + 1.0
            saw_a = (2.0 * pa - 1.0) - blep_a

            # 2nd-order PolyBLEP saw B (octave up)
            blep_b = 0.0
            if pb < dt_b:
                x = pb * inv_dt_b
                blep_b = x + x - x * x - 1.0
            elif pb > 1.0 - dt_b:
                x = (pb - 1.0) * inv_dt_b
                blep_b = x * x + x + x + 1.0
            saw_b = (2.0 * pb - 1.0) - blep_b

            s = w_a * saw_a + w_b * saw_b
            out[0, i] += np.float32(s * gl)
            out[1, i] += np.float32(s * gr)

            pa += dt_a
            if pa >= 1.0:
                pa -= math.floor(pa)
            pb += dt_b
            if pb >= 1.0:
                pb -= math.floor(pb)
    return out


def supersaw_7voice_f32(
    freq_hz: float,
    detune_cents: float,
    morph_ab: float,
    stereo_spread: float,
    n_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fused float32 7-voice JP-8000 PolyBLEP supersaw stereo synthesizer."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)
    ratios = (-1.0, -0.62, -0.28, 0.0, 0.28, 0.62, 1.0)
    freqs = np.empty(7, dtype=np.float64)
    phases_a = np.empty(7, dtype=np.float64)
    phases_b = np.empty(7, dtype=np.float64)
    pan_l = np.empty(7, dtype=np.float64)
    pan_r = np.empty(7, dtype=np.float64)
    inv_2pi = 1.0 / (2.0 * math.pi)
    for idx, r in enumerate(ratios):
        freqs[idx] = float(freq_hz) * (2.0 ** (r * float(detune_cents) / 1200.0))
        phases_a[idx] = (idx * 0.9 * inv_2pi) % 1.0
        phases_b[idx] = (idx * 0.4 * inv_2pi) % 1.0
        pan = r * float(stereo_spread)
        ang = (pan + 1.0) * 0.25 * math.pi
        pan_l[idx] = math.cos(ang)
        pan_r[idx] = math.sin(ang)
    kernel = _get_jit_kernel(_supersaw_7voice_f32_kernel)
    return np.asarray(
        kernel(
            freqs,
            phases_a,
            phases_b,
            pan_l,
            pan_r,
            float(morph_ab) * 0.45,
            1.0 / float(sample_rate),
            n,
        ),
        dtype=np.float32,
    )


def _strings_ensemble_f32_kernel(
    freqs: np.ndarray,
    vib_rates: np.ndarray,
    pan_l: np.ndarray,
    pan_r: np.ndarray,
    w0: float,
    w1: float,
    w2: float,
    w3: float,
    inv_sr: float,
    n_samples: int,
) -> np.ndarray:
    out = np.zeros((2, n_samples), dtype=np.float32)
    n_p = freqs.shape[0]
    two_pi = 2.0 * math.pi
    for p_idx in range(n_p):
        w_f = two_pi * float(freqs[p_idx]) * inv_sr
        w_v = two_pi * float(vib_rates[p_idx]) * inv_sr
        v_off = float(p_idx)
        gl = float(pan_l[p_idx])
        gr = float(pan_r[p_idx])
        for i in range(n_samples):
            ph = w_f * i + 0.008 * math.sin(w_v * i + v_off)
            s1 = math.sin(ph)
            c1 = math.cos(ph)
            s2 = 2.0 * s1 * c1
            c2 = 2.0 * c1 * c1 - 1.0
            s3 = s2 * c1 + c2 * s1
            s4 = 2.0 * s2 * c2
            s = w0 * s1 + w1 * s2 + w2 * s3 + w3 * s4
            out[0, i] += np.float32(s * gl)
            out[1, i] += np.float32(s * gr)
    return out


def strings_ensemble_f32(
    freq_hz: float,
    detunes_cents: np.ndarray,
    pans: np.ndarray,
    bow_pressure: float,
    n_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fused float32 multi-player vibrato harmonic string ensemble stereo synthesizer."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)
    n_p = len(detunes_cents)
    freqs = np.empty(n_p, dtype=np.float64)
    vib_rates = np.empty(n_p, dtype=np.float64)
    pan_l = np.empty(n_p, dtype=np.float64)
    pan_r = np.empty(n_p, dtype=np.float64)
    for p_idx in range(n_p):
        freqs[p_idx] = float(freq_hz) * (2.0 ** (float(detunes_cents[p_idx]) / 1200.0))
        vib_rates[p_idx] = 4.6 + 0.35 * p_idx
        ang = (float(pans[p_idx]) + 1.0) * 0.25 * math.pi
        pan_l[p_idx] = math.cos(ang)
        pan_r[p_idx] = math.sin(ang)
    bp = float(bow_pressure)
    kernel = _get_jit_kernel(_strings_ensemble_f32_kernel)
    return np.asarray(
        kernel(
            freqs,
            vib_rates,
            pan_l,
            pan_r,
            1.0,
            0.45,
            0.25 * bp,
            0.14 * bp,
            1.0 / float(sample_rate),
            n,
        ),
        dtype=np.float32,
    )


def _vita_unison_warp_sample_f32_kernel(
    padded_table: np.ndarray,
    freqs: np.ndarray,
    pan_l: np.ndarray,
    pan_r: np.ndarray,
    mode_id: int,
    amt: float,
    fm_mod: np.ndarray,
    has_fm: int,
    inv_sr: float,
    n_samples: int,
) -> np.ndarray:
    out = np.zeros((2, n_samples), dtype=np.float32)
    tbl_n = padded_table.shape[0] - 1
    n_v = freqs.shape[0]
    p_exp = 0.5 + 3.5 * amt
    sync_mult = 1.0 + 5.0 * amt
    pivot = 0.5 - 0.42 * amt
    if pivot < 0.06:
        pivot = 0.06
    elif pivot > 0.94:
        pivot = 0.94
    inv_pivot = 0.5 / pivot
    inv_1m_pivot = 0.5 / (1.0 - pivot)
    steps = max(2.0, round(32.0 * (1.0 - 0.92 * amt)))
    inv_steps = 1.0 / steps
    fold_mult = (1.0 + 4.0 * amt) * 2.0
    sq_exp = 1.0 + 3.0 * amt
    pw = 0.5 - 0.44 * amt
    if pw < 0.05:
        pw = 0.05
    elif pw > 0.95:
        pw = 0.95

    for v in range(n_v):
        dt = float(freqs[v]) * inv_sr
        gl = float(pan_l[v])
        gr = float(pan_r[v])
        for i in range(n_samples):
            ph = dt * i
            if has_fm != 0:
                ph += float(fm_mod[i])
            f = ph - math.floor(ph)
            if mode_id == 0:
                w = max(1e-7, f) ** p_exp
            elif mode_id == 1:
                x = f * sync_mult
                w = x - math.floor(x)
            elif mode_id == 2:
                if f < pivot:
                    w = f * inv_pivot
                else:
                    w = 0.5 + (f - pivot) * inv_1m_pivot
            elif mode_id == 3:
                w = math.floor(f * steps) * inv_steps
            elif mode_id == 4:
                x = f * fold_mult
                x = x - 2.0 * math.floor(x * 0.5)
                w = abs(x - 1.0)
            elif mode_id == 5:
                c = f - 0.5
                sgn = 1.0 if c > 0.0 else (-1.0 if c < 0.0 else 0.0)
                w = 0.5 + sgn * ((abs(2.0 * c)) ** sq_exp) * 0.5
            elif mode_id == 6:
                w = 0.25 if f < pw else 0.75
            else:
                w = f
            pos = (w - math.floor(w)) * tbl_n
            idx = int(pos)
            if idx >= tbl_n:
                idx = 0
            frac = pos - idx
            s0 = float(padded_table[idx])
            s1 = float(padded_table[idx + 1])
            val = s0 + (s1 - s0) * frac
            out[0, i] += np.float32(val * gl)
            out[1, i] += np.float32(val * gr)
    return out


def vita_unison_warp_sample_f32(
    padded_table: np.ndarray,
    freqs: np.ndarray,
    pan_l: np.ndarray,
    pan_r: np.ndarray,
    warp_mode: str,
    warp_amount: float,
    fm_mod: np.ndarray | None,
    n_samples: int,
    sr_os: float,
) -> np.ndarray:
    """Fused float32 unison phase-warp + periodic wavetable interpolation + stereo pan kernel."""
    n = max(0, int(n_samples))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)
    tbl = np.ascontiguousarray(padded_table, dtype=np.float32)
    f_arr = np.ascontiguousarray(freqs, dtype=np.float64)
    pl_arr = np.ascontiguousarray(pan_l, dtype=np.float64)
    pr_arr = np.ascontiguousarray(pan_r, dtype=np.float64)
    mode_id = _WARP_MODE_IDS.get(warp_mode.lower(), -1)
    amt = float(np.clip(warp_amount, 0.0, 1.0))
    has_fm = 1 if fm_mod is not None else 0
    fm_arr = (
        np.ascontiguousarray(fm_mod, dtype=np.float32)
        if fm_mod is not None
        else np.zeros(1, dtype=np.float32)
    )
    kernel = _get_jit_kernel(_vita_unison_warp_sample_f32_kernel)
    return np.asarray(
        kernel(
            tbl, f_arr, pl_arr, pr_arr, mode_id, amt, fm_arr, has_fm, 1.0 / sr_os, n
        ),
        dtype=np.float32,
    )
