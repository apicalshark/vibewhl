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

# -480 dBFS: far above float64 subnormal boundary (~2.225e-308), yet far below
# float32 precision (~1e-7), 24-bit PCM (-144 dBFS), and BS.1770 (-70 LUFS).
ANTI_DENORMAL_OFFSET: float = 1e-24

# -400 dBFS: safely flushes filter residuals from ANTI_DENORMAL_OFFSET back to
# exact digital silence (0.0) while remaining 256 dB below 24-bit PCM noise.
SILENCE_FLUSH_THRESHOLD: float = 1e-20

_JIT_KERNEL_CACHE: dict[str, Any] = {}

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
}

__all__ = [
    "ANTI_DENORMAL_OFFSET",
    "SILENCE_FLUSH_THRESHOLD",
    "VALID_OVERSAMPLE_FACTORS",
    "VALID_WARP_MODES",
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
    "adsr_envelope",
    "asymmetric_smooth_axis1",
    "flush_subnormals",
    "measure_true_peak_dbtp",
    "normalize_stereo_array",
    "oversample_pad_length",
    "oversampled_process",
    "prepare_loudness_frames",
    "rbj_section_coeffs",
    "safe_lfilter",
    "safe_sosfilt",
    "safe_sosfiltfilt",
    "time_stretch",
    "timevarying_biquad_run",
    "validate_oversample",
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
        raise ValueError(
            f"Expected mono or stereo 2-D audio array, got shape {arr.shape}"
        )
    raise ValueError(
        f"Expected 1-D or 2-D audio array, got {arr.ndim}-D array with shape {arr.shape}"
    )


from vibewhl.core._denormal import (
    flush_subnormals,
    prepare_loudness_frames,
    safe_lfilter,
    safe_sosfilt,
    safe_sosfiltfilt,
)


def _get_jit_kernel(fn: Any) -> Any:
    """Lazily compile a module-level kernel once with Numba (cached), or fall back to Python."""
    key = fn.__qualname__
    cached = _JIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import numba
    except ImportError:
        _JIT_KERNEL_CACHE[key] = fn
        return fn
    compiled = numba.njit(cache=True)(fn)
    _JIT_KERNEL_CACHE[key] = compiled
    return compiled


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
            base_idx = np.arange(n, dtype=np.float64)
            out = np.vstack(
                [
                    np.interp(src_pos, base_idx, buf.data[ch].astype(np.float64))
                    for ch in range(2)
                ]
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

            return time_stretch_buffer(buf, float(rate), mode="complex_pro")
        mode = "complex"

    if mode not in VALID_WARP_MODES:
        raise ValueError(f"mode must be one of {VALID_WARP_MODES}, got {mode!r}")

    if isinstance(rate, np.ndarray):
        rate_arr = np.asarray(rate, dtype=np.float64)
        if rate_arr.ndim != 1 or rate_arr.shape[0] != buf.num_samples:
            raise ValueError(
                f"rate array must be 1-D with length {buf.num_samples}, got shape {rate_arr.shape}"
            )
        if buf.num_samples == 0:
            return AudioBuffer(buf.data.copy())
        if not np.all(np.isfinite(rate_arr)) or np.any(rate_arr <= 0.0):
            raise ValueError("rate array values must be finite and > 0")
        if bool(np.all(np.abs(rate_arr - 1.0) < 1e-4)):
            return AudioBuffer(buf.data.copy())
        stretch_arg: float | np.ndarray = (
            float(rate_arr[0])
            if float(np.max(rate_arr) - np.min(rate_arr)) < 1e-6
            else rate_arr
        )
    else:
        scalar_rate = float(rate)
        if not math.isfinite(scalar_rate) or scalar_rate <= 0.0:
            raise ValueError(f"rate must be > 0, got {rate}")
        if buf.num_samples == 0 or abs(scalar_rate - 1.0) < 1e-4:
            return AudioBuffer(buf.data.copy())
        stretch_arg = scalar_rate

    if mode == "repitch":
        return _varispeed_stretch(buf, stretch_arg)

    if buf.num_samples < 256:
        return _varispeed_stretch(buf, stretch_arg)

    import pedalboard

    preset = _RUBBERBAND_WARP_PRESETS[mode]
    stereo_in = np.ascontiguousarray(buf.data, dtype=np.float32)
    out = pedalboard.time_stretch(
        stereo_in,
        samplerate=float(SAMPLE_RATE),
        stretch_factor=stretch_arg,
        high_quality=True,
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
        raise ValueError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}"
        )
    factor = int(oversample)
    if factor not in VALID_OVERSAMPLE_FACTORS:
        raise ValueError(
            f"oversample must be one of {VALID_OVERSAMPLE_FACTORS}, got {oversample!r}"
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
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    oversample: int = 4,
    sample_rate: int = SAMPLE_RATE,
    quality: str = "HQ",
    frames_first: bool = False,
) -> np.ndarray:
    """Process a `(channels, frames)` buffer through a nonlinear callback with `soxr` oversampling.

    - Operates in canonical `float32` buffers (matching ADR 0001) and supports any 2D
      `(channels, frames)` layout, including batched multi-band `(num_bands * 2, N)` inputs.
    - Supports `oversample` in `(1, 2, 4, 8)` (`1` runs `fn` directly at 1x sample rate).
    - Short-circuits silent inputs (RMS <= 1e-12, accumulated in `float64`) to exact zeros
      without resampling.
    - When `frames_first=True`, invokes `fn` directly on the contiguous `(frames, channels)`
      `float32` buffer produced by `soxr.resample`, avoiding full-rate transpose copies.
    - Reflection-pads buffer edges before upsampling and trims after downsampling to
      prevent `soxr` boundary click transients, returning the exact input length `N`.
    """
    factor = validate_oversample(oversample)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (channels, frames) array, got shape {arr.shape}")
    n = arr.shape[1]
    if arr.size == 0:
        return np.empty_like(arr, dtype=np.float32)

    if _rms_float64(arr) <= _SILENCE_RMS_THRESHOLD:
        return np.zeros_like(arr, dtype=np.float32)

    if factor == 1:
        if frames_first:
            frames_in = np.ascontiguousarray(arr.T, dtype=np.float32)
            out_frames = np.asarray(fn(frames_in), dtype=np.float32)
            return np.ascontiguousarray(out_frames.T, dtype=np.float32)
        out = np.asarray(fn(arr), dtype=np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)

    pad = oversample_pad_length(n, factor)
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
        shaped_frames = np.asarray(fn(up_frames), dtype=np.float32)
        if not shaped_frames.flags.c_contiguous:
            shaped_frames = np.ascontiguousarray(shaped_frames, dtype=np.float32)
    else:
        up_ch = np.ascontiguousarray(up_frames.T, dtype=np.float32)
        shaped_ch = np.asarray(fn(up_ch), dtype=np.float32)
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
            env[a_end:d_end] = 1.0 - (1.0 - sus) * (1.0 - np.exp(-4.0 * t))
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
                env[gate_end:r_end] = rel_start_val * np.exp(-5.0 * t).astype(
                    np.float32
                )
        else:
            lin = np.linspace(1.0, 0.0, seg_n, dtype=np.float32)
            env[gate_end:r_end] = rel_start_val * (lin * np.sqrt(lin))
    return env
