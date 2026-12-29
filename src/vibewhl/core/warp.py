"""Unified elastic audio engine: stereo phase-locked time-stretching, warp modes, and formant pitch.

Pure-Python DSP built on numpy, scipy, soxr, and lazily-imported librosa (ADR 0005).
Every public function operates on and returns canonical stereo ``(2, N)`` ``float32``
48 kHz :class:`~vibewhl.core.buffer.AudioBuffer` instances.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    ParameterValidationError,
    validate_finite_float,
)

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline

WarpMode = Literal["beats", "tones", "texture", "complex", "complex_pro", "repitch"]
VALID_WARP_MODES: tuple[WarpMode, ...] = (
    "beats",
    "tones",
    "texture",
    "complex",
    "complex_pro",
    "repitch",
)

_ANALYSIS_CACHE_MAX = 32
_ONSET_CACHE_LOCK = threading.Lock()
_ONSET_CACHE: OrderedDict[tuple[bytes, int, int, int], tuple[int, ...]] = OrderedDict()
_STFT_CACHE_LOCK = threading.Lock()
_STFT_CACHE: OrderedDict[tuple[bytes, int, int, int], tuple[np.ndarray, np.ndarray]] = (
    OrderedDict()
)


@dataclass(frozen=True)
class WarpMarker:
    """Beat-anchored warp marker mapping ``source_sec`` to clip-relative ``dest_beat``."""

    source_sec: float
    dest_beat: float

    def __post_init__(self) -> None:
        src = validate_finite_float("source_sec", self.source_sec, min_value=0.0)
        dst = validate_finite_float("dest_beat", self.dest_beat, min_value=0.0)
        object.__setattr__(self, "source_sec", src)
        object.__setattr__(self, "dest_beat", dst)

    def to_dict(self) -> dict[str, float]:
        """Serialize this warp marker to a JSON-safe dictionary."""
        return {
            "source_sec": float(self.source_sec),
            "dest_beat": float(self.dest_beat),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WarpMarker:
        """Reconstruct a :class:`WarpMarker` from a serialized dictionary."""
        return cls(
            source_sec=float(data["source_sec"]),
            dest_beat=float(data["dest_beat"]),
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize this warp marker to a JSON string."""
        import json

        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


def validate_warp_mode(mode: str) -> WarpMode:
    """Validate and normalize a warp mode string."""
    norm = str(mode).strip().lower()
    if norm not in VALID_WARP_MODES:
        valid = ", ".join(VALID_WARP_MODES)
        raise ParameterValidationError(
            f"Unknown warp_mode {mode!r}; expected one of: {valid}",
            parameter="warp_mode",
            value=mode,
            hint=f"Choose a valid warp mode from: {valid}.",
        )
    return norm  # type: ignore[return-value]


def _buffer_fingerprint(data: np.ndarray) -> bytes:
    """Fast content digest for bounding analysis cache lookups."""
    arr = np.ascontiguousarray(data, dtype=np.float32)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.digest()


def _compute_stft_cached(
    data: np.ndarray, n_fft: int, hop: int, *, use_cache: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Compute and optionally cache stereo float32/complex64 STFT ``(S_left, S_right)``."""
    key: tuple[bytes, int, int, int] | None = None
    if use_cache:
        fp = _buffer_fingerprint(data)
        key = (fp, int(n_fft), int(hop), int(data.shape[1]))
        with _STFT_CACHE_LOCK:
            cached = _STFT_CACHE.get(key)
            if cached is not None:
                _STFT_CACHE.move_to_end(key)
                return cached

    import scipy.signal

    noverlap = n_fft - hop
    _, _, s_l = scipy.signal.stft(
        data[0].astype(np.float32, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    _, _, s_r = scipy.signal.stft(
        data[1].astype(np.float32, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    result = (
        s_l.astype(np.complex64, copy=False),
        s_r.astype(np.complex64, copy=False),
    )
    if key is not None:
        with _STFT_CACHE_LOCK:
            _STFT_CACHE[key] = result
            _STFT_CACHE.move_to_end(key)
            while len(_STFT_CACHE) > _ANALYSIS_CACHE_MAX:
                _STFT_CACHE.popitem(last=False)
    return result


def detect_onsets_cached(
    data: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    backtrack: bool = True,
    hop_length: int = 512,
) -> tuple[int, ...]:
    """Detect onset sample indices on stereo ``(2, N)`` audio with bounded caching.

    Lazily imports ``librosa`` inside the function to preserve ADR 0005 import order.
    """
    n = int(data.shape[1])
    if n < 2048:
        return ()
    hop = max(1, int(hop_length))
    fp = _buffer_fingerprint(data)
    key = (fp, int(sample_rate), 1 if backtrack else 0, hop)
    with _ONSET_CACHE_LOCK:
        cached = _ONSET_CACHE.get(key)
        if cached is not None:
            _ONSET_CACHE.move_to_end(key)
            return cached

    import librosa

    mono = 0.5 * (data[0].astype(np.float32) + data[1].astype(np.float32))
    onsets = librosa.onset.onset_detect(
        y=mono,
        sr=int(sample_rate),
        hop_length=hop,
        units="samples",
        backtrack=backtrack,
    )
    pts = tuple(sorted({int(x) for x in onsets if 0 < int(x) < n}))
    with _ONSET_CACHE_LOCK:
        _ONSET_CACHE[key] = pts
        _ONSET_CACHE.move_to_end(key)
        while len(_ONSET_CACHE) > _ANALYSIS_CACHE_MAX:
            _ONSET_CACHE.popitem(last=False)
    return pts


def _choose_fft_params(
    num_samples: int, preferred_n_fft: int = 2048
) -> tuple[int, int]:
    """Choose a power-of-2 FFT size <= ``num_samples`` and hop length."""
    n_fft = preferred_n_fft
    while n_fft > 64 and n_fft > num_samples:
        n_fft //= 2
    n_fft = (
        max(64, min(n_fft, num_samples)) if num_samples >= 64 else max(16, num_samples)
    )
    hop = max(1, n_fft // 4)
    return n_fft, hop


_PV_FRAME_CHUNK = 512


def _stretch_stft_phase_locked(
    s_l: np.ndarray,
    s_r: np.ndarray,
    n_fft: int,
    hop: int,
    rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked stereo phase-locked STFT time-stretching in float32/complex64.

    Uses complex64 cross-product phasors and unit IPD multiplication in fixed
    frame chunks to avoid float64 trig loops and bound peak memory.
    """
    n_bins, n_frames = s_l.shape
    out_frames = max(2, math.ceil((n_frames - 1) / float(rate)) + 1)
    t_steps = np.linspace(0.0, float(n_frames - 1), num=out_frames, dtype=np.float64)
    i0_all = np.floor(t_steps).astype(np.intp)
    i1_all = np.minimum(i0_all + 1, n_frames - 1)
    alpha_all = (t_steps - i0_all).astype(np.float32)

    omega = (2.0 * np.pi / float(n_fft)) * np.arange(n_bins, dtype=np.float64)
    exp_adv = np.exp(1j * omega * float(hop)).astype(np.complex64)  # (n_bins,)

    s_l_c = s_l.astype(np.complex64, copy=False)
    s_r_c = s_r.astype(np.complex64, copy=False)
    mag_l = np.abs(s_l_c)
    mag_r = np.abs(s_r_c)

    out_l = np.empty((n_bins, out_frames), dtype=np.complex64)
    out_r = np.empty((n_bins, out_frames), dtype=np.complex64)

    f32_eps = np.float32(1e-12)
    f32_one = np.float32(1.0)
    c64_one = np.complex64(1.0 + 0.0j)

    # Initial unit phasors at frame 0
    m0_l = mag_l[:, 0]
    u_l_prev = np.where(
        m0_l > f32_eps, s_l_c[:, 0] / np.maximum(m0_l, f32_eps), c64_one
    )
    m0_r = mag_r[:, 0]
    u_r_0 = np.where(m0_r > f32_eps, s_r_c[:, 0] / np.maximum(m0_r, f32_eps), c64_one)
    last_u_ipd = (u_r_0 * np.conj(u_l_prev)).astype(np.complex64)

    out_l[:, 0] = mag_l[:, 0] * u_l_prev
    out_r[:, 0] = mag_r[:, 0] * (u_l_prev * last_u_ipd)

    for c_start in range(1, out_frames, _PV_FRAME_CHUNK):
        c_end = min(out_frames, c_start + _PV_FRAME_CHUNK)
        c_len = c_end - c_start

        i0 = i0_all[c_start:c_end]
        i1 = i1_all[c_start:c_end]
        a = alpha_all[c_start:c_end][np.newaxis, :]
        oma = f32_one - a

        ml = oma * mag_l[:, i0] + a * mag_l[:, i1]
        mr = oma * mag_r[:, i0] + a * mag_r[:, i1]

        # Complex64 cross-product phasor step: (s_l[i1]*conj(s_l[i0]) + s_r[i1]*conj(s_r[i0]))
        # already weights each channel by mag[i0]*mag[i1] and carries expected_advance + dphi.
        adv_mask = (i1 > i0)[np.newaxis, :]
        comb = s_l_c[:, i1] * np.conj(s_l_c[:, i0]) + s_r_c[:, i1] * np.conj(
            s_r_c[:, i0]
        )
        comb_abs = np.abs(comb)
        valid_step = adv_mask & (comb_abs > f32_eps)
        u_step = np.where(
            valid_step,
            comb / np.maximum(comb_abs, f32_eps),
            exp_adv[:, np.newaxis],
        ).astype(np.complex64, copy=False)

        # Cumulative unit phasor product across the chunk, normalized to prevent drift
        u_chunk = np.cumprod(u_step, axis=1)
        u_chunk *= u_l_prev[:, np.newaxis]
        u_abs = np.abs(u_chunk)
        u_chunk = np.where(
            u_abs > f32_eps, u_chunk / np.maximum(u_abs, f32_eps), c64_one
        ).astype(np.complex64, copy=False)
        u_l_prev = u_chunk[:, -1]

        # Unit IPD phasor with forward-fill across silent bins carried from previous chunk
        cross = oma * (s_r_c[:, i0] * np.conj(s_l_c[:, i0])) + a * (
            s_r_c[:, i1] * np.conj(s_l_c[:, i1])
        )
        cross_abs = np.abs(cross)
        has_both = cross_abs > f32_eps
        ipd_cand = np.empty((n_bins, c_len + 1), dtype=np.complex64)
        ipd_cand[:, 0] = last_u_ipd
        ipd_cand[:, 1:] = np.where(
            has_both, cross / np.maximum(cross_abs, f32_eps), c64_one
        )
        valid_ext = np.empty((n_bins, c_len + 1), dtype=bool)
        valid_ext[:, 0] = True
        valid_ext[:, 1:] = has_both
        idx_grid = np.broadcast_to(
            np.arange(c_len + 1, dtype=np.intp)[np.newaxis, :], valid_ext.shape
        )
        last_valid = np.maximum.accumulate(np.where(valid_ext, idx_grid, 0), axis=1)
        u_ipd = np.take_along_axis(ipd_cand, last_valid[:, 1:], axis=1)
        last_u_ipd = u_ipd[:, -1]

        out_l[:, c_start:c_end] = ml * u_chunk
        out_r[:, c_start:c_end] = mr * (u_chunk * u_ipd)

    return out_l, out_r


def _apply_cepstral_formant_envelope_stft(
    x_l: np.ndarray,
    x_r: np.ndarray,
    y_l: np.ndarray,
    y_r: np.ndarray,
    fft_n: int,
    *,
    formant_shift_semitones: float = 0.0,
    lifter_order: int = 44,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply cepstral formant envelope transfer directly in the STFT domain."""
    eps = np.float32(1e-7)
    order = min(int(lifter_order), fft_n // 4)
    lifter = np.zeros(fft_n, dtype=np.float32)
    lifter[0] = np.float32(1.0)
    if order > 1:
        taper = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, order, dtype=np.float64)))
        ).astype(np.float32)
        lifter[1 : 1 + order] = taper
        lifter[fft_n - order :] = taper[::-1]

    f_ratio = float(2.0 ** (float(formant_shift_semitones) / 12.0))
    n_bins = fft_n // 2 + 1

    mag_x = np.sqrt(np.float32(0.5) * (np.abs(x_l) ** 2 + np.abs(x_r) ** 2)) + eps
    mag_y = np.sqrt(np.float32(0.5) * (np.abs(y_l) ** 2 + np.abs(y_r) ** 2)) + eps

    cep_x = np.fft.irfft(np.log(mag_x), n=fft_n, axis=0)
    cep_y = np.fft.irfft(np.log(mag_y), n=fft_n, axis=0)

    env_x = np.fft.rfft(cep_x * lifter[:, np.newaxis], n=fft_n, axis=0).real.astype(
        np.float32
    )
    env_y = np.fft.rfft(cep_y * lifter[:, np.newaxis], n=fft_n, axis=0).real.astype(
        np.float32
    )

    n_x_frames = env_x.shape[1]
    n_y_frames = env_y.shape[1]
    if n_x_frames != n_y_frames and n_y_frames > 0:
        if n_x_frames <= 1:
            env_x = np.repeat(env_x, n_y_frames, axis=1)
        else:
            src_pos = np.linspace(
                0.0, float(n_x_frames - 1), n_y_frames, dtype=np.float64
            )
            lo_t = np.floor(src_pos).astype(np.int64)
            hi_t = np.minimum(lo_t + 1, n_x_frames - 1)
            frac_t = (src_pos - lo_t).astype(np.float32)[np.newaxis, :]
            env_x = (np.float32(1.0) - frac_t) * env_x[:, lo_t] + frac_t * env_x[
                :, hi_t
            ]

    if abs(f_ratio - 1.0) > 1e-4:
        bin_idx = np.arange(n_bins, dtype=np.float64)
        src_bins = np.clip(bin_idx / f_ratio, 0.0, float(n_bins - 1))
        lo = np.floor(src_bins).astype(np.int64)
        hi = np.minimum(lo + 1, n_bins - 1)
        frac = (src_bins - lo).astype(np.float32)[:, np.newaxis]
        target_env = (np.float32(1.0) - frac) * env_x[lo, :] + frac * env_x[hi, :]
    else:
        target_env = env_x

    gain_log = np.clip(target_env - env_y, np.float32(-3.2), np.float32(3.2))
    gain = np.exp(gain_log).astype(np.float32)
    return (y_l * gain).astype(np.complex64, copy=False), (y_r * gain).astype(
        np.complex64, copy=False
    )


def _istft_stereo_float32(
    out_l: np.ndarray, out_r: np.ndarray, n_fft: int, hop: int
) -> np.ndarray:
    """Invert a stereo complex64 STFT pair to a ``(2, M)`` float32 array."""
    import scipy.signal

    noverlap = n_fft - hop
    _, y_l = scipy.signal.istft(
        out_l.astype(np.complex64, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary=True,
    )
    _, y_r = scipy.signal.istft(
        out_r.astype(np.complex64, copy=False),
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary=True,
    )
    synth_len = min(len(y_l), len(y_r))
    return np.vstack(
        [
            y_l[:synth_len].astype(np.float32, copy=False),
            y_r[:synth_len].astype(np.float32, copy=False),
        ]
    )


def _stretch_complex_data(
    data: np.ndarray,
    rate: float,
    *,
    target_samples: int | None = None,
    preferred_n_fft: int = 2048,
    preserve_formants: bool = False,
    use_cache: bool = True,
) -> np.ndarray:
    """Stereo phase-locked STFT phase vocoder time-stretcher on ``(2, N)`` float32."""
    n = int(data.shape[1])
    dst_len = (
        int(target_samples)
        if target_samples is not None
        else max(1, round(n / float(rate)))
    )
    if n == 0 or dst_len <= 0:
        return np.zeros((2, max(0, dst_len)), dtype=np.float32)
    if abs(float(rate) - 1.0) <= 1e-6 and dst_len == n:
        return data.astype(np.float32, copy=True)

    # Pad very short segments symmetrically so STFT remains pitch-accurate
    # without falling back to pitch-shifting linear resampling.
    min_work_len = 256
    pad_left = 0
    pad_right = 0
    work = data
    if n < min_work_len:
        total_pad = min_work_len - n
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        pad_mode: Literal["reflect", "edge"] = "reflect" if n > 1 else "edge"
        work = np.pad(data, ((0, 0), (pad_left, pad_right)), mode=pad_mode)

    n_fft, hop = _choose_fft_params(work.shape[1], preferred_n_fft=preferred_n_fft)
    s_l, s_r = _compute_stft_cached(work, n_fft, hop, use_cache=use_cache)
    _n_bins, n_frames = s_l.shape
    if n_frames <= 1:
        # Degenerate single-frame case: pad/trim safely
        out = np.zeros((2, dst_len), dtype=np.float32)
        copy_n = min(n, dst_len)
        out[:, :copy_n] = data[:, :copy_n]
        return out

    work_dst_len = max(1, round(work.shape[1] / float(rate)))
    out_l, out_r = _stretch_stft_phase_locked(s_l, s_r, n_fft, hop, rate)
    if preserve_formants:
        out_l, out_r = _apply_cepstral_formant_envelope_stft(
            s_l, s_r, out_l, out_r, n_fft
        )

    y = _istft_stereo_float32(out_l, out_r, n_fft, hop)

    # Remove symmetric padding scaled by stretch factor
    if pad_left > 0 or pad_right > 0:
        crop_start = round(pad_left / float(rate))
        crop_end = crop_start + dst_len
        if crop_end <= y.shape[1]:
            y = y[:, crop_start:crop_end]
        else:
            y = y[:, crop_start:]
    else:
        y = y[:, :work_dst_len]

    out = _pad_or_trim_array(y, dst_len)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def _pad_or_trim_array(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Pad with zeros or trim ``(2, M)`` array to exact ``(2, target_len)``."""
    cur = int(arr.shape[1])
    if cur == target_len:
        return arr
    if cur > target_len:
        return arr[:, :target_len]
    out = np.zeros((2, target_len), dtype=arr.dtype)
    if cur > 0:
        out[:, :cur] = arr
    return out


def _stretch_repitch_data(
    data: np.ndarray, rate: float, *, target_samples: int | None = None
) -> np.ndarray:
    """Varispeed resampling via soxr VHQ (changes pitch proportionally with speed)."""
    n = int(data.shape[1])
    dst_len = (
        int(target_samples)
        if target_samples is not None
        else max(1, round(n / float(rate)))
    )
    if n == 0 or dst_len <= 0:
        return np.zeros((2, max(0, dst_len)), dtype=np.float32)
    if abs(float(rate) - 1.0) <= 1e-6 and dst_len == n:
        return data.astype(np.float32, copy=True)

    src_rate = max(1.0, float(SAMPLE_RATE) * float(rate))
    resampled_fc = soxr.resample(
        np.ascontiguousarray(data.T, dtype=np.float32),
        src_rate,
        float(SAMPLE_RATE),
        quality="VHQ",
    )
    out = np.ascontiguousarray(resampled_fc.T, dtype=np.float32)
    return _pad_or_trim_array(out, dst_len)


_WARP_RUBBERBAND_PRESETS: dict[str, dict[str, str | bool]] = {
    "beats": {
        "transient_mode": "crisp",
        "transient_detector": "percussive",
        "preserve_formants": False,
        "high_quality": False,
    },
    "tones": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "preserve_formants": True,
        "high_quality": False,
    },
    "texture": {
        "transient_mode": "smooth",
        "transient_detector": "soft",
        "preserve_formants": False,
        "high_quality": False,
    },
    "complex": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "preserve_formants": False,
        "high_quality": False,
    },
    "complex_pro": {
        "transient_mode": "mixed",
        "transient_detector": "compound",
        "preserve_formants": True,
        "high_quality": False,
    },
}


def _rubberband_process(
    data: np.ndarray,
    stretch_factor: float | np.ndarray,
    *,
    mode: str = "complex",
    pitch_semitones: float | np.ndarray = 0.0,
    preserve_formants: bool | None = None,
    high_quality: bool | None = None,
    target_samples: int | None = None,
) -> np.ndarray | None:
    """Run bundled ``pedalboard.time_stretch`` (Rubber Band) using shared warp presets.

    ``pitch_semitones`` may be a scalar float or a 1D ``float64`` curve whose length
    matches ``data.shape[1]``. Returns ``None`` if input is too short (< 256 samples)
    or Rubber Band fails so callers can fall back cleanly to the internal phase vocoder.
    """
    n = int(data.shape[1])
    if n < 256:
        return None

    import pedalboard

    preset = _WARP_RUBBERBAND_PRESETS.get(mode, _WARP_RUBBERBAND_PRESETS["complex"])
    eff_preserve_formants = (
        bool(preserve_formants)
        if preserve_formants is not None
        else bool(preset["preserve_formants"])
    )
    eff_high_quality = (
        bool(high_quality) if high_quality is not None else bool(preset["high_quality"])
    )

    pitch_arg: float | np.ndarray
    if isinstance(pitch_semitones, np.ndarray):
        pitch_arr = np.asarray(pitch_semitones, dtype=np.float64).reshape(-1)
        if pitch_arr.shape[0] != n:
            return None
        if not np.all(np.isfinite(pitch_arr)):
            pitch_arr = np.nan_to_num(pitch_arr, nan=0.0, posinf=0.0, neginf=0.0)
        pitch_arg = np.ascontiguousarray(pitch_arr, dtype=np.float64)
    else:
        pitch_arg = float(pitch_semitones)

    eff_transient_mode = str(preset["transient_mode"])
    if not eff_high_quality and eff_transient_mode == "mixed":
        eff_transient_mode = "smooth"

    stereo_in = np.ascontiguousarray(data, dtype=np.float32)
    try:
        out = pedalboard.time_stretch(
            stereo_in,
            samplerate=float(SAMPLE_RATE),
            stretch_factor=stretch_factor,
            pitch_shift_in_semitones=pitch_arg,
            high_quality=eff_high_quality,
            transient_mode=eff_transient_mode,
            transient_detector=str(preset["transient_detector"]),
            preserve_formants=eff_preserve_formants,
        )
    except Exception:  # noqa: BLE001
        return None
    out_arr = np.asarray(out, dtype=np.float32)
    if out_arr.ndim != 2 or out_arr.shape[0] != 2 or out_arr.shape[1] == 0:
        return None
    if not np.all(np.isfinite(out_arr)):
        out_arr = np.nan_to_num(out_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if target_samples is not None:
        out_arr = _pad_or_trim_array(out_arr, int(target_samples))
    return np.ascontiguousarray(out_arr, dtype=np.float32)


def time_stretch_buffer(
    buf: AudioBuffer,
    rate: float,
    *,
    mode: str = "complex",
    target_samples: int | None = None,
    high_quality: bool | None = None,
) -> AudioBuffer:
    """Time-stretch ``buf`` using the selected elastic warp mode.

    ``rate > 1.0`` plays faster (shorter); ``rate < 1.0`` plays slower (longer).
    Supported modes: ``'beats'``, ``'tones'``, ``'complex'``, ``'complex_pro'``, ``'repitch'``.
    Pitch-preserving modes use bundled ``pedalboard.time_stretch`` (Rubber Band) with
    safe sub-256-sample fallbacks; ``'repitch'`` stays on ``soxr`` VHQ varispeed.
    """
    r = validate_finite_float("rate", rate, strictly_positive=True)
    warp_mode = validate_warp_mode(mode)
    if buf.num_samples == 0:
        return AudioBuffer.silence(
            0 if target_samples is None else max(0, int(target_samples))
        )
    dst_len = (
        max(0, int(target_samples))
        if target_samples is not None
        else max(1, round(buf.num_samples / r))
    )
    if dst_len == 0:
        return AudioBuffer.silence(0)
    if abs(r - 1.0) <= 1e-6 and dst_len == buf.num_samples:
        return AudioBuffer(buf.data.copy())

    if warp_mode == "repitch":
        out = _stretch_repitch_data(buf.data, r, target_samples=dst_len)
        return AudioBuffer(out)

    rb_out = _rubberband_process(
        buf.data,
        r,
        mode=warp_mode,
        high_quality=high_quality,
        target_samples=dst_len,
    )
    if rb_out is not None:
        return AudioBuffer(rb_out)

    # Sub-256-sample / fallback path with level preservation
    out = _stretch_complex_data(
        buf.data,
        r,
        target_samples=dst_len,
        preserve_formants=(warp_mode == "complex_pro"),
    )
    return AudioBuffer(out)


def _apply_cepstral_formant_envelope(
    orig_data: np.ndarray,
    shifted_data: np.ndarray,
    *,
    formant_shift_semitones: float = 0.0,
    n_fft: int = 2048,
    lifter_order: int = 44,
) -> np.ndarray:
    """Transfer/shift the cepstral spectral envelope from ``orig_data`` onto ``shifted_data``.

    Preserves vocal/melodic formants when ``formant_shift_semitones == 0.0``, or warps
    the formant envelope frequency axis by ``2 ** (formant_shift_semitones / 12.0)``.
    """
    n_orig = int(orig_data.shape[1])
    out_n = int(shifted_data.shape[1])
    if n_orig < 16 or out_n < 16:
        return shifted_data.astype(np.float32, copy=True)

    fft_n, hop = _choose_fft_params(min(n_orig, out_n), preferred_n_fft=n_fft)
    if n_orig < fft_n:
        orig_data = np.pad(orig_data, ((0, 0), (0, fft_n - n_orig)))
    if out_n < fft_n:
        shifted_data = np.pad(shifted_data, ((0, 0), (0, fft_n - out_n)))

    x_l, x_r = _compute_stft_cached(orig_data, fft_n, hop, use_cache=False)
    y_l, y_r = _compute_stft_cached(shifted_data, fft_n, hop, use_cache=False)
    out_l_stft, out_r_stft = _apply_cepstral_formant_envelope_stft(
        x_l,
        x_r,
        y_l,
        y_r,
        fft_n,
        formant_shift_semitones=formant_shift_semitones,
        lifter_order=lifter_order,
    )
    out = _pad_or_trim_array(
        _istft_stereo_float32(out_l_stft, out_r_stft, fft_n, hop), out_n
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def pitch_shift_buffer(
    buf: AudioBuffer,
    semitones: float,
    *,
    detune_cents: float = 0.0,
    formant_shift: float | None = None,
    warp_mode: str = "complex",
    high_quality: bool | None = None,
) -> AudioBuffer:
    """Duration-preserving stereo pitch shift with optional cepstral formant preservation.

    - ``semitones`` + ``detune_cents / 100.0`` sets the musical pitch shift.
    - ``formant_shift=None`` applies standard pitch shifting (formants move with pitch).
    - ``formant_shift=0.0`` preserves the original vocal/melodic formant envelope.
    - Non-zero ``formant_shift`` shifts formants independently in semitones.
    """
    semi = validate_finite_float("semitones", semitones)
    cents = validate_finite_float("detune_cents", detune_cents)
    total_semis = semi + cents / 100.0
    if not math.isfinite(total_semis):
        raise ParameterValidationError(
            f"Pitch shift must be finite, got {total_semis}",
            parameter="semitones",
            value=total_semis,
        )
    if formant_shift is not None:
        validate_finite_float("formant_shift", formant_shift)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if abs(total_semis) < 1e-4 and (
        formant_shift is None or abs(float(formant_shift)) < 1e-4
    ):
        return AudioBuffer(buf.data.copy())

    stretch_mode = validate_warp_mode(warp_mode)
    if stretch_mode == "repitch":
        stretch_mode = "complex"

    n = buf.num_samples
    want_nonzero_formant = (
        formant_shift is not None and abs(float(formant_shift)) >= 1e-4
    )
    preserve_formants_rb = formant_shift is not None and not want_nonzero_formant

    if abs(total_semis) >= 1e-4:
        rb_shifted = _rubberband_process(
            buf.data,
            1.0,
            mode=stretch_mode,
            pitch_semitones=total_semis,
            preserve_formants=preserve_formants_rb,
            high_quality=high_quality,
            target_samples=n,
        )
        if rb_shifted is not None:
            shifted_data = rb_shifted
        else:
            # Sub-256-sample safe fallback
            ratio = float(2.0 ** (total_semis / 12.0))
            stretched_len = max(1, round(n * ratio))
            stretched_data = _stretch_complex_data(
                buf.data,
                1.0 / ratio,
                target_samples=stretched_len,
                preserve_formants=preserve_formants_rb,
            )
            shifted_data = _stretch_repitch_data(
                stretched_data, rate=ratio, target_samples=n
            )
            # Safe level compensation on short-buffer fallback
            in_rms = float(np.sqrt(np.mean(np.square(buf.data), dtype=np.float64)))
            out_rms = float(np.sqrt(np.mean(np.square(shifted_data), dtype=np.float64)))
            if in_rms > 1e-7 and out_rms > 1e-7:
                gain = float(np.clip(in_rms / out_rms, 0.25, 4.0))
                shifted_data = (shifted_data * np.float32(gain)).astype(
                    np.float32, copy=False
                )
    else:
        shifted_data = buf.data.copy()

    if want_nonzero_formant:
        assert formant_shift is not None
        pre_rms = float(np.sqrt(np.mean(np.square(shifted_data), dtype=np.float64)))
        shifted_data = _apply_cepstral_formant_envelope(
            buf.data,
            shifted_data,
            formant_shift_semitones=float(formant_shift),
        )
        post_rms = float(np.sqrt(np.mean(np.square(shifted_data), dtype=np.float64)))
        if pre_rms > 1e-7 and post_rms > 1e-7:
            gain = float(np.clip(pre_rms / post_rms, 0.25, 4.0))
            shifted_data = (shifted_data * np.float32(gain)).astype(
                np.float32, copy=False
            )

    return AudioBuffer(shifted_data)


def apply_warp_markers(
    buf: AudioBuffer,
    markers: Sequence[tuple[float, float]],
    *,
    mode: str = "complex",
    crossfade_samples: int = 256,
    high_quality: bool | None = None,
) -> AudioBuffer:
    """Piecewise time-warp with Hann overlap-add crossfades across warp boundaries.

    ``markers`` are ``(source_sec, dest_sec)`` tuples in non-decreasing source time
    and strictly increasing destination time.
    """
    if len(markers) < 2:
        raise ParameterValidationError(
            "AudioClip warp_markers requires at least 2 (source_sec, dest_sec) points",
            parameter="markers",
            value=len(markers),
            hint="Provide at least two (source_sec, dest_sec) warp markers.",
        )
    warp_mode = validate_warp_mode(mode)

    src_times = np.array([float(m[0]) for m in markers], dtype=np.float64)
    dst_times = np.array([float(m[1]) for m in markers], dtype=np.float64)
    if not np.all(np.isfinite(src_times)) or not np.all(np.isfinite(dst_times)):
        raise ParameterValidationError(
            "AudioClip warp_markers values must be finite",
            parameter="markers",
            hint="Ensure all marker timestamps are finite numbers.",
        )
    if (
        src_times[0] < 0.0
        or dst_times[0] < 0.0
        or np.any(np.diff(dst_times) <= 0.0)
        or np.any(np.diff(src_times) < 0.0)
    ):
        raise ParameterValidationError(
            "AudioClip warp_markers must be non-negative and increasing in source and dest time",
            parameter="markers",
            hint="Sort markers with non-decreasing source_sec >= 0 and strictly increasing dest_sec >= 0.",
        )

    out_len = round(float(dst_times[-1]) * SAMPLE_RATE)
    if out_len <= 0:
        return AudioBuffer.silence(0)
    if buf.num_samples == 0:
        return AudioBuffer.silence(out_len)

    n_segs = len(markers) - 1
    seg_bounds: list[tuple[int, int, int, int]] = []
    for i in range(n_segs):
        s0 = max(0, min(buf.num_samples, round(float(src_times[i]) * SAMPLE_RATE)))
        s1 = max(s0, min(buf.num_samples, round(float(src_times[i + 1]) * SAMPLE_RATE)))
        d0 = max(0, min(out_len, round(float(dst_times[i]) * SAMPLE_RATE)))
        d1 = max(d0, min(out_len, round(float(dst_times[i + 1]) * SAMPLE_RATE)))
        seg_bounds.append((s0, s1, d0, d1))

    # Fast single-segment path
    if n_segs == 1:
        s0, s1, d0, d1 = seg_bounds[0]
        src_len = s1 - s0
        dst_len = d1 - d0
        if src_len <= 0 or dst_len <= 0:
            return AudioBuffer.silence(out_len)
        piece = AudioBuffer(buf.data[:, s0:s1].copy())
        rate = src_len / float(dst_len)
        seg = time_stretch_buffer(
            piece,
            rate,
            mode=warp_mode,
            target_samples=dst_len,
            high_quality=high_quality,
        )
        out = np.zeros((2, out_len), dtype=np.float32)
        out[:, d0:d1] = seg.data
        return AudioBuffer(out)

    # Interior boundary overlap sizes (capped to avoid exceeding adjacent segment lengths).
    # All multi-segment warps (including pitch-preserving modes) stretch each segment at a
    # constant scalar rate with exact target length and blend boundaries via Hann overlap-add
    # so Rubber Band never accumulates variable-rate block lag or truncates trailing audio.
    max_ov = max(0, int(crossfade_samples))
    if warp_mode == "beats":
        # Keep beats crossfades tight enough to prevent transient smearing/double-triggering
        # while staying smooth and click-free across boundaries.
        max_ov = min(max_ov, 192)
    overlaps = [0] * (n_segs + 1)
    for b in range(1, n_segs):
        prev_dst = seg_bounds[b - 1][3] - seg_bounds[b - 1][2]
        next_dst = seg_bounds[b][3] - seg_bounds[b][2]
        overlaps[b] = min(max_ov, prev_dst // 2, next_dst // 2)

    out_acc = np.zeros((2, out_len), dtype=np.float64)
    weight_acc = np.zeros(out_len, dtype=np.float64)

    for i, (s0, s1, d0, d1) in enumerate(seg_bounds):
        src_len = s1 - s0
        dst_len = d1 - d0
        if src_len <= 0 or dst_len <= 0:
            continue

        rate = src_len / float(dst_len)
        ov_l = overlaps[i] // 2
        ov_r = overlaps[i + 1] - (overlaps[i + 1] // 2)

        # Extend destination placement symmetrically into neighbor overlap regions
        ext_d0 = max(0, d0 - ov_l)
        ext_d1 = min(out_len, d1 + ov_r)
        left_pad_dst = d0 - ext_d0
        right_pad_dst = ext_d1 - d1
        ext_dst_len = ext_d1 - ext_d0

        # Add extra steady-state analysis context around interior boundaries for
        # pitch-preserving modes so Rubber Band's STFT window is fully settled
        # across the Hann crossfade region, then trim the context back off.
        ctx_l = 1024 if (warp_mode != "repitch" and i > 0) else 0
        ctx_r = 1024 if (warp_mode != "repitch" and i < n_segs - 1) else 0
        total_dst_len = ctx_l + ext_dst_len + ctx_r

        # Extend source slice proportionally into adjacent context, zero-padding any
        # out-of-bounds context so marker alignment (s0 -> d0, s1 -> d1) stays exact.
        src_pad_l = round((left_pad_dst + ctx_l) * rate)
        src_pad_r = round((right_pad_dst + ctx_r) * rate)
        want_s0 = s0 - src_pad_l
        want_s1 = s1 + src_pad_r
        ext_s0 = max(0, want_s0)
        ext_s1 = min(buf.num_samples, want_s1)
        pad_pre = ext_s0 - want_s0
        pad_post = want_s1 - ext_s1

        raw_slice = buf.data[:, ext_s0:ext_s1].copy()
        if pad_pre > 0 or pad_post > 0:
            raw_slice = np.pad(
                raw_slice,
                ((0, 0), (pad_pre, pad_post)),
                mode="constant",
            )
        piece = AudioBuffer(raw_slice)
        ext_src_len = piece.num_samples
        ext_rate = ext_src_len / float(total_dst_len) if total_dst_len > 0 else rate
        if abs(ext_rate - 1.0) <= 1e-6 and ext_src_len == total_dst_len:
            stretched = piece.data.astype(np.float64, copy=False)
        else:
            stretched = time_stretch_buffer(
                piece,
                ext_rate,
                mode=warp_mode,
                target_samples=total_dst_len,
                high_quality=high_quality,
            ).data.astype(np.float64, copy=False)
        seg_data = stretched[:, ctx_l : ctx_l + ext_dst_len]

        # Build Hann overlap-add window: fades in over overlaps[i], fades out over overlaps[i+1]
        win = np.ones(ext_dst_len, dtype=np.float64)
        fade_in_n = min(overlaps[i], ext_dst_len)
        fade_out_n = min(overlaps[i + 1], ext_dst_len)
        if fade_in_n > 1:
            win[:fade_in_n] = 0.5 * (
                1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_n, dtype=np.float64))
            )
        if fade_out_n > 1:
            win[-fade_out_n:] *= 0.5 * (
                1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_n, dtype=np.float64))
            )

        out_acc[:, ext_d0:ext_d1] += seg_data * win[np.newaxis, :]
        weight_acc[ext_d0:ext_d1] += win

    nonzero = weight_acc > 1e-8
    out_acc[:, nonzero] /= weight_acc[np.newaxis, nonzero]
    return AudioBuffer(
        np.nan_to_num(out_acc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    )


def build_tempo_sync_markers(
    trimmed_seconds: float,
    source_bpm: float,
    start_beat: float,
    timeline: Timeline,
    *,
    step_beats: float = 0.25,
) -> list[tuple[float, float]]:
    """Build piecewise ``(source_sec, dest_sec)`` warp markers tracking ``timeline``.

    When ``timeline.tempo_points`` contains ramps or tempo changes across the clip's
    beat span, subdivides ramps at ``step_beats`` resolution and pins every tempo knot
    and integer beat boundary so rendered audio aligns within 1 sample of beat boundaries.
    """
    trimmed_s = validate_finite_float("trimmed_seconds", trimmed_seconds)
    if trimmed_s <= 0.0:
        return [(0.0, 0.0)]
    src_bpm = validate_finite_float("source_bpm", source_bpm, strictly_positive=True)
    start_b = validate_finite_float("start_beat", start_beat)
    step_b = validate_finite_float("step_beats", step_beats, strictly_positive=True)

    total_beats = trimmed_s * (src_bpm / 60.0)
    end_b = start_b + total_beats
    start_sec = timeline.beats_to_seconds(start_b)

    # Fast check: no tempo_points -> single segment
    if not timeline.tempo_points:
        dst_sec = timeline.beats_to_seconds(end_b) - start_sec
        return [(0.0, 0.0), (trimmed_s, float(dst_sec))]

    # Collect critical beat offsets inside [0, total_beats]
    knots: set[float] = {0.0, total_beats}
    for tp_beat, _ in timeline.tempo_points:
        rel = float(tp_beat) - start_b
        if 1e-9 < rel < total_beats - 1e-9:
            knots.add(rel)

    # Also include integer beat boundaries and subdivide tempo-ramp intervals
    step = max(0.0625, step_b)
    sorted_knots = sorted(knots)
    all_beats: set[float] = set(sorted_knots)

    for b0, b1 in pairwise(sorted_knots):
        # Check if tempo changes across [start_b + b0, start_b + b1]
        t0 = timeline.beats_to_seconds(start_b + b0)
        t1 = timeline.beats_to_seconds(start_b + b1)
        mid = 0.5 * (b0 + b1)
        t_mid = timeline.beats_to_seconds(start_b + mid)
        is_linear_const = abs((t_mid - t0) - 0.5 * (t1 - t0)) < 1e-7
        if not is_linear_const:
            n_sub = max(2, math.ceil((b1 - b0) / step))
            for k in range(1, n_sub):
                all_beats.add(b0 + (b1 - b0) * (k / float(n_sub)))
            # Always include exact integer beat boundaries inside ramps
            first_int = math.ceil(b0 + 1e-9)
            last_int = math.floor(b1 - 1e-9)
            for ib in range(first_int, last_int + 1):
                all_beats.add(float(ib))

    ordered = sorted(all_beats)
    markers: list[tuple[float, float]] = []
    sec_per_src_beat = 60.0 / float(source_bpm)
    for db in ordered:
        src_s = db * sec_per_src_beat
        dst_s = timeline.beats_to_seconds(start_b + db) - start_sec
        if markers and dst_s <= markers[-1][1] + 1e-9:
            continue
        markers.append((float(src_s), float(dst_s)))

    if len(markers) < 2:
        dst_sec = timeline.beats_to_seconds(end_b) - start_sec
        return [(0.0, 0.0), (float(trimmed_seconds), max(1e-6, float(dst_sec)))]
    return markers


def rebase_warp_markers(
    markers: Sequence[tuple[float, float]],
    window_start_dst: float,
    window_end_dst: float,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Clip and rebase ``(source_sec, dest)`` warp markers to ``[window_start_dst, window_end_dst]``.

    Returns ``(new_src_start_sec, new_src_end_sec, rebased_markers)`` where both
    source and destination coordinates in ``rebased_markers`` start at ``0.0``.
    """
    if len(markers) < 2:
        raise ParameterValidationError(
            "rebase_warp_markers requires at least 2 markers",
            parameter="markers",
            value=len(markers),
            hint="Provide at least two (source_sec, dest) warp markers.",
        )
    w_start = validate_finite_float("window_start_dst", window_start_dst)
    w_end = validate_finite_float("window_end_dst", window_end_dst)
    if w_end <= w_start:
        raise ParameterValidationError(
            f"window_end_dst ({window_end_dst}) must be > window_start_dst ({window_start_dst})",
            parameter="window_end_dst",
            value=window_end_dst,
        )

    src_arr = np.array([float(m[0]) for m in markers], dtype=np.float64)
    dst_arr = np.array([float(m[1]) for m in markers], dtype=np.float64)
    if not np.all(np.isfinite(src_arr)) or not np.all(np.isfinite(dst_arr)):
        raise ParameterValidationError(
            "rebase_warp_markers marker coordinates must be finite",
            parameter="markers",
        )

    lo = max(float(window_start_dst), float(dst_arr[0]))
    hi = min(float(window_end_dst), float(dst_arr[-1]))
    if hi <= lo + 1e-9:
        return float(src_arr[0]), float(src_arr[0]), []

    src_lo = float(np.interp(lo, dst_arr, src_arr))
    src_hi = float(np.interp(hi, dst_arr, src_arr))

    rebased: list[tuple[float, float]] = [(0.0, 0.0)]
    for s, d in zip(src_arr, dst_arr, strict=False):
        if lo + 1e-9 < d < hi - 1e-9:
            rebased.append((max(0.0, float(s - src_lo)), float(d - lo)))
    rebased.append((max(0.0, float(src_hi - src_lo)), float(hi - lo)))
    return src_lo, src_hi, rebased


_GRID_DIVISION_BEATS: dict[str, float] = {
    "1/1": 4.0,
    "1/2": 2.0,
    "1/4": 1.0,
    "1/8": 0.5,
    "1/16": 0.25,
    "1/32": 0.125,
    "1/64": 0.0625,
    "1/2t": 4.0 / 3.0,
    "1/4t": 2.0 / 3.0,
    "1/8t": 1.0 / 3.0,
    "1/16t": 1.0 / 6.0,
    "1/32t": 1.0 / 12.0,
}


def parse_quantize_grid(grid: float | str) -> float:
    """Resolve a numeric beat grid or division string (e.g. ``'1/16'``, ``'1/8T'``) into beats."""
    if isinstance(grid, str):
        key = grid.strip().lower().replace(" ", "")
        if key in _GRID_DIVISION_BEATS:
            return _GRID_DIVISION_BEATS[key]
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Unknown quantize grid {grid!r}. Expected a positive float or one of: "
            f"{', '.join(sorted(_GRID_DIVISION_BEATS))}"
        )
    val = float(grid)
    if not math.isfinite(val) or val <= 0.0:
        from vibewhl.core.errors import ParameterValidationError

        raise ParameterValidationError(
            f"Quantize grid must be finite and > 0, got {grid!r}"
        )
    return val


def quantize_audio_warp_markers(
    buf: AudioBuffer,
    *,
    grid: float | str = 0.25,
    bpm: float = 120.0,
    timeline: Timeline | None = None,
    amount: float = 1.0,
    groove: object | None = None,
    timing_amount: float = 1.0,
    swing: float = 0.0,
    sensitivity: float = 0.5,
    min_gap_ms: float = 45.0,
    threshold_db: float = -34.0,
    start_beat: float = 0.0,
) -> list[WarpMarker]:
    """Generate beat-anchored :class:`WarpMarker` points quantizing transients in ``buf`` to ``grid``.

    Supports straight and triplet grid divisions (e.g. ``0.25``, ``'1/16'``, ``'1/8T'``),
    quantization ``amount`` in ``[0.0, 1.0]``, ``swing`` in ``[-1.0, 1.0]``, and optional
    :class:`~vibewhl.theory.groove.GrooveTemplate` (or preset name) timing offsets scaled by
    ``timing_amount``.
    """
    from vibewhl.core.errors import LookupValidationError, ParameterValidationError
    from vibewhl.core.stems import analyze_drum_transients

    grid_beats = parse_quantize_grid(grid)
    amt = float(amount)
    if not math.isfinite(amt) or amt < 0.0 or amt > 1.0:
        raise ParameterValidationError(f"amount must be in [0.0, 1.0], got {amount!r}")
    t_amt = float(timing_amount)
    if not math.isfinite(t_amt) or t_amt < 0.0:
        raise ParameterValidationError(
            f"timing_amount must be finite and >= 0.0, got {timing_amount!r}"
        )
    sw = float(swing)
    if not math.isfinite(sw) or sw < -1.0 or sw > 1.0:
        raise ParameterValidationError(f"swing must be in [-1.0, 1.0], got {swing!r}")

    sr = int(buf.sample_rate)
    dur_sec = buf.num_samples / float(sr) if sr > 0 else 0.0
    bpm_f = float(timeline.bpm) if timeline is not None else max(20.0, float(bpm))
    if dur_sec <= 1e-6:
        return [WarpMarker(0.0, 0.0), WarpMarker(1e-4, 1e-4)]

    def _sec_to_rel_beat(t_sec: float) -> float:
        if timeline is not None:
            t0 = float(timeline.beats_to_seconds(float(start_beat)))
            return max(
                0.0, float(timeline.seconds_to_beats(t0 + t_sec)) - float(start_beat)
            )
        return max(0.0, t_sec * bpm_f / 60.0)

    total_beats = max(1e-4, _sec_to_rel_beat(dur_sec))
    analysis = analyze_drum_transients(
        buf,
        bpm=bpm_f,
        threshold_db=threshold_db,
        min_gap_ms=min_gap_ms,
        sensitivity=sensitivity,
    )

    resolved_groove = groove
    if isinstance(groove, str):
        from vibewhl.theory.groove import GROOVE_PRESETS

        if groove not in GROOVE_PRESETS:
            raise LookupValidationError(
                f"Unknown groove preset {groove!r}. Available presets: {sorted(GROOVE_PRESETS)}"
            )
        resolved_groove = GROOVE_PRESETS[groove]

    groove_offsets: Sequence[float] | None = None
    groove_grid = grid_beats
    groove_swing_8th = 0.0
    groove_swing_16th = 0.0
    if resolved_groove is not None:
        raw_offs = getattr(resolved_groove, "timing_offsets_beats", None)
        if raw_offs is None:
            raw_offs = getattr(resolved_groove, "timing_offsets", None) or getattr(
                resolved_groove, "offsets", None
            )
        if raw_offs is not None:
            groove_offsets = [float(x) for x in raw_offs]
        g_grid = getattr(resolved_groove, "grid_beats", None) or getattr(
            resolved_groove, "grid", None
        )
        if g_grid is not None and float(g_grid) > 0:
            groove_grid = float(g_grid)
        groove_swing_8th = float(getattr(resolved_groove, "swing_8th", 0.0) or 0.0)
        groove_swing_16th = float(getattr(resolved_groove, "swing_16th", 0.0) or 0.0)

    markers: list[WarpMarker] = [WarpMarker(0.0, 0.0)]
    min_step_sec = 0.005
    min_step_beat = 0.01

    for hit in analysis.hits:
        src_s = float(hit.time_sec)
        if (
            src_s <= markers[-1].source_sec + min_step_sec
            or src_s >= dur_sec - min_step_sec
        ):
            continue
        cur_beat = _sec_to_rel_beat(src_s)
        step_idx = round(cur_beat / grid_beats)
        snapped = float(step_idx) * grid_beats
        if abs(sw) > 1e-9 and (step_idx % 2 == 1):
            snapped += sw * (grid_beats * 0.5)
        if groove_offsets:
            g_idx = round(snapped / groove_grid) % len(groove_offsets)
            snapped += groove_offsets[g_idx] * t_amt
        elif resolved_groove is not None and t_amt > 0.0:
            g_shift = 0.0
            if groove_swing_8th > 0.0:
                frac_8 = (snapped * 2.0) % 2.0
                if abs(frac_8 - 1.0) < 0.15:
                    g_shift += 0.5 * groove_swing_8th
            if groove_swing_16th > 0.0:
                frac_16 = (snapped * 4.0) % 2.0
                if abs(frac_16 - 1.0) < 0.15:
                    g_shift += 0.25 * groove_swing_16th
            snapped += g_shift * t_amt
        target_beat = cur_beat + amt * (snapped - cur_beat)
        target_beat = max(
            markers[-1].dest_beat + min_step_beat,
            min(total_beats - min_step_beat, target_beat),
        )
        if target_beat > markers[-1].dest_beat + 1e-6:
            markers.append(WarpMarker(round(src_s, 6), round(target_beat, 6)))

    end_beat = max(markers[-1].dest_beat + min_step_beat, total_beats)
    markers.append(WarpMarker(round(dur_sec, 6), round(end_beat, 6)))
    return markers


def _resample_varispeed_sinc(
    data: np.ndarray,
    pos: np.ndarray,
    rates: np.ndarray,
    *,
    half_width: int = 16,
    beta: float = 8.5,
    cutoff_ratio: float = 0.92,
) -> np.ndarray:
    """Band-limited Kaiser-windowed sinc varispeed resampler with dynamic anti-aliasing."""
    n_ch, n_in = data.shape
    n_out = int(pos.shape[0])
    out = np.zeros((n_ch, n_out), dtype=np.float32)
    if n_in == 0 or n_out == 0:
        return out

    src = np.asarray(data, dtype=np.float64)
    k_offsets = np.arange(-half_width + 1, half_width + 1, dtype=np.float64)
    i0_beta = float(np.i0(beta))
    chunk = 4096

    for start in range(0, n_out, chunk):
        end = min(n_out, start + chunk)
        p_blk = pos[start:end]
        r_blk = rates[start:end]
        in_bounds = (p_blk >= 0.0) & (p_blk < float(n_in))
        if not np.any(in_bounds):
            continue

        base = np.floor(p_blk)
        frac = p_blk - base  # [0, 1)
        # Dynamic low-pass cutoff prevents aliasing whenever instantaneous rate > 1.0
        fc = np.minimum(1.0, cutoff_ratio / np.maximum(1e-6, r_blk))[:, np.newaxis]
        # d = p - (base + k) = frac - k
        d = frac[:, np.newaxis] - k_offsets[np.newaxis, :]
        # Kaiser window argument normalized to [-1, 1] across [-half_width, half_width]
        u = d / float(half_width)
        inside_win = np.abs(u) < 1.0
        win_arg = np.sqrt(np.maximum(0.0, 1.0 - u * u))
        kaiser = np.where(inside_win, np.i0(beta * win_arg) / i0_beta, 0.0)
        weights = fc * np.sinc(fc * d) * kaiser
        w_sum = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(
            np.abs(w_sum) > 1e-9,
            weights / np.where(np.abs(w_sum) > 1e-9, w_sum, 1.0),
            0.0,
        )

        idx = (
            base.astype(np.int64)[:, np.newaxis]
            + k_offsets.astype(np.int64)[np.newaxis, :]
        )
        valid_tap = (idx >= 0) & (idx < n_in)
        safe_idx = np.clip(idx, 0, n_in - 1)
        eff_w = np.where(valid_tap & in_bounds[:, np.newaxis], weights, 0.0)

        for ch in range(n_ch):
            samples = src[ch, safe_idx]
            out[ch, start:end] = np.sum(samples * eff_w, axis=1).astype(np.float32)

    return out


def pitch_shift_buffer_curve(
    buf: AudioBuffer,
    semitones_curve: np.ndarray,
    *,
    warp_mode: str = "complex",
    formant_shift: float | None = None,
    high_quality: bool | None = None,
) -> AudioBuffer:
    """Apply a continuous per-sample pitch curve (in semitones) to ``buf``.

    - When ``warp_mode == "repitch"``, performs band-limited varispeed
      resampling (``soxr`` VHQ for constant curves; rate-scaled Kaiser-windowed
      sinc resampling for time-varying curves).
    - For all elastic warp modes (``"beats"``, ``"tones"``, ``"texture"``,
      ``"complex"``, ``"complex_pro"``), performs a single reflection-padded
      Rubber Band R3 pass with latency-compensated trimming to exact length ``n``.
    """
    n = buf.num_samples
    if n == 0:
        return AudioBuffer.silence(0)
    mode = validate_warp_mode(warp_mode)
    curve = np.asarray(semitones_curve, dtype=np.float64).reshape(-1)
    if curve.size != n:
        if curve.size == 0:
            return AudioBuffer(buf.data.copy())
        x_old = np.linspace(0.0, float(n - 1), num=curve.size, dtype=np.float64)
        x_new = np.arange(n, dtype=np.float64)
        curve = np.interp(x_new, x_old, curve)
    if not np.all(np.isfinite(curve)):
        curve = np.nan_to_num(curve, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(np.abs(curve))) < 1e-4 and formant_shift is None:
        return AudioBuffer(buf.data.copy())

    if mode == "repitch":
        clipped = np.clip(curve, -36.0, 36.0)
        if float(np.ptp(clipped)) < 1e-3:
            const_rate = float(2.0 ** (float(np.mean(clipped)) / 12.0))
            return AudioBuffer._from_trusted(
                _stretch_repitch_data(buf.data, const_rate, target_samples=n)
            )
        rates = np.power(2.0, clipped / 12.0)
        pos = np.cumsum(rates) - rates[0]
        return AudioBuffer._from_trusted(_resample_varispeed_sinc(buf.data, pos, rates))

    # Constant-curve fast path for elastic modes
    if float(np.ptp(curve)) < 1e-3:
        return pitch_shift_buffer(
            buf,
            float(np.mean(curve)),
            formant_shift=formant_shift,
            warp_mode=mode,
            high_quality=high_quality,
        ).pad_or_trim(n)

    # Single reflection-padded Rubber Band R3 pass for time-varying elastic curves
    want_nonzero_formant = (
        formant_shift is not None and abs(float(formant_shift)) >= 1e-4
    )
    preserve_formants_rb: bool | None = (
        True
        if (formant_shift is not None and not want_nonzero_formant)
        else (False if want_nonzero_formant else None)
    )

    if n >= 256:
        pad = min(n - 1, 2048)
        padded_data = np.pad(buf.data, ((0, 0), (pad, pad)), mode="reflect")
        padded_curve = np.pad(curve, (pad, pad), mode="edge")
        rb_out = _rubberband_process(
            padded_data,
            1.0,
            mode=mode,
            pitch_semitones=padded_curve,
            preserve_formants=preserve_formants_rb,
            high_quality=high_quality,
        )
        if rb_out is not None:
            trimmed = _pad_or_trim_array(rb_out[:, pad : pad + n], n)
            if want_nonzero_formant:
                assert formant_shift is not None
                pre_rms = float(np.sqrt(np.mean(np.square(trimmed), dtype=np.float64)))
                trimmed = _apply_cepstral_formant_envelope(
                    buf.data,
                    trimmed,
                    formant_shift_semitones=float(formant_shift),
                )
                post_rms = float(np.sqrt(np.mean(np.square(trimmed), dtype=np.float64)))
                if pre_rms > 1e-7 and post_rms > 1e-7:
                    gain = float(np.clip(pre_rms / post_rms, 0.25, 4.0))
                    trimmed = (trimmed * np.float32(gain)).astype(
                        np.float32, copy=False
                    )
            return AudioBuffer._from_trusted(
                np.ascontiguousarray(trimmed, dtype=np.float32)
            )

    # Short-buffer (<256 samples) or Rubber Band error fallback
    return pitch_shift_buffer(
        buf,
        float(np.mean(curve)),
        formant_shift=formant_shift,
        warp_mode=mode,
        high_quality=high_quality,
    ).pad_or_trim(n)


def quantize_multitrack_warp_markers(
    buffers: Mapping[str, AudioBuffer] | Sequence[AudioBuffer],
    *,
    bpm: float | None = None,
    timeline: Timeline | None = None,
    grid: str | float = "1/16",
    strength: float = 1.0,
    swing: float = 0.0,
    groove: Any | None = None,
    threshold_db: float = -24.0,
    min_gap_ms: float = 40.0,
    sensitivity: float = 0.5,
    master_key: str | int | None = None,
) -> list[WarpMarker]:
    """Compute a single phase-locked list of :class:`WarpMarker`s for a multitrack group.

    Detects transients on either ``master_key`` or an energy-normalized composite
    sum of all buffers in ``buffers``, then quantizes those transients to ``grid``
    so that applying the returned markers to every track preserves inter-channel
    phase alignment.
    """
    from vibewhl.core.errors import LookupValidationError

    if isinstance(buffers, Mapping):
        items = list(buffers.items())
        if not items:
            return []
        if master_key is not None:
            if str(master_key) not in buffers:
                raise LookupValidationError(
                    f"Unknown master_key {master_key!r} in buffers"
                )
            guide = buffers[str(master_key)]
        else:
            buf_list = [b for _, b in items]
            guide = _build_multitrack_guide_buffer(buf_list)
    else:
        buf_list = list(buffers)
        if not buf_list:
            return []
        if master_key is not None:
            idx = int(master_key)
            guide = buf_list[idx]
        else:
            guide = _build_multitrack_guide_buffer(buf_list)

    eff_bpm = (
        float(bpm)
        if bpm is not None
        else (float(timeline.bpm) if timeline is not None else 120.0)
    )
    return quantize_audio_warp_markers(
        guide,
        bpm=eff_bpm,
        timeline=timeline,
        grid=grid,
        amount=strength,
        swing=swing,
        groove=groove,
        threshold_db=threshold_db,
        min_gap_ms=min_gap_ms,
        sensitivity=sensitivity,
    )


def _build_multitrack_guide_buffer(buf_list: Sequence[AudioBuffer]) -> AudioBuffer:
    max_n = max((b.num_samples for b in buf_list), default=0)
    if max_n == 0:
        return AudioBuffer.silence(0)
    acc = np.zeros((2, max_n), dtype=np.float64)
    for b in buf_list:
        if b.num_samples == 0:
            continue
        peak = float(np.max(np.abs(b.data)))
        scale = (1.0 / peak) if peak > 1e-7 else 0.0
        acc[:, : b.num_samples] += b.data.astype(np.float64) * scale
    acc /= max(1, len(buf_list))
    return AudioBuffer(acc.astype(np.float32))


def apply_phase_locked_warp(
    buffers: Mapping[str, AudioBuffer] | Sequence[AudioBuffer],
    warp_markers: Sequence[WarpMarker | tuple[float, float]],
    *,
    bpm: float | None = None,
    timeline: Timeline | None = None,
    warp_mode: str = "beats",
    start_beat: float = 0.0,
) -> dict[str, AudioBuffer] | list[AudioBuffer]:
    """Apply identical ``warp_markers`` to every buffer in a multitrack group.

    Converts beat-anchored :class:`WarpMarker` entries to seconds via ``timeline``
    or ``bpm`` (defaulting to ``120.0``) once, then warps every track with the
    exact same time map and pads/trims all outputs to an identical sample count
    so phase coherence across microphones is preserved.
    """
    is_mapping = isinstance(buffers, Mapping)
    if isinstance(buffers, Mapping):
        keys = list(buffers.keys())
        buf_list = [buffers[k] for k in keys]
    else:
        keys = []
        buf_list = list(buffers)

    if not buf_list:
        return {} if is_mapping else []

    eff_bpm = (
        float(bpm)
        if bpm is not None
        else (float(timeline.bpm) if timeline is not None else 120.0)
    )
    sec_per_beat = 60.0 / max(1e-6, eff_bpm)

    sec_markers: list[tuple[float, float]] = []
    start_s = (
        float(timeline.beats_to_seconds(float(start_beat)))
        if timeline is not None
        else float(start_beat) * sec_per_beat
    )
    for m in warp_markers:
        if isinstance(m, WarpMarker):
            src_s = float(m.source_sec)
            dst_s = (
                float(timeline.beats_to_seconds(float(start_beat) + float(m.dest_beat)))
                - start_s
                if timeline is not None
                else float(m.dest_beat) * sec_per_beat
            )
            sec_markers.append((src_s, max(0.0, dst_s)))
        else:
            sec_markers.append((float(m[0]), float(m[1])))

    mode = validate_warp_mode(warp_mode)
    warped: list[AudioBuffer] = []
    for buf in buf_list:
        if len(sec_markers) < 2 or buf.num_samples == 0:
            warped.append(AudioBuffer(buf.data.copy()))
        else:
            warped.append(apply_warp_markers(buf, sec_markers, mode=mode))

    target_n = max((b.num_samples for b in warped), default=0)
    aligned = [b.pad_or_trim(target_n) for b in warped]

    if is_mapping:
        return dict(zip(keys, aligned, strict=True))
    return aligned
