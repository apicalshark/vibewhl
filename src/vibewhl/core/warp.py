"""Unified elastic audio engine: stereo phase-locked time-stretching, warp modes, and formant pitch.

Pure-Python DSP built on numpy, scipy, soxr, and lazily-imported librosa (ADR 0005).
Every public function operates on and returns canonical stereo ``(2, N)`` ``float32``
48 kHz :class:`~vibewhl.core.buffer.AudioBuffer` instances.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline

WarpMode = Literal["beats", "tones", "complex", "complex_pro", "repitch"]
VALID_WARP_MODES: tuple[WarpMode, ...] = (
    "beats",
    "tones",
    "complex",
    "complex_pro",
    "repitch",
)

_ANALYSIS_CACHE_MAX = 32
_ONSET_CACHE: OrderedDict[tuple[bytes, int, int, int], tuple[int, ...]] = OrderedDict()
_STFT_CACHE: OrderedDict[tuple[bytes, int, int, int], tuple[np.ndarray, np.ndarray]] = (
    OrderedDict()
)


@dataclass(frozen=True)
class WarpMarker:
    """Beat-anchored warp marker mapping ``source_sec`` to clip-relative ``dest_beat``."""

    source_sec: float
    dest_beat: float

    def __post_init__(self) -> None:
        src = float(self.source_sec)
        dst = float(self.dest_beat)
        if not math.isfinite(src) or src < 0.0:
            raise ValueError(
                f"WarpMarker.source_sec must be finite and >= 0, got {self.source_sec}"
            )
        if not math.isfinite(dst) or dst < 0.0:
            raise ValueError(
                f"WarpMarker.dest_beat must be finite and >= 0, got {self.dest_beat}"
            )


def validate_warp_mode(mode: str) -> WarpMode:
    """Validate and normalize a warp mode string."""
    norm = str(mode).strip().lower()
    if norm not in VALID_WARP_MODES:
        valid = ", ".join(VALID_WARP_MODES)
        raise ValueError(f"Unknown warp_mode {mode!r}; expected one of: {valid}")
    return norm  # type: ignore[return-value]


def _buffer_fingerprint(data: np.ndarray) -> bytes:
    """Fast content digest for bounding analysis cache lookups."""
    arr = np.ascontiguousarray(data, dtype=np.float32)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.digest()


def _cache_get(cache: OrderedDict[AnyKey, AnyVal], key: AnyKey) -> AnyVal | None:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _cache_put(cache: OrderedDict[AnyKey, AnyVal], key: AnyKey, value: AnyVal) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _ANALYSIS_CACHE_MAX:
        cache.popitem(last=False)


# Type aliases for cache helpers (runtime-free)
AnyKey = tuple[object, ...]
AnyVal = object


def _compute_stft_cached(
    data: np.ndarray, n_fft: int, hop: int, *, use_cache: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Compute and optionally cache stereo float32/complex64 STFT ``(S_left, S_right)``."""
    key: tuple[bytes, int, int, int] | None = None
    if use_cache:
        fp = _buffer_fingerprint(data)
        key = (fp, int(n_fft), int(hop), int(data.shape[1]))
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


def _stretch_stft_phase_locked(
    s_l: np.ndarray,
    s_r: np.ndarray,
    n_fft: int,
    hop: int,
    rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized stereo phase-locked STFT time-stretching in float32/complex64."""
    n_bins, n_frames = s_l.shape
    out_frames = max(2, math.ceil((n_frames - 1) / float(rate)) + 1)
    t_steps = np.linspace(0.0, float(n_frames - 1), num=out_frames, dtype=np.float64)
    i0 = np.floor(t_steps).astype(np.intp)
    i1 = np.minimum(i0 + 1, n_frames - 1)
    alpha = (t_steps - i0).astype(np.float32)[np.newaxis, :]
    one_minus_alpha = np.float32(1.0) - alpha

    omega = (2.0 * np.pi / float(n_fft)) * np.arange(n_bins, dtype=np.float64)
    expected_advance = omega * float(hop)

    mag_l = np.abs(s_l).astype(np.float32, copy=False)
    mag_r = np.abs(s_r).astype(np.float32, copy=False)
    ang_l = np.angle(s_l).astype(np.float64, copy=False)
    ang_r = np.angle(s_r).astype(np.float64, copy=False)

    ml = one_minus_alpha * mag_l[:, i0] + alpha * mag_l[:, i1]
    mr = one_minus_alpha * mag_r[:, i0] + alpha * mag_r[:, i1]

    # Vectorized shared stereo phase step for frames 1..out_frames-1
    i0_s = i0[1:]
    i1_s = i1[1:]
    adv_mask = (i1_s > i0_s)[np.newaxis, :]
    two_pi = 2.0 * np.pi

    dphi_l = ang_l[:, i1_s] - ang_l[:, i0_s] - expected_advance[:, np.newaxis]
    dphi_l = (dphi_l + np.pi) % two_pi - np.pi
    dphi_r = ang_r[:, i1_s] - ang_r[:, i0_s] - expected_advance[:, np.newaxis]
    dphi_r = (dphi_r + np.pi) % two_pi - np.pi

    w_l = (mag_l[:, i0_s] * mag_l[:, i1_s]).astype(np.float64)
    w_r = (mag_r[:, i0_s] * mag_r[:, i1_s]).astype(np.float64)
    comb_re = w_l * np.cos(dphi_l) + w_r * np.cos(dphi_r)
    comb_im = w_l * np.sin(dphi_l) + w_r * np.sin(dphi_r)
    dphi_shared = np.where((w_l + w_r) > 1e-18, np.arctan2(comb_im, comb_re), 0.0)
    phase_step = np.where(
        adv_mask,
        expected_advance[:, np.newaxis] + dphi_shared,
        expected_advance[:, np.newaxis],
    )

    phi_l = np.empty((n_bins, out_frames), dtype=np.float64)
    phi_l[:, 0] = ang_l[:, 0]
    phi_l[:, 1:] = ang_l[:, 0:1] + np.cumsum(phase_step, axis=1)

    # Vectorized inter-channel phase difference forward-fill via maximum.accumulate + take_along_axis
    cross = one_minus_alpha * (s_r[:, i0] * np.conj(s_l[:, i0])) + alpha * (
        s_r[:, i1] * np.conj(s_l[:, i1])
    )
    has_both = np.abs(cross) > np.float32(1e-12)
    has_both[:, 0] = True
    ipd_vals = np.angle(cross).astype(np.float64, copy=False)
    ipd_vals[:, 0] = ang_r[:, 0] - ang_l[:, 0]
    frame_idx = np.broadcast_to(
        np.arange(out_frames, dtype=np.intp)[np.newaxis, :], has_both.shape
    )
    last_valid = np.maximum.accumulate(np.where(has_both, frame_idx, 0), axis=1)
    ipd = np.take_along_axis(ipd_vals, last_valid, axis=1)
    phi_r = phi_l + ipd

    phi_l_f32 = phi_l.astype(np.float32)
    phi_r_f32 = phi_r.astype(np.float32)
    out_l = (ml * np.cos(phi_l_f32) + 1j * (ml * np.sin(phi_l_f32))).astype(
        np.complex64
    )
    out_r = (mr * np.cos(phi_r_f32) + 1j * (mr * np.sin(phi_r_f32))).astype(
        np.complex64
    )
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


def _stretch_beats_data(
    data: np.ndarray,
    rate: float,
    *,
    target_samples: int | None = None,
    transient_ms: float = 32.0,
    crossfade_ms: float = 5.0,
) -> np.ndarray:
    """Onset-aligned transient-preserving time-stretch for drums and rhythmic loops."""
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

    onsets = detect_onsets_cached(data, sample_rate=SAMPLE_RATE, backtrack=True)
    # Keep boundaries separated by at least 20 ms
    min_gap = round(0.020 * SAMPLE_RATE)
    boundaries: list[int] = [0]
    for o in onsets:
        if o - boundaries[-1] >= min_gap and n - o >= min_gap:
            boundaries.append(o)
    boundaries.append(n)

    if len(boundaries) <= 2:
        return _stretch_complex_data(
            data, rate, target_samples=dst_len, preferred_n_fft=1024
        )

    trans_max = round(transient_ms * 0.001 * SAMPLE_RATE)
    xf_max = max(8, round(crossfade_ms * 0.001 * SAMPLE_RATE))

    out = np.zeros((2, dst_len), dtype=np.float64)
    weight = np.zeros(dst_len, dtype=np.float64)

    n_segs = len(boundaries) - 1
    seg_bounds: list[tuple[int, int, int, int]] = []
    for i in range(n_segs):
        s0 = boundaries[i]
        s1 = boundaries[i + 1]
        d0 = round(s0 * dst_len / n)
        d1 = round(s1 * dst_len / n) if i < n_segs - 1 else dst_len
        seg_bounds.append((s0, s1, d0, d1))

    # True interior overlap widths bounded to half the shorter adjacent segment
    overlaps = [0] * (n_segs + 1)
    for b in range(1, n_segs):
        prev_dst = seg_bounds[b - 1][3] - seg_bounds[b - 1][2]
        next_dst = seg_bounds[b][3] - seg_bounds[b][2]
        ov = min(xf_max, prev_dst // 2, next_dst // 2)
        overlaps[b] = ov if ov > 1 else 0

    for i, (s0, s1, d0, d1) in enumerate(seg_bounds):
        seg_src_len = s1 - s0
        seg_dst_len = d1 - d0
        if seg_src_len <= 0 or seg_dst_len <= 0:
            continue

        ov_l = overlaps[i] // 2
        ov_r = overlaps[i + 1] - (overlaps[i + 1] // 2)
        ext_d0 = max(0, d0 - ov_l)
        ext_d1 = min(dst_len, d1 + ov_r)
        left_pad_dst = d0 - ext_d0
        right_pad_dst = ext_d1 - d1
        ext_dst_len = ext_d1 - ext_d0

        seg_data = data[:, s0:s1]
        # Preserve attack transient at 1.0x speed anchored at d0, stretch sustain tail
        t_len = min(trans_max, seg_src_len // 2, seg_dst_len)
        tail_dst_total = (seg_dst_len - t_len) + right_pad_dst
        if seg_dst_len <= t_len or seg_src_len - t_len < 64:
            # Speedup shorter than transient or very short slice: trim/complex cleanly
            core_dst_len = seg_dst_len + right_pad_dst
            ext_s1 = min(
                n, s1 + round(right_pad_dst * (seg_src_len / float(seg_dst_len)))
            )
            src_piece = data[:, s0:ext_s1]
            if core_dst_len <= src_piece.shape[1]:
                core = src_piece[:, :core_dst_len].astype(np.float64, copy=True)
            else:
                core = _stretch_complex_data(
                    src_piece,
                    src_piece.shape[1] / float(core_dst_len),
                    target_samples=core_dst_len,
                    preferred_n_fft=1024,
                    use_cache=False,
                ).astype(np.float64)
        else:
            base_tail_dst = max(1, seg_dst_len - t_len)
            tail_rate_nom = (seg_src_len - t_len) / float(base_tail_dst)
            ext_s1 = min(n, s1 + round(right_pad_dst * tail_rate_nom))
            tail_src = data[:, s0 + t_len : ext_s1]
            tail_rate = tail_src.shape[1] / float(tail_dst_total)
            tail_stretched = _stretch_complex_data(
                tail_src,
                tail_rate,
                target_samples=tail_dst_total,
                preferred_n_fft=1024,
                use_cache=False,
            ).astype(np.float64)
            # Short crossfade between unstretched transient and stretched tail
            join_xf = min(64, t_len // 2, tail_dst_total // 2)
            core = np.empty((2, t_len + tail_dst_total), dtype=np.float64)
            core[:, :t_len] = seg_data[:, :t_len]
            core[:, t_len:] = tail_stretched
            if join_xf > 1 and t_len + join_xf <= seg_src_len:
                ramp = 0.5 * (
                    1.0 - np.cos(np.linspace(0.0, np.pi, join_xf, dtype=np.float64))
                )
                core[:, t_len : t_len + join_xf] = (
                    seg_data[:, t_len : t_len + join_xf] * (1.0 - ramp)[np.newaxis, :]
                    + tail_stretched[:, :join_xf] * ramp[np.newaxis, :]
                )

        if left_pad_dst > 0:
            pre_s0 = max(0, s0 - left_pad_dst)
            pre_data = data[:, pre_s0:s0].astype(np.float64, copy=False)
            rendered = np.zeros((2, ext_dst_len), dtype=np.float64)
            if pre_data.shape[1] > 0:
                rendered[:, left_pad_dst - pre_data.shape[1] : left_pad_dst] = pre_data
            rendered[:, left_pad_dst:] = core[:, : ext_dst_len - left_pad_dst]
        else:
            rendered = core[:, :ext_dst_len]

        # Complementary Hann fade-in / fade-out across true overlapping regions
        win = np.ones(ext_dst_len, dtype=np.float64)
        fade_in_n = min(overlaps[i], ext_dst_len)
        fade_out_n = min(overlaps[i + 1], ext_dst_len)
        if fade_in_n > 1:
            win[:fade_in_n] *= 0.5 * (
                1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_n, dtype=np.float64))
            )
        if fade_out_n > 1:
            win[-fade_out_n:] *= 0.5 * (
                1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_n, dtype=np.float64))
            )

        out[:, ext_d0:ext_d1] += rendered * win[np.newaxis, :]
        weight[ext_d0:ext_d1] += win

    nonzero = weight > 1e-8
    out[:, nonzero] /= weight[np.newaxis, nonzero]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _stretch_tones_data(
    data: np.ndarray, rate: float, *, target_samples: int | None = None
) -> np.ndarray:
    """HPSS harmonic/percussive split time-stretch preserving tonal pitch and attack snap."""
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

    if n < 2048:
        return _stretch_complex_data(
            data, rate, target_samples=dst_len, preferred_n_fft=1024
        )

    import librosa

    n_fft = 2048
    hop = 512
    s_l, s_r = _compute_stft_cached(data, n_fft, hop)
    # Shared stereo soft float32 HPSS mask keeps stereo balance coherent
    mag_ref = np.sqrt(np.float32(0.5) * (np.abs(s_l) ** 2 + np.abs(s_r) ** 2)).astype(
        np.float32
    )
    mask_h, mask_p = librosa.decompose.hpss(mag_ref, mask=True)
    mask_h_f32 = np.asarray(mask_h, dtype=np.float32)
    mask_p_f32 = np.asarray(mask_p, dtype=np.float32)

    # Stretch harmonic component directly in the STFT domain (avoids harmonic ISTFT + re-STFT).
    h_out_l, h_out_r = _stretch_stft_phase_locked(
        (s_l * mask_h_f32).astype(np.complex64, copy=False),
        (s_r * mask_h_f32).astype(np.complex64, copy=False),
        n_fft,
        hop,
        rate,
    )
    harm_s = _pad_or_trim_array(
        _istft_stereo_float32(h_out_l, h_out_r, n_fft, hop), dst_len
    )

    perc = _pad_or_trim_array(
        _istft_stereo_float32(
            (s_l * mask_p_f32).astype(np.complex64, copy=False),
            (s_r * mask_p_f32).astype(np.complex64, copy=False),
            n_fft,
            hop,
        ),
        n,
    )
    perc_s = _stretch_beats_data(perc, rate, target_samples=dst_len)
    out = harm_s + perc_s
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def time_stretch_buffer(
    buf: AudioBuffer,
    rate: float,
    *,
    mode: str = "complex",
    target_samples: int | None = None,
) -> AudioBuffer:
    """Time-stretch ``buf`` using the selected elastic warp mode.

    ``rate > 1.0`` plays faster (shorter); ``rate < 1.0`` plays slower (longer).
    Supported modes: ``'beats'``, ``'tones'``, ``'complex'``, ``'complex_pro'``, ``'repitch'``.
    """
    r = float(rate)
    if r <= 0.0 or not math.isfinite(r):
        raise ValueError(f"rate must be a finite value > 0, got {rate}")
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
    elif warp_mode == "beats":
        out = _stretch_beats_data(buf.data, r, target_samples=dst_len)
    elif warp_mode == "tones":
        out = _stretch_tones_data(buf.data, r, target_samples=dst_len)
    elif warp_mode == "complex_pro":
        out = _stretch_complex_data(
            buf.data, r, target_samples=dst_len, preserve_formants=True
        )
    else:
        out = _stretch_complex_data(buf.data, r, target_samples=dst_len)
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
) -> AudioBuffer:
    """Duration-preserving stereo pitch shift with optional cepstral formant preservation.

    - ``semitones`` + ``detune_cents / 100.0`` sets the musical pitch shift.
    - ``formant_shift=None`` applies standard pitch shifting (formants move with pitch).
    - ``formant_shift=0.0`` preserves the original vocal/melodic formant envelope.
    - Non-zero ``formant_shift`` shifts formants independently in semitones.
    """
    total_semis = float(semitones) + float(detune_cents) / 100.0
    if not math.isfinite(total_semis):
        raise ValueError(f"Pitch shift must be finite, got {total_semis}")
    if formant_shift is not None and not math.isfinite(float(formant_shift)):
        raise ValueError(f"formant_shift must be finite, got {formant_shift}")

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
    if abs(total_semis) >= 1e-4:
        ratio = float(2.0 ** (total_semis / 12.0))
        # Stretch by 1/ratio so resampling at SAMPLE_RATE * ratio restores exact length N
        stretched_len = max(1, round(n * ratio))
        stretched = time_stretch_buffer(
            buf, rate=1.0 / ratio, mode=stretch_mode, target_samples=stretched_len
        )
        shifted_data = _stretch_repitch_data(
            stretched.data, rate=ratio, target_samples=n
        )
    else:
        shifted_data = buf.data.copy()

    if formant_shift is not None:
        shifted_data = _apply_cepstral_formant_envelope(
            buf.data,
            shifted_data,
            formant_shift_semitones=float(formant_shift),
        )

    return AudioBuffer(shifted_data)


def apply_warp_markers(
    buf: AudioBuffer,
    markers: Sequence[tuple[float, float]],
    *,
    mode: str = "complex",
    crossfade_samples: int = 256,
) -> AudioBuffer:
    """Piecewise time-warp with Hann overlap-add crossfades across warp boundaries.

    ``markers`` are ``(source_sec, dest_sec)`` tuples in non-decreasing source time
    and strictly increasing destination time.
    """
    if len(markers) < 2:
        raise ValueError(
            "AudioClip warp_markers requires at least 2 (source_sec, dest_sec) points"
        )
    warp_mode = validate_warp_mode(mode)

    src_times = np.array([float(m[0]) for m in markers], dtype=np.float64)
    dst_times = np.array([float(m[1]) for m in markers], dtype=np.float64)
    if not np.all(np.isfinite(src_times)) or not np.all(np.isfinite(dst_times)):
        raise ValueError("AudioClip warp_markers values must be finite")
    if (
        src_times[0] < 0.0
        or dst_times[0] < 0.0
        or np.any(np.diff(dst_times) <= 0.0)
        or np.any(np.diff(src_times) < 0.0)
    ):
        raise ValueError(
            "AudioClip warp_markers must be non-negative and increasing in source and dest time"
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
        seg = time_stretch_buffer(piece, rate, mode=warp_mode, target_samples=dst_len)
        out = np.zeros((2, out_len), dtype=np.float32)
        out[:, d0:d1] = seg.data
        return AudioBuffer(out)

    # Interior boundary overlap sizes (capped to avoid exceeding adjacent segment lengths)
    max_ov = max(0, int(crossfade_samples))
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

        # Extend source slice proportionally (clamped to buffer bounds)
        src_pad_l = round(left_pad_dst * rate)
        src_pad_r = round(right_pad_dst * rate)
        ext_s0 = max(0, s0 - src_pad_l)
        ext_s1 = min(buf.num_samples, s1 + src_pad_r)

        piece = AudioBuffer(buf.data[:, ext_s0:ext_s1].copy())
        ext_src_len = ext_s1 - ext_s0
        ext_rate = ext_src_len / float(ext_dst_len) if ext_dst_len > 0 else rate
        if abs(ext_rate - 1.0) <= 1e-6 and ext_src_len == ext_dst_len:
            seg_data = piece.data.astype(np.float64, copy=False)
        else:
            seg_data = time_stretch_buffer(
                piece, ext_rate, mode=warp_mode, target_samples=ext_dst_len
            ).data.astype(np.float64, copy=False)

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
    if trimmed_seconds <= 0.0:
        return [(0.0, 0.0)]
    if source_bpm <= 0.0:
        raise ValueError(f"source_bpm must be > 0, got {source_bpm}")

    total_beats = float(trimmed_seconds) * (float(source_bpm) / 60.0)
    start_b = float(start_beat)
    end_b = start_b + total_beats
    start_sec = timeline.beats_to_seconds(start_b)

    # Fast check: no tempo_points -> single segment
    if not timeline.tempo_points:
        dst_sec = timeline.beats_to_seconds(end_b) - start_sec
        return [(0.0, 0.0), (float(trimmed_seconds), float(dst_sec))]

    # Collect critical beat offsets inside [0, total_beats]
    knots: set[float] = {0.0, total_beats}
    for tp_beat, _ in timeline.tempo_points:
        rel = float(tp_beat) - start_b
        if 1e-9 < rel < total_beats - 1e-9:
            knots.add(rel)

    # Also include integer beat boundaries and subdivide tempo-ramp intervals
    step = max(0.0625, float(step_beats))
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
        raise ValueError("rebase_warp_markers requires at least 2 markers")
    if not math.isfinite(float(window_start_dst)) or not math.isfinite(
        float(window_end_dst)
    ):
        raise ValueError("window_start_dst and window_end_dst must be finite")
    if window_end_dst <= window_start_dst:
        raise ValueError(
            f"window_end_dst ({window_end_dst}) must be > window_start_dst ({window_start_dst})"
        )

    src_arr = np.array([float(m[0]) for m in markers], dtype=np.float64)
    dst_arr = np.array([float(m[1]) for m in markers], dtype=np.float64)
    if not np.all(np.isfinite(src_arr)) or not np.all(np.isfinite(dst_arr)):
        raise ValueError("rebase_warp_markers marker coordinates must be finite")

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
