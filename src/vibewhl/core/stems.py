"""Built-in stereo-coherent DSP stem separation and transient drum analysis.

Implements 2-stem (``vocals`` / ``accompaniment``) and 4-stem
(``drums`` / ``bass`` / ``vocals`` / ``other``) separation using stereo-coherent
STFT harmonic-percussive source separation (HPSS) and Mid/Side soft Wiener
masking, plus a pluggable backend protocol and pure-DSP transient drum analysis.
Adheres to ADR 0005 (no eager ``librosa`` or ``numba`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy.signal import stft

from vibewhl.core._denormal import _get_jit_kernel
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    MissingDependencyError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)

StemMode = Literal["2stem", "4stem", "6stem"]

STEM_MODES: dict[str, tuple[str, ...]] = {
    "2stem": ("vocals", "accompaniment"),
    "4stem": ("drums", "bass", "vocals", "other"),
    "6stem": ("drums", "bass", "vocals", "guitar", "piano", "other"),
}
DrumClass = Literal["kick", "snare", "hat", "perc"]

DRUM_CLASS_MIDI_NOTES: dict[DrumClass, int] = {
    "kick": 36,
    "snare": 38,
    "hat": 42,
    "perc": 39,
}


@dataclass(frozen=True)
class StemSeparationResult:
    """Container for separated audio stems."""

    stems: dict[str, AudioBuffer]
    mode: StemMode
    backend: str
    sample_rate: int

    @property
    def vocals(self) -> AudioBuffer | None:
        return self.stems.get("vocals")

    @property
    def accompaniment(self) -> AudioBuffer | None:
        return self.stems.get("accompaniment")

    @property
    def drums(self) -> AudioBuffer | None:
        return self.stems.get("drums")

    @property
    def bass(self) -> AudioBuffer | None:
        return self.stems.get("bass")

    @property
    def other(self) -> AudioBuffer | None:
        return self.stems.get("other")

    @property
    def guitar(self) -> AudioBuffer | None:
        return self.stems.get("guitar")

    @property
    def piano(self) -> AudioBuffer | None:
        return self.stems.get("piano")

    def to_dict(self) -> dict[str, Any]:
        """Serialize stem separation metadata (no raw PCM arrays) to a JSON-safe dictionary."""
        return {
            "mode": str(self.mode),
            "backend": str(self.backend),
            "sample_rate": int(self.sample_rate),
            "stem_names": list(self.stems.keys()),
            "stems": {
                str(name): {
                    "channels": int(buf.data.shape[0]),
                    "num_samples": int(buf.num_samples),
                    "duration_seconds": float(buf.duration_seconds),
                    "sample_rate": int(buf.sample_rate),
                }
                for name, buf in self.stems.items()
            },
        }

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize stem separation metadata to a JSON string."""
        import json

        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


@runtime_checkable
class StemSeparationBackend(Protocol):
    """Pluggable backend protocol for audio stem separation."""

    name: str

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        **kwargs: Any,
    ) -> StemSeparationResult: ...


def _ensure_stereo(data: np.ndarray) -> np.ndarray:
    """Return a channels-first (2, N) float32 stereo array."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        return arr
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    if arr.shape[1] == 2:
        return arr.T.copy()
    if arr.shape[1] == 1:
        return np.repeat(arr.T, 2, axis=0)
    return arr[:2, :]


def _upsample_2x_f32(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Fast separable 2x linear upsample in float32."""
    h_ds, w_ds = arr.shape
    out_w = min(target_w, w_ds * 2)
    tmp = np.empty((h_ds, target_w), dtype=np.float32)
    tmp[:, 0:out_w:2] = arr[:, : (out_w + 1) // 2]
    if out_w > 1:
        n_mid = out_w // 2
        if n_mid > 1:
            tmp[:, 1 : 2 * n_mid - 1 : 2] = np.float32(0.5) * (
                arr[:, : n_mid - 1] + arr[:, 1:n_mid]
            )
        tmp[:, 2 * n_mid - 1] = arr[:, min(n_mid - 1, w_ds - 1)]
    if target_w > out_w:
        tmp[:, out_w:] = tmp[:, out_w - 1 : out_w]

    out_h = min(target_h, h_ds * 2)
    out = np.empty((target_h, target_w), dtype=np.float32)
    out[0:out_h:2, :] = tmp[: (out_h + 1) // 2, :]
    if out_h > 1:
        n_mid_h = out_h // 2
        if n_mid_h > 1:
            out[1 : 2 * n_mid_h - 1 : 2, :] = np.float32(0.5) * (
                tmp[: n_mid_h - 1, :] + tmp[1:n_mid_h, :]
            )
        out[2 * n_mid_h - 1, :] = tmp[min(n_mid_h - 1, h_ds - 1), :]
    if target_h > out_h:
        out[out_h:, :] = out[out_h - 1 : out_h, :]
    return out


def _median_filter_1d_axis1_kernel(x: np.ndarray, k: int) -> np.ndarray:
    """Reflect-padded 1D sliding median along axis 1 (lazily Numba-compiled)."""
    rows, cols = x.shape
    out = np.empty((rows, cols), dtype=np.float32)
    half = k // 2
    buf = np.empty(k, dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            for j in range(k):
                p = c + j - half
                if cols <= 1:
                    p = 0
                else:
                    while p < 0 or p >= cols:
                        if p < 0:
                            p = -p - 1
                        if p >= cols:
                            p = 2 * cols - 1 - p
                val = x[r, p]
                # Insertion sort into buf[0..j]
                pos = j
                while pos > 0 and buf[pos - 1] > val:
                    buf[pos] = buf[pos - 1]
                    pos -= 1
                buf[pos] = val
            out[r, c] = buf[half]
    return out


def _median_filter_1d_axis1_f32(x: np.ndarray, k: int) -> np.ndarray:
    """Fast reflect-padded 1D median along axis 1 for float32 2D arrays."""
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    if k <= 1 or x_c.shape[1] <= 1:
        return x_c.copy()
    kernel = _get_jit_kernel(_median_filter_1d_axis1_kernel)
    if kernel is not _median_filter_1d_axis1_kernel:
        return np.asarray(kernel(x_c, int(k)), dtype=np.float32)
    # Fast vectorized NumPy fallback when Numba is unavailable
    half = k // 2
    padded = np.pad(x_c, ((0, 0), (half, half)), mode="symmetric")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1)
    return np.partition(win, half, axis=-1)[..., half].astype(np.float32, copy=False)


def _fast_hpss_f32(mag: np.ndarray, kernel: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 harmonic & percussive median magnitudes, 2x-pooled for large grids.

    ``mag`` has shape ``(n_frames, n_bins)`` (time axis 0, frequency axis 1).
    """
    n_frames, n_bins = mag.shape
    k = max(3, int(kernel) | 1)
    if n_frames >= 32 and n_bins >= 64 and k >= 5:
        t_ds = n_frames // 2
        f_ds = n_bins // 2
        mag_ds = np.float32(0.25) * (
            mag[0 : 2 * t_ds : 2, 0 : 2 * f_ds : 2]
            + mag[1 : 2 * t_ds : 2, 0 : 2 * f_ds : 2]
            + mag[0 : 2 * t_ds : 2, 1 : 2 * f_ds : 2]
            + mag[1 : 2 * t_ds : 2, 1 : 2 * f_ds : 2]
        )
        k_ds = max(3, (k // 2) | 1)
        harm_ds = np.ascontiguousarray(
            _median_filter_1d_axis1_f32(mag_ds.T, k_ds).T, dtype=np.float32
        )
        perc_ds = _median_filter_1d_axis1_f32(mag_ds, k_ds)
        return (
            _upsample_2x_f32(harm_ds, n_frames, n_bins),
            _upsample_2x_f32(perc_ds, n_frames, n_bins),
        )
    harm = np.ascontiguousarray(
        _median_filter_1d_axis1_f32(mag.T, k).T, dtype=np.float32
    )
    perc = _median_filter_1d_axis1_f32(mag, k)
    return harm, perc


def _reconstruct_stems_batched_f32_arrays(
    spec: np.ndarray,
    masks: list[np.ndarray],
    n_samples: int,
    fft: int,
    hop: int,
    *,
    chunk_frames: int = 256,
    _scratch: dict[str, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Chunked float32/complex64 batched multi-stem ISTFT returning raw ``(2, n_samples)`` arrays."""
    from scipy import fft as sp_fft

    n_stems = len(masks)
    if n_stems == 0:
        return []

    h = min(int(hop), max(16, fft // 4))
    pad = fft // 2
    n_frames = spec.shape[1]
    total = (n_frames - 1) * h + fft
    win = np.hanning(fft).astype(np.float32)
    win2 = win * win

    if _scratch is not None:
        norm_buf = _scratch.get("norm")
        if norm_buf is None or norm_buf.shape[0] < total:
            norm_buf = np.zeros(total, dtype=np.float32)
            _scratch["norm"] = norm_buf
        norm = norm_buf[:total]
        norm.fill(np.float32(0.0))

        outs_buf = _scratch.get("outs")
        if (
            outs_buf is None
            or outs_buf.shape[0] != n_stems
            or outs_buf.shape[2] < total
        ):
            outs_buf = np.zeros((n_stems, 2, total), dtype=np.float32)
            _scratch["outs"] = outs_buf
        outs = outs_buf[:, :, :total]
        outs.fill(np.float32(0.0))
    else:
        norm = np.zeros(total, dtype=np.float32)
        outs = np.zeros((n_stems, 2, total), dtype=np.float32)

    divisible = fft % h == 0
    n_phases = fft // h if divisible else 0
    if divisible:
        for p in range(n_phases):
            cnt = (n_frames - p + n_phases - 1) // n_phases
            if cnt > 0:
                s0 = p * h
                norm[s0 : s0 + cnt * fft].reshape(cnt, fft)[:] += win2
    else:
        for idx in range(n_frames):
            s0 = idx * h
            norm[s0 : s0 + fft] += win2

    step = max(1, int(chunk_frames))
    max_chunk = min(step, n_frames)
    if _scratch is not None:
        masked_buf = _scratch.get("masked")
        if (
            masked_buf is None
            or masked_buf.shape[0] != n_stems
            or masked_buf.shape[2] < max_chunk
            or masked_buf.shape[3] != spec.shape[2]
        ):
            masked_buf = np.empty(
                (n_stems, 2, max_chunk, spec.shape[2]), dtype=np.complex64
            )
            _scratch["masked"] = masked_buf
    else:
        masked_buf = np.empty(
            (n_stems, 2, max_chunk, spec.shape[2]), dtype=np.complex64
        )

    for start in range(0, n_frames, step):
        end = min(start + step, n_frames)
        m_chunk = end - start
        spec_chunk = spec[:, start:end, :]
        masked = masked_buf[:, :, :m_chunk, :]
        for s_idx, m in enumerate(masks):
            np.multiply(spec_chunk, m[None, start:end, :], out=masked[s_idx])
        frames = sp_fft.irfft(masked, n=fft, axis=-1, overwrite_x=True)
        frames *= win
        if divisible:
            for p in range(min(n_phases, m_chunk)):
                sub = frames[:, :, p::n_phases, :]
                cnt = sub.shape[2]
                s0 = (start + p) * h
                outs[:, :, s0 : s0 + cnt * fft].reshape(n_stems, 2, cnt, fft)[:] += sub
        else:
            for i in range(m_chunk):
                s0 = (start + i) * h
                outs[:, :, s0 : s0 + fft] += frames[:, :, i, :]

    inv_norm = np.where(
        norm > np.float32(1e-8),
        np.float32(1.0) / np.maximum(norm, np.float32(1e-8)),
        np.float32(0.0),
    )
    outs *= inv_norm[None, None, :]

    result: list[np.ndarray] = []
    sl_end = min(pad + n_samples, total)
    copy_len = max(0, sl_end - pad)
    for s_idx in range(n_stems):
        if _scratch is not None and copy_len == n_samples:
            result.append(outs[s_idx, :, pad:sl_end])
        else:
            buf_arr = np.zeros((2, n_samples), dtype=np.float32)
            if copy_len > 0:
                buf_arr[:, :copy_len] = outs[s_idx, :, pad:sl_end]
            result.append(buf_arr)
    return result


def _reconstruct_stems_batched_f32(
    spec: np.ndarray,
    masks: list[np.ndarray],
    n_samples: int,
    fft: int,
    hop: int,
    sr: int,
    *,
    chunk_frames: int = 256,
) -> list[AudioBuffer]:
    """Chunked float32/complex64 batched multi-stem ISTFT sharing window & COLA norm."""
    arrays = _reconstruct_stems_batched_f32_arrays(
        spec, masks, n_samples, fft, hop, chunk_frames=chunk_frames
    )
    if sr == SAMPLE_RATE:
        return [AudioBuffer._from_trusted(a) for a in arrays]
    return [AudioBuffer(a, sr) for a in arrays]


def _dsp_separate_stems(
    buf: AudioBuffer,
    *,
    mode: StemMode = "4stem",
    n_fft: int = 2048,
    hop_length: int = 512,
    hpss_kernel: int = 17,
    margin: float = 1.5,
) -> StemSeparationResult:
    """Stereo-coherent STFT HPSS + Mid/Side Wiener masking stem separator.

    Streams audio in bounded core time windows with symmetric edge halos so peak
    RAM stays O(1) with respect to track duration. Guaranteed exact energy-preserving
    sum: ``sum(stems.values()) ≈ buf``.
    """
    from scipy import fft as sp_fft

    if mode not in ("2stem", "4stem", "6stem"):
        raise ParameterValidationError(
            f"mode must be '2stem', '4stem', or '6stem', got {mode!r}"
        )

    sr = int(buf.sample_rate)
    stereo = np.ascontiguousarray(_ensure_stereo(buf.data), dtype=np.float32)
    n_samples = stereo.shape[1]
    if mode == "2stem":
        non_rem_keys: tuple[str, ...] = ("vocals",)
        rem_key = "accompaniment"
    elif mode == "6stem":
        non_rem_keys = ("drums", "bass", "vocals", "guitar", "piano")
        rem_key = "other"
    else:
        non_rem_keys = ("drums", "bass", "vocals")
        rem_key = "other"

    if n_samples == 0:
        all_keys = (*non_rem_keys, rem_key)
        return StemSeparationResult(
            stems={
                k: AudioBuffer(np.zeros((2, 0), dtype=np.float32), sr) for k in all_keys
            },
            mode=mode,
            backend="dsp",
            sample_rate=sr,
        )

    f32_zero = np.float32(0.0)
    f32_half = np.float32(0.5)
    f32_one = np.float32(1.0)
    f32_eps = np.float32(1e-10)

    fft = 1 << int(np.ceil(np.log2(max(64, int(n_fft)))))
    hop = min(int(hop_length), max(16, fft // 4))
    win = np.hanning(fft).astype(np.float32)
    n_bins = fft // 2 + 1
    freqs = np.linspace(0.0, float(sr) * 0.5, n_bins, dtype=np.float32)
    f = freqs[None, :]
    vocal_band = np.clip(
        (f - np.float32(160.0)) / np.float32(140.0), f32_zero, f32_one
    ) * np.clip((np.float32(7500.0) - f) / np.float32(2000.0), f32_zero, f32_one)
    bass_band = np.clip((np.float32(260.0) - f) / np.float32(120.0), f32_zero, f32_one)
    if mode == "6stem":
        guitar_band = np.clip(
            (f - np.float32(220.0)) / np.float32(180.0), f32_zero, f32_one
        ) * np.clip((np.float32(4800.0) - f) / np.float32(1200.0), f32_zero, f32_one)
        piano_band = np.clip(
            (f - np.float32(120.0)) / np.float32(140.0), f32_zero, f32_one
        ) * np.clip((np.float32(3600.0) - f) / np.float32(1200.0), f32_zero, f32_one)
    else:
        guitar_band = None
        piano_band = None

    m_pow = np.float32(max(1.0, float(margin)))
    k_hpss = max(3, int(hpss_kernel) | 1)
    # Fixed-length ~12s core windows aligned to hop_length, with symmetric halo covering
    # STFT/ISTFT overlap plus _fast_hpss_f32 temporal median support.
    core_len = max(fft, (round(12.0 * sr) // hop) * hop)
    halo_frames = max(fft // hop + 2, (k_hpss // 2) + 4)
    halo_samples = halo_frames * hop

    # Pre-allocate only final (2, n_samples) float32 arrays for non-remainder stems
    stem_out: list[np.ndarray] = [
        np.empty((2, n_samples), dtype=np.float32) for _ in non_rem_keys
    ]

    stft_chunk = 256
    chunk_w_buf = np.empty((stft_chunk, fft), dtype=np.float32)
    ola_scratch: dict[str, np.ndarray] = {}
    for w_start in range(0, n_samples, core_len):
        w_end = min(n_samples, w_start + core_len)
        ext_start = max(0, w_start - halo_samples)
        ext_end = min(n_samples, w_end + halo_samples)
        seg = stereo[:, ext_start:ext_end]
        seg_len = seg.shape[1]

        if seg_len > 1:
            padded = np.pad(seg, ((0, 0), (fft // 2, fft // 2)), mode="reflect")
        else:
            padded = np.pad(seg, ((0, 0), (fft // 2, fft // 2)), mode="constant")
        total_len = padded.shape[1]
        n_frames = max(1, 1 + (total_len - fft) // hop)
        need_len = (n_frames - 1) * hop + fft
        if need_len > total_len:
            padded = np.pad(
                padded, ((0, 0), (0, need_len - total_len)), mode="constant"
            )

        # Sliding-window view STFT directly into complex64 (no int64 index matrix)
        views = np.lib.stride_tricks.sliding_window_view(padded, fft, axis=1)[:, ::hop]
        Z = np.empty((2, n_frames, n_bins), dtype=np.complex64)
        for ch in range(2):
            ch_views = views[ch]
            for f0 in range(0, n_frames, stft_chunk):
                f1 = min(n_frames, f0 + stft_chunk)
                cw = chunk_w_buf[: f1 - f0]
                np.multiply(ch_views[f0:f1], win, out=cw)
                Z[ch, f0:f1] = sp_fft.rfft(cw, axis=-1, overwrite_x=True)
        del views, padded

        Z_mid = f32_half * (Z[0] + Z[1])
        Z_side = f32_half * (Z[0] - Z[1])
        mag_total = np.abs(Z[0])
        mag_total += np.abs(Z[1])
        mag_total *= f32_half
        mag_total += f32_eps
        mag_mid = np.abs(Z_mid)
        mag_side = np.abs(Z_side)
        del Z_mid, Z_side

        harm_mag, perc_mag = _fast_hpss_f32(mag_total, hpss_kernel)
        del mag_total
        np.power(harm_mag, m_pow, out=harm_mag)
        np.power(perc_mag, m_pow, out=perc_mag)
        hp_sum = harm_mag + perc_mag
        hp_sum += f32_eps
        mask_harm = np.divide(harm_mag, hp_sum, out=harm_mag)
        mask_perc = np.divide(perc_mag, hp_sum, out=perc_mag)
        del hp_sum

        tot_ms = mag_mid + mag_side
        np.multiply(tot_ms, tot_ms, out=tot_ms)
        tot_ms += f32_eps
        np.multiply(mag_mid, mag_mid, out=mag_mid)
        center_ratio = np.divide(mag_mid, tot_ms, out=mag_mid)
        np.clip(center_ratio, f32_zero, f32_one, out=center_ratio)
        del mag_side, tot_ms
        vocal_center = center_ratio * center_ratio

        if mode == "2stem":
            m_voc = mask_harm * vocal_center
            m_voc *= vocal_band
            np.clip(m_voc, f32_zero, f32_one, out=m_voc)
            win_masks = [m_voc]
        elif mode == "6stem":
            assert guitar_band is not None and piano_band is not None
            w_drums = mask_perc
            w_bass = mask_harm * bass_band
            w_bass *= f32_half + f32_half * center_ratio
            one_minus_bass = f32_one - bass_band
            w_vocals = mask_harm * one_minus_bass
            w_vocals *= vocal_band
            w_vocals *= vocal_center
            rem_harm = mask_harm * one_minus_bass
            rem_harm *= f32_one - vocal_center
            np.maximum(f32_zero, rem_harm, out=rem_harm)
            side_ratio = np.clip(f32_one - center_ratio, f32_zero, f32_one)
            w_guitar = rem_harm * guitar_band
            w_guitar *= side_ratio
            w_piano = rem_harm * piano_band
            w_piano *= f32_one - side_ratio
            w_other = f32_one - w_drums
            w_other -= w_bass
            w_other -= w_vocals
            w_other -= w_guitar
            w_other -= w_piano
            np.maximum(f32_zero, w_other, out=w_other)
            w_sum = w_drums + w_bass
            w_sum += w_vocals
            w_sum += w_guitar
            w_sum += w_piano
            w_sum += w_other
            w_sum += f32_eps
            inv_w_sum = np.divide(f32_one, w_sum, out=w_sum)
            w_drums *= inv_w_sum
            w_bass *= inv_w_sum
            w_vocals *= inv_w_sum
            w_guitar *= inv_w_sum
            w_piano *= inv_w_sum
            win_masks = [w_drums, w_bass, w_vocals, w_guitar, w_piano]
        else:
            w_drums = mask_perc
            w_bass = mask_harm * bass_band
            w_bass *= f32_half + f32_half * center_ratio
            w_vocals = mask_harm * (f32_one - bass_band)
            w_vocals *= vocal_band
            w_vocals *= vocal_center
            w_other = f32_one - w_drums
            w_other -= w_bass
            w_other -= w_vocals
            np.maximum(f32_zero, w_other, out=w_other)
            w_sum = w_drums + w_bass
            w_sum += w_vocals
            w_sum += w_other
            w_sum += f32_eps
            inv_w_sum = np.divide(f32_one, w_sum, out=w_sum)
            w_drums *= inv_w_sum
            w_bass *= inv_w_sum
            w_vocals *= inv_w_sum
            win_masks = [w_drums, w_bass, w_vocals]

        win_arrays = _reconstruct_stems_batched_f32_arrays(
            Z, win_masks, seg_len, fft, hop, _scratch=ola_scratch
        )
        del Z, win_masks

        trim_l = w_start - ext_start
        trim_r = trim_l + (w_end - w_start)
        for s_idx, arr in enumerate(win_arrays):
            stem_out[s_idx][:, w_start:w_end] = arr[:, trim_l:trim_r]
        del win_arrays

    # Exact time-domain subtraction for remainder stem
    rem_data = stereo.copy()
    for arr in stem_out:
        rem_data -= arr

    def _wrap(arr: np.ndarray) -> AudioBuffer:
        return (
            AudioBuffer._from_trusted(arr)
            if sr == SAMPLE_RATE
            else AudioBuffer(arr, sr)
        )

    stems_dict: dict[str, AudioBuffer] = {
        k: _wrap(arr) for k, arr in zip(non_rem_keys, stem_out, strict=True)
    }
    stems_dict[rem_key] = _wrap(rem_data)
    return StemSeparationResult(
        stems=stems_dict,
        mode=mode,
        backend="dsp",
        sample_rate=sr,
    )


class _BuiltinDSPStemBackend:
    name = "dsp"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        **kwargs: Any,
    ) -> StemSeparationResult:
        return _dsp_separate_stems(buf, mode=mode, **kwargs)


class _LibrosaHPSSStemBackend:
    """Optional librosa-backed HPSS backend (lazy import per ADR 0005)."""

    name = "librosa"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "4stem",
        n_fft: int = 2048,
        hop_length: int = 512,
        margin: float = 2.0,
        **kwargs: Any,
    ) -> StemSeparationResult:
        if mode not in ("2stem", "4stem", "6stem"):
            raise ParameterValidationError(
                f"mode must be '2stem', '4stem', or '6stem', got {mode!r}"
            )
        import librosa

        sr = int(buf.sample_rate)
        stereo = _ensure_stereo(buf.data)
        n_samples = stereo.shape[1]
        if n_samples == 0:
            res = _dsp_separate_stems(buf, mode=mode)
            return StemSeparationResult(
                stems=res.stems, mode=mode, backend="librosa", sample_rate=sr
            )

        nperseg = min(int(n_fft), max(64, n_samples))
        hop = min(int(hop_length), max(1, nperseg // 2))
        s_l = librosa.stft(stereo[0], n_fft=nperseg, hop_length=hop)
        s_r = librosa.stft(stereo[1], n_fft=nperseg, hop_length=hop)
        mag = 0.5 * (np.abs(s_l) + np.abs(s_r))
        h_mask, p_mask = librosa.decompose.hpss(
            mag, margin=max(1.0, float(margin)), mask=True
        )
        h_mask = h_mask.astype(np.float32, copy=False)
        p_mask = p_mask.astype(np.float32, copy=False)

        def _inv(mask: np.ndarray) -> AudioBuffer:
            xl = librosa.istft(s_l * mask, hop_length=hop, length=n_samples)
            xr = librosa.istft(s_r * mask, hop_length=hop, length=n_samples)
            return AudioBuffer(np.stack([xl, xr], axis=0).astype(np.float32), sr)

        freqs = librosa.fft_frequencies(sr=sr, n_fft=nperseg).astype(np.float32)[
            :, None
        ]
        z_mid = 0.5 * (s_l + s_r)
        z_side = 0.5 * (s_l - s_r)
        center = np.clip(
            (np.abs(z_mid) ** 2) / ((np.abs(z_mid) + np.abs(z_side)) ** 2 + 1e-10),
            0.0,
            1.0,
        ).astype(np.float32)
        vocal_band = np.clip((freqs - 160.0) / 140.0, 0.0, 1.0) * np.clip(
            (7500.0 - freqs) / 2000.0, 0.0, 1.0
        )
        bass_band = np.clip((260.0 - freqs) / 120.0, 0.0, 1.0)
        voc_center = center * center

        if mode == "2stem":
            vocals_buf = _inv(np.clip(h_mask * voc_center * vocal_band, 0.0, 1.0))
            acc_data = (stereo - vocals_buf.data).astype(np.float32, copy=False)
            return StemSeparationResult(
                stems={
                    "vocals": vocals_buf,
                    "accompaniment": AudioBuffer(acc_data, sr),
                },
                mode="2stem",
                backend="librosa",
                sample_rate=sr,
            )

        w_drums = p_mask
        w_bass = h_mask * bass_band * (0.5 + 0.5 * center)
        w_vocals = h_mask * (1.0 - bass_band) * vocal_band * voc_center
        if mode == "6stem":
            rem_h = np.maximum(0.0, h_mask * (1.0 - bass_band) * (1.0 - voc_center))
            w_guitar = rem_h * (1.0 - center)
            w_piano = rem_h * center
            w_other = np.maximum(
                0.0, 1.0 - w_drums - w_bass - w_vocals - w_guitar - w_piano
            )
            inv_s = 1.0 / (
                w_drums + w_bass + w_vocals + w_guitar + w_piano + w_other + 1e-10
            )
            drums_b = _inv(w_drums * inv_s)
            bass_b = _inv(w_bass * inv_s)
            vocals_b = _inv(w_vocals * inv_s)
            guitar_b = _inv(w_guitar * inv_s)
            piano_b = _inv(w_piano * inv_s)
            other_d = (
                stereo
                - drums_b.data
                - bass_b.data
                - vocals_b.data
                - guitar_b.data
                - piano_b.data
            ).astype(np.float32, copy=False)
            return StemSeparationResult(
                stems={
                    "drums": drums_b,
                    "bass": bass_b,
                    "vocals": vocals_b,
                    "guitar": guitar_b,
                    "piano": piano_b,
                    "other": AudioBuffer(other_d, sr),
                },
                mode="6stem",
                backend="librosa",
                sample_rate=sr,
            )

        w_other = np.maximum(0.0, 1.0 - w_drums - w_bass - w_vocals)
        inv_s = 1.0 / (w_drums + w_bass + w_vocals + w_other + 1e-10)
        drums_b = _inv(w_drums * inv_s)
        bass_b = _inv(w_bass * inv_s)
        vocals_b = _inv(w_vocals * inv_s)
        other_d = (stereo - drums_b.data - bass_b.data - vocals_b.data).astype(
            np.float32, copy=False
        )
        return StemSeparationResult(
            stems={
                "drums": drums_b,
                "bass": bass_b,
                "vocals": vocals_b,
                "other": AudioBuffer(other_d, sr),
            },
            mode="4stem",
            backend="librosa",
            sample_rate=sr,
        )


class _NeuralSixStemBackend:
    """Optional on-demand neural 6-stem backend (requires optional ``demucs`` + ``torch``)."""

    name = "neural"

    def separate(
        self,
        buf: AudioBuffer,
        *,
        mode: StemMode = "6stem",
        model: str = "htdemucs_6s",
        device: str = "cpu",
        **kwargs: Any,
    ) -> StemSeparationResult:
        try:
            import torch  # type: ignore[import-not-found]
            from demucs.apply import apply_model  # type: ignore[import-not-found]
            from demucs.pretrained import get_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingDependencyError(
                "Neural 6-stem separation requires optional 'demucs' and 'torch' packages. "
                "Install them (e.g. `uv pip install demucs torch`) or use backend='dsp' / backend='librosa'."
            ) from exc

        net = get_model(model)
        net.to(device)
        net.eval()
        stereo = _ensure_stereo(buf.data)
        wav = torch.from_numpy(stereo).unsqueeze(0).to(device)
        with torch.no_grad():
            est = apply_model(net, wav, device=device)[0].cpu().numpy()
        stems = {
            name: AudioBuffer(
                np.ascontiguousarray(est[idx], dtype=np.float32), int(buf.sample_rate)
            )
            for idx, name in enumerate(net.sources)
        }
        return StemSeparationResult(
            stems=stems,
            mode=mode,
            backend="neural",
            sample_rate=int(buf.sample_rate),
        )


_STEM_BACKENDS: dict[str, StemSeparationBackend] = {
    "dsp": _BuiltinDSPStemBackend(),
    "librosa": _LibrosaHPSSStemBackend(),
    "neural": _NeuralSixStemBackend(),
    "htdemucs_6s": _NeuralSixStemBackend(),
}


def register_stem_backend(name: str, backend: StemSeparationBackend) -> None:
    """Register a custom pluggable stem separation backend."""
    key = str(name).strip().lower()
    if not key:
        raise ParameterValidationError(
            "Stem backend name must be non-empty.",
            parameter="name",
            value=name,
            hint="Pass a non-empty stem backend name string.",
        )
    if not hasattr(backend, "separate") or not callable(
        getattr(backend, "separate", None)
    ):
        raise TypeValidationError(
            f"Stem backend must implement callable .separate(), got {type(backend).__name__}.",
            parameter="backend",
            expected_type="StemSeparationBackend",
            hint="Pass an object conforming to StemSeparationBackend.",
        )
    _STEM_BACKENDS[key] = backend


def get_stem_backend(name: str = "dsp") -> StemSeparationBackend:
    """Retrieve a registered stem separation backend by name."""
    key = str(name).strip().lower()
    if key not in _STEM_BACKENDS:
        valid = ", ".join(sorted(_STEM_BACKENDS))
        raise ParameterValidationError(
            f"Unknown stem backend '{name}'. Available: {valid}",
            parameter="name",
            value=name,
            hint=f"Choose one of: {valid}.",
        )
    return _STEM_BACKENDS[key]


def separate_stems(
    buf: AudioBuffer,
    *,
    mode: StemMode = "4stem",
    backend: str | StemSeparationBackend = "dsp",
    **kwargs: Any,
) -> StemSeparationResult:
    """Separate ``buf`` into 2 stems (vocals/accompaniment) or 4 stems (drums/bass/vocals/other)."""
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"buf must be an AudioBuffer, got {type(buf).__name__}.",
            parameter="buf",
            expected_type="AudioBuffer",
            hint="Pass an AudioBuffer instance to separate_stems().",
        )
    impl = get_stem_backend(backend) if isinstance(backend, str) else backend
    if not hasattr(impl, "separate") or not callable(getattr(impl, "separate", None)):
        raise TypeValidationError(
            f"backend must be a registered backend name or StemSeparationBackend, got {type(backend).__name__}.",
            parameter="backend",
            expected_type="str | StemSeparationBackend",
            hint="Pass 'dsp', 'librosa', 'neural', or a StemSeparationBackend instance.",
        )
    return impl.separate(buf, mode=mode, **kwargs)


# ------------------------------------------------------------------ Transient Drum Analysis


@dataclass(frozen=True)
class DrumHit:
    """A single detected percussive transient with drum class and velocity."""

    time_sec: float
    beat: float
    sample_index: int
    peak_db: float
    velocity: int
    drum_class: DrumClass
    midi_note: int
    spectral_centroid_hz: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this drum hit to a JSON-safe dictionary."""
        return {
            "time_sec": float(self.time_sec),
            "beat": float(self.beat),
            "sample_index": int(self.sample_index),
            "peak_db": float(self.peak_db),
            "velocity": int(self.velocity),
            "drum_class": str(self.drum_class),
            "midi_note": int(self.midi_note),
            "spectral_centroid_hz": float(self.spectral_centroid_hz),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DrumHit:
        """Reconstruct a :class:`DrumHit` from a serialized dictionary."""
        return cls(
            time_sec=float(data["time_sec"]),
            beat=float(data["beat"]),
            sample_index=int(data["sample_index"]),
            peak_db=float(data["peak_db"]),
            velocity=int(data["velocity"]),
            drum_class=data["drum_class"],  # type: ignore[arg-type]
            midi_note=int(data["midi_note"]),
            spectral_centroid_hz=float(data["spectral_centroid_hz"]),
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize this drum hit to a JSON string."""
        import json

        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


@dataclass(frozen=True)
class DrumTransientAnalysis:
    """Transient drum analysis output for drum replacement and groove extraction."""

    hits: list[DrumHit] = field(default_factory=list)
    bpm: float = 120.0
    sample_rate: int = SAMPLE_RATE
    duration_sec: float = 0.0

    def counts_by_class(self) -> Mapping[str, int]:
        counts: dict[str, int] = {}
        for h in self.hits:
            counts[h.drum_class] = counts.get(h.drum_class, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Serialize this transient analysis to a JSON-safe dictionary."""
        return {
            "bpm": float(self.bpm),
            "sample_rate": int(self.sample_rate),
            "duration_sec": float(self.duration_sec),
            "counts_by_class": dict(self.counts_by_class()),
            "hits": [h.to_dict() for h in self.hits],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DrumTransientAnalysis:
        """Reconstruct a :class:`DrumTransientAnalysis` from a serialized dictionary."""
        raw_hits = data.get("hits") or []
        hits = [h if isinstance(h, DrumHit) else DrumHit.from_dict(h) for h in raw_hits]
        return cls(
            hits=hits,
            bpm=float(data.get("bpm", 120.0)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            duration_sec=float(data.get("duration_sec", 0.0)),
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize this transient analysis to a JSON string."""
        import json

        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


def analyze_drum_transients(
    buf: AudioBuffer,
    *,
    bpm: float = 120.0,
    threshold_db: float = -28.0,
    min_gap_ms: float = 45.0,
    sensitivity: float = 0.5,
) -> DrumTransientAnalysis:
    """Detect drum transients and classify each hit into kick/snare/hat/perc (pure NumPy/SciPy)."""
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"buf must be an AudioBuffer, got {type(buf).__name__}.",
            parameter="buf",
            value=type(buf).__name__,
            hint="Pass an AudioBuffer instance to analyze_drum_transients().",
        )
    bpm_val = validate_finite_float("bpm", bpm, strictly_positive=True)
    threshold_val = validate_finite_float("threshold_db", threshold_db)
    min_gap_val = validate_finite_float("min_gap_ms", min_gap_ms, min_value=0.0)
    sens_val = validate_finite_float(
        "sensitivity", sensitivity, min_value=0.0, max_value=1.0
    )
    sr = int(buf.sample_rate)
    mono = np.mean(_ensure_stereo(buf.data), axis=0).astype(np.float64)
    n_samples = mono.shape[0]
    dur_sec = n_samples / float(sr) if sr > 0 else 0.0
    bpm_f = max(20.0, bpm_val)
    if n_samples < 256:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    # Short-time energy & spectral flux onset detection
    hop = 128
    win = 512
    freqs, _, Z = stft(mono, fs=sr, nperseg=win, noverlap=win - hop)
    mag = np.abs(Z)
    flux = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1])).sum(axis=0)
    if np.max(flux) <= 1e-12:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    sens = float(np.clip(sens_val, 0.0, 1.0))
    # Adaptive local threshold
    flux_norm = flux / (np.max(flux) + 1e-12)
    flux_thresh = float(0.06 + (1.0 - sens) * 0.28)
    amp_thresh = float(10.0 ** (threshold_val / 20.0))
    min_gap_frames = max(1, round((min_gap_val / 1000.0) * sr / hop))

    peak_frames: list[int] = []
    last_frame = -min_gap_frames
    for i in range(1, len(flux_norm) - 1):
        if i - last_frame < min_gap_frames:
            continue
        if (
            flux_norm[i] >= flux_thresh
            and flux_norm[i] >= flux_norm[i - 1]
            and flux_norm[i] >= flux_norm[i + 1]
        ):
            s0 = max(0, i * hop - hop)
            s1 = min(n_samples, s0 + win)
            local_peak = float(np.max(np.abs(mono[s0:s1])))
            if local_peak >= amp_thresh:
                peak_frames.append(i)
                last_frame = i

    if not peak_frames:
        return DrumTransientAnalysis(
            hits=[], bpm=bpm_f, sample_rate=sr, duration_sec=dur_sec
        )

    # Classify each transient using sub/mid/high spectral band energies
    low_mask = freqs < 180.0
    mid_mask = (freqs >= 180.0) & (freqs < 2500.0)
    high_mask = freqs >= 2500.0

    hit_peaks = []
    for f_idx in peak_frames:
        s0 = max(0, f_idx * hop - hop)
        s1 = min(n_samples, s0 + win * 2)
        hit_peaks.append(float(np.max(np.abs(mono[s0:s1]))))
    max_peak = max(hit_peaks) if hit_peaks else 1.0
    max_peak = max(max_peak, 1e-6)

    hits: list[DrumHit] = []
    for f_idx, pk in zip(peak_frames, hit_peaks):
        sample_idx = min(n_samples - 1, max(0, f_idx * hop))
        time_sec = sample_idx / float(sr)
        beat = time_sec * bpm_f / 60.0
        peak_db = float(20.0 * np.log10(max(pk, 1e-9)))
        vel = int(np.clip(round(36.0 + 91.0 * (pk / max_peak)), 1, 127))

        # Average spectrum across 3 frames around the transient
        sl = slice(f_idx, min(mag.shape[1], f_idx + 3))
        spec = np.mean(mag[:, sl], axis=1)
        spec_sum = float(np.sum(spec)) + 1e-12
        centroid = float(np.sum(freqs * spec) / spec_sum)
        e_low = float(np.sum(spec[low_mask] ** 2))
        e_mid = float(np.sum(spec[mid_mask] ** 2))
        e_high = float(np.sum(spec[high_mask] ** 2))
        e_tot = e_low + e_mid + e_high + 1e-12

        if (e_low / e_tot) >= 0.45 and centroid < 600.0:
            d_class: DrumClass = "kick"
        elif (e_high / e_tot) >= 0.45 or centroid >= 3500.0:
            d_class = "hat"
        elif (e_mid / e_tot) >= 0.35:
            d_class = "snare"
        else:
            d_class = "perc"

        hits.append(
            DrumHit(
                time_sec=round(time_sec, 6),
                beat=round(beat, 6),
                sample_index=sample_idx,
                peak_db=round(peak_db, 3),
                velocity=vel,
                drum_class=d_class,
                midi_note=DRUM_CLASS_MIDI_NOTES[d_class],
                spectral_centroid_hz=round(centroid, 2),
            )
        )

    return DrumTransientAnalysis(
        hits=hits,
        bpm=bpm_f,
        sample_rate=sr,
        duration_sec=dur_sec,
    )
