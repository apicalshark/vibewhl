"""Spectral Modeling Synthesis (SMS: Sinusoidal + Stochastic FFT Resynthesis) for vibewhl.

Implements Xavier Serra's Spectral Modeling Synthesis with Fast Griffin-Lim phase reconstruction
(Perraudin et al., 2013), supporting both single-resolution (`analyze_sms` / `synthesize_sms`)
and 2-band Multi-Resolution crossover (`analyze_multires_sms` / `synthesize_multires_sms`):
    s(t) = sum_k A_k(t) * cos(theta_k(t))  +  (u * h)(t)

Key V12 upgrades:
- Asymmetric Hann mainlobe sinusoidal reconstruction from parabolically interpolated sub-bin peaks.
- Exact Serra SMS stochastic residual: `E = sqrt(max(0, |X|^2 - |S_harm|^2))` summarized into
  compact log-frequency bands (no missing skirt/reverb energy).
- Shared-seed float32 Fast Griffin-Lim (`momentum=0.99`) across Mid/Side with exact RMS calibration.
- Stores ZERO raw audio samples and ZERO original STFT phases.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Annotated

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.dsp import (
    _get_jit_kernel,
    normalize_stereo_array,
    safe_sosfilt,
)


def _ola_blocks_3d_kernel(
    y_blocks: np.ndarray, inv_blocks: np.ndarray, f0: int
) -> None:
    b_cnt = inv_blocks.shape[0]
    m_frames = inv_blocks.shape[1]
    k_blk = inv_blocks.shape[2]
    hop = inv_blocks.shape[3]
    for b in range(b_cnt):
        for f in range(m_frames):
            base = f0 + f
            for j in range(k_blk):
                dst = base + j
                for h in range(hop):
                    y_blocks[b, dst, h] += inv_blocks[b, f, j, h]


def _scatter_harmonic_mag_kernel(
    peak_bins: np.ndarray,
    amps: np.ndarray,
    w0: np.ndarray,
    wm1: np.ndarray,
    wp1: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    n_frames = peak_bins.shape[0]
    n_partials = peak_bins.shape[1]
    harm_mag = np.zeros((n_bins, n_frames), dtype=np.float32)
    max_b = n_bins - 1
    for f in range(n_frames):
        for p in range(n_partials):
            b = int(peak_bins[f, p])
            a_true = amps[f, p]
            if a_true <= 0.0:
                continue
            a0 = a_true * w0[f, p]
            if 0 <= b <= max_b and a0 > harm_mag[b, f]:
                harm_mag[b, f] = a0
            bm1 = b - 1 if b > 0 else 0
            am1 = a_true * wm1[f, p]
            harm_mag[bm1, f] = max(harm_mag[bm1, f], am1)
            bp1 = b + 1 if b < max_b else max_b
            ap1 = a_true * wp1[f, p]
            harm_mag[bp1, f] = max(harm_mag[bp1, f], ap1)
    return harm_mag


def _synthesize_sinusoids_kernel(
    peak_freqs_hz: np.ndarray,
    peak_amps: np.ndarray,
    n_samples: int,
    hop_length: int,
    sample_rate: float,
    harmonic_gain: float,
) -> np.ndarray:
    """Phase-continuous additive oscillator bank with frame-to-frame partial matching."""
    n_frames = peak_freqs_hz.shape[0]
    n_partials = peak_freqs_hz.shape[1]
    out = np.zeros(n_samples, dtype=np.float64)
    if n_samples <= 0 or n_frames <= 0 or n_partials <= 0 or harmonic_gain <= 0.0:
        return out

    two_pi = 2.0 * np.pi
    inv_sr = 1.0 / sample_rate
    scale = 2.0 * harmonic_gain

    # Track state at current frame f
    tr_freq = np.zeros(n_partials, dtype=np.float64)
    tr_amp = np.zeros(n_partials, dtype=np.float64)
    tr_phase = np.zeros(n_partials, dtype=np.float64)
    tr_active = np.zeros(n_partials, dtype=np.int8)

    nxt_freq = np.zeros(n_partials, dtype=np.float64)
    nxt_amp = np.zeros(n_partials, dtype=np.float64)
    nxt_phase = np.zeros(n_partials, dtype=np.float64)
    nxt_active = np.zeros(n_partials, dtype=np.int8)
    used_next = np.zeros(n_partials, dtype=np.int8)

    # Initialize from frame 0
    for p in range(n_partials):
        a0 = float(peak_amps[0, p]) * scale
        f0 = float(peak_freqs_hz[0, p])
        if a0 > 1e-7 and f0 > 0.0:
            tr_freq[p] = f0
            tr_amp[p] = a0
            tr_phase[p] = 0.0
            tr_active[p] = 1

    # Single-frame degenerate case: render constant sinusoids
    if n_frames == 1:
        for p in range(n_partials):
            if tr_active[p] == 0:
                continue
            w = two_pi * tr_freq[p] * inv_sr
            a = tr_amp[p]
            ph = tr_phase[p]
            c = np.cos(ph)
            s_val = np.sin(ph)
            cw = np.cos(w)
            sw = np.sin(w)
            for s in range(n_samples):
                out[s] += a * c
                nc = c * cw - s_val * sw
                s_val = s_val * cw + c * sw
                c = nc
                if (s & 4095) == 4095:
                    inv_r = 1.0 / np.sqrt(c * c + s_val * s_val)
                    c *= inv_r
                    s_val *= inv_r
        return out

    inv_hop = 1.0 / float(hop_length)

    for f in range(n_frames - 1):
        start = f * hop_length
        if start >= n_samples:
            break
        seg_len = hop_length
        if start + seg_len > n_samples:
            seg_len = n_samples - start

        # Reset next-frame tracking arrays
        for p in range(n_partials):
            nxt_active[p] = 0
            used_next[p] = 0

        # 1. Match active tracks from frame f to frame f+1 (nearest freq within tolerance)
        for p in range(n_partials):
            if tr_active[p] == 0:
                continue
            f_prev = tr_freq[p]
            a_prev = tr_amp[p]
            ph = tr_phase[p]
            tol = 25.0
            rel_tol = 0.04 * f_prev
            tol = max(tol, rel_tol)

            best_q = -1
            best_diff = tol
            for q in range(n_partials):
                if used_next[q] != 0:
                    continue
                a_cand = float(peak_amps[f + 1, q]) * scale
                f_cand = float(peak_freqs_hz[f + 1, q])
                if a_cand <= 1e-7 or f_cand <= 0.0:
                    continue
                diff = abs(f_cand - f_prev)
                if diff <= best_diff:
                    best_diff = diff
                    best_q = q

            if best_q >= 0:
                used_next[best_q] = 1
                f_next = float(peak_freqs_hz[f + 1, best_q])
                a_next = float(peak_amps[f + 1, best_q]) * scale
                df_step = (f_next - f_prev) * inv_hop
                da_step = (a_next - a_prev) * inv_hop
                w0 = two_pi * f_prev * inv_sr
                dw = two_pi * df_step * inv_sr
                c = np.cos(ph)
                s_val = np.sin(ph)
                cw = np.cos(w0)
                sw = np.sin(w0)
                cur_a = a_prev
                if abs(dw) <= 1e-12:
                    for s in range(seg_len):
                        out[start + s] += cur_a * c
                        nc = c * cw - s_val * sw
                        s_val = s_val * cw + c * sw
                        c = nc
                        cur_a += da_step
                    ph = ph + w0 * float(seg_len)
                else:
                    cdw = np.cos(dw)
                    sdw = np.sin(dw)
                    for s in range(seg_len):
                        out[start + s] += cur_a * c
                        nc = c * cw - s_val * sw
                        s_val = s_val * cw + c * sw
                        c = nc
                        ncw = cw * cdw - sw * sdw
                        sw = sw * cdw + cw * sdw
                        cw = ncw
                        cur_a += da_step
                    ph = (
                        ph
                        + w0 * float(seg_len)
                        + 0.5 * dw * float(seg_len) * float(seg_len - 1)
                    )
                # Wrap phase into [0, 2*pi)
                ph = ph - two_pi * np.floor(ph / two_pi)
                nxt_freq[best_q] = f_next
                nxt_amp[best_q] = a_next
                nxt_phase[best_q] = ph
                nxt_active[best_q] = 1
            else:
                # Dying track: 1-hop linear fade-out
                da_step = -a_prev * inv_hop
                w = two_pi * f_prev * inv_sr
                c = np.cos(ph)
                s_val = np.sin(ph)
                cw = np.cos(w)
                sw = np.sin(w)
                cur_a = a_prev
                for s in range(seg_len):
                    out[start + s] += cur_a * c
                    nc = c * cw - s_val * sw
                    s_val = s_val * cw + c * sw
                    c = nc
                    cur_a += da_step

        # 2. Born partials in frame f+1: 1-hop linear fade-in
        for q in range(n_partials):
            if used_next[q] != 0:
                continue
            a_next = float(peak_amps[f + 1, q]) * scale
            f_next = float(peak_freqs_hz[f + 1, q])
            if a_next <= 1e-7 or f_next <= 0.0:
                continue
            da_step = a_next * inv_hop
            w = two_pi * f_next * inv_sr
            c = 1.0
            s_val = 0.0
            cw = np.cos(w)
            sw = np.sin(w)
            cur_a = 0.0
            for s in range(seg_len):
                out[start + s] += cur_a * c
                nc = c * cw - s_val * sw
                s_val = s_val * cw + c * sw
                c = nc
                cur_a += da_step
            ph = w * float(seg_len)
            ph = ph - two_pi * np.floor(ph / two_pi)
            nxt_freq[q] = f_next
            nxt_amp[q] = a_next
            nxt_phase[q] = ph
            nxt_active[q] = 1

        # Copy next state -> current state
        for p in range(n_partials):
            tr_freq[p] = nxt_freq[p]
            tr_amp[p] = nxt_amp[p]
            tr_phase[p] = nxt_phase[p]
            tr_active[p] = nxt_active[p]

    return out


class _Float32STFTPlan:
    """Precomputed float32/complex64 STFT & ISTFT plan matching scipy.signal.stft conventions.

    Matches `scipy.signal.stft(..., window="hann", boundary="zeros", padded=True, scaling="spectrum")`
    with zero-padding for short buffers (`n_samples < n_fft`) and clamped `hop_length`.
    Supports both 1-D mono `(n_samples,)` / `(n_bins, n_frames)` and batched `(..., n_samples)` /
    `(..., n_bins, n_frames)` arrays.
    """

    def __init__(self, *, n_fft: int, hop_length: int, n_samples: int) -> None:
        self.n_fft = int(n_fft)
        self.hop_length = int(min(max(1, hop_length), self.n_fft))
        self.n_samples = int(max(0, n_samples))
        self.effective_samples = max(self.n_samples, self.n_fft)
        self.pad_left = self.n_fft // 2
        self.pad_right = self.n_fft // 2
        n_ext = self.effective_samples + self.pad_left + self.pad_right
        self.n_add = (-(n_ext - self.n_fft)) % self.hop_length
        self.padded_len = n_ext + self.n_add
        self.n_frames = 1 + (self.padded_len - self.n_fft) // self.hop_length
        self.n_bins = self.n_fft // 2 + 1

        from scipy import signal

        self.win = signal.get_window("hann", self.n_fft, fftbins=True).astype(
            np.float32
        )
        win_sum = float(np.sum(self.win, dtype=np.float64))
        self.scale = np.float32(1.0 / win_sum)
        self.synth_win = (self.win * np.float32(win_sum)).astype(np.float32)
        self._win2 = (self.win * self.win).astype(np.float32)

        self._blocks_per_frame = (self.n_fft + self.hop_length - 1) // self.hop_length
        self._pad_extra = self._blocks_per_frame * self.hop_length - self.n_fft
        self.out_len = self.n_fft + (self.n_frames - 1) * self.hop_length
        self.inv_norm = self._build_inv_norm(self.n_frames)

    def _build_inv_norm(self, n_frames: int) -> np.ndarray:
        k = self._blocks_per_frame
        hop = self.hop_length
        out_len = self.n_fft + (n_frames - 1) * hop
        alloc_len = (n_frames + k - 1) * hop
        norm = np.zeros(alloc_len, dtype=np.float32)
        win2_padded = (
            self._win2
            if self._pad_extra == 0
            else np.pad(self._win2, (0, self._pad_extra))
        )
        norm_blocks = norm.reshape(n_frames + k - 1, hop)
        win2_blocks = win2_padded.reshape(k, hop)
        for j in range(k):
            norm_blocks[j : j + n_frames, :] += win2_blocks[j]
        norm_valid = norm[:out_len]
        return np.where(
            norm_valid > np.float32(1e-10),
            np.float32(1.0) / np.maximum(norm_valid, np.float32(1e-10)),
            np.float32(0.0),
        ).astype(np.float32)

    _FRAME_CHUNK_SIZE: int = 256

    def stft_single_frame(self, x: np.ndarray, frame_idx: int) -> np.ndarray:
        """Compute a single float32->complex64 STFT frame `(..., n_bins)` without full-buffer FFT."""
        from scipy import fft as sp_fft

        arr = np.asarray(x, dtype=np.float32)
        batch_shape = arr.shape[:-1]
        n_in = min(arr.shape[-1], self.effective_samples)
        f_idx = min(self.n_frames - 1, max(0, int(frame_idx)))
        start_pad = f_idx * self.hop_length
        frame_buf = np.zeros((*batch_shape, self.n_fft), dtype=np.float32)
        src_start = start_pad - self.pad_left
        src_end = src_start + self.n_fft
        valid_s = max(0, src_start)
        valid_e = min(n_in, src_end)
        if valid_s < valid_e:
            dst_s = valid_s - src_start
            frame_buf[..., dst_s : dst_s + (valid_e - valid_s)] = arr[
                ..., valid_s:valid_e
            ]
        frame_buf *= self.win
        z_frame = sp_fft.rfft(frame_buf, n=self.n_fft, axis=-1)
        z_frame *= self.scale
        return z_frame.astype(np.complex64, copy=False)

    def stft_frames(
        self,
        x: np.ndarray,
        *,
        x_pad_buf: np.ndarray | None = None,
        win_blk_buf: np.ndarray | None = None,
        z_out_buf: np.ndarray | None = None,
        workers: int = -1,
    ) -> np.ndarray:
        """Compute float32->complex64 STFT in C-contiguous `(..., n_frames, n_bins)` layout."""
        from scipy import fft as sp_fft

        arr = np.asarray(x, dtype=np.float32)
        batch_shape = arr.shape[:-1]
        n_in = min(arr.shape[-1], self.effective_samples)
        pad_shape = (*batch_shape, self.padded_len)
        if x_pad_buf is not None and x_pad_buf.shape == pad_shape:
            x_pad = x_pad_buf
            x_pad[..., : self.pad_left] = 0.0
            x_pad[..., self.pad_left + n_in :] = 0.0
        else:
            x_pad = np.zeros(pad_shape, dtype=np.float32)
        if n_in > 0:
            x_pad[..., self.pad_left : self.pad_left + n_in] = arr[..., :n_in]
        frames = np.lib.stride_tricks.sliding_window_view(x_pad, self.n_fft, axis=-1)[
            ..., :: self.hop_length, :
        ]
        n_frames = frames.shape[-2]
        n_bins = self.n_fft // 2 + 1
        chunk = self._FRAME_CHUNK_SIZE
        out_shape = (*batch_shape, n_frames, n_bins)
        use_out = z_out_buf is not None and z_out_buf.shape == out_shape

        if n_frames <= chunk:
            if (
                win_blk_buf is not None
                and win_blk_buf.shape[:-2] == batch_shape
                and win_blk_buf.shape[-2] >= n_frames
                and win_blk_buf.shape[-1] == self.n_fft
            ):
                w_buf = win_blk_buf[..., :n_frames, :]
                np.multiply(frames, self.win, out=w_buf)
                z = sp_fft.rfft(
                    w_buf, n=self.n_fft, axis=-1, overwrite_x=True, workers=workers
                )
            else:
                z = sp_fft.rfft(
                    frames * self.win,
                    n=self.n_fft,
                    axis=-1,
                    overwrite_x=True,
                    workers=workers,
                )
            z *= self.scale
            if use_out and z_out_buf is not None:
                z_out_buf[...] = z
                return z_out_buf
            return z.astype(np.complex64, copy=False)

        z_out = (
            z_out_buf
            if (use_out and z_out_buf is not None)
            else np.empty(out_shape, dtype=np.complex64)
        )
        can_reuse_win = (
            win_blk_buf is not None
            and win_blk_buf.shape[:-2] == batch_shape
            and win_blk_buf.shape[-2] >= chunk
            and win_blk_buf.shape[-1] == self.n_fft
        )
        for f0 in range(0, n_frames, chunk):
            f1 = min(f0 + chunk, n_frames)
            if can_reuse_win and win_blk_buf is not None:
                w_buf = win_blk_buf[..., : f1 - f0, :]
                np.multiply(frames[..., f0:f1, :], self.win, out=w_buf)
                z_blk = sp_fft.rfft(
                    w_buf, n=self.n_fft, axis=-1, overwrite_x=True, workers=workers
                )
            else:
                z_blk = sp_fft.rfft(
                    frames[..., f0:f1, :] * self.win,
                    n=self.n_fft,
                    axis=-1,
                    overwrite_x=True,
                    workers=workers,
                )
            z_blk *= self.scale
            z_out[..., f0:f1, :] = z_blk
        return z_out

    def stft(self, x: np.ndarray) -> np.ndarray:
        """Compute float32->complex64 STFT in C-contiguous `(..., n_bins, n_frames)` layout."""
        return np.ascontiguousarray(
            np.swapaxes(self.stft_frames(x), -1, -2), dtype=np.complex64
        )

    def istft_frames(
        self,
        spec_frames: np.ndarray,
        *,
        y_acc_buf: np.ndarray | None = None,
        workers: int = -1,
    ) -> np.ndarray:
        """Compute complex64->float32 ISTFT from `(..., n_frames, n_bins)` to `(..., n_samples)`."""
        from scipy import fft as sp_fft

        z = np.asarray(spec_frames, dtype=np.complex64)
        batch_shape = z.shape[:-2]
        n_frames = z.shape[-2]
        k = self._blocks_per_frame
        hop = self.hop_length
        out_len = self.n_fft + (n_frames - 1) * hop
        alloc_len = (n_frames + k - 1) * hop
        acc_shape = (*batch_shape, alloc_len)
        if y_acc_buf is not None and y_acc_buf.shape == acc_shape:
            y_acc = y_acc_buf
            y_acc.fill(0.0)
        else:
            y_acc = np.zeros(acc_shape, dtype=np.float32)
        y_blocks_3d = y_acc.reshape(-1, n_frames + k - 1, hop)
        ola_kernel = _get_jit_kernel(_ola_blocks_3d_kernel)

        chunk = self._FRAME_CHUNK_SIZE
        for f0 in range(0, n_frames, chunk):
            f1 = min(f0 + chunk, n_frames)
            inv_blk = sp_fft.irfft(
                z[..., f0:f1, :], n=self.n_fft, axis=-1, workers=workers
            ).astype(np.float32, copy=False)
            inv_blk *= self.synth_win
            if self._pad_extra > 0:
                pad_width = [(0, 0)] * (inv_blk.ndim - 1) + [(0, self._pad_extra)]
                inv_blk = np.pad(inv_blk, pad_width)
            inv_blocks_4d = np.ascontiguousarray(
                inv_blk.reshape(-1, f1 - f0, k, hop), dtype=np.float32
            )
            ola_kernel(y_blocks_3d, inv_blocks_4d, int(f0))

        y_valid = y_acc[..., :out_len]
        inv_norm = (
            self.inv_norm
            if n_frames == self.n_frames
            else self._build_inv_norm(n_frames)
        )
        y_valid *= inv_norm
        end = min(self.pad_left + self.n_samples, out_len)
        out = y_valid[..., self.pad_left : end]
        if out.shape[-1] < self.n_samples:
            pad_width = [(0, 0)] * (out.ndim - 1) + [
                (0, self.n_samples - out.shape[-1])
            ]
            out = np.pad(out, pad_width)
        return out

    def istft(self, spec: np.ndarray) -> np.ndarray:
        """Compute complex64->float32 ISTFT from `(..., n_bins, n_frames)` to `(..., n_samples)`."""
        return self.istft_frames(np.swapaxes(spec, -1, -2))


@dataclass
class SMSChannelModel:
    """Compact parametric Spectral Modeling representation of one mono channel (zero raw audio/phase)."""

    n_samples: int
    n_fft: int
    hop_length: int
    peak_bins: np.ndarray  # int16, shape (n_frames, n_partials)
    peak_freqs_hz: np.ndarray  # float32, shape (n_frames, n_partials)
    peak_amps: np.ndarray  # float32, shape (n_frames, n_partials)
    noise_band_edges_hz: np.ndarray  # float32, shape (n_noise_bands + 1,)
    noise_band_env: np.ndarray  # float32, shape (n_noise_bands, n_frames)
    target_rms: float = 0.0


@dataclass
class SMSModel:
    """Mid/Side stereo parametric SMS model (sinusoidal partials + stochastic noise envelopes)."""

    mid: SMSChannelModel
    side: SMSChannelModel
    sample_rate: int = SAMPLE_RATE


@dataclass
class MultiResSMSModel:
    """Two-band crossover Multi-Resolution SMS model (high-freq-res low band + high-time-res high band)."""

    low: SMSModel
    high: SMSModel
    crossover_hz: float = 1200.0
    sample_rate: int = SAMPLE_RATE


def _hann_mainlobe(delta: np.ndarray) -> np.ndarray:
    """Magnitude of the continuous Hann window mainlobe at bin offset `delta` in float32.

    Uses the analytic identity |sin(pi*d) / (pi*d*(1-d^2))| with smooth limit handling
    at d=0 (1.0) and |d|=1 (0.5).
    """
    d = np.asarray(delta, dtype=np.float32)
    ad = np.abs(d)
    pi_f32 = np.float32(np.pi)
    denom = pi_f32 * d * (np.float32(1.0) - d * d)
    safe_denom = np.where(np.abs(denom) > np.float32(1e-12), denom, np.float32(1.0))
    val = np.abs(np.sin(pi_f32 * d) / safe_denom)
    val = np.where(ad < np.float32(1e-5), np.float32(1.0), val)
    val = np.where(
        np.abs(ad - np.float32(1.0)) < np.float32(1e-5), np.float32(0.5), val
    )
    return val.astype(np.float32, copy=False)


def _reconstruct_harmonic_mag(
    peak_bins: np.ndarray,
    peak_freqs_hz: np.ndarray,
    peak_amps: np.ndarray,
    *,
    n_bins: int,
    n_fft: int,
    sample_rate: int,
    harmonic_gain: float = 1.0,
) -> np.ndarray:
    """Reconstruct sinusoidal magnitude spectrogram using asymmetric Hann mainlobe weights."""
    df = np.float32(float(sample_rate) / float(n_fft))
    bins_f32 = peak_bins.astype(np.float32)
    delta = np.clip(
        peak_freqs_hz.astype(np.float32) / df - bins_f32,
        np.float32(-0.5),
        np.float32(0.5),
    )
    w0 = np.ascontiguousarray(
        np.maximum(_hann_mainlobe(delta), np.float32(1e-6)), dtype=np.float32
    )
    wm1 = np.ascontiguousarray(
        _hann_mainlobe(np.float32(-1.0) - delta), dtype=np.float32
    )
    wp1 = np.ascontiguousarray(
        _hann_mainlobe(np.float32(1.0) - delta), dtype=np.float32
    )
    amps = np.ascontiguousarray(
        peak_amps.astype(np.float32) * np.float32(harmonic_gain), dtype=np.float32
    )
    bins_i32 = np.ascontiguousarray(peak_bins, dtype=np.int32)
    kernel = _get_jit_kernel(_scatter_harmonic_mag_kernel)
    return np.asarray(
        kernel(bins_i32, amps, w0, wm1, wp1, int(n_bins)), dtype=np.float32
    )


def _build_hybrid_band_edges(lo_hz: float, hi_hz: float, n_bands: int) -> np.ndarray:
    """Hybrid linear (<300 Hz) + logarithmic (>=300 Hz) band edges so sub-bass bins are never skipped."""
    if lo_hz < 250.0 and hi_hz > 350.0 and n_bands >= 24:
        n_lo = min(16, n_bands // 4)
        low_edges = np.linspace(0.0 if lo_hz <= 25.0 else lo_hz, 300.0, n_lo + 1)
        hi_edges = np.geomspace(300.0, hi_hz, n_bands - n_lo + 1)
        return np.concatenate([low_edges[:-1], hi_edges]).astype(np.float32)
    return np.geomspace(max(1.0, lo_hz), hi_hz, n_bands + 1).astype(np.float32)


def _analyze_channel(
    mono: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    n_partials: int,
    n_noise_bands: int,
    sample_rate: int,
    f_min_hz: float = 20.0,
    f_max_hz: float | None = None,
    zxx: np.ndarray | None = None,
) -> SMSChannelModel:
    n_samples = mono.size
    target_rms = (
        float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if n_samples > 0 else 0.0
    )
    # Buffers shorter than one FFT (or hop > n_fft) are zero-padded to one frame
    # and hop is clamped so analysis always proceeds.
    hop_length = int(min(max(1, hop_length), n_fft))
    if zxx is None:
        plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop_length, n_samples=n_samples)
        zxx = plan.stft(mono.astype(np.float32, copy=False))
    mag = np.abs(zxx).astype(np.float32, copy=False)
    n_bins, n_frames = mag.shape

    # Local spectral peak detection on total magnitude (Serra SMS sinusoidal analysis),
    # restricted to the requested partial frequency range.
    is_peak = np.zeros_like(mag, dtype=bool)
    is_peak[1:-1, :] = (mag[1:-1, :] > mag[:-2, :]) & (mag[1:-1, :] >= mag[2:, :])
    peak_vals = np.where(is_peak, mag, np.float32(-1.0))
    bin_freqs = np.arange(n_bins, dtype=np.float64) * (
        float(sample_rate) / float(n_fft)
    )
    f_hi = float(sample_rate) * 0.5 if f_max_hz is None else float(f_max_hz)
    out_of_range = (bin_freqs < float(f_min_hz)) | (bin_freqs > f_hi)
    if np.any(out_of_range):
        peak_vals[out_of_range, :] = np.float32(-1.0)

    k = min(n_partials, max(1, n_bins - 2))
    top_bins = np.argpartition(peak_vals, -k, axis=0)[-k:, :]  # (k, n_frames)
    frame_idx = np.arange(n_frames)[np.newaxis, :]
    top_amps = np.maximum(peak_vals[top_bins, frame_idx], np.float32(0.0))

    order = np.argsort(-top_amps, axis=0)
    top_bins = np.take_along_axis(top_bins, order, axis=0)
    top_amps = np.take_along_axis(top_amps, order, axis=0)

    # Exact Grandke (1983) Hann-window sub-bin frequency estimator:
    # For a Hann mainlobe W(d) = sin(pi*d)/(pi*d*(1-d^2)), the adjacent-bin ratios
    # satisfy |X[k+1]|/|X[k]| = (1+d)/(2-d) and |X[k-1]|/|X[k]| = (1-d)/(2+d) exactly.
    b_m1 = np.clip(top_bins - 1, 0, n_bins - 1)
    b_p1 = np.clip(top_bins + 1, 0, n_bins - 1)
    m_m1 = mag[b_m1, frame_idx].astype(np.float64)
    m_0 = np.maximum(mag[top_bins, frame_idx].astype(np.float64), 1e-12)
    m_p1 = mag[b_p1, frame_idx].astype(np.float64)
    r_p = m_p1 / m_0
    r_m = m_m1 / m_0
    delta_p = (2.0 * r_p - 1.0) / (1.0 + r_p)
    delta_m = (1.0 - 2.0 * r_m) / (1.0 + r_m)
    delta = np.where(m_p1 >= m_m1, delta_p, delta_m)
    delta = np.where(top_amps > 0.0, np.clip(delta, -0.5, 0.5), 0.0)
    df = float(sample_rate) / float(n_fft)
    top_freqs = ((top_bins + delta) * df).astype(np.float32)

    # Compensate Hann mainlobe discrete-bin attenuation so peak_amps stores true sub-bin amplitudes
    w_peak = np.maximum(_hann_mainlobe(delta.astype(np.float32)), np.float32(1e-6))
    top_amps_true = (top_amps / w_peak).astype(np.float32)

    peak_bins_t = top_bins.T.astype(np.int16)
    peak_freqs_t = top_freqs.T
    peak_amps_t = top_amps_true.T.astype(np.float32)

    # Exact Serra SMS stochastic residual: magnitude not accounted for by sinusoidal peaks
    harm_mag = _reconstruct_harmonic_mag(
        peak_bins_t,
        peak_freqs_t,
        peak_amps_t,
        n_bins=n_bins,
        n_fft=n_fft,
        sample_rate=sample_rate,
    )
    harm_mag = np.minimum(harm_mag, mag)
    diff_mag = np.maximum(np.float32(0.0), mag - harm_mag)
    # Flush 1-ULP float32 cancellation noise at exact sinusoidal peaks
    diff_mag = np.where(diff_mag <= mag * np.float32(1e-5), np.float32(0.0), diff_mag)
    res_mag = np.sqrt(diff_mag * (mag + harm_mag))

    # Summarize stochastic residual into compact log-frequency band envelopes
    bin_freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    hi_hz = (
        float(sample_rate * 0.5 + 1.0)
        if f_max_hz is None
        else min(float(f_max_hz), float(sample_rate * 0.5 + 1.0))
    )
    lo_hz = max(0.0, min(float(f_min_hz), hi_hz * 0.5))
    edges = _build_hybrid_band_edges(lo_hz, hi_hz, n_noise_bands)
    env = np.zeros((n_noise_bands, n_frames), dtype=np.float32)
    for b in range(n_noise_bands):
        m = (bin_freqs >= edges[b]) & (bin_freqs < edges[b + 1])
        if np.any(m):
            env[b] = np.sqrt(np.mean(res_mag[m, :] ** 2, axis=0))

    return SMSChannelModel(
        n_samples=n_samples,
        n_fft=n_fft,
        hop_length=hop_length,
        peak_bins=peak_bins_t,
        peak_freqs_hz=peak_freqs_t,
        peak_amps=peak_amps_t,
        noise_band_edges_hz=edges,
        noise_band_env=env,
        target_rms=target_rms,
    )


def _fast_griffin_lim(
    target_mag: np.ndarray,
    *,
    n_samples: int,
    n_fft: int,
    hop_length: int,
    sample_rate: int,
    n_iter: int,
    seed: int,
    momentum: float = 0.99,
    fft_workers: int = -1,
) -> np.ndarray:
    """Fast Griffin-Lim (Perraudin et al., 2013) in float32 from fresh PRNG initial phase.

    Supports both mono `(n_bins, n_frames)` and batched `(..., n_bins, n_frames)` magnitude arrays
    sharing identical PRNG initial phases across batch channels.
    """
    _ = sample_rate
    rng = np.random.default_rng(seed)
    plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop_length, n_samples=n_samples)
    mag32 = target_mag.astype(np.float32, copy=False)
    batch_shape = mag32.shape[:-2]
    n_bins, n_frames = mag32.shape[-2], mag32.shape[-1]
    angles = np.exp(
        1j * rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    ).astype(np.complex64)
    mag_tf = np.ascontiguousarray(np.swapaxes(mag32, -1, -2), dtype=np.float32)
    spec_tf = np.ascontiguousarray(
        np.swapaxes(mag32 * angles, -1, -2), dtype=np.complex64
    )
    t_prev = np.zeros_like(spec_tf)
    mom = np.float32(momentum)
    eps = np.float32(1e-10)

    # Preallocate reusable STFT/ISTFT and Griffin-Lim scratch buffers
    alloc_len = (n_frames + plan._blocks_per_frame - 1) * plan.hop_length
    y_acc_buf = np.zeros((*batch_shape, alloc_len), dtype=np.float32)
    x_pad_buf = np.zeros((*batch_shape, plan.padded_len), dtype=np.float32)
    win_blk_buf = np.empty(
        (*batch_shape, min(plan._FRAME_CHUNK_SIZE, plan.n_frames), plan.n_fft),
        dtype=np.float32,
    )
    rebuilt_buf = np.empty(
        (*batch_shape, plan.n_frames, plan.n_bins), dtype=np.complex64
    )

    min_t = min(plan.n_frames, n_frames)
    c_buf = np.empty((*batch_shape, min_t, n_bins), dtype=np.complex64)
    abs_c_buf = np.empty((*batch_shape, min_t, n_bins), dtype=np.float32)
    can_swap = rebuilt_buf.shape == t_prev.shape == spec_tf.shape

    for _ in range(max(1, n_iter)):
        y = plan.istft_frames(spec_tf, y_acc_buf=y_acc_buf, workers=fft_workers)
        rebuilt = plan.stft_frames(
            y,
            x_pad_buf=x_pad_buf,
            win_blk_buf=win_blk_buf,
            z_out_buf=rebuilt_buf,
            workers=fft_workers,
        )
        cur_min_t = min(rebuilt.shape[-2], mag_tf.shape[-2])
        if cur_min_t != min_t:
            min_t = cur_min_t
            c_buf = np.empty((*batch_shape, min_t, n_bins), dtype=np.complex64)
            abs_c_buf = np.empty((*batch_shape, min_t, n_bins), dtype=np.float32)
        r = rebuilt[..., :min_t, :]
        tp = t_prev[..., :min_t, :]
        np.subtract(r, tp, out=c_buf)
        c_buf *= mom
        c_buf += r
        np.abs(c_buf, out=abs_c_buf)
        abs_c_buf += eps
        np.divide(mag_tf[..., :min_t, :], abs_c_buf, out=abs_c_buf)
        if spec_tf.shape[-2] != min_t:
            spec_tf = np.empty((*batch_shape, min_t, n_bins), dtype=np.complex64)
            can_swap = False
        np.multiply(c_buf, abs_c_buf, out=spec_tf)
        if can_swap:
            t_prev, rebuilt_buf = rebuilt_buf, t_prev
        else:
            t_prev[..., :min_t, :] = r

    y_out = plan.istft_frames(spec_tf, y_acc_buf=y_acc_buf, workers=fft_workers)
    # Copy final output to avoid aliasing with y_acc_buf
    return np.array(y_out[..., :n_samples], dtype=np.float32, copy=True)


def _channel_total_mag(
    ch: SMSChannelModel,
    *,
    sample_rate: int,
    harmonic_gain: float = 1.0,
    noise_gain: float = 1.0,
) -> np.ndarray:
    n_frames = ch.peak_bins.shape[0]
    n_bins = ch.n_fft // 2 + 1
    bin_freqs = np.fft.rfftfreq(ch.n_fft, 1.0 / sample_rate)

    harm_mag = _reconstruct_harmonic_mag(
        ch.peak_bins,
        ch.peak_freqs_hz,
        ch.peak_amps,
        n_bins=n_bins,
        n_fft=ch.n_fft,
        sample_rate=sample_rate,
        harmonic_gain=harmonic_gain,
    )

    noise_mag = np.zeros((n_bins, n_frames), dtype=np.float32)
    edges = ch.noise_band_edges_hz
    for b in range(ch.noise_band_env.shape[0]):
        m = (bin_freqs >= edges[b]) & (bin_freqs < edges[b + 1])
        if np.any(m):
            noise_mag[m, :] = ch.noise_band_env[b, :][np.newaxis, :] * np.float32(
                noise_gain
            )

    return np.sqrt(harm_mag**2 + noise_mag**2)


def _channel_noise_mag(
    ch: SMSChannelModel,
    *,
    sample_rate: int,
    noise_gain: float = 1.0,
) -> np.ndarray:
    """Expand compact log-band stochastic envelopes into a linear STFT magnitude grid."""
    n_frames = ch.peak_bins.shape[0]
    n_bins = ch.n_fft // 2 + 1
    noise_mag = np.zeros((n_bins, n_frames), dtype=np.float32)
    if noise_gain <= 0.0 or ch.noise_band_env.size == 0:
        return noise_mag
    bin_freqs = np.fft.rfftfreq(ch.n_fft, 1.0 / sample_rate)
    edges = ch.noise_band_edges_hz
    ng32 = np.float32(noise_gain)
    for b in range(ch.noise_band_env.shape[0]):
        m = (bin_freqs >= edges[b]) & (bin_freqs < edges[b + 1])
        if np.any(m):
            noise_mag[m, :] = ch.noise_band_env[b, :][np.newaxis, :] * ng32
    return noise_mag


def _synthesize_sinusoids(
    ch: SMSChannelModel,
    *,
    sample_rate: int,
    harmonic_gain: float = 1.0,
) -> np.ndarray:
    """Synthesize sinusoidal partials directly via phase-continuous additive oscillator bank."""
    if ch.n_samples <= 0 or harmonic_gain <= 0.0 or ch.peak_amps.size == 0:
        return np.zeros(max(0, ch.n_samples), dtype=np.float32)
    kernel = _get_jit_kernel(_synthesize_sinusoids_kernel)
    freqs = np.ascontiguousarray(ch.peak_freqs_hz, dtype=np.float32)
    amps = np.ascontiguousarray(ch.peak_amps, dtype=np.float32)
    y64 = kernel(
        freqs,
        amps,
        int(ch.n_samples),
        int(ch.hop_length),
        float(sample_rate),
        float(harmonic_gain),
    )
    return np.asarray(y64, dtype=np.float32)


def _synthesize_noise_ola(
    target_mag: np.ndarray,
    *,
    n_samples: int,
    n_fft: int,
    hop_length: int,
    seed: int,
    fft_workers: int = -1,
) -> np.ndarray:
    """Single-pass random-phase overlap-add synthesis for incoherent stochastic noise residuals."""
    rng = np.random.default_rng(seed)
    plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop_length, n_samples=n_samples)
    mag32 = target_mag.astype(np.float32, copy=False)
    n_bins, n_frames = mag32.shape[-2], mag32.shape[-1]
    angles = np.exp(
        1j * rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    ).astype(np.complex64)
    spec_tf = np.ascontiguousarray(
        np.swapaxes(mag32 * angles, -1, -2), dtype=np.complex64
    )
    y_out = plan.istft_frames(spec_tf, workers=fft_workers)
    return np.array(y_out[..., :n_samples], dtype=np.float32, copy=True)


def _synthesize_channel(
    ch: SMSChannelModel,
    *,
    sample_rate: int,
    seed: int,
    harmonic_gain: float = 1.0,
    noise_gain: float = 1.0,
    gl_iters: int = 28,
    fft_workers: int = -1,
) -> np.ndarray:
    _ = gl_iters
    y_harm = _synthesize_sinusoids(
        ch, sample_rate=sample_rate, harmonic_gain=harmonic_gain
    )
    if noise_gain > 0.0:
        noise_mag = _channel_noise_mag(
            ch, sample_rate=sample_rate, noise_gain=noise_gain
        )
        if float(np.max(noise_mag)) > 1e-10:
            y_noise = _synthesize_noise_ola(
                noise_mag,
                n_samples=ch.n_samples,
                n_fft=ch.n_fft,
                hop_length=ch.hop_length,
                seed=seed,
                fft_workers=fft_workers,
            )
        else:
            y_noise = np.zeros(ch.n_samples, dtype=np.float32)
    else:
        y_noise = np.zeros(ch.n_samples, dtype=np.float32)

    y = (y_harm + y_noise).astype(np.float32, copy=False)
    if (
        ch.target_rms > 1e-8
        and abs(harmonic_gain - 1.0) < 1e-6
        and abs(noise_gain - 1.0) < 1e-6
    ):
        cur_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
        if cur_rms > 1e-8:
            y *= np.float32(ch.target_rms / cur_rms)
    return y


def _synthesize_stereo_ms(
    mid_ch: SMSChannelModel,
    side_ch: SMSChannelModel,
    *,
    sample_rate: int,
    seed: int,
    harmonic_gain: float = 1.0,
    noise_gain: float = 1.0,
    gl_iters: int = 28,
    fft_workers: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize Mid and Side channels: parallel additive oscillator bank + single-pass noise OLA."""
    _ = gl_iters
    # Warm lazy-JIT kernel before dispatching parallel nogil Mid/Side threads
    _get_jit_kernel(_synthesize_sinusoids_kernel)
    if (
        harmonic_gain > 0.0
        and mid_ch.n_samples >= 4096
        and side_ch.n_samples >= 4096
        and mid_ch.peak_amps.size > 0
        and side_ch.peak_amps.size > 0
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_mid = pool.submit(
                _synthesize_sinusoids,
                mid_ch,
                sample_rate=sample_rate,
                harmonic_gain=harmonic_gain,
            )
            f_side = pool.submit(
                _synthesize_sinusoids,
                side_ch,
                sample_rate=sample_rate,
                harmonic_gain=harmonic_gain,
            )
            y_harm_mid = f_mid.result()
            y_harm_side = f_side.result()
    else:
        y_harm_mid = _synthesize_sinusoids(
            mid_ch, sample_rate=sample_rate, harmonic_gain=harmonic_gain
        )
        y_harm_side = _synthesize_sinusoids(
            side_ch, sample_rate=sample_rate, harmonic_gain=harmonic_gain
        )

    if noise_gain <= 0.0:
        y_noise_mid = np.zeros(mid_ch.n_samples, dtype=np.float32)
        y_noise_side = np.zeros(side_ch.n_samples, dtype=np.float32)
    elif (
        mid_ch.n_samples == side_ch.n_samples
        and mid_ch.n_fft == side_ch.n_fft
        and mid_ch.hop_length == side_ch.hop_length
        and mid_ch.peak_bins.shape[0] == side_ch.peak_bins.shape[0]
    ):
        noise_mid = _channel_noise_mag(
            mid_ch, sample_rate=sample_rate, noise_gain=noise_gain
        )
        noise_side = _channel_noise_mag(
            side_ch, sample_rate=sample_rate, noise_gain=noise_gain
        )
        if max(float(np.max(noise_mid)), float(np.max(noise_side))) > 1e-10:
            y_ms = _synthesize_noise_ola(
                np.stack([noise_mid, noise_side], axis=0),
                n_samples=mid_ch.n_samples,
                n_fft=mid_ch.n_fft,
                hop_length=mid_ch.hop_length,
                seed=seed,
                fft_workers=fft_workers,
            )
            y_noise_mid = y_ms[0].copy()
            y_noise_side = y_ms[1].copy()
        else:
            y_noise_mid = np.zeros(mid_ch.n_samples, dtype=np.float32)
            y_noise_side = np.zeros(side_ch.n_samples, dtype=np.float32)
    else:
        noise_mid = _channel_noise_mag(
            mid_ch, sample_rate=sample_rate, noise_gain=noise_gain
        )
        noise_side = _channel_noise_mag(
            side_ch, sample_rate=sample_rate, noise_gain=noise_gain
        )
        y_noise_mid = (
            _synthesize_noise_ola(
                noise_mid,
                n_samples=mid_ch.n_samples,
                n_fft=mid_ch.n_fft,
                hop_length=mid_ch.hop_length,
                seed=seed,
                fft_workers=fft_workers,
            )
            if float(np.max(noise_mid)) > 1e-10
            else np.zeros(mid_ch.n_samples, dtype=np.float32)
        )
        y_noise_side = (
            _synthesize_noise_ola(
                noise_side,
                n_samples=side_ch.n_samples,
                n_fft=side_ch.n_fft,
                hop_length=side_ch.hop_length,
                seed=seed,
                fft_workers=fft_workers,
            )
            if float(np.max(noise_side)) > 1e-10
            else np.zeros(side_ch.n_samples, dtype=np.float32)
        )

    y_mid = (y_harm_mid + y_noise_mid).astype(np.float32, copy=False)
    y_side = (y_harm_side + y_noise_side).astype(np.float32, copy=False)
    if abs(harmonic_gain - 1.0) < 1e-6 and abs(noise_gain - 1.0) < 1e-6:
        if mid_ch.target_rms > 1e-8:
            rms_m = float(np.sqrt(np.mean(y_mid.astype(np.float64) ** 2)))
            if rms_m > 1e-8:
                y_mid *= np.float32(mid_ch.target_rms / rms_m)
        if side_ch.target_rms > 1e-8:
            rms_s = float(np.sqrt(np.mean(y_side.astype(np.float64) ** 2)))
            if rms_s > 1e-8:
                y_side *= np.float32(side_ch.target_rms / rms_s)
    return y_mid, y_side


def analyze_sms(
    buf: AudioBuffer | np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 128,
    n_partials: int = 220,
    n_noise_bands: int = 192,
    sample_rate: int = SAMPLE_RATE,
    f_min_hz: float = 20.0,
    f_max_hz: float | None = None,
) -> SMSModel:
    """Analyze a stereo audio buffer into a parametric Mid/Side SMS model (zero raw audio/phase stored)."""
    data = normalize_stereo_array(buf, dtype=np.float64)
    mid = 0.5 * (data[0] + data[1])
    side = 0.5 * (data[0] - data[1])

    mid_m = _analyze_channel(
        mid,
        n_fft=n_fft,
        hop_length=hop_length,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
    )
    side_m = _analyze_channel(
        side,
        n_fft=n_fft,
        hop_length=hop_length,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
    )
    return SMSModel(mid=mid_m, side=side_m, sample_rate=sample_rate)


def synthesize_sms(
    model: SMSModel,
    *,
    seed: Annotated[
        int,
        Param(
            min=0,
            unit="seed",
            description="Shared PRNG seed for stereo phase-coherent stochastic residual",
        ),
    ] = 42,
    harmonic_gain: Annotated[
        float,
        Param(
            min=0.0,
            unit="linear",
            description="Sinusoidal harmonic component linear gain",
        ),
    ] = 1.0,
    noise_gain: Annotated[
        float,
        Param(
            min=0.0, unit="linear", description="Stochastic residual noise linear gain"
        ),
    ] = 1.0,
    gl_iters: Annotated[
        int,
        Param(
            min=1,
            max=256,
            unit="iterations",
            description="Fast Griffin-Lim phase reconstruction iterations",
        ),
    ] = 28,
    normalize_peak: bool = True,
) -> AudioBuffer:
    """Resynthesize a stereo 48 kHz `AudioBuffer` purely from an `SMSModel` via shared-seed Fast Griffin-Lim."""
    if model.mid.n_samples <= 0 or model.side.n_samples <= 0:
        return AudioBuffer.silence(0)
    # Shared PRNG seed keeps Mid/Side phase-coherent for stereo panning and mono sub-bass lock
    y_mid, y_side = _synthesize_stereo_ms(
        model.mid,
        model.side,
        sample_rate=model.sample_rate,
        seed=seed,
        harmonic_gain=harmonic_gain,
        noise_gain=noise_gain,
        gl_iters=gl_iters,
    )
    n = min(y_mid.size, y_side.size)
    left = y_mid[:n] + y_side[:n]
    right = y_mid[:n] - y_side[:n]
    out = np.vstack([left, right])
    if normalize_peak:
        peak = float(np.max(np.abs(out)))
        if peak > 0.99:
            out *= 0.99 / peak
    return AudioBuffer.from_array(out.astype(np.float32), sample_rate=model.sample_rate)


def _safe_crossover_lowpass(sos_lp: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Apply zero-phase Butterworth lowpass safely for arbitrarily short arrays."""
    from scipy import signal

    n = int(data.shape[1])
    if n == 0:
        return data.copy()
    default_padlen = 3 * (2 * int(sos_lp.shape[0]) + 1)
    if n > default_padlen:
        return signal.sosfiltfilt(sos_lp, data, axis=1)
    if n > 1:
        return signal.sosfiltfilt(sos_lp, data, axis=1, padlen=n - 1)
    return safe_sosfilt(sos_lp, data, axis=1)


def _validate_crossover_hz(crossover_hz: float, sample_rate: int) -> float:
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    fc = float(crossover_hz)
    if not np.isfinite(fc) or not (0.0 < fc < 0.5 * sr):
        raise ValueError(
            f"crossover_hz must satisfy 0 < crossover_hz < {0.5 * sr}, got {crossover_hz}"
        )
    return fc


def analyze_multires_sms(
    buf: AudioBuffer | np.ndarray,
    *,
    crossover_hz: float = 1200.0,
    low_n_fft: int = 4096,
    low_hop: int = 512,
    low_partials: int = 180,
    low_noise_bands: int = 64,
    high_n_fft: int = 512,
    high_hop: int = 128,
    high_partials: int = 128,
    high_noise_bands: int = 96,
    sample_rate: int = SAMPLE_RATE,
) -> MultiResSMSModel:
    """Analyze a stereo clip into a 2-band Multi-Resolution SMS model."""
    from scipy import signal

    fc = _validate_crossover_hz(crossover_hz, sample_rate)
    data = normalize_stereo_array(buf, dtype=np.float64)

    sos_lp = signal.butter(4, fc, btype="lowpass", fs=sample_rate, output="sos")
    low_sig = _safe_crossover_lowpass(sos_lp, data)
    high_sig = data - low_sig

    low_model = analyze_sms(
        low_sig,
        n_fft=low_n_fft,
        hop_length=low_hop,
        n_partials=low_partials,
        n_noise_bands=low_noise_bands,
        sample_rate=sample_rate,
        f_min_hz=20.0,
        f_max_hz=crossover_hz * 1.4,
    )
    high_model = analyze_sms(
        high_sig,
        n_fft=high_n_fft,
        hop_length=high_hop,
        n_partials=high_partials,
        n_noise_bands=high_noise_bands,
        sample_rate=sample_rate,
        f_min_hz=crossover_hz * 0.7,
        f_max_hz=sample_rate * 0.495,
    )
    return MultiResSMSModel(
        low=low_model,
        high=high_model,
        crossover_hz=crossover_hz,
        sample_rate=sample_rate,
    )


def synthesize_multires_sms(
    model: MultiResSMSModel,
    *,
    seed: int = 42,
    low_gl_iters: int = 28,
    high_gl_iters: int = 24,
) -> AudioBuffer:
    """Resynthesize a stereo 48 kHz `AudioBuffer` from a 2-band `MultiResSMSModel`."""
    from scipy import signal

    fc = _validate_crossover_hz(model.crossover_hz, model.sample_rate)
    if model.low.mid.n_samples <= 0 or model.high.mid.n_samples <= 0:
        return AudioBuffer.silence(0)

    # Synthesize raw band channels at model.sample_rate in parallel with split FFT workers
    # so the crossover filter runs at fs=model.sample_rate without CPU oversubscription.
    band_workers = max(1, (os.cpu_count() or 2) // 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_low = pool.submit(
            _synthesize_stereo_ms,
            model.low.mid,
            model.low.side,
            sample_rate=model.sample_rate,
            seed=seed,
            gl_iters=low_gl_iters,
            fft_workers=band_workers,
        )
        fut_hi = pool.submit(
            _synthesize_stereo_ms,
            model.high.mid,
            model.high.side,
            sample_rate=model.sample_rate,
            seed=seed + 503,
            gl_iters=high_gl_iters,
            fft_workers=band_workers,
        )
        y_low_m, y_low_s = fut_low.result()
        y_hi_m, y_hi_s = fut_hi.result()
    n_raw = min(y_low_m.size, y_low_s.size, y_hi_m.size, y_hi_s.size)
    if n_raw == 0:
        return AudioBuffer.silence(0)
    low_raw = np.vstack(
        [y_low_m[:n_raw] + y_low_s[:n_raw], y_low_m[:n_raw] - y_low_s[:n_raw]]
    )
    high_raw = np.vstack(
        [y_hi_m[:n_raw] + y_hi_s[:n_raw], y_hi_m[:n_raw] - y_hi_s[:n_raw]]
    )

    sos_lp = signal.butter(4, fc, btype="lowpass", fs=model.sample_rate, output="sos")
    low_clean = _safe_crossover_lowpass(sos_lp, low_raw)
    high_clean = high_raw - _safe_crossover_lowpass(sos_lp, high_raw)

    out = low_clean + high_clean
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out *= 0.99 / peak
    return AudioBuffer.from_array(out.astype(np.float32), sample_rate=model.sample_rate)


@dataclass
class JointStereoSMSModel:
    """4-way L/R/M/S parametric SMS model + band-level IPD spatial cues (zero raw audio/absolute phase)."""

    left: SMSChannelModel
    right: SMSChannelModel
    mid: SMSChannelModel
    side: SMSChannelModel
    spatial_band_edges_hz: np.ndarray  # float32, shape (n_spatial_bands + 1,)
    ipd_band_phasor: np.ndarray  # complex64, shape (n_spatial_bands, n_frames)
    sample_rate: int = SAMPLE_RATE


def _build_channel_mag(ch: SMSChannelModel, *, sample_rate: int) -> np.ndarray:
    n_frames = ch.peak_bins.shape[0]
    n_bins = ch.n_fft // 2 + 1
    bin_freqs = np.fft.rfftfreq(ch.n_fft, 1.0 / sample_rate)
    hm = _reconstruct_harmonic_mag(
        ch.peak_bins,
        ch.peak_freqs_hz,
        ch.peak_amps,
        n_bins=n_bins,
        n_fft=ch.n_fft,
        sample_rate=sample_rate,
    )
    nm = np.zeros((n_bins, n_frames), dtype=np.float32)
    edges = ch.noise_band_edges_hz
    for b in range(ch.noise_band_env.shape[0]):
        m = (bin_freqs >= edges[b]) & (bin_freqs < edges[b + 1])
        if np.any(m):
            nm[m, :] = ch.noise_band_env[b, :][np.newaxis, :]
    return np.sqrt(hm**2 + nm**2)


def analyze_joint_stereo_sms(
    buf: AudioBuffer | np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 128,
    n_partials: int = 220,
    n_noise_bands: int = 192,
    n_spatial_bands: int = 128,
    sample_rate: int = SAMPLE_RATE,
) -> JointStereoSMSModel:
    """Analyze stereo audio into 4-way L/R/M/S SMS models + band-level IPD spatial cues."""
    data = normalize_stereo_array(buf, dtype=np.float64)
    l_sig, r_sig = data[0], data[1]
    m_sig = 0.5 * (l_sig + r_sig)
    s_sig = 0.5 * (l_sig - r_sig)

    hop_clamped = int(min(max(1, hop_length), n_fft))
    plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop_clamped, n_samples=l_sig.size)
    z_lr = plan.stft(np.stack([l_sig, r_sig], axis=0).astype(np.float32, copy=False))
    zl, zr = z_lr[0], z_lr[1]
    zm = np.float32(0.5) * (zl + zr)
    zs = np.float32(0.5) * (zl - zr)

    left_m = _analyze_channel(
        l_sig,
        n_fft=n_fft,
        hop_length=hop_clamped,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        zxx=zl,
    )
    right_m = _analyze_channel(
        r_sig,
        n_fft=n_fft,
        hop_length=hop_clamped,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        zxx=zr,
    )
    mid_m = _analyze_channel(
        m_sig,
        n_fft=n_fft,
        hop_length=hop_clamped,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        zxx=zm,
    )
    side_m = _analyze_channel(
        s_sig,
        n_fft=n_fft,
        hop_length=hop_clamped,
        n_partials=n_partials,
        n_noise_bands=n_noise_bands,
        sample_rate=sample_rate,
        zxx=zs,
    )

    # Compact band-level Inter-channel Phase Difference (unit phasor per log band, zero absolute phase)
    cross = np.conj(zl) * zr
    n_frames = zl.shape[1]
    bin_freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    sp_edges = _build_hybrid_band_edges(
        0.0, float(sample_rate * 0.5 + 1.0), n_spatial_bands
    )
    ipd_bands = np.ones((n_spatial_bands, n_frames), dtype=np.complex64)
    for b in range(n_spatial_bands):
        m = (bin_freqs >= sp_edges[b]) & (bin_freqs < sp_edges[b + 1])
        if np.any(m):
            c_sum = np.sum(cross[m, :], axis=0)
            ipd_bands[b, :] = (c_sum / (np.abs(c_sum) + np.float32(1e-12))).astype(
                np.complex64
            )

    return JointStereoSMSModel(
        left=left_m,
        right=right_m,
        mid=mid_m,
        side=side_m,
        spatial_band_edges_hz=sp_edges,
        ipd_band_phasor=ipd_bands,
        sample_rate=sample_rate,
    )


def synthesize_joint_stereo_sms(
    model: JointStereoSMSModel,
    *,
    seed: int = 42,
    gl_iters: int = 36,
    ms_alpha: float = 0.65,
    momentum: float = 0.99,
) -> AudioBuffer:
    """Resynthesize stereo audio via 4-way POCS Joint Stereo Fast Griffin-Lim from fresh PRNG phase."""
    sr = model.sample_rate
    n_fft = model.left.n_fft
    hop = model.left.hop_length
    n_samples = model.left.n_samples
    if n_samples <= 0:
        return AudioBuffer.silence(0)
    n_bins = n_fft // 2 + 1
    n_frames = model.left.peak_bins.shape[0]
    plan = _Float32STFTPlan(n_fft=n_fft, hop_length=hop, n_samples=n_samples)

    mag_l = _build_channel_mag(model.left, sample_rate=sr)
    mag_r = _build_channel_mag(model.right, sample_rate=sr)
    mag_m = _build_channel_mag(model.mid, sample_rate=sr)
    mag_s = _build_channel_mag(model.side, sample_rate=sr)

    # Expand band-level IPD unit phasor for initial L/R spatial alignment
    bin_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    ipd_full = np.ones((n_bins, n_frames), dtype=np.complex64)
    edges = model.spatial_band_edges_hz
    for b in range(model.ipd_band_phasor.shape[0]):
        m = (bin_freqs >= edges[b]) & (bin_freqs < edges[b + 1])
        if np.any(m):
            ipd_full[m, :] = model.ipd_band_phasor[b, :n_frames][np.newaxis, :]

    rng = np.random.default_rng(seed)
    ang_l = np.exp(
        1j * rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    ).astype(np.complex64)
    mag_l_tf = np.ascontiguousarray(mag_l.T, dtype=np.float32)
    mag_r_tf = np.ascontiguousarray(mag_r.T, dtype=np.float32)
    mag_m_tf = np.ascontiguousarray(mag_m.T, dtype=np.float32)
    mag_s_tf = np.ascontiguousarray(mag_s.T, dtype=np.float32)

    spec_lr = np.empty((2, n_frames, n_bins), dtype=np.complex64)
    spec_lr[0] = (mag_l * ang_l).T
    spec_lr[1] = (mag_r * (ang_l * ipd_full)).T
    tp_l = np.zeros((n_frames, n_bins), dtype=np.complex64)
    tp_r = np.zeros((n_frames, n_bins), dtype=np.complex64)
    mom = np.float32(momentum)
    a_ms = np.float32(ms_alpha)
    one_m_a = np.float32(1.0 - ms_alpha)
    half = np.float32(0.5)
    eps = np.float32(1e-10)

    for _ in range(max(1, gl_iters)):
        y_lr = plan.istft_frames(spec_lr)
        r_lr = plan.stft_frames(y_lr)
        mt = min(r_lr.shape[1], n_frames)
        rl32 = r_lr[0, :mt, :]
        rr32 = r_lr[1, :mt, :]

        cl = rl32 + mom * (rl32 - tp_l[:mt, :])
        cr = rr32 + mom * (rr32 - tp_r[:mt, :])

        # Projection 1: L/R SMS magnitudes
        zl_p = cl * (mag_l_tf[:mt, :] / (np.abs(cl) + eps))
        zr_p = cr * (mag_r_tf[:mt, :] / (np.abs(cr) + eps))

        # Projection 2: Mid/Side SMS magnitudes (enforces Law of Cosines stereo width & panning)
        zm = half * (zl_p + zr_p)
        zs = half * (zl_p - zr_p)
        zm_p = zm * (mag_m_tf[:mt, :] / (np.abs(zm) + eps))
        zs_p = zs * (mag_s_tf[:mt, :] / (np.abs(zs) + eps))

        if mt != spec_lr.shape[1]:
            spec_lr = np.empty((2, mt, n_bins), dtype=np.complex64)
        spec_lr[0] = one_m_a * zl_p + a_ms * (zm_p + zs_p)
        spec_lr[1] = one_m_a * zr_p + a_ms * (zm_p - zs_p)
        tp_l[:mt, :] = rl32
        tp_r[:mt, :] = rr32

    y_out_lr = plan.istft_frames(spec_lr)
    yl_out = y_out_lr[0, :n_samples].astype(np.float64)
    yr_out = y_out_lr[1, :n_samples].astype(np.float64)

    ym_out = 0.5 * (yl_out + yr_out)
    ys_out = 0.5 * (yl_out - yr_out)
    if model.mid.target_rms > 1e-8:
        ym_out *= model.mid.target_rms / (float(np.sqrt(np.mean(ym_out**2))) + 1e-12)
    if model.side.target_rms > 1e-8:
        ys_out *= model.side.target_rms / (float(np.sqrt(np.mean(ys_out**2))) + 1e-12)

    out = np.vstack([ym_out + ys_out, ym_out - ys_out])
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out *= 0.99 / peak
    return AudioBuffer.from_array(out.astype(np.float32), sample_rate=model.sample_rate)


sms_synth = synthesize_sms
