"""Pure-Python audio restoration DSP stages: spectral denoise, de-hum, de-click, de-reverb, and de-plosive."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np


class _LazyScipySignal:
    def __getattr__(self, name: str) -> Any:
        from scipy import signal as _sig

        return getattr(_sig, name)


signal: Any = _LazyScipySignal()

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import asymmetric_smooth_axis1, istft_f32, stft_f32
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx.validation import (
    validate_hz,
    validate_int_range,
    validate_range,
)


def _soft_ceiling(out: np.ndarray) -> AudioBuffer:
    """Apply soft-ceiling protection matching ``vocal_dsp._soft_ceiling`` and guard against non-finite values."""
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=4.0, neginf=-4.0)
    mag = np.abs(out)
    over = mag > 4.0
    if np.any(over):
        out = out.copy()
        out[over] = np.sign(out[over]) * (4.0 + np.tanh(mag[over] - 4.0))
    return AudioBuffer(out.astype(np.float32))


def _asymmetric_envelope_mono(
    rectified: np.ndarray, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Fast block-rate asymmetric attack/release envelope follower for a 1D rectified signal."""
    n = rectified.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    hop = 16
    n_blocks = (n + hop - 1) // hop
    pad_len = n_blocks * hop - n
    padded = np.pad(rectified, (0, pad_len), mode="edge") if pad_len > 0 else rectified
    # Use block peak so fast plosive transients are caught immediately.
    blocks = padded.reshape(n_blocks, hop).max(axis=1)

    fs_blk = SAMPLE_RATE / float(hop)
    a_att = float(np.exp(-1.0 / max(1e-3, (max(0.2, attack_ms) * 1e-3) * fs_blk)))
    a_rel = float(np.exp(-1.0 / max(1e-3, (max(1.0, release_ms) * 1e-3) * fs_blk)))

    env_blk = np.empty(n_blocks, dtype=np.float64)
    y = 0.0
    for i in range(n_blocks):
        v = float(blocks[i])
        if v > y:
            y = a_att * y + (1.0 - a_att) * v
        else:
            y = a_rel * y + (1.0 - a_rel) * v
        env_blk[i] = y

    src_x = np.arange(n_blocks, dtype=np.float64) * hop
    dst_x = np.arange(n, dtype=np.float64)
    return np.interp(dst_x, src_x, env_blk)


def _validate_stft_params(n_fft: int, hop_length: int) -> tuple[int, int]:
    fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
    hop = validate_int_range(
        "hop_length", hop_length, min_value=32, max_value=fft_size // 2
    )
    return fft_size, hop


def spectral_denoise(
    buf: AudioBuffer,
    *,
    noise_profile: AudioBuffer | None = None,
    reduction_db: float = 12.0,
    floor_db: float = -24.0,
    smoothing: float = 0.6,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """STFT Wiener-style broadband spectral denoiser with explicit or automatic noise-floor estimation.

    Args:
        buf: Canonical ``(2, N)`` float32 48 kHz input buffer.
        noise_profile: Optional noise-only ``AudioBuffer`` used to estimate the per-bin noise PSD.
            When ``None``, the quietest non-boundary frames of ``buf`` are used automatically.
        reduction_db: Target noise attenuation depth in dB (``0.0..48.0``).
        floor_db: Minimum spectral gain floor in dB (``-60.0..0.0``) to prevent unnatural gating.
        smoothing: Temporal/frequency gain smoothing factor in ``0.0..0.98`` to suppress musical noise.
        n_fft: STFT FFT window size in samples (default ``2048``).
        hop_length: STFT hop length in samples (default ``512``).
        mix: Dry/wet blend in ``0.0..1.0`` (``0.0`` is exact dry bypass).
    """
    red_db = validate_range(
        "reduction_db", reduction_db, min_value=0.0, max_value=48.0, unit="dB"
    )
    fl_db = validate_range(
        "floor_db", floor_db, min_value=-60.0, max_value=0.0, unit="dB"
    )
    smooth = validate_range("smoothing", smoothing, min_value=0.0, max_value=0.98)
    fft_size, hop = _validate_stft_params(n_fft, hop_length)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or red_db <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    if float(np.sqrt(np.mean(dry * dry, dtype=np.float64))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    padded = np.pad(dry, ((0, 0), (0, max(0, fft_size - n)))) if n < fft_size else dry

    profile_arr: np.ndarray | None = None
    if noise_profile is not None and noise_profile.num_samples > 0:
        prof = noise_profile.data.astype(np.float32, copy=False)
        if prof.shape[1] < fft_size:
            prof = np.pad(prof, ((0, 0), (0, fft_size - prof.shape[1])))
        profile_arr = prof

    g_floor = np.float32(10.0 ** (fl_db / 20.0))
    g_target = np.float32(10.0 ** (-red_db / 20.0))
    g_min = np.float32(max(float(g_floor), float(g_target)))
    one_minus_gmin = np.float32(1.0) - g_min
    # Oversubtraction factor scales gently with requested reduction depth.
    alpha = np.float32(1.0 + 0.12 * red_db)
    f32_eps = np.float32(1e-18)

    # Batched stereo float32/complex64 STFT matching scipy.signal.stft scaling
    z_all, _ = stft_f32(padded, n_fft=fft_size, hop=hop, scipy_scaling=True)
    z_noise_all: np.ndarray | None = None
    if profile_arr is not None:
        z_noise_all, _ = stft_f32(
            profile_arr, n_fft=fft_size, hop=hop, scipy_scaling=True
        )

    n_frames, n_bins = z_all.shape[1], z_all.shape[2]
    b_sm = np.array([1.0 - smooth], dtype=np.float32)
    a_sm = np.array([1.0, -smooth], dtype=np.float32)
    smooth_f32 = np.float32(smooth)

    for ch in range(2):
        # Transpose to (n_bins, n_frames) for bin-axis median/frequency ops
        z_ch = z_all[ch]  # (n_frames, n_bins)
        power = (z_ch.real * z_ch.real + z_ch.imag * z_ch.imag).T  # (n_bins, n_frames)

        if z_noise_all is not None:
            zn = z_noise_all[ch]
            noise_power = (zn.real * zn.real + zn.imag * zn.imag).T
            if noise_power.shape[1] > 4:
                noise_psd = np.mean(
                    noise_power[:, 1:-1], axis=1, keepdims=True, dtype=np.float64
                ).astype(np.float32)
            else:
                noise_psd = np.mean(
                    noise_power, axis=1, keepdims=True, dtype=np.float64
                ).astype(np.float32)
        else:
            frame_energy = np.mean(power, axis=0, dtype=np.float64)
            if n_frames > 4:
                valid = np.arange(1, n_frames - 1)
            else:
                valid = np.arange(n_frames)
            valid_energy = frame_energy[valid]
            max_e = float(np.max(valid_energy)) if valid_energy.size > 0 else 0.0
            non_silent = valid[valid_energy > max_e * 1e-12] if max_e > 0.0 else valid
            if non_silent.size == 0:
                non_silent = valid

            # Per-frame spectral flatness (Wiener entropy) on non-DC bins:
            # tonal signals have SFM << 0.02; broadband noise has SFM ~ 0.3..0.9.
            p_ac = np.maximum(power[1:, non_silent].astype(np.float64), 1e-18)
            geo_mean = np.exp(np.mean(np.log(p_ac), axis=0))
            arith_mean = np.maximum(np.mean(p_ac, axis=0), 1e-18)
            frame_sfm = geo_mean / arith_mean

            k = max(1, int(np.ceil(0.15 * non_silent.size)))
            order = np.argsort(frame_energy[non_silent])
            quiet_rel = order[:k]
            quiet_idx = non_silent[quiet_rel]
            quiet_sfm = float(np.median(frame_sfm[quiet_rel]))
            raw_noise_psd = np.mean(power[:, quiet_idx], axis=1, dtype=np.float64)

            # Strip narrowband harmonic peaks via frequency-axis median floor filter.
            med_k = min(21, n_bins if n_bins % 2 == 1 else max(1, n_bins - 1))
            if med_k >= 3:
                floor_psd = signal.medfilt(raw_noise_psd, kernel_size=med_k)
            else:
                floor_psd = raw_noise_psd

            # If even the quietest frames are strongly tonal (no broadband floor),
            # scale the automatic noise estimate down toward zero so clean sustained
            # tones pass near unity gain.
            tonal_scale = float(np.clip((quiet_sfm - 0.002) / 0.03, 0.0, 1.0))
            noise_psd = (floor_psd * tonal_scale).astype(np.float32)[:, np.newaxis]

        # Wiener-style spectral subtraction magnitude gain in float32.
        excess = np.maximum(power - alpha * noise_psd, np.float32(0.0))
        g_mag = np.sqrt(excess / np.maximum(power, f32_eps))
        g_raw = g_min + one_minus_gmin * g_mag

        # Temporal smoothing across frames to suppress musical noise.
        if smooth > 0.0 and n_frames > 1:
            g_time, _ = signal.lfilter(
                b_sm,
                a_sm,
                g_raw,
                axis=1,
                zi=g_raw[:, :1] * smooth_f32,
            )
            g_time = g_time.astype(np.float32, copy=False)
        else:
            g_time = g_raw

        # Light 3-bin frequency smoothing scaled by smoothing factor.
        if smooth > 0.0 and n_bins >= 3:
            w = np.float32(0.2 * smooth)
            w_mid = np.float32(1.0) - np.float32(2.0) * w
            g_smooth = g_time.copy()
            g_smooth[1:-1, :] = (
                w * g_time[:-2, :] + w_mid * g_time[1:-1, :] + w * g_time[2:, :]
            )
        else:
            g_smooth = g_time

        z_all[ch] *= g_smooth.T

    wet = istft_f32(z_all, n, fft_size, hop, scipy_scaling=True)
    m32 = np.float32(m)
    return _soft_ceiling(dry * (np.float32(1.0) - m32) + wet * m32)


def de_hum(
    buf: AudioBuffer,
    *,
    base_hz: float = 60.0,
    harmonics: int = 5,
    q: float = 35.0,
    depth_db: float = 24.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Cascaded narrow-Q IIR notch filter bank removing 50/60 Hz mains hum and harmonics.

    Args:
        buf: Canonical ``(2, N)`` float32 48 kHz input buffer.
        base_hz: Fundamental mains hum frequency in Hz (typically ``50.0`` or ``60.0``).
        harmonics: Number of harmonic notches ``k * base_hz`` (``1..16``).
        q: Notch filter quality factor (higher = narrower notch, ``2.0..120.0``).
        depth_db: Notch attenuation depth in dB at each harmonic (``0.0..60.0``).
        mix: Dry/wet blend in ``0.0..1.0`` (``0.0`` is exact dry bypass).
    """
    f0 = validate_hz("base_hz", base_hz, min_hz=20.0, max_hz=500.0)
    n_harm = validate_int_range("harmonics", harmonics, min_value=1, max_value=16)
    q_val = validate_range("q", q, min_value=2.0, max_value=120.0)
    depth = validate_range(
        "depth_db", depth_db, min_value=0.0, max_value=60.0, unit="dB"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or depth <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    if float(np.sqrt(np.mean(dry**2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Build cascaded exact-depth 2nd-order notch sections:
    # H_k(z) = (1 - g) * H_notch(z) + g = ((1 - g) * B_notch(z) + g * A_notch(z)) / A_notch(z)
    # This preserves the exact -3 dB bandwidth f_k / Q and pole stability of iirnotch
    # while achieving exact -depth_db attenuation at f_k and 0 dB away from f_k.
    g = float(10.0 ** (-depth / 20.0))
    sections: list[np.ndarray] = []
    max_freq = 0.49 * SAMPLE_RATE
    for k in range(1, n_harm + 1):
        fk = f0 * float(k)
        if fk >= max_freq:
            break
        b_notch, a_notch = signal.iirnotch(fk, q_val, fs=SAMPLE_RATE)
        b_sec = (1.0 - g) * b_notch + g * a_notch
        sections.append(np.concatenate([b_sec, a_notch]))

    if not sections:
        return AudioBuffer(buf.data.copy())

    sos = np.vstack(sections)
    wet = signal.sosfilt(sos, dry, axis=1)
    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def _local_robust_scale(abs_res: np.ndarray, block_size: int = 256) -> np.ndarray:
    """Fast O(N) block-wise rolling median scale estimate for impulse detection."""
    n = abs_res.size
    n_blocks = (n + block_size - 1) // block_size
    pad_len = n_blocks * block_size - n
    padded = np.pad(abs_res, (0, pad_len), mode="edge") if pad_len > 0 else abs_res
    block_meds = np.median(padded.reshape(n_blocks, block_size), axis=1)

    # Smooth across neighboring 5 blocks (~27 ms) using median so a click cluster
    # inside one block cannot inflate its own detection threshold.
    if n_blocks >= 5:
        padded_b = np.pad(block_meds, (2, 2), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded_b, 5)
        smooth_meds = np.median(win, axis=1)
    elif n_blocks >= 3:
        padded_b = np.pad(block_meds, (1, 1), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded_b, 3)
        smooth_meds = np.median(win, axis=1)
    else:
        smooth_meds = block_meds

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * block_size
    dst_x = np.arange(n, dtype=np.float64)
    return np.interp(dst_x, centers, smooth_meds)


def _interpolate_span(x: np.ndarray, start: int, end: int) -> None:
    """In-place clamped cubic Hermite interpolation across inclusive span ``[start, end]``."""
    n = x.size
    left_idx = start - 1
    right_idx = end + 1
    span_len = end - start + 1

    if left_idx < 0 and right_idx >= n:
        x[start : end + 1] = 0.0
        return
    if left_idx < 0:
        x[start : end + 1] = x[right_idx]
        return
    if right_idx >= n:
        x[start : end + 1] = x[left_idx]
        return

    y0 = float(x[left_idx])
    y1 = float(x[right_idx])
    dt = float(right_idx - left_idx)
    t = np.arange(1, span_len + 1, dtype=np.float64) / dt

    # Estimate boundary slopes with clamping to prevent overshoot on steep edges.
    secant = y1 - y0
    m0_raw = (y0 - float(x[left_idx - 1])) * dt if left_idx >= 1 else secant
    m1_raw = (float(x[right_idx + 1]) - y1) * dt if right_idx + 1 < n else secant
    max_slope = max(abs(secant) * 3.0, 0.25)
    m0 = float(np.clip(m0_raw, -max_slope, max_slope))
    m1 = float(np.clip(m1_raw, -max_slope, max_slope))

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    x[start : end + 1] = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1


def de_click(
    buf: AudioBuffer,
    *,
    sensitivity: float = 0.5,
    max_click_ms: float = 2.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Impulse click/pop detector and cubic Hermite interpolator preserving musical transients.

    Args:
        buf: Canonical ``(2, N)`` float32 48 kHz input buffer.
        sensitivity: Detection sensitivity in ``0.0..1.0`` (higher detects subtler clicks).
        max_click_ms: Maximum click span duration in ms eligible for repair (``0.1..20.0``).
            Longer bursts are treated as musical transients and left untouched.
        mix: Dry/wet blend in ``0.0..1.0`` (``0.0`` is exact dry bypass).
    """
    sens = validate_range("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
    max_ms = validate_range(
        "max_click_ms", max_click_ms, min_value=0.1, max_value=20.0, unit="ms"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or sens <= 0.0 or buf.num_samples < 8:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    global_rms = float(np.sqrt(np.mean(dry**2)))
    if global_rms <= 1e-12:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    max_click_samples = max(1, round(max_ms * 1e-3 * SAMPLE_RATE))
    # Higher sensitivity -> lower outlier multiplier.
    thresh_mult = 12.0 - 8.5 * sens
    abs_floor = 1e-4 + 0.02 * global_rms
    merge_gap = 4

    wet = dry.copy()
    for ch in range(2):
        x = wet[ch]
        # Second-order finite difference isolates sharp impulse discontinuities.
        d2 = np.zeros(n, dtype=np.float64)
        d2[1:-1] = x[2:] - 2.0 * x[1:-1] + x[:-2]
        abs_d2 = np.abs(d2)

        local_scale = _local_robust_scale(abs_d2)
        threshold = np.maximum(thresh_mult * local_scale, abs_floor)
        flagged = np.flatnonzero(abs_d2 > threshold)
        if flagged.size == 0:
            continue

        # Group nearby flagged indices into contiguous click spans.
        spans: list[tuple[int, int]] = []
        seg_start = int(flagged[0])
        seg_end = seg_start
        for idx_val in flagged[1:]:
            idx = int(idx_val)
            if idx - seg_end <= merge_gap:
                seg_end = idx
            else:
                spans.append((seg_start, seg_end))
                seg_start = idx
                seg_end = idx
        spans.append((seg_start, seg_end))

        for s, e in spans:
            if (e - s + 1) > max_click_samples:
                # Longer event -> likely musical transient; preserve intact.
                continue
            # Expand by 1 sample on each side to catch impulse skirts while staying inside bounds.
            rep_s = max(1, s - 1)
            rep_e = min(n - 2, e + 1)
            if (rep_e - rep_s + 1) <= max_click_samples + 2:
                _interpolate_span(x, rep_s, rep_e)

    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def de_reverb(
    buf: AudioBuffer,
    *,
    amount: float = 0.5,
    decay_ms: float = 250.0,
    floor_db: float = -18.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """STFT late-reverberation suppressor attenuating room decay tails while preserving direct onsets.

    Args:
        buf: Canonical ``(2, N)`` float32 48 kHz input buffer.
        amount: De-reverb suppression strength in ``0.0..1.0``.
        decay_ms: Estimated room reverb decay time constant in ms (``20.0..2000.0``).
        floor_db: Minimum spectral gain floor in dB (``-48.0..0.0``).
        n_fft: STFT FFT window size in samples (default ``2048``).
        hop_length: STFT hop length in samples (default ``512``).
        mix: Dry/wet blend in ``0.0..1.0`` (``0.0`` is exact dry bypass).
    """
    amt = validate_range("amount", amount, min_value=0.0, max_value=1.0)
    decay = validate_range(
        "decay_ms", decay_ms, min_value=20.0, max_value=2000.0, unit="ms"
    )
    fl_db = validate_range(
        "floor_db", floor_db, min_value=-48.0, max_value=0.0, unit="dB"
    )
    fft_size, hop = _validate_stft_params(n_fft, hop_length)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or amt <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    if float(np.sqrt(np.mean(np.square(dry), dtype=np.float64))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    padded = np.pad(dry, ((0, 0), (0, max(0, fft_size - n)))) if n < fft_size else dry

    dt = float(hop) / float(SAMPLE_RATE)
    tau = decay * 1e-3
    beta = float(np.exp(-dt / tau))
    # Delay late-reverb estimator by ~30 ms so direct onsets and early reflections stay untouched.
    early_frames = max(1, round(0.030 / dt))
    g_floor = np.float32(10.0 ** (fl_db / 20.0))
    one_minus_floor = np.float32(1.0) - g_floor
    gamma = np.float32(2.6 * amt)
    f32_zero = np.float32(0.0)
    f32_one = np.float32(1.0)
    f32_eps = np.float32(1e-18)
    b_rev = np.array([1.0 - beta], dtype=np.float32)
    a_rev = np.array([1.0, -beta], dtype=np.float32)
    b_coh = np.array([0.35], dtype=np.float32)
    a_coh = np.array([1.0, -0.65], dtype=np.float32)

    z_all, _ = stft_f32(padded, n_fft=fft_size, hop=hop, scipy_scaling=True)
    n_frames, n_bins = z_all.shape[1], z_all.shape[2]

    for ch in range(2):
        z = np.ascontiguousarray(z_all[ch].T, dtype=np.complex64)
        power = np.multiply(z.real, z.real)
        power += z.imag * z.imag

        # Track exponential late-reverb energy delayed by early_frames in float32.
        reverb_est = np.zeros_like(power)
        if n_frames > early_frames:
            reverb_est[:, early_frames:] = signal.lfilter(
                b_rev,
                a_rev,
                power[:, : n_frames - early_frames],
                axis=1,
            ).astype(np.float32, copy=False)

        # Inter-frame second-order phase coherence in float32/complex64.
        work = np.zeros_like(power)
        if n_frames >= 3:
            step1 = z[:, 1:-1] * np.conj(z[:, :-2])
            step2 = z[:, 2:] * np.conj(z[:, 1:-1])
            cross_real = step2.real * step1.real + step2.imag * step1.imag
            denom = np.abs(step1) * np.abs(step2)
            valid_c = denom > f32_eps
            inst_coh = np.zeros_like(denom)
            inst_coh[valid_c] = np.clip(
                cross_real[valid_c] / denom[valid_c], f32_zero, f32_one
            )
            work[:, 2:] = signal.lfilter(b_coh, a_coh, inst_coh, axis=1).astype(
                np.float32, copy=False
            )

        # Reuse buffers in place: work holds diffuseness -> diffuse_weight -> reverb_weight
        np.subtract(f32_one, work, out=work)
        np.clip(work, f32_zero, f32_one, out=work)

        safe_power = np.maximum(power, f32_eps)
        rev_ratio = np.divide(reverb_est, safe_power)
        # diffuse_weight in-place into work
        tmp = np.subtract(rev_ratio, np.float32(0.5))
        tmp *= np.float32(2.0)
        np.clip(tmp, f32_zero, f32_one, out=tmp)
        work *= tmp

        # decay_weight in-place into rev_ratio
        rev_ratio -= np.float32(1.15)
        rev_ratio *= np.float32(1.0 / 0.35)
        np.clip(rev_ratio, f32_zero, f32_one, out=rev_ratio)

        # reverb_weight -> eff_gamma -> direct_est -> g_raw in-place
        np.maximum(work, rev_ratio, out=work)
        work *= gamma
        work *= reverb_est
        np.subtract(power, work, out=work)
        np.maximum(work, f32_zero, out=work)
        np.divide(work, safe_power, out=work)
        np.sqrt(work, out=work)
        work *= one_minus_floor
        work += g_floor

        # Asymmetric temporal gain smoothing: fast attack for new direct onsets, smooth release for tails.
        if n_frames > 1:
            g_smooth = asymmetric_smooth_axis1(work, 0.2, 0.65).astype(
                np.float32, copy=False
            )
        else:
            g_smooth = work

        # Light 3-bin frequency smoothing reusing rev_ratio as destination buffer.
        if n_bins >= 3:
            g_freq = rev_ratio
            g_freq[0, :] = g_smooth[0, :]
            g_freq[-1, :] = g_smooth[-1, :]
            g_freq[1:-1, :] = (
                np.float32(0.15) * g_smooth[:-2, :]
                + np.float32(0.70) * g_smooth[1:-1, :]
                + np.float32(0.15) * g_smooth[2:, :]
            )
        else:
            g_freq = g_smooth

        z_all[ch] *= g_freq.T

    wet = istft_f32(z_all, n, fft_size, hop, scipy_scaling=True)
    m32 = np.float32(m)
    return _soft_ceiling(dry * (f32_one - m32) + wet * m32)


def de_plosive(
    buf: AudioBuffer,
    *,
    cutoff_hz: float = 120.0,
    threshold_db: float = -18.0,
    max_cut_db: float = 12.0,
    attack_ms: float = 2.0,
    release_ms: float = 60.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Dynamic low-band plosive tamer attenuating P/B vocal pops while preserving vocal body.

    Args:
        buf: Canonical ``(2, N)`` float32 48 kHz input buffer.
        cutoff_hz: Low-band crossover frequency in Hz (``40.0..400.0``).
        threshold_db: Low-band burst detection threshold in dBFS (``-60.0..0.0``).
        max_cut_db: Maximum dynamic low-band attenuation in dB (``0.0..30.0``).
        attack_ms: Fast attack time in ms (``0.2..50.0``).
        release_ms: Smooth release time in ms (``5.0..500.0``).
        mix: Dry/wet blend in ``0.0..1.0`` (``0.0`` is exact dry bypass).
    """
    fc = validate_hz("cutoff_hz", cutoff_hz, min_hz=40.0, max_hz=400.0)
    thresh = validate_range(
        "threshold_db", threshold_db, min_value=-60.0, max_value=0.0, unit="dB"
    )
    max_cut = validate_range(
        "max_cut_db", max_cut_db, min_value=0.0, max_value=30.0, unit="dB"
    )
    att = validate_range(
        "attack_ms", attack_ms, min_value=0.2, max_value=50.0, unit="ms"
    )
    rel = validate_range(
        "release_ms", release_ms, min_value=5.0, max_value=500.0, unit="ms"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or max_cut <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    if float(np.sqrt(np.mean(dry**2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Zero-phase complementary low/high split: low + high == dry exactly, with zero phase
    # shift so the high band does not retain phase-shifted low-frequency bleed.
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    if dry.shape[1] >= 16:
        low = signal.sosfiltfilt(sos_lp, dry, axis=1)
    else:
        low = signal.sosfilt(sos_lp, dry, axis=1)
    high = dry - low

    # Stereo-linked peak-rectified detector on the low band.
    rectified = np.maximum(np.abs(low[0]), np.abs(low[1]))
    env = _asymmetric_envelope_mono(rectified, attack_ms=att, release_ms=rel)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    # 6:1 downward compression above threshold_db, capped at max_cut_db.
    over_db = np.maximum(0.0, env_db - thresh)
    cut_db = np.minimum(max_cut, over_db * (5.0 / 6.0))
    gain_low = 10.0 ** (-cut_db / 20.0)

    wet = low * gain_low[np.newaxis, :] + high
    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def de_clip(
    buf: AudioBuffer,
    *,
    threshold: float = 0.98,
    max_clip_samples: int = 64,
    order: int = 12,
    mix: float = 1.0,
) -> AudioBuffer:
    """Reconstruct flat-topped clipped waveform peaks via cubic Hermite interpolation."""
    thresh = validate_range("threshold", threshold, min_value=0.1, max_value=1.0)
    max_run = validate_int_range(
        "max_clip_samples", max_clip_samples, min_value=2, max_value=1024
    )
    _ = validate_int_range("order", order, min_value=2, max_value=64)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    wet = dry.copy()
    n = buf.num_samples

    for ch in range(2):
        x = wet[ch]
        clipped = np.abs(x) >= thresh
        if not np.any(clipped):
            continue
        # Find contiguous clipped runs of length >= 2 and <= max_run
        padded = np.concatenate(([False], clipped, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        for s, e in zip(starts, ends, strict=True):
            run_len = int(e - s)
            if run_len < 2 or run_len > max_run:
                continue
            if s < 2 or e > n - 2:
                continue
            y0 = float(x[s - 1])
            y1 = float(x[e])
            # Estimate boundary slopes from clean adjacent samples
            m0 = float(x[s - 1] - x[s - 2])
            m1 = float(x[e + 1] - x[e])
            span = float(run_len + 1)
            t = np.arange(1, run_len + 1, dtype=np.float64) / span
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            recon = h00 * y0 + h10 * (m0 * span) + h01 * y1 + h11 * (m1 * span)
            # Clamp extreme overshoots to physical headroom
            recon = np.clip(recon, -2.5, 2.5)
            x[s:e] = recon

    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def de_breath(
    buf: AudioBuffer,
    *,
    threshold_db: float = -28.0,
    reduction_db: float = 12.0,
    min_freq_hz: float = 1200.0,
    max_freq_hz: float = 8000.0,
    attack_ms: float = 10.0,
    release_ms: float = 80.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Detect unvoiced vocal breath regions via HF/LF ratio + spectral flatness and attenuate smoothly."""
    thresh = validate_range(
        "threshold_db", threshold_db, min_value=-72.0, max_value=0.0, unit="dB"
    )
    red_db = validate_range(
        "reduction_db", reduction_db, min_value=0.0, max_value=48.0, unit="dB"
    )
    f_lo = validate_hz("min_freq_hz", min_freq_hz)
    f_hi = validate_hz("max_freq_hz", max_freq_hz)
    if f_hi <= f_lo:
        raise ValueError("de_breath max_freq_hz must be greater than min_freq_hz")
    att = validate_range(
        "attack_ms", attack_ms, min_value=0.5, max_value=200.0, unit="ms"
    )
    rel = validate_range(
        "release_ms", release_ms, min_value=5.0, max_value=1000.0, unit="ms"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or red_db <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    n = buf.num_samples
    if float(np.sqrt(np.mean(dry**2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    mono = 0.5 * (dry[0] + dry[1])
    sos_bp = signal.butter(
        2,
        [f_lo, min(f_hi, SAMPLE_RATE * 0.48)],
        btype="bandpass",
        fs=SAMPLE_RATE,
        output="sos",
    )
    sos_lp = signal.butter(
        2,
        max(80.0, min(600.0, f_lo * 0.5)),
        btype="lowpass",
        fs=SAMPLE_RATE,
        output="sos",
    )
    if n >= 16:
        hf = signal.sosfiltfilt(sos_bp, mono)
        lf = signal.sosfiltfilt(sos_lp, mono)
    else:
        hf = signal.sosfilt(sos_bp, mono)
        lf = signal.sosfilt(sos_lp, mono)

    hop = 128
    n_blocks = (n + hop - 1) // hop
    pad = n_blocks * hop - n
    m_pad = np.pad(mono, (0, pad)) if pad else mono
    hf_pad = np.pad(hf, (0, pad)) if pad else hf
    lf_pad = np.pad(lf, (0, pad)) if pad else lf

    m_blk = m_pad.reshape(n_blocks, hop)
    hf_rms = np.sqrt(np.mean(hf_pad.reshape(n_blocks, hop) ** 2, axis=1))
    lf_rms = np.sqrt(np.mean(lf_pad.reshape(n_blocks, hop) ** 2, axis=1))
    tot_rms = np.sqrt(np.mean(m_blk**2, axis=1))
    tot_db = 20.0 * np.log10(np.maximum(tot_rms, 1e-12))

    # Zero-crossing rate per block distinguishes unvoiced noisy breath from voiced vowels
    zcr = np.mean(np.abs(np.diff(np.signbit(m_blk).astype(np.float64), axis=1)), axis=1)
    hf_ratio = hf_rms / np.maximum(hf_rms + lf_rms, 1e-12)

    # Breath detector: audible signal below loud vocal peaks with high HF ratio & ZCR
    is_breath = (
        (tot_db > -65.0) & (tot_db < thresh + 14.0) & (hf_ratio > 0.52) & (zcr > 0.06)
    ).astype(np.float64)

    dt = hop / float(SAMPLE_RATE)
    att_c = float(np.exp(-dt / max(1e-5, att * 1e-3)))
    rel_c = float(np.exp(-dt / max(1e-5, rel * 1e-3)))
    prob = np.empty(n_blocks, dtype=np.float64)
    y = 0.0
    for i in range(n_blocks):
        v = float(is_breath[i])
        y = att_c * y + (1.0 - att_c) * v if v > y else rel_c * y + (1.0 - rel_c) * v
        prob[i] = y

    centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
    prob_full = np.interp(np.arange(n, dtype=np.float64), centers, prob)
    gain = np.power(10.0, (-red_db * prob_full) / 20.0)
    wet = dry * gain[np.newaxis, :]
    return _soft_ceiling(dry * (1.0 - m) + wet * m)


def spectral_repair(
    buf: AudioBuffer,
    *,
    regions: Sequence[tuple[float, float, float, float]],
    mode: Literal["attenuate", "replace"] = "attenuate",
    attenuation_db: float = 24.0,
    time_feather_ms: float = 15.0,
    freq_feather_hz: float = 80.0,
    fft_size: int = 2048,
    hop_size: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """2D STFT spectral repair over explicit ``(start_s, end_s, low_hz, high_hz)`` regions.

    Supports ``"attenuate"`` (feathered attenuation in dB) and ``"replace"``
    (time-axis spectral magnitude interpolation from bordering frames).
    """
    if mode not in ("attenuate", "replace"):
        raise ParameterValidationError(
            f"spectral_repair mode must be 'attenuate' or 'replace', got {mode!r}",
            parameter="mode",
            value=mode,
        )
    att_db = validate_range(
        "attenuation_db", attenuation_db, min_value=0.0, max_value=96.0, unit="dB"
    )
    t_feath_s = (
        validate_range(
            "time_feather_ms",
            time_feather_ms,
            min_value=0.0,
            max_value=500.0,
            unit="ms",
        )
        * 1e-3
    )
    f_feath = validate_range(
        "freq_feather_hz", freq_feather_hz, min_value=0.0, max_value=4000.0, unit="Hz"
    )
    n_fft = validate_int_range("fft_size", fft_size, min_value=256, max_value=8192)
    hop = validate_int_range("hop_size", hop_size, min_value=64, max_value=n_fft // 2)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    validated_regions: list[tuple[float, float, float, float]] = []
    for idx, reg in enumerate(regions):
        if len(reg) != 4:
            raise ParameterValidationError(
                f"Region {idx} must be a 4-tuple (start_s, end_s, low_hz, high_hz).",
                parameter="regions",
                value=reg,
            )
        t0, t1, f0, f1 = (float(reg[0]), float(reg[1]), float(reg[2]), float(reg[3]))
        if t0 < 0.0 or t1 <= t0:
            raise ParameterValidationError(
                f"Region {idx} time range invalid: ({t0}, {t1}).",
                parameter="regions",
                value=reg,
            )
        if f0 < 0.0 or f1 <= f0:
            raise ParameterValidationError(
                f"Region {idx} frequency range invalid: ({f0}, {f1}).",
                parameter="regions",
                value=reg,
            )
        validated_regions.append((t0, t1, f0, f1))

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or not validated_regions:
        return AudioBuffer(buf.data.copy())

    n = buf.num_samples
    dry = buf.data.astype(np.float32)
    att_lin = float(10.0 ** (-att_db / 20.0))

    z_all, _ = stft_f32(dry, n_fft=n_fft, hop=hop, scipy_scaling=True)
    n_frames, n_bins = z_all.shape[1], z_all.shape[2]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE).astype(np.float64)
    times = (np.arange(n_frames, dtype=np.float64) * hop) / float(SAMPLE_RATE)

    mod_all = z_all.copy()
    for t0, t1, f0, f1 in validated_regions:
        # Smooth raised-cosine 1D time mask
        t_mask = np.zeros(n_frames, dtype=np.float64)
        inside_t = (times >= t0) & (times <= t1)
        t_mask[inside_t] = 1.0
        if t_feath_s > 0.0:
            left = (times >= t0 - t_feath_s) & (times < t0)
            right = (times > t1) & (times <= t1 + t_feath_s)
            if np.any(left):
                u = (times[left] - (t0 - t_feath_s)) / t_feath_s
                t_mask[left] = 0.5 * (1.0 - np.cos(np.pi * u))
            if np.any(right):
                u = (times[right] - t1) / t_feath_s
                t_mask[right] = 0.5 * (1.0 + np.cos(np.pi * u))

        # Smooth raised-cosine 1D frequency mask
        f_mask = np.zeros(n_bins, dtype=np.float64)
        inside_f = (freqs >= f0) & (freqs <= f1)
        f_mask[inside_f] = 1.0
        if f_feath > 0.0:
            below = (freqs >= f0 - f_feath) & (freqs < f0)
            above = (freqs > f1) & (freqs <= f1 + f_feath)
            if np.any(below):
                u = (freqs[below] - (f0 - f_feath)) / f_feath
                f_mask[below] = 0.5 * (1.0 - np.cos(np.pi * u))
            if np.any(above):
                u = (freqs[above] - f1) / f_feath
                f_mask[above] = 0.5 * (1.0 + np.cos(np.pi * u))

        mask_2d = (t_mask[:, None] * f_mask[None, :]).astype(np.float32)
        if not np.any(mask_2d > 0.0):
            continue

        if mode == "attenuate":
            gain = (1.0 - mask_2d) + mask_2d * att_lin
            mod_all *= gain[None, :, :]
        else:
            # Replace mode: interpolate magnitude across time from left/right boundary frames
            active_rows = np.flatnonzero(t_mask > 0.01)
            if active_rows.size == 0:
                continue
            r0 = int(active_rows[0])
            r1 = int(active_rows[-1])
            left_idx = max(0, r0 - 1)
            right_idx = min(n_frames - 1, r1 + 1)
            alpha = np.linspace(0.0, 1.0, r1 - r0 + 1, dtype=np.float32)[:, None]
            sub_mask = mask_2d[r0 : r1 + 1, :]
            for ch in range(2):
                mag_left = np.abs(mod_all[ch, left_idx, :])
                mag_right = np.abs(mod_all[ch, right_idx, :])
                cur_mag = np.abs(mod_all[ch, r0 : r1 + 1, :])
                cur_phase = np.angle(mod_all[ch, r0 : r1 + 1, :])
                if r0 == 0 and r1 < n_frames - 1:
                    interp_mag = np.broadcast_to(mag_right[None, :], cur_mag.shape)
                elif r1 == n_frames - 1 and r0 > 0:
                    interp_mag = np.broadcast_to(mag_left[None, :], cur_mag.shape)
                else:
                    interp_mag = (1.0 - alpha) * mag_left[None, :] + alpha * mag_right[
                        None, :
                    ]
                new_mag = (1.0 - sub_mask) * cur_mag + sub_mask * interp_mag
                mod_all[ch, r0 : r1 + 1, :] = new_mag * np.exp(1j * cur_phase)

    wet = istft_f32(mod_all, n, n_fft, hop, scipy_scaling=True)

    out = dry.astype(np.float64) * (1.0 - m) + wet.astype(np.float64) * m
    return _soft_ceiling(out)


def _phase_rot_best_peak_kernel(
    re: np.ndarray,
    im: np.ndarray,
    cos_vals: np.ndarray,
    sin_vals: np.ndarray,
) -> np.ndarray:
    """Compute exact peak |re * cos(t) - im * sin(t)| for each angle without allocations."""
    n_ang = cos_vals.shape[0]
    n_pts = re.shape[0]
    peaks = np.zeros(n_ang, dtype=np.float32)
    for a in range(n_ang):
        c = cos_vals[a]
        s = sin_vals[a]
        pk = np.float32(0.0)
        for i in range(n_pts):
            v = re[i] * c - im[i] * s
            av = -v if v < np.float32(0.0) else v
            pk = max(pk, av)
        peaks[a] = pk
    return peaks


def _hilbert_imag_f32(dry_f32: np.ndarray) -> np.ndarray:
    """Compute float32 Hilbert quadrature component using next_fast_len padded complex64 FFT."""
    from scipy import fft as sp_fft

    n = dry_f32.shape[1]
    n_fft = int(sp_fft.next_fast_len(n))
    spec = sp_fft.rfft(dry_f32, n=n_fft, axis=1)
    # Imaginary part of analytic signal corresponds to multiplying positive freqs by -j
    # (DC and Nyquist bins are zeroed in the quadrature component).
    spec[:, 0] = 0.0
    if n_fft % 2 == 0:
        spec[:, -1] = 0.0
        spec[:, 1:-1] *= np.complex64(-1j)
    else:
        spec[:, 1:] *= np.complex64(-1j)
    im = sp_fft.irfft(spec, n=n_fft, axis=1, overwrite_x=True)
    return np.ascontiguousarray(im[:, :n], dtype=np.float32)


def phase_rotation(
    buf: AudioBuffer,
    *,
    mode: Literal["adaptive", "static"] = "adaptive",
    angle_deg: float = 0.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """All-pass / analytic-signal phase rotation for waveform peak symmetrization.

    Preserves the magnitude spectrum while rotating phase to reduce asymmetric
    waveform peaks (common in brass, vocals, and analog sawtooth waves).
    """
    if mode not in ("adaptive", "static"):
        raise ParameterValidationError(
            f"phase_rotation mode must be 'adaptive' or 'static', got {mode!r}",
            parameter="mode",
            value=mode,
        )
    ang_deg = validate_range(
        "angle_deg", angle_deg, min_value=-360.0, max_value=360.0, unit="deg"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = np.ascontiguousarray(buf.data, dtype=np.float32)
    if float(np.sqrt(np.mean(dry.astype(np.float64) ** 2))) <= 1e-12:
        return AudioBuffer(buf.data.copy())

    # Compute quadrature (Hilbert imaginary) component in float32 with next_fast_len padding
    im = _hilbert_imag_f32(dry)

    if mode == "static":
        theta = float(np.deg2rad(ang_deg))
        c = np.float32(math.cos(theta))
        s = np.float32(math.sin(theta))
        wet = dry * c - im * s
    else:
        from vibewhl.core._denormal import _get_jit_kernel

        # Envelope pre-filter: |re*cos(t) - im*sin(t)| <= sqrt(re^2 + im^2), so samples
        # with envelope <= 0.5 * init_peak cannot be the peak unless peak drops > 6 dB.
        re_flat = dry.ravel()
        im_flat = im.ravel()
        init_peak = max(float(np.max(re_flat)), float(-np.min(re_flat)))
        thresh_sq = np.float32((0.5 * init_peak) ** 2)
        env_sq = re_flat * re_flat + im_flat * im_flat
        mask = env_sq > thresh_sq
        cand_re = np.ascontiguousarray(re_flat[mask], dtype=np.float32)
        cand_im = np.ascontiguousarray(im_flat[mask], dtype=np.float32)
        if cand_re.size == 0:
            cand_re = re_flat
            cand_im = im_flat

        kernel = _get_jit_kernel(_phase_rot_best_peak_kernel)
        coarse_angles = np.linspace(0.0, math.pi, 36, endpoint=False, dtype=np.float64)
        c_coarse = np.cos(coarse_angles).astype(np.float32)
        s_coarse = np.sin(coarse_angles).astype(np.float32)
        coarse_peaks = np.asarray(
            kernel(cand_re, cand_im, c_coarse, s_coarse), dtype=np.float32
        )
        best_idx = int(np.argmin(coarse_peaks))
        best_peak = float(coarse_peaks[best_idx])
        best_theta = float(coarse_angles[best_idx])
        if init_peak <= best_peak:
            best_peak = init_peak
            best_theta = 0.0

        # Fine search ±5 degrees around best_theta
        fine_step = math.pi / 36.0
        fine_angles = np.linspace(
            best_theta - fine_step, best_theta + fine_step, 17, dtype=np.float64
        )
        c_fine = np.cos(fine_angles).astype(np.float32)
        s_fine = np.sin(fine_angles).astype(np.float32)
        fine_peaks = np.asarray(
            kernel(cand_re, cand_im, c_fine, s_fine), dtype=np.float32
        )
        f_idx = int(np.argmin(fine_peaks))
        if float(fine_peaks[f_idx]) < best_peak:
            best_theta = float(fine_angles[f_idx])

        c_opt = np.float32(math.cos(best_theta))
        s_opt = np.float32(math.sin(best_theta))
        wet = dry * c_opt - im * s_opt

    if m >= 1.0 - 1e-6:
        out = wet
    else:
        out = np.float32(1.0 - m) * dry + np.float32(m) * wet
    return _soft_ceiling(out)
