"""Creative spectral FX processors reusing ``_Float32STFTPlan`` plus ring modulation."""

from __future__ import annotations

import math

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.sms_synth import _Float32STFTPlan
from vibewhl.fx.validation import validate_hz, validate_int_range, validate_range


def _blend(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


def spectral_freeze(
    buf: AudioBuffer,
    *,
    position: float = 0.25,
    phase_randomize: float = 0.35,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
    seed: int = 42,
) -> AudioBuffer:
    """Capture a single STFT frame at ``position`` (0..1) and sustain it as a frozen spectral pad."""
    pos = validate_range("position", position, min_value=0.0, max_value=1.0)
    prand = validate_range(
        "phase_randomize", phase_randomize, min_value=0.0, max_value=1.0
    )
    fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
    hop = validate_int_range(
        "hop_length", hop_length, min_value=32, max_value=fft_size // 2
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    plan = _Float32STFTPlan(n_fft=fft_size, hop_length=hop, n_samples=buf.num_samples)
    n_frames = plan.n_frames
    n_bins = fft_size // 2 + 1
    frame_idx = min(n_frames - 1, max(0, round(pos * (n_frames - 1))))

    omega = (2.0 * np.pi * np.arange(n_bins, dtype=np.float64) * float(hop)) / float(
        fft_size
    )
    if n_frames >= 2:
        idx0 = frame_idx if frame_idx < n_frames - 1 else frame_idx - 1
        idx1 = idx0 + 1
        z0 = plan.stft_single_frame(dry, idx0)  # (2, n_bins)
        z1 = plan.stft_single_frame(dry, idx1)  # (2, n_bins)
        z_ref = z0 if frame_idx == idx0 else z1
        delta_phi = np.angle(
            z1.astype(np.complex128) * np.conj(z0.astype(np.complex128))
        )
        dev = ((delta_phi - omega[np.newaxis, :] + np.pi) % (2.0 * np.pi)) - np.pi
        inst_omega = omega[np.newaxis, :] + dev  # (2, n_bins) float64
    else:
        z_ref = plan.stft_single_frame(dry, frame_idx)
        inst_omega = np.broadcast_to(omega[np.newaxis, :], (2, n_bins)).copy()

    frozen_mag_2d = np.abs(z_ref)  # (2, n_bins) float32
    base_phase_2d = np.angle(z_ref).astype(np.float64)  # (2, n_bins)

    # Peak-locked phase vocoder: identify spectral peaks per channel and lock
    # neighboring bins in each peak's region of influence to the peak's
    # instantaneous frequency (and coherent phase randomization if enabled).
    rng = np.random.default_rng(int(seed)) if prand > 0.0 else None
    frame_steps = np.arange(n_frames, dtype=np.float64)[:, np.newaxis]  # (n_frames, 1)
    phase = np.empty((2, n_frames, n_bins), dtype=np.float32)

    for ch in range(2):
        mag_ch = frozen_mag_2d[ch]
        if n_bins >= 3:
            is_peak = np.zeros(n_bins, dtype=bool)
            is_peak[1:-1] = (
                (mag_ch[1:-1] >= mag_ch[:-2])
                & (mag_ch[1:-1] >= mag_ch[2:])
                & (mag_ch[1:-1] > 0.0)
            )
            peaks = np.flatnonzero(is_peak)
        else:
            peaks = np.array([], dtype=np.int64)

        if peaks.size == 0:
            owner_region = np.zeros(n_bins, dtype=np.int64)
            owner_omega = inst_omega[ch]
            n_regions = 1
        else:
            if peaks.size == 1:
                owner_region = np.zeros(n_bins, dtype=np.int64)
            else:
                midpoints = 0.5 * (peaks[:-1] + peaks[1:])
                owner_region = np.searchsorted(midpoints, np.arange(n_bins))
            owner_peaks = peaks[owner_region]
            owner_omega = inst_omega[ch, owner_peaks]
            n_regions = int(peaks.size)

        ch_phase = (
            base_phase_2d[ch][np.newaxis, :] + frame_steps * owner_omega[np.newaxis, :]
        )
        if rng is not None:
            # Coherent randomization: per-peak initial random phase offset plus
            # smooth bounded cumulative drift shared across all bins in the peak's
            # region of influence so adjacent frames and peak sidelobes stay coherent.
            init_jitter = rng.uniform(-np.pi, np.pi, size=(1, n_regions))
            step_drift = rng.uniform(-0.25, 0.25, size=(n_frames, n_regions))
            step_drift[0, :] = 0.0
            coherent_jitter = init_jitter + np.cumsum(step_drift, axis=0)
            ch_phase += float(prand) * coherent_jitter[:, owner_region]
        phase[ch] = ch_phase.astype(np.float32)

    frozen_mag = frozen_mag_2d[:, np.newaxis, :]  # (2, 1, n_bins)
    z_out = np.empty((2, n_frames, n_bins), dtype=np.complex64)
    np.cos(phase, out=z_out.real)
    np.sin(phase, out=z_out.imag)
    z_out.real *= frozen_mag
    z_out.imag *= frozen_mag
    wet = plan.istft_frames(z_out)
    return _blend(dry, wet, m)


def spectral_blur(
    buf: AudioBuffer,
    *,
    time_blur: float = 0.5,
    freq_blur: float = 0.2,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """Smear STFT magnitudes across time frames and frequency bins for lush spectral wash."""
    t_blur = validate_range("time_blur", time_blur, min_value=0.0, max_value=1.0)
    f_blur = validate_range("freq_blur", freq_blur, min_value=0.0, max_value=1.0)
    fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
    hop = validate_int_range(
        "hop_length", hop_length, min_value=32, max_value=fft_size // 2
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or (t_blur <= 0.0 and f_blur <= 0.0):
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    plan = _Float32STFTPlan(n_fft=fft_size, hop_length=hop, n_samples=buf.num_samples)
    z = plan.stft_frames(dry)  # (2, n_frames, n_bins)
    orig_mag = np.abs(z)
    mag = orig_mag

    # Time-axis exponential smoothing via SciPy C lfilter matching exact y[:, 0, :] = mag[:, 0, :]
    if t_blur > 0.0 and z.shape[1] > 1:
        from scipy import signal

        alpha = float(np.clip(0.15 + 0.83 * t_blur, 0.0, 0.985))
        b_iir = np.array([1.0 - alpha], dtype=np.float32)
        a_iir = np.array([1.0, -alpha], dtype=np.float32)
        zi = np.float32(alpha) * mag[:, 0:1, :]
        mag, _ = signal.lfilter(b_iir, a_iir, mag, axis=1, zi=zi)

    # Frequency-axis Hann smoothing via SciPy C convolve1d (nearest == edge padding)
    if f_blur > 0.0 and z.shape[2] > 3:
        from scipy import ndimage

        radius = max(1, round(f_blur * 12.0))
        k_size = 2 * radius + 1
        kernel = np.hanning(k_size + 2)[1:-1].astype(np.float32)
        kernel /= float(np.sum(kernel))
        mag = ndimage.convolve1d(mag, kernel, axis=-1, mode="nearest")

    # Direct Cartesian magnitude rescaling (preserves exact phase without angle/exp round-trip)
    zero_mask = orig_mag <= np.float32(1e-12)
    safe_denom = np.where(zero_mask, np.float32(1.0), orig_mag)
    scale = np.where(zero_mask, np.float32(0.0), mag / safe_denom)
    z *= scale
    if np.any(zero_mask):
        z.real[zero_mask] = mag[zero_mask]
    wet = plan.istft_frames(z)
    return _blend(dry, wet, m)


def spectral_resonator(
    buf: AudioBuffer,
    *,
    fundamental_hz: float = 220.0,
    harmonics: int = 12,
    resonance: float = 0.85,
    decay: float = 0.5,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """Harmonic comb-resonator in the STFT domain emphasizing overtones of ``fundamental_hz``."""
    f0 = validate_hz("fundamental_hz", fundamental_hz, min_hz=20.0, max_hz=4000.0)
    n_harm = validate_int_range("harmonics", harmonics, min_value=1, max_value=64)
    res = validate_range("resonance", resonance, min_value=0.0, max_value=0.99)
    dec = validate_range("decay", decay, min_value=0.0, max_value=0.98)
    fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
    hop = validate_int_range(
        "hop_length", hop_length, min_value=32, max_value=fft_size // 2
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    plan = _Float32STFTPlan(n_fft=fft_size, hop_length=hop, n_samples=buf.num_samples)
    z = plan.stft_frames(dry)  # (2, n_frames, n_bins)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / float(SAMPLE_RATE)).astype(np.float32)

    # Build harmonic resonance mask across bins
    bw_hz = max(8.0, (1.0 - res) * f0 * 0.65)
    mask = np.full(freqs.shape, np.float32(max(0.02, 1.0 - res)), dtype=np.float32)
    for k in range(1, n_harm + 1):
        fk = f0 * k
        if fk >= SAMPLE_RATE * 0.48:
            break
        peak = np.exp(-0.5 * ((freqs - fk) / bw_hz) ** 2).astype(np.float32)
        weight = np.float32(1.0 / (k**0.35))
        mask = np.maximum(mask, peak * weight)

    z *= mask[np.newaxis, np.newaxis, :]
    if dec > 0.0 and z.shape[1] > 1:
        from scipy import signal

        n_frames_r = z.shape[1]
        n_bins_r = z.shape[2]
        omega_r = (
            2.0 * np.pi * np.arange(n_bins_r, dtype=np.float64) * float(hop)
        ) / float(fft_size)
        frame_idx_r = np.arange(n_frames_r, dtype=np.float64)[:, np.newaxis]
        carrier_phase = frame_idx_r * omega_r[np.newaxis, :]
        demod = np.exp(-1j * carrier_phase).astype(np.complex64)[np.newaxis, :, :]
        remod = np.conj(demod)

        fb = np.float32(dec * 0.92)
        b_iir = np.array([1.0], dtype=np.float32)
        a_iir = np.array([1.0, -fb], dtype=np.float32)
        z_demod = z * demod
        z = (
            signal.lfilter(b_iir, a_iir, z_demod, axis=1).astype(
                np.complex64, copy=False
            )
            * remod
        )

    wet = plan.istft_frames(z)
    # Gentle RMS normalization accumulating squared float32 samples in float64 without full float64 copy
    dry_rms = float(np.sqrt(np.mean(np.square(dry), dtype=np.float64)))
    wet_rms = float(np.sqrt(np.mean(np.square(wet), dtype=np.float64)))
    if dry_rms > 1e-8 and wet_rms > dry_rms * 2.0:
        wet = wet * np.float32((dry_rms * 2.0) / wet_rms)
    return _blend(dry, wet, m)


def spectral_gate(
    buf: AudioBuffer,
    *,
    threshold_db: float = -30.0,
    ratio: float = 8.0,
    smoothing: float = 0.4,
    n_fft: int = 2048,
    hop_length: int = 512,
    mix: float = 1.0,
) -> AudioBuffer:
    """Per-bin STFT spectral gate attenuating time-frequency bins below ``threshold_db``."""
    thresh_db = validate_range(
        "threshold_db", threshold_db, min_value=-90.0, max_value=0.0, unit="dB"
    )
    rat = validate_range("ratio", ratio, min_value=1.0, max_value=100.0)
    sm = validate_range("smoothing", smoothing, min_value=0.0, max_value=0.98)
    fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
    hop = validate_int_range(
        "hop_length", hop_length, min_value=32, max_value=fft_size // 2
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float32, copy=False)
    plan = _Float32STFTPlan(n_fft=fft_size, hop_length=hop, n_samples=buf.num_samples)
    z = plan.stft_frames(dry)
    mag = np.abs(z)
    # Single-sided rfft interior bins carry half the amplitude of a real sinusoid;
    # apply 2x calibration so threshold_db reflects true sinusoidal amplitude (DC & Nyquist stay 1x).
    if mag.shape[2] > 2:
        mag[:, :, 1:-1] *= np.float32(2.0)
    thresh_lin = np.float32(10.0 ** (thresh_db / 20.0))
    exp_p = np.float32(1.0 - 1.0 / rat)
    gain = np.ones_like(mag)
    if thresh_lin > np.float32(1e-7) and exp_p > np.float32(0.0):
        below_mask = mag < thresh_lin
        if np.any(below_mask):
            ratio_lin = np.maximum(mag[below_mask], np.float32(1e-7)) / thresh_lin
            gain[below_mask] = np.power(ratio_lin, exp_p)

    if sm > 0.0 and gain.shape[1] > 1:
        from scipy import signal

        a = np.float32(sm)
        b_iir = np.array([1.0 - sm], dtype=np.float32)
        a_iir = np.array([1.0, -sm], dtype=np.float32)
        zi = a * gain[:, 0:1, :]
        gain, _ = signal.lfilter(b_iir, a_iir, gain, axis=1, zi=zi)

    z *= gain
    wet = plan.istft_frames(z)
    return _blend(dry, wet, m)


def ring_modulator(
    buf: AudioBuffer,
    *,
    freq_hz: float = 120.0,
    depth: float = 1.0,
    stereo_phase_deg: float = 0.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Stereo sine-carrier ring modulator (AM/ring modulation)."""
    fc = validate_hz("freq_hz", freq_hz, min_hz=0.1, max_hz=12000.0)
    dep = validate_range("depth", depth, min_value=0.0, max_value=1.0)
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    if not math.isfinite(float(stereo_phase_deg)):
        raise ValueError(f"stereo_phase_deg must be finite, got {stereo_phase_deg!r}")

    n = buf.num_samples
    if n == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0 or dep <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    ph_r = math.radians(float(stereo_phase_deg))
    car_l = np.sin(2.0 * np.pi * fc * t)
    car_r = np.sin(2.0 * np.pi * fc * t + ph_r)
    mod_l = (1.0 - dep) + dep * car_l
    mod_r = (1.0 - dep) + dep * car_r
    wet = np.vstack([dry[0] * mod_l, dry[1] * mod_r])
    return _blend(dry, wet, m)


__all__ = [
    "ring_modulator",
    "spectral_blur",
    "spectral_freeze",
    "spectral_gate",
    "spectral_resonator",
]
