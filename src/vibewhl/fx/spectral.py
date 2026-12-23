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
    z = plan.stft_frames(dry)  # (2, n_frames, n_bins)
    n_frames = z.shape[1]
    n_bins = z.shape[2]
    frame_idx = min(n_frames - 1, max(0, round(pos * (n_frames - 1))))

    frozen_mag = np.abs(z[:, frame_idx, :])[:, np.newaxis, :]  # (2, 1, n_bins)
    base_phase = np.angle(z[:, frame_idx, :])[:, np.newaxis, :]
    omega = (2.0 * np.pi * np.arange(n_bins, dtype=np.float32) * float(hop)) / float(
        fft_size
    )
    frame_steps = np.arange(n_frames, dtype=np.float32)[np.newaxis, :, np.newaxis]
    phase = base_phase + frame_steps * omega[np.newaxis, np.newaxis, :]
    if prand > 0.0:
        rng = np.random.default_rng(int(seed))
        jitter = rng.uniform(-np.pi, np.pi, size=(2, n_frames, n_bins)).astype(
            np.float32
        )
        phase = phase + np.float32(prand) * jitter

    z_out = (frozen_mag * np.exp(1j * phase)).astype(np.complex64)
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
    mag = np.abs(z)
    phase = np.angle(z)

    # Time-axis exponential smoothing (forward + backward average for symmetric blur)
    if t_blur > 0.0 and z.shape[1] > 1:
        alpha = float(np.clip(0.15 + 0.83 * t_blur, 0.0, 0.985))
        sm = mag.copy()
        for t in range(1, sm.shape[1]):
            sm[:, t, :] = alpha * sm[:, t - 1, :] + (1.0 - alpha) * sm[:, t, :]
        mag = sm

    # Frequency-axis box/triangular smoothing
    if f_blur > 0.0 and z.shape[2] > 3:
        radius = max(1, round(f_blur * 12.0))
        k_size = 2 * radius + 1
        kernel = np.hanning(k_size + 2)[1:-1].astype(np.float32)
        kernel /= float(np.sum(kernel))
        pad_mag = np.pad(mag, ((0, 0), (0, 0), (radius, radius)), mode="edge")
        blurred = np.zeros_like(mag)
        for i in range(k_size):
            blurred += kernel[i] * pad_mag[:, :, i : i + mag.shape[2]]
        mag = blurred

    z_out = (mag * np.exp(1j * phase)).astype(np.complex64)
    wet = plan.istft_frames(z_out)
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

    z_res = z * mask[np.newaxis, np.newaxis, :]
    if dec > 0.0 and z_res.shape[1] > 1:
        fb = np.float32(dec * 0.92)
        out = z_res.copy()
        for t in range(1, out.shape[1]):
            out[:, t, :] = out[:, t, :] + fb * out[:, t - 1, :]
        z_res = out

    wet = plan.istft_frames(z_res.astype(np.complex64))
    # Gentle RMS normalization so resonance doesn't explode
    dry_rms = float(np.sqrt(np.mean(dry.astype(np.float64) ** 2)))
    wet_rms = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)))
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
    mag_db = 20.0 * np.log10(np.maximum(mag, np.float32(1e-7)))
    below = np.maximum(np.float32(0.0), np.float32(thresh_db) - mag_db)
    atten_db = below * np.float32(1.0 - 1.0 / rat)
    gain = np.power(np.float32(10.0), -atten_db / np.float32(20.0)).astype(np.float32)

    if sm > 0.0 and gain.shape[1] > 1:
        a = np.float32(sm)
        one_m_a = np.float32(1.0 - sm)
        for t in range(1, gain.shape[1]):
            gain[:, t, :] = a * gain[:, t - 1, :] + one_m_a * gain[:, t, :]

    wet = plan.istft_frames((z * gain).astype(np.complex64))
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
