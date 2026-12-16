"""True stereo convolution reverb with sculpted cinema/studio impulse responses."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

# (rt60_sec, pre_delay_ms, er_level, damping_hz, seed)
REVERB_PRESETS: dict[str, tuple[float, float, float, float, int]] = {
    "tight_room": (0.55, 8.0, 0.55, 7200.0, 101),
    "studio_plate": (1.60, 18.0, 0.35, 8500.0, 202),
    "concert_hall": (2.60, 28.0, 0.45, 5800.0, 303),
    "cinema_cathedral": (4.20, 40.0, 0.40, 4800.0, 404),
}


@lru_cache(maxsize=16)
def generate_ir(
    preset: str = "concert_hall",
    *,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    damping_hz: float | None = None,
) -> np.ndarray:
    """Synthesize a high-density, decorrelated stereo Impulse Response `(2, N)` @ 48 kHz."""
    if preset not in REVERB_PRESETS:
        valid = ", ".join(sorted(REVERB_PRESETS))
        raise ValueError(f"Unknown reverb preset '{preset}'. Available: {valid}")

    p_rt60, p_pre, er_lvl, p_damp, seed = REVERB_PRESETS[preset]
    rt60 = float(rt60_sec if rt60_sec is not None else p_rt60)
    pre_ms = float(pre_delay_ms if pre_delay_ms is not None else p_pre)
    damp = float(damping_hz if damping_hz is not None else p_damp)

    rng = np.random.default_rng(seed)
    pre_samps = max(0, round((pre_ms / 1000.0) * SAMPLE_RATE))
    tail_samps = max(SAMPLE_RATE // 4, round(min(rt60 * 1.15, 6.0) * SAMPLE_RATE))
    total = pre_samps + tail_samps

    ir = np.zeros((2, total), dtype=np.float32)

    # 1. Early reflections (decorrelated L/R room taps between 6ms and 55ms)
    er_times_ms = np.array([7.3, 12.1, 17.8, 23.4, 31.2, 39.7, 48.5], dtype=np.float64)
    for idx, t_ms in enumerate(er_times_ms):
        amp = er_lvl * (0.76**idx)
        for ch in range(2):
            jitter = float(rng.uniform(-1.6, 1.6))
            pos = pre_samps + max(1, round(((t_ms + jitter) / 1000.0) * SAMPLE_RATE))
            if pos < total:
                sign = 1.0 if rng.random() > 0.5 else -1.0
                ir[ch, pos] += float(sign * amp)

    # 2. Diffuse late tail with two-band frequency-dependent decay (highs decay faster)
    t = np.arange(tail_samps, dtype=np.float64) / SAMPLE_RATE
    # Smooth onset ramp (~25ms) so tail blooms naturally behind early reflections
    onset = np.clip(t / 0.025, 0.0, 1.0)
    decay_low = np.exp(-6.907755 * t / max(0.1, rt60)) * onset
    decay_high = np.exp(-6.907755 * t / max(0.08, rt60 * 0.42)) * onset

    sos_lp = butter(2, min(damp, SAMPLE_RATE * 0.45), btype="low", fs=SAMPLE_RATE, output="sos")
    sos_hp = butter(2, min(damp, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")

    # Blend a coherent hall core with decorrelated stereo diffusion for lush, phase-safe width
    common_noise = rng.standard_normal(tail_samps)
    for ch in range(2):
        side_noise = rng.standard_normal(tail_samps)
        noise = 0.55 * common_noise + 0.83 * side_noise
        low_band = sosfilt(sos_lp, noise) * decay_low
        high_band = sosfilt(sos_hp, noise) * decay_high * 0.55
        ir[ch, pre_samps:] += (low_band + high_band).astype(np.float32)

    # Normalize by per-channel L2 energy so wet=1.0 sits cleanly at unity (0 dB) gain
    l2_norm = float(np.sqrt(np.sum(ir.astype(np.float64) ** 2) / 2.0))
    if l2_norm > 1e-9:
        ir = (ir / l2_norm).astype(np.float32)
    return ir


def convolve_reverb(
    buf: AudioBuffer,
    *,
    preset: str = "concert_hall",
    wet: float = 0.28,
    dry: float = 1.0,
    rt60_sec: float | None = None,
    pre_delay_ms: float | None = None,
    hp_hz: float = 250.0,
    lp_hz: float = 7500.0,
    ir_path: str | Path | None = None,
) -> AudioBuffer:
    """Apply true stereo convolution reverb with Abbey Road return filtering."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    if ir_path is not None:
        ir_buf = AudioBuffer.load_wav(ir_path)
        ir = ir_buf.data
    else:
        ir = generate_ir(preset=preset, rt60_sec=rt60_sec, pre_delay_ms=pre_delay_ms)

    n = buf.num_samples
    wet_l = fftconvolve(buf.data[0], ir[0], mode="full")[:n]
    wet_r = fftconvolve(buf.data[1], ir[1], mode="full")[:n]
    wet_arr = np.vstack([wet_l, wet_r]).astype(np.float32)

    # Abbey Road reverb trick: clean mud below hp_hz and harshness above lp_hz on wet signal
    if hp_hz > 20.0:
        sos_hp = butter(2, min(hp_hz, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_hp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_hp, wet_arr[1]).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_arr[0] = sosfilt(sos_lp, wet_arr[0]).astype(np.float32)
        wet_arr[1] = sosfilt(sos_lp, wet_arr[1]).astype(np.float32)

    out = float(dry) * buf.data + float(wet) * wet_arr
    return AudioBuffer(out)


def mono_below_hz(buf: AudioBuffer, cutoff_hz: float = 120.0) -> AudioBuffer:
    """Sum frequencies below `cutoff_hz` to rock-solid mono while preserving stereo highs."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 30.0, 500.0))
    sos_lp = butter(2, fc, btype="low", fs=SAMPLE_RATE, output="sos")
    low_l = sosfilt(sos_lp, buf.data[0]).astype(np.float32)
    low_r = sosfilt(sos_lp, buf.data[1]).astype(np.float32)
    low_mono = 0.5 * (low_l + low_r)
    high_l = buf.data[0] - low_l
    high_r = buf.data[1] - low_r
    return AudioBuffer(np.vstack([low_mono + high_l, low_mono + high_r]))


def ping_pong_delay(
    buf: AudioBuffer,
    *,
    delay_seconds: float = 0.375,
    feedback: float = 0.32,
    mix: float = 0.22,
    hp_hz: float = 300.0,
    lp_hz: float = 5500.0,
) -> AudioBuffer:
    """Filtered stereo ping-pong delay (L -> R -> L bouncing echoes)."""
    if buf.num_samples == 0 or mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    n = buf.num_samples
    d_samps = max(1, round(delay_seconds * SAMPLE_RATE))
    fb = float(np.clip(feedback, 0.0, 0.85))
    mono_in = 0.5 * (buf.data[0] + buf.data[1])

    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    # Unroll taps (fast vectorized accumulation — zero Python sample loop!)
    tap_gain = 1.0
    tap_idx = 1
    while tap_idx * d_samps < n and tap_gain > 1e-4:
        offset = tap_idx * d_samps
        if tap_idx % 2 == 1:
            wet_l[offset:] += mono_in[: n - offset] * tap_gain
        else:
            wet_r[offset:] += mono_in[: n - offset] * tap_gain
        tap_gain *= fb
        tap_idx += 1

    if hp_hz > 20.0:
        sos_hp = butter(2, min(hp_hz, SAMPLE_RATE * 0.45), btype="high", fs=SAMPLE_RATE, output="sos")
        wet_l = sosfilt(sos_hp, wet_l).astype(np.float32)
        wet_r = sosfilt(sos_hp, wet_r).astype(np.float32)
    if lp_hz < SAMPLE_RATE * 0.45:
        sos_lp = butter(2, lp_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        wet_l = sosfilt(sos_lp, wet_l).astype(np.float32)
        wet_r = sosfilt(sos_lp, wet_r).astype(np.float32)

    m = float(np.clip(mix, 0.0, 1.0))
    out = buf.data * (1.0 - 0.35 * m) + np.vstack([wet_l, wet_r]) * m
    return AudioBuffer(out)


def analog_saturate(buf: AudioBuffer, *, drive_db: float = 6.0, mix: float = 0.35) -> AudioBuffer:
    """Warm analog soft-clipping saturation with automatic level compensation."""
    if buf.num_samples == 0 or mix <= 0.0:
        return AudioBuffer(buf.data.copy())
    drive = float(10.0 ** (drive_db / 20.0))
    # Subtle asymmetric even+odd harmonic warmth
    driven = buf.data * drive
    wet = np.tanh(driven + 0.08 * (driven**2)) / max(1.0, np.tanh(drive))
    m = float(np.clip(mix, 0.0, 1.0))
    return AudioBuffer(((1.0 - m) * buf.data + m * wet).astype(np.float32))
