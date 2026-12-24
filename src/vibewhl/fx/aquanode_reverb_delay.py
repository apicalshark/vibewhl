"""Clean-room Aquanode reverbs, delays, and time-stretch/beat-repeat FX processors.

All processors operate deterministically on canonical ``(2, N)`` float32
``AudioBuffer`` objects at 48 kHz, use lazy ``scipy`` imports, and are callable
both standalone (``fx(buf)`` / ``fx.process(buf)``) and inside ``FXChain.add_stage``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "ADelaySR",
    "AquatonReverb",
    "AudioStretcher",
    "BeatRepeat",
    "BeatStretcher",
    "BloomReverb",
    "ChorusVerb83",
    "DubEcho",
    "FreeDelay",
    "MultibandDelay",
    "ShimmerReverb",
    "SmoothHall",
    "SpringTank",
    "SpringerReverb",
    "TapeEcho",
]


def _validate_finite(
    name: str, value: float, lo: float | None = None, hi: float | None = None
) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ParameterValidationError(
            f"{name} must be finite, got {value!r}",
            code="invalid_fx_parameter",
        )
    if lo is not None and val < lo:
        raise ParameterValidationError(
            f"{name} must be >= {lo}, got {val}",
            code="invalid_fx_parameter",
        )
    if hi is not None and val > hi:
        raise ParameterValidationError(
            f"{name} must be <= {hi}, got {val}",
            code="invalid_fx_parameter",
        )
    return val


def _sanitize_stereo(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _blend(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(_sanitize_stereo(out))


def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(cutoff_hz, 20.0, 0.45 * sr))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    b = np.array([1.0 - a], dtype=np.float64)
    a_coef = np.array([1.0, -a], dtype=np.float64)
    return lfilter(b, a_coef, x, axis=-1).astype(np.float32)


def _one_pole_highpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return (x - _one_pole_lowpass(x, cutoff_hz, sr)).astype(np.float32)


def _convolve_stereo_ir(dry: np.ndarray, ir: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve

    n = dry.shape[1]
    out = np.zeros_like(dry, dtype=np.float32)
    for ch in range(2):
        conv = fftconvolve(
            dry[ch].astype(np.float64), ir[ch].astype(np.float64), mode="full"
        )
        out[ch] = conv[:n].astype(np.float32)
    return out


def _fractional_delay_line(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    """Vectorized linear-interpolated fractional delay line per channel."""
    n = x.shape[-1]
    idx = np.arange(n, dtype=np.float64) - delay_samples
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    c0 = np.clip(i0, 0, max(0, n - 1))
    c1 = np.clip(i0 + 1, 0, max(0, n - 1))
    if x.ndim == 1:
        y0 = np.where(valid0, x[c0], 0.0)
        y1 = np.where(valid1, x[c1], 0.0)
        return ((1.0 - frac) * y0 + frac * y1).astype(np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    for ch in range(x.shape[0]):
        y0 = np.where(valid0, x[ch, c0], 0.0)
        y1 = np.where(valid1, x[ch, c1], 0.0)
        out[ch] = ((1.0 - frac) * y0 + frac * y1).astype(np.float32)
    return out


def _allpass_filter_1d(x: np.ndarray, delay_samples: int, gain: float) -> np.ndarray:
    """Schroeder allpass filter y[n] = -g*x[n] + x[n-D] + g*y[n-D] via lfilter."""
    from scipy.signal import lfilter

    d = max(1, int(delay_samples))
    g = float(np.clip(gain, -0.95, 0.95))
    b = np.zeros(d + 1, dtype=np.float64)
    a = np.zeros(d + 1, dtype=np.float64)
    b[0] = -g
    b[d] = 1.0
    a[0] = 1.0
    a[d] = -g
    return lfilter(b, a, x.astype(np.float64)).astype(np.float32)


def _pitch_shift_resample(x: np.ndarray, semitones: float) -> np.ndarray:
    """Deterministic time-preserving pitch shift via STFT phase scaling / overlap-add."""
    n = x.shape[-1]
    if n < 16 or abs(semitones) < 1e-4:
        return x.astype(np.float32, copy=True)
    ratio = 2.0 ** (float(semitones) / 12.0)
    # Granular PSOLA-style pitch shift preserving duration N
    grain = min(2048, max(256, 2 ** int(math.log2(max(256, n // 4)))))
    hop = grain // 4
    win = np.hanning(grain).astype(np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        end = min(n, pos + grain)
        length = end - pos
        src_t = pos + np.arange(length, dtype=np.float64) * ratio
        src_idx = np.clip(src_t, 0.0, float(n - 1))
        i0 = np.floor(src_idx).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        f = src_idx - i0
        w = win[:length]
        for ch in range(x.shape[0]):
            seg = (1.0 - f) * x[ch, i0] + f * x[ch, i1]
            out[ch, pos:end] += seg * w
        norm[pos:end] += w
        pos += hop
    norm = np.maximum(norm, 1e-6)
    return (out / norm[np.newaxis, :]).astype(np.float32)


@dataclass
class AquatonReverb:
    """Deep underwater algorithmic FDN/diffuser reverb with dark damping and modulation."""

    decay_s: float = 3.2
    damping_hz: float = 2400.0
    mod_depth: float = 0.35
    mod_rate_hz: float = 0.45
    predelay_ms: float = 18.0
    mix: float = 0.45
    seed: int = 101

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 20.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 200.0, 18000.0
        )
        self.mod_depth = _validate_finite("mod_depth", self.mod_depth, 0.0, 1.0)
        self.mod_rate_hz = _validate_finite("mod_rate_hz", self.mod_rate_hz, 0.05, 8.0)
        self.predelay_ms = _validate_finite("predelay_ms", self.predelay_ms, 0.0, 250.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply deep underwater algorithmic reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        ir_len = min(int(self.decay_s * sr), 4 * sr)
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-6.907755 * t / self.decay_s)
        # Underwater modal pressure resonance + modulated diffuse tail
        ir = np.zeros((2, ir_len), dtype=np.float64)
        for ch in range(2):
            noise = rng.standard_normal(ir_len)
            mod = 1.0 + 0.18 * self.mod_depth * np.sin(
                2.0 * math.pi * self.mod_rate_hz * t + ch * 1.1
            )
            ir[ch] = noise * env * mod
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.damping_hz, sr)
        ir_f = _one_pole_highpass(ir_f, 70.0, sr)
        # Apply predelay
        pd = round(self.predelay_ms * 0.001 * sr)
        if pd > 0 and pd < ir_len:
            ir_f = np.concatenate(
                [np.zeros((2, pd), dtype=np.float32), ir_f[:, :-pd]], axis=1
            )
        norm = float(np.sqrt(np.mean(ir_f**2) * ir_len)) + 1e-6
        ir_f = (ir_f / norm).astype(np.float32)
        wet = _convolve_stereo_ir(dry, ir_f)
        # Subtle underwater chorus modulation on wet path
        if self.mod_depth > 0.0:
            tn = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
            d_l = 12.0 + 18.0 * self.mod_depth * (
                0.5 + 0.5 * np.sin(2.0 * math.pi * self.mod_rate_hz * tn)
            )
            d_r = 14.0 + 18.0 * self.mod_depth * (
                0.5 + 0.5 * np.cos(2.0 * math.pi * self.mod_rate_hz * tn)
            )
            wet = np.vstack(
                [
                    _fractional_delay_line(wet[0], d_l),
                    _fractional_delay_line(wet[1], d_r),
                ]
            )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class BloomReverb:
    """Slow-attack blooming diffuse reverb tail."""

    decay_s: float = 4.0
    bloom_s: float = 0.65
    damping_hz: float = 6500.0
    mix: float = 0.5
    seed: int = 102

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 20.0)
        self.bloom_s = _validate_finite("bloom_s", self.bloom_s, 0.01, 5.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 400.0, 20000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply slow-attack blooming reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        ir_len = min(int((self.decay_s + self.bloom_s) * sr), 4 * sr)
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        attack = 1.0 - np.exp(-3.0 * t / max(self.bloom_s, 0.01))
        decay = np.exp(-6.907755 * t / self.decay_s)
        env = (attack**1.6) * decay
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.damping_hz, sr)
        norm = float(np.sqrt(np.sum(ir_f**2) / 2.0)) + 1e-6
        wet = _convolve_stereo_ir(dry, (ir_f / norm).astype(np.float32))
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SmoothHall:
    """Lush dense concert-hall algorithmic reverb with early reflections and smooth tail."""

    decay_s: float = 2.6
    room_size: float = 0.75
    damping_hz: float = 8500.0
    width: float = 1.0
    mix: float = 0.35
    seed: int = 103

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 16.0)
        self.room_size = _validate_finite("room_size", self.room_size, 0.1, 1.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 500.0, 20000.0
        )
        self.width = _validate_finite("width", self.width, 0.0, 1.5)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dense concert-hall reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        ir_len = min(int(self.decay_s * sr), 4 * sr)
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-6.907755 * t / self.decay_s)
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        # Early reflection taps scaled by room_size
        for k, tap_ms in enumerate((11.3, 17.9, 26.4, 38.1, 51.7, 68.3)):
            idx = round(tap_ms * self.room_size * 0.001 * sr)
            if 0 <= idx < ir_len:
                gain = 0.45 * (0.78**k)
                ir[k % 2, idx] += gain
                ir[1 - (k % 2), min(ir_len - 1, idx + 7)] -= 0.7 * gain
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.damping_hz, sr)
        # Apply width in M/S
        mid = 0.5 * (ir_f[0] + ir_f[1])
        side = 0.5 * (ir_f[0] - ir_f[1]) * float(self.width)
        ir_w = np.vstack([mid + side, mid - side])
        norm = float(np.sqrt(np.sum(ir_w**2) / 2.0)) + 1e-6
        wet = _convolve_stereo_ir(dry, (ir_w / norm).astype(np.float32))
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ShimmerReverb:
    """Pitch-shifted octave/fifth feedback shimmer reverb."""

    decay_s: float = 3.5
    shimmer_amount: float = 0.55
    shift_semitones: float = 12.0
    damping_hz: float = 9500.0
    mix: float = 0.45
    seed: int = 104

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 20.0)
        self.shimmer_amount = _validate_finite(
            "shimmer_amount", self.shimmer_amount, 0.0, 1.0
        )
        self.shift_semitones = _validate_finite(
            "shift_semitones", self.shift_semitones, -24.0, 24.0
        )
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 500.0, 20000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply pitch-shifted shimmer reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        hall = SmoothHall(
            decay_s=self.decay_s,
            damping_hz=self.damping_hz,
            mix=1.0,
            seed=self.seed,
        )
        base_wet = hall.process(buf).data
        if self.shimmer_amount > 0.0:
            shifted = _pitch_shift_resample(base_wet, self.shift_semitones)
            shifted_wet = hall.process(AudioBuffer(shifted)).data
            wet = (1.0 - 0.5 * self.shimmer_amount) * base_wet + (
                self.shimmer_amount * 0.75
            ) * shifted_wet
        else:
            wet = base_wet
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SpringerReverb:
    """Metallic dispersive allpass spring reverb."""

    decay_s: float = 1.8
    dispersion: float = 0.72
    tension: float = 0.5
    mix: float = 0.4
    seed: int = 105

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 10.0)
        self.dispersion = _validate_finite("dispersion", self.dispersion, 0.0, 0.95)
        self.tension = _validate_finite("tension", self.tension, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dispersive allpass metallic spring reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        wet = np.zeros_like(dry, dtype=np.float32)
        base_delays = (29, 43, 67, 101, 149)
        scale = 0.7 + 0.8 * self.tension
        for ch in range(2):
            sig = dry[ch].copy()
            for k, d in enumerate(base_delays):
                sig = _allpass_filter_1d(
                    sig,
                    max(5, round((d + ch * 7 + k * 3) * scale)),
                    self.dispersion,
                )
            wet[ch] = sig
        # Convolve with resonant metallic tail
        ir_len = min(int(self.decay_s * sr), 3 * sr)
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        chirp = np.sin(
            2.0 * math.pi * (900.0 + 1800.0 * self.tension) * t * np.exp(-2.5 * t)
        )
        env = np.exp(-6.907755 * t / self.decay_s)
        ir = (
            0.6 * rng.standard_normal((2, ir_len)) + 0.4 * chirp[np.newaxis, :]
        ) * env[np.newaxis, :]
        ir_f = _one_pole_highpass(
            _one_pole_lowpass(ir.astype(np.float32), 5200.0, sr), 180.0, sr
        )
        norm = float(np.sqrt(np.sum(ir_f**2) / 2.0)) + 1e-6
        wet = _convolve_stereo_ir(wet, (ir_f / norm).astype(np.float32))
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SpringTank:
    """Physical multi-spring tank with chirp dispersion and surf-style drip."""

    decay_s: float = 2.2
    drip: float = 0.65
    springs: int = 3
    tone_hz: float = 4200.0
    mix: float = 0.42
    seed: int = 106

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 12.0)
        self.drip = _validate_finite("drip", self.drip, 0.0, 1.0)
        self.springs = int(_validate_finite("springs", float(self.springs), 1.0, 6.0))
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 500.0, 14000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply physical multi-spring tank reverb with drip to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        ir_len = min(int(self.decay_s * sr), 3 * sr)
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        ir = np.zeros((2, ir_len), dtype=np.float64)
        for s_idx in range(self.springs):
            # Each spring has slightly different travel delay and dispersion chirp
            delay_s = 0.028 + 0.011 * s_idx
            d_samp = round(delay_s * sr)
            f0 = 1600.0 + 450.0 * s_idx
            chirp = np.sin(
                2.0 * math.pi * f0 * (1.0 - 0.55 * np.exp(-12.0 * t)) * t
            ) * np.exp(-4.5 * t)
            tail = rng.standard_normal(ir_len) * np.exp(
                -6.907755 * t / (self.decay_s * (0.85 + 0.12 * s_idx))
            )
            spring_ir = self.drip * 0.7 * chirp + 0.5 * tail
            if d_samp < ir_len:
                spring_ir = np.concatenate([np.zeros(d_samp), spring_ir[:-d_samp]])
            pan = (s_idx + 0.5) / float(self.springs)
            ir[0] += spring_ir * math.cos(0.5 * math.pi * pan)
            ir[1] += spring_ir * math.sin(0.5 * math.pi * pan)
        ir_f = _one_pole_highpass(
            _one_pole_lowpass(ir.astype(np.float32), self.tone_hz, sr), 140.0, sr
        )
        norm = float(np.sqrt(np.sum(ir_f**2) / 2.0)) + 1e-6
        wet = _convolve_stereo_ir(dry, (ir_f / norm).astype(np.float32))
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ADelaySR:
    """Sample-rate-coupled / aliasing stereo delay."""

    delay_ms: float = 280.0
    feedback: float = 0.45
    downsample_factor: int = 4
    stereo_offset_ms: float = 18.0
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 1.0, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.95)
        self.downsample_factor = int(
            _validate_finite(
                "downsample_factor", float(self.downsample_factor), 1.0, 32.0
            )
        )
        self.stereo_offset_ms = _validate_finite(
            "stereo_offset_ms", self.stereo_offset_ms, -200.0, 200.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply sample-rate-coupled aliasing stereo delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        # Sample-and-hold decimation (deliberate aliasing)
        step = max(1, self.downsample_factor)
        if step > 1:
            idx = (np.arange(n) // step) * step
            crushed = dry[:, idx]
        else:
            crushed = dry.copy()
        d_l = max(1, round(self.delay_ms * 0.001 * sr))
        d_r = max(1, round((self.delay_ms + self.stereo_offset_ms) * 0.001 * sr))
        wet = np.zeros_like(dry, dtype=np.float32)
        for ch, d in ((0, d_l), (1, d_r)):
            gain = 1.0
            tap = d
            while tap < n and gain > 1e-3:
                wet[ch, tap:] += crushed[ch, : n - tap] * gain
                tap += d
                gain *= self.feedback
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class DubEcho:
    """Tape-saturated dub feedback delay with HP/LP feedback path and spring splash."""

    delay_ms: float = 375.0
    feedback: float = 0.62
    hp_hz: float = 220.0
    lp_hz: float = 3200.0
    drive: float = 1.8
    spring_splash: float = 0.25
    ping_pong: bool = True
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.96)
        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 20.0, 4000.0)
        self.lp_hz = _validate_finite("lp_hz", self.lp_hz, 400.0, 20000.0)
        self.drive = _validate_finite("drive", self.drive, 0.5, 10.0)
        self.spring_splash = _validate_finite(
            "spring_splash", self.spring_splash, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tape-saturated dub echo with optional spring splash to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        d = max(1, round(self.delay_ms * 0.001 * sr))
        wet = np.zeros_like(dry, dtype=np.float32)
        cur = dry.copy()
        tap = d
        k = 0
        while tap < n and (self.feedback**k) > 1e-3:
            cur = _one_pole_highpass(
                _one_pole_lowpass(cur, self.lp_hz, sr), self.hp_hz, sr
            )
            cur = (np.tanh(cur * self.drive) / max(math.tanh(self.drive), 1e-4)).astype(
                np.float32
            )
            if self.ping_pong and (k % 2 == 1):
                cur = cur[::-1].copy()
            gain = float(self.feedback**k)
            wet[:, tap:] += cur[:, : n - tap] * gain
            tap += d
            k += 1
        if self.spring_splash > 0.0:
            splash = SpringTank(decay_s=1.4, drip=0.55, mix=self.spring_splash).process(
                AudioBuffer(wet)
            )
            wet = splash.data
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class TapeEcho:
    """Multi-head tape echo with wow/flutter and magnetic saturation."""

    delay_ms: float = 320.0
    feedback: float = 0.52
    heads: int = 3
    wow_depth: float = 0.25
    flutter_depth: float = 0.15
    saturation: float = 1.6
    tone_hz: float = 4800.0
    mix: float = 0.42

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.95)
        self.heads = int(_validate_finite("heads", float(self.heads), 1.0, 4.0))
        self.wow_depth = _validate_finite("wow_depth", self.wow_depth, 0.0, 1.0)
        self.flutter_depth = _validate_finite(
            "flutter_depth", self.flutter_depth, 0.0, 1.0
        )
        self.saturation = _validate_finite("saturation", self.saturation, 0.5, 8.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 500.0, 18000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply multi-head tape echo with wow/flutter to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        mod_ms = 2.8 * self.wow_depth * np.sin(
            2.0 * math.pi * 0.65 * t
        ) + 0.6 * self.flutter_depth * np.sin(2.0 * math.pi * 6.3 * t)
        head_ratios = (1.0, 0.667, 0.333, 1.333)[: self.heads]
        wet = np.zeros_like(dry, dtype=np.float32)
        for h_idx, ratio in enumerate(head_ratios):
            base_d = self.delay_ms * ratio * 0.001 * sr
            cur = dry.copy()
            for echo_idx in range(1, 7):
                gain = (self.feedback ** (echo_idx - 1)) / float(self.heads)
                if gain < 1e-3:
                    break
                cur = _one_pole_lowpass(cur, self.tone_hz, sr)
                cur = (
                    np.tanh(cur * self.saturation)
                    / max(math.tanh(self.saturation), 1e-4)
                ).astype(np.float32)
                d_samp = np.maximum(
                    1.0, base_d * echo_idx + mod_ms * 0.001 * sr * (1.0 + 0.1 * h_idx)
                )
                wet += _fractional_delay_line(cur, d_samp) * gain
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class MultibandDelay:
    """3-band crossover independent stereo delay with per-band feedback."""

    low_delay_ms: float = 180.0
    mid_delay_ms: float = 310.0
    high_delay_ms: float = 460.0
    low_feedback: float = 0.3
    mid_feedback: float = 0.5
    high_feedback: float = 0.65
    low_crossover_hz: float = 250.0
    high_crossover_hz: float = 2800.0
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.low_delay_ms = _validate_finite(
            "low_delay_ms", self.low_delay_ms, 1.0, 2000.0
        )
        self.mid_delay_ms = _validate_finite(
            "mid_delay_ms", self.mid_delay_ms, 1.0, 2000.0
        )
        self.high_delay_ms = _validate_finite(
            "high_delay_ms", self.high_delay_ms, 1.0, 2000.0
        )
        self.low_feedback = _validate_finite(
            "low_feedback", self.low_feedback, 0.0, 0.95
        )
        self.mid_feedback = _validate_finite(
            "mid_feedback", self.mid_feedback, 0.0, 0.95
        )
        self.high_feedback = _validate_finite(
            "high_feedback", self.high_feedback, 0.0, 0.95
        )
        self.low_crossover_hz = _validate_finite(
            "low_crossover_hz", self.low_crossover_hz, 40.0, 2000.0
        )
        self.high_crossover_hz = _validate_finite(
            "high_crossover_hz", self.high_crossover_hz, 400.0, 16000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def _delay_band(
        self, band: np.ndarray, delay_ms: float, feedback: float, sr: int
    ) -> np.ndarray:
        n = band.shape[1]
        d = max(1, round(delay_ms * 0.001 * sr))
        out = np.zeros_like(band, dtype=np.float32)
        gain = 1.0
        tap = d
        while tap < n and gain > 1e-3:
            out[:, tap:] += band[:, : n - tap] * gain
            tap += d
            gain *= feedback
        return out

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-band independent stereo delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(dry, self.low_crossover_hz, sr)
        rest = dry - low
        mid = _one_pole_lowpass(
            rest, max(self.high_crossover_hz, self.low_crossover_hz + 50.0), sr
        )
        high = rest - mid
        wet = (
            self._delay_band(low, self.low_delay_ms, self.low_feedback, sr)
            + self._delay_band(mid, self.mid_delay_ms, self.mid_feedback, sr)
            + self._delay_band(high, self.high_delay_ms, self.high_feedback, sr)
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class FreeDelay:
    """Fractional-sample smoothly modulated stereo delay."""

    delay_l_ms: float = 210.0
    delay_r_ms: float = 295.0
    feedback: float = 0.45
    mod_rate_hz: float = 0.35
    mod_depth_ms: float = 2.5
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.delay_l_ms = _validate_finite("delay_l_ms", self.delay_l_ms, 0.5, 2000.0)
        self.delay_r_ms = _validate_finite("delay_r_ms", self.delay_r_ms, 0.5, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.95)
        self.mod_rate_hz = _validate_finite("mod_rate_hz", self.mod_rate_hz, 0.01, 20.0)
        self.mod_depth_ms = _validate_finite(
            "mod_depth_ms", self.mod_depth_ms, 0.0, 50.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply smoothly modulated fractional-sample stereo delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        mod_l = self.mod_depth_ms * np.sin(2.0 * math.pi * self.mod_rate_hz * t)
        mod_r = self.mod_depth_ms * np.cos(2.0 * math.pi * self.mod_rate_hz * t)
        wet = np.zeros_like(dry, dtype=np.float32)
        for ch, base_ms, mod in (
            (0, self.delay_l_ms, mod_l),
            (1, self.delay_r_ms, mod_r),
        ):
            gain = 1.0
            for k in range(1, 8):
                if gain < 1e-3:
                    break
                d_samp = np.maximum(1.0, (base_ms * k + mod) * 0.001 * sr)
                wet[ch] += _fractional_delay_line(dry[ch], d_samp) * gain
                gain *= self.feedback
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class BeatRepeat:
    """Tempo-synced beat-repeat / pitch-decay stutter looper."""

    bpm: float = 120.0
    grid_beats: float = 0.25
    repeats: int = 4
    pitch_decay_semitones: float = -1.5
    decay: float = 0.85
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.bpm = _validate_finite("bpm", self.bpm, 30.0, 300.0)
        self.grid_beats = _validate_finite("grid_beats", self.grid_beats, 0.0625, 4.0)
        self.repeats = int(_validate_finite("repeats", float(self.repeats), 1.0, 16.0))
        self.pitch_decay_semitones = _validate_finite(
            "pitch_decay_semitones", self.pitch_decay_semitones, -12.0, 12.0
        )
        self.decay = _validate_finite("decay", self.decay, 0.1, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tempo-synced beat repeat with pitch decay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        grid_samps = max(64, round((60.0 / self.bpm) * self.grid_beats * sr))
        cycle_samps = grid_samps * (self.repeats + 1)
        wet = dry.copy()
        fade = min(64, grid_samps // 4)
        env = np.ones(grid_samps, dtype=np.float32)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[:fade] = ramp
            env[-fade:] = ramp[::-1]
        pos = 0
        while pos < n:
            src_end = min(n, pos + grid_samps)
            grain = dry[:, pos:src_end]
            g_len = grain.shape[1]
            if g_len < 16:
                break
            for r in range(1, self.repeats + 1):
                dst_start = pos + r * grid_samps
                if dst_start >= n:
                    break
                dst_end = min(n, dst_start + g_len)
                seg_len = dst_end - dst_start
                rate = 2.0 ** ((self.pitch_decay_semitones * r) / 12.0)
                idx = np.clip(
                    np.arange(seg_len, dtype=np.float64) * rate, 0.0, float(g_len - 1)
                )
                i0 = np.floor(idx).astype(np.int64)
                i1 = np.minimum(i0 + 1, g_len - 1)
                f = (idx - i0).astype(np.float32)
                rep = ((1.0 - f) * grain[:, i0] + f * grain[:, i1]) * (self.decay**r)
                wet[:, dst_start:dst_end] = rep * env[:seg_len]
            pos += cycle_samps
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class BeatStretcher:
    """Rhythmic beat time-stretcher preserving transient rhythm via windowed grains."""

    stretch_ratio: float = 1.5
    bpm: float = 120.0
    slice_beats: float = 0.25

    def __post_init__(self) -> None:
        self.stretch_ratio = _validate_finite(
            "stretch_ratio", self.stretch_ratio, 0.25, 4.0
        )
        self.bpm = _validate_finite("bpm", self.bpm, 30.0, 300.0)
        self.slice_beats = _validate_finite(
            "slice_beats", self.slice_beats, 0.0625, 2.0
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Stretch ``buf`` rhythmically by ``stretch_ratio``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        out_len = max(1, round(n * self.stretch_ratio))
        grain = min(n, max(128, round((60.0 / self.bpm) * self.slice_beats * sr * 0.5)))
        hop_out = max(32, grain // 2)
        win = np.hanning(grain).astype(np.float64)
        out = np.zeros((2, out_len), dtype=np.float64)
        norm = np.zeros(out_len, dtype=np.float64)
        pos_out = 0
        while pos_out < out_len:
            pos_in = round(pos_out / self.stretch_ratio)
            pos_in = min(max(0, pos_in), max(0, n - 1))
            seg_len = min(grain, n - pos_in, out_len - pos_out)
            if seg_len <= 0:
                break
            w = win[:seg_len]
            out[:, pos_out : pos_out + seg_len] += (
                dry[:, pos_in : pos_in + seg_len] * w[np.newaxis, :]
            )
            norm[pos_out : pos_out + seg_len] += w
            pos_out += hop_out
        norm = np.maximum(norm, 1e-6)
        return AudioBuffer(_sanitize_stereo(out / norm[np.newaxis, :]))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class AudioStretcher:
    """Phase-vocoder / granular offline audio time-stretcher."""

    stretch_ratio: float = 1.25
    n_fft: int = 1024
    hop_length: int = 256

    def __post_init__(self) -> None:
        self.stretch_ratio = _validate_finite(
            "stretch_ratio", self.stretch_ratio, 0.25, 4.0
        )
        self.n_fft = int(_validate_finite("n_fft", float(self.n_fft), 256.0, 8192.0))
        self.hop_length = int(
            _validate_finite("hop_length", float(self.hop_length), 64.0, 4096.0)
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Time-stretch ``buf`` using phase-vocoder STFT synthesis."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        out_len = max(1, round(n * self.stretch_ratio))
        n_fft = min(self.n_fft, max(64, 2 ** int(math.log2(max(64, n)))))
        hop_a = min(self.hop_length, max(16, n_fft // 4))
        win = np.hanning(n_fft).astype(np.float64)
        # Frame analysis
        pad = n_fft // 2
        padded = np.pad(dry.astype(np.float64), ((0, 0), (pad, pad)))
        n_frames_in = max(1, 1 + (padded.shape[1] - n_fft) // hop_a)
        n_frames_out = max(1, round(n_frames_in * self.stretch_ratio))
        omega = 2.0 * math.pi * np.arange(n_fft // 2 + 1) * hop_a / float(n_fft)
        out_total = (n_frames_out - 1) * hop_a + n_fft
        out = np.zeros((2, out_total), dtype=np.float64)
        norm = np.zeros(out_total, dtype=np.float64)

        for ch in range(2):
            spec = np.empty((n_frames_in, n_fft // 2 + 1), dtype=np.complex128)
            for i in range(n_frames_in):
                start = i * hop_a
                spec[i] = np.fft.rfft(padded[ch, start : start + n_fft] * win)
            phase_acc = np.angle(spec[0])
            for j in range(n_frames_out):
                t_in = j / self.stretch_ratio
                i0 = min(n_frames_in - 1, math.floor(t_in))
                i1 = min(n_frames_in - 1, i0 + 1)
                frac = t_in - i0
                mag = (1.0 - frac) * np.abs(spec[i0]) + frac * np.abs(spec[i1])
                dphi = np.angle(spec[i1]) - np.angle(spec[i0]) - omega
                dphi = ((dphi + math.pi) % (2.0 * math.pi)) - math.pi
                phase_acc = phase_acc + omega + dphi
                frame = np.fft.irfft(mag * np.exp(1j * phase_acc), n=n_fft) * win
                dst = j * hop_a
                out[ch, dst : dst + n_fft] += frame
                if ch == 0:
                    norm[dst : dst + n_fft] += win**2

        norm = np.maximum(norm, 1e-6)
        out = out / norm[np.newaxis, :]
        cropped = out[:, pad : pad + out_len]
        if cropped.shape[1] < out_len:
            cropped = np.pad(cropped, ((0, 0), (0, out_len - cropped.shape[1])))
        return AudioBuffer(_sanitize_stereo(cropped))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ChorusVerb83:
    """Vintage 1983 stereo chorus-into-reverb ambient unit."""

    chorus_rate_hz: float = 0.6
    chorus_depth_ms: float = 3.2
    decay_s: float = 2.8
    damping_hz: float = 5500.0
    mix: float = 0.5
    seed: int = 1983

    def __post_init__(self) -> None:
        self.chorus_rate_hz = _validate_finite(
            "chorus_rate_hz", self.chorus_rate_hz, 0.05, 8.0
        )
        self.chorus_depth_ms = _validate_finite(
            "chorus_depth_ms", self.chorus_depth_ms, 0.1, 15.0
        )
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 16.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 400.0, 18000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply vintage 1983 chorus-into-reverb processing to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_ms = 9.0
        d_l = (
            (
                base_ms
                + self.chorus_depth_ms * np.sin(2.0 * math.pi * self.chorus_rate_hz * t)
            )
            * 0.001
            * sr
        )
        d_r = (
            (
                base_ms
                + self.chorus_depth_ms
                * np.sin(2.0 * math.pi * self.chorus_rate_hz * t + 0.5 * math.pi)
            )
            * 0.001
            * sr
        )
        chorused = 0.5 * dry + 0.5 * np.vstack(
            [
                _fractional_delay_line(dry[0], d_l),
                _fractional_delay_line(dry[1], d_r),
            ]
        )
        verb = SmoothHall(
            decay_s=self.decay_s,
            damping_hz=self.damping_hz,
            width=1.2,
            mix=1.0,
            seed=self.seed,
        ).process(AudioBuffer(chorused.astype(np.float32)))
        return _blend(dry, verb.data, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
