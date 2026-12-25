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


def _resolve_tail_samples(
    preserve_tail: bool,
    tail_sec: float | None,
    default_tail_s: float,
    sr: int,
    max_tail_s: float = 16.0,
) -> int:
    """Resolve tail extension length in samples when ``preserve_tail=True``."""
    if not preserve_tail:
        return 0
    sec = float(default_tail_s if tail_sec is None else tail_sec)
    sec = max(0.0, min(sec, float(max_tail_s)))
    return round(sec * sr)


def _feedback_tail_sec(
    delay_ms: float, feedback: float, max_tail_s: float = 16.0
) -> float:
    """Estimate -60 dB decay time in seconds for a feedback delay line."""
    d_s = max(0.001, float(delay_ms) * 0.001)
    fb = float(np.clip(feedback, 0.0, 0.99))
    if fb <= 1e-4:
        return min(max_tail_s, d_s)
    # fb^k = 1e-3 => k = -3 / log10(fb)
    n_taps = math.ceil(-3.0 / math.log10(fb))
    return min(max_tail_s, float(n_taps) * d_s)


def _apply_tail_fade(wet: np.ndarray, sr: int, fade_ms: float = 20.0) -> np.ndarray:
    """Apply a raised-cosine fade-out on the tail of ``wet`` to prevent hard-cut clicks."""
    out_n = wet.shape[1]
    fade_n = min(out_n, round(fade_ms * 0.001 * sr))
    if fade_n <= 1:
        return wet
    out = wet.copy()
    fade = (
        0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
    ).astype(np.float32)
    out[:, -fade_n:] *= fade[np.newaxis, :]
    return out


def _pad_dry(dry: np.ndarray, out_n: int) -> np.ndarray:
    if out_n <= dry.shape[1]:
        return dry[:, :out_n]
    return np.pad(dry, ((0, 0), (0, out_n - dry.shape[1])), mode="constant")


def _convolve_stereo_ir(
    dry: np.ndarray,
    ir: np.ndarray,
    *,
    out_len: int | None = None,
    apply_fade: bool = True,
    sr: int = 48000,
) -> np.ndarray:
    from scipy.signal import fftconvolve

    n = dry.shape[1]
    target_n = n if out_len is None else max(1, int(out_len))
    full_n = n + max(0, ir.shape[1] - 1)
    out = np.zeros((2, target_n), dtype=np.float32)
    for ch in range(2):
        conv = fftconvolve(
            dry[ch].astype(np.float64), ir[ch].astype(np.float64), mode="full"
        )
        take = min(target_n, conv.shape[0])
        out[ch, :take] = conv[:take].astype(np.float32)
    if apply_fade and target_n < full_n:
        out = _apply_tail_fade(out, sr)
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
    """Schroeder allpass filter y[n] = -g*x[n] + x[n-D] + g*y[n-D] via stride-D recurrence."""
    from vibewhl.core.dsp import schroeder_allpass_1d

    return schroeder_allpass_1d(x, delay_samples, gain)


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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 20.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 200.0, 18000.0
        )
        self.mod_depth = _validate_finite("mod_depth", self.mod_depth, 0.0, 1.0)
        self.mod_rate_hz = _validate_finite("mod_rate_hz", self.mod_rate_hz, 0.05, 8.0)
        self.predelay_ms = _validate_finite("predelay_ms", self.predelay_ms, 0.0, 250.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply deep underwater algorithmic reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = max(1, round(self.decay_s * sr))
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
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, self.decay_s, sr
        )
        out_n = n + tail_n
        wet = _convolve_stereo_ir(dry, ir_f, out_len=out_n, apply_fade=True, sr=sr)
        # Subtle underwater chorus modulation on wet path
        if self.mod_depth > 0.0:
            tn = np.arange(out_n, dtype=np.float64) / float(sr)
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
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 20.0)
        self.bloom_s = _validate_finite("bloom_s", self.bloom_s, 0.01, 5.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 400.0, 20000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply slow-attack blooming reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = max(1, round((self.decay_s + self.bloom_s) * sr))
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        attack = 1.0 - np.exp(-3.0 * t / max(self.bloom_s, 0.01))
        decay = np.exp(-6.907755 * t / self.decay_s)
        env = (attack**1.6) * decay
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.damping_hz, sr)
        norm = float(np.sqrt(np.sum(ir_f**2) / 2.0)) + 1e-6
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, self.decay_s + self.bloom_s, sr
        )
        out_n = n + tail_n
        wet = _convolve_stereo_ir(
            dry, (ir_f / norm).astype(np.float32), out_len=out_n, apply_fade=True, sr=sr
        )
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 16.0)
        self.room_size = _validate_finite("room_size", self.room_size, 0.1, 1.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 500.0, 20000.0
        )
        self.width = _validate_finite("width", self.width, 0.0, 1.5)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dense concert-hall reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = max(1, round(self.decay_s * sr))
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
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, self.decay_s, sr
        )
        out_n = n + tail_n
        wet = _convolve_stereo_ir(
            dry, (ir_w / norm).astype(np.float32), out_len=out_n, apply_fade=True, sr=sr
        )
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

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
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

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
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
        )
        base_wet = hall.process(buf).data
        out_n = base_wet.shape[1]
        if self.shimmer_amount > 0.0:
            shifted = _pitch_shift_resample(base_wet, self.shift_semitones)
            hall_fixed = SmoothHall(
                decay_s=self.decay_s,
                damping_hz=self.damping_hz,
                mix=1.0,
                seed=self.seed,
                preserve_tail=False,
            )
            shifted_wet = hall_fixed.process(AudioBuffer(shifted)).data
            wet = (1.0 - 0.5 * self.shimmer_amount) * base_wet + (
                self.shimmer_amount * 0.75
            ) * shifted_wet
        else:
            wet = base_wet
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 10.0)
        self.dispersion = _validate_finite("dispersion", self.dispersion, 0.0, 0.95)
        self.tension = _validate_finite("tension", self.tension, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dispersive allpass metallic spring reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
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
        ir_len = max(1, round(self.decay_s * sr))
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
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, self.decay_s, sr
        )
        out_n = n + tail_n
        wet = _convolve_stereo_ir(
            wet, (ir_f / norm).astype(np.float32), out_len=out_n, apply_fade=True, sr=sr
        )
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 12.0)
        self.drip = _validate_finite("drip", self.drip, 0.0, 1.0)
        self.springs = int(_validate_finite("springs", float(self.springs), 1.0, 6.0))
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 500.0, 14000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply physical multi-spring tank reverb with drip to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = max(1, round(self.decay_s * sr))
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
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, self.decay_s, sr
        )
        out_n = n + tail_n
        wet = _convolve_stereo_ir(
            dry, (ir_f / norm).astype(np.float32), out_len=out_n, apply_fade=True, sr=sr
        )
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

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
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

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
        default_tail = _feedback_tail_sec(
            max(self.delay_ms, self.delay_ms + self.stereo_offset_ms), self.feedback
        )
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, default_tail, sr
        )
        out_n = n + tail_n
        wet = np.zeros((2, out_n), dtype=np.float32)
        for ch, d in ((0, d_l), (1, d_r)):
            gain = 1.0
            tap = d
            while tap < out_n and gain > 1e-3:
                take = min(n, out_n - tap)
                wet[ch, tap : tap + take] += crushed[ch, :take] * gain
                tap += d
                gain *= self.feedback
        if not self.preserve_tail:
            wet = _apply_tail_fade(wet, sr)
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.96)
        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 20.0, 4000.0)
        self.lp_hz = _validate_finite("lp_hz", self.lp_hz, 400.0, 20000.0)
        self.drive = _validate_finite("drive", self.drive, 0.5, 10.0)
        self.spring_splash = _validate_finite(
            "spring_splash", self.spring_splash, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tape-saturated dub echo with optional spring splash to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        d = max(1, round(self.delay_ms * 0.001 * sr))
        default_tail = _feedback_tail_sec(self.delay_ms, self.feedback) + (
            1.4 if self.spring_splash > 0.0 else 0.0
        )
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, default_tail, sr
        )
        out_n = n + tail_n
        wet = np.zeros((2, out_n), dtype=np.float32)
        cur = dry.copy()
        drv = np.float32(self.drive)
        inv_norm = np.float32(1.0 / max(math.tanh(self.drive), 1e-4))
        tap = d
        k = 0
        while tap < out_n and (self.feedback**k) > 1e-3:
            cur = _one_pole_highpass(
                _one_pole_lowpass(cur, self.lp_hz, sr), self.hp_hz, sr
            )
            cur = oversampled_process(
                cur,
                lambda s: (np.tanh(s * drv) * inv_norm).astype(np.float32),
                oversample=self.oversample,
                sample_rate=sr,
                frames_first=True,
            )
            if self.ping_pong and (k % 2 == 1):
                cur = cur[::-1].copy()
            gain = float(self.feedback**k)
            take = min(n, out_n - tap)
            wet[:, tap : tap + take] += cur[:, :take] * gain
            tap += d
            k += 1
        if self.spring_splash > 0.0:
            splash = SpringTank(
                decay_s=1.4, drip=0.55, mix=self.spring_splash, preserve_tail=False
            ).process(AudioBuffer(wet))
            wet = splash.data
        if not self.preserve_tail:
            wet = _apply_tail_fade(wet, sr)
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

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
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply multi-head tape echo with wow/flutter to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        head_ratios = (1.0, 0.667, 0.333, 1.333)[: self.heads]
        default_tail = _feedback_tail_sec(
            self.delay_ms * max(head_ratios), self.feedback
        )
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, default_tail, sr
        )
        out_n = n + tail_n
        dry_ext = _pad_dry(dry, out_n)
        t = np.arange(out_n, dtype=np.float64) / float(sr)
        mod_ms = 2.8 * self.wow_depth * np.sin(
            2.0 * math.pi * 0.65 * t
        ) + 0.6 * self.flutter_depth * np.sin(2.0 * math.pi * 6.3 * t)
        sat = np.float32(self.saturation)
        inv_sat = np.float32(1.0 / max(math.tanh(self.saturation), 1e-4))
        wet = np.zeros((2, out_n), dtype=np.float32)
        for h_idx, ratio in enumerate(head_ratios):
            base_d = self.delay_ms * ratio * 0.001 * sr
            cur = dry_ext.copy()
            echo_idx = 1
            while echo_idx <= 64:
                gain = (self.feedback ** (echo_idx - 1)) / float(self.heads)
                if gain < 1e-3 or (base_d * echo_idx) >= out_n:
                    break
                cur = _one_pole_lowpass(cur, self.tone_hz, sr)
                cur = oversampled_process(
                    cur,
                    lambda s: (np.tanh(s * sat) * inv_sat).astype(np.float32),
                    oversample=self.oversample,
                    sample_rate=sr,
                    frames_first=True,
                )
                d_samp = np.maximum(
                    1.0, base_d * echo_idx + mod_ms * 0.001 * sr * (1.0 + 0.1 * h_idx)
                )
                wet += _fractional_delay_line(cur, d_samp) * gain
                echo_idx += 1
        if not self.preserve_tail:
            wet = _apply_tail_fade(wet, sr)
        return _blend(dry_ext, wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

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
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def _delay_band(
        self, band: np.ndarray, delay_ms: float, feedback: float, sr: int, out_n: int
    ) -> np.ndarray:
        n = band.shape[1]
        d = max(1, round(delay_ms * 0.001 * sr))
        out = np.zeros((2, out_n), dtype=np.float32)
        gain = 1.0
        tap = d
        while tap < out_n and gain > 1e-3:
            take = min(n, out_n - tap)
            out[:, tap : tap + take] += band[:, :take] * gain
            tap += d
            gain *= feedback
        return out

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-band independent stereo delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        default_tail = max(
            _feedback_tail_sec(self.low_delay_ms, self.low_feedback),
            _feedback_tail_sec(self.mid_delay_ms, self.mid_feedback),
            _feedback_tail_sec(self.high_delay_ms, self.high_feedback),
        )
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, default_tail, sr
        )
        out_n = n + tail_n
        low = _one_pole_lowpass(dry, self.low_crossover_hz, sr)
        rest = dry - low
        mid = _one_pole_lowpass(
            rest, max(self.high_crossover_hz, self.low_crossover_hz + 50.0), sr
        )
        high = rest - mid
        wet = (
            self._delay_band(low, self.low_delay_ms, self.low_feedback, sr, out_n)
            + self._delay_band(mid, self.mid_delay_ms, self.mid_feedback, sr, out_n)
            + self._delay_band(high, self.high_delay_ms, self.high_feedback, sr, out_n)
        )
        if not self.preserve_tail:
            wet = _apply_tail_fade(wet, sr)
        return _blend(_pad_dry(dry, out_n), wet, self.mix)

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
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.delay_l_ms = _validate_finite("delay_l_ms", self.delay_l_ms, 0.5, 2000.0)
        self.delay_r_ms = _validate_finite("delay_r_ms", self.delay_r_ms, 0.5, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.95)
        self.mod_rate_hz = _validate_finite("mod_rate_hz", self.mod_rate_hz, 0.01, 20.0)
        self.mod_depth_ms = _validate_finite(
            "mod_depth_ms", self.mod_depth_ms, 0.0, 50.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply smoothly modulated fractional-sample stereo delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        default_tail = _feedback_tail_sec(
            max(self.delay_l_ms, self.delay_r_ms), self.feedback
        )
        tail_n = _resolve_tail_samples(
            self.preserve_tail, self.tail_sec, default_tail, sr
        )
        out_n = n + tail_n
        dry_ext = _pad_dry(dry, out_n)
        t = np.arange(out_n, dtype=np.float64) / float(sr)
        mod_l = self.mod_depth_ms * np.sin(2.0 * math.pi * self.mod_rate_hz * t)
        mod_r = self.mod_depth_ms * np.cos(2.0 * math.pi * self.mod_rate_hz * t)
        wet = np.zeros((2, out_n), dtype=np.float32)
        for ch, base_ms, mod in (
            (0, self.delay_l_ms, mod_l),
            (1, self.delay_r_ms, mod_r),
        ):
            gain = 1.0
            k = 1
            while k <= 64 and gain >= 1e-3:
                if base_ms * k * 0.001 * sr >= out_n:
                    break
                d_samp = np.maximum(1.0, (base_ms * k + mod) * 0.001 * sr)
                wet[ch] += _fractional_delay_line(dry_ext[ch], d_samp) * gain
                gain *= self.feedback
                k += 1
        if not self.preserve_tail:
            wet = _apply_tail_fade(wet, sr)
        return _blend(dry_ext, wet, self.mix)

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
        from vibewhl.core.dsp import istft_stereo_f32, stft_stereo_f32

        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        out_len = max(1, round(n * self.stretch_ratio))
        spec, fft = stft_stereo_f32(dry, self.n_fft, self.hop_length)
        hop_a = min(self.hop_length, max(16, fft // 4))
        n_frames_in = spec.shape[1]
        n_frames_out = max(1, round(n_frames_in * self.stretch_ratio))
        omega = (
            2.0
            * math.pi
            * np.arange(fft // 2 + 1, dtype=np.float32)
            * hop_a
            / float(fft)
        )

        t_in = np.arange(n_frames_out, dtype=np.float64) / self.stretch_ratio
        i0 = np.minimum(n_frames_in - 1, np.floor(t_in).astype(np.intp))
        i1 = np.minimum(n_frames_in - 1, i0 + 1)
        frac = (t_in - i0).astype(np.float32)[np.newaxis, :, np.newaxis]

        mags = np.abs(spec)
        angles = np.angle(spec)
        out_mag = (np.float32(1.0) - frac) * mags[:, i0, :] + frac * mags[:, i1, :]
        dphi = angles[:, i1, :] - angles[:, i0, :] - omega[np.newaxis, np.newaxis, :]
        dphi = ((dphi + np.float32(math.pi)) % np.float32(2.0 * math.pi)) - np.float32(
            math.pi
        )
        phase_acc = angles[:, 0:1, :].astype(np.float64) + np.cumsum(
            (omega[np.newaxis, np.newaxis, :] + dphi).astype(np.float64), axis=1
        )
        phase_f32 = phase_acc.astype(np.float32)
        out_spec = (out_mag * (np.cos(phase_f32) + 1j * np.sin(phase_f32))).astype(
            np.complex64
        )
        cropped = istft_stereo_f32(out_spec, out_len, fft, hop_a)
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
    preserve_tail: bool = False
    tail_sec: float | None = None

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
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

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
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
        ).process(AudioBuffer(chorused.astype(np.float32)))
        return _blend(_pad_dry(dry, verb.num_samples), verb.data, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
