"""Downspout Reverbs, Delays, Spatial, Resonators & Time FX (17 MIT-licensed processors).

Pure-Python/NumPy/SciPy implementations ported from ``danja/downspout`` (v1.0.5,
MIT License — compatible with GPL-3.0-or-later). All processors operate
deterministically on canonical ``(2, N)`` float32 ``AudioBuffer`` objects at
48 kHz, use strictly lazy ``scipy`` imports, expose validated
``parameter_specs()``, and are callable both standalone (``fx(buf)`` /
``fx.process(buf)``) and inside ``FXChain.add_stage``.

Processors:
1. ``AmboFX`` (``ambo``) — ambient stereo/spatial processor
2. ``BoxFX`` (``box``) — resonant chamber / small-box spatializer
3. ``ChoraleFX`` (``chorale``) — rich multi-voice chorus/ensemble
4. ``FrescoFX`` (``fresco``) — bright diffuse hall / fresco reverb
5. ``HeavyverbFX`` (``heavyverb``) — dense long-tail FDN reverb
6. ``LightverbFX`` (``lightverb``) — lightweight airy early-reflection/plate reverb
7. ``LoopdelayFX`` (``loopdelay``) — feedback stereo loop delay with tape/filter feedback path
8. ``OrbitFX`` (``orbit``) — rotating stereo panner / binaural orbit modulation
9. ``OrchidFX`` (``orchid``) — blooming harmonic shimmer/mod reverb
10. ``ResonanceGardenFX`` (``resonance-garden``) — tuned modal resonator bank / sympathetic garden
11. ``RiftFX`` (``rift``) — granular/pitch-shifted stereo rift delay
12. ``SpenseFX`` (``spense``) — spatial widening / suspense diffuser
13. ``SpindownFX`` (``spindown``) — turntable/tape motor spindown & brake effect
14. ``SplayFX`` (``splay``) — Haas/phase/frequency-band stereo splay widener
15. ``TrioFX`` (``trio``) — 3-tap stereo delay / chorus trio
16. ``WhirligigFX`` (``whirligig``) — Leslie/rotary Doppler whirligig
17. ``DamianoFX`` (``damiano``) — expressive stereo spatial/delay processor
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "AmboFX",
    "BoxFX",
    "ChoraleFX",
    "DamianoFX",
    "FrescoFX",
    "HeavyverbFX",
    "LightverbFX",
    "LoopdelayFX",
    "OrbitFX",
    "OrchidFX",
    "ResonanceGardenFX",
    "RiftFX",
    "SpenseFX",
    "SpindownFX",
    "SplayFX",
    "TrioFX",
    "WhirligigFX",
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


def _validate_int(name: str, value: int, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ParameterValidationError(
            f"{name} must be an integer, got {value!r}",
            code="invalid_fx_parameter",
        )
    iv = int(value)
    if iv < lo or iv > hi:
        raise ParameterValidationError(
            f"{name} must be in [{lo}, {hi}], got {iv}",
            code="invalid_fx_parameter",
        )
    return iv


def _sanitize_stereo(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _blend(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    return AudioBuffer(_sanitize_stereo((1.0 - m) * dry + m * wet))


def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(cutoff_hz, 20.0, 0.45 * sr))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    b = np.array([1.0 - a], dtype=np.float64)
    a_coef = np.array([1.0, -a], dtype=np.float64)
    return lfilter(b, a_coef, x.astype(np.float64), axis=-1).astype(np.float32)


def _one_pole_highpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return (x - _one_pole_lowpass(x, cutoff_hz, sr)).astype(np.float32)


def _biquad_bandpass(x: np.ndarray, freq_hz: float, q: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.2, 60.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    b = np.array([alpha, 0.0, -alpha], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha], dtype=np.float64)
    return lfilter(b / a[0], a / a[0], x.astype(np.float64), axis=-1).astype(np.float32)


def _convolve_stereo_ir(
    dry: np.ndarray, ir: np.ndarray, *, out_len: int | None = None
) -> np.ndarray:
    from scipy.signal import fftconvolve

    n = dry.shape[1]
    target_len = n if out_len is None else int(out_len)
    out = np.zeros((2, target_len), dtype=np.float32)
    for ch in range(2):
        conv = fftconvolve(
            dry[ch].astype(np.float64), ir[ch].astype(np.float64), mode="full"
        )
        copy_n = min(target_len, conv.shape[0])
        out[ch, :copy_n] = conv[:copy_n].astype(np.float32)
    return out


def _fractional_delay_1d(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    idx = np.arange(n, dtype=np.float64) - delay_samples
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    c0 = np.clip(i0, 0, max(0, n - 1))
    c1 = np.clip(i0 + 1, 0, max(0, n - 1))
    y0 = np.where(valid0, x[c0], 0.0)
    y1 = np.where(valid1, x[c1], 0.0)
    return ((1.0 - frac) * y0 + frac * y1).astype(np.float32)


def _allpass_1d(x: np.ndarray, delay_samples: int, gain: float) -> np.ndarray:
    from vibewhl.core.dsp import schroeder_allpass_1d

    return schroeder_allpass_1d(x, delay_samples, gain)


def _pitch_shift_granular(
    x: np.ndarray, semitones: float, grain_size: int = 1024
) -> np.ndarray:
    """Deterministic time-preserving granular pitch shift on ``(2, N)`` or ``(N,)``."""
    n = x.shape[-1]
    if n < 16 or abs(semitones) < 1e-4:
        return x.astype(np.float32, copy=True)
    ratio = 2.0 ** (float(semitones) / 12.0)
    grain = min(int(grain_size), max(128, 1 << int(math.log2(max(128, n // 2)))))
    hop = max(32, grain // 4)
    win = np.hanning(grain).astype(np.float64)
    is_1d = x.ndim == 1
    arr = x[np.newaxis, :] if is_1d else x
    out = np.zeros_like(arr, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        end = min(n, pos + grain)
        length = end - pos
        src = np.clip(
            pos + np.arange(length, dtype=np.float64) * ratio, 0.0, float(n - 1)
        )
        i0 = np.floor(src).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        f = src - i0
        w = win[:length]
        for ch in range(arr.shape[0]):
            seg = (1.0 - f) * arr[ch, i0] + f * arr[ch, i1]
            out[ch, pos:end] += seg * w
        norm[pos:end] += w
        pos += hop
    norm = np.maximum(norm, 1e-6)
    res = (out / norm[np.newaxis, :]).astype(np.float32)
    return res[0] if is_1d else res


# ---------------------------------------------------------------------- 1. AmboFX


@dataclass
class AmboFX:
    """Ambient stereo/spatial processor (``danja/downspout`` ``ambo``, MIT)."""

    space: float = 0.65
    decay_s: float = 3.5
    damping_hz: float = 5200.0
    width: float = 1.25
    mix: float = 0.45
    seed: int = 501
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.space = _validate_finite("space", self.space, 0.0, 1.0)
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 20.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 300.0, 20000.0
        )
        self.width = _validate_finite("width", self.width, 0.0, 2.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "space": {"min": 0.0, "max": 1.0, "default": 0.65},
            "decay_s": {"min": 0.2, "max": 20.0, "default": 3.5, "unit": "s"},
            "damping_hz": {
                "min": 300.0,
                "max": 20000.0,
                "default": 5200.0,
                "unit": "Hz",
            },
            "width": {"min": 0.0, "max": 2.0, "default": 1.25},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.45},
            "seed": {"min": 0, "max": 999999, "default": 501},
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply lush ambient spatial reflections and diffuse tail to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = min(int((0.4 + self.decay_s * (0.4 + 0.6 * self.space)) * sr), 3 * sr)
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=max(0, ir_len - 1),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=False,
            sample_rate=sr,
        )
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-t / max(0.015, 0.08 * self.space))) * np.exp(
            -6.907755 * t / max(0.2, self.decay_s)
        )
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        # Add structured early ambient taps
        for k, ms in enumerate((11.0, 19.0, 29.0, 43.0, 61.0)):
            idx = round(ms * (0.5 + self.space) * 0.001 * sr)
            if idx < ir_len:
                ir[k % 2, idx] += 0.45 * (0.8**k)
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.damping_hz, sr)
        ir_f = _one_pole_highpass(ir_f, 90.0, sr)
        norm = float(np.sqrt(np.mean(ir_f**2) * ir_len)) + 1e-6
        ir_f = (ir_f / norm).astype(np.float32)
        wet = _convolve_stereo_ir(dry, ir_f, out_len=out_len)
        # M/S width shaping
        mid = 0.5 * (wet[0] + wet[1])
        side = 0.5 * (wet[0] - wet[1]) * float(self.width)
        wet = np.vstack([mid + side, mid - side]).astype(np.float32)
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(pad_dry_to_length(dry, out_len), wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 2. BoxFX


@dataclass
class BoxFX:
    """Resonant chamber / small-box spatializer (``danja/downspout`` ``box``, MIT)."""

    size: float = 0.45
    resonance: float = 0.55
    damping_hz: float = 3800.0
    mix: float = 0.5
    seed: int = 502

    def __post_init__(self) -> None:
        self.size = _validate_finite("size", self.size, 0.05, 1.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.0, 0.95)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 300.0, 18000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "size": {"min": 0.05, "max": 1.0, "default": 0.45},
            "resonance": {"min": 0.0, "max": 0.95, "default": 0.55},
            "damping_hz": {
                "min": 300.0,
                "max": 18000.0,
                "default": 3800.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.5},
            "seed": {"min": 0, "max": 999999, "default": 502},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply shoebox modal resonance and tight chamber reflections."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        # Shoebox dimensions in meters (small box ~0.3m to 2.5m)
        scale = 0.25 + 2.25 * self.size
        dims = (scale * 1.0, scale * 0.78, scale * 0.61)
        c = 343.0
        # Fundamental + second axial modes
        mode_freqs = [c / (2.0 * d) for d in dims] + [c / d for d in dims]
        q = 2.0 + 18.0 * self.resonance
        wet = np.zeros_like(dry, dtype=np.float32)
        for i, mf in enumerate(mode_freqs):
            if mf < 0.42 * sr:
                band = _biquad_bandpass(dry, mf, q, sr)
                pan_l = 0.65 if i % 2 == 0 else 0.35
                wet[0] += band[0] * pan_l
                wet[1] += band[1] * (1.0 - pan_l)
        wet *= 0.45
        # Short dense chamber diffusion via allpass
        d_l = max(13, round((3.0 + 14.0 * self.size) * 0.001 * sr))
        d_r = max(17, round((3.7 + 16.5 * self.size) * 0.001 * sr))
        wet[0] = _allpass_1d(wet[0], d_l, 0.55 * (0.4 + self.resonance))
        wet[1] = _allpass_1d(wet[1], d_r, 0.55 * (0.4 + self.resonance))
        wet = _one_pole_lowpass(wet, self.damping_hz, sr)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 3. ChoraleFX


@dataclass
class ChoraleFX:
    """Rich multi-voice chorus/ensemble (``danja/downspout`` ``chorale``, MIT)."""

    voices: int = 4
    rate_hz: float = 0.65
    depth_ms: float = 4.5
    spread: float = 0.85
    tone_hz: float = 9500.0
    mix: float = 0.5

    def __post_init__(self) -> None:
        self.voices = _validate_int("voices", self.voices, 2, 8)
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 8.0)
        self.depth_ms = _validate_finite("depth_ms", self.depth_ms, 0.2, 20.0)
        self.spread = _validate_finite("spread", self.spread, 0.0, 1.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 500.0, 20000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "voices": {"min": 2, "max": 8, "default": 4},
            "rate_hz": {"min": 0.05, "max": 8.0, "default": 0.65, "unit": "Hz"},
            "depth_ms": {"min": 0.2, "max": 20.0, "default": 4.5, "unit": "ms"},
            "spread": {"min": 0.0, "max": 1.0, "default": 0.85},
            "tone_hz": {"min": 500.0, "max": 20000.0, "default": 9500.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.5},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply lush multi-voice stereo chorus ensemble to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_ms = 6.0
        wet = np.zeros_like(dry, dtype=np.float64)
        for v in range(self.voices):
            phase = 2.0 * math.pi * v / float(self.voices)
            rate_v = self.rate_hz * (0.85 + 0.3 * (v / max(1, self.voices - 1)))
            delay_samps = (
                (
                    base_ms
                    + v * 1.3
                    + self.depth_ms
                    * (0.5 + 0.5 * np.sin(2.0 * math.pi * rate_v * t + phase))
                )
                * 0.001
                * sr
            )
            pan = (2.0 * v / max(1, self.voices - 1) - 1.0) * self.spread
            gl = math.cos((pan + 1.0) * math.pi * 0.25)
            gr = math.sin((pan + 1.0) * math.pi * 0.25)
            src = dry[v % 2]
            del_v = _fractional_delay_1d(src, delay_samps)
            wet[0] += del_v * gl
            wet[1] += del_v * gr
        wet /= math.sqrt(float(self.voices))
        wet_f = _one_pole_lowpass(wet.astype(np.float32), self.tone_hz, sr)
        return _blend(dry, wet_f, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 4. FrescoFX


@dataclass
class FrescoFX:
    """Bright diffuse hall / fresco reverb (``danja/downspout`` ``fresco``, MIT)."""

    decay_s: float = 2.6
    brightness: float = 0.72
    predelay_ms: float = 16.0
    diffusion: float = 0.75
    mix: float = 0.42
    seed: int = 504
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.2, 16.0)
        self.brightness = _validate_finite("brightness", self.brightness, 0.0, 1.0)
        self.predelay_ms = _validate_finite("predelay_ms", self.predelay_ms, 0.0, 200.0)
        self.diffusion = _validate_finite("diffusion", self.diffusion, 0.0, 0.95)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "decay_s": {"min": 0.2, "max": 16.0, "default": 2.6, "unit": "s"},
            "brightness": {"min": 0.0, "max": 1.0, "default": 0.72},
            "predelay_ms": {"min": 0.0, "max": 200.0, "default": 16.0, "unit": "ms"},
            "diffusion": {"min": 0.0, "max": 0.95, "default": 0.75},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.42},
            "seed": {"min": 0, "max": 999999, "default": 504},
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply bright diffuse hall fresco reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = min(int(self.decay_s * sr), 3 * sr)
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=max(0, ir_len - 1),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=False,
            sample_rate=sr,
        )
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-6.907755 * t / self.decay_s)
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        lp_hz = 2500.0 + 15500.0 * self.brightness
        ir_f = _one_pole_lowpass(ir.astype(np.float32), lp_hz, sr)
        # Bright air shelf emphasis
        air = _one_pole_highpass(ir_f, 3200.0, sr)
        ir_f = ir_f + (0.45 * self.brightness) * air
        pd = round(self.predelay_ms * 0.001 * sr)
        if 0 < pd < ir_len:
            ir_f = np.concatenate(
                [np.zeros((2, pd), dtype=np.float32), ir_f[:, :-pd]], axis=1
            )
        norm = float(np.sqrt(np.mean(ir_f**2) * ir_len)) + 1e-6
        ir_f = (ir_f / norm).astype(np.float32)
        wet = _convolve_stereo_ir(dry, ir_f, out_len=out_len)
        if self.diffusion > 0.05:
            wet[0] = _allpass_1d(wet[0], 149, 0.5 * self.diffusion)
            wet[1] = _allpass_1d(wet[1], 193, 0.5 * self.diffusion)
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(pad_dry_to_length(dry, out_len), wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 5. HeavyverbFX


@dataclass
class HeavyverbFX:
    """Dense long-tail FDN reverb (``danja/downspout`` ``heavyverb``, MIT)."""

    decay_s: float = 6.5
    density: float = 0.85
    damping_hz: float = 4200.0
    mod_depth: float = 0.25
    mix: float = 0.5
    seed: int = 505
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.5, 30.0)
        self.density = _validate_finite("density", self.density, 0.1, 1.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 300.0, 18000.0
        )
        self.mod_depth = _validate_finite("mod_depth", self.mod_depth, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "decay_s": {"min": 0.5, "max": 30.0, "default": 6.5, "unit": "s"},
            "density": {"min": 0.1, "max": 1.0, "default": 0.85},
            "damping_hz": {
                "min": 300.0,
                "max": 18000.0,
                "default": 4200.0,
                "unit": "Hz",
            },
            "mod_depth": {"min": 0.0, "max": 1.0, "default": 0.25},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.5},
            "seed": {"min": 0, "max": 999999, "default": 505},
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dense 4-channel Hadamard FDN + diffused long-tail reverb."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = min(int(self.decay_s * sr), 4 * sr)
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=max(0, ir_len - 1),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=False,
            sample_rate=sr,
        )
        # Input allpass diffusion cascade
        diff = np.empty_like(dry)
        diff[0] = _allpass_1d(
            _allpass_1d(dry[0], 113, 0.65 * self.density), 337, 0.6 * self.density
        )
        diff[1] = _allpass_1d(
            _allpass_1d(dry[1], 131, 0.65 * self.density), 379, 0.6 * self.density
        )
        # Synthesize dense Hadamard-coupled FDN impulse response
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-6.907755 * t / self.decay_s)
        # 4-line orthogonal Hadamard mixing of prime-offset noise clouds
        lines = rng.standard_normal((4, ir_len)) * env[np.newaxis, :]
        h = 0.5 * np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=np.float64,
        )
        mixed = h @ lines
        ir = np.vstack([mixed[0] + mixed[2], mixed[1] + mixed[3]]).astype(np.float32)
        ir = _one_pole_lowpass(ir, self.damping_hz, sr)
        ir = _one_pole_highpass(ir, 65.0, sr)
        norm = float(np.sqrt(np.mean(ir**2) * ir_len)) + 1e-6
        ir = (ir / norm).astype(np.float32)
        wet = _convolve_stereo_ir(diff, ir, out_len=out_len)
        if self.mod_depth > 0.0:
            tn = np.arange(out_len, dtype=np.float64) / float(sr)
            dl = 6.0 + 12.0 * self.mod_depth * (
                0.5 + 0.5 * np.sin(2.0 * math.pi * 0.37 * tn)
            )
            dr = 7.0 + 12.0 * self.mod_depth * (
                0.5 + 0.5 * np.cos(2.0 * math.pi * 0.43 * tn)
            )
            wet = np.vstack(
                [_fractional_delay_1d(wet[0], dl), _fractional_delay_1d(wet[1], dr)]
            )
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(pad_dry_to_length(dry, out_len), wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 6. LightverbFX


@dataclass
class LightverbFX:
    """Lightweight airy early-reflection/plate reverb (``danja/downspout`` ``lightverb``, MIT)."""

    decay_s: float = 1.4
    air_hz: float = 12000.0
    hp_hz: float = 180.0
    mix: float = 0.35
    seed: int = 506
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.1, 8.0)
        self.air_hz = _validate_finite("air_hz", self.air_hz, 1000.0, 20000.0)
        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 20.0, 2000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "decay_s": {"min": 0.1, "max": 8.0, "default": 1.4, "unit": "s"},
            "air_hz": {"min": 1000.0, "max": 20000.0, "default": 12000.0, "unit": "Hz"},
            "hp_hz": {"min": 20.0, "max": 2000.0, "default": 180.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.35},
            "seed": {"min": 0, "max": 999999, "default": 506},
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply crisp lightweight plate/early-reflection reverb."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = min(int(self.decay_s * sr), 2 * sr)
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=max(0, ir_len - 1),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=False,
            sample_rate=sr,
        )
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-6.907755 * t / self.decay_s)
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        ir_f = _one_pole_lowpass(ir.astype(np.float32), self.air_hz, sr)
        ir_f = _one_pole_highpass(ir_f, self.hp_hz, sr)
        norm = float(np.sqrt(np.mean(ir_f**2) * ir_len)) + 1e-6
        ir_f = (ir_f / norm).astype(np.float32)
        wet = _convolve_stereo_ir(dry, ir_f, out_len=out_len)
        wet[0] = _allpass_1d(wet[0], 89, 0.48)
        wet[1] = _allpass_1d(wet[1], 107, 0.48)
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(pad_dry_to_length(dry, out_len), wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 7. LoopdelayFX


@dataclass
class LoopdelayFX:
    """Feedback stereo loop delay with tape/filter feedback path (``danja/downspout`` ``loopdelay``, MIT)."""

    delay_l_ms: float = 240.0
    delay_r_ms: float = 360.0
    feedback: float = 0.55
    cross_feedback: float = 0.25
    lp_hz: float = 4800.0
    hp_hz: float = 120.0
    drive: float = 1.4
    mix: float = 0.4
    oversample: int = 4
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.delay_l_ms = _validate_finite("delay_l_ms", self.delay_l_ms, 5.0, 2000.0)
        self.delay_r_ms = _validate_finite("delay_r_ms", self.delay_r_ms, 5.0, 2000.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.95)
        self.cross_feedback = _validate_finite(
            "cross_feedback", self.cross_feedback, 0.0, 0.9
        )
        self.lp_hz = _validate_finite("lp_hz", self.lp_hz, 300.0, 20000.0)
        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 20.0, 2000.0)
        self.drive = _validate_finite("drive", self.drive, 0.5, 8.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "delay_l_ms": {"min": 5.0, "max": 2000.0, "default": 240.0, "unit": "ms"},
            "delay_r_ms": {"min": 5.0, "max": 2000.0, "default": 360.0, "unit": "ms"},
            "feedback": {"min": 0.0, "max": 0.95, "default": 0.55},
            "cross_feedback": {"min": 0.0, "max": 0.9, "default": 0.25},
            "lp_hz": {"min": 300.0, "max": 20000.0, "default": 4800.0, "unit": "Hz"},
            "hp_hz": {"min": 20.0, "max": 2000.0, "default": 120.0, "unit": "Hz"},
            "drive": {"min": 0.5, "max": 8.0, "default": 1.4},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.4},
            "oversample": {
                "choices": [1, 2, 4, 8],
                "default": 4,
                "value_type": "int",
                "scale": "discrete",
            },
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply stereo tape-filtered feedback loop delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            estimate_delay_tail_sec,
            oversampled_process,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        dl = max(1, round(self.delay_l_ms * 0.001 * sr))
        dr = max(1, round(self.delay_r_ms * 0.001 * sr))
        fb_scale = min(0.95, self.feedback + 0.5 * self.cross_feedback)
        nat_tail_s = estimate_delay_tail_sec(
            max(self.delay_l_ms, self.delay_r_ms) * 0.001, fb_scale, max_sec=16.0
        )
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=round(nat_tail_s * sr),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=True,
            sample_rate=sr,
        )
        dry_ext = pad_dry_to_length(dry, out_len)
        wet = np.zeros((2, out_len), dtype=np.float32)
        tap = dry_ext.copy()
        max_echoes = min(24, max(1, int(out_len / max(1, min(dl, dr))) + 1))
        for k in range(1, max_echoes + 1):
            shifted = np.zeros_like(tap)
            if dl < out_len:
                shifted[0, dl:] = tap[0, :-dl]
            if dr < out_len:
                shifted[1, dr:] = tap[1, :-dr]
            # Cross-feedback coupling + tape filter (saturation applied once oversampled outside loop)
            coupled = np.vstack(
                [
                    (1.0 - self.cross_feedback) * shifted[0]
                    + self.cross_feedback * shifted[1],
                    (1.0 - self.cross_feedback) * shifted[1]
                    + self.cross_feedback * shifted[0],
                ]
            ).astype(np.float32)
            filtered = _one_pole_highpass(
                _one_pole_lowpass(coupled, self.lp_hz, sr), self.hp_hz, sr
            )
            tap = filtered * float(self.feedback)
            wet += tap
            if float(np.max(np.abs(tap))) < 1e-4 or (fb_scale**k) < 1e-3:
                break
        drive32 = np.float32(self.drive)
        inv_norm = np.float32(1.0 / max(1.0, self.drive * 0.7))
        wet = oversampled_process(
            wet,
            lambda up: np.tanh(up * drive32) * inv_norm,
            oversample=self.oversample,
            sample_rate=sr,
        )
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(dry_ext, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 8. OrbitFX


@dataclass
class OrbitFX:
    """Rotating stereo panner / binaural orbit modulation (``danja/downspout`` ``orbit``, MIT)."""

    rate_hz: float = 0.5
    depth: float = 0.85
    itd_ms: float = 0.6
    phase_deg: float = 0.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.02, 16.0)
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.itd_ms = _validate_finite("itd_ms", self.itd_ms, 0.0, 2.0)
        self.phase_deg = _validate_finite("phase_deg", self.phase_deg, -360.0, 360.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "rate_hz": {"min": 0.02, "max": 16.0, "default": 0.5, "unit": "Hz"},
            "depth": {"min": 0.0, "max": 1.0, "default": 0.85},
            "itd_ms": {"min": 0.0, "max": 2.0, "default": 0.6, "unit": "ms"},
            "phase_deg": {"min": -360.0, "max": 360.0, "default": 0.0, "unit": "deg"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Rotate stereo image around the listener with ITD and head-shadow cues."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        az = 2.0 * math.pi * self.rate_hz * t + math.radians(self.phase_deg)
        pan = self.depth * np.sin(az)  # -1 (left) to +1 (right)
        rear = 0.5 * (1.0 - np.cos(az)) * self.depth  # 0 (front) to 1 (back)
        itd_samps = self.itd_ms * 0.001 * sr
        dl = np.maximum(0.0, pan) * itd_samps
        dr = np.maximum(0.0, -pan) * itd_samps
        mono = 0.5 * (dry[0] + dry[1])
        dark = _one_pole_lowpass(mono[np.newaxis, :], 2600.0, sr)[0]
        shaded = ((1.0 - 0.35 * rear) * mono + (0.35 * rear) * dark).astype(np.float32)
        del_l = _fractional_delay_1d(shaded, dl)
        del_r = _fractional_delay_1d(shaded, dr)
        angle = (pan + 1.0) * (math.pi * 0.25)
        wet = np.vstack(
            [
                del_l * np.cos(angle) * math.sqrt(2.0),
                del_r * np.sin(angle) * math.sqrt(2.0),
            ]
        ).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 9. OrchidFX


@dataclass
class OrchidFX:
    """Blooming harmonic shimmer/mod reverb (``danja/downspout`` ``orchid``, MIT)."""

    decay_s: float = 4.2
    bloom_s: float = 0.45
    shimmer: float = 0.45
    pitch_semitones: float = 12.0
    mix: float = 0.48
    seed: int = 509
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.decay_s = _validate_finite("decay_s", self.decay_s, 0.3, 20.0)
        self.bloom_s = _validate_finite("bloom_s", self.bloom_s, 0.02, 4.0)
        self.shimmer = _validate_finite("shimmer", self.shimmer, 0.0, 1.0)
        self.pitch_semitones = _validate_finite(
            "pitch_semitones", self.pitch_semitones, -12.0, 24.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "decay_s": {"min": 0.3, "max": 20.0, "default": 4.2, "unit": "s"},
            "bloom_s": {"min": 0.02, "max": 4.0, "default": 0.45, "unit": "s"},
            "shimmer": {"min": 0.0, "max": 1.0, "default": 0.45},
            "pitch_semitones": {
                "min": -12.0,
                "max": 24.0,
                "default": 12.0,
                "unit": "st",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.48},
            "seed": {"min": 0, "max": 999999, "default": 509},
            "preserve_tail": {
                "default": False,
                "value_type": "bool",
                "scale": "discrete",
            },
            "tail_sec": {
                "min": 0.0,
                "max": 16.0,
                "default": None,
                "unit": "s",
                "value_type": "float",
                "scale": "linear",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply slow-blooming harmonic shimmer reverb to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import (
            apply_tail_fade_out,
            pad_dry_to_length,
            resolve_tail_samples,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        ir_len = min(int(self.decay_s * sr), 3 * sr)
        out_len, apply_fade = resolve_tail_samples(
            n,
            natural_tail_samples=max(0, ir_len - 1),
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=False,
            sample_rate=sr,
        )
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = (1.0 - np.exp(-t / self.bloom_s)) * np.exp(-6.907755 * t / self.decay_s)
        ir = rng.standard_normal((2, ir_len)) * env[np.newaxis, :]
        ir_f = _one_pole_lowpass(ir.astype(np.float32), 7500.0, sr)
        norm = float(np.sqrt(np.mean(ir_f**2) * ir_len)) + 1e-6
        ir_f = (ir_f / norm).astype(np.float32)
        base_wet = _convolve_stereo_ir(dry, ir_f, out_len=out_len)
        if self.shimmer > 0.0:
            pitched = _pitch_shift_granular(base_wet, self.pitch_semitones)
            wet = (
                (1.0 - 0.5 * self.shimmer) * base_wet + (0.65 * self.shimmer) * pitched
            ).astype(np.float32)
        else:
            wet = base_wet
        if apply_fade:
            wet = apply_tail_fade_out(wet, sample_rate=sr)
        return _blend(pad_dry_to_length(dry, out_len), wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 10. ResonanceGardenFX


@dataclass
class ResonanceGardenFX:
    """Tuned modal resonator bank / sympathetic garden (``danja/downspout`` ``resonance-garden``, MIT)."""

    root_hz: float = 220.0
    resonance: float = 0.72
    spread: float = 0.8
    brightness: float = 0.6
    mix: float = 0.5

    def __post_init__(self) -> None:
        self.root_hz = _validate_finite("root_hz", self.root_hz, 40.0, 2000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.05, 0.98)
        self.spread = _validate_finite("spread", self.spread, 0.0, 1.0)
        self.brightness = _validate_finite("brightness", self.brightness, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "root_hz": {"min": 40.0, "max": 2000.0, "default": 220.0, "unit": "Hz"},
            "resonance": {"min": 0.05, "max": 0.98, "default": 0.72},
            "spread": {"min": 0.0, "max": 1.0, "default": 0.8},
            "brightness": {"min": 0.0, "max": 1.0, "default": 0.6},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.5},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Excite a tuned sympathetic bank of 8 harmonic/pentatonic resonators."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        ratios = (1.0, 1.125, 1.25, 1.5, 1.875, 2.0, 2.5, 3.0)
        q = 4.0 + 36.0 * self.resonance
        wet = np.zeros_like(dry, dtype=np.float64)
        for idx, ratio in enumerate(ratios):
            f = self.root_hz * ratio
            if f >= 0.45 * sr:
                continue
            tilt = (0.4 + 0.6 * self.brightness) ** (idx * 0.35)
            band = _biquad_bandpass(dry, f, q, sr)
            pan = (2.0 * idx / max(1, len(ratios) - 1) - 1.0) * self.spread
            gl = math.cos((pan + 1.0) * math.pi * 0.25)
            gr = math.sin((pan + 1.0) * math.pi * 0.25)
            mono_b = 0.5 * (band[0] + band[1])
            wet[0] += mono_b * gl * tilt
            wet[1] += mono_b * gr * tilt
        wet *= 0.65
        return _blend(dry, wet.astype(np.float32), self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 11. RiftFX


@dataclass
class RiftFX:
    """Granular/pitch-shifted stereo rift delay (``danja/downspout`` ``rift``, MIT)."""

    delay_ms: float = 180.0
    pitch_l_st: float = -5.0
    pitch_r_st: float = 7.0
    feedback: float = 0.45
    grain_size: int = 1024
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 1500.0)
        self.pitch_l_st = _validate_finite("pitch_l_st", self.pitch_l_st, -24.0, 24.0)
        self.pitch_r_st = _validate_finite("pitch_r_st", self.pitch_r_st, -24.0, 24.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.9)
        self.grain_size = _validate_int("grain_size", self.grain_size, 256, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "delay_ms": {"min": 10.0, "max": 1500.0, "default": 180.0, "unit": "ms"},
            "pitch_l_st": {"min": -24.0, "max": 24.0, "default": -5.0, "unit": "st"},
            "pitch_r_st": {"min": -24.0, "max": 24.0, "default": 7.0, "unit": "st"},
            "feedback": {"min": 0.0, "max": 0.9, "default": 0.45},
            "grain_size": {"min": 256, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.45},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply split-pitch granular stereo rift delay to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        d = max(1, round(self.delay_ms * 0.001 * sr))
        pl = _pitch_shift_granular(dry[0], self.pitch_l_st, self.grain_size)
        pr = _pitch_shift_granular(dry[1], self.pitch_r_st, self.grain_size)
        tap = np.vstack([pl, pr]).astype(np.float32)
        wet = np.zeros_like(dry, dtype=np.float32)
        gain = 1.0
        for step in range(1, 7):
            offset = d * step
            if offset >= n or gain < 1e-3:
                break
            wet[:, offset:] += tap[:, :-offset] * gain
            gain *= self.feedback
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 12. SpenseFX


@dataclass
class SpenseFX:
    """Spatial widening / suspense diffuser (``danja/downspout`` ``spense``, MIT)."""

    width: float = 1.35
    diffusion: float = 0.65
    mono_below_hz: float = 140.0
    mix: float = 0.75

    def __post_init__(self) -> None:
        self.width = _validate_finite("width", self.width, 0.0, 2.5)
        self.diffusion = _validate_finite("diffusion", self.diffusion, 0.0, 0.95)
        self.mono_below_hz = _validate_finite(
            "mono_below_hz", self.mono_below_hz, 20.0, 600.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "width": {"min": 0.0, "max": 2.5, "default": 1.35},
            "diffusion": {"min": 0.0, "max": 0.95, "default": 0.65},
            "mono_below_hz": {
                "min": 20.0,
                "max": 600.0,
                "default": 140.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply stereo allpass phase-decorrelation diffusion and bass-safe widening."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(dry, self.mono_below_hz, sr)
        high = dry - low
        low_mono = 0.5 * (low[0] + low[1])
        g = 0.6 * self.diffusion
        hl = _allpass_1d(_allpass_1d(high[0], 53, g), 137, g * 0.85)
        hr = _allpass_1d(_allpass_1d(high[1], 71, -g), 173, -g * 0.85)
        mid = 0.5 * (hl + hr)
        side = 0.5 * (hl - hr) * self.width
        wet = np.vstack([low_mono + mid + side, low_mono + mid - side]).astype(
            np.float32
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 13. SpindownFX


@dataclass
class SpindownFX:
    """Turntable/tape motor spindown & brake effect (``danja/downspout`` ``spindown``, MIT)."""

    start_frac: float = 0.0
    curve: float = 2.0
    min_speed: float = 0.05
    fade_out: float = 0.25
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.start_frac = _validate_finite("start_frac", self.start_frac, 0.0, 0.95)
        self.curve = _validate_finite("curve", self.curve, 0.25, 6.0)
        self.min_speed = _validate_finite("min_speed", self.min_speed, 0.0, 0.8)
        self.fade_out = _validate_finite("fade_out", self.fade_out, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "start_frac": {"min": 0.0, "max": 0.95, "default": 0.0},
            "curve": {"min": 0.25, "max": 6.0, "default": 2.0},
            "min_speed": {"min": 0.0, "max": 0.8, "default": 0.05},
            "fade_out": {"min": 0.0, "max": 1.0, "default": 0.25},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply turntable motor spindown deceleration to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        start = round(self.start_frac * n)
        wet = dry.copy()
        rem = n - start
        if rem > 1:
            u = np.linspace(0.0, 1.0, rem, dtype=np.float64)
            speed = self.min_speed + (1.0 - self.min_speed) * ((1.0 - u) ** self.curve)
            pos = start + np.cumsum(speed) - speed[0]
            pos = np.clip(pos, 0.0, float(n - 1))
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, n - 1)
            frac = pos - i0
            env = np.ones(rem, dtype=np.float64)
            if self.fade_out > 0.0:
                fade_len = max(1, round(self.fade_out * rem))
                env[-fade_len:] = np.linspace(1.0, 0.0, fade_len, dtype=np.float64)
            for ch in range(2):
                seg = (1.0 - frac) * dry[ch, i0] + frac * dry[ch, i1]
                wet[ch, start:] = (seg * env).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 14. SplayFX


@dataclass
class SplayFX:
    """Haas/phase/frequency-band stereo splay widener (``danja/downspout`` ``splay``, MIT)."""

    splay: float = 0.7
    haas_ms: float = 8.5
    low_crossover_hz: float = 180.0
    high_crossover_hz: float = 2800.0
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.splay = _validate_finite("splay", self.splay, 0.0, 1.5)
        self.haas_ms = _validate_finite("haas_ms", self.haas_ms, 0.0, 35.0)
        self.low_crossover_hz = _validate_finite(
            "low_crossover_hz", self.low_crossover_hz, 40.0, 1000.0
        )
        self.high_crossover_hz = _validate_finite(
            "high_crossover_hz", self.high_crossover_hz, 800.0, 12000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "splay": {"min": 0.0, "max": 1.5, "default": 0.7},
            "haas_ms": {"min": 0.0, "max": 35.0, "default": 8.5, "unit": "ms"},
            "low_crossover_hz": {
                "min": 40.0,
                "max": 1000.0,
                "default": 180.0,
                "unit": "Hz",
            },
            "high_crossover_hz": {
                "min": 800.0,
                "max": 12000.0,
                "default": 2800.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-band Haas and phase-rotated stereo splay widening."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        low = _one_pole_lowpass(dry, self.low_crossover_hz, sr)
        low_m = 0.5 * (low[0] + low[1])
        rest = dry - low
        mid = _one_pole_lowpass(rest, self.high_crossover_hz, sr)
        high = rest - mid
        # Mid band: Haas delay on right channel
        haas_samps = np.full(
            n, self.haas_ms * self.splay * 0.001 * sr, dtype=np.float64
        )
        mid_l = mid[0]
        mid_r = _fractional_delay_1d(mid[1], haas_samps)
        # High band: complementary allpass phase splay
        hi_l = _allpass_1d(high[0], 31, 0.55 * min(1.0, self.splay))
        hi_r = _allpass_1d(high[1], 47, -0.55 * min(1.0, self.splay))
        wet = np.vstack([low_m + mid_l + hi_l, low_m + mid_r + hi_r]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 15. TrioFX


@dataclass
class TrioFX:
    """3-tap stereo delay / chorus trio (``danja/downspout`` ``trio``, MIT)."""

    tap1_ms: float = 110.0
    tap2_ms: float = 220.0
    tap3_ms: float = 330.0
    chorus_depth_ms: float = 2.5
    feedback: float = 0.35
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.tap1_ms = _validate_finite("tap1_ms", self.tap1_ms, 5.0, 1500.0)
        self.tap2_ms = _validate_finite("tap2_ms", self.tap2_ms, 5.0, 1500.0)
        self.tap3_ms = _validate_finite("tap3_ms", self.tap3_ms, 5.0, 1500.0)
        self.chorus_depth_ms = _validate_finite(
            "chorus_depth_ms", self.chorus_depth_ms, 0.0, 12.0
        )
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.85)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "tap1_ms": {"min": 5.0, "max": 1500.0, "default": 110.0, "unit": "ms"},
            "tap2_ms": {"min": 5.0, "max": 1500.0, "default": 220.0, "unit": "ms"},
            "tap3_ms": {"min": 5.0, "max": 1500.0, "default": 330.0, "unit": "ms"},
            "chorus_depth_ms": {"min": 0.0, "max": 12.0, "default": 2.5, "unit": "ms"},
            "feedback": {"min": 0.0, "max": 0.85, "default": 0.35},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.45},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-tap stereo chorus delay trio (left, center, right)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        mono = 0.5 * (dry[0] + dry[1])
        taps_cfg = (
            (self.tap1_ms, 0.45, -0.75, 0.9),
            (self.tap2_ms, 0.62, 0.0, 0.78),
            (self.tap3_ms, 0.81, 0.75, 0.68),
        )
        wet = np.zeros((2, n), dtype=np.float64)
        for idx, (ms, rate, pan, level) in enumerate(taps_cfg):
            mod = self.chorus_depth_ms * np.sin(2.0 * math.pi * rate * t + idx * 2.094)
            d_samps = np.maximum(1.0, (ms + mod) * 0.001 * sr)
            sig = _fractional_delay_1d(mono, d_samps)
            # Second feedback pass
            if self.feedback > 0.0:
                sig = sig + self.feedback * _fractional_delay_1d(sig, d_samps)
            gl = math.cos((pan + 1.0) * math.pi * 0.25)
            gr = math.sin((pan + 1.0) * math.pi * 0.25)
            wet[0] += sig * gl * level
            wet[1] += sig * gr * level
        wet *= 0.55
        return _blend(dry, wet.astype(np.float32), self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 16. WhirligigFX


@dataclass
class WhirligigFX:
    """Leslie/rotary Doppler whirligig (``danja/downspout`` ``whirligig``, MIT)."""

    horn_rate_hz: float = 5.8
    drum_rate_hz: float = 0.85
    depth: float = 0.75
    crossover_hz: float = 800.0
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.horn_rate_hz = _validate_finite(
            "horn_rate_hz", self.horn_rate_hz, 0.1, 15.0
        )
        self.drum_rate_hz = _validate_finite(
            "drum_rate_hz", self.drum_rate_hz, 0.1, 10.0
        )
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.crossover_hz = _validate_finite(
            "crossover_hz", self.crossover_hz, 200.0, 3000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "horn_rate_hz": {"min": 0.1, "max": 15.0, "default": 5.8, "unit": "Hz"},
            "drum_rate_hz": {"min": 0.1, "max": 10.0, "default": 0.85, "unit": "Hz"},
            "depth": {"min": 0.0, "max": 1.0, "default": 0.75},
            "crossover_hz": {
                "min": 200.0,
                "max": 3000.0,
                "default": 800.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply split horn/drum rotary speaker Doppler and AM modulation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        low = _one_pole_lowpass(dry, self.crossover_hz, sr)
        high = dry - low
        # Horn Doppler + stereo AM
        ph_h = 2.0 * math.pi * self.horn_rate_hz * t
        dh_l = (1.5 + 1.4 * self.depth * np.sin(ph_h)) * 0.001 * sr
        dh_r = (1.5 + 1.4 * self.depth * np.cos(ph_h)) * 0.001 * sr
        am_hl = 1.0 + 0.35 * self.depth * np.sin(ph_h)
        am_hr = 1.0 + 0.35 * self.depth * np.cos(ph_h)
        horn_l = _fractional_delay_1d(high[0], dh_l) * am_hl
        horn_r = _fractional_delay_1d(high[1], dh_r) * am_hr
        # Drum slower rotation
        ph_d = 2.0 * math.pi * self.drum_rate_hz * t
        am_dl = 1.0 + 0.25 * self.depth * np.sin(ph_d)
        am_dr = 1.0 + 0.25 * self.depth * np.cos(ph_d)
        drum_l = low[0] * am_dl
        drum_r = low[1] * am_dr
        wet = np.vstack([horn_l + drum_l, horn_r + drum_r]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 17. DamianoFX


@dataclass
class DamianoFX:
    """Expressive stereo spatial/delay processor (``danja/downspout`` ``damiano``, MIT)."""

    delay_ms: float = 145.0
    spread: float = 0.75
    feedback: float = 0.42
    warmth: float = 0.45
    mix: float = 0.45

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 5.0, 1200.0)
        self.spread = _validate_finite("spread", self.spread, 0.0, 1.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.9)
        self.warmth = _validate_finite("warmth", self.warmth, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "delay_ms": {"min": 5.0, "max": 1200.0, "default": 145.0, "unit": "ms"},
            "spread": {"min": 0.0, "max": 1.0, "default": 0.75},
            "feedback": {"min": 0.0, "max": 0.9, "default": 0.42},
            "warmth": {"min": 0.0, "max": 1.0, "default": 0.45},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.45},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply golden-ratio modulated stereo spatial delay with analog warmth."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        phi = 1.61803398875
        dl_ms = self.delay_ms
        dr_ms = self.delay_ms * (1.0 + (phi - 1.0) * 0.35 * self.spread)
        mod_l = 1.8 * self.spread * np.sin(2.0 * math.pi * 0.41 * t)
        mod_r = 1.8 * self.spread * np.cos(2.0 * math.pi * 0.53 * t)
        tap_l = _fractional_delay_1d(
            dry[0], np.maximum(1.0, (dl_ms + mod_l) * 0.001 * sr)
        )
        tap_r = _fractional_delay_1d(
            dry[1], np.maximum(1.0, (dr_ms + mod_r) * 0.001 * sr)
        )
        wet = np.vstack([tap_l, tap_r]).astype(np.float32)
        if self.feedback > 0.0:
            # Cross-coupled 2nd and 3rd expressive reflections
            d1 = max(1, round(dl_ms * 0.001 * sr))
            d2 = max(1, round(dr_ms * 0.001 * sr))
            prev = wet.copy()
            for _ in range(3):
                nxt = np.zeros_like(prev)
                if d1 < n:
                    nxt[0, d1:] = prev[1, :-d1] * self.feedback
                if d2 < n:
                    nxt[1, d2:] = prev[0, :-d2] * self.feedback
                wet += nxt
                prev = nxt
        lp_hz = 16000.0 - 11500.0 * self.warmth
        wet = _one_pole_lowpass(wet, lp_hz, sr)
        from vibewhl.core.dsp import oversampled_process

        drive32 = np.float32(1.0 + 1.8 * self.warmth)
        wet = oversampled_process(
            wet,
            lambda up: np.tanh(up * drive32) / drive32,
            oversample=4,
            sample_rate=sr,
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
