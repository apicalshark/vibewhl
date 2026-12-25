"""Downspout Filters, EQs, Spectral, Vocal & Morph FX (17 MIT-licensed processors).

Pure-Python/NumPy/SciPy implementations ported from ``danja/downspout`` (v1.0.5,
MIT License — compatible with GPL-3.0-or-later). All processors operate
deterministically on canonical ``(2, N)`` float32 ``AudioBuffer`` objects at
48 kHz, use strictly lazy ``scipy`` imports, expose validated
``parameter_specs()``, and are callable both standalone (``fx(buf)`` /
``fx.process(buf)``) and inside ``FXChain.add_stage``.

Processors:
1. ``BassopsFX`` (``bassops``) — bass management / sub-harmonic tightening & mono-below-crossover
2. ``BeardsFX`` (``beards``) — comb/formant spectral resonator
3. ``InfraFX`` (``infra``) — infrasonic/sub-bass generator & low-end enhancer
4. ``InterleaverFX`` (``interleaver``) — stereo/spectral bin interleaver
5. ``KeyframeFX`` (``keyframe``) — keyframe-interpolated spectral/filter morpher
6. ``LadderFX`` (``ladder``) — 4-pole zero-delay-feedback Moog-style ladder filter with drive
7. ``MouthFX`` (``mouth``) — formant/vowel filter bank
8. ``OctetFX`` (``octet``) — 8-band resonant filter / graphic bank
9. ``PrismFX`` (``prism``) — multiband spectral prism / harmonic splitter
10. ``QuefrencyFX`` (``quefrency``) — cepstral/quefrency lifter & formant-pitch decoupler
11. ``QuneFX`` (``qune``) — pitch-quantized / musical comb-filter tuner
12. ``SieveFX`` (``sieve``) — spectral/harmonic sieve & notch bank
13. ``SinevoxFX`` (``sinevox``) — sinusoidal partial resynthesis / vocoder-like sine bank
14. ``TiltFX`` (``tilt``) — musical spectral tilt EQ
15. ``VoxmodFX`` (``voxmod``) — vocal formant / ring / vibrato modulator
16. ``ZmorphFX`` (``zmorph``) — Z-plane pole-zero morphing filter
17. ``SilkenFX`` (``silken``) — smooth high-frequency sheen / de-harshness dynamic EQ
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "BassopsFX",
    "BeardsFX",
    "InfraFX",
    "InterleaverFX",
    "KeyframeFX",
    "LadderFX",
    "MouthFX",
    "OctetFX",
    "PrismFX",
    "QuefrencyFX",
    "QuneFX",
    "SieveFX",
    "SilkenFX",
    "SinevoxFX",
    "TiltFX",
    "VoxmodFX",
    "ZmorphFX",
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
    qv = float(np.clip(q, 0.25, 40.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    b = np.array([alpha, 0.0, -alpha], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha], dtype=np.float64)
    return lfilter(b / a[0], a / a[0], x.astype(np.float64), axis=-1).astype(np.float32)


def _biquad_peaking(
    x: np.ndarray, freq_hz: float, q: float, gain_db: float, sr: int
) -> np.ndarray:
    from scipy.signal import lfilter

    if abs(gain_db) < 1e-4:
        return x.astype(np.float32, copy=True)
    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.3, 25.0))
    amp = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    b = np.array(
        [1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp], dtype=np.float64
    )
    a = np.array(
        [1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp], dtype=np.float64
    )
    return lfilter(b / a[0], a / a[0], x.astype(np.float64), axis=-1).astype(np.float32)


def _biquad_lowpass(x: np.ndarray, freq_hz: float, q: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.3, 20.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    b = np.array(
        [(1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5], dtype=np.float64
    )
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha], dtype=np.float64)
    return lfilter(b / a[0], a / a[0], x.astype(np.float64), axis=-1).astype(np.float32)


def _stft_stereo(
    x: np.ndarray, n_fft: int = 1024, hop: int = 256
) -> tuple[np.ndarray, int]:
    from vibewhl.core.dsp import stft_stereo_f32

    return stft_stereo_f32(x, n_fft=n_fft, hop=hop)


def _istft_stereo(
    spec: np.ndarray, n_samples: int, fft: int, hop: int = 256
) -> np.ndarray:
    from vibewhl.core.dsp import istft_stereo_f32

    return istft_stereo_f32(spec, n_samples=n_samples, fft=fft, hop=hop)


def _stft_stereo_zp(
    x: np.ndarray, n_fft: int = 1024, hop: int | None = None
) -> tuple[np.ndarray, int, int]:
    """Zero-padded linear-convolution STFT (2x FFT length) in float32/complex64."""
    arr = np.asarray(x, dtype=np.float32)
    win_len = max(int(n_fft), 64)
    hop_len = max(1, win_len // 4) if hop is None else max(1, int(hop))
    fft_len = win_len * 2
    padded = np.pad(arr, ((0, 0), (win_len, win_len)), mode="constant")
    total_len = padded.shape[1]
    n_frames = max(1, (total_len - win_len) // hop_len + 1)
    # Periodic Hann window gives exact COLA sum = win_len / (2 * hop_len)
    win = (
        0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len, dtype=np.float32) / win_len)
    ).astype(np.float32)
    strides = (padded.strides[0], padded.strides[1] * hop_len, padded.strides[1])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(arr.shape[0], n_frames, win_len), strides=strides
    )
    windowed = frames * win[np.newaxis, np.newaxis, :]
    spec = np.fft.rfft(windowed, n=fft_len, axis=-1).astype(np.complex64, copy=False)
    return spec, win_len, hop_len


def _istft_stereo_zp(
    spec: np.ndarray, n_samples: int, win_len: int, hop_len: int
) -> np.ndarray:
    """Inverse zero-padded OLA STFT matching ``_stft_stereo_zp`` (no circular wrap)."""
    fft_len = win_len * 2
    n_ch, n_frames, _ = spec.shape
    time_frames = np.fft.irfft(spec, n=fft_len, axis=-1).astype(np.float32, copy=False)
    out_len = (n_frames - 1) * hop_len + fft_len
    out = np.zeros((n_ch, out_len), dtype=np.float32)
    for fi in range(n_frames):
        s = fi * hop_len
        out[:, s : s + fft_len] += time_frames[:, fi, :]
    cola_norm = np.float32(win_len / (2.0 * hop_len))
    end = win_len + n_samples
    if out.shape[1] < end:
        out = np.pad(out, ((0, 0), (0, end - out.shape[1])))
    return np.ascontiguousarray(out[:, win_len:end] / cola_norm, dtype=np.float32)


def _min_phase_spectrum(mag: np.ndarray) -> np.ndarray:
    """Convert a non-negative rfft magnitude response to a strictly causal minimum-phase spectrum."""
    m = np.maximum(np.asarray(mag, dtype=np.float64), 1e-6)
    log_m = np.log(m)
    ceps = np.fft.irfft(log_m)
    n = ceps.shape[0]
    w = np.zeros(n, dtype=np.float64)
    w[0] = 1.0
    w[1 : n // 2] = 2.0
    if n % 2 == 0:
        w[n // 2] = 1.0
    causal_spec = np.exp(np.fft.rfft(ceps * w))
    return causal_spec.astype(np.complex64)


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


# ---------------------------------------------------------------------- 1. BassopsFX


@dataclass
class BassopsFX:
    """Bass management / sub-harmonic tightening & mono-below-crossover (``danja/downspout`` ``bassops``, MIT)."""

    crossover_hz: float = 140.0
    sub_gain_db: float = 2.0
    tightness: float = 0.4
    hp_hz: float = 28.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.crossover_hz = _validate_finite(
            "crossover_hz", self.crossover_hz, 40.0, 500.0
        )
        self.sub_gain_db = _validate_finite(
            "sub_gain_db", self.sub_gain_db, -18.0, 18.0
        )
        self.tightness = _validate_finite("tightness", self.tightness, 0.0, 1.0)
        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 10.0, 120.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "crossover_hz": {"min": 40.0, "max": 500.0, "default": 140.0, "unit": "Hz"},
            "sub_gain_db": {"min": -18.0, "max": 18.0, "default": 2.0, "unit": "dB"},
            "tightness": {"min": 0.0, "max": 1.0, "default": 0.4},
            "hp_hz": {"min": 10.0, "max": 120.0, "default": 28.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Sum bass below ``crossover_hz`` to mono, tighten dynamics, and apply sub trim."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(
            _one_pole_lowpass(dry, self.crossover_hz, sr), self.crossover_hz, sr
        )
        high = dry - low
        low_mono = 0.5 * (low[0] + low[1])
        low_mono = _one_pole_highpass(low_mono[np.newaxis, :], self.hp_hz, sr)[0]
        from vibewhl.core.dsp import oversampled_saturate

        drive = np.float32(1.0 + 2.5 * self.tightness)
        low_tight = oversampled_saturate(
            low_mono,
            lambda up: np.tanh(up * drive) / drive,
            oversample=4,
            sample_rate=sr,
        )
        sub_gain = 10.0 ** (self.sub_gain_db / 20.0)
        low_out = (low_tight * sub_gain).astype(np.float32)
        wet = np.vstack([low_out + high[0], low_out + high[1]]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 2. BeardsFX


@dataclass
class BeardsFX:
    """Comb/formant spectral resonator (``danja/downspout`` ``beards``, MIT)."""

    freq_hz: float = 180.0
    formant_hz: float = 950.0
    feedback: float = 0.65
    resonance: float = 0.6
    mix: float = 0.55

    def __post_init__(self) -> None:
        self.freq_hz = _validate_finite("freq_hz", self.freq_hz, 30.0, 2000.0)
        self.formant_hz = _validate_finite("formant_hz", self.formant_hz, 150.0, 8000.0)
        self.feedback = _validate_finite("feedback", self.feedback, -0.92, 0.92)
        self.resonance = _validate_finite("resonance", self.resonance, 0.1, 0.95)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "freq_hz": {"min": 30.0, "max": 2000.0, "default": 180.0, "unit": "Hz"},
            "formant_hz": {"min": 150.0, "max": 8000.0, "default": 950.0, "unit": "Hz"},
            "feedback": {"min": -0.92, "max": 0.92, "default": 0.65},
            "resonance": {"min": 0.1, "max": 0.95, "default": 0.6},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.55},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tuned stereo comb resonator followed by formant bandpass emphasis."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from scipy.signal import lfilter

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        d_l = max(2, round(sr / self.freq_hz))
        d_r = max(2, round(sr / (self.freq_hz * 1.015)))
        comb = np.empty_like(dry)
        for ch, d in enumerate((d_l, d_r)):
            a = np.zeros(d + 1, dtype=np.float64)
            a[0] = 1.0
            a[d] = -float(self.feedback)
            comb[ch] = lfilter(
                [1.0 - abs(self.feedback) * 0.5], a, dry[ch].astype(np.float64)
            ).astype(np.float32)
        q = 1.5 + 14.0 * self.resonance
        f1 = _biquad_bandpass(comb, self.formant_hz, q, sr)
        f2 = _biquad_bandpass(comb, min(0.42 * sr, self.formant_hz * 2.15), q * 0.8, sr)
        wet = (0.4 * comb + 0.85 * f1 + 0.55 * f2).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 3. InfraFX


@dataclass
class InfraFX:
    """Infrasonic/sub-bass generator & low-end enhancer (``danja/downspout`` ``infra``, MIT)."""

    sub_hz: float = 55.0
    amount: float = 0.5
    cutoff_hz: float = 120.0
    drive: float = 1.5
    mix: float = 0.5

    def __post_init__(self) -> None:
        self.sub_hz = _validate_finite("sub_hz", self.sub_hz, 20.0, 120.0)
        self.amount = _validate_finite("amount", self.amount, 0.0, 1.5)
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 40.0, 300.0)
        self.drive = _validate_finite("drive", self.drive, 0.5, 6.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "sub_hz": {"min": 20.0, "max": 120.0, "default": 55.0, "unit": "Hz"},
            "amount": {"min": 0.0, "max": 1.5, "default": 0.5},
            "cutoff_hz": {"min": 40.0, "max": 300.0, "default": 120.0, "unit": "Hz"},
            "drive": {"min": 0.5, "max": 6.0, "default": 1.5},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.5},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Synthesize envelope-tracked infrasonic sub-bass harmonic under ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        mono = 0.5 * (dry[0] + dry[1])
        low = _one_pole_lowpass(mono[np.newaxis, :], self.cutoff_hz, sr)[0]
        env = _one_pole_lowpass(np.abs(low)[np.newaxis, :], 18.0, sr)[0]
        t = np.arange(n, dtype=np.float64) / float(sr)
        sub_osc = np.sin(2.0 * math.pi * self.sub_hz * t) * env.astype(np.float64) * 2.2
        from vibewhl.core.dsp import oversampled_saturate

        drive32 = np.float32(self.drive)
        inv_norm32 = np.float32(1.0 / max(1.0, self.drive * 0.8))
        sub_sat = oversampled_saturate(
            sub_osc.astype(np.float32),
            lambda up: np.tanh(up * drive32) * inv_norm32,
            oversample=4,
            sample_rate=sr,
        )
        sub_clean = _one_pole_lowpass(
            sub_sat.astype(np.float32)[np.newaxis, :], self.cutoff_hz, sr
        )[0]
        wet = np.vstack(
            [dry[0] + self.amount * sub_clean, dry[1] + self.amount * sub_clean]
        ).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 4. InterleaverFX


@dataclass
class InterleaverFX:
    """Stereo/spectral bin interleaver (``danja/downspout`` ``interleaver``, MIT)."""

    group_size: int = 2
    depth: float = 0.85
    n_fft: int = 1024
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.group_size = _validate_int("group_size", self.group_size, 1, 64)
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.n_fft = _validate_int("n_fft", self.n_fft, 128, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "group_size": {"min": 1, "max": 64, "default": 2},
            "depth": {"min": 0.0, "max": 1.0, "default": 0.85},
            "n_fft": {"min": 128, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Interleave alternating STFT frequency-bin groups between L and R channels."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, win_len, hop_len = _stft_stereo_zp(dry, self.n_fft, self.n_fft // 4)
        n_bins = spec.shape[2]
        # Account for 2x zero-padded bin density so group_size stays musically consistent
        eff_group = max(1, self.group_size * 2)
        groups = (np.arange(n_bins) // eff_group) % 2
        even_raw = (groups == 0).astype(np.float64)
        # Raised-cosine edge taper across adjacent bins to suppress ringing/pre-echo
        taper_kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        even_mask = np.convolve(
            np.pad(even_raw, 1, mode="edge"), taper_kernel, mode="valid"
        )
        odd_mask = 1.0 - even_mask
        att = 1.0 - self.depth
        h_l = _min_phase_spectrum(even_mask + att * odd_mask)
        h_r = _min_phase_spectrum(odd_mask + att * even_mask)
        out_spec = np.empty_like(spec)
        out_spec[0] = spec[0] * h_l[np.newaxis, :]
        out_spec[1] = spec[1] * h_r[np.newaxis, :]
        wet = _istft_stereo_zp(out_spec, buf.num_samples, win_len, hop_len)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 5. KeyframeFX


@dataclass
class KeyframeFX:
    """Keyframe-interpolated spectral/filter morpher (``danja/downspout`` ``keyframe``, MIT)."""

    morph: float = 0.5
    freq_a_hz: float = 420.0
    freq_b_hz: float = 3400.0
    q_a: float = 1.8
    q_b: float = 5.5
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.morph = _validate_finite("morph", self.morph, 0.0, 1.0)
        self.freq_a_hz = _validate_finite("freq_a_hz", self.freq_a_hz, 40.0, 16000.0)
        self.freq_b_hz = _validate_finite("freq_b_hz", self.freq_b_hz, 40.0, 16000.0)
        self.q_a = _validate_finite("q_a", self.q_a, 0.3, 20.0)
        self.q_b = _validate_finite("q_b", self.q_b, 0.3, 20.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "morph": {"min": 0.0, "max": 1.0, "default": 0.5},
            "freq_a_hz": {"min": 40.0, "max": 16000.0, "default": 420.0, "unit": "Hz"},
            "freq_b_hz": {"min": 40.0, "max": 16000.0, "default": 3400.0, "unit": "Hz"},
            "q_a": {"min": 0.3, "max": 20.0, "default": 1.8},
            "q_b": {"min": 0.3, "max": 20.0, "default": 5.5},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Interpolate smoothly between two resonant filter keyframes."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        # Log-frequency interpolation between keyframes A and B
        f_interp = math.exp(
            (1.0 - self.morph) * math.log(self.freq_a_hz)
            + self.morph * math.log(self.freq_b_hz)
        )
        q_interp = (1.0 - self.morph) * self.q_a + self.morph * self.q_b
        lp = _biquad_lowpass(dry, f_interp, q_interp, sr)
        bp = _biquad_bandpass(dry, f_interp, q_interp, sr)
        wet = ((1.0 - 0.5 * self.morph) * lp + (0.65 * self.morph) * bp).astype(
            np.float32
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 6. LadderFX


@dataclass
class LadderFX:
    """4-pole zero-delay-feedback Moog-style ladder filter with drive (``danja/downspout`` ``ladder``, MIT)."""

    cutoff_hz: float = 1400.0
    resonance: float = 0.45
    drive: float = 1.6
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 30.0, 18000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.0, 0.98)
        self.drive = _validate_finite("drive", self.drive, 0.25, 10.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "cutoff_hz": {"min": 30.0, "max": 18000.0, "default": 1400.0, "unit": "Hz"},
            "resonance": {"min": 0.0, "max": 0.98, "default": 0.45},
            "drive": {"min": 0.25, "max": 10.0, "default": 1.6},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
            "oversample": {
                "choices": [1, 2, 4, 8],
                "default": 4,
                "value_type": "int",
                "scale": "discrete",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 4-pole resonant ladder filter with pre-filter analog tanh saturation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        drive32 = np.float32(self.drive)
        inv_pre = np.float32(1.0 / max(1.0, self.drive * 0.75))
        driven = oversampled_process(
            dry,
            lambda up: np.tanh(up * drive32) * inv_pre,
            oversample=self.oversample,
            sample_rate=sr,
        )
        # 4-pole cascade (two resonant 2-pole stages) + resonant peak
        q_stage = 0.707 + 7.5 * (self.resonance**1.5)
        y = _biquad_lowpass(driven, self.cutoff_hz, q_stage, sr)
        y = _biquad_lowpass(y, self.cutoff_hz, 0.707 + 2.5 * self.resonance, sr)
        res_g = np.float32(1.0 + 0.35 * self.resonance)
        y = oversampled_process(
            y,
            lambda up: np.tanh(up * res_g),
            oversample=self.oversample,
            sample_rate=sr,
        )
        return _blend(dry, y, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 7. MouthFX

_VOWEL_FORMANTS: tuple[tuple[float, float, float], ...] = (
    (730.0, 1090.0, 2440.0),  # 0: /a/
    (530.0, 1840.0, 2480.0),  # 1: /e/
    (270.0, 2290.0, 3010.0),  # 2: /i/
    (570.0, 840.0, 2410.0),  # 3: /o/
    (300.0, 870.0, 2240.0),  # 4: /u/
)


@dataclass
class MouthFX:
    """Formant/vowel filter bank (``danja/downspout`` ``mouth``, MIT)."""

    vowel: float = 0.0
    shift: float = 1.0
    resonance: float = 0.65
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.vowel = _validate_finite("vowel", self.vowel, 0.0, 4.0)
        self.shift = _validate_finite("shift", self.shift, 0.5, 2.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.1, 0.95)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "vowel": {"min": 0.0, "max": 4.0, "default": 0.0},
            "shift": {"min": 0.5, "max": 2.0, "default": 1.0},
            "resonance": {"min": 0.1, "max": 0.95, "default": 0.65},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-formant vocal tract vowel filter bank to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        idx0 = min(3, math.floor(self.vowel))
        frac = self.vowel - idx0
        f0 = _VOWEL_FORMANTS[idx0]
        f1 = _VOWEL_FORMANTS[idx0 + 1]
        q = 3.0 + 14.0 * self.resonance
        gains = (1.0, 0.72, 0.45)
        wet = np.zeros_like(dry, dtype=np.float32)
        for k in range(3):
            freq = ((1.0 - frac) * f0[k] + frac * f1[k]) * self.shift
            wet += _biquad_bandpass(dry, freq, q, sr) * gains[k]
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 8. OctetFX


@dataclass
class OctetFX:
    """8-band resonant filter / graphic bank (``danja/downspout`` ``octet``, MIT)."""

    band1_db: float = 0.0
    band2_db: float = 0.0
    band3_db: float = 0.0
    band4_db: float = 0.0
    band5_db: float = 0.0
    band6_db: float = 0.0
    band7_db: float = 0.0
    band8_db: float = 0.0
    q: float = 1.6
    mix: float = 1.0

    def __post_init__(self) -> None:
        for attr in (
            "band1_db",
            "band2_db",
            "band3_db",
            "band4_db",
            "band5_db",
            "band6_db",
            "band7_db",
            "band8_db",
        ):
            setattr(
                self, attr, _validate_finite(attr, getattr(self, attr), -18.0, 18.0)
            )
        self.q = _validate_finite("q", self.q, 0.4, 12.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        specs: dict[str, dict[str, Any]] = {
            f"band{i}_db": {"min": -18.0, "max": 18.0, "default": 0.0, "unit": "dB"}
            for i in range(1, 9)
        }
        specs["q"] = {"min": 0.4, "max": 12.0, "default": 1.6}
        specs["mix"] = {"min": 0.0, "max": 1.0, "default": 1.0}
        return specs

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 8-band octave-spaced peaking EQ bank (63 Hz to 8 kHz)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        freqs = (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
        gains = (
            self.band1_db,
            self.band2_db,
            self.band3_db,
            self.band4_db,
            self.band5_db,
            self.band6_db,
            self.band7_db,
            self.band8_db,
        )
        y = dry.copy()
        for f, g in zip(freqs, gains, strict=True):
            if abs(g) > 1e-4:
                y = _biquad_peaking(y, f, self.q, g, sr)
        return _blend(dry, y, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 9. PrismFX


@dataclass
class PrismFX:
    """Multiband spectral prism / harmonic splitter (``danja/downspout`` ``prism``, MIT)."""

    dispersion: float = 0.65
    tilt_db: float = 2.0
    n_fft: int = 1024
    mix: float = 0.75

    def __post_init__(self) -> None:
        self.dispersion = _validate_finite("dispersion", self.dispersion, 0.0, 1.0)
        self.tilt_db = _validate_finite("tilt_db", self.tilt_db, -12.0, 12.0)
        self.n_fft = _validate_int("n_fft", self.n_fft, 128, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "dispersion": {"min": 0.0, "max": 1.0, "default": 0.65},
            "tilt_db": {"min": -12.0, "max": 12.0, "default": 2.0, "unit": "dB"},
            "n_fft": {"min": 128, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Split spectrum into dispersed harmonic stereo bands with spectral tilt."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, win_len, hop_len = _stft_stereo_zp(dry, self.n_fft, self.n_fft // 4)
        n_bins = spec.shape[2]
        u = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
        omega = math.pi * u
        z_inv = np.exp(-1j * omega)
        # Strictly causal cascaded 1st-order allpass dispersion (opposite stereo poles)
        a_l = 0.68 * self.dispersion
        a_r = -0.68 * self.dispersion
        ap_l = ((a_l + z_inv) / (1.0 + a_l * z_inv)) ** 4
        ap_r = ((a_r + z_inv) / (1.0 + a_r * z_inv)) ** 4
        gain_curve = 10.0 ** ((self.tilt_db * (u - 0.5)) / 20.0)
        tilt_min_phase = _min_phase_spectrum(gain_curve)
        h_l = (ap_l * tilt_min_phase).astype(np.complex64)
        h_r = (ap_r * tilt_min_phase).astype(np.complex64)
        out_spec = np.empty_like(spec)
        out_spec[0] = spec[0] * h_l[np.newaxis, :]
        out_spec[1] = spec[1] * h_r[np.newaxis, :]
        wet = _istft_stereo_zp(out_spec, buf.num_samples, win_len, hop_len)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 10. QuefrencyFX


@dataclass
class QuefrencyFX:
    """Cepstral/quefrency lifter & formant-pitch decoupler (``danja/downspout`` ``quefrency``, MIT)."""

    cutoff_bin: int = 24
    envelope_gain: float = 1.0
    fine_gain: float = 0.65
    n_fft: int = 1024
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.cutoff_bin = _validate_int("cutoff_bin", self.cutoff_bin, 2, 256)
        self.envelope_gain = _validate_finite(
            "envelope_gain", self.envelope_gain, 0.0, 2.0
        )
        self.fine_gain = _validate_finite("fine_gain", self.fine_gain, 0.0, 2.0)
        self.n_fft = _validate_int("n_fft", self.n_fft, 128, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "cutoff_bin": {"min": 2, "max": 256, "default": 24},
            "envelope_gain": {"min": 0.0, "max": 2.0, "default": 1.0},
            "fine_gain": {"min": 0.0, "max": 2.0, "default": 0.65},
            "n_fft": {"min": 128, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply real-cepstrum quefrency liftering to decouple envelope and harmonic detail."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, fft = _stft_stereo(dry, self.n_fft, self.n_fft // 4)
        mag = np.abs(spec)
        log_mag = np.log(mag + np.float32(1e-7))
        ceps = np.fft.irfft(log_mag, axis=-1)
        q_len = ceps.shape[-1]
        cut = min(self.cutoff_bin, q_len // 2)
        lifter = np.full(q_len, self.fine_gain, dtype=np.float32)
        lifter[:cut] = self.envelope_gain
        if cut > 0:
            lifter[-cut:] = self.envelope_gain
        lifter[0] = 1.0  # preserve overall loudness
        lifted_log = np.fft.rfft(ceps * lifter[np.newaxis, np.newaxis, :], axis=-1).real
        new_mag = np.exp(np.clip(lifted_log, -16.0, 12.0)).astype(np.float32)
        out_spec = spec * (new_mag / np.maximum(mag, np.float32(1e-8))).astype(
            np.float32
        )
        wet = _istft_stereo(out_spec, buf.num_samples, fft, fft // 4)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 11. QuneFX


@dataclass
class QuneFX:
    """Pitch-quantized / musical comb-filter tuner (``danja/downspout`` ``qune``, MIT)."""

    midi_note: float = 57.0
    detune_cents: float = 0.0
    feedback: float = 0.72
    damping_hz: float = 6000.0
    mix: float = 0.55

    def __post_init__(self) -> None:
        self.midi_note = _validate_finite("midi_note", self.midi_note, 21.0, 108.0)
        self.detune_cents = _validate_finite(
            "detune_cents", self.detune_cents, -100.0, 100.0
        )
        self.feedback = _validate_finite("feedback", self.feedback, -0.95, 0.95)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 300.0, 20000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "midi_note": {"min": 21.0, "max": 108.0, "default": 57.0},
            "detune_cents": {
                "min": -100.0,
                "max": 100.0,
                "default": 0.0,
                "unit": "cents",
            },
            "feedback": {"min": -0.95, "max": 0.95, "default": 0.72},
            "damping_hz": {
                "min": 300.0,
                "max": 20000.0,
                "default": 6000.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.55},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Tune incoming audio to a musical pitch via resonant damped comb filtering."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from scipy.signal import lfilter

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        pitch_hz = 440.0 * (
            2.0 ** ((self.midi_note + self.detune_cents / 100.0 - 69.0) / 12.0)
        )
        delay = max(2, round(sr / max(20.0, pitch_hz)))
        a = np.zeros(delay + 1, dtype=np.float64)
        a[0] = 1.0
        a[delay] = -float(self.feedback)
        gain = max(0.15, 1.0 - abs(self.feedback) * 0.65)
        wet = np.empty_like(dry)
        for ch in range(2):
            wet[ch] = lfilter([gain], a, dry[ch].astype(np.float64)).astype(np.float32)
        wet = _one_pole_lowpass(wet, self.damping_hz, sr)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 12. SieveFX


@dataclass
class SieveFX:
    """Spectral/harmonic sieve & notch bank (``danja/downspout`` ``sieve``, MIT)."""

    step_bins: int = 6
    duty: float = 0.5
    depth: float = 0.85
    n_fft: int = 1024
    mix: float = 0.9

    def __post_init__(self) -> None:
        self.step_bins = _validate_int("step_bins", self.step_bins, 2, 64)
        self.duty = _validate_finite("duty", self.duty, 0.05, 0.95)
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.n_fft = _validate_int("n_fft", self.n_fft, 128, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "step_bins": {"min": 2, "max": 64, "default": 6},
            "duty": {"min": 0.05, "max": 0.95, "default": 0.5},
            "depth": {"min": 0.0, "max": 1.0, "default": 0.85},
            "n_fft": {"min": 128, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.9},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply periodic spectral sieve / comb-notch mask in the STFT domain."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, win_len, hop_len = _stft_stereo_zp(dry, self.n_fft, self.n_fft // 4)
        n_bins = spec.shape[2]
        eff_step = max(2, self.step_bins * 2)
        pos = (np.arange(n_bins) % eff_step) / float(eff_step)
        pass_raw = (pos < self.duty).astype(np.float64)
        # Raised-cosine edge taper across sieve transitions
        taper_kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        pass_mask = np.convolve(
            np.pad(pass_raw, 1, mode="edge"), taper_kernel, mode="valid"
        )
        gain_mask = pass_mask + (1.0 - self.depth) * (1.0 - pass_mask)
        h_causal = _min_phase_spectrum(gain_mask)
        out_spec = spec * h_causal[np.newaxis, np.newaxis, :]
        wet = _istft_stereo_zp(out_spec, buf.num_samples, win_len, hop_len)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 13. SinevoxFX


@dataclass
class SinevoxFX:
    """Sinusoidal partial resynthesis / vocoder-like sine bank (``danja/downspout`` ``sinevox``, MIT)."""

    partials: int = 16
    threshold_db: float = -48.0
    n_fft: int = 1024
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.partials = _validate_int("partials", self.partials, 1, 64)
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -90.0, 0.0
        )
        self.n_fft = _validate_int("n_fft", self.n_fft, 128, 4096)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "partials": {"min": 1, "max": 64, "default": 16},
            "threshold_db": {"min": -90.0, "max": 0.0, "default": -48.0, "unit": "dB"},
            "n_fft": {"min": 128, "max": 4096, "default": 1024},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Resynthesize audio from the top-K sinusoidal partials per STFT frame."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        spec, win_len, hop_len = _stft_stereo_zp(dry, self.n_fft, self.n_fft // 4)
        mag = np.abs(spec)
        peak_ref = float(np.max(mag)) + 1e-9
        thresh = peak_ref * (10.0 ** (self.threshold_db / 20.0))
        n_frames = spec.shape[1]
        n_bins = spec.shape[2]
        k = min(self.partials, n_bins)
        mask = np.zeros((2, n_frames, n_bins), dtype=np.float32)
        for ch in range(2):
            prev_m = np.zeros(n_bins, dtype=np.float32)
            for fi in range(n_frames):
                row_mag = mag[ch, fi]
                top_idx = np.argpartition(row_mag, -k)[-k:]
                valid = top_idx[row_mag[top_idx] >= thresh]
                cur = np.zeros(n_bins, dtype=np.float32)
                if valid.size > 0:
                    cur[valid] = 1.0
                    # Soft raised-cosine bin-neighborhood taper around selected partials
                    left_idx = valid[valid > 0] - 1
                    right_idx = valid[valid < n_bins - 1] + 1
                    if left_idx.size > 0:
                        cur[left_idx] = np.maximum(cur[left_idx], np.float32(0.5))
                    if right_idx.size > 0:
                        cur[right_idx] = np.maximum(cur[right_idx], np.float32(0.5))
                # Causal attack/release smoothing across frames
                smoothed = np.where(
                    cur >= prev_m,
                    np.float32(0.65) * cur + np.float32(0.35) * prev_m,
                    np.float32(0.35) * cur + np.float32(0.65) * prev_m,
                )
                mask[ch, fi] = smoothed
                prev_m = smoothed
        out_spec = spec * mask
        wet = _istft_stereo_zp(out_spec, buf.num_samples, win_len, hop_len)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 14. TiltFX


@dataclass
class TiltFX:
    """Musical spectral tilt EQ (``danja/downspout`` ``tilt``, MIT)."""

    tilt_db: float = 3.0
    pivot_hz: float = 1000.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.tilt_db = _validate_finite("tilt_db", self.tilt_db, -18.0, 18.0)
        self.pivot_hz = _validate_finite("pivot_hz", self.pivot_hz, 120.0, 8000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "tilt_db": {"min": -18.0, "max": 18.0, "default": 3.0, "unit": "dB"},
            "pivot_hz": {"min": 120.0, "max": 8000.0, "default": 1000.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply smooth complementary low/high spectral tilt around ``pivot_hz``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(dry, self.pivot_hz, sr)
        high = dry - low
        g_hi = 10.0 ** (self.tilt_db / 40.0)
        g_lo = 10.0 ** (-self.tilt_db / 40.0)
        wet = (g_lo * low + g_hi * high).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 15. VoxmodFX


@dataclass
class VoxmodFX:
    """Vocal formant / ring / vibrato modulator (``danja/downspout`` ``voxmod``, MIT)."""

    ring_hz: float = 95.0
    ring_depth: float = 0.35
    vibrato_hz: float = 5.5
    vibrato_depth_ms: float = 1.8
    formant_hz: float = 1250.0
    mix: float = 0.65

    def __post_init__(self) -> None:
        self.ring_hz = _validate_finite("ring_hz", self.ring_hz, 1.0, 4000.0)
        self.ring_depth = _validate_finite("ring_depth", self.ring_depth, 0.0, 1.0)
        self.vibrato_hz = _validate_finite("vibrato_hz", self.vibrato_hz, 0.1, 16.0)
        self.vibrato_depth_ms = _validate_finite(
            "vibrato_depth_ms", self.vibrato_depth_ms, 0.0, 10.0
        )
        self.formant_hz = _validate_finite("formant_hz", self.formant_hz, 200.0, 6000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "ring_hz": {"min": 1.0, "max": 4000.0, "default": 95.0, "unit": "Hz"},
            "ring_depth": {"min": 0.0, "max": 1.0, "default": 0.35},
            "vibrato_hz": {"min": 0.1, "max": 16.0, "default": 5.5, "unit": "Hz"},
            "vibrato_depth_ms": {"min": 0.0, "max": 10.0, "default": 1.8, "unit": "ms"},
            "formant_hz": {
                "min": 200.0,
                "max": 6000.0,
                "default": 1250.0,
                "unit": "Hz",
            },
            "mix": {"min": 0.0, "max": 1.0, "default": 0.65},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply vocal vibrato, formant emphasis, and ring modulation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        d_samps = (
            (2.0 + self.vibrato_depth_ms * np.sin(2.0 * math.pi * self.vibrato_hz * t))
            * 0.001
            * sr
        )
        vib = np.vstack(
            [
                _fractional_delay_1d(dry[0], d_samps),
                _fractional_delay_1d(dry[1], d_samps),
            ]
        ).astype(np.float32)
        carrier = np.sin(2.0 * math.pi * self.ring_hz * t).astype(np.float32)
        ringed = vib * (
            (1.0 - self.ring_depth) + self.ring_depth * carrier[np.newaxis, :]
        )
        formant = _biquad_peaking(ringed, self.formant_hz, 3.2, 6.0, sr)
        return _blend(dry, formant, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 16. ZmorphFX


@dataclass
class ZmorphFX:
    """Z-plane pole-zero morphing filter (``danja/downspout`` ``zmorph``, MIT)."""

    morph: float = 0.5
    freq_hz: float = 1100.0
    resonance: float = 0.6
    mix: float = 0.85
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.morph = _validate_finite("morph", self.morph, 0.0, 1.0)
        self.freq_hz = _validate_finite("freq_hz", self.freq_hz, 40.0, 16000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.05, 0.96)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "morph": {"min": 0.0, "max": 1.0, "default": 0.5},
            "freq_hz": {"min": 40.0, "max": 16000.0, "default": 1100.0, "unit": "Hz"},
            "resonance": {"min": 0.05, "max": 0.96, "default": 0.6},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply polar pole-zero Z-plane morphing biquad filter."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from scipy.signal import lfilter

        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        # Interpolate pole radius/angle and zero angle across morph 0..1
        w_pole = (
            2.0
            * math.pi
            * float(np.clip(self.freq_hz * (0.6 + 0.9 * self.morph), 30.0, 0.44 * sr))
            / float(sr)
        )
        r_pole = 0.55 + 0.42 * self.resonance
        w_zero = (
            2.0
            * math.pi
            * float(np.clip(self.freq_hz * (2.2 - 1.6 * self.morph), 30.0, 0.45 * sr))
            / float(sr)
        )
        r_zero = 0.88
        b = np.array(
            [1.0, -2.0 * r_zero * math.cos(w_zero), r_zero * r_zero], dtype=np.float64
        )
        a = np.array(
            [1.0, -2.0 * r_pole * math.cos(w_pole), r_pole * r_pole], dtype=np.float64
        )
        # Normalize passband gain to avoid level jumps
        norm = max(0.25, abs(np.sum(b)) / max(0.05, abs(np.sum(a))))
        b = b / norm
        filtered = lfilter(b, a, dry.astype(np.float64), axis=-1).astype(np.float32)
        wet = oversampled_process(
            filtered,
            lambda x: np.tanh(x).astype(np.float32),
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------- 17. SilkenFX


@dataclass
class SilkenFX:
    """Smooth high-frequency sheen / de-harshness dynamic EQ (``danja/downspout`` ``silken``, MIT)."""

    deharsh: float = 0.5
    sheen_db: float = 2.5
    harsh_hz: float = 3600.0
    air_hz: float = 9500.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.deharsh = _validate_finite("deharsh", self.deharsh, 0.0, 1.0)
        self.sheen_db = _validate_finite("sheen_db", self.sheen_db, -6.0, 12.0)
        self.harsh_hz = _validate_finite("harsh_hz", self.harsh_hz, 1500.0, 7500.0)
        self.air_hz = _validate_finite("air_hz", self.air_hz, 5000.0, 18000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "deharsh": {"min": 0.0, "max": 1.0, "default": 0.5},
            "sheen_db": {"min": -6.0, "max": 12.0, "default": 2.5, "unit": "dB"},
            "harsh_hz": {"min": 1500.0, "max": 7500.0, "default": 3600.0, "unit": "Hz"},
            "air_hz": {"min": 5000.0, "max": 18000.0, "default": 9500.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Dynamically tame harsh upper-mids and add smooth air sheen."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        harsh_band = _biquad_bandpass(dry, self.harsh_hz, 2.2, sr)
        env = _one_pole_lowpass(np.abs(harsh_band), 30.0, sr)
        reduction = np.clip(env * 4.0 * self.deharsh, 0.0, 0.75)
        tamed = dry - harsh_band * reduction
        air = _one_pole_highpass(tamed, self.air_hz, sr)
        air_gain = (10.0 ** (self.sheen_db / 20.0)) - 1.0
        wet = (tamed + air * air_gain).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
