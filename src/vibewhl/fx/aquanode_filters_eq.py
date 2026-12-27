"""Clean-room Aquanode filters, EQs, resonators, and convolution FX processors.

All processors operate deterministically on canonical ``(2, N)`` float32
``AudioBuffer`` objects at 48 kHz with lazy ``scipy`` imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx._ecosystem_base import (
    _blend,
    _CallableFX,
    _sanitize_stereo,
    _validate_finite,
)

__all__ = [
    "AquaFilter",
    "AutoMorphEQ",
    "BandpassModulator",
    "CenterComb",
    "CepstralIR",
    "CombFilterStereo",
    "EqualLoudness",
    "FilterTableEQ",
    "FlowEQ",
    "FullFilter",
    "Graphic7EQ",
    "IRConvolve",
    "IRForge",
    "ModalBody",
    "PanFilter",
    "PitchControlEQ",
    "PitchLockFilter",
    "PlayableEQ",
    "ProgramEQ",
    "ResonanceSuppressor",
    "ResonateBank",
    "WarmLadder",
]


def _biquad_coeffs(
    mode: str, freq_hz: float, q: float, gain_db: float, sr: int
) -> tuple[np.ndarray, np.ndarray]:
    """RBJ Audio EQ Cookbook biquad coefficients."""
    fc = float(np.clip(freq_hz, 15.0, 0.48 * sr))
    qv = float(np.clip(q, 0.1, 30.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * qv)
    a_lin = 10.0 ** (float(gain_db) / 40.0)

    if mode == "lp":
        b0, b1, b2 = (1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "hp":
        b0, b1, b2 = (1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "bp":
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "notch":
        b0, b1, b2 = 1.0, -2.0 * cos_w0, 1.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "low_shelf":
        sq = 2.0 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + sq)
        b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
        b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - sq)
        a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
        a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - sq
    elif mode == "high_shelf":
        sq = 2.0 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + sq)
        b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
        b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - sq)
        a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
        a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - sq
    else:  # peak
        b0 = 1.0 + alpha * a_lin
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_lin
        a0 = 1.0 + alpha / a_lin
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_lin

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def _apply_biquad(
    x: np.ndarray, mode: str, freq_hz: float, q: float, gain_db: float, sr: int
) -> np.ndarray:
    from scipy.signal import lfilter

    b, a = _biquad_coeffs(mode, freq_hz, q, gain_db, sr)
    return lfilter(b, a, x.astype(np.float64), axis=-1).astype(np.float32)


def _estimate_f0_hz(
    x: np.ndarray, sr: int, min_hz: float = 55.0, max_hz: float = 2000.0
) -> float:
    """Fast deterministic autocorrelation fundamental estimator on mono mix."""
    mono = 0.5 * (x[0] + x[1])
    seg = mono[: min(len(mono), 4096)].astype(np.float64)
    if seg.size < 64 or float(np.max(np.abs(seg))) < 1e-6:
        return 220.0
    seg = seg - np.mean(seg)
    n_fft = 1 << math.ceil(math.log2(max(2, seg.size * 2)))
    spec = np.fft.rfft(seg, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: seg.size]
    min_lag = max(2, int(sr / max_hz))
    max_lag = min(seg.size - 1, int(sr / min_hz))
    if max_lag <= min_lag:
        return 220.0
    best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
    return float(np.clip(sr / max(1, best_lag), min_hz, max_hz))


def _fft_filter_gain_curve(
    x: np.ndarray, freqs_hz: np.ndarray, gains_lin: np.ndarray, sr: int
) -> np.ndarray:
    """Apply an arbitrary frequency-response magnitude curve via native float32 real FFT."""
    from scipy import fft as sp_fft

    n = x.shape[1]
    n_fft = sp_fft.next_fast_len(max(64, n), real=True)
    bin_freqs = sp_fft.rfftfreq(n_fft, d=1.0 / float(sr))
    curve = np.interp(bin_freqs, freqs_hz, gains_lin).astype(np.float32)
    x_f32 = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x_f32, dtype=np.float32)
    for ch in range(2):
        spec = sp_fft.rfft(x_f32[ch], n=n_fft)
        spec *= curve
        out[ch] = sp_fft.irfft(spec, n=n_fft, overwrite_x=True)[:n]
    return out


def _comb_1d(
    x: np.ndarray, delay_samples: int, feedback: float, feedforward: float
) -> np.ndarray:
    from vibewhl.core.dsp import feedback_comb_1d

    return feedback_comb_1d(x, delay_samples, feedback, feedforward)


@dataclass
class BandpassModulator(_CallableFX):
    """LFO/envelope-modulated stereo bandpass bank."""

    center_hz: float = 900.0
    depth_oct: float = 1.2
    rate_hz: float = 1.5
    q: float = 2.5
    bands: int = 3
    mix: float = 0.75

    def __post_init__(self) -> None:
        self.center_hz = _validate_finite("center_hz", self.center_hz, 60.0, 12000.0)
        self.depth_oct = _validate_finite("depth_oct", self.depth_oct, 0.0, 3.0)
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 20.0)
        self.q = _validate_finite("q", self.q, 0.3, 18.0)
        self.bands = int(_validate_finite("bands", float(self.bands), 1.0, 6.0))
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply per-sample ZDF-SVF modulated stereo bandpass bank to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import zdf_svf_bandpass_modulated

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        wet = np.zeros_like(dry, dtype=np.float32)
        inv_bands = np.float32(1.0 / float(self.bands))
        for b_idx in range(self.bands):
            ratio = 1.5**b_idx
            base_fc = self.center_hz * ratio
            fc_l = np.clip(
                base_fc
                * (
                    2.0
                    ** (
                        0.5
                        * self.depth_oct
                        * np.sin(2.0 * math.pi * self.rate_hz * t + b_idx * 0.9)
                    )
                ),
                30.0,
                0.42 * sr,
            )
            fc_r = np.clip(
                base_fc
                * (
                    2.0
                    ** (
                        0.5
                        * self.depth_oct
                        * np.cos(2.0 * math.pi * self.rate_hz * t + b_idx * 0.9)
                    )
                ),
                30.0,
                0.42 * sr,
            )
            yl = zdf_svf_bandpass_modulated(dry[0:1], fc_l, self.q, sample_rate=sr)[
                0
            ].astype(np.float32)
            yr = zdf_svf_bandpass_modulated(dry[1:2], fc_r, self.q, sample_rate=sr)[
                0
            ].astype(np.float32)
            wet[0] += yl * inv_bands
            wet[1] += yr * inv_bands
        return _blend(dry, wet, self.mix)


@dataclass
class AutoMorphEQ(_CallableFX):
    """Continuous spectral/parametric EQ curve morpher between A/B EQ snapshots."""

    morph: float = 0.5
    gains_a_db: tuple[float, ...] = (-3.0, 2.0, -1.5, 3.0, 1.5)
    gains_b_db: tuple[float, ...] = (3.5, -2.0, 2.5, -2.5, 4.0)
    freqs_hz: tuple[float, ...] = (80.0, 300.0, 1000.0, 3500.0, 10000.0)
    q: float = 1.2
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.morph = _validate_finite("morph", self.morph, 0.0, 1.0)
        self.q = _validate_finite("q", self.q, 0.3, 10.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Morph smoothly between EQ snapshot A and snapshot B."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        wet = dry.copy()
        n_bands = min(len(self.freqs_hz), len(self.gains_a_db), len(self.gains_b_db))
        for i in range(n_bands):
            g = (1.0 - self.morph) * float(self.gains_a_db[i]) + self.morph * float(
                self.gains_b_db[i]
            )
            if abs(g) > 1e-3:
                wet = _apply_biquad(wet, "peak", float(self.freqs_hz[i]), self.q, g, sr)
        return _blend(dry, wet, self.mix)


@dataclass
class FlowEQ(_CallableFX):
    """Dynamic fluid-following multiband EQ."""

    low_gain_db: float = 2.0
    mid_gain_db: float = -1.5
    high_gain_db: float = 2.5
    sensitivity: float = 0.5
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.low_gain_db = _validate_finite(
            "low_gain_db", self.low_gain_db, -18.0, 18.0
        )
        self.mid_gain_db = _validate_finite(
            "mid_gain_db", self.mid_gain_db, -18.0, 18.0
        )
        self.high_gain_db = _validate_finite(
            "high_gain_db", self.high_gain_db, -18.0, 18.0
        )
        self.sensitivity = _validate_finite("sensitivity", self.sensitivity, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply envelope-following dynamic multiband EQ to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        env = np.mean(np.abs(dry), axis=0)
        rms = float(np.sqrt(np.mean(env**2))) + 1e-6
        dyn = float(np.clip(rms * 3.0 * self.sensitivity, 0.0, 1.0))
        wet = _apply_biquad(
            dry, "low_shelf", 180.0, 0.707, self.low_gain_db * (0.5 + 0.5 * dyn), sr
        )
        wet = _apply_biquad(
            wet, "peak", 1200.0, 1.0, self.mid_gain_db * (0.5 + 0.5 * dyn), sr
        )
        wet = _apply_biquad(
            wet, "high_shelf", 5200.0, 0.707, self.high_gain_db * (0.5 + 0.5 * dyn), sr
        )
        return _blend(dry, wet, self.mix)


@dataclass
class FullFilter(_CallableFX):
    """Multimode SVF/ladder filter supporting lp/bp/hp/notch/peak/comb with drive."""

    mode: str = "lp"
    cutoff_hz: float = 1800.0
    resonance: float = 1.2
    gain_db: float = 0.0
    drive: float = 1.0
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.mode = self.mode.strip().lower()
        if self.mode not in {"lp", "bp", "hp", "notch", "peak", "comb"}:
            raise ParameterValidationError(
                f"Unsupported FullFilter mode {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 20.0, 20000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.1, 20.0)
        self.gain_db = _validate_finite("gain_db", self.gain_db, -24.0, 24.0)
        self.drive = _validate_finite("drive", self.drive, 0.25, 12.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply multimode filter with optional oversampled saturation drive."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        if self.drive > 1.001:
            from vibewhl.core.dsp import oversampled_process

            drv = np.float32(self.drive)
            inv_norm = np.float32(1.0 / max(math.tanh(self.drive), 1e-4))
            driven = oversampled_process(
                dry,
                lambda x: (np.tanh(x * drv) * inv_norm).astype(np.float32),
                oversample=self.oversample,
                sample_rate=sr,
                frames_first=True,
            )
        else:
            driven = dry
        if self.mode == "comb":
            d = max(2, round(sr / max(20.0, self.cutoff_hz)))
            fb = float(np.clip((self.resonance - 0.1) / 22.0, 0.0, 0.92))
            wet = np.vstack(
                [_comb_1d(driven[0], d, fb, 0.0), _comb_1d(driven[1], d, fb, 0.0)]
            )
        else:
            wet = _apply_biquad(
                driven, self.mode, self.cutoff_hz, self.resonance, self.gain_db, sr
            )
        return _blend(dry, wet, self.mix)


@dataclass
class PlayableEQ(_CallableFX):
    """MIDI-note-tracked harmonic peaking/comb EQ."""

    midi_note: int = 60
    harmonics: int = 4
    gain_db: float = 5.0
    q: float = 4.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.midi_note = int(
            _validate_finite("midi_note", float(self.midi_note), 12.0, 115.0)
        )
        self.harmonics = int(
            _validate_finite("harmonics", float(self.harmonics), 1.0, 8.0)
        )
        self.gain_db = _validate_finite("gain_db", self.gain_db, -24.0, 24.0)
        self.q = _validate_finite("q", self.q, 0.5, 25.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply MIDI-note-tracked harmonic peaking EQ to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        f0 = 440.0 * (2.0 ** ((self.midi_note - 69) / 12.0))
        wet = dry.copy()
        for h in range(1, self.harmonics + 1):
            fh = f0 * h
            if fh >= 0.45 * sr:
                break
            wet = _apply_biquad(
                wet, "peak", fh, self.q, self.gain_db / math.sqrt(h), sr
            )
        return _blend(dry, wet, self.mix)


@dataclass
class PitchControlEQ(_CallableFX):
    """Fundamental-pitch-tracking dynamic EQ."""

    gain_db: float = 4.5
    harmonics: int = 3
    q: float = 3.5
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.gain_db = _validate_finite("gain_db", self.gain_db, -24.0, 24.0)
        self.harmonics = int(
            _validate_finite("harmonics", float(self.harmonics), 1.0, 6.0)
        )
        self.q = _validate_finite("q", self.q, 0.5, 20.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Track input f0 and apply harmonic dynamic EQ."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        f0 = _estimate_f0_hz(dry, sr)
        wet = dry.copy()
        for h in range(1, self.harmonics + 1):
            fh = f0 * h
            if fh >= 0.45 * sr:
                break
            wet = _apply_biquad(wet, "peak", fh, self.q, self.gain_db / float(h), sr)
        return _blend(dry, wet, self.mix)


@dataclass
class PitchLockFilter(_CallableFX):
    """Pitch-locked resonant filter tracking input f0."""

    mode: str = "lp"
    harmonic_mult: float = 2.0
    q: float = 3.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().lower()
        if self.mode not in {"lp", "bp", "hp", "notch"}:
            raise ParameterValidationError(
                f"Unsupported PitchLockFilter mode {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.harmonic_mult = _validate_finite(
            "harmonic_mult", self.harmonic_mult, 0.25, 16.0
        )
        self.q = _validate_finite("q", self.q, 0.3, 20.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Lock filter cutoff to detected input fundamental times ``harmonic_mult``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        f0 = _estimate_f0_hz(dry, sr)
        cutoff = float(np.clip(f0 * self.harmonic_mult, 40.0, 0.45 * sr))
        wet = _apply_biquad(dry, self.mode, cutoff, self.q, 0.0, sr)
        return _blend(dry, wet, self.mix)


@dataclass
class CenterComb(_CallableFX):
    """Mid/side center-focused stereo comb resonator."""

    freq_hz: float = 240.0
    feedback: float = 0.65
    mid_amount: float = 1.0
    side_amount: float = 0.2
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.freq_hz = _validate_finite("freq_hz", self.freq_hz, 30.0, 6000.0)
        self.feedback = _validate_finite("feedback", self.feedback, -0.95, 0.95)
        self.mid_amount = _validate_finite("mid_amount", self.mid_amount, 0.0, 1.0)
        self.side_amount = _validate_finite("side_amount", self.side_amount, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply M/S center-focused comb resonance to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        mid = 0.5 * (dry[0] + dry[1])
        side = 0.5 * (dry[0] - dry[1])
        d = max(2, round(sr / self.freq_hz))
        mid_c = (1.0 - self.mid_amount) * mid + self.mid_amount * _comb_1d(
            mid, d, self.feedback, 0.0
        )
        side_c = (1.0 - self.side_amount) * side + self.side_amount * _comb_1d(
            side, max(2, d + 3), self.feedback * 0.6, 0.0
        )
        wet = np.vstack([mid_c + side_c, mid_c - side_c]).astype(np.float32)
        return _blend(dry, wet, self.mix)


@dataclass
class CombFilterStereo(_CallableFX):
    """Dual stereo feedforward/feedback comb filter with polarity and damping."""

    freq_l_hz: float = 180.0
    freq_r_hz: float = 184.0
    feedback: float = 0.65
    feedforward: float = 0.35
    damping_hz: float = 6500.0
    invert_right: bool = False
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.freq_l_hz = _validate_finite("freq_l_hz", self.freq_l_hz, 20.0, 8000.0)
        self.freq_r_hz = _validate_finite("freq_r_hz", self.freq_r_hz, 20.0, 8000.0)
        self.feedback = _validate_finite("feedback", self.feedback, -0.95, 0.95)
        self.feedforward = _validate_finite("feedforward", self.feedforward, -1.0, 1.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 400.0, 20000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dual stereo comb filter to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        d_l = max(2, round(sr / self.freq_l_hz))
        d_r = max(2, round(sr / self.freq_r_hz))
        fb_r = -self.feedback if self.invert_right else self.feedback
        y_l = _comb_1d(dry[0], d_l, self.feedback, self.feedforward)
        y_r = _comb_1d(dry[1], d_r, fb_r, self.feedforward)
        wet = _apply_biquad(
            np.vstack([y_l, y_r]), "lp", self.damping_hz, 0.707, 0.0, sr
        )
        return _blend(dry, wet, self.mix)


@dataclass
class EqualLoudness(_CallableFX):
    """ISO-226 Fletcher-Munson equal-loudness contour compensator."""

    reference_phon: float = 80.0
    target_phon: float = 60.0
    amount: float = 1.0

    def __post_init__(self) -> None:
        self.reference_phon = _validate_finite(
            "reference_phon", self.reference_phon, 20.0, 100.0
        )
        self.target_phon = _validate_finite(
            "target_phon", self.target_phon, 20.0, 100.0
        )
        self.amount = _validate_finite("amount", self.amount, 0.0, 1.5)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Compensate spectral balance using ISO-226 equal-loudness contour difference."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        # Approximate ISO-226 bass & presence loudness sensitivity delta
        delta_phon = (self.reference_phon - self.target_phon) / 40.0 * self.amount
        freqs = np.array(
            [
                20.0,
                40.0,
                80.0,
                160.0,
                400.0,
                1000.0,
                2500.0,
                4000.0,
                8000.0,
                16000.0,
                24000.0,
            ]
        )
        # Positive delta (quieter listening) boosts lows and high air relative to 1 kHz
        db_curve = delta_phon * np.array(
            [9.5, 7.2, 4.8, 2.5, 0.7, 0.0, -1.2, -0.8, 1.5, 4.2, 5.0]
        )
        gains = 10.0 ** (np.clip(db_curve, -18.0, 18.0) / 20.0)
        wet = _fft_filter_gain_curve(dry, freqs, gains, sr)
        return AudioBuffer(_sanitize_stereo(wet))


@dataclass
class FilterTableEQ(_CallableFX):
    """Arbitrary drawn frequency-response FIR/FFT table EQ."""

    freqs_hz: tuple[float, ...] = (20.0, 100.0, 500.0, 2000.0, 8000.0, 20000.0)
    gains_db: tuple[float, ...] = (0.0, 2.0, -1.0, 1.5, 3.0, 0.0)
    mix: float = 1.0

    def __post_init__(self) -> None:
        if len(self.freqs_hz) < 2 or len(self.freqs_hz) != len(self.gains_db):
            raise ParameterValidationError(
                "freqs_hz and gains_db must have equal length >= 2",
                code="invalid_fx_parameter",
            )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply drawn frequency-response table via FFT filtering."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        f_arr = np.asarray(self.freqs_hz, dtype=np.float64)
        g_arr = 10.0 ** (
            np.clip(np.asarray(self.gains_db, dtype=np.float64), -36.0, 36.0) / 20.0
        )
        order = np.argsort(f_arr)
        wet = _fft_filter_gain_curve(dry, f_arr[order], g_arr[order], sr)
        return _blend(dry, wet, self.mix)


@dataclass
class Graphic7EQ(_CallableFX):
    """7-band constant-Q graphic equalizer (63, 160, 400, 1k, 2.5k, 6.3k, 16k Hz)."""

    gains_db: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    q: float = 1.414
    mix: float = 1.0

    def __post_init__(self) -> None:
        if len(self.gains_db) != 7:
            raise ParameterValidationError(
                f"Graphic7EQ requires 7 band gains, got {len(self.gains_db)}",
                code="invalid_fx_parameter",
            )
        self.q = _validate_finite("q", self.q, 0.4, 8.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 7-band constant-Q graphic EQ to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        centers = (63.0, 160.0, 400.0, 1000.0, 2500.0, 6300.0, 16000.0)
        wet = dry.copy()
        for fc, g in zip(centers, self.gains_db, strict=True):
            gv = float(np.clip(g, -18.0, 18.0))
            if abs(gv) > 1e-3:
                wet = _apply_biquad(wet, "peak", fc, self.q, gv, sr)
        return _blend(dry, wet, self.mix)


@dataclass
class ProgramEQ(_CallableFX):
    """Pultec-style passive simultaneous boost/attenuate program equalizer."""

    low_freq_hz: float = 60.0
    low_boost_db: float = 3.0
    low_atten_db: float = 1.5
    high_freq_hz: float = 8000.0
    high_boost_db: float = 2.5
    high_atten_db: float = 1.0
    bandwidth: float = 0.7
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.low_freq_hz = _validate_finite(
            "low_freq_hz", self.low_freq_hz, 20.0, 300.0
        )
        self.low_boost_db = _validate_finite(
            "low_boost_db", self.low_boost_db, 0.0, 14.0
        )
        self.low_atten_db = _validate_finite(
            "low_atten_db", self.low_atten_db, 0.0, 14.0
        )
        self.high_freq_hz = _validate_finite(
            "high_freq_hz", self.high_freq_hz, 2000.0, 16000.0
        )
        self.high_boost_db = _validate_finite(
            "high_boost_db", self.high_boost_db, 0.0, 14.0
        )
        self.high_atten_db = _validate_finite(
            "high_atten_db", self.high_atten_db, 0.0, 14.0
        )
        self.bandwidth = _validate_finite("bandwidth", self.bandwidth, 0.3, 4.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply classic Pultec low-end boost+dip and high-end air+attenuation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        wet = dry.copy()
        if self.low_boost_db > 1e-3:
            wet = _apply_biquad(
                wet, "low_shelf", self.low_freq_hz, 0.707, self.low_boost_db, sr
            )
        if self.low_atten_db > 1e-3:
            wet = _apply_biquad(
                wet, "peak", self.low_freq_hz * 2.2, 0.9, -self.low_atten_db, sr
            )
        if self.high_boost_db > 1e-3:
            wet = _apply_biquad(
                wet, "peak", self.high_freq_hz, self.bandwidth, self.high_boost_db, sr
            )
        if self.high_atten_db > 1e-3:
            wet = _apply_biquad(
                wet,
                "high_shelf",
                min(18000.0, self.high_freq_hz * 1.4),
                0.707,
                -self.high_atten_db,
                sr,
            )
        return _blend(dry, wet, self.mix)


@dataclass
class ResonanceSuppressor(_CallableFX):
    """Studio-grade dynamic harsh-resonance spectral suppressor (Hann STFT)."""

    threshold_db: float = -18.0
    depth: float = 0.65
    min_hz: float = 800.0
    max_hz: float = 12000.0
    mix: float = 1.0
    sidechain: AudioBuffer | str | None = None
    attack_ms: float = 10.0
    release_ms: float = 80.0
    sharpness: float = 0.5
    selectivity: float = 0.5
    max_reduction_db: float = 18.0
    stereo_link: float = 0.5
    stereo_mode: Literal["lr", "ms"] = "lr"
    stereo_balance: float = 0.0
    delta: bool = False
    emphasis_bands: tuple[tuple[float, float, float], ...] | None = None
    n_fft: int = 2048
    hop_length: int = 512

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -60.0, 0.0
        )
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.min_hz = _validate_finite("min_hz", self.min_hz, 20.0, 18000.0)
        self.max_hz = _validate_finite("max_hz", self.max_hz, 100.0, 22000.0)
        if self.min_hz >= self.max_hz:
            raise ParameterValidationError(
                f"ResonanceSuppressor min_hz ({self.min_hz}) must be < max_hz ({self.max_hz})"
            )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.attack_ms = _validate_finite("attack_ms", self.attack_ms, 0.1, 500.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 1.0, 2000.0)
        self.sharpness = _validate_finite("sharpness", self.sharpness, 0.0, 1.0)
        self.selectivity = _validate_finite("selectivity", self.selectivity, 0.0, 1.0)
        self.max_reduction_db = _validate_finite(
            "max_reduction_db", self.max_reduction_db, 0.0, 36.0
        )
        self.stereo_link = _validate_finite("stereo_link", self.stereo_link, 0.0, 1.0)
        mode_norm = str(self.stereo_mode).strip().lower()
        if mode_norm not in ("lr", "ms"):
            raise ParameterValidationError(
                f"ResonanceSuppressor stereo_mode must be 'lr' or 'ms', got {self.stereo_mode!r}"
            )
        self.stereo_mode = mode_norm  # type: ignore[assignment]
        self.stereo_balance = _validate_finite(
            "stereo_balance", self.stereo_balance, -1.0, 1.0
        )
        self.delta = bool(self.delta)
        self.n_fft = int(_validate_finite("n_fft", float(self.n_fft), 256.0, 8192.0))
        self.hop_length = int(
            _validate_finite("hop_length", float(self.hop_length), 64.0, 4096.0)
        )
        if self.emphasis_bands is not None:
            norm_bands: list[tuple[float, float, float]] = []
            for item in self.emphasis_bands:
                if len(item) != 3:
                    raise ParameterValidationError(
                        "ResonanceSuppressor emphasis_bands entries must be (freq_hz, q, gain_db)"
                    )
                f_hz = _validate_finite("emphasis_band.freq_hz", item[0], 20.0, 22000.0)
                q_val = _validate_finite("emphasis_band.q", item[1], 0.1, 20.0)
                g_db = _validate_finite("emphasis_band.gain_db", item[2], -24.0, 24.0)
                norm_bands.append((f_hz, q_val, g_db))
            self.emphasis_bands = tuple(norm_bands)

    def process(
        self, buf: AudioBuffer, *, sidechain: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Attenuate narrowband harsh spectral resonances via Hann STFT + log-f prominence."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import istft_stereo_f32, stft_stereo_f32

        dry = buf.data.astype(np.float32, copy=False)
        sr = int(buf.sample_rate)
        n = buf.num_samples
        sc_obj = sidechain if sidechain is not None else self.sidechain
        sc_buf = sc_obj if isinstance(sc_obj, AudioBuffer) else None
        key_in = (
            sc_buf.pad_or_trim(n).data.astype(np.float32, copy=False)
            if (sc_buf is not None and sc_buf.num_samples > 0)
            else dry
        )

        inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
        if self.stereo_mode == "ms":
            proc_in = np.empty_like(dry)
            proc_in[0] = (dry[0] + dry[1]) * inv_sqrt2
            proc_in[1] = (dry[0] - dry[1]) * inv_sqrt2
            if key_in is dry:
                key_proc = proc_in
            else:
                key_proc = np.empty_like(key_in)
                key_proc[0] = (key_in[0] + key_in[1]) * inv_sqrt2
                key_proc[1] = (key_in[0] - key_in[1]) * inv_sqrt2
        else:
            proc_in = dry
            key_proc = key_in

        eff_hop = max(32, min(int(self.hop_length), int(self.n_fft) // 2))
        spec, fft_len = stft_stereo_f32(proc_in, n_fft=int(self.n_fft), hop=eff_hop)
        key_spec = (
            spec
            if key_proc is proc_in
            else stft_stereo_f32(key_proc, n_fft=int(self.n_fft), hop=eff_hop)[0]
        )

        _, n_frames, n_bins = spec.shape
        freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(sr)).astype(np.float64)
        band_mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)

        # Build log-frequency smoothing grid for constant-Q prominence estimation
        pos_bins = np.arange(1, n_bins)
        log_freqs = np.log2(np.maximum(freqs[pos_bins], 1.0))
        n_log = min(256, max(64, n_bins // 2))
        log_grid = np.linspace(float(log_freqs[0]), float(log_freqs[-1]), n_log)
        smooth_width = max(3, round(19 - 12 * self.sharpness)) | 1
        kernel = np.hanning(smooth_width + 2)[1:-1].astype(np.float32)
        kernel /= np.maximum(np.sum(kernel), np.float32(1e-9))

        # Optional per-bin emphasis weight in dB
        emph_db = np.zeros(n_bins, dtype=np.float32)
        if self.emphasis_bands:
            safe_f = np.maximum(freqs, 1.0)
            for f_hz, q_val, g_db in self.emphasis_bands:
                log_dist = np.log2(safe_f / f_hz)
                sigma = max(0.05, 1.0 / (2.0 * q_val))
                emph_db += np.float32(g_db) * np.exp(
                    -0.5 * (log_dist / sigma) ** 2
                ).astype(np.float32)

        mag = np.abs(key_spec).astype(np.float32)
        mag_db = np.float32(20.0) * np.log10(mag + np.float32(1e-7))

        # Compute log-frequency smoothed baseline per channel & frame
        baseline_db = np.empty_like(mag_db)
        baseline_db[:, :, 0] = mag_db[:, :, 0]
        # Vectorized linear interpolation onto log grid and back
        idx_hi = np.clip(
            np.searchsorted(log_freqs, log_grid, side="right"), 1, len(log_freqs) - 1
        )
        idx_lo = idx_hi - 1
        w_log = (
            (log_grid - log_freqs[idx_lo])
            / np.maximum(log_freqs[idx_hi] - log_freqs[idx_lo], 1e-12)
        ).astype(np.float32)

        inv_hi = np.clip(
            np.searchsorted(log_grid, log_freqs, side="right"), 1, n_log - 1
        )
        inv_lo = inv_hi - 1
        w_inv = (
            (log_freqs - log_grid[inv_lo])
            / np.maximum(log_grid[inv_hi] - log_grid[inv_lo], 1e-12)
        ).astype(np.float32)

        pad = smooth_width // 2
        for ch in range(2):
            pos_db = mag_db[ch, :, 1:]  # (n_frames, n_bins - 1)
            on_log = pos_db[:, idx_lo] * (1.0 - w_log) + pos_db[:, idx_hi] * w_log
            # Pad edge values along log-frequency axis and convolve
            padded = np.pad(on_log, ((0, 0), (pad, pad)), mode="edge")
            smoothed = np.zeros_like(on_log)
            for k_i, k_w in enumerate(kernel):
                smoothed += k_w * padded[:, k_i : k_i + n_log]
            baseline_db[ch, :, 1:] = (
                smoothed[:, inv_lo] * (1.0 - w_inv) + smoothed[:, inv_hi] * w_inv
            )

        prom_db = (mag_db - baseline_db) + emph_db[np.newaxis, np.newaxis, :]
        # Frame-relative threshold gate
        frame_peak = np.max(mag_db, axis=2, keepdims=True)
        level_gate = mag_db > (frame_peak + np.float32(self.threshold_db - 18.0))
        prom_thresh = np.float32(1.5 + 8.5 * self.selectivity)
        slope = np.float32(self.depth * (0.65 + 1.35 * self.sharpness))
        raw_gr_db = np.where(
            band_mask[np.newaxis, np.newaxis, :] & level_gate,
            np.clip(
                np.maximum(np.float32(0.0), prom_db - prom_thresh) * slope,
                np.float32(0.0),
                np.float32(self.max_reduction_db),
            ),
            np.float32(0.0),
        )

        # Stereo link + stereo balance
        link = np.float32(self.stereo_link)
        if link > 0.0:
            linked = np.maximum(raw_gr_db[0], raw_gr_db[1])
            gr_db = np.empty_like(raw_gr_db)
            gr_db[0] = (np.float32(1.0) - link) * raw_gr_db[0] + link * linked
            gr_db[1] = (np.float32(1.0) - link) * raw_gr_db[1] + link * linked
        else:
            gr_db = raw_gr_db

        if abs(self.stereo_balance) > 1e-6:
            bal = float(self.stereo_balance)
            gr_db[0] *= np.float32(1.0 - max(0.0, bal))
            gr_db[1] *= np.float32(1.0 - max(0.0, -bal))

        # Asymmetric per-bin attack/release ballistics across STFT frames
        frame_dt = float(eff_hop) / float(sr)
        atk_a = np.float32(math.exp(-frame_dt / max(1e-4, self.attack_ms / 1000.0)))
        rel_a = np.float32(math.exp(-frame_dt / max(1e-4, self.release_ms / 1000.0)))
        one_minus_atk = np.float32(1.0) - atk_a
        one_minus_rel = np.float32(1.0) - rel_a

        env = np.zeros((2, n_bins), dtype=np.float32)
        env_gr = np.empty_like(gr_db)
        for t in range(n_frames):
            cur = gr_db[:, t, :]
            attacking = cur > env
            env = np.where(
                attacking,
                atk_a * env + one_minus_atk * cur,
                rel_a * env + one_minus_rel * cur,
            )
            env_gr[:, t, :] = env

        gain = np.power(np.float32(10.0), -env_gr * np.float32(0.05)).astype(
            np.float32, copy=False
        )
        out_spec = spec * gain
        wet_proc = istft_stereo_f32(out_spec, n, fft_len, hop=eff_hop)

        if self.stereo_mode == "ms":
            wet = np.empty_like(wet_proc)
            wet[0] = (wet_proc[0] + wet_proc[1]) * inv_sqrt2
            wet[1] = (wet_proc[0] - wet_proc[1]) * inv_sqrt2
        else:
            wet = wet_proc

        blended = _blend(dry, wet, self.mix)
        if self.delta:
            return AudioBuffer(
                (dry - blended.data).astype(np.float32, copy=False),
                sample_rate=sr,
            )
        return blended


@dataclass
class WarmLadder(_CallableFX):
    """Nonlinear 4-pole transistor ladder lowpass filter with warm saturation."""

    cutoff_hz: float = 1400.0
    resonance: float = 0.45
    drive: float = 1.8
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 30.0, 18000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.0, 0.95)
        self.drive = _validate_finite("drive", self.drive, 0.5, 10.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply nonlinear 4-pole ladder filter with oversampled tanh transistor saturation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        q = 0.707 + 6.5 * self.resonance
        drv1 = np.float32(self.drive)
        inv_t1 = np.float32(1.0 / max(math.tanh(self.drive), 1e-4))
        x = oversampled_process(
            dry,
            lambda s: (np.tanh(s * drv1) * inv_t1).astype(np.float32),
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        # 2 cascaded 2-pole resonant sections -> 4-pole 24 dB/oct ladder slope
        y = _apply_biquad(x, "lp", self.cutoff_hz, q, 0.0, sr)
        drv2 = np.float32(1.0 + 0.35 * self.drive)
        y = oversampled_process(
            y,
            lambda s: np.tanh(s * drv2).astype(np.float32),
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        y = _apply_biquad(y, "lp", self.cutoff_hz, 0.85, 0.0, sr)
        # Post-filter resonant gain compensation & soft bound
        comp = np.float32(1.0 / (1.0 + 0.45 * self.resonance))
        y = np.clip(y * comp, -1.0, 1.0).astype(np.float32)
        return _blend(dry, y, self.mix)


@dataclass
class AquaFilter(_CallableFX):
    """Liquid resonant aquatic formant/LP filter."""

    cutoff_hz: float = 1100.0
    resonance: float = 2.5
    liquid_depth: float = 0.4
    rate_hz: float = 0.8
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 80.0, 14000.0)
        self.resonance = _validate_finite("resonance", self.resonance, 0.5, 16.0)
        self.liquid_depth = _validate_finite(
            "liquid_depth", self.liquid_depth, 0.0, 1.0
        )
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 12.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply liquid resonant aquatic formant + lowpass filter with analytical Q compensation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        # Analytical Q peak compensation for 2nd-order resonant lowpass
        q_peak = (
            max(
                1.0,
                self.resonance
                / math.sqrt(max(1e-6, 1.0 - 0.5 / (self.resonance * self.resonance))),
            )
            if self.resonance > 0.7071
            else 1.0
        )
        q_comp = np.float32(1.0 / math.sqrt(q_peak))
        y1 = _apply_biquad(dry, "lp", self.cutoff_hz, self.resonance, 0.0, sr) * q_comp
        y2 = _apply_biquad(
            dry,
            "bp",
            min(0.45 * sr, self.cutoff_hz * 1.6),
            self.resonance * 1.3,
            0.0,
            sr,
        )
        lfo = (
            0.5 + 0.5 * self.liquid_depth * np.sin(2.0 * math.pi * self.rate_hz * t)
        ).astype(np.float32)
        wet = y1 * (1.0 - 0.35 * lfo[np.newaxis, :]) + y2 * (0.45 * lfo[np.newaxis, :])
        return _blend(dry, wet, self.mix)


@dataclass
class PanFilter(_CallableFX):
    """Frequency-dependent stereo panning / binaural crossover filter."""

    crossover_hz: float = 800.0
    low_pan: float = -0.25
    high_pan: float = 0.45
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.crossover_hz = _validate_finite(
            "crossover_hz", self.crossover_hz, 80.0, 12000.0
        )
        self.low_pan = _validate_finite("low_pan", self.low_pan, -1.0, 1.0)
        self.high_pan = _validate_finite("high_pan", self.high_pan, -1.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Pan low and high frequency bands independently."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _apply_biquad(dry, "lp", self.crossover_hz, 0.707, 0.0, sr)
        high = dry - low
        lp_angle = 0.25 * math.pi * (self.low_pan + 1.0)
        hp_angle = 0.25 * math.pi * (self.high_pan + 1.0)
        wet = np.zeros_like(dry, dtype=np.float32)
        wet[0] = (
            low[0] * math.cos(lp_angle) * 1.414 + high[0] * math.cos(hp_angle) * 1.414
        )
        wet[1] = (
            low[1] * math.sin(lp_angle) * 1.414 + high[1] * math.sin(hp_angle) * 1.414
        )
        return _blend(dry, wet, self.mix)


@dataclass
class ResonateBank(_CallableFX):
    """Parallel pitched modal resonator bank, chord/scale-tunable (colorbass staple)."""

    midi_notes: tuple[int, ...] = (48, 55, 60, 64, 67, 71)
    q: float = 18.0
    stereo_spread: float = 0.7
    mix: float = 0.65

    def __post_init__(self) -> None:
        if not self.midi_notes:
            raise ParameterValidationError(
                "midi_notes must be non-empty",
                code="invalid_fx_parameter",
            )
        self.q = _validate_finite("q", self.q, 2.0, 60.0)
        self.stereo_spread = _validate_finite(
            "stereo_spread", self.stereo_spread, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Excite a bank of pitched resonant bandpass filters."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        wet = np.zeros_like(dry, dtype=np.float32)
        count = len(self.midi_notes)
        for idx, note in enumerate(self.midi_notes):
            freq = 440.0 * (2.0 ** ((int(note) - 69) / 12.0))
            if freq >= 0.45 * sr:
                continue
            band = _apply_biquad(dry, "bp", freq, self.q, 0.0, sr)
            pan = 0.5 + self.stereo_spread * (
                ((idx / max(1, count - 1)) - 0.5) if count > 1 else 0.0
            )
            wet[0] += band[0] * math.cos(0.5 * math.pi * pan)
            wet[1] += band[1] * math.sin(0.5 * math.pi * pan)
        wet *= 2.5 / math.sqrt(max(1, count))
        return _blend(dry, wet, self.mix)


@dataclass
class ModalBody(_CallableFX):
    """Physical acoustic body modal resonator filter (guitar, cello, marimba, glass)."""

    body_type: str = "acoustic_guitar"
    size: float = 1.0
    damping: float = 0.5
    mix: float = 0.55

    def __post_init__(self) -> None:
        self.body_type = self.body_type.strip().lower()
        if self.body_type not in {
            "acoustic_guitar",
            "cello",
            "marimba",
            "glass",
            "underwater",
        }:
            raise ParameterValidationError(
                f"Unsupported ModalBody type {self.body_type!r}",
                code="invalid_fx_parameter",
            )
        self.size = _validate_finite("size", self.size, 0.4, 2.5)
        self.damping = _validate_finite("damping", self.damping, 0.05, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply physical body modal resonances to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        modes_table: dict[str, tuple[tuple[float, float], ...]] = {
            "acoustic_guitar": ((98.0, 1.0), (205.0, 0.8), (412.0, 0.6), (820.0, 0.4)),
            "cello": ((65.0, 1.0), (145.0, 0.85), (310.0, 0.7), (640.0, 0.45)),
            "marimba": ((180.0, 1.0), (720.0, 0.7), (1650.0, 0.45), (3100.0, 0.25)),
            "glass": ((520.0, 1.0), (1180.0, 0.8), (2420.0, 0.6), (4890.0, 0.4)),
            "underwater": ((120.0, 1.0), (285.0, 0.85), (540.0, 0.55), (960.0, 0.3)),
        }
        q = 4.0 + 18.0 * (1.0 - self.damping)
        wet = np.zeros_like(dry, dtype=np.float32)
        for freq, gain in modes_table[self.body_type]:
            fc = float(np.clip(freq / self.size, 30.0, 0.45 * sr))
            wet += _apply_biquad(dry, "bp", fc, q, 0.0, sr) * gain
        wet *= 0.85
        return _blend(dry, wet, self.mix)


@dataclass
class IRForge(_CallableFX):
    """Procedural impulse-response generator: room/hall/plate/spring/cab/underwater."""

    ir_type: str = "hall"
    duration_s: float = 1.5
    damping_hz: float = 6500.0
    seed: int = 404
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.ir_type = self.ir_type.strip().lower()
        if self.ir_type not in {"room", "hall", "plate", "spring", "cab", "underwater"}:
            raise ParameterValidationError(
                f"Unsupported IRForge ir_type {self.ir_type!r}",
                code="invalid_fx_parameter",
            )
        self.duration_s = _validate_finite("duration_s", self.duration_s, 0.02, 8.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 300.0, 20000.0
        )
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def generate(self, sample_rate: int = SAMPLE_RATE) -> AudioBuffer:
        """Synthesize a deterministic stereo impulse response ``AudioBuffer``."""
        sr = int(sample_rate)
        n = max(64, round(self.duration_s * sr))
        rng = np.random.default_rng(int(self.seed))
        t = np.arange(n, dtype=np.float64) / float(sr)
        if self.ir_type == "cab":
            n = min(n, int(0.06 * sr))
            t = np.arange(n, dtype=np.float64) / float(sr)
            ir = rng.standard_normal((2, n)) * np.exp(-90.0 * t)[np.newaxis, :]
            ir[:, 0] += 1.5
            ir_f = _apply_biquad(
                ir.astype(np.float32), "lp", min(self.damping_hz, 4800.0), 0.9, 0.0, sr
            )
            ir_f = _apply_biquad(ir_f, "hp", 85.0, 0.707, 0.0, sr)
        elif self.ir_type == "spring":
            chirp = np.sin(2.0 * math.pi * 1500.0 * t * np.exp(-3.5 * t))
            env = np.exp(-6.907755 * t / max(self.duration_s, 0.05))
            ir = (
                0.55 * rng.standard_normal((2, n)) + 0.45 * chirp[np.newaxis, :]
            ) * env[np.newaxis, :]
            ir_f = _apply_biquad(
                ir.astype(np.float32), "lp", self.damping_hz, 0.707, 0.0, sr
            )
        elif self.ir_type == "underwater":
            env = (1.0 - np.exp(-12.0 * t)) * np.exp(
                -6.907755 * t / max(self.duration_s, 0.05)
            )
            ir = rng.standard_normal((2, n)) * env[np.newaxis, :]
            ir_f = _apply_biquad(
                ir.astype(np.float32), "lp", min(self.damping_hz, 2200.0), 1.2, 0.0, sr
            )
        else:
            decay_scale = {"room": 0.45, "hall": 1.0, "plate": 0.75}[self.ir_type]
            env = np.exp(-6.907755 * t / max(0.05, self.duration_s * decay_scale))
            ir = rng.standard_normal((2, n)) * env[np.newaxis, :]
            ir_f = _apply_biquad(
                ir.astype(np.float32), "lp", self.damping_hz, 0.707, 0.0, sr
            )
        norm = float(np.sqrt(np.sum(ir_f**2) / 2.0)) + 1e-6
        return AudioBuffer(_sanitize_stereo(ir_f / norm))

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Convolve ``buf`` directly with the forged impulse response."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        ir = self.generate(sample_rate=buf.sample_rate)
        return IRConvolve(
            ir=ir,
            mix=0.45,
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
        ).process(buf)


@dataclass
class IRConvolve:
    """Partitioned FFT stereo impulse-response convolver."""

    ir: AudioBuffer | None = None
    ir_type: str = "room"
    mix: float = 0.5
    normalize_ir: bool = True
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    def process(self, buf: AudioBuffer, ir: AudioBuffer | None = None) -> AudioBuffer:
        """Convolve ``buf`` with ``ir`` (or procedurally forged fallback IR)."""
        from scipy.signal import fftconvolve

        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        active_ir = ir if ir is not None else self.ir
        if active_ir is None:
            active_ir = IRForge(ir_type=self.ir_type, duration_s=0.6).generate(
                sample_rate=sr
            )
        ir_data = active_ir.data.astype(np.float64, copy=False)
        if self.normalize_ir and ir_data.shape[1] > 0:
            # Unity-peak FFT normalization (n_fft >= 2 * ir_len) prevents resonant boost
            n_fft = 1 << math.ceil(math.log2(max(64, 2 * ir_data.shape[1])))
            max_mag = float(np.max(np.abs(np.fft.rfft(ir_data, n=n_fft, axis=-1))))
            ir_data = ir_data / max(max_mag, 1e-6)
        n = buf.num_samples
        if self.preserve_tail:
            max_tail = max(0, ir_data.shape[1] - 1)
            if self.tail_sec is not None:
                tail_n = min(max_tail, round(self.tail_sec * sr))
            else:
                tail_n = min(max_tail, round(16.0 * sr))
            out_n = n + tail_n
            dry_ext = (
                np.pad(dry, ((0, 0), (0, tail_n)), mode="constant")
                if tail_n > 0
                else dry
            )
        else:
            out_n = n
            dry_ext = dry
        wet = np.zeros((2, out_n), dtype=np.float32)
        for ch in range(2):
            conv = fftconvolve(dry[ch].astype(np.float64), ir_data[ch], mode="full")
            take = min(out_n, conv.shape[0])
            wet[ch, :take] = conv[:take].astype(np.float32)
        fade_n = min(out_n, round(0.02 * sr))
        if fade_n > 1 and (
            not self.preserve_tail or out_n < n + max(0, ir_data.shape[1] - 1)
        ):
            fade = (
                0.5
                * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            ).astype(np.float32)
            wet[:, -fade_n:] *= fade[np.newaxis, :]
        return _blend(dry_ext, wet, self.mix)

    def __call__(self, buf: AudioBuffer, ir: AudioBuffer | None = None) -> AudioBuffer:
        return self.process(buf, ir=ir)


@dataclass
class CepstralIR:
    """Minimum-phase cepstral impulse-response extractor and convolver."""

    ir: AudioBuffer | None = None
    ir_len: int = 512
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.ir_len = int(_validate_finite("ir_len", float(self.ir_len), 32.0, 8192.0))
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @staticmethod
    def extract_minimum_phase_ir(source: AudioBuffer, ir_len: int = 512) -> AudioBuffer:
        """Extract a minimum-phase impulse response from ``source`` via real cepstrum."""
        n_fft = 1 << math.ceil(math.log2(max(64, ir_len * 2)))
        out = np.zeros((2, ir_len), dtype=np.float32)
        for ch in range(2):
            seg = source.data[ch, : min(source.num_samples, n_fft)].astype(np.float64)
            spec = np.fft.rfft(seg, n=n_fft)
            log_mag = np.log(np.maximum(np.abs(spec), 1e-7))
            ceps = np.fft.irfft(log_mag, n=n_fft)
            # Causal minimum-phase lifter
            win = np.zeros(n_fft, dtype=np.float64)
            win[0] = 1.0
            win[1 : n_fft // 2] = 2.0
            win[n_fft // 2] = 1.0
            min_phase_spec = np.exp(np.fft.rfft(ceps * win, n=n_fft))
            mp_ir = np.fft.irfft(min_phase_spec, n=n_fft)[:ir_len]
            # Unity-peak FFT normalization (n_fft >= 2 * ir_len)
            peak_mag = float(np.max(np.abs(np.fft.rfft(mp_ir, n=n_fft))))
            mp_ir = mp_ir / max(peak_mag, 1e-6)
            out[ch] = mp_ir.astype(np.float32)
        return AudioBuffer(_sanitize_stereo(out))

    def process(self, buf: AudioBuffer, ir: AudioBuffer | None = None) -> AudioBuffer:
        """Extract minimum-phase cepstral IR and convolve ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        source = ir if ir is not None else (self.ir if self.ir is not None else buf)
        mp_ir = self.extract_minimum_phase_ir(source, ir_len=self.ir_len)
        return IRConvolve(ir=mp_ir, mix=self.mix, normalize_ir=True).process(buf)

    def __call__(self, buf: AudioBuffer, ir: AudioBuffer | None = None) -> AudioBuffer:
        return self.process(buf, ir=ir)
