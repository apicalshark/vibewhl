"""Clean-room Aquanode filters, EQs, resonators, and convolution FX processors.

All processors operate deterministically on canonical ``(2, N)`` float32
``AudioBuffer`` objects at 48 kHz with lazy ``scipy`` imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError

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
    return AudioBuffer(_sanitize_stereo((1.0 - m) * dry + m * wet))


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
    """Apply an arbitrary frequency-response magnitude curve via real FFT."""
    n = x.shape[1]
    n_fft = 1 << math.ceil(math.log2(max(64, n)))
    bin_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    curve = np.interp(bin_freqs, freqs_hz, gains_lin)
    out = np.zeros_like(x, dtype=np.float32)
    for ch in range(2):
        spec = np.fft.rfft(x[ch].astype(np.float64), n=n_fft)
        out[ch] = np.fft.irfft(spec * curve, n=n_fft)[:n].astype(np.float32)
    return out


def _comb_1d(
    x: np.ndarray, delay_samples: int, feedback: float, feedforward: float
) -> np.ndarray:
    from vibewhl.core.dsp import feedback_comb_1d

    return feedback_comb_1d(x, delay_samples, feedback, feedforward)


@dataclass
class BandpassModulator:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class AutoMorphEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class FlowEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class FullFilter:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class PlayableEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class PitchControlEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class PitchLockFilter:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class CenterComb:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class CombFilterStereo:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class EqualLoudness:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class FilterTableEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Graphic7EQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ProgramEQ:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ResonanceSuppressor:
    """Dynamic harsh-resonance spectral suppressor."""

    threshold_db: float = -18.0
    depth: float = 0.65
    min_hz: float = 800.0
    max_hz: float = 12000.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -60.0, 0.0
        )
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.min_hz = _validate_finite("min_hz", self.min_hz, 100.0, 16000.0)
        self.max_hz = _validate_finite("max_hz", self.max_hz, 500.0, 22000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Attenuate narrowband harsh spectral peaks exceeding local median."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        n_fft = 1 << math.ceil(math.log2(max(64, n)))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        band_mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        thresh_lin = 10.0 ** (self.threshold_db / 20.0)
        wet = np.zeros_like(dry, dtype=np.float32)
        kernel = np.ones(15, dtype=np.float64) / 15.0
        for ch in range(2):
            spec = np.fft.rfft(dry[ch].astype(np.float64), n=n_fft)
            mag = np.abs(spec)
            smooth = np.convolve(mag, kernel, mode="same") + 1e-9
            peak_ratio = mag / smooth
            excess = np.maximum(0.0, peak_ratio - 1.6)
            active = band_mask & (mag > thresh_lin * np.max(mag) * 0.05)
            atten = np.where(active, 1.0 / (1.0 + self.depth * excess), 1.0)
            wet[ch] = np.fft.irfft(spec * atten, n=n_fft)[:n].astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class WarmLadder:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class AquaFilter:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class PanFilter:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ResonateBank:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ModalBody:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class IRForge:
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

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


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
    _cached_min_phase: np.ndarray | None = field(default=None, init=False, repr=False)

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
