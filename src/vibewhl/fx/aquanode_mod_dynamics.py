"""Clean-room Aquanode distortion, modulation, glitch, vocoder, dynamics, utility, and pitch FX.

All 32 processors operate deterministically on canonical ``(2, N)`` float32
``AudioBuffer`` objects at 48 kHz with lazy ``scipy`` imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "AlphaBetaFX",
    "AnyFM",
    "AquaChorus",
    "BandSplitter",
    "Circulator",
    "ClipFold",
    "ClipPreserve",
    "Ensemble",
    "FETComp",
    "LiquidChorus",
    "LivePitchFormant",
    "NoiseExciter",
    "NyquistFolder",
    "OptoComp",
    "PhorestPhaser",
    "PrecisionUtility",
    "QuadratureStereo",
    "Reverser",
    "Rotary",
    "SRReduce",
    "SidechainComp",
    "SineRetuner",
    "SplineFolder",
    "StereoPhaser",
    "Stutter",
    "TapElectric",
    "TapeStop",
    "TapeWobble",
    "ThreeBandComp",
    "TranceGate",
    "VitaFX",
    "VocodeBank",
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


def _one_pole_lp(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(cutoff_hz, 15.0, 0.45 * sr))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    return lfilter([1.0 - a], [1.0, -a], x.astype(np.float64), axis=-1).astype(
        np.float32
    )


def _one_pole_hp(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return (x - _one_pole_lp(x, cutoff_hz, sr)).astype(np.float32)


def _biquad_bp(x: np.ndarray, freq_hz: float, q: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.46 * sr))
    qv = float(np.clip(q, 0.2, 25.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array(
        [1.0, (-2.0 * math.cos(w0)) / a0, (1.0 - alpha) / a0], dtype=np.float64
    )
    return lfilter(b, a, x.astype(np.float64), axis=-1).astype(np.float32)


def _frac_delay(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    idx = np.arange(n, dtype=np.float64) - delay_samples
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0
    v0 = (i0 >= 0) & (i0 < n)
    v1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    c0 = np.clip(i0, 0, max(0, n - 1))
    c1 = np.clip(i0 + 1, 0, max(0, n - 1))
    if x.ndim == 1:
        y0 = np.where(v0, x[c0], 0.0)
        y1 = np.where(v1, x[c1], 0.0)
        return ((1.0 - frac) * y0 + frac * y1).astype(np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    for ch in range(x.shape[0]):
        y0 = np.where(v0, x[ch, c0], 0.0)
        y1 = np.where(v1, x[ch, c1], 0.0)
        out[ch] = ((1.0 - frac) * y0 + frac * y1).astype(np.float32)
    return out


def _envelope_follow(
    x: np.ndarray, attack_ms: float, release_ms: float, sr: int
) -> np.ndarray:
    """Fast vectorized RMS/peak envelope follower using two-scale smoothing."""
    from scipy.signal import lfilter

    rect = (
        np.max(np.abs(x.astype(np.float64)), axis=0)
        if x.ndim == 2
        else np.abs(x.astype(np.float64))
    )
    a_att = math.exp(-1.0 / max(1.0, attack_ms * 0.001 * sr))
    a_rel = math.exp(-1.0 / max(1.0, release_ms * 0.001 * sr))
    fast = lfilter([1.0 - a_att], [1.0, -a_att], rect)
    slow = lfilter([1.0 - a_rel], [1.0, -a_rel], rect)
    return np.maximum(fast, slow).astype(np.float64)


def _allpass_notch_chain(
    x_ch: np.ndarray, lfo_hz: np.ndarray, stages: int, sr: int
) -> np.ndarray:
    """Per-sample time-varying cascaded 1st-order allpass phaser."""
    from vibewhl.core.dsp import cascaded_allpass1_modulated

    fc = np.clip(lfo_hz.astype(np.float64), 30.0, 0.44 * float(sr))
    t_w = np.tan(math.pi * fc / float(sr))
    a_coeffs = np.clip((t_w - 1.0) / (t_w + 1.0), -0.99, 0.99)
    y_ap = cascaded_allpass1_modulated(
        x_ch.astype(np.float64)[np.newaxis, :],
        a_coeffs[np.newaxis, :],
        max(1, int(stages)),
    )[0]
    return (0.5 * (x_ch.astype(np.float64) + y_ap)).astype(np.float32)


# ---------------------------------------------------------------------------
# Distortion / Lo-Fi (6)
# ---------------------------------------------------------------------------


@dataclass
class ClipPreserve:
    """Harmonic-preserving soft/hard clipper with optional loudness compensation."""

    threshold_db: float = -3.0
    knee: float = 0.35
    drive_db: float = 4.0
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -36.0, 0.0
        )
        self.knee = _validate_finite("knee", self.knee, 0.0, 1.0)
        self.drive_db = _validate_finite("drive_db", self.drive_db, -12.0, 36.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply harmonic-preserving oversampled soft/hard clipping to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        thresh = np.float32(10.0 ** (self.threshold_db / 20.0))
        inv_thresh = np.float32(1.0 / max(float(thresh), 1e-6))
        drive = np.float32(10.0 ** (self.drive_db / 20.0))
        knee = np.float32(self.knee)
        one_m_knee = np.float32(1.0 - self.knee)

        def _clip_stage(sig: np.ndarray) -> np.ndarray:
            x = sig * drive
            hard = np.clip(x, -thresh, thresh)
            soft = thresh * np.tanh(x * inv_thresh)
            return (one_m_knee * hard + knee * soft).astype(np.float32)

        wet = oversampled_process(
            dry,
            _clip_stage,
            oversample=self.oversample,
            sample_rate=buf.sample_rate,
            frames_first=True,
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SplineFolder:
    """Cubic-spline smooth wavefolder."""

    drive: float = 3.0
    folds: float = 2.0
    symmetry: float = 0.0
    mix: float = 1.0
    oversample: int = 8

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.25, 16.0)
        self.folds = _validate_finite("folds", self.folds, 0.5, 8.0)
        self.symmetry = _validate_finite("symmetry", self.symmetry, -0.5, 0.5)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply oversampled smooth cubic-spline triangle wavefolding with DC blocker."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from scipy.signal import butter

        from vibewhl.core.dsp import oversampled_process, safe_sosfilt

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        drv = float(self.drive)
        sym = float(self.symmetry)
        half_pi_folds = 0.5 * math.pi * float(self.folds)
        two_over_pi = 2.0 / math.pi

        def _fold_stage(sig: np.ndarray) -> np.ndarray:
            x = sig.astype(np.float64) * drv + sym
            tri = two_over_pi * np.arcsin(np.sin(half_pi_folds * x))
            return (1.5 * tri - 0.5 * (tri**3)).astype(np.float32)

        wet = oversampled_process(
            dry,
            _fold_stage,
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        # 20 Hz 2nd-order Butterworth HPF DC blocker (removes symmetry/asymmetry DC)
        dc_sos = butter(2, 20.0, btype="highpass", fs=float(sr), output="sos")
        wet = safe_sosfilt(dc_sos, wet.astype(np.float64), axis=-1).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class NyquistFolder:
    """Aliasing Nyquist wavefolder for crunchy digital harmonic foldback."""

    drive: float = 4.0
    fold_threshold: float = 0.5
    downsample: int = 2
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.drive = _validate_finite("drive", self.drive, 0.5, 20.0)
        self.fold_threshold = _validate_finite(
            "fold_threshold", self.fold_threshold, 0.05, 1.0
        )
        self.downsample = int(
            _validate_finite("downsample", float(self.downsample), 1.0, 16.0)
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply aliasing Nyquist wavefolding."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        x = dry.astype(np.float64) * self.drive
        t = self.fold_threshold
        # Modulo saw/triangle foldback
        folded = np.abs(np.mod(x + t, 4.0 * t) - 2.0 * t) - t
        folded = folded / max(t, 1e-6)
        if self.downsample > 1:
            idx = (np.arange(n) // self.downsample) * self.downsample
            folded = folded[:, idx]
        return _blend(dry, folded.astype(np.float32), self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ClipFold:
    """Hybrid clip-and-fold waveshaper."""

    drive: float = 3.5
    fold_blend: float = 0.5
    ceiling: float = 0.95
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.25, 20.0)
        self.fold_blend = _validate_finite("fold_blend", self.fold_blend, 0.0, 1.0)
        self.ceiling = _validate_finite("ceiling", self.ceiling, 0.1, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Blend oversampled soft clipping with sinusoidal wavefolding."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        drv = np.float32(self.drive)
        fb = np.float32(self.fold_blend)
        one_m_fb = np.float32(1.0 - self.fold_blend)
        ceil = np.float32(self.ceiling)
        half_pi = np.float32(0.5 * math.pi)

        def _clipfold_stage(sig: np.ndarray) -> np.ndarray:
            x = sig * drv
            clipped = np.tanh(x)
            folded = np.sin(half_pi * x)
            return (ceil * (one_m_fb * clipped + fb * folded)).astype(np.float32)

        wet = oversampled_process(
            dry,
            _clipfold_stage,
            oversample=self.oversample,
            sample_rate=buf.sample_rate,
            frames_first=True,
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SRReduce:
    """Sample-rate and bit-depth lo-fi reducer."""

    target_sr: float = 12000.0
    bits: float = 8.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.target_sr = _validate_finite("target_sr", self.target_sr, 500.0, 48000.0)
        self.bits = _validate_finite("bits", self.bits, 1.0, 24.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply sample-and-hold rate reduction and uniform bit-depth quantization."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        step = max(1.0, float(buf.sample_rate) / self.target_sr)
        idx = np.clip((np.floor(np.arange(n) / step) * step).astype(np.int64), 0, n - 1)
        wet = dry[:, idx].astype(np.float64)
        levels = max(2.0, 2.0 ** (self.bits - 1.0))
        wet = np.round(wet * levels) / levels
        return _blend(dry, wet.astype(np.float32), self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class NoiseExciter:
    """Envelope-following shaped noise exciter."""

    amount: float = 0.25
    cutoff_hz: float = 4500.0
    color: str = "bright"
    mix: float = 1.0
    seed: int = 303

    def __post_init__(self) -> None:
        self.amount = _validate_finite("amount", self.amount, 0.0, 2.0)
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 200.0, 18000.0)
        self.color = self.color.strip().lower()
        if self.color not in {"bright", "pink", "band"}:
            raise ParameterValidationError(
                f"Unsupported NoiseExciter color {self.color!r}",
                code="invalid_fx_parameter",
            )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Add envelope-modulated shaped noise to excite transients and air."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        env = _envelope_follow(dry, 2.0, 60.0, sr).astype(np.float32)
        rng = np.random.default_rng(int(self.seed))
        noise = rng.standard_normal(dry.shape).astype(np.float32) * 0.25
        if self.color == "bright":
            shaped = _one_pole_hp(noise, self.cutoff_hz, sr)
        elif self.color == "pink":
            shaped = _one_pole_lp(noise, self.cutoff_hz, sr)
        else:
            shaped = _biquad_bp(noise, self.cutoff_hz, 1.5, sr)
        wet = dry + self.amount * shaped * env[np.newaxis, :]
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------------
# Modulation / Space (10)
# ---------------------------------------------------------------------------


@dataclass
class LiquidChorus:
    """Multi-voice smooth liquid stereo chorus."""

    rate_hz: float = 0.55
    depth_ms: float = 4.0
    voices: int = 3
    mix: float = 0.5

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 10.0)
        self.depth_ms = _validate_finite("depth_ms", self.depth_ms, 0.2, 20.0)
        self.voices = int(_validate_finite("voices", float(self.voices), 1.0, 6.0))
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply multi-voice liquid stereo chorus."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        wet = np.zeros_like(dry, dtype=np.float32)
        for v in range(self.voices):
            ph = 2.0 * math.pi * v / float(self.voices)
            d_l = (
                (
                    10.0
                    + 2.0 * v
                    + self.depth_ms * np.sin(2.0 * math.pi * self.rate_hz * t + ph)
                )
                * 0.001
                * sr
            )
            d_r = (
                (
                    11.0
                    + 2.0 * v
                    + self.depth_ms
                    * np.sin(2.0 * math.pi * self.rate_hz * t + ph + 0.5 * math.pi)
                )
                * 0.001
                * sr
            )
            wet[0] += _frac_delay(dry[0], d_l) / float(self.voices)
            wet[1] += _frac_delay(dry[1], d_r) / float(self.voices)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class AquaChorus:
    """Underwater dark-damped resonant stereo chorus."""

    rate_hz: float = 0.42
    depth_ms: float = 5.5
    damping_hz: float = 3200.0
    mix: float = 0.55

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 8.0)
        self.depth_ms = _validate_finite("depth_ms", self.depth_ms, 0.2, 25.0)
        self.damping_hz = _validate_finite(
            "damping_hz", self.damping_hz, 400.0, 18000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dark-damped underwater stereo chorus."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        chorused = LiquidChorus(
            rate_hz=self.rate_hz, depth_ms=self.depth_ms, voices=4, mix=1.0
        ).process(buf)
        wet = _one_pole_lp(chorused.data, self.damping_hz, buf.sample_rate)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class PhorestPhaser:
    """Multi-stage organic allpass phaser."""

    rate_hz: float = 0.45
    min_hz: float = 220.0
    max_hz: float = 2400.0
    stages: int = 6
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.02, 12.0)
        self.min_hz = _validate_finite("min_hz", self.min_hz, 40.0, 6000.0)
        self.max_hz = _validate_finite("max_hz", self.max_hz, 100.0, 16000.0)
        self.stages = int(_validate_finite("stages", float(self.stages), 2.0, 12.0))
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply multi-stage organic phaser sweep."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        lo = min(self.min_hz, self.max_hz)
        hi = max(self.min_hz + 20.0, self.max_hz)
        lfo_l = lo + (hi - lo) * (0.5 + 0.5 * np.sin(2.0 * math.pi * self.rate_hz * t))
        lfo_r = lo + (hi - lo) * (
            0.5 + 0.5 * np.sin(2.0 * math.pi * self.rate_hz * t + 0.8)
        )
        wet = np.vstack(
            [
                _allpass_notch_chain(dry[0], lfo_l, self.stages, sr),
                _allpass_notch_chain(dry[1], lfo_r, self.stages, sr),
            ]
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class StereoPhaser:
    """Quadrature stereo phaser with configurable L/R phase offset."""

    rate_hz: float = 0.7
    center_hz: float = 1100.0
    depth: float = 0.7
    stereo_phase_deg: float = 90.0
    stages: int = 4
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.02, 12.0)
        self.center_hz = _validate_finite("center_hz", self.center_hz, 80.0, 10000.0)
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.stereo_phase_deg = _validate_finite(
            "stereo_phase_deg", self.stereo_phase_deg, 0.0, 360.0
        )
        self.stages = int(_validate_finite("stages", float(self.stages), 2.0, 10.0))
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply quadrature stereo phaser to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        lo = max(60.0, self.center_hz * (1.0 - 0.7 * self.depth))
        hi = min(0.42 * sr, self.center_hz * (1.0 + 1.2 * self.depth))
        rad = math.radians(self.stereo_phase_deg)
        lfo_l = lo + (hi - lo) * (0.5 + 0.5 * np.sin(2.0 * math.pi * self.rate_hz * t))
        lfo_r = lo + (hi - lo) * (
            0.5 + 0.5 * np.sin(2.0 * math.pi * self.rate_hz * t + rad)
        )
        wet = np.vstack(
            [
                _allpass_notch_chain(dry[0], lfo_l, self.stages, sr),
                _allpass_notch_chain(dry[1], lfo_r, self.stages, sr),
            ]
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Circulator:
    """Rotating stereo/quad allpass spatial circulator."""

    rate_hz: float = 0.6
    depth: float = 0.75
    mix: float = 0.7

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.02, 15.0)
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Rotate stereo image continuously with quadrature phase + micro-delay."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        theta = 2.0 * math.pi * self.rate_hz * t
        c = np.cos(theta).astype(np.float32)
        s = np.sin(theta).astype(np.float32)
        rot_l = c * dry[0] - s * dry[1]
        rot_r = s * dry[0] + c * dry[1]
        d_l = (2.0 + 1.5 * self.depth * (0.5 + 0.5 * np.sin(theta))) * 0.001 * sr
        d_r = (2.0 + 1.5 * self.depth * (0.5 + 0.5 * np.cos(theta))) * 0.001 * sr
        wet = np.vstack([_frac_delay(rot_l, d_l), _frac_delay(rot_r, d_r)])
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Ensemble:
    """3-phase BBD string ensemble chorus."""

    rate_hz: float = 0.65
    vibrato_hz: float = 5.8
    depth_ms: float = 3.5
    mix: float = 0.65

    def __post_init__(self) -> None:
        self.rate_hz = _validate_finite("rate_hz", self.rate_hz, 0.05, 6.0)
        self.vibrato_hz = _validate_finite("vibrato_hz", self.vibrato_hz, 1.0, 12.0)
        self.depth_ms = _validate_finite("depth_ms", self.depth_ms, 0.2, 15.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply classic 3-phase (0/120/240 deg) BBD string ensemble modulation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        wet = np.zeros_like(dry, dtype=np.float32)
        for k in range(3):
            ph = 2.0 * math.pi * k / 3.0
            mod = self.depth_ms * (
                0.75 * np.sin(2.0 * math.pi * self.rate_hz * t + ph)
                + 0.25 * np.sin(2.0 * math.pi * self.vibrato_hz * t + ph)
            )
            d = np.maximum(1.0, (8.0 + mod) * 0.001 * sr)
            sig = _frac_delay(dry, d)
            pan = (k + 0.5) / 3.0
            wet[0] += sig[0] * math.cos(0.5 * math.pi * pan) * 0.65
            wet[1] += sig[1] * math.sin(0.5 * math.pi * pan) * 0.65
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Rotary:
    """Horn + drum Leslie rotary speaker cabinet."""

    horn_rate_hz: float = 5.5
    drum_rate_hz: float = 0.8
    crossover_hz: float = 800.0
    depth: float = 0.7
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.horn_rate_hz = _validate_finite(
            "horn_rate_hz", self.horn_rate_hz, 0.1, 15.0
        )
        self.drum_rate_hz = _validate_finite(
            "drum_rate_hz", self.drum_rate_hz, 0.1, 10.0
        )
        self.crossover_hz = _validate_finite(
            "crossover_hz", self.crossover_hz, 200.0, 4000.0
        )
        self.depth = _validate_finite("depth", self.depth, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply dual-rotor horn/drum Leslie amplitude + Doppler modulation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        drum = _one_pole_lp(dry, self.crossover_hz, sr)
        horn = dry - drum
        h_ang = 2.0 * math.pi * self.horn_rate_hz * t
        d_ang = 2.0 * math.pi * self.drum_rate_hz * t
        h_l = _frac_delay(
            horn[0], (2.5 + 1.2 * self.depth * np.sin(h_ang)) * 0.001 * sr
        ) * (1.0 + 0.35 * self.depth * np.cos(h_ang)).astype(np.float32)
        h_r = _frac_delay(
            horn[1], (2.5 - 1.2 * self.depth * np.sin(h_ang)) * 0.001 * sr
        ) * (1.0 - 0.35 * self.depth * np.cos(h_ang)).astype(np.float32)
        d_l = drum[0] * (1.0 + 0.25 * self.depth * np.sin(d_ang)).astype(np.float32)
        d_r = drum[1] * (1.0 - 0.25 * self.depth * np.sin(d_ang)).astype(np.float32)
        wet = np.vstack([h_l + d_l, h_r + d_r]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class TapeWobble:
    """Analog tape wow, flutter, pitch drift, and subtle hiss."""

    wow_depth_ms: float = 2.5
    flutter_depth_ms: float = 0.5
    hiss_db: float = -54.0
    tone_hz: float = 9500.0
    mix: float = 1.0
    seed: int = 505

    def __post_init__(self) -> None:
        self.wow_depth_ms = _validate_finite(
            "wow_depth_ms", self.wow_depth_ms, 0.0, 20.0
        )
        self.flutter_depth_ms = _validate_finite(
            "flutter_depth_ms", self.flutter_depth_ms, 0.0, 5.0
        )
        self.hiss_db = _validate_finite("hiss_db", self.hiss_db, -96.0, -12.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 800.0, 20000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tape wow/flutter pitch drift, warm rolloff, and subtle hiss."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        delay_ms = (
            6.0
            + self.wow_depth_ms * np.sin(2.0 * math.pi * 0.72 * t)
            + self.flutter_depth_ms * np.sin(2.0 * math.pi * 6.8 * t + 0.4)
        )
        wet = _frac_delay(dry, np.maximum(1.0, delay_ms * 0.001 * sr))
        wet = _one_pole_lp(wet, self.tone_hz, sr)
        rng = np.random.default_rng(int(self.seed))
        hiss = rng.standard_normal(dry.shape).astype(np.float32) * (
            10.0 ** (self.hiss_db / 20.0)
        )
        return _blend(dry, wet + hiss, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class TapElectric:
    """Tape-delay plus electric-piano stereo autopan tremolo and vibrato."""

    delay_ms: float = 240.0
    feedback: float = 0.35
    tremolo_hz: float = 4.2
    tremolo_depth: float = 0.45
    mix: float = 0.6

    def __post_init__(self) -> None:
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 1500.0)
        self.feedback = _validate_finite("feedback", self.feedback, 0.0, 0.9)
        self.tremolo_hz = _validate_finite("tremolo_hz", self.tremolo_hz, 0.1, 16.0)
        self.tremolo_depth = _validate_finite(
            "tremolo_depth", self.tremolo_depth, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply electric-piano stereo tremolo into warm tape delay."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        trem_l = (
            1.0
            - 0.5
            * self.tremolo_depth
            * (1.0 + np.sin(2.0 * math.pi * self.tremolo_hz * t))
        ).astype(np.float32)
        trem_r = (
            1.0
            - 0.5
            * self.tremolo_depth
            * (1.0 - np.sin(2.0 * math.pi * self.tremolo_hz * t))
        ).astype(np.float32)
        mod = np.vstack([dry[0] * trem_l, dry[1] * trem_r])
        d = max(1, round(self.delay_ms * 0.001 * sr))
        wet = mod.copy()
        gain = self.feedback
        tap = d
        while tap < n and gain > 1e-3:
            wet[:, tap:] += _one_pole_lp(mod[:, : n - tap], 4200.0, sr) * gain
            tap += d
            gain *= self.feedback
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class QuadratureStereo:
    """Hilbert quadrature stereo widener and frequency shifter."""

    shift_hz: float = 0.0
    width: float = 0.65
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.shift_hz = _validate_finite("shift_hz", self.shift_hz, -500.0, 500.0)
        self.width = _validate_finite("width", self.width, 0.0, 1.5)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply Hilbert analytic-signal quadrature stereo widening / frequency shift."""
        from scipy.signal import hilbert

        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        t = np.arange(buf.num_samples, dtype=np.float64) / float(sr)
        an_l = hilbert(dry[0].astype(np.float64))
        an_r = hilbert(dry[1].astype(np.float64))
        if abs(self.shift_hz) > 1e-4:
            rot = np.exp(1j * 2.0 * math.pi * self.shift_hz * t)
            an_l = an_l * rot
            an_r = an_r * np.conj(rot)
        wet_l = an_l.real + 0.35 * self.width * an_r.imag
        wet_r = an_r.real - 0.35 * self.width * an_l.imag
        wet = np.vstack([wet_l, wet_r]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ---------------------------------------------------------------------------
# Glitch / Gate / Vocoder / Multi-FX (8)
# ---------------------------------------------------------------------------


@dataclass
class TapeStop:
    """Decelerating tape brake or accelerating tape start."""

    mode: str = "stop"
    curve: float = 2.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().lower()
        if self.mode not in {"stop", "start"}:
            raise ParameterValidationError(
                f"TapeStop mode must be 'stop' or 'start', got {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.curve = _validate_finite("curve", self.curve, 0.5, 5.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply tape brake deceleration or tape spin-up acceleration."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        speed = (1.0 - u) ** self.curve if self.mode == "stop" else (u**self.curve)
        pos = np.cumsum(speed)
        if pos[-1] > 0.0:
            pos = pos * (float(n - 1) / max(pos[-1], float(n - 1)))
        pos = np.clip(pos, 0.0, float(n - 1))
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        f = (pos - i0).astype(np.float32)
        wet = ((1.0 - f) * dry[:, i0] + f * dry[:, i1]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Stutter:
    """Rhythmic micro-loop stutter effect."""

    bpm: float = 120.0
    division_beats: float = 0.125
    probability: float = 0.5
    mix: float = 1.0
    seed: int = 909

    def __post_init__(self) -> None:
        self.bpm = _validate_finite("bpm", self.bpm, 30.0, 300.0)
        self.division_beats = _validate_finite(
            "division_beats", self.division_beats, 0.03125, 2.0
        )
        self.probability = _validate_finite("probability", self.probability, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply deterministic rhythmic micro-loop stutter."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        step = max(64, round((60.0 / self.bpm) * self.division_beats * buf.sample_rate))
        wet = dry.copy()
        rng = np.random.default_rng(int(self.seed))
        pos = 0
        while pos + step < n:
            if rng.random() < self.probability:
                grain = dry[:, pos : pos + step]
                dst_end = min(n, pos + 2 * step)
                wet[:, pos + step : dst_end] = grain[:, : dst_end - (pos + step)]
            pos += step
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class Reverser:
    """Windowed beat/phrase reverser."""

    bpm: float = 120.0
    chunk_beats: float = 0.5
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.bpm = _validate_finite("bpm", self.bpm, 30.0, 300.0)
        self.chunk_beats = _validate_finite(
            "chunk_beats", self.chunk_beats, 0.0625, 8.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Reverse audio in tempo-synced crossfaded chunks."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        chunk = max(64, round((60.0 / self.bpm) * self.chunk_beats * buf.sample_rate))
        wet = np.zeros_like(dry, dtype=np.float32)
        pos = 0
        while pos < n:
            end = min(n, pos + chunk)
            seg = dry[:, pos:end][:, ::-1]
            fade = min(32, seg.shape[1] // 4)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg = seg.copy()
                seg[:, :fade] *= ramp
                seg[:, -fade:] *= ramp[::-1]
            wet[:, pos:end] = seg
            pos = end
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class TranceGate:
    """16-step rhythmic stereo gate."""

    bpm: float = 128.0
    pattern: tuple[float, ...] = (
        1.0,
        0.0,
        1.0,
        0.6,
        1.0,
        0.0,
        0.8,
        0.0,
        1.0,
        0.5,
        1.0,
        0.0,
        1.0,
        0.7,
        0.4,
        0.0,
    )
    smooth_ms: float = 4.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.bpm = _validate_finite("bpm", self.bpm, 30.0, 300.0)
        if not self.pattern:
            raise ParameterValidationError(
                "TranceGate pattern must be non-empty",
                code="invalid_fx_parameter",
            )
        self.smooth_ms = _validate_finite("smooth_ms", self.smooth_ms, 0.1, 50.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 16-step rhythmic gate envelope to ``buf``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        step_samps = max(1, round((60.0 / self.bpm) * 0.25 * sr))
        steps = np.asarray(self.pattern, dtype=np.float32)
        step_idx = (np.arange(n) // step_samps) % len(steps)
        gate = steps[step_idx]
        gate_smooth = _one_pole_lp(
            gate[np.newaxis, :], 1000.0 / max(self.smooth_ms * 2.0, 0.5), sr
        )[0]
        wet = dry * gate_smooth[np.newaxis, :]
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class VocodeBank:
    """16-band channel vocoder with built-in sawtooth carrier fallback."""

    bands: int = 16
    carrier_hz: float = 110.0
    carrier: AudioBuffer | None = None
    release_ms: float = 35.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.bands = int(_validate_finite("bands", float(self.bands), 4.0, 32.0))
        self.carrier_hz = _validate_finite("carrier_hz", self.carrier_hz, 30.0, 2000.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 5.0, 300.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, carrier: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Imprint modulator spectral envelope from ``buf`` onto ``carrier``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        car_buf = carrier if carrier is not None else self.carrier
        if car_buf is None:
            t = np.arange(n, dtype=np.float64) / float(sr)
            saw = 2.0 * ((t * self.carrier_hz) % 1.0) - 1.0
            car = np.vstack([saw, saw]).astype(np.float32) * 0.6
        else:
            c = car_buf.data.astype(np.float32, copy=False)
            car = (
                c[:, :n]
                if c.shape[1] >= n
                else np.pad(c, ((0, 0), (0, n - c.shape[1])))
            )
        centers = np.geomspace(120.0, 7500.0, self.bands)
        wet = np.zeros_like(dry, dtype=np.float32)
        for fc in centers:
            mod_b = _biquad_bp(dry, float(fc), 4.5, sr)
            car_b = _biquad_bp(car, float(fc), 4.5, sr)
            env = _envelope_follow(mod_b, 5.0, self.release_ms, sr).astype(np.float32)
            wet += car_b * env[np.newaxis, :] * 3.0
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, carrier: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, carrier=carrier)


@dataclass
class AlphaBetaFX:
    """AlphaBeta signature chorus + liquid lowpass filter + stereo delay chain."""

    chorus_mix: float = 0.45
    cutoff_hz: float = 3400.0
    delay_ms: float = 260.0
    delay_feedback: float = 0.4
    mix: float = 0.8

    def __post_init__(self) -> None:
        self.chorus_mix = _validate_finite("chorus_mix", self.chorus_mix, 0.0, 1.0)
        self.cutoff_hz = _validate_finite("cutoff_hz", self.cutoff_hz, 200.0, 18000.0)
        self.delay_ms = _validate_finite("delay_ms", self.delay_ms, 10.0, 1500.0)
        self.delay_feedback = _validate_finite(
            "delay_feedback", self.delay_feedback, 0.0, 0.9
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Run the signature AlphaBeta chorus -> filter -> stereo delay chain."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sig = LiquidChorus(
            rate_hz=0.55, depth_ms=3.5, voices=3, mix=self.chorus_mix
        ).process(buf)
        filt = _one_pole_lp(sig.data, self.cutoff_hz, buf.sample_rate)
        d = max(1, round(self.delay_ms * 0.001 * buf.sample_rate))
        wet = filt.copy()
        n = buf.num_samples
        if d < n:
            wet[:, d:] += filt[:, : n - d] * self.delay_feedback
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class VitaFX:
    """Vital-style multi-FX rack (distortion -> chorus -> phaser -> OTT compression)."""

    drive: float = 2.0
    chorus_mix: float = 0.35
    phaser_mix: float = 0.25
    ott_amount: float = 0.4
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.5, 10.0)
        self.chorus_mix = _validate_finite("chorus_mix", self.chorus_mix, 0.0, 1.0)
        self.phaser_mix = _validate_finite("phaser_mix", self.phaser_mix, 0.0, 1.0)
        self.ott_amount = _validate_finite("ott_amount", self.ott_amount, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply Vital-style multi-FX rack."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        cur = ClipFold(
            drive=self.drive,
            fold_blend=0.2,
            mix=0.65,
            oversample=self.oversample,
        ).process(buf)
        if self.chorus_mix > 0.0:
            cur = LiquidChorus(mix=self.chorus_mix).process(cur)
        if self.phaser_mix > 0.0:
            cur = StereoPhaser(mix=self.phaser_mix).process(cur)
        if self.ott_amount > 0.0:
            cur = ThreeBandComp(amount=self.ott_amount).process(cur)
        return _blend(dry, cur.data, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class AnyFM:
    """Audio-rate FM / ring-modulation carrier modulator."""

    carrier_hz: float = 220.0
    mod_index: float = 1.5
    mode: str = "rm"
    carrier: AudioBuffer | None = None
    mix: float = 0.7

    def __post_init__(self) -> None:
        self.carrier_hz = _validate_finite("carrier_hz", self.carrier_hz, 1.0, 12000.0)
        self.mod_index = _validate_finite("mod_index", self.mod_index, 0.0, 12.0)
        self.mode = self.mode.strip().lower()
        if self.mode not in {"rm", "fm"}:
            raise ParameterValidationError(
                f"AnyFM mode must be 'rm' or 'fm', got {self.mode!r}",
                code="invalid_fx_parameter",
            )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, carrier: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Apply audio-rate ring modulation or phase/frequency modulation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        car_buf = carrier if carrier is not None else self.carrier
        if self.mode == "rm":
            if car_buf is not None:
                c = car_buf.data.astype(np.float32, copy=False)
                car = (
                    c[:, :n]
                    if c.shape[1] >= n
                    else np.pad(c, ((0, 0), (0, n - c.shape[1])))
                )
            else:
                osc = np.sin(2.0 * math.pi * self.carrier_hz * t).astype(np.float32)
                car = np.vstack([osc, osc])
            wet = dry * car
        else:
            phase = 2.0 * math.pi * self.carrier_hz * t[
                np.newaxis, :
            ] + self.mod_index * dry.astype(np.float64)
            wet = np.sin(phase).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, carrier: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, carrier=carrier)


# ---------------------------------------------------------------------------
# Dynamics / Utility / Pitch (8)
# ---------------------------------------------------------------------------


@dataclass
class FETComp:
    """Fast 1176-style FET compressor with subtle transistor saturation."""

    threshold_db: float = -18.0
    ratio: float = 8.0
    attack_ms: float = 0.8
    release_ms: float = 65.0
    makeup_db: float = 3.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -60.0, 0.0
        )
        self.ratio = _validate_finite("ratio", self.ratio, 1.0, 20.0)
        self.attack_ms = _validate_finite("attack_ms", self.attack_ms, 0.05, 50.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 10.0, 1200.0)
        self.makeup_db = _validate_finite("makeup_db", self.makeup_db, -12.0, 24.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply fast 1176-style FET compression."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        env = _envelope_follow(dry, self.attack_ms, self.release_ms, buf.sample_rate)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-6))
        over = np.maximum(0.0, env_db - self.threshold_db)
        gr_db = -over * (1.0 - 1.0 / self.ratio)
        gain = (10.0 ** ((gr_db + self.makeup_db) / 20.0)).astype(np.float32)
        wet = np.tanh(dry * gain[np.newaxis, :] * 1.05).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class OptoComp:
    """LA-2A-style smooth program-dependent optical compressor."""

    peak_reduction: float = 0.55
    makeup_db: float = 2.5
    limit_mode: bool = False
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.peak_reduction = _validate_finite(
            "peak_reduction", self.peak_reduction, 0.0, 1.0
        )
        self.makeup_db = _validate_finite("makeup_db", self.makeup_db, -12.0, 24.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply smooth LA-2A optical leveling."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        thresh_db = -6.0 - 30.0 * self.peak_reduction
        ratio = 10.0 if self.limit_mode else 3.2
        env = _envelope_follow(dry, 12.0, 260.0, buf.sample_rate)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-6))
        over = np.maximum(0.0, env_db - thresh_db)
        gr_db = -over * (1.0 - 1.0 / ratio)
        gain = (10.0 ** ((gr_db + self.makeup_db) / 20.0)).astype(np.float32)
        wet = (dry * gain[np.newaxis, :]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class ThreeBandComp:
    """OTT-style 3-band upward/downward multiband compressor."""

    amount: float = 0.65
    low_crossover_hz: float = 200.0
    high_crossover_hz: float = 2500.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.amount = _validate_finite("amount", self.amount, 0.0, 1.0)
        self.low_crossover_hz = _validate_finite(
            "low_crossover_hz", self.low_crossover_hz, 40.0, 1200.0
        )
        self.high_crossover_hz = _validate_finite(
            "high_crossover_hz", self.high_crossover_hz, 500.0, 14000.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def _ott_band(self, band: np.ndarray, sr: int) -> np.ndarray:
        env = _envelope_follow(band, 4.0, 80.0, sr)
        db = 20.0 * np.log10(np.maximum(env, 1e-6))
        down = -np.maximum(0.0, db - (-18.0)) * 0.75
        up = np.minimum(14.0, np.maximum(0.0, (-34.0) - db) * 0.45)
        gain = (10.0 ** (((down + up) * self.amount) / 20.0)).astype(np.float32)
        return (band * gain[np.newaxis, :]).astype(np.float32)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-band upward/downward OTT-style compression."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lp(dry, self.low_crossover_hz, sr)
        rest = dry - low
        mid = _one_pole_lp(
            rest, max(self.high_crossover_hz, self.low_crossover_hz + 50.0), sr
        )
        high = rest - mid
        wet = (
            self._ott_band(low, sr) + self._ott_band(mid, sr) + self._ott_band(high, sr)
        )
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SidechainComp:
    """Envelope/key-driven sidechain ducker and compressor."""

    threshold_db: float = -22.0
    ratio: float = 6.0
    attack_ms: float = 2.0
    release_ms: float = 120.0
    sidechain: AudioBuffer | None = None
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -60.0, 0.0
        )
        self.ratio = _validate_finite("ratio", self.ratio, 1.0, 20.0)
        self.attack_ms = _validate_finite("attack_ms", self.attack_ms, 0.1, 100.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 10.0, 2000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(
        self, buf: AudioBuffer, sidechain: AudioBuffer | None = None
    ) -> AudioBuffer:
        """Duck ``buf`` driven by ``sidechain`` (or self-key if omitted)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        sc_buf = sidechain if sidechain is not None else self.sidechain
        if sc_buf is None:
            key = dry
        else:
            k = sc_buf.data.astype(np.float32, copy=False)
            key = (
                k[:, :n]
                if k.shape[1] >= n
                else np.pad(k, ((0, 0), (0, n - k.shape[1])))
            )
        env = _envelope_follow(key, self.attack_ms, self.release_ms, buf.sample_rate)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-6))
        over = np.maximum(0.0, env_db - self.threshold_db)
        gr_db = -over * (1.0 - 1.0 / self.ratio)
        gain = (10.0 ** (gr_db / 20.0)).astype(np.float32)
        wet = (dry * gain[np.newaxis, :]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(
        self, buf: AudioBuffer, sidechain: AudioBuffer | None = None
    ) -> AudioBuffer:
        return self.process(buf, sidechain=sidechain)


@dataclass
class PrecisionUtility:
    """Gain, pan, M/S balance, phase invert, DC offset removal, and mono-below-Hz."""

    gain_db: float = 0.0
    pan: float = 0.0
    width: float = 1.0
    invert_left: bool = False
    invert_right: bool = False
    dc_block: bool = True
    mono_below_hz: float = 0.0

    def __post_init__(self) -> None:
        self.gain_db = _validate_finite("gain_db", self.gain_db, -60.0, 36.0)
        self.pan = _validate_finite("pan", self.pan, -1.0, 1.0)
        self.width = _validate_finite("width", self.width, 0.0, 2.0)
        self.mono_below_hz = _validate_finite(
            "mono_below_hz", self.mono_below_hz, 0.0, 500.0
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply precision gain, pan, M/S width, polarity, DC block, and bass mono."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        x = buf.data.astype(np.float32, copy=True)
        if self.dc_block:
            x -= np.mean(x, axis=1, keepdims=True)
        if self.invert_left:
            x[0] = -x[0]
        if self.invert_right:
            x[1] = -x[1]
        if self.mono_below_hz > 1.0:
            low = _one_pole_lp(x, self.mono_below_hz, buf.sample_rate)
            high = x - low
            low_m = 0.5 * (low[0] + low[1])
            x = np.vstack([low_m + high[0], low_m + high[1]]).astype(np.float32)
        mid = 0.5 * (x[0] + x[1])
        side = 0.5 * (x[0] - x[1]) * float(self.width)
        x = np.vstack([mid + side, mid - side]).astype(np.float32)
        angle = 0.25 * math.pi * (self.pan + 1.0)
        gain = 10.0 ** (self.gain_db / 20.0)
        x[0] *= float(math.cos(angle) * 1.41421356 * gain)
        x[1] *= float(math.sin(angle) * 1.41421356 * gain)
        return AudioBuffer(_sanitize_stereo(x))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class BandSplitter:
    """Linkwitz-Riley 3-band frequency splitter and gain recombiner."""

    low_crossover_hz: float = 220.0
    high_crossover_hz: float = 2800.0
    low_gain_db: float = 0.0
    mid_gain_db: float = 0.0
    high_gain_db: float = 0.0

    def __post_init__(self) -> None:
        self.low_crossover_hz = _validate_finite(
            "low_crossover_hz", self.low_crossover_hz, 40.0, 2000.0
        )
        self.high_crossover_hz = _validate_finite(
            "high_crossover_hz", self.high_crossover_hz, 400.0, 16000.0
        )
        self.low_gain_db = _validate_finite(
            "low_gain_db", self.low_gain_db, -36.0, 24.0
        )
        self.mid_gain_db = _validate_finite(
            "mid_gain_db", self.mid_gain_db, -36.0, 24.0
        )
        self.high_gain_db = _validate_finite(
            "high_gain_db", self.high_gain_db, -36.0, 24.0
        )

    def split(self, buf: AudioBuffer) -> tuple[AudioBuffer, AudioBuffer, AudioBuffer]:
        """Split ``buf`` into phase-aligned LR4 ``(low, mid, high)`` stereo bands."""
        if buf.num_samples == 0:
            z = AudioBuffer.silence(0)
            return z, z, z
        from vibewhl.core.dsp import safe_sosfilt
        from vibewhl.fx._master_dsp import (
            _lr4_hp_sos,
            _lr4_lp_allpass_sos,
            _lr4_lp_sos,
        )

        x = buf.data.astype(np.float64, copy=False)
        sr = int(buf.sample_rate)
        lo_fc = float(np.clip(self.low_crossover_hz, 20.0, 0.44 * sr))
        hi_fc = float(
            np.clip(max(self.high_crossover_hz, lo_fc + 50.0), lo_fc + 20.0, 0.45 * sr)
        )
        low = safe_sosfilt(_lr4_lp_allpass_sos(lo_fc, hi_fc, sr), x, axis=1)
        hp_lo = safe_sosfilt(_lr4_hp_sos(lo_fc, sr), x, axis=1)
        mid = safe_sosfilt(_lr4_lp_sos(hi_fc, sr), hp_lo, axis=1)
        high = safe_sosfilt(_lr4_hp_sos(hi_fc, sr), hp_lo, axis=1)
        return (
            AudioBuffer(_sanitize_stereo(low)),
            AudioBuffer(_sanitize_stereo(mid)),
            AudioBuffer(_sanitize_stereo(high)),
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Split ``buf`` into 3 bands, apply per-band gains, and recombine."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        low, mid, high = self.split(buf)
        gl = 10.0 ** (self.low_gain_db / 20.0)
        gm = 10.0 ** (self.mid_gain_db / 20.0)
        gh = 10.0 ** (self.high_gain_db / 20.0)
        out = low.data * gl + mid.data * gm + high.data * gh
        return AudioBuffer(_sanitize_stereo(out))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class SineRetuner:
    """Monophonic pitch-tracked sine resynthesis retuner."""

    target_midi: int | None = None
    harmonics: int = 3
    mix: float = 0.8

    def __post_init__(self) -> None:
        self.harmonics = int(
            _validate_finite("harmonics", float(self.harmonics), 1.0, 8.0)
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Track input pitch and envelope, resynthesizing quantized harmonic sine waves."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        mono = 0.5 * (dry[0] + dry[1])
        # Estimate dominant frequency via FFT peak
        seg = mono[: min(n, 4096)].astype(np.float64)
        n_fft = 1 << math.ceil(math.log2(max(64, seg.size)))
        mag = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        mask = (freqs >= 55.0) & (freqs <= 2000.0)
        f0 = float(freqs[mask][int(np.argmax(mag[mask]))]) if np.any(mask) else 220.0
        midi = (
            float(self.target_midi)
            if self.target_midi is not None
            else round(69.0 + 12.0 * math.log2(max(f0, 20.0) / 440.0))
        )
        f_quant = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        env = _envelope_follow(dry, 5.0, 45.0, sr).astype(np.float64)
        t = np.arange(n, dtype=np.float64) / float(sr)
        synth = np.zeros(n, dtype=np.float64)
        for h in range(1, self.harmonics + 1):
            if f_quant * h < 0.45 * sr:
                synth += np.sin(2.0 * math.pi * f_quant * h * t) / float(h)
        synth *= env * 1.4
        wet = np.vstack([synth, synth]).astype(np.float32)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


@dataclass
class LivePitchFormant:
    """Independent pitch and formant shifter via spectral resampling & cepstral warp."""

    pitch_semitones: float = 0.0
    formant_semitones: float = 0.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.pitch_semitones = _validate_finite(
            "pitch_semitones", self.pitch_semitones, -24.0, 24.0
        )
        self.formant_semitones = _validate_finite(
            "formant_semitones", self.formant_semitones, -12.0, 12.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Independently shift pitch (STFT phase vocoder) and formant (real cepstrum)."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import istft_stereo_f32, stft_stereo_f32

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        p_ratio = 2.0 ** (self.pitch_semitones / 12.0)
        f_ratio = 2.0 ** (self.formant_semitones / 12.0)

        # 1. STFT phase-vocoder pitch shift (time-stretch by p_ratio, then resample back to n)
        if abs(self.pitch_semitones) > 1e-3 and n >= 16:
            n_fft = min(1024, max(64, 1 << int(math.log2(max(64, n)))))
            hop_a = max(16, n_fft // 4)
            spec, fft = stft_stereo_f32(dry, n_fft, hop_a)
            n_frames_in = spec.shape[1]
            n_frames_out = max(1, round(n_frames_in * p_ratio))
            omega = (
                2.0
                * math.pi
                * np.arange(fft // 2 + 1, dtype=np.float32)
                * float(hop_a)
                / float(fft)
            )
            t_in = np.arange(n_frames_out, dtype=np.float64) / p_ratio
            i0 = np.minimum(n_frames_in - 1, np.floor(t_in).astype(np.intp))
            i1 = np.minimum(n_frames_in - 1, i0 + 1)
            frac = (t_in - i0).astype(np.float32)[np.newaxis, :, np.newaxis]
            mags = np.abs(spec)
            angles = np.angle(spec)
            out_mag = (np.float32(1.0) - frac) * mags[:, i0, :] + frac * mags[:, i1, :]
            dphi = (
                angles[:, i1, :] - angles[:, i0, :] - omega[np.newaxis, np.newaxis, :]
            )
            dphi = (
                (dphi + np.float32(math.pi)) % np.float32(2.0 * math.pi)
            ) - np.float32(math.pi)
            phase_acc = angles[:, 0:1, :].astype(np.float64) + np.cumsum(
                (omega[np.newaxis, np.newaxis, :] + dphi).astype(np.float64), axis=1
            )
            phase_f32 = phase_acc.astype(np.float32)
            out_spec = (out_mag * (np.cos(phase_f32) + 1j * np.sin(phase_f32))).astype(
                np.complex64
            )
            stretched_len = max(2, round(n * p_ratio))
            stretched = istft_stereo_f32(out_spec, stretched_len, fft, hop_a)
            # Resample stretched (length ~ n * p_ratio) back to n samples
            import soxr

            resampled = soxr.resample(
                stretched.T,
                in_rate=float(stretched_len),
                out_rate=float(n),
                quality="HQ",
            ).T.astype(np.float32)
            if resampled.shape[1] >= n:
                pitched = resampled[:, :n]
            else:
                pitched = np.pad(
                    resampled, ((0, 0), (0, n - resampled.shape[1])), mode="constant"
                )
        else:
            pitched = dry

        # 2. Frame-wise real-cepstrum formant envelope warping
        if abs(self.formant_semitones) > 1e-3 and n >= 16:
            n_fft = min(1024, max(64, 1 << int(math.log2(max(64, n)))))
            hop_f = max(16, n_fft // 4)
            spec, fft = stft_stereo_f32(pitched, n_fft, hop_f)
            n_bins = spec.shape[2]
            mag = np.abs(spec).astype(np.float64)
            log_mag = np.log(np.maximum(mag, 1e-7))
            ceps = np.fft.irfft(log_mag, n=fft, axis=-1)
            q_cut = max(8, min(fft // 8, round(sr / 700.0)))
            lifter = np.zeros(fft, dtype=np.float64)
            lifter[0] = 1.0
            lifter[1:q_cut] = 1.0
            lifter[fft - q_cut + 1 :] = 1.0
            if q_cut < fft // 2:
                lifter[q_cut] = 0.5
                lifter[fft - q_cut] = 0.5
            env_log = np.fft.rfft(
                ceps * lifter[np.newaxis, np.newaxis, :], n=fft, axis=-1
            ).real
            bins = np.arange(n_bins, dtype=np.float64)
            warped_bins = np.clip(bins / f_ratio, 0.0, float(n_bins - 1))
            warped_env = np.empty_like(env_log)
            for ch in range(2):
                for fr in range(spec.shape[1]):
                    warped_env[ch, fr] = np.interp(warped_bins, bins, env_log[ch, fr])
            gain = np.exp(np.clip(warped_env - env_log, -3.0, 3.0)).astype(np.float32)
            wet = istft_stereo_f32((spec * gain).astype(np.complex64), n, fft, hop_f)
        else:
            wet = pitched.astype(np.float32, copy=False)
        return _blend(dry, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
