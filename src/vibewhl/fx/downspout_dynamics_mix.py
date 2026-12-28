"""Downspout Distortion, Dynamics, Safety, Mixers & Analyzers (17 MIT-licensed processors).

Pure-Python/NumPy/SciPy implementations ported from ``danja/downspout`` (v1.0.5,
MIT License — compatible with GPL-3.0-or-later). All processors operate
deterministically on canonical ``(2, N)`` float32 ``AudioBuffer`` objects at
48 kHz, use strictly lazy ``scipy`` imports, expose validated
``parameter_specs()``, and are callable both standalone (``fx(buf)`` /
``fx.process(buf)``) and inside ``FXChain.add_stage``.

Processors:
1. ``ChipperFX`` (``chipper``) — chiptune bitcrusher / sample-rate decimator / DAC grit
2. ``EnergiseFX`` (``energise``) — harmonic exciter / transient energizer
3. ``GateFX`` (``gate``) — lookahead noise gate with hold/hysteresis/range
4. ``GlueFX`` (``glue``) — bus glue VCA compressor with auto-release & mix
5. ``GristFX`` (``grist``) — granular/asymmetric saturation & grit shaper
6. ``GuardianFX`` (``guardian``) — brickwall true-peak safety limiter & DC/NaN guard
7. ``HelterskelterFX`` (``helterskelter``) — chaotic waveshaper / feedback distortion
8. ``NamFX`` (``nam``) — lightweight pure-NumPy neural amp/cabinet waveshaper + tonal stack
9. ``PaunchladFX`` (``paunchlad``) — warm punchy low-mid saturator / fatness shaper
10. ``PrimefoldFX`` (``primefold``) — prime-harmonic wavefolder
11. ``SkreamFX`` (``skream``) — tube-screamer style mid-hump asymmetric overdrive
12. ``SpliffFX`` (``spliff``) — multiband split-and-saturate processor
13. ``TreatmentFX`` (``treatment``) — lo-fi tape/vinyl/radio treatment chain
14. ``EMixFX`` (``e-mix``) — equal-power stereo wet/dry & channel-balance mixer utility
15. ``PMixFX`` (``p-mix``) — parallel/mid-side matrix mixer utility
16. ``TMixFX`` (``t-mix``) — 3-band crossover trim/tilt mixer utility
17. ``ScopeAnalyzer`` (``scope``) — deterministic waveform/oscilloscope & stereo analyzer
"""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.dsp import fractional_delay_line as _fractional_delay_1d
from vibewhl.core.dsp import one_pole_highpass as _one_pole_highpass
from vibewhl.core.dsp import one_pole_lowpass as _one_pole_lowpass
from vibewhl.core.errors import ParameterValidationError
from vibewhl.fx._ecosystem_base import (
    _blend,
    _CallableFX,
    _sanitize_stereo,
    _validate_finite,
    _validate_int,
)

__all__ = [
    "ChipperFX",
    "EMixFX",
    "EnergiseFX",
    "GateFX",
    "GlueFX",
    "GristFX",
    "GuardianFX",
    "HelterskelterFX",
    "NamFX",
    "PMixFX",
    "PaunchladFX",
    "PrimefoldFX",
    "ScopeAnalyzer",
    "ScopeResult",
    "SkreamFX",
    "SpliffFX",
    "TMixFX",
    "TreatmentFX",
]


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


def _envelope_follower_kernel(
    rect: np.ndarray, a_att: float, a_rel: float
) -> np.ndarray:
    n = rect.shape[0]
    env = np.empty(n, dtype=np.float64)
    b_att = 1.0 - a_att
    b_rel = 1.0 - a_rel
    cur = 0.0
    for i in range(n):
        v = rect[i]
        if v > cur:
            cur = a_att * cur + b_att * v
        else:
            cur = a_rel * cur + b_rel * v
        env[i] = cur
    return env


def _gate_gain_kernel(
    env: np.ndarray,
    open_thr: float,
    close_thr: float,
    floor_gain: float,
    hold_samps: int,
    a_att: float,
    a_rel: float,
) -> np.ndarray:
    n = env.shape[0]
    gain = np.empty(n, dtype=np.float64)
    is_open = False
    hold_rem = 0
    g_cur = floor_gain
    for i in range(n):
        lv = env[i]
        if lv >= open_thr:
            is_open = True
            hold_rem = hold_samps
        elif is_open:
            if lv < close_thr:
                if hold_rem > 0:
                    hold_rem -= 1
                else:
                    is_open = False
            else:
                hold_rem = hold_samps
        target = 1.0 if is_open else floor_gain
        coef = a_att if target > g_cur else a_rel
        g_cur = coef * g_cur + (1.0 - coef) * target
        gain[i] = g_cur
    return gain


def _envelope_follower(
    x: np.ndarray, attack_ms: float, release_ms: float, sr: int
) -> np.ndarray:
    """Fast deterministic attack/release peak envelope follower on 1D signal."""
    from vibewhl.core.dsp import _get_jit_kernel

    a_att = math.exp(-1.0 / max(1.0, attack_ms * 0.001 * sr))
    a_rel = math.exp(-1.0 / max(1.0, release_ms * 0.001 * sr))
    rect = np.ascontiguousarray(np.abs(x.astype(np.float64)))
    kernel = _get_jit_kernel(_envelope_follower_kernel)
    return np.asarray(kernel(rect, float(a_att), float(a_rel)), dtype=np.float64)


# ---------------------------------------------------------------------- 1. ChipperFX


@dataclass
class ChipperFX(_CallableFX):
    """Chiptune bitcrusher / sample-rate decimator / DAC grit (``danja/downspout`` ``chipper``, MIT)."""

    bits: float = 8.0
    downsample: int = 4
    grit: float = 0.2
    mix: float = 0.85

    def __post_init__(self) -> None:
        self.bits = _validate_finite("bits", self.bits, 2.0, 24.0)
        self.downsample = _validate_int("downsample", self.downsample, 1, 32)
        self.grit = _validate_finite("grit", self.grit, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "bits": {"min": 2.0, "max": 24.0, "default": 8.0},
            "downsample": {"min": 1, "max": 32, "default": 4},
            "grit": {"min": 0.0, "max": 1.0, "default": 0.2},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply zero-order-hold sample-rate decimation and bit-depth crushing."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        n = buf.num_samples
        ds = self.downsample
        idx = (np.arange(n) // ds) * ds
        dec = dry[:, idx].astype(np.float64)
        levels = max(2.0, 2.0 ** (self.bits - 1.0))
        quant = np.round(dec * levels) / levels
        if self.grit > 0.0:
            quant = quant + 0.12 * self.grit * np.sin(quant * 18.0)
        wet = np.clip(quant, -1.0, 1.0).astype(np.float32)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 2. EnergiseFX


@dataclass
class EnergiseFX(_CallableFX):
    """Harmonic exciter / transient energizer (``danja/downspout`` ``energise``, MIT)."""

    excite: float = 0.55
    punch: float = 0.45
    focus_hz: float = 2400.0
    mix: float = 0.75
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.excite = _validate_finite("excite", self.excite, 0.0, 1.0)
        self.punch = _validate_finite("punch", self.punch, 0.0, 1.0)
        self.focus_hz = _validate_finite("focus_hz", self.focus_hz, 400.0, 12000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "excite": {"min": 0.0, "max": 1.0, "default": 0.55},
            "punch": {"min": 0.0, "max": 1.0, "default": 0.45},
            "focus_hz": {"min": 400.0, "max": 12000.0, "default": 2400.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Excite upper harmonics and enhance fast attack transients."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        high = _one_pole_highpass(dry, self.focus_hz, sr)
        gain = np.float32(1.0 + 4.5 * self.excite)
        if self.excite <= 1e-6:
            harm = np.zeros_like(high)
        else:
            harm = oversampled_process(
                high,
                lambda h: (np.tanh(h * gain) - h * np.float32(0.5)).astype(np.float32),
                oversample=self.oversample,
                sample_rate=sr,
                frames_first=True,
            )
        mono = 0.5 * (dry[0] + dry[1])
        fast_env = _envelope_follower(mono, 1.5, 25.0, sr)
        slow_env = _envelope_follower(mono, 25.0, 160.0, sr)
        trans_gain = 1.0 + self.punch * np.clip((fast_env - slow_env) * 3.5, 0.0, 1.2)
        wet = (dry * trans_gain[np.newaxis, :] + 0.55 * self.excite * harm).astype(
            np.float32
        )
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 3. GateFX


@dataclass
class GateFX(_CallableFX):
    """Lookahead noise gate with hold/hysteresis/range (``danja/downspout`` ``gate``, MIT)."""

    threshold_db: float = -36.0
    hysteresis_db: float = 4.0
    attack_ms: float = 2.0
    hold_ms: float = 35.0
    release_ms: float = 90.0
    range_db: float = -60.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -90.0, 0.0
        )
        self.hysteresis_db = _validate_finite(
            "hysteresis_db", self.hysteresis_db, 0.0, 24.0
        )
        self.attack_ms = _validate_finite("attack_ms", self.attack_ms, 0.1, 100.0)
        self.hold_ms = _validate_finite("hold_ms", self.hold_ms, 0.0, 1000.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 5.0, 2000.0)
        self.range_db = _validate_finite("range_db", self.range_db, -96.0, 0.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "threshold_db": {"min": -90.0, "max": 0.0, "default": -36.0, "unit": "dB"},
            "hysteresis_db": {"min": 0.0, "max": 24.0, "default": 4.0, "unit": "dB"},
            "attack_ms": {"min": 0.1, "max": 100.0, "default": 2.0, "unit": "ms"},
            "hold_ms": {"min": 0.0, "max": 1000.0, "default": 35.0, "unit": "ms"},
            "release_ms": {"min": 5.0, "max": 2000.0, "default": 90.0, "unit": "ms"},
            "range_db": {"min": -96.0, "max": 0.0, "default": -60.0, "unit": "dB"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply hysteresis noise gate with hold and configurable floor range."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        detector = np.maximum(np.abs(dry[0]), np.abs(dry[1]))
        env = _envelope_follower(detector, 1.0, 15.0, sr)
        open_thr = 10.0 ** (self.threshold_db / 20.0)
        close_thr = 10.0 ** ((self.threshold_db - self.hysteresis_db) / 20.0)
        floor_gain = 10.0 ** (self.range_db / 20.0)
        hold_samps = round(self.hold_ms * 0.001 * sr)
        a_att = math.exp(-1.0 / max(1.0, self.attack_ms * 0.001 * sr))
        a_rel = math.exp(-1.0 / max(1.0, self.release_ms * 0.001 * sr))
        from vibewhl.core.dsp import _get_jit_kernel

        kernel = _get_jit_kernel(_gate_gain_kernel)
        gain = np.asarray(
            kernel(
                np.ascontiguousarray(env, dtype=np.float64),
                float(open_thr),
                float(close_thr),
                float(floor_gain),
                int(hold_samps),
                float(a_att),
                float(a_rel),
            ),
            dtype=np.float64,
        )
        wet = (dry * gain[np.newaxis, :]).astype(np.float32)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 4. GlueFX


@dataclass
class GlueFX(_CallableFX):
    """Bus glue VCA compressor with auto-release & mix (``danja/downspout`` ``glue``, MIT)."""

    threshold_db: float = -16.0
    ratio: float = 4.0
    attack_ms: float = 10.0
    release_ms: float = 120.0
    makeup_db: float = 2.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.threshold_db = _validate_finite(
            "threshold_db", self.threshold_db, -60.0, 0.0
        )
        self.ratio = _validate_finite("ratio", self.ratio, 1.0, 20.0)
        self.attack_ms = _validate_finite("attack_ms", self.attack_ms, 0.1, 100.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 10.0, 1500.0)
        self.makeup_db = _validate_finite("makeup_db", self.makeup_db, -12.0, 24.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "threshold_db": {"min": -60.0, "max": 0.0, "default": -16.0, "unit": "dB"},
            "ratio": {"min": 1.0, "max": 20.0, "default": 4.0},
            "attack_ms": {"min": 0.1, "max": 100.0, "default": 10.0, "unit": "ms"},
            "release_ms": {"min": 10.0, "max": 1500.0, "default": 120.0, "unit": "ms"},
            "makeup_db": {"min": -12.0, "max": 24.0, "default": 2.0, "unit": "dB"},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply stereo-linked VCA bus glue compression with soft knee."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        linked = np.maximum(np.abs(dry[0]), np.abs(dry[1]))
        env = _envelope_follower(linked, self.attack_ms, self.release_ms, sr)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
        over = np.maximum(0.0, env_db - self.threshold_db)
        gr_db = over * (1.0 - 1.0 / self.ratio)
        gain = 10.0 ** ((self.makeup_db - gr_db) / 20.0)
        wet = (dry * gain[np.newaxis, :]).astype(np.float32)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 5. GristFX


@dataclass
class GristFX(_CallableFX):
    """Granular/asymmetric saturation & grit shaper (``danja/downspout`` ``grist``, MIT)."""

    drive: float = 3.5
    asymmetry: float = 0.35
    grit: float = 0.4
    tone_hz: float = 6500.0
    mix: float = 0.75
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.5, 20.0)
        self.asymmetry = _validate_finite("asymmetry", self.asymmetry, -0.8, 0.8)
        self.grit = _validate_finite("grit", self.grit, 0.0, 1.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 500.0, 20000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "drive": {"min": 0.5, "max": 20.0, "default": 3.5},
            "asymmetry": {"min": -0.8, "max": 0.8, "default": 0.35},
            "grit": {"min": 0.0, "max": 1.0, "default": 0.4},
            "tone_hz": {"min": 500.0, "max": 20000.0, "default": 6500.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply asymmetric bias saturation and high-order grit waveshaping."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process, safe_sosfilt

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        bias = float(self.asymmetry * 0.4)
        bias_tanh = math.tanh(bias)
        grit = float(self.grit)
        drive = float(self.drive)
        norm = float(1.0 + 0.25 * grit)
        eff_os = (
            max(int(self.oversample), 8)
            if self.oversample >= 2
            else int(self.oversample)
        )
        inter_sos = None
        if eff_os >= 2 and grit > 0.0:
            from scipy import signal

            inter_sos = signal.butter(
                4,
                min(0.45, (0.42 * float(sr)) / (0.5 * float(sr * eff_os))),
                btype="lowpass",
                output="sos",
            )

        def _grist_nl(x: np.ndarray) -> np.ndarray:
            shaped = np.tanh(x.astype(np.float64) * drive + bias) - bias_tanh
            if grit > 0.0:
                if inter_sos is not None:
                    shaped = safe_sosfilt(inter_sos, shaped, axis=0)
                shaped = shaped + 0.25 * grit * np.sin(shaped * math.pi * 2.5)
            return (shaped / norm).astype(np.float32)

        shaped = oversampled_process(
            dry,
            _grist_nl,
            oversample=eff_os,
            sample_rate=sr,
            frames_first=True,
        )
        wet = _one_pole_lowpass(shaped, self.tone_hz, sr)
        wet = _one_pole_highpass(wet, 25.0, sr)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 6. GuardianFX


@dataclass
class GuardianFX(_CallableFX):
    """Brickwall true-peak safety limiter & DC/NaN guard (``danja/downspout`` ``guardian``, MIT)."""

    ceiling_db: float = -0.3
    release_ms: float = 50.0
    dc_block_hz: float = 20.0

    def __post_init__(self) -> None:
        self.ceiling_db = _validate_finite("ceiling_db", self.ceiling_db, -24.0, 0.0)
        self.release_ms = _validate_finite("release_ms", self.release_ms, 5.0, 500.0)
        self.dc_block_hz = _validate_finite("dc_block_hz", self.dc_block_hz, 5.0, 80.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "ceiling_db": {"min": -24.0, "max": 0.0, "default": -0.3, "unit": "dB"},
            "release_ms": {"min": 5.0, "max": 500.0, "default": 50.0, "unit": "ms"},
            "dc_block_hz": {"min": 5.0, "max": 80.0, "default": 20.0, "unit": "Hz"},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Sanitize NaN/Inf, remove DC offset, and brickwall true-peak limit to ``ceiling_db``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import measure_true_peak_dbtp, oversampled_process
        from vibewhl.fx.dynamics import _maximizer_limit_core

        clean = _sanitize_stereo(buf.data)
        sr = buf.sample_rate
        clean = _one_pole_highpass(clean, self.dc_block_hz, sr)
        os_factor = 4
        # 0.05 dB internal safety margin for downsampling inter-sample peaks
        inner_ceil_lin = float(10.0 ** ((self.ceiling_db - 0.05) / 20.0))
        limited = oversampled_process(
            clean,
            lambda x: _maximizer_limit_core(
                x,
                sr=sr * os_factor,
                ceil_lin=inner_ceil_lin,
                release_ms=self.release_ms,
                lookahead_ms=1.5,
                char="modern",
                link=1.0,
            ),
            oversample=os_factor,
            sample_rate=sr,
            quality="VHQ",
            frames_first=False,
        )
        tp_db = measure_true_peak_dbtp(limited, oversample=4, quality="VHQ")
        if tp_db > self.ceiling_db:
            trim = float(10.0 ** ((self.ceiling_db - tp_db - 0.01) / 20.0))
            limited = (limited * np.float32(trim)).astype(np.float32)
        ceiling = float(10.0 ** (self.ceiling_db / 20.0))
        limited = np.clip(limited, -ceiling, ceiling).astype(np.float32)
        return AudioBuffer(_sanitize_stereo(limited))


# ---------------------------------------------------------------------- 7. HelterskelterFX


@dataclass
class HelterskelterFX(_CallableFX):
    """Chaotic waveshaper / feedback distortion (``danja/downspout`` ``helterskelter``, MIT)."""

    drive: float = 4.0
    chaos: float = 0.55
    tone_hz: float = 5500.0
    mix: float = 0.75
    oversample: int = 8

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.5, 20.0)
        self.chaos = _validate_finite("chaos", self.chaos, 0.0, 1.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 400.0, 20000.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "drive": {"min": 0.5, "max": 20.0, "default": 4.0},
            "chaos": {"min": 0.0, "max": 1.0, "default": 0.55},
            "tone_hz": {"min": 400.0, "max": 20000.0, "default": 5500.0, "unit": "Hz"},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
            "oversample": {"choices": [1, 2, 4, 8], "default": 8},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply chaotic wavefolding and nonlinear cross-channel feedback distortion."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from scipy import signal as sp_signal

        from vibewhl.core.dsp import (
            adaa1_sin_fold,
            adaa1_tanh,
            oversampled_process,
        )

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        os_sr = float(sr * self.oversample)
        drive_scale = np.float32(float(self.drive) * (1.0 + 2.5 * float(self.chaos)))
        cross_amt = np.float32(0.35 * float(self.chaos))
        three = np.float32(3.0)
        out_scale = np.float32(1.25)

        # Inter-stage lowpass at oversampled rate to suppress high-order fold products before 2nd stage
        inter_sos = (
            sp_signal.butter(
                4,
                min(0.45, (0.42 * float(sr)) / (0.5 * os_sr)),
                btype="lowpass",
                output="sos",
            )
            if self.oversample >= 2
            else None
        )

        def _chaos_nl(x_in: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
            st_fold, st_lp, st_cross, st_out = (
                st if st is not None else (None, None, None, None)
            )
            folded, st_fold_new = adaa1_sin_fold(
                x_in * drive_scale, axis=0, x_prev=st_fold, return_state=True
            )
            if inter_sos is not None:
                if st_lp is None:
                    st_lp = np.zeros(
                        (inter_sos.shape[0], 2, folded.shape[1]), dtype=np.float64
                    )
                f_lp, st_lp_new = sp_signal.sosfilt(
                    inter_sos, folded.astype(np.float64), axis=0, zi=st_lp
                )
                folded = f_lp.astype(np.float32)
            else:
                st_lp_new = None
            cross_sat, st_cross_new = adaa1_tanh(
                folded * three, axis=0, x_prev=st_cross, return_state=True
            )
            mixed = np.empty_like(folded)
            mixed[:, 0] = folded[:, 0] + cross_amt * cross_sat[:, 1]
            mixed[:, 1] = folded[:, 1] - cross_amt * cross_sat[:, 0]
            out, st_out_new = adaa1_tanh(
                mixed * out_scale, axis=0, x_prev=st_out, return_state=True
            )
            return out, (st_fold_new, st_lp_new, st_cross_new, st_out_new)

        wet = oversampled_process(
            dry,
            _chaos_nl,
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
            chunk_size=65536,
            stateful=True,
        )
        wet = _one_pole_lowpass(wet, self.tone_hz, sr)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 8. NamFX

_NAM_FACTORY_MODELS: dict[str, dict[str, Any]] = {
    "clean_twin": {"pre_gain": 1.6, "asym": 0.08, "cab_hz": 5800.0, "res_hz": 120.0},
    "crunch_plex": {"pre_gain": 4.2, "asym": 0.22, "cab_hz": 4400.0, "res_hz": 135.0},
    "high_gain_5150": {
        "pre_gain": 9.5,
        "asym": 0.35,
        "cab_hz": 3800.0,
        "res_hz": 110.0,
    },
    "warm_bass": {"pre_gain": 2.4, "asym": 0.15, "cab_hz": 2600.0, "res_hz": 85.0},
}


_MAX_NAM_WEIGHTS_JSON_BYTES = 10 * 1024 * 1024  # 10 MiB cap for local JSON weights


@dataclass
class NamFX(_CallableFX):
    """Lightweight pure-NumPy neural amp/cabinet waveshaper + tonal stack (``danja/downspout`` ``nam``, MIT)."""

    model: str = "crunch_plex"
    drive: float = 1.0
    bass_db: float = 0.0
    mid_db: float = 0.0
    treble_db: float = 0.0
    cab_enabled: bool = True
    weights_json: str | None = None
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        if self.model not in _NAM_FACTORY_MODELS:
            raise ParameterValidationError(
                f"model must be one of {sorted(_NAM_FACTORY_MODELS)}, got {self.model!r}",
                code="invalid_fx_parameter",
            )
        self.drive = _validate_finite("drive", self.drive, 0.2, 6.0)
        self.bass_db = _validate_finite("bass_db", self.bass_db, -12.0, 12.0)
        self.mid_db = _validate_finite("mid_db", self.mid_db, -12.0, 12.0)
        self.treble_db = _validate_finite("treble_db", self.treble_db, -12.0, 12.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "model": {"choices": sorted(_NAM_FACTORY_MODELS), "default": "crunch_plex"},
            "drive": {"min": 0.2, "max": 6.0, "default": 1.0},
            "bass_db": {"min": -12.0, "max": 12.0, "default": 0.0, "unit": "dB"},
            "mid_db": {"min": -12.0, "max": 12.0, "default": 0.0, "unit": "dB"},
            "treble_db": {"min": -12.0, "max": 12.0, "default": 0.0, "unit": "dB"},
            "cab_enabled": {"default": True},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def _load_mlp_weights(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.weights_json is not None:
            path = Path(self.weights_json)
            try:
                st = path.stat()
            except OSError as exc:
                raise ParameterValidationError(
                    f"weights_json file not found: {self.weights_json!r}",
                    code="invalid_fx_parameter",
                ) from exc
            if not stat.S_ISREG(st.st_mode):
                raise ParameterValidationError(
                    f"weights_json must be a regular file: {self.weights_json!r}",
                    code="invalid_fx_parameter",
                )
            if st.st_size > _MAX_NAM_WEIGHTS_JSON_BYTES:
                raise ParameterValidationError(
                    f"weights_json file exceeds maximum allowed size "
                    f"({_MAX_NAM_WEIGHTS_JSON_BYTES} bytes): {self.weights_json!r}",
                    code="invalid_fx_parameter",
                )
            with path.open("rb") as fh:
                fstat = os.fstat(fh.fileno())
                if not stat.S_ISREG(fstat.st_mode):
                    raise ParameterValidationError(
                        f"weights_json must be a regular file: {self.weights_json!r}",
                        code="invalid_fx_parameter",
                    )
                if fstat.st_size > _MAX_NAM_WEIGHTS_JSON_BYTES:
                    raise ParameterValidationError(
                        f"weights_json file exceeds maximum allowed size "
                        f"({_MAX_NAM_WEIGHTS_JSON_BYTES} bytes): {self.weights_json!r}",
                        code="invalid_fx_parameter",
                    )
                raw_bytes = fh.read(_MAX_NAM_WEIGHTS_JSON_BYTES + 1)
            if len(raw_bytes) > _MAX_NAM_WEIGHTS_JSON_BYTES:
                raise ParameterValidationError(
                    f"weights_json file exceeds maximum allowed size "
                    f"({_MAX_NAM_WEIGHTS_JSON_BYTES} bytes): {self.weights_json!r}",
                    code="invalid_fx_parameter",
                )
            raw = json.loads(raw_bytes.decode("utf-8"))
            w1 = np.asarray(
                raw.get("w1", [[1.2], [-0.9], [1.8], [0.6]]), dtype=np.float32
            )
            b1 = np.asarray(raw.get("b1", [0.1, -0.1, 0.2, 0.0]), dtype=np.float32)
            w2 = np.asarray(raw.get("w2", [0.4, -0.3, 0.35, 0.25]), dtype=np.float32)
            b2 = np.asarray(raw.get("b2", [0.0]), dtype=np.float32)
            return w1.reshape(-1), b1.reshape(-1), w2.reshape(-1), b2.reshape(-1)
        cfg = _NAM_FACTORY_MODELS[self.model]
        g = float(cfg["pre_gain"])
        asym = float(cfg["asym"])
        w1 = np.array([g * 0.7, g * 1.15, -g * 0.85, g * 1.6], dtype=np.float32)
        b1 = np.array([asym, -asym * 0.5, asym * 0.8, 0.0], dtype=np.float32)
        w2 = np.array([0.38, 0.32, -0.28, 0.24], dtype=np.float32)
        b2 = np.array([0.0], dtype=np.float32)
        return w1, b1, w2, b2

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Run pure-NumPy residual neural amp model, 3-band tone stack, and cabinet."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process, safe_sosfilt

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        w1, b1, w2, b2 = self._load_mlp_weights()
        h_size = min(w1.size, b1.size, w2.size)
        w1_s = [np.float32(w1[i]) for i in range(h_size)]
        b1_s = [np.float32(b1[i]) for i in range(h_size)]
        w2_s = [np.float32(w2[i]) for i in range(h_size)]
        b2_0 = np.float32(b2[0])
        drive = np.float32(self.drive)
        eff_os = (
            max(int(self.oversample), 8)
            if self.oversample >= 2
            else int(self.oversample)
        )
        inter_sos = None
        if eff_os >= 2:
            from scipy import signal

            inter_sos = signal.butter(
                4,
                min(0.45, (0.42 * float(sr)) / (0.5 * float(sr * eff_os))),
                btype="lowpass",
                output="sos",
            )

        def _mlp_nl(x_in: np.ndarray) -> np.ndarray:
            x = x_in * drive
            acc = np.full(x.shape, b2_0, dtype=np.float32)
            tmp = np.empty_like(x)
            for i in range(h_size):
                np.multiply(x, w1_s[i], out=tmp)
                tmp += b1_s[i]
                np.tanh(tmp, out=tmp)
                tmp *= w2_s[i]
                acc += tmp
            if inter_sos is not None:
                acc = safe_sosfilt(inter_sos, acc.astype(np.float64), axis=0).astype(
                    np.float32
                )
            np.tanh(acc, out=acc)
            return acc

        amp = oversampled_process(
            dry,
            _mlp_nl,
            oversample=eff_os,
            sample_rate=sr,
            frames_first=True,
            chunk_size=65536,
        )
        amp_f = _one_pole_highpass(amp, 35.0, sr)
        # 3-band passive tone stack
        if abs(self.bass_db) > 1e-4:
            amp_f = _biquad_peaking(amp_f, 110.0, 0.8, self.bass_db, sr)
        if abs(self.mid_db) > 1e-4:
            amp_f = _biquad_peaking(amp_f, 750.0, 1.1, self.mid_db, sr)
        if abs(self.treble_db) > 1e-4:
            amp_f = _biquad_peaking(amp_f, 3400.0, 0.9, self.treble_db, sr)
        if self.cab_enabled:
            cfg = _NAM_FACTORY_MODELS[self.model]
            amp_f = _biquad_peaking(amp_f, float(cfg["res_hz"]), 2.2, 3.0, sr)
            amp_f = _one_pole_lowpass(
                _one_pole_lowpass(amp_f, float(cfg["cab_hz"]), sr),
                float(cfg["cab_hz"]),
                sr,
            )
            amp_f = (amp_f * np.float32(10.0 ** (-3.0 / 20.0))).astype(np.float32)
        return _blend(dry, amp_f, self.mix)


# ---------------------------------------------------------------------- 9. PaunchladFX


@dataclass
class PaunchladFX(_CallableFX):
    """Warm punchy low-mid saturator / fatness shaper (``danja/downspout`` ``paunchlad``, MIT)."""

    fatness: float = 0.55
    focus_hz: float = 220.0
    warmth: float = 0.5
    mix: float = 0.75
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.fatness = _validate_finite("fatness", self.fatness, 0.0, 1.0)
        self.focus_hz = _validate_finite("focus_hz", self.focus_hz, 60.0, 800.0)
        self.warmth = _validate_finite("warmth", self.warmth, 0.0, 1.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "fatness": {"min": 0.0, "max": 1.0, "default": 0.55},
            "focus_hz": {"min": 60.0, "max": 800.0, "default": 220.0, "unit": "Hz"},
            "warmth": {"min": 0.0, "max": 1.0, "default": 0.5},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply punchy low-mid body boost and warm transformer saturation."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        boosted = _biquad_peaking(dry, self.focus_hz, 1.1, 6.0 * self.fatness, sr)
        drive = np.float32(1.0 + 3.2 * self.fatness)
        warmth = np.float32(0.12 * self.warmth)
        inv_norm = np.float32(1.0 / max(1.0, float(drive) * 0.72))
        sat = oversampled_process(
            boosted,
            lambda b: (np.tanh(b * drive + warmth * (b * b)) * inv_norm).astype(
                np.float32
            ),
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        wet = _one_pole_lowpass(sat, 18000.0 - 11000.0 * self.warmth, sr)
        wet = _one_pole_highpass(wet, 22.0, sr)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 10. PrimefoldFX


@dataclass
class PrimefoldFX(_CallableFX):
    """Prime-harmonic wavefolder (``danja/downspout`` ``primefold``, MIT)."""

    folds: float = 2.5
    symmetry: float = 0.0
    drive: float = 1.8
    mix: float = 0.75
    oversample: int = 8

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.folds = _validate_finite("folds", self.folds, 0.5, 8.0)
        self.symmetry = _validate_finite("symmetry", self.symmetry, -1.0, 1.0)
        self.drive = _validate_finite("drive", self.drive, 0.25, 10.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "folds": {"min": 0.5, "max": 8.0, "default": 2.5},
            "symmetry": {"min": -1.0, "max": 1.0, "default": 0.0},
            "drive": {"min": 0.25, "max": 10.0, "default": 1.8},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.75},
            "oversample": {"choices": [1, 2, 4, 8], "default": 8},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply prime-harmonic (3rd, 5th, 7th) sinusoidal wavefolding."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process, safe_sosfilt

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        drive = np.float32(self.drive)
        bias = np.float32(self.symmetry * 0.25)
        k1 = np.float32(math.pi * 0.5 * float(self.folds))
        k2 = np.float32(math.pi * (3.0 / 5.0) * float(self.folds))
        k3 = np.float32(math.pi * (5.0 / 7.0) * float(self.folds))
        w_a = np.float32(0.55)
        w_b = np.float32(0.30)
        w_c = np.float32(0.15)
        g_out = np.float32(1.15)
        eff_os = (
            max(int(self.oversample), 8)
            if self.oversample >= 2
            else int(self.oversample)
        )
        inter_sos = None
        if eff_os >= 2:
            from scipy import signal

            inter_sos = signal.butter(
                4,
                min(0.45, (0.42 * float(sr)) / (0.5 * float(sr * eff_os))),
                btype="lowpass",
                output="sos",
            )

        def _fold_nl(x_in: np.ndarray) -> np.ndarray:
            x = x_in * drive + bias
            y = w_a * np.sin(x * k1) + w_b * np.sin(x * k2) + w_c * np.sin(x * k3)
            if inter_sos is not None:
                y = safe_sosfilt(inter_sos, y.astype(np.float64), axis=0).astype(
                    np.float32
                )
            y *= g_out
            np.tanh(y, out=y)
            return y

        wet = oversampled_process(
            dry,
            _fold_nl,
            oversample=eff_os,
            sample_rate=sr,
            frames_first=True,
            chunk_size=65536,
        )
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 11. SkreamFX


@dataclass
class SkreamFX(_CallableFX):
    """Tube-screamer style mid-hump asymmetric overdrive (``danja/downspout`` ``skream``, MIT)."""

    drive: float = 4.5
    tone_hz: float = 3200.0
    level: float = 0.85
    mix: float = 1.0
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.drive = _validate_finite("drive", self.drive, 0.5, 20.0)
        self.tone_hz = _validate_finite("tone_hz", self.tone_hz, 600.0, 10000.0)
        self.level = _validate_finite("level", self.level, 0.0, 2.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "drive": {"min": 0.5, "max": 20.0, "default": 4.5},
            "tone_hz": {"min": 600.0, "max": 10000.0, "default": 3200.0, "unit": "Hz"},
            "level": {"min": 0.0, "max": 2.0, "default": 0.85},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 720 Hz mid-hump pre-emphasis, asymmetric diode clipping, and passive tone."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        pre = _biquad_peaking(_one_pole_highpass(dry, 140.0, sr), 720.0, 1.2, 7.5, sr)
        drive = float(self.drive)

        def _diode_nl(x_in: np.ndarray) -> np.ndarray:
            x = x_in.astype(np.float64) * drive
            return np.where(x >= 0.0, np.tanh(x), np.tanh(x * 0.82) * 1.08).astype(
                np.float32
            )

        clipped = oversampled_process(
            pre,
            _diode_nl,
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        clipped = _one_pole_highpass(clipped, 20.0, sr)
        toned = (_one_pole_lowpass(clipped, self.tone_hz, sr) * self.level).astype(
            np.float32
        )
        return _blend(dry, toned, self.mix)


# ---------------------------------------------------------------------- 12. SpliffFX


@dataclass
class SpliffFX(_CallableFX):
    """Multiband split-and-saturate processor (``danja/downspout`` ``spliff``, MIT)."""

    low_hz: float = 220.0
    high_hz: float = 2600.0
    low_drive: float = 1.5
    mid_drive: float = 3.0
    high_drive: float = 2.0
    mix: float = 0.8
    oversample: int = 4

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.low_hz = _validate_finite("low_hz", self.low_hz, 40.0, 1200.0)
        self.high_hz = _validate_finite("high_hz", self.high_hz, 800.0, 12000.0)
        self.low_drive = _validate_finite("low_drive", self.low_drive, 0.5, 12.0)
        self.mid_drive = _validate_finite("mid_drive", self.mid_drive, 0.5, 12.0)
        self.high_drive = _validate_finite("high_drive", self.high_drive, 0.5, 12.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "low_hz": {"min": 40.0, "max": 1200.0, "default": 220.0, "unit": "Hz"},
            "high_hz": {"min": 800.0, "max": 12000.0, "default": 2600.0, "unit": "Hz"},
            "low_drive": {"min": 0.5, "max": 12.0, "default": 1.5},
            "mid_drive": {"min": 0.5, "max": 12.0, "default": 3.0},
            "high_drive": {"min": 0.5, "max": 12.0, "default": 2.0},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.8},
            "oversample": {"choices": [1, 2, 4, 8], "default": 4},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Split signal into 3 bands and apply independent saturation per band."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        from vibewhl.core.dsp import oversampled_process

        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(dry, self.low_hz, sr)
        rest = dry - low
        mid = _one_pole_lowpass(rest, self.high_hz, sr)
        high = rest - mid
        # Batch all 3 stereo bands into a single (6, N) oversampled_process call
        stacked = np.vstack([low, mid, high]).astype(np.float32, copy=False)
        drives = np.array(
            [
                self.low_drive,
                self.low_drive,
                self.mid_drive,
                self.mid_drive,
                self.high_drive,
                self.high_drive,
            ],
            dtype=np.float32,
        )
        inv_norms = np.array(
            [
                1.0 / max(1.0, self.low_drive * 0.7),
                1.0 / max(1.0, self.low_drive * 0.7),
                1.0 / max(1.0, self.mid_drive * 0.7),
                1.0 / max(1.0, self.mid_drive * 0.7),
                1.0 / max(1.0, self.high_drive * 0.7),
                1.0 / max(1.0, self.high_drive * 0.7),
            ],
            dtype=np.float32,
        )
        sat_all = oversampled_process(
            stacked,
            lambda x: (
                np.tanh(x * drives[np.newaxis, :]) * inv_norms[np.newaxis, :]
            ).astype(np.float32),
            oversample=self.oversample,
            sample_rate=sr,
            frames_first=True,
        )
        wet = (sat_all[0:2] + sat_all[2:4] + sat_all[4:6]).astype(np.float32)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 13. TreatmentFX


@dataclass
class TreatmentFX(_CallableFX):
    """Lo-fi tape/vinyl/radio treatment chain (``danja/downspout`` ``treatment``, MIT)."""

    hp_hz: float = 220.0
    lp_hz: float = 4200.0
    wow_depth_ms: float = 2.0
    saturation: float = 0.45
    noise_level: float = 0.015
    mix: float = 0.85
    oversample: int = 4
    seed: int = 513

    def __post_init__(self) -> None:
        from vibewhl.core.dsp import validate_oversample

        self.hp_hz = _validate_finite("hp_hz", self.hp_hz, 20.0, 2000.0)
        self.lp_hz = _validate_finite("lp_hz", self.lp_hz, 500.0, 18000.0)
        self.wow_depth_ms = _validate_finite(
            "wow_depth_ms", self.wow_depth_ms, 0.0, 12.0
        )
        self.saturation = _validate_finite("saturation", self.saturation, 0.0, 1.0)
        self.noise_level = _validate_finite("noise_level", self.noise_level, 0.0, 0.25)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)
        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "hp_hz": {"min": 20.0, "max": 2000.0, "default": 220.0, "unit": "Hz"},
            "lp_hz": {"min": 500.0, "max": 18000.0, "default": 4200.0, "unit": "Hz"},
            "wow_depth_ms": {"min": 0.0, "max": 12.0, "default": 2.0, "unit": "ms"},
            "saturation": {"min": 0.0, "max": 1.0, "default": 0.45},
            "noise_level": {"min": 0.0, "max": 0.25, "default": 0.015},
            "mix": {"min": 0.0, "max": 1.0, "default": 0.85},
            "oversample": {
                "choices": [1, 2, 4, 8],
                "default": 4,
                "value_type": "int",
                "scale": "discrete",
            },
            "seed": {"min": 0, "max": 999999, "default": 513},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply vintage tape/vinyl/radio bandpass, wow drift, saturation, and hiss."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        n = buf.num_samples
        t = np.arange(n, dtype=np.float64) / float(sr)
        d_samps = (
            (2.5 + self.wow_depth_ms * np.sin(2.0 * math.pi * 0.65 * t)) * 0.001 * sr
        )
        wowed = np.vstack(
            [
                _fractional_delay_1d(dry[0], d_samps),
                _fractional_delay_1d(dry[1], d_samps),
            ]
        ).astype(np.float32)
        band = _one_pole_highpass(
            _one_pole_lowpass(wowed, self.lp_hz, sr), self.hp_hz, sr
        )
        from vibewhl.core.dsp import oversampled_process

        drive = float(1.0 + 3.5 * self.saturation)
        drive32 = np.float32(drive)
        inv_norm = np.float32(1.0 / max(1.0, drive * 0.7))
        sat = oversampled_process(
            band,
            lambda up: np.tanh(up * drive32) * inv_norm,
            oversample=self.oversample,
            sample_rate=sr,
        )
        if self.noise_level > 0.0:
            rng = np.random.default_rng(int(self.seed))
            hiss = rng.standard_normal((2, n)).astype(np.float32) * self.noise_level
            hiss = _one_pole_lowpass(hiss, self.lp_hz, sr)
            sat = (sat + hiss).astype(np.float32)
        return _blend(dry, sat, self.mix)


# ---------------------------------------------------------------------- 14. EMixFX


@dataclass
class EMixFX(_CallableFX):
    """Equal-power stereo wet/dry & channel-balance mixer utility (``danja/downspout`` ``e-mix``, MIT)."""

    balance: float = 0.0
    gain_db: float = 0.0
    swap_lr: bool = False
    invert_phase: bool = False
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.balance = _validate_finite("balance", self.balance, -1.0, 1.0)
        self.gain_db = _validate_finite("gain_db", self.gain_db, -36.0, 24.0)
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "balance": {"min": -1.0, "max": 1.0, "default": 0.0},
            "gain_db": {"min": -36.0, "max": 24.0, "default": 0.0, "unit": "dB"},
            "swap_lr": {"default": False},
            "invert_phase": {"default": False},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply equal-power stereo balance, gain trim, swap/polarity, and equal-power mix."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sig = dry[::-1].copy() if self.swap_lr else dry.copy()
        angle = (self.balance + 1.0) * (math.pi * 0.25)
        gl = math.cos(angle) * math.sqrt(2.0)
        gr = math.sin(angle) * math.sqrt(2.0)
        gain = (10.0 ** (self.gain_db / 20.0)) * (-1.0 if self.invert_phase else 1.0)
        wet = np.vstack([sig[0] * gl * gain, sig[1] * gr * gain]).astype(np.float32)
        # Equal-power wet/dry blend
        m = float(np.clip(self.mix, 0.0, 1.0))
        out = math.cos(m * math.pi * 0.5) * dry + math.sin(m * math.pi * 0.5) * wet
        return AudioBuffer(_sanitize_stereo(out))


# ---------------------------------------------------------------------- 15. PMixFX


@dataclass
class PMixFX(_CallableFX):
    """Parallel/mid-side matrix mixer utility (``danja/downspout`` ``p-mix``, MIT)."""

    mid_db: float = 0.0
    side_db: float = 0.0
    width: float = 1.0
    parallel_gain: float = 0.0
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.mid_db = _validate_finite("mid_db", self.mid_db, -36.0, 18.0)
        self.side_db = _validate_finite("side_db", self.side_db, -36.0, 18.0)
        self.width = _validate_finite("width", self.width, 0.0, 2.5)
        self.parallel_gain = _validate_finite(
            "parallel_gain", self.parallel_gain, 0.0, 1.0
        )
        self.mix = _validate_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "mid_db": {"min": -36.0, "max": 18.0, "default": 0.0, "unit": "dB"},
            "side_db": {"min": -36.0, "max": 18.0, "default": 0.0, "unit": "dB"},
            "width": {"min": 0.0, "max": 2.5, "default": 1.0},
            "parallel_gain": {"min": 0.0, "max": 1.0, "default": 0.0},
            "mix": {"min": 0.0, "max": 1.0, "default": 1.0},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply mid/side matrix gain, stereo width, and parallel dry reinforcement."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        mid = 0.5 * (dry[0] + dry[1]) * (10.0 ** (self.mid_db / 20.0))
        side = 0.5 * (dry[0] - dry[1]) * (10.0 ** (self.side_db / 20.0)) * self.width
        ms_out = np.vstack([mid + side, mid - side]).astype(np.float32)
        wet = (ms_out + self.parallel_gain * dry).astype(np.float32)
        return _blend(dry, wet, self.mix)


# ---------------------------------------------------------------------- 16. TMixFX


@dataclass
class TMixFX(_CallableFX):
    """3-band crossover trim/tilt mixer utility (``danja/downspout`` ``t-mix``, MIT)."""

    low_hz: float = 250.0
    high_hz: float = 3000.0
    low_db: float = 0.0
    mid_db: float = 0.0
    high_db: float = 0.0
    output_db: float = 0.0

    def __post_init__(self) -> None:
        self.low_hz = _validate_finite("low_hz", self.low_hz, 40.0, 1500.0)
        self.high_hz = _validate_finite("high_hz", self.high_hz, 800.0, 12000.0)
        self.low_db = _validate_finite("low_db", self.low_db, -24.0, 24.0)
        self.mid_db = _validate_finite("mid_db", self.mid_db, -24.0, 24.0)
        self.high_db = _validate_finite("high_db", self.high_db, -24.0, 24.0)
        self.output_db = _validate_finite("output_db", self.output_db, -24.0, 18.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "low_hz": {"min": 40.0, "max": 1500.0, "default": 250.0, "unit": "Hz"},
            "high_hz": {"min": 800.0, "max": 12000.0, "default": 3000.0, "unit": "Hz"},
            "low_db": {"min": -24.0, "max": 24.0, "default": 0.0, "unit": "dB"},
            "mid_db": {"min": -24.0, "max": 24.0, "default": 0.0, "unit": "dB"},
            "high_db": {"min": -24.0, "max": 24.0, "default": 0.0, "unit": "dB"},
            "output_db": {"min": -24.0, "max": 18.0, "default": 0.0, "unit": "dB"},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Apply 3-band crossover trim and master output trim."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        dry = buf.data.astype(np.float32, copy=False)
        sr = buf.sample_rate
        low = _one_pole_lowpass(dry, self.low_hz, sr)
        rest = dry - low
        mid = _one_pole_lowpass(rest, self.high_hz, sr)
        high = rest - mid
        gl = 10.0 ** (self.low_db / 20.0)
        gm = 10.0 ** (self.mid_db / 20.0)
        gh = 10.0 ** (self.high_db / 20.0)
        go = 10.0 ** (self.output_db / 20.0)
        out = (gl * low + gm * mid + gh * high) * go
        return AudioBuffer(_sanitize_stereo(out))


# ---------------------------------------------------------------------- 17. ScopeAnalyzer


@dataclass(frozen=True)
class ScopeResult:
    """Structured oscilloscope & stereo metering result from :class:`ScopeAnalyzer`."""

    peak_l: float
    peak_r: float
    peak_dbfs: float
    rms_l: float
    rms_r: float
    rms_dbfs: float
    crest_factor_db: float
    stereo_correlation: float
    dc_offset_l: float
    dc_offset_r: float
    waveform_l: tuple[float, ...]
    waveform_r: tuple[float, ...]
    num_samples: int
    sample_rate: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of oscilloscope metrics."""
        return {
            "peak_l": self.peak_l,
            "peak_r": self.peak_r,
            "peak_dbfs": self.peak_dbfs,
            "rms_l": self.rms_l,
            "rms_r": self.rms_r,
            "rms_dbfs": self.rms_dbfs,
            "crest_factor_db": self.crest_factor_db,
            "stereo_correlation": self.stereo_correlation,
            "dc_offset_l": self.dc_offset_l,
            "dc_offset_r": self.dc_offset_r,
            "waveform_l": list(self.waveform_l),
            "waveform_r": list(self.waveform_r),
            "num_samples": self.num_samples,
            "sample_rate": self.sample_rate,
        }


@dataclass
class ScopeAnalyzer(_CallableFX):
    """Deterministic waveform/oscilloscope & stereo analyzer (``danja/downspout`` ``scope``, MIT)."""

    trace_points: int = 128

    def __post_init__(self) -> None:
        self.trace_points = _validate_int("trace_points", self.trace_points, 8, 4096)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "trace_points": {"min": 8, "max": 4096, "default": 128},
        }

    def analyze(self, buf: AudioBuffer) -> ScopeResult:
        """Compute peak, RMS, crest factor, stereo correlation, DC offset, and waveform traces."""
        n = buf.num_samples
        sr = buf.sample_rate
        if n == 0:
            return ScopeResult(
                peak_l=0.0,
                peak_r=0.0,
                peak_dbfs=-120.0,
                rms_l=0.0,
                rms_r=0.0,
                rms_dbfs=-120.0,
                crest_factor_db=0.0,
                stereo_correlation=0.0,
                dc_offset_l=0.0,
                dc_offset_r=0.0,
                waveform_l=(),
                waveform_r=(),
                num_samples=0,
                sample_rate=sr,
            )
        left = buf.data[0].astype(np.float64)
        right = buf.data[1].astype(np.float64)
        peak_l = float(np.max(np.abs(left)))
        peak_r = float(np.max(np.abs(right)))
        peak_max = max(peak_l, peak_r)
        rms_l = float(np.sqrt(np.mean(left**2)))
        rms_r = float(np.sqrt(np.mean(right**2)))
        rms_avg = float(np.sqrt(0.5 * (rms_l**2 + rms_r**2)))
        peak_dbfs = 20.0 * math.log10(peak_max) if peak_max > 1e-6 else -120.0
        rms_dbfs = 20.0 * math.log10(rms_avg) if rms_avg > 1e-6 else -120.0
        crest_db = (
            max(0.0, peak_dbfs - rms_dbfs)
            if peak_max > 1e-6 and rms_avg > 1e-6
            else 0.0
        )
        denom = math.sqrt(float(np.sum(left**2) * np.sum(right**2)))
        corr = (
            float(np.clip(np.sum(left * right) / denom, -1.0, 1.0))
            if denom > 1e-12
            else 0.0
        )
        dc_l = float(np.mean(left))
        dc_r = float(np.mean(right))
        pts = min(self.trace_points, n)
        idx = np.linspace(0, n - 1, pts, dtype=np.int64)
        wf_l = tuple(float(left[i]) for i in idx)
        wf_r = tuple(float(right[i]) for i in idx)
        return ScopeResult(
            peak_l=peak_l,
            peak_r=peak_r,
            peak_dbfs=peak_dbfs,
            rms_l=rms_l,
            rms_r=rms_r,
            rms_dbfs=rms_dbfs,
            crest_factor_db=crest_db,
            stereo_correlation=corr,
            dc_offset_l=dc_l,
            dc_offset_r=dc_r,
            waveform_l=wf_l,
            waveform_r=wf_r,
            num_samples=n,
            sample_rate=sr,
        )

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        """Pass-through audio stage so ``ScopeAnalyzer`` can sit inline in an ``FXChain``."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        return AudioBuffer(_sanitize_stereo(buf.data))

    def summary(self, buf: AudioBuffer) -> dict[str, Any]:
        """Return a JSON-serializable oscilloscope analysis summary."""
        return self.analyze(buf).to_dict()
