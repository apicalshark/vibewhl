"""SWTD Audio Dynamics, Drive, EQ, Filter, Utility & Sidechain FX (13 MPL-2.0 processors).

Pure-Python/NumPy/SciPy source-code ports of 13 ``swtdr34mz-afk`` (SWTD Audio,
MPL-2.0 — compatible with GPL-3.0-or-later) audio effects. All processors operate
deterministically on canonical ``(2, N)`` float32 ``AudioBuffer`` objects at
48 kHz, use strictly lazy ``scipy`` imports, expose validated
``parameter_specs()``, and are callable both standalone (``fx(buf)`` /
``fx.process(buf)``) and inside ``FXChain.add_stage``.

Processors:
1. ``DreckschleuderFX`` (``DRECKSCHLEUDER``) — tape-in-front + 5-type overdrive + 5-mass spring web + frequency stereo spread
2. ``KlebstoffFX`` (``KLEBSTOFF``) — SSL-style bus compressor with HOLD->PUMP macro and 2-stage AUTO release
3. ``BlutdruckFX`` (``BLUTDRUCK``) — fast 1176-style feedback FET compressor with RATIO ALL-buttons-in mode
4. ``GewaltenteilungFX`` (``GEWALTENTEILUNG``) — 3-band Linkwitz-Riley 24 dB/oct OTT-style upward/downward compressor
5. ``FaustschlagFX`` (``FAUSTSCHLAG``) — level-independent dual-envelope dB transient designer with peak clipper
6. ``EndstationFX`` (``ENDSTATION``) — mastering clipper + 4x-oversampled look-ahead brickwall limiter + TPDF dither
7. ``HellseherFX`` (``HELLSEHER``) — 40-band adaptive spectral balance/tilt equalizer (RECOVER / TAME)
8. ``ZahnarztFX`` (``ZAHNARZT``) — STFT narrow-band dynamic resonance suppressor & voice-referenced de-esser
9. ``FettnapfFX`` (``FETTNAPF``) — analog channel strip (asymmetric tube above 110 Hz, low iron transformer, 75 Hz bump, air)
10. ``WachhundFX`` (``WACHHUND``) — 3-band parallel resonant SVF with envelope follower and automatic resonance leash
11. ``TuersteherFX`` (``TUERSTEHER``) — 16-step beat-synced rhythmic gate with 3 dB hysteresis threshold
12. ``LuftpumpeFX`` (``LUFTPUMPE``) — 16-point monotone-cubic volume shaper with optional low-only crossover split
13. ``Pump3FX`` (``PUMP3``) — kick/grid/MIDI sidechain ducker & envelope-curve pumper with 5 curve shapes & CC export
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.dsp import one_pole_highpass, one_pole_lowpass
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent
from vibewhl.fx._ecosystem_base import (
    _blend,
    _CallableFX,
)
from vibewhl.fx._ecosystem_base import _sanitize_stereo as _sanitize
from vibewhl.fx._ecosystem_base import _validate_choice as _val_choice
from vibewhl.fx._ecosystem_base import _validate_finite as _val_finite

__all__ = [
    "BLUTDRUCK_PRESETS",
    "DRECKSCHLEUDER_PRESETS",
    "DRECKSCHLEUDER_TYPES",
    "ENDSTATION_PRESETS",
    "FAUSTSCHLAG_PRESETS",
    "FETTNAPF_PRESETS",
    "GEWALTENTEILUNG_PRESETS",
    "HELLSEHER_PRESETS",
    "KLEBSTOFF_PRESETS",
    "LUFTPUMPE_PRESETS",
    "PUMP3_SHAPES",
    "TUERSTEHER_PRESETS",
    "WACHHUND_PRESETS",
    "ZAHNARZT_PRESETS",
    "BlutdruckFX",
    "DreckschleuderFX",
    "EndstationFX",
    "FaustschlagFX",
    "FettnapfFX",
    "GewaltenteilungFX",
    "HellseherFX",
    "KlebstoffFX",
    "LuftpumpeFX",
    "Pump3FX",
    "TuersteherFX",
    "WachhundFX",
    "ZahnarztFX",
]

DRECKSCHLEUDER_TYPES: tuple[str, ...] = ("scream", "od", "blues", "gold", "rodent")
DRECKSCHLEUDER_PRESETS: tuple[str, ...] = ("init", "bandsalat", "schlamm", "zentrifuge")
KLEBSTOFF_PRESETS: tuple[str, ...] = (
    "init",
    "mix_glue",
    "drum_bus",
    "four_on_the_floor",
)
BLUTDRUCK_PRESETS: tuple[str, ...] = (
    "init",
    "snare_that_talks",
    "steady_bass",
    "room_crush",
)
GEWALTENTEILUNG_PRESETS: tuple[str, ...] = (
    "init",
    "mix_tidy",
    "modern_bass",
    "everything_forward",
)
FAUSTSCHLAG_PRESETS: tuple[str, ...] = (
    "init",
    "kick_in_the_chest",
    "dry_room",
    "soft_hands",
)
ENDSTATION_PRESETS: tuple[str, ...] = ("init", "streaming", "club", "just_the_safety")
HELLSEHER_PRESETS: tuple[str, ...] = (
    "init",
    "clear_glass",
    "calm_the_mix",
    "second_sight",
)
ZAHNARZT_PRESETS: tuple[str, ...] = (
    "init",
    "harsh_guitars",
    "voice_without_teeth",
    "ringing_drums",
)
FETTNAPF_PRESETS: tuple[str, ...] = (
    "init",
    "big_voice",
    "wide_bass",
    "stepped_right_in_it",
)
WACHHUND_PRESETS: tuple[str, ...] = (
    "init",
    "growl",
    "on_the_leash",
    "beware_of_the_dog",
)
TUERSTEHER_PRESETS: tuple[str, ...] = (
    "init",
    "trance_licence",
    "slow_night",
    "not_tonight",
)
LUFTPUMPE_PRESETS: tuple[str, ...] = (
    "init",
    "big_room",
    "only_the_bass_ducks",
    "breathing_in",
)
PUMP3_SHAPES: tuple[str, ...] = ("pump", "smooth", "linear", "gate", "bounce")


# ------------------------------------------------------------------ Shared Helpers


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def _lin_to_db(x: np.ndarray) -> np.ndarray:
    return (20.0 * np.log10(np.maximum(np.abs(x), 1e-7))).astype(np.float32)


def _lp1(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return one_pole_lowpass(x, cutoff_hz, sr, min_cutoff_hz=10.0)


def _hp1(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return one_pole_highpass(x, cutoff_hz, sr, min_cutoff_hz=10.0)


def _biquad_peak(
    x: np.ndarray, freq_hz: float, q: float, gain_db: float, sr: int
) -> np.ndarray:
    from scipy.signal import lfilter

    if abs(gain_db) < 1e-4:
        return x.astype(np.float32, copy=True)
    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.1, 18.0))
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return lfilter(
        np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64),
        np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64),
        x.astype(np.float64),
        axis=-1,
    ).astype(np.float32)


def _biquad_svf(
    x: np.ndarray,
    freq_hz: float,
    q: float,
    mode: str,
    sr: int,
    *,
    zi: np.ndarray | None = None,
    return_zf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.2, 16.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    if mode == "lp":
        b = [(1.0 - cos_w0) * 0.5 / a0, (1.0 - cos_w0) / a0, (1.0 - cos_w0) * 0.5 / a0]
    elif mode == "hp":
        b = [(1.0 + cos_w0) * 0.5 / a0, -(1.0 + cos_w0) / a0, (1.0 + cos_w0) * 0.5 / a0]
    else:
        b = [alpha / a0, 0.0, -alpha / a0]
    a = [1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0]
    b_arr = np.array(b, dtype=np.float64)
    a_arr = np.array(a, dtype=np.float64)
    x64 = x.astype(np.float64)
    if return_zf or zi is not None:
        z_in = (
            zi if zi is not None else np.zeros((*x64.shape[:-1], 2), dtype=np.float64)
        )
        y, zf = lfilter(b_arr, a_arr, x64, axis=-1, zi=z_in)
        if return_zf:
            return y.astype(np.float32), zf
        return y.astype(np.float32)
    return lfilter(b_arr, a_arr, x64, axis=-1).astype(np.float32)


def _lr4_split(x: np.ndarray, freq_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """24 dB/oct Linkwitz-Riley-style crossover split whose bands sum flat."""
    from scipy.signal import butter, sosfilt

    fc = float(np.clip(freq_hz, 30.0, 0.42 * sr))
    sos_lp = butter(2, fc / (0.5 * sr), btype="low", output="sos")
    lo = sosfilt(
        sos_lp, sosfilt(sos_lp, x.astype(np.float64), axis=-1), axis=-1
    ).astype(np.float32)
    hi = (x - lo).astype(np.float32)
    return lo, hi


def _env_follow_ar(
    x: np.ndarray, attack_ms: float, release_ms: float, sr: int
) -> np.ndarray:
    """Fast decimated-block attack/release envelope follower."""
    n = x.shape[-1]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    hop = 16
    n_full, rem = divmod(n, hop)
    nb = n_full + (1 if rem else 0)
    a = np.abs(x)
    blk = np.empty((1, nb), dtype=np.float64)
    if n_full > 0:
        blk[0, :n_full] = a[: n_full * hop].reshape(n_full, hop).max(axis=1)
    if rem > 0:
        blk[0, n_full] = float(np.max(a[n_full * hop :]))
    dt = float(hop) / float(sr)
    ka = math.exp(-dt / max(1e-4, attack_ms * 0.001))
    kr = math.exp(-dt / max(1e-4, release_ms * 0.001))
    from vibewhl.core.dsp import _asymmetric_ar_envelope_blocks

    env = _asymmetric_ar_envelope_blocks(blk, ka, kr)[0].astype(np.float32)
    return np.repeat(env, hop)[:n]


def _monotone_cubic_curve(points: tuple[float, ...], t_arr: np.ndarray) -> np.ndarray:
    """Evaluate LUFTPUMPE's 16-point Fritsch-Carlson monotone cubic curve."""
    k_pts = len(points)
    y = np.asarray(points, dtype=np.float64)
    d = np.diff(y)
    slopes = np.zeros(k_pts, dtype=np.float64)
    for j in range(k_pts):
        a = d[0] if j == 0 else d[j - 1]
        b = d[-1] if j >= k_pts - 1 else d[j]
        slopes[j] = 0.0 if a * b <= 0.0 else (2.0 * a * b) / (a + b)

    x_pos = np.clip(t_arr, 0.0, 0.999999) * float(k_pts - 1)
    idx = np.clip(np.floor(x_pos).astype(np.int64), 0, k_pts - 2)
    u = x_pos - idx
    y0 = y[idx]
    h = d[idx]
    s0 = slopes[idx]
    s1 = slopes[idx + 1]
    val = y0 + u * (s0 + u * (3.0 * h - 2.0 * s0 - s1 + u * (s0 + s1 - 2.0 * h)))
    return np.clip(val, 0.0, 1.0).astype(np.float32)


def _pump3_shape_at(shape: str, tension: float, x: np.ndarray) -> np.ndarray:
    """Exact PUMP3 release curve equation from ``core/Pump.cpp``."""
    xc = np.clip(x, 0.0, 1.0).astype(np.float64)
    k = 2.0 ** (float(np.clip(tension, -1.0, 1.0)) * 1.6)
    w = np.power(xc, k)
    if shape == "smooth":
        return (0.5 + 0.5 * np.cos(np.pi * w)).astype(np.float32)
    if shape == "linear":
        return (1.0 - w).astype(np.float32)
    if shape == "gate":
        return np.where(w < 0.9, 1.0, (1.0 - w) / 0.1).astype(np.float32)
    if shape == "bounce":
        return (np.power(1.0 - w, 2.2) - 0.22 * np.sin(np.pi * w) * w).astype(
            np.float32
        )
    return np.power(1.0 - w, 2.2).astype(np.float32)


# ------------------------------------------------------------------ 1. DreckschleuderFX


@dataclass
class DreckschleuderFX(_CallableFX):
    """DRECKSCHLEUDER: tape-in-front + 5-type stereo overdrive + 5-mass spring web + spread."""

    push: float = 0.35
    tape: float = 0.5
    age: float = 0.2
    drive: float = 0.5
    tone: float = 0.5
    mass: float = 0.5
    chaos: float = 0.3
    spread: float = 0.6
    mix: float = 1.0
    level_db: float = 0.0
    collapse: bool = False
    drive_type: str = "scream"
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "bandsalat": {
            "push": 0.45,
            "tape": 0.85,
            "age": 0.72,
            "drive": 0.45,
            "drive_type": "blues",
            "spread": 0.7,
        },
        "schlamm": {
            "push": 0.78,
            "tape": 0.65,
            "drive": 0.82,
            "tone": 0.3,
            "mass": 0.85,
            "chaos": 0.65,
            "drive_type": "rodent",
        },
        "zentrifuge": {
            "push": 0.68,
            "tape": 0.5,
            "drive": 0.72,
            "mass": 0.35,
            "chaos": 0.8,
            "spread": 0.95,
            "drive_type": "od",
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, DRECKSCHLEUDER_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(DreckschleuderFX, k, None):
                setattr(self, k, v)
        for nm in (
            "push",
            "tape",
            "age",
            "drive",
            "tone",
            "mass",
            "chaos",
            "spread",
            "mix",
        ):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.level_db = _val_finite("level_db", self.level_db, -24.0, 12.0)
        self.collapse = bool(self.collapse)
        self.drive_type = _val_choice(
            "drive_type", self.drive_type, DRECKSCHLEUDER_TYPES
        )
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "push": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "tape": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "age": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "drive": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "tone": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "mass": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "chaos": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "spread": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "drive_type": {
                "type": "choice",
                "choices": list(DRECKSCHLEUDER_TYPES),
                "default": "scream",
            },
            "collapse": {"type": "bool", "default": False},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "level_db": {"type": "float", "min": -24.0, "max": 12.0, "default": 0.0},
            "oversample": {"type": "int", "min": 1, "max": 8, "default": 4},
            "preset": {
                "type": "choice",
                "choices": list(DRECKSCHLEUDER_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())

        in_rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        eff_drive = float(
            np.clip(
                self.drive + 0.45 * self.push + (0.35 if self.collapse else 0.0),
                0.0,
                1.0,
            )
        )
        eff_chaos = float(
            np.clip(
                self.chaos + 0.4 * self.push + (0.45 if self.collapse else 0.0),
                0.0,
                1.0,
            )
        )

        from vibewhl.core.dsp import (
            adaa1_asym_tanh,
            adaa1_hard_clip,
            adaa1_tanh,
            oversampled_process,
        )

        # 1. Tape front-end: linear head bump (1x) + ADAA1 oversampled saturation + age LP (1x)
        y = _biquad_peak(x, 85.0, 0.9, 3.0 * self.tape, sr)
        t_gain = 1.0 + 3.2 * self.tape
        if t_gain > 1.01:
            t_gain32 = np.float32(t_gain)
            inv_t_norm = np.float32(1.0 / math.tanh(t_gain))

            def _tape_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                shaped, st_new = adaa1_tanh(
                    up * t_gain32, axis=0, x_prev=st, return_state=True
                )
                return shaped * inv_t_norm, st_new

            y = oversampled_process(
                y,
                _tape_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )
        if self.age > 1e-4:
            y = _lp1(y, 16500.0 * (0.2**self.age), sr)

        # 2. 5-mass spring web modulation from input envelope
        env = _env_follow_ar(
            np.max(np.abs(y), axis=0), 4.0, 40.0 + 180.0 * self.mass, sr
        )
        t = np.arange(n, dtype=np.float32) / float(sr)
        web_f = 1.8 + 8.0 * (1.0 - self.mass)
        web_mod = (eff_chaos * 0.35) * env * np.sin(2.0 * np.pi * web_f * t)

        # 3. Five overdrive topologies (ADAA1 nonlinearities inside oversampled_process)
        # Pack bias_1x as channel 2 of a (3, N) buffer so soxr upsamples it alongside stereo audio.
        gain = 1.2 + 12.0 * (eff_drive**1.6)
        bias_row = (0.08 * web_mod).astype(np.float32)[np.newaxis, :]

        if self.drive_type == "scream":
            lo = _lp1(y, 260.0, sr)
            hi = _biquad_peak(y - lo, 950.0, 0.85, 5.0 * eff_drive, sr)
            g32 = np.float32(gain)
            inv_g = np.float32(1.0 / math.tanh(gain))

            def _scream_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                out = np.empty_like(up)
                shaped, st_new = adaa1_tanh(
                    up[:, :2] * g32 + up[:, 2:3], axis=0, x_prev=st, return_state=True
                )
                out[:, :2] = shaped * inv_g
                out[:, 2] = np.float32(0.0)
                return out, st_new

            hi_sat = oversampled_process(
                np.vstack([hi, bias_row]),
                _scream_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )[:2]
            d = lo + hi_sat
        elif self.drive_type == "od":
            hp = _hp1(y, 180.0, sr)
            g32 = np.float32(gain)

            def _od_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                out = np.empty_like(up)
                u = up[:, :2] * g32 + np.float32(0.18) + up[:, 2:3]
                shaped, st_new = adaa1_asym_tanh(
                    u,
                    pos_gain=1.15,
                    neg_gain=0.85,
                    axis=0,
                    x_prev=st,
                    return_state=True,
                )
                out[:, :2] = shaped
                out[:, 2] = np.float32(0.0)
                return out, st_new

            d = oversampled_process(
                np.vstack([hp, bias_row]),
                _od_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )[:2]
        elif self.drive_type == "blues":
            g_b = np.float32(1.0 + 4.0 * eff_drive)

            def _blues_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                st1, st2 = st if st is not None else (None, None)
                out = np.empty_like(up)
                s1, st1_new = adaa1_tanh(
                    up[:, :2] * g_b, axis=0, x_prev=st1, return_state=True
                )
                s2, st2_new = adaa1_tanh(
                    s1 * g_b + up[:, 2:3], axis=0, x_prev=st2, return_state=True
                )
                out[:, :2] = s2
                out[:, 2] = np.float32(0.0)
                return out, (st1_new, st2_new)

            d = oversampled_process(
                np.vstack([y, bias_row]),
                _blues_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )[:2]
        elif self.drive_type == "gold":
            clean = y
            g_gd = np.float32(1.0 + 6.0 * eff_drive)

            def _gold_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                out = np.empty_like(up)
                shaped, st_new = adaa1_tanh(
                    up[:, :2] * g_gd + up[:, 2:3], axis=0, x_prev=st, return_state=True
                )
                out[:, :2] = shaped * np.float32(0.9)
                out[:, 2] = np.float32(0.0)
                return out, st_new

            dirty = oversampled_process(
                np.vstack([y, bias_row]),
                _gold_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )[:2]
            d = (1.0 - eff_drive) * clean + eff_drive * dirty
        else:
            # rodent: ADAA1 hard symmetric clipping (oversampled) + 1x filter
            g_r = np.float32(gain * 1.35)

            def _rodent_fn(up: np.ndarray, st: Any) -> tuple[np.ndarray, Any]:
                out = np.empty_like(up)
                shaped, st_new = adaa1_hard_clip(
                    up[:, :2] * g_r + up[:, 2:3],
                    limit=0.85,
                    axis=0,
                    x_prev=st,
                    return_state=True,
                )
                out[:, :2] = shaped
                out[:, 2] = np.float32(0.0)
                return out, st_new

            d = oversampled_process(
                np.vstack([y, bias_row]),
                _rodent_fn,
                oversample=self.oversample,
                frames_first=True,
                chunk_size=65536,
                stateful=True,
            )[:2]
            d = _lp1(d, 900.0 + 12000.0 * self.tone, sr)

        # Post tone shaping (linear 1x)
        tone_fc = 800.0 + 14000.0 * self.tone
        d = _lp1(d, tone_fc, sr)

        # 4. Frequency-placed stereo spread (linear 1x LR4 split)
        b_lo, b_rest = _lr4_split(d, 150.0, sr)
        b_mid, b_hi = _lr4_split(b_rest, 2200.0, sr)
        lo_m = 0.5 * (b_lo[0] + b_lo[1])
        w_mid = 1.0 + 0.6 * self.spread
        w_hi = 1.0 + 1.1 * self.spread
        m_mid, s_mid = 0.5 * (b_mid[0] + b_mid[1]), 0.5 * (b_mid[0] - b_mid[1]) * w_mid
        m_hi, s_hi = 0.5 * (b_hi[0] + b_hi[1]), 0.5 * (b_hi[0] - b_hi[1]) * w_hi
        wet = np.stack(
            [lo_m + m_mid + s_mid + m_hi + s_hi, lo_m + m_mid - s_mid + m_hi - s_hi],
            axis=0,
        )

        # Auto level match + output level + oversampled hearing protection ceiling
        out_rms = float(np.sqrt(np.mean(wet * wet)) + 1e-6)
        wet_scaled = (
            wet * np.float32((in_rms / out_rms) * _db_to_lin(self.level_db))
        ).astype(np.float32, copy=False)
        wet = oversampled_process(
            wet_scaled, lambda up: np.tanh(up), oversample=self.oversample
        )
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 2. KlebstoffFX


@dataclass
class KlebstoffFX(_CallableFX):
    """KLEBSTOFF: SSL-style console bus compressor with HOLD->PUMP macro and 2-stage AUTO release."""

    pump: float = 0.35
    threshold_db: float = -18.0
    ratio: str = "4:1"
    attack_ms: float = 10.0
    release_ms: float = 100.0
    auto_release: bool = True
    lowcut_hz: float = 80.0
    makeup_db: float = 0.0
    mix: float = 1.0
    preset: str = "init"

    _RATIO_MAP: ClassVar[dict[str, float]] = {"2:1": 2.0, "4:1": 4.0, "10:1": 10.0}
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "mix_glue": {
            "pump": 0.25,
            "threshold_db": -16.0,
            "ratio": "2:1",
            "attack_ms": 30.0,
            "auto_release": True,
            "makeup_db": 2.0,
        },
        "drum_bus": {
            "pump": 0.65,
            "threshold_db": -20.0,
            "ratio": "4:1",
            "attack_ms": 10.0,
            "release_ms": 100.0,
            "auto_release": False,
            "makeup_db": 3.5,
        },
        "four_on_the_floor": {
            "pump": 0.9,
            "threshold_db": -24.0,
            "ratio": "10:1",
            "attack_ms": 3.0,
            "release_ms": 100.0,
            "auto_release": False,
            "makeup_db": 4.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, KLEBSTOFF_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(KlebstoffFX, k, None):
                setattr(self, k, v)
        self.pump = _val_finite("pump", self.pump, 0.0, 1.0)
        self.threshold_db = _val_finite("threshold_db", self.threshold_db, -40.0, 0.0)
        if self.ratio not in self._RATIO_MAP:
            raise ParameterValidationError(
                f"ratio must be one of {tuple(self._RATIO_MAP)}, got {self.ratio!r}",
                code="invalid_fx_parameter",
            )
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 0.1, 100.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 20.0, 1500.0)
        self.auto_release = bool(self.auto_release)
        self.lowcut_hz = _val_finite("lowcut_hz", self.lowcut_hz, 20.0, 300.0)
        self.makeup_db = _val_finite("makeup_db", self.makeup_db, -12.0, 12.0)
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "pump": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "threshold_db": {
                "type": "float",
                "min": -40.0,
                "max": 0.0,
                "default": -18.0,
            },
            "ratio": {
                "type": "choice",
                "choices": ["2:1", "4:1", "10:1"],
                "default": "4:1",
            },
            "attack_ms": {"type": "float", "min": 0.1, "max": 100.0, "default": 10.0},
            "release_ms": {
                "type": "float",
                "min": 20.0,
                "max": 1500.0,
                "default": 100.0,
            },
            "auto_release": {"type": "bool", "default": True},
            "lowcut_hz": {"type": "float", "min": 20.0, "max": 300.0, "default": 80.0},
            "makeup_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(KLEBSTOFF_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        sc = _hp1(x, self.lowcut_hz, sr) if self.lowcut_hz > 21.0 else x
        peak = np.max(np.abs(sc), axis=0)
        lvl_db = _lin_to_db(peak)

        # HOLD -> PUMP macro shifts threshold, knee, and release breathing
        thr = self.threshold_db - 6.0 * self.pump
        knee = 8.0 * (1.0 - 0.85 * self.pump)
        r_val = self._RATIO_MAP[self.ratio]
        over = lvl_db - thr
        if knee > 0.5:
            gr_raw = np.where(
                over <= -0.5 * knee,
                0.0,
                np.where(
                    over >= 0.5 * knee,
                    over * (1.0 - 1.0 / r_val),
                    ((over + 0.5 * knee) ** 2) / (2.0 * knee) * (1.0 - 1.0 / r_val),
                ),
            )
        else:
            gr_raw = np.maximum(over, 0.0) * (1.0 - 1.0 / r_val)

        if self.auto_release:
            gr_fast = _env_follow_ar(gr_raw, self.attack_ms, 80.0, sr)
            gr_slow = _env_follow_ar(gr_raw, self.attack_ms, 650.0, sr)
            gr_db = 0.55 * gr_fast + 0.45 * gr_slow
        else:
            gr_db = _env_follow_ar(gr_raw, self.attack_ms, self.release_ms, sr)

        gain = np.power(10.0, (-gr_db + self.makeup_db) / 20.0).astype(np.float32)
        wet = x * gain[np.newaxis, :]
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 3. BlutdruckFX


@dataclass
class BlutdruckFX(_CallableFX):
    """BLUTDRUCK: fast 1176-style feedback FET compressor with RATIO ALL-buttons-in mode."""

    input_db: float = 14.0
    ratio: str = "4:1"
    attack_ms: float = 0.4
    release_ms: float = 160.0
    output_db: float = 0.0
    grit: float = 0.25
    sccut_hz: float = 20.0
    mix: float = 1.0
    oversample: int = 4
    preset: str = "init"

    _RATIOS: ClassVar[dict[str, float]] = {
        "4:1": 4.0,
        "8:1": 8.0,
        "12:1": 12.0,
        "20:1": 20.0,
        "all": 25.0,
    }
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "snare_that_talks": {
            "input_db": 18.0,
            "ratio": "8:1",
            "attack_ms": 0.8,
            "release_ms": 120.0,
            "grit": 0.4,
        },
        "steady_bass": {
            "input_db": 16.0,
            "ratio": "4:1",
            "attack_ms": 0.3,
            "release_ms": 220.0,
            "sccut_hz": 90.0,
        },
        "room_crush": {
            "input_db": 28.0,
            "ratio": "all",
            "attack_ms": 0.05,
            "release_ms": 90.0,
            "grit": 0.75,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, BLUTDRUCK_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(BlutdruckFX, k, None):
                setattr(self, k, v)
        self.input_db = _val_finite("input_db", self.input_db, 0.0, 40.0)
        self.ratio = _val_choice("ratio", self.ratio, tuple(self._RATIOS.keys()))
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 0.02, 10.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 40.0, 1200.0)
        self.output_db = _val_finite("output_db", self.output_db, -12.0, 12.0)
        self.grit = _val_finite("grit", self.grit, 0.0, 1.0)
        self.sccut_hz = _val_finite("sccut_hz", self.sccut_hz, 20.0, 300.0)
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "input_db": {"type": "float", "min": 0.0, "max": 40.0, "default": 14.0},
            "ratio": {
                "type": "choice",
                "choices": list(cls._RATIOS.keys()),
                "default": "4:1",
            },
            "attack_ms": {"type": "float", "min": 0.02, "max": 10.0, "default": 0.4},
            "release_ms": {
                "type": "float",
                "min": 40.0,
                "max": 1200.0,
                "default": 160.0,
            },
            "output_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "grit": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "sccut_hz": {"type": "float", "min": 20.0, "max": 300.0, "default": 20.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "oversample": {
                "type": "int",
                "value_type": "int",
                "scale": "discrete",
                "choices": [1, 2, 4, 8],
                "default": 4,
            },
            "preset": {
                "type": "choice",
                "choices": list(BLUTDRUCK_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        driven = x * _db_to_lin(self.input_db)
        sc = _hp1(driven, self.sccut_hz, sr) if self.sccut_hz > 21.0 else driven
        lvl_db = _lin_to_db(np.max(np.abs(sc), axis=0))
        thr_db = -24.0 if self.ratio == "all" else -16.0
        r_val = self._RATIOS[self.ratio]
        # Feedback-style softer-leaning curve (or over-folded ALL mode)
        over = np.maximum(lvl_db - thr_db, 0.0)
        gr_target = over * (1.0 - 1.0 / r_val)
        if self.ratio == "all":
            gr_target = gr_target + 0.12 * np.maximum(over - 6.0, 0.0)
        gr_db = _env_follow_ar(gr_target, self.attack_ms, self.release_ms, sr)
        wet = driven * np.power(10.0, -gr_db / 20.0)[np.newaxis, :]

        # FET output stage grit (oversampled + static silence bias cancelled)
        eff_grit = min(1.0, self.grit + (0.35 if self.ratio == "all" else 0.0))
        if eff_grit > 1e-4:
            from vibewhl.core.dsp import dc_block, oversampled_process

            g = float(1.0 + 3.0 * eff_grit)
            bias = float(0.05 * eff_grit)
            b_tanh = np.float32(math.tanh(bias))
            g32 = np.float32(g)
            bias32 = np.float32(bias)
            inv_norm = np.float32(1.0 / math.tanh(g))
            wet = oversampled_process(
                wet.astype(np.float32, copy=False),
                lambda up: (np.tanh(up * g32 + bias32) - b_tanh) * inv_norm,
                oversample=self.oversample,
                sample_rate=sr,
            )
            wet = wet * _db_to_lin(self.output_db - 0.55 * self.input_db)
            wet = _sanitize(
                dc_block(wet.astype(np.float32, copy=False), sample_rate=sr)
            )
            return _blend(x, wet, self.mix)
        wet = wet * _db_to_lin(self.output_db - 0.55 * self.input_db)
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 4. GewaltenteilungFX


@dataclass
class GewaltenteilungFX(_CallableFX):
    """GEWALTENTEILUNG: 3-band Linkwitz-Riley 24 dB/oct OTT-style upward/downward compressor."""

    low: float = 0.5
    mid: float = 0.5
    high: float = 0.5
    down: float = 0.6
    up: float = 0.4
    time: float = 1.0
    depth: float = 0.6
    output_db: float = 0.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "mix_tidy": {
            "low": 0.4,
            "mid": 0.45,
            "high": 0.5,
            "down": 0.5,
            "up": 0.25,
            "depth": 0.4,
        },
        "modern_bass": {
            "low": 0.85,
            "mid": 0.7,
            "high": 0.6,
            "down": 0.8,
            "up": 0.65,
            "depth": 0.8,
        },
        "everything_forward": {
            "low": 0.75,
            "mid": 0.85,
            "high": 0.85,
            "down": 0.85,
            "up": 0.75,
            "depth": 0.9,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, GEWALTENTEILUNG_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(GewaltenteilungFX, k, None):
                setattr(self, k, v)
        for nm in ("low", "mid", "high", "down", "up", "depth"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.time = _val_finite("time", self.time, 0.25, 4.0)
        self.output_db = _val_finite("output_db", self.output_db, -12.0, 12.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "low": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "mid": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "high": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "down": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "up": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "time": {"type": "float", "min": 0.25, "max": 4.0, "default": 1.0},
            "depth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "output_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "preset": {
                "type": "choice",
                "choices": list(GEWALTENTEILUNG_PRESETS),
                "default": "init",
            },
        }

    def _ott_band(self, band: np.ndarray, amt: float, sr: int) -> np.ndarray:
        env = _env_follow_ar(
            np.max(np.abs(band), axis=0), 6.0 * self.time, 90.0 * self.time, sr
        )
        db = _lin_to_db(env)
        down_gr = np.maximum(db - (-18.0), 0.0) * (0.75 * self.down)
        up_lift = np.clip((-32.0) - db, 0.0, 18.0) * (0.55 * self.up) * (db > -65.0)
        net_db = (up_lift - down_gr) * amt * self.depth
        gain = np.power(10.0, np.clip(net_db, -24.0, 18.0) / 20.0).astype(np.float32)
        return (band * gain[np.newaxis, :]).astype(np.float32)

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        b_lo, rest = _lr4_split(x, 160.0, sr)
        b_mid, b_hi = _lr4_split(rest, 2800.0, sr)
        out = (
            self._ott_band(b_lo, self.low, sr)
            + self._ott_band(b_mid, self.mid, sr)
            + self._ott_band(b_hi, self.high, sr)
        )
        return AudioBuffer(_sanitize(out * _db_to_lin(self.output_db)))


# ------------------------------------------------------------------ 5. FaustschlagFX


@dataclass
class FaustschlagFX(_CallableFX):
    """FAUSTSCHLAG: level-independent dual-envelope dB transient designer with peak clipper."""

    punch: float = 0.4
    sustain: float = 0.0
    length_ms: float = 25.0
    sense: float = 0.5
    focus_hz: float = 20.0
    clip: float = 0.25
    output_db: float = 0.0
    mix: float = 1.0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "kick_in_the_chest": {
            "punch": 0.72,
            "sustain": -0.2,
            "length_ms": 35.0,
            "clip": 0.4,
        },
        "dry_room": {"punch": 0.2, "sustain": -0.75, "length_ms": 40.0, "sense": 0.65},
        "soft_hands": {"punch": -0.55, "sustain": 0.35, "length_ms": 20.0, "clip": 0.1},
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, FAUSTSCHLAG_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(FaustschlagFX, k, None):
                setattr(self, k, v)
        self.punch = _val_finite("punch", self.punch, -1.0, 1.0)
        self.sustain = _val_finite("sustain", self.sustain, -1.0, 1.0)
        self.length_ms = _val_finite("length_ms", self.length_ms, 5.0, 120.0)
        self.sense = _val_finite("sense", self.sense, 0.0, 1.0)
        self.focus_hz = _val_finite("focus_hz", self.focus_hz, 20.0, 4000.0)
        self.clip = _val_finite("clip", self.clip, 0.0, 1.0)
        self.output_db = _val_finite("output_db", self.output_db, -12.0, 12.0)
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "punch": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.4},
            "sustain": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "length_ms": {"type": "float", "min": 5.0, "max": 120.0, "default": 25.0},
            "sense": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "focus_hz": {"type": "float", "min": 20.0, "max": 4000.0, "default": 20.0},
            "clip": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "output_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "oversample": {"type": "int", "min": 1, "max": 8, "default": 4},
            "preset": {
                "type": "choice",
                "choices": list(FAUSTSCHLAG_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        det_src = _hp1(x, self.focus_hz, sr) if self.focus_hz > 25.0 else x
        peak = np.max(np.abs(det_src), axis=0)
        fast = _lin_to_db(_env_follow_ar(peak, 0.8, self.length_ms, sr))
        slow = _lin_to_db(
            _env_follow_ar(peak, self.length_ms, self.length_ms * 4.0, sr)
        )
        diff = fast - slow
        scale = 0.6 + 1.2 * self.sense
        att_db = np.clip(np.maximum(diff, 0.0) * self.punch * scale, -18.0, 18.0)
        sus_db = np.clip(np.maximum(-diff, 0.0) * self.sustain * scale, -18.0, 18.0)
        gain = np.power(10.0, (att_db + sus_db) / 20.0).astype(np.float32)
        wet = x * gain[np.newaxis, :]
        if self.clip > 1e-4:
            from vibewhl.core.dsp import oversampled_process

            ceil = np.float32(max(0.2, 1.0 - 0.35 * self.clip))
            inv_ceil = np.float32(1.0 / float(ceil))
            wet = oversampled_process(
                wet,
                lambda up: np.tanh(up * inv_ceil) * ceil,
                oversample=self.oversample,
            )
        wet = wet * _db_to_lin(self.output_db)
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 6. EndstationFX


@dataclass
class EndstationFX(_CallableFX):
    """ENDSTATION: mastering clipper + 4x-oversampled look-ahead brickwall limiter + TPDF dither."""

    gain_db: float = 0.0
    clip: float = 0.25
    ceiling_db: float = -1.0
    release_ms: float = 120.0
    look_ms: float = 2.0
    link: float = 1.0
    dither: str = "off"
    seed: int = 0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "streaming": {
            "gain_db": 4.0,
            "clip": 0.2,
            "ceiling_db": -1.0,
            "release_ms": 140.0,
            "dither": "24bit",
        },
        "club": {
            "gain_db": 8.0,
            "clip": 0.55,
            "ceiling_db": -0.3,
            "release_ms": 80.0,
            "dither": "16bit",
        },
        "just_the_safety": {
            "gain_db": 0.0,
            "clip": 0.0,
            "ceiling_db": -1.0,
            "release_ms": 180.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, ENDSTATION_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(EndstationFX, k, None):
                setattr(self, k, v)
        self.gain_db = _val_finite("gain_db", self.gain_db, 0.0, 24.0)
        self.clip = _val_finite("clip", self.clip, 0.0, 1.0)
        self.ceiling_db = _val_finite("ceiling_db", self.ceiling_db, -12.0, 0.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 10.0, 1000.0)
        self.look_ms = _val_finite("look_ms", self.look_ms, 0.5, 5.0)
        self.link = _val_finite("link", self.link, 0.0, 1.0)
        self.dither = _val_choice("dither", self.dither, ("off", "16bit", "24bit"))
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "gain_db": {"type": "float", "min": 0.0, "max": 24.0, "default": 0.0},
            "clip": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "ceiling_db": {"type": "float", "min": -12.0, "max": 0.0, "default": -1.0},
            "release_ms": {
                "type": "float",
                "min": 10.0,
                "max": 1000.0,
                "default": 120.0,
            },
            "look_ms": {"type": "float", "min": 0.5, "max": 5.0, "default": 2.0},
            "link": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "dither": {
                "type": "choice",
                "choices": ["off", "16bit", "24bit"],
                "default": "off",
            },
            "oversample": {"type": "int", "min": 1, "max": 8, "default": 4},
            "preset": {
                "type": "choice",
                "choices": list(ENDSTATION_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        from scipy.ndimage import maximum_filter1d

        from vibewhl.core.dsp import measure_true_peak_dbtp, oversampled_process

        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        ceil = _db_to_lin(self.ceiling_db)
        y_in = (x * np.float32(_db_to_lin(self.gain_db))).astype(np.float32, copy=False)
        factor = int(self.oversample)
        sr_os = sr * factor
        # -0.05 dB margin absorbs decimation-filter Gibbs ripple
        ceil_os = ceil * _db_to_lin(-0.05) if factor > 1 else ceil

        def _limit_os(up: np.ndarray) -> np.ndarray:
            y = up
            if self.clip > 1e-4:
                clip_thr = np.float32(max(1e-4, ceil_os * (1.5 - 0.5 * self.clip)))
                y = np.tanh(y / clip_thr) * clip_thr

            look_n = max(1, round(self.look_ms * 0.001 * sr_os))
            abs_l = np.abs(y[0])
            abs_r = np.abs(y[1])
            abs_m = np.maximum(abs_l, abs_r)
            det_l = np.float32(self.link) * abs_m + np.float32(1.0 - self.link) * abs_l
            det_r = np.float32(self.link) * abs_m + np.float32(1.0 - self.link) * abs_r

            pk_l = maximum_filter1d(det_l, size=look_n * 2 + 1, mode="nearest")
            pk_r = maximum_filter1d(det_r, size=look_n * 2 + 1, mode="nearest")
            env_l = _env_follow_ar(pk_l, 0.2, self.release_ms, sr_os)
            env_r = _env_follow_ar(pk_r, 0.2, self.release_ms, sr_os)

            c32 = np.float32(ceil_os)
            g_l = np.minimum(np.float32(1.0), c32 / np.maximum(env_l, np.float32(1e-7)))
            g_r = np.minimum(np.float32(1.0), c32 / np.maximum(env_r, np.float32(1e-7)))
            limited = np.stack([y[0] * g_l, y[1] * g_r], axis=0)
            return np.clip(limited, -c32, c32)

        out = oversampled_process(y_in, _limit_os, oversample=factor)
        res_buf = AudioBuffer(_sanitize(out))
        # Post-downsample 4x VHQ true-peak safety trim
        tp = measure_true_peak_dbtp(res_buf, oversample=4, quality="VHQ")
        if np.isfinite(tp) and tp > float(self.ceiling_db):
            res_buf = res_buf.apply_gain_db((float(self.ceiling_db) - 0.01) - tp)
        out = res_buf.data.copy()

        # 1x TPDF dither
        if self.dither != "off":
            rng = np.random.default_rng(self.seed + 707)
            lsb = 1.0 / (32768.0 if self.dither == "16bit" else 8388608.0)
            tpdf = (
                rng.uniform(-1.0, 1.0, out.shape) + rng.uniform(-1.0, 1.0, out.shape)
            ) * (0.5 * lsb)
            out = np.clip(out + tpdf.astype(np.float32), -ceil, ceil)

        return AudioBuffer(_sanitize(out))


# ------------------------------------------------------------------ 7. HellseherFX


@dataclass
class HellseherFX(_CallableFX):
    """HELLSEHER: 40-band adaptive spectral balance equalizer (RECOVER / TAME / BRIGHTEN)."""

    recover: float = 0.35
    tame: float = 0.35
    brighten: float = 0.0
    bias: float = 0.0
    speed: float = 0.5
    range_db: float = 6.0
    mix: float = 1.0
    level_db: float = 0.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "clear_glass": {
            "recover": 0.55,
            "tame": 0.45,
            "brighten": 0.3,
            "range_db": 7.0,
        },
        "calm_the_mix": {
            "recover": 0.2,
            "tame": 0.72,
            "brighten": -0.15,
            "range_db": 8.0,
        },
        "second_sight": {"recover": 0.65, "tame": 0.65, "speed": 0.75, "range_db": 9.0},
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, HELLSEHER_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(HellseherFX, k, None):
                setattr(self, k, v)
        for nm in ("recover", "tame", "speed", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.brighten = _val_finite("brighten", self.brighten, -1.0, 1.0)
        self.bias = _val_finite("bias", self.bias, -1.0, 1.0)
        self.range_db = _val_finite("range_db", self.range_db, 1.0, 15.0)
        self.level_db = _val_finite("level_db", self.level_db, -12.0, 12.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "recover": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "tame": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "brighten": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "bias": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "speed": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "range_db": {"type": "float", "min": 1.0, "max": 15.0, "default": 6.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "level_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "preset": {
                "type": "choice",
                "choices": list(HELLSEHER_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        from scipy.ndimage import uniform_filter1d
        from scipy.signal import istft, stft

        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n < 64:
            return AudioBuffer(x.copy())
        nperseg = min(1024, max(64, 1 << (n.bit_length() - 1)))
        f, _, z_l = stft(x[0], fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        _, _, z_r = stft(x[1], fs=sr, nperseg=nperseg, noverlap=nperseg // 2)

        mag = 0.5 * (np.abs(z_l) + np.abs(z_r)) + 1e-8
        log_mag = 20.0 * np.log10(mag)
        # Neighbourhood reference across frequency + time smoothing
        neigh = uniform_filter1d(log_mag, size=9, axis=0, mode="nearest")
        diff = log_mag - neigh
        # RECOVER lifts valleys below neighbourhood; TAME pulls down peaks above
        delta_db = np.where(
            diff > 0.0,
            -diff * self.tame * 0.65,
            -diff * self.recover * 0.65,
        )
        # Tilt / brighten across log frequency
        tilt = (np.log2(np.maximum(f, 20.0) / 1000.0) / 5.0)[:, np.newaxis]
        delta_db = delta_db + (self.brighten * 4.5 + self.bias * 2.5) * tilt
        delta_db = np.clip(delta_db, -self.range_db, self.range_db)
        gain = np.power(10.0, delta_db / 20.0)

        _, y_l = istft(z_l * gain, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        _, y_r = istft(z_r * gain, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        wet = np.stack([y_l[:n], y_r[:n]], axis=0).astype(np.float32) * _db_to_lin(
            self.level_db
        )
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 8. ZahnarztFX


def _zahnarzt_robust_baseline_1d_kernel(db: np.ndarray, win: int) -> np.ndarray:
    """Fast O(N) 2-pass winsorized 1-D frequency-axis baseline estimator per frame.

    Computes a local moving average along the frequency axis, clips narrow-band
    peaks/dips symmetrically around the first-pass mean (suppressing resonance bias),
    and runs a second O(1)-per-bin moving average. Runs ~60x faster than 2-D
    ``scipy.ndimage.median_filter`` while remaining unbiased on broadband spectra.
    """
    n_frames = db.shape[0]
    n_bins = db.shape[1]
    out = np.empty((n_frames, n_bins), dtype=np.float32)
    half = win // 2
    inv_w = np.float32(1.0 / float(win))
    clip_span = np.float32(3.0)
    mu1 = np.empty(n_bins, dtype=np.float32)
    clipped = np.empty(n_bins, dtype=np.float32)
    for t in range(n_frames):
        row = db[t]
        acc = np.float32(0.0)
        for k in range(-half, half + 1):
            idx = 0 if k < 0 else (n_bins - 1 if k >= n_bins else k)
            acc += row[idx]
        mu1[0] = acc * inv_w
        for b in range(1, n_bins):
            old_i = b - 1 - half
            old_i = max(old_i, 0)
            new_i = b + half
            if new_i >= n_bins:
                new_i = n_bins - 1
            acc += row[new_i] - row[old_i]
            mu1[b] = acc * inv_w
        for b in range(n_bins):
            v = row[b]
            m = mu1[b]
            hi = m + clip_span
            lo = m - clip_span
            if v > hi:
                clipped[b] = hi
            elif v < lo:
                clipped[b] = lo
            else:
                clipped[b] = v
        acc = np.float32(0.0)
        for k in range(-half, half + 1):
            idx = 0 if k < 0 else (n_bins - 1 if k >= n_bins else k)
            acc += clipped[idx]
        out[t, 0] = acc * inv_w
        for b in range(1, n_bins):
            old_i = b - 1 - half
            old_i = max(old_i, 0)
            new_i = b + half
            if new_i >= n_bins:
                new_i = n_bins - 1
            acc += clipped[new_i] - clipped[old_i]
            out[t, b] = acc * inv_w
    return out


def _zahnarzt_smooth_cut_stateful_kernel(
    cut_arr: np.ndarray,
    state: np.ndarray,
    ka: float,
    kr: float,
) -> None:
    """In-place stateful per-bin attack/release smoother along frame axis 0."""
    n_frames = cut_arr.shape[0]
    n_bins = cut_arr.shape[1]
    ka32 = np.float32(ka)
    kr32 = np.float32(kr)
    for t_idx in range(n_frames):
        for b in range(n_bins):
            v = cut_arr[t_idx, b]
            cur = state[b]
            k = ka32 if v > cur else kr32
            cur = v + k * (cur - v)
            cut_arr[t_idx, b] = cur
            state[b] = cur


def _zahnarzt_smooth_cut_kernel(
    cut_arr: np.ndarray, ka: float, kr: float
) -> np.ndarray:
    n_bins = cut_arr.shape[0]
    n_frames = cut_arr.shape[1]
    out = np.empty((n_bins, n_frames), dtype=np.float32)
    ka32 = np.float32(ka)
    kr32 = np.float32(kr)
    for b in range(n_bins):
        cur = np.float32(0.0)
        for t_idx in range(n_frames):
            v = cut_arr[b, t_idx]
            k = ka32 if v > cur else kr32
            cur = v + k * (cur - v)
            out[b, t_idx] = cur
    return out


@dataclass
class ZahnarztFX(_CallableFX):
    """ZAHNARZT: STFT narrow-band dynamic resonance suppressor and voice-referenced de-esser."""

    depth: float = 0.4
    sharpness: float = 0.5
    flow_hz: float = 150.0
    fhigh_hz: float = 14000.0
    deess: float = 0.0
    attack_ms: float = 8.0
    release_ms: float = 90.0
    mix: float = 1.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "harsh_guitars": {
            "depth": 0.6,
            "sharpness": 0.65,
            "flow_hz": 1200.0,
            "fhigh_hz": 8500.0,
        },
        "voice_without_teeth": {
            "depth": 0.35,
            "flow_hz": 2000.0,
            "fhigh_hz": 12000.0,
            "deess": 0.72,
        },
        "ringing_drums": {
            "depth": 0.7,
            "sharpness": 0.8,
            "flow_hz": 200.0,
            "fhigh_hz": 6000.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, ZAHNARZT_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(ZahnarztFX, k, None):
                setattr(self, k, v)
        for nm in ("depth", "sharpness", "deess", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.flow_hz = _val_finite("flow_hz", self.flow_hz, 20.0, 5000.0)
        self.fhigh_hz = _val_finite("fhigh_hz", self.fhigh_hz, 1000.0, 20000.0)
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 1.0, 100.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 20.0, 1000.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "depth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "sharpness": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "flow_hz": {"type": "float", "min": 20.0, "max": 5000.0, "default": 150.0},
            "fhigh_hz": {
                "type": "float",
                "min": 1000.0,
                "max": 20000.0,
                "default": 14000.0,
            },
            "deess": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "attack_ms": {"type": "float", "min": 1.0, "max": 100.0, "default": 8.0},
            "release_ms": {
                "type": "float",
                "min": 20.0,
                "max": 1000.0,
                "default": 90.0,
            },
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(ZAHNARZT_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        from vibewhl.core.dsp import (
            _get_jit_kernel,
            condition_stft_mask,
            process_stft_chunks_f32,
        )

        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n < 64 or self.mix <= 0.0:
            return AudioBuffer(x.copy())
        nperseg = min(1024, max(64, 1 << (n.bit_length() - 1)))
        nfft = 2 * nperseg
        noverlap = (3 * nperseg) // 4
        hop = nperseg - noverlap

        f = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
        n_bins = f.size
        in_band = ((f >= self.flow_hz) & (f <= self.fhigh_hz)).astype(np.float32)[
            np.newaxis, :
        ]
        win = max(9, round(29 - 18 * self.sharpness)) | 1
        depth_scale = np.float32(1.2 * self.depth)
        has_deess = self.deess > 1e-4
        s_mask_f32 = (
            ((f >= 4500.0) & (f <= 11000.0)).astype(np.float32)[np.newaxis, :]
            if has_deess
            else None
        )
        v_mask_f32 = (
            ((f >= 200.0) & (f <= 2500.0)).astype(np.float32)[np.newaxis, :]
            if has_deess
            else None
        )
        deess_f32 = np.float32(self.deess)

        dt = float(hop) / float(sr)
        ka = math.exp(-dt / max(1e-4, self.attack_ms * 0.001))
        kr = math.exp(-dt / max(1e-4, self.release_ms * 0.001))
        ka32 = np.float32(ka)
        kr32 = np.float32(kr)

        baseline_kernel = _get_jit_kernel(_zahnarzt_robust_baseline_1d_kernel)
        smooth_kernel = _get_jit_kernel(_zahnarzt_smooth_cut_stateful_kernel)
        smooth_state = np.zeros(n_bins, dtype=np.float32)

        def _boxcar_1d_fallback(arr: np.ndarray, w: int) -> np.ndarray:
            half = w // 2
            padded_arr = np.pad(arr, ((0, 0), (half, half)), mode="edge")
            cs = np.cumsum(padded_arr, axis=1, dtype=np.float64)
            cs = np.pad(cs, ((0, 0), (1, 0)))
            return ((cs[:, w:] - cs[:, :-w]) / float(w)).astype(np.float32)

        def _zahnarzt_chunk(
            spec_chunk: np.ndarray,
            _start_frame: int,
            _n_frames: int,
            _fft: int,
            _h: int,
        ) -> np.ndarray:
            # spec_chunk has shape (2, m_chunk, n_bins) complex64
            mag = np.float32(0.5) * (np.abs(spec_chunk[0]) + np.abs(spec_chunk[1]))
            mag += np.float32(1e-8)
            db = np.log10(mag)
            db *= np.float32(20.0)

            if baseline_kernel is not _zahnarzt_robust_baseline_1d_kernel:
                baseline = baseline_kernel(db, win)
            else:
                mu1 = _boxcar_1d_fallback(db, win)
                clipped = np.clip(db, mu1 - np.float32(3.0), mu1 + np.float32(3.0))
                baseline = _boxcar_1d_fallback(clipped, win)

            # In-place excess & cut_db computation
            db -= baseline
            del baseline
            db -= np.float32(2.5)
            np.maximum(db, np.float32(0.0), out=db)
            db *= in_band
            db *= depth_scale
            np.minimum(db, np.float32(18.0), out=db)

            if has_deess and s_mask_f32 is not None and v_mask_f32 is not None:
                s_energy = np.mean(mag * s_mask_f32, axis=1, keepdims=True)
                v_energy = np.mean(
                    mag * v_mask_f32, axis=1, keepdims=True
                ) + np.float32(1e-7)
                s_excess = np.maximum(
                    np.float32(20.0)
                    * np.log10((s_energy + np.float32(1e-8)) / v_energy)
                    + np.float32(6.0),
                    np.float32(0.0),
                )
                db += s_mask_f32 * np.minimum(s_excess * deess_f32, np.float32(12.0))
            del mag

            if smooth_kernel is not _zahnarzt_smooth_cut_stateful_kernel:
                smooth_kernel(db, smooth_state, float(ka), float(kr))
            else:
                cur = smooth_state
                for t_idx in range(db.shape[0]):
                    v = db[t_idx]
                    k = np.where(v > cur, ka32, kr32)
                    cur = v + k * (cur - v)
                    db[t_idx] = cur
                smooth_state[:] = cur

            db *= np.float32(-0.05)
            np.power(np.float32(10.0), db, out=db)
            gain = condition_stft_mask(db, max_ir_half_len=nperseg // 2, n_fft=nfft)
            del db
            spec_chunk *= gain[np.newaxis, :, :]
            return spec_chunk

        wet = process_stft_chunks_f32(
            x.astype(np.float32, copy=False),
            _zahnarzt_chunk,
            n_fft=nperseg,
            hop=hop,
            chunk_frames=256,
            zero_pad=2,
            scipy_scaling=True,
            clamp_fft=False,
            clamp_hop=False,
        )
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 9. FettnapfFX


@dataclass
class FettnapfFX(_CallableFX):
    """FETTNAPF: analog input channel with asymmetric tube (>110 Hz), iron transformer, 75 Hz bump & air."""

    fat: float = 0.4
    input_db: float = 0.0
    tube: float = 0.4
    iron: float = 0.5
    bump: float = 0.4
    air: float = 0.3
    cut_hz: float = 20.0
    output_db: float = 0.0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "big_voice": {
            "fat": 0.5,
            "tube": 0.55,
            "iron": 0.4,
            "bump": 0.35,
            "air": 0.65,
            "cut_hz": 85.0,
        },
        "wide_bass": {"fat": 0.65, "tube": 0.45, "iron": 0.8, "bump": 0.75, "air": 0.2},
        "stepped_right_in_it": {
            "fat": 0.92,
            "input_db": 6.0,
            "tube": 0.85,
            "iron": 0.85,
            "bump": 0.65,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, FETTNAPF_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(FettnapfFX, k, None):
                setattr(self, k, v)
        for nm in ("fat", "tube", "iron", "bump", "air"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.input_db = _val_finite("input_db", self.input_db, -12.0, 24.0)
        self.cut_hz = _val_finite("cut_hz", self.cut_hz, 20.0, 300.0)
        self.output_db = _val_finite("output_db", self.output_db, -24.0, 12.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "fat": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "input_db": {"type": "float", "min": -12.0, "max": 24.0, "default": 0.0},
            "tube": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "iron": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "bump": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "air": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "cut_hz": {"type": "float", "min": 20.0, "max": 300.0, "default": 20.0},
            "output_db": {"type": "float", "min": -24.0, "max": 12.0, "default": 0.0},
            "oversample": {"type": "int", "min": 1, "max": 8, "default": 4},
            "preset": {
                "type": "choice",
                "choices": list(FETTNAPF_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        from vibewhl.core.dsp import oversampled_process

        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        y = (x * np.float32(_db_to_lin(self.input_db))).astype(np.float32, copy=False)
        if self.cut_hz > 21.0:
            y = _hp1(y, self.cut_hz, sr)

        factor = int(self.oversample)
        eff_factor = max(factor, 8) if factor >= 2 else factor
        sr_os = sr * eff_factor
        t_drive = 1.0 + 4.0 * self.tube * (0.4 + 0.8 * self.fat)
        bias = 0.12 * self.tube * self.fat
        i_drive = 1.0 + 3.0 * self.iron * (0.4 + 0.8 * self.fat)
        t_norm = float(math.tanh(t_drive))
        b_tanh = float(math.tanh(bias))
        i_norm = float(math.tanh(i_drive))
        inter_sos = None
        if eff_factor >= 2:
            from scipy import signal

            inter_sos = signal.butter(
                4,
                min(0.45, (0.42 * float(sr)) / (0.5 * float(sr_os))),
                btype="lowpass",
                output="sos",
            )

        from vibewhl.core.dsp import safe_sosfilt

        def _tube_iron_os(up: np.ndarray) -> np.ndarray:
            # Split at 110 Hz inside oversampled domain: lowest octave bypasses tube
            lo, hi = _lr4_split(up, 110.0, sr_os)
            hi_tube = (
                np.tanh(hi * np.float32(t_drive) + np.float32(bias))
                - np.float32(b_tanh)
            ) / np.float32(t_norm)
            comb = lo + hi_tube
            if inter_sos is not None:
                comb = safe_sosfilt(inter_sos, comb.astype(np.float64), axis=-1).astype(
                    np.float32
                )
            return np.tanh(comb * np.float32(i_drive)) / np.float32(i_norm)

        out = oversampled_process(y, _tube_iron_os, oversample=eff_factor)
        if self.bump > 1e-4:
            out = _biquad_peak(
                out, 75.0, 0.9, 4.5 * self.bump * (0.5 + 0.7 * self.fat), sr
            )
        if self.air > 1e-4:
            out = out + _hp1(out, 8500.0, sr) * np.float32(0.45 * self.air)
        # Oversampled soft safety ceiling after EQ boosts
        if self.bump > 1e-4 or self.air > 1e-4:
            out = oversampled_process(
                out,
                lambda up: np.tanh(up * np.float32(0.95)) / np.float32(math.tanh(0.95)),
                oversample=factor,
            )
        return AudioBuffer(_sanitize(out * _db_to_lin(self.output_db)))


# ------------------------------------------------------------------ 10. WachhundFX


@dataclass
class WachhundFX(_CallableFX):
    """WACHHUND: 3-band parallel resonant SVF with envelope follower and automatic resonance leash."""

    bite: float = 0.4
    low_hz: float = 180.0
    band_hz: float = 900.0
    high_hz: float = 4500.0
    reso: float = 0.4
    follow: float = 0.3
    attack_ms: float = 5.0
    release_ms: float = 150.0
    mix: float = 1.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "growl": {
            "bite": 0.75,
            "low_hz": 140.0,
            "band_hz": 680.0,
            "reso": 0.68,
            "follow": 0.6,
        },
        "on_the_leash": {
            "bite": 0.55,
            "reso": 0.75,
            "follow": -0.45,
            "release_ms": 220.0,
        },
        "beware_of_the_dog": {
            "bite": 0.92,
            "reso": 0.85,
            "follow": 0.85,
            "attack_ms": 2.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, WACHHUND_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(WachhundFX, k, None):
                setattr(self, k, v)
        for nm in ("bite", "reso", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.low_hz = _val_finite("low_hz", self.low_hz, 30.0, 1000.0)
        self.band_hz = _val_finite("band_hz", self.band_hz, 150.0, 6000.0)
        self.high_hz = _val_finite("high_hz", self.high_hz, 800.0, 16000.0)
        self.follow = _val_finite("follow", self.follow, -1.0, 1.0)
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 0.5, 200.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 10.0, 2000.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "bite": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "low_hz": {"type": "float", "min": 30.0, "max": 1000.0, "default": 180.0},
            "band_hz": {"type": "float", "min": 150.0, "max": 6000.0, "default": 900.0},
            "high_hz": {
                "type": "float",
                "min": 800.0,
                "max": 16000.0,
                "default": 4500.0,
            },
            "reso": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "follow": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.3},
            "attack_ms": {"type": "float", "min": 0.5, "max": 200.0, "default": 5.0},
            "release_ms": {
                "type": "float",
                "min": 10.0,
                "max": 2000.0,
                "default": 150.0,
            },
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(WACHHUND_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        env = _env_follow_ar(
            np.max(np.abs(x), axis=0), self.attack_ms, self.release_ms, sr
        )
        q = 0.7 + 7.5 * (0.5 * self.reso + 0.5 * self.bite)
        block = 512
        wet = np.zeros_like(x)
        zi_lp: np.ndarray | None = None
        zi_bp: np.ndarray | None = None
        zi_hp: np.ndarray | None = None
        for start in range(0, n, block):
            end = min(n, start + block)
            e_m = float(np.mean(env[start:end]))
            shift = 2.0 ** (self.follow * np.clip(e_m * 3.0, 0.0, 1.5))
            seg = x[:, start:end]
            lp_res = _biquad_svf(
                seg, self.low_hz * shift, q, "lp", sr, zi=zi_lp, return_zf=True
            )
            assert isinstance(lp_res, tuple)
            lp, zi_lp = lp_res
            bp_res = _biquad_svf(
                seg, self.band_hz * shift, q, "bp", sr, zi=zi_bp, return_zf=True
            )
            assert isinstance(bp_res, tuple)
            bp, zi_bp = bp_res
            hp_res = _biquad_svf(
                seg, self.high_hz * shift, q, "hp", sr, zi=zi_hp, return_zf=True
            )
            assert isinstance(hp_res, tuple)
            hp, zi_hp = hp_res
            wet[:, start:end] = (lp + bp + hp) * 0.55

        # Automatic resonance leash: clean fast level control so resonance never breaks up
        w_env = _env_follow_ar(np.max(np.abs(wet), axis=0), 1.5, 45.0, sr)
        leash = np.minimum(1.0, 0.9 / np.maximum(w_env, 1e-6))
        wet = wet * leash[np.newaxis, :]
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 11. TuersteherFX


@dataclass
class TuersteherFX(_CallableFX):
    """TUERSTEHER: 16-step beat-synced rhythmic gate with 3 dB hysteresis threshold."""

    threshold_db: float = -80.0
    attack_ms: float = 2.0
    hold: float = 0.7
    release_ms: float = 45.0
    floor_db: float = -80.0
    swing: float = 0.0
    rate: str = "1/16"
    steps: tuple[int, ...] = (1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0)
    mix: float = 1.0
    bpm: float = 120.0
    preset: str = "init"

    _RATE_BEATS: ClassVar[dict[str, float]] = {
        "1/4": 1.0,
        "1/8": 0.5,
        "1/16": 0.25,
        "1/32": 0.125,
    }
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "trance_licence": {
            "attack_ms": 1.0,
            "hold": 0.55,
            "release_ms": 35.0,
            "steps": (1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1),
        },
        "slow_night": {
            "attack_ms": 40.0,
            "hold": 0.9,
            "release_ms": 320.0,
            "floor_db": -24.0,
            "rate": "1/8",
            "steps": (1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0),
        },
        "not_tonight": {
            "attack_ms": 0.5,
            "hold": 0.3,
            "release_ms": 15.0,
            "swing": 0.35,
            "steps": (1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0),
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, TUERSTEHER_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(TuersteherFX, k, None):
                setattr(self, k, v)
        self.threshold_db = _val_finite("threshold_db", self.threshold_db, -80.0, 0.0)
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 0.1, 100.0)
        self.hold = _val_finite("hold", self.hold, 0.0, 1.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 2.0, 1000.0)
        self.floor_db = _val_finite("floor_db", self.floor_db, -80.0, 0.0)
        self.swing = _val_finite("swing", self.swing, 0.0, 1.0)
        if self.rate not in self._RATE_BEATS:
            raise ParameterValidationError(
                f"rate must be one of {tuple(self._RATE_BEATS)}, got {self.rate!r}",
                code="invalid_fx_parameter",
            )
        if len(self.steps) != 16:
            raise ParameterValidationError(
                f"steps must have 16 entries, got {len(self.steps)}",
                code="invalid_fx_parameter",
            )
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)
        self.bpm = _val_finite("bpm", self.bpm, 40.0, 240.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "threshold_db": {
                "type": "float",
                "min": -80.0,
                "max": 0.0,
                "default": -80.0,
            },
            "attack_ms": {"type": "float", "min": 0.1, "max": 100.0, "default": 2.0},
            "hold": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.7},
            "release_ms": {"type": "float", "min": 2.0, "max": 1000.0, "default": 45.0},
            "floor_db": {"type": "float", "min": -80.0, "max": 0.0, "default": -80.0},
            "swing": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "rate": {
                "type": "choice",
                "choices": list(cls._RATE_BEATS.keys()),
                "default": "1/16",
            },
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "bpm": {"type": "float", "min": 40.0, "max": 240.0, "default": 120.0},
            "preset": {
                "type": "choice",
                "choices": list(TUERSTEHER_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        q = self._RATE_BEATS[self.rate]
        per = self.bpm / (60.0 * float(sr))
        sw = 0.5 * self.swing
        t_pair = (np.arange(n, dtype=np.float64) * per) / (2.0 * q)
        pair = np.floor(t_pair).astype(np.int64)
        f = 2.0 * (t_pair - pair)
        second = f >= (1.0 + sw)
        pos = np.where(second, (f - 1.0 - sw) / max(1e-6, 1.0 - sw), f / (1.0 + sw))
        step_idx = (pair * 2 + second.astype(np.int64)) & 15
        steps_arr = np.asarray(self.steps, dtype=np.int64)

        env = _env_follow_ar(np.max(np.abs(x), axis=0), 1.0, 30.0, sr)
        thr = 0.0 if self.threshold_db <= -79.9 else _db_to_lin(self.threshold_db)
        guest = env >= thr
        open_mask = (
            (steps_arr[step_idx] > 0) & (pos < (0.08 + 0.92 * self.hold)) & guest
        )
        gate = _env_follow_ar(
            open_mask.astype(np.float32),
            max(1.1, self.attack_ms * 0.32),
            max(1.6, self.release_ms * 0.32),
            sr,
        )
        fl = 0.0 if self.floor_db <= -79.9 else _db_to_lin(self.floor_db)
        y_gain = fl + (1.0 - fl) * gate
        wet = x * y_gain[np.newaxis, :]
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 12. LuftpumpeFX


@dataclass
class LuftpumpeFX(_CallableFX):
    """LUFTPUMPE: 16-point monotone-cubic volume shaper with optional low-only crossover."""

    pump: float = 0.7
    rate: str = "1/4"
    smooth: float = 0.3
    swing: float = 0.0
    phase: float = 0.0
    lowonly_hz: float = 40.0
    mix: float = 1.0
    bpm: float = 120.0
    curve: tuple[float, ...] = (
        0.0,
        0.07,
        0.28,
        0.46,
        0.6,
        0.71,
        0.8,
        0.87,
        0.92,
        0.95,
        0.97,
        0.99,
        1.0,
        1.0,
        1.0,
        1.0,
    )
    preset: str = "init"

    _RATE_BEATS: ClassVar[dict[str, float]] = {
        "1/1": 4.0,
        "1/2": 2.0,
        "1/4": 1.0,
        "1/8": 0.5,
        "1/16": 0.25,
    }
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "big_room": {
            "pump": 1.0,
            "smooth": 0.25,
            "curve": (
                0.0,
                0.0,
                0.06,
                0.16,
                0.3,
                0.45,
                0.59,
                0.71,
                0.81,
                0.89,
                0.94,
                0.98,
                1.0,
                1.0,
                1.0,
                1.0,
            ),
        },
        "only_the_bass_ducks": {
            "pump": 0.9,
            "lowonly_hz": 150.0,
            "smooth": 0.3,
            "curve": (
                0.0,
                0.16,
                0.52,
                0.72,
                0.85,
                0.93,
                0.98,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ),
        },
        "breathing_in": {
            "pump": 0.8,
            "rate": "1/2",
            "smooth": 0.7,
            "curve": (
                1.0,
                0.93,
                0.83,
                0.71,
                0.58,
                0.46,
                0.36,
                0.29,
                0.25,
                0.26,
                0.31,
                0.4,
                0.52,
                0.66,
                0.8,
                0.93,
            ),
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, LUFTPUMPE_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(LuftpumpeFX, k, None):
                setattr(self, k, v)
        for nm in ("pump", "smooth", "swing", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.phase = _val_finite("phase", self.phase, -0.5, 0.5)
        self.lowonly_hz = _val_finite("lowonly_hz", self.lowonly_hz, 40.0, 600.0)
        self.bpm = _val_finite("bpm", self.bpm, 40.0, 240.0)
        if self.rate not in self._RATE_BEATS:
            raise ParameterValidationError(
                f"rate must be one of {tuple(self._RATE_BEATS)}, got {self.rate!r}",
                code="invalid_fx_parameter",
            )
        if len(self.curve) != 16:
            raise ParameterValidationError(
                f"curve must have 16 points, got {len(self.curve)}",
                code="invalid_fx_parameter",
            )

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "pump": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.7},
            "rate": {
                "type": "choice",
                "choices": list(cls._RATE_BEATS.keys()),
                "default": "1/4",
            },
            "smooth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "swing": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "phase": {"type": "float", "min": -0.5, "max": 0.5, "default": 0.0},
            "lowonly_hz": {"type": "float", "min": 40.0, "max": 600.0, "default": 40.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "bpm": {"type": "float", "min": 40.0, "max": 240.0, "default": 120.0},
            "preset": {
                "type": "choice",
                "choices": list(LUFTPUMPE_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        q = self._RATE_BEATS[self.rate]
        per = self.bpm / (60.0 * float(sr))
        sw = 0.5 * self.swing
        u = (np.arange(n, dtype=np.float64) * per) / (2.0 * q) - 0.5 * self.phase
        a = 2.0 * (u - np.floor(u))
        t_cyc = np.where(
            a < (1.0 + sw), a / (1.0 + sw), (a - 1.0 - sw) / max(1e-6, 1.0 - sw)
        )
        c = _monotone_cubic_curve(self.curve, t_cyc)
        want = (1.0 - self.pump * (1.0 - c)).astype(np.float32)
        smooth_ms = 1.6 + 22.0 * (self.smooth**2) * min(1.0, q)
        g = _lp1(want, 1000.0 / (2.0 * math.pi * smooth_ms), sr)

        if self.lowonly_hz > 41.0:
            lo, hi = _lr4_split(x, max(60.0, self.lowonly_hz), sr)
            wet = lo * g[np.newaxis, :] + hi
        else:
            wet = x * g[np.newaxis, :]
        return _blend(x, wet, self.mix)


# ------------------------------------------------------------------ 13. Pump3FX


@dataclass
class Pump3FX(_CallableFX):
    """PUMP3: kick/grid/MIDI sidechain ducker & envelope-curve pumper with 5 curve shapes."""

    amount: float = 1.0
    depth: float = 0.65
    shape: str = "pump"
    mode: str = "duck"
    source: str = "grid"
    tension: float = 0.0
    attack_ms: float = 2.0
    hold_ms: float = 0.0
    release_ms: float = 220.0
    threshold_db: float = -24.0
    focus_hz: float = 150.0
    bpm: float = 124.0
    grid: tuple[int, ...] = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
    mix: float = 1.0

    def __post_init__(self) -> None:
        self.amount = _val_finite("amount", self.amount, 0.0, 1.0)
        self.depth = _val_finite("depth", self.depth, 0.0, 1.0)
        self.shape = _val_choice("shape", self.shape, PUMP3_SHAPES)
        self.mode = _val_choice("mode", self.mode, ("duck", "lift"))
        self.source = _val_choice("source", self.source, ("grid", "audio", "midi"))
        self.tension = _val_finite("tension", self.tension, -1.0, 1.0)
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 0.3, 100.0)
        self.hold_ms = _val_finite("hold_ms", self.hold_ms, 0.0, 200.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 10.0, 1500.0)
        self.threshold_db = _val_finite("threshold_db", self.threshold_db, -48.0, 0.0)
        self.focus_hz = _val_finite("focus_hz", self.focus_hz, 40.0, 400.0)
        self.bpm = _val_finite("bpm", self.bpm, 60.0, 200.0)
        if len(self.grid) != 16:
            raise ParameterValidationError(
                f"grid must have 16 steps, got {len(self.grid)}",
                code="invalid_fx_parameter",
            )
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "amount": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "depth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.65},
            "shape": {
                "type": "choice",
                "choices": list(PUMP3_SHAPES),
                "default": "pump",
            },
            "mode": {"type": "choice", "choices": ["duck", "lift"], "default": "duck"},
            "source": {
                "type": "choice",
                "choices": ["grid", "audio", "midi"],
                "default": "grid",
            },
            "tension": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "attack_ms": {"type": "float", "min": 0.3, "max": 100.0, "default": 2.0},
            "hold_ms": {"type": "float", "min": 0.0, "max": 200.0, "default": 0.0},
            "release_ms": {
                "type": "float",
                "min": 10.0,
                "max": 1500.0,
                "default": 220.0,
            },
            "threshold_db": {
                "type": "float",
                "min": -48.0,
                "max": 0.0,
                "default": -24.0,
            },
            "focus_hz": {"type": "float", "min": 40.0, "max": 400.0, "default": 150.0},
            "bpm": {"type": "float", "min": 60.0, "max": 200.0, "default": 124.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
        }

    def _compute_envelope(
        self, n: int, sr: int, sidechain: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute PUMP3 0..1 duck/lift curve over ``n`` samples."""
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        hit_samples: list[int] = []
        if self.source == "audio" and sidechain is not None:
            mono = 0.5 * (sidechain[0] + sidechain[1])
            low = _lp1(_lp1(mono, self.focus_hz, sr), self.focus_hz, sr)
            env = _env_follow_ar(low, 0.4, 50.0, sr)
            thr = _db_to_lin(self.threshold_db)
            min_gap = max(1, round(0.06 * sr))
            last = -min_gap
            above = np.where(env >= thr)[0]
            for idx in above:
                if int(idx) - last >= min_gap:
                    hit_samples.append(int(idx))
                    last = int(idx)
        else:
            step_samps = max(1, round((60.0 / self.bpm) * 0.25 * sr))
            step = 0
            pos = 0
            while pos < n:
                if self.grid[step % 16]:
                    hit_samples.append(pos)
                pos += step_samps
                step += 1

        amt_curve = np.zeros(n, dtype=np.float32)
        att_s = max(1, round(self.attack_ms * 0.001 * sr))
        hold_s = max(0, round(self.hold_ms * 0.001 * sr))
        rel_s = max(1, round(self.release_ms * 0.001 * sr))
        tot_s = att_s + hold_s + rel_s

        # Precompute single-hit envelope template
        tpl = np.zeros(tot_s, dtype=np.float32)
        ax = np.linspace(0.0, 1.0, att_s, dtype=np.float32)
        if self.shape == "smooth":
            tpl[:att_s] = ax * ax * (3.0 - 2.0 * ax)
        else:
            tpl[:att_s] = 1.0 - (1.0 - ax) * (1.0 - ax)
        tpl[att_s : att_s + hold_s] = 1.0
        rx = np.linspace(0.0, 1.0, rel_s, dtype=np.float32)
        tpl[att_s + hold_s :] = _pump3_shape_at(self.shape, self.tension, rx)

        for h in hit_samples:
            end = min(n, h + tot_s)
            length = end - h
            amt_curve[h:end] = np.maximum(amt_curve[h:end], tpl[:length])
        return amt_curve

    def generate_cc_events(
        self,
        total_beats: float = 4.0,
        *,
        cc: int = 7,
        channel: int = 0,
        rest: int = 100,
        steps_per_beat: int = 8,
    ) -> list[CCEvent]:
        """Generate PUMP3 MIDI CC envelope events (as in hardware rig mode)."""
        sr = 48000
        n = max(1, round(total_beats * (60.0 / self.bpm) * sr))
        curve = self._compute_envelope(n, sr)
        n_ev = max(1, round(total_beats * steps_per_beat))
        events: list[CCEvent] = []
        d_scale = self.depth * self.amount
        for i in range(n_ev):
            beat = float(i) / float(steps_per_beat)
            s_idx = min(n - 1, round((i / float(n_ev)) * n))
            d = float(np.clip(d_scale * float(curve[s_idx]), -0.3, 1.0))
            if self.mode == "lift":
                val = rest + (127.0 - rest) * d
            else:
                val = rest * (1.0 - d)
            events.append(
                CCEvent(
                    beat=beat,
                    controller=int(np.clip(cc, 0, 127)),
                    value=int(np.clip(round(val), 0, 127)),
                    channel=int(np.clip(channel, 0, 15)),
                )
            )
        return events

    def process(
        self, buf: AudioBuffer, *, sidechain: AudioBuffer | None = None
    ) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        sc_arr = sidechain.data if sidechain is not None else x
        curve = self._compute_envelope(x.shape[1], sr, sidechain=sc_arr)
        d = self.depth * self.amount * curve
        if self.mode == "lift":
            gain = np.clip(1.0 + 0.75 * d, 0.0, 2.0)
        else:
            gain = np.clip(1.0 - d, 0.0, 1.25)
        wet = x * gain[np.newaxis, :]
        return _blend(x, wet, self.mix)
