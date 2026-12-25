"""SWTD Audio Space, Time, Modulation & Color FX (13 MPL-2.0 processors).

Pure-Python/NumPy/SciPy source-code ports of 13 ``swtdr34mz-afk`` (SWTD Audio,
MPL-2.0 — compatible with GPL-3.0-or-later) audio effects. All processors operate
deterministically on canonical ``(2, N)`` float32 ``AudioBuffer`` objects at
48 kHz, use strictly lazy ``scipy`` imports, expose validated
``parameter_specs()``, and are callable both standalone (``fx(buf)`` /
``fx.process(buf)``) and inside ``FXChain.add_stage``.

Processors:
1. ``KornkreisFX`` (``KORNKREIS``) — 64-grain granular cloud with octave beam, bloom room, and abduct freeze
2. ``SchallRaumFX`` (``SCHALL-RAUM``) — stereo algorithmic shimmer hall with harmonic exciter & bus comp
3. ``ReplikantFX`` (``REPLIKANT``) — dual stereo BBD analog delay (parallel/ping-pong/series, smog, lifespan, duck)
4. ``TimezoneFX`` (``TIMEZONE``) — 5-era morphing stereo reverb (plate/hall/cosmic, travel, breathe, dive)
5. ``SchlafwagenFX`` (``SCHLAFWAGEN``) — slow 2-stage memory opto compressor with tube stage
6. ``BandsalatFX`` (``BANDSALAT``) — degraded tape machine (wow, flutter, dropouts, gated hiss, age, crunch)
7. ``TiefgarageFX`` (``TIEFGARAGE``) — zero-crossing-locked sub-octave & two-octave-down sine generator
8. ``BreitwandFX`` (``BREITWAND``) — 4-band phase-decorrelated mono-safe stereo widener
9. ``DoppelgaengerFX`` (``DOPPELGAENGER``) — 4-voice/side string-machine ensemble chorus with human drift
10. ``KarussellFX`` (``KARUSSELL``) — dual 8-stage all-pass phaser + stereo flanger in quadrature
11. ``SchluckaufFX`` (``SCHLUCKAUF``) — beat-synced deterministic stutter, reverse & tape-stop glitcher
12. ``GlanzstueckFX`` (``GLANZSTUECK``) — clean multi-band detail lifter & harmonic exciter
13. ``SchattenmannFX`` (``SCHATTENMANN``) — McLeod-Wyvill NSDF pitch-following harmonic peaking EQ
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, overload

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

__all__ = [
    "BANDSALAT_PRESETS",
    "BREITWAND_PRESETS",
    "DOPPELGAENGER_PRESETS",
    "GLANZSTUECK_PRESETS",
    "KARUSSELL_PRESETS",
    "KORNKREIS_PRESETS",
    "REPLIKANT_PRESETS",
    "SCHATTENMANN_PRESETS",
    "SCHLAFWAGEN_PRESETS",
    "SCHLUCKAUF_PRESETS",
    "TIEFGARAGE_PRESETS",
    "TIMEZONE_ERAS",
    "BandsalatFX",
    "BreitwandFX",
    "DoppelgaengerFX",
    "GlanzstueckFX",
    "KarussellFX",
    "KornkreisFX",
    "ReplikantFX",
    "SchallRaumFX",
    "SchattenmannFX",
    "SchlafwagenFX",
    "SchluckaufFX",
    "TiefgarageFX",
    "TimezoneFX",
]

KORNKREIS_PRESETS: tuple[str, ...] = (
    "init",
    "first_contact",
    "mothership",
    "missing_time",
)
REPLIKANT_PRESETS: tuple[str, ...] = ("init", "neonregen", "spinner", "verfall")
TIMEZONE_ERAS: tuple[str, ...] = ("klar", "neon", "konfetti", "chrom", "sternstaub")
SCHLAFWAGEN_PRESETS: tuple[str, ...] = (
    "init",
    "late_night_voice",
    "bass_on_rails",
    "pad_blanket",
)
BANDSALAT_PRESETS: tuple[str, ...] = (
    "init",
    "glove_box_cassette",
    "seasick_pad",
    "eaten_by_the_machine",
)
TIEFGARAGE_PRESETS: tuple[str, ...] = (
    "init",
    "kick_basement",
    "bass_elevator",
    "level_minus_three",
)
BREITWAND_PRESETS: tuple[str, ...] = (
    "init",
    "premiere",
    "synth_panorama",
    "black_and_white",
)
DOPPELGAENGER_PRESETS: tuple[str, ...] = (
    "init",
    "string_machine",
    "second_singer",
    "funhouse_mirror",
)
KARUSSELL_PRESETS: tuple[str, ...] = (
    "init",
    "sunday_ride",
    "jet_over_the_fair",
    "too_much_candy_floss",
)
SCHLUCKAUF_PRESETS: tuple[str, ...] = (
    "init",
    "hold_your_breath",
    "climbing_stutter",
    "the_power_goes_out",
)
GLANZSTUECK_PRESETS: tuple[str, ...] = (
    "init",
    "morning_air",
    "small_speaker_bass",
    "voice_up_front",
)
SCHATTENMANN_PRESETS: tuple[str, ...] = (
    "init",
    "even_bass",
    "voice_body",
    "less_boom",
)


# ------------------------------------------------------------------ Shared Helpers


def _val_finite(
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


def _val_choice(name: str, value: str, choices: tuple[str, ...]) -> str:
    norm = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if norm not in choices:
        raise ParameterValidationError(
            f"{name} must be one of {choices}, got {value!r}",
            code="invalid_fx_parameter",
        )
    return norm


def _sanitize(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _blend(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    return AudioBuffer(_sanitize((1.0 - m) * dry + m * wet))


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def _lp1(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(cutoff_hz, 15.0, 0.45 * sr))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    return lfilter(
        np.array([1.0 - a], dtype=np.float64),
        np.array([1.0, -a], dtype=np.float64),
        x.astype(np.float64),
        axis=-1,
    ).astype(np.float32)


def _hp1(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return (x - _lp1(x, cutoff_hz, sr)).astype(np.float32)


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
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return lfilter(b, a, x.astype(np.float64), axis=-1).astype(np.float32)


def _biquad_bp(x: np.ndarray, freq_hz: float, q: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    qv = float(np.clip(q, 0.2, 18.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return lfilter(b, a, x.astype(np.float64), axis=-1).astype(np.float32)


@overload
def _allpass1(
    x: np.ndarray,
    freq_hz: float,
    sr: int,
    *,
    zi: np.ndarray | None = None,
    return_zf: Literal[False] = False,
) -> np.ndarray: ...


@overload
def _allpass1(
    x: np.ndarray,
    freq_hz: float,
    sr: int,
    *,
    zi: np.ndarray | None = None,
    return_zf: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def _allpass1(
    x: np.ndarray,
    freq_hz: float,
    sr: int,
    *,
    zi: np.ndarray | None = None,
    return_zf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    from scipy.signal import lfilter

    fc = float(np.clip(freq_hz, 20.0, 0.45 * sr))
    t = math.tan(math.pi * fc / float(sr))
    coef = (t - 1.0) / (t + 1.0)
    b = np.array([coef, 1.0], dtype=np.float64)
    a = np.array([1.0, coef], dtype=np.float64)
    x64 = x.astype(np.float64)
    if return_zf or zi is not None:
        z_in = (
            zi if zi is not None else np.zeros((*x64.shape[:-1], 1), dtype=np.float64)
        )
        y, zf = lfilter(b, a, x64, axis=-1, zi=z_in)
        if return_zf:
            return y.astype(np.float32), zf
        return y.astype(np.float32)
    return lfilter(b, a, x64, axis=-1).astype(np.float32)


def _tilt_eq(
    x: np.ndarray, tilt: float, sr: int, pivot_hz: float = 900.0
) -> np.ndarray:
    if abs(tilt) < 1e-4:
        return x.astype(np.float32, copy=True)
    lo = _lp1(x, pivot_hz, sr)
    hi = x - lo
    g_hi = _db_to_lin(6.0 * tilt)
    g_lo = _db_to_lin(-6.0 * tilt)
    return (lo * g_lo + hi * g_hi).astype(np.float32)


def _frac_delay_line(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    idx = np.arange(n, dtype=np.float64) - np.asarray(delay_samples, dtype=np.float64)
    i0 = np.floor(idx).astype(np.int64)
    frac = (idx - i0).astype(np.float32)
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    s0 = np.where(valid0, x[np.clip(i0, 0, n - 1)], 0.0)
    s1 = np.where(valid1, x[np.clip(i0 + 1, 0, n - 1)], 0.0)
    return (s0 * (1.0 - frac) + s1 * frac).astype(np.float32)


def _fdn_reverb(
    x: np.ndarray,
    sr: int,
    *,
    decay_s: float = 2.0,
    damping_hz: float = 6500.0,
    predelay_ms: float = 12.0,
    mod_depth: float = 0.25,
    width: float = 1.0,
    line_delays_ms: tuple[float, ...] = (29.7, 37.1, 41.9, 47.3, 53.7, 61.3),
    tail_samples: int = 0,
    fade_out_ms: float = 0.0,
) -> np.ndarray:
    """Fast vectorized multi-tap FDN/allpass diffuse reverb."""
    from vibewhl.core.dsp import damped_fdn_comb_1d

    n_in = x.shape[1]
    if n_in == 0:
        return np.zeros_like(x)
    extra = max(0, int(tail_samples))
    n = n_in + extra
    pre_n = min(n - 1, max(0, round(predelay_ms * 0.001 * sr)))
    inp = np.zeros((2, n), dtype=np.float32)
    copy_len = min(n_in, n - pre_n)
    if copy_len > 0:
        inp[:, pre_n : pre_n + copy_len] = x[:, :copy_len]

    # Input diffusion via 2 cascaded allpasses
    ap1 = _allpass1(inp, 830.0, sr)
    assert isinstance(ap1, np.ndarray)
    diff = _allpass1(ap1, 2170.0, sr)
    assert isinstance(diff, np.ndarray)
    decay_s = float(np.clip(decay_s, 0.1, 18.0))
    damp_a = math.exp(-2.0 * math.pi * float(np.clip(damping_hz, 400.0, 18000.0)) / sr)
    out = np.zeros((2, n), dtype=np.float64)
    t_arr = np.arange(n, dtype=np.float64) / float(sr)

    for k, d_ms in enumerate(line_delays_ms):
        d_samp = max(16, round(d_ms * 0.001 * sr))
        g = math.exp(-3.0 * (d_ms * 0.001) / decay_s)
        g = float(np.clip(g, 0.05, 0.96))
        src = diff[k % 2].astype(np.float64)
        # Comb with 1-pole damping in feedback: y[n] = x[n-D] + g * lp(y[n-D])
        line = damped_fdn_comb_1d(src, d_samp, g, damp_a)
        if mod_depth > 1e-4:
            mod = 1.0 + 0.08 * mod_depth * np.sin(
                2.0 * np.pi * (0.37 + 0.19 * k) * t_arr + k * 1.1
            )
            line = line * mod
        pan = 0.5 + (0.42 if k % 2 == 0 else -0.42) * float(np.clip(width, 0.0, 1.5))
        pan = float(np.clip(pan, 0.0, 1.0))
        out[0] += line * (1.0 - pan)
        out[1] += line * pan

    out /= max(1.0, math.sqrt(float(len(line_delays_ms))))
    from vibewhl.core.dsp import oversampled_process

    wet = oversampled_process(
        out.astype(np.float32),
        lambda up: np.tanh(up * np.float32(0.85)),
        oversample=4,
        sample_rate=sr,
    )
    if fade_out_ms > 0.0 and n > 1:
        fade_n = min(n, max(2, round(fade_out_ms * 0.001 * sr)))
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        wet[:, n - fade_n :] *= ramp[np.newaxis, :]
    return wet


def _pitch_shift_resample(x: np.ndarray, ratio: float) -> np.ndarray:
    """Deterministic time-preserving pitch shift via windowed overlap-add resampling."""
    n = x.shape[-1]
    if n < 64 or abs(ratio - 1.0) < 1e-3:
        return x.astype(np.float32, copy=True)
    grain = min(2048, max(256, n // 4))
    hop = grain // 4
    win = np.hanning(grain).astype(np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)
    grid = np.linspace(0.0, grain - 1.0, grain, dtype=np.float64) * ratio
    for pos in range(0, n, hop):
        end = min(n, pos + grain)
        length = end - pos
        if length < 16:
            break
        src_idx = pos + grid[:length]
        i0 = np.floor(src_idx).astype(np.int64)
        frac = (src_idx - i0).astype(np.float32)
        i0c = np.clip(i0, 0, n - 1)
        i1c = np.clip(i0 + 1, 0, n - 1)
        w = win[:length]
        for ch in range(x.shape[0]):
            seg = x[ch, i0c] * (1.0 - frac) + x[ch, i1c] * frac
            out[ch, pos:end] += seg * w
        norm[pos:end] += w
    return (out / np.maximum(norm, 1e-4)).astype(np.float32)


# ------------------------------------------------------------------ 1. KornkreisFX


@dataclass
class KornkreisFX:
    """KORNKREIS: 64-grain granular cloud with octave beam, bloom room, and abduct freeze."""

    size_ms: float = 220.0
    density: float = 0.5
    time_ms: float = 120.0
    scatter: float = 0.35
    beam: float = 0.0
    bloom: float = 0.25
    abduct: bool = False
    mix: float = 0.5
    seed: int = 0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "first_contact": {
            "size_ms": 340.0,
            "density": 0.72,
            "time_ms": 260.0,
            "scatter": 0.45,
            "beam": 0.45,
            "bloom": 0.42,
            "mix": 0.58,
        },
        "mothership": {
            "size_ms": 580.0,
            "density": 0.85,
            "time_ms": 480.0,
            "scatter": 0.65,
            "beam": -0.5,
            "bloom": 0.65,
            "mix": 0.65,
        },
        "missing_time": {
            "size_ms": 180.0,
            "density": 0.9,
            "time_ms": 620.0,
            "scatter": 0.8,
            "beam": 0.7,
            "bloom": 0.55,
            "abduct": True,
            "mix": 0.72,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, KORNKREIS_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(KornkreisFX, k, None):
                setattr(self, k, v)
        self.size_ms = _val_finite("size_ms", self.size_ms, 20.0, 1000.0)
        self.density = _val_finite("density", self.density, 0.0, 1.0)
        self.time_ms = _val_finite("time_ms", self.time_ms, 0.0, 2000.0)
        self.scatter = _val_finite("scatter", self.scatter, 0.0, 1.0)
        self.beam = _val_finite("beam", self.beam, -1.0, 1.0)
        self.bloom = _val_finite("bloom", self.bloom, 0.0, 1.0)
        self.abduct = bool(self.abduct)
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "size_ms": {"type": "float", "min": 20.0, "max": 1000.0, "default": 220.0},
            "density": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "time_ms": {"type": "float", "min": 0.0, "max": 2000.0, "default": 120.0},
            "scatter": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "beam": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "bloom": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "abduct": {"type": "bool", "default": False},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "preset": {
                "type": "choice",
                "choices": list(KORNKREIS_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        rng = np.random.default_rng(self.seed + 101)
        g_len = max(64, min(n, round(self.size_ms * 0.001 * sr)))
        n_grains = max(4, min(64, round(4 + 60 * self.density)))
        hop = max(32, n // max(1, n_grains))
        delay_base = round(self.time_ms * 0.001 * sr)
        scatter_samp = round(self.scatter * 0.5 * sr)
        win = np.hanning(g_len).astype(np.float32)

        src_buf = x.copy()
        if self.abduct:
            freeze_len = max(64, min(n, round(0.45 * sr)))
            tile = np.tile(x[:, :freeze_len], (1, (n // freeze_len) + 1))
            src_buf = tile[:, :n]

        cloud = np.zeros((2, n), dtype=np.float32)
        norm = np.zeros(n, dtype=np.float32)
        for g_idx in range(n_grains):
            start = (g_idx * hop) % max(1, n - 1)
            end = min(n, start + g_len)
            length = end - start
            if length < 16:
                continue
            jitter = (
                int(rng.integers(-scatter_samp, scatter_samp + 1))
                if scatter_samp > 0
                else 0
            )
            read_start = max(0, min(n - 1, start - delay_base + jitter))
            # BEAM: probability of octave up (+beam) or octave down (-beam)
            roll = float(rng.random())
            if self.beam > 0.0 and roll < abs(self.beam):
                rate = 2.0
            elif self.beam < 0.0 and roll < abs(self.beam):
                rate = 0.5
            else:
                rate = 1.0
            idx = read_start + np.arange(length, dtype=np.float64) * rate
            i0 = np.clip(np.floor(idx).astype(np.int64), 0, n - 1)
            i1 = np.clip(i0 + 1, 0, n - 1)
            frac = (idx - np.floor(idx)).astype(np.float32)
            seg_l = src_buf[0, i0] * (1.0 - frac) + src_buf[0, i1] * frac
            seg_r = src_buf[1, i0] * (1.0 - frac) + src_buf[1, i1] * frac
            pan = float(rng.uniform(0.15, 0.85))
            w = win[:length]
            cloud[0, start:end] += (seg_l * (1.0 - pan) + seg_r * pan) * w
            cloud[1, start:end] += (seg_r * (1.0 - pan) + seg_l * pan) * w
            norm[start:end] += w

        cloud /= np.maximum(norm, 1.0)
        if self.bloom > 1e-4:
            room = _fdn_reverb(
                cloud,
                sr,
                decay_s=0.8 + 4.5 * self.bloom,
                damping_hz=4500.0,
                predelay_ms=14.0,
                mod_depth=0.35,
            )
            cloud = cloud + self.bloom * 0.75 * room
        return _blend(x, cloud, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 2. SchallRaumFX


@dataclass
class SchallRaumFX:
    """SCHALL-RAUM: stereo algorithmic shimmer hall with harmonic exciter and output compressor."""

    pre_low: float = 0.15
    pre_high: float = 0.85
    predelay: float = 0.15
    room: float = 0.65
    decay: float = 0.6
    damp: float = 0.45
    mod: float = 0.35
    shimmer: float = 0.25
    shim_pitch: str = "oct"
    hold: bool = False
    post_low: float = 0.1
    post_high: float = 0.9
    width: float = 1.0
    harm: float = 0.2
    focus: float = 0.5
    color: float = 0.5
    ring: float = 0.0
    comp: float = 0.2
    speed: float = 0.5
    mix: float = 0.45
    output_db: float = 0.0
    preserve_tail: bool = False
    tail_sec: float | None = None

    _SHIM_RATIOS: ClassVar[dict[str, float]] = {
        "down_oct": 0.5,
        "fifth": 1.498307,
        "oct": 2.0,
        "oct_fifth": 2.996614,
        "two_oct": 4.0,
    }

    def __post_init__(self) -> None:
        for nm in (
            "pre_low",
            "pre_high",
            "predelay",
            "room",
            "decay",
            "damp",
            "mod",
            "shimmer",
            "post_low",
            "post_high",
            "harm",
            "focus",
            "color",
            "ring",
            "comp",
            "speed",
            "mix",
        ):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.width = _val_finite("width", self.width, 0.0, 2.0)
        self.output_db = _val_finite("output_db", self.output_db, -24.0, 12.0)
        self.shim_pitch = _val_choice(
            "shim_pitch", self.shim_pitch, tuple(self._SHIM_RATIOS.keys())
        )
        self.hold = bool(self.hold)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _val_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "room": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.65},
            "decay": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "damp": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.45},
            "mod": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "shimmer": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "shim_pitch": {
                "type": "choice",
                "choices": list(cls._SHIM_RATIOS.keys()),
                "default": "oct",
            },
            "hold": {"type": "bool", "default": False},
            "harm": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "comp": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "width": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.45},
            "output_db": {"type": "float", "min": -24.0, "max": 12.0, "default": 0.0},
            "preserve_tail": {"type": "bool", "default": False},
            "tail_sec": {"type": "float", "min": 0.0, "max": 16.0, "default": None},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        pre_hp_hz = 20.0 * (40.0**self.pre_low)
        pre_lp_hz = 600.0 * (30.0**self.pre_high)
        pre = _lp1(_hp1(x, pre_hp_hz, sr), pre_lp_hz, sr)

        decay_s = 14.0 if self.hold else (0.35 + 10.0 * (self.decay**1.8))
        damp_hz = 16000.0 * (0.06**self.damp)
        scale = 0.55 + 1.15 * self.room
        delays = tuple(d * scale for d in (23.3, 31.7, 41.1, 52.9, 63.7, 79.1))
        if self.preserve_tail:
            eff_tail_s = (
                self.tail_sec if self.tail_sec is not None else min(decay_s, 16.0)
            )
            tail_n = round(float(np.clip(eff_tail_s, 0.0, 16.0)) * sr)
        else:
            tail_n = 0
        wet = _fdn_reverb(
            pre,
            sr,
            decay_s=decay_s,
            damping_hz=damp_hz,
            predelay_ms=self.predelay * 160.0,
            mod_depth=self.mod,
            width=self.width,
            line_delays_ms=delays,
            tail_samples=tail_n,
            fade_out_ms=20.0,
        )

        if self.shimmer > 1e-4:
            ratio = self._SHIM_RATIOS[self.shim_pitch]
            shifted = _pitch_shift_resample(wet, ratio)
            wet = wet + self.shimmer * 0.6 * shifted

        if self.harm > 1e-4:
            from vibewhl.core.dsp import oversampled_process

            focus_hz = 220.0 * (25.0**self.focus)
            band = _biquad_bp(wet, focus_hz, 1.2, sr)
            c_gain = np.float32(1.5 + 4.0 * self.color)
            excited = oversampled_process(
                band,
                lambda up: np.tanh(up * c_gain) - up,
                oversample=4,
                sample_rate=sr,
            )
            wet = wet + self.harm * 0.5 * excited

        if self.ring > 1e-4:
            t = np.arange(wet.shape[1], dtype=np.float32) / float(sr)
            ring_f = 60.0 + 440.0 * self.color
            wet = (1.0 - 0.5 * self.ring) * wet + (0.5 * self.ring) * wet * np.sin(
                2.0 * np.pi * ring_f * t
            )

        post_hp_hz = 20.0 * (35.0**self.post_low)
        post_lp_hz = 800.0 * (24.0**self.post_high)
        wet = _lp1(_hp1(wet, post_hp_hz, sr), post_lp_hz, sr)

        # Output bus compressor on wet tail
        if self.comp > 1e-4:
            env = _lp1(
                np.max(np.abs(wet), axis=0, keepdims=True), 4.0 + 30.0 * self.speed, sr
            )
            thr = 0.45 * (1.0 - 0.7 * self.comp)
            over = np.maximum(env - thr, 0.0)
            gr = 1.0 / (1.0 + over * (2.0 + 6.0 * self.comp))
            wet = wet * gr

        mid = 0.5 * (wet[0] + wet[1])
        side = 0.5 * (wet[0] - wet[1]) * self.width
        wet = np.stack([mid + side, mid - side], axis=0)
        dry_ref = (
            np.pad(x, ((0, 0), (0, wet.shape[1] - x.shape[1])))
            if wet.shape[1] > x.shape[1]
            else x
        )
        out = _blend(dry_ref, wet, self.mix)
        return AudioBuffer(_sanitize(out.data * _db_to_lin(self.output_db)))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 3. ReplikantFX


@dataclass
class ReplikantFX:
    """REPLIKANT: dual stereo BBD analog delay with smog diffuser, lifespan aging, and ducking."""

    time_l_ms: float = 420.0
    time_r_ms: float = 420.0
    fb_l: float = 0.42
    fb_r: float = 0.42
    mix: float = 0.35
    mod: float = 0.2
    tone: float = 0.5
    path: str = "parallel"
    rate: float = 0.3
    wave: str = "sine"
    phase_deg: float = 90.0
    smog: float = 0.2
    lifespan: float = 0.3
    duck: float = 0.0
    freeze: bool = False
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "neonregen": {
            "time_l_ms": 340.0,
            "time_r_ms": 510.0,
            "fb_l": 0.58,
            "fb_r": 0.55,
            "path": "ping_pong",
            "mod": 0.35,
            "smog": 0.45,
            "lifespan": 0.4,
            "mix": 0.45,
        },
        "spinner": {
            "time_l_ms": 220.0,
            "time_r_ms": 295.0,
            "fb_l": 0.62,
            "fb_r": 0.62,
            "path": "ping_pong",
            "mod": 0.55,
            "rate": 0.55,
            "mix": 0.5,
        },
        "verfall": {
            "time_l_ms": 620.0,
            "time_r_ms": 480.0,
            "fb_l": 0.72,
            "fb_r": 0.68,
            "path": "series",
            "smog": 0.65,
            "lifespan": 0.85,
            "tone": 0.28,
            "mix": 0.52,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, REPLIKANT_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(ReplikantFX, k, None):
                setattr(self, k, v)
        self.time_l_ms = _val_finite("time_l_ms", self.time_l_ms, 80.0, 1200.0)
        self.time_r_ms = _val_finite("time_r_ms", self.time_r_ms, 80.0, 1200.0)
        for nm in (
            "fb_l",
            "fb_r",
            "mix",
            "mod",
            "tone",
            "rate",
            "smog",
            "lifespan",
            "duck",
        ):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.path = _val_choice("path", self.path, ("parallel", "ping_pong", "series"))
        self.wave = _val_choice("wave", self.wave, ("sine", "square", "random"))
        self.phase_deg = _val_finite("phase_deg", self.phase_deg, 0.0, 360.0)
        self.freeze = bool(self.freeze)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "time_l_ms": {
                "type": "float",
                "min": 80.0,
                "max": 1200.0,
                "default": 420.0,
            },
            "time_r_ms": {
                "type": "float",
                "min": 80.0,
                "max": 1200.0,
                "default": 420.0,
            },
            "fb_l": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.42},
            "fb_r": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.42},
            "path": {
                "type": "choice",
                "choices": ["parallel", "ping_pong", "series"],
                "default": "parallel",
            },
            "mod": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "tone": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "smog": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "lifespan": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "duck": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "freeze": {"type": "bool", "default": False},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "preset": {
                "type": "choice",
                "choices": list(REPLIKANT_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        t = np.arange(n, dtype=np.float64) / float(sr)
        rate_hz = 0.05 * (160.0**self.rate)
        ph_r = math.radians(self.phase_deg)
        if self.wave == "square":
            lfo_l = np.sign(np.sin(2.0 * np.pi * rate_hz * t))
            lfo_r = np.sign(np.sin(2.0 * np.pi * rate_hz * t + ph_r))
        elif self.wave == "random":
            rng = np.random.default_rng(303)
            steps = max(2, int(rate_hz * n / sr) + 2)
            lfo_l = np.interp(
                np.linspace(0, steps - 1, n),
                np.arange(steps),
                rng.uniform(-1.0, 1.0, steps),
            )
            lfo_r = np.interp(
                np.linspace(0, steps - 1, n),
                np.arange(steps),
                rng.uniform(-1.0, 1.0, steps),
            )
        else:
            lfo_l = np.sin(2.0 * np.pi * rate_hz * t)
            lfo_r = np.sin(2.0 * np.pi * rate_hz * t + ph_r)

        dl_base = self.time_l_ms * 0.001 * sr
        dr_base = self.time_r_ms * 0.001 * sr
        mod_samp = (0.003 * sr) * self.mod
        dl = np.clip(dl_base + mod_samp * lfo_l, 1.0, max(2.0, n - 1.0))
        dr = np.clip(dr_base + mod_samp * lfo_r, 1.0, max(2.0, n - 1.0))

        # Multi-tap BBD feedback iteration
        n_taps = 10 if self.freeze else 7
        fbl = 0.94 if self.freeze else (0.9 * self.fb_l)
        fbr = 0.94 if self.freeze else (0.9 * self.fb_r)
        bbd_lp = 2800.0 + 9500.0 * (1.0 - 0.65 * self.lifespan)
        tilt_amt = (self.tone - 0.5) * 1.6

        wet_l = np.zeros(n, dtype=np.float32)
        wet_r = np.zeros(n, dtype=np.float32)
        cur_l = x[0].copy()
        cur_r = x[1].copy()

        for tap in range(n_taps):
            tap_l = _frac_delay_line(cur_l, dl)
            tap_r = _frac_delay_line(cur_r, dr)
            # BBD compander ceiling + lifespan aging
            age_fc = max(600.0, bbd_lp * (0.86**tap))
            tap_l = _lp1(tap_l, age_fc, sr) * (1.0 + 0.35 * self.lifespan)
            tap_r = _lp1(tap_r, age_fc, sr) * (1.0 + 0.35 * self.lifespan)
            if abs(tilt_amt) > 1e-3:
                tap_l = _tilt_eq(tap_l, tilt_amt, sr)
                tap_r = _tilt_eq(tap_r, tilt_amt, sr)
            if self.smog > 1e-3:
                tap_l = (1.0 - 0.5 * self.smog) * tap_l + 0.5 * self.smog * _allpass1(
                    tap_l, 1100.0 + 200.0 * tap, sr
                )
                tap_r = (1.0 - 0.5 * self.smog) * tap_r + 0.5 * self.smog * _allpass1(
                    tap_r, 1370.0 + 180.0 * tap, sr
                )
            wet_l += tap_l
            wet_r += tap_r
            if self.path == "ping_pong":
                cur_l, cur_r = tap_r * fbr, tap_l * fbl
            elif self.path == "series":
                cur_l = tap_l * fbl
                cur_r = (tap_l + tap_r) * 0.5 * fbr
            else:
                cur_l = tap_l * fbl
                cur_r = tap_r * fbr

        wet = np.stack([wet_l, wet_r], axis=0)
        if self.duck > 1e-4:
            env = _lp1(np.max(np.abs(x), axis=0, keepdims=True), 14.0, sr)
            duck_gain = 1.0 / (1.0 + env * 12.0 * self.duck)
            wet = wet * duck_gain
        from vibewhl.core.dsp import oversampled_process

        wet_sat = oversampled_process(
            wet.astype(np.float32, copy=False),
            lambda up: np.tanh(up),
            oversample=4,
            sample_rate=sr,
        )
        return _blend(x, wet_sat, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 4. TimezoneFX


@dataclass
class TimezoneFX:
    """TIMEZONE: 5-era morphing stereo reverb (plate/hall/cosmic) with travel, breathe, and dive."""

    morph: float = 0.5
    travel: float = 0.25
    breathe: float = 0.2
    decay: float = 0.6
    predelay: float = 0.15
    low: float = 0.5
    high: float = 0.6
    mod: float = 0.3
    mix: float = 0.45
    x_amount: float = 0.3
    era: str = "klar"
    echo: float = 0.15
    width: float = 1.0
    wave: str = "sine"
    swell: bool = False
    freeze: bool = False
    dive: bool = False
    preserve_tail: bool = False
    tail_sec: float | None = None

    def __post_init__(self) -> None:
        for nm in (
            "morph",
            "travel",
            "breathe",
            "decay",
            "predelay",
            "low",
            "high",
            "mod",
            "mix",
            "x_amount",
            "echo",
        ):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.width = _val_finite("width", self.width, 0.0, 2.0)
        self.era = _val_choice("era", self.era, TIMEZONE_ERAS)
        self.wave = _val_choice(
            "wave", self.wave, ("sine", "triangle", "square", "random")
        )
        self.swell = bool(self.swell)
        self.freeze = bool(self.freeze)
        self.dive = bool(self.dive)
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _val_finite("tail_sec", self.tail_sec, 0.0, 16.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "morph": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "travel": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "breathe": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "decay": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "predelay": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.15},
            "low": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "high": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "mod": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "x_amount": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "era": {
                "type": "choice",
                "choices": list(TIMEZONE_ERAS),
                "default": "klar",
            },
            "echo": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.15},
            "width": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.45},
            "preserve_tail": {"type": "bool", "default": False},
            "tail_sec": {"type": "float", "min": 0.0, "max": 16.0, "default": None},
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        inp = x.copy()
        if self.swell:
            ramp = np.minimum(1.0, np.arange(n, dtype=np.float32) / max(1.0, 0.25 * sr))
            inp = inp * ramp

        # Pre-delay echo feedback
        pre_ms = 5.0 + 180.0 * self.predelay
        if self.echo > 1e-4:
            pre_s = np.full(n, pre_ms * 0.001 * sr, dtype=np.float64)
            inp = inp + self.echo * 0.45 * np.stack(
                [_frac_delay_line(inp[0], pre_s), _frac_delay_line(inp[1], pre_s)],
                axis=0,
            )

        base_decay = 16.0 if self.freeze else (0.4 + 9.0 * (self.decay**1.7))
        if self.era == "sternstaub":
            base_decay *= 1.45
        damp_hz = 1200.0 + 14000.0 * self.high

        # Morph across Plate (0.0) -> Hall (0.5) -> Cosmic (1.0), optionally drifting with travel
        m_eff = float(np.clip(self.morph + 0.2 * self.travel, 0.0, 1.0))
        if self.preserve_tail:
            eff_tail_s = (
                self.tail_sec if self.tail_sec is not None else min(base_decay, 16.0)
            )
            tail_n = round(float(np.clip(eff_tail_s, 0.0, 16.0)) * sr)
        else:
            tail_n = 0
        plate = _fdn_reverb(
            inp,
            sr,
            decay_s=base_decay * 0.75,
            damping_hz=damp_hz,
            predelay_ms=pre_ms * 0.5,
            mod_depth=self.mod,
            width=self.width,
            line_delays_ms=(19.3, 23.7, 29.1, 34.9),
            tail_samples=tail_n,
            fade_out_ms=20.0,
        )
        cosmic = _fdn_reverb(
            inp,
            sr,
            decay_s=base_decay * 1.35,
            damping_hz=damp_hz * 0.85,
            predelay_ms=pre_ms,
            mod_depth=self.mod * 1.4,
            width=self.width * 1.2,
            line_delays_ms=(47.1, 59.3, 71.9, 89.3, 107.1, 131.7),
            tail_samples=tail_n,
            fade_out_ms=20.0,
        )
        wet = (1.0 - m_eff) * plate + m_eff * cosmic

        # Era coloration & X modifier
        if self.era == "neon":
            # 12-bit converter character + gated reverb X
            levels = 2048.0
            wet = np.round(wet * levels) / levels
            if self.x_amount > 0.05:
                env = _lp1(np.max(np.abs(wet), axis=0, keepdims=True), 25.0, sr)
                gate = (env > 0.04 * self.x_amount).astype(np.float32)
                wet = wet * _lp1(gate, 60.0, sr)
        elif self.era == "konfetti":
            # 90s rack grain + reverse X
            if self.x_amount > 0.05:
                wet = (1.0 - 0.6 * self.x_amount) * wet + 0.6 * self.x_amount * wet[
                    :, ::-1
                ]
        elif self.era == "chrom":
            # Glassy wide + causal glitch micro-repeat X
            if self.x_amount > 0.05:
                step = max(64, round(0.03 * sr))
                delayed = np.zeros_like(wet)
                if step < wet.shape[1]:
                    delayed[:, step:] = wet[:, :-step]
                wet = (1.0 - 0.4 * self.x_amount) * wet + 0.4 * self.x_amount * delayed
        elif self.era == "sternstaub" and self.x_amount > 0.05:
            # Shimmer glitter X
            wet = wet + 0.55 * self.x_amount * _pitch_shift_resample(wet, 2.0)

        # Low / High tail shaping
        wet = _tilt_eq(wet, (self.high - self.low) * 0.9, sr, pivot_hz=700.0)

        # DIVE: tape stop of the tail using 4-point Catmull-Rom cubic interpolation
        out_n = wet.shape[1]
        if self.dive:
            u = np.linspace(0.0, 1.0, out_n, dtype=np.float64)
            idx = np.clip((u - 0.45 * u * u) * (out_n - 1), 0.0, out_n - 1.0)
            i0 = np.floor(idx).astype(np.int64)
            t = (idx - i0).astype(np.float32)
            im1 = np.clip(i0 - 1, 0, out_n - 1)
            i1 = np.clip(i0 + 1, 0, out_n - 1)
            i2 = np.clip(i0 + 2, 0, out_n - 1)
            y0 = wet[:, im1]
            y1 = wet[:, i0]
            y2 = wet[:, i1]
            y3 = wet[:, i2]
            t2 = t * t
            t3 = t2 * t
            interp = np.float32(0.5) * (
                (np.float32(2.0) * y1)
                + (-y0 + y2) * t
                + (
                    np.float32(2.0) * y0
                    - np.float32(5.0) * y1
                    + np.float32(4.0) * y2
                    - y3
                )
                * t2
                + (-y0 + np.float32(3.0) * y1 - np.float32(3.0) * y2 + y3) * t3
            )
            wet = interp * (np.float32(1.0) - np.float32(0.6) * u.astype(np.float32))

        dry_ref = np.pad(x, ((0, 0), (0, out_n - n))) if out_n > n else x

        # BREATHE: tail ducks while input plays
        if self.breathe > 1e-4:
            env = _lp1(np.max(np.abs(dry_ref), axis=0, keepdims=True), 12.0, sr)
            wet = wet / (1.0 + env * 10.0 * self.breathe)

        return _blend(dry_ref, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 5. SchlafwagenFX


@dataclass
class SchlafwagenFX:
    """SCHLAFWAGEN: slow 2-stage memory opto compressor (LA-2A-style) with post-tube stage."""

    peak: float = 0.45
    gain_db: float = 0.0
    tube: float = 0.3
    emphasis: float = 0.0
    mix: float = 1.0
    mode: str = "compress"
    memory: float = 0.5
    sccut_hz: float = 20.0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "late_night_voice": {
            "peak": 0.55,
            "gain_db": 3.0,
            "tube": 0.35,
            "emphasis": 0.3,
            "memory": 0.65,
        },
        "bass_on_rails": {
            "peak": 0.68,
            "gain_db": 4.0,
            "tube": 0.45,
            "mode": "limit",
            "sccut_hz": 100.0,
        },
        "pad_blanket": {
            "peak": 0.5,
            "gain_db": 2.0,
            "tube": 0.5,
            "memory": 0.85,
            "mix": 0.85,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, SCHLAFWAGEN_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(SchlafwagenFX, k, None):
                setattr(self, k, v)
        for nm in ("peak", "tube", "emphasis", "mix", "memory"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.gain_db = _val_finite("gain_db", self.gain_db, -12.0, 12.0)
        self.mode = _val_choice("mode", self.mode, ("compress", "limit"))
        self.sccut_hz = _val_finite("sccut_hz", self.sccut_hz, 20.0, 300.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "peak": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.45},
            "gain_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "tube": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "emphasis": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "mode": {
                "type": "choice",
                "choices": ["compress", "limit"],
                "default": "compress",
            },
            "memory": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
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
                "choices": list(SCHLAFWAGEN_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        sc = x.copy()
        if self.sccut_hz > 21.0:
            sc = _hp1(sc, self.sccut_hz, sr)
        if self.emphasis > 1e-3:
            sc = sc + self.emphasis * 1.5 * _hp1(sc, 1800.0, sr)

        # Two-stage opto cell: 10 ms lamp attack, 60 ms fast release + multi-second slow memory
        det = np.max(np.abs(sc), axis=0)
        fast_env = _lp1(det, 1.0 / (2.0 * math.pi * 0.06), sr)
        slow_env = _lp1(det, 1.0 / (2.0 * math.pi * (0.4 + 2.0 * self.memory)), sr)
        cell = 0.5 * fast_env + 0.5 * slow_env
        drive = 0.05 + 14.0 * (self.peak**1.8)
        slope = 1.6 if self.mode == "limit" else 0.9
        gr = 1.0 / (1.0 + (cell * drive) ** slope)
        wet = x * gr[np.newaxis, :] * _db_to_lin(self.gain_db)

        if self.tube > 1e-4:
            from vibewhl.core.dsp import dc_block, oversampled_process

            amt = float(0.8 + 2.5 * self.tube)
            bias = float(0.06 * self.tube)
            amt32 = np.float32(amt)
            bias32 = np.float32(bias)
            b_tanh = np.float32(math.tanh(bias))
            inv_norm = np.float32(1.0 / math.tanh(amt))
            wet = oversampled_process(
                wet.astype(np.float32, copy=False),
                lambda up: (np.tanh(up * amt32 + bias32) - b_tanh) * inv_norm,
                oversample=self.oversample,
                sample_rate=sr,
            )
            blended = _blend(x, wet, self.mix)
            return AudioBuffer(_sanitize(dc_block(blended.data, sample_rate=sr)))
        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 6. BandsalatFX


@dataclass
class BandsalatFX:
    """BANDSALAT: degraded tape machine with wow, flutter, dropouts, gated hiss, age, and crunch."""

    wow: float = 0.3
    flutter: float = 0.2
    dropouts: float = 0.2
    hiss: float = 0.0
    age: float = 0.35
    crunch: float = 0.3
    tone: float = 0.0
    mix: float = 1.0
    seed: int = 0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "glove_box_cassette": {
            "wow": 0.45,
            "flutter": 0.35,
            "dropouts": 0.25,
            "hiss": 0.2,
            "age": 0.55,
            "crunch": 0.4,
        },
        "seasick_pad": {
            "wow": 0.82,
            "flutter": 0.48,
            "dropouts": 0.3,
            "age": 0.4,
            "tone": -0.25,
        },
        "eaten_by_the_machine": {
            "wow": 0.75,
            "flutter": 0.7,
            "dropouts": 0.78,
            "hiss": 0.35,
            "age": 0.8,
            "crunch": 0.72,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, BANDSALAT_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(BandsalatFX, k, None):
                setattr(self, k, v)
        for nm in ("wow", "flutter", "dropouts", "hiss", "age", "crunch", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.tone = _val_finite("tone", self.tone, -1.0, 1.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "wow": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "flutter": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "dropouts": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "hiss": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "age": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.35},
            "crunch": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "tone": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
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
                "choices": list(BANDSALAT_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        rng = np.random.default_rng(self.seed + 202)
        t = np.arange(n, dtype=np.float64) / float(sr)
        base = 0.012 * sr
        wow_mod = (0.0055 * sr * self.wow) * (
            np.sin(2.0 * np.pi * 0.65 * t) + 0.4 * np.sin(2.0 * np.pi * 1.13 * t + 0.7)
        )
        flt_mod = (0.0012 * sr * self.flutter) * np.sin(2.0 * np.pi * 7.4 * t + 1.2)
        d_l = np.clip(base + wow_mod + flt_mod, 1.0, max(2.0, n - 1.0))
        d_r = np.clip(base + wow_mod * 0.92 - flt_mod * 0.85, 1.0, max(2.0, n - 1.0))
        wet = np.stack(
            [_frac_delay_line(x[0], d_l), _frac_delay_line(x[1], d_r)], axis=0
        )

        # Dropouts: periodic/stochastic dips + dulling
        if self.dropouts > 1e-4:
            drop_env = np.ones(n, dtype=np.float32)
            n_drops = max(1, int(self.dropouts * max(1.0, n / sr) * 4.0))
            for _ in range(n_drops):
                pos = int(rng.integers(0, max(1, n)))
                width = max(16, int(rng.integers(round(0.008 * sr), round(0.06 * sr))))
                end = min(n, pos + width)
                dip = 1.0 - self.dropouts * 0.65 * np.sin(
                    np.linspace(0, np.pi, end - pos)
                )
                drop_env[pos:end] *= dip.astype(np.float32)
            dull = _lp1(wet, 1600.0, sr)
            wet = wet * drop_env + dull * (1.0 - drop_env) * 0.35

        # Tape crunch saturation (oversampled)
        if self.crunch > 1e-4:
            from vibewhl.core.dsp import oversampled_process

            g = float(1.0 + 4.5 * self.crunch)
            g32 = np.float32(g)
            inv_norm = np.float32(1.0 / math.tanh(g))
            wet = oversampled_process(
                wet.astype(np.float32, copy=False),
                lambda up: np.tanh(up * g32) * inv_norm,
                oversample=self.oversample,
                sample_rate=sr,
            )

        # Tape age bandwidth narrowing
        if self.age > 1e-4:
            lp_hz = 17500.0 * (0.14**self.age)
            hp_hz = 25.0 + 180.0 * self.age
            wet = _hp1(_lp1(wet, lp_hz, sr), hp_hz, sr)

        if abs(self.tone) > 1e-4:
            wet = _tilt_eq(wet, self.tone, sr)

        # Signal-gated tape hiss
        if self.hiss > 1e-4:
            env = _lp1(np.max(np.abs(x), axis=0, keepdims=True), 18.0, sr)
            gate = np.clip(env * 25.0, 0.0, 1.0)
            noise = rng.standard_normal((2, n)).astype(np.float32)
            noise = _hp1(_lp1(noise, 9000.0, sr), 1200.0, sr)
            wet = wet + noise * (0.045 * self.hiss) * gate

        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 7. TiefgarageFX


@dataclass
class TiefgarageFX:
    """TIEFGARAGE: zero-crossing-locked sub-octave and two-octave-down sine generator."""

    sub: float = 0.5
    deep: float = 0.0
    tune_hz: float = 130.0
    decay_ms: float = 120.0
    drive: float = 0.2
    mono_hz: float = 100.0
    output_db: float = 0.0
    mix: float = 1.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "kick_basement": {
            "sub": 0.72,
            "deep": 0.25,
            "tune_hz": 110.0,
            "decay_ms": 180.0,
            "drive": 0.35,
        },
        "bass_elevator": {
            "sub": 0.65,
            "deep": 0.4,
            "tune_hz": 160.0,
            "decay_ms": 95.0,
            "drive": 0.25,
        },
        "level_minus_three": {
            "sub": 0.55,
            "deep": 0.8,
            "tune_hz": 140.0,
            "decay_ms": 260.0,
            "drive": 0.45,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, TIEFGARAGE_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(TiefgarageFX, k, None):
                setattr(self, k, v)
        for nm in ("sub", "deep", "drive", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.tune_hz = _val_finite("tune_hz", self.tune_hz, 50.0, 300.0)
        self.decay_ms = _val_finite("decay_ms", self.decay_ms, 20.0, 800.0)
        self.mono_hz = _val_finite("mono_hz", self.mono_hz, 20.0, 250.0)
        self.output_db = _val_finite("output_db", self.output_db, -12.0, 12.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "sub": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "deep": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0},
            "tune_hz": {"type": "float", "min": 50.0, "max": 300.0, "default": 130.0},
            "decay_ms": {"type": "float", "min": 20.0, "max": 800.0, "default": 120.0},
            "drive": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.2},
            "mono_hz": {"type": "float", "min": 20.0, "max": 250.0, "default": 100.0},
            "output_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(TIEFGARAGE_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        mono = 0.5 * (x[0] + x[1])
        low_track = _lp1(_lp1(mono, self.tune_hz, sr), self.tune_hz, sr)
        # Measure positive-going zero crossings to lock half- and quarter-frequency sines
        zc = np.where((low_track[:-1] <= 0.0) & (low_track[1:] > 0.0))[0]
        if len(zc) >= 2:
            periods = np.diff(zc).astype(np.float64)
            med_period = float(np.clip(np.median(periods), sr / 320.0, sr / 35.0))
            f0 = float(sr) / med_period
        else:
            f0 = self.tune_hz * 0.75

        t = np.arange(n, dtype=np.float64) / float(sr)
        env = _lp1(np.abs(low_track), 1000.0 / max(20.0, self.decay_ms), sr) * 2.2
        sub1 = np.sin(2.0 * np.pi * (0.5 * f0) * t).astype(np.float32) * env * self.sub
        sub2 = (
            np.sin(2.0 * np.pi * (0.25 * f0) * t).astype(np.float32) * env * self.deep
        )
        gen = sub1 + sub2
        if self.drive > 1e-4:
            from vibewhl.core.dsp import oversampled_saturate

            g = float(1.0 + 3.5 * self.drive)
            g32 = np.float32(g)
            inv_norm = np.float32(1.0 / math.tanh(g))
            gen = oversampled_saturate(
                gen,
                lambda up: np.tanh(up * g32) * inv_norm,
                oversample=4,
                sample_rate=sr,
            )

        wet = x + gen[np.newaxis, :]
        if self.mono_hz > 21.0:
            lo = _lp1(wet, self.mono_hz, sr)
            hi = wet - lo
            lo_m = 0.5 * (lo[0] + lo[1])
            wet = hi + np.stack([lo_m, lo_m], axis=0)
        wet = wet * _db_to_lin(self.output_db)
        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 8. BreitwandFX


@dataclass
class BreitwandFX:
    """BREITWAND: 4-band phase-decorrelated mono-safe stereo widener."""

    low: float = 1.0
    lowmid: float = 1.35
    highmid: float = 1.5
    high: float = 1.6
    split1_hz: float = 140.0
    split2_hz: float = 1000.0
    split3_hz: float = 5000.0
    output_db: float = 0.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "premiere": {"low": 0.75, "lowmid": 1.25, "highmid": 1.55, "high": 1.75},
        "synth_panorama": {"low": 0.9, "lowmid": 1.5, "highmid": 1.75, "high": 1.9},
        "black_and_white": {"low": 0.0, "lowmid": 0.0, "highmid": 0.0, "high": 0.0},
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, BREITWAND_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(BreitwandFX, k, None):
                setattr(self, k, v)
        for nm in ("low", "lowmid", "highmid", "high"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 2.0))
        self.split1_hz = _val_finite("split1_hz", self.split1_hz, 60.0, 400.0)
        self.split2_hz = _val_finite("split2_hz", self.split2_hz, 400.0, 3000.0)
        self.split3_hz = _val_finite("split3_hz", self.split3_hz, 3000.0, 12000.0)
        self.output_db = _val_finite("output_db", self.output_db, -12.0, 12.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "low": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.0},
            "lowmid": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.35},
            "highmid": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.5},
            "high": {"type": "float", "min": 0.0, "max": 2.0, "default": 1.6},
            "split1_hz": {"type": "float", "min": 60.0, "max": 400.0, "default": 140.0},
            "split2_hz": {
                "type": "float",
                "min": 400.0,
                "max": 3000.0,
                "default": 1000.0,
            },
            "split3_hz": {
                "type": "float",
                "min": 3000.0,
                "max": 12000.0,
                "default": 5000.0,
            },
            "output_db": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "preset": {
                "type": "choice",
                "choices": list(BREITWAND_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        b1 = _lp1(x, self.split1_hz, sr)
        rem1 = x - b1
        b2 = _lp1(rem1, self.split2_hz, sr)
        rem2 = rem1 - b2
        b3 = _lp1(rem2, self.split3_hz, sr)
        b4 = rem2 - b3

        ap_freqs = (110.0, 480.0, 1950.0, 6800.0)
        widths = (self.low, self.lowmid, self.highmid, self.high)
        out = np.zeros_like(x, dtype=np.float32)

        for band, w, ap_f in zip((b1, b2, b3, b4), widths, ap_freqs, strict=True):
            mid = 0.5 * (band[0] + band[1])
            side = 0.5 * (band[0] - band[1])
            if w > 1.0:
                # Synthesize mono-safe decorrelated side from mid via 1st-order allpass
                pseudo_side = _allpass1(mid, ap_f, sr) * 0.45 * (w - 1.0)
                side_out = side * w + pseudo_side
            else:
                side_out = side * w
            out[0] += mid + side_out
            out[1] += mid - side_out

        return AudioBuffer(_sanitize(out * _db_to_lin(self.output_db)))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 9. DoppelgaengerFX


@dataclass
class DoppelgaengerFX:
    """DOPPELGAENGER: 4-voice/side string-machine ensemble chorus with slow/fast LFOs & drift."""

    double: float = 0.5
    rate_hz: float = 0.45
    depth: float = 0.45
    drift: float = 0.3
    spread: float = 0.8
    tone: float = 0.0
    lowcut_hz: float = 140.0
    mix: float = 1.0
    seed: int = 0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "string_machine": {
            "double": 0.78,
            "rate_hz": 0.6,
            "depth": 0.65,
            "drift": 0.25,
            "spread": 0.95,
        },
        "second_singer": {
            "double": 0.45,
            "rate_hz": 0.3,
            "depth": 0.35,
            "drift": 0.55,
            "spread": 0.65,
        },
        "funhouse_mirror": {
            "double": 0.9,
            "rate_hz": 2.4,
            "depth": 0.85,
            "drift": 0.75,
            "spread": 1.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, DOPPELGAENGER_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(DoppelgaengerFX, k, None):
                setattr(self, k, v)
        for nm in ("double", "depth", "drift", "spread", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.rate_hz = _val_finite("rate_hz", self.rate_hz, 0.05, 6.0)
        self.tone = _val_finite("tone", self.tone, -1.0, 1.0)
        self.lowcut_hz = _val_finite("lowcut_hz", self.lowcut_hz, 20.0, 600.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "double": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "rate_hz": {"type": "float", "min": 0.05, "max": 6.0, "default": 0.45},
            "depth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.45},
            "drift": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "spread": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.8},
            "tone": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.0},
            "lowcut_hz": {"type": "float", "min": 20.0, "max": 600.0, "default": 140.0},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(DOPPELGAENGER_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        src = _hp1(x, self.lowcut_hz, sr) if self.lowcut_hz > 21.0 else x
        rng = np.random.default_rng(self.seed + 404)
        t = np.arange(n, dtype=np.float64) / float(sr)
        ens = np.zeros((2, n), dtype=np.float32)

        for v in range(4):
            ph = 0.5 * math.pi * v
            base_ms = 6.5 + 4.5 * v
            slow = np.sin(2.0 * np.pi * self.rate_hz * t + ph)
            fast = np.sin(2.0 * np.pi * (self.rate_hz * 5.7) * t + ph * 1.7)
            drift_w = np.sin(
                2.0 * np.pi * (0.11 + 0.07 * v) * t + float(rng.uniform(0, 6.28))
            )
            mod_ms = (
                self.depth * (2.6 * slow + 0.45 * fast) + self.drift * 1.8 * drift_w
            )
            dl = np.clip((base_ms + mod_ms) * 0.001 * sr, 1.0, max(2.0, n - 1.0))
            dr = np.clip((base_ms - mod_ms * 0.9) * 0.001 * sr, 1.0, max(2.0, n - 1.0))
            vl = _frac_delay_line(src[0], dl)
            vr = _frac_delay_line(src[1], dr)
            pan = 0.5 + (0.45 if v % 2 == 0 else -0.45) * self.spread
            ens[0] += vl * pan + vr * (1.0 - pan)
            ens[1] += vr * pan + vl * (1.0 - pan)

        ens *= 0.25 * self.double
        if abs(self.tone) > 1e-4:
            ens = _tilt_eq(ens, self.tone, sr)
        wet = x + ens
        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 10. KarussellFX


@dataclass
class KarussellFX:
    """KARUSSELL: dual 8-stage all-pass phaser + 0.2-7 ms stereo flanger in quadrature."""

    speeda_hz: float = 0.31
    deptha: float = 0.7
    phaser: float = 0.7
    feedback: float = 0.45
    speedb_hz: float = 0.17
    depthb: float = 0.6
    flanger: float = 0.25
    mix: float = 1.0
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "sunday_ride": {
            "speeda_hz": 0.24,
            "deptha": 0.75,
            "phaser": 0.8,
            "feedback": 0.5,
            "flanger": 0.18,
        },
        "jet_over_the_fair": {
            "speedb_hz": 0.14,
            "depthb": 0.92,
            "flanger": 0.85,
            "feedback": 0.78,
            "phaser": 0.25,
        },
        "too_much_candy_floss": {
            "speeda_hz": 1.6,
            "deptha": 0.85,
            "phaser": 0.75,
            "speedb_hz": 0.85,
            "depthb": 0.8,
            "flanger": 0.65,
            "feedback": -0.65,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, KARUSSELL_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(KarussellFX, k, None):
                setattr(self, k, v)
        self.speeda_hz = _val_finite("speeda_hz", self.speeda_hz, 0.02, 8.0)
        self.speedb_hz = _val_finite("speedb_hz", self.speedb_hz, 0.02, 8.0)
        for nm in ("deptha", "phaser", "depthb", "flanger", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.feedback = _val_finite("feedback", self.feedback, -1.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "speeda_hz": {"type": "float", "min": 0.02, "max": 8.0, "default": 0.31},
            "deptha": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.7},
            "phaser": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.7},
            "feedback": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.45},
            "speedb_hz": {"type": "float", "min": 0.02, "max": 8.0, "default": 0.17},
            "depthb": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "flanger": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.25},
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(KARUSSELL_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0:
            return AudioBuffer(x.copy())
        t = np.arange(n, dtype=np.float64) / float(sr)
        wet = x.copy()

        # 8-stage quadrature all-pass phaser (block-wise swept cutoff with state carry)
        if self.phaser > 1e-4:
            block = 256
            ph_out = np.zeros_like(x)
            ap_states: list[list[np.ndarray | None]] = [
                [None, None, None, None, None],
                [None, None, None, None, None],
            ]
            for start in range(0, n, block):
                end = min(n, start + block)
                tm = (start + end) * 0.5 / float(sr)
                for ch in range(2):
                    lfo = 0.5 + 0.5 * math.sin(
                        2.0 * math.pi * self.speeda_hz * tm + ch * 0.5 * math.pi
                    )
                    fc = 180.0 * (22.0 ** (lfo * self.deptha))
                    seg = wet[ch, start:end]
                    ap = seg
                    for st_idx in range(4):
                        ap_res = _allpass1(
                            ap, fc, sr, zi=ap_states[ch][st_idx], return_zf=True
                        )
                        assert isinstance(ap_res, tuple)
                        ap, ap_states[ch][st_idx] = ap_res
                    fb_res = _allpass1(
                        ap, fc * 1.25, sr, zi=ap_states[ch][4], return_zf=True
                    )
                    assert isinstance(fb_res, tuple)
                    ap_fb, ap_states[ch][4] = fb_res
                    ph_out[ch, start:end] = seg + self.phaser * (
                        ap + 0.4 * self.feedback * ap_fb
                    )
            wet = ph_out * 0.65

        # Quadrature stereo flanger (0.2..7.0 ms)
        if self.flanger > 1e-4:
            lfo_l = 0.5 + 0.5 * np.sin(2.0 * np.pi * self.speedb_hz * t)
            lfo_r = 0.5 + 0.5 * np.sin(2.0 * np.pi * self.speedb_hz * t + 0.5 * math.pi)
            dl = (0.2 + 6.8 * self.depthb * lfo_l) * 0.001 * sr
            dr = (0.2 + 6.8 * self.depthb * lfo_r) * 0.001 * sr
            fl_l = _frac_delay_line(wet[0], dl)
            fl_r = _frac_delay_line(wet[1], dr)
            fl_l2 = _frac_delay_line(fl_l, dl)
            fl_r2 = _frac_delay_line(fl_r, dr)
            wet[0] = wet[0] + self.flanger * (fl_l + 0.5 * self.feedback * fl_l2)
            wet[1] = wet[1] + self.flanger * (fl_r + 0.5 * self.feedback * fl_r2)

        from vibewhl.core.dsp import oversampled_process

        wet_sat = oversampled_process(
            wet.astype(np.float32, copy=False),
            lambda up: np.tanh(up),
            oversample=4,
            sample_rate=sr,
        )
        return _blend(x, wet_sat, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 11. SchluckaufFX


@dataclass
class SchluckaufFX:
    """SCHLUCKAUF: beat-synced deterministic stutter, reverse, and tape-stop glitch processor."""

    slice_div: str = "1/16"
    repeats: int = 3
    pitch_semi: float = 0.0
    gate: float = 1.0
    chance: float = 0.3
    fade_ms: float = 12.0
    trick: str = "stutter"
    mix: float = 1.0
    bpm: float = 120.0
    seed: int = 0
    preset: str = "init"

    _SLICE_BEATS: ClassVar[dict[str, float]] = {
        "1/4": 1.0,
        "1/8": 0.5,
        "1/16": 0.25,
        "1/32": 0.125,
        "1/64": 0.0625,
    }
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "hold_your_breath": {
            "slice_div": "1/16",
            "repeats": 4,
            "gate": 0.65,
            "chance": 0.55,
            "trick": "stutter",
        },
        "climbing_stutter": {
            "slice_div": "1/32",
            "repeats": 6,
            "pitch_semi": 4.0,
            "chance": 0.6,
            "trick": "stutter",
        },
        "the_power_goes_out": {
            "slice_div": "1/8",
            "repeats": 2,
            "chance": 0.65,
            "trick": "tape_stop",
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, SCHLUCKAUF_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(SchluckaufFX, k, None):
                setattr(self, k, v)
        if self.slice_div not in self._SLICE_BEATS:
            raise ParameterValidationError(
                f"slice_div must be one of {tuple(self._SLICE_BEATS)}, got {self.slice_div!r}",
                code="invalid_fx_parameter",
            )
        self.repeats = int(_val_finite("repeats", float(self.repeats), 1.0, 8.0))
        self.pitch_semi = _val_finite("pitch_semi", self.pitch_semi, -12.0, 12.0)
        self.gate = _val_finite("gate", self.gate, 0.1, 1.0)
        self.chance = _val_finite("chance", self.chance, 0.0, 1.0)
        self.fade_ms = _val_finite("fade_ms", self.fade_ms, 2.0, 60.0)
        self.trick = _val_choice(
            "trick", self.trick, ("stutter", "reverse", "tape_stop", "mix")
        )
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)
        self.bpm = _val_finite("bpm", self.bpm, 40.0, 240.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "slice_div": {
                "type": "choice",
                "choices": list(cls._SLICE_BEATS.keys()),
                "default": "1/16",
            },
            "repeats": {"type": "int", "min": 1, "max": 8, "default": 3},
            "pitch_semi": {"type": "float", "min": -12.0, "max": 12.0, "default": 0.0},
            "gate": {"type": "float", "min": 0.1, "max": 1.0, "default": 1.0},
            "chance": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
            "fade_ms": {"type": "float", "min": 2.0, "max": 60.0, "default": 12.0},
            "trick": {
                "type": "choice",
                "choices": ["stutter", "reverse", "tape_stop", "mix"],
                "default": "stutter",
            },
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "bpm": {"type": "float", "min": 40.0, "max": 240.0, "default": 120.0},
            "preset": {
                "type": "choice",
                "choices": list(SCHLUCKAUF_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        n = x.shape[1]
        if n == 0 or self.chance <= 1e-6:
            return AudioBuffer(x.copy())
        slice_samps = max(
            64, round(self._SLICE_BEATS[self.slice_div] * (60.0 / self.bpm) * sr)
        )
        fade_samps = max(4, min(slice_samps // 4, round(self.fade_ms * 0.001 * sr)))
        wet = x.copy()
        rng = np.random.default_rng(self.seed + 505)

        pos = 0
        while pos < n:
            if float(rng.random()) < self.chance:
                end = min(n, pos + slice_samps)
                src = x[:, pos:end].copy()
                slen = src.shape[1]
                if slen < 16:
                    break
                mode = (
                    ("stutter", "reverse", "tape_stop")[int(rng.integers(0, 3))]
                    if self.trick == "mix"
                    else self.trick
                )
                if mode == "reverse":
                    seg = src[:, ::-1]
                    wet[:, pos:end] = seg
                elif mode == "tape_stop":
                    u = np.linspace(0.0, 1.0, slen, dtype=np.float64)
                    idx = np.clip(
                        (u - 0.48 * u * u) * (slen - 1), 0.0, slen - 1.0
                    ).astype(np.int64)
                    wet[:, pos:end] = src[:, idx] * (1.0 - 0.5 * u.astype(np.float32))
                else:
                    # Stutter with optional pitch ramp + gate + fade
                    rep_len = max(16, slen // max(1, self.repeats))
                    for r in range(self.repeats):
                        r_start = pos + r * rep_len
                        r_end = min(n, r_start + rep_len)
                        if r_start >= n:
                            break
                        rl = r_end - r_start
                        rate = 2.0 ** (
                            (self.pitch_semi * r / max(1, self.repeats)) / 12.0
                        )
                        idx = np.clip(
                            (np.arange(rl, dtype=np.float64) * rate).astype(np.int64),
                            0,
                            slen - 1,
                        )
                        chunk = src[:, idx]
                        gate_len = max(1, round(rl * self.gate))
                        env = np.ones(rl, dtype=np.float32)
                        env[gate_len:] = 0.0
                        fl = min(fade_samps, rl // 2)
                        if fl > 1:
                            env[:fl] *= np.linspace(0.0, 1.0, fl, dtype=np.float32)
                            env[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)
                        wet[:, r_start:r_end] = chunk * env
                pos += slice_samps
            else:
                pos += slice_samps

        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 12. GlanzstueckFX


@dataclass
class GlanzstueckFX:
    """GLANZSTUECK: clean multi-band detail lifter and harmonic exciter (warmth, presence, air)."""

    shine: float = 0.5
    warmth: float = 0.4
    presence: float = 0.5
    air: float = 0.6
    tune: float = 1.0
    oddeven: float = 0.4
    width: float = 0.3
    mix: float = 1.0
    oversample: int = 4
    preset: str = "init"

    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "morning_air": {"shine": 0.65, "warmth": 0.25, "presence": 0.45, "air": 0.85},
        "small_speaker_bass": {
            "shine": 0.6,
            "warmth": 0.85,
            "presence": 0.3,
            "air": 0.2,
        },
        "voice_up_front": {"shine": 0.55, "warmth": 0.35, "presence": 0.8, "air": 0.65},
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, GLANZSTUECK_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(GlanzstueckFX, k, None):
                setattr(self, k, v)
        for nm in ("shine", "warmth", "presence", "air", "width", "mix"):
            setattr(self, nm, _val_finite(nm, getattr(self, nm), 0.0, 1.0))
        self.tune = _val_finite("tune", self.tune, 0.5, 2.0)
        self.oddeven = _val_finite("oddeven", self.oddeven, -1.0, 1.0)
        from vibewhl.core.dsp import validate_oversample

        self.oversample = validate_oversample(self.oversample)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "shine": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "warmth": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.4},
            "presence": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "air": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.6},
            "tune": {"type": "float", "min": 0.5, "max": 2.0, "default": 1.0},
            "oddeven": {"type": "float", "min": -1.0, "max": 1.0, "default": 0.4},
            "width": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.3},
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
                "choices": list(GLANZSTUECK_PRESETS),
                "default": "init",
            },
        }

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        # Presence and air adaptive detail bands (lifted where quiet, gated above noise floor)
        mi = _biquad_bp(x, 2600.0 * self.tune, 0.85, sr)
        hi = _hp1(x, 6500.0 * self.tune, sr)
        lo = _lp1(x, 260.0 * self.tune, sr)

        lev_all = _lp1(np.mean(x * x, axis=0, keepdims=True), 6.0, sr) + 1e-10
        lev_mi = _lp1(np.mean(mi * mi, axis=0, keepdims=True), 24.0, sr) + 1e-12
        lev_hi = _lp1(np.mean(hi * hi, axis=0, keepdims=True), 24.0, sr) + 1e-12

        lift_mi = 1.3 / (1.0 + 1.6 * np.sqrt(lev_mi / lev_all))
        lift_hi = 2.2 / (1.0 + 4.0 * np.sqrt(lev_hi / lev_all))

        # Clean even (2nd) + odd (3rd) harmonic synthesis
        even_w = 0.5 * (1.0 + self.oddeven)
        odd_w = 0.5 * (1.0 - self.oddeven)
        from vibewhl.core.dsp import oversampled_process

        h2 = _hp1(lo * lo, 60.0, sr) * 2.0
        h3 = oversampled_process(
            mi,
            lambda up: np.tanh(up * np.float32(2.0)) - up,
            oversample=self.oversample,
            sample_rate=sr,
        )

        add = self.shine * (
            self.presence * mi * lift_mi * 0.45
            + self.air * hi * lift_hi * 0.45
            + self.warmth * (even_w * h2 + odd_w * h3) * 0.35
        )
        # WIDTH pushes only the newly excited harmonics apart
        mid = 0.5 * (add[0] + add[1])
        side = 0.5 * (add[0] - add[1]) * (1.0 + 1.4 * self.width)
        exc = np.stack([mid + side, mid - side], axis=0)
        return AudioBuffer(_sanitize(x + self.mix * exc))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# ------------------------------------------------------------------ 13. SchattenmannFX


@dataclass
class SchattenmannFX:
    """SCHATTENMANN: McLeod-Wyvill NSDF pitch-following peaking EQ on fundamental or harmonics."""

    gain_db: float = 5.0
    harmonic: int = 1
    width: float = 0.6
    sense: float = 0.5
    freq_range: str = "all"
    attack_ms: float = 25.0
    release_ms: float = 180.0
    source: str = "audio"
    midi_note: int | None = None
    mix: float = 1.0
    preset: str = "init"

    _RANGES: ClassVar[dict[str, tuple[float, float]]] = {
        "bass": (32.0, 260.0),
        "mid": (75.0, 520.0),
        "high": (150.0, 1300.0),
        "all": (35.0, 1000.0),
    }
    _PRESET_MAP: ClassVar[dict[str, dict[str, Any]]] = {
        "init": {},
        "even_bass": {
            "gain_db": 5.0,
            "freq_range": "bass",
            "width": 0.5,
            "attack_ms": 20.0,
            "release_ms": 250.0,
        },
        "voice_body": {
            "gain_db": 3.5,
            "harmonic": 2,
            "freq_range": "mid",
            "width": 0.7,
            "attack_ms": 60.0,
            "release_ms": 300.0,
        },
        "less_boom": {
            "gain_db": -7.0,
            "freq_range": "bass",
            "width": 0.35,
            "sense": 0.7,
            "attack_ms": 10.0,
        },
    }

    def __post_init__(self) -> None:
        self.preset = _val_choice("preset", self.preset, SCHATTENMANN_PRESETS)
        for k, v in self._PRESET_MAP[self.preset].items():
            if getattr(self, k) == getattr(SchattenmannFX, k, None):
                setattr(self, k, v)
        self.gain_db = _val_finite("gain_db", self.gain_db, -18.0, 18.0)
        self.harmonic = int(_val_finite("harmonic", float(self.harmonic), 1.0, 6.0))
        self.width = _val_finite("width", self.width, 0.1, 2.0)
        self.sense = _val_finite("sense", self.sense, 0.0, 1.0)
        self.freq_range = _val_choice(
            "freq_range", self.freq_range, tuple(self._RANGES.keys())
        )
        self.attack_ms = _val_finite("attack_ms", self.attack_ms, 1.0, 500.0)
        self.release_ms = _val_finite("release_ms", self.release_ms, 10.0, 2000.0)
        self.source = _val_choice("source", self.source, ("audio", "midi"))
        if self.midi_note is not None:
            self.midi_note = int(
                _val_finite("midi_note", float(self.midi_note), 0.0, 127.0)
            )
        self.mix = _val_finite("mix", self.mix, 0.0, 1.0)

    @classmethod
    def parameter_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "gain_db": {"type": "float", "min": -18.0, "max": 18.0, "default": 5.0},
            "harmonic": {"type": "int", "min": 1, "max": 6, "default": 1},
            "width": {"type": "float", "min": 0.1, "max": 2.0, "default": 0.6},
            "sense": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.5},
            "freq_range": {
                "type": "choice",
                "choices": list(cls._RANGES.keys()),
                "default": "all",
            },
            "attack_ms": {"type": "float", "min": 1.0, "max": 500.0, "default": 25.0},
            "release_ms": {
                "type": "float",
                "min": 10.0,
                "max": 2000.0,
                "default": 180.0,
            },
            "source": {
                "type": "choice",
                "choices": ["audio", "midi"],
                "default": "audio",
            },
            "mix": {"type": "float", "min": 0.0, "max": 1.0, "default": 1.0},
            "preset": {
                "type": "choice",
                "choices": list(SCHATTENMANN_PRESETS),
                "default": "init",
            },
        }

    def _detect_f0(self, mono: np.ndarray, sr: int) -> tuple[float, float]:
        lo_hz, hi_hz = self._RANGES[self.freq_range]
        dec = max(1, sr // 11000)
        dsr = float(sr) / float(dec)
        y = _lp1(mono, 2200.0, sr)[::dec]
        if len(y) < 64:
            return 200.0, 0.0
        w = min(1024, len(y))
        seg = y[:w].astype(np.float64)
        t_min = max(3, int(dsr / hi_hz))
        t_max = min(w // 2, int(dsr / lo_hz) + 2)
        if t_max <= t_min + 2:
            return 200.0, 0.0
        n_corr = w - t_max
        a = seg[:n_corr]
        e1 = float(np.dot(a, a))
        if e1 / max(1, n_corr) < 1e-8:
            return 200.0, 0.0
        ns = np.zeros(t_max + 1, dtype=np.float64)
        for tau in range(t_min - 1, t_max + 1):
            b = seg[tau : tau + n_corr]
            e2 = float(np.dot(b, b))
            ns[tau] = 2.0 * float(np.dot(a, b)) / (e1 + e2 + 1e-12)
        best = float(np.max(ns[t_min:t_max]))
        for tau in range(t_min, t_max):
            if (
                ns[tau] >= 0.88 * best
                and ns[tau] >= ns[tau - 1]
                and ns[tau] >= ns[tau + 1]
            ):
                return float(dsr / tau), float(ns[tau])
        return 200.0, 0.0

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        x = buf.data
        sr = buf.sample_rate
        if x.shape[1] == 0:
            return AudioBuffer(x.copy())
        if self.source == "midi" and self.midi_note is not None:
            f0 = 440.0 * (2.0 ** ((self.midi_note - 69.0) / 12.0))
            conf = 1.0
        else:
            f0, conf = self._detect_f0(0.5 * (x[0] + x[1]), sr)
        need = 0.97 - 0.30 * self.sense
        if conf < need:
            return AudioBuffer(x.copy())
        target_hz = min(f0 * float(self.harmonic), 0.45 * sr)
        q = math.sqrt(2.0**self.width) / max(1e-4, (2.0**self.width) - 1.0)
        wet = _biquad_peak(x, target_hz, q, self.gain_db, sr)
        return _blend(x, wet, self.mix)

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
