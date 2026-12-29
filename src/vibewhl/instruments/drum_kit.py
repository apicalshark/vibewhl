"""Procedural drum/one-shot synthesizer: vibewhl 32 kits, Kicker & Sfxr, and DrumKit."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import soxr

from vibewhl.core._asset_resolver import (
    AssetProviderProtocol,
    AssetReference,
    iter_fx_assets,
    looks_like_filesystem_path,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_note_expression_curves,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

DesignKind = Literal[
    "kick",
    "808",
    "snare",
    "clap",
    "hat",
    "openhat",
    "crash",
    "perc",
    "shaker",
    "riser",
    "downlifter",
    "impact",
    "vinyl",
]

SfxrPreset = Literal[
    "pickup",
    "laser",
    "explosion",
    "powerup",
    "hit",
    "jump",
    "blip",
]

_HAT_RATIOS = (2.0, 3.0, 4.16, 5.43, 6.79, 8.21)


def _exp_env(
    n: int, attack_s: float, decay_s: float, floor: float = 1e-4
) -> np.ndarray:
    att_n = max(1, round(attack_s * SAMPLE_RATE))
    dec_n = max(1, round(decay_s * SAMPLE_RATE))
    out = np.zeros(n, dtype=np.float64)
    a_end = min(n, att_n)
    if a_end > 0:
        out[:a_end] = np.linspace(floor, 1.0, a_end)
    d_end = min(n, a_end + dec_n)
    if d_end > a_end:
        t = np.linspace(0.0, 1.0, d_end - a_end)
        out[a_end:d_end] = np.power(floor, t)
    return out


def _waveshape(x: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 1e-6:
        return x
    k = amount * 60.0 + 0.001
    return ((1.0 + k) * x) / (1.0 + k * np.abs(x))


def _normalize_mono(x: np.ndarray, target: float = 0.89) -> AudioBuffer:
    peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    if peak > 1e-8:
        x = x * (target / peak)
    mono = np.clip(x, -1.0, 1.0).astype(np.float32)
    return AudioBuffer(np.vstack([mono, mono]))


def _biquad_sos(
    btype: Literal["lowpass", "highpass", "bandpass"],
    cutoff_hz: float,
    q: float = 0.707,
) -> np.ndarray:
    from scipy import signal

    fc = float(np.clip(cutoff_hz, 25.0, SAMPLE_RATE * 0.46))
    if btype == "bandpass":
        bw = fc / max(0.3, q)
        low = float(np.clip(fc - bw * 0.5, 20.0, SAMPLE_RATE * 0.44))
        high = float(np.clip(fc + bw * 0.5, low + 20.0, SAMPLE_RATE * 0.48))
        return signal.butter(
            2, [low, high], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
    return signal.butter(2, fc, btype=btype, fs=SAMPLE_RATE, output="sos")


def _sosfilt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy import signal

    return signal.sosfilt(sos, x)


# ------------------------------------------------------------------ vibewhl procedural generators


def synth_kick(
    *,
    pitch_start: float = 160.0,
    pitch_end: float = 48.0,
    pitch_decay: float = 0.055,
    decay: float = 0.42,
    click: float = 0.5,
    drive: float = 0.2,
    seed: int = 11,
) -> AudioBuffer:
    """Procedural punchy kick (built-in `samples/synth.ts`)."""
    dur = decay + 0.15
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_end = max(20.0, pitch_end)
    f_curve = f_end + (pitch_start - f_end) * np.exp(
        -t / max(0.004, pitch_decay * 0.35)
    )
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE
    body = _waveshape(np.sin(phase) * _exp_env(n, 0.001, decay), drive)

    if click > 0.0:
        rng = np.random.default_rng(seed)
        c_n = min(n, round(0.025 * SAMPLE_RATE))
        nz = rng.uniform(-1.0, 1.0, size=c_n)
        nz = _sosfilt(_biquad_sos("highpass", 2500.0), nz)
        body[:c_n] += nz * _exp_env(c_n, 0.0005, 0.012) * (click * 0.6)

    return _normalize_mono(body)


def synth_hardcore_kick(
    *,
    pitch_start: float = 280.0,
    pitch_end: float = 56.0,
    pitch_decay: float = 0.026,
    decay: float = 0.19,
    click_hz: float = 4000.0,
    click: float = 0.95,
    drive: float = 0.38,
    seed: int = 19,
) -> AudioBuffer:
    """High-BPM Happy Hardcore / Rave kick: sharp 3-5kHz transient click + tight 50-80Hz sub tail."""
    dur = decay + 0.06
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_end = max(30.0, pitch_end)
    # Fast two-stage pitch drop for crisp "tok" attack + solid 56Hz sub body
    f_curve = f_end + (pitch_start - f_end) * np.exp(
        -t / max(0.003, pitch_decay * 0.38)
    )
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE
    amp_env = _exp_env(n, 0.0005, decay, floor=5e-4)
    body = _waveshape(np.sin(phase) * amp_env, drive)
    body = _sosfilt(_biquad_sos("highpass", 32.0), body)

    if click > 0.0:
        rng = np.random.default_rng(seed)
        c_n = min(n, round(0.014 * SAMPLE_RATE))
        tc = t[:c_n]
        # Crisp 3-5kHz tonal beater + filtered noise burst
        beater = np.sin(2.0 * np.pi * click_hz * tc) * np.exp(-tc / 0.0022)
        nz = rng.uniform(-1.0, 1.0, size=c_n)
        nz = _sosfilt(_biquad_sos("bandpass", click_hz, q=1.4), nz)
        nz *= _exp_env(c_n, 0.0002, 0.007)
        body[:c_n] += (beater * 0.45 + nz * 0.85) * click

    return _normalize_mono(body)


def synth_bass808(
    *,
    note: int = 36,
    decay: float = 1.8,
    punch: float = 0.6,
    drive: float = 0.3,
    click: float = 0.3,
) -> AudioBuffer:
    """Tuned 808 sub-bass one-shot (built-in `samples/synth.ts`)."""
    f = 440.0 * (2.0 ** ((note - 69) / 12.0))
    dur = decay + 0.3
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    p_dec = 0.04 + punch * 0.04
    f_curve = f + (f * punch * 2.5) * np.exp(-t / max(0.005, p_dec * 0.35))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE

    att_n = max(1, round(0.003 * SAMPLE_RATE))
    att_end = min(n, att_n)
    hold_n = min(n, max(att_end, round(0.05 * SAMPLE_RATE)))
    dec_n = max(1, round(max(0.05, decay - 0.05) * SAMPLE_RATE))
    dec_end = min(n, hold_n + dec_n)
    floor = 1e-4
    env = np.zeros(n, dtype=np.float64)
    if att_end > 0:
        env[:att_end] = np.linspace(floor, 1.0, att_end)
    if hold_n > att_end:
        env[att_end:hold_n] = 1.0
    if dec_end > hold_n:
        env[hold_n:dec_end] = np.power(floor, np.linspace(0.0, 1.0, dec_end - hold_n))

    sig = _waveshape(np.sin(phase) * env, drive * 0.6)
    sig = _sosfilt(_biquad_sos("lowpass", 900.0 + drive * 3000.0), sig)

    if click > 0.0:
        c_n = min(n, round(0.06 * SAMPLE_RATE))
        tc = t[:c_n]
        cf = f * 1.5 + (f * 4.5) * np.exp(-tc / 0.008)
        c_phase = 2.0 * np.pi * np.cumsum(cf) / SAMPLE_RATE
        sig[:c_n] += np.sin(c_phase) * _exp_env(c_n, 0.001, 0.03) * (click * 0.5)

    return _normalize_mono(sig)


def synth_snare(
    *,
    tone: float = 190.0,
    body_decay: float = 0.09,
    noise_decay: float = 0.2,
    brightness: float = 0.6,
    snap: float = 0.6,
    drive: float = 0.15,
    seed: int = 23,
) -> AudioBuffer:
    """Procedural layered snare (built-in `samples/synth.ts`)."""
    dur = max(body_decay, noise_decay) + 0.1
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    body = np.zeros(n, dtype=np.float64)
    b_env = _exp_env(n, 0.001, body_decay)
    for mult, amp in ((1.0, 1.0), (1.62, 0.45)):
        f_curve = tone * mult * (1.0 + 0.4 * np.exp(-t / 0.008))
        ph = 2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE
        tri = 1.0 - 4.0 * np.abs(((ph / (2.0 * np.pi)) % 1.0) - 0.5)
        body += tri * b_env * (amp * 0.8)

    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=n)
    nz = _sosfilt(_biquad_sos("highpass", 1200.0 + brightness * 3000.0), nz)
    nz_bright = _sosfilt(
        _biquad_sos("bandpass", 5000.0 + brightness * 3000.0, q=1.2), nz
    )
    nz = nz + nz_bright * (snap * 0.8)
    nz *= _exp_env(n, 0.001, noise_decay) * 0.9

    return _normalize_mono(_waveshape(body + nz, drive))


def synth_clap(
    *,
    decay: float = 0.22,
    spread: float = 0.011,
    brightness: float = 0.5,
    seed: int = 31,
) -> AudioBuffer:
    """Multi-burst handclap (built-in `samples/synth.ts`)."""
    dur = decay + spread * 4.0 + 0.1
    n = round(dur * SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=n)
    nz = _sosfilt(_biquad_sos("bandpass", 1000.0 + brightness * 1500.0, q=1.1), nz)

    env = np.zeros(n, dtype=np.float64)
    for i in range(3):
        s_idx = round(i * spread * SAMPLE_RATE)
        b_len = min(n - s_idx, max(1, round(spread * 0.9 * SAMPLE_RATE)))
        if b_len > 0:
            env[s_idx : s_idx + b_len] = np.maximum(
                env[s_idx : s_idx + b_len],
                0.9 * np.power(0.08, np.linspace(0.0, 1.0, b_len)),
            )
    t3_idx = round(spread * 3.0 * SAMPLE_RATE)
    tail_len = max(0, n - t3_idx)
    if tail_len > 0:
        env[t3_idx:] = np.maximum(env[t3_idx:], _exp_env(tail_len, 0.0005, decay))

    return _normalize_mono(nz * env)


def synth_hat(
    *,
    decay: float = 0.045,
    brightness: float = 0.7,
    metal: float = 0.6,
    seed: int = 41,
) -> AudioBuffer:
    """Metallic classic analog-style hi-hat (built-in `samples/synth.ts`)."""
    dur = decay + 0.08
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    metallic = np.zeros(n, dtype=np.float64)
    for r in _HAT_RATIOS:
        freq = 40.0 * r * 4.0
        metallic += np.sign(np.sin(2.0 * np.pi * freq * t)) * (metal / len(_HAT_RATIOS))

    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=n) * (1.0 - metal * 0.6)
    sig = metallic + nz
    sig = _sosfilt(_biquad_sos("bandpass", 9000.0 + brightness * 3000.0, q=0.8), sig)
    sig = _sosfilt(_biquad_sos("highpass", 6000.0 + brightness * 2000.0), sig)
    sig *= _exp_env(n, 0.0008, decay)
    return _normalize_mono(sig)


def synth_cymbal(
    *, decay: float = 1.6, brightness: float = 0.6, seed: int = 53
) -> AudioBuffer:
    """Crash / ride cymbal (built-in `samples/synth.ts`)."""
    dur = decay + 0.2
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    metallic = np.zeros(n, dtype=np.float64)
    for r in _HAT_RATIOS:
        metallic += np.sign(np.sin(2.0 * np.pi * (55.0 * r * 3.3) * t)) * 0.08

    rng = np.random.default_rng(seed)
    sig = metallic + rng.uniform(-1.0, 1.0, size=n) * 0.7
    sig = _sosfilt(_biquad_sos("highpass", 3500.0 + brightness * 2500.0), sig)
    sig *= _exp_env(n, 0.002, decay)
    return _normalize_mono(sig)


def synth_tonal_perc(
    *,
    freq: float = 400.0,
    decay: float = 0.12,
    noise: float = 0.2,
    bend: float = 1.5,
    seed: int = 61,
) -> AudioBuffer:
    """Rimshot / conga / tom / woodblock (built-in `samples/synth.ts`)."""
    dur = decay + 0.1
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    f_curve = freq + freq * (bend - 1.0) * np.exp(-t / 0.006)
    sig = np.sin(2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE) * _exp_env(
        n, 0.0008, decay
    )
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        c_n = min(n, round(0.05 * SAMPLE_RATE))
        nz = _sosfilt(_biquad_sos("highpass", 3000.0), rng.uniform(-1.0, 1.0, size=c_n))
        sig[:c_n] += nz * _exp_env(c_n, 0.0005, 0.02) * noise
    return _normalize_mono(sig)


def synth_shaker(*, decay: float = 0.09, seed: int = 71) -> AudioBuffer:
    """Shaker one-shot (built-in `samples/synth.ts`)."""
    dur = decay + 0.08
    n = round(dur * SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    nz = _sosfilt(
        _biquad_sos("bandpass", 7000.0, q=1.5), rng.uniform(-1.0, 1.0, size=n)
    )
    sig = nz * _exp_env(n, decay * 0.4, decay * 0.6)
    return _normalize_mono(sig)


def synth_riser(*, seconds: float = 3.4, seed: int = 83) -> AudioBuffer:
    """Sweeping bandpass noise riser (built-in `samples/synth.ts`)."""
    n = max(64, round(seconds * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=n)
    # Chunked sweep for smooth resonant frequency rise (300 Hz -> 9000 Hz)
    chunks = 24
    edges = np.linspace(0, n, chunks + 1, dtype=int)
    freqs = np.geomspace(300.0, 9000.0, chunks)
    out = np.zeros(n, dtype=np.float64)
    for i in range(chunks):
        s, e = int(edges[i]), int(edges[i + 1])
        if e > s:
            out[s:e] = _sosfilt(
                _biquad_sos("bandpass", float(freqs[i]), q=2.5), nz[s:e]
            )
    env = np.power(1e-4, np.linspace(1.0, 0.0, n))
    fade = min(int(0.03 * SAMPLE_RATE), n // 8)
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    return _normalize_mono(out * env)


def synth_downlifter(*, seconds: float = 2.5, seed: int = 89) -> AudioBuffer:
    """Noise sweep downlifter + sub drop (built-in `samples/synth.ts`)."""
    n = max(64, round(seconds * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=n)
    chunks = 20
    edges = np.linspace(0, n, chunks + 1, dtype=int)
    freqs = np.geomspace(8000.0, 200.0, chunks)
    out = np.zeros(n, dtype=np.float64)
    for i in range(chunks):
        s, e = int(edges[i]), int(edges[i + 1])
        if e > s:
            out[s:e] = _sosfilt(
                _biquad_sos("bandpass", float(freqs[i]), q=2.0), nz[s:e]
            )
    out *= _exp_env(n, 0.01, seconds)

    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_sub = 30.0 + 80.0 * np.exp(-t / max(0.05, seconds * 0.35))
    sub = np.sin(2.0 * np.pi * np.cumsum(f_sub) / SAMPLE_RATE) * _exp_env(
        n, 0.002, seconds * 0.7
    )
    return _normalize_mono(out + sub * 0.8)


def synth_impact(*, seconds: float = 3.0, seed: int = 101) -> AudioBuffer:
    """Cinematic sub impact + dark noise boom (built-in `samples/synth.ts`)."""
    n = max(64, round(seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_sub = 28.0 + 62.0 * np.exp(-t / 0.45)
    sub = _waveshape(
        np.sin(2.0 * np.pi * np.cumsum(f_sub) / SAMPLE_RATE) * _exp_env(n, 0.001, 2.2),
        0.3,
    )
    rng = np.random.default_rng(seed)
    nz = _sosfilt(_biquad_sos("lowpass", 1200.0), rng.uniform(-1.0, 1.0, size=n))
    return _normalize_mono(sub + nz * _exp_env(n, 0.001, 2.5) * 0.5)


def synth_vinyl_crackle(
    *, seconds: float = 8.0, density: float = 0.5, seed: int = 97
) -> AudioBuffer:
    """Deterministic vinyl hiss & crackle texture (built-in `samples/synth.ts`)."""
    n = max(64, round(seconds * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1.0, 1.0, size=n) * 0.04
    num_pops = int(n * 0.0004 * max(0.05, density))
    pop_positions = rng.integers(0, max(1, n - 35), size=num_pops)
    for pos in pop_positions:
        amp = float(rng.uniform(0.2, 1.0) * rng.choice([-1.0, 1.0]))
        pop_len = int(rng.integers(4, 34))
        k = np.arange(pop_len, dtype=np.float64)
        buf[pos : pos + pop_len] += amp * np.exp(-k / 4.0)
    buf = _sosfilt(_biquad_sos("highpass", 400.0), buf)
    buf = _sosfilt(_biquad_sos("lowpass", 6500.0), buf)
    return _normalize_mono(buf)


def design_sound(kind: DesignKind, **params: float) -> AudioBuffer:
    """Generate a custom procedural one-shot or texture (vibewhl `design()` API)."""
    dispatch: dict[str, Callable[..., AudioBuffer]] = {
        "kick": synth_kick,
        "808": synth_bass808,
        "snare": synth_snare,
        "clap": synth_clap,
        "hat": synth_hat,
        "openhat": lambda **kw: synth_hat(decay=kw.pop("decay", 0.35), **kw),
        "crash": synth_cymbal,
        "perc": synth_tonal_perc,
        "shaker": synth_shaker,
        "riser": synth_riser,
        "downlifter": synth_downlifter,
        "impact": synth_impact,
        "vinyl": synth_vinyl_crackle,
    }
    if kind not in dispatch:
        raise ValueError(
            f"Unknown design kind '{kind}'. Valid: {', '.join(sorted(dispatch))}"
        )
    return dispatch[kind](**params)


# ------------------------------------------------------------------ 32 vibewhl Built-in Presets


@dataclass(frozen=True)
class DrumPresetMeta:
    id: str
    name: str
    category: str
    tags: tuple[str, ...]
    factory: Callable[[], AudioBuffer]
    root_note: int | None = None


DRUM_PRESETS: dict[str, DrumPresetMeta] = {
    meta.id: meta
    for meta in (
        DrumPresetMeta(
            "b-kick-punchy",
            "Punchy Kick",
            "kick",
            ("trap", "tight", "modern"),
            synth_kick,
        ),
        DrumPresetMeta(
            "b-kick-hard",
            "Hard Kick",
            "kick",
            ("drill", "aggressive", "clicky"),
            lambda: synth_kick(
                pitch_start=220, pitch_end=52, click=0.9, drive=0.5, decay=0.32
            ),
        ),
        DrumPresetMeta(
            "b-kick-hardcore",
            "Hardcore Kick",
            "kick",
            ("hardcore", "rave", "185bpm", "punchy"),
            synth_hardcore_kick,
        ),
        DrumPresetMeta(
            "b-kick-dusty",
            "Dusty Kick",
            "kick",
            ("boom bap", "lofi", "soft", "warm"),
            lambda: synth_kick(
                pitch_start=120, pitch_end=50, click=0.15, drive=0.35, decay=0.38
            ),
        ),
        DrumPresetMeta(
            "b-kick-house",
            "House Kick",
            "kick",
            ("house", "four on the floor", "round"),
            lambda: synth_kick(
                pitch_start=180, pitch_end=46, pitch_decay=0.04, decay=0.5, click=0.4
            ),
        ),
        DrumPresetMeta(
            "b-kick-boom",
            "Boom Kick",
            "kick",
            ("long", "subby", "cloud"),
            lambda: synth_kick(
                pitch_start=130,
                pitch_end=40,
                pitch_decay=0.09,
                decay=0.9,
                click=0.2,
                drive=0.1,
            ),
        ),
        DrumPresetMeta(
            "b-808-clean",
            "Clean 808",
            "808",
            ("808", "clean", "round", "sub"),
            lambda: synth_bass808(drive=0.1, decay=1.8),
            36,
        ),
        DrumPresetMeta(
            "b-808-dirty",
            "Distorted 808",
            "808",
            ("808", "distorted", "gritty", "emo", "rage"),
            lambda: synth_bass808(drive=0.75, decay=1.9, punch=0.7),
            36,
        ),
        DrumPresetMeta(
            "b-808-long",
            "Long 808",
            "808",
            ("808", "long", "sliding", "drill"),
            lambda: synth_bass808(decay=3.2, drive=0.3),
            36,
        ),
        DrumPresetMeta(
            "b-808-punchy",
            "Punchy 808",
            "808",
            ("808", "short", "punchy", "bouncy"),
            lambda: synth_bass808(decay=0.9, punch=1.0, click=0.6, drive=0.4),
            36,
        ),
        DrumPresetMeta(
            "b-snare-trap", "Trap Snare", "snare", ("trap", "crisp"), synth_snare
        ),
        DrumPresetMeta(
            "b-snare-crack",
            "Crack Snare",
            "snare",
            ("drill", "bright", "short", "snappy"),
            lambda: synth_snare(
                tone=230, noise_decay=0.12, brightness=0.95, snap=1.0, drive=0.3
            ),
        ),
        DrumPresetMeta(
            "b-snare-dusty",
            "Dusty Snare",
            "snare",
            ("boom bap", "lofi", "dark"),
            lambda: synth_snare(
                tone=170, noise_decay=0.22, brightness=0.2, snap=0.3, drive=0.4
            ),
        ),
        DrumPresetMeta(
            "b-snare-fat",
            "Fat Snare",
            "snare",
            ("emo", "big", "roomy", "pop punk"),
            lambda: synth_snare(
                tone=160, body_decay=0.16, noise_decay=0.32, brightness=0.5, snap=0.5
            ),
        ),
        DrumPresetMeta(
            "b-snare-hardcore",
            "Hardcore Hybrid Snare",
            "snare",
            ("hardcore", "rave", "rolls", "tight"),
            lambda: synth_snare(
                tone=215,
                body_decay=0.065,
                noise_decay=0.14,
                brightness=0.92,
                snap=0.95,
                drive=0.25,
            ),
        ),
        DrumPresetMeta(
            "b-clap-wide", "Wide Clap", "clap", ("trap", "clap", "layer"), synth_clap
        ),
        DrumPresetMeta(
            "b-clap-tight",
            "Tight Clap",
            "clap",
            ("short", "snappy"),
            lambda: synth_clap(decay=0.12, spread=0.008, brightness=0.8),
        ),
        DrumPresetMeta(
            "b-clap-big",
            "Big Clap",
            "clap",
            ("reverb", "big", "house"),
            lambda: synth_clap(decay=0.45, spread=0.014, brightness=0.4),
        ),
        DrumPresetMeta(
            "b-hat-tight", "Tight Hat", "hat", ("trap", "closed", "rolls"), synth_hat
        ),
        DrumPresetMeta(
            "b-hat-crisp",
            "Crisp Hat",
            "hat",
            ("bright", "closed"),
            lambda: synth_hat(decay=0.03, brightness=1.0, metal=0.8),
        ),
        DrumPresetMeta(
            "b-hat-dusty",
            "Dusty Hat",
            "hat",
            ("boom bap", "lofi", "dark", "closed"),
            lambda: synth_hat(decay=0.06, brightness=0.2, metal=0.3),
        ),
        DrumPresetMeta(
            "b-openhat",
            "Open Hat",
            "openhat",
            ("open", "trap"),
            lambda: synth_hat(decay=0.32, brightness=0.7),
        ),
        DrumPresetMeta(
            "b-openhat-long",
            "Long Open Hat",
            "openhat",
            ("open", "long", "washy"),
            lambda: synth_hat(decay=0.7, brightness=0.5),
        ),
        DrumPresetMeta(
            "b-openhat-rave",
            "Rave Open Hat",
            "openhat",
            ("open", "rave", "hardcore", "offbeat"),
            lambda: synth_hat(decay=0.17, brightness=0.92, metal=0.75),
        ),
        DrumPresetMeta(
            "b-crash", "Crash", "crash", ("cymbal", "transition"), synth_cymbal
        ),
        DrumPresetMeta(
            "b-ride",
            "Ride",
            "crash",
            ("cymbal", "ride", "house"),
            lambda: synth_cymbal(decay=2.4, brightness=0.9),
        ),
        DrumPresetMeta(
            "b-perc-rim",
            "Rimshot",
            "perc",
            ("rim", "click", "trap"),
            lambda: synth_tonal_perc(freq=1700, decay=0.035, noise=0.6, bend=1.2),
        ),
        DrumPresetMeta(
            "b-perc-conga",
            "Conga",
            "perc",
            ("conga", "afro", "house"),
            lambda: synth_tonal_perc(freq=330, decay=0.18, noise=0.1),
        ),
        DrumPresetMeta(
            "b-perc-tom",
            "Low Tom",
            "perc",
            ("tom", "fill"),
            lambda: synth_tonal_perc(freq=140, decay=0.32, noise=0.15, bend=2.0),
        ),
        DrumPresetMeta(
            "b-perc-wood",
            "Woodblock",
            "perc",
            ("wood", "plugg", "click"),
            lambda: synth_tonal_perc(freq=900, decay=0.05, noise=0.2, bend=1.1),
        ),
        DrumPresetMeta(
            "b-shaker", "Shaker", "perc", ("shaker", "groove"), synth_shaker
        ),
        DrumPresetMeta(
            "b-fx-riser",
            "Noise Riser",
            "fx",
            ("riser", "build", "transition"),
            synth_riser,
        ),
        DrumPresetMeta(
            "b-fx-downlifter",
            "Downlifter",
            "fx",
            ("downlifter", "transition", "drop"),
            synth_downlifter,
        ),
        DrumPresetMeta(
            "b-fx-impact", "Sub Impact", "fx", ("impact", "boom", "drop"), synth_impact
        ),
        DrumPresetMeta(
            "b-tex-vinyl",
            "Vinyl Crackle",
            "texture",
            ("vinyl", "lofi", "dust", "loop", "emo"),
            synth_vinyl_crackle,
        ),
    )
}


def render_drum_preset(preset_id: str) -> AudioBuffer:
    """Render one of the 32 vibewhl built-in procedural presets."""
    if preset_id not in DRUM_PRESETS:
        raise KeyError(
            f"Unknown Vibe preset '{preset_id}'. Available: {', '.join(sorted(DRUM_PRESETS))}"
        )
    return DRUM_PRESETS[preset_id].factory()


# ------------------------------------------------------------------ Kicker & Sfxr


def render_kicker(
    *,
    start_freq_hz: Annotated[
        float, Param(min=0.0, unit="Hz", description="Initial pitch-sweep frequency")
    ] = 150.0,
    end_freq_hz: Annotated[
        float, Param(min=0.0, unit="Hz", description="Final body pitch frequency")
    ] = 40.0,
    decay_ms: Annotated[
        float,
        Param(min=50.0, unit="ms", description="Kick decay duration in milliseconds"),
    ] = 440.0,
    distortion: Annotated[
        float,
        Param(min=0.0, unit="ratio", description="Hyperbolic tangent drive amount"),
    ] = 0.2,
    gain: Annotated[
        float,
        Param(
            min=0.0, unit="gain", description="Linear output gain before normalization"
        ),
    ] = 1.0,
    env_slope: Annotated[
        float,
        Param(min=0.1, unit="exponent", description="Amplitude decay curve slope"),
    ] = 1.0,
    freq_slope: Annotated[
        float, Param(min=0.05, unit="exponent", description="Pitch sweep curve slope")
    ] = 1.0,
    click: Annotated[
        float, Param(min=0.0, unit="ratio", description="Initial transient click level")
    ] = 0.4,
    noise: Annotated[
        float, Param(min=0.0, unit="ratio", description="Layered noise burst level")
    ] = 0.0,
    seed: Annotated[
        int, Param(description="Deterministic RNG seed for noise layer")
    ] = 7,
) -> AudioBuffer:
    """Procedural pitch-swept kick drum synthesizer."""
    dur = max(0.05, decay_ms / 1000.0)
    n = round(dur * SAMPLE_RATE)
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    f_curve = end_freq_hz + (start_freq_hz - end_freq_hz) * np.power(
        1.0 - x, max(0.15, freq_slope * 3.0)
    )
    amp_env = np.power(1.0 - x, max(0.15, env_slope * 1.5))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SAMPLE_RATE
    sig = np.sin(phase) * amp_env

    if click > 0.0:
        c_n = min(n, round(0.006 * SAMPLE_RATE))
        sig[:c_n] += (
            np.sin(np.linspace(0.0, np.pi * 6.0, c_n))
            * np.linspace(1.0, 0.0, c_n)
            * click
            * 0.8
        )
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        sig += rng.uniform(-1.0, 1.0, size=n) * amp_env * noise * 0.35

    if distortion > 0.0:
        sig = np.tanh(sig * (1.0 + distortion * 8.0))
    return _normalize_mono(sig * gain)


def render_sfxr(
    preset: SfxrPreset = "laser",
    *,
    seed: Annotated[
        int, Param(description="Deterministic RNG seed for preset variation")
    ] = 42,
    duration_seconds: Annotated[
        float | None,
        Param(min=0.0, unit="s", description="Optional override duration in seconds"),
    ] = None,
) -> AudioBuffer:
    """Procedural retro 8-bit game SFX synthesizer."""
    rng = np.random.default_rng(seed)

    if preset == "pickup":
        dur = duration_seconds or 0.28
        n = round(dur * SAMPLE_RATE)
        f1 = float(rng.uniform(520.0, 880.0))
        f2 = f1 * float(rng.uniform(1.33, 1.5))
        split = n // 3
        freqs = np.concatenate([np.full(split, f1), np.full(n - split, f2)])
        sig = np.sign(np.sin(2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE)) * _exp_env(
            n, 0.002, dur
        )
    elif preset == "laser":
        dur = duration_seconds or 0.24
        n = round(dur * SAMPLE_RATE)
        f1 = float(rng.uniform(900.0, 1800.0))
        f2 = float(rng.uniform(120.0, 320.0))
        freqs = np.geomspace(f1, f2, n)
        ph = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
        sig = (2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0) * _exp_env(n, 0.001, dur)
    elif preset == "explosion":
        dur = duration_seconds or 0.65
        n = round(dur * SAMPLE_RATE)
        raw = rng.uniform(-1.0, 1.0, size=n)
        # Retro low-rate stepped noise
        step = int(rng.integers(8, 22))
        stepped = np.repeat(raw[::step], step)[:n]
        sig = _sosfilt(_biquad_sos("lowpass", 1800.0), stepped) * _exp_env(
            n, 0.002, dur
        )
    elif preset == "powerup":
        dur = duration_seconds or 0.42
        n = round(dur * SAMPLE_RATE)
        freqs = np.geomspace(260.0, 1320.0, n) * (
            1.0 + 0.06 * np.sin(2.0 * np.pi * 18.0 * np.arange(n) / SAMPLE_RATE)
        )
        sig = np.sign(np.sin(2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE)) * _exp_env(
            n, 0.005, dur
        )
    elif preset == "hit":
        dur = duration_seconds or 0.14
        n = round(dur * SAMPLE_RATE)
        freqs = np.geomspace(380.0, 75.0, n)
        sq = np.sign(np.sin(2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE))
        nz = rng.uniform(-1.0, 1.0, size=n) * 0.5
        sig = (sq + nz) * _exp_env(n, 0.001, dur)
    elif preset == "jump":
        dur = duration_seconds or 0.26
        n = round(dur * SAMPLE_RATE)
        freqs = np.geomspace(220.0, 660.0, n)
        sig = np.sign(np.sin(2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE)) * _exp_env(
            n, 0.002, dur
        )
    elif preset == "blip":
        dur = duration_seconds or 0.10
        n = round(dur * SAMPLE_RATE)
        f = float(rng.uniform(440.0, 980.0))
        sig = np.sign(np.sin(2.0 * np.pi * f * np.arange(n) / SAMPLE_RATE)) * _exp_env(
            n, 0.001, dur
        )
    else:
        raise ValueError(f"Unknown Sfxr preset '{preset}'.")

    return _normalize_mono(sig)


# ------------------------------------------------------------------ DrumKit Instrument


DEFAULT_DRUM_MAP: dict[int, str] = {
    35: "b-kick-boom",
    36: "b-kick-punchy",
    37: "b-perc-rim",
    38: "b-snare-trap",
    39: "b-clap-wide",
    40: "b-snare-crack",
    42: "b-hat-tight",
    45: "b-perc-tom",
    46: "b-openhat",
    47: "b-perc-conga",
    48: "b-perc-wood",
    49: "b-crash",
    51: "b-ride",
    70: "b-shaker",
}


@dataclass
class DrumMicBus:
    """Acoustic drum microphone bleed bus (e.g. overhead, room, snare-bottom) with delay and optional FX."""

    name: str
    delay_ms: float = 0.0
    gain_db: float = 0.0
    pan: float = 0.0
    fx: Any | None = None
    output_bus: str | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ParameterValidationError(
                "DrumMicBus.name must be non-empty",
                parameter="name",
                value=self.name,
            )
        self.delay_ms = max(0.0, float(self.delay_ms))
        self.gain_db = float(self.gain_db)
        self.pan = float(np.clip(self.pan, -1.0, 1.0))


@dataclass
class DrumPadLayer:
    """A single resolved static buffer or live per-hit generator layer with velocity bounds, crossfades, RR group, and per-layer controls."""

    buffer: AudioBuffer | None = None
    lovel: int = 0
    hivel: int = 127
    generator: Any | None = None
    source: str | None = None
    rr_group: str | int | None = None
    lo_vel_xfade: int = 0
    hi_vel_xfade: int = 0
    gain_db: float = 0.0
    pan: float = 0.0
    tune_semitones: float = 0.0
    start_offset_ms: float = 0.0
    mic_channel: str | None = None

    @property
    def is_live(self) -> bool:
        return self.generator is not None

    def velocity_xfade_gain(self, velocity: int) -> float:
        """Compute equal-power velocity crossfade gain in ``[0.0, 1.0]`` for ``velocity``."""
        gain = 1.0
        if self.lo_vel_xfade > 0 and velocity < self.lovel + self.lo_vel_xfade:
            t_lo = float(
                np.clip((velocity - self.lovel) / float(self.lo_vel_xfade), 0.0, 1.0)
            )
            gain *= math.sin(t_lo * (0.5 * math.pi))
        if self.hi_vel_xfade > 0 and velocity > self.hivel - self.hi_vel_xfade:
            t_hi = float(
                np.clip((self.hivel - velocity) / float(self.hi_vel_xfade), 0.0, 1.0)
            )
            gain *= math.sin(t_hi * (0.5 * math.pi))
        return gain

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if this pad layer's generator invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return object_uses_dawdreamer(self.generator, seen)


@dataclass
class DrumPad:
    """Configured drum pad supporting static or live layers, stacking, velocity crossfades, mic bleed, envelopes, filter, mute/solo, sends, FX, and output_bus."""

    layers: list[DrumPadLayer]
    gain_db: float = 0.0
    pan: float = 0.0
    tune_semitones: float = 0.0
    fx: Any | None = None
    output_bus: str | None = None
    sends: dict[str, float] = field(default_factory=dict)
    mute: bool = False
    solo: bool = False
    attack_ms: float = 0.0
    decay_ms: float | None = None
    pitch_env_semitones: float = 0.0
    pitch_env_ms: float = 25.0
    filter_cutoff_hz: float | None = None
    filter_q: float = 0.707
    filter_mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass"
    vel_to_pitch_st: float = 0.0
    vel_to_filter_hz: float = 0.0
    vel_to_decay: float = 0.0
    vel_to_gain_db: float = 0.0
    name: str | None = None
    layer_mode: Literal["round_robin", "stack"] = "round_robin"
    rr_mode: Literal["cycle", "random", "random_no_repeat"] = "cycle"
    rr_seed: int = 0
    mic_bleed: dict[str, float] = field(default_factory=dict)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if this pad's FX or any layer generator invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        if object_uses_dawdreamer(self.fx, seen):
            return True
        return any(layer.uses_dawdreamer(seen) for layer in self.layers)

    @property
    def primary_buffer(self) -> AudioBuffer:
        first = self.layers[0]
        if first.buffer is not None:
            return first.buffer
        if first.generator is not None:
            preview_note = NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100
            )
            buf, _ = _render_live_pad_hit(
                first.generator, preview_note, Timeline(), self
            )
            return buf
        return AudioBuffer.silence(0)


PadLayerSource = str | Path | AudioBuffer | Any
PadSource = (
    str
    | Path
    | AudioBuffer
    | DrumPad
    | Any
    | Sequence[PadLayerSource | tuple[int, int, PadLayerSource]]
)

DEFAULT_CHOKE_GROUPS: dict[int, tuple[int, ...]] = {
    42: (46,),  # Closed hi-hat chokes open hi-hat
    44: (46,),  # Pedal hi-hat chokes open hi-hat
}


def _is_live_pad_source(source: Any) -> bool:
    """Return True if `source` is an instrument (has `.render`) or a callable generator."""
    if isinstance(source, (str, bytes, Path, AudioBuffer, DrumPad, list, tuple)):
        return False
    return callable(getattr(source, "render", None)) or callable(source)


def _render_live_pad_hit(
    generator: Any,
    note: NoteEvent,
    tl: Timeline,
    pad_cfg: DrumPad,
) -> tuple[AudioBuffer, bool]:
    """Render a single hit from a live instrument or callable pad generator.

    Returns ``(processed_audio_buffer, handles_velocity)``.
    """
    render_fn = getattr(generator, "render", None)
    handles_velocity = False
    if callable(render_fn):
        hit_note = NoteEvent(
            pitch=int(note.pitch),
            start_beat=0.0,
            duration_beats=max(0.05, float(note.duration_beats)),
            velocity=int(np.clip(note.velocity, 1, 127)),
            channel=int(note.channel),
            pan=0.0,
            fine_pitch_cents=float(note.fine_pitch_cents),
        )
        params = inspect.signature(render_fn).parameters
        accepts_any = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if "timeline" in params or accepts_any:
            kwargs["timeline"] = tl
        buf = render_fn([hit_note], **kwargs)
        handles_velocity = True
    elif callable(generator):
        sig = inspect.signature(generator)
        params = sig.parameters
        pos_params = [
            p
            for p in params.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        req_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
        if "note" in params and "timeline" in params:
            buf = generator(note=note, timeline=tl)
            handles_velocity = True
        elif "note" in params:
            buf = generator(note=note)
            handles_velocity = True
        elif "velocity" in params:
            buf = generator(velocity=int(np.clip(note.velocity, 1, 127)))
            handles_velocity = True
        elif "vel" in params:
            buf = generator(vel=int(np.clip(note.velocity, 1, 127)))
            handles_velocity = True
        elif len(req_pos) >= 2:
            buf = generator(note, tl)
            handles_velocity = True
        elif len(req_pos) == 1:
            buf = generator(int(np.clip(note.velocity, 1, 127)))
            handles_velocity = True
        else:
            buf = generator()
            handles_velocity = False
    else:
        raise TypeError(f"Unsupported live pad generator: {type(generator).__name__}")

    if not isinstance(buf, AudioBuffer):
        raise TypeError(
            f"Live pad generator must return AudioBuffer, got {type(buf).__name__}"
        )

    proc = _process_pad_buffer(
        buf,
        gain_db=pad_cfg.gain_db,
        pan=pad_cfg.pan,
        tune_semitones=pad_cfg.tune_semitones,
        fx=pad_cfg.fx,
    )
    return proc, handles_velocity


def _resolve_pad_buffer(
    source: str | Path | AudioBuffer,
    *,
    allow_filesystem: bool = True,
) -> AudioBuffer:
    if isinstance(source, AudioBuffer):
        return source
    if allow_filesystem:
        from vibewhl.core._asset_resolver import looks_like_filesystem_path
        from vibewhl.core._hooks import get_asset_resolver_handlers
        from vibewhl.core.errors import AssetNotFoundError

        resolve_asset, _, is_audit = get_asset_resolver_handlers()
        resolved = resolve_asset(
            source,
            asset_type="drums",
            source_surface="DrumKit",
            must_exist=False,
        )
        if resolved is not None and resolved.is_file():
            return AudioBuffer.load_wav(resolved)
        if is_audit() and looks_like_filesystem_path(source):
            return AudioBuffer.silence(256)
    key = str(source)
    if key in DRUM_PRESETS:
        return render_drum_preset(key)
    from vibewhl.instruments.sample_library import load_sample

    try:
        return load_sample(key)
    except (KeyError, LookupError, FileNotFoundError, ValueError):
        if allow_filesystem:
            from vibewhl.core._asset_resolver import looks_like_filesystem_path
            from vibewhl.core.errors import AssetNotFoundError

            if looks_like_filesystem_path(source):
                raise AssetNotFoundError(
                    f"DrumKit pad asset file not found: '{source}'",
                    path=str(source),
                    hint=(
                        "Check the file path, set VIBEWHL_ASSET_DIRS, or run "
                        "`vibewhl relink` to locate moved assets."
                    ),
                    location="DrumKit",
                ) from None
        raise


def _process_pad_buffer(
    buf: AudioBuffer,
    *,
    gain_db: float = 0.0,
    pan: float = 0.0,
    tune_semitones: float = 0.0,
    fx: Any | None = None,
) -> AudioBuffer:
    out = buf
    if abs(tune_semitones) > 1e-4:
        ratio = 2.0 ** (float(tune_semitones) / 12.0)
        src_rate = float(SAMPLE_RATE) * ratio
        if src_rate < 1.0:
            raise ValueError(
                f"Unsupported tune_semitones={tune_semitones}: computed source rate {src_rate} Hz < 1 Hz."
            )
        shifted = soxr.resample(
            out.to_frames_channels(), src_rate, float(SAMPLE_RATE), quality="VHQ"
        ).astype(np.float32)
        out = AudioBuffer.from_frames_channels(shifted)
    if fx is not None:
        out = fx.process(out)
    data = out.data.copy()
    if abs(gain_db) > 1e-4:
        data *= float(10.0 ** (float(gain_db) / 20.0))
    if abs(pan) > 1e-3:
        p_norm = float(np.clip(pan, -1.0, 1.0))
        angle = (p_norm + 1.0) * (np.pi / 4.0)
        data[0] *= float(np.cos(angle))
        data[1] *= float(np.sin(angle))
    return AudioBuffer(data)


class DrumKit(ExpressiveInstrumentMixin):
    """Multi-pad drum kit instrument with choke groups, per-pad FX/tuning/pan/gain, velocity layers, round-robin, live pads, and multi-out stems."""

    def __init__(
        self,
        pads: dict[int, PadSource] | None = None,
        *,
        choke_groups: Mapping[int, Sequence[int]] | None = None,
        choke_fade_ms: Annotated[
            float,
            Param(min=0.5, unit="ms", description="Choke group fade-out duration"),
        ] = 4.0,
        mic_buses: Mapping[str, DrumMicBus] | Sequence[DrumMicBus] | None = None,
    ) -> None:
        self._pad_configs: dict[int, DrumPad] = {}
        self._lazy_default_pads: dict[int, str] = {}
        self.choke_groups: dict[int, list[int]] = (
            {int(k): [int(t) for t in v] for k, v in choke_groups.items()}
            if choke_groups is not None
            else {int(k): list(v) for k, v in DEFAULT_CHOKE_GROUPS.items()}
        )
        self.choke_fade_ms: float = max(0.5, float(choke_fade_ms))
        self.mic_buses: dict[str, DrumMicBus] = {}
        if mic_buses is not None:
            if isinstance(mic_buses, Mapping):
                for mname, mbus in mic_buses.items():
                    self.mic_buses[str(mname)] = mbus
            else:
                for mbus in mic_buses:
                    self.mic_buses[mbus.name] = mbus
        if pads is None:
            self._lazy_default_pads = dict(DEFAULT_DRUM_MAP)
        else:
            for midi_note, source in pads.items():
                self.set_pad(midi_note, source)

    def add_mic_bus(self, bus: DrumMicBus) -> DrumKit:
        """Register or replace a :class:`DrumMicBus` for acoustic drum bleed routing."""
        self.mic_buses[bus.name] = bus
        return self

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for DrumKit without materializing lazy pads."""
        pads_info: dict[str, dict[str, Any]] = {}
        for note_id in sorted(set(self._pad_configs) | set(self._lazy_default_pads)):
            if note_id in self._pad_configs:
                cfg = self._pad_configs[note_id]
                layers = cfg.layers or []
                vel_ranges = {(int(ly.lovel), int(ly.hivel)) for ly in layers}
                rr_groups = {ly.rr_group for ly in layers if ly.rr_group is not None}
                if rr_groups:
                    rr_count = max(
                        sum(1 for ly in layers if ly.rr_group == g) for g in rr_groups
                    )
                elif len(layers) > 1 and len(vel_ranges) < len(layers):
                    rr_count = len(layers) - len(vel_ranges) + 1
                else:
                    rr_count = (
                        len(layers)
                        if len(layers) > 1 and len(vel_ranges) == 1
                        else (1 if layers else 0)
                    )
                pads_info[str(note_id)] = {
                    "materialized": True,
                    "name": getattr(cfg, "name", None),
                    "gain_db": float(getattr(cfg, "gain_db", 0.0)),
                    "pan": float(getattr(cfg, "pan", 0.0)),
                    "tune_semitones": float(getattr(cfg, "tune_semitones", 0.0)),
                    "has_fx": getattr(cfg, "fx", None) is not None,
                    "output_bus": getattr(cfg, "output_bus", None),
                    "sends": {
                        str(k): float(v)
                        for k, v in sorted((getattr(cfg, "sends", None) or {}).items())
                    },
                    "layer_count": len(layers),
                    "layer_mode": str(getattr(cfg, "layer_mode", "round_robin")),
                    "rr_mode": str(getattr(cfg, "rr_mode", "cycle")),
                    "velocity_layers": len(vel_ranges),
                    "round_robin_count": int(rr_count),
                    "mic_bleed": {
                        str(k): float(v)
                        for k, v in sorted(
                            (getattr(cfg, "mic_bleed", None) or {}).items()
                        )
                    },
                }
            else:
                pads_info[str(note_id)] = {
                    "materialized": False,
                    "default_source": str(self._lazy_default_pads[note_id]),
                }
        return {
            "pad_count": len(pads_info),
            "materialized_pad_count": len(self._pad_configs),
            "lazy_pad_count": len(self._lazy_default_pads),
            "choke_fade_ms": float(self.choke_fade_ms),
            "choke_groups": {
                str(k): [int(t) for t in v]
                for k, v in sorted(self.choke_groups.items())
            },
            "mic_buses": {
                mname: {
                    "delay_ms": float(mb.delay_ms),
                    "gain_db": float(mb.gain_db),
                    "pan": float(mb.pan),
                    "has_fx": mb.fx is not None,
                    "output_bus": mb.output_bus,
                }
                for mname, mb in sorted(self.mic_buses.items())
            },
            "pads": pads_info,
        }

    @property
    def pad_names(self) -> dict[int, str]:
        """Mapping of MIDI note number to optional human-readable pad name."""
        return {
            note_id: cfg.name
            for note_id, cfg in sorted(self._pad_configs.items())
            if cfg.name is not None
        }

    @classmethod
    def from_audio_slices(
        cls,
        slices: Sequence[AudioBuffer],
        *,
        start_note: int = 36,
        midi_notes: Sequence[int] | None = None,
        mapping: Literal["chromatic", "gm"] = "chromatic",
        pad_names: Sequence[str] | None = None,
        gain_db: float | Sequence[float] | Mapping[int, float] = 0.0,
        pan: float | Sequence[float] | Mapping[int, float] = 0.0,
        tune_semitones: float | Sequence[float] | Mapping[int, float] = 0.0,
        vel_to_gain_db: float = 0.0,
        choke_groups: Mapping[int, Sequence[int]] | None = None,
        exclusive: bool = False,
        choke_fade_ms: float = 4.0,
        skip_empty: bool = True,
    ) -> DrumKit:
        """Build a :class:`DrumKit` from an ordered sequence of audio slices.

        Parameters
        ----------
        slices:
            Audio slices to map onto drum pads. Empty (zero-sample) slices are
            skipped cleanly when ``skip_empty=True`` (the default).
        start_note:
            Starting MIDI note for ``mapping="chromatic"`` (default ``36`` / C1).
        midi_notes:
            Optional explicit MIDI note numbers (one per slice). Overrides
            ``start_note`` and ``mapping``.
        mapping:
            ``"chromatic"`` (default, starting at ``start_note``) or ``"gm"``
            (standard General MIDI percussion layout starting at 36, 38, 42, ...).
        pad_names:
            Optional human-readable names for each pad (defaults to ``"slice_00"``, ...).
        gain_db, pan, tune_semitones:
            Scalar, per-slice sequence, or ``{slice_index: value}`` mapping.
        vel_to_gain_db:
            Optional velocity-to-gain sensitivity in dB applied to every pad.
        choke_groups:
            Optional explicit choke group mapping ``{trigger_note: [target_notes]}``.
        exclusive:
            If True, every created pad chokes all other pads in the kit.
        choke_fade_ms:
            Choke fade-out duration in milliseconds.
        skip_empty:
            When True (default), skip slices with zero samples instead of adding
            silent pads.
        """
        if mapping not in ("chromatic", "gm"):
            raise ParameterValidationError(
                f"DrumKit.from_audio_slices mapping must be 'chromatic' or 'gm', got {mapping!r}",
                parameter="mapping",
                value=mapping,
            )
        base_note = int(start_note)
        if not (0 <= base_note <= 127):
            raise ParameterValidationError(
                f"DrumKit.from_audio_slices start_note must be in 0..127, got {start_note}",
                parameter="start_note",
                value=start_note,
                valid_range="0..127",
            )

        gm_order: tuple[int, ...] = (
            36,
            38,
            42,
            46,
            39,
            37,
            41,
            45,
            48,
            49,
            51,
            43,
            47,
            50,
            52,
            55,
        )

        def _pick_float(
            spec: float | Sequence[float] | Mapping[int, float],
            idx: int,
            default: float,
        ) -> float:
            if isinstance(spec, Mapping):
                return float(spec.get(idx, default))
            if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
                return float(spec[idx]) if idx < len(spec) else default
            return float(spec)

        def _note_for_index(idx: int) -> int:
            if midi_notes is not None:
                if idx >= len(midi_notes):
                    raise ParameterValidationError(
                        f"midi_notes has {len(midi_notes)} entries, fewer than slice index {idx}",
                        parameter="midi_notes",
                        value=len(midi_notes),
                    )
                note_val = int(midi_notes[idx])
            elif mapping == "gm":
                if idx < len(gm_order):
                    note_val = gm_order[idx]
                else:
                    note_val = 56 + (idx - len(gm_order))
            else:
                note_val = base_note + idx
            if not (0 <= note_val <= 127):
                raise ParameterValidationError(
                    f"Mapped MIDI note {note_val} for slice {idx} is out of range 0..127",
                    parameter="start_note",
                    value=note_val,
                    valid_range="0..127",
                )
            return note_val

        kit = cls(
            pads={},
            choke_groups={} if choke_groups is None else choke_groups,
            choke_fade_ms=choke_fade_ms,
        )
        assigned_notes: list[int] = []
        for idx, sl in enumerate(slices):
            if not isinstance(sl, AudioBuffer):
                raise ParameterValidationError(
                    f"Slice {idx} must be an AudioBuffer, got {type(sl).__name__}",
                    parameter="slices",
                )
            if skip_empty and sl.num_samples == 0:
                continue
            note_id = _note_for_index(idx)
            g_db = _pick_float(gain_db, idx, 0.0)
            p_val = float(np.clip(_pick_float(pan, idx, 0.0), -1.0, 1.0))
            t_st = _pick_float(tune_semitones, idx, 0.0)
            pad_name = (
                str(pad_names[idx])
                if pad_names is not None and idx < len(pad_names)
                else f"slice_{idx:02d}"
            )
            proc = (
                _process_pad_buffer(
                    sl,
                    gain_db=g_db,
                    pan=p_val,
                    tune_semitones=t_st,
                )
                if sl.num_samples > 0
                else AudioBuffer.silence(0)
            )
            kit.set_pad(
                note_id,
                DrumPad(
                    layers=[DrumPadLayer(buffer=proc, lovel=0, hivel=127)],
                    gain_db=g_db,
                    pan=p_val,
                    tune_semitones=t_st,
                    vel_to_gain_db=float(vel_to_gain_db),
                    name=pad_name,
                ),
            )
            assigned_notes.append(note_id)

        if exclusive and len(assigned_notes) > 1:
            for note_id in assigned_notes:
                others = [n for n in assigned_notes if n != note_id]
                existing = kit.choke_groups.get(note_id, [])
                merged = list(dict.fromkeys([*existing, *others]))
                kit.choke_groups[note_id] = merged

        return kit

    def _get_pad_config(self, note_id: int) -> DrumPad | None:
        cfg = self._pad_configs.get(note_id)
        if cfg is None and note_id in self._lazy_default_pads:
            source = self._lazy_default_pads.pop(note_id)
            self.set_pad(note_id, source)
            cfg = self._pad_configs.get(note_id)
        return cfg

    def _materialize_all_pads(self) -> None:
        for note_id in list(self._lazy_default_pads):
            self._get_pad_config(note_id)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any configured drum pad or layer invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        if object_uses_dawdreamer(getattr(self, "fx", None), seen):
            return True
        return any(pad.uses_dawdreamer(seen) for pad in self._pad_configs.values())

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "pitch_semitones": ParameterSpec(
                "pitch_semitones",
                0.0,
                min_value=-24.0,
                max_value=24.0,
                unit="semitones",
            ),
            "choke_fade_ms": ParameterSpec(
                "choke_fade_ms", 4.0, min_value=0.5, max_value=None, unit="ms"
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        specs = self.default_parameter_specs()
        specs["choke_fade_ms"] = ParameterSpec(
            "choke_fade_ms",
            self.choke_fade_ms,
            min_value=0.5,
            max_value=None,
            unit="ms",
        )
        return specs

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this DrumKit to a lossless ``Preset`` preserving pads, velocity layers, and choke groups."""
        from vibewhl.core.presets import Preset, preset_from_instrument
        from vibewhl.fx.presets import fx_chain_to_specs
        from vibewhl.instruments.protocol import InstrumentProtocol

        simple_pads: dict[int, str] = {}
        pad_configs_data: dict[str, dict[str, Any]] = {}
        for note_id in sorted(set(self._pad_configs) | set(self._lazy_default_pads)):
            if note_id not in self._pad_configs:
                source = str(self._lazy_default_pads[note_id])
                simple_pads[int(note_id)] = source
                pad_configs_data[str(note_id)] = {
                    "gain_db": 0.0,
                    "pan": 0.0,
                    "tune_semitones": 0.0,
                    "mute": False,
                    "solo": False,
                    "attack_ms": 0.0,
                    "decay_ms": None,
                    "pitch_env_semitones": 0.0,
                    "pitch_env_ms": 25.0,
                    "filter_cutoff_hz": None,
                    "filter_q": 0.707,
                    "filter_mode": "lowpass",
                    "layers": [
                        {
                            "source": source,
                            "lovel": 0,
                            "hivel": 127,
                        }
                    ],
                }
                continue
            cfg = self._pad_configs[note_id]
            layers_data: list[dict[str, Any]] = []
            for layer in cfg.layers:
                if layer.source is not None:
                    layers_data.append(
                        {
                            "source": layer.source,
                            "lovel": int(layer.lovel),
                            "hivel": int(layer.hivel),
                        }
                    )
                elif layer.generator is not None and isinstance(
                    layer.generator, InstrumentProtocol
                ):
                    inst_preset = preset_from_instrument(
                        layer.generator, name=f"pad_{note_id}"
                    )
                    layers_data.append(
                        {
                            "instrument": inst_preset.model_dump(mode="json"),
                            "lovel": int(layer.lovel),
                            "hivel": int(layer.hivel),
                        }
                    )
                else:
                    raise ValueError(
                        f"Cannot serialize DrumKit pad {note_id}: arbitrary Python callables "
                        "or raw in-memory AudioBuffers without a source ID/path are not serializable."
                    )
            if layers_data and "source" in layers_data[0]:
                simple_pads[int(note_id)] = layers_data[0]["source"]
            fx_stages: list[dict[str, Any]] = []
            if cfg.fx is not None and hasattr(cfg.fx, "_stages"):
                specs = fx_chain_to_specs(cfg.fx)
                fx_stages = [s.model_dump(exclude_none=True) for s in specs]
            pad_entry: dict[str, Any] = {
                "gain_db": float(cfg.gain_db),
                "pan": float(cfg.pan),
                "tune_semitones": float(cfg.tune_semitones),
                "mute": bool(cfg.mute),
                "solo": bool(cfg.solo),
                "attack_ms": float(cfg.attack_ms),
                "decay_ms": float(cfg.decay_ms) if cfg.decay_ms is not None else None,
                "pitch_env_semitones": float(cfg.pitch_env_semitones),
                "pitch_env_ms": float(cfg.pitch_env_ms),
                "filter_cutoff_hz": (
                    float(cfg.filter_cutoff_hz)
                    if cfg.filter_cutoff_hz is not None
                    else None
                ),
                "filter_q": float(cfg.filter_q),
                "filter_mode": str(cfg.filter_mode),
                "layers": layers_data,
            }
            if cfg.output_bus is not None:
                pad_entry["output_bus"] = str(cfg.output_bus)
            if cfg.sends:
                pad_entry["sends"] = {str(k): float(v) for k, v in cfg.sends.items()}
            if fx_stages:
                pad_entry["fx"] = fx_stages
            pad_configs_data[str(note_id)] = pad_entry

        return Preset(
            name=name or "drum_kit",
            kind="drum_kit",
            tags=list(tags or []),
            pads=simple_pads,
            params={
                "choke_groups": {
                    str(k): [int(t) for t in v]
                    for k, v in sorted(self.choke_groups.items())
                },
                "choke_fade_ms": float(self.choke_fade_ms),
                "pad_configs": pad_configs_data,
            },
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
    ) -> DrumKit:
        """Reconstruct a ``DrumKit`` from a ``Preset`` preserving pad configs, velocity layers, and choke groups."""
        from vibewhl.core._hooks import get_build_instrument_from_preset_handler
        from vibewhl.core.presets import FXStageSpec, Preset
        from vibewhl.fx.presets import build_fx_chain_from_preset
        from vibewhl.instruments._preset_validation import (
            _validate_preset_paths,
            _validate_preset_source,
        )

        build_instrument_from_preset = get_build_instrument_from_preset_handler()

        _validate_preset_paths(
            preset,
            allow_external_paths=allow_external_paths,
            allowed_root=allowed_root,
        )

        raw_chokes = preset.params.get("choke_groups")
        choke_groups: dict[int, list[int]] | None = None
        if isinstance(raw_chokes, Mapping):
            choke_groups = {int(k): [int(t) for t in v] for k, v in raw_chokes.items()}
        choke_fade_ms = float(preset.params.get("choke_fade_ms", 4.0))
        pad_configs_data = preset.params.get("pad_configs")

        if isinstance(pad_configs_data, Mapping) and pad_configs_data:
            kit = cls(pads={}, choke_groups=choke_groups, choke_fade_ms=choke_fade_ms)
            for note_key, cfg in pad_configs_data.items():
                note_id = int(note_key)
                layers_raw = cfg.get("layers") or []
                fx_chain = None
                fx_stages = cfg.get("fx")
                if fx_stages:
                    stage_specs = [FXStageSpec.model_validate(st) for st in fx_stages]
                    fx_chain = build_fx_chain_from_preset(
                        Preset(
                            name=f"{preset.name}:pad_{note_id}",
                            kind="fx_chain",
                            effects=stage_specs,
                        )
                    )
                gain_db = float(cfg.get("gain_db", 0.0))
                pan = float(cfg.get("pan", 0.0))
                tune_semitones = float(cfg.get("tune_semitones", 0.0))
                output_bus = cfg.get("output_bus")
                raw_sends = cfg.get("sends")
                sends = (
                    {str(k): float(v) for k, v in raw_sends.items()}
                    if isinstance(raw_sends, Mapping)
                    else {}
                )
                mute = bool(cfg.get("mute", False))
                solo = bool(cfg.get("solo", False))
                attack_ms = float(cfg.get("attack_ms", 0.0))
                decay_ms = (
                    float(cfg["decay_ms"]) if cfg.get("decay_ms") is not None else None
                )
                pitch_env_semitones = float(cfg.get("pitch_env_semitones", 0.0))
                pitch_env_ms = float(cfg.get("pitch_env_ms", 25.0))
                filter_cutoff_hz = (
                    float(cfg["filter_cutoff_hz"])
                    if cfg.get("filter_cutoff_hz") is not None
                    else None
                )
                filter_q = float(cfg.get("filter_q", 0.707))
                raw_fmode = str(cfg.get("filter_mode", "lowpass")).strip().lower()
                filter_mode: Literal["lowpass", "highpass", "bandpass"]
                if raw_fmode == "highpass":
                    filter_mode = "highpass"
                elif raw_fmode == "bandpass":
                    filter_mode = "bandpass"
                else:
                    filter_mode = "lowpass"
                pad_layers: list[DrumPadLayer] = []
                for idx, ly in enumerate(layers_raw):
                    if "instrument" in ly and ly["instrument"] is not None:
                        child_preset = Preset.model_validate(ly["instrument"])
                        child_inst = build_instrument_from_preset(
                            child_preset,
                            allow_external_paths=allow_external_paths,
                            allowed_root=allowed_root,
                        )
                        pad_layers.append(
                            DrumPadLayer(
                                buffer=None,
                                lovel=int(ly.get("lovel", 0)),
                                hivel=int(ly.get("hivel", 127)),
                                generator=child_inst,
                            )
                        )
                        continue
                    validated_src, is_bundled = _validate_preset_source(
                        str(ly["source"]),
                        kind=preset.kind,
                        preset_name=preset.name,
                        field_name=f"params.pad_configs[{note_key}].layers[{idx}].source",
                        allow_external_paths=allow_external_paths,
                        allowed_root=allowed_root,
                    )
                    raw_buf = _resolve_pad_buffer(
                        validated_src,
                        allow_filesystem=not is_bundled,
                    )
                    proc = _process_pad_buffer(
                        raw_buf,
                        gain_db=gain_db,
                        pan=pan,
                        tune_semitones=tune_semitones,
                        fx=fx_chain,
                    )
                    pad_layers.append(
                        DrumPadLayer(
                            buffer=proc,
                            lovel=int(ly.get("lovel", 0)),
                            hivel=int(ly.get("hivel", 127)),
                            source=validated_src,
                        )
                    )
                kit.set_pad(
                    note_id,
                    DrumPad(
                        layers=pad_layers,
                        gain_db=gain_db,
                        pan=pan,
                        tune_semitones=tune_semitones,
                        fx=fx_chain,
                        output_bus=str(output_bus) if output_bus is not None else None,
                        sends=sends,
                        mute=mute,
                        solo=solo,
                        attack_ms=attack_ms,
                        decay_ms=decay_ms,
                        pitch_env_semitones=pitch_env_semitones,
                        pitch_env_ms=pitch_env_ms,
                        filter_cutoff_hz=filter_cutoff_hz,
                        filter_q=filter_q,
                        filter_mode=filter_mode,
                    ),
                )
            return kit

        # Legacy DrumKit preset with plain `pads: dict[int, str]`
        if preset.pads:
            kit = cls(pads={}, choke_groups=choke_groups, choke_fade_ms=choke_fade_ms)
            for note_id, src in preset.pads.items():
                validated_src, is_bundled = _validate_preset_source(
                    str(src),
                    kind=preset.kind,
                    preset_name=preset.name,
                    field_name=f"pads[{note_id}]",
                    allow_external_paths=allow_external_paths,
                    allowed_root=allowed_root,
                )
                raw_buf = _resolve_pad_buffer(
                    validated_src,
                    allow_filesystem=not is_bundled,
                )
                proc = _process_pad_buffer(raw_buf)
                kit.set_pad(
                    int(note_id),
                    DrumPad(
                        layers=[
                            DrumPadLayer(
                                buffer=proc, lovel=0, hivel=127, source=validated_src
                            )
                        ],
                    ),
                )
            return kit

        return cls(
            None,
            choke_groups=choke_groups,
            choke_fade_ms=choke_fade_ms,
        )

    def set_choke_group(
        self, trigger_note: int, target_notes: Sequence[int]
    ) -> DrumKit:
        """Configure `trigger_note` to cleanly choke `target_notes` on hit."""
        self.choke_groups[int(trigger_note)] = [int(n) for n in target_notes]
        return self

    def set_pad_bus(self, midi_note: int, output_bus: str | None) -> DrumKit:
        """Assign or clear the multi-out `output_bus` tag for an existing pad."""
        note_id = int(midi_note)
        cfg = self._get_pad_config(note_id)
        if cfg is None:
            raise KeyError(f"No pad configured for MIDI note {note_id}.")
        cfg.output_bus = str(output_bus) if output_bus is not None else None
        return self

    def set_pad(
        self,
        midi_note: int,
        source: PadSource,
        *,
        gain_db: float = 0.0,
        pan: float = 0.0,
        tune_semitones: float = 0.0,
        fx: Any | None = None,
        output_bus: str | None = None,
        sends: Mapping[str, float] | None = None,
        mute: bool = False,
        solo: bool = False,
        attack_ms: float = 0.0,
        decay_ms: float | None = None,
        pitch_env_semitones: float = 0.0,
        pitch_env_ms: float = 25.0,
        filter_cutoff_hz: float | None = None,
        filter_q: float = 0.707,
        filter_mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
    ) -> DrumKit:
        """Assign a static source, live instrument/callable, round-robin list, or velocity layers to a MIDI note.

        When ``source`` is a ``DrumPad``, its layer buffers are assumed to already have
        ``gain_db``, ``pan``, ``tune_semitones``, and ``fx`` applied (e.g. a pad retrieved
        from ``pad_configs``); passing non-default processing kwargs raises ``ValueError``.
        """
        note_id = int(midi_note)
        bus_tag = str(output_bus) if output_bus is not None else None
        sends_dict = (
            {str(k): float(v) for k, v in sends.items()} if sends is not None else None
        )

        if isinstance(source, DrumPad):
            if not source.layers:
                raise ValueError(
                    f"DrumPad for note {note_id} must have at least one layer."
                )
            if (
                abs(float(gain_db)) > 1e-9
                or abs(float(pan)) > 1e-9
                or abs(float(tune_semitones)) > 1e-9
                or fx is not None
            ):
                raise ValueError(
                    "Cannot pass gain_db, pan, tune_semitones, or fx when source is a pre-processed DrumPad."
                )
            pad_cfg = DrumPad(
                layers=[
                    DrumPadLayer(
                        buffer=layer.buffer,
                        lovel=layer.lovel,
                        hivel=layer.hivel,
                        generator=layer.generator,
                        source=layer.source,
                        rr_group=layer.rr_group,
                        lo_vel_xfade=layer.lo_vel_xfade,
                        hi_vel_xfade=layer.hi_vel_xfade,
                        gain_db=layer.gain_db,
                        pan=layer.pan,
                        tune_semitones=layer.tune_semitones,
                        start_offset_ms=layer.start_offset_ms,
                        mic_channel=layer.mic_channel,
                    )
                    for layer in source.layers
                ],
                gain_db=source.gain_db,
                pan=source.pan,
                tune_semitones=source.tune_semitones,
                fx=source.fx,
                output_bus=bus_tag if bus_tag is not None else source.output_bus,
                sends=sends_dict if sends_dict is not None else dict(source.sends),
                mute=bool(mute) or bool(source.mute),
                solo=bool(solo) or bool(source.solo),
                attack_ms=float(attack_ms)
                if attack_ms > 0.0
                else float(source.attack_ms),
                decay_ms=decay_ms if decay_ms is not None else source.decay_ms,
                pitch_env_semitones=(
                    float(pitch_env_semitones)
                    if abs(float(pitch_env_semitones)) > 1e-9
                    else float(source.pitch_env_semitones)
                ),
                pitch_env_ms=(
                    float(pitch_env_ms)
                    if abs(float(pitch_env_ms) - 25.0) > 1e-9
                    else float(source.pitch_env_ms)
                ),
                filter_cutoff_hz=(
                    filter_cutoff_hz
                    if filter_cutoff_hz is not None
                    else source.filter_cutoff_hz
                ),
                filter_q=(
                    float(filter_q)
                    if abs(float(filter_q) - 0.707) > 1e-9
                    else float(source.filter_q)
                ),
                filter_mode=(
                    filter_mode if filter_mode != "lowpass" else source.filter_mode
                ),
                vel_to_pitch_st=float(source.vel_to_pitch_st),
                vel_to_filter_hz=float(source.vel_to_filter_hz),
                vel_to_decay=float(source.vel_to_decay),
                vel_to_gain_db=float(source.vel_to_gain_db),
                name=source.name,
                layer_mode=source.layer_mode,
                rr_mode=source.rr_mode,
                rr_seed=int(source.rr_seed),
                mic_bleed=dict(source.mic_bleed),
            )
        elif isinstance(source, (list, tuple)) and not isinstance(source, (str, bytes)):
            if not source:
                raise ValueError(f"Pad layer list for note {note_id} cannot be empty.")
            layers: list[DrumPadLayer] = []
            for item in source:
                if isinstance(item, tuple) and len(item) == 3:
                    lovel, hivel, layer_src = item
                    if _is_live_pad_source(layer_src):
                        layers.append(
                            DrumPadLayer(
                                buffer=None,
                                lovel=int(lovel),
                                hivel=int(hivel),
                                generator=layer_src,
                            )
                        )
                    else:
                        raw = _resolve_pad_buffer(layer_src)
                        proc = _process_pad_buffer(
                            raw,
                            gain_db=gain_db,
                            pan=pan,
                            tune_semitones=tune_semitones,
                            fx=fx,
                        )
                        src_id = (
                            str(layer_src)
                            if isinstance(layer_src, (str, Path))
                            else None
                        )
                        layers.append(
                            DrumPadLayer(
                                buffer=proc,
                                lovel=int(lovel),
                                hivel=int(hivel),
                                source=src_id,
                            )
                        )
                else:
                    if _is_live_pad_source(item):
                        layers.append(
                            DrumPadLayer(
                                buffer=None, lovel=0, hivel=127, generator=item
                            )
                        )
                    else:
                        raw = _resolve_pad_buffer(item)
                        proc = _process_pad_buffer(
                            raw,
                            gain_db=gain_db,
                            pan=pan,
                            tune_semitones=tune_semitones,
                            fx=fx,
                        )
                        src_id = str(item) if isinstance(item, (str, Path)) else None
                        layers.append(
                            DrumPadLayer(buffer=proc, lovel=0, hivel=127, source=src_id)
                        )
            pad_cfg = DrumPad(
                layers=layers,
                gain_db=float(gain_db),
                pan=float(pan),
                tune_semitones=float(tune_semitones),
                fx=fx,
                output_bus=bus_tag,
                sends=sends_dict or {},
                mute=bool(mute),
                solo=bool(solo),
                attack_ms=float(attack_ms),
                decay_ms=float(decay_ms) if decay_ms is not None else None,
                pitch_env_semitones=float(pitch_env_semitones),
                pitch_env_ms=float(pitch_env_ms),
                filter_cutoff_hz=(
                    float(filter_cutoff_hz) if filter_cutoff_hz is not None else None
                ),
                filter_q=float(filter_q),
                filter_mode=filter_mode,
            )
        elif _is_live_pad_source(source):
            pad_cfg = DrumPad(
                layers=[
                    DrumPadLayer(buffer=None, lovel=0, hivel=127, generator=source)
                ],
                gain_db=float(gain_db),
                pan=float(pan),
                tune_semitones=float(tune_semitones),
                fx=fx,
                output_bus=bus_tag,
                sends=sends_dict or {},
                mute=bool(mute),
                solo=bool(solo),
                attack_ms=float(attack_ms),
                decay_ms=float(decay_ms) if decay_ms is not None else None,
                pitch_env_semitones=float(pitch_env_semitones),
                pitch_env_ms=float(pitch_env_ms),
                filter_cutoff_hz=(
                    float(filter_cutoff_hz) if filter_cutoff_hz is not None else None
                ),
                filter_q=float(filter_q),
                filter_mode=filter_mode,
            )
        else:
            assert isinstance(source, (str, Path, AudioBuffer))
            raw = _resolve_pad_buffer(source)
            proc = _process_pad_buffer(
                raw, gain_db=gain_db, pan=pan, tune_semitones=tune_semitones, fx=fx
            )
            src_id = str(source) if isinstance(source, (str, Path)) else None
            pad_cfg = DrumPad(
                layers=[DrumPadLayer(buffer=proc, lovel=0, hivel=127, source=src_id)],
                gain_db=float(gain_db),
                pan=float(pan),
                tune_semitones=float(tune_semitones),
                fx=fx,
                output_bus=bus_tag,
                sends=sends_dict or {},
                mute=bool(mute),
                solo=bool(solo),
                attack_ms=float(attack_ms),
                decay_ms=float(decay_ms) if decay_ms is not None else None,
                pitch_env_semitones=float(pitch_env_semitones),
                pitch_env_ms=float(pitch_env_ms),
                filter_cutoff_hz=(
                    float(filter_cutoff_hz) if filter_cutoff_hz is not None else None
                ),
                filter_q=float(filter_q),
                filter_mode=filter_mode,
            )

        if not pad_cfg.layers:
            raise ValueError(
                f"Pad configuration for note {note_id} must have at least one layer."
            )
        self._pad_configs[note_id] = pad_cfg
        self._lazy_default_pads.pop(note_id, None)
        return self

    @property
    def pads(self) -> dict[int, AudioBuffer]:
        self._materialize_all_pads()
        return {
            note_id: cfg.primary_buffer for note_id, cfg in self._pad_configs.items()
        }

    @property
    def pad_configs(self) -> dict[int, DrumPad]:
        self._materialize_all_pads()
        return {
            note_id: DrumPad(
                layers=[
                    DrumPadLayer(
                        buffer=layer.buffer,
                        lovel=layer.lovel,
                        hivel=layer.hivel,
                        generator=layer.generator,
                        source=layer.source,
                    )
                    for layer in cfg.layers
                ],
                gain_db=cfg.gain_db,
                pan=cfg.pan,
                tune_semitones=cfg.tune_semitones,
                fx=cfg.fx,
                output_bus=cfg.output_bus,
                sends=dict(cfg.sends),
                mute=cfg.mute,
                solo=cfg.solo,
                attack_ms=cfg.attack_ms,
                decay_ms=cfg.decay_ms,
                pitch_env_semitones=cfg.pitch_env_semitones,
                pitch_env_ms=cfg.pitch_env_ms,
                filter_cutoff_hz=cfg.filter_cutoff_hz,
                filter_q=cfg.filter_q,
                filter_mode=cfg.filter_mode,
            )
            for note_id, cfg in self._pad_configs.items()
        }

    def _render_internal(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        collect_stems: bool = False,
        default_bus: str = "drums",
        per_pad: bool = False,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]:
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(0.5, float(tail_seconds))
        else:
            return {} if collect_stems else {"mix": AudioBuffer.silence(0)}

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return {} if collect_stems else {"mix": AudioBuffer.silence(0)}

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        pitch_auto = auto.get("pitch_semitones")
        choke_fade_auto = auto.get("choke_fade_ms")

        pb_by_ch: dict[int, np.ndarray | None] = {}
        if pitch_bends:
            for ch in {int(n.channel) for n in notes}:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == ch]
                if ch_pbs:
                    curve = self._build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    pb_by_ch[ch] = (
                        curve if float(np.max(np.abs(curve))) > 1e-4 else None
                    )
                else:
                    pb_by_ch[ch] = None

        expr_gain_by_ch: dict[int, np.ndarray | None] = {}
        if cc_events:
            for ch in {int(n.channel) for n in notes}:
                expr_gain_by_ch[ch] = self._build_expression_gain_curve(
                    cc_events, tl, total_samples, channel=ch
                )

        sorted_notes = sorted(notes, key=lambda n: n.start_beat)
        present_pitches = {int(n.pitch) for n in sorted_notes}
        chokable_pitches = {
            target
            for trig, targets in self.choke_groups.items()
            if trig in present_pitches
            for target in targets
        }
        rr_counter: dict[tuple[Any, ...], int] = {}
        rr_last_pick: dict[tuple[Any, ...], int] = {}
        rr_rngs: dict[int, np.random.Generator] = {}
        prev_pitch_by_ch: dict[int, float] = {}
        bus_buffers: dict[str, np.ndarray] = {}
        mic_bleed_accum: dict[str, np.ndarray] = {}
        if not collect_stems:
            bus_buffers["mix"] = np.zeros((2, total_samples), dtype=np.float32)

        def _get_bus_arr(bus_name: str) -> np.ndarray:
            arr = bus_buffers.get(bus_name)
            if arr is None:
                arr = np.zeros((2, total_samples), dtype=np.float32)
                bus_buffers[bus_name] = arr
            return arr

        def _pick_rr(
            key: tuple[Any, ...],
            candidates: tuple[int, ...],
            pad_cfg_ref: DrumPad,
            pitch_val: int,
        ) -> int:
            if len(candidates) <= 1:
                return candidates[0]
            mode = str(getattr(pad_cfg_ref, "rr_mode", "cycle")).strip().lower()
            if mode == "cycle":
                idx = rr_counter.get(key, 0)
                rr_counter[key] = idx + 1
                return candidates[idx % len(candidates)]
            rng = rr_rngs.get(pitch_val)
            if rng is None:
                rng = np.random.default_rng(
                    int(getattr(pad_cfg_ref, "rr_seed", 0)) * 997 + pitch_val
                )
                rr_rngs[pitch_val] = rng
            if mode == "random_no_repeat":
                prev = rr_last_pick.get(key)
                pool = [c for c in candidates if c != prev] or list(candidates)
                choice = int(pool[int(rng.integers(0, len(pool)))])
                rr_last_pick[key] = choice
                return choice
            choice = int(candidates[int(rng.integers(0, len(candidates)))])
            rr_last_pick[key] = choice
            return choice

        # Active hits that may still be choked: list of [midi_note, bus_name, start_idx, seg_copy]
        scheduled: list[list[Any]] = []
        base_fade_ms = (
            float(np.mean(choke_fade_auto))
            if choke_fade_auto is not None
            else self.choke_fade_ms
        )
        fade_n = max(8, round((base_fade_ms / 1000.0) * SAMPLE_RATE))

        for note in sorted_notes:
            pitch = int(note.pitch)
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            # Flush any retained hits that finished at or before start_idx
            if scheduled:
                still_active: list[list[Any]] = []
                for hit in scheduled:
                    h_bus = hit[1]
                    h_start = hit[2]
                    h_seg = hit[3]
                    if h_start + h_seg.shape[1] <= start_idx:
                        _get_bus_arr(h_bus)[:, h_start : h_start + h_seg.shape[1]] += (
                            h_seg
                        )
                    else:
                        still_active.append(hit)
                scheduled = still_active

            # Choke any currently ringing target hits before adding the new hit
            choke_targets = self.choke_groups.get(pitch)
            if choke_targets and scheduled:
                target_set = set(choke_targets)
                for hit in scheduled:
                    h_pitch, _, h_start, h_seg = hit
                    if h_pitch in target_set and h_start < start_idx:
                        h_end = h_start + h_seg.shape[1]
                        if h_end > start_idx:
                            cut_offset = start_idx - h_start
                            rem = h_seg.shape[1] - cut_offset
                            f_len = min(fade_n, rem)
                            if f_len > 0:
                                ramp = 0.5 * (
                                    1.0
                                    + np.cos(
                                        np.linspace(0.0, np.pi, f_len, dtype=np.float32)
                                    )
                                )
                                h_seg[:, cut_offset : cut_offset + f_len] *= ramp[
                                    np.newaxis, :
                                ]
                            if cut_offset + f_len < h_seg.shape[1]:
                                hit[3] = h_seg[:, : cut_offset + f_len]

            pad_cfg = self._get_pad_config(pitch)
            if pad_cfg is None:
                continue
            any_solo = any(p.solo for p in self._pad_configs.values())
            if pad_cfg.mute or (any_solo and not pad_cfg.solo):
                continue

            vel = int(np.clip(note.velocity, 1, 127))
            matching_indices = tuple(
                i for i, ly in enumerate(pad_cfg.layers) if ly.lovel <= vel <= ly.hivel
            )
            if not matching_indices:
                matching_indices = tuple(range(len(pad_cfg.layers)))

            # Exclude zero-gain crossfade boundary layers from round-robin pools
            # so overlapping velocity splits never silently drop hits.
            nonzero_matching = tuple(
                i
                for i in matching_indices
                if pad_cfg.layers[i].velocity_xfade_gain(vel) > 1e-6
            )
            rr_candidates = nonzero_matching if nonzero_matching else matching_indices

            # Select active layers: support simultaneous stacking + per-rr_group round-robin
            has_rr_groups = any(
                pad_cfg.layers[i].rr_group is not None for i in rr_candidates
            )
            if pad_cfg.layer_mode == "stack" or has_rr_groups:
                selected_indices: list[int] = []
                grouped: dict[Any, list[int]] = {}
                ungrouped: list[int] = []
                for idx_i in rr_candidates:
                    grp = pad_cfg.layers[idx_i].rr_group
                    if grp is None:
                        ungrouped.append(idx_i)
                    else:
                        grouped.setdefault(grp, []).append(idx_i)
                if pad_cfg.layer_mode == "stack":
                    selected_indices.extend(ungrouped)
                elif ungrouped:
                    selected_indices.append(
                        _pick_rr(
                            (pitch, None, tuple(ungrouped)),
                            tuple(ungrouped),
                            pad_cfg,
                            pitch,
                        )
                    )
                for grp_key, grp_idxs in grouped.items():
                    selected_indices.append(
                        _pick_rr(
                            (pitch, grp_key, tuple(grp_idxs)),
                            tuple(grp_idxs),
                            pad_cfg,
                            pitch,
                        )
                    )
            else:
                selected_indices = [
                    _pick_rr((pitch, rr_candidates), rr_candidates, pad_cfg, pitch)
                ]

            for layer_idx in selected_indices:
                chosen_layer = pad_cfg.layers[layer_idx]
                xf_gain = chosen_layer.velocity_xfade_gain(vel)
                if xf_gain <= 1e-6:
                    continue

                if chosen_layer.is_live:
                    pad_buf, handles_velocity = _render_live_pad_hit(
                        chosen_layer.generator, note, tl, pad_cfg
                    )
                    vel_gain = (1.0 if handles_velocity else (vel / 127.0)) * xf_gain
                else:
                    assert chosen_layer.buffer is not None
                    pad_buf = chosen_layer.buffer
                    vel_gain = (vel / 127.0) * xf_gain

                # Per-layer start offset
                start_off_ms = max(0.0, float(chosen_layer.start_offset_ms))
                if start_off_ms > 0.0 and pad_buf.num_samples > 0:
                    off_samps = round(start_off_ms * 1e-3 * SAMPLE_RATE)
                    if off_samps >= pad_buf.num_samples:
                        continue
                    pad_buf = AudioBuffer(pad_buf.data[:, off_samps:])

                max_len = min(total_samples - start_idx, pad_buf.num_samples)
                if max_len <= 0:
                    continue

                # Per-pad velocity modulation + pad_<note>.* automation keys
                vel_norm = (float(vel) - 64.0) / 63.0
                pad_auto_gain_db = float(chosen_layer.gain_db)
                pad_auto_pan = float(chosen_layer.pan)
                pad_auto_tune_st = float(pad_cfg.vel_to_pitch_st) * vel_norm + float(
                    chosen_layer.tune_semitones
                )
                pad_auto_cutoff_hz = pad_cfg.filter_cutoff_hz
                if (
                    pad_auto_cutoff_hz is not None
                    and abs(float(pad_cfg.vel_to_filter_hz)) > 1e-4
                ):
                    pad_auto_cutoff_hz = float(
                        np.clip(
                            float(pad_auto_cutoff_hz)
                            + float(pad_cfg.vel_to_filter_hz) * vel_norm,
                            40.0,
                            SAMPLE_RATE * 0.45,
                        )
                    )
                pad_auto_decay_ms = pad_cfg.decay_ms
                if (
                    pad_auto_decay_ms is not None
                    and abs(float(pad_cfg.vel_to_decay)) > 1e-4
                ):
                    pad_auto_decay_ms = max(
                        5.0,
                        float(pad_auto_decay_ms)
                        * (1.0 + float(pad_cfg.vel_to_decay) * vel_norm),
                    )
                if abs(float(pad_cfg.vel_to_gain_db)) > 1e-4:
                    pad_auto_gain_db += float(pad_cfg.vel_to_gain_db) * vel_norm
                if param_automation:
                    pad_prefix = f"pad_{pitch}."
                    for a_key, a_val in param_automation.items():
                        if not str(a_key).startswith(pad_prefix):
                            continue
                        sub_key = str(a_key)[len(pad_prefix) :]
                        if isinstance(a_val, (int, float)):
                            v_at = float(a_val)
                        elif hasattr(a_val, "evaluate"):
                            arr_v = a_val.evaluate(tl, total_samples, default=0.0)
                            v_at = float(arr_v[min(start_idx, len(arr_v) - 1)])
                        else:
                            arr_v = np.asarray(a_val, dtype=np.float32).reshape(-1)
                            v_at = (
                                float(arr_v[min(start_idx, arr_v.size - 1)])
                                if arr_v.size
                                else 0.0
                            )
                        if sub_key == "gain_db":
                            pad_auto_gain_db += v_at
                        elif sub_key == "pan":
                            pad_auto_pan += v_at
                        elif sub_key in ("tune_semitones", "tune_st", "pitch_st"):
                            pad_auto_tune_st += v_at
                        elif sub_key in ("filter_cutoff_hz", "cutoff_hz", "filter_hz"):
                            pad_auto_cutoff_hz = float(
                                np.clip(v_at, 40.0, SAMPLE_RATE * 0.45)
                            )
                        elif sub_key == "decay_ms":
                            pad_auto_decay_ms = max(1.0, v_at)

                tuning_semis = (
                    self._resolve_semitone_offset(
                        pitch, pitch, note.fine_pitch_cents, tuning
                    )
                    + pad_auto_tune_st
                )
                ch = int(note.channel)
                pb_curve = pb_by_ch.get(ch)
                need_len = min(
                    total_samples - start_idx, max(pad_buf.num_samples, max_len)
                )
                (
                    expr_pb,
                    expr_timbre,
                    expr_pres,
                    mod_x_off,
                    mod_y_off,
                ) = build_note_expression_curves(
                    note,
                    prev_pitch=prev_pitch_by_ch.get(ch),
                    start_idx=start_idx,
                    voice_len=need_len,
                    tl=tl,
                )
                prev_pitch_by_ch[ch] = float(pitch)
                has_pitch_mod = (
                    abs(tuning_semis) > 1e-4
                    or pb_curve is not None
                    or pitch_auto is not None
                    or expr_pb is not None
                )

                if has_pitch_mod:
                    shift_curve = np.full(need_len, tuning_semis, dtype=np.float32)
                    if pb_curve is not None:
                        shift_curve += pb_curve[start_idx : start_idx + need_len]
                    if pitch_auto is not None:
                        shift_curve += pitch_auto[start_idx : start_idx + need_len]
                    if expr_pb is not None:
                        shift_curve += expr_pb[:need_len]
                    seg = (
                        self._apply_pitch_bend_resample(
                            pad_buf.data, shift_curve, need_len
                        )
                        * vel_gain
                    )
                    seg_len = seg.shape[1]
                else:
                    seg_len = max_len
                    seg = (pad_buf.data[:, :seg_len] * vel_gain).copy()

                if seg_len <= 0:
                    continue
                # Per-pad pitch envelope (exponential decay from pitch_env_semitones -> 0)
                if abs(float(pad_cfg.pitch_env_semitones)) > 1e-4 and seg_len > 1:
                    tau_samps = max(
                        1.0, float(pad_cfg.pitch_env_ms) * 1e-3 * SAMPLE_RATE
                    )
                    t_idx = np.arange(seg_len, dtype=np.float32)
                    p_env = np.float32(pad_cfg.pitch_env_semitones) * np.exp(
                        -t_idx / np.float32(tau_samps)
                    )
                    seg = self._apply_pitch_bend_resample(seg, p_env, seg_len)
                    seg_len = seg.shape[1]
                # Per-pad amp envelope (linear attack + optional exponential decay)
                if float(pad_cfg.attack_ms) > 0.0 and seg_len > 1:
                    att_n = min(
                        seg_len,
                        max(1, round(float(pad_cfg.attack_ms) * 1e-3 * SAMPLE_RATE)),
                    )
                    seg[:, :att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float32)[
                        np.newaxis, :
                    ]
                if abs(pad_auto_gain_db) > 1e-4:
                    seg *= float(10.0 ** (pad_auto_gain_db / 20.0))
                if (
                    pad_auto_decay_ms is not None
                    and float(pad_auto_decay_ms) > 0.0
                    and seg_len > 1
                ):
                    dec_tau = max(1.0, float(pad_auto_decay_ms) * 1e-3 * SAMPLE_RATE)
                    env_dec = np.exp(
                        -np.arange(seg_len, dtype=np.float32) / np.float32(dec_tau)
                    )
                    seg *= env_dec[np.newaxis, :]
                # Per-pad resonant biquad filter
                if pad_auto_cutoff_hz is not None and seg_len > 1:
                    from scipy import signal as _sp_sig

                    fc = float(np.clip(pad_auto_cutoff_hz, 20.0, SAMPLE_RATE * 0.45))
                    w0 = 2.0 * np.pi * fc / float(SAMPLE_RATE)
                    cw, sw = float(np.cos(w0)), float(np.sin(w0))
                    alpha = sw / (2.0 * max(0.1, float(pad_cfg.filter_q)))
                    mode_f = str(pad_cfg.filter_mode).strip().lower()
                    if mode_f == "highpass":
                        b0, b1, b2 = (1.0 + cw) * 0.5, -(1.0 + cw), (1.0 + cw) * 0.5
                    elif mode_f == "bandpass":
                        b0, b1, b2 = alpha, 0.0, -alpha
                    else:
                        b0, b1, b2 = (1.0 - cw) * 0.5, 1.0 - cw, (1.0 - cw) * 0.5
                    a0, a1, a2 = 1.0 + alpha, -2.0 * cw, 1.0 - alpha
                    sos = np.array(
                        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]],
                        dtype=np.float64,
                    )
                    seg = _sp_sig.sosfilt(sos, seg.astype(np.float64), axis=1).astype(
                        np.float32
                    )
                seg = apply_note_expression_post(
                    seg,
                    timbre_curve=expr_timbre,
                    pressure_curve=expr_pres,
                    mod_x_offset=mod_x_off,
                    mod_y_offset=mod_y_off,
                    resample_pitch=False,
                )
                eff_pan = float(note.pan) + pad_auto_pan
                if abs(eff_pan) > 1e-3:
                    p_norm = float(np.clip(eff_pan, -1.0, 1.0))
                    angle = (p_norm + 1.0) * (np.pi / 4.0)
                    seg[0] *= float(np.cos(angle))
                    seg[1] *= float(np.sin(angle))

                expr_gain = expr_gain_by_ch.get(int(note.channel))
                if expr_gain is not None:
                    seg *= expr_gain[start_idx : start_idx + seg_len][np.newaxis, :]

                if collect_stems:
                    if chosen_layer.mic_channel is not None:
                        bus_name = str(chosen_layer.mic_channel)
                    elif pad_cfg.output_bus is not None:
                        bus_name = pad_cfg.output_bus
                    elif per_pad:
                        bus_name = f"pad_{pitch}"
                    else:
                        bus_name = default_bus
                else:
                    bus_name = "mix"

                if pitch in chokable_pitches:
                    scheduled.append([pitch, bus_name, start_idx, seg])
                else:
                    _get_bus_arr(bus_name)[:, start_idx : start_idx + seg_len] += seg

                # Route delayed acoustic mic bleed to configured DrumMicBus channels
                if pad_cfg.mic_bleed:
                    for mic_name, bleed_amt in pad_cfg.mic_bleed.items():
                        b_gain = float(bleed_amt)
                        if b_gain <= 0.0:
                            continue
                        mb = self.mic_buses.get(mic_name)
                        delay_samps = (
                            round(float(mb.delay_ms) * 1e-3 * SAMPLE_RATE)
                            if mb is not None
                            else 0
                        )
                        b_start = start_idx + delay_samps
                        if b_start >= total_samples:
                            continue
                        b_len = min(seg_len, total_samples - b_start)
                        if b_len <= 0:
                            continue
                        m_arr = mic_bleed_accum.get(mic_name)
                        if m_arr is None:
                            m_arr = np.zeros((2, total_samples), dtype=np.float32)
                            mic_bleed_accum[mic_name] = m_arr
                        m_arr[:, b_start : b_start + b_len] += seg[
                            :, :b_len
                        ] * np.float32(b_gain)

        for _, h_bus, start_idx, seg in scheduled:
            seg_len = seg.shape[1]
            _get_bus_arr(h_bus)[:, start_idx : start_idx + seg_len] += seg

        # Process and route accumulated DrumMicBus bleed stems
        for mic_name, m_arr in mic_bleed_accum.items():
            mb = self.mic_buses.get(mic_name)
            m_buf = AudioBuffer(m_arr)
            if mb is not None:
                if mb.fx is not None:
                    m_buf = mb.fx.process(m_buf)
                m_data = m_buf.data.copy()
                if abs(mb.gain_db) > 1e-4:
                    m_data *= float(10.0 ** (mb.gain_db / 20.0))
                if abs(mb.pan) > 1e-3:
                    p_norm = float(np.clip(mb.pan, -1.0, 1.0))
                    angle = (p_norm + 1.0) * (np.pi / 4.0)
                    m_data[0] *= float(np.cos(angle))
                    m_data[1] *= float(np.sin(angle))
            else:
                m_data = m_buf.data
            target_bus = (
                (mb.output_bus or mic_name)
                if (collect_stems and mb is not None)
                else (mic_name if collect_stems else "mix")
            )
            _get_bus_arr(target_bus)[:, : m_data.shape[1]] += m_data[:, :total_samples]

        out_buffers: dict[str, AudioBuffer] = {}
        for name, arr in bus_buffers.items():
            if "gain" in auto:
                arr = (arr * auto["gain"][np.newaxis, :]).astype(np.float32)
            if "cutoff_hz" in auto:
                arr = self._apply_block_lowpass(arr, auto["cutoff_hz"])
            out_buffers[name] = AudioBuffer(arr)
        return out_buffers

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render drum `NoteEvent`s onto a stereo AudioBuffer with velocity layers, round-robin, live pads, and choke groups."""
        res = self._render_internal(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            collect_stems=False,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            tuning=tuning,
            param_automation=param_automation,
        )
        return res["mix"]

    def render_stems(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        default_bus: str = "drums",
        per_pad: bool = False,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]:
        """Render drum `NoteEvent`s into separate per-bus or per-pad stereo stems that sum to `render()`."""
        return self._render_internal(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            collect_stems=True,
            default_bus=default_bus,
            per_pad=per_pad,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            tuning=tuning,
            param_automation=param_automation,
        )

    def multiout_targets(self) -> tuple[str, ...]:
        """Return sorted unique explicit ``output_bus`` names configured on pads."""
        return tuple(
            sorted(
                {
                    str(cfg.output_bus)
                    for cfg in self._pad_configs.values()
                    if cfg.output_bus is not None
                }
            )
        )

    def multiout_sends(self) -> dict[str, dict[str, float]]:
        """Return per-output-bus aux send declarations aggregated from pads."""
        out: dict[str, dict[str, float]] = {}
        for cfg in self._pad_configs.values():
            if not cfg.sends:
                continue
            bus_key = str(cfg.output_bus) if cfg.output_bus is not None else "drums"
            slot = out.setdefault(bus_key, {})
            for target_bus, gain_db in cfg.sends.items():
                slot[str(target_bus)] = float(gain_db)
        return out

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external audio, generator, and pad FX assets across all configured drum pads."""
        pad_configs = getattr(self, "_pad_configs", {}) or {}
        for cfg in pad_configs.values():
            for layer in getattr(cfg, "layers", ()) or ():
                src = getattr(layer, "source", None)
                if isinstance(src, (str, Path)) and looks_like_filesystem_path(src):
                    resolved = resolve_asset_path(
                        src,
                        asset_type="drums",
                        source_surface="DrumKit",
                        must_exist=False,
                    )
                    yield AssetReference(
                        original_path=str(src),
                        asset_type="drums",
                        source_surface="DrumKit",
                        resolved_path=resolved,
                    )
                gen = getattr(layer, "generator", None)
                if gen is not None and isinstance(gen, AssetProviderProtocol):
                    yield from gen.iter_assets()
            yield from iter_fx_assets(
                getattr(cfg, "fx", None), surface_prefix="DrumKit.pad"
            )
