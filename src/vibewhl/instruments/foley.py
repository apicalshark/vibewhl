"""Procedural SFX, transitions, cartoon/slapstick foley, and quiz/glitch ear-candy generators.

All generators are deterministic, pure Python/NumPy/SciPy (zero external binaries),
and emit canonical stereo (2, N) float32 @ 48 kHz AudioBuffers.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _rbj_section_coeffs, _timevarying_biquad_run
from vibewhl.core.errors import ParameterValidationError, VibewhlDeprecationWarning
from vibewhl.fx.reverb import convolve_reverb
from vibewhl.instruments.drum_kit import synth_cymbal


def _normalize_stereo(
    left: np.ndarray,
    right: np.ndarray | None = None,
    *,
    peak_target: float = 0.88,
) -> AudioBuffer:
    r = left if right is None else right
    stereo = np.vstack([left, r]).astype(np.float64)
    peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
    if peak > 1e-9:
        stereo *= peak_target / peak
    return AudioBuffer(np.clip(stereo, -1.0, 1.0).astype(np.float32))


def _fade_edges(
    arr: np.ndarray, fade_in_ms: float = 2.0, fade_out_ms: float = 4.0
) -> np.ndarray:
    n = arr.shape[-1]
    out = arr.copy()
    fi = min(n // 4, max(0, round(fade_in_ms * 0.001 * SAMPLE_RATE)))
    fo = min(n // 4, max(0, round(fade_out_ms * 0.001 * SAMPLE_RATE)))
    if fi > 1:
        ramp = np.linspace(0.0, 1.0, fi, dtype=out.dtype)
        out[..., :fi] *= ramp
    if fo > 1:
        ramp = np.linspace(1.0, 0.0, fo, dtype=out.dtype)
        out[..., -fo:] *= ramp
    return out


_HOP_UNSET: Any = object()


def _sweep_bandpass_noise(
    noise: np.ndarray,
    f_start: float,
    f_end: float,
    *,
    q: float = 2.0,
    hop: int | None = _HOP_UNSET,
) -> np.ndarray:
    """Click-free continuous per-sample RBJ biquad sweeping bandpass filter on stereo (2, N) noise."""
    if hop is not _HOP_UNSET:
        warnings.warn(
            "_sweep_bandpass_noise() argument 'hop' is deprecated and ignored "
            "(coefficients are evaluated per-sample); omit 'hop'.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
    n = noise.shape[1]
    if n == 0:
        return np.empty((2, 0), dtype=np.float64)

    f0 = max(20.0, float(f_start))
    f1 = max(20.0, float(f_end))
    frac = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    fc = np.clip(f0 * np.power(f1 / f0, frac), 40.0, SAMPLE_RATE * 0.45)
    bw = fc / max(0.35, float(q))
    lo = np.clip(fc - bw * 0.5, 25.0, SAMPLE_RATE * 0.43)
    hi = np.clip(fc + bw * 0.5, lo + 30.0, SAMPLE_RATE * 0.45)

    hp_coeffs = _rbj_section_coeffs(lo, 1, 0.70710678)
    lp_coeffs = _rbj_section_coeffs(hi, 0, 0.70710678)
    stacked = (
        np.vstack([hp_coeffs[0], lp_coeffs[0]]),
        np.vstack([hp_coeffs[1], lp_coeffs[1]]),
        np.vstack([hp_coeffs[2], lp_coeffs[2]]),
        np.vstack([hp_coeffs[3], lp_coeffs[3]]),
        np.vstack([hp_coeffs[4], lp_coeffs[4]]),
    )
    return _timevarying_biquad_run(noise, stacked)


# ------------------------------------------------------------------ Transitions & Risers


def metal_friction_riser(
    duration_seconds: float = 0.5,
    *,
    seed: int = 101,
) -> AudioBuffer:
    """Warm, cinematic low-pitched metallic whoosh/scrape riser (zero shrill 3-9kHz screech)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    ramp = t / max(1e-6, duration_seconds)
    rng = np.random.default_rng(seed)

    # Warm metallic scrape excitation: filtered pink-ish noise + gentle friction texture
    raw_l = rng.uniform(-1.0, 1.0, size=n)
    raw_r = rng.uniform(-1.0, 1.0, size=n)
    chatter = 0.75 + 0.25 * np.sin(2.0 * np.pi * (24.0 + 48.0 * ramp) * t)

    # Three warm, low-Q metallic resonant modes (dropped >1 octave, ceiling <= 2.3 kHz)
    modes = (
        (280.0, 760.0, 2.0, 0.42),
        (560.0, 1420.0, 2.2, 0.34),
        (980.0, 2250.0, 2.0, 0.24),
    )
    acc = np.zeros((2, n), dtype=np.float64)
    src = np.vstack([raw_l * chatter, raw_r * chatter])
    for f0, f1, q_val, weight in modes:
        acc += _sweep_bandpass_noise(src, f0, f1, q=q_val) * weight

    # Subtle warm bowed metallic body (360 -> 880 Hz, zero piercing upper partials)
    f_body = 360.0 * np.power(2.45, ramp**1.2)
    ph = 2.0 * np.pi * np.cumsum(f_body) / SAMPLE_RATE
    acc[0] += np.sin(ph) * 0.12
    acc[1] += np.sin(ph * 1.003) * 0.12

    env = np.power(ramp, 1.65)
    acc = np.tanh(acc * 1.35) * env[np.newaxis, :]
    sos_lp = signal.butter(2, 3400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    acc = signal.sosfilt(sos_lp, acc, axis=1)
    acc = _fade_edges(acc, fade_in_ms=8.0, fade_out_ms=8.0)
    return _normalize_stereo(acc[0], acc[1], peak_target=0.78)


def white_noise_riser(
    duration_seconds: float = 2.6,
    *,
    f_start: float = 240.0,
    f_end: float = 5200.0,
    q: float = 1.1,
    seed: int = 102,
) -> AudioBuffer:
    """Smooth stereo airy noise riser (warm broad Q, zero whistling resonance)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=(2, n))
    swept = _sweep_bandpass_noise(nz, f_start, f_end, q=q)
    sos_lp = signal.butter(2, 6800.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    swept = signal.sosfilt(sos_lp, swept, axis=1)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = np.power(ramp, 1.85)
    out = _fade_edges(swept * env[np.newaxis, :], fade_in_ms=12.0, fade_out_ms=10.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def white_noise_downlifter(
    duration_seconds: float = 2.6,
    *,
    f_start: float = 5200.0,
    f_end: float = 180.0,
    q: float = 1.1,
    seed: int = 103,
) -> AudioBuffer:
    """Smooth stereo airy noise downlifter sweep."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    rng = np.random.default_rng(seed)
    nz = rng.uniform(-1.0, 1.0, size=(2, n))
    swept = _sweep_bandpass_noise(nz, f_start, f_end, q=q)
    sos_lp = signal.butter(2, 6800.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    swept = signal.sosfilt(sos_lp, swept, axis=1)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = np.power(1.0 - ramp, 1.55)
    out = _fade_edges(swept * env[np.newaxis, :], fade_in_ms=4.0, fade_out_ms=15.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def pitch_up_sweep(
    duration_seconds: float = 2.6,
    *,
    f_start: float = 110.0,
    f_end: float = 1046.5,
    vibrato_depth: float = 0.010,
) -> AudioBuffer:
    """Warm exponential rave synth pitch-up sweep (capped at comfortable C6 ceiling)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    ramp = t / max(1e-6, duration_seconds)

    # Accelerating vibrato rate from 3.5 Hz to 9 Hz
    vib_rate = 3.5 + 5.5 * ramp
    vib_ph = 2.0 * np.pi * np.cumsum(vib_rate) / SAMPLE_RATE
    f_base = (
        f_start
        * np.power(f_end / f_start, ramp)
        * (1.0 + vibrato_depth * np.sin(vib_ph))
    )

    def _saw(freq_arr: np.ndarray) -> np.ndarray:
        ph = (np.cumsum(freq_arr) / SAMPLE_RATE) % 1.0
        return 2.0 * ph - 1.0

    sine = np.sin(2.0 * np.pi * np.cumsum(f_base) / SAMPLE_RATE)
    l_sig = 0.30 * _saw(f_base * 0.995) + 0.25 * _saw(f_base * 1.005) + 0.45 * sine
    r_sig = 0.30 * _saw(f_base * 1.005) + 0.25 * _saw(f_base * 0.995) + 0.45 * sine

    sos_lp = signal.butter(4, 3000.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    l_sig = signal.sosfilt(sos_lp, l_sig)
    r_sig = signal.sosfilt(sos_lp, r_sig)
    env = np.power(ramp, 1.35)
    out = _fade_edges(
        np.vstack([l_sig, r_sig]) * env[np.newaxis, :], fade_in_ms=10.0, fade_out_ms=8.0
    )
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def reverse_crash(
    duration_seconds: float = 1.6,
    *,
    brightness: float = 0.65,
    seed: int = 105,
) -> AudioBuffer:
    """Smooth reverse crash cymbal crescendo with warm HF roll-off and clean cut at peak."""
    from scipy import signal

    cym = synth_cymbal(
        decay=max(0.3, duration_seconds), brightness=brightness, seed=seed
    )
    n = max(64, round(duration_seconds * SAMPLE_RATE))
    trimmed = cym.pad_or_trim(n).data.astype(np.float64)
    # Reverse and shape crescendo cleanly
    rev = trimmed[:, ::-1].copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rev *= np.power(ramp, 1.35)[np.newaxis, :]
    sos_lp = signal.butter(2, 6500.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    rev = signal.sosfilt(sos_lp, rev, axis=1)
    # Subtle stereo width via tiny 11-sample Haas offset on R
    rev_r = np.roll(rev[1], 11)
    rev_r[:11] = 0.0
    out = _fade_edges(np.vstack([rev[0], rev_r]), fade_in_ms=10.0, fade_out_ms=4.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def reverse_suck(
    duration_seconds: float = 1.2,
    *,
    root_midi: int = 50,
    seed: int = 106,
) -> AudioBuffer:
    """Warm reverse piano/chord reverb vacuum suck-in impact."""
    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f0 = 440.0 * (2.0 ** ((root_midi - 69) / 12.0))
    # Warm minor/sus chord impulse (root, fifth, octave, minor 3rd)
    chord = np.zeros(n, dtype=np.float64)
    env = np.exp(-t / 0.14)
    for ratio, amp in ((1.0, 0.55), (1.1892, 0.35), (1.4983, 0.40), (2.0, 0.28)):
        chord += np.sin(2.0 * np.pi * f0 * ratio * t) * amp * env
    rng = np.random.default_rng(seed)
    chord += rng.uniform(-1.0, 1.0, size=n) * np.exp(-t / 0.015) * 0.12

    dry_buf = AudioBuffer(np.vstack([chord, chord]).astype(np.float32))
    wet_buf = convolve_reverb(
        dry_buf, preset="concert_hall", mix=1.0 / 1.15, hp_hz=200.0, lp_hz=3800.0
    )
    rev = wet_buf.data[:, ::-1].astype(np.float64)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rev *= np.power(ramp, 1.4)[np.newaxis, :]
    out = _fade_edges(rev, fade_in_ms=15.0, fade_out_ms=4.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.82)


# ------------------------------------------------------------------ Cartoon & Slapstick Foley


def slide_whistle(
    duration_seconds: float = 0.45,
    *,
    direction: Literal["up", "down", "up_down"] = "up",
    f_start: float | None = None,
    f_end: float | None = None,
    seed: int = 107,
) -> AudioBuffer:
    """Warm, playful breathy slide whistle (pitched comfortably below piercing 2-4 kHz zone)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = np.clip(t / max(1e-6, duration_seconds), 0.0, 1.0)
    # Smooth S-curve glissando
    s = u * u * (3.0 - 2.0 * u)

    if direction == "up":
        f0 = 310.0 if f_start is None else float(f_start)
        f1 = 1050.0 if f_end is None else float(f_end)
        freq = f0 * np.power(f1 / f0, s)
    elif direction == "down":
        f0 = 1050.0 if f_start is None else float(f_start)
        f1 = 280.0 if f_end is None else float(f_end)
        freq = f0 * np.power(f1 / f0, s)
    elif direction == "up_down":
        f0 = 320.0 if f_start is None else float(f_start)
        f1 = 1020.0 if f_end is None else float(f_end)
        arch = np.maximum(0.0, np.sin(np.pi * u)) ** 1.2
        freq = f0 * np.power(f1 / f0, arch)
    else:
        raise ValueError(f"Unknown slide_whistle direction '{direction}'.")

    # Subtle natural breath vibrato
    freq = freq * (1.0 + 0.005 * np.sin(2.0 * np.pi * 6.0 * t))
    ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    # Warm flute-like tone + gentle 2nd harmonic
    tone = np.sin(ph) * 0.86 + np.sin(2.0 * ph) * 0.11

    # Soft breathy chiff air noise
    rng = np.random.default_rng(seed)
    air = rng.uniform(-1.0, 1.0, size=n)
    sos_air = signal.butter(
        2, [700.0, 3200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    air = signal.sosfilt(sos_air, air) * 0.045

    # Natural breath envelope
    env = np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.35
    sig = _fade_edges((tone + air) * env, fade_in_ms=8.0, fade_out_ms=14.0)
    return _normalize_stereo(sig, peak_target=0.80)


def boing(
    duration_seconds: float = 0.65,
    *,
    base_freq: float = 145.0,
    wobble_hz: float = 15.5,
) -> AudioBuffer:
    """Classic cartoon spring / jaw-harp boing bounce."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / max(1e-6, duration_seconds)

    # Pitch rises on pluck then wobbles strongly with decaying amplitude
    rise = base_freq * (0.72 + 0.45 * (1.0 - np.exp(-t / 0.06)))
    wobble = 1.0 + 0.36 * np.exp(-t / (duration_seconds * 0.45)) * np.sin(
        2.0 * np.pi * wobble_hz * t
    )
    freq = np.maximum(40.0, rise * wobble)
    ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    # Twangy spring harmonic waveform
    saw = 2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0
    raw = (
        0.55 * np.sin(ph)
        + 0.35 * saw
        + 0.25 * np.sin(2.0 * ph)
        + 0.15 * np.sin(3.0 * ph)
    )

    # Resonant jaw-harp formant filter (sweeps slightly with wobble)
    sos_bp = signal.butter(
        2, [280.0, 2400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    twang = signal.sosfilt(sos_bp, raw)
    sig = (raw * 0.45 + twang * 0.85) * np.exp(-u * 3.2)
    sig = _fade_edges(np.tanh(sig * 1.4), fade_in_ms=2.0, fade_out_ms=15.0)
    return _normalize_stereo(sig)


def cartoon_pop(
    duration_seconds: float = 0.14,
    *,
    f_start: float = 165.0,
    f_end: float = 1050.0,
) -> AudioBuffer:
    """Crisp cartoon cork-pull / cheek pop."""
    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Ultra-fast upward pitch chirp (cork leaving bottle neck)
    chirp_t = min(0.032, duration_seconds * 0.35)
    u = np.clip(t / max(1e-5, chirp_t), 0.0, 1.0)
    freq = f_start * np.power(f_end / f_start, u**0.65)
    ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    env = np.exp(-t / 0.018) * np.minimum(1.0, t / 0.0015)
    pop_body = (np.sin(ph) * 0.85 + np.sin(2.0 * ph) * 0.22) * env

    # Subtle hollow bottle cavity resonance click at release
    cav = np.sin(2.0 * np.pi * (f_end * 0.72) * t) * np.exp(-t / 0.025) * 0.28
    sig = _fade_edges(np.tanh((pop_body + cav) * 1.5), fade_in_ms=0.5, fade_out_ms=6.0)
    return _normalize_stereo(sig)


def squeaky_toy(
    duration_seconds: float = 0.22,
    *,
    base_freq: float = 540.0,
) -> AudioBuffer:
    """Warm playful rubber-duck / clown-nose squeaky toy honk (non-piercing register)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = np.clip(t / max(1e-6, duration_seconds), 0.0, 1.0)

    # Squeeze-in pitch rise followed by quick elastic release drop
    arch = np.maximum(0.0, np.sin(np.pi * np.power(u, 0.75)))
    freq = base_freq * (1.0 + 0.68 * arch)
    ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE

    # Warm nasal reed tone with smooth LPF
    reed = np.tanh(
        (np.sin(ph) + 0.42 * np.sin(2.0 * ph) + 0.22 * np.sin(3.0 * ph)) * 1.55
    )
    sos_nasal = signal.butter(
        2, [450.0, 2400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    shaped = signal.sosfilt(sos_nasal, reed) * 0.8 + reed * 0.20

    # Two-lobe squeeze-release amplitude contour
    env = np.maximum(0.0, np.sin(np.pi * u)) ** 0.55 * (
        0.75 + 0.25 * np.cos(2.0 * np.pi * u)
    )
    sig = _fade_edges(shaped * env, fade_in_ms=4.0, fade_out_ms=10.0)
    return _normalize_stereo(sig, peak_target=0.80)


# ------------------------------------------------------------------ Quiz, System & Glitch FX


def clock_tick(
    duration_seconds: float = 0.055,
    *,
    is_tock: bool = False,
    seed: int = 111,
) -> AudioBuffer:
    """Crisp warm mechanical stopwatch tick (or lower tock)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(seed + (1 if is_tock else 0))

    f_main = 1150.0 if is_tock else 1480.0
    f_over = 2150.0 if is_tock else 2700.0

    # Escapement double-click (primary impulse + 2.2ms secondary latch)
    click1 = (
        np.sin(2.0 * np.pi * f_main * t) * 0.75
        + np.sin(2.0 * np.pi * f_over * t) * 0.30
    ) * np.exp(-t / 0.0045)
    delay_s = round(0.0022 * SAMPLE_RATE)
    click2 = np.zeros(n, dtype=np.float64)
    if delay_s < n:
        t2 = t[: n - delay_s]
        click2[delay_s:] = (
            np.sin(2.0 * np.pi * (f_main * 1.15) * t2) * np.exp(-t2 / 0.0032) * 0.45
        )

    nz = rng.uniform(-1.0, 1.0, size=n)
    nz = signal.sosfilt(
        signal.butter(
            2, [1000.0, 4200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        ),
        nz,
    )
    nz *= np.exp(-t / 0.0035) * 0.35

    sig = _fade_edges(click1 + click2 + nz, fade_in_ms=0.3, fade_out_ms=5.0)
    return _normalize_stereo(sig, peak_target=0.80)


def quiz_correct(
    duration_seconds: float = 0.95,
    *,
    high_hz: float = 659.25,
    low_hz: float = 523.25,
    gap_seconds: float = 0.17,
) -> AudioBuffer:
    """Warm, joyful two-tone game-show Ding-Dong! chime (E5 -> C5, zero shrill ring)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    def _bell(
        f: float, t_local: np.ndarray, decay_s: float
    ) -> tuple[np.ndarray, np.ndarray]:
        env = np.exp(-t_local / decay_s) * np.minimum(1.0, t_local / 0.002)
        strike = np.exp(-t_local / 0.032)
        l_ch = (
            np.sin(2.0 * np.pi * f * t_local) * 0.74
            + np.sin(2.0 * np.pi * f * 2.0 * t_local)
            * 0.24
            * np.exp(-t_local / (decay_s * 0.6))
            + np.sin(2.0 * np.pi * f * 3.0 * t_local) * 0.10 * strike
        ) * env
        r_ch = (
            np.sin(2.0 * np.pi * f * 1.001 * t_local) * 0.74
            + np.sin(2.0 * np.pi * f * 2.002 * t_local)
            * 0.24
            * np.exp(-t_local / (decay_s * 0.6))
            + np.sin(2.0 * np.pi * f * 3.003 * t_local) * 0.10 * strike
        ) * env
        return l_ch, r_ch

    l_out, r_out = _bell(high_hz, t, decay_s=0.38)
    gap_n = min(n - 1, max(1, round(gap_seconds * SAMPLE_RATE)))
    l2, r2 = _bell(
        low_hz, t[: n - gap_n], decay_s=max(0.25, duration_seconds - gap_seconds)
    )
    l_out[gap_n:] += l2 * 1.05
    r_out[gap_n:] += r2 * 1.05

    sos_lp = signal.butter(2, 3800.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    out = signal.sosfilt(sos_lp, np.vstack([l_out, r_out]), axis=1)
    out = _fade_edges(out, fade_in_ms=2.0, fade_out_ms=20.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.82)


def quiz_wrong(
    duration_seconds: float = 0.75,
    *,
    mode: Literal["buzzer", "siren"] = "buzzer",
) -> AudioBuffer:
    """Warm retro game-show wrong buzzer or low-pitched warning siren (non-piercing)."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    if mode == "buzzer":
        freqs = (110.0, 118.0, 226.0)
        sig = np.zeros(n, dtype=np.float64)
        for idx, f in enumerate(freqs):
            ph = (f * t) % 1.0
            wave = (2.0 * ph - 1.0) if idx % 2 == 0 else np.where(ph < 0.42, 1.0, -1.0)
            sig += wave * (0.38 if idx < 2 else 0.20)
        sig = np.tanh(sig * 2.2)
        sos = signal.butter(
            2, [180.0, 2200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
        sig = signal.sosfilt(sos, sig)
        env = np.ones(n, dtype=np.float64)
        if duration_seconds >= 0.45:
            dip_s = round(0.24 * SAMPLE_RATE)
            dip_e = round(0.30 * SAMPLE_RATE)
            if dip_e < n:
                env[dip_s:dip_e] = 0.08
        env *= np.minimum(1.0, (n - np.arange(n)) / max(1.0, 0.04 * SAMPLE_RATE))
        sig = _fade_edges(sig * env, fade_in_ms=3.0, fade_out_ms=14.0)
        return _normalize_stereo(sig, peak_target=0.80)

    if mode == "siren":
        # Warm lower-register warning alarm siren (340 <-> 660 Hz, zero 3kHz screech)
        lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * 3.8 * t))
        freq = 340.0 + 320.0 * lfo
        ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        raw = np.tanh(
            (np.sin(ph) + 0.35 * np.sin(2.0 * ph) + 0.15 * np.sin(3.0 * ph)) * 1.5
        )
        sos = signal.butter(
            2, [260.0, 2200.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        )
        sig = _fade_edges(signal.sosfilt(sos, raw), fade_in_ms=6.0, fade_out_ms=16.0)
        return _normalize_stereo(sig, peak_target=0.78)

    raise ValueError(f"Unknown quiz_wrong mode '{mode}'. Valid: buzzer, siren")


def power_down_glitch(
    duration_seconds: float = 0.85,
    *,
    f_start: float = 480.0,
    f_end: float = 38.0,
    seed: int = 114,
) -> AudioBuffer:
    """Chunky retro system power-down glitch with warm LPF after bitcrushing."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / max(1e-6, duration_seconds)
    rng = np.random.default_rng(seed)

    # Descending system power-down tone
    freq = f_start * np.power(f_end / f_start, u**1.35)
    ph = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    saw = 2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0
    tri = 1.0 - 4.0 * np.abs(((ph / (2.0 * np.pi)) % 1.0) - 0.5)
    raw = (saw * 0.45 + tri * 0.45 + rng.uniform(-1.0, 1.0, size=n) * 0.08) * (
        1.0 - 0.75 * (u**2)
    )

    # Progressive bitcrushing & sample-rate decimation in chunks
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)
    chunks = 16
    edges = np.linspace(0, n, chunks + 1, dtype=int)
    for i in range(chunks):
        s, e = int(edges[i]), int(edges[i + 1])
        if e <= s:
            continue
        seg = raw[s:e].copy()
        if i in (4, 9, 12) and (e - s) > 64:
            slice_len = max(32, (e - s) // 4)
            seg = np.tile(seg[:slice_len], (e - s) // slice_len + 1)[: e - s]
        bits = max(3.5, 7.5 - 3.5 * (i / chunks))
        steps = 2.0**bits
        sr_div = max(2, int(2 + 12 * (i / chunks)))
        crushed = np.round(seg * steps) / steps
        held = np.repeat(crushed[::sr_div], sr_div)[: e - s]
        out_l[s:e] = held
        out_r[s:e] = np.roll(held, 3 if i % 2 == 0 else -5)

    sos_lp = signal.butter(2, 3200.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    out = signal.sosfilt(sos_lp, np.vstack([out_l, out_r]), axis=1)
    out = _fade_edges(out, fade_in_ms=4.0, fade_out_ms=16.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def coin_pendulum(
    duration_seconds: float = 1.6,
    *,
    rate_hz: float = 3.08,
    seed: int = 115,
) -> AudioBuffer:
    """Warm metallic coin clink with stereo pendulum-panned decaying echoes."""
    from scipy import signal

    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(seed)

    # Warm lower-register metallic chime partials (dropped ~1 octave)
    partials = (
        (1180.0, 0.58, 0.34),
        (1960.0, 0.40, 0.26),
        (3120.0, 0.22, 0.16),
        (4380.0, 0.10, 0.09),
    )
    clink = np.zeros(n, dtype=np.float64)
    for freq, amp, dec in partials:
        clink += np.sin(2.0 * np.pi * freq * t) * amp * np.exp(-t / dec)

    # Soft metallic strike transient
    click = rng.uniform(-1.0, 1.0, size=n)
    click = signal.sosfilt(
        signal.butter(
            2, [1800.0, 4800.0], btype="bandpass", fs=SAMPLE_RATE, output="sos"
        ),
        click,
    )
    clink += click * np.exp(-t / 0.004) * 0.22

    # Stereo pendulum echoes (L -> R -> L -> R)
    tap_sec = 0.5 / max(0.5, rate_hz)
    tap_n = max(1, round(tap_sec * SAMPLE_RATE))
    l_out = clink.copy() * 0.85
    r_out = clink.copy() * 0.85
    gain = 0.55
    idx = 1
    while idx * tap_n < n and gain > 0.03:
        off = idx * tap_n
        seg = clink[: n - off] * gain
        if idx % 2 == 1:
            l_out[off:] += seg * 0.95
            r_out[off:] += seg * 0.20
        else:
            l_out[off:] += seg * 0.20
            r_out[off:] += seg * 0.95
        gain *= 0.62
        idx += 1

    sos_lp = signal.butter(2, 4800.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    out = signal.sosfilt(sos_lp, np.vstack([l_out, r_out]), axis=1)
    out = _fade_edges(out, fade_in_ms=1.0, fade_out_ms=22.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


_UNSET_DURATION: Any = object()


def _resolve_foley_duration(
    duration_seconds: Any,
    duration: float | None,
    *,
    default: float,
    func_name: str,
) -> float:
    if duration is None:
        return (
            default if duration_seconds is _UNSET_DURATION else float(duration_seconds)
        )
    warnings.warn(
        f"{func_name}(duration=...) is deprecated and will be removed in v0.4.0; "
        "use duration_seconds=... instead.",
        VibewhlDeprecationWarning,
        stacklevel=3,
    )
    if duration_seconds is not _UNSET_DURATION and float(duration_seconds) != float(
        duration
    ):
        raise ParameterValidationError(
            f"{func_name}() received conflicting duration_seconds={duration_seconds!r} "
            f"and deprecated duration={duration!r}; pass only duration_seconds.",
            parameter="duration",
            value=duration,
        )
    return float(duration)


def water_drop(
    *,
    duration_seconds: float = _UNSET_DURATION,
    duration: float | None = None,  # legacy alias
    f_start: float = 540.0,
    f_end: float = 1950.0,
    seed: int = 0,
) -> AudioBuffer:
    """Kawaii water droplet bloop: fast exponential sine chirp with liquid bubble ring."""
    _ = seed
    duration_seconds = _resolve_foley_duration(
        duration_seconds, duration, default=0.22, func_name="water_drop"
    )
    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / max(1e-6, duration_seconds)
    # Rapid upward bubble pitch sweep
    f_inst = f_start * np.power(f_end / max(20.0, f_start), np.power(u, 0.55))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / SAMPLE_RATE
    env = np.exp(-t * (11.0 / max(0.08, duration_seconds))) * (
        1.0 - np.exp(-t / 0.0025)
    )
    sig = (np.sin(phase) + 0.18 * np.sin(2.0 * phase + 0.4)) * env
    # Subtle stereo Haas sparkle
    r_sig = np.roll(sig, 7)
    r_sig[:7] = 0.0
    out = _fade_edges(np.vstack([sig, r_sig]), fade_in_ms=0.8, fade_out_ms=12.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.82)


def bed_squeak(
    *,
    duration_seconds: float = _UNSET_DURATION,
    duration: float | None = None,  # legacy alias
    base_hz: float = 1480.0,
    seed: int = 0,
) -> AudioBuffer:
    """Classic Future Bass / Kawaii Bass twin-chirp rhythmic bed squeak."""
    from scipy import signal

    rng = np.random.default_rng(seed)
    duration_seconds = _resolve_foley_duration(
        duration_seconds, duration, default=0.26, func_name="bed_squeak"
    )
    n = max(64, round(duration_seconds * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / max(1e-6, duration_seconds)
    # Iconic double pitch arc (squeak-squeak)
    pitch_curve = 1.0 + 0.28 * np.sin(np.pi * u) + 0.14 * np.sin(2.0 * np.pi * u)
    f_inst = base_hz * pitch_curve
    phase = 2.0 * np.pi * np.cumsum(f_inst) / SAMPLE_RATE
    # Harmonic friction + tonal squeak
    raw = (
        0.70 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.0 * phase)
        + 0.08 * rng.standard_normal(n)
    )
    # Two-pulse envelope
    env = (
        np.exp(-(((u - 0.26) / 0.18) ** 2)) * 0.95
        + np.exp(-(((u - 0.72) / 0.16) ** 2)) * 0.80
    )
    bp_lo = float(np.clip(base_hz * 0.65, 30.0, 10000.0))
    bp_hi = float(
        np.clip(min(14000.0, base_hz * 3.2), bp_lo + 40.0, SAMPLE_RATE * 0.46)
    )
    sos_bp = signal.butter(
        2, [bp_lo, bp_hi], btype="bandpass", fs=SAMPLE_RATE, output="sos"
    )
    filt = signal.sosfilt(sos_bp, raw * env)
    r_sig = np.roll(filt, 9)
    r_sig[:9] = 0.0
    out = _fade_edges(np.vstack([filt, r_sig]), fade_in_ms=2.0, fade_out_ms=15.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


def sparkle_chime(
    *,
    duration_seconds: float = _UNSET_DURATION,
    duration: float | None = None,  # legacy alias
    root_midi: int = 84,
    notes_semitones: tuple[int, ...] = (0, 2, 4, 7, 9, 12, 14, 16),
    seed: int = 0,
) -> AudioBuffer:
    """Cascading kawaii major-pentatonic bell glissando with stereo pan sweep."""
    _ = seed
    duration_seconds = _resolve_foley_duration(
        duration_seconds, duration, default=0.85, func_name="sparkle_chime"
    )
    duration = duration_seconds
    n = max(128, round(duration * SAMPLE_RATE))
    l_out = np.zeros(n, dtype=np.float64)
    r_out = np.zeros(n, dtype=np.float64)
    count = max(1, len(notes_semitones))
    step_sec = min(0.055, (duration * 0.45) / count)
    for i, semi in enumerate(notes_semitones):
        start_i = round(i * step_sec * SAMPLE_RATE)
        if start_i >= n:
            break
        rem = n - start_i
        t = np.arange(rem, dtype=np.float64) / SAMPLE_RATE
        freq = 440.0 * (2.0 ** ((root_midi + semi - 69) / 12.0))
        env = np.exp(-t * 7.5) * (1.0 - np.exp(-t / 0.0015))
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * t)
            + 0.22 * np.sin(2.0 * np.pi * freq * 2.0 * t) * np.exp(-t * 14.0)
            + 0.12 * np.sin(2.0 * np.pi * freq * 3.01 * t) * np.exp(-t * 22.0)
        ) * env
        pan = -0.65 + 1.30 * (i / max(1, count - 1))
        gl = np.cos((pan + 1.0) * np.pi * 0.25)
        gr = np.sin((pan + 1.0) * np.pi * 0.25)
        l_out[start_i:] += tone * gl
        r_out[start_i:] += tone * gr

    out = _fade_edges(np.vstack([l_out, r_out]), fade_in_ms=1.0, fade_out_ms=35.0)
    return _normalize_stereo(out[0], out[1], peak_target=0.80)


FOLEY_PRESETS: dict[str, Callable[..., AudioBuffer]] = {
    "metal_friction_riser": metal_friction_riser,
    "white_noise_riser": white_noise_riser,
    "white_noise_downlifter": white_noise_downlifter,
    "pitch_up_sweep": pitch_up_sweep,
    "reverse_crash": reverse_crash,
    "reverse_suck": reverse_suck,
    "slide_whistle": slide_whistle,
    "boing": boing,
    "cartoon_pop": cartoon_pop,
    "squeaky_toy": squeaky_toy,
    "clock_tick": clock_tick,
    "quiz_correct": quiz_correct,
    "quiz_wrong": quiz_wrong,
    "power_down_glitch": power_down_glitch,
    "coin_pendulum": coin_pendulum,
    "water_drop": water_drop,
    "bed_squeak": bed_squeak,
    "sparkle_chime": sparkle_chime,
}


def render_foley(kind: str, **kwargs: Any) -> AudioBuffer:
    """Render any named procedural SFX / cartoon foley / quiz-glitch clip."""
    if kind not in FOLEY_PRESETS:
        valid = ", ".join(sorted(FOLEY_PRESETS))
        raise ValueError(f"Unknown foley/SFX kind '{kind}'. Available: {valid}")
    return FOLEY_PRESETS[kind](**kwargs)


class Foley:
    """Namespace facade for procedural foley one-shots (``Foley.render(kind, **kwargs)``)."""

    PRESETS = FOLEY_PRESETS

    @classmethod
    def render(cls, kind: str, **kwargs: Any) -> AudioBuffer:
        """Render a named procedural foley clip."""
        return render_foley(kind, **kwargs)

    def __call__(self, kind: str, **kwargs: Any) -> AudioBuffer:
        return render_foley(kind, **kwargs)
