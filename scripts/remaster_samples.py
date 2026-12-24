#!/usr/bin/env python3
"""Offline remastering and hygiene audit tool for bundled vibewhl audio samples.

Processes non-allowlisted audio files in ``src/vibewhl/data/samples/`` to enforce:
- Sample rate >= 44,100 Hz (all 250 bundled samples, including allowlisted ones)
- 8x soxr oversampled true peak <= -1.0 dBTP (without boosting quiet samples)
- Max consecutive full-scale clip run (< 3 samples at >= 0.999)
- Per-channel absolute DC offset < 0.002
- Start and end boundary amplitude < 0.01 (via 1.0–2.0 ms raised-cosine micro-fades)

Intentional single-cycle oscillators and unipolar modulation waveforms under
``shapes/`` and ``waveforms/`` are explicitly allowlisted and preserved untouched.

Usage:
    # Audit all bundled samples without modifying files
    uv run python scripts/remaster_samples.py --check

    # Preview which files would be remastered or resynthesized
    uv run python scripts/remaster_samples.py --dry-run

    # Remaster non-compliant bundled samples in place
    uv run python scripts/remaster_samples.py
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from vibewhl.core.buffer import _measure_true_peak_linear

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES_DIR: Path = REPO_ROOT / "src" / "vibewhl" / "data" / "samples"
AUDIO_EXTENSIONS: frozenset[str] = frozenset({".ogg", ".flac", ".wav"})

MIN_SAMPLE_RATE: int = 44100
MAX_TRUE_PEAK_DBTP: float = -1.0
MAX_TRUE_PEAK_LINEAR: float = float(10.0 ** (MAX_TRUE_PEAK_DBTP / 20.0))
CLIP_THRESHOLD: float = 0.999
MAX_CLIP_RUN: int = 2
MAX_DC_OFFSET: float = 0.002
MAX_BOUNDARY_AMPLITUDE: float = 0.01

TARGET_RESYNTH_SR: int = 48000
OGG_COMPRESSION_LEVEL: float = 0.35

# Explicit allowlist of intentional single-cycle oscillator shapes and unipolar
# modulation/LFO waveforms whose DC offset, full-scale plateaus, and hard edges
# are part of their intended DSP behavior.
MODULATION_AND_WAVEFORM_ALLOWLIST: frozenset[str] = frozenset(
    {
        "shapes/additive.wav",
        "shapes/additive2.wav",
        "shapes/bunglist.wav",
        "shapes/bunglist2.wav",
        "shapes/bunglist3.wav",
        "shapes/bunglist4.wav",
        "shapes/bunglist5.wav",
        "shapes/bunglist6.wav",
        "shapes/bunglist7.wav",
        "shapes/bunglist8.wav",
        "shapes/bunglist9.wav",
        "shapes/harmonics.wav",
        "shapes/low_sine.wav",
        "shapes/micro.wav",
        "shapes/moog.wav",
        "shapes/roundbass.wav",
        "shapes/roundsaw.ogg",
        "shapes/saw+sine.wav",
        "shapes/sine_dist.ogg",
        "shapes/smooth_inv_saw.ogg",
        "shapes/smooth_inv_saw2.ogg",
        "shapes/smooth_inv_saw_dist.ogg",
        "shapes/technobass.wav",
        "shapes/technosynth1.wav",
        "shapes/technosynth2.wav",
        "shapes/technosynth3.wav",
        "shapes/technosynth4.wav",
        "shapes/technosynth5.wav",
        "shapes/technosynth6.wav",
        "shapes/vowel_a.wav",
        "shapes/vowel_u.wav",
        "waveforms/10saw.flac",
        "waveforms/10sine.flac",
        "waveforms/10sqr.flac",
        "waveforms/10tri.flac",
        "waveforms/analogsqr.flac",
        "waveforms/fmsaw1.flac",
        "waveforms/fmsine.flac",
        "waveforms/fmsine2.flac",
        "waveforms/halfsine.flac",
        "waveforms/impulse.flac",
        "waveforms/lfo_trancegate_quarter.flac",
        "waveforms/lfo_trancegate_sawdecay_quarter.flac",
        "waveforms/lfo_trancegate_sinedecay_quarter.flac",
        "waveforms/lfo_trancegate_triplet_half.flac",
        "waveforms/lfo_trancegate_triplet_half_2.flac",
        "waveforms/lfo_trancegate_triplet_quarter.flac",
        "waveforms/lfo_trancegate_whole.flac",
        "waveforms/lfo_trancegate_whole_2.flac",
        "waveforms/modsqr.flac",
        "waveforms/saw1.flac",
        "waveforms/saw2.flac",
        "waveforms/sinesaw.flac",
        "waveforms/w2_addsyn.flac",
        "waveforms/w2_angrysaw.flac",
        "waveforms/w2_hexagon.flac",
        "waveforms/w2_invsine.flac",
        "waveforms/w2_invsineabs.flac",
        "waveforms/w2_invsinehalf.flac",
        "waveforms/w2_noisy.flac",
        "waveforms/w2_rad.flac",
        "waveforms/w2_sawsine.flac",
        "waveforms/w2_sharp.flac",
        "waveforms/w2_w-wave.flac",
    }
)


@dataclass(frozen=True)
class SampleMetrics:
    """Measured hygiene metrics for a decoded audio sample."""

    sample_rate: int
    channels: int
    frames: int
    true_peak_linear: float
    true_peak_dbtp: float
    max_clip_run: int
    max_dc_offset: float
    start_amplitude: float
    end_amplitude: float


def compute_max_clip_run(data: np.ndarray, threshold: float = CLIP_THRESHOLD) -> int:
    """Return longest run of consecutive samples with ``|x| >= threshold`` in any channel."""
    if data.size == 0:
        return 0
    best = 0
    for ch in range(data.shape[1]):
        clipped = np.abs(data[:, ch]) >= threshold
        if not np.any(clipped):
            continue
        edges = np.diff(np.concatenate(([0], clipped.view(np.int8), [0])))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        best = max(best, int((ends - starts).max()))
    return best


def measure_sample_metrics(data: np.ndarray, sample_rate: int) -> SampleMetrics:
    """Measure all hygiene metrics for a channel-last ``(N, C)`` float array."""
    frames_ch = np.asarray(data, dtype=np.float32)
    if frames_ch.ndim == 1:
        frames_ch = frames_ch[:, np.newaxis]
    n_frames, n_channels = frames_ch.shape
    if n_frames == 0:
        return SampleMetrics(
            sample_rate=sample_rate,
            channels=n_channels,
            frames=0,
            true_peak_linear=0.0,
            true_peak_dbtp=-120.0,
            max_clip_run=0,
            max_dc_offset=0.0,
            start_amplitude=0.0,
            end_amplitude=0.0,
        )
    tp_lin = _measure_true_peak_linear(frames_ch, sample_rate=sample_rate, oversample=8)
    tp_db = 20.0 * math.log10(tp_lin) if tp_lin > 0.0 else -120.0
    dc = float(np.max(np.abs(np.mean(frames_ch.astype(np.float64), axis=0))))
    start_amp = float(np.max(np.abs(frames_ch[0])))
    end_amp = float(np.max(np.abs(frames_ch[-1])))
    clip_run = compute_max_clip_run(frames_ch)
    return SampleMetrics(
        sample_rate=sample_rate,
        channels=n_channels,
        frames=n_frames,
        true_peak_linear=tp_lin,
        true_peak_dbtp=tp_db,
        max_clip_run=clip_run,
        max_dc_offset=dc,
        start_amplitude=start_amp,
        end_amplitude=end_amp,
    )


def evaluate_violations(rel_path: str, metrics: SampleMetrics) -> list[str]:
    """Return human-readable hygiene violations for a bundled sample."""
    violations: list[str] = []
    if metrics.sample_rate < MIN_SAMPLE_RATE:
        violations.append(
            f"sample_rate={metrics.sample_rate} Hz (< {MIN_SAMPLE_RATE} Hz)"
        )
    if rel_path in MODULATION_AND_WAVEFORM_ALLOWLIST:
        return violations
    if metrics.true_peak_linear > MAX_TRUE_PEAK_LINEAR:
        violations.append(
            f"true_peak={metrics.true_peak_dbtp:+.2f} dBTP (> {MAX_TRUE_PEAK_DBTP:.1f} dBTP)"
        )
    if metrics.max_clip_run > MAX_CLIP_RUN:
        violations.append(f"clip_run={metrics.max_clip_run} (> {MAX_CLIP_RUN})")
    if metrics.max_dc_offset >= MAX_DC_OFFSET:
        violations.append(
            f"dc_offset={metrics.max_dc_offset:.5f} (>= {MAX_DC_OFFSET:.3f})"
        )
    if metrics.start_amplitude >= MAX_BOUNDARY_AMPLITUDE:
        violations.append(
            f"start_amp={metrics.start_amplitude:.4f} (>= {MAX_BOUNDARY_AMPLITUDE:.2f})"
        )
    if metrics.end_amplitude >= MAX_BOUNDARY_AMPLITUDE:
        violations.append(
            f"end_amp={metrics.end_amplitude:.4f} (>= {MAX_BOUNDARY_AMPLITUDE:.2f})"
        )
    return violations


# ---------------------------------------------------------------------------
# Deterministic 48 kHz GPL-3.0-or-later procedural resynthesis helpers
# ---------------------------------------------------------------------------


def _raised_cosine_fade(
    data: np.ndarray,
    sr: int,
    *,
    fade_in_ms: float = 0.0,
    fade_out_ms: float = 0.0,
) -> np.ndarray:
    """Apply raised-cosine fade-in / fade-out to a channel-last ``(N, C)`` array."""
    out = data.copy()
    n = out.shape[0]
    if n < 2:
        return out
    if fade_in_ms > 0.0:
        n_in = min(max(2, round(fade_in_ms * 1e-3 * sr)), n // 4)
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_in, dtype=np.float64) / n_in))
        out[:n_in] *= ramp_in[:, np.newaxis]
    if fade_out_ms > 0.0:
        n_out = min(max(2, round(fade_out_ms * 1e-3 * sr)), n // 4)
        ramp_out = 0.5 * (
            1.0 + np.cos(np.pi * np.arange(1, n_out + 1, dtype=np.float64) / n_out)
        )
        out[-n_out:] *= ramp_out[:, np.newaxis]
    return out


def _butter_filter(
    x: np.ndarray,
    sr: int,
    cutoff_hz: float | tuple[float, float],
    btype: str,
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * sr
    wn: float | tuple[float, float]
    if isinstance(cutoff_hz, tuple):
        wn = (cutoff_hz[0] / nyq, cutoff_hz[1] / nyq)
    else:
        wn = cutoff_hz / nyq
    sos = signal.butter(order, wn, btype=btype, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def _place_hit(
    buf: np.ndarray, hit: np.ndarray, start_idx: int, gain: float = 1.0
) -> None:
    if start_idx >= buf.shape[0]:
        return
    end_idx = min(buf.shape[0], start_idx + hit.shape[0])
    length = end_idx - start_idx
    if length > 0:
        buf[start_idx:end_idx] += hit[:length] * gain


def _make_kick_mono(
    sr: int = TARGET_RESYNTH_SR,
    *,
    duration_s: float = 0.28,
    f_start: float = 175.0,
    f_end: float = 52.0,
    pitch_decay_s: float = 0.032,
    amp_decay_s: float = 0.095,
    click_gain: float = 0.32,
    drive: float = 1.35,
    seed: int = 101,
) -> np.ndarray:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    freq = f_end + (f_start - f_end) * np.exp(-t / pitch_decay_s)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body_env = np.exp(-t / amp_decay_s) * (1.0 - np.exp(-t / 0.0012))
    body = np.tanh(drive * np.sin(phase) * body_env) / np.tanh(drive)

    # Full-bandwidth beater click (2.5 kHz to 16 kHz)
    noise = rng.standard_normal(n)
    click_band = _butter_filter(noise, sr, (2200.0, 16000.0), "bandpass", order=3)
    click = click_band * np.exp(-t / 0.0045) * click_gain

    sig = (0.85 * body + click)[:, np.newaxis]
    sig = _raised_cosine_fade(sig, sr, fade_in_ms=1.0, fade_out_ms=8.0)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig *= 0.80 / peak
    return sig


def _make_snare_mono(
    sr: int = TARGET_RESYNTH_SR,
    *,
    duration_s: float = 0.22,
    tone_hz: float = 195.0,
    noise_decay_s: float = 0.068,
    tone_gain: float = 0.55,
    seed: int = 202,
) -> np.ndarray:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    freq = tone_hz + 95.0 * np.exp(-t / 0.012)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    tone = np.sin(phase) * np.exp(-t / 0.036) * tone_gain

    raw_noise = rng.standard_normal(n)
    snare_wires = _butter_filter(raw_noise, sr, (1400.0, 15500.0), "bandpass", order=3)
    snap = _butter_filter(raw_noise, sr, (4000.0, 17000.0), "bandpass", order=2)
    noise_part = (
        snare_wires * np.exp(-t / noise_decay_s) * 0.72
        + snap * np.exp(-t / 0.010) * 0.35
    )

    sig = (tone + noise_part)[:, np.newaxis]
    sig = _raised_cosine_fade(sig, sr, fade_in_ms=1.0, fade_out_ms=6.0)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig *= 0.78 / peak
    return sig


def _make_hihat_mono(
    sr: int = TARGET_RESYNTH_SR,
    *,
    duration_s: float = 0.40,
    decay_s: float = 0.135,
    metallic_freqs: tuple[float, ...] = (305.0, 417.0, 543.0, 679.0, 811.0, 1027.0),
    hp_hz: float = 5500.0,
    seed: int = 303,
) -> np.ndarray:
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)

    # Classic 6-oscillator inharmonic metallic bank (softly bandlimited)
    metal = np.zeros(n, dtype=np.float64)
    for idx, f0 in enumerate(metallic_freqs):
        ph = 2.0 * np.pi * f0 * t + 0.7 * idx
        metal += np.tanh(3.2 * np.sin(ph))
    metal /= len(metallic_freqs)
    metal = _butter_filter(metal, sr, (hp_hz, 18500.0), "bandpass", order=4)

    noise = rng.standard_normal(n)
    shimmer = _butter_filter(noise, sr, (hp_hz + 1200.0, 19500.0), "bandpass", order=4)

    env = np.exp(-t / decay_s) * (1.0 - np.exp(-t / 0.0010))
    transient = np.exp(-t / 0.004)
    sig = ((0.62 * metal + 0.55 * shimmer) * env + 0.25 * shimmer * transient)[
        :, np.newaxis
    ]
    sig = _raised_cosine_fade(
        sig, sr, fade_in_ms=1.0, fade_out_ms=min(15.0, duration_s * 180.0)
    )
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig *= 0.76 / peak
    return sig


def _make_bass_note(
    sr: int,
    freq_hz: float,
    duration_s: float,
    *,
    cutoff_start: float = 2400.0,
    cutoff_end: float = 280.0,
    filter_decay_s: float = 0.11,
    sub_mix: float = 0.45,
    detune_cents: float = 7.0,
) -> np.ndarray:
    n = max(64, round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    ratio = 2.0 ** (detune_cents / 1200.0)

    # Additive bandlimited saw (harmonics up to 0.42 * sr)
    max_harm = max(1, min(32, int((0.42 * sr) / max(freq_hz, 20.0))))
    saw = np.zeros(n, dtype=np.float64)
    for k in range(1, max_harm + 1):
        amp = 1.0 / k
        saw += amp * np.sin(2.0 * np.pi * freq_hz * k * t)
        if detune_cents > 0.0:
            saw += 0.65 * amp * np.sin(2.0 * np.pi * (freq_hz * ratio) * k * t)
    saw *= 0.45

    # Dynamic low-pass approximation via crossfade of bright & dark filtered copies
    bright = _butter_filter(saw, sr, min(cutoff_start, 0.45 * sr), "lowpass", order=3)
    dark = _butter_filter(saw, sr, min(cutoff_end, 0.45 * sr), "lowpass", order=3)
    filt_env = np.exp(-t / filter_decay_s)
    filtered = dark + filt_env * (bright - dark)

    sub = np.sin(2.0 * np.pi * freq_hz * t) * sub_mix
    env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(duration_s * 1.15, 0.08))
    out = np.tanh(1.15 * (filtered + sub) * env)[:, np.newaxis]
    return _raised_cosine_fade(out, sr, fade_in_ms=2.0, fade_out_ms=6.0)


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _synth_kick01() -> np.ndarray:
    return _make_kick_mono(
        duration_s=0.28,
        f_start=185.0,
        f_end=53.0,
        pitch_decay_s=0.028,
        amp_decay_s=0.088,
        click_gain=0.35,
        drive=1.4,
        seed=1001,
    )


def _synth_kick_long01() -> np.ndarray:
    return _make_kick_mono(
        duration_s=0.47,
        f_start=145.0,
        f_end=43.0,
        pitch_decay_s=0.036,
        amp_decay_s=0.22,
        click_gain=0.20,
        drive=1.25,
        seed=1002,
    )


def _synth_bassdrum_acoustic02() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    duration_s = 1.25
    n = round(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(1003)

    # Dual acoustic shell modes + soft felt beater thump
    f1 = 56.0 + 48.0 * np.exp(-t / 0.018)
    f2 = 114.0 + 62.0 * np.exp(-t / 0.014)
    p1 = 2.0 * np.pi * np.cumsum(f1) / sr
    p2 = 2.0 * np.pi * np.cumsum(f2) / sr
    shell = 0.78 * np.sin(p1) * np.exp(-t / 0.24) + 0.28 * np.sin(p2) * np.exp(
        -t / 0.11
    )

    noise = rng.standard_normal(n)
    beater = _butter_filter(noise, sr, (180.0, 4500.0), "bandpass", order=3)
    thump = beater * np.exp(-t / 0.012) * 0.42

    sig = ((shell + thump) * (1.0 - np.exp(-t / 0.0015)))[:, np.newaxis]
    sig = _raised_cosine_fade(sig, sr, fade_in_ms=1.5, fade_out_ms=25.0)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig *= 0.78 / peak
    return sig


def _synth_hihat_opened01() -> np.ndarray:
    return _make_hihat_mono(
        duration_s=0.40,
        decay_s=0.14,
        metallic_freqs=(311.0, 428.0, 557.0, 691.0, 829.0, 1049.0),
        hp_hz=5200.0,
        seed=1004,
    )


def _synth_hihat_closed02() -> np.ndarray:
    return _make_hihat_mono(
        duration_s=0.09,
        decay_s=0.022,
        metallic_freqs=(337.0, 463.0, 601.0, 743.0, 887.0, 1123.0),
        hp_hz=6400.0,
        seed=1005,
    )


def _synth_electro_beat01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 120.0
    total_s = (60.0 / bpm) * 8.0  # 2 bars = 4.000s
    n = round(total_s * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    step = (60.0 / bpm) / 4.0

    kick = _make_kick_mono(sr, duration_s=0.26, f_start=170.0, f_end=48.0, seed=2001)
    snare = _make_snare_mono(sr, duration_s=0.20, tone_hz=205.0, seed=2002)
    ch = _make_hihat_mono(sr, duration_s=0.075, decay_s=0.018, seed=2003)
    oh = _make_hihat_mono(sr, duration_s=0.22, decay_s=0.065, seed=2004)

    kick_steps = [0, 6, 10, 16, 22, 26, 30]
    snare_steps = [4, 12, 20, 28]
    for s in range(32):
        idx = round(s * step * sr)
        if s in kick_steps:
            _place_hit(buf, np.hstack([kick, kick]), idx, gain=0.88)
        if s in snare_steps:
            _place_hit(buf, np.hstack([snare * 0.96, snare * 1.04]), idx, gain=0.78)
        if s % 2 == 0:
            pan_l = 0.72 if (s // 2) % 2 == 0 else 0.56
            pan_r = 0.56 if (s // 2) % 2 == 0 else 0.72
            hat = oh if s in (14, 30) else ch
            _place_hit(buf, np.hstack([hat * pan_l, hat * pan_r]), idx, gain=0.45)

    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_electro_beat02() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 119.0
    total_s = (60.0 / bpm) * 4.0  # 1 bar at 119 BPM
    n = round(total_s * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    step = (60.0 / bpm) / 4.0

    kick = _make_kick_mono(
        sr, duration_s=0.24, f_start=190.0, f_end=54.0, drive=1.5, seed=2011
    )
    snare = _make_snare_mono(sr, duration_s=0.19, tone_hz=225.0, seed=2012)
    ch = _make_hihat_mono(sr, duration_s=0.065, decay_s=0.016, seed=2013)
    oh = _make_hihat_mono(sr, duration_s=0.18, decay_s=0.055, seed=2014)

    for s in range(16):
        idx = round(s * step * sr)
        if s in (0, 3, 8, 10, 14):
            _place_hit(buf, np.hstack([kick, kick]), idx, gain=0.86)
        if s in (4, 12):
            _place_hit(buf, np.hstack([snare * 1.03, snare * 0.97]), idx, gain=0.82)
        hat = oh if s in (6, 14) else ch
        vel = 0.48 if s % 2 == 0 else 0.30
        _place_hit(buf, np.hstack([hat * 0.65, hat * 0.75]), idx, gain=vel)

    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_rave_kick01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0  # 2 bars
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    beat = 60.0 / bpm
    kick = _make_kick_mono(
        sr, duration_s=0.22, f_start=195.0, f_end=58.0, drive=1.5, seed=2021
    )
    for b in range(8):
        _place_hit(buf, kick, round(b * beat * sr), gain=0.90)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_rave_kick02() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    kick = _make_kick_mono(
        sr, duration_s=0.20, f_start=210.0, f_end=51.0, drive=1.6, seed=2022
    )
    for s in (0, 4, 8, 12, 14, 16, 20, 24, 28, 30):
        gain = 0.90 if s % 4 == 0 else 0.72
        _place_hit(buf, kick, round(s * step * sr), gain=gain)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_rave_snare01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    snare = _make_snare_mono(
        sr, duration_s=0.16, tone_hz=230.0, noise_decay_s=0.055, seed=2023
    )
    for s in (4, 12, 20, 28, 30, 31):
        gain = 0.85 if s in (4, 12, 20, 28) else 0.58
        _place_hit(buf, snare, round(s * step * sr), gain=gain)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_rave_hihat01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    oh = _make_hihat_mono(sr, duration_s=0.14, decay_s=0.045, seed=2024)
    ch = _make_hihat_mono(sr, duration_s=0.055, decay_s=0.014, seed=2025)
    for s in range(32):
        if s % 4 == 2:
            _place_hit(buf, oh, round(s * step * sr), gain=0.72)
        elif s % 2 == 0:
            _place_hit(buf, ch, round(s * step * sr), gain=0.40)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_rave_hihat02() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    ch = _make_hihat_mono(sr, duration_s=0.05, decay_s=0.013, hp_hz=6800.0, seed=2026)
    oh = _make_hihat_mono(sr, duration_s=0.13, decay_s=0.042, hp_hz=6000.0, seed=2027)
    for s in range(32):
        idx = round(s * step * sr)
        if s in (2, 10, 18, 26):
            _place_hit(buf, oh, idx, gain=0.68)
        elif s % 4 != 0:
            _place_hit(buf, ch, idx, gain=0.45 if s % 2 == 1 else 0.34)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=6.0)


def _synth_briff01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 140.0
    total_s = (60.0 / bpm) * 4.0  # 1 bar
    n = round(total_s * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    pattern = [
        (0, 36, 2),
        (3, 36, 1),
        (4, 39, 2),
        (6, 41, 2),
        (8, 36, 2),
        (10, 43, 2),
        (12, 41, 2),
        (14, 39, 2),
    ]
    for s, midi, dur_steps in pattern:
        note_l = _make_bass_note(
            sr, _midi_to_hz(midi), dur_steps * step * 0.92, detune_cents=6.0
        )
        note_r = _make_bass_note(
            sr, _midi_to_hz(midi), dur_steps * step * 0.92, detune_cents=-6.0
        )
        _place_hit(buf, np.hstack([note_l, note_r]), round(s * step * sr), gain=0.72)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=8.0)


def _synth_rave_bass01() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    notes = [38, 38, 41, 38, 43, 41, 38, 36]
    for b, midi in enumerate(notes):
        idx = round((b * 4 + 2) * step * sr)
        note = _make_bass_note(
            sr,
            _midi_to_hz(midi),
            step * 1.9,
            cutoff_start=2600.0,
            cutoff_end=320.0,
            filter_decay_s=0.075,
        )
        _place_hit(buf, note, idx, gain=0.78)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=8.0)


def _synth_rave_bass02() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 180.0
    total_s = (60.0 / bpm) * 8.0
    n = round(total_s * sr)
    buf = np.zeros((n, 1), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    seq = [
        (0, 36),
        (2, 36),
        (3, 48),
        (6, 39),
        (8, 36),
        (10, 41),
        (12, 43),
        (14, 39),
        (16, 36),
        (18, 36),
        (19, 48),
        (22, 41),
        (24, 43),
        (26, 46),
        (28, 43),
        (30, 41),
    ]
    for s, midi in seq:
        note = _make_bass_note(
            sr,
            _midi_to_hz(midi),
            step * 1.65,
            cutoff_start=3400.0,
            cutoff_end=260.0,
            filter_decay_s=0.06,
            sub_mix=0.35,
        )
        _place_hit(buf, note, round(s * step * sr), gain=0.76)
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=8.0)


def _synth_techno_synth04() -> np.ndarray:
    sr = TARGET_RESYNTH_SR
    bpm = 140.0
    total_s = (60.0 / bpm) * 16.0  # 4 bars = 6.857s
    n = round(total_s * sr)
    buf = np.zeros((n, 2), dtype=np.float64)
    step = (60.0 / bpm) / 4.0
    arp = [48, 55, 51, 58, 48, 55, 60, 58, 46, 53, 50, 58, 46, 53, 55, 51]
    for s in range(64):
        midi = arp[s % len(arp)]
        bar_sweep = 1400.0 + 2600.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * s / 64.0))
        note_l = _make_bass_note(
            sr,
            _midi_to_hz(midi),
            step * 0.85,
            cutoff_start=bar_sweep,
            cutoff_end=350.0,
            filter_decay_s=0.065,
            sub_mix=0.2,
            detune_cents=9.0,
        )
        note_r = _make_bass_note(
            sr,
            _midi_to_hz(midi),
            step * 0.85,
            cutoff_start=bar_sweep * 0.92,
            cutoff_end=350.0,
            filter_decay_s=0.065,
            sub_mix=0.2,
            detune_cents=-9.0,
        )
        pan_l = 0.68 if s % 2 == 0 else 0.52
        pan_r = 0.52 if s % 2 == 0 else 0.68
        _place_hit(
            buf,
            np.hstack([note_l * pan_l, note_r * pan_r]),
            round(s * step * sr),
            gain=0.68,
        )
    return _raised_cosine_fade(buf, sr, fade_in_ms=1.5, fade_out_ms=12.0)


RESYNTH_GENERATORS: dict[str, Callable[[], np.ndarray]] = {
    # 12 bundled 22,050 Hz samples -> 48 kHz resynthesized equivalents
    "drums/kick01.ogg": _synth_kick01,
    "beats/electro_beat01 - 120 BPM.ogg": _synth_electro_beat01,
    "beats/electro_beat02 - 119 BPM.ogg": _synth_electro_beat02,
    "beats/rave_hihat01 - 180 BPM.ogg": _synth_rave_hihat01,
    "beats/rave_hihat02 - 180 BPM.ogg": _synth_rave_hihat02,
    "beats/rave_kick01 - 180 BPM.ogg": _synth_rave_kick01,
    "beats/rave_kick02 - 180 BPM.ogg": _synth_rave_kick02,
    "beats/rave_snare01 - 180 BPM.ogg": _synth_rave_snare01,
    "bassloops/briff01 - 140 BPM.ogg": _synth_briff01,
    "bassloops/rave_bass01 - 180 BPM.ogg": _synth_rave_bass01,
    "bassloops/rave_bass02 - 180 BPM.ogg": _synth_rave_bass02,
    "bassloops/techno_synth04 - 140 BPM.ogg": _synth_techno_synth04,
    # Severely hard-clipped drums -> clean 48 kHz resynthesized equivalents
    "drums/hihat_opened01.ogg": _synth_hihat_opened01,
    "drums/hihat_closed02.ogg": _synth_hihat_closed02,
    "drums/kick_long01.ogg": _synth_kick_long01,
    "drums/bassdrum_acoustic02.ogg": _synth_bassdrum_acoustic02,
}


# ---------------------------------------------------------------------------
# Offline remastering pipeline
# ---------------------------------------------------------------------------


def condition_pcm(
    data: np.ndarray,
    sr: int,
    *,
    fade_in_ms: float = 0.0,
    fade_out_ms: float = 0.0,
    target_tp_linear: float = MAX_TRUE_PEAK_LINEAR,
) -> np.ndarray:
    """Remove per-channel DC offset, apply micro-fades if needed, and cap true peak."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if x.shape[0] == 0:
        return x.astype(np.float32)

    # 1. Remove per-channel DC offset via mean subtraction
    x = x - np.mean(x, axis=0, keepdims=True)

    # 2. Apply 1.5 ms raised-cosine micro-fades to abrupt boundaries (>= 0.01)
    need_in = fade_in_ms > 0.0 or float(np.max(np.abs(x[0]))) >= MAX_BOUNDARY_AMPLITUDE
    need_out = (
        fade_out_ms > 0.0 or float(np.max(np.abs(x[-1]))) >= MAX_BOUNDARY_AMPLITUDE
    )
    if need_in or need_out:
        x = _raised_cosine_fade(
            x,
            sr,
            fade_in_ms=fade_in_ms if fade_in_ms > 0.0 else (1.5 if need_in else 0.0),
            fade_out_ms=fade_out_ms
            if fade_out_ms > 0.0
            else (1.5 if need_out else 0.0),
        )
        # Re-center DC if fading introduced a measurable shift
        if float(np.max(np.abs(np.mean(x, axis=0)))) >= MAX_DC_OFFSET * 0.5:
            x = x - np.mean(x, axis=0, keepdims=True)
            if float(np.max(np.abs(x[0]))) >= MAX_BOUNDARY_AMPLITUDE * 0.5:
                x = _raised_cosine_fade(x, sr, fade_in_ms=1.5)
            if float(np.max(np.abs(x[-1]))) >= MAX_BOUNDARY_AMPLITUDE * 0.5:
                x = _raised_cosine_fade(x, sr, fade_out_ms=1.5)

    # 3. Attenuate if 8x oversampled true peak exceeds ceiling (never boost quiet samples)
    x32 = x.astype(np.float32)
    tp = _measure_true_peak_linear(x32, sample_rate=sr, oversample=8)
    if tp > target_tp_linear:
        x32 = (x * (target_tp_linear / tp)).astype(np.float32)
    return x32


def write_and_verify_audio(
    path: Path,
    rel_path: str,
    pcm: np.ndarray,
    sr: int,
) -> SampleMetrics:
    """Encode remastered PCM to ``path`` and iteratively verify decoded hygiene."""
    suffix = path.suffix.lower()
    work = condition_pcm(pcm, sr)
    fade_in_ms = 0.0
    fade_out_ms = 0.0

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / path.name
        for _attempt in range(8):
            write_data = work[:, 0] if work.shape[1] == 1 else work
            if suffix == ".ogg":
                sf.write(
                    tmp_path,
                    write_data,
                    sr,
                    format="OGG",
                    subtype="VORBIS",
                    compression_level=OGG_COMPRESSION_LEVEL,
                )
            elif suffix == ".flac":
                sf.write(tmp_path, write_data, sr, format="FLAC", subtype="PCM_24")
            else:
                sf.write(tmp_path, write_data, sr, format="WAV", subtype="PCM_24")

            decoded, decoded_sr = sf.read(tmp_path, dtype="float32", always_2d=True)
            metrics = measure_sample_metrics(decoded, decoded_sr)
            violations = evaluate_violations(rel_path, metrics)
            if not violations:
                tmp_path.replace(path)
                return metrics

            # Compensate for lossy Vorbis MDCT overshoot, edge smearing, or residual DC
            if metrics.max_dc_offset >= MAX_DC_OFFSET:
                decoded_dc = np.mean(decoded.astype(np.float64), axis=0, keepdims=True)
                work = (work.astype(np.float64) - decoded_dc).astype(np.float32)
            if metrics.start_amplitude >= MAX_BOUNDARY_AMPLITUDE:
                fade_in_ms = min(5.0, max(1.5, fade_in_ms + 0.75))
                work = _raised_cosine_fade(
                    work.astype(np.float64), sr, fade_in_ms=fade_in_ms
                ).astype(np.float32)
            if metrics.end_amplitude >= MAX_BOUNDARY_AMPLITUDE:
                fade_out_ms = min(5.0, max(1.5, fade_out_ms + 0.75))
                work = _raised_cosine_fade(
                    work.astype(np.float64), sr, fade_out_ms=fade_out_ms
                ).astype(np.float32)
            if (
                metrics.true_peak_linear > MAX_TRUE_PEAK_LINEAR
                or metrics.max_clip_run > MAX_CLIP_RUN
            ):
                scale = (
                    MAX_TRUE_PEAK_LINEAR / max(metrics.true_peak_linear, 1e-6)
                ) * 0.985
                work = (work.astype(np.float64) * scale).astype(np.float32)

        raise RuntimeError(
            f"Failed to satisfy sample hygiene for {rel_path} after 8 attempts: "
            f"{', '.join(evaluate_violations(rel_path, metrics))}"
        )


def iter_audio_files(samples_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in samples_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit and remaster bundled vibewhl audio samples."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help="Path to bundled samples directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Audit only; exit 1 if any bundled sample violates hygiene thresholds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report files that would be remastered or resynthesized without writing.",
    )
    parser.add_argument(
        "--force-resynth",
        action="store_true",
        help="Regenerate all resynthesized assets even if they already pass hygiene.",
    )
    args = parser.parse_args(argv)

    samples_dir: Path = args.samples_dir.resolve()
    files = iter_audio_files(samples_dir)
    if not files:
        print(f"No audio files found under {samples_dir}", file=sys.stderr)
        return 1

    violations_found: list[tuple[str, list[str]]] = []
    resynthed = 0
    remastered = 0
    skipped_clean = 0
    skipped_allowlisted = 0

    for path in files:
        rel = path.relative_to(samples_dir).as_posix()
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        metrics = measure_sample_metrics(data, sr)
        violations = evaluate_violations(rel, metrics)

        if rel in MODULATION_AND_WAVEFORM_ALLOWLIST:
            skipped_allowlisted += 1
            if violations:
                violations_found.append((rel, violations))
            continue

        if args.check:
            if violations:
                violations_found.append((rel, violations))
            else:
                skipped_clean += 1
            continue

        should_resynth = rel in RESYNTH_GENERATORS and (
            args.force_resynth or bool(violations)
        )
        if not should_resynth and not violations:
            skipped_clean += 1
            continue

        action = "RESYNTH" if should_resynth else "REMASTER"
        if args.dry_run:
            print(f"[DRY-RUN] {action:8s} {rel}: {', '.join(violations) or 'forced'}")
            continue

        if should_resynth:
            new_pcm = RESYNTH_GENERATORS[rel]()
            new_sr = TARGET_RESYNTH_SR
            resynthed += 1
        else:
            new_pcm = data
            new_sr = sr
            remastered += 1

        after = write_and_verify_audio(path, rel, new_pcm, new_sr)
        print(
            f"[{action:8s}] {rel} -> sr={after.sample_rate} "
            f"tp={after.true_peak_dbtp:+.2f}dBTP dc={after.max_dc_offset:.5f} "
            f"edge=({after.start_amplitude:.4f},{after.end_amplitude:.4f})"
        )

    if args.check:
        if violations_found:
            print(
                f"FAILED: {len(violations_found)}/{len(files)} bundled samples violate hygiene:"
            )
            for rel, errs in violations_found:
                print(f"  - {rel}: {'; '.join(errs)}")
            return 1
        print(
            f"OK: all {len(files)} bundled samples pass hygiene "
            f"({skipped_allowlisted} allowlisted modulation/waveform assets untouched)."
        )
        return 0

    if not args.dry_run:
        print(
            f"Done: {resynthed} resynthesized, {remastered} remastered, "
            f"{skipped_clean} already clean, {skipped_allowlisted} allowlisted untouched."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
