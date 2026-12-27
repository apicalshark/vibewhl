"""SWTD Audio Drum Machines (14 sample-free pure-Python/NumPy/SciPy engines).

Pure-Python/NumPy/SciPy ports of ``swtdr34mz-afk`` drum machines (upstream
MPL-2.0 and GPL-3.0, compatible with ``vibewhl``'s GPL-3.0-or-later license;
strictly lazy ``scipy`` imports, deterministic seeded RNGs, real hi-hat choke):

13. ``DichtDrumSynth`` (DICHT, MPL-2.0) — dark minimal techno 8-track drum machine
14. ``HexerDrumSynth`` (HEXER, GPL-3.0) — LXR-02-inspired 6-voice digital drum synth
15. ``MFFranzbrDrumSynth`` (MF-FRANZB-R, MPL-2.0) — MFB Tanzbär-inspired 14-circuit analog drum computer
16. ``CollapseDrumSynth`` (COLLAPSE-VST / COLLAPSE, MPL-2.0) — Anukari-inspired mass-spring physics drum machine
17. ``DrumfruitSynth`` (DRUMFRUIT, MPL-2.0) — DrumBrute Impact-inspired 10-voice analog drum machine
18. ``HexenkesselDrumSynth`` (HEXENKESSEL, MPL-2.0) — HexDrums-inspired 10-voice mutant analog drum machine
19. ``HD0815DrumSynth`` (HD-0815, MPL-2.0) — Pērkons HD-01-inspired 4-voice drum & drone synthesizer
20. ``DampfDrumSynth`` (DAMPF / RAND, MPL-2.0) — DFAM/EDGE-inspired dual-VCO percussion synth + Frankenstein mode
21. ``Pilsner23DrumSynth`` (PILSNER-23, MPL-2.0) — Pulsar-23-inspired organismic semi-modular drum machine
22. ``T000RDrumSynth`` (T000R, MPL-2.0) — TR-1000-inspired 10-channel hybrid analog/digital rhythm machine
23. ``HerzrasenDrumSynth`` (HERZRASEN, MPL-2.0) — Analog Rytm MKII-inspired 12-track/8-voice drum computer
24. ``EndegelaendeDrumSynth`` (ENDEGELAENDE, MPL-2.0) — Polyend Drums-inspired 8-track hybrid drum machine
25. ``DauerwelleDrumSynth`` (DAUERWELLE, MPL-2.0) — SR-16-inspired 12-pad 80s synthwave drum machine with GATE '81
26. ``SixMachinesDrumSynth`` (SIX_MACHINES, MPL-2.0) — 6 macro-driven drum machines with wavefolder & DJ filter
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    apply_onset_micro_ramp,
    oversampled_saturate,
    polyblep_square_bank_os,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.aquanode_synths import (
    _mix_voice,
)
from vibewhl.instruments.aquanode_synths_ext import _biquad_bandpass_sos
from vibewhl.instruments.protocol import ParameterSpec
from vibewhl.instruments.swtd_physical import (
    _church_room,
    _mono_lowpass,
    _mono_sosfilt,
    _SwtdPhysicalBase,
    _tape_saturate,
    _validate_choice,
)

# ---------------------------------------------------------------------------
# Public preset / kit tuples
# ---------------------------------------------------------------------------

DICHT_PRESETS: tuple[str, ...] = ("void", "tight", "dry", "metal", "dark", "wood")

HEXER_ENGINES: tuple[str, ...] = ("drum", "snare", "cymbal", "hihat", "modal")

FRANZBAER_PRESETS: tuple[str, ...] = (
    "franz_classic",
    "hard_techno",
    "electro_boom",
    "house_punch",
    "ebm_baer",
    "industrial",
    "dub_techno",
    "conga_rave",
    "acid_house",
)

DRUMFRUIT_KITS: tuple[str, ...] = (
    "insect_classic",
    "dusty_boom_bap",
    "techno_beetle",
    "acid_ant",
    "industrial_moth",
    "trap_cricket",
    "dub_wasp",
    "gabber_fly",
)

HEXENKESSEL_KITS: tuple[str, ...] = (
    "hexenkessel",
    "black_forest_techno",
    "gabberhexe",
    "acht_null_acht",
    "neun_null_neun",
    "industrie_russ",
    "dub_hoehle",
)

HEXENKESSEL_HH_MODES: tuple[str, ...] = ("fade", "excl", "indep")

HD0815_PRESETS: tuple[str, ...] = (
    "thunder",
    "bunker",
    "glass",
    "rust",
    "drone_field",
    "storm",
)

DAMPF_PRESETS: tuple[str, ...] = (
    "dampfhammer",
    "kesselpauke",
    "funkenflug",
    "acid_kolben",
    "motorblock",
    "schmiede",
    "rand_kick",
    "ebm_bass",
    "metal_hats",
    "breakcore",
)

T000R_MODES: tuple[str, ...] = ("analog", "acht", "neun", "digital")

DAUERWELLE_KITS: tuple[str, ...] = (
    "init",
    "neon_highway",
    "synthwave_84",
    "analog_punch",
)

SIX_MACHINES_SAT_MODES: tuple[str, ...] = ("warm", "grit")

# ---------------------------------------------------------------------------
# Shared Drum DSP Building Blocks (ported from upstream C/C++)
# ---------------------------------------------------------------------------


def _norm_tanh(x: np.ndarray, drive: float) -> np.ndarray:
    """Normalized ``tanh(k * x) / tanh(k)`` soft-clipping (DRUMFRUIT/HEXENKESSEL/DAUERWELLE)."""
    k = max(0.05, float(drive))
    if k <= 0.08:
        return x
    k32 = np.float32(k)
    inv_k32 = np.float32(1.0 / math.tanh(k))
    return oversampled_saturate(
        x,
        lambda s: np.tanh(s * k32) * inv_k32,
        oversample=4,
        sample_rate=SAMPLE_RATE,
        linear_threshold=0.05,
    ).astype(np.float64)


def _asym_sat(x: np.ndarray, drive: float) -> np.ndarray:
    """Asymmetric grit saturation from ``SIX_MACHINES/dsp/engine.c``."""
    g = 1.0 + 3.5 * float(np.clip(drive, 0.0, 1.0))
    g32 = np.float32(g)
    inv_g32 = np.float32(1.0 / max(1.0, math.tanh(g)))

    def _fn(s: np.ndarray) -> np.ndarray:
        pos = np.tanh(s * g32)
        neg = np.tanh(s * (g32 * np.float32(0.6))) * np.float32(1.3)
        return np.where(s > 0.0, pos, neg) * inv_g32

    return oversampled_saturate(
        x, _fn, oversample=4, sample_rate=SAMPLE_RATE, linear_threshold=0.05
    ).astype(np.float64)


def _highpass(sig: np.ndarray, cutoff_hz: float) -> np.ndarray:
    lp = _mono_lowpass(sig, cutoff_hz=cutoff_hz, resonance=0.04)
    return sig - lp


def _dj_filter(stereo: np.ndarray, tilt: float) -> np.ndarray:
    """Master DJ filter from ``SIX_MACHINES/dsp/master.c`` (-1 LP .. 0 flat .. +1 HP)."""
    t = float(np.clip(tilt, -1.0, 1.0))
    if abs(t) < 0.02:
        return stereo
    out = stereo.copy()
    if t < 0.0:
        cut = float(np.clip(20000.0 * (2.0 ** (t * 6.5)), 120.0, 18000.0))
        out[0] = _mono_lowpass(out[0], cutoff_hz=cut, resonance=0.22)
        out[1] = _mono_lowpass(out[1], cutoff_hz=cut, resonance=0.22)
    else:
        cut = float(np.clip(35.0 * (2.0 ** (t * 7.2)), 40.0, 9000.0))
        out[0] = _highpass(out[0], cutoff_hz=cut)
        out[1] = _highpass(out[1], cutoff_hz=cut)
    return out


def _bit_rate_crush(sig: np.ndarray, bits: float, rate_div: int) -> np.ndarray:
    out = sig
    if rate_div > 1 and len(out) > rate_div:
        held = out[::rate_div]
        out = np.repeat(held, rate_div)[: len(out)]
    if bits < 15.5:
        levels = 2.0 ** float(np.clip(bits, 2.0, 16.0))
        out = np.round(out * levels) / levels
    return out


def _gate81_reverb(stereo: np.ndarray, mix: float, gate_s: float = 0.24) -> np.ndarray:
    """80s GATE '81 nonlinear gated reverb bus (``DAUERWELLE/dsp/engine.cpp``)."""
    m = float(np.clip(mix, 0.0, 0.95))
    if m <= 1e-4 or stereo.shape[1] < 32:
        return stereo
    n = stereo.shape[1]
    gate_n = max(64, round(float(np.clip(gate_s, 0.06, 0.55)) * SAMPLE_RATE))
    # Dense early taps inside gate window with sharp drop-off
    taps_ms = (11.0, 19.0, 29.0, 41.0, 57.0, 73.0, 94.0, 118.0, 146.0, 179.0)
    wet = np.zeros_like(stereo, dtype=np.float64)
    for i, ms in enumerate(taps_ms):
        d = round(ms * 0.001 * SAMPLE_RATE)
        if d <= 0 or d >= n or d > gate_n:
            continue
        g = 0.34 * (1.0 - 0.35 * (d / float(gate_n)))
        sgn = 1.0 if (i % 2 == 0) else -1.0
        wet[0, d:] += sgn * g * stereo[i % 2, : n - d]
        wet[1, d:] -= sgn * g * stereo[1 - (i % 2), : n - d]
    # Hard-knee envelope gate on wet bus
    env = np.maximum(np.abs(wet[0]), np.abs(wet[1]))
    win_n = max(16, int(0.012 * SAMPLE_RATE))
    kernel = np.ones(win_n, dtype=np.float64) / float(win_n)
    smooth_env = np.convolve(env, kernel, mode="same")
    gate_gain = np.where(smooth_env > 0.015, 1.0, smooth_env / 0.015)
    wet *= gate_gain[None, :]
    return stereo + wet * m


def _apply_hat_choke(
    spans: list[tuple[int, int, int, float, float, float, int]],
    *,
    choker_pitches: set[int],
    choked_pitches: set[int],
) -> dict[int, int]:
    """Return map ``span_index -> max_samples`` when a subsequent choker note cuts an open hat."""
    choker_starts = sorted(s0 for s0, _, _, _, _, _, p in spans if p in choker_pitches)
    limits: dict[int, int] = {}
    fade_pad = int(0.004 * SAMPLE_RATE)
    for idx, (s0, n_s, _, _, _, _, p) in enumerate(spans):
        if p not in choked_pitches:
            continue
        for c0 in choker_starts:
            if c0 > s0 and (c0 - s0) < n_s:
                limits[idx] = max(16, (c0 - s0) + fade_pad)
                break
    return limits


def _truncate_with_fade(sig: np.ndarray, max_len: int | None) -> np.ndarray:
    if max_len is None or max_len >= len(sig):
        return sig
    out = sig[:max_len].copy()
    fade_n = min(len(out), max(16, int(0.003 * SAMPLE_RATE)))
    out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    return out


# ---------------------------------------------------------------------------
# Core Drum Voice Circuits
# ---------------------------------------------------------------------------


def _kick_voice(
    n_s: int,
    vel: float,
    *,
    f_base: float = 48.0,
    f_sweep: float = 160.0,
    sweep_tau: float = 0.028,
    decay_s: float = 0.34,
    click: float = 0.25,
    drive: float = 1.6,
    fold: float = 0.0,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    freq = f_base + f_sweep * np.exp(-t / max(0.004, sweep_tau))
    ph = 2.0 * math.pi * np.cumsum(freq) / float(SAMPLE_RATE)
    env = np.exp(-t / max(0.03, decay_s))
    body = np.sin(ph) * env
    if fold > 1e-4:
        # SIX_MACHINES/dsp/kick.c tanh + sine wavefolder blend (4x oversampled)
        f32 = np.float32(fold)
        d32 = np.float32(drive)
        wf_scale = np.float32(drive * (1.0 + 2.5 * fold) * (math.pi * 0.5))
        body = oversampled_saturate(
            body,
            lambda s: (
                (np.float32(1.0) - f32) * np.tanh(s * d32) + f32 * np.sin(s * wf_scale)
            ),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        ).astype(np.float64)
    else:
        body = _norm_tanh(body, drive)
    atk_click = (
        _highpass(rng.standard_normal(n_s), 1400.0) * np.exp(-t / 0.0032) * click
    )
    return apply_onset_micro_ramp(
        (body + atk_click) * vel * 0.92, ramp_ms=0.8, sample_rate=SAMPLE_RATE
    ).astype(np.float64)


def _snare_voice(
    n_s: int,
    vel: float,
    *,
    f_shell1: float = 185.0,
    f_shell2: float = 315.0,
    decay_s: float = 0.20,
    snappy: float = 0.72,
    tone_hz: float = 2200.0,
    drive: float = 1.35,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    f1 = f_shell1 * (1.0 + 0.35 * np.exp(-t / 0.012))
    ph1 = 2.0 * math.pi * np.cumsum(f1) / float(SAMPLE_RATE)
    shell = np.sin(ph1) * np.exp(-t / max(0.025, decay_s * 0.55)) + 0.45 * np.sin(
        2.0 * math.pi * f_shell2 * t
    ) * np.exp(-t / max(0.02, decay_s * 0.38))
    noise = _mono_sosfilt(
        _biquad_bandpass_sos(float(np.clip(tone_hz, 600.0, 9000.0)), 1.1),
        rng.standard_normal(n_s),
    )
    snap = noise * np.exp(-t / max(0.03, decay_s)) * snappy
    return apply_onset_micro_ramp(
        _norm_tanh(shell * 0.65 + snap * 0.85, drive) * vel * 0.88,
        ramp_ms=0.8,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float64)


def _clap_voice(
    n_s: int,
    vel: float,
    *,
    decay_s: float = 0.24,
    bp_hz: float = 1250.0,
    spread_ms: float = 11.0,
    drive: float = 1.3,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    # 4-burst staggered analog handclap envelope
    env = np.zeros(n_s, dtype=np.float64)
    for k in range(4):
        off_s = k * spread_ms * 0.001
        dt = t - off_s
        mask = dt >= 0.0
        tau = 0.009 if k < 3 else max(0.04, decay_s)
        env[mask] += (0.85 if k < 3 else 1.0) * np.exp(-dt[mask] / tau)
    noise = _mono_sosfilt(
        _biquad_bandpass_sos(float(np.clip(bp_hz, 650.0, 4000.0)), 1.6),
        rng.standard_normal(n_s),
    )
    return apply_onset_micro_ramp(
        _norm_tanh(noise * env * 0.9, drive) * vel * 0.86,
        ramp_ms=0.8,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float64)


def _metallic_hat_voice(
    n_s: int,
    vel: float,
    *,
    decay_s: float = 0.055,
    hp_hz: float = 6800.0,
    pitch_scale: float = 1.0,
    noise_mix: float = 0.35,
    rng: np.random.Generator,
) -> np.ndarray:
    """6-oscillator inharmonic band-limited square metal cluster (808/LXR/HexDrums/Drumfruit)."""
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    base_freqs = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
    metal = polyblep_square_bank_os(
        [f0 * pitch_scale for f0 in base_freqs],
        n_s,
        oversample=4,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float64) / float(len(base_freqs))
    raw = metal * (1.0 - noise_mix) + rng.standard_normal(n_s) * noise_mix
    filtered = _highpass(raw, cutoff_hz=float(np.clip(hp_hz, 1200.0, 14000.0)))
    env = np.exp(-t / max(0.012, decay_s))
    return apply_onset_micro_ramp(
        filtered * env * vel * 0.72, ramp_ms=0.8, sample_rate=SAMPLE_RATE
    ).astype(np.float64)


def _tom_voice(
    n_s: int,
    vel: float,
    *,
    f_base: float = 115.0,
    sweep_ratio: float = 1.65,
    decay_s: float = 0.28,
    drive: float = 1.25,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    freq = f_base * (1.0 + (sweep_ratio - 1.0) * np.exp(-t / 0.035))
    ph = 2.0 * math.pi * np.cumsum(freq) / float(SAMPLE_RATE)
    sig = (np.sin(ph) + 0.16 * np.sin(2.0 * ph)) * np.exp(-t / max(0.04, decay_s))
    stick = rng.standard_normal(n_s) * np.exp(-t / 0.003) * 0.12
    return apply_onset_micro_ramp(
        _norm_tanh(sig + stick, drive) * vel * 0.85,
        ramp_ms=0.8,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float64)


def _rim_cowbell_voice(
    n_s: int,
    vel: float,
    *,
    is_cowbell: bool = False,
    pitch_scale: float = 1.0,
    decay_s: float = 0.12,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    if is_cowbell:
        s = (
            polyblep_square_bank_os(
                (540.0 * pitch_scale, 800.0 * pitch_scale),
                n_s,
                oversample=4,
                sample_rate=SAMPLE_RATE,
            ).astype(np.float64)
            * 0.5
        )
        s = _mono_sosfilt(_biquad_bandpass_sos(980.0 * pitch_scale, 2.2), s)
        return apply_onset_micro_ramp(
            s * np.exp(-t / max(0.03, decay_s)) * vel * 0.80,
            ramp_ms=0.8,
            sample_rate=SAMPLE_RATE,
        ).astype(np.float64)
    # Rimshot: sharp dual-resonant woody ping
    s = np.sin(2.0 * math.pi * 465.0 * pitch_scale * t) * np.exp(
        -t / 0.016
    ) + 0.7 * np.sin(2.0 * math.pi * 1680.0 * pitch_scale * t) * np.exp(-t / 0.008)
    sat = oversampled_saturate(
        s,
        lambda x: np.tanh(x * np.float32(1.8)),
        oversample=4,
        sample_rate=SAMPLE_RATE,
        linear_threshold=0.05,
    )
    return apply_onset_micro_ramp(
        sat * vel * 0.82, ramp_ms=0.8, sample_rate=SAMPLE_RATE
    ).astype(np.float64)


def _fm_perc_voice(
    n_s: int,
    vel: float,
    *,
    carrier_hz: float = 240.0,
    ratio: float = 1.73,
    mod_index: float = 4.5,
    decay_s: float = 0.22,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
    mod_env = np.exp(-t / max(0.015, decay_s * 0.45))
    amp_env = np.exp(-t / max(0.025, decay_s))
    mod = mod_index * mod_env * np.sin(2.0 * math.pi * (carrier_hz * ratio) * t)
    sig = np.sin(2.0 * math.pi * carrier_hz * t + mod) * amp_env
    sig += rng.standard_normal(n_s) * np.exp(-t / 0.003) * 0.08
    sat = oversampled_saturate(
        sig,
        lambda x: np.tanh(x * np.float32(1.3)),
        oversample=4,
        sample_rate=SAMPLE_RATE,
        linear_threshold=0.05,
    )
    return apply_onset_micro_ramp(
        sat * vel * 0.84, ramp_ms=0.8, sample_rate=SAMPLE_RATE
    ).astype(np.float64)


def _gm_drum_role(midi_pitch: int) -> str:
    """Map MIDI note number to canonical drum voice role."""
    p = int(midi_pitch)
    if p in (35, 36):
        return "kick"
    if p in (38, 40):
        return "snare"
    if p == 37:
        return "rim"
    if p == 39:
        return "clap"
    if p in (42, 44):
        return "ch"
    if p == 46:
        return "oh"
    if p in (41, 43):
        return "tom_lo"
    if p in (45, 47):
        return "tom_mid"
    if p in (48, 50):
        return "tom_hi"
    if p in (49, 51, 52, 55, 57, 59):
        return "cymbal"
    if p == 56:
        return "cowbell"
    return "perc"


# ---------------------------------------------------------------------------
# 13. DichtDrumSynth (DICHT, MPL-2.0)
# ---------------------------------------------------------------------------


_DICHT_CFG: dict[str, tuple[float, float, float, float]] = {
    # (kick_hz, kick_decay, drive, dark_cut)
    "void": (42.0, 0.48, 2.2, 4800.0),
    "tight": (52.0, 0.22, 1.8, 7200.0),
    "dry": (48.0, 0.28, 1.5, 6500.0),
    "metal": (50.0, 0.34, 2.5, 9500.0),
    "dark": (40.0, 0.44, 2.0, 3600.0),
    "wood": (56.0, 0.26, 1.4, 5800.0),
}


class DichtDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/DICHT`` (MPL-2.0) dark minimal techno 8-track
    drum machine (KICK, SNARE, CLAP, HATS, OPEN HH, RIDE, PERC, FM)."""

    def __init__(
        self,
        *,
        preset: str = "void",
        impact: float = 0.65,
        drive: float = 0.55,
        darkness: float = 0.35,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DICHT_PRESETS)
        self.impact = float(np.clip(impact, 0.0, 1.0))
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.darkness = float(np.clip(darkness, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "impact": ParameterSpec("impact", 0.65, 0.0, 1.0),
            "drive": ParameterSpec("drive", 0.55, 0.0, 1.0),
            "darkness": ParameterSpec("darkness", 0.35, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.55,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        k_hz, k_dec, p_drv, p_cut = _DICHT_CFG[self.preset]
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=k_hz,
                    f_sweep=140.0 + 130.0 * self.impact,
                    decay_s=k_dec,
                    click=0.35 * self.impact,
                    drive=p_drv * (0.7 + 0.8 * self.drive),
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=175.0,
                    decay_s=0.18,
                    snappy=0.75,
                    drive=1.6,
                    rng=rng,
                )
            elif role == "clap":
                v = _clap_voice(
                    n_s, vel, decay_s=0.22, bp_hz=1180.0, drive=1.5, rng=rng
                )
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.045, hp_hz=7200.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.30, hp_hz=6600.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.55, hp_hz=5200.0, pitch_scale=1.25, rng=rng
                )
            else:
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(90.0, f_hz),
                    ratio=2.14,
                    mod_index=5.2,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        cut = float(np.clip(p_cut * (1.2 - 0.7 * self.darkness), 1400.0, 14000.0))
        out[0] = _norm_tanh(
            _mono_lowpass(out[0], cutoff_hz=cut, resonance=0.08),
            1.0 + 1.4 * self.drive,
        )
        out[1] = _norm_tanh(
            _mono_lowpass(out[1], cutoff_hz=cut, resonance=0.08),
            1.0 + 1.4 * self.drive,
        )
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 14. HexerDrumSynth (HEXER, GPL-3.0, LXR-02-inspired)
# ---------------------------------------------------------------------------


class HexerDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HEXER`` (GPL-3.0, based on LXR-02): 6-voice
    digital drum synth (drum/snare/cymbal/hihat/modal) with transient clicks,
    resonant filter, distortion, and master DJ filter."""

    def __init__(
        self,
        *,
        engine: str = "drum",
        fm_amount: float = 0.45,
        snap: float = 0.50,
        drive: float = 0.35,
        dj_filter: float = 0.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.engine = _validate_choice("engine", engine, HEXER_ENGINES)
        self.fm_amount = float(np.clip(fm_amount, 0.0, 1.0))
        self.snap = float(np.clip(snap, 0.0, 1.0))
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.dj_filter = float(np.clip(dj_filter, -1.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_amount": ParameterSpec("fm_amount", 0.45, 0.0, 1.0),
            "snap": ParameterSpec("snap", 0.50, 0.0, 1.0),
            "drive": ParameterSpec("drive", 0.35, 0.0, 1.0),
            "dj_filter": ParameterSpec("dj_filter", 0.0, -1.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.45,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=49.0,
                    f_sweep=190.0,
                    decay_s=0.32,
                    click=0.45 * self.snap,
                    drive=1.4 + 1.8 * self.drive,
                    rng=rng,
                )
            elif role == "snare" or self.engine == "snare":
                v = _snare_voice(
                    n_s, vel, snappy=0.6 + 0.4 * self.snap, drive=1.5, rng=rng
                )
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.05, hp_hz=7400.0, rng=rng)
            elif role == "oh" or self.engine == "hihat":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.28, hp_hz=6800.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal" or self.engine == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.62, hp_hz=4800.0, pitch_scale=1.18, rng=rng
                )
            elif self.engine == "modal":
                # LXR ModalResonator 4-mode metallic bar
                t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
                v = np.zeros(n_s, dtype=np.float64)
                for r_m, a_m, d_m in (
                    (1.0, 1.0, 0.28),
                    (2.76, 0.55, 0.16),
                    (5.4, 0.28, 0.09),
                    (8.9, 0.12, 0.05),
                ):
                    v += (
                        a_m
                        * np.exp(-t / d_m)
                        * np.sin(2.0 * math.pi * max(60.0, f_hz) * r_m * t)
                    )
                v *= vel * 0.72
            else:
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(80.0, f_hz),
                    ratio=1.41 + 1.2 * self.fm_amount,
                    mod_index=2.0 + 6.0 * self.fm_amount,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        out = _dj_filter(out, self.dj_filter)
        out = _norm_tanh(out, 1.0 + 1.5 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 15. MFFranzbrDrumSynth (MF-FRANZB-R, MPL-2.0, MFB Tanzbär-inspired)
# ---------------------------------------------------------------------------


_FRANZ_CFG: dict[str, tuple[float, float, float]] = {
    # (bd_hz, bd_decay, analog_drive)
    "franz_classic": (48.0, 0.42, 1.35),
    "hard_techno": (52.0, 0.36, 2.25),
    "electro_boom": (42.0, 0.62, 1.50),
    "house_punch": (54.0, 0.28, 1.45),
    "ebm_baer": (50.0, 0.30, 1.90),
    "industrial": (45.0, 0.40, 2.60),
    "dub_techno": (44.0, 0.46, 1.55),
    "conga_rave": (51.0, 0.32, 1.60),
    "acid_house": (49.0, 0.38, 1.75),
}


class MFFranzbrDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/MF-FRANZB-R`` (MPL-2.0, in the spirit of MFB
    Tanzbär): 14 analog-modelled circuits (BD1, BD2, SD, RS, CY, OH, HH, CL,
    CP, 3 toms/congas, CB, MA) with 9 factory kits."""

    def __init__(
        self,
        *,
        preset: str = "franz_classic",
        bd_decay: float | None = None,
        analog_drive: float = 0.35,
        conga_mode: bool = False,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, FRANZBAER_PRESETS)
        self._k_hz, d_dec, self._p_drv = _FRANZ_CFG[self.preset]
        self.bd_decay = float(
            np.clip(d_dec if bd_decay is None else bd_decay, 0.08, 1.2)
        )
        self.analog_drive = float(np.clip(analog_drive, 0.0, 1.0))
        self.conga_mode = bool(conga_mode or self.preset == "conga_rave")

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bd_decay": ParameterSpec("bd_decay", 0.42, 0.08, 1.2, unit="s"),
            "analog_drive": ParameterSpec("analog_drive", 0.35, 0.0, 1.0),
            "conga_mode": ParameterSpec("conga_mode", 0.0, 0.0, 1.0, step=1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.65,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        drv = self._p_drv * (0.75 + 0.75 * self.analog_drive)
        for idx, (s0, n_s, _, _, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                is_bd2 = pitch == 35
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=self._k_hz * (1.12 if is_bd2 else 1.0),
                    f_sweep=135.0 if is_bd2 else 185.0,
                    decay_s=self.bd_decay * (0.65 if is_bd2 else 1.0),
                    click=0.22,
                    drive=drv,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=195.0,
                    f_shell2=340.0,
                    snappy=0.78,
                    drive=drv,
                    rng=rng,
                )
            elif role == "clap":
                v = _clap_voice(
                    n_s, vel, decay_s=0.22, bp_hz=1320.0, drive=drv, rng=rng
                )
            elif role == "rim":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False)
            elif role == "cowbell":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=True)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.048, hp_hz=7100.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.34, hp_hz=6400.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.72, hp_hz=4600.0, pitch_scale=1.15, rng=rng
                )
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                base = {"tom_lo": 95.0, "tom_mid": 135.0, "tom_hi": 185.0}[role]
                if self.conga_mode:
                    base *= 1.65
                v = _tom_voice(
                    n_s,
                    vel,
                    f_base=base,
                    sweep_ratio=1.45,
                    decay_s=0.26,
                    drive=drv,
                    rng=rng,
                )
            else:
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False, pitch_scale=1.35)
            _mix_voice(out, v, s0, pan=pan)

        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 16. CollapseDrumSynth (COLLAPSE-VST / COLLAPSE, MPL-2.0)
# ---------------------------------------------------------------------------


class CollapseDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/COLLAPSE-VST`` & ``COLLAPSE`` (MPL-2.0):
    Anukari-inspired 3D mass-spring-damper physics drum machine with coupled
    web modes, mallet velocity nonlinearity, stiffness & damping."""

    def __init__(
        self,
        *,
        mass: float = 0.50,
        stiffness: float = 0.55,
        damping: float = 0.35,
        web_coupling: float = 0.45,
        nonlinearity: float = 0.40,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.mass = float(np.clip(mass, 0.05, 1.0))
        self.stiffness = float(np.clip(stiffness, 0.05, 1.0))
        self.damping = float(np.clip(damping, 0.05, 1.0))
        self.web_coupling = float(np.clip(web_coupling, 0.0, 1.0))
        self.nonlinearity = float(np.clip(nonlinearity, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "mass": ParameterSpec("mass", 0.50, 0.05, 1.0),
            "stiffness": ParameterSpec("stiffness", 0.55, 0.05, 1.0),
            "damping": ParameterSpec("damping", 0.35, 0.05, 1.0),
            "web_coupling": ParameterSpec("web_coupling", 0.45, 0.0, 1.0),
            "nonlinearity": ParameterSpec("nonlinearity", 0.40, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.65,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        nyq = SAMPLE_RATE * 0.44
        # Natural frequency omega_0 = sqrt(k / m)
        phys_scale = math.sqrt((0.35 + 2.2 * self.stiffness) / (0.35 + 1.8 * self.mass))
        # Coupled 3D membrane/web eigenmode ratios
        mode_ratios = (1.0, 1.594, 2.136, 2.296, 2.653, 2.918, 3.501, 4.15)
        from vibewhl.core.dsp import apply_onset_micro_ramp, apply_tail_fade_out

        for s0, n_s, _, f_hz, vel, pan, pitch in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            role = _gm_drum_role(pitch)
            f0 = (
                54.0
                if role == "kick"
                else (195.0 if role == "snare" else max(65.0, f_hz * 0.75))
            )
            f0 *= phys_scale
            base_tau = 0.65 * (1.2 - 0.85 * self.damping)
            sig = np.zeros(n_s, dtype=np.float64)
            # Duffing nonlinear spring pitch-drop under high mallet displacement
            duffing = 1.0 + (0.45 * self.nonlinearity * vel) * np.exp(-t / 0.032)
            for m_i, r_m in enumerate(mode_ratios):
                fm = f0 * r_m * duffing
                if float(np.max(fm)) >= nyq:
                    continue
                ph = 2.0 * math.pi * np.cumsum(fm) / float(SAMPLE_RATE)
                w = (
                    1.0
                    if m_i == 0
                    else (0.25 + 0.55 * self.web_coupling) / (1.0 + 0.45 * m_i)
                )
                tau_m = max(0.018, base_tau / (1.0 + 0.55 * m_i))
                sig += w * np.exp(-t / tau_m) * np.sin(ph + rng.uniform(0.0, 0.8))
            mallet = rng.standard_normal(n_s) * np.exp(-t / 0.004) * 0.25
            sig = _norm_tanh(sig + mallet, 1.1 + 1.8 * self.nonlinearity) * vel * 0.80
            sig = apply_onset_micro_ramp(
                sig, ramp_ms=0.8, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            if s0 + n_s >= total or (n_s > 0 and abs(float(sig[-1])) > 1e-4):
                sig = apply_tail_fade_out(
                    sig, fade_ms=5.0, sample_rate=SAMPLE_RATE
                ).astype(np.float64)
            _mix_voice(out, sig, s0, pan=pan)

        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 17. DrumfruitSynth (DRUMFRUIT, MPL-2.0, DrumBrute Impact-inspired)
# ---------------------------------------------------------------------------


_DRUMFRUIT_CFG: dict[str, tuple[float, float, float, bool]] = {
    # (kick_hz, kick_dec, dist, color)
    "insect_classic": (48.0, 0.38, 0.30, False),
    "dusty_boom_bap": (52.0, 0.30, 0.22, False),
    "techno_beetle": (46.0, 0.42, 0.55, True),
    "acid_ant": (50.0, 0.35, 0.48, True),
    "industrial_moth": (44.0, 0.40, 0.82, True),
    "trap_cricket": (40.0, 0.68, 0.35, False),
    "dub_wasp": (45.0, 0.45, 0.28, False),
    "gabber_fly": (54.0, 0.52, 0.95, True),
}


class DrumfruitSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/DRUMFRUIT`` (MPL-2.0, in the spirit of Arturia
    DrumBrute Impact): 10 analog voices with Color switch, shared closed/open
    hat choke, FM drum, master tanh distortion & 8 factory kits."""

    def __init__(
        self,
        *,
        kit: str = "insect_classic",
        color: bool | None = None,
        distortion: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.kit = _validate_choice("kit", kit, DRUMFRUIT_KITS)
        self._k_hz, self._k_dec, d_dist, d_col = _DRUMFRUIT_CFG[self.kit]
        self.color = d_col if color is None else bool(color)
        self.distortion = float(
            np.clip(d_dist if distortion is None else distortion, 0.0, 1.0)
        )

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "color": ParameterSpec("color", 0.0, 0.0, 1.0, step=1.0),
            "distortion": ParameterSpec("distortion", 0.30, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.60,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        col_boost = 1.35 if self.color else 1.0
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=self._k_hz,
                    f_sweep=180.0 * col_boost,
                    decay_s=self._k_dec,
                    click=0.35 if self.color else 0.18,
                    drive=1.4 * col_boost,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=190.0 if pitch == 38 else 235.0,
                    snappy=0.82 if self.color else 0.65,
                    rng=rng,
                )
            elif role == "clap":
                v = _clap_voice(
                    n_s, vel, bp_hz=1400.0 if self.color else 1180.0, rng=rng
                )
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.045, hp_hz=7200.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.32, hp_hz=6400.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.65, hp_hz=4500.0, pitch_scale=1.1, rng=rng
                )
            elif role == "cowbell":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=True)
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                f_t = {"tom_lo": 92.0, "tom_mid": 132.0, "tom_hi": 182.0}[role]
                v = _tom_voice(n_s, vel, f_base=f_t, decay_s=0.28, rng=rng)
            else:
                # Impact signature FM Drum voice
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(95.0, f_hz),
                    ratio=1.62 * col_boost,
                    mod_index=5.5 if self.color else 3.2,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        out = _norm_tanh(out, 1.0 + 3.2 * self.distortion)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 18. HexenkesselDrumSynth (HEXENKESSEL, MPL-2.0, HexDrums-inspired)
# ---------------------------------------------------------------------------


_HEXEN_CFG: dict[str, tuple[float, float, float]] = {
    "hexenkessel": (48.0, 0.40, 0.45),
    "black_forest_techno": (45.0, 0.46, 0.65),
    "gabberhexe": (54.0, 0.55, 0.95),
    "acht_null_acht": (42.0, 0.62, 0.22),
    "neun_null_neun": (52.0, 0.32, 0.35),
    "industrie_russ": (46.0, 0.38, 0.82),
    "dub_hoehle": (44.0, 0.48, 0.30),
}


class HexenkesselDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HEXENKESSEL`` (MPL-2.0, in the spirit of Erica
    Synths × Hexinverter HexDrums): 10 mutant analog voices (BD1, BD2, Machine
    dual-membrane, Snare, Clap, Rimshot, CH/OH with fade/excl/indep choke,
    Crash, Ride) & master drive."""

    def __init__(
        self,
        *,
        kit: str = "hexenkessel",
        hh_mode: str = "excl",
        drive: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.kit = _validate_choice("kit", kit, HEXENKESSEL_KITS)
        self.hh_mode = _validate_choice("hh_mode", hh_mode, HEXENKESSEL_HH_MODES)
        self._k_hz, self._k_dec, d_drv = _HEXEN_CFG[self.kit]
        self.drive = float(np.clip(d_drv if drive is None else drive, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "drive": ParameterSpec("drive", 0.45, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.65,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = (
            {}
            if self.hh_mode == "indep"
            else _apply_hat_choke(spans, choker_pitches={42, 44}, choked_pitches={46})
        )
        for idx, (s0, n_s, _, _, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=self._k_hz,
                    f_sweep=210.0,
                    decay_s=self._k_dec,
                    click=0.32,
                    drive=1.5 + 2.2 * self.drive,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s, vel, f_shell1=180.0, snappy=0.80, drive=1.6, rng=rng
                )
            elif role == "clap":
                v = _clap_voice(n_s, vel, decay_s=0.25, bp_hz=1280.0, rng=rng)
            elif role == "rim":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.048, hp_hz=7000.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.35, hp_hz=6400.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.72, hp_hz=4800.0, pitch_scale=1.22, rng=rng
                )
            else:
                # HexDrums "Machine" dual-membrane + noise voice
                t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
                f1 = 120.0 * (1.0 + 1.1 * np.exp(-t / 0.025))
                f2 = f1 * 1.48
                m1 = np.sin(2.0 * math.pi * np.cumsum(f1) / float(SAMPLE_RATE))
                m2 = np.sin(2.0 * math.pi * np.cumsum(f2) / float(SAMPLE_RATE))
                n_s_bp = _mono_sosfilt(
                    _biquad_bandpass_sos(2400.0, 1.5), rng.standard_normal(n_s)
                )
                v = apply_onset_micro_ramp(
                    oversampled_saturate(
                        (0.7 * m1 + 0.45 * m2) * np.exp(-t / 0.24)
                        + 0.35 * n_s_bp * np.exp(-t / 0.12),
                        np.tanh,
                        oversample=4,
                        sample_rate=SAMPLE_RATE,
                        linear_threshold=0.05,
                    )
                    * vel
                    * 0.85,
                    ramp_ms=0.8,
                    sample_rate=SAMPLE_RATE,
                ).astype(np.float64)
            _mix_voice(out, v, s0, pan=pan)

        out = _norm_tanh(out, 1.0 + 2.4 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 19. HD0815DrumSynth (HD-0815, MPL-2.0, Pērkons HD-01-inspired)
# ---------------------------------------------------------------------------


_HD0815_CFG: dict[str, tuple[float, float, float, float]] = {
    # (fold, bbd_mix, drive, decay)
    "thunder": (0.35, 0.25, 0.65, 0.45),
    "bunker": (0.50, 0.38, 0.72, 0.40),
    "glass": (0.75, 0.42, 0.35, 0.35),
    "rust": (0.85, 0.32, 0.85, 0.38),
    "drone_field": (0.60, 0.55, 0.50, 0.85),
    "storm": (0.70, 0.48, 0.80, 0.52),
}


class HD0815DrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HD-0815`` (MPL-2.0, in the spirit of Erica
    Synths Pērkons HD-01): 4-voice drum & drone synthesizer with wavefolder,
    FM tom, ring mod, BBD slapback delay & master overdrive."""

    def __init__(
        self,
        *,
        preset: str = "thunder",
        wavefold: float | None = None,
        bbd_mix: float | None = None,
        drive: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HD0815_PRESETS)
        d_fl, d_bbd, d_dr, self._dec = _HD0815_CFG[self.preset]
        self.wavefold = float(np.clip(d_fl if wavefold is None else wavefold, 0.0, 1.0))
        self.bbd_mix = float(np.clip(d_bbd if bbd_mix is None else bbd_mix, 0.0, 0.9))
        self.drive = float(np.clip(d_dr if drive is None else drive, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wavefold": ParameterSpec("wavefold", 0.35, 0.0, 1.0),
            "bbd_mix": ParameterSpec("bbd_mix", 0.25, 0.0, 0.9),
            "drive": ParameterSpec("drive", 0.65, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.60,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _, f_hz, vel, pan, pitch in spans:
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=46.0,
                    f_sweep=195.0,
                    decay_s=self._dec,
                    drive=1.6 + 1.8 * self.drive,
                    fold=self.wavefold * 0.65,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s, vel, decay_s=self._dec * 0.65, snappy=0.82, drive=1.8, rng=rng
                )
            elif role in ("ch", "oh", "cymbal"):
                v = _metallic_hat_voice(
                    n_s,
                    vel,
                    decay_s=0.06 if role == "ch" else 0.35,
                    hp_hz=5800.0,
                    rng=rng,
                )
            else:
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(75.0, f_hz),
                    ratio=1.5 + 1.8 * self.wavefold,
                    mod_index=3.0 + 6.0 * self.wavefold,
                    decay_s=self._dec,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        # BBD-style dark slapback delay
        if self.bbd_mix > 1e-4 and total > 64:
            d_s = int(0.115 * SAMPLE_RATE)
            if d_s < total:
                wet = np.zeros_like(out)
                wet[0, d_s:] = _mono_lowpass(
                    out[1, : total - d_s], cutoff_hz=2600.0, resonance=0.15
                )
                wet[1, d_s:] = _mono_lowpass(
                    out[0, : total - d_s], cutoff_hz=2400.0, resonance=0.15
                )
                out = out + wet * self.bbd_mix * 0.65
        out = _norm_tanh(out, 1.0 + 2.6 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 20. DampfDrumSynth (DAMPF + RAND, MPL-2.0, DFAM/EDGE + Frankenstein)
# ---------------------------------------------------------------------------


_DAMPF_CFG: dict[str, tuple[float, float, float, float, bool]] = {
    # (vco2_ratio, fm_amt, cutoff_hz, noise_lvl, frankenstein)
    "dampfhammer": (1.5, 0.55, 1600.0, 0.25, False),
    "kesselpauke": (1.25, 0.35, 950.0, 0.15, False),
    "funkenflug": (2.73, 0.80, 4200.0, 0.45, True),
    "acid_kolben": (1.0, 0.20, 2200.0, 0.10, False),
    "motorblock": (1.41, 0.72, 1800.0, 0.35, True),
    "schmiede": (2.15, 0.85, 3400.0, 0.30, True),
    "rand_kick": (1.0, 0.25, 850.0, 0.12, False),
    "ebm_bass": (0.5, 0.30, 1400.0, 0.08, False),
    "metal_hats": (3.71, 0.92, 6800.0, 0.65, True),
    "breakcore": (2.33, 0.90, 4800.0, 0.50, True),
}


class DampfDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/DAMPF`` & ``RAND`` (MPL-2.0, in the spirit of
    Moog DFAM / Behringer EDGE): dual VCOs with FM & hard sync, noise, 24 dB
    ladder filter, fast pitch/VCF/VCA envelopes & Frankenstein wavefold mode."""

    def __init__(
        self,
        *,
        preset: str = "dampfhammer",
        fm_amount: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.42,
        noise_level: float | None = None,
        frankenstein: bool | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DAMPF_PRESETS)
        self._vco2_ratio, d_fm, d_cut, d_ns, d_fr = _DAMPF_CFG[self.preset]
        self.fm_amount = float(
            np.clip(d_fm if fm_amount is None else fm_amount, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(d_cut if cutoff_hz is None else cutoff_hz, 120.0, 12000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.noise_level = float(
            np.clip(d_ns if noise_level is None else noise_level, 0.0, 1.0)
        )
        self.frankenstein = d_fr if frankenstein is None else bool(frankenstein)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_amount": ParameterSpec("fm_amount", 0.55, 0.0, 1.0),
            "cutoff_hz": ParameterSpec("cutoff_hz", 1600.0, 120.0, 12000.0, unit="Hz"),
            "resonance": ParameterSpec("resonance", 0.42, 0.0, 0.92),
            "noise_level": ParameterSpec("noise_level", 0.25, 0.0, 1.0),
            "frankenstein": ParameterSpec("frankenstein", 0.0, 0.0, 1.0, step=1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.7,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.45,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _, f_hz, vel, pan, _ in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            p_env = np.exp(-t / 0.032)
            vca_env = np.exp(-t / (0.14 + 0.26 * vel))
            f1 = max(32.0, f_hz * 0.5) * (1.0 + 2.4 * p_env)
            f2 = f1 * self._vco2_ratio
            ph2 = 2.0 * math.pi * np.cumsum(f2) / float(SAMPLE_RATE)
            vco2 = (2.0 / math.pi) * np.arcsin(np.sin(ph2))  # triangle wave
            ph1 = (
                2.0 * math.pi * np.cumsum(f1) / float(SAMPLE_RATE)
                + (4.5 * self.fm_amount) * vco2
            )
            vco1 = oversampled_saturate(
                np.sin(ph1),
                lambda s: s + np.float32(0.35) * np.tanh(np.float32(2.5) * s),
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            raw = (
                0.65 * vco1 + 0.45 * vco2 + self.noise_level * rng.standard_normal(n_s)
            )
            if self.frankenstein:
                # Frankenstein monster wavefolder + sub membrane
                raw = np.sin(raw * 2.8) * 0.75 + 0.45 * np.sin(0.5 * ph1)
            cut = float(np.clip(self.cutoff_hz * (0.45 + 1.2 * vel), 140.0, 14000.0))
            filt = _mono_lowpass(raw, cutoff_hz=cut, resonance=self.resonance * 0.75)
            voice = apply_onset_micro_ramp(
                _norm_tanh(filt * vca_env, 1.5 + (1.2 if self.frankenstein else 0.0))
                * vel
                * 0.85,
                ramp_ms=0.8,
                sample_rate=SAMPLE_RATE,
            ).astype(np.float64)
            _mix_voice(out, voice, s0, pan=pan)

        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 21. Pilsner23DrumSynth (PILSNER-23, MPL-2.0, SOMA Pulsar-23-inspired)
# ---------------------------------------------------------------------------


class Pilsner23DrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/PILSNER-23`` (MPL-2.0, in the spirit of SOMA
    Pulsar-23): organismic semi-modular 4-voice drum machine (BD, BASS, SD,
    HHT) with cross-FM patching, chaotic Shaos modulation & raw drive."""

    def __init__(
        self,
        *,
        warp: float = 0.35,
        shaos: float = 0.25,
        drive: float = 0.55,
        fx_send: float = 0.28,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.warp = float(np.clip(warp, 0.0, 1.0))
        self.shaos = float(np.clip(shaos, 0.0, 1.0))
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.fx_send = float(np.clip(fx_send, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "warp": ParameterSpec("warp", 0.35, 0.0, 1.0),
            "shaos": ParameterSpec("shaos", 0.25, 0.0, 1.0),
            "drive": ParameterSpec("drive", 0.55, 0.0, 1.0),
            "fx_send": ParameterSpec("fx_send", 0.28, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.55,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _, f_hz, vel, pan, pitch in spans:
            role = _gm_drum_role(pitch)
            sh_jitter = 1.0 + self.shaos * rng.uniform(-0.14, 0.14)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=46.0 * sh_jitter,
                    f_sweep=220.0 * (1.0 + 0.6 * self.warp),
                    decay_s=0.38,
                    click=0.30,
                    drive=1.6 + 2.4 * self.drive,
                    fold=self.warp * 0.45,
                    rng=rng,
                )
            elif role in ("snare", "clap"):
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=170.0 * sh_jitter,
                    snappy=0.85,
                    drive=1.8 + self.drive,
                    rng=rng,
                )
            elif role in ("ch", "oh", "cymbal"):
                v = _metallic_hat_voice(
                    n_s,
                    vel,
                    decay_s=0.055 if role == "ch" else 0.32,
                    hp_hz=5600.0 * sh_jitter,
                    pitch_scale=1.0 + 0.5 * self.warp,
                    rng=rng,
                )
            else:
                # Pulsar-23 BASS / PERC acid-FM voice
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(55.0, f_hz * 0.5) * sh_jitter,
                    ratio=1.5 + 1.5 * self.warp,
                    mod_index=2.5 + 5.5 * self.warp,
                    decay_s=0.32,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        out = _church_room(out, mix=self.fx_send, decay_s=1.3, tone=0.45)
        out = _norm_tanh(out, 1.0 + 2.0 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 22. T000RDrumSynth (T000R, MPL-2.0, TR-1000-inspired)
# ---------------------------------------------------------------------------


class T000RDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/T000R`` (MPL-2.0, in the spirit of Roland
    TR-1000): 10-channel hybrid analog/digital rhythm machine with ``analog``,
    ``acht`` (808), ``neun`` (909), and ``digital`` modes, bit/rate crush & drive."""

    def __init__(
        self,
        *,
        mode: str = "analog",
        bits: float = 16.0,
        rate_div: int = 1,
        drive: float = 0.25,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.mode = _validate_choice("mode", mode, T000R_MODES)
        self.bits = float(np.clip(bits, 4.0, 16.0))
        self.rate_div = int(np.clip(rate_div, 1, 8))
        self.drive = float(np.clip(drive, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bits": ParameterSpec("bits", 16.0, 4.0, 16.0),
            "rate_div": ParameterSpec("rate_div", 1.0, 1.0, 8.0, step=1.0),
            "drive": ParameterSpec("drive", 0.25, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.65,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        is_808 = self.mode == "acht"
        is_909 = self.mode == "neun"
        is_dig = self.mode == "digital"
        for idx, (s0, n_s, _, _, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=43.0 if is_808 else (53.0 if is_909 else 48.0),
                    f_sweep=145.0 if is_808 else 210.0,
                    decay_s=0.62 if is_808 else 0.30,
                    click=0.14 if is_808 else 0.36,
                    drive=1.4 + 1.8 * self.drive,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=180.0 if is_808 else 205.0,
                    snappy=0.82 if is_909 else 0.70,
                    rng=rng,
                )
            elif role == "clap":
                v = _clap_voice(n_s, vel, bp_hz=1200.0 if is_808 else 1420.0, rng=rng)
            elif role == "rim":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False)
            elif role == "cowbell":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=True)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.042, hp_hz=7500.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.34, hp_hz=6800.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.75, hp_hz=5000.0, pitch_scale=1.2, rng=rng
                )
            else:
                f_t = {"tom_lo": 90.0, "tom_mid": 130.0, "tom_hi": 180.0}.get(
                    role, 150.0
                )
                v = _tom_voice(n_s, vel, f_base=f_t, decay_s=0.30, rng=rng)
            if is_dig or self.bits < 15.5 or self.rate_div > 1:
                v = _bit_rate_crush(
                    v,
                    min(self.bits, 10.0 if is_dig else self.bits),
                    max(self.rate_div, 2 if is_dig else 1),
                )
            _mix_voice(out, v, s0, pan=pan)

        out = _norm_tanh(out, 1.0 + 1.8 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 23. HerzrasenDrumSynth (HERZRASEN, MPL-2.0, Analog Rytm MKII-inspired)
# ---------------------------------------------------------------------------


class HerzrasenDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HERZRASEN`` (MPL-2.0, in the spirit of Elektron
    Analog Rytm MKII): 12-track/8-voice analog drum computer with per-voice
    overdrive, multimode filter, classic paired-track choke & master comp."""

    def __init__(
        self,
        *,
        overdrive: float = 0.42,
        filter_cutoff_hz: float = 9500.0,
        filter_res: float = 0.18,
        classic_choke: bool = True,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.overdrive = float(np.clip(overdrive, 0.0, 1.0))
        self.filter_cutoff_hz = float(np.clip(filter_cutoff_hz, 300.0, 18000.0))
        self.filter_res = float(np.clip(filter_res, 0.0, 0.85))
        self.classic_choke = bool(classic_choke)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "overdrive": ParameterSpec("overdrive", 0.42, 0.0, 1.0),
            "filter_cutoff_hz": ParameterSpec(
                "filter_cutoff_hz", 9500.0, 300.0, 18000.0, unit="Hz"
            ),
            "filter_res": ParameterSpec("filter_res", 0.18, 0.0, 0.85),
            "classic_choke": ParameterSpec("classic_choke", 1.0, 0.0, 1.0, step=1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.60,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = (
            _apply_hat_choke(spans, choker_pitches={42, 44}, choked_pitches={46})
            if self.classic_choke
            else {}
        )
        drv = 1.25 + 2.4 * self.overdrive
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=47.0,
                    f_sweep=190.0,
                    decay_s=0.38,
                    click=0.30,
                    drive=drv,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s, vel, f_shell1=190.0, snappy=0.78, drive=drv, rng=rng
                )
            elif role == "clap":
                v = _clap_voice(n_s, vel, drive=drv, rng=rng)
            elif role == "rim":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False)
            elif role == "cowbell":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=True)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.045, hp_hz=7200.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.34, hp_hz=6500.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.72, hp_hz=4800.0, pitch_scale=1.18, rng=rng
                )
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                f_t = {"tom_lo": 88.0, "tom_mid": 130.0, "tom_hi": 180.0}[role]
                v = _tom_voice(n_s, vel, f_base=f_t, decay_s=0.30, drive=drv, rng=rng)
            else:
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(90.0, f_hz),
                    ratio=1.85,
                    mod_index=4.2,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        out[0] = _mono_lowpass(
            out[0], cutoff_hz=self.filter_cutoff_hz, resonance=self.filter_res
        )
        out[1] = _mono_lowpass(
            out[1], cutoff_hz=self.filter_cutoff_hz, resonance=self.filter_res
        )
        out = _norm_tanh(out, 1.0 + 1.5 * self.overdrive)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 24. EndegelaendeDrumSynth (ENDEGELAENDE, MPL-2.0, Polyend Drums-inspired)
# ---------------------------------------------------------------------------


class EndegelaendeDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/ENDEGELAENDE`` (MPL-2.0, in the spirit of
    Polyend Drums): 8-track hybrid drum machine — 4 analog voices (KD, SD, TM,
    PC) + 4 digital metallic/percussion voices (CH, OH, CY, SP)."""

    def __init__(
        self,
        *,
        analog_drive: float = 0.35,
        digital_grit: float = 0.30,
        classic_choke: bool = True,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.analog_drive = float(np.clip(analog_drive, 0.0, 1.0))
        self.digital_grit = float(np.clip(digital_grit, 0.0, 1.0))
        self.classic_choke = bool(classic_choke)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "analog_drive": ParameterSpec("analog_drive", 0.35, 0.0, 1.0),
            "digital_grit": ParameterSpec("digital_grit", 0.30, 0.0, 1.0),
            "classic_choke": ParameterSpec("classic_choke", 1.0, 0.0, 1.0, step=1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.55,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = (
            _apply_hat_choke(spans, choker_pitches={42, 44}, choked_pitches={46})
            if self.classic_choke
            else {}
        )
        a_drv = 1.2 + 2.0 * self.analog_drive
        bits = 16.0 - 8.0 * self.digital_grit
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=49.0,
                    f_sweep=175.0,
                    decay_s=0.35,
                    drive=a_drv,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(
                    n_s, vel, f_shell1=195.0, snappy=0.75, drive=a_drv, rng=rng
                )
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                f_t = {"tom_lo": 94.0, "tom_mid": 136.0, "tom_hi": 186.0}[role]
                v = _tom_voice(n_s, vel, f_base=f_t, decay_s=0.28, drive=a_drv, rng=rng)
            elif role == "clap":
                v = _clap_voice(n_s, vel, drive=a_drv, rng=rng)
            elif role == "ch":
                v = _bit_rate_crush(
                    _metallic_hat_voice(n_s, vel, decay_s=0.045, hp_hz=7200.0, rng=rng),
                    bits,
                    1,
                )
            elif role == "oh":
                v = _bit_rate_crush(
                    _metallic_hat_voice(n_s, vel, decay_s=0.32, hp_hz=6400.0, rng=rng),
                    bits,
                    1,
                )
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _bit_rate_crush(
                    _metallic_hat_voice(n_s, vel, decay_s=0.68, hp_hz=4800.0, rng=rng),
                    bits,
                    1,
                )
            else:
                v = _bit_rate_crush(
                    _fm_perc_voice(
                        n_s,
                        vel,
                        carrier_hz=max(100.0, f_hz),
                        ratio=2.31,
                        mod_index=4.8,
                        rng=rng,
                    ),
                    bits,
                    1,
                )
            _mix_voice(out, v, s0, pan=pan)

        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 25. DauerwelleDrumSynth (DAUERWELLE, MPL-2.0, Alesis SR-16 + GATE '81)
# ---------------------------------------------------------------------------


_DAUER_CFG: dict[str, tuple[float, float, float]] = {
    # (gate_mix, gate_s, tape_drive)
    "init": (0.35, 0.22, 0.20),
    "neon_highway": (0.62, 0.28, 0.35),
    "synthwave_84": (0.55, 0.25, 0.30),
    "analog_punch": (0.25, 0.18, 0.40),
}


class DauerwelleDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/DAUERWELLE`` (MPL-2.0, in the spirit of Alesis
    SR-16): 12-pad 80s synthwave drum machine with big gated 80s drums,
    **GATE '81** gated reverb bus, **TAPE** bus saturation & velocity tone."""

    def __init__(
        self,
        *,
        kit: str = "neon_highway",
        gate_mix: float | None = None,
        gate_seconds: float | None = None,
        tape_drive: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.kit = _validate_choice("kit", kit, DAUERWELLE_KITS)
        d_gm, d_gs, d_td = _DAUER_CFG[self.kit]
        self.gate_mix = float(
            np.clip(d_gm if gate_mix is None else gate_mix, 0.0, 0.95)
        )
        self.gate_seconds = float(
            np.clip(d_gs if gate_seconds is None else gate_seconds, 0.06, 0.55)
        )
        self.tape_drive = float(
            np.clip(d_td if tape_drive is None else tape_drive, 0.0, 1.0)
        )

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gate_mix": ParameterSpec("gate_mix", 0.62, 0.0, 0.95),
            "gate_seconds": ParameterSpec("gate_seconds", 0.28, 0.06, 0.55, unit="s"),
            "tape_drive": ParameterSpec("tape_drive", 0.35, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.9,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.60,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        gate_bus = np.zeros_like(out)
        for idx, (s0, n_s, _, _, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            send_gate = 0.0
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=52.0,
                    f_sweep=175.0,
                    decay_s=0.32,
                    click=0.38,
                    drive=1.55,
                    rng=rng,
                )
                send_gate = 0.12
            elif role == "snare":
                v = _snare_voice(
                    n_s,
                    vel,
                    f_shell1=200.0,
                    f_shell2=360.0,
                    decay_s=0.24,
                    snappy=0.88,
                    drive=1.5,
                    rng=rng,
                )
                send_gate = 0.95
            elif role == "clap":
                v = _clap_voice(n_s, vel, decay_s=0.26, bp_hz=1380.0, rng=rng)
                send_gate = 0.85
            elif role == "cowbell":
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=True)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.045, hp_hz=7600.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.32, hp_hz=6800.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role == "cymbal":
                v = _metallic_hat_voice(
                    n_s, vel, decay_s=0.78, hp_hz=5200.0, pitch_scale=1.18, rng=rng
                )
                send_gate = 0.35
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                # Classic 80s Simmons/SR-16 pitched tom
                f_t = {"tom_lo": 82.0, "tom_mid": 122.0, "tom_hi": 175.0}[role]
                v = _tom_voice(
                    n_s,
                    vel,
                    f_base=f_t,
                    sweep_ratio=2.1,
                    decay_s=0.34,
                    drive=1.45,
                    rng=rng,
                )
                send_gate = 0.80
            else:
                v = _rim_cowbell_voice(n_s, vel, is_cowbell=False, pitch_scale=1.2)
                send_gate = 0.40
            # Soft hits are darker (DAUERWELLE dynamics)
            if vel < 0.85:
                v = _mono_lowpass(v, cutoff_hz=1800.0 + 10000.0 * vel, resonance=0.05)
            _mix_voice(out, v, s0, pan=pan)
            if send_gate > 0.0:
                _mix_voice(gate_bus, v * send_gate, s0, pan=pan)

        gated = (
            _gate81_reverb(gate_bus, mix=self.gate_mix, gate_s=self.gate_seconds)
            - gate_bus
        )
        out = _tape_saturate(out + gated, drive=self.tape_drive, wobble=0.03)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 26. SixMachinesDrumSynth (SIX_MACHINES, MPL-2.0)
# ---------------------------------------------------------------------------


class SixMachinesDrumSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/SIX_MACHINES`` (MPL-2.0, in the spirit of
    Elektron Syntakt / Model:Cycles & LXR-02): 6 macro-driven synthesized drum
    machines (KICK with tanh+sine wavefolder, SNARE, TOMS, FM, HATS, CLAP),
    ``warm`` / ``grit`` saturation & master DJ filter."""

    def __init__(
        self,
        *,
        sat_mode: str = "warm",
        drive: float = 0.35,
        kick_fold: float = 0.25,
        dj_filter: float = 0.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.sat_mode = _validate_choice("sat_mode", sat_mode, SIX_MACHINES_SAT_MODES)
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.kick_fold = float(np.clip(kick_fold, 0.0, 1.0))
        self.dj_filter = float(np.clip(dj_filter, -1.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "drive": ParameterSpec("drive", 0.35, 0.0, 1.0),
            "kick_fold": ParameterSpec("kick_fold", 0.25, 0.0, 1.0),
            "dj_filter": ParameterSpec("dj_filter", 0.0, -1.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        tl, out, total, spans = self._prepare_spans(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            release_s=0.55,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        choke_limits = _apply_hat_choke(
            spans, choker_pitches={42, 44}, choked_pitches={46}
        )
        for idx, (s0, n_s, _, f_hz, vel, pan, pitch) in enumerate(spans):
            role = _gm_drum_role(pitch)
            if role == "kick":
                v = _kick_voice(
                    n_s,
                    vel,
                    f_base=48.0,
                    f_sweep=185.0,
                    decay_s=0.35,
                    click=0.28,
                    drive=1.4 + 1.8 * self.drive,
                    fold=self.kick_fold,
                    rng=rng,
                )
            elif role == "snare":
                v = _snare_voice(n_s, vel, f_shell1=190.0, snappy=0.78, rng=rng)
            elif role == "clap":
                v = _clap_voice(n_s, vel, bp_hz=1300.0, rng=rng)
            elif role == "ch":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.048, hp_hz=7100.0, rng=rng)
            elif role == "oh":
                v = _metallic_hat_voice(n_s, vel, decay_s=0.30, hp_hz=6400.0, rng=rng)
                v = _truncate_with_fade(v, choke_limits.get(idx))
            elif role in ("tom_lo", "tom_mid", "tom_hi"):
                f_t = {"tom_lo": 92.0, "tom_mid": 134.0, "tom_hi": 184.0}[role]
                v = _tom_voice(n_s, vel, f_base=f_t, decay_s=0.28, rng=rng)
            else:
                v = _fm_perc_voice(
                    n_s,
                    vel,
                    carrier_hz=max(95.0, f_hz),
                    ratio=1.78,
                    mod_index=4.6,
                    rng=rng,
                )
            _mix_voice(out, v, s0, pan=pan)

        out = _dj_filter(out, self.dj_filter)
        if self.sat_mode == "grit":
            out = _asym_sat(out, self.drive)
        else:
            out = _norm_tanh(out, 1.0 + 2.2 * self.drive)
        return self._finalize(out * self.gain, cc_events, tl, total)
