"""SWTD Audio Analog / Classic / Bass / Lead Synthesizers (17 pure-Python engines).

Pure-Python/NumPy/SciPy ports of 17 ``swtdr34mz-afk`` analog, bass, lead, tape,
chip-drone, additive, FM-groovebox, and semi-modular synthesizers (upstream
MPL-2.0 and GPL-3.0, both compatible with ``vibewhl``'s GPL-3.0-or-later
license; zero samples, strictly lazy ``scipy`` imports):

1. ``PapageiSynth`` (PAPAGEI, MPL-2.0) — PPG 1002 Mk2-inspired monosynth with
   dual VCOs, sub-oscillator, ring modulation, 24 dB ladder & cross-routing
2. ``VorspielSynth`` (VORSPIEL, MPL-2.0) — Korg prologue-inspired polysynth with
   dual shaped VCOs, digital MULTI ENGINE (noise/2-op VPM FM/user), 2-pole drive
   filter, chorus/phaser & reverb
3. ``Ar5chSynth`` (AR5CH, MPL-2.0) — Toraiz AS-1-inspired groove monosynth with
   continuous-shape VCOs, triangle sub, 24 dB LP -> 12 dB HP, Poly Mod & BBD/phaser FX
4. ``HeulsuseSynth`` (HEULSUSE, GPL-3.0) — FRAKnoise Melancholytron-inspired
   melancholic tape keyboard (additive partials + body formants + shared tape transport)
5. ``GargoyleSynth`` (GARGOYLE-VST / GARGOYLE, GPL-3.0 / MPL-2.0) — 16-chip 8-bit
   dungeon drone synth (NES/GB/SMS/MD/Atari/OPL2/OPL3/PC/SID/SB + QUEST/RUNE/BITS/MELT)
6. ``Ba55Synth`` (BA-55-VST / BA-55, GPL-3.0 / MPL-2.0) — Erica Synths DB-01-inspired
   acid bassline with VCO+sub+noise, BBD detune, overdrive, 12 dB LP/BP SVF & filterbank FX
7. ``OberbuergermeisterSynth`` (OBERBUERGERMEISTER, MPL-2.0) — Sequential OB-6-inspired
   polysynth with continuous-shape VCOs, SEM 12 dB LP->Notch->HP->BP filter & X-Mod
8. ``DoppelkopfSynth`` (DOPPELKOPF, MPL-2.0) — Vermona PERfourMER MKII-inspired
   quad analog synthesizer (4 independent VCO + 24 dB ladder channels, FM/sync)
9. ``BrutkastenSynth`` (BRUTKASTEN, MPL-2.0) — Arturia PolyBrute 12-inspired morphing
   polysynth with Metalizer wavefolder, Steiner-Parker + ladder dual filters & A/B morph
10. ``PonyhofSynth`` (PONYHOF, MPL-2.0) — Behringer Poly D / 4-osc Minimoog-inspired
    paraphonic synth with 4 VCOs, 24 dB transistor ladder, Juno BBD chorus & distortion
11. ``Stablo9000Synth`` (STABLO9000, MPL-2.0) — Destiny+ Programma 900 2.0-inspired
    6-voice additive synth (odd/even/partials/tilt, 4-quadrant multiply, physics balls)
12. ``DiggatoniSynth`` (DIGGATONI, MPL-2.0) — Elektron Digitone II-inspired FM groovebox
    (FM Tone / FM Drum / Wavetone / Swarmer machines + 6 filter machines incl. comb)
13. ``SzpiegSynth`` (SZPIEG, MPL-2.0) — Casio CT-S300-inspired lo-fi toy keyboard
    (tinny harmonic/FM piano, battery sag, flaky jack crackle & hiss floor)
14. ``GelenkbusfahrerSynth`` (GELENKBUSFAHRER, MPL-2.0) — Donner Essential L1 /
    SH-101-inspired fader monosynth (single VCO + locked sub + 24 dB ladder + Space shimmer)
15. ``Fr4nkySynth`` (FR4NKY, MPL-2.0) — Modular monster synth lab stitching donor
    oscillators, filters, and diffusion/shimmer FX across SWTD donors
16. ``MatratzeSynth`` (Matratze, MPL-2.0) — Moog Matriarch-inspired 4-osc semi-modular
    para/poly synth with dual stereo 24 dB ladder filters & stereo BBD delay
17. ``Problem6Synth`` (PROBLEM-6-VST / PROBLEM-6, MPL-2.0) — Sequential Prophet-6-inspired
    7-voice polysynth with Poly Mod, 24 dB LP + 12 dB HP, vintage drift & dual FX
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import _rbj_lowpass_sos
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.aquanode_synths import (
    _adsr,
    _apply_liquid_lowpass,
    _apply_stereo_chorus,
    _AquanodeBaseSynth,
    _mix_voice,
    _sosfilt,
)
from vibewhl.instruments.aquanode_synths_ext import _biquad_bandpass_sos
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    ParameterSpec,
    note_gate_samples,
)
from vibewhl.instruments.swtd_physical import (
    _church_room,
    _mono_lowpass,
    _tape_saturate,
)

# ---------------------------------------------------------------------------
# Public preset / mode tuples (matched to upstream C/C++ source tables)
# ---------------------------------------------------------------------------

PAPAGEI_PRESETS: tuple[str, ...] = (
    "init",
    "schwarzwald",
    "morgenrot",
    "papageno",
)

VORSPIEL_MULTI_MODES: tuple[str, ...] = ("noise", "vpm", "user")

VORSPIEL_PRESETS: tuple[str, ...] = ("init", "poly", "pad", "bass")

AR5CH_PRESETS: tuple[str, ...] = (
    "init",
    "kellerboden",
    "hinterhof_lead",
    "nachtschicht",
)

HEULSUSE_PRESETS: tuple[str, ...] = (
    "someone_gone",
    "platform_nine",
    "valley_church",
    "eight_cellos",
    "everyone_left",
    "thousand_voices",
    "tape_runs_out",
    "piano_downstairs",
    "nobody_home",
    "snow_bells",
    "night_shift",
    "clockwork_heart",
)

GARGOYLE_CHIPS: tuple[str, ...] = (
    "torchlight",
    "crypt_choir",
    "bone_flute",
    "iron_golem",
    "dragon_horn",
    "pokey_curse",
    "rusted_gate",
    "stone_organ",
    "adlib_hall",
    "mage_tower",
    "pc_speaker",
    "sid_ritual",
    "hydra",
    "skeleton",
    "wind_of_abyss",
    "spellbook",
)

BA55_PRESETS: tuple[str, ...] = (
    "ba55",
    "acidlin",
    "sqracid",
    "drone",
    "bpzap",
    "dirty",
    "roller",
    "swarm",
    "fmgrit",
    "wobbler",
)

BA55_FILTER_MODES: tuple[str, ...] = ("lp", "bp")

OBERBUERGERMEISTER_PRESETS: tuple[str, ...] = (
    "brassy_things",
    "rathaus_brass",
    "amtsblatt_pad",
    "stadtrat_bass",
)

DOPPELKOPF_MODES: tuple[str, ...] = ("unison", "duo", "poly", "round_robin")

DOPPELKOPF_PRESETS: tuple[str, ...] = (
    "init",
    "round_table",
    "four_winds",
    "stammtisch_bass",
)

BRUTKASTEN_PRESETS: tuple[str, ...] = (
    "init",
    "brut_poly",
    "morph_cathedral",
    "brute_bass",
)

PONYHOF_PRESETS: tuple[str, ...] = (
    "init",
    "nachtritt",
    "morgennebel",
    "hufschlag",
)

STABLO9000_PRESETS: tuple[str, ...] = (
    "init",
    "glass_choir",
    "perelman_drift",
    "fortran_bass",
)

DIGGATONI_MACHINES: tuple[str, ...] = ("fm_tone", "fm_drum", "wavetone", "swarmer")

DIGGATONI_FILTERS: tuple[str, ...] = (
    "multi",
    "lp4",
    "legacy",
    "comb_minus",
    "comb_plus",
    "eq",
)

DIGGATONI_PRESETS: tuple[str, ...] = ("init", "poly", "pad", "bass")

GELENKBUSFAHRER_PRESETS: tuple[str, ...] = (
    "init",
    "gelenk_lead",
    "rubber_bass",
    "night_bus",
)

FR4NKY_PRESETS: tuple[str, ...] = (
    "init",
    "stitched_pad",
    "igor_bass",
    "poly_mod_bells",
    "voltage_lead",
    "bolted_strings",
    "bride_choir",
    "acid_lab_rat",
)

MATRATZE_FILTER_MODES: tuple[str, ...] = ("stereo", "parallel", "series")

MATRATZE_PRESETS: tuple[str, ...] = (
    "init",
    "deep_matron",
    "federkern",
    "bettkante_bass",
    "daunendecke",
    "ring_der_nacht",
    "nebelbank",
)

PROBLEM6_PRESETS: tuple[str, ...] = (
    "poly_pad",
    "brass_6",
    "sync_lead",
    "fat_bass",
    "pm_bells",
    "soft_keys",
    "strings",
    "sweep_pad",
    "unison_lead",
    "vintage_keys",
)


# ---------------------------------------------------------------------------
# Shared vectorized SWTD DSP primitives (pure NumPy + lazy SciPy)
# ---------------------------------------------------------------------------


def _validate_choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    key = value.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in allowed:
        raise ParameterValidationError(
            f"Unknown {name} {value!r}; expected one of {', '.join(allowed)}"
        )
    return key


def _polyblep_residual(t: np.ndarray, dt: np.ndarray | float) -> np.ndarray:
    """Vectorized 2nd-order PolyBLEP anti-aliasing correction."""
    out = np.zeros_like(t, dtype=np.float64)
    dt_safe = np.maximum(dt, 1e-7)
    m1 = t < dt_safe
    if np.any(m1):
        u = t[m1] / (dt_safe[m1] if np.ndim(dt_safe) else dt_safe)
        out[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - dt_safe)
    if np.any(m2):
        u = (t[m2] - 1.0) / (dt_safe[m2] if np.ndim(dt_safe) else dt_safe)
        out[m2] = u * u + u + u + 1.0
    return out


def _polyblep_saw_1x(phase_01: np.ndarray, inc: np.ndarray | float) -> np.ndarray:
    t = np.remainder(phase_01, 1.0)
    return (2.0 * t - 1.0) - _polyblep_residual(t, inc)


def _polyblep_pulse_1x(
    phase_01: np.ndarray, inc: np.ndarray | float, pw: np.ndarray | float = 0.5
) -> np.ndarray:
    t = np.remainder(phase_01, 1.0)
    pw_c = np.clip(pw, 0.04, 0.96)
    y = np.where(t < pw_c, 1.0, -1.0)
    y += _polyblep_residual(t, inc)
    y -= _polyblep_residual(np.remainder(t - pw_c, 1.0), inc)
    return y - (2.0 * pw_c - 1.0)


def _upsample_phase_linear(
    phase_01: np.ndarray, inc: np.ndarray | float, factor: int
) -> tuple[np.ndarray, np.ndarray | float]:
    n = phase_01.shape[0]
    ph = np.asarray(phase_01, dtype=np.float64)
    if n > 1 and float(np.min(np.diff(ph))) < -0.5:
        ph = np.unwrap(ph * (2.0 * math.pi)) / (2.0 * math.pi)
    base_idx = np.arange(n, dtype=np.float64)
    os_idx = np.arange(n * factor, dtype=np.float64) / float(factor)
    ph_os = np.interp(os_idx, base_idx, ph)
    inc_last = (
        float(inc[-1]) if isinstance(inc, np.ndarray) and inc.size > 0 else float(inc)
    )
    tail_start = (n - 1) * factor
    if tail_start < n * factor:
        ph_os[tail_start:] = ph[-1] + (
            np.arange(n * factor - tail_start, dtype=np.float64)
            * (inc_last / float(factor))
        )
    if isinstance(inc, np.ndarray):
        inc_os: np.ndarray | float = np.interp(os_idx, base_idx, inc) / float(factor)
    else:
        inc_os = float(inc) / float(factor)
    return ph_os, inc_os


def _polyblep_saw_4x_kernel(
    ph: np.ndarray,
    inc_arr: np.ndarray,
    inc_scalar: float,
    inc_is_arr: bool,
) -> np.ndarray:
    """Fused 4x phase interpolation + PolyBLEP sawtooth kernel (zero intermediate arrays)."""
    n = ph.shape[0]
    n_os = n * 4
    out = np.empty(n_os, dtype=np.float32)
    inv_4 = 0.25
    for i in range(n):
        p0 = ph[i]
        d0 = inc_arr[i] if inc_is_arr else inc_scalar
        if i + 1 < n:
            p1 = ph[i + 1]
            dp = p1 - p0
            if dp < -0.5:
                dp += 1.0
            d1 = inc_arr[i + 1] if inc_is_arr else inc_scalar
        else:
            dp = d0
            d1 = d0
        dd = d1 - d0
        base = i * 4
        for j in range(4):
            frac = j * inv_4
            t = p0 + dp * frac
            t = t - math.floor(t)
            dt = (d0 + dd * frac) * inv_4
            dt = max(dt, 1e-7)
            y = 2.0 * t - 1.0
            if t < dt:
                u = t / dt
                y -= u + u - u * u - 1.0
            elif t > 1.0 - dt:
                u = (t - 1.0) / dt
                y -= u * u + u + u + 1.0
            out[base + j] = np.float32(y)
    return out


def _polyblep_pulse_4x_kernel(
    ph: np.ndarray,
    inc_arr: np.ndarray,
    inc_scalar: float,
    inc_is_arr: bool,
    pw_arr: np.ndarray,
    pw_scalar: float,
    pw_is_arr: bool,
) -> np.ndarray:
    """Fused 4x phase interpolation + PolyBLEP pulse kernel (zero intermediate arrays)."""
    n = ph.shape[0]
    n_os = n * 4
    out = np.empty(n_os, dtype=np.float32)
    inv_4 = 0.25
    for i in range(n):
        p0 = ph[i]
        d0 = inc_arr[i] if inc_is_arr else inc_scalar
        w0 = pw_arr[i] if pw_is_arr else pw_scalar
        if i + 1 < n:
            p1 = ph[i + 1]
            dp = p1 - p0
            if dp < -0.5:
                dp += 1.0
            d1 = inc_arr[i + 1] if inc_is_arr else inc_scalar
            w1 = pw_arr[i + 1] if pw_is_arr else pw_scalar
        else:
            dp = d0
            d1 = d0
            w1 = w0
        dd = d1 - d0
        dw = w1 - w0
        base = i * 4
        for j in range(4):
            frac = j * inv_4
            t = p0 + dp * frac
            t = t - math.floor(t)
            dt = (d0 + dd * frac) * inv_4
            dt = max(dt, 1e-7)
            pw_c = w0 + dw * frac
            if pw_c < 0.04:
                pw_c = 0.04
            elif pw_c > 0.96:
                pw_c = 0.96
            y = 1.0 if t < pw_c else -1.0
            if t < dt:
                u = t / dt
                y += u + u - u * u - 1.0
            elif t > 1.0 - dt:
                u = (t - 1.0) / dt
                y += u * u + u + u + 1.0
            t2 = t - pw_c
            if t2 < 0.0:
                t2 += 1.0
            if t2 < dt:
                u = t2 / dt
                y -= u + u - u * u - 1.0
            elif t2 > 1.0 - dt:
                u = (t2 - 1.0) / dt
                y -= u * u + u + u + 1.0
            out[base + j] = np.float32(y - (2.0 * pw_c - 1.0))
    return out


def _supersaw_4x_kernel(
    freqs: np.ndarray,
    phases0: np.ndarray,
    gains: np.ndarray,
    n_os: int,
    sr_os: float,
) -> np.ndarray:
    """Fused 4x oversampled multi-voice supersaw oscillator bank before single decimation."""
    out = np.zeros(n_os, dtype=np.float32)
    inv_sr_os = 1.0 / sr_os
    n_saws = freqs.shape[0]
    for k in range(n_saws):
        dt = freqs[k] * inv_sr_os
        dt = max(dt, 1e-7)
        inv_dt = 1.0 / dt
        one_m_dt = 1.0 - dt
        g = gains[k]
        ph = phases0[k]
        ph = ph - math.floor(ph)
        for i in range(n_os):
            y = 2.0 * ph - 1.0
            if ph < dt:
                u = ph * inv_dt
                y -= u + u - u * u - 1.0
            elif ph > one_m_dt:
                u = (ph - 1.0) * inv_dt
                y -= u * u + u + u + 1.0
            out[i] += np.float32(y * g)
            ph += dt
            if ph >= 1.0:
                ph -= 1.0
    return out


def _decimate_4x(out_os: np.ndarray, n: int) -> np.ndarray:
    import soxr

    down = soxr.resample(
        np.ascontiguousarray(out_os, dtype=np.float32),
        SAMPLE_RATE * 4,
        SAMPLE_RATE,
        quality="MQ",
    ).astype(np.float64)
    if down.shape[0] < n:
        if down.ndim == 1:
            down = np.pad(down, (0, n - down.shape[0]))
        else:
            down = np.pad(down, ((0, n - down.shape[0]), (0, 0)))
    return down[:n]


def _polyblep_saw_4x_raw(phase_01: np.ndarray, inc: np.ndarray | float) -> np.ndarray:
    from vibewhl.core.dsp import _get_jit_kernel

    kernel = _get_jit_kernel(_polyblep_saw_4x_kernel)
    if kernel is not _polyblep_saw_4x_kernel:
        ph = np.ascontiguousarray(phase_01, dtype=np.float64)
        if isinstance(inc, np.ndarray):
            inc_arr = np.ascontiguousarray(inc, dtype=np.float64)
            return np.asarray(kernel(ph, inc_arr, 0.0, True), dtype=np.float32)
        return np.asarray(
            kernel(ph, np.empty(1, dtype=np.float64), float(inc), False),
            dtype=np.float32,
        )
    ph_os, inc_os = _upsample_phase_linear(phase_01, inc, 4)
    return _polyblep_saw_1x(ph_os, inc_os).astype(np.float32)


def _polyblep_pulse_4x_raw(
    phase_01: np.ndarray, inc: np.ndarray | float, pw: np.ndarray | float = 0.5
) -> np.ndarray:
    from vibewhl.core.dsp import _get_jit_kernel

    kernel = _get_jit_kernel(_polyblep_pulse_4x_kernel)
    if kernel is not _polyblep_pulse_4x_kernel:
        ph = np.ascontiguousarray(phase_01, dtype=np.float64)
        inc_is_arr = isinstance(inc, np.ndarray)
        inc_arr = (
            np.ascontiguousarray(inc, dtype=np.float64)
            if inc_is_arr
            else np.empty(1, dtype=np.float64)
        )
        inc_scalar = 0.0 if inc_is_arr else float(inc)
        pw_is_arr = isinstance(pw, np.ndarray)
        pw_arr = (
            np.ascontiguousarray(pw, dtype=np.float64)
            if pw_is_arr
            else np.empty(1, dtype=np.float64)
        )
        pw_scalar = 0.5 if pw_is_arr else float(pw)
        return np.asarray(
            kernel(ph, inc_arr, inc_scalar, inc_is_arr, pw_arr, pw_scalar, pw_is_arr),
            dtype=np.float32,
        )
    ph_os, inc_os = _upsample_phase_linear(phase_01, inc, 4)
    n = phase_01.shape[0]
    if isinstance(pw, np.ndarray):
        base_idx = np.arange(n, dtype=np.float64)
        os_idx = np.arange(n * 4, dtype=np.float64) * 0.25
        pw_os: np.ndarray | float = np.interp(os_idx, base_idx, pw)
    else:
        pw_os = pw
    return _polyblep_pulse_1x(ph_os, inc_os, pw_os).astype(np.float32)


def _polyblep_saw(phase_01: np.ndarray, inc: np.ndarray | float) -> np.ndarray:
    n = phase_01.shape[0]
    max_inc = (
        float(np.max(np.abs(inc)))
        if isinstance(inc, np.ndarray) and inc.size > 0
        else abs(float(inc))
    )
    if n >= 8 and max_inc > 0.012:
        return _decimate_4x(_polyblep_saw_4x_raw(phase_01, inc), n)
    return _polyblep_saw_1x(phase_01, inc)


def _polyblep_pulse(
    phase_01: np.ndarray, inc: np.ndarray | float, pw: np.ndarray | float = 0.5
) -> np.ndarray:
    n = phase_01.shape[0]
    max_inc = (
        float(np.max(np.abs(inc)))
        if isinstance(inc, np.ndarray) and inc.size > 0
        else abs(float(inc))
    )
    if n >= 8 and max_inc > 0.012:
        return _decimate_4x(_polyblep_pulse_4x_raw(phase_01, inc, pw), n)
    return _polyblep_pulse_1x(phase_01, inc, pw)


def _triangle_wave(phase_01: np.ndarray) -> np.ndarray:
    t = np.remainder(phase_01, 1.0)
    return 1.0 - 4.0 * np.abs(t - 0.5)


def _morph_wave_1x(
    phase_01: np.ndarray,
    inc: np.ndarray | float,
    shape: float,
    pw: np.ndarray | float = 0.5,
) -> np.ndarray:
    """Evaluate continuous VCO morph directly at the caller's sample rate."""
    s = float(np.clip(shape, 0.0, 1.0))
    if s <= 0.5:
        a = s * 2.0
        if a <= 1e-6:
            return _triangle_wave(phase_01)
        if a >= 1.0 - 1e-6:
            return _polyblep_saw_1x(phase_01, inc)
        return (1.0 - a) * _triangle_wave(phase_01) + a * _polyblep_saw_1x(
            phase_01, inc
        )
    a = (s - 0.5) * 2.0
    if a <= 1e-6:
        return _polyblep_saw_1x(phase_01, inc)
    if a >= 1.0 - 1e-6:
        return _polyblep_pulse_1x(phase_01, inc, pw)
    return (1.0 - a) * _polyblep_saw_1x(phase_01, inc) + a * _polyblep_pulse_1x(
        phase_01, inc, pw
    )


def _nyquist_pm_scale(carrier_hz: float, mod_hz: float, depth: float) -> float:
    """Smoothly roll off PM depth as Carson bandwidth approaches Nyquist."""
    nyq = 0.45 * float(SAMPLE_RATE)
    bw = abs(carrier_hz) + (abs(depth) + 1.0) * abs(mod_hz)
    if bw <= nyq or abs(depth) <= 1e-9 or abs(mod_hz) <= 1e-9:
        return 1.0
    avail = max(0.0, nyq - abs(carrier_hz))
    max_depth = max(0.0, avail / abs(mod_hz) - 0.5)
    return float(np.clip(max_depth / abs(depth), 0.0, 1.0))


def _xmod_morph_pair_4x(
    freq_hz: float,
    n: int,
    *,
    mod_freq_hz: float,
    mod_shape: float,
    carrier_shape: float,
    pm_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize modulator and phase-modulated carrier at 4x with instantaneous phase increment."""
    if n <= 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    if abs(pm_depth) <= 1e-6:
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        o2 = _morph_wave(mod_freq_hz * t, mod_freq_hz / SAMPLE_RATE, mod_shape)
        o1 = _morph_wave(freq_hz * t, freq_hz / SAMPLE_RATE, carrier_shape)
        return o1, o2
    os_factor = 4
    sr_os = float(SAMPLE_RATE * os_factor)
    n_os = n * os_factor
    t_os = np.arange(n_os, dtype=np.float64) / sr_os
    o2_os = _morph_wave_1x(mod_freq_hz * t_os, mod_freq_hz / sr_os, mod_shape)
    nyq_scale = _nyquist_pm_scale(freq_hz, mod_freq_hz, pm_depth * 2.0 * math.pi)
    ph1_os = freq_hz * t_os + (pm_depth * nyq_scale) * o2_os
    inc1_os = np.diff(ph1_os, prepend=ph1_os[0] - freq_hz / sr_os)
    o1_os = _morph_wave_1x(ph1_os, inc1_os, carrier_shape)
    pair_os = np.empty((n_os, 2), dtype=np.float32)
    pair_os[:, 0] = o1_os
    pair_os[:, 1] = o2_os
    pair = _decimate_4x(pair_os, n)
    return pair[:, 0], pair[:, 1]


def _pm_sine_4x(
    freq_hz: float,
    n: int,
    *,
    mod_ratio: float,
    fm_depth: float,
    mod_env_decay: float,
    env_floor: float = 0.25,
) -> np.ndarray:
    """Synthesize 4x-oversampled phase-modulated sine with Nyquist bandwidth rolloff."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    os_factor = 4
    sr_os = float(SAMPLE_RATE * os_factor)
    t_os = np.arange(n * os_factor, dtype=np.float64) / sr_os
    mod_hz = freq_hz * mod_ratio
    eff_depth = fm_depth * _nyquist_pm_scale(freq_hz, mod_hz, fm_depth)
    mod_env = np.exp(-t_os * mod_env_decay)
    mod = (
        np.sin(2.0 * math.pi * mod_hz * t_os)
        * eff_depth
        * (env_floor + (1.0 - env_floor) * mod_env)
    )
    sig_os = np.sin(2.0 * math.pi * freq_hz * t_os + mod)
    return _decimate_4x(sig_os.astype(np.float32), n)


def _morph_wave(
    phase_01: np.ndarray,
    inc: np.ndarray | float,
    shape: float,
    pw: np.ndarray | float = 0.5,
) -> np.ndarray:
    """Continuous analog VCO morph: 0.0=tri/sine -> 0.5=saw -> 1.0=pulse."""
    s = float(np.clip(shape, 0.0, 1.0))
    if s <= 0.5:
        a = s * 2.0
        if a <= 1e-6:
            return _triangle_wave(phase_01)
        if a >= 1.0 - 1e-6:
            return _polyblep_saw(phase_01, inc)
        return (1.0 - a) * _triangle_wave(phase_01) + a * _polyblep_saw(phase_01, inc)
    a = (s - 0.5) * 2.0
    if a <= 1e-6:
        return _polyblep_saw(phase_01, inc)
    if a >= 1.0 - 1e-6:
        return _polyblep_pulse(phase_01, inc, pw)
    n = phase_01.shape[0]
    max_inc = (
        float(np.max(np.abs(inc)))
        if isinstance(inc, np.ndarray) and inc.size > 0
        else abs(float(inc))
    )
    if n >= 8 and max_inc > 0.012:
        # Batch saw + pulse at 4x before a single decimation pass
        mixed_4x = np.float32(1.0 - a) * _polyblep_saw_4x_raw(
            phase_01, inc
        ) + np.float32(a) * _polyblep_pulse_4x_raw(phase_01, inc, pw)
        return _decimate_4x(mixed_4x, n)
    return (1.0 - a) * _polyblep_saw_1x(phase_01, inc) + a * _polyblep_pulse_1x(
        phase_01, inc, pw
    )


def _supersaw(
    freq_hz: float,
    n: int,
    detune: float,
    mix: float,
    rng: np.random.Generator,
    *,
    n_saws: int = 7,
) -> np.ndarray:
    """JP-8080 / Hypersaw detuned sawtooth stack synthesized at 4x and downsampled via soxr."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    ratios_7 = (
        -0.11002313,
        -0.06288439,
        -0.01952356,
        0.0,
        0.01991221,
        0.06216538,
        0.10745242,
    )
    ratios = ratios_7[: max(3, min(7, n_saws))]
    det = float(np.clip(detune, 0.0, 1.0)) * 0.45
    side_gain = float(np.clip(mix, 0.0, 1.0)) * 0.72
    center_gain = 1.0 - 0.35 * float(np.clip(mix, 0.0, 1.0))
    os_factor = 4
    sr_os = float(SAMPLE_RATE * os_factor)
    n_os = n * os_factor
    freqs = np.array(
        [max(12.0, freq_hz * (1.0 + r * det)) for r in ratios], dtype=np.float64
    )
    phases0 = np.array([float(rng.uniform(0.0, 1.0)) for _ in ratios], dtype=np.float64)
    gains = np.array(
        [
            center_gain if r == 0.0 else side_gain / max(1, len(ratios) - 1)
            for r in ratios
        ],
        dtype=np.float64,
    )
    from vibewhl.core.dsp import _get_jit_kernel

    kernel = _get_jit_kernel(_supersaw_4x_kernel)
    if kernel is not _supersaw_4x_kernel:
        out_os = np.asarray(
            kernel(freqs, phases0, gains, n_os, sr_os), dtype=np.float32
        )
    else:
        t = np.arange(n_os, dtype=np.float64) / sr_os
        out_os_f64 = np.zeros(n_os, dtype=np.float64)
        for k in range(len(ratios)):
            ph = phases0[k] + freqs[k] * t
            w = _polyblep_saw_1x(ph, freqs[k] / sr_os)
            out_os_f64 += w * gains[k]
        out_os = out_os_f64.astype(np.float32)
    if n < 8:
        return out_os[::os_factor][:n].astype(np.float64)
    return _decimate_4x(out_os, n)


def _wavefold(sig: np.ndarray, amount: float) -> np.ndarray:
    """Buchla/Metalizer/Labyrinth sine wavefolder with 4x oversampling."""
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 1e-4:
        return sig
    from vibewhl.core.dsp import oversampled_process

    arr = np.asarray(sig, dtype=np.float32)
    is_1d = arr.ndim == 1
    if arr.size == 0:
        return np.asarray(sig, dtype=np.float64)
    arr_2d = arr[np.newaxis, :] if is_1d else arr
    drive = np.float32((1.0 + amt * 5.5) * (0.5 * math.pi))
    scale = np.float32(1.0 / (1.0 + 0.25 * amt))

    def _fold_fn(up: np.ndarray) -> np.ndarray:
        return np.sin(up * drive) * scale

    os_factor = 8 if amt > 0.35 else 4
    out_2d = oversampled_process(
        arr_2d,
        _fold_fn,
        oversample=os_factor,
        quality="HQ",
        frames_first=True,
        chunk_size=65536,
    )
    out = out_2d[0] if is_1d else out_2d
    return out.astype(np.float64, copy=False)


def _biquad_highpass_sos(cutoff_hz: float, q: float = 0.707) -> np.ndarray:
    fc = float(np.clip(cutoff_hz, 18.0, SAMPLE_RATE * 0.44))
    w0 = 2.0 * math.pi * fc / float(SAMPLE_RATE)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.35, float(q)))
    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64
    )


def _highpass_12db(
    sig: np.ndarray, cutoff_hz: float, resonance: float = 0.05
) -> np.ndarray:
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size == 0 or (arr.ndim > 0 and arr.shape[-1] == 0):
        return arr.copy()
    fc = float(np.clip(cutoff_hz, 18.0, SAMPLE_RATE * 0.44))
    if fc <= 22.0 and resonance <= 0.05:
        return arr
    q = 0.65 + 4.0 * (float(np.clip(resonance, 0.0, 0.9)) ** 1.5)
    sos = _biquad_highpass_sos(fc, q)
    return _sosfilt(sos, arr, axis=-1)


def _sem_filter(
    sig: np.ndarray,
    cutoff_hz: float,
    resonance: float,
    morph: float = 0.0,
    *,
    bandpass: bool = False,
) -> np.ndarray:
    """Oberheim SEM 12 dB state-variable filter (0=LP, 0.5=Notch, 1.0=HP, or BP)."""
    arr = np.asarray(sig, dtype=np.float64)
    fc = float(np.clip(cutoff_hz, 35.0, SAMPLE_RATE * 0.43))
    q = 0.65 + 6.0 * (float(np.clip(resonance, 0.0, 0.92)) ** 1.5)
    if bandpass:
        sos_bp = _biquad_bandpass_sos(fc, q)
        return _sosfilt(sos_bp, arr, axis=-1)
    m = float(np.clip(morph, 0.0, 1.0))
    lp = _sosfilt(_rbj_lowpass_sos(fc, q), arr, axis=-1)
    if m <= 1e-3:
        return lp
    hp = _sosfilt(_biquad_highpass_sos(fc, q), arr, axis=-1)
    if m >= 0.999:
        return hp
    if m <= 0.5:
        a = m * 2.0
        return (1.0 - 0.5 * a) * lp + (0.5 * a) * hp
    a = (m - 0.5) * 2.0
    return (0.5 * (1.0 - a)) * lp + (0.5 + 0.5 * a) * hp


def _ladder_filter(
    sig: np.ndarray,
    cutoff_hz: float,
    resonance: float,
    *,
    drive: float = 1.0,
    poles: int = 4,
) -> np.ndarray:
    """Transistor/OTA resonant ladder filter (2-pole or 4-pole) with drive saturation."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        res = _apply_liquid_lowpass(
            arr[None, :],
            cutoff_hz=cutoff_hz,
            resonance=resonance,
            poles=poles,
            drive=drive,
        )[0]
        return res.astype(np.float64)
    res = _apply_liquid_lowpass(
        arr, cutoff_hz=cutoff_hz, resonance=resonance, poles=poles, drive=drive
    )
    return res.astype(np.float64)


def _comb_filter(
    sig: np.ndarray,
    freq_hz: float,
    feedback: float = 0.72,
    *,
    invert: bool = False,
) -> np.ndarray:
    """Fractional-delay tuned comb resonator (Layer 1 core.dsp)."""
    from vibewhl.core.dsp import fractional_comb_filter

    delay_samples = float(SAMPLE_RATE) / max(30.0, float(freq_hz))
    fb = float(np.clip(feedback, 0.0, 0.92)) * (-1.0 if invert else 1.0)
    return fractional_comb_filter(sig, delay_samples, fb).astype(np.float64)


def _stereo_delay(
    stereo: np.ndarray,
    *,
    delay_ms: float = 240.0,
    feedback: float = 0.35,
    mix: float = 0.25,
    ping_pong: bool = True,
    damping_hz: float = 5500.0,
) -> np.ndarray:
    """Vectorized stereo / ping-pong / BBD delay with damping."""
    arr = np.asarray(stereo, dtype=np.float32)
    m = float(np.clip(mix, 0.0, 0.95))
    if m <= 1e-4 or arr.shape[1] < 32:
        return arr
    n = arr.shape[1]
    d_l = max(8, round(float(np.clip(delay_ms, 8.0, 1200.0)) * 0.001 * SAMPLE_RATE))
    d_r = max(8, round(d_l * (1.25 if ping_pong else 1.03)))
    fb = float(np.clip(feedback, 0.0, 0.85))
    wet = np.zeros((2, n), dtype=np.float32)
    chunk = 32768
    g = 1.0
    for tap in range(1, 7):
        off_l = tap * d_l
        off_r = tap * d_r
        gf = np.float32(g)
        if off_l < n:
            src_l = arr[1 if (ping_pong and tap % 2 == 1) else 0]
            for start in range(off_l, n, chunk):
                end = min(n, start + chunk)
                wet[0, start:end] += gf * src_l[start - off_l : end - off_l]
        if off_r < n:
            src_r = arr[0 if (ping_pong and tap % 2 == 1) else 1]
            for start in range(off_r, n, chunk):
                end = min(n, start + chunk)
                wet[1, start:end] += gf * src_r[start - off_r : end - off_r]
        g *= fb
    from vibewhl.instruments.aquanode_synths import _chunked_stereo_rbj_lowpass

    wet = _chunked_stereo_rbj_lowpass(
        wet, cutoff_hz=damping_hz, resonance=0.04, poles=4, chunk_size=chunk
    )
    dry_g = np.float32(1.0 - 0.35 * m)
    wet_g = np.float32(m)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        wet[:, start:end] = dry_g * arr[:, start:end] + wet_g * wet[:, start:end]
    return wet


def _stereo_phaser(
    stereo: np.ndarray, *, rate_hz: float = 0.45, depth: float = 0.5, mix: float = 0.3
) -> np.ndarray:
    """Stereo modulated notch/allpass-style phaser."""
    m = float(np.clip(mix, 0.0, 0.9))
    if m <= 1e-4 or stereo.shape[1] < 32:
        return stereo
    n = stereo.shape[1]
    idx = np.arange(n, dtype=np.float64)
    t = idx / float(SAMPLE_RATE)
    d_ms = 1.8 + 2.2 * float(np.clip(depth, 0.0, 1.0))
    lfo_l = 0.5 * (1.0 + np.sin(2.0 * math.pi * float(rate_hz) * t))
    lfo_r = 0.5 * (1.0 + np.sin(2.0 * math.pi * float(rate_hz) * t + 0.5 * math.pi))
    pos_l = np.clip(idx - (0.4 + d_ms * lfo_l) * 0.001 * SAMPLE_RATE, 0.0, float(n - 1))
    pos_r = np.clip(idx - (0.4 + d_ms * lfo_r) * 0.001 * SAMPLE_RATE, 0.0, float(n - 1))
    wet = np.empty_like(stereo, dtype=np.float64)
    wet[0] = np.interp(pos_l, idx, stereo[0])
    wet[1] = np.interp(pos_r, idx, stereo[1])
    return (1.0 - 0.5 * m) * stereo - 0.5 * m * wet


def _bitcrush(sig: np.ndarray, bits: float = 8.0, rate_div: int = 1) -> np.ndarray:
    """In-tune bit depth and sample-rate reduction with anti-aliasing LP pre-filter."""
    arr = np.asarray(sig, dtype=np.float64)
    b = float(np.clip(bits, 1.0, 16.0))
    if b < 15.5:
        levels = float(2.0 ** (b - 1.0))
        arr = np.round(arr * levels) / levels
    div = max(1, int(rate_div))
    if div > 1 and arr.shape[-1] >= div:
        from scipy.signal import butter, sosfilt

        n = arr.shape[-1]
        aa_fc = float(
            np.clip(0.45 * float(SAMPLE_RATE) / float(div), 25.0, SAMPLE_RATE * 0.44)
        )
        sos_aa = butter(
            4, aa_fc / (0.5 * float(SAMPLE_RATE)), btype="low", output="sos"
        )
        arr = np.asarray(sosfilt(sos_aa, arr, axis=-1), dtype=np.float64)
        held = np.repeat(arr[..., ::div], div, axis=-1)[..., :n]
        arr = held
    return arr


def _soft_clip(sig: np.ndarray, drive: float = 1.0) -> np.ndarray:
    d = max(0.05, float(drive))
    if d <= 1.01:
        return np.asarray(sig, dtype=np.float64)
    from vibewhl.core.dsp import oversampled_process

    arr = np.asarray(sig, dtype=np.float32)
    if arr.size == 0:
        return np.asarray(sig, dtype=np.float64)
    is_1d = arr.ndim == 1
    arr_2d = arr[np.newaxis, :] if is_1d else arr
    d32 = np.float32(d)
    inv_norm = np.float32(1.0 / math.tanh(d))

    def _clip_fn(up: np.ndarray) -> np.ndarray:
        return np.tanh(up * d32) * inv_norm

    out_2d = oversampled_process(
        arr_2d, _clip_fn, oversample=4, frames_first=True, chunk_size=65536
    )
    out = out_2d[0] if is_1d else out_2d
    return out.astype(np.float64, copy=False)


def _vintage_factor(
    rng: np.random.Generator, vintage: float, scale_cents: float = 14.0
) -> float:
    v = float(np.clip(vintage, 0.0, 1.0))
    if v <= 1e-4:
        return 1.0
    cents = float(rng.uniform(-scale_cents, scale_cents)) * v
    return float(2.0 ** (cents / 1200.0))


def _filter_env_cutoff(
    base_hz: float,
    env_amt: float,
    env: np.ndarray,
    keytrack: float = 0.0,
    freq_hz: float = 261.63,
) -> float:
    """Compute representative filter cutoff with envelope contour & keytracking."""
    kt_scale = (max(30.0, freq_hz) / 261.63) ** float(np.clip(keytrack, 0.0, 1.0))
    peak_env = float(np.mean(env[: min(len(env), 4096)])) if len(env) else 0.5
    oct_shift = float(np.clip(env_amt, -4.0, 4.0)) * peak_env * 2.5
    return float(np.clip(base_hz * kt_scale * (2.0**oct_shift), 40.0, 18500.0))


# ---------------------------------------------------------------------------
# 1. PapageiSynth (PAPAGEI — PPG 1002 Mk2-inspired monosynth, MPL-2.0)
# ---------------------------------------------------------------------------

_PAPAGEI_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "osc2_semi": 0.0,
        "sub_level": 0.35,
        "ring_mod": 0.0,
        "cutoff_hz": 2800.0,
        "resonance": 0.25,
    },
    "schwarzwald": {
        "osc2_semi": -12.0,
        "sub_level": 0.65,
        "ring_mod": 0.15,
        "cutoff_hz": 1200.0,
        "resonance": 0.48,
    },
    "morgenrot": {
        "osc2_semi": 7.0,
        "sub_level": 0.25,
        "ring_mod": 0.35,
        "cutoff_hz": 4200.0,
        "resonance": 0.38,
    },
    "papageno": {
        "osc2_semi": 12.0,
        "sub_level": 0.45,
        "ring_mod": 0.55,
        "cutoff_hz": 3100.0,
        "resonance": 0.55,
    },
}


class _SwtdSynthBase(_AquanodeBaseSynth):
    """Shared base class for SWTD Audio pure-Python synthesizers."""

    def __init__(self, *, gain: float = 0.85, seed: int = 42) -> None:
        self.gain: float = float(np.clip(gain, 0.05, 2.0))
        self.seed: int = int(seed)

    def _resolve_total_samples(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.8,
        cc_events: Sequence[CCEvent] | None = None,
        release_s: float = 0.35,
    ) -> tuple[Timeline, int]:
        eff_tail = float(tail_seconds)
        if duration_seconds is None and duration_beats is None and eff_tail >= 0.4:
            eff_tail = max(eff_tail, float(release_s) + 0.65)
        tl, _out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=eff_tail,
            cc_events=cc_events,
            release_seconds=release_s,
        )
        return tl, total

    @staticmethod
    def _note_window(
        note: NoteEvent,
        tl: Timeline,
        release_s: float,
        *,
        cc_cache: ChannelMidiCache | None = None,
        total_samples: int | None = None,
    ) -> tuple[int, int, int]:
        start, gate = note_gate_samples(
            note,
            tl,
            min_samples=16,
            cc_cache=cc_cache,
            total_samples=total_samples,
        )
        rel = max(16, round(max(0.01, float(release_s)) * float(SAMPLE_RATE)))
        return start, gate, gate + rel

    @staticmethod
    def _note_hz(note: NoteEvent, tuning: Any | None = None) -> float:
        return resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning=tuning)

    def _finalize_swtd(
        self,
        out: np.ndarray,
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        total_samples: int,
    ) -> AudioBuffer:
        scaled = (out * self.gain).astype(np.float32)
        if total_samples >= 128 and scaled.shape[1] >= 128:
            tail_peak = float(np.max(np.abs(scaled[:, -64:])))
            if tail_peak > 1e-3:
                fade_n = min(round(0.035 * float(SAMPLE_RATE)), total_samples // 3)
                if fade_n >= 16:
                    ramp = (
                        0.5
                        * (
                            1.0
                            + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))
                        )
                    ).astype(np.float32)
                    scaled[:, -fade_n:] *= ramp[np.newaxis, :]
        return self._finalize(scaled, cc_events, tl, total_samples)


class PapageiSynth(_SwtdSynthBase):
    """PPG 1002 Mk2-inspired monophonic analog synth (``PAPAGEI``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        osc1_shape: float = 0.55,
        osc2_shape: float = 0.85,
        osc2_semi: float | None = None,
        sub_level: float | None = None,
        ring_mod: float | None = None,
        sync: bool = False,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        env_amount: float = 0.55,
        attack_s: float = 0.008,
        decay_s: float = 0.32,
        sustain: float = 0.65,
        release_s: float = 0.22,
        drift: float = 0.22,
        gain: float = 0.85,
        seed: int = 101,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PAPAGEI_PRESETS)
        cfg = _PAPAGEI_PRESET_MAP[self.preset]
        self.osc1_shape = float(np.clip(osc1_shape, 0.0, 1.0))
        self.osc2_shape = float(np.clip(osc2_shape, 0.0, 1.0))
        self.osc2_semi = float(
            np.clip(cfg["osc2_semi"] if osc2_semi is None else osc2_semi, -24.0, 24.0)
        )
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.ring_mod = float(
            np.clip(cfg["ring_mod"] if ring_mod is None else ring_mod, 0.0, 1.0)
        )
        self.sync = bool(sync)
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.env_amount = float(np.clip(env_amount, -1.0, 1.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.005, float(release_s))
        self.drift = float(np.clip(drift, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc1_shape": ParameterSpec("osc1_shape", self.osc1_shape, 0.0, 1.0),
            "osc2_shape": ParameterSpec("osc2_shape", self.osc2_shape, 0.0, 1.0),
            "osc2_semi": ParameterSpec(
                "osc2_semi", self.osc2_semi, -24.0, 24.0, unit="st"
            ),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "ring_mod": ParameterSpec("ring_mod", self.ring_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "env_amount": ParameterSpec("env_amount", self.env_amount, -1.0, 1.0),
            "drift": ParameterSpec("drift", self.drift, 0.0, 1.0),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(rng, self.drift, 9.0)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            ph1 = freq * t
            f2 = (
                freq
                * (2.0 ** (self.osc2_semi / 12.0))
                * _vintage_factor(rng, self.drift, 7.0)
            )
            ph2 = (
                np.remainder(ph1, 1.0) * (f2 / max(10.0, freq)) if self.sync else f2 * t
            )
            o1 = _morph_wave(ph1, freq / SAMPLE_RATE, self.osc1_shape)
            o2 = _morph_wave(ph2, f2 / SAMPLE_RATE, self.osc2_shape)
            sub = _polyblep_pulse(0.5 * ph1, 0.5 * freq / SAMPLE_RATE, 0.5)
            mix = (
                0.55 * o1
                + 0.45 * o2
                + self.sub_level * 0.45 * sub
                + self.ring_mod * 0.5 * (o1 * o2)
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, self.env_amount, env, 0.4, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.25, poles=4)
            voice = filt * env * vel * 0.55
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 2. VorspielSynth (VORSPIEL — Korg prologue-inspired polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_VORSPIEL_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {
        "multi_mode": "vpm",
        "multi_level": 0.35,
        "cutoff_hz": 3200.0,
        "drive": 0.25,
        "chorus_mix": 0.25,
    },
    "poly": {
        "multi_mode": "vpm",
        "multi_level": 0.45,
        "cutoff_hz": 4400.0,
        "drive": 0.30,
        "chorus_mix": 0.38,
    },
    "pad": {
        "multi_mode": "user",
        "multi_level": 0.55,
        "cutoff_hz": 2100.0,
        "drive": 0.20,
        "chorus_mix": 0.52,
    },
    "bass": {
        "multi_mode": "noise",
        "multi_level": 0.18,
        "cutoff_hz": 1150.0,
        "drive": 0.65,
        "chorus_mix": 0.12,
    },
}


class VorspielSynth(_SwtdSynthBase):
    """Korg prologue-inspired hybrid polysynth with digital MULTI ENGINE (``VORSPIEL``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        multi_mode: str | None = None,
        multi_level: float | None = None,
        vpm_ratio: float = 2.0,
        vpm_depth: float = 1.4,
        shape: float = 0.55,
        cutoff_hz: float | None = None,
        resonance: float = 0.28,
        drive: float | None = None,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.22,
        attack_s: float = 0.015,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 102,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, VORSPIEL_PRESETS)
        cfg = _VORSPIEL_PRESET_MAP[self.preset]
        self.multi_mode = _validate_choice(
            "multi_mode",
            str(cfg["multi_mode"] if multi_mode is None else multi_mode),
            VORSPIEL_MULTI_MODES,
        )
        self.multi_level = float(
            np.clip(
                cfg["multi_level"] if multi_level is None else multi_level, 0.0, 1.0
            )
        )
        self.vpm_ratio = float(np.clip(vpm_ratio, 0.5, 8.0))
        self.vpm_depth = float(np.clip(vpm_depth, 0.0, 6.0))
        self.shape = float(np.clip(shape, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "multi_level": ParameterSpec("multi_level", self.multi_level, 0.0, 1.0),
            "vpm_ratio": ParameterSpec("vpm_ratio", self.vpm_ratio, 0.5, 8.0),
            "vpm_depth": ParameterSpec("vpm_depth", self.vpm_depth, 0.0, 6.0),
            "shape": ParameterSpec("shape", self.shape, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1 = _morph_wave(freq * t, freq / SAMPLE_RATE, self.shape)
            o2 = _morph_wave(
                freq * 1.004 * t + 0.17, freq / SAMPLE_RATE, min(1.0, self.shape + 0.2)
            )
            if self.multi_mode == "noise":
                multi = _mono_lowpass(
                    rng.standard_normal(n), cutoff_hz=min(12000.0, freq * 8.0)
                )
            elif self.multi_mode == "vpm":
                multi = _pm_sine_4x(
                    freq,
                    n,
                    mod_ratio=self.vpm_ratio,
                    fm_depth=self.vpm_depth,
                    mod_env_decay=4.5,
                    env_floor=0.35,
                )
            else:
                multi = (
                    np.sin(2.0 * math.pi * freq * t)
                    + 0.45 * np.sin(6.0 * math.pi * freq * t)
                    + 0.25 * np.sin(10.0 * math.pi * freq * t)
                )
            mix = 0.45 * o1 + 0.35 * o2 + self.multi_level * 0.45 * multi
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.0 + 1.8 * self.drive, poles=2
            )
            voice = filt * env * vel * 0.45
            pan = ((i % 5) - 2) * 0.18
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.55, depth_ms=4.2, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=1.8, tone=0.6)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 3. Ar5chSynth (AR5CH — Toraiz AS-1-inspired groove monosynth, MPL-2.0)
# ---------------------------------------------------------------------------

_AR5CH_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "cutoff_hz": 2400.0,
        "resonance": 0.32,
        "hp_hz": 45.0,
        "sub_level": 0.4,
        "poly_mod": 0.15,
        "delay_mix": 0.18,
    },
    "kellerboden": {
        "cutoff_hz": 980.0,
        "resonance": 0.52,
        "hp_hz": 35.0,
        "sub_level": 0.72,
        "poly_mod": 0.28,
        "delay_mix": 0.14,
    },
    "hinterhof_lead": {
        "cutoff_hz": 4100.0,
        "resonance": 0.44,
        "hp_hz": 120.0,
        "sub_level": 0.25,
        "poly_mod": 0.42,
        "delay_mix": 0.32,
    },
    "nachtschicht": {
        "cutoff_hz": 1750.0,
        "resonance": 0.62,
        "hp_hz": 80.0,
        "sub_level": 0.55,
        "poly_mod": 0.58,
        "delay_mix": 0.28,
    },
}


class Ar5chSynth(_SwtdSynthBase):
    """Toraiz AS-1-inspired groove monosynth (``AR5CH``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        osc_shape: float = 0.6,
        sub_level: float | None = None,
        poly_mod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        hp_hz: float | None = None,
        drive: float = 0.35,
        delay_mix: float | None = None,
        phaser_mix: float = 0.15,
        attack_s: float = 0.004,
        decay_s: float = 0.24,
        sustain: float = 0.55,
        release_s: float = 0.18,
        gain: float = 0.85,
        seed: int = 103,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, AR5CH_PRESETS)
        cfg = _AR5CH_PRESET_MAP[self.preset]
        self.osc_shape = float(np.clip(osc_shape, 0.0, 1.0))
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.poly_mod = float(
            np.clip(cfg["poly_mod"] if poly_mod is None else poly_mod, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.hp_hz = float(
            np.clip(cfg["hp_hz"] if hp_hz is None else hp_hz, 20.0, 4000.0)
        )
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.delay_mix = float(
            np.clip(cfg["delay_mix"] if delay_mix is None else delay_mix, 0.0, 0.85)
        )
        self.phaser_mix = float(np.clip(phaser_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.005, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_shape": ParameterSpec("osc_shape", self.osc_shape, 0.0, 1.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "poly_mod": ParameterSpec("poly_mod", self.poly_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "hp_hz": ParameterSpec("hp_hz", self.hp_hz, 20.0, 4000.0, unit="Hz"),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "delay_mix": ParameterSpec("delay_mix", self.delay_mix, 0.0, 0.85),
            "phaser_mix": ParameterSpec("phaser_mix", self.phaser_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1, o2 = _xmod_morph_pair_4x(
                freq,
                n,
                mod_freq_hz=freq * 1.005,
                mod_shape=min(1.0, self.osc_shape + 0.15),
                carrier_shape=self.osc_shape,
                pm_depth=self.poly_mod * 0.14,
            )
            sub = _triangle_wave(0.5 * freq * t)
            mix = 0.5 * o1 + 0.4 * o2 + self.sub_level * 0.5 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.0 + 1.8 * self.drive, poles=4
            )
            filt = _highpass_12db(filt, self.hp_hz, 0.12)
            voice = filt * env * vel * 0.52
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        out = _stereo_phaser(out, rate_hz=0.42, depth=0.55, mix=self.phaser_mix)
        out = _stereo_delay(out, delay_ms=265.0, feedback=0.35, mix=self.delay_mix)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 4. HeulsuseSynth (HEULSUSE — Melancholytron-inspired tape keyboard, GPL-3.0)
# ---------------------------------------------------------------------------

_HEULSUSE_PRESET_MAP: dict[str, dict[str, float]] = {
    "someone_gone": {
        "source": 0.0,
        "age": 0.45,
        "wobble": 0.38,
        "distance": 0.42,
        "cutoff_hz": 2600.0,
    },
    "platform_nine": {
        "source": 1.0,
        "age": 0.52,
        "wobble": 0.32,
        "distance": 0.55,
        "cutoff_hz": 2200.0,
    },
    "valley_church": {
        "source": 2.0,
        "age": 0.35,
        "wobble": 0.25,
        "distance": 0.68,
        "cutoff_hz": 3100.0,
    },
    "eight_cellos": {
        "source": 3.0,
        "age": 0.40,
        "wobble": 0.30,
        "distance": 0.48,
        "cutoff_hz": 1950.0,
    },
    "everyone_left": {
        "source": 4.0,
        "age": 0.55,
        "wobble": 0.42,
        "distance": 0.62,
        "cutoff_hz": 2400.0,
    },
    "thousand_voices": {
        "source": 4.0,
        "age": 0.38,
        "wobble": 0.34,
        "distance": 0.72,
        "cutoff_hz": 2900.0,
    },
    "tape_runs_out": {
        "source": 3.0,
        "age": 0.82,
        "wobble": 0.72,
        "distance": 0.55,
        "cutoff_hz": 1450.0,
    },
    "piano_downstairs": {
        "source": 5.0,
        "age": 0.48,
        "wobble": 0.28,
        "distance": 0.58,
        "cutoff_hz": 1800.0,
    },
    "nobody_home": {
        "source": 2.0,
        "age": 0.60,
        "wobble": 0.45,
        "distance": 0.65,
        "cutoff_hz": 1650.0,
    },
    "snow_bells": {
        "source": 5.0,
        "age": 0.30,
        "wobble": 0.22,
        "distance": 0.60,
        "cutoff_hz": 4400.0,
    },
    "night_shift": {
        "source": 1.0,
        "age": 0.65,
        "wobble": 0.50,
        "distance": 0.45,
        "cutoff_hz": 1750.0,
    },
    "clockwork_heart": {
        "source": 5.0,
        "age": 0.52,
        "wobble": 0.35,
        "distance": 0.38,
        "cutoff_hz": 3200.0,
    },
}


class HeulsuseSynth(_SwtdSynthBase):
    """FRAKnoise Melancholytron-inspired additive tape keyboard (``HEULSUSE``, GPL-3.0)."""

    def __init__(
        self,
        *,
        preset: str = "someone_gone",
        age: float | None = None,
        wobble: float | None = None,
        distance: float | None = None,
        cutoff_hz: float | None = None,
        attack_s: float = 0.08,
        release_s: float = 0.55,
        gain: float = 0.85,
        seed: int = 104,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HEULSUSE_PRESETS)
        cfg = _HEULSUSE_PRESET_MAP[self.preset]
        self._source_kind = int(cfg["source"])
        self.age = float(np.clip(cfg["age"] if age is None else age, 0.0, 1.0))
        self.wobble = float(
            np.clip(cfg["wobble"] if wobble is None else wobble, 0.0, 1.0)
        )
        self.distance = float(
            np.clip(cfg["distance"] if distance is None else distance, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(
                cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 350.0, 10000.0
            )
        )
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.03, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "age": ParameterSpec("age", self.age, 0.0, 1.0),
            "wobble": ParameterSpec("wobble", self.wobble, 0.0, 1.0),
            "distance": ParameterSpec("distance", self.distance, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 350.0, 10000.0, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.005, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.03, 3.0, unit="s"
            ),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        # Source harmonic spectra inspired by dsp/Tapes.h (REED, PIPE, BOW, THROAT, BLADE)
        spectra = (
            (1.0, 0.45, 0.62, 0.20, 0.35, 0.14, 0.18),  # reed
            (1.0, 0.55, 0.25, 0.38, 0.15, 0.22, 0.08),  # pipe
            (1.0, 0.72, 0.48, 0.34, 0.26, 0.18, 0.12),  # bow/cello
            (1.0, 0.60, 0.75, 0.42, 0.22, 0.12, 0.08),  # throat/choir
            (1.0, 0.35, 0.18, 0.12, 0.28, 0.10, 0.05),  # blade/bell/piano
        )
        harm = spectra[min(self._source_kind, len(spectra) - 1)]
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Melancholic pitch scoop + ensemble vibrato
            scoop = 1.0 - 0.012 * np.exp(-t * 14.0)
            vib = 1.0 + 0.0045 * np.sin(
                2.0 * math.pi * 5.2 * t + float(rng.uniform(0, 6.28))
            )
            inst_phase = np.cumsum(freq * scoop * vib) / float(SAMPLE_RATE)
            sig = np.zeros(n, dtype=np.float64)
            for k, amp in enumerate(harm, start=1):
                if freq * k < SAMPLE_RATE * 0.42:
                    det = 1.0 + (0.0018 if k % 2 == 0 else -0.0014) * (1.0 + self.age)
                    sig += amp * np.sin(2.0 * math.pi * k * det * inst_phase)
            env = _adsr(n, gate, self.attack_s, 0.45, 0.78, self.release_s)
            sig = _mono_lowpass(
                sig, cutoff_hz=self.cutoff_hz * (1.0 - 0.38 * self.age), resonance=0.1
            )
            voice = sig * env * vel * 0.32
            pan = ((i % 5) - 2) * 0.22
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        out = _tape_saturate(
            out, drive=0.22 + 0.55 * self.age, wobble=0.18 + 0.65 * self.wobble
        )
        out = _church_room(out, mix=0.18 + 0.55 * self.distance, decay_s=2.2, tone=0.45)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 5. GargoyleSynth (GARGOYLE-VST / GARGOYLE — 16-chip 8-bit drone synth)
# ---------------------------------------------------------------------------


def _chip_osc(chip: str, phase: np.ndarray, rune: float) -> np.ndarray:
    """Port of ``dsp/Chips.h`` & ``dsp/chip_core.c`` 16 retro sound chip generators."""
    p = np.remainder(phase, 1.0)
    r = float(np.clip(rune, 0.0, 1.0))
    if phase.size > 1:
        inc = np.clip(
            np.abs(np.diff(phase, prepend=phase[0] - (phase[1] - phase[0]))),
            1e-6,
            0.45,
        )
    else:
        inc = np.full(phase.shape, 0.005, dtype=np.float64)
    if chip in ("torchlight", "bone_flute", "pc_speaker"):
        duty = 0.08 + 0.42 * r
        y = _polyblep_pulse(phase, inc, duty)
        return _bitcrush(y, 1.0 if chip == "pc_speaker" else 4.0)
    if chip in ("crypt_choir", "skeleton"):
        tri = np.floor((1.0 - 4.0 * np.abs(p - 0.5)) * 7.5) / 7.5
        return (
            _wavefold(tri, r * 0.7)
            if chip == "skeleton"
            else np.sin(2.0 * math.pi * p) * 0.5 + 0.5 * tri
        )
    if chip in ("iron_golem", "dragon_horn", "adlib_hall", "mage_tower"):
        ratio = 2.0 if chip in ("iron_golem", "adlib_hall") else 3.0
        mod = np.sin(2.0 * math.pi * p * ratio) * (0.6 + 3.8 * r)
        car = np.sin(2.0 * math.pi * p + mod)
        if chip == "mage_tower":
            rect = np.abs(car) * 2.0 - 1.0
            return rect - float(np.mean(rect)) if rect.size > 0 else rect
        return car
    if chip in ("pokey_curse", "rusted_gate", "wind_of_abyss"):
        step = np.floor(p * (12.0 + 20.0 * r)).astype(np.int64)
        poly = ((step * 1103515245 + 12345) >> 16) & 15
        return (poly.astype(np.float64) / 7.5) - 1.0
    if chip == "stone_organ":
        sq = _polyblep_pulse(phase, inc, 0.5)
        buzz = 1.0 - np.remainder(p * (2.0 + 4.0 * r), 1.0)
        return sq * buzz
    if chip == "sid_ritual":
        return (1.0 - 4.0 * np.abs(p - 0.5)) * np.sign(
            np.sin(2.0 * math.pi * p * (1.5 + 2.5 * r))
        )
    if chip == "hydra":
        return 2.0 * np.remainder(p * (1.0 + 4.0 * r), 1.0) - 1.0
    # spellbook — vowel formant choir
    f1 = 2.0 + 3.0 * r
    f2 = 5.0 + 6.0 * (1.0 - r)
    return (
        0.55 * np.sin(2.0 * math.pi * p)
        + 0.3 * np.sin(2.0 * math.pi * p * f1)
        + 0.2 * np.sin(2.0 * math.pi * p * f2)
    )


class GargoyleSynth(_SwtdSynthBase):
    """16-chip 8-bit dungeon drone synth (``GARGOYLE-VST`` / ``GARGOYLE``, GPL-3.0 / MPL-2.0)."""

    def __init__(
        self,
        *,
        chip_a: str = "torchlight",
        chip_b: str = "sid_ritual",
        quest: float = 0.5,
        rune: float = 0.45,
        bits: float = 6.0,
        melt: float = 0.35,
        cutoff_hz: float = 3400.0,
        resonance: float = 0.32,
        reverb_mix: float = 0.38,
        attack_s: float = 0.04,
        release_s: float = 0.65,
        gain: float = 0.85,
        seed: int = 105,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.chip_a = _validate_choice("chip_a", chip_a, GARGOYLE_CHIPS)
        self.chip_b = _validate_choice("chip_b", chip_b, GARGOYLE_CHIPS)
        self.quest = float(np.clip(quest, 0.0, 1.0))
        self.rune = float(np.clip(rune, 0.0, 1.0))
        self.bits = float(np.clip(bits, 1.0, 16.0))
        self.melt = float(np.clip(melt, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 16000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.9))
        self.attack_s = max(0.003, float(attack_s))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "quest": ParameterSpec("quest", self.quest, 0.0, 1.0),
            "rune": ParameterSpec("rune", self.rune, 0.0, 1.0),
            "bits": ParameterSpec("bits", self.bits, 1.0, 16.0, unit="bit"),
            "melt": ParameterSpec("melt", self.melt, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 120.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.9),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            wander = 1.0 + 0.012 * self.melt * np.sin(2.0 * math.pi * 0.7 * t)
            ph = np.cumsum(freq * wander) / float(SAMPLE_RATE)
            wa = _chip_osc(self.chip_a, ph, self.rune)
            wb = _chip_osc(self.chip_b, ph * 1.003, 1.0 - self.rune * 0.5)
            raw = (1.0 - self.quest) * wa + self.quest * wb
            crushed = _bitcrush(
                raw, bits=self.bits, rate_div=1 + round(self.melt * 3.0)
            )
            filt = _sem_filter(crushed, self.cutoff_hz, self.resonance, morph=0.0)
            env = _adsr(n, gate, self.attack_s, 0.4, 0.82, self.release_s)
            voice = filt * env * vel * 0.45
            _mix_voice(out, np.stack([voice, voice * 0.96], axis=0), start)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.5)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 6. Ba55Synth (BA-55-VST / BA-55 — Erica Synths DB-01 acid bassline)
# ---------------------------------------------------------------------------

_BA55_PRESET_MAP: dict[str, dict[str, Any]] = {
    "ba55": {
        "wave": 0.5,
        "cutoff_hz": 920.0,
        "resonance": 0.55,
        "drive": 0.45,
        "filter_mode": "lp",
        "detune": 0.25,
    },
    "acidlin": {
        "wave": 0.5,
        "cutoff_hz": 680.0,
        "resonance": 0.78,
        "drive": 0.65,
        "filter_mode": "lp",
        "detune": 0.15,
    },
    "sqracid": {
        "wave": 1.0,
        "cutoff_hz": 740.0,
        "resonance": 0.74,
        "drive": 0.58,
        "filter_mode": "lp",
        "detune": 0.20,
    },
    "drone": {
        "wave": 0.4,
        "cutoff_hz": 1200.0,
        "resonance": 0.42,
        "drive": 0.50,
        "filter_mode": "lp",
        "detune": 0.65,
    },
    "bpzap": {
        "wave": 0.5,
        "cutoff_hz": 1650.0,
        "resonance": 0.72,
        "drive": 0.40,
        "filter_mode": "bp",
        "detune": 0.10,
    },
    "dirty": {
        "wave": 0.75,
        "cutoff_hz": 1100.0,
        "resonance": 0.65,
        "drive": 0.92,
        "filter_mode": "lp",
        "detune": 0.45,
    },
    "roller": {
        "wave": 0.5,
        "cutoff_hz": 850.0,
        "resonance": 0.58,
        "drive": 0.52,
        "filter_mode": "lp",
        "detune": 0.30,
    },
    "swarm": {
        "wave": 0.6,
        "cutoff_hz": 1450.0,
        "resonance": 0.50,
        "drive": 0.48,
        "filter_mode": "lp",
        "detune": 0.85,
    },
    "fmgrit": {
        "wave": 0.85,
        "cutoff_hz": 1550.0,
        "resonance": 0.62,
        "drive": 0.78,
        "filter_mode": "lp",
        "detune": 0.35,
    },
    "wobbler": {
        "wave": 0.35,
        "cutoff_hz": 780.0,
        "resonance": 0.68,
        "drive": 0.55,
        "filter_mode": "lp",
        "detune": 0.40,
    },
}


class Ba55Synth(_SwtdSynthBase):
    """Erica Synths DB-01-inspired acid bassline (``BA-55-VST`` / ``BA-55``, GPL-3.0 / MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "ba55",
        wave: float | None = None,
        sub_level: float = 0.5,
        noise_level: float = 0.06,
        detune: float | None = None,
        drive: float | None = None,
        filter_mode: str | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        env_depth: float = 0.68,
        decay_s: float = 0.22,
        release_s: float = 0.12,
        gain: float = 0.85,
        seed: int = 106,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, BA55_PRESETS)
        cfg = _BA55_PRESET_MAP[self.preset]
        self.wave = float(np.clip(cfg["wave"] if wave is None else wave, 0.0, 1.0))
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.noise_level = float(np.clip(noise_level, 0.0, 1.0))
        self.detune = float(
            np.clip(cfg["detune"] if detune is None else detune, 0.0, 1.0)
        )
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.filter_mode = _validate_choice(
            "filter_mode",
            str(cfg["filter_mode"] if filter_mode is None else filter_mode),
            BA55_FILTER_MODES,
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 55.0, 14000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.env_depth = float(np.clip(env_depth, 0.0, 1.0))
        self.decay_s = max(0.015, float(decay_s))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wave": ParameterSpec("wave", self.wave, 0.0, 1.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "detune": ParameterSpec("detune", self.detune, 0.0, 1.0),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 55.0, 14000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "env_depth": ParameterSpec("env_depth", self.env_depth, 0.0, 1.0),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            vco = _morph_wave(freq * t, freq / SAMPLE_RATE, self.wave)
            if self.detune > 1e-3:
                vco = 0.65 * vco + 0.35 * _morph_wave(
                    freq * (1.0 + 0.012 * self.detune) * t + 0.23,
                    freq / SAMPLE_RATE,
                    self.wave,
                )
            sub = _polyblep_pulse(0.5 * freq * t, 0.5 * freq / SAMPLE_RATE, 0.5)
            nz = rng.standard_normal(n) * self.noise_level * 0.25
            raw = _soft_clip(
                vco + self.sub_level * 0.55 * sub + nz, drive=1.0 + 2.8 * self.drive
            )
            env = _adsr(n, gate, 0.003, self.decay_s, 0.42, self.release_s)
            fc = _filter_env_cutoff(self.cutoff_hz, self.env_depth, env, 0.3, freq)
            filt = _sem_filter(
                raw, fc, self.resonance, bandpass=(self.filter_mode == "bp")
            )
            voice = filt * env * vel * 0.58
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.detune > 0.05:
            out = _apply_stereo_chorus(
                out.astype(np.float32),
                rate_hz=0.85,
                depth_ms=3.5 * self.detune,
                mix=0.35 * self.detune,
            ).astype(np.float64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 7. OberbuergermeisterSynth (OBERBUERGERMEISTER — OB-6 SEM polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_OB_PRESET_MAP: dict[str, dict[str, float]] = {
    "brassy_things": {
        "cutoff_hz": 2600.0,
        "resonance": 0.28,
        "sem_morph": 0.0,
        "xmod": 0.15,
        "vintage": 0.35,
    },
    "rathaus_brass": {
        "cutoff_hz": 3200.0,
        "resonance": 0.34,
        "sem_morph": 0.08,
        "xmod": 0.25,
        "vintage": 0.42,
    },
    "amtsblatt_pad": {
        "cutoff_hz": 1950.0,
        "resonance": 0.24,
        "sem_morph": 0.35,
        "xmod": 0.12,
        "vintage": 0.48,
    },
    "stadtrat_bass": {
        "cutoff_hz": 1050.0,
        "resonance": 0.46,
        "sem_morph": 0.0,
        "xmod": 0.38,
        "vintage": 0.30,
    },
}


class OberbuergermeisterSynth(_SwtdSynthBase):
    """Sequential OB-6-inspired polysynth with continuous SEM 12 dB SVF (``OBERBUERGERMEISTER``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "brassy_things",
        vco1_shape: float = 0.55,
        vco2_shape: float = 0.45,
        sub_level: float = 0.3,
        xmod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        sem_morph: float | None = None,
        vintage: float | None = None,
        chorus_mix: float = 0.28,
        reverb_mix: float = 0.22,
        attack_s: float = 0.018,
        decay_s: float = 0.4,
        sustain: float = 0.72,
        release_s: float = 0.35,
        gain: float = 0.85,
        seed: int = 107,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, OBERBUERGERMEISTER_PRESETS)
        cfg = _OB_PRESET_MAP[self.preset]
        self.vco1_shape = float(np.clip(vco1_shape, 0.0, 1.0))
        self.vco2_shape = float(np.clip(vco2_shape, 0.0, 1.0))
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.xmod = float(np.clip(cfg["xmod"] if xmod is None else xmod, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.9)
        )
        self.sem_morph = float(
            np.clip(cfg["sem_morph"] if sem_morph is None else sem_morph, 0.0, 1.0)
        )
        self.vintage = float(
            np.clip(cfg["vintage"] if vintage is None else vintage, 0.0, 1.0)
        )
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 0.85))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "vco1_shape": ParameterSpec("vco1_shape", self.vco1_shape, 0.0, 1.0),
            "vco2_shape": ParameterSpec("vco2_shape", self.vco2_shape, 0.0, 1.0),
            "xmod": ParameterSpec("xmod", self.xmod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "sem_morph": ParameterSpec("sem_morph", self.sem_morph, 0.0, 1.0),
            "vintage": ParameterSpec("vintage", self.vintage, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(
                rng, self.vintage, 14.0
            )
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1, o2 = _xmod_morph_pair_4x(
                freq,
                n,
                mod_freq_hz=freq * 1.005,
                mod_shape=self.vco2_shape,
                carrier_shape=self.vco1_shape,
                pm_depth=self.xmod * 0.16,
            )
            sub = _polyblep_pulse(0.5 * freq * t, 0.5 * freq / SAMPLE_RATE, 0.5)
            mix = 0.48 * o1 + 0.44 * o2 + self.sub_level * 0.36 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(
                self.cutoff_hz * _vintage_factor(rng, self.vintage, 35.0),
                0.5,
                env,
                0.4,
                freq,
            )
            filt = _sem_filter(mix, fc, self.resonance, morph=self.sem_morph)
            voice = filt * env * vel * 0.48
            pan = ((i % 6) - 2.5) * 0.18
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.52, depth_ms=4.5, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=1.9, tone=0.58)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 8. DoppelkopfSynth (DOPPELKOPF — Vermona PERfourMER MKII quad synth, MPL-2.0)
# ---------------------------------------------------------------------------

_DOPPELKOPF_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"mode": "poly", "cutoff_hz": 2600.0, "resonance": 0.32, "fm_amount": 0.0},
    "round_table": {
        "mode": "round_robin",
        "cutoff_hz": 2200.0,
        "resonance": 0.42,
        "fm_amount": 0.25,
    },
    "four_winds": {
        "mode": "unison",
        "cutoff_hz": 3400.0,
        "resonance": 0.38,
        "fm_amount": 0.18,
    },
    "stammtisch_bass": {
        "mode": "duo",
        "cutoff_hz": 1150.0,
        "resonance": 0.52,
        "fm_amount": 0.32,
    },
}


class DoppelkopfSynth(_SwtdSynthBase):
    """Vermona PERfourMER MKII-inspired 4-channel quad analog synth (``DOPPELKOPF``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        mode: str | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        fm_amount: float | None = None,
        detune_cents: float = 12.0,
        attack_s: float = 0.008,
        decay_s: float = 0.3,
        sustain: float = 0.65,
        release_s: float = 0.28,
        gain: float = 0.85,
        seed: int = 108,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DOPPELKOPF_PRESETS)
        cfg = _DOPPELKOPF_PRESET_MAP[self.preset]
        self.mode = _validate_choice(
            "mode", str(cfg["mode"] if mode is None else mode), DOPPELKOPF_MODES
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.fm_amount = float(
            np.clip(cfg["fm_amount"] if fm_amount is None else fm_amount, 0.0, 1.0)
        )
        self.detune_cents = float(np.clip(detune_cents, 0.0, 50.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "fm_amount": ParameterSpec("fm_amount", self.fm_amount, 0.0, 1.0),
            "detune_cents": ParameterSpec(
                "detune_cents", self.detune_cents, 0.0, 50.0, unit="cents"
            ),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        # Four distinct analog channels with individual shapes, cutoff offsets & pans
        ch_shapes = (0.5, 0.85, 0.25, 0.65)
        ch_pans = (-0.55, -0.18, 0.18, 0.55)
        ch_det = (-1.0, -0.35, 0.35, 1.0)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            channels = (
                (0, 1, 2, 3)
                if self.mode == "unison"
                else ((i % 2 * 2, i % 2 * 2 + 1) if self.mode == "duo" else (i % 4,))
            )
            prev_sig_os: np.ndarray | None = None
            scale = 0.55 / math.sqrt(float(len(channels)))
            use_os_pm = self.fm_amount > 1e-6
            sr_os = float(SAMPLE_RATE * 4)
            t_os = np.arange(n * 4, dtype=np.float64) / sr_os if use_os_pm else t
            for idx_in_ch, ch in enumerate(channels):
                if len(channels) == 1:
                    det_mult = 0.0
                elif len(channels) == 2:
                    det_mult = -0.5 if idx_in_ch == 0 else 0.5
                else:
                    det_mult = ch_det[ch]
                f_ch = freq * (2.0 ** (det_mult * self.detune_cents / 1200.0))
                if use_os_pm:
                    if len(channels) == 1 or prev_sig_os is None:
                        mod_hz = f_ch * 2.0
                        fm_mod_os = np.sin(2.0 * math.pi * mod_hz * t_os)
                    else:
                        mod_hz = f_ch
                        fm_mod_os = prev_sig_os
                    nyq_s = _nyquist_pm_scale(
                        f_ch, mod_hz, self.fm_amount * 0.15 * 2.0 * math.pi
                    )
                    ph_os = f_ch * t_os + (self.fm_amount * 0.15 * nyq_s) * fm_mod_os
                    inc_os = np.diff(ph_os, prepend=ph_os[0] - f_ch / sr_os)
                    raw_os = _morph_wave_1x(ph_os, inc_os, ch_shapes[ch])
                    prev_sig_os = raw_os
                    raw = _decimate_4x(raw_os.astype(np.float32), n)
                else:
                    raw = _morph_wave(f_ch * t, f_ch / SAMPLE_RATE, ch_shapes[ch])
                fc = _filter_env_cutoff(
                    self.cutoff_hz * (0.85 + 0.12 * ch), 0.45, env, 0.35, f_ch
                )
                filt = _ladder_filter(raw, fc, self.resonance, drive=1.2, poles=4)
                v = filt * env * vel * scale
                p = ch_pans[ch]
                _mix_voice(
                    out,
                    np.stack([v * (1.0 - p * 0.4), v * (1.0 + p * 0.4)], axis=0),
                    start,
                )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 9. BrutkastenSynth (BRUTKASTEN — Arturia PolyBrute 12 morphing synth, MPL-2.0)
# ---------------------------------------------------------------------------

_BRUTKASTEN_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "morph": 0.25,
        "metalizer": 0.25,
        "cutoff_hz": 2400.0,
        "resonance": 0.32,
        "reverb_mix": 0.24,
    },
    "brut_poly": {
        "morph": 0.50,
        "metalizer": 0.42,
        "cutoff_hz": 3100.0,
        "resonance": 0.38,
        "reverb_mix": 0.30,
    },
    "morph_cathedral": {
        "morph": 0.78,
        "metalizer": 0.32,
        "cutoff_hz": 2200.0,
        "resonance": 0.44,
        "reverb_mix": 0.52,
    },
    "brute_bass": {
        "morph": 0.15,
        "metalizer": 0.68,
        "cutoff_hz": 980.0,
        "resonance": 0.55,
        "reverb_mix": 0.12,
    },
}


class BrutkastenSynth(_SwtdSynthBase):
    """Arturia PolyBrute 12-inspired morphing dual-filter polysynth (``BRUTKASTEN``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        morph: float | None = None,
        metalizer: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        filter_balance: float = 0.5,
        brute_factor: float = 0.3,
        reverb_mix: float | None = None,
        attack_s: float = 0.015,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.36,
        gain: float = 0.85,
        seed: int = 109,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, BRUTKASTEN_PRESETS)
        cfg = _BRUTKASTEN_PRESET_MAP[self.preset]
        self.morph = float(np.clip(cfg["morph"] if morph is None else morph, 0.0, 1.0))
        self.metalizer = float(
            np.clip(cfg["metalizer"] if metalizer is None else metalizer, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.filter_balance = float(np.clip(filter_balance, 0.0, 1.0))
        self.brute_factor = float(np.clip(brute_factor, 0.0, 1.0))
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.85)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec("morph", self.morph, 0.0, 1.0),
            "metalizer": ParameterSpec("metalizer", self.metalizer, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "filter_balance": ParameterSpec(
                "filter_balance", self.filter_balance, 0.0, 1.0
            ),
            "brute_factor": ParameterSpec("brute_factor", self.brute_factor, 0.0, 1.0),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # A/B morph between warm saw/tri state and bright folded/synced state
            tri = _triangle_wave(freq * t)
            folded = _wavefold(tri, self.metalizer * (0.4 + 0.6 * self.morph))
            saw = _polyblep_saw(
                freq * (1.0 + 0.004 * self.morph) * t, freq / SAMPLE_RATE
            )
            pw = 0.5 - 0.3 * self.morph
            pulse = _polyblep_pulse(freq * 1.003 * t, freq / SAMPLE_RATE, pw)
            mix = _soft_clip(
                0.45 * folded + 0.35 * saw + 0.3 * pulse,
                drive=1.0 + 1.8 * self.brute_factor,
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(
                self.cutoff_hz * (0.7 + 0.8 * self.morph), 0.5, env, 0.35, freq
            )
            # Dual filters: Steiner-Parker 12 dB SVF + 24 dB Ladder
            steiner = _sem_filter(
                mix, fc * 1.15, self.resonance, morph=0.18 * self.morph
            )
            ladder = _ladder_filter(
                mix, fc, self.resonance, drive=1.15 + self.brute_factor, poles=4
            )
            filt = (1.0 - self.filter_balance) * steiner + self.filter_balance * ladder
            voice = filt * env * vel * 0.48
            pan = ((i % 6) - 2.5) * 0.18
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.1, tone=0.55)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 10. PonyhofSynth (PONYHOF — Poly D / 4-osc Minimoog paraphonic synth, MPL-2.0)
# ---------------------------------------------------------------------------

_PONYHOF_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {"cutoff_hz": 2400.0, "resonance": 0.32, "chorus_mix": 0.25, "drive": 0.25},
    "nachtritt": {
        "cutoff_hz": 1400.0,
        "resonance": 0.45,
        "chorus_mix": 0.42,
        "drive": 0.38,
    },
    "morgennebel": {
        "cutoff_hz": 2900.0,
        "resonance": 0.28,
        "chorus_mix": 0.55,
        "drive": 0.18,
    },
    "hufschlag": {
        "cutoff_hz": 980.0,
        "resonance": 0.58,
        "chorus_mix": 0.12,
        "drive": 0.65,
    },
}


class PonyhofSynth(_SwtdSynthBase):
    """Behringer Poly D / 4-oscillator Minimoog-inspired paraphonic synth (``PONYHOF``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        drive: float | None = None,
        chorus_mix: float | None = None,
        detune_cents: float = 9.0,
        attack_s: float = 0.006,
        decay_s: float = 0.32,
        sustain: float = 0.68,
        release_s: float = 0.24,
        gain: float = 0.85,
        seed: int = 110,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PONYHOF_PRESETS)
        cfg = _PONYHOF_PRESET_MAP[self.preset]
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.detune_cents = float(np.clip(detune_cents, 0.0, 40.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
            "detune_cents": ParameterSpec(
                "detune_cents", self.detune_cents, 0.0, 40.0, unit="cents"
            ),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        # 4 classic Minimoog oscillators: 16' saw, 8' saw detuned, 8' square detuned, 4' tri/saw
        osc_specs = (
            (0.5, 0.0, 0.5),
            (1.0, -1.0, 0.5),
            (1.0, 1.0, 1.0),
            (2.0, 0.4, 0.35),
        )
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            mix = np.zeros(n, dtype=np.float64)
            for oct_mult, det_sign, shape in osc_specs:
                f = freq * oct_mult * (2.0 ** (det_sign * self.detune_cents / 1200.0))
                mix += 0.28 * _morph_wave(f * t, f / SAMPLE_RATE, shape)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.4, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.2 + 2.0 * self.drive, poles=4
            )
            voice = filt * env * vel * 0.55
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.58, depth_ms=5.2, mix=self.chorus_mix
            ).astype(np.float64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 11. Stablo9000Synth (STABLO9000 — Programma 900 2.0 6-voice additive, MPL-2.0)
# ---------------------------------------------------------------------------

_STABLO_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "odd": 0.65,
        "even": 0.55,
        "partials": 12.0,
        "tilt": 0.0,
        "quad_mult": 0.22,
    },
    "glass_choir": {
        "odd": 0.82,
        "even": 0.35,
        "partials": 16.0,
        "tilt": 0.35,
        "quad_mult": 0.42,
    },
    "perelman_drift": {
        "odd": 0.55,
        "even": 0.75,
        "partials": 14.0,
        "tilt": -0.15,
        "quad_mult": 0.65,
    },
    "fortran_bass": {
        "odd": 0.90,
        "even": 0.85,
        "partials": 10.0,
        "tilt": -0.45,
        "quad_mult": 0.30,
    },
}


class Stablo9000Synth(_SwtdSynthBase):
    """Destiny+ Programma 900 2.0-inspired additive & 4-quadrant synth (``STABLO9000``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        odd: float | None = None,
        even: float | None = None,
        partials: int | None = None,
        tilt: float | None = None,
        quad_mult: float | None = None,
        physics_speed: float = 0.4,
        reverb_mix: float = 0.28,
        attack_s: float = 0.02,
        release_s: float = 0.45,
        gain: float = 0.85,
        seed: int = 111,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, STABLO9000_PRESETS)
        cfg = _STABLO_PRESET_MAP[self.preset]
        self.odd = float(np.clip(cfg["odd"] if odd is None else odd, 0.0, 1.0))
        self.even = float(np.clip(cfg["even"] if even is None else even, 0.0, 1.0))
        self.partials = max(
            2, min(24, int(cfg["partials"] if partials is None else partials))
        )
        self.tilt = float(np.clip(cfg["tilt"] if tilt is None else tilt, -1.0, 1.0))
        self.quad_mult = float(
            np.clip(cfg["quad_mult"] if quad_mult is None else quad_mult, 0.0, 1.0)
        )
        self.physics_speed = float(np.clip(physics_speed, 0.0, 1.0))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "odd": ParameterSpec("odd", self.odd, 0.0, 1.0),
            "even": ParameterSpec("even", self.even, 0.0, 1.0),
            "tilt": ParameterSpec("tilt", self.tilt, -1.0, 1.0),
            "quad_mult": ParameterSpec("quad_mult", self.quad_mult, 0.0, 1.0),
            "physics_speed": ParameterSpec(
                "physics_speed", self.physics_speed, 0.0, 1.0
            ),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Physics ball modulator (Lissajous bounce envelope)
            ball_hz = 0.6 + 4.5 * self.physics_speed
            ball_mod = 0.5 + 0.5 * np.abs(np.sin(2.0 * math.pi * ball_hz * t + i * 0.7))
            sig_a = np.zeros(n, dtype=np.float64)
            sig_b = np.zeros(n, dtype=np.float64)
            slope = 1.15 - 0.65 * self.tilt
            for k in range(1, self.partials + 1):
                if freq * k >= SAMPLE_RATE * 0.43:
                    break
                w = (self.odd if k % 2 == 1 else self.even) / (
                    float(k) ** max(0.3, slope)
                )
                sig_a += w * np.sin(2.0 * math.pi * freq * k * t)
                sig_b += w * np.sin(
                    2.0 * math.pi * freq * (k * 1.002 + 0.005 * k) * t + 0.5 * ball_mod
                )
            # Four-quadrant multiplication blend
            ring = sig_a * sig_b
            mix_l = (1.0 - self.quad_mult) * sig_a + self.quad_mult * (
                0.6 * sig_a + 0.7 * ring
            )
            mix_r = (1.0 - self.quad_mult) * sig_b + self.quad_mult * (
                0.6 * sig_b - 0.7 * ring
            )
            env = _adsr(n, gate, self.attack_s, 0.35, 0.75, self.release_s)
            _mix_voice(
                out,
                np.stack([mix_l * env * vel * 0.36, mix_r * env * vel * 0.36], axis=0),
                start,
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.2, tone=0.65)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 12. DiggatoniSynth (DIGGATONI — Elektron Digitone II FM groovebox, MPL-2.0)
# ---------------------------------------------------------------------------

_DIGGATONI_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {
        "machine": "fm_tone",
        "filter_machine": "lp4",
        "fm_depth": 1.6,
        "cutoff_hz": 3600.0,
        "overdrive": 0.2,
    },
    "poly": {
        "machine": "fm_tone",
        "filter_machine": "multi",
        "fm_depth": 2.2,
        "cutoff_hz": 4400.0,
        "overdrive": 0.25,
    },
    "pad": {
        "machine": "swarmer",
        "filter_machine": "comb_plus",
        "fm_depth": 1.2,
        "cutoff_hz": 2800.0,
        "overdrive": 0.15,
    },
    "bass": {
        "machine": "wavetone",
        "filter_machine": "lp4",
        "fm_depth": 2.8,
        "cutoff_hz": 1200.0,
        "overdrive": 0.55,
    },
}


class DiggatoniSynth(_SwtdSynthBase):
    """Elektron Digitone II-inspired 4-machine FM groovebox synth (``DIGGATONI``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        machine: str | None = None,
        filter_machine: str | None = None,
        ratio: float = 2.0,
        fm_depth: float | None = None,
        harmonics: float = 0.35,
        cutoff_hz: float | None = None,
        resonance: float = 0.32,
        overdrive: float | None = None,
        chorus_mix: float = 0.22,
        reverb_mix: float = 0.24,
        attack_s: float = 0.005,
        decay_s: float = 0.32,
        sustain: float = 0.62,
        release_s: float = 0.28,
        gain: float = 0.85,
        seed: int = 112,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DIGGATONI_PRESETS)
        cfg = _DIGGATONI_PRESET_MAP[self.preset]
        self.machine = _validate_choice(
            "machine",
            str(cfg["machine"] if machine is None else machine),
            DIGGATONI_MACHINES,
        )
        self.filter_machine = _validate_choice(
            "filter_machine",
            str(cfg["filter_machine"] if filter_machine is None else filter_machine),
            DIGGATONI_FILTERS,
        )
        self.ratio = float(np.clip(ratio, 0.25, 16.0))
        self.fm_depth = float(
            np.clip(cfg["fm_depth"] if fm_depth is None else fm_depth, 0.0, 8.0)
        )
        self.harmonics = float(np.clip(harmonics, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.overdrive = float(
            np.clip(cfg["overdrive"] if overdrive is None else overdrive, 0.0, 1.0)
        )
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 0.85))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "ratio": ParameterSpec("ratio", self.ratio, 0.25, 16.0),
            "fm_depth": ParameterSpec("fm_depth", self.fm_depth, 0.0, 8.0),
            "harmonics": ParameterSpec("harmonics", self.harmonics, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "overdrive": ParameterSpec("overdrive", self.overdrive, 0.0, 1.0),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            if self.machine == "fm_tone":
                sig = _pm_sine_4x(
                    freq,
                    n,
                    mod_ratio=self.ratio,
                    fm_depth=self.fm_depth,
                    mod_env_decay=5.0,
                    env_floor=0.25,
                )
                if 2.0 * freq < 0.45 * float(SAMPLE_RATE):
                    sig = sig + self.harmonics * 0.4 * np.sin(4.0 * math.pi * freq * t)
            elif self.machine == "fm_drum":
                sr_os = float(SAMPLE_RATE * 4)
                t_os = np.arange(n * 4, dtype=np.float64) / sr_os
                sweep_os = np.minimum(
                    0.42 * float(SAMPLE_RATE), freq * (1.0 + 3.2 * np.exp(-t_os * 42.0))
                )
                ph_os = np.cumsum(sweep_os) / sr_os
                eff_d = self.fm_depth * _nyquist_pm_scale(
                    freq, freq * self.ratio, self.fm_depth
                )
                mod_os = (
                    np.sin(2.0 * math.pi * ph_os * self.ratio)
                    * eff_d
                    * np.exp(-t_os * 18.0)
                )
                sig_os = np.sin(2.0 * math.pi * ph_os + mod_os)
                sig = _decimate_4x(sig_os.astype(np.float32), n) + (
                    0.25 * rng.standard_normal(n) * np.exp(-t * 65.0)
                )
            elif self.machine == "wavetone":
                w1 = _morph_wave(freq * t, freq / SAMPLE_RATE, self.harmonics)
                w2 = _morph_wave(
                    freq * 1.006 * t, freq / SAMPLE_RATE, 1.0 - self.harmonics
                )
                sig = 0.55 * w1 + 0.45 * w2 + 0.2 * (w1 * w2)
            else:  # swarmer
                sig = _supersaw(
                    freq, n, detune=0.35 + 0.5 * self.harmonics, mix=0.75, rng=rng
                )
            sig = _soft_clip(sig, drive=1.0 + 2.4 * self.overdrive)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            if self.filter_machine == "comb_plus":
                filt = _comb_filter(
                    sig, freq, feedback=0.45 + 0.4 * self.resonance, invert=False
                )
            elif self.filter_machine == "comb_minus":
                filt = _comb_filter(
                    sig, freq, feedback=0.45 + 0.4 * self.resonance, invert=True
                )
            elif self.filter_machine == "multi":
                filt = _sem_filter(sig, fc, self.resonance, morph=0.15)
            elif self.filter_machine == "eq":
                filt = sig + 0.35 * _sem_filter(sig, fc, self.resonance, bandpass=True)
            else:
                filt = _ladder_filter(sig, fc, self.resonance, drive=1.15, poles=4)
            voice = filt * env * vel * 0.48
            pan = ((i % 4) - 1.5) * 0.22
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.62, depth_ms=4.0, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=1.8, tone=0.6)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 13. SzpiegSynth (SZPIEG — Lo-fi Casio CT-S300 toy keyboard, MPL-2.0)
# ---------------------------------------------------------------------------


class SzpiegSynth(_SwtdSynthBase):
    """Lo-fi Casio CT-S300-inspired toy keyboard with battery sag & hiss (``SZPIEG``, MPL-2.0)."""

    def __init__(
        self,
        *,
        battery_charge: float = 0.72,
        jack_seat: float = 0.78,
        noise_floor: float = 0.18,
        tinny: float = 0.65,
        attack_s: float = 0.004,
        decay_s: float = 0.35,
        sustain: float = 0.25,
        release_s: float = 0.18,
        gain: float = 0.85,
        seed: int = 113,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.battery_charge = float(np.clip(battery_charge, 0.15, 1.0))
        self.jack_seat = float(np.clip(jack_seat, 0.1, 1.0))
        self.noise_floor = float(np.clip(noise_floor, 0.0, 1.0))
        self.tinny = float(np.clip(tinny, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.02, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "battery_charge": ParameterSpec(
                "battery_charge", self.battery_charge, 0.15, 1.0
            ),
            "jack_seat": ParameterSpec("jack_seat", self.jack_seat, 0.1, 1.0),
            "noise_floor": ParameterSpec("noise_floor", self.noise_floor, 0.0, 1.0),
            "tinny": ParameterSpec("tinny", self.tinny, 0.0, 1.0),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        # Battery sag lowers pitch & compresses headroom
        sag = 0.94 + 0.06 * self.battery_charge
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * sag
            vel = max(0.1, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Cheap 2-op FM toy piano + plastic speaker resonance
            mod = np.sin(2.0 * math.pi * freq * 3.0 * t) * (
                1.2 * np.exp(-t * 11.0) + 0.18
            )
            sig = np.sin(2.0 * math.pi * freq * t + mod) + 0.35 * np.sin(
                4.0 * math.pi * freq * t
            ) * np.exp(-t * 8.0)
            sig = _bitcrush(sig, bits=7.0 + 4.0 * self.battery_charge, rate_div=2)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            # Plastic speaker bandpass
            bp = _highpass_12db(sig, 260.0 + 420.0 * self.tinny, 0.15)
            bp = _mono_lowpass(
                bp, cutoff_hz=3200.0 + 1800.0 * (1.0 - self.tinny), resonance=0.35
            )
            voice = _soft_clip(
                bp * env * vel * 0.55, drive=1.0 + 1.8 * (1.0 - self.battery_charge)
            )
            # Slightly lopsided flaky stereo jack
            _mix_voice(
                out,
                np.stack([voice, voice * (0.45 + 0.55 * self.jack_seat)], axis=0),
                start,
            )
        if self.noise_floor > 1e-4:
            hiss = rng.standard_normal((2, total_samples)) * (0.008 * self.noise_floor)
            out += hiss
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 14. GelenkbusfahrerSynth (GELENKBUSFAHRER — SH-101 / Essential L1, MPL-2.0)
# ---------------------------------------------------------------------------

_GELENK_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "saw_level": 0.7,
        "pulse_level": 0.45,
        "sub_level": 0.5,
        "cutoff_hz": 2200.0,
        "resonance": 0.35,
        "space_mix": 0.15,
    },
    "gelenk_lead": {
        "saw_level": 0.85,
        "pulse_level": 0.65,
        "sub_level": 0.35,
        "cutoff_hz": 3800.0,
        "resonance": 0.48,
        "space_mix": 0.25,
    },
    "rubber_bass": {
        "saw_level": 0.60,
        "pulse_level": 0.85,
        "sub_level": 0.80,
        "cutoff_hz": 920.0,
        "resonance": 0.62,
        "space_mix": 0.08,
    },
    "night_bus": {
        "saw_level": 0.75,
        "pulse_level": 0.50,
        "sub_level": 0.60,
        "cutoff_hz": 1650.0,
        "resonance": 0.42,
        "space_mix": 0.42,
    },
}


class GelenkbusfahrerSynth(_SwtdSynthBase):
    """Donner Essential L1 / SH-101-inspired fader monosynth (``GELENKBUSFAHRER``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        saw_level: float | None = None,
        pulse_level: float | None = None,
        pulse_width: float = 0.38,
        sub_level: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        env_amount: float = 0.6,
        space_mix: float | None = None,
        attack_s: float = 0.003,
        decay_s: float = 0.24,
        sustain: float = 0.58,
        release_s: float = 0.18,
        gain: float = 0.85,
        seed: int = 114,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, GELENKBUSFAHRER_PRESETS)
        cfg = _GELENK_PRESET_MAP[self.preset]
        self.saw_level = float(
            np.clip(cfg["saw_level"] if saw_level is None else saw_level, 0.0, 1.0)
        )
        self.pulse_level = float(
            np.clip(
                cfg["pulse_level"] if pulse_level is None else pulse_level, 0.0, 1.0
            )
        )
        self.pulse_width = float(np.clip(pulse_width, 0.08, 0.92))
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.env_amount = float(np.clip(env_amount, 0.0, 1.0))
        self.space_mix = float(
            np.clip(cfg["space_mix"] if space_mix is None else space_mix, 0.0, 0.85)
        )
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "saw_level": ParameterSpec("saw_level", self.saw_level, 0.0, 1.0),
            "pulse_level": ParameterSpec("pulse_level", self.pulse_level, 0.0, 1.0),
            "pulse_width": ParameterSpec("pulse_width", self.pulse_width, 0.08, 0.92),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "space_mix": ParameterSpec("space_mix", self.space_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            ph = freq * t
            saw = _polyblep_saw(ph, freq / SAMPLE_RATE)
            pls = _polyblep_pulse(ph, freq / SAMPLE_RATE, self.pulse_width)
            sub = _polyblep_pulse(0.5 * ph, 0.5 * freq / SAMPLE_RATE, 0.5)
            mix = (
                self.saw_level * 0.45 * saw
                + self.pulse_level * 0.45 * pls
                + self.sub_level * 0.5 * sub
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, self.env_amount, env, 0.4, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.25, poles=4)
            voice = filt * env * vel * 0.55
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        out = _church_room(out, mix=self.space_mix, decay_s=2.3, tone=0.68)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 15. Fr4nkySynth (FR4NKY — Monster Synth Lab stitching SWTD donors, MPL-2.0)
# ---------------------------------------------------------------------------

_FR4NKY_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "osc_morph": 0.45,
        "filter_type": 0.0,
        "cutoff_hz": 2800.0,
        "diffusion": 0.28,
        "shimmer": 0.22,
    },
    "stitched_pad": {
        "osc_morph": 0.65,
        "filter_type": 1.0,
        "cutoff_hz": 2200.0,
        "diffusion": 0.52,
        "shimmer": 0.48,
    },
    "igor_bass": {
        "osc_morph": 0.20,
        "filter_type": 0.0,
        "cutoff_hz": 960.0,
        "diffusion": 0.14,
        "shimmer": 0.08,
    },
    "poly_mod_bells": {
        "osc_morph": 0.85,
        "filter_type": 1.0,
        "cutoff_hz": 4800.0,
        "diffusion": 0.40,
        "shimmer": 0.42,
    },
    "voltage_lead": {
        "osc_morph": 0.55,
        "filter_type": 0.0,
        "cutoff_hz": 3600.0,
        "diffusion": 0.24,
        "shimmer": 0.18,
    },
    "bolted_strings": {
        "osc_morph": 0.72,
        "filter_type": 1.0,
        "cutoff_hz": 2600.0,
        "diffusion": 0.45,
        "shimmer": 0.35,
    },
    "bride_choir": {
        "osc_morph": 0.90,
        "filter_type": 2.0,
        "cutoff_hz": 3100.0,
        "diffusion": 0.55,
        "shimmer": 0.58,
    },
    "acid_lab_rat": {
        "osc_morph": 0.35,
        "filter_type": 0.0,
        "cutoff_hz": 1250.0,
        "diffusion": 0.22,
        "shimmer": 0.12,
    },
}


class Fr4nkySynth(_SwtdSynthBase):
    """Modular monster synth lab stitching donor oscillators, filters & FX (``FR4NKY``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        osc_morph: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.38,
        diffusion: float | None = None,
        shimmer: float | None = None,
        attack_s: float = 0.015,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 115,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, FR4NKY_PRESETS)
        cfg = _FR4NKY_PRESET_MAP[self.preset]
        self._filter_donor = int(cfg["filter_type"])
        self.osc_morph = float(
            np.clip(cfg["osc_morph"] if osc_morph is None else osc_morph, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.diffusion = float(
            np.clip(cfg["diffusion"] if diffusion is None else diffusion, 0.0, 0.9)
        )
        self.shimmer = float(
            np.clip(cfg["shimmer"] if shimmer is None else shimmer, 0.0, 0.85)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_morph": ParameterSpec("osc_morph", self.osc_morph, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "diffusion": ParameterSpec("diffusion", self.diffusion, 0.0, 0.9),
            "shimmer": ParameterSpec("shimmer", self.shimmer, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Stitch analog donor + wavetable/FM donor
            o_ana = _supersaw(freq, n, detune=0.22, mix=0.55, rng=rng, n_saws=5)
            o_wt = np.sin(
                2.0 * math.pi * freq * t + 1.4 * np.sin(2.0 * math.pi * freq * 2.0 * t)
            )
            raw = (1.0 - self.osc_morph) * o_ana + self.osc_morph * o_wt
            env = _adsr(n, gate, self.attack_s, 0.35, 0.72, self.release_s)
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            if self._filter_donor == 1:
                filt = _sem_filter(raw, fc, self.resonance, morph=0.15)
            elif self._filter_donor == 2:
                filt = _comb_filter(
                    raw, freq * 2.0, feedback=0.45 + 0.3 * self.resonance
                )
            else:
                filt = _ladder_filter(raw, fc, self.resonance, drive=1.35, poles=4)
            voice = filt * env * vel * 0.48
            pan = ((i % 5) - 2) * 0.2
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        out = _stereo_delay(
            out,
            delay_ms=280.0,
            feedback=0.42,
            mix=self.diffusion * 0.55,
            ping_pong=True,
        )
        out = _church_room(out, mix=self.shimmer, decay_s=2.6, tone=0.72)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 16. MatratzeSynth (Matratze — Moog Matriarch semi-modular para/poly, MPL-2.0)
# ---------------------------------------------------------------------------

_MATRATZE_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {
        "filter_mode": "stereo",
        "cutoff_hz": 2200.0,
        "spacing": 0.18,
        "bbd_mix": 0.28,
    },
    "deep_matron": {
        "filter_mode": "stereo",
        "cutoff_hz": 1450.0,
        "spacing": 0.32,
        "bbd_mix": 0.38,
    },
    "federkern": {
        "filter_mode": "parallel",
        "cutoff_hz": 2900.0,
        "spacing": 0.45,
        "bbd_mix": 0.32,
    },
    "bettkante_bass": {
        "filter_mode": "series",
        "cutoff_hz": 920.0,
        "spacing": 0.12,
        "bbd_mix": 0.12,
    },
    "daunendecke": {
        "filter_mode": "stereo",
        "cutoff_hz": 1850.0,
        "spacing": 0.28,
        "bbd_mix": 0.48,
    },
    "ring_der_nacht": {
        "filter_mode": "parallel",
        "cutoff_hz": 2400.0,
        "spacing": 0.55,
        "bbd_mix": 0.42,
    },
    "nebelbank": {
        "filter_mode": "stereo",
        "cutoff_hz": 1600.0,
        "spacing": 0.38,
        "bbd_mix": 0.55,
    },
}


class MatratzeSynth(_SwtdSynthBase):
    """Moog Matriarch-inspired 4-osc semi-modular synth with stereo dual ladders & BBD delay (``Matratze``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        filter_mode: str | None = None,
        cutoff_hz: float | None = None,
        spacing: float | None = None,
        resonance: float = 0.36,
        bbd_mix: float | None = None,
        bbd_time_ms: float = 290.0,
        detune_cents: float = 11.0,
        attack_s: float = 0.01,
        decay_s: float = 0.35,
        sustain: float = 0.7,
        release_s: float = 0.35,
        gain: float = 0.85,
        seed: int = 116,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, MATRATZE_PRESETS)
        cfg = _MATRATZE_PRESET_MAP[self.preset]
        self.filter_mode = _validate_choice(
            "filter_mode",
            str(cfg["filter_mode"] if filter_mode is None else filter_mode),
            MATRATZE_FILTER_MODES,
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.spacing = float(
            np.clip(cfg["spacing"] if spacing is None else spacing, -1.0, 1.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.bbd_mix = float(
            np.clip(cfg["bbd_mix"] if bbd_mix is None else bbd_mix, 0.0, 0.85)
        )
        self.bbd_time_ms = float(np.clip(bbd_time_ms, 20.0, 800.0))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 40.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "spacing": ParameterSpec("spacing", self.spacing, -1.0, 1.0),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "bbd_mix": ParameterSpec("bbd_mix", self.bbd_mix, 0.0, 0.85),
            "bbd_time_ms": ParameterSpec(
                "bbd_time_ms", self.bbd_time_ms, 20.0, 800.0, unit="ms"
            ),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for note in notes:
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # 4 Moog oscillators with warm mixer overdrive
            o1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            o2 = _polyblep_saw(
                freq * (2.0 ** (-self.detune_cents / 1200.0)) * t + 0.11,
                freq / SAMPLE_RATE,
            )
            o3 = _polyblep_pulse(
                freq * 0.5 * (2.0 ** (self.detune_cents / 1200.0)) * t,
                0.5 * freq / SAMPLE_RATE,
                0.45,
            )
            o4 = _triangle_wave(freq * 2.0 * t + 0.31)
            mix = _soft_clip(0.32 * o1 + 0.28 * o2 + 0.26 * o3 + 0.18 * o4, drive=1.45)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc1 = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.35, freq)
            fc2 = float(np.clip(fc1 * (2.0 ** (self.spacing * 1.6)), 55.0, 18000.0))
            if self.filter_mode == "series":
                f_l = _highpass_12db(
                    _ladder_filter(mix, fc1, self.resonance, drive=1.25, poles=4),
                    min(fc2 * 0.25, 1800.0),
                    0.2,
                )
                f_r = _ladder_filter(mix, fc2, self.resonance, drive=1.25, poles=4)
            elif self.filter_mode == "parallel":
                f_l = _ladder_filter(mix, fc1, self.resonance, drive=1.25, poles=4)
                f_r = _sem_filter(mix, fc2, self.resonance, morph=0.5)
            else:
                f_l = _ladder_filter(mix, fc1, self.resonance, drive=1.25, poles=4)
                f_r = _ladder_filter(mix, fc2, self.resonance, drive=1.25, poles=4)
            _mix_voice(
                out,
                np.stack([f_l * env * vel * 0.5, f_r * env * vel * 0.5], axis=0),
                start,
            )
        out = _stereo_delay(
            out,
            delay_ms=self.bbd_time_ms,
            feedback=0.42,
            mix=self.bbd_mix,
            ping_pong=True,
            damping_hz=3600.0,
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 17. Problem6Synth (PROBLEM-6-VST / PROBLEM-6 — Prophet-6 polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_PROBLEM6_PRESET_MAP: dict[str, dict[str, float]] = {
    "poly_pad": {
        "cutoff_hz": 2400.0,
        "resonance": 0.24,
        "hp_hz": 55.0,
        "poly_mod": 0.12,
        "vintage": 0.35,
        "chorus_mix": 0.38,
    },
    "brass_6": {
        "cutoff_hz": 3100.0,
        "resonance": 0.30,
        "hp_hz": 40.0,
        "poly_mod": 0.18,
        "vintage": 0.40,
        "chorus_mix": 0.24,
    },
    "sync_lead": {
        "cutoff_hz": 4500.0,
        "resonance": 0.42,
        "hp_hz": 90.0,
        "poly_mod": 0.45,
        "vintage": 0.28,
        "chorus_mix": 0.18,
    },
    "fat_bass": {
        "cutoff_hz": 1050.0,
        "resonance": 0.48,
        "hp_hz": 25.0,
        "poly_mod": 0.22,
        "vintage": 0.32,
        "chorus_mix": 0.10,
    },
    "pm_bells": {
        "cutoff_hz": 5200.0,
        "resonance": 0.35,
        "hp_hz": 180.0,
        "poly_mod": 0.72,
        "vintage": 0.25,
        "chorus_mix": 0.32,
    },
    "soft_keys": {
        "cutoff_hz": 2100.0,
        "resonance": 0.20,
        "hp_hz": 65.0,
        "poly_mod": 0.08,
        "vintage": 0.42,
        "chorus_mix": 0.35,
    },
    "strings": {
        "cutoff_hz": 3400.0,
        "resonance": 0.22,
        "hp_hz": 110.0,
        "poly_mod": 0.10,
        "vintage": 0.45,
        "chorus_mix": 0.52,
    },
    "sweep_pad": {
        "cutoff_hz": 1650.0,
        "resonance": 0.54,
        "hp_hz": 75.0,
        "poly_mod": 0.26,
        "vintage": 0.38,
        "chorus_mix": 0.44,
    },
    "unison_lead": {
        "cutoff_hz": 3800.0,
        "resonance": 0.36,
        "hp_hz": 60.0,
        "poly_mod": 0.24,
        "vintage": 0.48,
        "chorus_mix": 0.28,
    },
    "vintage_keys": {
        "cutoff_hz": 1950.0,
        "resonance": 0.28,
        "hp_hz": 85.0,
        "poly_mod": 0.16,
        "vintage": 0.65,
        "chorus_mix": 0.30,
    },
}


class Problem6Synth(_SwtdSynthBase):
    """Sequential Prophet-6-inspired 7-voice polysynth (``PROBLEM-6-VST`` / ``PROBLEM-6``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "poly_pad",
        osc1_shape: float = 0.55,
        osc2_shape: float = 0.45,
        sub_level: float = 0.32,
        poly_mod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        hp_hz: float | None = None,
        vintage: float | None = None,
        distortion: float = 0.18,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.24,
        attack_s: float = 0.016,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.34,
        gain: float = 0.85,
        seed: int = 117,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PROBLEM6_PRESETS)
        cfg = _PROBLEM6_PRESET_MAP[self.preset]
        self.osc1_shape = float(np.clip(osc1_shape, 0.0, 1.0))
        self.osc2_shape = float(np.clip(osc2_shape, 0.0, 1.0))
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.poly_mod = float(
            np.clip(cfg["poly_mod"] if poly_mod is None else poly_mod, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.hp_hz = float(
            np.clip(cfg["hp_hz"] if hp_hz is None else hp_hz, 20.0, 4000.0)
        )
        self.vintage = float(
            np.clip(cfg["vintage"] if vintage is None else vintage, 0.0, 1.0)
        )
        self.distortion = float(np.clip(distortion, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.85)
        )
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc1_shape": ParameterSpec("osc1_shape", self.osc1_shape, 0.0, 1.0),
            "osc2_shape": ParameterSpec("osc2_shape", self.osc2_shape, 0.0, 1.0),
            "poly_mod": ParameterSpec("poly_mod", self.poly_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "hp_hz": ParameterSpec("hp_hz", self.hp_hz, 20.0, 4000.0, unit="Hz"),
            "vintage": ParameterSpec("vintage", self.vintage, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.85),
            "gain": ParameterSpec("gain", self.gain, 0.05, 2.0),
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
        tl, total_samples = self._resolve_total_samples(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_s=self.release_s,
        )
        out = np.zeros((2, total_samples), dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        cc_cache = (
            ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
        )
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(
                note, tl, self.release_s, cc_cache=cc_cache, total_samples=total_samples
            )
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(
                rng, self.vintage, 14.0
            )
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1, o2 = _xmod_morph_pair_4x(
                freq,
                n,
                mod_freq_hz=freq * 1.004,
                mod_shape=self.osc2_shape,
                carrier_shape=self.osc1_shape,
                pm_depth=self.poly_mod * 0.22,
            )
            sub = _triangle_wave(0.5 * freq * t)
            mix = 0.48 * o1 + 0.44 * o2 + self.sub_level * 0.36 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(
                self.cutoff_hz * _vintage_factor(rng, self.vintage, 30.0),
                0.5,
                env,
                0.4,
                freq,
            )
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.0 + 1.5 * self.distortion, poles=4
            )
            filt = _highpass_12db(filt, self.hp_hz, 0.12)
            voice = filt * env * vel * 0.48
            pan = ((i % 7) - 3.0) * 0.16
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.54, depth_ms=4.4, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.0, tone=0.58)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


__all__ = [
    "AR5CH_PRESETS",
    "BA55_FILTER_MODES",
    "BA55_PRESETS",
    "BRUTKASTEN_PRESETS",
    "DIGGATONI_FILTERS",
    "DIGGATONI_MACHINES",
    "DIGGATONI_PRESETS",
    "DOPPELKOPF_MODES",
    "DOPPELKOPF_PRESETS",
    "FR4NKY_PRESETS",
    "GARGOYLE_CHIPS",
    "GELENKBUSFAHRER_PRESETS",
    "HEULSUSE_PRESETS",
    "MATRATZE_FILTER_MODES",
    "MATRATZE_PRESETS",
    "OBERBUERGERMEISTER_PRESETS",
    "PAPAGEI_PRESETS",
    "PONYHOF_PRESETS",
    "PROBLEM6_PRESETS",
    "STABLO9000_PRESETS",
    "VORSPIEL_MULTI_MODES",
    "VORSPIEL_PRESETS",
    "Ar5chSynth",
    "Ba55Synth",
    "BrutkastenSynth",
    "DiggatoniSynth",
    "DoppelkopfSynth",
    "Fr4nkySynth",
    "GargoyleSynth",
    "GelenkbusfahrerSynth",
    "HeulsuseSynth",
    "MatratzeSynth",
    "OberbuergermeisterSynth",
    "PapageiSynth",
    "PonyhofSynth",
    "Problem6Synth",
    "Stablo9000Synth",
    "SzpiegSynth",
    "VorspielSynth",
]
