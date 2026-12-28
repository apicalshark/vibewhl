"""SWTD Audio Physical & Acoustic Instruments (12 sample-free engines).

Pure-Python/NumPy/SciPy ports of ``swtdr34mz-afk`` physical and acoustic
instruments (upstream MPL-2.0 and GPL-3.0, compatible with ``vibewhl``'s
GPL-3.0-or-later license; zero samples, strictly lazy ``scipy`` imports):

1. ``PequodSynth`` (PEQUOD, MPL-2.0) — contrabass flute, organ pipe rank,
   hull sub-resonator, tape warmth & 16-path church FDN room
2. ``HeisseLuftSynth`` (HEISSE-LUFT, GPL-3.0) — physical conical-bore single-reed
   saxophone family (soprano/alto/tenor/baritone) with growl & key click
3. ``HeiligsBlechleSynth`` (HEILIGS-BLECHLE, MPL-2.0) — lip-reed brass family
   (trumpet/flugelhorn/french_horn/trombone/tuba) with mutes & ensemble spread
4. ``HeilandzackSynth`` (HEILANDZACK, MPL-2.0) — pipe organ with 5 drawstop
   registrations, per-harmonic chiff attacks, mixture stops, celeste & church FDN
5. ``FluegelschlagSynth`` (FLUEGELSCHLAG, GPL-3.0) — sample-free concert grand
   piano with Hertzian felt hammer (F = K*c^2.5), stiff trichord strings & body modes
6. ``PustekuchenSynth`` (PUSTEKUCHEN, MPL-2.0) — woodwind & deep-choir engine
   (flutes, oboe, cor anglais, bassoon, deep choir) with jet-delay / double-reed
7. ``NachteuleSynth`` (NACHTEULE, GPL-3.0) — Rhodes MK8-inspired electric piano
   with 6-mode steel tine/tonebar, pickup bark, sympathetic ring & stereo preamp
8. ``GrainPianoSynth`` (GRAIN-PIANO-VST / GRAIN_PIANO, GPL-3.0) — live physical
   grand piano + Hanning granular cloud, halo intervals, textures & 4 world macros
9. ``SaitensprungSynth`` (SAITENSPRUNG, MPL-2.0) — plucked string harp/zither/
   koto/lute/harpsichord waveguide with pluck-position comb & body resonances
10. ``WuestenwindSynth`` (WUESTENWIND, MPL-2.0) — Middle Eastern ney reed flute
    (ground to bass register) with husky breath turbulence & Arabic maqam scales
11. ``TrauerklossSynth`` (TRAUERKLOSS, MPL-2.0) — Armenian duduk (to bass duduk)
    with apricot-wood cylindrical bore, double reed, crying scoop & dam root drone
12. ``SandmanSynth`` (SANDMAN, MPL-2.0) — dreamy celesta / music-box / kalimba /
    glass-harp / vibraphone modal mallet instrument with tape flutter & shimmer
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    oversampled_saturate,
    synth_decaying_modal_bank,
    synth_harmonic_series_attack_from_phase,
    synth_harmonic_series_from_phase,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.aquanode_physical import (
    _apply_body_resonances,
    _karplus_strong_pluck,
)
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

# ---------------------------------------------------------------------------
# Public preset / mode tuples
# ---------------------------------------------------------------------------

PEQUOD_PRESETS: tuple[str, ...] = (
    "abyssal_flute",
    "organ_hull",
    "whale_choir",
    "sonar_pipe",
    "deep_brass",
    "sub_organ",
)

HEISSE_LUFT_VOICES: tuple[str, ...] = ("soprano", "alto", "tenor", "baritone")

HEILIGS_BLECHLE_VOICES: tuple[str, ...] = (
    "trumpet",
    "flugelhorn",
    "french_horn",
    "trombone",
    "tuba",
)

HEILIGS_BLECHLE_MUTES: tuple[str, ...] = ("open", "straight", "harmon", "cup")

HEILANDZACK_PULLS: tuple[str, ...] = ("breath", "warm", "chorale", "deep", "full")

FLUEGELSCHLAG_PRESETS: tuple[str, ...] = (
    "concert",
    "intimate",
    "felt",
    "bright",
    "dark_hall",
)

PUSTEKUCHEN_INSTRUMENTS: tuple[str, ...] = (
    "flute",
    "alto_flute",
    "bass_flute",
    "contrabass_flute",
    "oboe",
    "cor_anglais",
    "bassoon",
    "deep_choir",
)

NACHTEULE_PRESETS: tuple[str, ...] = ("init", "velvet", "neon_fog", "night_shift")

GRAIN_PIANO_PRESETS: tuple[str, ...] = (
    "warm_light",
    "glass_cloud",
    "felt_halo",
    "frozen_hall",
    "tape_memory",
    "cathedral_mist",
    "reverse_rain",
    "deep_shimmer",
)

GRAIN_PIANO_HALOS: tuple[str, ...] = (
    "off",
    "oct",
    "fifth",
    "oct5",
    "maj",
    "min",
    "sus",
    "maj9",
)

GRAIN_PIANO_TEXTURES: tuple[str, ...] = (
    "off",
    "rain",
    "vinyl",
    "tape",
    "wind",
    "sea",
    "room",
)

SAITENSPRUNG_MODES: tuple[str, ...] = (
    "harp",
    "zither",
    "koto",
    "lute",
    "harpsichord",
)

WUESTENWIND_MAQAMS: tuple[str, ...] = (
    "chromatic",
    "hijaz",
    "bayati",
    "rast",
    "saba",
    "nahawand",
)

TRAUERKLOSS_MAQAMS: tuple[str, ...] = WUESTENWIND_MAQAMS

SANDMAN_MODES: tuple[str, ...] = (
    "celesta",
    "music_box",
    "kalimba",
    "glass_harp",
    "vibraphone",
)

# ---------------------------------------------------------------------------
# Shared DSP helpers (pure NumPy + lazy SciPy via _sosfilt)
# ---------------------------------------------------------------------------

_MAQAM_OFFSETS_CENTS: dict[str, tuple[float, ...]] = {
    "chromatic": (0.0,) * 12,
    "hijaz": (0.0, -15.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, -15.0, 0.0, 0.0, 0.0),
    "bayati": (0.0, 0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, -15.0, -50.0, 0.0, 0.0),
    "rast": (0.0, 0.0, 0.0, 0.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -50.0),
    "saba": (0.0, 0.0, -50.0, 0.0, -20.0, 0.0, -35.0, 0.0, -15.0, 0.0, 0.0, 0.0),
    "nahawand": (0.0, 0.0, 0.0, -10.0, 0.0, 0.0, 0.0, 0.0, -10.0, 0.0, 0.0, 0.0),
}


def _mono_lowpass(
    sig: np.ndarray, *, cutoff_hz: float, resonance: float = 0.08
) -> np.ndarray:
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        return _apply_liquid_lowpass(
            arr[None, :], cutoff_hz=cutoff_hz, resonance=resonance
        )[0]
    return _apply_liquid_lowpass(arr, cutoff_hz=cutoff_hz, resonance=resonance)


def _mono_sosfilt(sos: np.ndarray, sig: np.ndarray) -> np.ndarray:
    arr = np.asarray(sig, dtype=np.float64)
    return _sosfilt(sos, arr, axis=-1)


def _apply_body_resonances_stereo(
    stereo: np.ndarray,
    modes: Sequence[tuple[float, float, float]],
    *,
    wet_mix: float = 0.45,
) -> np.ndarray:
    """Apply parallel bandpass body resonances ``(freq_hz, q, gain)`` to stereo ``(2, N)`` audio."""
    if stereo.shape[1] < 16 or wet_mix <= 1e-4:
        return stereo
    x = np.asarray(stereo, dtype=np.float32)
    res = np.zeros_like(x, dtype=np.float32)
    for f_hz, q, g in modes:
        res += _sosfilt(_biquad_bandpass_sos(f_hz, q), x, axis=-1).astype(
            np.float32, copy=False
        ) * np.float32(g)
    m = float(np.clip(wet_mix, 0.0, 1.0))
    return (np.float32(1.0 - 0.35 * m) * x + np.float32(m) * res).astype(
        np.float32, copy=False
    )


def _apply_maqam_pitch(freq_hz: float, midi_pitch: int, maqam: str) -> float:
    offsets = _MAQAM_OFFSETS_CENTS.get(maqam)
    if not offsets:
        return freq_hz
    cents = offsets[midi_pitch % 12]
    if cents == 0.0:
        return freq_hz
    return float(freq_hz * (2.0 ** (cents / 1200.0)))


def _tape_saturate(stereo: np.ndarray, drive: float, wobble: float = 0.0) -> np.ndarray:
    """Port of ``dsp/tape.h`` warm tape saturation + subtle wow/flutter."""
    out = np.asarray(stereo, dtype=np.float32)
    n = out.shape[1]
    if wobble > 1e-4 and n > 32:
        wobbled = np.empty_like(out)
        chunk_size = 32768
        wob_amp = np.float32(wobble * 18.0)
        c1 = 2.0 * math.pi * 0.55 / float(SAMPLE_RATE)
        c2 = 2.0 * math.pi * 4.3 / float(SAMPLE_RATE)
        max_idx = float(n - 1)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            idx = np.arange(start, end, dtype=np.float64)
            mod = (np.sin(c1 * idx) * 0.65 + np.sin(c2 * idx + 1.1) * 0.35).astype(
                np.float32
            )
            pos = np.clip(
                idx.astype(np.float32) + mod * wob_amp,
                np.float32(0.0),
                np.float32(max_idx),
            )
            i0 = pos.astype(np.intp)
            i1 = np.minimum(i0 + 1, n - 1)
            frac = pos - i0.astype(np.float32)
            one_m = np.float32(1.0) - frac
            wobbled[0, start:end] = out[0, i0] * one_m + out[0, i1] * frac
            wobbled[1, start:end] = out[1, i0] * one_m + out[1, i1] * frac
        out = wobbled
    if drive > 1e-4:
        k = np.float32(1.0 + 3.2 * float(np.clip(drive, 0.0, 1.0)))
        inv_norm = np.float32(1.0 / math.tanh(float(k)))
        out = oversampled_saturate(
            out,
            lambda s: np.tanh(s * k) * inv_norm,
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        )
    return out


def _church_room(
    stereo: np.ndarray,
    *,
    mix: float,
    decay_s: float = 1.6,
    tone: float = 0.55,
) -> np.ndarray:
    """Fast vectorized Schroeder/FDN multi-tap room inspired by ``dsp/room.h``."""
    arr = np.asarray(stereo, dtype=np.float32)
    m = float(np.clip(mix, 0.0, 0.95))
    if m <= 1e-4 or arr.shape[1] < 32:
        return arr
    n = arr.shape[1]
    taps_ms = (17.3, 29.1, 43.7, 61.9, 83.3, 111.7, 149.3, 193.1)
    wet = np.zeros((2, n), dtype=np.float32)
    dec = max(0.15, float(decay_s))
    chunk = 32768
    for i, ms in enumerate(taps_ms):
        d = round(ms * 0.001 * SAMPLE_RATE)
        if d <= 0 or d >= n:
            continue
        g = np.float32(
            math.exp(-ms * 0.001 / dec) * (0.42 / math.sqrt(float(len(taps_ms))))
        )
        sg = g if (i % 2 == 0) else -g
        ch_src = i % 2
        ch_alt = 1 - ch_src
        for start in range(d, n, chunk):
            end = min(n, start + chunk)
            wet[0, start:end] += sg * arr[ch_src, start - d : end - d]
            wet[1, start:end] -= sg * arr[ch_alt, start - d : end - d]
    # Add second-generation diffuse tail (reverse chunks <= d preserve non-recursive read)
    for j, ms in enumerate((251.0, 337.0, 443.0)):
        d = round(ms * 0.001 * SAMPLE_RATE)
        if d <= 0 or d >= n:
            continue
        g = np.float32(math.exp(-ms * 0.001 / dec) * 0.28)
        step = min(chunk, d)
        end = n
        while end > d:
            start = max(d, end - step)
            if j % 2:
                src0 = wet[1, start - d : end - d]
                src1 = wet[0, start - d : end - d]
            else:
                src0 = wet[0, start - d : end - d]
                src1 = wet[1, start - d : end - d]
            wet[0, start:end] += g * src0
            wet[1, start:end] += g * src1
            end = start
    cutoff = 900.0 + 7500.0 * float(np.clip(tone, 0.0, 1.0))
    from vibewhl.instruments.aquanode_synths import _chunked_stereo_rbj_lowpass

    wet = _chunked_stereo_rbj_lowpass(
        wet, cutoff_hz=cutoff, resonance=0.05, poles=4, chunk_size=chunk
    )
    dry_g = np.float32(1.0 - 0.35 * m)
    wet_g = np.float32(m)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        wet[:, start:end] = dry_g * arr[:, start:end] + wet_g * wet[:, start:end]
    return wet


def _validate_choice(name: str, value: str, valid: Sequence[str]) -> str:
    if value not in valid:
        raise ParameterValidationError(
            f"Unsupported {name} {value!r}; expected one of {tuple(valid)}"
        )
    return value


class _SwtdPhysicalBase(_AquanodeBaseSynth):
    """Shared base class for SWTD Audio pure-Python physical instruments."""

    def __init__(self, *, gain: float = 0.85, seed: int = 42) -> None:
        self.gain: float = float(np.clip(gain, 0.05, 2.0))
        self.seed: int = int(seed)

    def _prepare_spans(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None,
        duration_beats: float | None,
        duration_seconds: float | None,
        tail_seconds: float,
        release_s: float,
        cc_events: Sequence[CCEvent] | None,
        tuning: Any | None = None,
    ) -> tuple[
        Timeline,
        np.ndarray,
        int,
        list[tuple[int, int, int, float, float, float, int]],
    ]:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            release_seconds=release_s,
        )
        rel_samples = max(16, round(max(0.01, float(release_s)) * float(SAMPLE_RATE)))
        cc_cache = ChannelMidiCache(cc_events, None, tl, total) if cc_events else None
        spans: list[tuple[int, int, int, float, float, float, int]] = []
        for n in notes:
            s0, gate_s = note_gate_samples(
                n,
                tl,
                min_samples=16,
                cc_cache=cc_cache,
                total_samples=total,
            )
            n_s = min(max(0, total - s0), gate_s + rel_samples)
            if n_s <= 0:
                continue
            f_hz = resolve_note_hz(n.pitch, tuning=tuning)
            if n.fine_pitch_cents:
                f_hz *= 2.0 ** (float(n.fine_pitch_cents) / 1200.0)
            vel = max(0.01, min(1.0, float(n.velocity) / 127.0))
            pan = float(np.clip(n.pan, -1.0, 1.0))
            spans.append((s0, n_s, gate_s, f_hz, vel, pan, int(n.pitch)))
        return tl, out, total, spans


# ---------------------------------------------------------------------------
# 1. PequodSynth (PEQUOD, MPL-2.0)
# ---------------------------------------------------------------------------


_PEQUOD_PRESET_CFG: dict[str, tuple[float, float, float, float, float]] = {
    # (flute_mix, organ_mix, hull_sub, breath, room)
    "abyssal_flute": (0.85, 0.25, 0.45, 0.42, 0.45),
    "organ_hull": (0.20, 0.90, 0.60, 0.20, 0.55),
    "whale_choir": (0.65, 0.55, 0.70, 0.55, 0.65),
    "sonar_pipe": (0.50, 0.75, 0.30, 0.18, 0.50),
    "deep_brass": (0.45, 0.80, 0.55, 0.30, 0.38),
    "sub_organ": (0.15, 0.70, 0.95, 0.15, 0.40),
}


class PequodSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/PEQUOD`` (MPL-2.0) deep-sea contrabass flute,
    organ pipe rank, hull sub-resonator, tape warmth & church FDN room."""

    def __init__(
        self,
        *,
        preset: str = "abyssal_flute",
        flute_mix: float | None = None,
        organ_mix: float | None = None,
        hull_sub: float | None = None,
        breath: float | None = None,
        tape_drive: float = 0.28,
        room_mix: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PEQUOD_PRESETS)
        d_fl, d_org, d_hull, d_br, d_rm = _PEQUOD_PRESET_CFG[self.preset]
        self.flute_mix = float(
            np.clip(d_fl if flute_mix is None else flute_mix, 0.0, 1.0)
        )
        self.organ_mix = float(
            np.clip(d_org if organ_mix is None else organ_mix, 0.0, 1.0)
        )
        self.hull_sub = float(
            np.clip(d_hull if hull_sub is None else hull_sub, 0.0, 1.0)
        )
        self.breath = float(np.clip(d_br if breath is None else breath, 0.0, 1.0))
        self.tape_drive = float(np.clip(tape_drive, 0.0, 1.0))
        self.room_mix = float(np.clip(d_rm if room_mix is None else room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "flute_mix": ParameterSpec("flute_mix", 0.85, 0.0, 1.0),
            "organ_mix": ParameterSpec("organ_mix", 0.25, 0.0, 1.0),
            "hull_sub": ParameterSpec("hull_sub", 0.45, 0.0, 1.0),
            "breath": ParameterSpec("breath", 0.42, 0.0, 1.0),
            "tape_drive": ParameterSpec("tape_drive", 0.28, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.45, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.2,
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
        nyq = SAMPLE_RATE * 0.44
        flute_base_w = np.array([1.0, 0.48, 0.22, 0.10, 0.05], dtype=np.float64)
        organ_ks = np.arange(1, 13, dtype=np.float64)
        organ_base_w = 1.0 / np.power(organ_ks, 1.15)
        organ_base_taus = 0.012 + 0.008 * organ_ks
        for s0, n_s, gate_s, f_hz, vel, pan, _ in spans:
            t32 = np.arange(n_s, dtype=np.float32) * np.float32(1.0 / SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, attack_s=0.055, decay_s=0.18, sustain=0.84, release_s=0.42
            ).astype(np.float32, copy=False)
            vib = np.float32(1.0) + np.float32(0.0045) * np.sin(
                np.float32(2.0 * math.pi * 4.6) * t32
            ) * np.clip(t32 * np.float32(1.0 / 0.35), np.float32(0.0), np.float32(1.0))
            phase = (2.0 * math.pi * f_hz / float(SAMPLE_RATE)) * np.cumsum(
                vib.astype(np.float64)
            )

            # Contrabass flute jet-delay waveguide harmonic profile + breath turbulence
            n_fl = min(5, int((nyq - 1e-6) / max(1.0, f_hz)))
            if n_fl > 0:
                flute = synth_harmonic_series_from_phase(
                    phase + 0.15, flute_base_w[:n_fl]
                )
            else:
                flute = np.zeros(n_s, dtype=np.float32)
            # Jet-coupled chiff & breath noise bandpassed around 1.8x fundamental
            raw_noise = rng.standard_normal(n_s).astype(np.float32)
            bp_f = float(np.clip(f_hz * 2.2, 180.0, 4800.0))
            breath_sig = _sosfilt(
                _biquad_bandpass_sos(bp_f, 1.6), raw_noise, axis=-1
            ).astype(np.float32, copy=False)
            chiff_env = np.exp(t32 * np.float32(-1.0 / 0.065))
            flute = flute * np.float32(0.72) + breath_sig * (
                np.float32(0.16) + np.float32(0.32) * chiff_env
            ) * np.float32(self.breath)

            # Organ pipe rank (12-harmonic additive with chiff onset TA curve)
            n_org = min(12, int((nyq - 1e-6) / max(1.0, f_hz)))
            if n_org > 0:
                organ = synth_harmonic_series_attack_from_phase(
                    phase, organ_base_w[:n_org], organ_base_taus[:n_org]
                ) * np.float32(0.62)
            else:
                organ = np.zeros(n_s, dtype=np.float32)

            # Hull sub-resonator (octave below + hull body formant)
            sub_f = max(24.0, f_hz * 0.5)
            ph32 = np.remainder(phase, 4.0 * math.pi).astype(np.float32)
            hull = np.sin(np.float32(0.5) * ph32) * np.float32(0.85) + np.float32(
                0.25
            ) * np.sin(ph32)
            hull = _mono_lowpass(
                hull, cutoff_hz=max(90.0, sub_f * 3.5), resonance=0.22
            ).astype(np.float32, copy=False)

            voice = (
                (
                    np.float32(self.flute_mix) * flute
                    + np.float32(self.organ_mix) * organ
                    + np.float32(self.hull_sub * 0.65) * hull
                )
                * env
                * np.float32(vel * 0.58)
            )
            _mix_voice(out, voice, s0, pan=pan)

        out = _tape_saturate(out, drive=self.tape_drive, wobble=0.14)
        out = _church_room(out, mix=self.room_mix, decay_s=2.2, tone=0.42)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 2. HeisseLuftSynth (HEISSE-LUFT, GPL-3.0)
# ---------------------------------------------------------------------------


_SAX_VOICE_PARAMS: dict[str, tuple[float, float, float, float]] = {
    # (transpose_semitones, formant1_hz, formant2_hz, reed_bite)
    "soprano": (0.0, 1250.0, 2950.0, 0.72),
    "alto": (0.0, 920.0, 2350.0, 0.65),
    "tenor": (0.0, 680.0, 1850.0, 0.58),
    "baritone": (-12.0, 480.0, 1420.0, 0.52),
}


class HeisseLuftSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HEISSE-LUFT`` (GPL-3.0) physical-modelled
    saxophone (soprano/alto/tenor/baritone) with reed nonlinearity, growl,
    sub-tone breath, key clicks, vibrato & room/tape."""

    def __init__(
        self,
        *,
        voice: str = "tenor",
        growl: float = 0.15,
        breath: float = 0.30,
        reed_stiffness: float = 0.55,
        vibrato: float = 0.35,
        room_mix: float = 0.28,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.voice = _validate_choice("voice", voice, HEISSE_LUFT_VOICES)
        self.growl = float(np.clip(growl, 0.0, 1.0))
        self.breath = float(np.clip(breath, 0.0, 1.0))
        self.reed_stiffness = float(np.clip(reed_stiffness, 0.05, 1.0))
        self.vibrato = float(np.clip(vibrato, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "growl": ParameterSpec("growl", 0.15, 0.0, 1.0),
            "breath": ParameterSpec("breath", 0.30, 0.0, 1.0),
            "reed_stiffness": ParameterSpec("reed_stiffness", 0.55, 0.05, 1.0),
            "vibrato": ParameterSpec("vibrato", 0.35, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.28, 0.0, 0.9),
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
            release_s=0.22,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        semi, f1, f2, bite = _SAX_VOICE_PARAMS[self.voice]
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, gate_s, f_hz, vel, pan, _ in spans:
            f0 = f_hz * (2.0 ** (semi / 12.0))
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, attack_s=0.028, decay_s=0.12, sustain=0.88, release_s=0.18
            )
            # Pitch scoop into note + delayed vibrato
            scoop = 1.0 - 0.018 * np.exp(-t / 0.035)
            vib_env = np.clip((t - 0.14) / 0.25, 0.0, 1.0)
            vib = 1.0 + (0.008 * self.vibrato) * vib_env * np.sin(
                2.0 * math.pi * 5.4 * t
            )
            phase = 2.0 * math.pi * np.cumsum(f0 * scoop * vib) / float(SAMPLE_RATE)

            # Conical bore supports both even and odd harmonics with single-reed clipping
            n_harm = min(18, int(nyq / max(30.0, f0)))
            roll = 0.95 + (1.0 - self.reed_stiffness) * 0.75
            if n_harm > 0:
                ks = np.arange(1, n_harm + 1, dtype=np.float64)
                weights = 1.0 / np.power(ks, roll)
                if n_harm >= 2:
                    weights[1] *= 1.18
                bore = synth_harmonic_series_from_phase(phase + 0.12, weights)
            else:
                bore = np.zeros(n_s, dtype=np.float32)

            # Single-reed asymmetric nonlinear table + vocal growl AM (32 Hz flutter)
            drive = np.float32(
                1.1 + 2.4 * bite * self.reed_stiffness * (0.45 + 0.55 * vel)
            )

            def _reed_sat(s: np.ndarray, d: np.float32 = drive) -> np.ndarray:
                return np.tanh(s * d + np.float32(0.12) * (s * s))

            reed = oversampled_saturate(
                bore,
                _reed_sat,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            if self.growl > 1e-4:
                growl_mod = 1.0 - 0.42 * self.growl * (
                    0.5 + 0.5 * np.sin(2.0 * math.pi * 31.0 * t)
                )
                reed = (
                    reed * growl_mod
                    + 0.18 * self.growl * np.sin(2.0 * math.pi * 31.0 * t) * env
                )

            # Formant resonances of conical brass body + bell
            body = _apply_body_resonances(
                reed,
                ((f1, 3.2, 0.55), (f2, 4.0, 0.35)),
            )
            # Sub-tone breath air + mechanical pad/key click transient
            air = _mono_sosfilt(
                _biquad_bandpass_sos(min(nyq * 0.8, f1 * 1.4), 1.3),
                rng.standard_normal(n_s),
            )
            key_click = rng.standard_normal(n_s) * np.exp(-t / 0.006) * 0.12
            sig = (
                (body * 0.78 + air * 0.16 * self.breath + key_click) * env * vel * 0.75
            )
            _mix_voice(out, sig, s0, pan=pan)

        out = _tape_saturate(out, drive=0.20, wobble=0.05)
        out = _church_room(out, mix=self.room_mix, decay_s=1.2, tone=0.58)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 3. HeiligsBlechleSynth (HEILIGS-BLECHLE, MPL-2.0)
# ---------------------------------------------------------------------------


_BRASS_VOICE_CFG: dict[str, tuple[float, float, float, float]] = {
    # (transpose_semi, cutoff_base, brass_bite, lip_attack_s)
    "trumpet": (0.0, 2400.0, 0.85, 0.022),
    "flugelhorn": (0.0, 1450.0, 0.48, 0.032),
    "french_horn": (0.0, 1150.0, 0.55, 0.048),
    "trombone": (0.0, 1550.0, 0.78, 0.036),
    "tuba": (-12.0, 720.0, 0.62, 0.058),
}

_HB_ENSEMBLE_AT: tuple[float, ...] = (0.0, 0.22, -0.22, 0.34, -0.34)


class HeiligsBlechleSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HEILIGS-BLECHLE`` (MPL-2.0) physical lip-reed
    brass family with mutes (open/straight/harmon/cup), bell-flare brassiness,
    and ensemble spread."""

    def __init__(
        self,
        *,
        voice: str = "trumpet",
        mute: str = "open",
        brassiness: float = 0.60,
        ensemble: int = 1,
        vibrato: float = 0.22,
        room_mix: float = 0.30,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.voice = _validate_choice("voice", voice, HEILIGS_BLECHLE_VOICES)
        self.mute = _validate_choice("mute", mute, HEILIGS_BLECHLE_MUTES)
        self.brassiness = float(np.clip(brassiness, 0.0, 1.0))
        self.ensemble = int(np.clip(ensemble, 1, len(_HB_ENSEMBLE_AT)))
        self.vibrato = float(np.clip(vibrato, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "brassiness": ParameterSpec("brassiness", 0.60, 0.0, 1.0),
            "ensemble": ParameterSpec("ensemble", 1.0, 1.0, 5.0, step=1.0),
            "vibrato": ParameterSpec("vibrato", 0.22, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.30, 0.0, 0.9),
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
            release_s=0.25,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        semi, cutoff_base, bite, atk_s = _BRASS_VOICE_CFG[self.voice]
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, gate_s, f_hz, vel, pan, _ in spans:
            f0 = f_hz * (2.0 ** (semi / 12.0))
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, attack_s=atk_s, decay_s=0.14, sustain=0.88, release_s=0.20
            )
            # Lip-reed brightness blooms slightly after onset (brass flare)
            flare_s = max(0.015, atk_s * 2.2)
            flare = np.clip(t / flare_s, 0.0, 1.0)
            flare_end = min(n_s, math.ceil(flare_s * SAMPLE_RATE))
            from vibewhl.core.dsp import (
                synth_harmonic_series_from_phase,
                synth_harmonic_series_power_weights,
            )

            bright = 0.4 + 0.6 * self.brassiness * (0.45 + 0.55 * vel) * (
                0.4 + 0.6 * flare
            )
            bright_mean = float(np.mean(bright))
            bright_ss = 0.4 + 0.6 * self.brassiness * (0.45 + 0.55 * vel)
            exp_flare = (
                1.35 - 0.55 * bright[:flare_end]
                if flare_end > 0
                else np.empty(0, dtype=np.float64)
            )
            exp_ss = 1.35 - 0.55 * bright_ss
            for p_idx in range(self.ensemble):
                detune_cents = 0.0 if p_idx == 0 else rng.uniform(-7.0, 7.0)
                fp = f0 * (2.0 ** (detune_cents / 1200.0))
                lip_blip = 1.0 - 0.014 * np.exp(-t / 0.018)
                vib = 1.0 + (0.0055 * self.vibrato) * np.sin(
                    2.0 * math.pi * (5.1 + 0.25 * p_idx) * t
                )
                ph = 2.0 * math.pi * np.cumsum(fp * lip_blip * vib) / float(SAMPLE_RATE)

                # Coupled lip-reed harmonic series (saw-like brass spectrum)
                n_harm = min(20, int(nyq / max(30.0, fp)))
                if n_harm > 0:
                    scale_w = np.ones(n_harm, dtype=np.float64)
                    if n_harm >= 3:
                        scale_w[2] = 1.0 + 0.15 * bite
                    sig_f32 = np.empty(n_s, dtype=np.float32)
                    if flare_end > 0:
                        sig_f32[:flare_end] = synth_harmonic_series_power_weights(
                            ph[:flare_end], exp_flare, scale_w
                        )
                    if flare_end < n_s:
                        ks = np.arange(1, n_harm + 1, dtype=np.float64)
                        steady_w = scale_w / np.power(ks, exp_ss)
                        sig_f32[flare_end:] = synth_harmonic_series_from_phase(
                            ph[flare_end:], steady_w
                        )
                    sig = sig_f32.astype(np.float64)
                else:
                    sig = np.zeros(n_s, dtype=np.float64)

                # Nonlinear shock-wave brassiness waveshaper (4x oversampled)
                shaper_k = 1.0 + 2.8 * self.brassiness * bite * vel * flare
                sig = oversampled_saturate(
                    sig * shaper_k,
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64) / np.tanh(shaper_k)

                # Bell / mute filtering
                cut = float(min(nyq * 0.85, cutoff_base * (0.55 + 1.65 * bright_mean)))
                sig = _mono_lowpass(sig, cutoff_hz=cut, resonance=0.16)
                if self.mute == "straight":
                    sig = _apply_body_resonances(
                        sig, ((1850.0, 4.5, 0.75), (3400.0, 5.0, 0.45))
                    )
                elif self.mute == "harmon":
                    sig = _mono_sosfilt(_biquad_bandpass_sos(2150.0, 3.8), sig) * 1.45
                elif self.mute == "cup":
                    sig = _mono_lowpass(
                        sig, cutoff_hz=float(min(1200.0, cut)), resonance=0.22
                    )

                p_pan = float(np.clip(pan + _HB_ENSEMBLE_AT[p_idx], -1.0, 1.0))
                scale = (0.72 / math.sqrt(float(self.ensemble))) * vel
                _mix_voice(out, sig * env * scale, s0, pan=p_pan)

        out = _tape_saturate(out, drive=0.18, wobble=0.04)
        out = _church_room(out, mix=self.room_mix, decay_s=1.4, tone=0.55)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 4. HeilandzackSynth (HEILANDZACK, MPL-2.0)
# ---------------------------------------------------------------------------


# Ported from HEILANDZACK/src/PluginProcessor.cpp & dsp/organ.h
_HZ_PULL_CFG: dict[str, tuple[float, tuple[tuple[int, float, float], ...], float]] = {
    # (gain_scale, ((semis, weight, bright_exp), ...), airy)
    "breath": (0.85, ((0, 1.0, -1.35), (12, 0.25, -1.55)), 0.55),
    "warm": (0.78, ((0, 1.0, -1.25), (-12, 0.45, -1.40), (12, 0.20, -1.30)), 0.25),
    "chorale": (0.88, ((0, 1.0, -1.05), (12, 0.55, -1.00), (19, 0.30, -1.10)), 0.20),
    "deep": (0.85, ((-12, 0.90, -1.20), (0, 1.0, -1.15), (7, 0.22, -1.35)), 0.18),
    "full": (
        0.92,
        (
            (-12, 0.65, -1.0),
            (0, 1.0, -0.85),
            (12, 0.65, -0.80),
            (19, 0.40, -0.85),
            (24, 0.35, -0.80),
        ),
        0.22,
    ),
}


class HeilandzackSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/HEILANDZACK`` (MPL-2.0) pipe organ with 5
    drawstop registrations, per-harmonic chiff attacks, C/C# windchest stereo
    placement, celeste detuning, wind-pressure sag & 16-path Church FDN room."""

    def __init__(
        self,
        *,
        pull: str = "chorale",
        airy: float = 0.25,
        celeste_cents: float = 3.5,
        tremulant: float = 0.0,
        room_mix: float = 0.48,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.pull = _validate_choice("pull", pull, HEILANDZACK_PULLS)
        self.airy = float(np.clip(airy, 0.0, 1.0))
        self.celeste_cents = float(np.clip(celeste_cents, 0.0, 15.0))
        self.tremulant = float(np.clip(tremulant, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.95))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "airy": ParameterSpec("airy", 0.25, 0.0, 1.0),
            "celeste_cents": ParameterSpec(
                "celeste_cents", 3.5, 0.0, 15.0, unit="cents"
            ),
            "tremulant": ParameterSpec("tremulant", 0.0, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.48, 0.0, 0.95),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.6,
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
            release_s=0.35,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        pull_gain, ranks, pull_air = _HZ_PULL_CFG[self.pull]
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, attack_s=0.025, decay_s=0.05, sustain=0.96, release_s=0.28
            )
            # C side left, C# side right, lower pipes wider (from dsp/organ.h)
            side = 1.0 if (midi_key & 1) else -1.0
            wide = float(np.clip((78.0 - midi_key) / 60.0, 0.12, 0.75))
            chest_pan = float(np.clip(pan * 0.35 + side * wide * 0.72, -1.0, 1.0))

            from vibewhl.core.dsp import synth_organ_speech_bank

            p_freqs: list[float] = []
            p_amps: list[float] = []
            p_taus: list[float] = []
            p_chiffs: list[float] = []
            p_phases: list[float] = []
            for semis, weight, bright_exp in ranks:
                fp = f_hz * (2.0 ** (semis / 12.0))
                if fp < 24.0 or fp >= nyq:
                    continue
                k_max = min(20, int(min(15500.0, nyq) / fp))
                for k in range(1, k_max + 1):
                    # Per-harmonic speech chiff (higher partials speak earlier, then settle)
                    p_freqs.append(fp * k)
                    p_amps.append(weight * (k**bright_exp))
                    p_taus.append(0.010 + 0.004 * k)
                    p_chiffs.append(0.35 if k in (2, 3, 4) else 0.0)
                    p_phases.append(float(rng.uniform(0.0, 2.0 * math.pi)))
                if self.celeste_cents > 0.2 and semis == 0:
                    fc = fp * (2.0 ** (self.celeste_cents / 1200.0))
                    p_freqs.append(fc)
                    p_amps.append(weight * 0.35)
                    p_taus.append(0.0)
                    p_chiffs.append(0.0)
                    p_phases.append(0.0)

            pipe_sum = synth_organ_speech_bank(
                n_s,
                np.array(p_freqs, dtype=np.float64),
                np.array(p_amps, dtype=np.float64),
                np.array(p_taus, dtype=np.float64),
                np.array(p_chiffs, dtype=np.float64),
                np.array(p_phases, dtype=np.float64),
                chiff_tau_s=0.028,
            ).astype(np.float64)
            trem = 1.0 + 0.06 * self.tremulant * np.sin(2.0 * math.pi * 5.6 * t)

            # Wind speech noise bandpassed around pipe mouth
            air_amt = max(self.airy, pull_air * 0.6)
            wind = _mono_sosfilt(
                _biquad_bandpass_sos(float(np.clip(f_hz * 2.5, 220.0, 5200.0)), 1.4),
                rng.standard_normal(n_s),
            )
            voice = (
                (pipe_sum * 0.32 + wind * 0.14 * air_amt)
                * env
                * trem
                * pull_gain
                * (0.55 + 0.45 * vel)
            )
            _mix_voice(out, voice, s0, pan=chest_pan)

        out = _church_room(out, mix=self.room_mix, decay_s=2.6, tone=0.52)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 5. FluegelschlagSynth (FLUEGELSCHLAG, GPL-3.0)
# ---------------------------------------------------------------------------


_FL_PRESETS: dict[str, tuple[float, float, float, float]] = {
    # (hammer_hardness, brightness, body_res, room_mix)
    "concert": (0.65, 0.72, 0.65, 0.35),
    "intimate": (0.48, 0.55, 0.72, 0.22),
    "felt": (0.22, 0.30, 0.60, 0.38),
    "bright": (0.88, 0.92, 0.58, 0.30),
    "dark_hall": (0.40, 0.42, 0.78, 0.58),
}


class FluegelschlagSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/FLUEGELSCHLAG`` (GPL-3.0) sample-free concert
    grand piano: Hertzian felt-hammer contact (``F = K * c^2.5``), stiff
    trichord strings with inharmonicity ``B``, soundboard body modes & hall."""

    def __init__(
        self,
        *,
        preset: str = "concert",
        hammer_hardness: float | None = None,
        brightness: float | None = None,
        body_resonance: float | None = None,
        inharmonicity: float = 1.0,
        room_mix: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, FLUEGELSCHLAG_PRESETS)
        d_hh, d_br, d_bd, d_rm = _FL_PRESETS[self.preset]
        self.hammer_hardness = float(
            np.clip(d_hh if hammer_hardness is None else hammer_hardness, 0.05, 1.0)
        )
        self.brightness = float(
            np.clip(d_br if brightness is None else brightness, 0.05, 1.0)
        )
        self.body_resonance = float(
            np.clip(d_bd if body_resonance is None else body_resonance, 0.0, 1.0)
        )
        self.inharmonicity = float(np.clip(inharmonicity, 0.0, 2.5))
        self.room_mix = float(np.clip(d_rm if room_mix is None else room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "hammer_hardness": ParameterSpec("hammer_hardness", 0.65, 0.05, 1.0),
            "brightness": ParameterSpec("brightness", 0.72, 0.05, 1.0),
            "body_resonance": ParameterSpec("body_resonance", 0.65, 0.0, 1.0),
            "inharmonicity": ParameterSpec("inharmonicity", 1.0, 0.0, 2.5),
            "room_mix": ParameterSpec("room_mix", 0.35, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def _render_piano_note(
        self,
        f_hz: float,
        midi_key: int,
        n_s: int,
        gate_s: int,
        vel: float,
        rng: np.random.Generator,
        *,
        apply_body: bool = True,
    ) -> np.ndarray:
        from vibewhl.core.dsp import synth_decaying_modal_bank

        t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
        nyq = SAMPLE_RATE * 0.44
        # Piano inharmonicity coefficient B scales strongly with pitch
        b_coef = 0.00018 * self.inharmonicity * (2.0 ** ((midi_key - 60) / 14.0))
        # Contact time shorter for harder hammers & higher velocity (Hertzian p=2.5)
        tau_contact = (0.0042 - 0.0028 * self.hammer_hardness) / (0.55 + 0.75 * vel)
        n_harm = min(22, int(nyq / max(28.0, f_hz)))
        # Trichord unison detuning (two/three strings per key above bass)
        unisons = (0.0,) if midi_key < 36 else (-0.85, 0.0, 0.95)
        n_uni = float(len(unisons))
        base_decay = float(np.clip(5.2 * (2.0 ** (-(midi_key - 48) / 26.0)), 0.45, 7.5))
        p_freqs: list[float] = []
        p_amps: list[float] = []
        p_decays: list[float] = []
        p_phases: list[float] = []
        for k in range(1, n_harm + 1):
            fk = f_hz * k * math.sqrt(1.0 + b_coef * (k**2))
            if fk >= nyq:
                break
            # Hertzian hammer spectral rolloff + strike point comb (1/8 string length)
            strike_comb = abs(math.sin(math.pi * k * 0.125)) + 0.15
            hammer_lpf = 1.0 / (1.0 + (fk * tau_contact * 1.8) ** 2.2)
            vel_tilt = (vel ** (0.4 + 0.08 * k)) * (0.45 + 0.55 * self.brightness)
            amp_k = (strike_comb * hammer_lpf * vel_tilt) / (k**0.75) / n_uni
            dec_k = max(0.03, base_decay / (1.0 + 0.14 * (k**1.35)))
            for u_c in unisons:
                p_freqs.append(fk * (2.0 ** (u_c / 1200.0)))
                p_amps.append(amp_k)
                p_decays.append(dec_k)
                p_phases.append(float(rng.uniform(0.0, 2.0 * math.pi)))

        sig = synth_decaying_modal_bank(
            n_s,
            np.array(p_freqs, dtype=np.float64),
            np.array(p_amps, dtype=np.float64),
            np.array(p_decays, dtype=np.float64),
            np.array(p_phases, dtype=np.float64),
        ).astype(np.float64)

        # Felt hammer thump transient
        thump = _mono_lowpass(
            rng.standard_normal(n_s) * np.exp(-t / 0.0085),
            cutoff_hz=600.0 + 2600.0 * self.hammer_hardness * vel,
            resonance=0.12,
        )
        sig = sig * 0.65 + thump * (0.12 * vel)

        # Damper release (keys > 89 are undamped in FLUEGELSCHLAG/src/Piano.h)
        if midi_key <= 89 and gate_s < n_s:
            rel_n = n_s - gate_s
            rel_t = np.arange(rel_n, dtype=np.float64) / float(SAMPLE_RATE)
            damp = np.exp(-rel_t / 0.085)
            sig[gate_s:] *= damp
        # Smooth 1.5ms onset to avoid clicks
        atk_n = min(n_s, max(8, int(0.0015 * SAMPLE_RATE)))
        sig[:atk_n] *= np.linspace(0.0, 1.0, atk_n)

        # Soundboard BodySpec resonances (48 Hz .. 7000 Hz)
        if apply_body and self.body_resonance > 0.02:
            body = _apply_body_resonances(
                sig,
                (
                    (118.0, 3.0, 0.35),
                    (275.0, 3.5, 0.28),
                    (640.0, 4.0, 0.22),
                    (1850.0, 4.5, 0.15),
                ),
            )
            sig = sig * (1.0 - 0.35 * self.body_resonance) + body * (
                0.55 * self.body_resonance
            )
        return sig

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.4,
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
        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            voice = self._render_piano_note(
                f_hz, midi_key, n_s, gate_s, vel, rng, apply_body=False
            )
            key_pan = float(
                np.clip(pan * 0.5 + ((midi_key - 60) / 48.0) * 0.45, -1.0, 1.0)
            )
            _mix_voice(out, voice, s0, pan=key_pan)

        # Hoisted LTI soundboard resonances on stereo bus (mathematically identical to per-note)
        if self.body_resonance > 0.02:
            body_out = _apply_body_resonances_stereo(
                out,
                (
                    (118.0, 3.0, 0.35),
                    (275.0, 3.5, 0.28),
                    (640.0, 4.0, 0.22),
                    (1850.0, 4.5, 0.15),
                ),
            )
            out = (
                out * np.float32(1.0 - 0.35 * self.body_resonance)
                + body_out * np.float32(0.55 * self.body_resonance)
            ).astype(np.float32, copy=False)

        out = _church_room(out, mix=self.room_mix, decay_s=1.8, tone=0.58)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 6. PustekuchenSynth (PUSTEKUCHEN, MPL-2.0)
# ---------------------------------------------------------------------------


_PK_INST_CFG: dict[str, tuple[bool, float, float, float]] = {
    # (is_reed, breath_lvl, formant_hz, harmonic_rolloff)
    "flute": (False, 0.35, 1600.0, 1.65),
    "alto_flute": (False, 0.42, 1150.0, 1.75),
    "bass_flute": (False, 0.48, 780.0, 1.85),
    "contrabass_flute": (False, 0.55, 420.0, 1.95),
    "oboe": (True, 0.22, 1450.0, 0.85),
    "cor_anglais": (True, 0.25, 1080.0, 0.95),
    "bassoon": (True, 0.26, 540.0, 1.10),
    "deep_choir": (False, 0.52, 620.0, 1.50),
}


class PustekuchenSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/PUSTEKUCHEN`` (MPL-2.0) physical woodwind &
    deep-choir tube synthesizer (flutes, oboe, cor anglais, bassoon, deep choir)."""

    def __init__(
        self,
        *,
        instrument: str = "bass_flute",
        breath: float = 0.40,
        vibrato: float = 0.32,
        room_mix: float = 0.36,
        tape_drive: float = 0.18,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.instrument = _validate_choice(
            "instrument", instrument, PUSTEKUCHEN_INSTRUMENTS
        )
        self.breath = float(np.clip(breath, 0.0, 1.0))
        self.vibrato = float(np.clip(vibrato, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))
        self.tape_drive = float(np.clip(tape_drive, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "breath": ParameterSpec("breath", 0.40, 0.0, 1.0),
            "vibrato": ParameterSpec("vibrato", 0.32, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.36, 0.0, 0.9),
            "tape_drive": ParameterSpec("tape_drive", 0.18, 0.0, 1.0),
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
            release_s=0.32,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        is_reed, inst_br, formant_hz, roll = _PK_INST_CFG[self.instrument]
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, gate_s, f_hz, vel, pan, _ in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            atk_s = (
                0.075
                if self.instrument == "deep_choir"
                else (0.032 if is_reed else 0.048)
            )
            env = _adsr(
                n_s, gate_s, attack_s=atk_s, decay_s=0.14, sustain=0.86, release_s=0.28
            )
            vib_env = np.clip((t - 0.15) / 0.30, 0.0, 1.0)
            vib = 1.0 + (0.006 * self.vibrato) * vib_env * np.sin(
                2.0 * math.pi * 5.2 * t
            )
            ph = 2.0 * math.pi * np.cumsum(f_hz * vib) / float(SAMPLE_RATE)

            from vibewhl.core.dsp import synth_harmonic_series_from_phase

            n_harm = min(18 if is_reed else 9, int(nyq / max(28.0, f_hz)))
            if n_harm > 0:
                ks = np.arange(1, n_harm + 1, dtype=np.float64)
                weights = 1.0 / np.power(ks, roll)
                if is_reed:
                    for k_idx in (1, 2, 3):
                        if k_idx < n_harm:
                            weights[k_idx] *= 1.35  # double-reed nasal formant peak
                sig = synth_harmonic_series_from_phase(ph + 0.1, weights).astype(
                    np.float64
                )
            else:
                sig = np.zeros(n_s, dtype=np.float64)
            if self.instrument == "deep_choir":
                # Signature DEEP CHOIR: detuned low tube unison + warm vowel formant
                sig += 0.55 * np.sin(ph * 0.5) + 0.35 * np.sin(ph * 1.004)
                sig = _apply_body_resonances(
                    sig, ((420.0, 3.5, 0.70), (920.0, 4.0, 0.45))
                )
            elif is_reed:
                sig = oversampled_saturate(
                    sig,
                    lambda s: np.tanh(s * np.float32(1.55)) * np.float32(0.85),
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64)
                sig = _apply_body_resonances(
                    sig, ((formant_hz, 3.8, 0.65), (formant_hz * 2.1, 4.5, 0.35))
                )
            else:
                sig = _mono_lowpass(
                    sig, cutoff_hz=min(nyq * 0.8, formant_hz * 1.8), resonance=0.12
                )

            air = _mono_sosfilt(
                _biquad_bandpass_sos(float(np.clip(formant_hz, 220.0, 5000.0)), 1.5),
                rng.standard_normal(n_s),
            )
            chiff = 1.0 + 1.4 * np.exp(-t / 0.055)
            voice = (
                (sig * 0.68 + air * 0.16 * self.breath * inst_br * chiff)
                * env
                * vel
                * 0.72
            )
            _mix_voice(out, voice, s0, pan=pan)

        out = _tape_saturate(out, drive=self.tape_drive, wobble=0.06)
        out = _church_room(out, mix=self.room_mix, decay_s=1.6, tone=0.52)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 7. NachteuleSynth (NACHTEULE, GPL-3.0)
# ---------------------------------------------------------------------------


# Ported from NACHTEULE/src/Engine.h decay curve DK[] / DR[]
_NE_DK = np.array([24, 35, 45, 50, 57, 62, 65, 71, 76, 81, 88, 100], dtype=np.float64)
_NE_DR = np.array(
    [1.5, 1.5, 1.7, 2.3, 3.0, 3.6, 4.0, 4.8, 6.0, 6.8, 9.0, 20.0], dtype=np.float64
)

_NE_PRESET_CFG: dict[str, tuple[float, float, float, float, float]] = {
    # (bell, drive, trem_depth, chorus_mix, reverb_mix)
    "init": (0.18, 0.12, 0.35, 0.10, 0.18),
    "velvet": (0.10, 0.08, 0.45, 0.28, 0.32),
    "neon_fog": (0.28, 0.25, 0.55, 0.42, 0.48),
    "night_shift": (0.22, 0.48, 0.30, 0.20, 0.26),
}


class NachteuleSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/NACHTEULE`` (GPL-3.0) Rhodes MK8-inspired
    electric piano: 6-mode steel tine & tonebar, magnetic pickup asymmetry/bark,
    preamp drive/EQ/stereo vibrato & chorus/reverb."""

    def __init__(
        self,
        *,
        preset: str = "init",
        bell: float | None = None,
        drive: float | None = None,
        tremolo_depth: float | None = None,
        tremolo_rate_hz: float = 3.6,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, NACHTEULE_PRESETS)
        d_bl, d_dr, d_tr, d_ch, d_rv = _NE_PRESET_CFG[self.preset]
        self.bell = float(np.clip(d_bl if bell is None else bell, 0.0, 1.0))
        self.drive = float(np.clip(d_dr if drive is None else drive, 0.0, 1.0))
        self.tremolo_depth = float(
            np.clip(d_tr if tremolo_depth is None else tremolo_depth, 0.0, 1.0)
        )
        self.tremolo_rate_hz = float(np.clip(tremolo_rate_hz, 0.2, 12.0))
        self.chorus_mix = float(
            np.clip(d_ch if chorus_mix is None else chorus_mix, 0.0, 1.0)
        )
        self.reverb_mix = float(
            np.clip(d_rv if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bell": ParameterSpec("bell", 0.18, 0.0, 1.0),
            "drive": ParameterSpec("drive", 0.12, 0.0, 1.0),
            "tremolo_depth": ParameterSpec("tremolo_depth", 0.35, 0.0, 1.0),
            "tremolo_rate_hz": ParameterSpec(
                "tremolo_rate_hz", 3.6, 0.2, 12.0, unit="Hz"
            ),
            "chorus_mix": ParameterSpec("chorus_mix", 0.10, 0.0, 1.0),
            "reverb_mix": ParameterSpec("reverb_mix", 0.18, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.2,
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
            release_s=0.35,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        nyq = SAMPLE_RATE * 0.44
        # 6 tine/tonebar modal ratios (fundamental + harmonic + metallic tine overtones)
        mode_ratios = (1.0, 2.0, 3.0, 6.27, 11.4, 17.6)
        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            decay_rate = float(np.interp(float(midi_key), _NE_DK, _NE_DR))
            base_tau = 4.2 / max(0.8, decay_rate * 0.45)

            # High-key softening above C5 (NACHTEULE 1.2)
            hi_soft = 1.0 - 0.35 * float(np.clip((midi_key - 72) / 28.0, 0.0, 1.0))
            amps = (
                1.0,
                0.38 * (0.4 + 0.8 * vel),
                0.20 * (vel**1.4),
                0.26 * (0.25 + 0.9 * self.bell) * (vel**1.3) * hi_soft,
                0.10 * self.bell * vel * hi_soft,
                0.05 * self.bell * vel * hi_soft,
            )
            taus = (base_tau, base_tau * 0.55, base_tau * 0.32, 0.085, 0.045, 0.025)
            m_freqs: list[float] = []
            m_amps: list[float] = []
            m_taus: list[float] = []
            for r_m, a_m, tau_m in zip(mode_ratios, amps, taus, strict=True):
                fm = f_hz * r_m
                if fm < nyq:
                    m_freqs.append(fm)
                    m_amps.append(a_m)
                    m_taus.append(max(0.012, tau_m))
            tine = synth_decaying_modal_bank(
                n_s,
                np.array(m_freqs, dtype=np.float64),
                np.array(m_amps, dtype=np.float64),
                np.array(m_taus, dtype=np.float64),
                np.zeros(len(m_freqs), dtype=np.float64),
            )

            # Magnetic pickup nonlinear asymmetry -> classic Rhodes bark on hard strikes
            bark = 0.85 + 2.6 * (vel**1.8) + 1.8 * self.drive
            b32 = np.float32(bark)
            v32 = np.float32(0.22 * vel)
            inv_b32 = np.float32(1.0 / math.tanh(max(1.0, bark * 0.85)))

            def _rhodes_sat(
                s: np.ndarray,
                b: np.float32 = b32,
                v: np.float32 = v32,
                inv: np.float32 = inv_b32,
            ) -> np.ndarray:
                return np.tanh(s * b + v * (s * s)) * inv

            pickup = oversampled_saturate(
                tine,
                _rhodes_sat,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            # Key-off damper release
            if gate_s < n_s:
                rel_t = np.arange(n_s - gate_s, dtype=np.float64) / float(SAMPLE_RATE)
                pickup[gate_s:] *= np.exp(-rel_t / 0.09)
            atk_n = min(n_s, max(8, int(0.002 * SAMPLE_RATE)))
            pickup[:atk_n] *= np.linspace(0.0, 1.0, atk_n)
            # Subtle mechanical hammer click
            pickup += rng.standard_normal(n_s) * np.exp(-t / 0.004) * 0.04 * vel
            _mix_voice(out, pickup * vel * 0.68, s0, pan=pan)

        # Stereo autopan / tremolo (Preamp.h)
        if self.tremolo_depth > 1e-4 and total > 0:
            tt = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
            lfo = np.sin(2.0 * math.pi * self.tremolo_rate_hz * tt)
            out[0] *= 1.0 - 0.5 * self.tremolo_depth * (0.5 + 0.5 * lfo)
            out[1] *= 1.0 - 0.5 * self.tremolo_depth * (0.5 - 0.5 * lfo)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out, rate_hz=0.55, depth_ms=3.2, mix=self.chorus_mix
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.0, tone=0.50)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 8. GrainPianoSynth (GRAIN-PIANO-VST + GRAIN_PIANO, GPL-3.0)
# ---------------------------------------------------------------------------


_GP_HALO_SEMITONES: dict[str, tuple[float, ...]] = {
    "off": (0.0,),
    "oct": (0.0, 12.0),
    "fifth": (0.0, 7.0),
    "oct5": (0.0, 7.0, 12.0),
    "maj": (0.0, 4.0, 7.0, 12.0),
    "min": (0.0, 3.0, 7.0, 12.0),
    "sus": (0.0, 5.0, 7.0, 12.0),
    "maj9": (0.0, 4.0, 7.0, 11.0, 14.0),
}

_GP_PRESET_CFG: dict[str, tuple[float, float, float, str, float, str]] = {
    # (mix, size_s, density, halo, reverse_prob, texture)
    "warm_light": (0.48, 0.14, 0.55, "oct", 0.15, "room"),
    "glass_cloud": (0.68, 0.11, 0.72, "oct5", 0.25, "off"),
    "felt_halo": (0.52, 0.18, 0.50, "maj", 0.10, "tape"),
    "frozen_hall": (0.78, 0.22, 0.80, "sus", 0.35, "room"),
    "tape_memory": (0.60, 0.16, 0.60, "fifth", 0.20, "vinyl"),
    "cathedral_mist": (0.72, 0.20, 0.75, "maj9", 0.30, "wind"),
    "reverse_rain": (0.65, 0.12, 0.68, "min", 0.75, "rain"),
    "deep_shimmer": (0.70, 0.19, 0.78, "oct5", 0.40, "sea"),
}


class GrainPianoSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/GRAIN-PIANO-VST`` & ``GRAIN_PIANO`` (GPL-3.0):
    live physical grand piano (FLUEGELSCHLAG core) + deterministic Hanning
    granular cloud, halo pitch intervals, textures, reverse grains & 4 world
    macros (``melt``, ``flow``, ``infinite``, ``glow``)."""

    def __init__(
        self,
        *,
        preset: str = "warm_light",
        grain_mix: float | None = None,
        grain_size_s: float | None = None,
        density: float | None = None,
        halo: str | None = None,
        reverse: float | None = None,
        texture: str | None = None,
        melt: float = 0.0,
        flow: float = 0.0,
        infinite: float = 0.0,
        glow: float = 0.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, GRAIN_PIANO_PRESETS)
        d_mix, d_sz, d_dn, d_hl, d_rv, d_tx = _GP_PRESET_CFG[self.preset]
        self.grain_mix = float(
            np.clip(d_mix if grain_mix is None else grain_mix, 0.0, 1.0)
        )
        self.grain_size_s = float(
            np.clip(d_sz if grain_size_s is None else grain_size_s, 0.025, 0.35)
        )
        self.density = float(np.clip(d_dn if density is None else density, 0.05, 1.0))
        self.halo = _validate_choice(
            "halo", d_hl if halo is None else halo, GRAIN_PIANO_HALOS
        )
        self.reverse = float(np.clip(d_rv if reverse is None else reverse, 0.0, 1.0))
        self.texture = _validate_choice(
            "texture", d_tx if texture is None else texture, GRAIN_PIANO_TEXTURES
        )
        self.melt = float(np.clip(melt, 0.0, 1.0))
        self.flow = float(np.clip(flow, 0.0, 1.0))
        self.infinite = float(np.clip(infinite, 0.0, 1.0))
        self.glow = float(np.clip(glow, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "grain_mix": ParameterSpec("grain_mix", 0.48, 0.0, 1.0),
            "grain_size_s": ParameterSpec("grain_size_s", 0.14, 0.025, 0.35, unit="s"),
            "density": ParameterSpec("density", 0.55, 0.05, 1.0),
            "reverse": ParameterSpec("reverse", 0.15, 0.0, 1.0),
            "melt": ParameterSpec("melt", 0.0, 0.0, 1.0),
            "flow": ParameterSpec("flow", 0.0, 0.0, 1.0),
            "infinite": ParameterSpec("infinite", 0.0, 0.0, 1.0),
            "glow": ParameterSpec("glow", 0.0, 0.0, 1.0),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.6,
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
            release_s=0.6,
            cc_events=cc_events,
            tuning=tuning,
        )
        # Apply GpModel.h WORLD macros (melt, flow, infinite, glow)
        eff_mix = float(
            np.clip(
                self.grain_mix + 0.45 * self.melt + 0.25 * self.flow + 0.20 * self.glow,
                0.0,
                1.0,
            )
        )
        eff_dens = float(
            np.clip(self.density + 0.35 * self.melt + 0.25 * self.flow, 0.05, 1.0)
        )
        eff_size_s = float(
            np.clip(
                self.grain_size_s + 0.08 * self.melt + 0.08 * self.flow, 0.025, 0.35
            )
        )
        eff_room = float(
            np.clip(0.32 + 0.52 * self.infinite + 0.20 * self.glow, 0.0, 0.92)
        )
        halo_semis = _GP_HALO_SEMITONES["oct5" if self.infinite > 0.35 else self.halo]

        piano_core = FluegelschlagSynth(
            preset="felt" if self.glow > 0.35 else "concert",
            room_mix=0.0,
            gain=1.0,
            seed=self.seed,
        )
        rng = np.random.default_rng(self.seed + 101)
        g_len = max(64, round(eff_size_s * SAMPLE_RATE))
        win = np.hanning(g_len)
        dry_bus = np.zeros_like(out)
        cloud_bus = np.zeros_like(out)

        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            dry_v = piano_core._render_piano_note(f_hz, midi_key, n_s, gate_s, vel, rng)
            _mix_voice(dry_bus, dry_v, s0, pan=pan)

            # Spawn deterministic Hanning grains from the live piano buffer
            n_grains = max(
                4, round((n_s / float(SAMPLE_RATE)) * (6.0 + 22.0 * eff_dens))
            )
            for _ in range(n_grains):
                src_pos = int(rng.integers(0, max(1, n_s - g_len // 2)))
                semi = float(halo_semis[int(rng.integers(0, len(halo_semis)))])
                rate = 2.0 ** (semi / 12.0)
                idx = src_pos + np.arange(g_len, dtype=np.float64) * rate
                idx = np.clip(idx, 0.0, float(n_s - 1))
                grain = np.interp(idx, np.arange(n_s, dtype=np.float64), dry_v)
                if rng.random() < self.reverse:
                    grain = grain[::-1].copy()
                grain = grain * win * (0.42 / math.sqrt(max(1.0, eff_dens * 6.0)))
                dst = s0 + int(rng.integers(0, max(1, n_s)))
                if dst < total:
                    g_pan = float(np.clip(pan + rng.uniform(-0.75, 0.75), -1.0, 1.0))
                    _mix_voice(cloud_bus, grain, dst, pan=g_pan)

        # Ambient texture layer (TEX_RAIN / VINYL / TAPE / WIND / SEA / ROOM)
        if self.texture != "off" and total > 0:
            tex_noise = rng.standard_normal((2, total))
            if self.texture in ("rain", "vinyl"):
                tex = (
                    _mono_sosfilt(_biquad_bandpass_sos(4200.0, 1.2), tex_noise[0])
                    * 0.018
                )
                cloud_bus[0] += tex
                cloud_bus[1] += (
                    _mono_sosfilt(_biquad_bandpass_sos(3900.0, 1.2), tex_noise[1])
                    * 0.018
                )
            elif self.texture in ("wind", "sea"):
                t_all = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
                swell = 0.5 + 0.5 * np.sin(2.0 * math.pi * 0.22 * t_all)
                for ch in range(2):
                    cloud_bus[ch] += (
                        _mono_lowpass(tex_noise[ch], cutoff_hz=680.0, resonance=0.25)
                        * 0.025
                        * swell
                    )
            else:
                for ch in range(2):
                    cloud_bus[ch] += (
                        _mono_lowpass(tex_noise[ch], cutoff_hz=1800.0, resonance=0.10)
                        * 0.012
                    )

        out = dry_bus * (1.0 - 0.55 * eff_mix) + cloud_bus * eff_mix
        out = _church_room(
            out, mix=eff_room, decay_s=2.4 + 1.8 * self.infinite, tone=0.55
        )
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 9. SaitensprungSynth (SAITENSPRUNG, MPL-2.0)
# ---------------------------------------------------------------------------


_SAITEN_MODES: dict[str, tuple[float, float, float, float]] = {
    # (pluck_pos, brightness, decay_s, body_mix)
    "harp": (0.28, 0.65, 2.2, 0.55),
    "zither": (0.14, 0.85, 1.8, 0.48),
    "koto": (0.10, 0.90, 1.4, 0.62),
    "lute": (0.22, 0.52, 1.3, 0.68),
    "harpsichord": (0.08, 0.96, 1.5, 0.42),
}


class SaitensprungSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/SAITENSPRUNG`` (MPL-2.0) plucked string physical
    model (harp, zither, koto, lute, harpsichord) with Karplus-Strong waveguide,
    pluck-position comb filtering, sympathetic body resonances & stereo spread."""

    def __init__(
        self,
        *,
        mode: str = "harp",
        brightness: float | None = None,
        pluck_position: float | None = None,
        decay_s: float | None = None,
        room_mix: float = 0.28,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.mode = _validate_choice("mode", mode, SAITENSPRUNG_MODES)
        d_pos, d_br, d_dec, d_bm = _SAITEN_MODES[self.mode]
        self.pluck_position = float(
            np.clip(d_pos if pluck_position is None else pluck_position, 0.04, 0.48)
        )
        self.brightness = float(
            np.clip(d_br if brightness is None else brightness, 0.05, 1.0)
        )
        self.decay_s = float(np.clip(d_dec if decay_s is None else decay_s, 0.2, 5.0))
        self._body_mix = d_bm
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "brightness": ParameterSpec("brightness", 0.65, 0.05, 1.0),
            "pluck_position": ParameterSpec("pluck_position", 0.28, 0.04, 0.48),
            "decay_s": ParameterSpec("decay_s", 2.2, 0.2, 5.0, unit="s"),
            "room_mix": ParameterSpec("room_mix", 0.28, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.4,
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
            release_s=self.decay_s * 0.45,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _, f_hz, vel, pan, midi_key in spans:
            damping = float(
                np.clip(0.9994 - 0.0045 * (1.0 - self.brightness), 0.985, 0.9995)
            )
            sig = _karplus_strong_pluck(
                f_hz,
                n_s,
                damping=damping,
                brightness=self.brightness,
                pick_pos=self.pluck_position,
                rng=rng,
            )
            t32 = np.arange(n_s, dtype=np.float32) * np.float32(1.0 / SAMPLE_RATE)
            sig = sig.astype(np.float32, copy=False) * np.exp(
                t32 * np.float32(-1.0 / max(0.2, self.decay_s))
            )
            str_pan = float(
                np.clip(pan * 0.5 + ((midi_key - 60) / 36.0) * 0.4, -1.0, 1.0)
            )
            _mix_voice(out, sig * np.float32(vel * 0.82), s0, pan=str_pan)

        # Hoisted LTI body resonances on stereo bus (mathematically identical to per-note)
        body_out = _apply_body_resonances_stereo(
            out,
            ((165.0, 3.2, 0.45), (390.0, 3.8, 0.35), (920.0, 4.2, 0.22)),
        )
        out = (
            out * np.float32(1.0 - 0.35 * self._body_mix)
            + body_out * np.float32(self._body_mix)
        ).astype(np.float32, copy=False)

        out = _church_room(out, mix=self.room_mix, decay_s=1.5, tone=0.60)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 10. WuestenwindSynth (WUESTENWIND, MPL-2.0)
# ---------------------------------------------------------------------------


class WuestenwindSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/WUESTENWIND`` (MPL-2.0) Middle Eastern ney reed
    flute (husky ground register down to bass ney) with quarter-tone Arabic
    maqam scales, oblique-edge breath turbulence & desert room."""

    def __init__(
        self,
        *,
        maqam: str = "hijaz",
        breathiness: float = 0.55,
        bass_register: bool = False,
        vibrato: float = 0.42,
        room_mix: float = 0.40,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.maqam = _validate_choice("maqam", maqam, WUESTENWIND_MAQAMS)
        self.breathiness = float(np.clip(breathiness, 0.05, 1.0))
        self.bass_register = bool(bass_register)
        self.vibrato = float(np.clip(vibrato, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "breathiness": ParameterSpec("breathiness", 0.55, 0.05, 1.0),
            "bass_register": ParameterSpec("bass_register", 0.0, 0.0, 1.0, step=1.0),
            "vibrato": ParameterSpec("vibrato", 0.42, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.40, 0.0, 0.9),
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
            release_s=0.35,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            f0 = _apply_maqam_pitch(f_hz, midi_key, self.maqam)
            if self.bass_register:
                f0 *= 0.5
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, attack_s=0.065, decay_s=0.16, sustain=0.84, release_s=0.32
            )
            # Expressive ney onset pitch bend & micro-vibrato
            scoop = 1.0 - 0.025 * np.exp(-t / 0.055)
            vib = 1.0 + (0.0085 * self.vibrato) * np.clip(
                (t - 0.12) / 0.25, 0.0, 1.0
            ) * np.sin(2.0 * math.pi * 5.0 * t)
            ph = 2.0 * math.pi * np.cumsum(f0 * scoop * vib) / float(SAMPLE_RATE)

            # Open bamboo tube: strong fundamental + breathy 2nd/3rd harmonics
            tube = np.zeros(n_s, dtype=np.float64)
            for k, a in ((1, 1.0), (2, 0.44), (3, 0.18), (4, 0.08), (5, 0.04)):
                if f0 * k < nyq:
                    tube += a * np.sin(k * ph)
            # Husky oblique-rim breath turbulence (signature ney sound)
            air_lo = _mono_sosfilt(
                _biquad_bandpass_sos(float(np.clip(f0 * 1.5, 180.0, 3200.0)), 1.6),
                rng.standard_normal(n_s),
            )
            air_hi = _mono_sosfilt(
                _biquad_bandpass_sos(float(np.clip(f0 * 3.8, 900.0, 6500.0)), 1.2),
                rng.standard_normal(n_s),
            )
            husky = (
                (air_lo * 0.65 + air_hi * 0.45)
                * self.breathiness
                * (0.35 + 0.65 * np.exp(-t / 0.09))
            )
            voice = (tube * 0.65 + husky * 0.42) * env * vel * 0.78
            _mix_voice(out, voice, s0, pan=pan)

        out = _church_room(out, mix=self.room_mix, decay_s=1.9, tone=0.50)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 11. TrauerklossSynth (TRAUERKLOSS, MPL-2.0)
# ---------------------------------------------------------------------------


class TrauerklossSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/TRAUERKLOSS`` (MPL-2.0) Armenian duduk (down to
    bass duduk) with apricot-wood cylindrical bore, wide double-reed odd-harmonic
    emphasis, crying pitch-scoop onset, second-player ``dam`` root drone & maqams."""

    def __init__(
        self,
        *,
        maqam: str = "bayati",
        dam_level: float = 0.28,
        dam_root: int = 50,
        bass_duduk: bool = False,
        vibrato: float = 0.45,
        room_mix: float = 0.42,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.maqam = _validate_choice("maqam", maqam, TRAUERKLOSS_MAQAMS)
        self.dam_level = float(np.clip(dam_level, 0.0, 1.0))
        self.dam_root = int(np.clip(dam_root, 28, 72))
        self.bass_duduk = bool(bass_duduk)
        self.vibrato = float(np.clip(vibrato, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.9))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "dam_level": ParameterSpec("dam_level", 0.28, 0.0, 1.0),
            "dam_root": ParameterSpec("dam_root", 50.0, 28.0, 72.0, step=1.0),
            "bass_duduk": ParameterSpec("bass_duduk", 0.0, 0.0, 1.0, step=1.0),
            "vibrato": ParameterSpec("vibrato", 0.45, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.42, 0.0, 0.9),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def _duduk_voice(
        self,
        f0: float,
        n_s: int,
        gate_s: int,
        vel: float,
        rng: np.random.Generator,
        *,
        is_dam: bool = False,
    ) -> np.ndarray:
        t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
        nyq = SAMPLE_RATE * 0.44
        env = _adsr(
            n_s,
            gate_s,
            attack_s=0.18 if is_dam else 0.075,
            decay_s=0.18,
            sustain=0.90,
            release_s=0.40,
        )
        # Signature Armenian duduk crying scoop & expressive slow vibrato
        scoop = 1.0 if is_dam else (1.0 - 0.032 * np.exp(-t / 0.075))
        vib_rate = 4.2 if is_dam else 4.9
        vib_amt = (0.002 if is_dam else 0.0095) * self.vibrato
        vib = 1.0 + vib_amt * np.clip((t - 0.14) / 0.28, 0.0, 1.0) * np.sin(
            2.0 * math.pi * vib_rate * t
        )
        ph = 2.0 * math.pi * np.cumsum(f0 * scoop * vib) / float(SAMPLE_RATE)

        # Cylindrical apricot-wood bore + wide double reed: warm odd-harmonic dominance
        n_harm = min(14, int(nyq / max(28.0, f0)))
        if n_harm > 0:
            ks = np.arange(1, n_harm + 1, dtype=np.float64)
            odd_boost = np.where((ks.astype(np.int64) % 2) == 1, 1.25, 0.55)
            weights = odd_boost / np.power(ks, 1.15)
            sig = synth_harmonic_series_from_phase(ph + 0.08, weights)
        else:
            sig = np.zeros(n_s, dtype=np.float32)
        sig = oversampled_saturate(
            sig,
            lambda s: np.tanh(s * np.float32(1.35)) * np.float32(0.82),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        ).astype(np.float64)
        # Warm vocal-like apricot-wood formants (550 Hz & 1350 Hz)
        sig = _apply_body_resonances(sig, ((560.0, 3.4, 0.65), (1320.0, 4.0, 0.35)))
        sig = _mono_lowpass(sig, cutoff_hz=min(nyq * 0.75, 2400.0), resonance=0.10)
        air = (
            _mono_sosfilt(_biquad_bandpass_sos(980.0, 1.5), rng.standard_normal(n_s))
            * 0.07
        )
        return (sig + air) * env * vel * 0.72

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.1,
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
            release_s=0.42,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        first_s0: int | None = None
        last_end = 0
        for s0, n_s, gate_s, f_hz, vel, pan, midi_key in spans:
            f0 = _apply_maqam_pitch(f_hz, midi_key, self.maqam)
            if self.bass_duduk:
                f0 *= 0.5
            voice = self._duduk_voice(f0, n_s, gate_s, vel, rng, is_dam=False)
            _mix_voice(out, voice, s0, pan=pan)
            if first_s0 is None or s0 < first_s0:
                first_s0 = s0
            last_end = max(last_end, s0 + gate_s)

        # Second player holding the root (dam) drone
        if self.dam_level > 1e-4 and first_s0 is not None and last_end > first_s0:
            dam_n = min(
                total - first_s0, (last_end - first_s0) + int(0.45 * SAMPLE_RATE)
            )
            if dam_n > 32:
                dam_hz = resolve_note_hz(self.dam_root, tuning=tuning) * (
                    0.5 if self.bass_duduk else 1.0
                )
                dam_v = self._duduk_voice(
                    dam_hz, dam_n, max(16, last_end - first_s0), 0.75, rng, is_dam=True
                )
                _mix_voice(out, dam_v * self.dam_level * 0.65, first_s0, pan=-0.18)

        out = _church_room(out, mix=self.room_mix, decay_s=2.1, tone=0.45)
        return self._finalize(out * self.gain, cc_events, tl, total)


# ---------------------------------------------------------------------------
# 12. SandmanSynth (SANDMAN, MPL-2.0)
# ---------------------------------------------------------------------------


_SANDMAN_MODES: dict[str, tuple[tuple[float, ...], tuple[float, ...], float]] = {
    # (modal_ratios, modal_amps, base_decay_s)
    "celesta": ((1.0, 2.756, 5.404, 8.93), (1.0, 0.35, 0.14, 0.05), 1.8),
    "music_box": ((1.0, 2.0, 4.18, 6.27, 9.8), (1.0, 0.25, 0.32, 0.16, 0.08), 1.5),
    "kalimba": ((1.0, 2.85, 6.25, 11.2), (1.0, 0.22, 0.12, 0.04), 1.3),
    "glass_harp": ((1.0, 2.32, 3.85, 5.42), (1.0, 0.30, 0.15, 0.06), 2.8),
    "vibraphone": ((1.0, 4.0, 10.0), (1.0, 0.28, 0.07), 2.5),
}


class SandmanSynth(_SwtdPhysicalBase):
    """Port of ``swtdr34mz-afk/SANDMAN`` (MPL-2.0) dreamy lullaby mallet,
    celesta, music-box, kalimba, glass-harp & vibraphone modal instrument with
    gentle tape flutter, octave shimmer & warm sleep-room reverb."""

    def __init__(
        self,
        *,
        mode: str = "celesta",
        shimmer: float = 0.28,
        flutter: float = 0.22,
        warmth: float = 0.65,
        room_mix: float = 0.45,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.mode = _validate_choice("mode", mode, SANDMAN_MODES)
        self.shimmer = float(np.clip(shimmer, 0.0, 1.0))
        self.flutter = float(np.clip(flutter, 0.0, 1.0))
        self.warmth = float(np.clip(warmth, 0.0, 1.0))
        self.room_mix = float(np.clip(room_mix, 0.0, 0.95))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "shimmer": ParameterSpec("shimmer", 0.28, 0.0, 1.0),
            "flutter": ParameterSpec("flutter", 0.22, 0.0, 1.0),
            "warmth": ParameterSpec("warmth", 0.65, 0.0, 1.0),
            "room_mix": ParameterSpec("room_mix", 0.45, 0.0, 0.95),
            "gain": ParameterSpec("gain", 0.85, 0.05, 2.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 1.6,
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
            release_s=0.6,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        ratios, amps, base_dec = _SANDMAN_MODES[self.mode]
        nyq = SAMPLE_RATE * 0.44
        for s0, n_s, _, f_hz, vel, pan, midi_key in spans:
            t32 = np.arange(n_s, dtype=np.float32) * np.float32(1.0 / SAMPLE_RATE)
            atk_s = 0.045 if self.mode == "glass_harp" else 0.004
            atk_env = np.float32(1.0) - np.exp(t32 * np.float32(-1.0 / atk_s))
            m_freqs_s: list[float] = []
            m_amps_s: list[float] = []
            m_decs_s: list[float] = []
            for idx, (r_m, a_m) in enumerate(zip(ratios, amps, strict=True)):
                fm = f_hz * r_m
                if fm < nyq:
                    dec_m = base_dec / (1.0 + 0.85 * idx)
                    m_freqs_s.append(fm)
                    m_amps_s.append(a_m)
                    m_decs_s.append(max(0.06, dec_m))
            sig = synth_decaying_modal_bank(
                n_s,
                np.array(m_freqs_s, dtype=np.float64),
                np.array(m_amps_s, dtype=np.float64),
                np.array(m_decs_s, dtype=np.float64),
                np.zeros(len(m_freqs_s), dtype=np.float64),
            )
            if self.shimmer > 1e-4 and f_hz * 2.0 < nyq:
                shim_env = np.clip(
                    t32 * np.float32(1.0 / 0.18), np.float32(0.0), np.float32(1.0)
                ) * np.exp(t32 * np.float32(-1.0 / (base_dec * 1.1)))
                sig += (
                    np.float32(0.30 * self.shimmer)
                    * shim_env
                    * np.sin(t32 * np.float32(2.0 * math.pi * (f_hz * 2.0)))
                )
            if self.mode == "vibraphone":
                sig *= np.float32(1.0) + np.float32(0.14) * np.sin(
                    t32 * np.float32(2.0 * math.pi * 5.2)
                )
            # Soft felt mallet strike
            mallet = _mono_lowpass(
                rng.standard_normal(n_s).astype(np.float32)
                * np.exp(t32 * np.float32(-1.0 / 0.005)),
                cutoff_hz=1200.0 + 2200.0 * vel,
                resonance=0.10,
            ).astype(np.float32, copy=False)
            sig = (sig * atk_env + mallet * np.float32(0.06 * vel)) * np.float32(
                vel * 0.68
            )
            key_pan = float(
                np.clip(pan * 0.5 + ((midi_key - 60) / 40.0) * 0.45, -1.0, 1.0)
            )
            _mix_voice(out, sig, s0, pan=key_pan)

        # Hoisted static LTI warmth lowpass on stereo bus (mathematically identical)
        out = _apply_liquid_lowpass(
            out,
            cutoff_hz=2200.0 + 9000.0 * (1.0 - 0.65 * self.warmth),
            resonance=0.06,
        )

        out = _tape_saturate(out, drive=0.15 * self.warmth, wobble=self.flutter * 0.45)
        out = _church_room(out, mix=self.room_mix, decay_s=2.4, tone=0.55)
        return self._finalize(out * self.gain, cc_events, tl, total)
