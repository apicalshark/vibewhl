"""SWTD Audio Poly / Hybrid / Vintage / West-Coast / Pad Synthesizers (17 engines).

Pure-Python/NumPy/SciPy ports of 17 ``swtdr34mz-afk`` polyphonic, binaural,
physical-steam, microtonal-drone, West-Coast wavefolder, subharmonic, and
hybrid synthesizers (upstream MPL-2.0, compatible with ``vibewhl``'s
GPL-3.0-or-later license; zero samples, strictly lazy ``scipy`` imports):

1. ``CruiseSynth`` (CRUISE, MPL-2.0) — 8-voice bi-timbral analog-modelling
   polysynth with dual 4-pole ladder filters (series/stereo/parallel) & diffusion delay
2. ``Solarium23ASynth`` (SOLARIUM-23A, MPL-2.0) — 8-voice microtonal drone &
   ambient machine with swirl/orbit detuning, dual 12 dB stereo filter & distortion
3. ``SaunaSynth`` (SAUNA, MPL-2.0) — Erica Synths Steampipe-inspired 8-voice
   physical modelling synth (steam exciter, waveguide pipe, push/pull saturator & room)
4. ``DrohneSynth`` (DROHNE, MPL-2.0) — Neutral Labs Queen Elmyra-inspired 8-voice
   drone machine (wave/FM/resonator/chord/supersaw/noise + stereo tube & multimode filter)
5. ``HolzwegSynth`` (HOLZWEG, MPL-2.0) — Moog Labyrinth-inspired parallel
   generative West-Coast synth (dual VCOs, sine wavefolder & SVF in parallel/series)
6. ``UBootSynth`` (U-BOOT, MPL-2.0) — Subharmonicon-inspired polyrhythmic
   subharmonic synth (2 VCOs + 4 integer subharmonic dividers + 24 dB ladder)
7. ``Suedpol1ASynth`` (SUEDPOL-1A, MPL-2.0) — Nord Lead A1-inspired VA synth
   (detune/sync/FM/AM/supersaw osc configs + 12/24 dB ladder/TB filters + ensemble)
8. ``ReevesSynth`` (REEVES, MPL-2.0) — Sequential Prophet Rev2-inspired 16-voice
   polysynth (DCO shape mod + Curtis 2/4-pole LP + stereo spread + chorus/reverb)
9. ``F1veSynth`` (F1VE, MPL-2.0) — Sequential Take 5-inspired 5/10-voice polysynth
   (continuous sine->saw->square->pulse + linear FM 2->1 + 4-pole ladder + plate reverb)
10. ``PipapoSynth`` (PIPAPO, MPL-2.0) — Novation Peak-inspired 8/16-voice Oxford-osc
    polysynth (3 dense/wavetable oscs + pre/post drive SVF + VCA distortion + FX)
11. ``GalaSh1tSynth`` (GALA_SH-1T / SCH1T, MPL-2.0) — Roland GAIA SH-01-inspired
    3-tone trance VA synth (supersaw/sync/ring + multimode filter + 9-mode clipper)
12. ``HolymolySynth`` (HOLYMOLY, MPL-2.0) — DSI Poly Evolver-inspired hybrid synth
    (2 analog + 2 digital oscs + stereo LP + tuned feedback + 3-tap delay + output hack)
13. ``TreegoneSynth`` (TREEGONE, MPL-2.0) — Sequential Trigon-6-inspired 6/12-voice
    polysynth (3 VCOs + switchable OTA/Ladder/SVF filters + feedback drive + Poly Mod)
14. ``HydrateSynth`` (HYDRATE / DURST, MPL-2.0) — ASM Hydrasynth-inspired
    wave-morphing polysynth (wave-scan oscs + 8 Mutator modes + dual filters + FX)
15. ``HartermistSynth`` (HARTERMIST, MPL-2.0) — Dreadbox Artemis-inspired 6-voice
    polysynth (dual VCOs + wavefold/FM + 12/24 dB LP + HP + chorus/delay/reverb)
16. ``Konsequent37Synth`` (Konsequent-37, MPL-2.0) — Moog Subsequent 37-inspired
    mono/duo bass synth (continuous VCOs + sub + feedback mixer + 4-slope ladder + Multidrive)
17. ``UlisDmnaSynth`` (ULIS-DMNA / HERRIN, MPL-2.0) — UDO DMNO-inspired 8-voice
    binaural hybrid synth (twin stereo DDS super-osc cores + dual-core stereo OTA filter)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.aquanode_synths import (
    _adsr,
    _apply_stereo_chorus,
    _mix_voice,
)
from vibewhl.instruments.protocol import ParameterSpec
from vibewhl.instruments.swtd_physical import _church_room, _mono_lowpass
from vibewhl.instruments.swtd_synths_analog import (
    _bitcrush,
    _comb_filter,
    _filter_env_cutoff,
    _highpass_12db,
    _ladder_filter,
    _morph_wave,
    _polyblep_pulse,
    _polyblep_saw,
    _sem_filter,
    _soft_clip,
    _stereo_delay,
    _supersaw,
    _SwtdSynthBase,
    _triangle_wave,
    _validate_choice,
    _vintage_factor,
    _wavefold,
)

# ---------------------------------------------------------------------------
# Public preset / mode tuples
# ---------------------------------------------------------------------------

CRUISE_ROUTINGS: tuple[str, ...] = ("series", "stereo", "parallel")
CRUISE_PRESETS: tuple[str, ...] = (
    "init",
    "warm_strings",
    "glass_pad",
    "velvet_pad",
    "dark_matter",
    "overload_bass",
    "acid_line",
    "rubber_bass",
)

SOLARIUM23A_PRESETS: tuple[str, ...] = (
    "init",
    "dusk_choir",
    "solar_orbit",
    "sub_temple",
)

SAUNA_PRESETS: tuple[str, ...] = ("init", "kesseldruck", "hot_stones", "aufguss")

DROHNE_MODES: tuple[str, ...] = ("wave", "fm", "reso", "chord", "supersaw", "noise")
DROHNE_PRESETS: tuple[str, ...] = ("init", "hive_mind", "copper_swarm", "iron_tube")

HOLZWEG_ORDERS: tuple[str, ...] = ("parallel", "vcw_vcf", "vcf_vcw")
HOLZWEG_PRESETS: tuple[str, ...] = ("init", "lost_trail", "tree_knock", "folded_root")

UBOOT_PRESETS: tuple[str, ...] = ("init", "deep_dive", "sonar_ping", "ballast")

SUEDPOL1A_CONFIGS: tuple[str, ...] = ("detune", "sync", "fm", "am", "supersaw")
SUEDPOL1A_PRESETS: tuple[str, ...] = (
    "init",
    "sync_lead",
    "spitze_solo",
    "supersaw_lead",
    "fm_lead",
    "tb_acid",
    "fat_bass",
)

REEVES_PRESETS: tuple[str, ...] = (
    "rev_pad",
    "brass_section",
    "orakel_strings",
    "sync_lead",
    "fat_unison_bass",
    "glass_bell_fm",
    "hollow_2pole",
    "shimmer_space",
)

F1VE_PRESETS: tuple[str, ...] = (
    "golden_hour",
    "profi_brass",
    "hard_sync_lead",
    "rhodey",
    "velvet_poly",
    "cream_poly",
    "gnarly_organ",
    "soft_pluck",
)

PIPAPO_PRESETS: tuple[str, ...] = (
    "oxford_pad",
    "dense_strings",
    "acid_peak",
    "glass_lead",
    "warm_bass",
)

GALA_SH1T_PRESETS: tuple[str, ...] = (
    "glitzer_trance",
    "supersaw_anthem",
    "sync_scream",
    "euphoria_lead",
    "acid_lead",
    "trance_pad",
)

HOLYMOLY_PRESETS: tuple[str, ...] = (
    "init",
    "glass_choir",
    "drift_cathedral",
    "gravity_well",
)

TREEGONE_FILTERS: tuple[str, ...] = ("ota", "ladder", "svf")
TREEGONE_PRESETS: tuple[str, ...] = (
    "titan_ensemble",
    "molten_core",
    "gravity_lead",
    "crimson_brass",
    "polymod_glass",
    "svf_haze",
    "ladder_bass",
)

HYDRATE_MUTATORS: tuple[str, ...] = (
    "fm",
    "stack",
    "sync",
    "pw_orig",
    "pw_sqz",
    "pw_asm",
    "harm",
    "phaz",
)
HYDRATE_PRESETS: tuple[str, ...] = (
    "glass_cathedral",
    "neon_cascade",
    "silk_orchestra",
    "vox_machina",
    "harmonic_tides",
    "durst_dawn",
)

HARTERMIST_PRESETS: tuple[str, ...] = (
    "moonlit_pad",
    "nymph_choir",
    "silver_strings",
    "shimmer_grove",
    "sub_drone",
    "forest_keys",
)

KONSEQUENT37_PRESETS: tuple[str, ...] = (
    "init",
    "foundation",
    "growl",
    "wide_reese",
    "acid_line",
    "sub_quake",
    "solo_lead",
    "sync_scream",
)

ULIS_DMNA_PRESETS: tuple[str, ...] = (
    "init",
    "velvet_domina",
    "binaural_haze",
    "glass_cathedral",
    "slow_bloom",
    "silk_strings",
    "obsidian_ep",
    "sub_dominant",
)


# ---------------------------------------------------------------------------
# 18. CruiseSynth (CRUISE — 8-voice bi-timbral dual-ladder polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_CRUISE_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {
        "routing": "stereo",
        "cutoff_hz": 2600.0,
        "resonance": 0.28,
        "delay_mix": 0.24,
    },
    "warm_strings": {
        "routing": "stereo",
        "cutoff_hz": 2200.0,
        "resonance": 0.22,
        "delay_mix": 0.35,
    },
    "glass_pad": {
        "routing": "parallel",
        "cutoff_hz": 3800.0,
        "resonance": 0.34,
        "delay_mix": 0.45,
    },
    "velvet_pad": {
        "routing": "stereo",
        "cutoff_hz": 1750.0,
        "resonance": 0.26,
        "delay_mix": 0.42,
    },
    "dark_matter": {
        "routing": "series",
        "cutoff_hz": 1150.0,
        "resonance": 0.48,
        "delay_mix": 0.38,
    },
    "overload_bass": {
        "routing": "series",
        "cutoff_hz": 950.0,
        "resonance": 0.52,
        "delay_mix": 0.12,
    },
    "acid_line": {
        "routing": "series",
        "cutoff_hz": 880.0,
        "resonance": 0.72,
        "delay_mix": 0.22,
    },
    "rubber_bass": {
        "routing": "parallel",
        "cutoff_hz": 1200.0,
        "resonance": 0.56,
        "delay_mix": 0.16,
    },
}


class CruiseSynth(_SwtdSynthBase):
    """8-voice bi-timbral analog-modelling polysynth with dual 4-pole ladders (``CRUISE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        routing: str | None = None,
        wave_mix: float = 0.55,
        mod_osc_amt: float = 0.14,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        filter_spread: float = 0.22,
        delay_mix: float | None = None,
        attack_s: float = 0.018,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 201,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, CRUISE_PRESETS)
        cfg = _CRUISE_PRESET_MAP[self.preset]
        self.routing = _validate_choice(
            "routing",
            str(cfg["routing"] if routing is None else routing),
            CRUISE_ROUTINGS,
        )
        self.wave_mix = float(np.clip(wave_mix, 0.0, 1.0))
        self.mod_osc_amt = float(np.clip(mod_osc_amt, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.filter_spread = float(np.clip(filter_spread, -1.0, 1.0))
        self.delay_mix = float(
            np.clip(cfg["delay_mix"] if delay_mix is None else delay_mix, 0.0, 0.85)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wave_mix": ParameterSpec("wave_mix", self.wave_mix, 0.0, 1.0),
            "mod_osc_amt": ParameterSpec("mod_osc_amt", self.mod_osc_amt, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "filter_spread": ParameterSpec(
                "filter_spread", self.filter_spread, -1.0, 1.0
            ),
            "delay_mix": ParameterSpec("delay_mix", self.delay_mix, 0.0, 0.85),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            mod_osc = np.sin(2.0 * math.pi * freq * 0.5 * t) * self.mod_osc_amt * 0.2
            o1 = _morph_wave(freq * t + mod_osc, freq / SAMPLE_RATE, self.wave_mix)
            o2 = _morph_wave(
                freq * 1.0045 * t, freq / SAMPLE_RATE, 1.0 - self.wave_mix * 0.4
            )
            mix = 0.52 * o1 + 0.48 * o2
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc1 = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.35, freq)
            fc2 = float(
                np.clip(fc1 * (2.0 ** (self.filter_spread * 1.4)), 55.0, 18000.0)
            )
            if self.routing == "series":
                fl = _ladder_filter(
                    _ladder_filter(mix, fc1, self.resonance, drive=1.25, poles=4),
                    fc2,
                    self.resonance * 0.6,
                    poles=2,
                )
                fr = fl
            elif self.routing == "parallel":
                fl = _ladder_filter(mix, fc1, self.resonance, drive=1.2, poles=4)
                fr = _sem_filter(mix, fc2, self.resonance, morph=0.45)
            else:
                fl = _ladder_filter(mix, fc1, self.resonance, drive=1.2, poles=4)
                fr = _ladder_filter(mix, fc2, self.resonance, drive=1.2, poles=4)
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.48, fr * env * vel * 0.48], axis=0),
                start,
            )
        out = _stereo_delay(
            out, delay_ms=310.0, feedback=0.42, mix=self.delay_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 19. Solarium23ASynth (SOLARIUM-23A — microtonal 8-voice drone, MPL-2.0)
# ---------------------------------------------------------------------------

_SOLARIUM_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "swirl": 0.35,
        "orbit_rate": 0.25,
        "cutoff_hz": 2200.0,
        "drive": 0.25,
        "reverb_mix": 0.42,
    },
    "dusk_choir": {
        "swirl": 0.58,
        "orbit_rate": 0.38,
        "cutoff_hz": 1850.0,
        "drive": 0.30,
        "reverb_mix": 0.62,
    },
    "solar_orbit": {
        "swirl": 0.72,
        "orbit_rate": 0.65,
        "cutoff_hz": 3100.0,
        "drive": 0.40,
        "reverb_mix": 0.55,
    },
    "sub_temple": {
        "swirl": 0.45,
        "orbit_rate": 0.18,
        "cutoff_hz": 980.0,
        "drive": 0.55,
        "reverb_mix": 0.50,
    },
}


class Solarium23ASynth(_SwtdSynthBase):
    """Microtonal 8-voice drone & ambient machine (``SOLARIUM-23A``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        swirl: float | None = None,
        orbit_rate: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.36,
        drive: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.08,
        release_s: float = 0.75,
        gain: float = 0.85,
        seed: int = 202,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SOLARIUM23A_PRESETS)
        cfg = _SOLARIUM_PRESET_MAP[self.preset]
        self.swirl = float(np.clip(cfg["swirl"] if swirl is None else swirl, 0.0, 1.0))
        self.orbit_rate = float(
            np.clip(cfg["orbit_rate"] if orbit_rate is None else orbit_rate, 0.05, 4.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 14000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "swirl": ParameterSpec("swirl", self.swirl, 0.0, 1.0),
            "orbit_rate": ParameterSpec(
                "orbit_rate", self.orbit_rate, 0.05, 4.0, unit="Hz"
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 14000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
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
        # Just-intonation / microtonal drone harmonic stack (1, 3/2, 2, 5/4)
        ratios = (0.5, 1.0, 1.003, 1.498, 2.002)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            sig_l = np.zeros(n, dtype=np.float64)
            sig_r = np.zeros(n, dtype=np.float64)
            for k, r in enumerate(ratios):
                f = freq * r
                drift = 1.0 + 0.008 * self.swirl * np.sin(
                    2.0 * math.pi * (self.orbit_rate * (0.6 + 0.3 * k)) * t + k
                )
                ph = np.cumsum(f * drift) / float(SAMPLE_RATE)
                w = _morph_wave(ph, f / SAMPLE_RATE, 0.25 + 0.5 * (k / len(ratios)))
                pan = math.sin(k * 1.3)
                sig_l += w * (0.28 - 0.08 * pan)
                sig_r += w * (0.28 + 0.08 * pan)
            sig_l = _soft_clip(
                _sem_filter(sig_l, self.cutoff_hz * 0.92, self.resonance),
                1.0 + 1.8 * self.drive,
            )
            sig_r = _soft_clip(
                _sem_filter(sig_r, self.cutoff_hz * 1.12, self.resonance),
                1.0 + 1.8 * self.drive,
            )
            env = _adsr(n, gate, self.attack_s, 0.4, 0.85, self.release_s)
            _mix_voice(
                out,
                np.stack([sig_l * env * vel * 0.45, sig_r * env * vel * 0.45], axis=0),
                start,
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=3.0, tone=0.52)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 20. SaunaSynth (SAUNA — Erica Synths Steampipe physical modelling, MPL-2.0)
# ---------------------------------------------------------------------------

_SAUNA_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {"steam": 0.42, "push": 0.45, "pipe_damp": 0.35, "reverb_mix": 0.35},
    "kesseldruck": {"steam": 0.68, "push": 0.72, "pipe_damp": 0.28, "reverb_mix": 0.42},
    "hot_stones": {"steam": 0.82, "push": 0.35, "pipe_damp": 0.55, "reverb_mix": 0.48},
    "aufguss": {"steam": 0.55, "push": 0.52, "pipe_damp": 0.22, "reverb_mix": 0.62},
}


class SaunaSynth(_SwtdSynthBase):
    """Erica Synths Steampipe-inspired physical waveguide synth (``SAUNA``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        steam: float | None = None,
        push: float | None = None,
        pipe_damp: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.03,
        release_s: float = 0.55,
        gain: float = 0.85,
        seed: int = 203,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SAUNA_PRESETS)
        cfg = _SAUNA_PRESET_MAP[self.preset]
        self.steam = float(np.clip(cfg["steam"] if steam is None else steam, 0.0, 1.0))
        self.push = float(np.clip(cfg["push"] if push is None else push, 0.0, 1.0))
        self.pipe_damp = float(
            np.clip(cfg["pipe_damp"] if pipe_damp is None else pipe_damp, 0.0, 1.0)
        )
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.004, float(attack_s))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "steam": ParameterSpec("steam", self.steam, 0.0, 1.0),
            "push": ParameterSpec("push", self.push, 0.0, 1.0),
            "pipe_damp": ParameterSpec("pipe_damp", self.pipe_damp, 0.0, 1.0),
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
        rng = np.random.default_rng(self.seed)
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Steam jet exciter (filtered breath noise + nonlinear reed/pipe waveguide comb)
            steam_nz = _mono_lowpass(
                rng.standard_normal(n),
                cutoff_hz=1800.0 + 5000.0 * self.steam,
                resonance=0.2,
            )
            body = (
                np.sin(2.0 * math.pi * freq * t)
                + 0.42 * np.sin(4.0 * math.pi * freq * t)
                + 0.25 * np.sin(6.0 * math.pi * freq * t)
            )
            exc = (0.35 + 0.65 * self.steam) * steam_nz * 0.45 + (
                0.55 + 0.45 * self.push
            ) * body * 0.65
            pipe = _comb_filter(exc, freq, feedback=0.72 - 0.35 * self.pipe_damp)
            pipe = _soft_clip(pipe, drive=1.0 + 2.2 * self.push)
            pipe = _mono_lowpass(
                pipe, cutoff_hz=900.0 + 6200.0 * (1.0 - self.pipe_damp), resonance=0.18
            )
            env = _adsr(n, gate, self.attack_s, 0.3, 0.78, self.release_s)
            voice = pipe * env * vel * 0.45
            pan = ((i % 5) - 2) * 0.2
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.6, tone=0.55)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 21. DrohneSynth (DROHNE — Queen Elmyra 8-voice drone machine, MPL-2.0)
# ---------------------------------------------------------------------------

_DROHNE_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"mode": "wave", "cutoff_hz": 2400.0, "tube_drive": 0.32, "detune": 0.35},
    "hive_mind": {
        "mode": "supersaw",
        "cutoff_hz": 2800.0,
        "tube_drive": 0.45,
        "detune": 0.62,
    },
    "copper_swarm": {
        "mode": "fm",
        "cutoff_hz": 3200.0,
        "tube_drive": 0.52,
        "detune": 0.42,
    },
    "iron_tube": {
        "mode": "reso",
        "cutoff_hz": 1650.0,
        "tube_drive": 0.75,
        "detune": 0.28,
    },
}


class DrohneSynth(_SwtdSynthBase):
    """Neutral Labs Queen Elmyra-inspired 8-voice drone machine (``DROHNE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        mode: str | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.38,
        tube_drive: float | None = None,
        detune: float | None = None,
        reverb_mix: float = 0.34,
        attack_s: float = 0.04,
        release_s: float = 0.65,
        gain: float = 0.85,
        seed: int = 204,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DROHNE_PRESETS)
        cfg = _DROHNE_PRESET_MAP[self.preset]
        self.mode = _validate_choice(
            "mode", str(cfg["mode"] if mode is None else mode), DROHNE_MODES
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.tube_drive = float(
            np.clip(cfg["tube_drive"] if tube_drive is None else tube_drive, 0.0, 1.0)
        )
        self.detune = float(
            np.clip(cfg["detune"] if detune is None else detune, 0.0, 1.0)
        )
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.9))
        self.attack_s = max(0.003, float(attack_s))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "tube_drive": ParameterSpec("tube_drive", self.tube_drive, 0.0, 1.0),
            "detune": ParameterSpec("detune", self.detune, 0.0, 1.0),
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
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            if self.mode == "fm":
                sig = np.sin(
                    2.0 * math.pi * freq * t
                    + (1.2 + 2.5 * self.detune) * np.sin(2.0 * math.pi * freq * 1.5 * t)
                )
            elif self.mode == "reso":
                sig = _comb_filter(
                    _polyblep_saw(freq * t, freq / SAMPLE_RATE),
                    freq * 1.5,
                    feedback=0.68,
                )
            elif self.mode == "chord":
                sig = (
                    _polyblep_saw(freq * t, freq / SAMPLE_RATE) * 0.4
                    + _polyblep_saw(freq * 1.2599 * t, freq * 1.26 / SAMPLE_RATE) * 0.3
                    + _polyblep_saw(freq * 1.4983 * t, freq * 1.5 / SAMPLE_RATE) * 0.3
                )
            elif self.mode == "supersaw":
                sig = _supersaw(
                    freq, n, detune=0.25 + 0.65 * self.detune, mix=0.78, rng=rng
                )
            elif self.mode == "noise":
                sig = (
                    _sem_filter(rng.standard_normal(n), freq * 2.0, 0.78, bandpass=True)
                    * 1.8
                )
            else:
                sig = _morph_wave(
                    freq * t, freq / SAMPLE_RATE, 0.5
                ) + 0.5 * _morph_wave(
                    freq * (1.0 + 0.01 * self.detune) * t, freq / SAMPLE_RATE, 0.85
                )
            tube = _soft_clip(sig, drive=1.0 + 3.0 * self.tube_drive)
            filt = _sem_filter(tube, self.cutoff_hz, self.resonance, morph=0.1)
            env = _adsr(n, gate, self.attack_s, 0.35, 0.82, self.release_s)
            voice = filt * env * vel * 0.45
            _mix_voice(out, np.stack([voice, voice * 0.98], axis=0), start)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.8, tone=0.5)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 22. HolzwegSynth (HOLZWEG — Moog Labyrinth parallel West-Coast, MPL-2.0)
# ---------------------------------------------------------------------------

_HOLZWEG_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"order": "parallel", "fold": 0.48, "blend": 0.5, "cutoff_hz": 2200.0},
    "lost_trail": {
        "order": "vcw_vcf",
        "fold": 0.72,
        "blend": 0.55,
        "cutoff_hz": 1850.0,
    },
    "tree_knock": {
        "order": "vcf_vcw",
        "fold": 0.64,
        "blend": 0.40,
        "cutoff_hz": 1450.0,
    },
    "folded_root": {
        "order": "parallel",
        "fold": 0.85,
        "blend": 0.65,
        "cutoff_hz": 2800.0,
    },
}


class HolzwegSynth(_SwtdSynthBase):
    """Moog Labyrinth-inspired parallel wavefolder & SVF West-Coast synth (``HOLZWEG``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        order: str | None = None,
        fold: float | None = None,
        blend: float | None = None,
        fm_amount: float = 0.22,
        cutoff_hz: float | None = None,
        resonance: float = 0.35,
        attack_s: float = 0.005,
        decay_s: float = 0.25,
        sustain: float = 0.5,
        release_s: float = 0.22,
        gain: float = 0.85,
        seed: int = 205,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HOLZWEG_PRESETS)
        cfg = _HOLZWEG_PRESET_MAP[self.preset]
        self.order = _validate_choice(
            "order", str(cfg["order"] if order is None else order), HOLZWEG_ORDERS
        )
        self.fold = float(np.clip(cfg["fold"] if fold is None else fold, 0.0, 1.0))
        self.blend = float(np.clip(cfg["blend"] if blend is None else blend, 0.0, 1.0))
        self.fm_amount = float(np.clip(fm_amount, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fold": ParameterSpec("fold", self.fold, 0.0, 1.0),
            "blend": ParameterSpec("blend", self.blend, 0.0, 1.0),
            "fm_amount": ParameterSpec("fm_amount", self.fm_amount, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            mvco = np.sin(2.0 * math.pi * freq * 1.5 * t)
            vco = np.sin(2.0 * math.pi * freq * t + self.fm_amount * 2.2 * mvco)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.35, freq)
            if self.order == "vcw_vcf":
                sig = _sem_filter(_wavefold(vco, self.fold), fc, self.resonance)
                sig_l, sig_r = sig, sig
            elif self.order == "vcf_vcw":
                sig = _wavefold(_sem_filter(vco, fc, self.resonance), self.fold)
                sig_l, sig_r = sig, sig
            else:
                vcw = _wavefold(vco, self.fold)
                vcf = _sem_filter(0.6 * vco + 0.4 * mvco, fc, self.resonance)
                sig_l = (1.0 - self.blend) * vcw + self.blend * vcf
                sig_r = self.blend * vcw + (1.0 - self.blend) * vcf
            _mix_voice(
                out,
                np.stack([sig_l * env * vel * 0.52, sig_r * env * vel * 0.52], axis=0),
                start,
            )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 23. UBootSynth (U-BOOT — Subharmonicon-inspired subharmonic synth, MPL-2.0)
# ---------------------------------------------------------------------------

_UBOOT_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"sub1_div": 3, "sub2_div": 5, "cutoff_hz": 1800.0, "resonance": 0.38},
    "deep_dive": {"sub1_div": 4, "sub2_div": 6, "cutoff_hz": 980.0, "resonance": 0.46},
    "sonar_ping": {
        "sub1_div": 3,
        "sub2_div": 7,
        "cutoff_hz": 3200.0,
        "resonance": 0.62,
    },
    "ballast": {"sub1_div": 2, "sub2_div": 4, "cutoff_hz": 1250.0, "resonance": 0.42},
}


class UBootSynth(_SwtdSynthBase):
    """Subharmonicon-inspired polyrhythmic subharmonic synth (``U-BOOT``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        sub1_div: int | None = None,
        sub2_div: int | None = None,
        sub_level: float = 0.65,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        attack_s: float = 0.006,
        decay_s: float = 0.28,
        sustain: float = 0.55,
        release_s: float = 0.25,
        gain: float = 0.85,
        seed: int = 206,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, UBOOT_PRESETS)
        cfg = _UBOOT_PRESET_MAP[self.preset]
        self.sub1_div = max(
            1, min(16, int(cfg["sub1_div"] if sub1_div is None else sub1_div))
        )
        self.sub2_div = max(
            1, min(16, int(cfg["sub2_div"] if sub2_div is None else sub2_div))
        )
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Undertone series: f, f/sub1_div, f/sub2_div + fifth harmonic companion
            vco1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            f_s1 = max(24.0, freq / float(self.sub1_div))
            f_s2 = max(24.0, freq / float(self.sub2_div))
            sub1 = _polyblep_saw(f_s1 * t, f_s1 / SAMPLE_RATE)
            sub2 = _polyblep_pulse(f_s2 * t, f_s2 / SAMPLE_RATE, 0.5)
            mix = 0.45 * vco1 + self.sub_level * (0.35 * sub1 + 0.30 * sub2)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.35, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.25, poles=4)
            voice = filt * env * vel * 0.52
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 24. Suedpol1ASynth (SUEDPOL-1A — Nord Lead A1 VA synth, MPL-2.0)
# ---------------------------------------------------------------------------

_SUEDPOL_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {
        "config": "detune",
        "osc_ctrl": 0.35,
        "cutoff_hz": 3200.0,
        "resonance": 0.25,
        "ensemble": 0.28,
    },
    "sync_lead": {
        "config": "sync",
        "osc_ctrl": 0.65,
        "cutoff_hz": 4400.0,
        "resonance": 0.38,
        "ensemble": 0.20,
    },
    "spitze_solo": {
        "config": "detune",
        "osc_ctrl": 0.42,
        "cutoff_hz": 5200.0,
        "resonance": 0.32,
        "ensemble": 0.25,
    },
    "supersaw_lead": {
        "config": "supersaw",
        "osc_ctrl": 0.58,
        "cutoff_hz": 4600.0,
        "resonance": 0.28,
        "ensemble": 0.48,
    },
    "fm_lead": {
        "config": "fm",
        "osc_ctrl": 0.55,
        "cutoff_hz": 3800.0,
        "resonance": 0.30,
        "ensemble": 0.22,
    },
    "tb_acid": {
        "config": "detune",
        "osc_ctrl": 0.15,
        "cutoff_hz": 980.0,
        "resonance": 0.78,
        "ensemble": 0.10,
    },
    "fat_bass": {
        "config": "detune",
        "osc_ctrl": 0.28,
        "cutoff_hz": 1100.0,
        "resonance": 0.44,
        "ensemble": 0.15,
    },
}


class Suedpol1ASynth(_SwtdSynthBase):
    """Nord Lead A1-inspired virtual-analog lead & poly synth (``SUEDPOL-1A``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        config: str | None = None,
        osc_ctrl: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        drive: float = 0.22,
        ensemble: float | None = None,
        attack_s: float = 0.008,
        decay_s: float = 0.32,
        sustain: float = 0.7,
        release_s: float = 0.26,
        gain: float = 0.85,
        seed: int = 207,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SUEDPOL1A_PRESETS)
        cfg = _SUEDPOL_PRESET_MAP[self.preset]
        self.config = _validate_choice(
            "config",
            str(cfg["config"] if config is None else config),
            SUEDPOL1A_CONFIGS,
        )
        self.osc_ctrl = float(
            np.clip(cfg["osc_ctrl"] if osc_ctrl is None else osc_ctrl, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.ensemble = float(
            np.clip(cfg["ensemble"] if ensemble is None else ensemble, 0.0, 0.9)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_ctrl": ParameterSpec("osc_ctrl", self.osc_ctrl, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "ensemble": ParameterSpec("ensemble", self.ensemble, 0.0, 0.9),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            if self.config == "sync":
                ratio = 1.0 + 3.5 * self.osc_ctrl
                raw = _polyblep_saw(
                    np.remainder(freq * t, 1.0) * ratio, freq * ratio / SAMPLE_RATE
                )
            elif self.config == "fm":
                raw = np.sin(
                    2.0 * math.pi * freq * t
                    + (0.5 + 3.8 * self.osc_ctrl) * np.sin(4.0 * math.pi * freq * t)
                )
            elif self.config == "am":
                raw = _polyblep_saw(freq * t, freq / SAMPLE_RATE) * (
                    0.5
                    + 0.5
                    * np.sin(2.0 * math.pi * freq * (1.0 + 2.0 * self.osc_ctrl) * t)
                )
            elif self.config == "supersaw":
                raw = _supersaw(
                    freq, n, detune=0.2 + 0.7 * self.osc_ctrl, mix=0.78, rng=rng
                )
            else:
                det = 1.0 + 0.015 * self.osc_ctrl
                raw = 0.52 * _polyblep_saw(
                    freq * t, freq / SAMPLE_RATE
                ) + 0.48 * _polyblep_saw(freq * det * t, freq * det / SAMPLE_RATE)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.4, freq)
            filt = _ladder_filter(
                raw, fc, self.resonance, drive=1.0 + 1.8 * self.drive, poles=4
            )
            voice = filt * env * vel * 0.5
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.ensemble > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.72, depth_ms=4.8, mix=self.ensemble
            ).astype(np.float64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 25. ReevesSynth (REEVES — Sequential Prophet Rev2 16-voice polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_REEVES_PRESET_MAP: dict[str, dict[str, Any]] = {
    "rev_pad": {
        "poles": 4,
        "cutoff_hz": 2200.0,
        "resonance": 0.25,
        "shape_mod": 0.35,
        "chorus_mix": 0.40,
    },
    "brass_section": {
        "poles": 4,
        "cutoff_hz": 3100.0,
        "resonance": 0.30,
        "shape_mod": 0.22,
        "chorus_mix": 0.26,
    },
    "orakel_strings": {
        "poles": 2,
        "cutoff_hz": 3600.0,
        "resonance": 0.20,
        "shape_mod": 0.55,
        "chorus_mix": 0.52,
    },
    "sync_lead": {
        "poles": 4,
        "cutoff_hz": 4500.0,
        "resonance": 0.42,
        "shape_mod": 0.45,
        "chorus_mix": 0.18,
    },
    "fat_unison_bass": {
        "poles": 4,
        "cutoff_hz": 1050.0,
        "resonance": 0.48,
        "shape_mod": 0.18,
        "chorus_mix": 0.15,
    },
    "glass_bell_fm": {
        "poles": 2,
        "cutoff_hz": 5200.0,
        "resonance": 0.34,
        "shape_mod": 0.72,
        "chorus_mix": 0.34,
    },
    "hollow_2pole": {
        "poles": 2,
        "cutoff_hz": 2400.0,
        "resonance": 0.45,
        "shape_mod": 0.62,
        "chorus_mix": 0.32,
    },
    "shimmer_space": {
        "poles": 2,
        "cutoff_hz": 3200.0,
        "resonance": 0.28,
        "shape_mod": 0.48,
        "chorus_mix": 0.55,
    },
}


class ReevesSynth(_SwtdSynthBase):
    """Sequential Prophet Rev2-inspired 16-voice Curtis-filter polysynth (``REEVES``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "rev_pad",
        shape_mod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        poles: int | None = None,
        pan_spread: float = 0.55,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.26,
        attack_s: float = 0.02,
        decay_s: float = 0.4,
        sustain: float = 0.74,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 208,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, REEVES_PRESETS)
        cfg = _REEVES_PRESET_MAP[self.preset]
        self.shape_mod = float(
            np.clip(cfg["shape_mod"] if shape_mod is None else shape_mod, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.poles = 2 if (cfg["poles"] if poles is None else poles) <= 2 else 4
        self.pan_spread = float(np.clip(pan_spread, 0.0, 1.0))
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
            "shape_mod": ParameterSpec("shape_mod", self.shape_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "pan_spread": ParameterSpec("pan_spread", self.pan_spread, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            pw = 0.5 + 0.35 * self.shape_mod * np.sin(2.0 * math.pi * 1.4 * t)
            dco1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            dco2 = _polyblep_pulse(freq * 1.004 * t, freq / SAMPLE_RATE, pw)
            mix = 0.52 * dco1 + 0.48 * dco2
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.4, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.18, poles=self.poles)
            voice = filt * env * vel * 0.48
            pan = (((i % 8) - 3.5) / 3.5) * self.pan_spread
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.38), voice * (1.0 + pan * 0.38)], axis=0
                ),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.52, depth_ms=4.6, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.2, tone=0.6)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 26. F1veSynth (F1VE — Sequential Take 5 polysynth with linear FM, MPL-2.0)
# ---------------------------------------------------------------------------

_F1VE_PRESET_MAP: dict[str, dict[str, float]] = {
    "golden_hour": {
        "cutoff_hz": 2600.0,
        "fm_2_to_1": 0.12,
        "drive": 0.25,
        "vintage": 0.38,
        "plate_mix": 0.30,
    },
    "profi_brass": {
        "cutoff_hz": 3200.0,
        "fm_2_to_1": 0.08,
        "drive": 0.32,
        "vintage": 0.42,
        "plate_mix": 0.24,
    },
    "hard_sync_lead": {
        "cutoff_hz": 4400.0,
        "fm_2_to_1": 0.45,
        "drive": 0.48,
        "vintage": 0.30,
        "plate_mix": 0.22,
    },
    "rhodey": {
        "cutoff_hz": 2100.0,
        "fm_2_to_1": 0.35,
        "drive": 0.22,
        "vintage": 0.45,
        "plate_mix": 0.34,
    },
    "velvet_poly": {
        "cutoff_hz": 1950.0,
        "fm_2_to_1": 0.15,
        "drive": 0.20,
        "vintage": 0.50,
        "plate_mix": 0.38,
    },
    "cream_poly": {
        "cutoff_hz": 2400.0,
        "fm_2_to_1": 0.10,
        "drive": 0.28,
        "vintage": 0.40,
        "plate_mix": 0.28,
    },
    "gnarly_organ": {
        "cutoff_hz": 3600.0,
        "fm_2_to_1": 0.52,
        "drive": 0.65,
        "vintage": 0.35,
        "plate_mix": 0.26,
    },
    "soft_pluck": {
        "cutoff_hz": 1850.0,
        "fm_2_to_1": 0.22,
        "drive": 0.18,
        "vintage": 0.32,
        "plate_mix": 0.32,
    },
}


class F1veSynth(_SwtdSynthBase):
    """Sequential Take 5-inspired 5/10-voice polysynth with linear FM & plate reverb (``F1VE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "golden_hour",
        osc_shape: float = 0.52,
        fm_2_to_1: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.3,
        drive: float | None = None,
        vintage: float | None = None,
        plate_mix: float | None = None,
        attack_s: float = 0.012,
        decay_s: float = 0.36,
        sustain: float = 0.68,
        release_s: float = 0.32,
        gain: float = 0.85,
        seed: int = 209,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, F1VE_PRESETS)
        cfg = _F1VE_PRESET_MAP[self.preset]
        self.osc_shape = float(np.clip(osc_shape, 0.0, 1.0))
        self.fm_2_to_1 = float(
            np.clip(cfg["fm_2_to_1"] if fm_2_to_1 is None else fm_2_to_1, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.vintage = float(
            np.clip(cfg["vintage"] if vintage is None else vintage, 0.0, 1.0)
        )
        self.plate_mix = float(
            np.clip(cfg["plate_mix"] if plate_mix is None else plate_mix, 0.0, 0.85)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_shape": ParameterSpec("osc_shape", self.osc_shape, 0.0, 1.0),
            "fm_2_to_1": ParameterSpec("fm_2_to_1", self.fm_2_to_1, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "vintage": ParameterSpec("vintage", self.vintage, 0.0, 1.0),
            "plate_mix": ParameterSpec("plate_mix", self.plate_mix, 0.0, 0.85),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(
                rng, self.vintage, 14.0
            )
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o2 = _morph_wave(
                freq * 1.003 * t, freq / SAMPLE_RATE, min(1.0, self.osc_shape + 0.15)
            )
            # Linear through-zero-style FM 2 -> 1
            o1 = _morph_wave(
                freq * t + self.fm_2_to_1 * 0.25 * o2,
                freq / SAMPLE_RATE,
                self.osc_shape,
            )
            mix = _soft_clip(0.55 * o1 + 0.45 * o2, drive=1.0 + 1.5 * self.drive)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.4, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.1 + 1.4 * self.drive, poles=4
            )
            voice = filt * env * vel * 0.5
            pan = ((i % 5) - 2) * 0.16
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.3), voice * (1.0 + pan * 0.3)], axis=0
                ),
                start,
            )
        out = _church_room(out, mix=self.plate_mix, decay_s=1.9, tone=0.72)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 27. PipapoSynth (PIPAPO — Novation Peak 3-osc Oxford polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_PIPAPO_PRESET_MAP: dict[str, dict[str, float]] = {
    "oxford_pad": {
        "dense": 0.55,
        "pre_drive": 0.28,
        "cutoff_hz": 2400.0,
        "chorus_mix": 0.42,
        "reverb_mix": 0.38,
    },
    "dense_strings": {
        "dense": 0.78,
        "pre_drive": 0.20,
        "cutoff_hz": 3100.0,
        "chorus_mix": 0.52,
        "reverb_mix": 0.40,
    },
    "acid_peak": {
        "dense": 0.25,
        "pre_drive": 0.72,
        "cutoff_hz": 1050.0,
        "chorus_mix": 0.14,
        "reverb_mix": 0.18,
    },
    "glass_lead": {
        "dense": 0.45,
        "pre_drive": 0.35,
        "cutoff_hz": 4500.0,
        "chorus_mix": 0.28,
        "reverb_mix": 0.32,
    },
    "warm_bass": {
        "dense": 0.35,
        "pre_drive": 0.60,
        "cutoff_hz": 980.0,
        "chorus_mix": 0.12,
        "reverb_mix": 0.14,
    },
}


class PipapoSynth(_SwtdSynthBase):
    """Novation Peak-inspired 3-oscillator Oxford-engine polysynth (``PIPAPO``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "oxford_pad",
        dense: float | None = None,
        pre_drive: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.34,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.016,
        decay_s: float = 0.38,
        sustain: float = 0.74,
        release_s: float = 0.36,
        gain: float = 0.85,
        seed: int = 210,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PIPAPO_PRESETS)
        cfg = _PIPAPO_PRESET_MAP[self.preset]
        self.dense = float(np.clip(cfg["dense"] if dense is None else dense, 0.0, 1.0))
        self.pre_drive = float(
            np.clip(cfg["pre_drive"] if pre_drive is None else pre_drive, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.85)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "dense": ParameterSpec("dense", self.dense, 0.0, 1.0),
            "pre_drive": ParameterSpec("pre_drive", self.pre_drive, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # 3 Oxford oscillators with Density detune + pre/post filter drive
            o1 = _supersaw(
                freq, n, detune=0.18 + 0.55 * self.dense, mix=0.65, rng=rng, n_saws=5
            )
            o2 = _polyblep_pulse(freq * 1.003 * t, freq / SAMPLE_RATE, 0.42)
            o3 = _triangle_wave(freq * 0.5 * t)
            pre = _soft_clip(
                0.45 * o1 + 0.35 * o2 + 0.3 * o3, drive=1.0 + 2.2 * self.pre_drive
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.4, freq)
            filt = _soft_clip(
                _sem_filter(pre, fc, self.resonance), drive=1.0 + 1.2 * self.pre_drive
            )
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
                out.astype(np.float32), rate_hz=0.58, depth_ms=4.5, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.62)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 28. GalaSh1tSynth (GALA_SH-1T / SCH1T — GAIA SH-01 3-tone trance synth, MPL-2.0)
# ---------------------------------------------------------------------------

_GALA_PRESET_MAP: dict[str, dict[str, float]] = {
    "glitzer_trance": {
        "detune": 0.62,
        "cutoff_hz": 4400.0,
        "drive": 0.32,
        "chorus_mix": 0.45,
    },
    "supersaw_anthem": {
        "detune": 0.85,
        "cutoff_hz": 5200.0,
        "drive": 0.38,
        "chorus_mix": 0.55,
    },
    "sync_scream": {
        "detune": 0.40,
        "cutoff_hz": 4800.0,
        "drive": 0.72,
        "chorus_mix": 0.25,
    },
    "euphoria_lead": {
        "detune": 0.72,
        "cutoff_hz": 4100.0,
        "drive": 0.28,
        "chorus_mix": 0.48,
    },
    "acid_lead": {
        "detune": 0.22,
        "cutoff_hz": 1200.0,
        "drive": 0.65,
        "chorus_mix": 0.18,
    },
    "trance_pad": {
        "detune": 0.68,
        "cutoff_hz": 2600.0,
        "drive": 0.18,
        "chorus_mix": 0.58,
    },
}


class GalaSh1tSynth(_SwtdSynthBase):
    """Roland GAIA SH-01-inspired 3-tone trance VA synth (``GALA_SH-1T`` / ``SCH1T``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "glitzer_trance",
        detune: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.32,
        drive: float | None = None,
        chorus_mix: float | None = None,
        delay_mix: float = 0.24,
        attack_s: float = 0.008,
        decay_s: float = 0.32,
        sustain: float = 0.75,
        release_s: float = 0.3,
        gain: float = 0.85,
        seed: int = 211,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, GALA_SH1T_PRESETS)
        cfg = _GALA_PRESET_MAP[self.preset]
        self.detune = float(
            np.clip(cfg["detune"] if detune is None else detune, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.delay_mix = float(np.clip(delay_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune": ParameterSpec("detune", self.detune, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
            "delay_mix": ParameterSpec("delay_mix", self.delay_mix, 0.0, 0.85),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # 3 layered tones: supersaw, octave-up shimmer pulse, sub-octave body
            t1 = _supersaw(freq, n, detune=self.detune, mix=0.82, rng=rng)
            t2 = _polyblep_pulse(freq * 2.0 * t, freq * 2.0 / SAMPLE_RATE, 0.35) * 0.28
            t3 = _polyblep_saw(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE) * 0.32
            mix = _soft_clip(0.65 * t1 + t2 + t3, drive=1.0 + 2.4 * self.drive)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            filt = _ladder_filter(mix, fc, self.resonance, poles=4)
            voice = filt * env * vel * 0.48
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.68, depth_ms=5.0, mix=self.chorus_mix
            ).astype(np.float64)
        out = _stereo_delay(
            out, delay_ms=250.0, feedback=0.38, mix=self.delay_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 29. HolymolySynth (HOLYMOLY — DSI Poly Evolver hybrid polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_HOLYMOLY_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {"digital_mix": 0.45, "tuned_fb": 0.25, "hack": 0.08, "cutoff_hz": 2600.0},
    "glass_choir": {
        "digital_mix": 0.72,
        "tuned_fb": 0.42,
        "hack": 0.12,
        "cutoff_hz": 3800.0,
    },
    "drift_cathedral": {
        "digital_mix": 0.58,
        "tuned_fb": 0.55,
        "hack": 0.18,
        "cutoff_hz": 2200.0,
    },
    "gravity_well": {
        "digital_mix": 0.65,
        "tuned_fb": 0.72,
        "hack": 0.38,
        "cutoff_hz": 1450.0,
    },
}


class HolymolySynth(_SwtdSynthBase):
    """DSI Poly Evolver-inspired 2-analog + 2-digital hybrid synth (``HOLYMOLY``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        digital_mix: float | None = None,
        tuned_fb: float | None = None,
        hack: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.34,
        delay_mix: float = 0.28,
        attack_s: float = 0.015,
        release_s: float = 0.42,
        gain: float = 0.85,
        seed: int = 212,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HOLYMOLY_PRESETS)
        cfg = _HOLYMOLY_PRESET_MAP[self.preset]
        self.digital_mix = float(
            np.clip(
                cfg["digital_mix"] if digital_mix is None else digital_mix, 0.0, 1.0
            )
        )
        self.tuned_fb = float(
            np.clip(cfg["tuned_fb"] if tuned_fb is None else tuned_fb, 0.0, 0.9)
        )
        self.hack = float(np.clip(cfg["hack"] if hack is None else hack, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.delay_mix = float(np.clip(delay_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "digital_mix": ParameterSpec("digital_mix", self.digital_mix, 0.0, 1.0),
            "tuned_fb": ParameterSpec("tuned_fb", self.tuned_fb, 0.0, 0.9),
            "hack": ParameterSpec("hack", self.hack, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "delay_mix": ParameterSpec("delay_mix", self.delay_mix, 0.0, 0.85),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            ana = 0.55 * _polyblep_saw(
                freq * t, freq / SAMPLE_RATE
            ) + 0.45 * _polyblep_pulse(freq * 1.004 * t, freq / SAMPLE_RATE, 0.45)
            # Prophet VS-style digital harmonic wave + FM
            dig = np.sin(
                2.0 * math.pi * freq * t + 1.5 * np.sin(6.0 * math.pi * freq * t)
            ) * 0.6 + 0.4 * np.sin(10.0 * math.pi * freq * t)
            mix = (1.0 - self.digital_mix) * ana + self.digital_mix * dig
            if self.tuned_fb > 1e-3:
                mix = _comb_filter(mix, freq * 1.5, feedback=self.tuned_fb * 0.8)
            env = _adsr(n, gate, self.attack_s, 0.38, 0.72, self.release_s)
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.35, freq)
            fl = _ladder_filter(mix, fc * 0.92, self.resonance, drive=1.2, poles=4)
            fr = _ladder_filter(mix, fc * 1.08, self.resonance, drive=1.2, poles=4)
            if self.hack > 0.05:
                bits = 14.0 - 9.0 * self.hack
                fl = _bitcrush(fl, bits=bits)
                fr = _bitcrush(fr, bits=bits)
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.46, fr * env * vel * 0.46], axis=0),
                start,
            )
        out = _stereo_delay(
            out, delay_ms=275.0, feedback=0.45, mix=self.delay_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 30. TreegoneSynth (TREEGONE — Sequential Trigon-6 3-osc polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_TREEGONE_PRESET_MAP: dict[str, dict[str, Any]] = {
    "titan_ensemble": {
        "filter_type": "ladder",
        "cutoff_hz": 2600.0,
        "feedback_drive": 0.35,
        "vintage": 0.40,
    },
    "molten_core": {
        "filter_type": "ladder",
        "cutoff_hz": 1400.0,
        "feedback_drive": 0.75,
        "vintage": 0.45,
    },
    "gravity_lead": {
        "filter_type": "ota",
        "cutoff_hz": 3800.0,
        "feedback_drive": 0.48,
        "vintage": 0.30,
    },
    "crimson_brass": {
        "filter_type": "ladder",
        "cutoff_hz": 3100.0,
        "feedback_drive": 0.32,
        "vintage": 0.42,
    },
    "polymod_glass": {
        "filter_type": "ota",
        "cutoff_hz": 4500.0,
        "feedback_drive": 0.25,
        "vintage": 0.35,
    },
    "svf_haze": {
        "filter_type": "svf",
        "cutoff_hz": 2400.0,
        "feedback_drive": 0.28,
        "vintage": 0.48,
    },
    "ladder_bass": {
        "filter_type": "ladder",
        "cutoff_hz": 960.0,
        "feedback_drive": 0.62,
        "vintage": 0.32,
    },
}


class TreegoneSynth(_SwtdSynthBase):
    """Sequential Trigon-6-inspired 3-VCO polysynth with OTA/Ladder/SVF filters (``TREEGONE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "titan_ensemble",
        filter_type: str | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.34,
        feedback_drive: float | None = None,
        vintage: float | None = None,
        chorus_mix: float = 0.26,
        attack_s: float = 0.014,
        decay_s: float = 0.36,
        sustain: float = 0.72,
        release_s: float = 0.34,
        gain: float = 0.85,
        seed: int = 213,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, TREEGONE_PRESETS)
        cfg = _TREEGONE_PRESET_MAP[self.preset]
        self.filter_type = _validate_choice(
            "filter_type",
            str(cfg["filter_type"] if filter_type is None else filter_type),
            TREEGONE_FILTERS,
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.feedback_drive = float(
            np.clip(
                cfg["feedback_drive"] if feedback_drive is None else feedback_drive,
                0.0,
                1.0,
            )
        )
        self.vintage = float(
            np.clip(cfg["vintage"] if vintage is None else vintage, 0.0, 1.0)
        )
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "feedback_drive": ParameterSpec(
                "feedback_drive", self.feedback_drive, 0.0, 1.0
            ),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(
                rng, self.vintage, 14.0
            )
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            o2 = _polyblep_saw(freq * 1.005 * t + 0.13, freq / SAMPLE_RATE)
            o3 = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            mix = _soft_clip(
                0.4 * o1 + 0.36 * o2 + 0.32 * o3, drive=1.0 + 2.2 * self.feedback_drive
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.52, env, 0.4, freq)
            if self.filter_type == "svf":
                filt = _sem_filter(mix, fc, self.resonance, morph=0.18)
            elif self.filter_type == "ota":
                filt = _ladder_filter(mix, fc, self.resonance, drive=1.05, poles=4)
            else:
                filt = _ladder_filter(
                    mix, fc, self.resonance, drive=1.35 + self.feedback_drive, poles=4
                )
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
                out.astype(np.float32), rate_hz=0.56, depth_ms=4.4, mix=self.chorus_mix
            ).astype(np.float64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 31. HydrateSynth (HYDRATE / DURST — ASM Hydrasynth wave-morphing, MPL-2.0)
# ---------------------------------------------------------------------------

_HYDRATE_PRESET_MAP: dict[str, dict[str, Any]] = {
    "glass_cathedral": {
        "mutator": "fm",
        "wave_scan": 0.62,
        "mut_depth": 0.45,
        "cutoff_hz": 4200.0,
    },
    "neon_cascade": {
        "mutator": "stack",
        "wave_scan": 0.48,
        "mut_depth": 0.65,
        "cutoff_hz": 3600.0,
    },
    "silk_orchestra": {
        "mutator": "phaz",
        "wave_scan": 0.35,
        "mut_depth": 0.42,
        "cutoff_hz": 2800.0,
    },
    "vox_machina": {
        "mutator": "harm",
        "wave_scan": 0.78,
        "mut_depth": 0.55,
        "cutoff_hz": 3200.0,
    },
    "harmonic_tides": {
        "mutator": "pw_sqz",
        "wave_scan": 0.52,
        "mut_depth": 0.58,
        "cutoff_hz": 2900.0,
    },
    "durst_dawn": {
        "mutator": "sync",
        "wave_scan": 0.40,
        "mut_depth": 0.50,
        "cutoff_hz": 3400.0,
    },
}


class HydrateSynth(_SwtdSynthBase):
    """ASM Hydrasynth-inspired wave-morphing & Mutator polysynth (``HYDRATE`` / ``DURST``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "glass_cathedral",
        mutator: str | None = None,
        wave_scan: float | None = None,
        mut_depth: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.3,
        reverb_mix: float = 0.32,
        attack_s: float = 0.018,
        decay_s: float = 0.4,
        sustain: float = 0.74,
        release_s: float = 0.4,
        gain: float = 0.85,
        seed: int = 214,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HYDRATE_PRESETS)
        cfg = _HYDRATE_PRESET_MAP[self.preset]
        self.mutator = _validate_choice(
            "mutator",
            str(cfg["mutator"] if mutator is None else mutator),
            HYDRATE_MUTATORS,
        )
        self.wave_scan = float(
            np.clip(cfg["wave_scan"] if wave_scan is None else wave_scan, 0.0, 1.0)
        )
        self.mut_depth = float(
            np.clip(cfg["mut_depth"] if mut_depth is None else mut_depth, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wave_scan": ParameterSpec("wave_scan", self.wave_scan, 0.0, 1.0),
            "mut_depth": ParameterSpec("mut_depth", self.mut_depth, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            ph = freq * t
            # Wave-scan morphing across sine -> harmonic -> saw -> vocal formant
            w_base = (1.0 - self.wave_scan) * _morph_wave(
                ph, freq / SAMPLE_RATE, self.wave_scan
            ) + self.wave_scan * (
                0.6 * np.sin(2.0 * math.pi * ph)
                + 0.3 * np.sin(6.0 * math.pi * ph)
                + 0.2 * np.sin(10.0 * math.pi * ph)
            )
            if self.mutator == "fm":
                sig = np.sin(2.0 * math.pi * ph + (0.6 + 3.2 * self.mut_depth) * w_base)
            elif self.mutator == "stack":
                sig = _supersaw(
                    freq,
                    n,
                    detune=0.2 + 0.65 * self.mut_depth,
                    mix=0.72,
                    rng=rng,
                    n_saws=5,
                )
            elif self.mutator == "sync":
                sig = _polyblep_saw(
                    np.remainder(ph, 1.0) * (1.0 + 3.0 * self.mut_depth),
                    freq / SAMPLE_RATE,
                )
            elif self.mutator in ("pw_orig", "pw_sqz", "pw_asm"):
                sig = _polyblep_pulse(
                    ph, freq / SAMPLE_RATE, 0.5 - 0.38 * self.mut_depth
                )
            elif self.mutator == "harm":
                sig = w_base + self.mut_depth * 0.45 * np.sin(8.0 * math.pi * ph)
            else:  # phaz
                sig = 0.6 * w_base + 0.5 * np.sin(
                    2.0 * math.pi * ph
                    + self.mut_depth * math.pi * np.sin(2.0 * math.pi * 0.8 * t)
                )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            filt = _sem_filter(sig, fc, self.resonance, morph=0.12)
            voice = filt * env * vel * 0.48
            pan = ((i % 6) - 2.5) * 0.2
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.35), voice * (1.0 + pan * 0.35)], axis=0
                ),
                start,
            )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.65)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 32. HartermistSynth (HARTERMIST — Dreadbox Artemis 6-voice polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_HARTERMIST_PRESET_MAP: dict[str, dict[str, float]] = {
    "moonlit_pad": {
        "wavefold": 0.28,
        "cutoff_hz": 2100.0,
        "hp_hz": 55.0,
        "chorus_mix": 0.42,
        "reverb_mix": 0.42,
    },
    "nymph_choir": {
        "wavefold": 0.45,
        "cutoff_hz": 2800.0,
        "hp_hz": 120.0,
        "chorus_mix": 0.48,
        "reverb_mix": 0.52,
    },
    "silver_strings": {
        "wavefold": 0.22,
        "cutoff_hz": 3200.0,
        "hp_hz": 90.0,
        "chorus_mix": 0.55,
        "reverb_mix": 0.38,
    },
    "shimmer_grove": {
        "wavefold": 0.52,
        "cutoff_hz": 3600.0,
        "hp_hz": 140.0,
        "chorus_mix": 0.45,
        "reverb_mix": 0.58,
    },
    "sub_drone": {
        "wavefold": 0.35,
        "cutoff_hz": 980.0,
        "hp_hz": 28.0,
        "chorus_mix": 0.24,
        "reverb_mix": 0.36,
    },
    "forest_keys": {
        "wavefold": 0.40,
        "cutoff_hz": 2400.0,
        "hp_hz": 75.0,
        "chorus_mix": 0.32,
        "reverb_mix": 0.30,
    },
}


class HartermistSynth(_SwtdSynthBase):
    """Dreadbox Artemis-inspired 6-voice polysynth with wavefold & Sinevibes FX (``HARTERMIST``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "moonlit_pad",
        wavefold: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.32,
        hp_hz: float | None = None,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.02,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 215,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, HARTERMIST_PRESETS)
        cfg = _HARTERMIST_PRESET_MAP[self.preset]
        self.wavefold = float(
            np.clip(cfg["wavefold"] if wavefold is None else wavefold, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.hp_hz = float(
            np.clip(cfg["hp_hz"] if hp_hz is None else hp_hz, 20.0, 4000.0)
        )
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wavefold": ParameterSpec("wavefold", self.wavefold, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "hp_hz": ParameterSpec("hp_hz", self.hp_hz, 20.0, 4000.0, unit="Hz"),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            v1 = _wavefold(_triangle_wave(freq * t), self.wavefold)
            v2 = _polyblep_saw(freq * 1.005 * t, freq / SAMPLE_RATE)
            mix = 0.55 * v1 + 0.45 * v2
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.35, freq)
            filt = _highpass_12db(
                _ladder_filter(mix, fc, self.resonance, drive=1.2, poles=4),
                self.hp_hz,
                0.1,
            )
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
                out.astype(np.float32), rate_hz=0.55, depth_ms=4.8, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.5, tone=0.62)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 33. Konsequent37Synth (Konsequent-37 — Subsequent 37 bass synth, MPL-2.0)
# ---------------------------------------------------------------------------

_KONSEQ_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "cutoff_hz": 1800.0,
        "resonance": 0.34,
        "multidrive": 0.35,
        "feedback": 0.25,
        "sub_level": 0.55,
    },
    "foundation": {
        "cutoff_hz": 980.0,
        "resonance": 0.42,
        "multidrive": 0.48,
        "feedback": 0.35,
        "sub_level": 0.78,
    },
    "growl": {
        "cutoff_hz": 1250.0,
        "resonance": 0.58,
        "multidrive": 0.82,
        "feedback": 0.65,
        "sub_level": 0.65,
    },
    "wide_reese": {
        "cutoff_hz": 1650.0,
        "resonance": 0.38,
        "multidrive": 0.62,
        "feedback": 0.42,
        "sub_level": 0.70,
    },
    "acid_line": {
        "cutoff_hz": 860.0,
        "resonance": 0.78,
        "multidrive": 0.55,
        "feedback": 0.30,
        "sub_level": 0.45,
    },
    "sub_quake": {
        "cutoff_hz": 520.0,
        "resonance": 0.35,
        "multidrive": 0.45,
        "feedback": 0.50,
        "sub_level": 0.95,
    },
    "solo_lead": {
        "cutoff_hz": 3600.0,
        "resonance": 0.44,
        "multidrive": 0.52,
        "feedback": 0.38,
        "sub_level": 0.35,
    },
    "sync_scream": {
        "cutoff_hz": 4200.0,
        "resonance": 0.55,
        "multidrive": 0.78,
        "feedback": 0.58,
        "sub_level": 0.40,
    },
}


class Konsequent37Synth(_SwtdSynthBase):
    """Moog Subsequent 37-inspired mono/duo bass synth with Multidrive & feedback (``Konsequent-37``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        osc_shape: float = 0.55,
        sub_level: float | None = None,
        feedback: float | None = None,
        multidrive: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        attack_s: float = 0.004,
        decay_s: float = 0.24,
        sustain: float = 0.6,
        release_s: float = 0.16,
        gain: float = 0.85,
        seed: int = 216,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, KONSEQUENT37_PRESETS)
        cfg = _KONSEQ_PRESET_MAP[self.preset]
        self.osc_shape = float(np.clip(osc_shape, 0.0, 1.0))
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.feedback = float(
            np.clip(cfg["feedback"] if feedback is None else feedback, 0.0, 1.0)
        )
        self.multidrive = float(
            np.clip(cfg["multidrive"] if multidrive is None else multidrive, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 55.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.006, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "osc_shape": ParameterSpec("osc_shape", self.osc_shape, 0.0, 1.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "feedback": ParameterSpec("feedback", self.feedback, 0.0, 1.0),
            "multidrive": ParameterSpec("multidrive", self.multidrive, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 55.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o1 = _morph_wave(freq * t, freq / SAMPLE_RATE, self.osc_shape)
            o2 = _morph_wave(
                freq * 1.006 * t + 0.19,
                freq / SAMPLE_RATE,
                min(1.0, self.osc_shape + 0.2),
            )
            sub = _polyblep_pulse(0.5 * freq * t, 0.5 * freq / SAMPLE_RATE, 0.5)
            mix = _soft_clip(
                0.45 * o1 + 0.42 * o2 + self.sub_level * 0.55 * sub,
                drive=1.1 + 1.8 * self.feedback,
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.58, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.2 + 2.8 * self.multidrive, poles=4
            )
            voice = filt * env * vel * 0.56
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 34. UlisDmnaSynth (ULIS-DMNA / HERRIN — UDO DMNO binaural hybrid, MPL-2.0)
# ---------------------------------------------------------------------------

_ULIS_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "binaural_spread": 0.55,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.38,
        "reverb_mix": 0.32,
    },
    "velvet_domina": {
        "binaural_spread": 0.72,
        "cutoff_hz": 2100.0,
        "chorus_mix": 0.48,
        "reverb_mix": 0.42,
    },
    "binaural_haze": {
        "binaural_spread": 0.92,
        "cutoff_hz": 1850.0,
        "chorus_mix": 0.55,
        "reverb_mix": 0.55,
    },
    "glass_cathedral": {
        "binaural_spread": 0.80,
        "cutoff_hz": 4200.0,
        "chorus_mix": 0.42,
        "reverb_mix": 0.58,
    },
    "slow_bloom": {
        "binaural_spread": 0.75,
        "cutoff_hz": 1750.0,
        "chorus_mix": 0.50,
        "reverb_mix": 0.48,
    },
    "silk_strings": {
        "binaural_spread": 0.85,
        "cutoff_hz": 3100.0,
        "chorus_mix": 0.58,
        "reverb_mix": 0.40,
    },
    "obsidian_ep": {
        "binaural_spread": 0.48,
        "cutoff_hz": 2500.0,
        "chorus_mix": 0.35,
        "reverb_mix": 0.28,
    },
    "sub_dominant": {
        "binaural_spread": 0.35,
        "cutoff_hz": 1050.0,
        "chorus_mix": 0.22,
        "reverb_mix": 0.20,
    },
}


class UlisDmnaSynth(_SwtdSynthBase):
    """UDO DMNO-inspired 8-voice binaural DDS super-oscillator hybrid synth (``ULIS-DMNA``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        binaural_spread: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.3,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.022,
        decay_s: float = 0.4,
        sustain: float = 0.75,
        release_s: float = 0.42,
        gain: float = 0.85,
        seed: int = 217,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, ULIS_DMNA_PRESETS)
        cfg = _ULIS_PRESET_MAP[self.preset]
        self.binaural_spread = float(
            np.clip(
                cfg["binaural_spread"] if binaural_spread is None else binaural_spread,
                0.0,
                1.0,
            )
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "binaural_spread": ParameterSpec(
                "binaural_spread", self.binaural_spread, 0.0, 1.0
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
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
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            # True binaural L/R DDS super-oscillator cores with independent sister detuning & OTA filters
            dds_l = _supersaw(
                freq * (1.0 - 0.002 * self.binaural_spread),
                n,
                detune=0.25 + 0.5 * self.binaural_spread,
                mix=0.72,
                rng=rng,
            )
            dds_r = _supersaw(
                freq * (1.0 + 0.002 * self.binaural_spread),
                n,
                detune=0.25 + 0.5 * self.binaural_spread,
                mix=0.72,
                rng=rng,
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            fl = _ladder_filter(
                dds_l,
                fc * (1.0 - 0.12 * self.binaural_spread),
                self.resonance,
                drive=1.15,
                poles=4,
            )
            fr = _ladder_filter(
                dds_r,
                fc * (1.0 + 0.12 * self.binaural_spread),
                self.resonance,
                drive=1.15,
                poles=4,
            )
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.48, fr * env * vel * 0.48], axis=0),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.48, depth_ms=5.2, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.6, tone=0.62)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


__all__ = [
    "CRUISE_PRESETS",
    "CRUISE_ROUTINGS",
    "DROHNE_MODES",
    "DROHNE_PRESETS",
    "F1VE_PRESETS",
    "GALA_SH1T_PRESETS",
    "HARTERMIST_PRESETS",
    "HOLYMOLY_PRESETS",
    "HOLZWEG_ORDERS",
    "HOLZWEG_PRESETS",
    "HYDRATE_MUTATORS",
    "HYDRATE_PRESETS",
    "KONSEQUENT37_PRESETS",
    "PIPAPO_PRESETS",
    "REEVES_PRESETS",
    "SAUNA_PRESETS",
    "SOLARIUM23A_PRESETS",
    "SUEDPOL1A_CONFIGS",
    "SUEDPOL1A_PRESETS",
    "TREEGONE_FILTERS",
    "TREEGONE_PRESETS",
    "UBOOT_PRESETS",
    "ULIS_DMNA_PRESETS",
    "CruiseSynth",
    "DrohneSynth",
    "F1veSynth",
    "GalaSh1tSynth",
    "HartermistSynth",
    "HolymolySynth",
    "HolzwegSynth",
    "HydrateSynth",
    "Konsequent37Synth",
    "PipapoSynth",
    "ReevesSynth",
    "SaunaSynth",
    "Solarium23ASynth",
    "Suedpol1ASynth",
    "TreegoneSynth",
    "UBootSynth",
    "UlisDmnaSynth",
]
