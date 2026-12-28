"""SWTD Audio Digital / FM / Wavetable / Experimental / FM-1 Synthesizers (17 engines).

Pure-Python/NumPy/SciPy ports of 17 ``swtdr34mz-afk`` experimental, wavetable,
binaural-DDS, supersaw, hybrid, and M-VAVE FM-1 synthesizers (upstream MPL-2.0
and GPL-3.0, both compatible with ``vibewhl``'s GPL-3.0-or-later license; zero
samples, strictly lazy ``scipy`` imports):

1. ``FikhStSynth`` (FIKH-ST / FIKH-S, MPL-2.0) — Forge TME VHIKK X-inspired
   experimental drone/bass/texture synth (cluster/wavetable/partials/comb/fold/supersaw
   + FIELD filter/shaper + DUNGEON/REFLEKTA delay + SLÖER reverb)
2. ``JdNeinSynth`` (JD-NEIN / JEIN, MPL-2.0) — Roland JD-990-inspired 24-voice
   4-tone hybrid synthesizer with resonant multimode filter & phaser/chorus/reverb
3. ``Dr34mlessSynth`` (DR34MLESS, MPL-2.0) — CS-80-inspired 8-voice dual-layer
   night-city synth (PWM/saw/noise + post-filter sine, 12 dB HP->LP & IL/AL env)
4. ``SchultzSynth`` (SCHULTZ, MPL-2.0) — 1996 German rack mono synth with 3 VCOs,
   cross-mod/sync, overdriven mixer & self-oscillating 24 dB ladder
5. ``Problem10Synth`` (PROBLEM-10, MPL-2.0) — Sequential Prophet-5/10-inspired
   polysynth with Poly Mod, Rev2/Rev3 4-pole filter characters & vintage drift
6. ``Problem12Synth`` (PROBLEM-12, MPL-2.0) — Sequential Prophet 12-inspired
   12-voice hybrid polysynth (4 digital/wavetable oscs, linear FM/AM, character
   girth/air/hack/decimate, Curtis LP + HP & tuned feedback)
7. ``UnfassbarMSynth`` (UNFASSBAR-M, MPL-2.0) — Waldorf M / Microwave-inspired
   wavetable synth (Classic 8-bit ASIC stepped vs Modern band-limited sync/ring
   + 24 dB saturating ladder)
8. ``SuperGemeinSynth`` (SUPER-GEMEIN, MPL-2.0) — UDO Super Gemini-inspired
   20-voice binaural hybrid synth (DDS1 7-osc super-wave + DDS2 ring/sync/sub
   + cross-mod + HP -> 4-pole LP + BBD chorus)
9. ``SuperlovaSynth`` (SUPERLOVA, MPL-2.0) — Novation Supernova II-inspired VA
   synth (3 oscs with Hardness/virtual sync/formant + dual ring/FM + 12/18/24 dB filter)
10. ``KirreSynth`` (KIRRE, MPL-2.0) — Waldorf Kyra-inspired 32-voice VA/wavetable
    synth (dual osc groups + Hypersaw + sub + dual ladder filters + multi-FX)
11. ``Yr1998Synth`` (YR-1998, MPL-2.0) — Roland JP-8080-inspired supersaw
    polysynth (7-saw Supersaw + Feedback Osc + Cross-Mod + 12/24 dB filter + chorus)
12. ``OaseSynth`` (OASE, MPL-2.0) — Desktop dual-filter analog polysynth (2
    multi-wave oscs + dual subs + ring/noise + Filter 1 2-pole SVF -> Filter 2 4-pole ladder)
13. ``MonsunSynth`` (MONSUN, MPL-2.0) — Dreadbox Typhon-inspired FM-1 monosynth
    (2 VCOs + FM + 24 dB ladder + Sinevibes-style dist/bitcrush/chorus/delay/reverb)
14. ``OffworldSynth`` (OFFWORLD, MPL-2.0) — 80s sci-fi colossal brass/drone FM-1
    synth (detuned saws/pulse + sine sub + 24 dB brass-swell ladder + endless neon reverb)
15. ``StrangerSynth`` (STRANGER_SYNTH, MPL-2.0) — 80s analogue film-score FM-1
    synth (walls of detuned saws / Juno-60 pulse+sub + resonant filter + ensemble + tape warp)
16. ``InsertCoinSynth`` (INSERT_COIN, GPL-3.0) — Chiptune FM-1 synth (NES/GB/C64/
    16-bit FM chip voices + arpeggio chord shimmer + bitcrush/echo)
17. ``ChordRunSynth`` (CHORD_RUN, GPL-3.0) — Melodic chord-pad & keys FM-1 synth
    (DRIFT-inspired ambient/soft keys/plucks/keys/synth families + stereo chorus/reverb)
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
from vibewhl.instruments.swtd_physical import (
    _church_room,
    _mono_lowpass,
    _tape_saturate,
)
from vibewhl.instruments.swtd_synths_analog import (
    _bitcrush,
    _comb_filter,
    _decimate_4x,
    _filter_env_cutoff,
    _highpass_12db,
    _ladder_filter,
    _morph_wave,
    _nyquist_pm_scale,
    _polyblep_pulse,
    _polyblep_saw,
    _polyblep_saw_1x,
    _sem_filter,
    _soft_clip,
    _stereo_delay,
    _stereo_phaser,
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

FIKH_ALGORITHMS: tuple[str, ...] = (
    "metal_pair",
    "shaper_pair",
    "sine_cluster",
    "multi_sine_bank",
    "wave_quad",
    "comb_body",
    "fold_bass",
    "supersaw_drone",
)

JD_NEIN_PRESETS: tuple[str, ...] = (
    "init",
    "dawn_sweep",
    "night_pizz",
    "neun_strings",
    "deep_crystal",
    "nasty_reso",
    "fantasy_bells",
    "angel_choir",
    "analog_brass",
)

DR34MLESS_PRESETS: tuple[str, ...] = (
    "midnight_oath",
    "chrome_rain",
    "velvet_engine",
    "sodium_haze",
    "paper_lanterns",
    "neon_dusk",
    "highrise_brass",
)

SCHULTZ_PRESETS: tuple[str, ...] = (
    "init",
    "schultz_bass",
    "drive_bass",
    "acid_slide",
    "xmod_bass",
    "berlin",
    "solo_lead",
    "sync_lead",
)

PROBLEM10_REVS: tuple[str, ...] = ("rev2", "rev3")
PROBLEM10_PRESETS: tuple[str, ...] = ("init", "poly", "pad", "bass")

PROBLEM12_PRESETS: tuple[str, ...] = (
    "its_a_problem",
    "glass_cathedral",
    "neon_rain",
    "tectonic_fm_bass",
    "sync_razor_lead",
    "vox_humana_12",
    "hack_the_planet",
    "crystal_keys",
)

UNFASSBAR_MODES: tuple[str, ...] = ("classic", "modern")
UNFASSBAR_PRESETS: tuple[str, ...] = (
    "init",
    "wellensalat_pad",
    "glass_choir",
    "digital_dawn",
    "frozen_comb",
    "wave_piano",
    "bell_tower",
    "8bit_harpsi",
)

SUPER_GEMEIN_PRESETS: tuple[str, ...] = (
    "gemein_pad",
    "super_wide",
    "drifting_ears",
    "halo_strings",
    "glass_cathedral",
    "vox_angels",
    "gemein_poly",
    "electric_tines",
)

SUPERLOVA_PRESETS: tuple[str, ...] = (
    "init",
    "nova_lead",
    "formant_pad",
    "ring_bass",
    "sync_arp",
)

KIRRE_PRESETS: tuple[str, ...] = (
    "init",
    "hypersaw_pad",
    "kyra_lead",
    "dual_bass",
    "glass_keys",
)

YR1998_PRESETS: tuple[str, ...] = (
    "supersaw_98",
    "trance_pluck",
    "feedback_lead",
    "xmod_bass",
    "warm_pad",
)

OASE_PRESETS: tuple[str, ...] = (
    "init",
    "dual_notch_pad",
    "oase_brass",
    "sub_ring_bass",
    "desert_lead",
)

MONSUN_PRESETS: tuple[str, ...] = (
    "monsun",
    "darksub",
    "acidrn",
    "fmbells",
    "typhoon",
    "wetseas",
    "thunder",
    "crushed",
)

OFFWORLD_PRESETS: tuple[str, ...] = (
    "offworld_brass",
    "neon_tower",
    "pyramid_hall",
    "last_sunrise",
    "skyline",
    "deep_sector",
    "acid_sky",
)

STRANGER_PRESETS: tuple[str, ...] = (
    "theme_sequence",
    "kids_on_bikes",
    "lazy_night",
    "noir_tape",
    "chaos",
)

INSERT_COIN_SOUNDS: tuple[str, ...] = (
    "nes_pulse",
    "thin_pulse",
    "pwm_sweep",
    "chip_organ",
    "zap_lead",
    "blip_pluck",
    "8bit_pad",
    "wave_warm",
    "computer_saw",
    "fm_brass",
    "fm_bell",
    "fm_strings",
)

CHORD_RUN_SOUNDS: tuple[str, ...] = (
    "paper_strings",
    "still_water",
    "soft_horizon",
    "velvet_tape",
    "slow_bloom",
    "glass_tide",
    "moon_keys",
    "nylon_pluck",
    "kalimba",
    "e_piano",
    "80s_brass",
    "supersaw",
    "ob_brass_pad",
)


# ---------------------------------------------------------------------------
# 35. FikhStSynth (FIKH-ST / FIKH-S — VHIKK X experimental drone, MPL-2.0)
# ---------------------------------------------------------------------------


class FikhStSynth(_SwtdSynthBase):
    """Forge TME VHIKK X-inspired experimental drone & texture synth (``FIKH-ST`` / ``FIKH-S``, MPL-2.0)."""

    def __init__(
        self,
        *,
        algorithm: str = "sine_cluster",
        warp: float = 0.45,
        span: float = 0.5,
        morph: float = 0.4,
        fuse: float = 0.35,
        field_hz: float = 2800.0,
        delay_mix: float = 0.28,
        reverb_mix: float = 0.45,
        attack_s: float = 0.05,
        release_s: float = 0.65,
        gain: float = 0.85,
        seed: int = 301,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.algorithm = _validate_choice("algorithm", algorithm, FIKH_ALGORITHMS)
        self.warp = float(np.clip(warp, 0.0, 1.0))
        self.span = float(np.clip(span, 0.0, 1.0))
        self.morph = float(np.clip(morph, 0.0, 1.0))
        self.fuse = float(np.clip(fuse, 0.0, 1.0))
        self.field_hz = float(np.clip(field_hz, 80.0, 16000.0))
        self.delay_mix = float(np.clip(delay_mix, 0.0, 0.9))
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.92))
        self.attack_s = max(0.003, float(attack_s))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "warp": ParameterSpec("warp", self.warp, 0.0, 1.0),
            "span": ParameterSpec("span", self.span, 0.0, 1.0),
            "morph": ParameterSpec("morph", self.morph, 0.0, 1.0),
            "fuse": ParameterSpec("fuse", self.fuse, 0.0, 1.0),
            "field_hz": ParameterSpec(
                "field_hz", self.field_hz, 80.0, 16000.0, unit="Hz"
            ),
            "delay_mix": ParameterSpec("delay_mix", self.delay_mix, 0.0, 0.9),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.92),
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
            if self.algorithm == "metal_pair":
                sr_os = float(SAMPLE_RATE * 2)
                t_os = np.arange(n * 2, dtype=np.float64) / sr_os
                sig_os = np.sin(
                    2.0 * math.pi * freq * t_os
                    + (1.2 + 4.0 * self.warp)
                    * np.sin(2.0 * math.pi * freq * (1.414 + self.span) * t_os)
                )
                if n < 8:
                    sig = sig_os[::2][:n]
                else:
                    import soxr

                    down = soxr.resample(
                        sig_os.astype(np.float32),
                        SAMPLE_RATE * 2,
                        SAMPLE_RATE,
                        quality="HQ",
                    ).astype(np.float64)
                    if down.shape[0] < n:
                        down = np.pad(down, (0, n - down.shape[0]))
                    sig = down[:n]
            elif self.algorithm == "shaper_pair":
                sig = _wavefold(
                    np.sin(2.0 * math.pi * freq * t)
                    + 0.5 * _triangle_wave(freq * (1.0 + self.span) * t),
                    self.warp,
                )
            elif self.algorithm in ("sine_cluster", "multi_sine_bank"):
                sig = np.zeros(n, dtype=np.float64)
                warp_detune = (self.warp - 0.45) * 0.18
                for k in range(1, 8):
                    ratio = 1.0 + (k - 1) * (0.04 + 0.45 * self.span) * (
                        1.0 + warp_detune
                    )
                    sig += (0.28 / math.sqrt(float(k))) * np.sin(
                        2.0 * math.pi * freq * ratio * t + self.morph * k
                    )
            elif self.algorithm == "wave_quad":
                sig = 0.5 * _morph_wave(
                    freq * t, freq / SAMPLE_RATE, self.morph
                ) + 0.5 * _morph_wave(
                    freq * 1.5 * t, freq * 1.5 / SAMPLE_RATE, self.warp
                )
            elif self.algorithm == "comb_body":
                sig = _comb_filter(
                    _polyblep_saw(freq * t, freq / SAMPLE_RATE),
                    freq * (1.0 + self.span),
                    feedback=0.55 + 0.32 * self.warp,
                )
            elif self.algorithm == "fold_bass":
                sig = _wavefold(
                    _triangle_wave(freq * 0.5 * t)
                    + 0.6 * np.sin(2.0 * math.pi * freq * t),
                    0.35 + 0.6 * self.warp,
                )
            else:
                sig = _supersaw(
                    freq, n, detune=0.25 + 0.65 * self.span, mix=0.8, rng=rng
                )
            shaped = _soft_clip(sig, drive=1.0 + 2.2 * self.fuse)
            filt = _sem_filter(
                shaped, self.field_hz, 0.25 + 0.45 * self.morph, morph=self.morph * 0.35
            )
            env = _adsr(n, gate, self.attack_s, 0.4, 0.82, self.release_s)
            voice = filt * env * vel * 0.46
            _mix_voice(out, np.stack([voice, voice * 0.97], axis=0), start)
        out = _stereo_delay(
            out, delay_ms=320.0, feedback=0.48, mix=self.delay_mix, ping_pong=True
        )
        out = _church_room(out, mix=self.reverb_mix, decay_s=3.2, tone=0.58)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 36. JdNeinSynth (JD-NEIN / JEIN — Roland JD-990 4-tone hybrid, MPL-2.0)
# ---------------------------------------------------------------------------

_JD_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "cutoff_hz": 3200.0,
        "resonance": 0.25,
        "tone_spread": 0.35,
        "chorus_mix": 0.32,
    },
    "dawn_sweep": {
        "cutoff_hz": 2400.0,
        "resonance": 0.45,
        "tone_spread": 0.65,
        "chorus_mix": 0.48,
    },
    "night_pizz": {
        "cutoff_hz": 3800.0,
        "resonance": 0.22,
        "tone_spread": 0.30,
        "chorus_mix": 0.28,
    },
    "neun_strings": {
        "cutoff_hz": 3400.0,
        "resonance": 0.20,
        "tone_spread": 0.72,
        "chorus_mix": 0.55,
    },
    "deep_crystal": {
        "cutoff_hz": 5200.0,
        "resonance": 0.32,
        "tone_spread": 0.62,
        "chorus_mix": 0.45,
    },
    "nasty_reso": {
        "cutoff_hz": 1350.0,
        "resonance": 0.78,
        "tone_spread": 0.40,
        "chorus_mix": 0.22,
    },
    "fantasy_bells": {
        "cutoff_hz": 6200.0,
        "resonance": 0.28,
        "tone_spread": 0.58,
        "chorus_mix": 0.42,
    },
    "angel_choir": {
        "cutoff_hz": 2900.0,
        "resonance": 0.26,
        "tone_spread": 0.80,
        "chorus_mix": 0.58,
    },
    "analog_brass": {
        "cutoff_hz": 3100.0,
        "resonance": 0.32,
        "tone_spread": 0.42,
        "chorus_mix": 0.30,
    },
}


class JdNeinSynth(_SwtdSynthBase):
    """Roland JD-990-inspired 4-tone digital/analog hybrid synth (``JD-NEIN`` / ``JEIN``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        tone_spread: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        phaser_mix: float = 0.18,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.3,
        attack_s: float = 0.018,
        decay_s: float = 0.42,
        sustain: float = 0.72,
        release_s: float = 0.4,
        gain: float = 0.85,
        seed: int = 302,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, JD_NEIN_PRESETS)
        cfg = _JD_PRESET_MAP[self.preset]
        self.tone_spread = float(
            np.clip(
                cfg["tone_spread"] if tone_spread is None else tone_spread, 0.0, 1.0
            )
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.phaser_mix = float(np.clip(phaser_mix, 0.0, 0.85))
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
            "tone_spread": ParameterSpec("tone_spread", self.tone_spread, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "phaser_mix": ParameterSpec("phaser_mix", self.phaser_mix, 0.0, 0.85),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # 4 JD-990 tones: warm saw, detuned pulse, glassy bell transient, sub octave
            t1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE) * 0.34
            t2 = (
                _polyblep_pulse(
                    freq * (1.0 + 0.006 * self.tone_spread) * t,
                    freq / SAMPLE_RATE,
                    0.42,
                )
                * 0.30
            )
            t3 = (
                np.sin(
                    2.0 * math.pi * freq * 2.0 * t
                    + 1.2 * np.sin(6.0 * math.pi * freq * t)
                )
                * np.exp(-t * 3.5)
                * 0.28
            )
            t4 = np.sin(math.pi * freq * t) * 0.28
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.35, freq)
            fl = _ladder_filter(t1 + t3 + t4, fc, self.resonance, poles=4)
            fr = _ladder_filter(t2 + t3 + t4, fc * 1.05, self.resonance, poles=4)
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.5, fr * env * vel * 0.5], axis=0),
                start,
            )
        out = _stereo_phaser(out, rate_hz=0.38, depth=0.5, mix=self.phaser_mix)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.52, depth_ms=4.8, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.65)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 37. Dr34mlessSynth (DR34MLESS — CS-80 dual-layer night-city synth, MPL-2.0)
# ---------------------------------------------------------------------------

_DR34MLESS_PRESET_MAP: dict[str, dict[str, float]] = {
    "midnight_oath": {
        "brilliance": 0.58,
        "detune_ii": 0.32,
        "sine_level": 0.35,
        "chorus_mix": 0.45,
        "reverb_mix": 0.42,
    },
    "chrome_rain": {
        "brilliance": 0.72,
        "detune_ii": 0.45,
        "sine_level": 0.25,
        "chorus_mix": 0.52,
        "reverb_mix": 0.50,
    },
    "velvet_engine": {
        "brilliance": 0.42,
        "detune_ii": 0.28,
        "sine_level": 0.48,
        "chorus_mix": 0.40,
        "reverb_mix": 0.38,
    },
    "sodium_haze": {
        "brilliance": 0.48,
        "detune_ii": 0.52,
        "sine_level": 0.40,
        "chorus_mix": 0.55,
        "reverb_mix": 0.48,
    },
    "paper_lanterns": {
        "brilliance": 0.65,
        "detune_ii": 0.22,
        "sine_level": 0.52,
        "chorus_mix": 0.35,
        "reverb_mix": 0.45,
    },
    "neon_dusk": {
        "brilliance": 0.78,
        "detune_ii": 0.38,
        "sine_level": 0.30,
        "chorus_mix": 0.48,
        "reverb_mix": 0.44,
    },
    "highrise_brass": {
        "brilliance": 0.82,
        "detune_ii": 0.35,
        "sine_level": 0.28,
        "chorus_mix": 0.32,
        "reverb_mix": 0.38,
    },
}


class Dr34mlessSynth(_SwtdSynthBase):
    """CS-80-inspired 8-voice dual-layer synth with HP->LP & post-filter sine (``DR34MLESS``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "midnight_oath",
        brilliance: float | None = None,
        resonance: float = 0.28,
        detune_ii: float | None = None,
        sine_level: float | None = None,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.045,
        decay_s: float = 0.45,
        sustain: float = 0.75,
        release_s: float = 0.55,
        gain: float = 0.85,
        seed: int = 303,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, DR34MLESS_PRESETS)
        cfg = _DR34MLESS_PRESET_MAP[self.preset]
        self.brilliance = float(
            np.clip(cfg["brilliance"] if brilliance is None else brilliance, 0.0, 1.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.detune_ii = float(
            np.clip(cfg["detune_ii"] if detune_ii is None else detune_ii, 0.0, 1.0)
        )
        self.sine_level = float(
            np.clip(cfg["sine_level"] if sine_level is None else sine_level, 0.0, 1.0)
        )
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.003, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "brilliance": ParameterSpec("brilliance", self.brilliance, 0.0, 1.0),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "detune_ii": ParameterSpec("detune_ii", self.detune_ii, 0.0, 1.0),
            "sine_level": ParameterSpec("sine_level", self.sine_level, 0.0, 1.0),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Layer I and Layer II (CS-80 style: PWM + saw through 12 dB HP -> 12 dB LP + post-filter sine)
            pw = 0.5 + 0.3 * np.sin(2.0 * math.pi * 1.1 * t)
            f2 = freq * (1.0 + 0.012 * self.detune_ii)
            l1 = 0.55 * _polyblep_saw(
                freq * t, freq / SAMPLE_RATE
            ) + 0.45 * _polyblep_pulse(freq * t, freq / SAMPLE_RATE, pw)
            l2 = 0.55 * _polyblep_saw(
                f2 * t + 0.17, f2 / SAMPLE_RATE
            ) + 0.45 * _polyblep_pulse(f2 * t, f2 / SAMPLE_RATE, 1.0 - pw)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = 320.0 + 6800.0 * (self.brilliance * (0.4 + 0.6 * vel))
            fl = _ladder_filter(
                _highpass_12db(l1, 75.0, 0.12), fc, self.resonance, poles=2
            ) + self.sine_level * 0.38 * np.sin(2.0 * math.pi * freq * t)
            fr = _ladder_filter(
                _highpass_12db(l2, 85.0, 0.12), fc * 1.06, self.resonance, poles=2
            ) + self.sine_level * 0.38 * np.sin(2.0 * math.pi * f2 * t)
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.46, fr * env * vel * 0.46], axis=0),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.45, depth_ms=5.2, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.8, tone=0.58)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 38. SchultzSynth (SCHULTZ — 1996 German 3-osc rack monosynth, MPL-2.0)
# ---------------------------------------------------------------------------

_SCHULTZ_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {"cutoff_hz": 2200.0, "resonance": 0.35, "drive": 0.35, "xmod": 0.12},
    "schultz_bass": {
        "cutoff_hz": 980.0,
        "resonance": 0.48,
        "drive": 0.55,
        "xmod": 0.15,
    },
    "drive_bass": {"cutoff_hz": 1250.0, "resonance": 0.52, "drive": 0.85, "xmod": 0.25},
    "acid_slide": {"cutoff_hz": 860.0, "resonance": 0.78, "drive": 0.62, "xmod": 0.10},
    "xmod_bass": {"cutoff_hz": 1450.0, "resonance": 0.55, "drive": 0.65, "xmod": 0.68},
    "berlin": {"cutoff_hz": 2600.0, "resonance": 0.42, "drive": 0.40, "xmod": 0.20},
    "solo_lead": {"cutoff_hz": 3800.0, "resonance": 0.38, "drive": 0.45, "xmod": 0.18},
    "sync_lead": {"cutoff_hz": 4400.0, "resonance": 0.45, "drive": 0.68, "xmod": 0.55},
}


class SchultzSynth(_SwtdSynthBase):
    """1996 German 3-VCO rack monosynth with overdriven mixer & 24 dB ladder (``SCHULTZ``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        xmod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        drive: float | None = None,
        attack_s: float = 0.004,
        decay_s: float = 0.26,
        sustain: float = 0.58,
        release_s: float = 0.16,
        gain: float = 0.85,
        seed: int = 304,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SCHULTZ_PRESETS)
        cfg = _SCHULTZ_PRESET_MAP[self.preset]
        self.xmod = float(np.clip(cfg["xmod"] if xmod is None else xmod, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 55.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.006, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "xmod": ParameterSpec("xmod", self.xmod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 55.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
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
            o3 = _triangle_wave(freq * 0.5 * t)
            o2 = _polyblep_pulse(freq * 1.005 * t, freq / SAMPLE_RATE, 0.42)
            o1 = _polyblep_saw(freq * t + self.xmod * 0.25 * o2, freq / SAMPLE_RATE)
            mix = _soft_clip(
                0.42 * o1 + 0.36 * o2 + 0.34 * o3, drive=1.1 + 2.5 * self.drive
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.25 + 1.8 * self.drive, poles=4
            )
            voice = filt * env * vel * 0.55
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 39. Problem10Synth (PROBLEM-10 — Sequential Prophet-5/10 polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_P10_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"rev": "rev3", "cutoff_hz": 2600.0, "poly_mod": 0.14, "vintage": 0.38},
    "poly": {"rev": "rev3", "cutoff_hz": 3200.0, "poly_mod": 0.18, "vintage": 0.42},
    "pad": {"rev": "rev2", "cutoff_hz": 1950.0, "poly_mod": 0.12, "vintage": 0.52},
    "bass": {"rev": "rev2", "cutoff_hz": 1050.0, "poly_mod": 0.25, "vintage": 0.35},
}


class Problem10Synth(_SwtdSynthBase):
    """Sequential Prophet-5/10-inspired polysynth with Rev2/Rev3 filter characters (``PROBLEM-10``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        rev: str | None = None,
        poly_mod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.3,
        vintage: float | None = None,
        spread: float = 0.45,
        attack_s: float = 0.015,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.34,
        gain: float = 0.85,
        seed: int = 305,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PROBLEM10_PRESETS)
        cfg = _P10_PRESET_MAP[self.preset]
        self.rev = _validate_choice(
            "rev", str(cfg["rev"] if rev is None else rev), PROBLEM10_REVS
        )
        self.poly_mod = float(
            np.clip(cfg["poly_mod"] if poly_mod is None else poly_mod, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 60.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.vintage = float(
            np.clip(cfg["vintage"] if vintage is None else vintage, 0.0, 1.0)
        )
        self.spread = float(np.clip(spread, 0.0, 1.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "poly_mod": ParameterSpec("poly_mod", self.poly_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 60.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "vintage": ParameterSpec("vintage", self.vintage, 0.0, 1.0),
            "spread": ParameterSpec("spread", self.spread, 0.0, 1.0),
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
        drive = 1.45 if self.rev == "rev2" else 1.15
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning) * _vintage_factor(
                rng, self.vintage, 15.0
            )
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o2 = (
                _polyblep_saw(freq * 1.004 * t, freq / SAMPLE_RATE) * 0.6
                + _triangle_wave(freq * 1.004 * t) * 0.4
            )
            o1 = _polyblep_saw(freq * t + self.poly_mod * 0.24 * o2, freq / SAMPLE_RATE)
            mix = 0.52 * o1 + 0.48 * o2
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(
                self.cutoff_hz * _vintage_factor(rng, self.vintage, 32.0),
                0.5,
                env,
                0.4,
                freq,
            )
            filt = _ladder_filter(mix, fc, self.resonance, drive=drive, poles=4)
            voice = filt * env * vel * 0.5
            pan = (((i % 5) - 2.0) / 2.0) * self.spread
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.35), voice * (1.0 + pan * 0.35)], axis=0
                ),
                start,
            )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 40. Problem12Synth (PROBLEM-12 — Sequential Prophet 12 hybrid, MPL-2.0)
# ---------------------------------------------------------------------------

_P12_PRESET_MAP: dict[str, dict[str, float]] = {
    "its_a_problem": {
        "fm_amount": 0.28,
        "girth": 0.42,
        "hack": 0.12,
        "cutoff_hz": 2800.0,
    },
    "glass_cathedral": {
        "fm_amount": 0.55,
        "girth": 0.25,
        "hack": 0.08,
        "cutoff_hz": 4400.0,
    },
    "neon_rain": {"fm_amount": 0.35, "girth": 0.35, "hack": 0.18, "cutoff_hz": 3200.0},
    "tectonic_fm_bass": {
        "fm_amount": 0.68,
        "girth": 0.78,
        "hack": 0.22,
        "cutoff_hz": 1050.0,
    },
    "sync_razor_lead": {
        "fm_amount": 0.48,
        "girth": 0.45,
        "hack": 0.30,
        "cutoff_hz": 4200.0,
    },
    "vox_humana_12": {
        "fm_amount": 0.22,
        "girth": 0.38,
        "hack": 0.10,
        "cutoff_hz": 2400.0,
    },
    "hack_the_planet": {
        "fm_amount": 0.52,
        "girth": 0.55,
        "hack": 0.72,
        "cutoff_hz": 2900.0,
    },
    "crystal_keys": {
        "fm_amount": 0.42,
        "girth": 0.22,
        "hack": 0.05,
        "cutoff_hz": 4800.0,
    },
}


class Problem12Synth(_SwtdSynthBase):
    """Sequential Prophet 12-inspired 4-osc hybrid synth with Character section (``PROBLEM-12``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "its_a_problem",
        fm_amount: float | None = None,
        girth: float | None = None,
        hack: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.32,
        delay_mix: float = 0.26,
        attack_s: float = 0.014,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.36,
        gain: float = 0.85,
        seed: int = 306,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, PROBLEM12_PRESETS)
        cfg = _P12_PRESET_MAP[self.preset]
        self.fm_amount = float(
            np.clip(cfg["fm_amount"] if fm_amount is None else fm_amount, 0.0, 1.0)
        )
        self.girth = float(np.clip(cfg["girth"] if girth is None else girth, 0.0, 1.0))
        self.hack = float(np.clip(cfg["hack"] if hack is None else hack, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.delay_mix = float(np.clip(delay_mix, 0.0, 0.85))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_amount": ParameterSpec("fm_amount", self.fm_amount, 0.0, 1.0),
            "girth": ParameterSpec("girth", self.girth, 0.0, 1.0),
            "hack": ParameterSpec("hack", self.hack, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # 4 digital oscillators with linear FM + Character (Girth sub shelf + Hack bitcrush)
            o3 = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            if self.fm_amount > 1e-6 and n >= 8:
                sr_os = float(SAMPLE_RATE * 4)
                t_os = np.arange(n * 4, dtype=np.float64) / sr_os
                o4_os = (
                    np.sin(2.0 * math.pi * freq * 2.0 * t_os)
                    if freq * 2.0 < 0.45 * float(SAMPLE_RATE)
                    else np.zeros_like(t_os)
                )
                nyq_s2 = _nyquist_pm_scale(
                    freq * 1.004, freq * 2.0, self.fm_amount * 0.25 * 2.0 * math.pi
                )
                ph2_os = freq * 1.004 * t_os + (self.fm_amount * 0.25 * nyq_s2) * o4_os
                inc2_os = np.diff(ph2_os, prepend=ph2_os[0] - freq * 1.004 / sr_os)
                o2_os = _polyblep_saw_1x(ph2_os, inc2_os)
                nyq_s1 = _nyquist_pm_scale(freq, freq * 2.5, self.fm_amount * 2.4)
                o1_os = np.sin(
                    2.0 * math.pi * freq * t_os
                    + (self.fm_amount * 2.4 * nyq_s1) * o2_os
                )
                o1 = _decimate_4x(o1_os.astype(np.float32), n)
                o2 = _decimate_4x(o2_os.astype(np.float32), n)
                o4 = _decimate_4x(o4_os.astype(np.float32), n)
            else:
                o4 = (
                    np.sin(2.0 * math.pi * freq * 2.0 * t)
                    if freq * 2.0 < 0.45 * float(SAMPLE_RATE)
                    else np.zeros(n, dtype=np.float64)
                )
                o2 = _polyblep_saw(freq * 1.004 * t, freq * 1.004 / SAMPLE_RATE)
                o1 = np.sin(2.0 * math.pi * freq * t)
            mix = 0.34 * o1 + 0.32 * o2 + (0.22 + 0.25 * self.girth) * o3 + 0.2 * o4
            if self.hack > 0.05:
                mix = _bitcrush(mix, bits=13.0 - 8.5 * self.hack)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.1 + 1.4 * self.girth, poles=4
            )
            voice = filt * env * vel * 0.48
            pan = ((i % 6) - 2.5) * 0.18
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.35), voice * (1.0 + pan * 0.35)], axis=0
                ),
                start,
            )
        out = _stereo_delay(
            out, delay_ms=260.0, feedback=0.42, mix=self.delay_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 41. UnfassbarMSynth (UNFASSBAR-M — Waldorf M / Microwave wavetable, MPL-2.0)
# ---------------------------------------------------------------------------

_UNFASSBAR_PRESET_MAP: dict[str, dict[str, Any]] = {
    "init": {"mode": "classic", "wave_pos": 0.35, "cutoff_hz": 2800.0},
    "wellensalat_pad": {"mode": "modern", "wave_pos": 0.62, "cutoff_hz": 2400.0},
    "glass_choir": {"mode": "modern", "wave_pos": 0.78, "cutoff_hz": 4100.0},
    "digital_dawn": {"mode": "classic", "wave_pos": 0.55, "cutoff_hz": 3200.0},
    "frozen_comb": {"mode": "modern", "wave_pos": 0.85, "cutoff_hz": 3600.0},
    "wave_piano": {"mode": "classic", "wave_pos": 0.28, "cutoff_hz": 2200.0},
    "bell_tower": {"mode": "classic", "wave_pos": 0.90, "cutoff_hz": 5200.0},
    "8bit_harpsi": {"mode": "classic", "wave_pos": 0.48, "cutoff_hz": 4400.0},
}


class UnfassbarMSynth(_SwtdSynthBase):
    """Waldorf M / Microwave-inspired wavetable synth (Classic 8-bit ASIC vs Modern) (``UNFASSBAR-M``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        mode: str | None = None,
        wave_pos: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.32,
        saturation: float = 0.3,
        attack_s: float = 0.015,
        decay_s: float = 0.4,
        sustain: float = 0.7,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 307,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, UNFASSBAR_PRESETS)
        cfg = _UNFASSBAR_PRESET_MAP[self.preset]
        self.mode = _validate_choice(
            "mode", str(cfg["mode"] if mode is None else mode), UNFASSBAR_MODES
        )
        self.wave_pos = float(
            np.clip(cfg["wave_pos"] if wave_pos is None else wave_pos, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.saturation = float(np.clip(saturation, 0.0, 1.0))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wave_pos": ParameterSpec("wave_pos", self.wave_pos, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "saturation": ParameterSpec("saturation", self.saturation, 0.0, 1.0),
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
            # Dynamic wavetable scan across harmonic frames
            scan = np.clip(
                self.wave_pos + 0.25 * np.sin(2.0 * math.pi * 0.65 * t), 0.0, 1.0
            )
            if self.mode == "classic":
                scan = np.floor(scan * 8.0) / 8.0  # stepped Microwave 1 table
            w1 = (1.0 - scan) * np.sin(2.0 * math.pi * freq * t) + scan * (
                0.55 * np.sin(4.0 * math.pi * freq * t)
                + 0.35 * np.sin(10.0 * math.pi * freq * t)
                + 0.25 * np.sin(14.0 * math.pi * freq * t)
            )
            w2 = _morph_wave(freq * 1.004 * t, freq / SAMPLE_RATE, float(np.mean(scan)))
            mix = 0.58 * w1 + 0.42 * w2
            if self.mode == "classic":
                mix = _bitcrush(mix, bits=8.0, rate_div=2)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.4, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.1 + 1.8 * self.saturation, poles=4
            )
            voice = filt * env * vel * 0.5
            pan = ((i % 6) - 2.5) * 0.18
            _mix_voice(
                out,
                np.stack(
                    [voice * (1.0 - pan * 0.35), voice * (1.0 + pan * 0.35)], axis=0
                ),
                start,
            )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 42. SuperGemeinSynth (SUPER-GEMEIN — UDO Super Gemini binaural, MPL-2.0)
# ---------------------------------------------------------------------------

_GEMEIN_PRESET_MAP: dict[str, dict[str, float]] = {
    "gemein_pad": {
        "super_detune": 0.55,
        "cross_mod": 0.12,
        "cutoff_hz": 2400.0,
        "chorus_mix": 0.45,
    },
    "super_wide": {
        "super_detune": 0.85,
        "cross_mod": 0.18,
        "cutoff_hz": 3200.0,
        "chorus_mix": 0.58,
    },
    "drifting_ears": {
        "super_detune": 0.72,
        "cross_mod": 0.25,
        "cutoff_hz": 1950.0,
        "chorus_mix": 0.52,
    },
    "halo_strings": {
        "super_detune": 0.68,
        "cross_mod": 0.08,
        "cutoff_hz": 3400.0,
        "chorus_mix": 0.60,
    },
    "glass_cathedral": {
        "super_detune": 0.60,
        "cross_mod": 0.42,
        "cutoff_hz": 4400.0,
        "chorus_mix": 0.48,
    },
    "vox_angels": {
        "super_detune": 0.52,
        "cross_mod": 0.30,
        "cutoff_hz": 2900.0,
        "chorus_mix": 0.55,
    },
    "gemein_poly": {
        "super_detune": 0.45,
        "cross_mod": 0.16,
        "cutoff_hz": 3100.0,
        "chorus_mix": 0.35,
    },
    "electric_tines": {
        "super_detune": 0.28,
        "cross_mod": 0.48,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.32,
    },
}


class SuperGemeinSynth(_SwtdSynthBase):
    """UDO Super Gemini-inspired 20-voice binaural DDS hybrid synth (``SUPER-GEMEIN``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "gemein_pad",
        super_detune: float | None = None,
        cross_mod: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.28,
        drive: float = 0.22,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.32,
        attack_s: float = 0.022,
        decay_s: float = 0.42,
        sustain: float = 0.75,
        release_s: float = 0.42,
        gain: float = 0.85,
        seed: int = 308,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SUPER_GEMEIN_PRESETS)
        cfg = _GEMEIN_PRESET_MAP[self.preset]
        self.super_detune = float(
            np.clip(
                cfg["super_detune"] if super_detune is None else super_detune, 0.0, 1.0
            )
        )
        self.cross_mod = float(
            np.clip(cfg["cross_mod"] if cross_mod is None else cross_mod, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.drive = float(np.clip(drive, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.9))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "super_detune": ParameterSpec("super_detune", self.super_detune, 0.0, 1.0),
            "cross_mod": ParameterSpec("cross_mod", self.cross_mod, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            dds2 = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            dds1_l = _supersaw(
                freq * 0.9985, n, detune=self.super_detune, mix=0.78, rng=rng
            )
            dds1_r = _supersaw(
                freq * 1.0015, n, detune=self.super_detune, mix=0.78, rng=rng
            )
            mix_l = dds1_l * (1.0 - 0.3 * self.cross_mod) + (
                0.28 + 0.35 * self.cross_mod
            ) * (dds2 * (1.0 + dds1_l * self.cross_mod))
            mix_r = dds1_r * (1.0 - 0.3 * self.cross_mod) + (
                0.28 + 0.35 * self.cross_mod
            ) * (dds2 * (1.0 + dds1_r * self.cross_mod))
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            fl = _ladder_filter(
                _highpass_12db(mix_l, 42.0),
                fc * 0.94,
                self.resonance,
                drive=1.1 + 1.5 * self.drive,
                poles=4,
            )
            fr = _ladder_filter(
                _highpass_12db(mix_r, 42.0),
                fc * 1.06,
                self.resonance,
                drive=1.1 + 1.5 * self.drive,
                poles=4,
            )
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.46, fr * env * vel * 0.46], axis=0),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.46, depth_ms=5.4, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.6, tone=0.64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 43. SuperlovaSynth (SUPERLOVA — Novation Supernova II VA synth, MPL-2.0)
# ---------------------------------------------------------------------------

_SUPERLOVA_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "hardness": 0.55,
        "ring_13": 0.15,
        "cutoff_hz": 3200.0,
        "chorus_mix": 0.32,
    },
    "nova_lead": {
        "hardness": 0.85,
        "ring_13": 0.25,
        "cutoff_hz": 4600.0,
        "chorus_mix": 0.28,
    },
    "formant_pad": {
        "hardness": 0.45,
        "ring_13": 0.35,
        "cutoff_hz": 2400.0,
        "chorus_mix": 0.52,
    },
    "ring_bass": {
        "hardness": 0.72,
        "ring_13": 0.65,
        "cutoff_hz": 1200.0,
        "chorus_mix": 0.14,
    },
    "sync_arp": {
        "hardness": 0.90,
        "ring_13": 0.30,
        "cutoff_hz": 3800.0,
        "chorus_mix": 0.24,
    },
}


class SuperlovaSynth(_SwtdSynthBase):
    """Novation Supernova II-inspired 3-osc VA synth with Hardness & dual ring mod (``SUPERLOVA``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        hardness: float | None = None,
        ring_13: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.34,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.26,
        attack_s: float = 0.01,
        decay_s: float = 0.34,
        sustain: float = 0.7,
        release_s: float = 0.3,
        gain: float = 0.85,
        seed: int = 309,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, SUPERLOVA_PRESETS)
        cfg = _SUPERLOVA_PRESET_MAP[self.preset]
        self.hardness = float(
            np.clip(cfg["hardness"] if hardness is None else hardness, 0.0, 1.0)
        )
        self.ring_13 = float(
            np.clip(cfg["ring_13"] if ring_13 is None else ring_13, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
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
            "hardness": ParameterSpec("hardness", self.hardness, 0.0, 1.0),
            "ring_13": ParameterSpec("ring_13", self.ring_13, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            # Supernova Hardness blends sine -> hard-edged saw/pulse
            o1 = (1.0 - self.hardness) * np.sin(
                2.0 * math.pi * freq * t
            ) + self.hardness * _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            o2 = _polyblep_pulse(freq * 1.005 * t, freq / SAMPLE_RATE, 0.42)
            o3 = _polyblep_saw(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE)
            mix = 0.42 * o1 + 0.34 * o2 + 0.24 * o3 + self.ring_13 * 0.45 * (o1 * o3)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.35, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.18, poles=4)
            voice = filt * env * vel * 0.48
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.6, depth_ms=4.6, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.1, tone=0.62)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 44. KirreSynth (KIRRE — Waldorf Kyra Hypersaw & dual ladder, MPL-2.0)
# ---------------------------------------------------------------------------

_KIRRE_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {
        "hypersaw": 0.45,
        "sub_level": 0.35,
        "cutoff_hz": 3200.0,
        "chorus_mix": 0.32,
    },
    "hypersaw_pad": {
        "hypersaw": 0.85,
        "sub_level": 0.42,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.52,
    },
    "kyra_lead": {
        "hypersaw": 0.65,
        "sub_level": 0.28,
        "cutoff_hz": 4800.0,
        "chorus_mix": 0.25,
    },
    "dual_bass": {
        "hypersaw": 0.35,
        "sub_level": 0.78,
        "cutoff_hz": 1100.0,
        "chorus_mix": 0.14,
    },
    "glass_keys": {
        "hypersaw": 0.25,
        "sub_level": 0.22,
        "cutoff_hz": 4200.0,
        "chorus_mix": 0.38,
    },
}


class KirreSynth(_SwtdSynthBase):
    """Waldorf Kyra-inspired Hypersaw & dual-ladder VA synth (``KIRRE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        hypersaw: float | None = None,
        sub_level: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.3,
        chorus_mix: float | None = None,
        reverb_mix: float = 0.28,
        attack_s: float = 0.012,
        decay_s: float = 0.36,
        sustain: float = 0.72,
        release_s: float = 0.34,
        gain: float = 0.85,
        seed: int = 310,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, KIRRE_PRESETS)
        cfg = _KIRRE_PRESET_MAP[self.preset]
        self.hypersaw = float(
            np.clip(cfg["hypersaw"] if hypersaw is None else hypersaw, 0.0, 1.0)
        )
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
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
            "hypersaw": ParameterSpec("hypersaw", self.hypersaw, 0.0, 1.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 70.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            hs = _supersaw(
                freq, n, detune=0.18 + 0.75 * self.hypersaw, mix=0.75, rng=rng
            )
            pls = _polyblep_pulse(freq * 1.003 * t, freq / SAMPLE_RATE, 0.4)
            sub = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            mix = 0.52 * hs + 0.32 * pls + self.sub_level * 0.42 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.48, env, 0.35, freq)
            fl = _ladder_filter(mix, fc * 0.95, self.resonance, poles=4)
            fr = _ladder_filter(mix, fc * 1.05, self.resonance, poles=4)
            _mix_voice(
                out,
                np.stack([fl * env * vel * 0.48, fr * env * vel * 0.48], axis=0),
                start,
            )
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.58, depth_ms=4.5, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.2, tone=0.64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 45. Yr1998Synth (YR-1998 — Roland JP-8080 Supersaw polysynth, MPL-2.0)
# ---------------------------------------------------------------------------

_YR1998_PRESET_MAP: dict[str, dict[str, float]] = {
    "supersaw_98": {
        "detune": 0.72,
        "mix": 0.82,
        "cutoff_hz": 4400.0,
        "chorus_mix": 0.42,
    },
    "trance_pluck": {
        "detune": 0.65,
        "mix": 0.75,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.35,
    },
    "feedback_lead": {
        "detune": 0.45,
        "mix": 0.60,
        "cutoff_hz": 5200.0,
        "chorus_mix": 0.25,
    },
    "xmod_bass": {"detune": 0.32, "mix": 0.55, "cutoff_hz": 1200.0, "chorus_mix": 0.14},
    "warm_pad": {"detune": 0.58, "mix": 0.72, "cutoff_hz": 2200.0, "chorus_mix": 0.55},
}


class Yr1998Synth(_SwtdSynthBase):
    """Roland JP-8080-inspired 7-saw Supersaw polysynth (``YR-1998``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "supersaw_98",
        detune: float | None = None,
        mix: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float = 0.28,
        chorus_mix: float | None = None,
        delay_mix: float = 0.24,
        attack_s: float = 0.008,
        decay_s: float = 0.32,
        sustain: float = 0.72,
        release_s: float = 0.3,
        gain: float = 0.85,
        seed: int = 311,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, YR1998_PRESETS)
        cfg = _YR1998_PRESET_MAP[self.preset]
        self.detune = float(
            np.clip(cfg["detune"] if detune is None else detune, 0.0, 1.0)
        )
        self.mix = float(np.clip(cfg["mix"] if mix is None else mix, 0.0, 1.0))
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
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
            "mix": ParameterSpec("mix", self.mix, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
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
            # Authentic JP-8080 7-saw supersaw + subtle HPF cleaning below fundamental
            ss = _highpass_12db(
                _supersaw(freq, n, detune=self.detune, mix=self.mix, rng=rng, n_saws=7),
                max(30.0, freq * 0.75),
                0.05,
            )
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.45, env, 0.35, freq)
            filt = _ladder_filter(ss, fc, self.resonance, poles=4)
            voice = filt * env * vel * 0.5
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.64, depth_ms=5.0, mix=self.chorus_mix
            ).astype(np.float64)
        out = _stereo_delay(
            out, delay_ms=255.0, feedback=0.38, mix=self.delay_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 46. OaseSynth (OASE — Desktop dual-filter SVF + 4-pole ladder, MPL-2.0)
# ---------------------------------------------------------------------------

_OASE_PRESET_MAP: dict[str, dict[str, float]] = {
    "init": {"f1_hz": 2400.0, "f2_hz": 3200.0, "f1_morph": 0.25, "ring_level": 0.15},
    "dual_notch_pad": {
        "f1_hz": 1850.0,
        "f2_hz": 2800.0,
        "f1_morph": 0.50,
        "ring_level": 0.20,
    },
    "oase_brass": {
        "f1_hz": 3100.0,
        "f2_hz": 3600.0,
        "f1_morph": 0.10,
        "ring_level": 0.12,
    },
    "sub_ring_bass": {
        "f1_hz": 1100.0,
        "f2_hz": 1450.0,
        "f1_morph": 0.15,
        "ring_level": 0.52,
    },
    "desert_lead": {
        "f1_hz": 3800.0,
        "f2_hz": 4400.0,
        "f1_morph": 0.35,
        "ring_level": 0.32,
    },
}


class OaseSynth(_SwtdSynthBase):
    """Desktop dual-filter polysynth (2-pole SVF -> 4-pole ladder) with dual subs & ring (``OASE``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "init",
        f1_hz: float | None = None,
        f2_hz: float | None = None,
        f1_morph: float | None = None,
        ring_level: float | None = None,
        resonance: float = 0.34,
        chorus_mix: float = 0.3,
        attack_s: float = 0.015,
        decay_s: float = 0.38,
        sustain: float = 0.72,
        release_s: float = 0.36,
        gain: float = 0.85,
        seed: int = 312,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, OASE_PRESETS)
        cfg = _OASE_PRESET_MAP[self.preset]
        self.f1_hz = float(
            np.clip(cfg["f1_hz"] if f1_hz is None else f1_hz, 60.0, 16000.0)
        )
        self.f2_hz = float(
            np.clip(cfg["f2_hz"] if f2_hz is None else f2_hz, 60.0, 16000.0)
        )
        self.f1_morph = float(
            np.clip(cfg["f1_morph"] if f1_morph is None else f1_morph, 0.0, 1.0)
        )
        self.ring_level = float(
            np.clip(cfg["ring_level"] if ring_level is None else ring_level, 0.0, 1.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 0.9))
        self.attack_s = max(0.002, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "f1_hz": ParameterSpec("f1_hz", self.f1_hz, 60.0, 16000.0, unit="Hz"),
            "f2_hz": ParameterSpec("f2_hz", self.f2_hz, 60.0, 16000.0, unit="Hz"),
            "f1_morph": ParameterSpec("f1_morph", self.f1_morph, 0.0, 1.0),
            "ring_level": ParameterSpec("ring_level", self.ring_level, 0.0, 1.0),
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
            o1 = 0.55 * _polyblep_saw(
                freq * t, freq / SAMPLE_RATE
            ) + 0.45 * _polyblep_pulse(freq * t, freq / SAMPLE_RATE, 0.45)
            o2 = 0.55 * _polyblep_saw(
                freq * 1.005 * t, freq / SAMPLE_RATE
            ) + 0.45 * _triangle_wave(freq * 1.005 * t)
            sub = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            mix = 0.42 * o1 + 0.40 * o2 + 0.25 * sub + self.ring_level * 0.4 * (o1 * o2)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            f1 = _sem_filter(
                mix,
                _filter_env_cutoff(self.f1_hz, 0.4, env, 0.35, freq),
                self.resonance,
                morph=self.f1_morph,
            )
            f2 = _ladder_filter(
                f1,
                _filter_env_cutoff(self.f2_hz, 0.45, env, 0.35, freq),
                self.resonance * 0.85,
                drive=1.2,
                poles=4,
            )
            voice = f2 * env * vel * 0.5
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.5, depth_ms=4.5, mix=self.chorus_mix
            ).astype(np.float64)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 47. MonsunSynth (MONSUN — Dreadbox Typhon FM-1 monosynth, MPL-2.0)
# ---------------------------------------------------------------------------

_MONSUN_PRESET_MAP: dict[str, dict[str, float]] = {
    "monsun": {
        "fm_amount": 0.22,
        "cutoff_hz": 2200.0,
        "resonance": 0.42,
        "drive": 0.35,
        "crush": 0.0,
        "reverb_mix": 0.32,
    },
    "darksub": {
        "fm_amount": 0.12,
        "cutoff_hz": 780.0,
        "resonance": 0.35,
        "drive": 0.48,
        "crush": 0.0,
        "reverb_mix": 0.24,
    },
    "acidrn": {
        "fm_amount": 0.18,
        "cutoff_hz": 980.0,
        "resonance": 0.78,
        "drive": 0.65,
        "crush": 0.08,
        "reverb_mix": 0.28,
    },
    "fmbells": {
        "fm_amount": 0.82,
        "cutoff_hz": 4800.0,
        "resonance": 0.32,
        "drive": 0.22,
        "crush": 0.0,
        "reverb_mix": 0.45,
    },
    "typhoon": {
        "fm_amount": 0.45,
        "cutoff_hz": 2800.0,
        "resonance": 0.55,
        "drive": 0.58,
        "crush": 0.12,
        "reverb_mix": 0.40,
    },
    "wetseas": {
        "fm_amount": 0.28,
        "cutoff_hz": 1850.0,
        "resonance": 0.38,
        "drive": 0.25,
        "crush": 0.0,
        "reverb_mix": 0.58,
    },
    "thunder": {
        "fm_amount": 0.52,
        "cutoff_hz": 920.0,
        "resonance": 0.45,
        "drive": 0.85,
        "crush": 0.18,
        "reverb_mix": 0.42,
    },
    "crushed": {
        "fm_amount": 0.38,
        "cutoff_hz": 2400.0,
        "resonance": 0.50,
        "drive": 0.62,
        "crush": 0.65,
        "reverb_mix": 0.30,
    },
}


class MonsunSynth(_SwtdSynthBase):
    """Dreadbox Typhon-inspired FM-1 monosynth with Sinevibes-style multi-FX (``MONSUN``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "monsun",
        fm_amount: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        drive: float | None = None,
        crush: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.005,
        decay_s: float = 0.28,
        sustain: float = 0.62,
        release_s: float = 0.24,
        gain: float = 0.85,
        seed: int = 313,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, MONSUN_PRESETS)
        cfg = _MONSUN_PRESET_MAP[self.preset]
        self.fm_amount = float(
            np.clip(cfg["fm_amount"] if fm_amount is None else fm_amount, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 55.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.drive = float(np.clip(cfg["drive"] if drive is None else drive, 0.0, 1.0))
        self.crush = float(np.clip(cfg["crush"] if crush is None else crush, 0.0, 1.0))
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.9)
        )
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.008, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_amount": ParameterSpec("fm_amount", self.fm_amount, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 55.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.92),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
            "crush": ParameterSpec("crush", self.crush, 0.0, 1.0),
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
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            o2 = _polyblep_saw(freq * 1.006 * t, freq / SAMPLE_RATE)
            o1 = _polyblep_saw(
                freq * t + self.fm_amount * 0.28 * o2, freq / SAMPLE_RATE
            )
            mix = _soft_clip(0.55 * o1 + 0.45 * o2, drive=1.0 + 2.4 * self.drive)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.35, freq)
            filt = _ladder_filter(
                mix, fc, self.resonance, drive=1.2 + self.drive, poles=4
            )
            if self.crush > 0.05:
                filt = _bitcrush(
                    filt,
                    bits=13.0 - 8.0 * self.crush,
                    rate_div=1 + round(self.crush * 3.0),
                )
            voice = filt * env * vel * 0.52
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.58)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 48. OffworldSynth (OFFWORLD — 80s sci-fi colossal brass & rain, MPL-2.0)
# ---------------------------------------------------------------------------

_OFFWORLD_PRESET_MAP: dict[str, dict[str, float]] = {
    "offworld_brass": {
        "semi2": 0.0,
        "sub_level": 0.35,
        "cutoff_hz": 2600.0,
        "resonance": 0.20,
        "reverb_mix": 0.58,
    },
    "neon_tower": {
        "semi2": 7.0,
        "sub_level": 0.20,
        "cutoff_hz": 3200.0,
        "resonance": 0.25,
        "reverb_mix": 0.55,
    },
    "pyramid_hall": {
        "semi2": 12.0,
        "sub_level": 0.30,
        "cutoff_hz": 2400.0,
        "resonance": 0.14,
        "reverb_mix": 0.68,
    },
    "last_sunrise": {
        "semi2": 19.0,
        "sub_level": 0.15,
        "cutoff_hz": 3400.0,
        "resonance": 0.16,
        "reverb_mix": 0.62,
    },
    "skyline": {
        "semi2": -12.0,
        "sub_level": 0.10,
        "cutoff_hz": 3800.0,
        "resonance": 0.30,
        "reverb_mix": 0.48,
    },
    "deep_sector": {
        "semi2": -12.0,
        "sub_level": 0.60,
        "cutoff_hz": 1250.0,
        "resonance": 0.45,
        "reverb_mix": 0.62,
    },
    "acid_sky": {
        "semi2": 0.0,
        "sub_level": 0.20,
        "cutoff_hz": 1650.0,
        "resonance": 0.76,
        "reverb_mix": 0.52,
    },
}


class OffworldSynth(_SwtdSynthBase):
    """80s sci-fi colossal brass, endless reverb & rain FM-1 drone synth (``OFFWORLD``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "offworld_brass",
        detune: float = 0.45,
        sub_level: float | None = None,
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        rain_level: float = 0.08,
        reverb_mix: float | None = None,
        attack_s: float = 0.09,
        decay_s: float = 0.55,
        sustain: float = 0.82,
        release_s: float = 0.75,
        gain: float = 0.85,
        seed: int = 314,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, OFFWORLD_PRESETS)
        cfg = _OFFWORLD_PRESET_MAP[self.preset]
        self._semi2 = float(cfg["semi2"])
        self.detune = float(np.clip(detune, 0.0, 1.0))
        self.sub_level = float(
            np.clip(cfg["sub_level"] if sub_level is None else sub_level, 0.0, 1.0)
        )
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 14000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.9)
        )
        self.rain_level = float(np.clip(rain_level, 0.0, 0.6))
        self.reverb_mix = float(
            np.clip(cfg["reverb_mix"] if reverb_mix is None else reverb_mix, 0.0, 0.92)
        )
        self.attack_s = max(0.005, float(attack_s))
        self.decay_s = max(0.02, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune": ParameterSpec("detune", self.detune, 0.0, 1.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 14000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "rain_level": ParameterSpec("rain_level", self.rain_level, 0.0, 0.6),
            "reverb_mix": ParameterSpec("reverb_mix", self.reverb_mix, 0.0, 0.92),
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
        if total_samples <= 0:
            return self._finalize_swtd(out, cc_events, tl, total_samples)
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            f2 = freq * (2.0 ** (self._semi2 / 12.0)) * (1.0 + 0.009 * self.detune)
            o1 = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            o2 = _polyblep_saw(f2 * t + 0.13, f2 / SAMPLE_RATE)
            sub = np.sin(math.pi * freq * t)
            mix = 0.45 * o1 + 0.42 * o2 + self.sub_level * 0.45 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.55, env, 0.3, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.22, poles=4)
            voice = filt * env * vel * 0.46
            _mix_voice(out, np.stack([voice, voice * 0.98], axis=0), start)
        if self.rain_level > 1e-4:
            rain = _highpass_12db(
                rng.standard_normal((2, total_samples)), 2800.0, 0.1
            ) * (0.015 * self.rain_level)
            out += rain
        out = _church_room(out, mix=self.reverb_mix, decay_s=3.4, tone=0.52)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 49. StrangerSynth (STRANGER_SYNTH — 80s analogue film-score FM-1, MPL-2.0)
# ---------------------------------------------------------------------------

_STRANGER_PRESET_MAP: dict[str, dict[str, float]] = {
    "theme_sequence": {
        "cutoff_hz": 2400.0,
        "resonance": 0.48,
        "chorus_mix": 0.35,
        "tape_warp": 0.15,
    },
    "kids_on_bikes": {
        "cutoff_hz": 3200.0,
        "resonance": 0.22,
        "chorus_mix": 0.58,
        "tape_warp": 0.20,
    },
    "lazy_night": {
        "cutoff_hz": 1850.0,
        "resonance": 0.34,
        "chorus_mix": 0.32,
        "tape_warp": 0.28,
    },
    "noir_tape": {
        "cutoff_hz": 1250.0,
        "resonance": 0.18,
        "chorus_mix": 0.45,
        "tape_warp": 0.65,
    },
    "chaos": {
        "cutoff_hz": 2100.0,
        "resonance": 0.62,
        "chorus_mix": 0.42,
        "tape_warp": 0.48,
    },
}


class StrangerSynth(_SwtdSynthBase):
    """80s analogue film-score performance FM-1 synth (``STRANGER_SYNTH``, MPL-2.0)."""

    def __init__(
        self,
        *,
        preset: str = "theme_sequence",
        cutoff_hz: float | None = None,
        resonance: float | None = None,
        sub_level: float = 0.45,
        chorus_mix: float | None = None,
        tape_warp: float | None = None,
        reverb_mix: float = 0.34,
        attack_s: float = 0.014,
        decay_s: float = 0.38,
        sustain: float = 0.7,
        release_s: float = 0.38,
        gain: float = 0.85,
        seed: int = 315,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.preset = _validate_choice("preset", preset, STRANGER_PRESETS)
        cfg = _STRANGER_PRESET_MAP[self.preset]
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 70.0, 16000.0)
        )
        self.resonance = float(
            np.clip(cfg["resonance"] if resonance is None else resonance, 0.0, 0.92)
        )
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.chorus_mix = float(
            np.clip(cfg["chorus_mix"] if chorus_mix is None else chorus_mix, 0.0, 0.9)
        )
        self.tape_warp = float(
            np.clip(cfg["tape_warp"] if tape_warp is None else tape_warp, 0.0, 1.0)
        )
        self.reverb_mix = float(np.clip(reverb_mix, 0.0, 0.9))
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
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "chorus_mix": ParameterSpec("chorus_mix", self.chorus_mix, 0.0, 0.9),
            "tape_warp": ParameterSpec("tape_warp", self.tape_warp, 0.0, 1.0),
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
            if self.preset == "kids_on_bikes":
                # Juno-60 style saw + pulse + square sub
                body = 0.5 * _polyblep_saw(
                    freq * t, freq / SAMPLE_RATE
                ) + 0.5 * _polyblep_pulse(freq * t, freq / SAMPLE_RATE, 0.45)
            elif self.preset == "noir_tape":
                body = _polyblep_pulse(freq * t, freq / SAMPLE_RATE, 0.5)
            else:
                body = _supersaw(freq, n, detune=0.55, mix=0.72, rng=rng, n_saws=5)
            sub = _polyblep_pulse(freq * 0.5 * t, freq * 0.5 / SAMPLE_RATE, 0.5)
            mix = 0.72 * body + self.sub_level * 0.42 * sub
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.5, env, 0.35, freq)
            filt = _ladder_filter(mix, fc, self.resonance, drive=1.22, poles=4)
            voice = filt * env * vel * 0.48
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        if self.chorus_mix > 1e-4:
            out = _apply_stereo_chorus(
                out.astype(np.float32), rate_hz=0.52, depth_ms=5.5, mix=self.chorus_mix
            ).astype(np.float64)
        out = _tape_saturate(
            out, drive=0.18 + 0.45 * self.tape_warp, wobble=0.12 + 0.65 * self.tape_warp
        )
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.4, tone=0.54)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 50. InsertCoinSynth (INSERT_COIN — Chiptune FM-1 synth, GPL-3.0)
# ---------------------------------------------------------------------------


class InsertCoinSynth(_SwtdSynthBase):
    """Chiptune FM-1 synth with NES/GB/C64/16-bit FM voices (``INSERT_COIN``, GPL-3.0)."""

    def __init__(
        self,
        *,
        sound: str = "nes_pulse",
        duty: float = 0.25,
        bits: float = 6.0,
        arp_shimmer: float = 0.25,
        echo_mix: float = 0.2,
        attack_s: float = 0.003,
        decay_s: float = 0.22,
        sustain: float = 0.62,
        release_s: float = 0.14,
        gain: float = 0.85,
        seed: int = 316,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.sound = _validate_choice("sound", sound, INSERT_COIN_SOUNDS)
        self.duty = float(np.clip(duty, 0.08, 0.5))
        self.bits = float(np.clip(bits, 2.0, 16.0))
        self.arp_shimmer = float(np.clip(arp_shimmer, 0.0, 1.0))
        self.echo_mix = float(np.clip(echo_mix, 0.0, 0.85))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.006, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "duty": ParameterSpec("duty", self.duty, 0.08, 0.5),
            "bits": ParameterSpec("bits", self.bits, 2.0, 16.0, unit="bit"),
            "arp_shimmer": ParameterSpec("arp_shimmer", self.arp_shimmer, 0.0, 1.0),
            "echo_mix": ParameterSpec("echo_mix", self.echo_mix, 0.0, 0.85),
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
            if self.sound in ("fm_brass", "fm_bell", "fm_strings"):
                ratio = 3.0 if self.sound == "fm_bell" else 2.0
                idx = 2.6 if self.sound == "fm_bell" else 1.5
                sig = np.sin(
                    2.0 * math.pi * freq * t
                    + idx * np.sin(2.0 * math.pi * freq * ratio * t)
                )
            elif self.sound == "wave_warm":
                sig = _triangle_wave(freq * t) + 0.35 * np.sin(4.0 * math.pi * freq * t)
            elif self.sound == "computer_saw":
                sig = _polyblep_saw(freq * t, freq / SAMPLE_RATE)
            else:
                d = (
                    0.125
                    if self.sound == "thin_pulse"
                    else (
                        self.duty + 0.15 * np.sin(2.0 * math.pi * 2.5 * t)
                        if self.sound == "pwm_sweep"
                        else self.duty
                    )
                )
                sig = _polyblep_pulse(freq * t, freq / SAMPLE_RATE, d)
            if self.arp_shimmer > 0.05:
                # Classic fast 60 Hz chip-arpeggio octave/fifth sparkle
                step = (np.floor(t * 18.0).astype(np.int64)) % 3
                mult = np.where(step == 0, 1.0, np.where(step == 1, 1.4983, 2.0))
                sh_phase = np.cumsum(freq * mult) / SAMPLE_RATE
                sh = _polyblep_pulse(sh_phase, (freq * mult) / SAMPLE_RATE, 0.25)
                sig = (1.0 - 0.45 * self.arp_shimmer) * sig + (
                    0.45 * self.arp_shimmer
                ) * sh
            crushed = _bitcrush(sig, bits=self.bits)
            crushed = _mono_lowpass(crushed, cutoff_hz=8500.0, resonance=0.05)
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            voice = crushed * env * vel * 0.42
            _mix_voice(out, np.stack([voice, voice], axis=0), start)
        out = _stereo_delay(
            out, delay_ms=185.0, feedback=0.32, mix=self.echo_mix, ping_pong=True
        )
        return self._finalize_swtd(out, cc_events, tl, total_samples)


# ---------------------------------------------------------------------------
# 51. ChordRunSynth (CHORD_RUN — Melodic chord-pad & keys FM-1 synth, GPL-3.0)
# ---------------------------------------------------------------------------

_CHORDRUN_PRESET_MAP: dict[str, dict[str, float]] = {
    "paper_strings": {
        "wave": 0.52,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.48,
        "reverb_mix": 0.42,
    },
    "still_water": {
        "wave": 0.18,
        "cutoff_hz": 2200.0,
        "chorus_mix": 0.45,
        "reverb_mix": 0.52,
    },
    "soft_horizon": {
        "wave": 0.35,
        "cutoff_hz": 2100.0,
        "chorus_mix": 0.52,
        "reverb_mix": 0.55,
    },
    "velvet_tape": {
        "wave": 0.40,
        "cutoff_hz": 1850.0,
        "chorus_mix": 0.44,
        "reverb_mix": 0.45,
    },
    "slow_bloom": {
        "wave": 0.48,
        "cutoff_hz": 2000.0,
        "chorus_mix": 0.55,
        "reverb_mix": 0.58,
    },
    "glass_tide": {
        "wave": 0.25,
        "cutoff_hz": 4200.0,
        "chorus_mix": 0.42,
        "reverb_mix": 0.48,
    },
    "moon_keys": {
        "wave": 0.22,
        "cutoff_hz": 2900.0,
        "chorus_mix": 0.35,
        "reverb_mix": 0.38,
    },
    "nylon_pluck": {
        "wave": 0.30,
        "cutoff_hz": 3100.0,
        "chorus_mix": 0.22,
        "reverb_mix": 0.32,
    },
    "kalimba": {
        "wave": 0.12,
        "cutoff_hz": 3800.0,
        "chorus_mix": 0.25,
        "reverb_mix": 0.35,
    },
    "e_piano": {
        "wave": 0.20,
        "cutoff_hz": 2700.0,
        "chorus_mix": 0.38,
        "reverb_mix": 0.32,
    },
    "80s_brass": {
        "wave": 0.58,
        "cutoff_hz": 3400.0,
        "chorus_mix": 0.35,
        "reverb_mix": 0.34,
    },
    "supersaw": {
        "wave": 0.78,
        "cutoff_hz": 4500.0,
        "chorus_mix": 0.48,
        "reverb_mix": 0.36,
    },
    "ob_brass_pad": {
        "wave": 0.62,
        "cutoff_hz": 2600.0,
        "chorus_mix": 0.46,
        "reverb_mix": 0.42,
    },
}


class ChordRunSynth(_SwtdSynthBase):
    """Melodic chord-pad & keys FM-1 synth (``CHORD_RUN``, GPL-3.0)."""

    def __init__(
        self,
        *,
        sound: str = "paper_strings",
        cutoff_hz: float | None = None,
        resonance: float = 0.22,
        chorus_mix: float | None = None,
        reverb_mix: float | None = None,
        attack_s: float = 0.022,
        decay_s: float = 0.42,
        sustain: float = 0.72,
        release_s: float = 0.45,
        gain: float = 0.85,
        seed: int = 317,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.sound = _validate_choice("sound", sound, CHORD_RUN_SOUNDS)
        cfg = _CHORDRUN_PRESET_MAP[self.sound]
        self._wave = float(cfg["wave"])
        self.cutoff_hz = float(
            np.clip(cfg["cutoff_hz"] if cutoff_hz is None else cutoff_hz, 80.0, 16000.0)
        )
        self.resonance = float(np.clip(resonance, 0.0, 0.88))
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
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.88),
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
        for i, note in enumerate(notes):
            start, gate, n = self._note_window(note, tl, self.release_s)
            if n <= 0 or start >= total_samples:
                continue
            freq = self._note_hz(note, tuning)
            vel = max(0.08, note.velocity / 127.0)
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            if self.sound == "supersaw":
                raw = _supersaw(freq, n, detune=0.62, mix=0.78, rng=rng)
            elif self.sound in ("e_piano", "moon_keys", "kalimba", "glass_tide"):
                mod = np.sin(2.0 * math.pi * freq * 3.0 * t) * (1.1 * np.exp(-t * 7.5))
                raw = np.sin(2.0 * math.pi * freq * t + mod) + 0.3 * np.sin(
                    4.0 * math.pi * freq * t
                )
            else:
                o1 = _morph_wave(freq * t, freq / SAMPLE_RATE, self._wave)
                o2 = _morph_wave(
                    freq * 1.004 * t + 0.19,
                    freq / SAMPLE_RATE,
                    min(1.0, self._wave + 0.15),
                )
                raw = 0.52 * o1 + 0.48 * o2
            env = _adsr(
                n, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            fc = _filter_env_cutoff(self.cutoff_hz, 0.42, env, 0.35, freq)
            filt = _ladder_filter(raw, fc, self.resonance, poles=2)
            voice = filt * env * vel * 0.46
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
                out.astype(np.float32), rate_hz=0.48, depth_ms=4.8, mix=self.chorus_mix
            ).astype(np.float64)
        out = _church_room(out, mix=self.reverb_mix, decay_s=2.6, tone=0.6)
        return self._finalize_swtd(out, cc_events, tl, total_samples)


__all__ = [
    "CHORD_RUN_SOUNDS",
    "DR34MLESS_PRESETS",
    "FIKH_ALGORITHMS",
    "INSERT_COIN_SOUNDS",
    "JD_NEIN_PRESETS",
    "KIRRE_PRESETS",
    "MONSUN_PRESETS",
    "OASE_PRESETS",
    "OFFWORLD_PRESETS",
    "PROBLEM10_PRESETS",
    "PROBLEM10_REVS",
    "PROBLEM12_PRESETS",
    "SCHULTZ_PRESETS",
    "STRANGER_PRESETS",
    "SUPERLOVA_PRESETS",
    "SUPER_GEMEIN_PRESETS",
    "UNFASSBAR_MODES",
    "UNFASSBAR_PRESETS",
    "YR1998_PRESETS",
    "ChordRunSynth",
    "Dr34mlessSynth",
    "FikhStSynth",
    "InsertCoinSynth",
    "JdNeinSynth",
    "KirreSynth",
    "MonsunSynth",
    "OaseSynth",
    "OffworldSynth",
    "Problem10Synth",
    "Problem12Synth",
    "SchultzSynth",
    "StrangerSynth",
    "SuperGemeinSynth",
    "SuperlovaSynth",
    "UnfassbarMSynth",
    "Yr1998Synth",
]
