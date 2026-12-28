"""Downspout Physical, Acoustic, Vocal & Drum/Percussion Engines (14 MIT-licensed instruments).

Pure-Python/NumPy/SciPy implementations of the ``danja/downspout`` physical,
water, vocal, and percussion instruments:
1. ``BoreSynth`` — physical lip-reed brass/horn waveguide synth
2. ``BubblesSynth`` — hybrid subtractive + physical water generator (7 modes)
3. ``CanticleSynth`` — choral/formant vocal ensemble synthesizer
4. ``ClatterSynth`` — GM-mapped synthesized percussion & metallic clatter kit
5. ``DownspoutDrumkitSynth`` — multi-voice analog/physical drumkit
6. ``FontanaSynth`` — fountain/water-harp resonant acoustic synth
7. ``MokaSynth`` — modal percussion / marimba / kalimba / metallic bar resonator
8. ``MonochordSynth`` — Pythagorean bowed/plucked single-string resonator
9. ``PlankSynth`` — wooden marimba / slit-drum / plank modal physical model
10. ``QuartetSynth`` — 4-voice chamber string quartet physical model
11. ``SyrinxSynth`` — physical avian syrinx birdsong dual-membrane + tracheal tube
12. ``ThumperSynth`` — sub-bass / seismic kick / membrane thumper synth
13. ``TopsSynth`` — high-frequency hi-hat / shaker / top-loop metallic percussion
14. ``WheelhouseSynth`` — hurdy-gurdy / bowed-wheel drone & chanter physical model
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
    synth_decaying_modal_bank,
    synth_harmonic_series_env_power_from_phase,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.aquanode_physical import (
    _apply_body_resonances,
    _bowed_helmholtz_voice,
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

BUBBLES_MODES: tuple[str, ...] = (
    "stream",
    "river",
    "ocean",
    "bubbles",
    "drips",
    "rain",
    "custom",
)

CANTICLE_VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u")

_VOWEL_FORMANTS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "a": ((730.0, 7.0, 1.0), (1090.0, 9.0, 0.75), (2440.0, 12.0, 0.35)),
    "e": ((530.0, 7.0, 1.0), (1840.0, 10.0, 0.72), (2480.0, 12.0, 0.32)),
    "i": ((270.0, 6.0, 1.0), (2290.0, 11.0, 0.7), (3010.0, 13.0, 0.3)),
    "o": ((570.0, 7.0, 1.0), (840.0, 8.5, 0.75), (2410.0, 12.0, 0.25)),
    "u": ((300.0, 6.5, 1.0), (870.0, 9.0, 0.68), (2240.0, 12.0, 0.22)),
}


class _DownspoutBaseSynth(_AquanodeBaseSynth):
    """Shared base class for Downspout pure-Python instruments."""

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

    def _finalize(
        self,
        out: np.ndarray,
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        total_samples: int,
    ) -> AudioBuffer:
        if out.shape[1] > 0:
            from scipy.signal import butter, sosfilt

            sos_dc = butter(
                1, 20.0 / (0.5 * float(SAMPLE_RATE)), btype="high", output="sos"
            )
            out = np.asarray(
                sosfilt(sos_dc, out.astype(np.float64), axis=-1), dtype=np.float32
            )
        buf = super()._finalize(out, cc_events, tl, total_samples)
        if buf.num_samples >= 64:
            tail_peak = float(np.max(np.abs(buf.data[:, -64:])))
            if tail_peak > 1e-3:
                from vibewhl.core.dsp import apply_tail_fade_out

                buf = AudioBuffer(
                    apply_tail_fade_out(buf.data, fade_ms=12.0, sample_rate=SAMPLE_RATE)
                )
        return buf


def _mix_mono(out: np.ndarray, s0: int, voice: np.ndarray, *, pan: float = 0.0) -> None:
    _mix_voice(out, voice, s0, pan=pan)


def _modal_strike(
    freq_hz: float,
    n_samples: int,
    ratios: Sequence[float],
    decays_s: Sequence[float],
    amps: Sequence[float],
    *,
    strike_noise: float = 0.25,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a damped modal resonator bar/plate/membrane strike."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    nyq = SAMPLE_RATE * 0.44
    m_freqs: list[float] = []
    m_amps: list[float] = []
    m_decays: list[float] = []
    for r, d_s, a in zip(ratios, decays_s, amps, strict=True):
        f = freq_hz * r
        if f >= nyq or f <= 15.0:
            continue
        m_freqs.append(f)
        m_amps.append(float(a))
        m_decays.append(max(0.005, float(d_s)))
    if m_freqs:
        out = synth_decaying_modal_bank(
            n_samples,
            np.array(m_freqs, dtype=np.float64),
            np.array(m_amps, dtype=np.float64),
            np.array(m_decays, dtype=np.float64),
            np.zeros(len(m_freqs), dtype=np.float64),
        )
    else:
        out = np.zeros(n_samples, dtype=np.float32)
    if strike_noise > 1e-4:
        n_click = min(n_samples, max(1, round(0.080 * SAMPLE_RATE)))
        t_c = np.arange(n_click, dtype=np.float32) * np.float32(1.0 / SAMPLE_RATE)
        click_env = np.exp(t_c * np.float32(-1.0 / 0.004))
        noise = (
            rng.standard_normal(n_click).astype(np.float32)
            * click_env
            * np.float32(strike_noise)
        )
        out[:n_click] += _sosfilt(
            _biquad_bandpass_sos(min(6000.0, freq_hz * 3.0), 1.2), noise, axis=0
        ).astype(np.float32, copy=False)
    return out


# ------------------------------------------------------------------ 1. BoreSynth


class BoreSynth(_DownspoutBaseSynth):
    """Physical lip-reed brass / horn waveguide synthesizer."""

    def __init__(
        self,
        *,
        lip_tension: float = 0.55,
        breath_pressure: float = 0.75,
        bell_flare: float = 0.6,
        vibrato_hz: float = 5.0,
        attack_s: float = 0.045,
        release_s: float = 0.22,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.lip_tension: float = float(np.clip(lip_tension, 0.1, 1.0))
        self.breath_pressure: float = float(np.clip(breath_pressure, 0.1, 1.0))
        self.bell_flare: float = float(np.clip(bell_flare, 0.1, 1.0))
        self.vibrato_hz: float = float(np.clip(vibrato_hz, 0.5, 10.0))
        self.attack_s: float = max(0.005, float(attack_s))
        self.release_s: float = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "lip_tension": ParameterSpec("lip_tension", self.lip_tension, 0.1, 1.0),
            "breath_pressure": ParameterSpec(
                "breath_pressure", self.breath_pressure, 0.1, 1.0
            ),
            "bell_flare": ParameterSpec("bell_flare", self.bell_flare, 0.1, 1.0),
            "vibrato_hz": ParameterSpec(
                "vibrato_hz", self.vibrato_hz, 0.5, 10.0, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.005, 1.5, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.01, 3.0, unit="s"
            ),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=self.release_s,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        slope = 1.65 - 0.85 * self.breath_pressure * self.bell_flare
        all_h_weights = 1.0 / np.power(np.arange(1, 15, dtype=np.float64), slope)
        drive = np.float32(1.2 + 2.0 * self.lip_tension * self.breath_pressure)
        for idx, (s0, n_s, gate_s, f_hz, vel, pan, _mp) in enumerate(spans):
            t32 = np.arange(n_s, dtype=np.float32) * np.float32(1.0 / SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.12, 0.86, self.release_s).astype(
                np.float32, copy=False
            )
            vib = np.float32(1.0) + np.float32(0.004) * np.sin(
                t32 * np.float32(2.0 * np.pi * self.vibrato_hz)
            ) * np.minimum(np.float32(1.0), t32 * np.float32(4.0))
            ph = (2.0 * np.pi * f_hz / float(SAMPLE_RATE)) * np.cumsum(
                vib.astype(np.float64)
            )
            n_h = max(2, min(14, int((SAMPLE_RATE * 0.42) / max(20.0, f_hz))))
            brassy = synth_harmonic_series_env_power_from_phase(
                ph + 0.1,
                env,
                all_h_weights[:n_h],
                base_exp=0.7,
                step_exp=0.22,
            )
            voice = (
                oversampled_saturate(
                    brassy * drive,
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float32, copy=False)
                * env
            )
            breath = _sosfilt(
                _biquad_bandpass_sos(min(3200.0, f_hz * 3.5), 1.4),
                rng.standard_normal(n_s).astype(np.float32),
                axis=0,
            ).astype(np.float32, copy=False) * (
                np.float32(0.04 * self.breath_pressure)
                * np.exp(t32 * np.float32(-1.0 / 0.06))
            )
            _mix_mono(
                out,
                s0,
                (voice + breath) * np.float32(vel * 0.55 * self.gain),
                pan=pan + ((idx % 2) - 0.5) * 0.08,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 2. BubblesSynth


class BubblesSynth(_DownspoutBaseSynth):
    """Stereo hybrid subtractive + physical water generator (7 modes, Minnaert bubbles + drips + 4 modal bodies)."""

    def __init__(
        self,
        *,
        mode: str = "stream",
        bubble_rate: float = 18.0,
        drip_rate: float = 5.0,
        flow_level: float = 0.5,
        body_resonance: float = 0.45,
        stereo_width: float = 0.85,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        m = str(mode).strip().lower()
        if m not in BUBBLES_MODES:
            raise ParameterValidationError(
                f"BubblesSynth mode must be one of {BUBBLES_MODES}, got {mode!r}"
            )
        self.mode: str = m
        self.bubble_rate: float = float(np.clip(bubble_rate, 0.5, 80.0))
        self.drip_rate: float = float(np.clip(drip_rate, 0.0, 40.0))
        self.flow_level: float = float(np.clip(flow_level, 0.0, 1.0))
        self.body_resonance: float = float(np.clip(body_resonance, 0.0, 1.0))
        self.stereo_width: float = float(np.clip(stereo_width, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bubble_rate": ParameterSpec(
                "bubble_rate", self.bubble_rate, 0.5, 80.0, unit="Hz"
            ),
            "drip_rate": ParameterSpec(
                "drip_rate", self.drip_rate, 0.0, 40.0, unit="Hz"
            ),
            "flow_level": ParameterSpec("flow_level", self.flow_level, 0.0, 1.0),
            "body_resonance": ParameterSpec(
                "body_resonance", self.body_resonance, 0.0, 1.0
            ),
            "stereo_width": ParameterSpec("stereo_width", self.stereo_width, 0.0, 1.0),
        }

    def _mode_params(self) -> tuple[float, float, float, float, float]:
        presets: dict[str, tuple[float, float, float, float, float]] = {
            "stream": (18.0, 4.0, 0.55, 1600.0, 0.35),
            "river": (28.0, 2.0, 0.82, 950.0, 0.22),
            "ocean": (8.0, 1.0, 0.95, 650.0, 0.14),
            "bubbles": (34.0, 3.0, 0.22, 1200.0, 0.4),
            "drips": (4.0, 14.0, 0.12, 2200.0, 0.1),
            "rain": (12.0, 32.0, 0.62, 3400.0, 0.25),
            "custom": (
                self.bubble_rate,
                self.drip_rate,
                self.flow_level,
                1500.0,
                0.3,
            ),
        }
        b_rate, d_rate, f_lvl, f_fc, wave_hz = presets[self.mode]
        if self.mode != "custom":
            b_rate = float(np.clip(b_rate * (self.bubble_rate / 18.0), 0.5, 80.0))
            d_rate = float(np.clip(d_rate * (self.drip_rate / 5.0), 0.0, 40.0))
            f_lvl = float(np.clip(f_lvl * (self.flow_level / 0.5), 0.0, 1.0))
        return (b_rate, d_rate, f_lvl, f_fc, wave_hz)

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
        b_rate, d_rate, f_lvl, f_fc, wave_hz = self._mode_params()
        if not spans and total > 0:
            spans = [(0, total, max(1, total - 1), 261.63, 0.85, 0.0, 60)]

        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            dur_s = n_s / float(SAMPLE_RATE)
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, 0.04, 0.15, 0.9, 0.35).astype(np.float64)
            pitch_ratio = float(np.clip(f_hz / 261.63, 0.35, 3.0))

            flow_l = _sosfilt(
                _biquad_bandpass_sos(f_fc * pitch_ratio, 0.9),
                rng.standard_normal(n_s),
                axis=0,
            )
            flow_r = _sosfilt(
                _biquad_bandpass_sos(f_fc * pitch_ratio * 1.07, 0.9),
                rng.standard_normal(n_s),
                axis=0,
            )
            wave = 0.65 + 0.35 * np.sin(2.0 * np.pi * wave_hz * t)
            bed_l = flow_l * wave * f_lvl * 0.42
            bed_r = flow_r * wave * f_lvl * 0.42

            n_bub = max(2, min(140, round(b_rate * dur_s)))
            for _ in range(n_bub):
                pos = int(rng.integers(0, max(1, n_s - 64)))
                f0 = float(rng.uniform(350.0, 2200.0)) * pitch_ratio
                tau = float(np.clip(0.035 * (600.0 / max(200.0, f0)), 0.008, 0.08))
                blen = min(n_s - pos, max(64, round(tau * 5.0 * SAMPLE_RATE)))
                bt = np.arange(blen, dtype=np.float64) / float(SAMPLE_RATE)
                xi = 0.12 * f0
                ph = 2.0 * np.pi * (f0 * bt + 0.5 * xi * bt * bt)
                bub = np.sin(ph) * np.exp(-bt / tau) * float(rng.uniform(0.18, 0.48))
                bp = float(rng.uniform(-self.stereo_width, self.stereo_width))
                bed_l[pos : pos + blen] += bub * math.cos((bp + 1.0) * 0.25 * math.pi)
                bed_r[pos : pos + blen] += bub * math.sin((bp + 1.0) * 0.25 * math.pi)

            n_drip = min(120, round(d_rate * dur_s))
            for _ in range(n_drip):
                pos = int(rng.integers(0, max(1, n_s - 32)))
                f0 = float(rng.uniform(1200.0, 4200.0)) * pitch_ratio
                dlen = min(n_s - pos, round(0.025 * SAMPLE_RATE))
                dt = np.arange(dlen, dtype=np.float64) / float(SAMPLE_RATE)
                drip = (
                    np.sin(2.0 * np.pi * (f0 * dt + 0.5 * 8000.0 * dt * dt))
                    * np.exp(-dt / 0.0045)
                    * float(rng.uniform(0.15, 0.4))
                )
                bp = float(rng.uniform(-self.stereo_width, self.stereo_width))
                bed_l[pos : pos + dlen] += drip * math.cos((bp + 1.0) * 0.25 * math.pi)
                bed_r[pos : pos + dlen] += drip * math.sin((bp + 1.0) * 0.25 * math.pi)

            modes = (
                (185.0 * pitch_ratio, 4.0, 0.35),
                (410.0 * pitch_ratio, 5.5, 0.30),
                (790.0 * pitch_ratio, 6.5, 0.22),
                (1420.0 * pitch_ratio, 7.5, 0.16),
            )
            if self.body_resonance > 0.01:
                bed_l = _apply_body_resonances(
                    bed_l, modes, wet_mix=self.body_resonance
                )
                bed_r = _apply_body_resonances(
                    bed_r, modes, wet_mix=self.body_resonance
                )

            scale = float(vel) * self.gain * 0.85
            s1 = min(total, s0 + n_s)
            m = s1 - s0
            if m > 0:
                gl = math.cos((pan + 1.0) * 0.25 * math.pi)
                gr = math.sin((pan + 1.0) * 0.25 * math.pi)
                out[0, s0:s1] += (bed_l[:m] * env[:m] * scale * gl).astype(np.float32)
                out[1, s0:s1] += (bed_r[:m] * env[:m] * scale * gr).astype(np.float32)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 3. CanticleSynth


class CanticleSynth(_DownspoutBaseSynth):
    """Choral / formant vocal ensemble synthesizer."""

    def __init__(
        self,
        *,
        vowel: str = "a",
        ensemble_voices: int = 4,
        vibrato_hz: float = 5.4,
        breathiness: float = 0.12,
        attack_s: float = 0.18,
        release_s: float = 0.55,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        v = str(vowel).strip().lower()
        if v not in CANTICLE_VOWELS:
            raise ParameterValidationError(
                f"CanticleSynth vowel must be one of {CANTICLE_VOWELS}, got {vowel!r}"
            )
        self.vowel: str = v
        self.ensemble_voices: int = max(1, min(8, int(ensemble_voices)))
        self.vibrato_hz: float = float(np.clip(vibrato_hz, 1.0, 9.0))
        self.breathiness: float = float(np.clip(breathiness, 0.0, 0.6))
        self.attack_s: float = max(0.01, float(attack_s))
        self.release_s: float = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "ensemble_voices": ParameterSpec(
                "ensemble_voices", float(self.ensemble_voices), 1.0, 8.0
            ),
            "vibrato_hz": ParameterSpec(
                "vibrato_hz", self.vibrato_hz, 1.0, 9.0, unit="Hz"
            ),
            "breathiness": ParameterSpec("breathiness", self.breathiness, 0.0, 0.6),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.01, 2.5, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.02, 4.0, unit="s"
            ),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=self.release_s,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        formants = _VOWEL_FORMANTS[self.vowel]
        from vibewhl.core.dsp import synth_harmonic_series_from_phase

        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.25, 0.85, self.release_s).astype(
                np.float64
            )
            max_h = max(1, min(12, int((SAMPLE_RATE * 0.42) / max(20.0, f_hz))))
            h_weights = np.array(
                [1.0 / float(h) for h in range(1, max_h + 1)], dtype=np.float64
            )
            note_bus = np.zeros((2, n_s), dtype=np.float64)
            voice_scale = vel * (0.45 / math.sqrt(self.ensemble_voices)) * self.gain
            for v_i in range(self.ensemble_voices):
                det = 2.0 ** (float(rng.uniform(-11.0, 11.0)) / 1200.0)
                v_ph = float(rng.uniform(0.0, 2.0 * math.pi))
                vib = 1.0 + 0.008 * np.sin(
                    2.0 * np.pi * (self.vibrato_hz + (v_i - 1.5) * 0.25) * t + v_ph
                )
                ph = 2.0 * np.pi * np.cumsum(f_hz * det * vib) / float(SAMPLE_RATE)
                src = synth_harmonic_series_from_phase(ph, h_weights).astype(np.float64)
                src += rng.standard_normal(n_s) * self.breathiness * 0.35
                v_pan = float(
                    np.clip(
                        pan
                        + (
                            (v_i / max(1, self.ensemble_voices - 1) - 0.5) * 0.7
                            if self.ensemble_voices > 1
                            else 0.0
                        ),
                        -1.0,
                        1.0,
                    )
                )
                angle = (v_pan + 1.0) * 0.25 * math.pi
                note_bus[0] += src * (math.cos(angle) * voice_scale)
                note_bus[1] += src * (math.sin(angle) * voice_scale)
            end = min(out.shape[1], s0 + n_s)
            m_len = end - s0
            if m_len > 0:
                res_l = (
                    _apply_body_resonances(note_bus[0], formants, wet_mix=0.92) * env
                )
                res_r = (
                    _apply_body_resonances(note_bus[1], formants, wet_mix=0.92) * env
                )
                out[0, s0:end] += res_l[:m_len].astype(np.float32)
                out[1, s0:end] += res_r[:m_len].astype(np.float32)
        out = _apply_stereo_chorus(out, rate_hz=0.45, mix=0.28)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 4. ClatterSynth


class ClatterSynth(_DownspoutBaseSynth):
    """GM-mapped synthesized percussion & metallic clatter kit."""

    def __init__(
        self,
        *,
        metallic: float = 0.65,
        decay_scale: float = 1.0,
        tone: float = 0.55,
        gain: float = 0.88,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.metallic: float = float(np.clip(metallic, 0.0, 1.0))
        self.decay_scale: float = float(np.clip(decay_scale, 0.2, 3.0))
        self.tone: float = float(np.clip(tone, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "metallic": ParameterSpec("metallic", self.metallic, 0.0, 1.0),
            "decay_scale": ParameterSpec("decay_scale", self.decay_scale, 0.2, 3.0),
            "tone": ParameterSpec("tone", self.tone, 0.0, 1.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=0.35 * self.decay_scale,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for idx, (s0, n_s, _g, f_hz, vel, pan, _mp) in enumerate(spans):
            inharm = 1.0 + 0.85 * self.metallic
            ratios = (
                1.0,
                1.47 * inharm,
                2.09 * inharm,
                2.56 * inharm,
                3.14 * inharm,
                4.16 * inharm,
            )
            base_d = 0.18 * self.decay_scale
            decays = tuple(base_d / (1.0 + 0.55 * i) for i in range(len(ratios)))
            amps = tuple(
                (0.85**i) * (0.5 + 0.5 * self.tone) for i in range(len(ratios))
            )
            base_f = float(np.clip(f_hz * 1.4, 90.0, 2600.0))
            sig = _modal_strike(
                base_f, n_s, ratios, decays, amps, strike_noise=0.45, rng=rng
            )
            _mix_mono(
                out,
                s0,
                sig * vel * 0.42 * self.gain,
                pan=pan + (((idx % 5) - 2) * 0.14),
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 5. DownspoutDrumkitSynth


class DownspoutDrumkitSynth(_DownspoutBaseSynth):
    """Multi-voice analog / physical drumkit mapped across standard GM drum notes."""

    def render_capabilities(self) -> dict[str, bool]:
        return {
            "cc_events": True,
            "pitch_bends": False,
            "param_automation": True,
            "tuning": False,
        }

    def __init__(
        self,
        *,
        punch: float = 0.7,
        snare_snap: float = 0.65,
        hat_brightness: float = 0.7,
        decay_scale: float = 1.0,
        gain: float = 0.9,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.punch: float = float(np.clip(punch, 0.0, 1.0))
        self.snare_snap: float = float(np.clip(snare_snap, 0.0, 1.0))
        self.hat_brightness: float = float(np.clip(hat_brightness, 0.1, 1.0))
        self.decay_scale: float = float(np.clip(decay_scale, 0.3, 2.5))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "punch": ParameterSpec("punch", self.punch, 0.0, 1.0),
            "snare_snap": ParameterSpec("snare_snap", self.snare_snap, 0.0, 1.0),
            "hat_brightness": ParameterSpec(
                "hat_brightness", self.hat_brightness, 0.1, 1.0
            ),
            "decay_scale": ParameterSpec("decay_scale", self.decay_scale, 0.3, 2.5),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=0.3 * self.decay_scale,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _g, f_hz, vel, pan, midi_p in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            if midi_p in (35, 36):
                f_inst = 48.0 + (120.0 + 140.0 * self.punch) * np.exp(-t / 0.022)
                ph = 2.0 * np.pi * np.cumsum(f_inst) / float(SAMPLE_RATE)
                drv_k = 1.2 + 1.5 * self.punch
                sig = oversampled_saturate(
                    np.sin(ph) * drv_k,
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64) * np.exp(-t / (0.22 * self.decay_scale))
            elif midi_p in (38, 39, 40):
                body = (
                    np.sin(2.0 * np.pi * 185.0 * t) * 0.65
                    + np.sin(2.0 * np.pi * 330.0 * t) * 0.35
                ) * np.exp(-t / (0.11 * self.decay_scale))
                wires = (
                    _sosfilt(
                        _biquad_bandpass_sos(2800.0, 0.9),
                        rng.standard_normal(n_s),
                        axis=0,
                    )
                    * np.exp(-t / (0.15 * self.decay_scale))
                    * (0.65 + 0.6 * self.snare_snap)
                )
                sig = body + wires
            elif midi_p in (42, 44, 46, 49, 51):
                tau = (0.32 if midi_p in (46, 49, 51) else 0.055) * self.decay_scale
                noise = _sosfilt(
                    _biquad_bandpass_sos(5500.0 + 3500.0 * self.hat_brightness, 1.1),
                    rng.standard_normal(n_s),
                    axis=0,
                )
                metal = polyblep_square_bank_os(
                    (310.0, 465.0, 622.0, 811.0, 1043.0),
                    n_s,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                ).astype(np.float64)
                metal *= 0.08
                sig = (noise + metal) * np.exp(-t / tau)
            else:
                f0 = float(np.clip(f_hz, 70.0, 520.0))
                f_inst = f0 * (1.0 + 0.65 * np.exp(-t / 0.03))
                ph = 2.0 * np.pi * np.cumsum(f_inst) / float(SAMPLE_RATE)
                sig = np.sin(ph) * np.exp(-t / (0.24 * self.decay_scale))
            sig = apply_onset_micro_ramp(
                sig, ramp_ms=0.8, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            _mix_mono(out, s0, sig * vel * 0.65 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 6. FontanaSynth


class FontanaSynth(_DownspoutBaseSynth):
    """Fountain / water-harp resonant acoustic synthesizer."""

    def __init__(
        self,
        *,
        shimmer: float = 0.55,
        droplet_density: float = 0.45,
        decay_s: float = 1.4,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.shimmer: float = float(np.clip(shimmer, 0.0, 1.0))
        self.droplet_density: float = float(np.clip(droplet_density, 0.0, 1.0))
        self.decay_s: float = float(np.clip(decay_s, 0.15, 5.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "shimmer": ParameterSpec("shimmer", self.shimmer, 0.0, 1.0),
            "droplet_density": ParameterSpec(
                "droplet_density", self.droplet_density, 0.0, 1.0
            ),
            "decay_s": ParameterSpec("decay_s", self.decay_s, 0.15, 5.0, unit="s"),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=min(6.0, 6.91 * self.decay_s),
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _g, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float32) / np.float32(SAMPLE_RATE)
            bend = np.float32(1.0) + np.float32(0.012 * self.shimmer) * np.sin(
                np.float32(2.0 * np.pi * 3.8) * t
            ) * np.exp(t * np.float32(-1.0 / 0.8))
            ph = (
                2.0
                * np.pi
                * np.cumsum(f_hz * bend.astype(np.float64))
                / float(SAMPLE_RATE)
            ).astype(np.float32)
            inv_dec = np.float32(-1.0 / self.decay_s)
            sig = (
                np.sin(ph) * np.exp(t * inv_dec)
                + np.float32(0.45)
                * np.sin(np.float32(2.0) * ph)
                * np.exp(t * (inv_dec / np.float32(0.65)))
                + np.float32(0.25 * self.shimmer)
                * np.sin(np.float32(3.01) * ph)
                * np.exp(t * (inv_dec / np.float32(0.4)))
            )
            pluck = _karplus_strong_pluck(
                f_hz * 2.0, n_s, damping=0.992, brightness=0.8, rng=rng
            ).astype(np.float32)
            sig += (
                pluck
                * np.float32(0.28 * self.droplet_density)
                * np.exp(t * np.float32(-1.0 / 0.35))
            )
            _mix_mono(out, s0, sig * np.float32(vel * 0.55 * self.gain), pan=pan)
        out = _apply_stereo_chorus(out, rate_hz=0.55, mix=0.35)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 7. MokaSynth


class MokaSynth(_DownspoutBaseSynth):
    """Modal percussion / marimba / kalimba / metallic bar resonator synthesizer."""

    def __init__(
        self,
        *,
        material: float = 0.4,
        mallet_hardness: float = 0.6,
        decay_s: float = 0.75,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.material: float = float(np.clip(material, 0.0, 1.0))
        self.mallet_hardness: float = float(np.clip(mallet_hardness, 0.0, 1.0))
        self.decay_s: float = float(np.clip(decay_s, 0.08, 4.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "material": ParameterSpec("material", self.material, 0.0, 1.0),
            "mallet_hardness": ParameterSpec(
                "mallet_hardness", self.mallet_hardness, 0.0, 1.0
            ),
            "decay_s": ParameterSpec("decay_s", self.decay_s, 0.08, 4.0, unit="s"),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=min(6.0, 6.91 * self.decay_s),
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _g, f_hz, vel, pan, _mp in spans:
            m = self.material
            ratios = (
                1.0,
                (1.0 - m) * 4.0 + m * 2.76,
                (1.0 - m) * 10.0 + m * 5.40,
                (1.0 - m) * 16.0 + m * 8.93,
            )
            decays = (
                self.decay_s,
                self.decay_s * (0.35 + 0.45 * m),
                self.decay_s * (0.18 + 0.35 * m),
                self.decay_s * (0.10 + 0.25 * m),
            )
            amps = (
                1.0,
                0.42 * self.mallet_hardness + 0.15,
                0.25 * self.mallet_hardness,
                0.12 * self.mallet_hardness,
            )
            sig = _modal_strike(
                f_hz,
                n_s,
                ratios,
                decays,
                amps,
                strike_noise=0.18 + 0.35 * self.mallet_hardness,
                rng=rng,
            )
            _mix_mono(out, s0, sig * vel * 0.58 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 8. MonochordSynth


class MonochordSynth(_DownspoutBaseSynth):
    """Pythagorean bowed/plucked single-string resonator with harmonic nodes."""

    def __init__(
        self,
        *,
        node_position: float = 0.5,
        bow_mix: float = 0.4,
        damping: float = 0.996,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.node_position: float = float(np.clip(node_position, 0.08, 0.5))
        self.bow_mix: float = float(np.clip(bow_mix, 0.0, 1.0))
        self.damping: float = float(np.clip(damping, 0.92, 0.999))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "node_position": ParameterSpec(
                "node_position", self.node_position, 0.08, 0.5
            ),
            "bow_mix": ParameterSpec("bow_mix", self.bow_mix, 0.0, 1.0),
            "damping": ParameterSpec("damping", self.damping, 0.92, 0.999),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            pluck = _karplus_strong_pluck(
                f_hz,
                n_s,
                damping=self.damping,
                brightness=0.75,
                pick_pos=self.node_position,
                rng=rng,
            )
            bowed = _bowed_helmholtz_voice(
                f_hz,
                n_s,
                gate_s,
                bow_force=0.6,
                bow_pos=self.node_position,
                vibrato_cents=6.0,
                rng=rng,
            )
            sig = (1.0 - self.bow_mix) * pluck + self.bow_mix * bowed
            sig = _apply_body_resonances(
                sig,
                ((140.0, 3.5, 0.35), (320.0, 4.5, 0.28), (680.0, 5.0, 0.18)),
                wet_mix=0.4,
            )
            _mix_mono(out, s0, sig * vel * 0.65 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 9. PlankSynth


class PlankSynth(_DownspoutBaseSynth):
    """Wooden marimba / slit-drum / plank modal physical model."""

    def __init__(
        self,
        *,
        wood_density: float = 0.55,
        slit_resonance: float = 0.5,
        decay_s: float = 0.45,
        gain: float = 0.88,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.wood_density: float = float(np.clip(wood_density, 0.1, 1.0))
        self.slit_resonance: float = float(np.clip(slit_resonance, 0.0, 1.0))
        self.decay_s: float = float(np.clip(decay_s, 0.06, 2.5))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wood_density": ParameterSpec("wood_density", self.wood_density, 0.1, 1.0),
            "slit_resonance": ParameterSpec(
                "slit_resonance", self.slit_resonance, 0.0, 1.0
            ),
            "decay_s": ParameterSpec("decay_s", self.decay_s, 0.06, 2.5, unit="s"),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=min(6.0, 6.91 * self.decay_s),
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _g, f_hz, vel, pan, _mp in spans:
            ratios = (1.0, 2.756, 5.404, 8.933)
            decays = (
                self.decay_s,
                self.decay_s * 0.42 * self.wood_density,
                self.decay_s * 0.22 * self.wood_density,
                self.decay_s * 0.12 * self.wood_density,
            )
            amps = (1.0, 0.35 + 0.25 * self.slit_resonance, 0.22, 0.1)
            sig = _modal_strike(
                f_hz, n_s, ratios, decays, amps, strike_noise=0.35, rng=rng
            )
            if self.slit_resonance > 0.05:
                sig = _apply_body_resonances(
                    sig,
                    ((f_hz * 0.5, 4.0, 0.3), (f_hz * 1.5, 5.0, 0.2)),
                    wet_mix=self.slit_resonance * 0.5,
                )
            _mix_mono(out, s0, sig * vel * 0.62 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 10. QuartetSynth


class QuartetSynth(_DownspoutBaseSynth):
    """4-voice chamber string quartet physical model (Violin I, Violin II, Viola, Cello)."""

    def __init__(
        self,
        *,
        bow_force: float = 0.62,
        vibrato_cents: float = 14.0,
        room_width: float = 0.75,
        attack_s: float = 0.12,
        release_s: float = 0.45,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.bow_force: float = float(np.clip(bow_force, 0.1, 1.0))
        self.vibrato_cents: float = float(np.clip(vibrato_cents, 0.0, 40.0))
        self.room_width: float = float(np.clip(room_width, 0.0, 1.0))
        self.attack_s: float = max(0.01, float(attack_s))
        self.release_s: float = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bow_force": ParameterSpec("bow_force", self.bow_force, 0.1, 1.0),
            "vibrato_cents": ParameterSpec(
                "vibrato_cents", self.vibrato_cents, 0.0, 40.0, unit="cents"
            ),
            "room_width": ParameterSpec("room_width", self.room_width, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.01, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.02, 3.0, unit="s"
            ),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=self.release_s,
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        chairs = (
            (-0.65, 280.0, 520.0, 5.6),
            (-0.22, 265.0, 490.0, 5.2),
            (0.25, 210.0, 420.0, 4.9),
            (0.65, 130.0, 290.0, 4.5),
        )
        for idx, (s0, n_s, gate_s, f_hz, vel, pan, _mp) in enumerate(spans):
            chair_pan, m1, m2, vib_hz = chairs[idx % 4]
            sig = _bowed_helmholtz_voice(
                f_hz,
                n_s,
                gate_s,
                bow_force=self.bow_force,
                bow_pos=0.13 + 0.02 * (idx % 4),
                vibrato_hz=vib_hz,
                vibrato_cents=self.vibrato_cents,
                attack_s=self.attack_s,
                release_s=self.release_s,
                rng=rng,
            )
            sig = _apply_body_resonances(
                sig, ((m1, 4.2, 0.38), (m2, 5.0, 0.30)), wet_mix=0.48
            )
            _mix_mono(
                out,
                s0,
                sig * vel * 0.58 * self.gain,
                pan=float(np.clip(pan + chair_pan * self.room_width, -1.0, 1.0)),
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 11. SyrinxSynth


class SyrinxSynth(_DownspoutBaseSynth):
    """Physical avian syrinx birdsong dual-membrane + tracheal tube synthesizer."""

    def __init__(
        self,
        *,
        chirp_depth: float = 0.55,
        trill_hz: float = 18.0,
        trachea_hz: float = 2800.0,
        membrane_ratio: float = 1.015,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.chirp_depth: float = float(np.clip(chirp_depth, 0.0, 1.0))
        self.trill_hz: float = float(np.clip(trill_hz, 2.0, 60.0))
        self.trachea_hz: float = float(np.clip(trachea_hz, 600.0, 7500.0))
        self.membrane_ratio: float = float(np.clip(membrane_ratio, 0.5, 2.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "chirp_depth": ParameterSpec("chirp_depth", self.chirp_depth, 0.0, 1.0),
            "trill_hz": ParameterSpec("trill_hz", self.trill_hz, 2.0, 60.0, unit="Hz"),
            "trachea_hz": ParameterSpec(
                "trachea_hz", self.trachea_hz, 600.0, 7500.0, unit="Hz"
            ),
            "membrane_ratio": ParameterSpec(
                "membrane_ratio", self.membrane_ratio, 0.5, 2.0
            ),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=0.12,
            cc_events=cc_events,
            tuning=tuning,
        )
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, 0.012, 0.08, 0.78, 0.12).astype(np.float64)
            f_base = max(400.0, min(6500.0, f_hz * 4.0))
            glide = (
                1.0
                + 0.35 * self.chirp_depth * np.sin(2.0 * np.pi * self.trill_hz * t)
                + 0.45 * self.chirp_depth * np.exp(-t / 0.04)
            )
            ph1 = 2.0 * np.pi * np.cumsum(f_base * glide) / float(SAMPLE_RATE)
            ph2 = (
                2.0
                * np.pi
                * np.cumsum(f_base * self.membrane_ratio * glide)
                / float(SAMPLE_RATE)
            )
            sig = np.sin(ph1 + 0.45 * np.sin(ph2)) + 0.5 * np.sin(ph2)
            sig = _sosfilt(_biquad_bandpass_sos(self.trachea_hz, 2.2), sig, axis=0)
            _mix_mono(out, s0, sig * env * vel * 0.65 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 12. ThumperSynth


class ThumperSynth(_DownspoutBaseSynth):
    """Sub-bass / seismic kick / membrane thumper synthesizer."""

    def __init__(
        self,
        *,
        sub_hz: float = 48.0,
        pitch_drop: float = 2.8,
        drop_time_s: float = 0.04,
        decay_s: float = 0.42,
        drive: float = 0.35,
        gain: float = 0.9,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.sub_hz: float = float(np.clip(sub_hz, 24.0, 120.0))
        self.pitch_drop: float = float(np.clip(pitch_drop, 0.0, 8.0))
        self.drop_time_s: float = float(np.clip(drop_time_s, 0.005, 0.25))
        self.decay_s: float = float(np.clip(decay_s, 0.05, 2.5))
        self.drive: float = float(np.clip(drive, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "sub_hz": ParameterSpec("sub_hz", self.sub_hz, 24.0, 120.0, unit="Hz"),
            "pitch_drop": ParameterSpec("pitch_drop", self.pitch_drop, 0.0, 8.0),
            "drop_time_s": ParameterSpec(
                "drop_time_s", self.drop_time_s, 0.005, 0.25, unit="s"
            ),
            "decay_s": ParameterSpec("decay_s", self.decay_s, 0.05, 2.5, unit="s"),
            "drive": ParameterSpec("drive", self.drive, 0.0, 1.0),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=min(6.0, 6.91 * self.decay_s),
            cc_events=cc_events,
            tuning=tuning,
        )
        for s0, n_s, _g, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            base_f = min(self.sub_hz * 2.0, max(26.0, f_hz * 0.5))
            f_inst = base_f * (1.0 + self.pitch_drop * np.exp(-t / self.drop_time_s))
            ph = 2.0 * np.pi * np.cumsum(f_inst) / float(SAMPLE_RATE)
            sig = np.sin(ph) * np.exp(-t / self.decay_s)
            if self.drive > 0.01:
                g = 1.0 + 3.5 * self.drive
                sig = oversampled_saturate(
                    sig * g,
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64) / math.tanh(g)
            sig = apply_onset_micro_ramp(
                sig, ramp_ms=0.8, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            _mix_mono(out, s0, sig * vel * 0.82 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 13. TopsSynth


class TopsSynth(_DownspoutBaseSynth):
    """High-frequency hi-hat / shaker / top-loop metallic percussion synthesizer."""

    def __init__(
        self,
        *,
        brightness: float = 0.72,
        shaker_mix: float = 0.4,
        decay_s: float = 0.085,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.brightness: float = float(np.clip(brightness, 0.1, 1.0))
        self.shaker_mix: float = float(np.clip(shaker_mix, 0.0, 1.0))
        self.decay_s: float = float(np.clip(decay_s, 0.015, 0.8))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "brightness": ParameterSpec("brightness", self.brightness, 0.1, 1.0),
            "shaker_mix": ParameterSpec("shaker_mix", self.shaker_mix, 0.0, 1.0),
            "decay_s": ParameterSpec("decay_s", self.decay_s, 0.015, 0.8, unit="s"),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
            release_s=min(6.0, 6.91 * self.decay_s),
            cc_events=cc_events,
            tuning=tuning,
        )
        rng = np.random.default_rng(self.seed)
        for s0, n_s, _g, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            fc = float(np.clip(4200.0 + 6200.0 * self.brightness, 3000.0, 13000.0))
            noise = _sosfilt(
                _biquad_bandpass_sos(fc, 1.2), rng.standard_normal(n_s), axis=0
            )
            scale = float(np.clip(f_hz / 261.63, 0.5, 2.5))
            metal = polyblep_square_bank_os(
                [f * scale for f in (296.0, 412.0, 563.0, 741.0, 968.0, 1291.0)],
                n_s,
                oversample=4,
                sample_rate=SAMPLE_RATE,
            ).astype(np.float64)
            metal /= 6.0
            metal = _sosfilt(_biquad_bandpass_sos(fc * 0.9, 1.5), metal, axis=0)
            hat_env = np.exp(-t / self.decay_s)
            shaker_env = (t / max(0.008, self.decay_s * 0.35)) * np.exp(
                1.0 - t / max(0.008, self.decay_s * 0.35)
            )
            sig = (1.0 - self.shaker_mix) * (metal * 0.55 + noise * 0.45) * hat_env + (
                self.shaker_mix * noise * np.clip(shaker_env, 0.0, 1.5)
            )
            sig = apply_onset_micro_ramp(
                sig, ramp_ms=0.8, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            _mix_mono(out, s0, sig * vel * 0.65 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 14. WheelhouseSynth


class WheelhouseSynth(_DownspoutBaseSynth):
    """Hurdy-gurdy / bowed-wheel drone & chanter physical model."""

    def __init__(
        self,
        *,
        drone_level: float = 0.45,
        trompette_buzz: float = 0.3,
        wheel_rosin: float = 0.5,
        cutoff_hz: float = 3400.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.drone_level: float = float(np.clip(drone_level, 0.0, 1.0))
        self.trompette_buzz: float = float(np.clip(trompette_buzz, 0.0, 1.0))
        self.wheel_rosin: float = float(np.clip(wheel_rosin, 0.0, 1.0))
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 400.0, 12000.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "drone_level": ParameterSpec("drone_level", self.drone_level, 0.0, 1.0),
            "trompette_buzz": ParameterSpec(
                "trompette_buzz", self.trompette_buzz, 0.0, 1.0
            ),
            "wheel_rosin": ParameterSpec("wheel_rosin", self.wheel_rosin, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 400.0, 12000.0, unit="Hz"
            ),
        }

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            chanter = _bowed_helmholtz_voice(
                f_hz,
                n_s,
                gate_s,
                bow_force=0.5 + 0.4 * self.wheel_rosin,
                bow_pos=0.16,
                vibrato_hz=4.5,
                vibrato_cents=8.0,
                attack_s=0.05,
                release_s=0.35,
                rng=rng,
            )
            drone = _bowed_helmholtz_voice(
                f_hz * 0.5,
                n_s,
                gate_s,
                bow_force=0.45,
                bow_pos=0.22,
                vibrato_cents=2.0,
                attack_s=0.08,
                release_s=0.4,
                rng=rng,
            )
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            buzz_raw = oversampled_saturate(
                np.sin(2.0 * np.pi * (f_hz * 1.5) * t),
                lambda s: np.tanh(s * np.float32(4.5)),
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            buzz = (
                buzz_raw
                * (0.5 + 0.5 * np.sin(2.0 * np.pi * 6.0 * t))
                * self.trompette_buzz
                * 0.25
                * _adsr(n_s, gate_s, 0.03, 0.1, 0.7, 0.2).astype(np.float64)
            )
            sig = chanter + self.drone_level * 0.55 * drone + buzz
            _mix_mono(out, s0, sig * vel * 0.52 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


__all__ = [
    "BUBBLES_MODES",
    "CANTICLE_VOWELS",
    "BoreSynth",
    "BubblesSynth",
    "CanticleSynth",
    "ClatterSynth",
    "DownspoutDrumkitSynth",
    "FontanaSynth",
    "MokaSynth",
    "MonochordSynth",
    "PlankSynth",
    "QuartetSynth",
    "SyrinxSynth",
    "ThumperSynth",
    "TopsSynth",
    "WheelhouseSynth",
]
