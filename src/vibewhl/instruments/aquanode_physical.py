"""Aquanode Physical Modeling Engines (12 clean-room pure-Python/NumPy/SciPy instruments).

Implements waveguide/Karplus-Strong plucked strings, bowed Helmholtz strings,
single-reed/air-jet winds, jawari sympathetic sitar, 9-drawbar Hammond organ
with Leslie rotary modulation, Rhodes/Wurlitzer tine electric piano, and
coupled multi-string piano models.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import oversampled_saturate
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.aquanode_synths import (
    _adsr,
    _apply_liquid_lowpass,
    _AquanodeBaseSynth,
    _mix_voice,
    _sosfilt,
)
from vibewhl.instruments.aquanode_synths_ext import (
    _biquad_bandpass_sos,
    _render_note_spans,
)
from vibewhl.instruments.protocol import ParameterSpec

# ------------------------------------------------------------------ Shared Physical DSP Helpers


def _karplus_strong_pluck(
    freq_hz: float,
    n_samples: int,
    *,
    damping: float = 0.994,
    brightness: float = 0.7,
    pick_pos: float = 0.25,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fractional-delay Karplus-Strong plucked string waveguide (Layer 1 core.dsp)."""
    from vibewhl.core.dsp import karplus_strong_waveguide

    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    f0 = max(20.0, float(freq_hz))
    period = max(4, round(float(SAMPLE_RATE) / f0))
    exc = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    exc -= float(np.mean(exc))
    pick_delay = max(
        1, min(period - 1, round(period * float(np.clip(pick_pos, 0.05, 0.48))))
    )
    comb = exc.copy()
    comb[pick_delay:] -= 0.75 * exc[:-pick_delay]
    b = float(np.clip(brightness, 0.05, 0.99))
    for _ in range(max(0, round((1.0 - b) * 4))):
        comb = 0.5 * (comb + np.roll(comb, 1))
    out = karplus_strong_waveguide(
        comb,
        f0,
        n_samples=n_samples,
        damping=float(np.clip(damping, 0.90, 0.9995)),
        brightness=b,
        sample_rate=SAMPLE_RATE,
        onset_fade_ms=1.5,
    ).astype(np.float64)
    peak = float(np.max(np.abs(out))) if out.size else 1.0
    return out / max(peak, 1e-6)


def _apply_body_resonances(
    mono: np.ndarray,
    modes: Sequence[tuple[float, float, float]],
    *,
    wet_mix: float = 0.45,
) -> np.ndarray:
    """Apply parallel bandpass body resonances ``(freq_hz, q, gain)`` to mono audio."""
    if mono.size < 16 or wet_mix <= 1e-4:
        return mono
    res = np.zeros_like(mono, dtype=np.float64)
    for f_hz, q, g in modes:
        res += _sosfilt(_biquad_bandpass_sos(f_hz, q), mono, axis=0) * g
    m = float(np.clip(wet_mix, 0.0, 1.0))
    return (1.0 - 0.35 * m) * mono + m * res


def _bowed_helmholtz_voice(
    freq_hz: float,
    n_samples: int,
    gate_samples: int,
    *,
    bow_force: float = 0.65,
    bow_pos: float = 0.14,
    vibrato_hz: float = 5.2,
    vibrato_cents: float = 12.0,
    attack_s: float = 0.08,
    release_s: float = 0.35,
    rng: np.random.Generator,
) -> np.ndarray:
    """Helmholtz stick-slip bowed string synthesis with position-comb & rosin noise."""
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE)
    env = _adsr(n_samples, gate_samples, attack_s, 0.2, 0.88, release_s).astype(
        np.float64
    )
    vib = 1.0 + (vibrato_cents / 1200.0) * 0.6931 * np.sin(
        2.0 * np.pi * vibrato_hz * t
    ) * np.minimum(1.0, t / 0.25)
    phase = 2.0 * np.pi * np.cumsum(freq_hz * vib) / float(SAMPLE_RATE)
    from vibewhl.core.dsp import synth_harmonic_series_from_phase

    # Helmholtz sawtooth harmonics shaped by bow-position comb sin(n * pi * beta)
    beta = float(np.clip(bow_pos, 0.05, 0.45))
    max_h = max(2, min(18, int((SAMPLE_RATE * 0.42) / max(20.0, freq_hz))))
    h_idx = np.arange(1, max_h + 1, dtype=np.float64)
    weights = np.abs(np.sin(h_idx * math.pi * beta)) / (
        h_idx ** (1.35 - 0.5 * bow_force)
    )
    sig = synth_harmonic_series_from_phase(phase, weights).astype(np.float64)
    # Rosin bow friction noise
    rosin = _sosfilt(
        _biquad_bandpass_sos(min(4500.0, freq_hz * 4.5), 1.8),
        rng.standard_normal(n_samples),
        axis=0,
    )
    drv_bow = np.float32(1.0 + 0.8 * bow_force)
    sig = oversampled_saturate(
        sig * 0.9 + rosin * (0.08 * bow_force),
        lambda s: np.tanh(s * drv_bow),
        oversample=4,
        sample_rate=SAMPLE_RATE,
        linear_threshold=0.05,
    ).astype(np.float64)
    return sig * env


# ------------------------------------------------------------------ 1. AcousticGuitarSynth


class AcousticGuitarSynth(_AquanodeBaseSynth):
    """6-string waveguide/Karplus-Strong acoustic guitar with body air/top resonances."""

    def __init__(
        self,
        *,
        brightness: float = 0.72,
        damping: float = 0.995,
        palm_mute: float = 0.0,
        body_mix: float = 0.45,
        strum_ms: float = 14.0,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.brightness = float(np.clip(brightness, 0.1, 0.99))
        self.damping = float(np.clip(damping, 0.92, 0.999))
        self.palm_mute = float(np.clip(palm_mute, 0.0, 1.0))
        self.body_mix = float(np.clip(body_mix, 0.0, 1.0))
        self.strum_ms = float(np.clip(strum_ms, 0.0, 80.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.9

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "brightness": ParameterSpec(
                name="brightness",
                default=float(self.brightness),
                min_value=0.1,
                max_value=0.99,
            ),
            "palm_mute": ParameterSpec(
                name="palm_mute",
                default=float(self.palm_mute),
                min_value=0.0,
                max_value=1.0,
            ),
            "body_mix": ParameterSpec(
                name="body_mix",
                default=float(self.body_mix),
                min_value=0.0,
                max_value=1.0,
            ),
            "strum_ms": ParameterSpec(
                name="strum_ms",
                default=float(self.strum_ms),
                min_value=0.0,
                max_value=80.0,
                unit="ms",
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        # Acoustic guitar Helmholtz air (A0~102 Hz), top plate (T1~215 Hz), upper wood (~420 Hz)
        body_modes = ((102.0, 4.5, 0.9), (215.0, 5.0, 0.85), (420.0, 4.0, 0.5))
        eff_damp = self.damping - 0.065 * self.palm_mute
        eff_bright = self.brightness * (1.0 - 0.55 * self.palm_mute)
        strum_samp = int(self.strum_ms * 0.001 * SAMPLE_RATE)
        for idx, (note, s0, _gate, n_len, freq) in enumerate(
            _render_note_spans(notes, tl, total, self._default_release_s, tuning=tuning)
        ):
            offset = min(total - 1, s0 + (idx % 6) * strum_samp)
            span = min(n_len, total - offset)
            if span <= 8:
                continue
            sig = _karplus_strong_pluck(
                freq,
                span,
                damping=eff_damp,
                brightness=eff_bright,
                pick_pos=0.22,
                rng=rng,
            )
            sig = _apply_body_resonances(sig, body_modes, wet_mix=self.body_mix)
            vel = float(note.velocity) / 127.0
            pan = -0.25 + 0.1 * (idx % 6)
            _mix_voice(
                out,
                (sig * vel * 0.5 * self.output_gain).astype(np.float32),
                offset,
                pan=pan,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 2. ElectricGuitarSynth


class ElectricGuitarSynth(_AquanodeBaseSynth):
    """6-string waveguide electric guitar with magnetic pickup comb filter & amp/cab saturation."""

    def __init__(
        self,
        *,
        pickup_pos: float = 0.18,
        drive: float = 2.8,
        tone_hz: float = 3400.0,
        palm_mute: float = 0.0,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.pickup_pos = float(np.clip(pickup_pos, 0.06, 0.45))
        self.drive = float(np.clip(drive, 0.5, 10.0))
        self.tone_hz = float(np.clip(tone_hz, 600.0, 9000.0))
        self.palm_mute = float(np.clip(palm_mute, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.85

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "pickup_pos": ParameterSpec(
                name="pickup_pos",
                default=float(self.pickup_pos),
                min_value=0.06,
                max_value=0.45,
            ),
            "drive": ParameterSpec(
                name="drive", default=float(self.drive), min_value=0.5, max_value=10.0
            ),
            "tone_hz": ParameterSpec(
                name="tone_hz",
                default=float(self.tone_hz),
                min_value=600.0,
                max_value=9000.0,
                unit="Hz",
            ),
            "palm_mute": ParameterSpec(
                name="palm_mute",
                default=float(self.palm_mute),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        damp = 0.996 - 0.06 * self.palm_mute
        for note, s0, _gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            sig = _karplus_strong_pluck(
                freq,
                n_len,
                damping=damp,
                brightness=0.82,
                pick_pos=self.pickup_pos,
                rng=rng,
            )
            # Magnetic pickup comb filter
            d_samp = max(
                1, round((float(SAMPLE_RATE) / max(30.0, freq)) * self.pickup_pos)
            )
            if d_samp < n_len:
                sig[d_samp:] -= 0.55 * sig[:-d_samp]
            # Tube amp asymmetric clipping (4x oversampled)
            drv_eg = np.float32(self.drive)

            def _amp_fn(s: np.ndarray, d: np.float32 = drv_eg) -> np.ndarray:
                return np.tanh(s * d + np.float32(0.12) * (s * s))

            amp = oversampled_saturate(
                sig,
                _amp_fn,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (amp * vel * 0.32 * self.output_gain).astype(np.float32), s0
            )
        # Speaker cabinet 4-pole rolloff
        out = _apply_liquid_lowpass(out, self.tone_hz, 0.25, poles=4)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 3. CelloSynth


class CelloSynth(_AquanodeBaseSynth):
    """Bowed Helmholtz stick-slip cello with resonant body mode bank & arco/pizzicato modes."""

    def __init__(
        self,
        *,
        articulation: str = "arco",
        bow_force: float = 0.68,
        bow_pos: float = 0.14,
        vibrato_cents: float = 14.0,
        body_mix: float = 0.5,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        art = str(articulation).strip().lower()
        if art not in ("arco", "pizzicato"):
            raise ParameterValidationError(
                f"CelloSynth articulation must be 'arco' or 'pizzicato', got {articulation!r}"
            )
        self.articulation = art
        self.bow_force = float(np.clip(bow_force, 0.1, 1.0))
        self.bow_pos = float(np.clip(bow_pos, 0.05, 0.42))
        self.vibrato_cents = float(np.clip(vibrato_cents, 0.0, 40.0))
        self.body_mix = float(np.clip(body_mix, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.45

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bow_force": ParameterSpec(
                name="bow_force",
                default=float(self.bow_force),
                min_value=0.1,
                max_value=1.0,
            ),
            "bow_pos": ParameterSpec(
                name="bow_pos",
                default=float(self.bow_pos),
                min_value=0.05,
                max_value=0.42,
            ),
            "vibrato_cents": ParameterSpec(
                name="vibrato_cents",
                default=float(self.vibrato_cents),
                min_value=0.0,
                max_value=40.0,
                unit="cents",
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        cello_modes = (
            (65.0, 4.0, 0.8),
            (175.0, 5.0, 0.9),
            (380.0, 4.5, 0.65),
            (720.0, 3.5, 0.4),
        )
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            if self.articulation == "pizzicato":
                sig = _karplus_strong_pluck(
                    freq, n_len, damping=0.992, brightness=0.55, pick_pos=0.3, rng=rng
                )
            else:
                sig = _bowed_helmholtz_voice(
                    freq,
                    n_len,
                    gate,
                    bow_force=self.bow_force,
                    bow_pos=self.bow_pos,
                    vibrato_cents=self.vibrato_cents,
                    rng=rng,
                )
            sig = _apply_body_resonances(sig, cello_modes, wet_mix=self.body_mix)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 4. StringsSectionSynth


class StringsSectionSynth(_AquanodeBaseSynth):
    """8-player stereo string ensemble with micro-detuning, bow pressure, and room width."""

    def __init__(
        self,
        *,
        players: int = 8,
        detune_cents: float = 14.0,
        bow_pressure: float = 0.6,
        room_width: float = 0.85,
        attack_s: float = 0.14,
        release_s: float = 0.55,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.players = max(2, min(12, int(players)))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 40.0))
        self.bow_pressure = float(np.clip(bow_pressure, 0.1, 1.0))
        self.room_width = float(np.clip(room_width, 0.0, 1.0))
        self.attack_s = max(0.01, float(attack_s))
        self.release_s = max(0.02, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "players": ParameterSpec(
                name="players",
                default=float(self.players),
                min_value=2.0,
                max_value=12.0,
            ),
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=40.0,
                unit="cents",
            ),
            "bow_pressure": ParameterSpec(
                name="bow_pressure",
                default=float(self.bow_pressure),
                min_value=0.1,
                max_value=1.0,
            ),
            "room_width": ParameterSpec(
                name="room_width",
                default=float(self.room_width),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        pans = np.linspace(-self.room_width, self.room_width, self.players)
        detunes = np.linspace(-self.detune_cents, self.detune_cents, self.players)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_len, gate, self.attack_s, 0.25, 0.86, self.release_s).astype(
                np.float64
            )
            vel = float(note.velocity) / 127.0
            from vibewhl.core.dsp import synth_harmonic_series_from_phase

            str_weights = np.array(
                [1.0, 0.45, 0.25 * self.bow_pressure, 0.14 * self.bow_pressure],
                dtype=np.float64,
            )
            stereo = np.zeros((2, n_len), dtype=np.float64)
            for p_idx in range(self.players):
                f = freq * (2.0 ** (detunes[p_idx] / 1200.0))
                vib_rate = 4.6 + 0.35 * p_idx
                ph = 2.0 * np.pi * f * t + 0.008 * np.sin(
                    2.0 * np.pi * vib_rate * t + p_idx
                )
                s = synth_harmonic_series_from_phase(ph, str_weights).astype(np.float64)
                pan = float(pans[p_idx])
                stereo[0] += s * math.cos((pan + 1.0) * 0.25 * math.pi)
                stereo[1] += s * math.sin((pan + 1.0) * 0.25 * math.pi)
            _mix_voice(
                out,
                (
                    stereo
                    / math.sqrt(self.players)
                    * env[np.newaxis, :]
                    * (vel * 0.32 * self.output_gain)
                ).astype(np.float32),
                s0,
            )
        out = _apply_liquid_lowpass(out, 4600.0, 0.12, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 5. ClarinetSynth


class ClarinetSynth(_AquanodeBaseSynth):
    """Single-reed nonlinear reflection + cylindrical bore waveguide clarinet."""

    def __init__(
        self,
        *,
        reed_stiffness: float = 0.65,
        breath_noise: float = 0.12,
        vibrato_cents: float = 10.0,
        attack_s: float = 0.035,
        release_s: float = 0.2,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.reed_stiffness = float(np.clip(reed_stiffness, 0.1, 1.0))
        self.breath_noise = float(np.clip(breath_noise, 0.0, 0.5))
        self.vibrato_cents = float(np.clip(vibrato_cents, 0.0, 35.0))
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.01, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "reed_stiffness": ParameterSpec(
                name="reed_stiffness",
                default=float(self.reed_stiffness),
                min_value=0.1,
                max_value=1.0,
            ),
            "breath_noise": ParameterSpec(
                name="breath_noise",
                default=float(self.breath_noise),
                min_value=0.0,
                max_value=0.5,
            ),
            "vibrato_cents": ParameterSpec(
                name="vibrato_cents",
                default=float(self.vibrato_cents),
                min_value=0.0,
                max_value=35.0,
                unit="cents",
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_len, gate, self.attack_s, 0.12, 0.88, self.release_s).astype(
                np.float64
            )
            vib = 1.0 + (self.vibrato_cents / 1200.0) * 0.6931 * np.sin(
                2.0 * np.pi * 5.0 * t
            )
            ph = 2.0 * np.pi * np.cumsum(freq * vib) / float(SAMPLE_RATE)
            # Cylindrical bore emphasizes odd harmonics (1, 3, 5, 7, 9)
            bore = (
                np.sin(ph)
                + 0.42 * self.reed_stiffness * np.sin(3.0 * ph)
                + 0.22 * self.reed_stiffness * np.sin(5.0 * ph)
                + 0.12 * self.reed_stiffness * np.sin(7.0 * ph)
                + 0.06 * np.sin(2.0 * ph)
            )
            # Single-reed cubic saturation (4x oversampled)
            reed = oversampled_saturate(
                bore * (1.2 + 1.4 * self.reed_stiffness),
                np.tanh,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            if self.breath_noise > 1e-4:
                breath = _sosfilt(
                    _biquad_bandpass_sos(min(3200.0, freq * 3.0), 2.0),
                    rng.standard_normal(n_len),
                    axis=0,
                )
                reed += breath * self.breath_noise * 0.25
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (reed * env * vel * 0.37 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(out, 3600.0, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 6. WindSynth


WIND_MODELS: tuple[str, ...] = ("flute", "pan_flute", "clarinet")


class WindSynth(_AquanodeBaseSynth):
    """Selectable ``flute``, ``pan_flute``, and ``clarinet`` physical wind models."""

    def __init__(
        self,
        *,
        model: str = "flute",
        breath_level: float = 0.18,
        vibrato_cents: float = 12.0,
        attack_s: float = 0.045,
        release_s: float = 0.22,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        m = str(model).strip().lower()
        if m not in WIND_MODELS:
            raise ParameterValidationError(
                f"WindSynth model must be one of {WIND_MODELS}, got {model!r}"
            )
        self.model = m
        self.breath_level = float(np.clip(breath_level, 0.0, 0.6))
        self.vibrato_cents = float(np.clip(vibrato_cents, 0.0, 35.0))
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.01, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "breath_level": ParameterSpec(
                name="breath_level",
                default=float(self.breath_level),
                min_value=0.0,
                max_value=0.6,
            ),
            "vibrato_cents": ParameterSpec(
                name="vibrato_cents",
                default=float(self.vibrato_cents),
                min_value=0.0,
                max_value=35.0,
                unit="cents",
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        if self.model == "clarinet":
            return ClarinetSynth(
                breath_noise=self.breath_level,
                vibrato_cents=self.vibrato_cents,
                attack_s=self.attack_s,
                release_s=self.release_s,
                seed=self.seed,
                output_gain=self.output_gain,
            ).render(
                notes,
                timeline=timeline,
                duration_beats=duration_beats,
                duration_seconds=duration_seconds,
                tail_seconds=tail_seconds,
                cc_events=cc_events,
                pitch_bends=pitch_bends,
            )
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_len, gate, self.attack_s, 0.15, 0.85, self.release_s).astype(
                np.float64
            )
            vib = 1.0 + (self.vibrato_cents / 1200.0) * 0.6931 * np.sin(
                2.0 * np.pi * 5.2 * t
            )
            ph = 2.0 * np.pi * np.cumsum(freq * vib) / float(SAMPLE_RATE)
            if self.model == "pan_flute":
                # Closed-pipe odd harmonics + airy chiff
                tone = np.sin(ph) + 0.18 * np.sin(3.0 * ph) + 0.06 * np.sin(5.0 * ph)
                chiff = np.exp(-t / 0.04) * 1.8 + 0.6
            else:
                # Open-pipe flute with 2nd harmonic jet overblow
                tone = np.sin(ph) + 0.28 * np.sin(2.0 * ph) + 0.09 * np.sin(3.0 * ph)
                chiff = np.exp(-t / 0.025) * 1.4 + 0.4
            jet = _sosfilt(
                _biquad_bandpass_sos(min(4800.0, freq * 2.5), 2.5),
                rng.standard_normal(n_len),
                axis=0,
            )
            sig = tone + jet * (self.breath_level * 0.35) * chiff
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 7. SitarSynth


class SitarSynth(_AquanodeBaseSynth):
    """Jawari curved-bridge buzzing sitar with 11 sympathetic resonant strings."""

    def __init__(
        self,
        *,
        jawari_buzz: float = 0.65,
        sympathetic_mix: float = 0.35,
        damping: float = 0.996,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.jawari_buzz = float(np.clip(jawari_buzz, 0.0, 1.0))
        self.sympathetic_mix = float(np.clip(sympathetic_mix, 0.0, 1.0))
        self.damping = float(np.clip(damping, 0.94, 0.999))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 1.1

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "jawari_buzz": ParameterSpec(
                name="jawari_buzz",
                default=float(self.jawari_buzz),
                min_value=0.0,
                max_value=1.0,
            ),
            "sympathetic_mix": ParameterSpec(
                name="sympathetic_mix",
                default=float(self.sympathetic_mix),
                min_value=0.0,
                max_value=1.0,
            ),
            "damping": ParameterSpec(
                name="damping",
                default=float(self.damping),
                min_value=0.94,
                max_value=0.999,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        # 11 sympathetic string scale ratios (Bhairav / Bilawal inspired)
        symp_ratios = (1.0, 1.125, 1.25, 1.333, 1.5, 1.667, 1.875, 2.0, 2.25, 2.5, 3.0)
        for note, s0, _gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            raw = _karplus_strong_pluck(
                freq,
                n_len,
                damping=self.damping,
                brightness=0.88,
                pick_pos=0.16,
                rng=rng,
            )
            # Jawari curved-bridge buzzing nonlinearity (4x oversampled asymmetric shimmer)
            if self.jawari_buzz > 1e-4:
                from vibewhl.core.dsp import oversampled_process

                jb = np.float32(self.jawari_buzz)

                def _jawari(r: np.ndarray, j: np.float32 = jb) -> np.ndarray:
                    return (
                        r
                        + j
                        * (
                            np.maximum(r, np.float32(0.0)) ** 2 * np.float32(2.2)
                            - np.float32(0.35) * np.abs(r)
                        )
                    ).astype(np.float32)

                buzz = oversampled_process(
                    raw.astype(np.float32)[np.newaxis, :],
                    _jawari,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    frames_first=True,
                    chunk_size=65536,
                )[0].astype(np.float64)
            else:
                buzz = raw
            if self.sympathetic_mix > 1e-4:
                from vibewhl.core.dsp import synth_decaying_modal_bank

                s_freqs = [
                    freq * r for r in symp_ratios if freq * r < SAMPLE_RATE * 0.42
                ]
                if s_freqs:
                    inv_n = 1.0 / float(len(symp_ratios))
                    symp = synth_decaying_modal_bank(
                        n_len,
                        np.array(s_freqs, dtype=np.float64),
                        np.full(len(s_freqs), inv_n, dtype=np.float64),
                        np.full(len(s_freqs), 0.85, dtype=np.float64),
                        np.zeros(len(s_freqs), dtype=np.float64),
                    ).astype(np.float64)
                else:
                    symp = np.zeros(n_len, dtype=np.float64)
            else:
                symp = np.zeros(n_len, dtype=np.float64)
            sig = buzz * 0.8 + symp * (self.sympathetic_mix * 0.9)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 8. BowedSynth


class BowedSynth(_AquanodeBaseSynth):
    """Generalized bowed string/bar physical model with bow force, position, and velocity."""

    def __init__(
        self,
        *,
        bow_force: float = 0.6,
        bow_pos: float = 0.16,
        bow_velocity: float = 0.75,
        vibrato_cents: float = 10.0,
        attack_s: float = 0.07,
        release_s: float = 0.35,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.bow_force = float(np.clip(bow_force, 0.1, 1.0))
        self.bow_pos = float(np.clip(bow_pos, 0.05, 0.45))
        self.bow_velocity = float(np.clip(bow_velocity, 0.1, 1.5))
        self.vibrato_cents = float(np.clip(vibrato_cents, 0.0, 40.0))
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.01, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "bow_force": ParameterSpec(
                name="bow_force",
                default=float(self.bow_force),
                min_value=0.1,
                max_value=1.0,
            ),
            "bow_pos": ParameterSpec(
                name="bow_pos",
                default=float(self.bow_pos),
                min_value=0.05,
                max_value=0.45,
            ),
            "bow_velocity": ParameterSpec(
                name="bow_velocity",
                default=float(self.bow_velocity),
                min_value=0.1,
                max_value=1.5,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            sig = _bowed_helmholtz_voice(
                freq,
                n_len,
                gate,
                bow_force=self.bow_force,
                bow_pos=self.bow_pos,
                vibrato_cents=self.vibrato_cents,
                attack_s=self.attack_s,
                release_s=self.release_s,
                rng=rng,
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (sig * vel * self.bow_velocity * 0.42 * self.output_gain).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 9. PluckHarpSynth


class PluckHarpSynth(_AquanodeBaseSynth):
    """Karplus-Strong concert harp with damping, brightness, and sympathetic ring."""

    def __init__(
        self,
        *,
        damping: float = 0.996,
        brightness: float = 0.78,
        sympathetic_ring: float = 0.25,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.damping = float(np.clip(damping, 0.92, 0.999))
        self.brightness = float(np.clip(brightness, 0.1, 0.99))
        self.sympathetic_ring = float(np.clip(sympathetic_ring, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 1.2

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "damping": ParameterSpec(
                name="damping",
                default=float(self.damping),
                min_value=0.92,
                max_value=0.999,
            ),
            "brightness": ParameterSpec(
                name="brightness",
                default=float(self.brightness),
                min_value=0.1,
                max_value=0.99,
            ),
            "sympathetic_ring": ParameterSpec(
                name="sympathetic_ring",
                default=float(self.sympathetic_ring),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        for note, s0, _gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            sig = _karplus_strong_pluck(
                freq,
                n_len,
                damping=self.damping,
                brightness=self.brightness,
                pick_pos=0.45,
                rng=rng,
            )
            if self.sympathetic_ring > 1e-4:
                t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
                ring = (
                    0.5
                    * np.exp(-t / 1.1)
                    * (
                        np.sin(2.0 * np.pi * (freq * 2.0) * t)
                        + 0.5 * np.sin(2.0 * np.pi * (freq * 1.5) * t)
                    )
                )
                sig = sig + ring * (self.sympathetic_ring * 0.3)
            vel = float(note.velocity) / 127.0
            pan = float(np.clip((int(note.pitch) - 60) / 36.0, -0.7, 0.7))
            _mix_voice(
                out,
                (sig * vel * 0.45 * self.output_gain).astype(np.float32),
                s0,
                pan=pan,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 10. DrawbarOrganSynth


class DrawbarOrganSynth(_AquanodeBaseSynth):
    """9-drawbar Hammond organ with 2nd/3rd percussion, key click, and Leslie rotary modulation."""

    def __init__(
        self,
        *,
        drawbars: Sequence[float] = (8, 8, 8, 4, 2, 0, 2, 0, 3),
        percussion_harmonic: int = 2,
        percussion_level: float = 0.35,
        key_click: float = 0.15,
        rotary_rate_hz: float = 5.8,
        rotary_depth: float = 0.35,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        bars = [float(np.clip(x, 0.0, 8.0)) / 8.0 for x in drawbars]
        while len(bars) < 9:
            bars.append(0.0)
        self.drawbars: tuple[float, ...] = tuple(bars[:9])
        self.percussion_harmonic = 3 if int(percussion_harmonic) == 3 else 2
        self.percussion_level = float(np.clip(percussion_level, 0.0, 1.0))
        self.key_click = float(np.clip(key_click, 0.0, 1.0))
        self.rotary_rate_hz = float(np.clip(rotary_rate_hz, 0.2, 12.0))
        self.rotary_depth = float(np.clip(rotary_depth, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.08

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "percussion_level": ParameterSpec(
                name="percussion_level",
                default=float(self.percussion_level),
                min_value=0.0,
                max_value=1.0,
            ),
            "key_click": ParameterSpec(
                name="key_click",
                default=float(self.key_click),
                min_value=0.0,
                max_value=1.0,
            ),
            "rotary_rate_hz": ParameterSpec(
                name="rotary_rate_hz",
                default=float(self.rotary_rate_hz),
                min_value=0.2,
                max_value=12.0,
                unit="Hz",
            ),
            "rotary_depth": ParameterSpec(
                name="rotary_depth",
                default=float(self.rotary_depth),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        rng = np.random.default_rng(self.seed)
        # Classic Hammond tonewheel footage ratios: 16', 5-1/3', 8', 4', 2-2/3', 2', 1-3/5', 1-1/3', 1'
        ratios = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_len, gate, 0.004, 0.01, 1.0, 0.04).astype(np.float64)
            sig = np.zeros(n_len, dtype=np.float64)
            for r, g in zip(ratios, self.drawbars, strict=True):
                if g > 1e-4 and freq * r < SAMPLE_RATE * 0.44:
                    sig += g * np.sin(2.0 * np.pi * freq * r * t)
            if self.percussion_level > 1e-4:
                pf = freq * float(self.percussion_harmonic)
                if pf < SAMPLE_RATE * 0.44:
                    sig += (
                        self.percussion_level
                        * np.exp(-t / 0.14)
                        * np.sin(2.0 * np.pi * pf * t)
                    )
            if self.key_click > 1e-4:
                click_n = min(n_len, int(0.006 * SAMPLE_RATE))
                sig[:click_n] += (
                    rng.uniform(-1.0, 1.0, size=click_n)
                    * (self.key_click * 0.35)
                    * np.linspace(1.0, 0.0, click_n)
                )
            vel = 0.65 + 0.35 * (float(note.velocity) / 127.0)
            _mix_voice(
                out, (sig * env * vel * 0.12 * self.output_gain).astype(np.float32), s0
            )
        # Rotary Leslie stereo amplitude/phase modulation
        if self.rotary_depth > 1e-4 and total >= 16:
            t_all = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
            mod_l = 1.0 + self.rotary_depth * 0.42 * np.sin(
                2.0 * np.pi * self.rotary_rate_hz * t_all
            )
            mod_r = 1.0 + self.rotary_depth * 0.42 * np.cos(
                2.0 * np.pi * self.rotary_rate_hz * t_all
            )
            out[0] = (out[0].astype(np.float64) * mod_l).astype(np.float32)
            out[1] = (out[1].astype(np.float64) * mod_r).astype(np.float32)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 11. ElectricPianoSynth


class ElectricPianoSynth(_AquanodeBaseSynth):
    """Rhodes/Wurlitzer tine + hammer hardness + pickup asymmetry + tube warmth + vibrato."""

    def __init__(
        self,
        *,
        hammer_hardness: float = 0.55,
        pickup_asymmetry: float = 0.35,
        tube_warmth: float = 1.4,
        vibrato_rate_hz: float = 4.2,
        vibrato_depth: float = 0.25,
        release_s: float = 0.55,
        output_gain: float = 0.85,
    ) -> None:
        self.hammer_hardness = float(np.clip(hammer_hardness, 0.1, 1.0))
        self.pickup_asymmetry = float(np.clip(pickup_asymmetry, 0.0, 1.0))
        self.tube_warmth = float(np.clip(tube_warmth, 0.5, 4.0))
        self.vibrato_rate_hz = float(np.clip(vibrato_rate_hz, 0.2, 10.0))
        self.vibrato_depth = float(np.clip(vibrato_depth, 0.0, 1.0))
        self.release_s = max(0.05, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "hammer_hardness": ParameterSpec(
                name="hammer_hardness",
                default=float(self.hammer_hardness),
                min_value=0.1,
                max_value=1.0,
            ),
            "pickup_asymmetry": ParameterSpec(
                name="pickup_asymmetry",
                default=float(self.pickup_asymmetry),
                min_value=0.0,
                max_value=1.0,
            ),
            "tube_warmth": ParameterSpec(
                name="tube_warmth",
                default=float(self.tube_warmth),
                min_value=0.5,
                max_value=4.0,
            ),
            "vibrato_depth": ParameterSpec(
                name="vibrato_depth",
                default=float(self.vibrato_depth),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            vel = float(note.velocity) / 127.0
            env = _adsr(n_len, gate, 0.003, 1.2, 0.25, self.release_s).astype(
                np.float64
            )
            # Fundamental tonebar + metallic tine bell overtone (6.27x)
            fund = np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 1.8)
            bark = (
                (0.35 + 0.45 * vel * self.hammer_hardness)
                * np.sin(2.0 * np.pi * (freq * 2.0) * t)
                * np.exp(-t / 0.45)
            )
            tine_f = min(SAMPLE_RATE * 0.42, freq * 6.27)
            tine = (
                (0.22 * vel * self.hammer_hardness)
                * np.sin(2.0 * np.pi * tine_f * t)
                * np.exp(-t / 0.06)
            )
            raw = fund + bark + tine
            # Pickup asymmetry + tube saturation (4x oversampled)
            asym32 = np.float32(self.pickup_asymmetry * 0.35)
            warm32 = np.float32(self.tube_warmth)

            def _ep_sat(
                s: np.ndarray, a: np.float32 = asym32, w: np.float32 = warm32
            ) -> np.ndarray:
                return np.tanh((s + a * (s * s)) * w)

            shaped = oversampled_saturate(
                raw,
                _ep_sat,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            _mix_voice(
                out,
                (shaped * env * vel * 0.39 * self.output_gain).astype(np.float32),
                s0,
            )
        if self.vibrato_depth > 1e-4 and total >= 16:
            t_all = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
            pan_lfo = (
                self.vibrato_depth
                * 0.35
                * np.sin(2.0 * np.pi * self.vibrato_rate_hz * t_all)
            )
            out[0] = (out[0].astype(np.float64) * (1.0 + pan_lfo)).astype(np.float32)
            out[1] = (out[1].astype(np.float64) * (1.0 - pan_lfo)).astype(np.float32)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 12. PianoModelSynth


PIANO_VOICINGS: tuple[str, ...] = ("felt", "mid", "hard", "grand", "resynth")


class PianoModelSynth(_AquanodeBaseSynth):
    """Multi-string coupled piano physical model with 5 voicings & sympathetic strings."""

    def __init__(
        self,
        *,
        voicing: str = "grand",
        unison_detune_cents: float = 1.8,
        inharmonicity: float = 0.00025,
        sympathetic_mix: float = 0.2,
        release_s: float = 0.65,
        output_gain: float = 0.85,
    ) -> None:
        v = str(voicing).strip().lower()
        if v not in PIANO_VOICINGS:
            raise ParameterValidationError(
                f"PianoModelSynth voicing must be one of {PIANO_VOICINGS}, got {voicing!r}"
            )
        self.voicing = v
        self.unison_detune_cents = float(np.clip(unison_detune_cents, 0.0, 12.0))
        self.inharmonicity = float(np.clip(inharmonicity, 0.0, 0.005))
        self.sympathetic_mix = float(np.clip(sympathetic_mix, 0.0, 1.0))
        self.release_s = max(0.05, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "unison_detune_cents": ParameterSpec(
                name="unison_detune_cents",
                default=float(self.unison_detune_cents),
                min_value=0.0,
                max_value=12.0,
                unit="cents",
            ),
            "inharmonicity": ParameterSpec(
                name="inharmonicity",
                default=float(self.inharmonicity),
                min_value=0.0,
                max_value=0.005,
            ),
            "sympathetic_mix": ParameterSpec(
                name="sympathetic_mix",
                default=float(self.sympathetic_mix),
                min_value=0.0,
                max_value=1.0,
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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
    ) -> AudioBuffer:
        tl, out, total = self._prepare_buffer(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
        )
        bright_map = {
            "felt": 0.4,
            "mid": 0.68,
            "hard": 0.92,
            "grand": 0.8,
            "resynth": 0.75,
        }
        bright = bright_map[self.voicing]
        string_offs = (-self.unison_detune_cents, 0.0, self.unison_detune_cents)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            from vibewhl.core.dsp import synth_decaying_modal_bank

            vel = float(note.velocity) / 127.0
            env = _adsr(n_len, gate, 0.002, 1.6, 0.18, self.release_s)
            p_freqs: list[float] = []
            p_amps: list[float] = []
            p_decays: list[float] = []
            # Coupled 3-string bichord/trichord with stiff-string inharmonicity sqrt(1 + B*k^2)
            for h in range(1, 12):
                f_h = freq * h * math.sqrt(1.0 + self.inharmonicity * (h**2))
                if f_h > SAMPLE_RATE * 0.44:
                    break
                h_decay = 2.2 / (h ** (0.95 - 0.35 * bright))
                h_amp = 1.0 / (h ** (1.45 - 0.7 * bright * vel))
                for dc in string_offs:
                    p_freqs.append(f_h * (2.0 ** (dc / 1200.0)))
                    p_amps.append(h_amp)
                    p_decays.append(h_decay)
            if self.sympathetic_mix > 1e-4:
                p_freqs.append(freq * 2.0)
                p_amps.append(self.sympathetic_mix * 0.18)
                p_decays.append(1.5)
            sig = synth_decaying_modal_bank(
                n_len,
                np.array(p_freqs, dtype=np.float64),
                np.array(p_amps, dtype=np.float64),
                np.array(p_decays, dtype=np.float64),
                np.zeros(len(p_freqs), dtype=np.float64),
            )
            pan = float(np.clip((int(note.pitch) - 60) / 42.0, -0.65, 0.65))
            _mix_voice(
                out,
                (sig * env * np.float32(vel * 0.075 * self.output_gain)).astype(
                    np.float32, copy=False
                ),
                s0,
                pan=pan,
            )
        if self.voicing == "felt":
            out = _apply_liquid_lowpass(out, 1800.0, 0.1, poles=2)
        return self._finalize(out, cc_events, tl, total)


__all__ = [
    "PIANO_VOICINGS",
    "WIND_MODELS",
    "AcousticGuitarSynth",
    "BowedSynth",
    "CelloSynth",
    "ClarinetSynth",
    "DrawbarOrganSynth",
    "ElectricGuitarSynth",
    "ElectricPianoSynth",
    "PianoModelSynth",
    "PluckHarpSynth",
    "SitarSynth",
    "StringsSectionSynth",
    "WindSynth",
]
