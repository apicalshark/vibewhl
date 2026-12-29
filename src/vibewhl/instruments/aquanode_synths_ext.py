"""Extended Aquanode synthesizer suite (22 clean-room pure-Python/NumPy/SciPy synths).

Covers the remaining VA, hybrid, additive, FM/PM, phase-distortion, wavefolder,
formant, and wavetable-morphing instruments from the Aquanode ecosystem.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    lookup_table_f32,
    polyblep_hard_sync_saw_os,
    polyblep_saw_os,
    supersaw_7voice_f32,
    vita_unison_warp_sample_f32,
    warp_phase_f32,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.aquanode_presets import (
    load_vital_preset,
    vital_preset_to_synth_config,
)
from vibewhl.instruments.aquanode_synths import (
    _adsr,
    _apply_liquid_lowpass,
    _apply_stereo_chorus,
    _AquanodeBaseSynth,
    _mix_voice,
    _osc_wave,
    _sosfilt,
)
from vibewhl.instruments.protocol import (
    ChannelMidiCache,
    ParameterSpec,
    note_gate_samples,
)

# ------------------------------------------------------------------ Shared Ext Helpers


def _biquad_bandpass_sos(fc_hz: float, q: float) -> np.ndarray:
    fc = float(np.clip(fc_hz, 40.0, SAMPLE_RATE * 0.44))
    qv = max(0.5, float(q))
    w0 = 2.0 * math.pi * fc / float(SAMPLE_RATE)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    return np.array(
        [[alpha / a0, 0.0, -alpha / a0, 1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0]],
        dtype=np.float64,
    )


def _biquad_highpass_sos(fc_hz: float, q: float) -> np.ndarray:
    fc = float(np.clip(fc_hz, 25.0, SAMPLE_RATE * 0.44))
    qv = max(0.5, float(q))
    w0 = 2.0 * math.pi * fc / float(SAMPLE_RATE)
    alpha = math.sin(w0) / (2.0 * qv)
    cos_w0 = math.cos(w0)
    a0 = 1.0 + alpha
    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0]],
        dtype=np.float64,
    )


def _apply_vowel_formants(
    stereo: np.ndarray, vowel: float, *, resonance: float = 4.5, mix: float = 0.65
) -> np.ndarray:
    """Morph across a-e-i-o-u vowel formants using parallel bandpass resonators."""
    if stereo.shape[1] == 0:
        return stereo.astype(np.float32, copy=True)
    anchors = np.array(
        [
            [730.0, 1090.0, 2440.0],  # a
            [530.0, 1840.0, 2480.0],  # e
            [270.0, 2290.0, 3010.0],  # i
            [570.0, 840.0, 2410.0],  # o
            [300.0, 870.0, 2240.0],  # u
        ],
        dtype=np.float64,
    )
    v = float(np.clip(vowel, 0.0, 1.0)) * (len(anchors) - 1)
    i0 = min(len(anchors) - 2, math.floor(v))
    frac = v - i0
    freqs = (1.0 - frac) * anchors[i0] + frac * anchors[i0 + 1]
    x = stereo.astype(np.float64)
    wet = np.zeros_like(x)
    for f_hz, gain in zip(freqs, (1.0, 0.8, 0.55), strict=True):
        wet += _sosfilt(_biquad_bandpass_sos(float(f_hz), resonance), x, axis=1) * gain
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * x + m * wet * 1.4).astype(np.float32)


def _warp_phase(frac: np.ndarray, mode: str, amount: float) -> np.ndarray:
    """Warp normalized phase ``frac`` in ``[0, 1)`` using 7 Aquanode WarpOsc modes."""
    return warp_phase_f32(frac, mode, amount)


def _build_wavetable(recipe: str, size: int = 256) -> np.ndarray:
    """Generate a single-cycle normalized float64 wavetable from a named recipe."""
    x = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False)
    r = recipe.lower()
    if r == "saw":
        t = sum(((-1) ** (k + 1)) * np.sin(k * x) / k for k in range(1, 24))
    elif r == "square":
        t = sum(np.sin(k * x) / k for k in range(1, 24, 2))
    elif r == "bell":
        t = (
            np.sin(x)
            + 0.55 * np.sin(2.0 * x)
            + 0.4 * np.sin(3.0 * x)
            + 0.35 * np.sin(5.0 * x)
            + 0.25 * np.sin(7.0 * x)
        )
    elif r == "formant":
        t = (
            0.8 * np.sin(x)
            + 0.9 * np.sin(3.0 * x)
            + 0.7 * np.sin(4.0 * x)
            + 0.5 * np.sin(7.0 * x)
            + 0.4 * np.sin(9.0 * x)
        )
    elif r == "metallic":
        t = (
            np.sin(x)
            + 0.6 * np.sin(4.0 * x)
            + 0.5 * np.sin(7.0 * x)
            + 0.45 * np.sin(11.0 * x)
            + 0.3 * np.sin(15.0 * x)
        )
    elif r == "organ":
        t = (
            np.sin(x)
            + 0.8 * np.sin(2.0 * x)
            + 0.65 * np.sin(3.0 * x)
            + 0.5 * np.sin(4.0 * x)
            + 0.35 * np.sin(6.0 * x)
            + 0.25 * np.sin(8.0 * x)
        )
    else:
        t = np.sin(x) + 0.35 * np.sin(2.0 * x) + 0.2 * np.sin(3.0 * x)
    arr = np.asarray(t, dtype=np.float64)
    peak = float(np.max(np.abs(arr))) if arr.size else 1.0
    return arr / max(peak, 1e-6)


def _nyquist_fm_scale(carrier_hz: float, mod_hz: float, index: float) -> float:
    """Smoothly roll off FM/PM index as Carson bandwidth approaches Nyquist."""
    nyq = 0.45 * float(SAMPLE_RATE)
    bw = abs(carrier_hz) + (abs(index) + 1.0) * abs(mod_hz)
    if bw <= nyq or abs(index) <= 1e-9 or abs(mod_hz) <= 1e-9:
        return 1.0
    avail = max(0.0, nyq - abs(carrier_hz))
    max_idx = max(0.0, avail / abs(mod_hz) - 0.5)
    return float(np.clip(max_idx / abs(index), 0.0, 1.0))


def _decimate_os(sig_os: np.ndarray, n_out: int, os_factor: int) -> np.ndarray:
    """Downsample a 1D oversampled signal back to SAMPLE_RATE via soxr HQ."""
    if os_factor <= 1:
        return sig_os[:n_out].astype(np.float64, copy=False)
    import soxr

    y = soxr.resample(
        sig_os.astype(np.float32, copy=False),
        float(SAMPLE_RATE * os_factor),
        float(SAMPLE_RATE),
        quality="HQ",
    ).astype(np.float64)
    if y.size < n_out:
        return np.pad(y, (0, n_out - y.size))
    return y[:n_out]


@functools.lru_cache(maxsize=32)
def _cached_wavetable_f32(recipe: str, size: int = 256) -> np.ndarray:
    """Cached float32 wavetable for repeated synth renders."""
    return np.ascontiguousarray(_build_wavetable(recipe, size=size), dtype=np.float32)


@functools.lru_cache(maxsize=1)
def _padded_sine_table_f32() -> np.ndarray:
    """2048-sample cyclic padded float32 sine table for fast oversampled WarpOscSynth."""
    n = 2048
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
    tbl = np.sin(x).astype(np.float32)
    padded = np.empty(n + 1, dtype=np.float32)
    padded[:-1] = tbl
    padded[-1] = tbl[0]
    return padded


def _lookup_table(table: np.ndarray, phase_cycles: np.ndarray) -> np.ndarray:
    return lookup_table_f32(table, phase_cycles)


def _render_note_spans(
    notes: Sequence[NoteEvent],
    tl: Timeline,
    total_samples: int,
    release_s: float,
    *,
    tuning: Any | None = None,
    cc_events: Sequence[CCEvent] | None = None,
) -> list[tuple[NoteEvent, int, int, int, float]]:
    spans: list[tuple[NoteEvent, int, int, int, float]] = []
    rel_samp = max(1, int(release_s * SAMPLE_RATE))
    cc_cache = (
        ChannelMidiCache(cc_events, None, tl, total_samples) if cc_events else None
    )
    for note in notes:
        s0, gate = note_gate_samples(
            note,
            tl,
            min_samples=1,
            cc_cache=cc_cache,
            total_samples=total_samples,
        )
        if s0 >= total_samples:
            continue
        n_len = min(total_samples - s0, gate + rel_samp)
        if n_len <= 0:
            continue
        freq = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning=tuning)
        spans.append((note, s0, gate, n_len, freq))
    return spans


# ------------------------------------------------------------------ 1. AM20Synth


class AM20Synth(_AquanodeBaseSynth):
    """MS-20 semi-modular 2-VCO + self-oscillating resonant HP/LP filter pair + ring mod."""

    def __init__(
        self,
        *,
        osc1_wave: str = "saw",
        osc2_wave: str = "square",
        osc2_semitones: float = 7.0,
        ring_mod: float = 0.2,
        hp_cutoff_hz: float = 120.0,
        hp_resonance: float = 0.35,
        lp_cutoff_hz: float = 2800.0,
        lp_resonance: float = 0.55,
        drive: float = 1.6,
        attack_s: float = 0.008,
        decay_s: float = 0.25,
        sustain: float = 0.7,
        release_s: float = 0.22,
        output_gain: float = 0.85,
    ) -> None:
        self.osc1_wave = str(osc1_wave)
        self.osc2_wave = str(osc2_wave)
        self.osc2_semitones = float(osc2_semitones)
        self.ring_mod = float(np.clip(ring_mod, 0.0, 1.0))
        self.hp_cutoff_hz = float(np.clip(hp_cutoff_hz, 30.0, 6000.0))
        self.hp_resonance = float(np.clip(hp_resonance, 0.0, 0.95))
        self.lp_cutoff_hz = float(np.clip(lp_cutoff_hz, 80.0, 16000.0))
        self.lp_resonance = float(np.clip(lp_resonance, 0.0, 0.95))
        self.drive = float(np.clip(drive, 0.5, 5.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "ring_mod": ParameterSpec(
                name="ring_mod",
                default=float(self.ring_mod),
                min_value=0.0,
                max_value=1.0,
            ),
            "hp_cutoff_hz": ParameterSpec(
                name="hp_cutoff_hz",
                default=float(self.hp_cutoff_hz),
                min_value=30.0,
                max_value=6000.0,
                unit="Hz",
            ),
            "lp_cutoff_hz": ParameterSpec(
                name="lp_cutoff_hz",
                default=float(self.lp_cutoff_hz),
                min_value=80.0,
                max_value=16000.0,
                unit="Hz",
            ),
            "lp_resonance": ParameterSpec(
                name="lp_resonance",
                default=float(self.lp_resonance),
                min_value=0.0,
                max_value=0.95,
            ),
            "drive": ParameterSpec(
                name="drive", default=float(self.drive), min_value=0.5, max_value=5.0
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
        if total <= 0:
            return self._finalize(out, cc_events, tl, total)
        ratio = 2.0 ** (self.osc2_semitones / 12.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            v1 = _osc_wave(2.0 * np.pi * freq * t, self.osc1_wave)
            v2 = _osc_wave(2.0 * np.pi * freq * ratio * t, self.osc2_wave)
            raw = (1.0 - self.ring_mod) * (0.55 * v1 + 0.45 * v2) + self.ring_mod * (
                v1 * v2
            )
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (raw * env * vel * 0.21 * self.output_gain).astype(np.float32), s0
            )
        hp_q = 0.707 + 6.0 * (self.hp_resonance**1.5)
        out = _sosfilt(
            _biquad_highpass_sos(self.hp_cutoff_hz, hp_q),
            out.astype(np.float64),
            axis=1,
        ).astype(np.float32)
        out = _apply_liquid_lowpass(
            out, self.lp_cutoff_hz, self.lp_resonance, poles=4, drive=self.drive
        )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 2. AquaVibrioSynth


class AquaVibrioSynth(_AquanodeBaseSynth):
    """Virus TI-style VA/wavetable hypersaw + dual resonant filters + saturation."""

    def __init__(
        self,
        *,
        unison_voices: int = 5,
        detune_cents: float = 18.0,
        sub_level: float = 0.35,
        cutoff_hz: float = 3400.0,
        resonance: float = 0.4,
        drive: float = 1.5,
        chorus_mix: float = 0.35,
        attack_s: float = 0.012,
        decay_s: float = 0.3,
        sustain: float = 0.75,
        release_s: float = 0.35,
        output_gain: float = 0.85,
    ) -> None:
        self.unison_voices = max(1, min(9, int(unison_voices)))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 80.0))
        self.sub_level = float(np.clip(sub_level, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.drive = float(np.clip(drive, 0.5, 4.0))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "unison_voices": ParameterSpec(
                name="unison_voices",
                default=float(self.unison_voices),
                min_value=1.0,
                max_value=9.0,
            ),
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=80.0,
                unit="cents",
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=80.0,
                max_value=18000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance",
                default=float(self.resonance),
                min_value=0.0,
                max_value=0.92,
            ),
            "drive": ParameterSpec(
                name="drive", default=float(self.drive), min_value=0.5, max_value=4.0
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
        offsets = (
            np.linspace(-1.0, 1.0, self.unison_voices)
            if self.unison_voices > 1
            else np.array([0.0])
        )
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            stereo = np.zeros((2, n_len), dtype=np.float64)
            for idx, off in enumerate(offsets):
                f = freq * (2.0 ** (off * self.detune_cents / 1200.0))
                saw = _osc_wave(2.0 * np.pi * f * t + idx * 0.7, "saw")
                pan_l = math.cos((off + 1.0) * 0.25 * math.pi)
                pan_r = math.sin((off + 1.0) * 0.25 * math.pi)
                stereo[0] += saw * pan_l
                stereo[1] += saw * pan_r
            sub = np.sin(2.0 * np.pi * (freq * 0.5) * t) * self.sub_level
            stereo = (
                (stereo / math.sqrt(self.unison_voices) + sub[np.newaxis, :])
                * env[np.newaxis, :]
                * (vel * 0.23 * self.output_gain)
            )
            _mix_voice(out, stereo.astype(np.float32), s0)
        out = _apply_liquid_lowpass(
            out, self.cutoff_hz, self.resonance, poles=4, drive=self.drive
        )
        out = _apply_stereo_chorus(out, rate_hz=0.7, depth_ms=5.0, mix=self.chorus_mix)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 3. AquanovaSynth


class AquanovaSynth(_AquanodeBaseSynth):
    """Supernova II-style 3-osc + ring mod + filter + vocoder-style formant bank."""

    def __init__(
        self,
        *,
        detune_cents: float = 10.0,
        ring_mod: float = 0.2,
        vowel: float = 0.35,
        formant_mix: float = 0.5,
        cutoff_hz: float = 4200.0,
        resonance: float = 0.3,
        attack_s: float = 0.015,
        decay_s: float = 0.3,
        sustain: float = 0.75,
        release_s: float = 0.35,
        output_gain: float = 0.85,
    ) -> None:
        self.detune_cents = float(np.clip(detune_cents, 0.0, 50.0))
        self.ring_mod = float(np.clip(ring_mod, 0.0, 1.0))
        self.vowel = float(np.clip(vowel, 0.0, 1.0))
        self.formant_mix = float(np.clip(formant_mix, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "ring_mod": ParameterSpec(
                name="ring_mod",
                default=float(self.ring_mod),
                min_value=0.0,
                max_value=1.0,
            ),
            "vowel": ParameterSpec(
                name="vowel", default=float(self.vowel), min_value=0.0, max_value=1.0
            ),
            "formant_mix": ParameterSpec(
                name="formant_mix",
                default=float(self.formant_mix),
                min_value=0.0,
                max_value=1.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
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
        if total <= 0:
            return self._finalize(out, cc_events, tl, total)
        d = 2.0 ** (self.detune_cents / 1200.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            o1 = _osc_wave(2.0 * np.pi * freq * t, "saw")
            o2 = _osc_wave(2.0 * np.pi * (freq * d) * t, "saw")
            o3 = _osc_wave(2.0 * np.pi * (freq / d * 0.5) * t, "square")
            mix = (o1 + o2 + 0.6 * o3) / 2.6 + self.ring_mod * (o1 * o2)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (mix * env * vel * 0.4 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=4)
        out = _apply_vowel_formants(
            out, self.vowel, resonance=4.0, mix=self.formant_mix
        )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 4. AquatiqueSynth


class AquatiqueSynth(_AquanodeBaseSynth):
    """Massive-style triple-wavetable synth with spectral recipes & LFO modulation."""

    def __init__(
        self,
        *,
        table_a: str = "saw",
        table_b: str = "formant",
        table_c: str = "metallic",
        morph: float = 0.4,
        lfo_rate_hz: float = 1.2,
        lfo_depth: float = 0.25,
        cutoff_hz: float = 3600.0,
        resonance: float = 0.35,
        attack_s: float = 0.01,
        decay_s: float = 0.28,
        sustain: float = 0.72,
        release_s: float = 0.32,
        output_gain: float = 0.85,
    ) -> None:
        self.table_a = str(table_a)
        self.table_b = str(table_b)
        self.table_c = str(table_c)
        self.morph = float(np.clip(morph, 0.0, 1.0))
        self.lfo_rate_hz = max(0.05, float(lfo_rate_hz))
        self.lfo_depth = float(np.clip(lfo_depth, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec(
                name="morph", default=float(self.morph), min_value=0.0, max_value=1.0
            ),
            "lfo_rate_hz": ParameterSpec(
                name="lfo_rate_hz",
                default=float(self.lfo_rate_hz),
                min_value=0.05,
                max_value=20.0,
                unit="Hz",
            ),
            "lfo_depth": ParameterSpec(
                name="lfo_depth",
                default=float(self.lfo_depth),
                min_value=0.0,
                max_value=1.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=80.0,
                max_value=18000.0,
                unit="Hz",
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
        ta = _build_wavetable(self.table_a)
        tb = _build_wavetable(self.table_b)
        tc = _build_wavetable(self.table_c)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            lfo = 0.5 * (1.0 + np.sin(2.0 * np.pi * self.lfo_rate_hz * t))
            m = np.clip(self.morph + (lfo - 0.5) * self.lfo_depth, 0.0, 1.0)
            va = _lookup_table(ta, freq * t)
            vb = _lookup_table(tb, freq * 1.003 * t)
            vc = _lookup_table(tc, freq * 0.5 * t)
            sig = (1.0 - m) * va + m * vb + 0.35 * vc
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.36 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(
            out, self.cutoff_hz, self.resonance, poles=4, drive=1.2
        )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 5. AdditiveKeysSynth


class AdditiveKeysSynth(_AquanodeBaseSynth):
    """4-envelope additive harmonic engine with vowel formant filter."""

    def __init__(
        self,
        *,
        num_harmonics: int = 16,
        brightness: float = 0.65,
        vowel: float = 0.25,
        formant_mix: float = 0.35,
        attack_s: float = 0.008,
        decay_s: float = 0.35,
        sustain: float = 0.55,
        release_s: float = 0.35,
        output_gain: float = 0.85,
    ) -> None:
        self.num_harmonics = max(4, min(32, int(num_harmonics)))
        self.brightness = float(np.clip(brightness, 0.1, 1.0))
        self.vowel = float(np.clip(vowel, 0.0, 1.0))
        self.formant_mix = float(np.clip(formant_mix, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "num_harmonics": ParameterSpec(
                name="num_harmonics",
                default=float(self.num_harmonics),
                min_value=4.0,
                max_value=32.0,
            ),
            "brightness": ParameterSpec(
                name="brightness",
                default=float(self.brightness),
                min_value=0.1,
                max_value=1.0,
            ),
            "vowel": ParameterSpec(
                name="vowel", default=float(self.vowel), min_value=0.0, max_value=1.0
            ),
            "formant_mix": ParameterSpec(
                name="formant_mix",
                default=float(self.formant_mix),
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
        if total <= 0:
            return self._finalize(out, cc_events, tl, total)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            # 4 harmonic band envelopes (fundamental, low, mid, upper)
            envs = [
                _adsr(
                    n_len,
                    gate,
                    self.attack_s,
                    self.decay_s * (1.2 - 0.25 * b),
                    max(0.1, self.sustain * (1.0 - 0.18 * b)),
                    self.release_s,
                )
                for b in range(4)
            ]
            sig = np.zeros(n_len, dtype=np.float64)
            for h in range(1, self.num_harmonics + 1):
                if freq * h > SAMPLE_RATE * 0.44:
                    break
                band = min(3, (h - 1) * 4 // self.num_harmonics)
                amp = 1.0 / (h ** (1.35 - 0.7 * self.brightness))
                sig += amp * envs[band] * np.sin(2.0 * np.pi * freq * h * t)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.27 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_vowel_formants(
            out, self.vowel, resonance=3.5, mix=self.formant_mix
        )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 6. PhizmoSynth


class PhizmoSynth(_AquanodeBaseSynth):
    """4-voice transwave FIZMO-style evolving wavetable synthesizer."""

    def __init__(
        self,
        *,
        transwave_rate_hz: float = 0.45,
        detune_cents: float = 12.0,
        cutoff_hz: float = 3800.0,
        resonance: float = 0.3,
        chorus_mix: float = 0.4,
        attack_s: float = 0.04,
        decay_s: float = 0.4,
        sustain: float = 0.8,
        release_s: float = 0.5,
        output_gain: float = 0.85,
    ) -> None:
        self.transwave_rate_hz = max(0.05, float(transwave_rate_hz))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 50.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "transwave_rate_hz": ParameterSpec(
                name="transwave_rate_hz",
                default=float(self.transwave_rate_hz),
                min_value=0.05,
                max_value=8.0,
                unit="Hz",
            ),
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=50.0,
                unit="cents",
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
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
        tables = (
            _cached_wavetable_f32("organ"),
            _cached_wavetable_f32("formant"),
            _cached_wavetable_f32("bell"),
            _cached_wavetable_f32("saw"),
        )
        voice_detunes = (-1.0, -0.33, 0.33, 1.0)
        inv_sr = np.float32(1.0 / float(SAMPLE_RATE))
        two_pi_rate = np.float32(2.0 * math.pi * self.transwave_rate_hz)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float32) * inv_sr
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float32, copy=False)
            vel = float(note.velocity) / 127.0
            stereo = np.zeros((2, n_len), dtype=np.float32)
            for v_idx, vd in enumerate(voice_detunes):
                f = np.float32(freq * (2.0 ** (vd * self.detune_cents / 1200.0)))
                pos = np.float32(0.5) * (
                    np.float32(1.0) + np.sin(two_pi_rate * t + np.float32(v_idx * 1.1))
                )
                ph = f * t
                w0 = _lookup_table(tables[v_idx], ph)
                w1 = _lookup_table(tables[(v_idx + 1) % 4], ph)
                sig = (np.float32(1.0) - pos) * w0 + pos * w1
                gl = np.float32(math.cos((vd + 1.0) * 0.25 * math.pi))
                gr = np.float32(math.sin((vd + 1.0) * 0.25 * math.pi))
                stereo[0] += sig * gl
                stereo[1] += sig * gr
            stereo *= env[np.newaxis, :] * np.float32(vel * 0.22 * self.output_gain)
            _mix_voice(out, stereo, s0)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=4)
        out = _apply_stereo_chorus(out, rate_hz=0.5, depth_ms=6.0, mix=self.chorus_mix)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 7. VitaSynth


class VitaSynth(_AquanodeBaseSynth):
    """Vital-compatible multi-osc wavetable + spectral warp/bend/sync/FM synth."""

    def __init__(
        self,
        *,
        wavetable: np.ndarray | None = None,
        warp_mode: str = "bend",
        warp_amount: float = 0.3,
        fm_amount: float = 0.2,
        cutoff_hz: float = 4800.0,
        resonance: float = 0.25,
        unison_voices: int = 3,
        detune_cents: float = 12.0,
        attack_s: float = 0.01,
        decay_s: float = 0.3,
        sustain: float = 0.72,
        release_s: float = 0.35,
        output_gain: float = 0.85,
    ) -> None:
        self.wavetable = (
            np.asarray(wavetable, dtype=np.float64).reshape(-1)
            if wavetable is not None and np.asarray(wavetable).size >= 16
            else _build_wavetable("formant")
        )
        self.warp_mode = str(warp_mode)
        self.warp_amount = float(np.clip(warp_amount, 0.0, 1.0))
        self.fm_amount = float(np.clip(fm_amount, 0.0, 2.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.92))
        self.unison_voices = max(1, min(7, int(unison_voices)))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 60.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s
        from vibewhl.instruments._wavetable_bank import WavetableBank
        from vibewhl.instruments.wavetable import build_bandlimited_mipmaps

        self._wt_bank = WavetableBank(
            [build_bandlimited_mipmaps(np.asarray(self.wavetable, dtype=np.float32))],
            name="vita",
        )

    @classmethod
    def from_vital(cls, path: str | Path, **overrides: Any) -> VitaSynth:
        """Instantiate :class:`VitaSynth` from a Vital ``.vital`` JSON preset file."""
        preset = load_vital_preset(path)
        cfg = vital_preset_to_synth_config(preset)
        wt: np.ndarray | None = None
        if preset.wavetables and len(preset.wavetables[0].frames) > 0:
            wt = np.asarray(preset.wavetables[0].frames[0], dtype=np.float64)
        kwargs: dict[str, Any] = {
            "wavetable": wt,
            "cutoff_hz": float(cfg.get("cutoff_hz", 4800.0)),
            "resonance": float(cfg.get("resonance", 0.25)),
            "attack_s": float(cfg.get("attack_s", 0.01)),
            "decay_s": float(cfg.get("decay_s", 0.3)),
            "sustain": float(cfg.get("sustain", 0.72)),
            "release_s": float(cfg.get("release_s", 0.35)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "warp_amount": ParameterSpec(
                name="warp_amount",
                default=float(self.warp_amount),
                min_value=0.0,
                max_value=1.0,
            ),
            "fm_amount": ParameterSpec(
                name="fm_amount",
                default=float(self.fm_amount),
                min_value=0.0,
                max_value=2.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=80.0,
                max_value=18000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance",
                default=float(self.resonance),
                min_value=0.0,
                max_value=0.92,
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
        offs = (
            np.linspace(-1.0, 1.0, self.unison_voices)
            if self.unison_voices > 1
            else np.array([0.0])
        )
        from vibewhl.instruments._wavetable_bank import (
            select_warp_oversample,
            warp_rate_multiplier,
        )
        from vibewhl.instruments.wavetable import _pad_cyclic_table, _select_mipmap

        warp_key = self.warp_mode.lower()
        os_warp_key = (
            "pwm"
            if warp_key == "asym"
            else ("fold" if warp_key == "quantize" else warp_key)
        )
        pan_l = np.array(
            [math.cos((float(off) + 1.0) * 0.25 * math.pi) for off in offs],
            dtype=np.float64,
        )
        pan_r = np.array(
            [math.sin((float(off) + 1.0) * 0.25 * math.pi) for off in offs],
            dtype=np.float64,
        )
        detune_mults = np.array(
            [2.0 ** (float(off) * self.detune_cents / 1200.0) for off in offs],
            dtype=np.float64,
        )
        frame0 = self._wt_bank.frames[0]
        padded_cache: dict[int, np.ndarray] = {}
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float32, copy=False)
            vel = float(note.velocity) / 127.0
            max_f = freq * (2.0 ** (self.detune_cents / 1200.0))
            os_factor = (
                select_warp_oversample(max_f, os_warp_key, self.warp_amount)
                if n_len >= 8
                else 1
            )
            if self.fm_amount > 1e-4 and n_len >= 8:
                os_factor = max(os_factor, 4 if max_f >= 300.0 else 2)
            eff_mult = (
                warp_rate_multiplier(os_warp_key, self.warp_amount)
                if os_factor > 1
                else 1.0
            )
            mipmap_freq = max_f * eff_mult * (1.0 + self.fm_amount * 0.5)
            n_os = n_len * os_factor
            sr_os = float(SAMPLE_RATE * os_factor)
            fm_mod: np.ndarray | None = None
            if self.fm_amount > 1e-6:
                t_os = np.arange(n_os, dtype=np.float32) * np.float32(1.0 / sr_os)
                fm_mod = np.sin(
                    t_os * np.float32(2.0 * np.pi * (freq * 2.0))
                ) * np.float32(self.fm_amount * 0.15)
            tbl = _select_mipmap(frame0, mipmap_freq)
            tid = id(tbl)
            padded_tbl = padded_cache.get(tid)
            if padded_tbl is None:
                padded_tbl = _pad_cyclic_table(tbl)
                padded_cache[tid] = padded_tbl
            stereo_os = vita_unison_warp_sample_f32(
                padded_tbl,
                freq * detune_mults,
                pan_l,
                pan_r,
                self.warp_mode,
                self.warp_amount,
                fm_mod,
                n_os,
                sr_os,
            )
            if os_factor > 1:
                import soxr

                down = soxr.resample(
                    np.ascontiguousarray(stereo_os.T, dtype=np.float32),
                    SAMPLE_RATE * os_factor,
                    SAMPLE_RATE,
                    quality="HQ",
                ).T.astype(np.float32, copy=False)
                if down.shape[1] < n_len:
                    down = np.pad(down, ((0, 0), (0, n_len - down.shape[1])))
                stereo = down[:, :n_len]
            else:
                stereo = stereo_os
            stereo *= env[np.newaxis, :] * np.float32(
                vel * 0.36 * self.output_gain / math.sqrt(self.unison_voices)
            )
            _mix_voice(out, stereo, s0)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=4)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 8. VirtualK5Synth


class VirtualK5Synth(_AquanodeBaseSynth):
    """Kawai K5-style additive harmonic bank synth with odd/even/band envelope shaping."""

    def __init__(
        self,
        *,
        num_harmonics: int = 24,
        odd_even_balance: float = 0.5,
        tilt: float = 0.5,
        attack_s: float = 0.015,
        decay_s: float = 0.4,
        sustain: float = 0.65,
        release_s: float = 0.4,
        output_gain: float = 0.85,
    ) -> None:
        self.num_harmonics = max(4, min(64, int(num_harmonics)))
        self.odd_even_balance = float(np.clip(odd_even_balance, 0.0, 1.0))
        self.tilt = float(np.clip(tilt, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "num_harmonics": ParameterSpec(
                name="num_harmonics",
                default=float(self.num_harmonics),
                min_value=4.0,
                max_value=64.0,
            ),
            "odd_even_balance": ParameterSpec(
                name="odd_even_balance",
                default=float(self.odd_even_balance),
                min_value=0.0,
                max_value=1.0,
            ),
            "tilt": ParameterSpec(
                name="tilt", default=float(self.tilt), min_value=0.0, max_value=1.0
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env_odd = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            env_even = _adsr(
                n_len,
                gate,
                self.attack_s * 1.6,
                self.decay_s * 0.75,
                self.sustain * 0.8,
                self.release_s,
            )
            sig = np.zeros(n_len, dtype=np.float64)
            for h in range(1, self.num_harmonics + 1):
                if freq * h > SAMPLE_RATE * 0.44:
                    break
                is_odd = h % 2 == 1
                w = (1.0 - self.odd_even_balance) if is_odd else self.odd_even_balance
                w = 0.25 + 0.75 * w
                amp = w / (h ** (1.5 - 0.9 * self.tilt))
                sig += (
                    amp
                    * (env_odd if is_odd else env_even)
                    * np.sin(2.0 * np.pi * freq * h * t)
                )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.35 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 9. ReflexSynth


class ReflexSynth(_AquanodeBaseSynth):
    """FM / phase-modulation poly synth with feedback & operator ratio presets."""

    def __init__(
        self,
        *,
        mod_ratio: float = 2.0,
        mod_index: float = 2.5,
        feedback: float = 0.25,
        attack_s: float = 0.005,
        decay_s: float = 0.3,
        sustain: float = 0.55,
        release_s: float = 0.3,
        output_gain: float = 0.85,
    ) -> None:
        self.mod_ratio = max(0.25, float(mod_ratio))
        self.mod_index = float(np.clip(mod_index, 0.0, 12.0))
        self.feedback = float(np.clip(feedback, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "mod_ratio": ParameterSpec(
                name="mod_ratio",
                default=float(self.mod_ratio),
                min_value=0.25,
                max_value=16.0,
            ),
            "mod_index": ParameterSpec(
                name="mod_index",
                default=float(self.mod_index),
                min_value=0.0,
                max_value=12.0,
            ),
            "feedback": ParameterSpec(
                name="feedback",
                default=float(self.feedback),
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env_c = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            env_m = _adsr(
                n_len,
                gate,
                self.attack_s,
                self.decay_s * 0.6,
                self.sustain * 0.5,
                self.release_s * 0.7,
            )
            mod_phase = 2.0 * np.pi * (freq * self.mod_ratio) * t
            mod = np.sin(mod_phase + self.feedback * np.sin(mod_phase))
            car = np.sin(2.0 * np.pi * freq * t + self.mod_index * env_m * mod)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (car * env_c * vel * 0.45 * self.output_gain).astype(np.float32),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 10. SupersawSynth


class SupersawSynth(_AquanodeBaseSynth):
    """7-saw detuned A/B morphing supersaw with stereo spread."""

    def __init__(
        self,
        *,
        detune_cents: float = 24.0,
        morph_ab: float = 0.5,
        stereo_spread: float = 0.85,
        cutoff_hz: float = 6500.0,
        resonance: float = 0.2,
        attack_s: float = 0.015,
        decay_s: float = 0.3,
        sustain: float = 0.8,
        release_s: float = 0.4,
        output_gain: float = 0.85,
    ) -> None:
        self.detune_cents = float(np.clip(detune_cents, 0.0, 80.0))
        self.morph_ab = float(np.clip(morph_ab, 0.0, 1.0))
        self.stereo_spread = float(np.clip(stereo_spread, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=80.0,
                unit="cents",
            ),
            "morph_ab": ParameterSpec(
                name="morph_ab",
                default=float(self.morph_ab),
                min_value=0.0,
                max_value=1.0,
            ),
            "stereo_spread": ParameterSpec(
                name="stereo_spread",
                default=float(self.stereo_spread),
                min_value=0.0,
                max_value=1.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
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
        inv_sqrt7 = 1.0 / math.sqrt(7.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float32, copy=False)
            vel = float(note.velocity) / 127.0
            stereo = supersaw_7voice_f32(
                freq,
                self.detune_cents,
                self.morph_ab,
                self.stereo_spread,
                n_len,
                sample_rate=SAMPLE_RATE,
            )
            stereo *= env[np.newaxis, :] * np.float32(
                inv_sqrt7 * vel * 0.34 * self.output_gain
            )
            _mix_voice(out, stereo, s0)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 11. GrowlSynth


class GrowlSynth(_AquanodeBaseSynth):
    """Colorbass / dubstep formula wavetable + vowel formant morph + 3-band OTT squash."""

    def __init__(
        self,
        *,
        wobble_rate_hz: float = 3.0,
        vowel: float = 0.4,
        ott_depth: float = 0.6,
        drive: float = 2.2,
        attack_s: float = 0.008,
        decay_s: float = 0.25,
        sustain: float = 0.85,
        release_s: float = 0.18,
        output_gain: float = 0.85,
    ) -> None:
        self.wobble_rate_hz = max(0.1, float(wobble_rate_hz))
        self.vowel = float(np.clip(vowel, 0.0, 1.0))
        self.ott_depth = float(np.clip(ott_depth, 0.0, 1.0))
        self.drive = float(np.clip(drive, 0.5, 6.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "wobble_rate_hz": ParameterSpec(
                name="wobble_rate_hz",
                default=float(self.wobble_rate_hz),
                min_value=0.1,
                max_value=20.0,
                unit="Hz",
            ),
            "vowel": ParameterSpec(
                name="vowel", default=float(self.vowel), min_value=0.0, max_value=1.0
            ),
            "ott_depth": ParameterSpec(
                name="ott_depth",
                default=float(self.ott_depth),
                min_value=0.0,
                max_value=1.0,
            ),
            "drive": ParameterSpec(
                name="drive", default=float(self.drive), min_value=0.5, max_value=6.0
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
        if total <= 0:
            return self._finalize(out, cc_events, tl, total)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            os_factor = 4 if n_len >= 16 else 1
            sr_os = float(SAMPLE_RATE * os_factor)
            t_os = np.arange(n_len * os_factor, dtype=np.float64) / sr_os
            lfo_os = 0.5 * (1.0 + np.sin(2.0 * np.pi * self.wobble_rate_hz * t_os))
            fm_scale = _nyquist_fm_scale(freq, freq * 3.0, 6.0)
            fm_idx = (1.5 + 4.5 * lfo_os) * fm_scale
            carrier_os = np.sin(
                2.0 * np.pi * freq * t_os
                + fm_idx * np.sin(2.0 * np.pi * (freq * 3.0) * t_os)
            )
            sub_os = np.sin(2.0 * np.pi * (freq * 0.5) * t_os) * 0.55
            pre_os = carrier_os + sub_os
            raw_os = np.tanh(pre_os * self.drive)
            raw = _decimate_os(raw_os, n_len, os_factor)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (raw * env * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_vowel_formants(out, self.vowel, resonance=5.5, mix=0.75)
        # 3-band OTT-style upward/downward squash (batched 4x oversampled tanh)
        if self.ott_depth > 1e-3 and total >= 16:
            from vibewhl.core.dsp import oversampled_process

            low = _apply_liquid_lowpass(out, 220.0, 0.0, poles=2)
            high = _sosfilt(
                _biquad_highpass_sos(2600.0, 0.707), out.astype(np.float64), axis=1
            ).astype(np.float32)
            mid = out - low - high
            gains = []
            for band in (low, mid, high):
                rms = float(np.sqrt(np.mean(band.astype(np.float64) ** 2))) + 1e-5
                g = float(np.clip((0.18 / rms) ** 0.55, 0.4, 3.5))
                gains.extend([g, g])
            gains_arr = np.array(gains, dtype=np.float32)
            stacked = np.vstack([low, mid, high]).astype(np.float32, copy=False)
            sat_all = oversampled_process(
                stacked,
                lambda x: (
                    np.tanh(x * gains_arr[np.newaxis, :]) * np.float32(0.45)
                ).astype(np.float32),
                oversample=4,
                sample_rate=SAMPLE_RATE,
                frames_first=True,
                chunk_size=32768,
            )
            squashed = (sat_all[0:2] + sat_all[2:4] + sat_all[4:6]).astype(np.float32)
            out = ((1.0 - self.ott_depth) * out + self.ott_depth * squashed).astype(
                np.float32
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 12. DualVCOSynth


class DualVCOSynth(_AquanodeBaseSynth):
    """JX-10 style dual VCO/DCO with cross-mod, hard sync, and stereo chorus."""

    def __init__(
        self,
        *,
        detune_cents: float = 9.0,
        cross_mod: float = 0.2,
        sync_ratio: float = 1.0,
        cutoff_hz: float = 3600.0,
        resonance: float = 0.25,
        chorus_mix: float = 0.45,
        attack_s: float = 0.015,
        decay_s: float = 0.35,
        sustain: float = 0.72,
        release_s: float = 0.4,
        output_gain: float = 0.85,
    ) -> None:
        self.detune_cents = float(np.clip(detune_cents, -50.0, 50.0))
        self.cross_mod = float(np.clip(cross_mod, 0.0, 1.0))
        self.sync_ratio = float(np.clip(sync_ratio, 1.0, 6.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 100.0, 18000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.9))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=-50.0,
                max_value=50.0,
                unit="cents",
            ),
            "cross_mod": ParameterSpec(
                name="cross_mod",
                default=float(self.cross_mod),
                min_value=0.0,
                max_value=1.0,
            ),
            "sync_ratio": ParameterSpec(
                name="sync_ratio",
                default=float(self.sync_ratio),
                min_value=1.0,
                max_value=6.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=100.0,
                max_value=18000.0,
                unit="Hz",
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
        d = 2.0 ** (self.detune_cents / 1200.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            vco1 = polyblep_saw_os(
                freq, n_len, oversample=4, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            slave_base = freq * self.sync_ratio * d
            slave_freq: float | np.ndarray = (
                np.maximum(20.0, slave_base * (1.0 + self.cross_mod * 0.25 * vco1))
                if self.cross_mod > 1e-6
                else slave_base
            )
            vco2 = polyblep_hard_sync_saw_os(
                freq, slave_freq, n_len, oversample=4, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (
                    (0.55 * vco1 + 0.45 * vco2) * env * vel * 0.42 * self.output_gain
                ).astype(np.float32),
                s0,
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, self.resonance, poles=4)
        out = _apply_stereo_chorus(out, rate_hz=0.55, depth_ms=5.5, mix=self.chorus_mix)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 13. PhaseDistortSynth


CZ_SHAPES: tuple[str, ...] = (
    "saw",
    "square",
    "pulse",
    "double_sine",
    "saw_pulse",
    "res_saw",
    "res_tri",
    "res_trap",
)


class PhaseDistortSynth(_AquanodeBaseSynth):
    """Casio CZ-style phase distortion synth with DCW envelope and 8 classic shapes."""

    def __init__(
        self,
        *,
        shape: str = "saw",
        dcw_amount: float = 0.75,
        dcw_decay_s: float = 0.25,
        attack_s: float = 0.008,
        decay_s: float = 0.3,
        sustain: float = 0.65,
        release_s: float = 0.3,
        output_gain: float = 0.85,
    ) -> None:
        sh = str(shape).strip().lower()
        if sh not in CZ_SHAPES:
            raise ParameterValidationError(
                f"PhaseDistortSynth shape must be one of {CZ_SHAPES}, got {shape!r}"
            )
        self.shape = sh
        self.dcw_amount = float(np.clip(dcw_amount, 0.0, 1.0))
        self.dcw_decay_s = max(0.01, float(dcw_decay_s))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "dcw_amount": ParameterSpec(
                name="dcw_amount",
                default=float(self.dcw_amount),
                min_value=0.0,
                max_value=1.0,
            ),
            "dcw_decay_s": ParameterSpec(
                name="dcw_decay_s",
                default=float(self.dcw_decay_s),
                min_value=0.01,
                max_value=5.0,
                unit="s",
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            ph = np.remainder(freq * t, 1.0)
            dcw = self.dcw_amount * np.exp(-t / self.dcw_decay_s)
            d = np.clip(0.5 - 0.46 * dcw, 0.03, 0.5)
            if self.shape in ("res_saw", "res_tri", "res_trap"):
                res_mult = 1.0 + 6.0 * dcw
                win = (
                    (1.0 - ph)
                    if self.shape == "res_saw"
                    else (1.0 - 2.0 * np.abs(ph - 0.5))
                    if self.shape == "res_tri"
                    else np.minimum(1.0, 2.0 - 2.0 * ph)
                )
                sig = -np.cos(2.0 * np.pi * ph * res_mult) * win
            elif self.shape == "double_sine":
                sig = np.sin(2.0 * np.pi * ph * (1.0 + dcw))
            elif self.shape in ("square", "pulse", "saw_pulse"):
                warped = np.where(
                    ph < d, 0.5 * ph / d, 0.5 + 0.5 * (ph - d) / (1.0 - d)
                )
                sig = np.cos(2.0 * np.pi * warped) * (
                    1.0 if self.shape != "pulse" else np.where(ph < 0.5, 1.0, 0.35)
                )
            else:
                warped = np.where(
                    ph < d, 0.5 * ph / d, 0.5 + 0.5 * (ph - d) / (1.0 - d)
                )
                sig = -np.cos(2.0 * np.pi * warped)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.38 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 14. FormantFMSynth


class FormantFMSynth(_AquanodeBaseSynth):
    """8 voiced + 8 noise formant FM parallel bank synthesizer."""

    def __init__(
        self,
        *,
        formant_shift: float = 1.0,
        noise_level: float = 0.18,
        fm_depth: float = 1.4,
        attack_s: float = 0.02,
        decay_s: float = 0.35,
        sustain: float = 0.72,
        release_s: float = 0.35,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.formant_shift = float(np.clip(formant_shift, 0.4, 2.5))
        self.noise_level = float(np.clip(noise_level, 0.0, 1.0))
        self.fm_depth = float(np.clip(fm_depth, 0.0, 6.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "formant_shift": ParameterSpec(
                name="formant_shift",
                default=float(self.formant_shift),
                min_value=0.4,
                max_value=2.5,
            ),
            "noise_level": ParameterSpec(
                name="noise_level",
                default=float(self.noise_level),
                min_value=0.0,
                max_value=1.0,
            ),
            "fm_depth": ParameterSpec(
                name="fm_depth",
                default=float(self.fm_depth),
                min_value=0.0,
                max_value=6.0,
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
        base_formants = (280.0, 540.0, 880.0, 1320.0, 1950.0, 2650.0, 3400.0, 4600.0)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            voiced = np.zeros(n_len, dtype=np.float64)
            mod = np.sin(2.0 * np.pi * freq * t)
            for idx, f_hz in enumerate(base_formants):
                target_f = min(SAMPLE_RATE * 0.42, f_hz * self.formant_shift)
                harm = max(1.0, round(target_f / max(20.0, freq))) * freq
                voiced += np.sin(2.0 * np.pi * harm * t + self.fm_depth * mod) / (
                    1.0 + 0.35 * idx
                )
            noise_sig = np.zeros(n_len, dtype=np.float64)
            if self.noise_level > 1e-4:
                white = rng.standard_normal(n_len)
                for idx, f_hz in enumerate(base_formants):
                    fc = min(SAMPLE_RATE * 0.42, f_hz * self.formant_shift)
                    noise_sig += _sosfilt(
                        _biquad_bandpass_sos(fc, 6.0), white, axis=0
                    ) / (1.0 + 0.3 * idx)
            sig = voiced * 0.25 + noise_sig * (self.noise_level * 0.35)
            _mix_voice(
                out, (sig * env * vel * 0.45 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 15. ChordWavetableSynth


class ChordWavetableSynth(_AquanodeBaseSynth):
    """16-voice chord-stacked wavetable engine with inversion & voicing spread."""

    def __init__(
        self,
        *,
        chord_intervals: Sequence[int] = (0, 3, 7, 10, 14),
        inversion: int = 0,
        voicing_spread: float = 0.75,
        table: str = "organ",
        cutoff_hz: float = 4200.0,
        attack_s: float = 0.02,
        decay_s: float = 0.35,
        sustain: float = 0.75,
        release_s: float = 0.45,
        output_gain: float = 0.85,
    ) -> None:
        self.chord_intervals = tuple(int(i) for i in chord_intervals) or (0,)
        self.inversion = int(inversion)
        self.voicing_spread = float(np.clip(voicing_spread, 0.0, 1.0))
        self.table = str(table)
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "inversion": ParameterSpec(
                name="inversion",
                default=float(self.inversion),
                min_value=0.0,
                max_value=4.0,
            ),
            "voicing_spread": ParameterSpec(
                name="voicing_spread",
                default=float(self.voicing_spread),
                min_value=0.0,
                max_value=1.0,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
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
        wt = _build_wavetable(self.table)
        ivs = list(self.chord_intervals)
        for _ in range(self.inversion % max(1, len(ivs))):
            ivs.append(ivs.pop(0) + 12)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            stereo = np.zeros((2, n_len), dtype=np.float64)
            pans = (
                np.linspace(-self.voicing_spread, self.voicing_spread, len(ivs))
                if len(ivs) > 1
                else np.array([0.0])
            )
            for iv, pan in zip(ivs, pans, strict=True):
                f = freq * (2.0 ** (iv / 12.0))
                sig = _lookup_table(wt, f * t)
                stereo[0] += sig * math.cos((pan + 1.0) * 0.25 * math.pi)
                stereo[1] += sig * math.sin((pan + 1.0) * 0.25 * math.pi)
            _mix_voice(
                out,
                (
                    stereo
                    / math.sqrt(max(1, len(ivs)))
                    * env[np.newaxis, :]
                    * (vel * 0.34 * self.output_gain)
                ).astype(np.float32),
                s0,
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 16. AdditiveWavetableSynth


class AdditiveWavetableSynth(_AquanodeBaseSynth):
    """Direct harmonic-spectrum-to-wavetable synthesizer."""

    def __init__(
        self,
        *,
        harmonics: Sequence[float] = (1.0, 0.6, 0.45, 0.25, 0.3, 0.12, 0.18, 0.08),
        cutoff_hz: float = 6000.0,
        attack_s: float = 0.01,
        decay_s: float = 0.3,
        sustain: float = 0.72,
        release_s: float = 0.3,
        output_gain: float = 0.85,
    ) -> None:
        self.harmonics = tuple(float(h) for h in harmonics) or (1.0,)
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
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
        x = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
        wt = np.zeros_like(x)
        for idx, amp in enumerate(self.harmonics, start=1):
            wt += amp * np.sin(idx * x)
        wt /= max(float(np.max(np.abs(wt))), 1e-6)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            sig = _lookup_table(wt, freq * t)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 17. WavetableMorphSynth


WAVETABLE_MORPH_MODES: tuple[str, ...] = (
    "crossfade",
    "spectral",
    "log_spectral",
    "cepstral",
    "partial",
    "diff",
    "ring",
    "odd_even",
)


class WavetableMorphSynth(_AquanodeBaseSynth):
    """Dual-table morph synthesizer supporting 8 spectral/time-domain morph modes."""

    def __init__(
        self,
        *,
        table_a: str = "saw",
        table_b: str = "bell",
        morph_mode: str = "spectral",
        morph: float = 0.5,
        cutoff_hz: float = 5500.0,
        attack_s: float = 0.012,
        decay_s: float = 0.3,
        sustain: float = 0.72,
        release_s: float = 0.35,
        output_gain: float = 0.85,
    ) -> None:
        mm = str(morph_mode).strip().lower()
        if mm not in WAVETABLE_MORPH_MODES:
            raise ParameterValidationError(
                f"WavetableMorphSynth morph_mode must be one of {WAVETABLE_MORPH_MODES}, got {morph_mode!r}"
            )
        self.table_a = str(table_a)
        self.table_b = str(table_b)
        self.morph_mode = mm
        self.morph = float(np.clip(morph, 0.0, 1.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "morph": ParameterSpec(
                name="morph", default=float(self.morph), min_value=0.0, max_value=1.0
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=120.0,
                max_value=18000.0,
                unit="Hz",
            ),
        }

    def _build_morphed_table(self) -> np.ndarray:
        a = _build_wavetable(self.table_a, size=256)
        b = _build_wavetable(self.table_b, size=256)
        m = self.morph
        if self.morph_mode == "crossfade":
            res = (1.0 - m) * a + m * b
        elif self.morph_mode == "diff":
            res = (1.0 - m) * a + m * (a - b)
        elif self.morph_mode == "ring":
            res = (1.0 - m) * a + m * (a * b)
        else:
            fa = np.fft.rfft(a)
            fb = np.fft.rfft(b)
            ma, pa = np.abs(fa), np.angle(fa)
            mb, pb = np.abs(fb), np.angle(fb)
            ph = (1.0 - m) * pa + m * pb
            if self.morph_mode == "spectral":
                mag = (1.0 - m) * ma + m * mb
            elif self.morph_mode == "log_spectral":
                mag = np.exp((1.0 - m) * np.log(ma + 1e-6) + m * np.log(mb + 1e-6))
            elif self.morph_mode == "cepstral":
                ca = np.fft.irfft(np.log(ma + 1e-5))
                cb = np.fft.irfft(np.log(mb + 1e-5))
                mag = np.exp(np.real(np.fft.rfft((1.0 - m) * ca + m * cb)))
            elif self.morph_mode == "partial":
                cut = max(1, int(m * ma.size))
                mag = np.where(np.arange(ma.size) < cut, mb, ma)
            else:  # odd_even
                idx = np.arange(ma.size)
                mag = np.where(
                    idx % 2 == 1, (1.0 - m) * ma + m * mb, m * ma + (1.0 - m) * mb
                )
            res = np.fft.irfft(mag * np.exp(1j * ph), n=a.size)
        peak = float(np.max(np.abs(res))) if res.size else 1.0
        return res / max(peak, 1e-6)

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
        wt = self._build_morphed_table()
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            sig = _lookup_table(wt, freq * t)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 18. WavefoldSynth


class WavefoldSynth(_AquanodeBaseSynth):
    """West-Coast Buchla-style FM + multi-stage wavefolder + low-pass gate."""

    def __init__(
        self,
        *,
        fold_amount: float = 2.8,
        fm_ratio: float = 1.5,
        fm_index: float = 0.8,
        lpg_decay_s: float = 0.28,
        attack_s: float = 0.004,
        release_s: float = 0.25,
        output_gain: float = 0.85,
    ) -> None:
        self.fold_amount = float(np.clip(fold_amount, 1.0, 10.0))
        self.fm_ratio = max(0.25, float(fm_ratio))
        self.fm_index = float(np.clip(fm_index, 0.0, 5.0))
        self.lpg_decay_s = max(0.02, float(lpg_decay_s))
        self.attack_s = max(0.001, float(attack_s))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fold_amount": ParameterSpec(
                name="fold_amount",
                default=float(self.fold_amount),
                min_value=1.0,
                max_value=10.0,
            ),
            "fm_ratio": ParameterSpec(
                name="fm_ratio",
                default=float(self.fm_ratio),
                min_value=0.25,
                max_value=8.0,
            ),
            "fm_index": ParameterSpec(
                name="fm_index",
                default=float(self.fm_index),
                min_value=0.0,
                max_value=5.0,
            ),
            "lpg_decay_s": ParameterSpec(
                name="lpg_decay_s",
                default=float(self.lpg_decay_s),
                min_value=0.02,
                max_value=4.0,
                unit="s",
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            os_factor = 4 if (n_len >= 16 and freq > 350.0) else 1
            sr_os = float(SAMPLE_RATE * os_factor)
            t_os = np.arange(n_len * os_factor, dtype=np.float64) / sr_os
            lpg_os = np.exp(-t_os / self.lpg_decay_s)
            fm_s = _nyquist_fm_scale(freq, freq * self.fm_ratio, self.fm_index)
            raw_os = np.sin(
                2.0 * np.pi * freq * t_os
                + (self.fm_index * fm_s)
                * lpg_os
                * np.sin(2.0 * np.pi * freq * self.fm_ratio * t_os)
            )
            fold_eff = 1.0 + (self.fold_amount - 1.0) * _nyquist_fm_scale(
                freq, freq, self.fold_amount * 1.5
            )
            folded_os = np.sin(
                raw_os * (1.0 + (fold_eff - 1.0) * lpg_os) * (0.5 * math.pi)
            )
            folded = _decimate_os(folded_os, n_len, os_factor)
            env = _adsr(
                n_len, gate, self.attack_s, self.lpg_decay_s, 0.25, self.release_s
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (folded * env * vel * 0.36 * self.output_gain).astype(np.float32),
                s0,
            )
        out = _apply_liquid_lowpass(out, 3200.0, 0.2, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 19. SyncOscSynth


class SyncOscSynth(_AquanodeBaseSynth):
    """Hard-sync master/slave oscillator with pitch-envelope sweep."""

    def __init__(
        self,
        *,
        slave_ratio: float = 2.5,
        sweep_amount: float = 3.0,
        sweep_decay_s: float = 0.22,
        cutoff_hz: float = 5200.0,
        attack_s: float = 0.006,
        decay_s: float = 0.3,
        sustain: float = 0.7,
        release_s: float = 0.25,
        output_gain: float = 0.85,
    ) -> None:
        self.slave_ratio = float(np.clip(slave_ratio, 1.0, 8.0))
        self.sweep_amount = float(np.clip(sweep_amount, 0.0, 8.0))
        self.sweep_decay_s = max(0.01, float(sweep_decay_s))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "slave_ratio": ParameterSpec(
                name="slave_ratio",
                default=float(self.slave_ratio),
                min_value=1.0,
                max_value=8.0,
            ),
            "sweep_amount": ParameterSpec(
                name="sweep_amount",
                default=float(self.sweep_amount),
                min_value=0.0,
                max_value=8.0,
            ),
            "sweep_decay_s": ParameterSpec(
                name="sweep_decay_s",
                default=float(self.sweep_decay_s),
                min_value=0.01,
                max_value=4.0,
                unit="s",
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            ratio_t = self.slave_ratio + self.sweep_amount * np.exp(
                -t / self.sweep_decay_s
            )
            sig = polyblep_hard_sync_saw_os(
                freq,
                freq * ratio_t,
                n_len,
                oversample=4 if n_len >= 8 else 1,
                sample_rate=SAMPLE_RATE,
            )
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float32, copy=False)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (sig * env * np.float32(vel * 0.32 * self.output_gain)),
                s0,
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.25, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 20. WarpOscSynth


WARP_OSC_MODES: tuple[str, ...] = (
    "bend",
    "sync",
    "asym",
    "quantize",
    "fold",
    "squeeze",
    "pulse",
)


class WarpOscSynth(_AquanodeBaseSynth):
    """7-mode phase-warping oscillator with stereo unison."""

    def __init__(
        self,
        *,
        warp_mode: str = "bend",
        warp_amount: float = 0.5,
        unison_voices: int = 3,
        detune_cents: float = 14.0,
        cutoff_hz: float = 5500.0,
        attack_s: float = 0.01,
        decay_s: float = 0.3,
        sustain: float = 0.72,
        release_s: float = 0.3,
        output_gain: float = 0.85,
    ) -> None:
        wm = str(warp_mode).strip().lower()
        if wm not in WARP_OSC_MODES:
            raise ParameterValidationError(
                f"WarpOscSynth warp_mode must be one of {WARP_OSC_MODES}, got {warp_mode!r}"
            )
        self.warp_mode = wm
        self.warp_amount = float(np.clip(warp_amount, 0.0, 1.0))
        self.unison_voices = max(1, min(7, int(unison_voices)))
        self.detune_cents = float(np.clip(detune_cents, 0.0, 60.0))
        self.cutoff_hz = float(np.clip(cutoff_hz, 120.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.001, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.002, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "warp_amount": ParameterSpec(
                name="warp_amount",
                default=float(self.warp_amount),
                min_value=0.0,
                max_value=1.0,
            ),
            "unison_voices": ParameterSpec(
                name="unison_voices",
                default=float(self.unison_voices),
                min_value=1.0,
                max_value=7.0,
            ),
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=60.0,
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
        offs = (
            np.linspace(-1.0, 1.0, self.unison_voices)
            if self.unison_voices > 1
            else np.array([0.0])
        )
        from vibewhl.instruments._wavetable_bank import select_warp_oversample

        pan_l = np.array(
            [math.cos((float(off) + 1.0) * 0.25 * math.pi) for off in offs],
            dtype=np.float64,
        )
        pan_r = np.array(
            [math.sin((float(off) + 1.0) * 0.25 * math.pi) for off in offs],
            dtype=np.float64,
        )
        detune_mults = np.array(
            [2.0 ** (float(off) * self.detune_cents / 1200.0) for off in offs],
            dtype=np.float64,
        )
        sine_tbl = _padded_sine_table_f32()
        os_warp_key = (
            "pwm"
            if self.warp_mode == "asym"
            else ("fold" if self.warp_mode == "quantize" else self.warp_mode)
        )
        is_stepped_or_folded = self.warp_mode in ("quantize", "fold", "sync", "pulse")
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float32, copy=False)
            vel = float(note.velocity) / 127.0
            max_f = freq * (2.0 ** (self.detune_cents / 1200.0))
            if n_len < 8 or self.warp_amount <= 1e-4:
                os_factor = 1
            else:
                os_factor = select_warp_oversample(max_f, os_warp_key, self.warp_amount)
                if is_stepped_or_folded:
                    os_factor = max(os_factor, 8 if max_f >= 900.0 else 4)
            n_os = n_len * os_factor
            sr_os = float(SAMPLE_RATE * os_factor)
            stereo_os = vita_unison_warp_sample_f32(
                sine_tbl,
                freq * detune_mults,
                pan_l,
                pan_r,
                self.warp_mode,
                self.warp_amount,
                None,
                n_os,
                sr_os,
            )
            if os_factor > 1:
                import soxr

                down = soxr.resample(
                    np.ascontiguousarray(stereo_os.T, dtype=np.float32),
                    SAMPLE_RATE * os_factor,
                    SAMPLE_RATE,
                    quality="HQ",
                ).T.astype(np.float32, copy=False)
                if down.shape[1] < n_len:
                    down = np.pad(down, ((0, 0), (0, n_len - down.shape[1])))
                stereo = down[:, :n_len]
            else:
                stereo = stereo_os
            stereo *= env[np.newaxis, :] * np.float32(
                vel * 0.34 * self.output_gain / math.sqrt(self.unison_voices)
            )
            _mix_voice(out, stereo, s0)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 21. SoftPadSynth


class SoftPadSynth(_AquanodeBaseSynth):
    """Lush detuned pad engine with slow filter drift and stereo air."""

    def __init__(
        self,
        *,
        detune_cents: float = 16.0,
        air_level: float = 0.08,
        cutoff_hz: float = 2200.0,
        chorus_mix: float = 0.55,
        attack_s: float = 0.18,
        decay_s: float = 0.5,
        sustain: float = 0.85,
        release_s: float = 0.65,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.detune_cents = float(np.clip(detune_cents, 0.0, 50.0))
        self.air_level = float(np.clip(air_level, 0.0, 0.5))
        self.cutoff_hz = float(np.clip(cutoff_hz, 200.0, 12000.0))
        self.chorus_mix = float(np.clip(chorus_mix, 0.0, 1.0))
        self.attack_s = max(0.005, float(attack_s))
        self.decay_s = max(0.01, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.01, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune_cents": ParameterSpec(
                name="detune_cents",
                default=float(self.detune_cents),
                min_value=0.0,
                max_value=50.0,
                unit="cents",
            ),
            "air_level": ParameterSpec(
                name="air_level",
                default=float(self.air_level),
                min_value=0.0,
                max_value=0.5,
            ),
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=200.0,
                max_value=12000.0,
                unit="Hz",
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
            notes, tl, total, self.release_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_len, gate, self.attack_s, self.decay_s, self.sustain, self.release_s
            )
            vel = float(note.velocity) / 127.0
            stereo = np.zeros((2, n_len), dtype=np.float64)
            for idx, r in enumerate((-1.0, -0.35, 0.35, 1.0)):
                f = freq * (2.0 ** (r * self.detune_cents / 1200.0))
                w = 0.65 * _osc_wave(
                    2.0 * np.pi * f * t + idx, "saw"
                ) + 0.35 * _osc_wave(2.0 * np.pi * f * t, "triangle")
                stereo[0] += w * math.cos((r + 1.0) * 0.25 * math.pi)
                stereo[1] += w * math.sin((r + 1.0) * 0.25 * math.pi)
            if self.air_level > 1e-4:
                air = _sosfilt(
                    _biquad_highpass_sos(4500.0, 0.707),
                    rng.standard_normal((2, n_len)),
                    axis=1,
                )
                stereo += air * self.air_level
            _mix_voice(
                out,
                (stereo * env[np.newaxis, :] * (vel * 0.22 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=4)
        out = _apply_stereo_chorus(out, rate_hz=0.35, depth_ms=7.0, mix=self.chorus_mix)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 22. SummerWindsSynth


class SummerWindsSynth(_AquanodeBaseSynth):
    """Wind-bell / chime modal resonance + gentle breeze noise synthesizer."""

    def __init__(
        self,
        *,
        breeze_level: float = 0.12,
        shimmer: float = 0.55,
        decay_s: float = 1.4,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.breeze_level = float(np.clip(breeze_level, 0.0, 0.6))
        self.shimmer = float(np.clip(shimmer, 0.0, 1.0))
        self.decay_s = max(0.1, float(decay_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.decay_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "breeze_level": ParameterSpec(
                name="breeze_level",
                default=float(self.breeze_level),
                min_value=0.0,
                max_value=0.6,
            ),
            "shimmer": ParameterSpec(
                name="shimmer",
                default=float(self.shimmer),
                min_value=0.0,
                max_value=1.0,
            ),
            "decay_s": ParameterSpec(
                name="decay_s",
                default=float(self.decay_s),
                min_value=0.1,
                max_value=6.0,
                unit="s",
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
        # Tubular chime / wind-bell inharmonic modal ratios
        modes = ((1.0, 1.0), (2.756, 0.55), (5.404, 0.35), (8.933, 0.2))
        for note, s0, _gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.decay_s, tuning=tuning, cc_events=cc_events
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            sig = np.zeros(n_len, dtype=np.float64)
            for idx, (ratio, amp) in enumerate(modes):
                f = freq * ratio
                if f > SAMPLE_RATE * 0.44:
                    continue
                m_dec = self.decay_s / (1.0 + 0.55 * idx)
                sig += (
                    (amp * (0.5 + 0.5 * self.shimmer if idx > 0 else 1.0))
                    * np.exp(-t / m_dec)
                    * np.sin(2.0 * np.pi * f * t)
                )
            vel = float(note.velocity) / 127.0
            pan = float(rng.uniform(-0.65, 0.65))
            _mix_voice(
                out,
                (sig * vel * 0.28 * self.output_gain).astype(np.float32),
                s0,
                pan=pan,
            )
        if self.breeze_level > 1e-4 and total >= 16:
            t_all = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
            breeze = _sosfilt(
                _biquad_bandpass_sos(950.0, 2.2),
                rng.standard_normal((2, total)),
                axis=1,
            )
            gust = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.28 * t_all)
            out += (
                breeze
                * gust[np.newaxis, :]
                * (self.breeze_level * 0.25 * self.output_gain)
            ).astype(np.float32)
        return self._finalize(out, cc_events, tl, total)


__all__ = [
    "CZ_SHAPES",
    "WARP_OSC_MODES",
    "WAVETABLE_MORPH_MODES",
    "AM20Synth",
    "AdditiveKeysSynth",
    "AdditiveWavetableSynth",
    "AquaVibrioSynth",
    "AquanovaSynth",
    "AquatiqueSynth",
    "ChordWavetableSynth",
    "DualVCOSynth",
    "FormantFMSynth",
    "GrowlSynth",
    "PhaseDistortSynth",
    "PhizmoSynth",
    "ReflexSynth",
    "SoftPadSynth",
    "SummerWindsSynth",
    "SupersawSynth",
    "SyncOscSynth",
    "VirtualK5Synth",
    "VitaSynth",
    "WarpOscSynth",
    "WavefoldSynth",
    "WavetableMorphSynth",
]
