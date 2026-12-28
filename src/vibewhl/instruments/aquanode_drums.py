"""Aquanode Drums, Samplers & Resynthesis Engines (15 clean-room pure-Python/NumPy/SciPy instruments).

Includes calibrated Acid 303, 16-voice TR-808 & TR-909, 9-engine AquaDrumkit,
8-lane procedural CoveGroove, DrumResynthesizer, 4-corner XY DrumMorpher,
GrainFreeze, Granulate, FrequencyDrawer, 6-mode SampleFoundry, MultipartSampler,
RawDataSynth, SlicerSynth, and PhraseMakerSynth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _rbj_lowpass_sos,
    apply_onset_micro_ramp,
    oversampled_saturate,
    polyblep_square_bank_os,
)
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
    _biquad_highpass_sos,
    _render_note_spans,
)
from vibewhl.instruments.protocol import ParameterSpec

# ------------------------------------------------------------------ Shared Drum / Sampler Helpers


def _default_procedural_source(
    duration_s: float = 1.0, *, seed: int = 42
) -> np.ndarray:
    """Build a rich deterministic stereo source buffer for sampler/granular defaults."""
    n = max(64, int(duration_s * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    # Harmonic chord + rhythmic transient pulses so slicers & granular engines shine
    sig_l = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 660.0 * t)
    )
    sig_r = (
        0.35 * np.sin(2.0 * np.pi * 220.8 * t + 0.3)
        + 0.25 * np.sin(2.0 * np.pi * 329.4 * t + 0.5)
        + 0.2 * np.sin(2.0 * np.pi * 441.2 * t + 0.2)
        + 0.12 * np.sin(2.0 * np.pi * 554.37 * t)
    )
    # Add 4 percussive transients across the buffer
    for k in range(4):
        idx = int(k * n / 4)
        burst_n = min(int(0.06 * SAMPLE_RATE), n - idx)
        tb = np.arange(burst_n, dtype=np.float64) / float(SAMPLE_RATE)
        hit = np.exp(-tb / 0.018) * (
            np.sin(2.0 * np.pi * (140.0 + 40.0 * k) * tb)
            + 0.3 * rng.standard_normal(burst_n)
        )
        sig_l[idx : idx + burst_n] += hit * 0.45
        sig_r[idx : idx + burst_n] += hit * 0.45
    return np.vstack([sig_l, sig_r]).astype(np.float32)


def _coerce_source_stereo(
    source: AudioBuffer | np.ndarray | None, seed: int = 42
) -> np.ndarray:
    if source is None:
        return _default_procedural_source(1.0, seed=seed)
    if isinstance(source, AudioBuffer):
        return source.data.astype(np.float32, copy=False)
    arr = np.asarray(source, dtype=np.float32)
    if arr.ndim == 1:
        return np.vstack([arr, arr])
    if arr.ndim == 2 and arr.shape[0] == 2:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr.T
    return _default_procedural_source(1.0, seed=seed)


def _synth_drum_hit(
    voice_kind: str,
    n_samples: int,
    *,
    pitch_scale: float = 1.0,
    decay_scale: float = 1.0,
    tone: float = 0.5,
    rng: np.random.Generator,
) -> np.ndarray:
    """Clean-room analog/hybrid drum voice synthesizer used across 808/909/AquaDrumkit."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE)
    k = voice_kind.lower()
    if k in ("kick", "bd", "kick_808", "kick_909", "snap_kick"):
        f0 = (165.0 if k == "snap_kick" else 145.0) * pitch_scale
        f1 = (46.0 if "808" in k else 52.0) * pitch_scale
        tau_p = 0.022 if k == "snap_kick" else 0.038
        tau_a = (0.38 if "808" in k else 0.24) * decay_scale
        freq_t = f1 + (f0 - f1) * np.exp(-t / tau_p)
        phase = 2.0 * np.pi * np.cumsum(freq_t) / float(SAMPLE_RATE)
        body = np.sin(phase) * np.exp(-t / tau_a)
        click = (
            np.exp(-t / 0.004)
            * (0.45 if k in ("snap_kick", "kick_909") else 0.2)
            * rng.standard_normal(n_samples)
        )
        drv = np.float32(1.2 + 0.8 * tone)
        raw = oversampled_saturate(
            body + click,
            lambda s: np.tanh(s * drv),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        )
        return apply_onset_micro_ramp(raw, ramp_ms=0.8, sample_rate=SAMPLE_RATE).astype(
            np.float64
        )
    if k in ("snare", "sd", "snare_808", "snare_909"):
        tau_a = 0.16 * decay_scale
        body = (
            np.sin(2.0 * np.pi * (185.0 * pitch_scale) * t)
            + 0.55 * np.sin(2.0 * np.pi * (330.0 * pitch_scale) * t)
        ) * np.exp(-t / (0.09 * decay_scale))
        noise = _sosfilt(
            _biquad_highpass_sos(1400.0 + 1600.0 * tone, 0.8),
            rng.standard_normal(n_samples),
            axis=0,
        )
        raw = oversampled_saturate(
            body * 0.65 + noise * np.exp(-t / tau_a) * 0.75,
            lambda s: np.tanh(s * np.float32(1.2)),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        )
        return apply_onset_micro_ramp(raw, ramp_ms=0.8, sample_rate=SAMPLE_RATE).astype(
            np.float64
        )
    if k in ("clap", "cp", "snappy_clap"):
        # Multi-burst handclap envelope (3 micro-bursts + tail)
        env = np.exp(-t / (0.14 * decay_scale))
        burst = np.zeros(n_samples, dtype=np.float64)
        for ms in (0.0, 9.5, 19.0):
            i0 = int(ms * 0.001 * SAMPLE_RATE)
            if i0 < n_samples:
                tb = np.arange(n_samples - i0, dtype=np.float64) / float(SAMPLE_RATE)
                burst[i0:] += np.exp(-tb / 0.008)
        noise = _sosfilt(
            _biquad_bandpass_sos(1350.0 + 600.0 * tone, 1.6),
            rng.standard_normal(n_samples),
            axis=0,
        )
        raw = oversampled_saturate(
            noise * (0.55 * burst + 0.55 * env),
            lambda s: np.tanh(s * np.float32(1.6)),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        )
        return apply_onset_micro_ramp(raw, ramp_ms=0.8, sample_rate=SAMPLE_RATE).astype(
            np.float64
        )
    if k in ("hats", "ch", "oh", "snip_hats", "cymbal", "ride", "crash"):
        # 6 inharmonic metallic band-limited square oscillators + highpass
        ratios = (1.0, 1.342, 1.618, 2.053, 2.571, 3.194)
        base_f = 320.0 * pitch_scale
        metal = polyblep_square_bank_os(
            [base_f * r for r in ratios],
            n_samples,
            oversample=4,
            sample_rate=SAMPLE_RATE,
        ).astype(np.float64)
        metal = _sosfilt(
            _biquad_highpass_sos(5200.0 + 2500.0 * tone, 0.8), metal / 6.0, axis=0
        )
        tau = (0.045 if k in ("ch", "hats", "snip_hats") else 0.35) * decay_scale
        return apply_onset_micro_ramp(
            metal * np.exp(-t / tau) * 0.9, ramp_ms=0.8, sample_rate=SAMPLE_RATE
        ).astype(np.float64)
    if k in ("rim", "clack", "clave", "cowbell", "cb"):
        f_a = (540.0 if k in ("cowbell", "cb") else 1650.0) * pitch_scale
        f_b = (800.0 if k in ("cowbell", "cb") else 2480.0) * pitch_scale
        sig = polyblep_square_bank_os(
            (f_a, f_b),
            n_samples,
            weights=(1.0, 0.7),
            oversample=4,
            sample_rate=SAMPLE_RATE,
        ).astype(np.float64)
        sig = _sosfilt(_biquad_bandpass_sos(f_a * 1.3, 2.2), sig, axis=0)
        return apply_onset_micro_ramp(
            sig * np.exp(-t / (0.08 * decay_scale)) * 0.75,
            ramp_ms=0.8,
            sample_rate=SAMPLE_RATE,
        ).astype(np.float64)
    if k in ("tom", "lt", "mt", "ht", "conga", "modal_drum"):
        f0 = (120.0 if k == "lt" else 170.0 if k == "mt" else 235.0) * pitch_scale
        freq_t = f0 * (1.0 + 0.45 * np.exp(-t / 0.025))
        ph = 2.0 * np.pi * np.cumsum(freq_t) / float(SAMPLE_RATE)
        sig = np.sin(ph) + 0.25 * np.sin(1.59 * ph) + 0.14 * np.sin(2.14 * ph)
        return apply_onset_micro_ramp(
            sig * np.exp(-t / (0.22 * decay_scale)) * 0.85,
            ramp_ms=0.8,
            sample_rate=SAMPLE_RATE,
        ).astype(np.float64)
    # Fallback maraca/shaker
    noise = _sosfilt(
        _biquad_highpass_sos(4200.0, 0.9), rng.standard_normal(n_samples), axis=0
    )
    return apply_onset_micro_ramp(
        noise * np.exp(-t / (0.05 * decay_scale)) * 0.7,
        ramp_ms=0.8,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float64)


# ------------------------------------------------------------------ 1. Acid303Synth


class Acid303Synth(_AquanodeBaseSynth):
    """Calibrated 303 bassline with 18 dB/oct diode-ladder filter, slide, and accent."""

    def __init__(
        self,
        *,
        waveform: str = "saw",
        cutoff_hz: float = 650.0,
        resonance: float = 0.65,
        env_mod: float = 0.75,
        decay_s: float = 0.22,
        accent: float = 0.6,
        slide_ms: float = 45.0,
        drive: float = 1.8,
        output_gain: float = 0.85,
    ) -> None:
        self.waveform = "square" if str(waveform).strip().lower() == "square" else "saw"
        self.cutoff_hz = float(np.clip(cutoff_hz, 80.0, 8000.0))
        self.resonance = float(np.clip(resonance, 0.0, 0.94))
        self.env_mod = float(np.clip(env_mod, 0.0, 1.0))
        self.decay_s = float(np.clip(decay_s, 0.04, 2.0))
        self.accent = float(np.clip(accent, 0.0, 1.0))
        self.slide_ms = float(np.clip(slide_ms, 0.0, 180.0))
        self.drive = float(np.clip(drive, 0.5, 6.0))
        self.output_gain = float(output_gain)
        self._default_release_s = 0.08

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=80.0,
                max_value=8000.0,
                unit="Hz",
            ),
            "resonance": ParameterSpec(
                name="resonance",
                default=float(self.resonance),
                min_value=0.0,
                max_value=0.94,
            ),
            "env_mod": ParameterSpec(
                name="env_mod",
                default=float(self.env_mod),
                min_value=0.0,
                max_value=1.0,
            ),
            "accent": ParameterSpec(
                name="accent", default=float(self.accent), min_value=0.0, max_value=1.0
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
        ordered = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
        prev_freq: float | None = None
        for note, s0, gate, n_len, freq in _render_note_spans(
            ordered, tl, total, self._default_release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            if prev_freq is not None and self.slide_ms > 1.0:
                tau_s = self.slide_ms * 0.001
                freq_t = freq + (prev_freq - freq) * np.exp(-t / tau_s)
            else:
                freq_t = np.full(n_len, freq, dtype=np.float64)
            prev_freq = freq
            phase = np.remainder(np.cumsum(freq_t) / float(SAMPLE_RATE), 1.0)
            dt = np.clip(freq_t / float(SAMPLE_RATE), 1e-6, 0.49)
            from vibewhl.instruments.aquanode_synths import _polyblep_2nd

            if self.waveform == "saw":
                osc = (2.0 * phase - 1.0) - _polyblep_2nd(phase, dt)
            else:
                osc = (
                    np.where(phase < 0.5, 1.0, -1.0)
                    + _polyblep_2nd(phase, dt)
                    - _polyblep_2nd(np.remainder(phase + 0.5, 1.0), dt)
                )
            is_accent = int(note.velocity) >= 105
            acc_boost = 1.0 + (0.65 * self.accent if is_accent else 0.0)
            amp_env = _adsr(
                n_len,
                gate,
                0.003,
                self.decay_s * (0.65 if is_accent else 1.0),
                0.35,
                0.05,
            )
            # 18 dB/oct diode-ladder approximation: 2-pole resonant + 1-pole bright sweep
            eff_fc = min(
                14000.0, self.cutoff_hz * (1.0 + 3.2 * self.env_mod * acc_boost)
            )
            q = 0.75 + 6.5 * (self.resonance**1.5)
            y = _sosfilt(_rbj_lowpass_sos(eff_fc, q), osc, axis=0)
            eff_drive = float(self.drive * acc_boost)
            if eff_drive > 1.01:
                from vibewhl.core.dsp import oversampled_process

                drv = np.float32(eff_drive)

                def _sat_303(s: np.ndarray, d: np.float32 = drv) -> np.ndarray:
                    return np.tanh(s * d).astype(np.float32)

                y = oversampled_process(
                    y.astype(np.float32)[np.newaxis, :],
                    _sat_303,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    quality="MQ",
                    frames_first=True,
                    chunk_size=65536,
                )[0].astype(np.float64)
            else:
                y = np.tanh(y * eff_drive)
            y = _sosfilt(_rbj_lowpass_sos(max(120.0, eff_fc * 0.72), 0.707), y, axis=0)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (y * amp_env * vel * 0.39 * self.output_gain).astype(np.float32),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 2. Drum808Synth


DRUM808_VOICES: tuple[str, ...] = (
    "kick_808",
    "rim",
    "snare_808",
    "clap",
    "snare_808",
    "lt",
    "ch",
    "lt",
    "ch",
    "mt",
    "oh",
    "mt",
    "ht",
    "crash",
    "ht",
    "cowbell",
)


class _UnpitchedStudioDrumBase(_AquanodeBaseSynth):
    """Base for unpitched pad-mapped drum machines declaring pitch_bends/tuning opt-out."""

    def render_capabilities(self) -> dict[str, bool]:
        return {
            "cc_events": True,
            "pitch_bends": False,
            "param_automation": True,
            "tuning": False,
        }


class Drum808Synth(_UnpitchedStudioDrumBase):
    """16 classic analog-modeled TR-808 drum voices mapped across MIDI notes."""

    def __init__(
        self,
        *,
        decay: float = 1.0,
        tone: float = 0.5,
        seed: int = 808,
        output_gain: float = 0.88,
    ) -> None:
        self.decay = float(np.clip(decay, 0.25, 2.5))
        self.tone = float(np.clip(tone, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.5

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "decay": ParameterSpec(
                name="decay", default=float(self.decay), min_value=0.25, max_value=2.5
            ),
            "tone": ParameterSpec(
                name="tone", default=float(self.tone), min_value=0.0, max_value=1.0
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
        hit_len = int(0.45 * SAMPLE_RATE)
        for note in notes:
            s0 = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            if s0 >= total:
                continue
            n_len = min(hit_len, total - s0)
            v_idx = (int(note.pitch) - 36) % len(DRUM808_VOICES)
            sig = _synth_drum_hit(
                DRUM808_VOICES[v_idx],
                n_len,
                decay_scale=self.decay,
                tone=self.tone,
                rng=rng,
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.65 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 3. Drum909Synth


DRUM909_VOICES: tuple[str, ...] = (
    "kick_909",
    "rim",
    "snare_909",
    "clap",
    "snare_909",
    "lt",
    "ch",
    "lt",
    "ch",
    "mt",
    "oh",
    "mt",
    "ht",
    "crash",
    "ht",
    "ride",
)


class Drum909Synth(_UnpitchedStudioDrumBase):
    """16 classic hybrid TR-909 drum voices mapped across MIDI notes."""

    def __init__(
        self,
        *,
        decay: float = 1.0,
        punch: float = 0.65,
        seed: int = 909,
        output_gain: float = 0.88,
    ) -> None:
        self.decay = float(np.clip(decay, 0.25, 2.5))
        self.punch = float(np.clip(punch, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.45

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "decay": ParameterSpec(
                name="decay", default=float(self.decay), min_value=0.25, max_value=2.5
            ),
            "punch": ParameterSpec(
                name="punch", default=float(self.punch), min_value=0.0, max_value=1.0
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
        hit_len = int(0.42 * SAMPLE_RATE)
        for note in notes:
            s0 = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            if s0 >= total:
                continue
            n_len = min(hit_len, total - s0)
            v_idx = (int(note.pitch) - 36) % len(DRUM909_VOICES)
            sig = _synth_drum_hit(
                DRUM909_VOICES[v_idx],
                n_len,
                decay_scale=self.decay,
                tone=self.punch,
                rng=rng,
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.65 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 4. AquaDrumkitSynth


AQUA_DRUMKIT_ENGINES: tuple[str, ...] = (
    "kick",
    "snap_kick",
    "snare",
    "clap",
    "snappy_clap",
    "clack",
    "hats",
    "snip_hats",
    "modal_drum",
)


class AquaDrumkitSynth(_UnpitchedStudioDrumBase):
    """9-engine synthesized drumkit (`kick`, `snap_kick`, `snare`, `clap`, `snappy_clap`, `clack`, `hats`, `snip_hats`, `modal_drum`)."""

    def __init__(
        self,
        *,
        engine: str | None = None,
        decay: float = 1.0,
        tone: float = 0.55,
        seed: int = 42,
        output_gain: float = 0.88,
    ) -> None:
        if engine is not None:
            e = str(engine).strip().lower()
            if e not in AQUA_DRUMKIT_ENGINES:
                raise ParameterValidationError(
                    f"AquaDrumkitSynth engine must be one of {AQUA_DRUMKIT_ENGINES}, got {engine!r}"
                )
            self.engine: str | None = e
        else:
            self.engine = None
        self.decay = float(np.clip(decay, 0.25, 2.5))
        self.tone = float(np.clip(tone, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.45

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "decay": ParameterSpec(
                name="decay", default=float(self.decay), min_value=0.25, max_value=2.5
            ),
            "tone": ParameterSpec(
                name="tone", default=float(self.tone), min_value=0.0, max_value=1.0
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
        hit_len = int(0.4 * SAMPLE_RATE)
        for note in notes:
            s0 = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            if s0 >= total:
                continue
            n_len = min(hit_len, total - s0)
            eng = (
                self.engine
                or AQUA_DRUMKIT_ENGINES[
                    (int(note.pitch) - 36) % len(AQUA_DRUMKIT_ENGINES)
                ]
            )
            sig = _synth_drum_hit(
                eng, n_len, decay_scale=self.decay, tone=self.tone, rng=rng
            )
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.65 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 5. CoveGrooveSynth


class CoveGrooveSynth(_UnpitchedStudioDrumBase):
    """Hardgroove 8-lane procedural drum loop generator synced to tempo & seed."""

    def __init__(
        self,
        *,
        density: float = 0.65,
        swing: float = 0.08,
        drive: float = 1.4,
        seed: int = 42,
        output_gain: float = 0.88,
    ) -> None:
        self.density = float(np.clip(density, 0.1, 1.0))
        self.swing = float(np.clip(swing, 0.0, 0.4))
        self.drive = float(np.clip(drive, 0.5, 4.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.25

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "density": ParameterSpec(
                name="density",
                default=float(self.density),
                min_value=0.1,
                max_value=1.0,
            ),
            "swing": ParameterSpec(
                name="swing", default=float(self.swing), min_value=0.0, max_value=0.4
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
        rng = np.random.default_rng(self.seed)
        lanes = (
            ("kick_909", 0.0, 0.85, (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)),
            ("snap_kick", -0.1, 0.45, (0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0)),
            ("snare_909", 0.05, 0.65, (0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)),
            ("clap", 0.12, 0.5, (0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0)),
            ("hats", -0.25, 0.55, (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)),
            ("oh", 0.25, 0.4, (0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0)),
            ("clack", -0.35, 0.4, (0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0)),
            (
                "modal_drum",
                0.35,
                0.45,
                (0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0),
            ),
        )
        step_beats = 0.25
        step_idx = 0
        hit_len = int(0.22 * SAMPLE_RATE)
        while True:
            b = step_idx * step_beats + (
                self.swing * step_beats if step_idx % 2 == 1 else 0.0
            )
            s0 = int(tl.beats_to_samples(b))
            if s0 >= total:
                break
            for eng, pan, level, pat in lanes:
                fire = pat[step_idx % 16] == 1 and (
                    eng == "kick_909" or float(rng.random()) <= self.density + 0.25
                )
                if fire:
                    n_len = min(hit_len, total - s0)
                    sig = _synth_drum_hit(
                        eng, n_len, decay_scale=0.85, tone=0.6, rng=rng
                    )
                    if n_len < hit_len:
                        from vibewhl.core.dsp import apply_tail_fade_out

                        sig = apply_tail_fade_out(
                            sig, fade_ms=5.0, sample_rate=SAMPLE_RATE
                        )
                    _mix_voice(
                        out,
                        (sig * level * 0.45 * self.output_gain).astype(np.float32),
                        s0,
                        pan=pan,
                    )
            step_idx += 1
        drv_g = np.float32(self.drive)
        out = oversampled_saturate(
            out,
            lambda s: np.tanh(s * drv_g),
            oversample=4,
            sample_rate=SAMPLE_RATE,
            linear_threshold=0.05,
        ).astype(np.float32)
        from vibewhl.core.dsp import apply_tail_fade_out

        out = apply_tail_fade_out(out, fade_ms=5.0, sample_rate=SAMPLE_RATE)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 6. DrumResynthesizerSynth


class DrumResynthesizerSynth(_UnpitchedStudioDrumBase):
    """Transient + sinusoidal partials + shaped noise drum resynthesis engine."""

    def __init__(
        self,
        *,
        transient_level: float = 0.7,
        body_level: float = 0.8,
        noise_level: float = 0.45,
        decay_s: float = 0.22,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.transient_level = float(np.clip(transient_level, 0.0, 1.5))
        self.body_level = float(np.clip(body_level, 0.0, 1.5))
        self.noise_level = float(np.clip(noise_level, 0.0, 1.5))
        self.decay_s = float(np.clip(decay_s, 0.04, 1.5))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.decay_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "transient_level": ParameterSpec(
                name="transient_level",
                default=float(self.transient_level),
                min_value=0.0,
                max_value=1.5,
            ),
            "body_level": ParameterSpec(
                name="body_level",
                default=float(self.body_level),
                min_value=0.0,
                max_value=1.5,
            ),
            "noise_level": ParameterSpec(
                name="noise_level",
                default=float(self.noise_level),
                min_value=0.0,
                max_value=1.5,
            ),
            "decay_s": ParameterSpec(
                name="decay_s",
                default=float(self.decay_s),
                min_value=0.04,
                max_value=1.5,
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
        for note, s0, _gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.decay_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            # 1. Transient click
            trans = (
                np.exp(-t / 0.004) * rng.standard_normal(n_len) * self.transient_level
            )
            # 2. Modal sinusoidal partials (drum membrane Bessel ratios)
            f_base = max(55.0, min(600.0, freq * 0.5))
            body = np.zeros(n_len, dtype=np.float64)
            for idx, r in enumerate((1.0, 1.593, 2.135, 2.295)):
                body += (
                    (1.0 / (idx + 1))
                    * np.exp(-t / (self.decay_s / (1.0 + 0.4 * idx)))
                    * np.sin(2.0 * np.pi * f_base * r * t)
                )
            # 3. Shaped snare/air noise
            noise = _sosfilt(
                _biquad_bandpass_sos(2400.0, 1.2), rng.standard_normal(n_len), axis=0
            ) * np.exp(-t / (self.decay_s * 0.8))
            sig = oversampled_saturate(
                trans * 0.5
                + body * self.body_level * 0.65
                + noise * self.noise_level * 0.55,
                np.tanh,
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            )
            sig = apply_onset_micro_ramp(
                sig, ramp_ms=0.8, sample_rate=SAMPLE_RATE
            ).astype(np.float64)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 7. DrumMorpherSynth


class DrumMorpherSynth(_UnpitchedStudioDrumBase):
    """4-corner XY cepstral/spectral drum morphing between kick, snare, clap, and hat archetypes."""

    def __init__(
        self,
        *,
        morph_x: float = 0.35,
        morph_y: float = 0.25,
        decay: float = 1.0,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self.morph_x = float(np.clip(morph_x, 0.0, 1.0))
        self.morph_y = float(np.clip(morph_y, 0.0, 1.0))
        self.decay = float(np.clip(decay, 0.25, 2.5))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.4

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "morph_x": ParameterSpec(
                name="morph_x",
                default=float(self.morph_x),
                min_value=0.0,
                max_value=1.0,
            ),
            "morph_y": ParameterSpec(
                name="morph_y",
                default=float(self.morph_y),
                min_value=0.0,
                max_value=1.0,
            ),
            "decay": ParameterSpec(
                name="decay", default=float(self.decay), min_value=0.25, max_value=2.5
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
        n_hit = 16384
        # 4 corner archetypes: (0,0)=kick, (1,0)=snare, (0,1)=clap, (1,1)=hats
        c00 = _synth_drum_hit("kick_808", n_hit, decay_scale=self.decay, rng=rng)
        c10 = _synth_drum_hit("snare_909", n_hit, decay_scale=self.decay, rng=rng)
        c01 = _synth_drum_hit("clap", n_hit, decay_scale=self.decay, rng=rng)
        c11 = _synth_drum_hit("hats", n_hit, decay_scale=self.decay, rng=rng)
        # Bilinear log-spectral magnitude morph + phase blend
        x, y = self.morph_x, self.morph_y
        weights = ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y)
        specs = [np.fft.rfft(c) for c in (c00, c10, c01, c11)]
        log_mag = sum(
            w * np.log(np.abs(s) + 1e-5) for w, s in zip(weights, specs, strict=True)
        )
        ph_vec = sum(
            w * (s / (np.abs(s) + 1e-6)) for w, s in zip(weights, specs, strict=True)
        )
        morphed = np.fft.irfft(np.exp(log_mag) * np.exp(1j * np.angle(ph_vec)), n=n_hit)
        morphed /= max(float(np.max(np.abs(morphed))), 1e-6)
        from vibewhl.core.dsp import apply_tail_fade_out

        morphed = apply_onset_micro_ramp(
            morphed, ramp_ms=0.8, sample_rate=SAMPLE_RATE
        ).astype(np.float64)
        morphed = apply_tail_fade_out(
            morphed, fade_ms=5.0, sample_rate=SAMPLE_RATE
        ).astype(np.float64)
        for note in notes:
            s0 = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            if s0 >= total:
                continue
            vel = float(note.velocity) / 127.0
            n_rem = total - s0
            hit = morphed[:n_rem].copy()
            if n_rem < n_hit:
                hit = apply_tail_fade_out(
                    hit, fade_ms=5.0, sample_rate=SAMPLE_RATE
                ).astype(np.float64)
            _mix_voice(
                out,
                (hit * vel * 0.36 * self.output_gain).astype(np.float32),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 8. GrainFreezeSynth


class GrainFreezeSynth(_AquanodeBaseSynth):
    """STFT phase-vocoder freeze & scrub synthesizer."""

    def __init__(
        self,
        *,
        source: AudioBuffer | np.ndarray | None = None,
        position: float = 0.25,
        fft_size: int = 2048,
        blur: float = 0.35,
        attack_s: float = 0.04,
        release_s: float = 0.35,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self._source = _coerce_source_stereo(source, seed=seed)
        self.position = float(np.clip(position, 0.0, 1.0))
        self.fft_size = max(256, min(4096, int(fft_size)))
        self.blur = float(np.clip(blur, 0.0, 1.0))
        self.attack_s = max(0.005, float(attack_s))
        self.release_s = max(0.01, float(release_s))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "position": ParameterSpec(
                name="position",
                default=0.25,
                min_value=0.0,
                max_value=1.0,
            ),
            "blur": ParameterSpec(
                name="blur", default=0.35, min_value=0.0, max_value=1.0
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "position": ParameterSpec(
                name="position",
                default=float(self.position),
                min_value=0.0,
                max_value=1.0,
            ),
            "blur": ParameterSpec(
                name="blur", default=float(self.blur), min_value=0.0, max_value=1.0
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
        src = self._source
        n_fft = min(self.fft_size, src.shape[1])
        win = np.hanning(n_fft)
        center = int(self.position * max(0, src.shape[1] - n_fft))
        frame_l = np.fft.rfft(src[0, center : center + n_fft].astype(np.float64) * win)
        frame_r = np.fft.rfft(src[1, center : center + n_fft].astype(np.float64) * win)
        mag_l, mag_r = np.abs(frame_l), np.abs(frame_r)
        hop = max(64, n_fft // 4)
        for note, s0, gate, n_len, _freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            buf = np.zeros((2, n_len + n_fft), dtype=np.float64)
            pos = 0
            while pos < n_len:
                ph_l = rng.uniform(-np.pi, np.pi, size=mag_l.size)
                ph_r = ph_l + rng.uniform(
                    -self.blur * np.pi, self.blur * np.pi, size=mag_r.size
                )
                buf[0, pos : pos + n_fft] += (
                    np.fft.irfft(mag_l * np.exp(1j * ph_l), n=n_fft) * win
                )
                buf[1, pos : pos + n_fft] += (
                    np.fft.irfft(mag_r * np.exp(1j * ph_r), n=n_fft) * win
                )
                pos += hop
            seg = buf[:, :n_len]
            peak = float(np.max(np.abs(seg))) if seg.size else 1.0
            seg /= max(peak, 1e-6)
            env = _adsr(n_len, gate, self.attack_s, 0.2, 0.9, self.release_s)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (seg * env[np.newaxis, :] * (vel * 0.45 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 9. GranulateSynth


class GranulateSynth(_AquanodeBaseSynth):
    """Polyphonic granular cloud synth with density, grain size, pitch scatter, stereo spread."""

    def __init__(
        self,
        *,
        source: AudioBuffer | np.ndarray | None = None,
        density_hz: float = 28.0,
        grain_ms: float = 55.0,
        pitch_scatter_cents: float = 25.0,
        stereo_spread: float = 0.75,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self._source = _coerce_source_stereo(source, seed=seed)
        self.density_hz = float(np.clip(density_hz, 2.0, 120.0))
        self.grain_ms = float(np.clip(grain_ms, 10.0, 250.0))
        self.pitch_scatter_cents = float(np.clip(pitch_scatter_cents, 0.0, 200.0))
        self.stereo_spread = float(np.clip(stereo_spread, 0.0, 1.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.35

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "density_hz": ParameterSpec(
                name="density_hz",
                default=28.0,
                min_value=2.0,
                max_value=120.0,
                unit="Hz",
            ),
            "grain_ms": ParameterSpec(
                name="grain_ms",
                default=55.0,
                min_value=10.0,
                max_value=250.0,
                unit="ms",
            ),
            "pitch_scatter_cents": ParameterSpec(
                name="pitch_scatter_cents",
                default=25.0,
                min_value=0.0,
                max_value=200.0,
                unit="cents",
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "density_hz": ParameterSpec(
                name="density_hz",
                default=float(self.density_hz),
                min_value=2.0,
                max_value=120.0,
                unit="Hz",
            ),
            "grain_ms": ParameterSpec(
                name="grain_ms",
                default=float(self.grain_ms),
                min_value=10.0,
                max_value=250.0,
                unit="ms",
            ),
            "pitch_scatter_cents": ParameterSpec(
                name="pitch_scatter_cents",
                default=float(self.pitch_scatter_cents),
                min_value=0.0,
                max_value=200.0,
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
        src = self._source
        src_n = src.shape[1]
        g_len = max(64, int(self.grain_ms * 0.001 * SAMPLE_RATE))
        win = np.hanning(g_len).astype(np.float64)
        hop = max(32, int(float(SAMPLE_RATE) / self.density_hz))
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            ratio_base = freq / 261.625565
            env = _adsr(n_len, gate, 0.03, 0.15, 0.85, self._default_release_s)
            vel = float(note.velocity) / 127.0
            voice = np.zeros((2, n_len), dtype=np.float64)
            pos = 0
            while pos < n_len:
                cents = float(
                    rng.uniform(-self.pitch_scatter_cents, self.pitch_scatter_cents)
                )
                rate = ratio_base * (2.0 ** (cents / 1200.0))
                start_src = float(rng.uniform(0.0, max(1.0, src_n - g_len * rate - 2)))
                idx = np.clip(
                    start_src + np.arange(g_len, dtype=np.float64) * rate,
                    0.0,
                    src_n - 1.001,
                )
                i0 = np.floor(idx).astype(np.int64)
                f = idx - i0
                gl = ((1.0 - f) * src[0, i0] + f * src[0, i0 + 1]) * win
                gr = ((1.0 - f) * src[1, i0] + f * src[1, i0 + 1]) * win
                pan = float(rng.uniform(-self.stereo_spread, self.stereo_spread))
                end = min(n_len, pos + g_len)
                seg_n = end - pos
                voice[0, pos:end] += gl[:seg_n] * math.cos((pan + 1.0) * 0.25 * math.pi)
                voice[1, pos:end] += gr[:seg_n] * math.sin((pan + 1.0) * 0.25 * math.pi)
                pos += hop
            _mix_voice(
                out,
                (voice * env[np.newaxis, :] * (vel * 0.4 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 10. FrequencyDrawerSynth


class FrequencyDrawerSynth(_AquanodeBaseSynth):
    """2D spectrogram canvas-to-audio additive / iSTFT synthesizer."""

    def __init__(
        self,
        *,
        canvas: np.ndarray | None = None,
        min_hz: float = 120.0,
        max_hz: float = 4800.0,
        output_gain: float = 0.85,
    ) -> None:
        if canvas is not None:
            c = np.asarray(canvas, dtype=np.float64)
            if c.ndim != 2 or c.size == 0:
                raise ParameterValidationError(
                    "FrequencyDrawerSynth canvas must be a non-empty 2D array."
                )
            self.canvas = np.clip(c, 0.0, 1.0)
        else:
            # Default procedural diagonal harmonic brush stroke (16 freq bins x 32 time cols)
            f_grid = np.linspace(0.0, 1.0, 16)[:, np.newaxis]
            t_grid = np.linspace(0.0, 1.0, 32)[np.newaxis, :]
            self.canvas = np.exp(-((f_grid - (0.2 + 0.6 * t_grid)) ** 2) / 0.03)
        self.min_hz = float(np.clip(min_hz, 40.0, 4000.0))
        self.max_hz = float(np.clip(max_hz, self.min_hz + 100.0, 18000.0))
        self.output_gain = float(output_gain)
        self._default_release_s = 0.25

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "min_hz": ParameterSpec(
                name="min_hz",
                default=float(self.min_hz),
                min_value=40.0,
                max_value=4000.0,
                unit="Hz",
            ),
            "max_hz": ParameterSpec(
                name="max_hz",
                default=float(self.max_hz),
                min_value=140.0,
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
        n_bins, n_cols = self.canvas.shape
        freqs = np.geomspace(self.min_hz, self.max_hz, n_bins)
        for note, s0, gate, n_len, note_freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            col_pos = np.linspace(0.0, max(0.0, float(n_cols - 1)), n_len)
            c0 = np.floor(col_pos).astype(np.int64)
            c1 = np.minimum(c0 + 1, n_cols - 1)
            alpha = col_pos - c0
            pitch_ratio = note_freq / 261.625565
            sig = np.zeros(n_len, dtype=np.float64)
            for b in range(n_bins):
                f = freqs[b] * pitch_ratio
                if f > SAMPLE_RATE * 0.44:
                    continue
                amp_t = (1.0 - alpha) * self.canvas[b, c0] + alpha * self.canvas[b, c1]
                sig += amp_t * np.sin(2.0 * np.pi * f * t)
            env = _adsr(n_len, gate, 0.015, 0.1, 0.9, self._default_release_s)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (
                    sig
                    / math.sqrt(max(1, n_bins))
                    * env
                    * vel
                    * 0.45
                    * self.output_gain
                ).astype(np.float32),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 11. SampleFoundrySynth


SAMPLE_FOUNDRY_MODES: tuple[str, ...] = (
    "repitch",
    "granular",
    "paulstretch",
    "phase_vocoder",
    "formant",
    "freeze",
)


class SampleFoundrySynth(_AquanodeBaseSynth):
    """6-mode warping sampler (`repitch`, `granular`, `paulstretch`, `phase_vocoder`, `formant`, `freeze`)."""

    def __init__(
        self,
        *,
        source: AudioBuffer | np.ndarray | None = None,
        warp_mode: str = "repitch",
        stretch: float = 1.0,
        formant_shift: float = 1.0,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        wm = str(warp_mode).strip().lower()
        if wm not in SAMPLE_FOUNDRY_MODES:
            raise ParameterValidationError(
                f"SampleFoundrySynth warp_mode must be one of {SAMPLE_FOUNDRY_MODES}, got {warp_mode!r}"
            )
        self._source = _coerce_source_stereo(source, seed=seed)
        self.warp_mode = wm
        self.stretch = float(np.clip(stretch, 0.25, 8.0))
        self.formant_shift = float(np.clip(formant_shift, 0.5, 2.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.25

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "stretch": ParameterSpec(
                name="stretch",
                default=1.0,
                min_value=0.25,
                max_value=8.0,
            ),
            "formant_shift": ParameterSpec(
                name="formant_shift",
                default=1.0,
                min_value=0.5,
                max_value=2.0,
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "stretch": ParameterSpec(
                name="stretch",
                default=float(self.stretch),
                min_value=0.25,
                max_value=8.0,
            ),
            "formant_shift": ParameterSpec(
                name="formant_shift",
                default=float(self.formant_shift),
                min_value=0.5,
                max_value=2.0,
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
        if self.warp_mode == "freeze":
            return GrainFreezeSynth(
                source=self._source, seed=self.seed, output_gain=self.output_gain
            ).render(
                notes,
                timeline=timeline,
                duration_beats=duration_beats,
                duration_seconds=duration_seconds,
                tail_seconds=tail_seconds,
                cc_events=cc_events,
                pitch_bends=pitch_bends,
            )
        if self.warp_mode == "granular":
            return GranulateSynth(
                source=self._source, seed=self.seed, output_gain=self.output_gain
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
        src = self._source
        src_n = src.shape[1]
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            ratio = freq / 261.625565
            env = _adsr(n_len, gate, 0.008, 0.1, 0.9, self._default_release_s)
            vel = float(note.velocity) / 127.0
            if self.warp_mode == "repitch":
                idx = np.remainder(
                    np.arange(n_len, dtype=np.float64) * ratio / self.stretch, src_n - 1
                )
                i0 = np.floor(idx).astype(np.int64)
                f = idx - i0
                voice = np.vstack(
                    [
                        (1.0 - f) * src[0, i0] + f * src[0, i0 + 1],
                        (1.0 - f) * src[1, i0] + f * src[1, i0 + 1],
                    ]
                )
                if abs(self.formant_shift - 1.0) > 1e-3 and n_len >= 16:
                    fc = float(np.clip(1800.0 * self.formant_shift, 250.0, 9000.0))
                    voice = _apply_liquid_lowpass(
                        voice.astype(np.float32), fc, 0.35, poles=2
                    ).astype(np.float64)
            else:
                # Spectral STFT overlap-add for paulstretch / phase_vocoder / formant
                n_fft = min(1024, src_n)
                hop = n_fft // 4
                win = np.hanning(n_fft)
                voice = np.zeros((2, n_len + n_fft), dtype=np.float64)
                pos = 0
                while pos < n_len:
                    src_pos = int(
                        (pos / max(1.0, self.stretch)) % max(1, src_n - n_fft)
                    )
                    for ch in range(2):
                        spec = np.fft.rfft(
                            src[ch, src_pos : src_pos + n_fft].astype(np.float64) * win
                        )
                        mag = np.abs(spec)
                        if self.warp_mode == "paulstretch":
                            ph = rng.uniform(-np.pi, np.pi, size=mag.size)
                        else:
                            ph = np.angle(spec)
                        if (
                            self.warp_mode == "formant"
                            and abs(self.formant_shift - 1.0) > 1e-3
                        ):
                            bins = np.arange(mag.size, dtype=np.float64)
                            mag = np.interp(
                                bins / self.formant_shift,
                                bins,
                                mag,
                                left=0.0,
                                right=0.0,
                            )
                        voice[ch, pos : pos + n_fft] += (
                            np.fft.irfft(mag * np.exp(1j * ph), n=n_fft) * win
                        )
                    pos += hop
                voice = voice[:, :n_len]
                peak = float(np.max(np.abs(voice))) if voice.size else 1.0
                voice /= max(peak, 1e-6)
            _mix_voice(
                out,
                (voice * env[np.newaxis, :] * (vel * 0.45 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 12. MultipartSamplerSynth


class MultipartSamplerSynth(_AquanodeBaseSynth):
    """Multi-zone / multi-layer sampler with round-robin & velocity crossfade."""

    def __init__(
        self,
        *,
        layers: Sequence[AudioBuffer | np.ndarray] | None = None,
        round_robin: bool = True,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        if layers:
            self._layers = tuple(
                _coerce_source_stereo(buf, seed=seed + i)
                for i, buf in enumerate(layers)
            )
        else:
            self._layers = (
                _default_procedural_source(0.8, seed=seed),
                _default_procedural_source(0.8, seed=seed + 17),
                _default_procedural_source(0.8, seed=seed + 31),
            )
        self.round_robin = bool(round_robin)
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.25

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "output_gain": ParameterSpec(
                name="output_gain",
                default=0.85,
                min_value=0.0,
                max_value=2.0,
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "output_gain": ParameterSpec(
                name="output_gain",
                default=float(self.output_gain),
                min_value=0.0,
                max_value=2.0,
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
        n_layers = len(self._layers)
        for idx, (note, s0, gate, n_len, freq) in enumerate(
            _render_note_spans(notes, tl, total, self._default_release_s, tuning=tuning)
        ):
            vel = float(note.velocity) / 127.0
            layer_idx = (
                (idx % n_layers)
                if self.round_robin
                else min(n_layers - 1, int(vel * n_layers))
            )
            src = self._layers[layer_idx]
            src_n = src.shape[1]
            ratio = freq / 261.625565
            pos = np.remainder(np.arange(n_len, dtype=np.float64) * ratio, src_n - 1)
            i0 = np.floor(pos).astype(np.int64)
            f = pos - i0
            voice = np.vstack(
                [
                    (1.0 - f) * src[0, i0] + f * src[0, i0 + 1],
                    (1.0 - f) * src[1, i0] + f * src[1, i0 + 1],
                ]
            )
            env = _adsr(n_len, gate, 0.005, 0.15, 0.85, self._default_release_s)
            _mix_voice(
                out,
                (voice * env[np.newaxis, :] * (vel * 0.48 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 13. RawDataSynth


class RawDataSynth(_AquanodeBaseSynth):
    """Sonifies arbitrary byte buffers into pitched and rhythmic audio."""

    def __init__(
        self,
        *,
        data: bytes | bytearray | None = None,
        cutoff_hz: float = 4800.0,
        attack_s: float = 0.005,
        release_s: float = 0.2,
        output_gain: float = 0.85,
    ) -> None:
        raw = (
            bytes(data)
            if data is not None and len(data) > 0
            else bytes((i * 37 + 19) % 256 for i in range(512))
        )
        self.data: bytes = raw
        self.cutoff_hz = float(np.clip(cutoff_hz, 200.0, 18000.0))
        self.attack_s = max(0.001, float(attack_s))
        self.release_s = max(0.005, float(release_s))
        self.output_gain = float(output_gain)
        self._default_release_s = self.release_s

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "cutoff_hz": ParameterSpec(
                name="cutoff_hz",
                default=float(self.cutoff_hz),
                min_value=200.0,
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
        wave = (
            np.frombuffer(self.data, dtype=np.uint8).astype(np.float64) - 127.5
        ) / 127.5
        m = wave.size
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self.release_s, tuning=tuning
        ):
            t = np.arange(n_len, dtype=np.float64) / float(SAMPLE_RATE)
            idx = np.floor(np.remainder(freq * t * 0.25, 1.0) * m).astype(np.int64) % m
            sig = wave[idx]
            env = _adsr(n_len, gate, self.attack_s, 0.15, 0.85, self.release_s)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out, (sig * env * vel * 0.42 * self.output_gain).astype(np.float32), s0
            )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.2, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 14. SlicerSynth


class SlicerSynth(_AquanodeBaseSynth):
    """Transient-sliced beat/loop playback synth with slice reorder, reverse, and stutter."""

    def __init__(
        self,
        *,
        source: AudioBuffer | np.ndarray | None = None,
        num_slices: int = 8,
        reverse_slices: bool = False,
        stutter_repeats: int = 1,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self._source = _coerce_source_stereo(source, seed=seed)
        self.num_slices = max(2, min(32, int(num_slices)))
        self.reverse_slices = bool(reverse_slices)
        self.stutter_repeats = max(1, min(8, int(stutter_repeats)))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.15

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "num_slices": ParameterSpec(
                name="num_slices",
                default=8.0,
                min_value=2.0,
                max_value=32.0,
            ),
            "stutter_repeats": ParameterSpec(
                name="stutter_repeats",
                default=1.0,
                min_value=1.0,
                max_value=8.0,
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "num_slices": ParameterSpec(
                name="num_slices",
                default=float(self.num_slices),
                min_value=2.0,
                max_value=32.0,
            ),
            "stutter_repeats": ParameterSpec(
                name="stutter_repeats",
                default=float(self.stutter_repeats),
                min_value=1.0,
                max_value=8.0,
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
        src = self._source
        slice_len = max(64, src.shape[1] // self.num_slices)
        for note, s0, gate, n_len, _freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            sl_idx = int(note.pitch) % self.num_slices
            sl = src[:, sl_idx * slice_len : (sl_idx + 1) * slice_len].copy()
            if self.reverse_slices:
                sl = sl[:, ::-1]
            if self.stutter_repeats > 1:
                sub = max(32, sl.shape[1] // self.stutter_repeats)
                sl = np.tile(sl[:, :sub], (1, self.stutter_repeats))
            use_n = min(n_len, sl.shape[1])
            env = _adsr(use_n, min(gate, use_n), 0.003, 0.05, 0.95, 0.02)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (
                    sl[:, :use_n] * env[np.newaxis, :] * (vel * 0.65 * self.output_gain)
                ).astype(np.float32),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 15. PhraseMakerSynth


class PhraseMakerSynth(_AquanodeBaseSynth):
    """Micro-phrase chop-and-stitch melodic sampler/synth."""

    def __init__(
        self,
        *,
        source: AudioBuffer | np.ndarray | None = None,
        chop_ms: float = 65.0,
        crossfade_ms: float = 8.0,
        seed: int = 42,
        output_gain: float = 0.85,
    ) -> None:
        self._source = _coerce_source_stereo(source, seed=seed)
        self.chop_ms = float(np.clip(chop_ms, 15.0, 300.0))
        self.crossfade_ms = float(np.clip(crossfade_ms, 1.0, 40.0))
        self.seed = int(seed)
        self.output_gain = float(output_gain)
        self._default_release_s = 0.25

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "chop_ms": ParameterSpec(
                name="chop_ms",
                default=65.0,
                min_value=15.0,
                max_value=300.0,
                unit="ms",
            ),
            "crossfade_ms": ParameterSpec(
                name="crossfade_ms",
                default=8.0,
                min_value=1.0,
                max_value=40.0,
                unit="ms",
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "chop_ms": ParameterSpec(
                name="chop_ms",
                default=float(self.chop_ms),
                min_value=15.0,
                max_value=300.0,
                unit="ms",
            ),
            "crossfade_ms": ParameterSpec(
                name="crossfade_ms",
                default=float(self.crossfade_ms),
                min_value=1.0,
                max_value=40.0,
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
        src = self._source
        src_n = src.shape[1]
        chop_n = max(128, int(self.chop_ms * 0.001 * SAMPLE_RATE))
        xf_n = max(16, min(chop_n // 3, int(self.crossfade_ms * 0.001 * SAMPLE_RATE)))
        win = np.ones(chop_n, dtype=np.float64)
        win[:xf_n] = np.linspace(0.0, 1.0, xf_n)
        win[-xf_n:] = np.linspace(1.0, 0.0, xf_n)
        for note, s0, gate, n_len, freq in _render_note_spans(
            notes, tl, total, self._default_release_s, tuning=tuning
        ):
            ratio = freq / 261.625565
            voice = np.zeros((2, n_len), dtype=np.float64)
            pos = 0
            step = max(64, chop_n - xf_n)
            while pos < n_len:
                start_src = float(
                    rng.uniform(0.0, max(1.0, src_n - chop_n * ratio - 2))
                )
                idx = np.clip(
                    start_src + np.arange(chop_n, dtype=np.float64) * ratio,
                    0.0,
                    src_n - 1.001,
                )
                i0 = np.floor(idx).astype(np.int64)
                f = idx - i0
                end = min(n_len, pos + chop_n)
                sn = end - pos
                voice[0, pos:end] += (
                    (1.0 - f[:sn]) * src[0, i0[:sn]] + f[:sn] * src[0, i0[:sn] + 1]
                ) * win[:sn]
                voice[1, pos:end] += (
                    (1.0 - f[:sn]) * src[1, i0[:sn]] + f[:sn] * src[1, i0[:sn] + 1]
                ) * win[:sn]
                pos += step
            env = _adsr(n_len, gate, 0.008, 0.12, 0.9, self._default_release_s)
            vel = float(note.velocity) / 127.0
            _mix_voice(
                out,
                (voice * env[np.newaxis, :] * (vel * 0.48 * self.output_gain)).astype(
                    np.float32
                ),
                s0,
            )
        return self._finalize(out, cc_events, tl, total)


__all__ = [
    "AQUA_DRUMKIT_ENGINES",
    "DRUM808_VOICES",
    "DRUM909_VOICES",
    "SAMPLE_FOUNDRY_MODES",
    "Acid303Synth",
    "AquaDrumkitSynth",
    "CoveGrooveSynth",
    "Drum808Synth",
    "Drum909Synth",
    "DrumMorpherSynth",
    "DrumResynthesizerSynth",
    "FrequencyDrawerSynth",
    "GrainFreezeSynth",
    "GranulateSynth",
    "MultipartSamplerSynth",
    "PhraseMakerSynth",
    "RawDataSynth",
    "SampleFoundrySynth",
    "SlicerSynth",
]
