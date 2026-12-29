"""Downspout Synthesizers, Generative & Sampler Engines (14 MIT-licensed instruments).

Pure-Python/NumPy/SciPy implementations of the ``danja/downspout`` synthesizer,
generative, and sampler instruments (skipping ``sam``):
1. ``BasilicoSynth`` — warm Italian-style analog/FM bass & lead synth
2. ``CampioneSynth`` — pitch-mapped multi-sample / procedural wavetable sampler
3. ``FathomSynth`` — deep sub-oceanic evolving drone synthesizer
4. ``FloozySynth`` — lush detuned hazy lo-fi chord/pad synth
5. ``GenieSynth`` — randomized/seeded instant patch-generating synth
6. ``GremlinSynth`` — chaotic FM/noise/circuit-bent glitch synth
7. ``MagnetoSynth`` — electromagnetic induction / tape-hum & bowed-coil synth
8. ``MosaicSynth`` — micro-granular / mosaic tile re-synthesizer
9. ``PaddySynth`` — shimmering ambient bell-swell & pad synthesizer
10. ``PrattSynth`` — Chebyshev / polynomial waveshaping harmonic synthesizer
11. ``SnatchSynth`` — micro-sample capture & rhythmic slice-playback instrument
12. ``StrataSynth`` — layered geological/spectral harmonic strata pad synth
13. ``TrajectorySynth`` — 2D polygon-bounce billiard trajectory vector synth
14. ``TuneySynth`` — pitched melodic chiptune / toy-box synth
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
    _apply_stereo_chorus,
    _sosfilt,
)
from vibewhl.instruments.aquanode_synths_ext import _biquad_bandpass_sos
from vibewhl.instruments.downspout_physical_drums import _DownspoutBaseSynth, _mix_mono
from vibewhl.instruments.protocol import ParameterSpec

_POLY_SAW_WEIGHTS = np.array(
    [((-1.0) ** (h + 1)) * (2.0 / math.pi) / float(h) for h in range(1, 13)],
    dtype=np.float64,
)
_FLOOZY_WEIGHTS = _POLY_SAW_WEIGHTS * 0.65
_FLOOZY_WEIGHTS[0] += 0.35


def _poly_saw(phase: np.ndarray) -> np.ndarray:
    """Band-softened sawtooth via 12-harmonic Chebyshev additive series."""
    from vibewhl.core.dsp import synth_harmonic_series_from_phase

    return synth_harmonic_series_from_phase(phase, _POLY_SAW_WEIGHTS).astype(np.float64)


# ------------------------------------------------------------------ 1. BasilicoSynth


class BasilicoSynth(_DownspoutBaseSynth):
    """Warm Italian-style analog/FM bass & lead synthesizer."""

    def __init__(
        self,
        *,
        fm_amount: float = 0.35,
        sub_level: float = 0.45,
        cutoff_hz: float = 2400.0,
        resonance: float = 0.32,
        warmth: float = 0.45,
        attack_s: float = 0.008,
        decay_s: float = 0.25,
        sustain: float = 0.65,
        release_s: float = 0.22,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.fm_amount: float = float(np.clip(fm_amount, 0.0, 2.0))
        self.sub_level: float = float(np.clip(sub_level, 0.0, 1.0))
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 80.0, 16000.0))
        self.resonance: float = float(np.clip(resonance, 0.0, 0.9))
        self.warmth: float = float(np.clip(warmth, 0.0, 1.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.decay_s: float = max(0.01, float(decay_s))
        self.sustain: float = float(np.clip(sustain, 0.0, 1.0))
        self.release_s: float = max(0.005, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "fm_amount": ParameterSpec("fm_amount", self.fm_amount, 0.0, 2.0),
            "sub_level": ParameterSpec("sub_level", self.sub_level, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 16000.0, unit="Hz"
            ),
            "resonance": ParameterSpec("resonance", self.resonance, 0.0, 0.9),
            "warmth": ParameterSpec("warmth", self.warmth, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.005, 3.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(
                n_s, gate_s, self.attack_s, self.decay_s, self.sustain, self.release_s
            ).astype(np.float64)
            ph = 2.0 * np.pi * f_hz * t
            mod = np.sin(2.0 * ph) * self.fm_amount * np.exp(-t / 0.18)
            voice = _poly_saw(ph + mod) + self.sub_level * np.sin(0.5 * ph)
            voice = (
                oversampled_saturate(
                    voice * (1.0 + 1.8 * self.warmth),
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64)
                * env
            )
            _mix_mono(out, s0, voice * vel * 0.58 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(
            out, self.cutoff_hz, self.resonance, poles=4, drive=1.0 + self.warmth
        )
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 2. CampioneSynth


class CampioneSynth(_DownspoutBaseSynth):
    """Pitch-mapped multi-sample / procedural wavetable sampler."""

    def __init__(
        self,
        *,
        sample: AudioBuffer | None = None,
        root_midi: int = 60,
        loop: bool = True,
        cutoff_hz: float = 9000.0,
        attack_s: float = 0.01,
        release_s: float = 0.28,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.root_midi: int = max(0, min(127, int(root_midi)))
        self.loop: bool = bool(loop)
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 200.0, 18000.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.005, float(release_s))
        if sample is not None:
            self._sample = np.mean(np.asarray(sample.data, dtype=np.float64), axis=0)
        else:
            f0 = 440.0 * (2.0 ** ((self.root_midi - 69) / 12.0))
            cycles = max(1, round(0.5 * f0))
            n_wt = max(64, round(cycles * float(SAMPLE_RATE) / f0))
            # Exact integer cycles over n_wt samples for seamless periodic looping
            f0_aligned = float(cycles) * float(SAMPLE_RATE) / float(n_wt)
            t = np.arange(n_wt, dtype=np.float64) / float(SAMPLE_RATE)
            self._sample = (
                0.6 * np.sin(2.0 * np.pi * f0_aligned * t)
                + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0_aligned * t) * np.exp(-t / 0.35)
                + 0.18 * np.sin(2.0 * np.pi * 3.0 * f0_aligned * t) * np.exp(-t / 0.2)
            )

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "root_midi": ParameterSpec("root_midi", float(self.root_midi), 0.0, 127.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 200.0, 18000.0, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.005, 3.0, unit="s"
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
        root_hz = 440.0 * (2.0 ** ((self.root_midi - 69) / 12.0))
        src = np.asarray(self._sample, dtype=np.float32)
        src_len = max(2, src.size)
        from vibewhl.core.dsp import loop_with_crossfade, resample_mono_bandlimited

        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            rate = max(0.125, min(8.0, f_hz / root_hz))
            if self.loop:
                need_src = math.ceil(n_s * rate) + 64
                xfade_samps = min(256, max(16, src_len // 16))
                tiled = loop_with_crossfade(
                    src,
                    need_src,
                    crossfade_samples=xfade_samps,
                )
                resamp = resample_mono_bandlimited(
                    tiled, rate, sample_rate=SAMPLE_RATE, quality="HQ"
                ).astype(np.float64)
                if resamp.size < n_s:
                    resamp = np.pad(resamp, (0, n_s - resamp.size))
                sig = resamp[:n_s]
            else:
                resamp = resample_mono_bandlimited(
                    src, rate, sample_rate=SAMPLE_RATE, quality="HQ"
                ).astype(np.float64)
                if resamp.size < n_s:
                    sig = np.pad(resamp, (0, n_s - resamp.size))
                else:
                    sig = resamp[:n_s]
            env = _adsr(n_s, gate_s, self.attack_s, 0.15, 0.85, self.release_s).astype(
                np.float64
            )
            _mix_mono(out, s0, sig * env * vel * 0.72 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.12, poles=2)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 3. FathomSynth


class FathomSynth(_DownspoutBaseSynth):
    """Deep sub-oceanic evolving drone synthesizer."""

    def __init__(
        self,
        *,
        depth: float = 0.75,
        drift_hz: float = 0.18,
        cutoff_hz: float = 650.0,
        attack_s: float = 0.35,
        release_s: float = 1.2,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.depth: float = float(np.clip(depth, 0.0, 1.0))
        self.drift_hz: float = float(np.clip(drift_hz, 0.02, 2.0))
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 80.0, 4000.0))
        self.attack_s: float = max(0.02, float(attack_s))
        self.release_s: float = max(0.05, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "depth": ParameterSpec("depth", self.depth, 0.0, 1.0),
            "drift_hz": ParameterSpec("drift_hz", self.drift_hz, 0.02, 2.0, unit="Hz"),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 80.0, 4000.0, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.02, 4.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.05, 6.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.3, 0.9, self.release_s).astype(
                np.float64
            )
            lfo = np.sin(2.0 * np.pi * self.drift_hz * t)
            sub_f = f_hz * 0.5
            sig = (
                0.7 * np.sin(2.0 * np.pi * sub_f * t)
                + 0.45 * np.sin(2.0 * np.pi * f_hz * (1.0 + 0.004 * lfo) * t)
                + 0.35
                * self.depth
                * np.sin(2.0 * np.pi * (f_hz * 1.498) * t + 0.8 * lfo)
            )
            _mix_mono(out, s0, sig * env * vel * 0.55 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.25, poles=4)
        out = _apply_stereo_chorus(out, rate_hz=0.22, mix=0.42)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 4. FloozySynth


class FloozySynth(_DownspoutBaseSynth):
    """Lush detuned hazy lo-fi chord / pad synthesizer."""

    def __init__(
        self,
        *,
        detune_cents: float = 18.0,
        wow_depth: float = 0.35,
        cutoff_hz: float = 2200.0,
        attack_s: float = 0.14,
        release_s: float = 0.65,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.detune_cents: float = float(np.clip(detune_cents, 0.0, 50.0))
        self.wow_depth: float = float(np.clip(wow_depth, 0.0, 1.0))
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 300.0, 10000.0))
        self.attack_s: float = max(0.01, float(attack_s))
        self.release_s: float = max(0.02, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "detune_cents": ParameterSpec(
                "detune_cents", self.detune_cents, 0.0, 50.0, unit="cents"
            ),
            "wow_depth": ParameterSpec("wow_depth", self.wow_depth, 0.0, 1.0),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 300.0, 10000.0, unit="Hz"
            ),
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
        from vibewhl.core.dsp import synth_harmonic_series_from_phase

        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.25, 0.82, self.release_s)
            wow = 1.0 + 0.008 * self.wow_depth * np.sin(2.0 * np.pi * 0.9 * t)
            base_ph = 2.0 * np.pi * np.cumsum(f_hz * wow) / float(SAMPLE_RATE)
            for offset in (-1.0, 0.0, 1.0):
                det = 2.0 ** ((offset * self.detune_cents) / 1200.0)
                ph = base_ph * det
                sig = synth_harmonic_series_from_phase(ph, _FLOOZY_WEIGHTS) * env
                _mix_mono(
                    out,
                    s0,
                    sig * np.float32(vel * 0.28 * self.gain),
                    pan=pan + offset * 0.35,
                )
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.22, poles=4)
        out = _apply_stereo_chorus(out, rate_hz=0.6, mix=0.45)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 5. GenieSynth


class GenieSynth(_DownspoutBaseSynth):
    """Randomized / seeded instant patch-generating synthesizer."""

    def __init__(
        self,
        *,
        patch_seed: int = 7,
        complexity: float = 0.6,
        attack_s: float = 0.02,
        release_s: float = 0.35,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.patch_seed: int = int(patch_seed)
        self.complexity: float = float(np.clip(complexity, 0.0, 1.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.01, float(release_s))
        self._derive_patch()

    def _derive_patch(self) -> tuple[float, float, float, float, float]:
        prng = np.random.default_rng(round(self.patch_seed))
        fm_ratio = float(prng.choice([1.0, 1.5, 2.0, 3.0, 2.5, 0.5]))
        fm_index = float(prng.uniform(0.2, 3.5)) * (
            0.4 + float(np.clip(self.complexity, 0.0, 1.0))
        )
        cutoff_hz = float(prng.uniform(600.0, 8500.0))
        resonance = float(prng.uniform(0.05, 0.65))
        chorus_mix = float(prng.uniform(0.1, 0.55))
        self._fm_ratio = fm_ratio
        self._fm_index = fm_index
        self._cutoff_hz = cutoff_hz
        self._resonance = resonance
        self._chorus_mix = chorus_mix
        return fm_ratio, fm_index, cutoff_hz, resonance, chorus_mix

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "patch_seed": ParameterSpec(
                "patch_seed", float(self.patch_seed), 0.0, 100000.0
            ),
            "complexity": ParameterSpec("complexity", self.complexity, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.01, 4.0, unit="s"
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
        fm_ratio, fm_index, cutoff_hz, resonance, chorus_mix = self._derive_patch()
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            env = _adsr(n_s, gate_s, self.attack_s, 0.2, 0.72, self.release_s).astype(
                np.float64
            )
            nyq = 0.45 * float(SAMPLE_RATE)
            mod_hz = f_hz * fm_ratio
            eff_idx = float(fm_index)
            if eff_idx > 1e-6 and mod_hz > 1e-6:
                bw = f_hz + (eff_idx + 1.0) * mod_hz
                if bw > nyq:
                    avail = max(0.0, nyq - f_hz)
                    eff_idx = min(eff_idx, max(0.0, avail / mod_hz - 0.5))
            os_factor = 4 if (n_s >= 16 and (f_hz > 350.0 or eff_idx > 0.5)) else 1
            sr_os = float(SAMPLE_RATE * os_factor)
            t_os = np.arange(n_s * os_factor, dtype=np.float64) / sr_os
            env_os = np.repeat(env, os_factor) if os_factor > 1 else env
            mod_os = eff_idx * np.sin(2.0 * np.pi * mod_hz * t_os) * env_os
            sig_os = np.sin(2.0 * np.pi * f_hz * t_os + mod_os) * env_os
            if os_factor > 1:
                import soxr

                sig = soxr.resample(
                    sig_os.astype(np.float32),
                    sr_os,
                    float(SAMPLE_RATE),
                    quality="HQ",
                ).astype(np.float64)
                sig = np.pad(sig, (0, n_s - sig.size)) if sig.size < n_s else sig[:n_s]
            else:
                sig = sig_os
            _mix_mono(out, s0, sig * vel * 0.65 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(out, cutoff_hz, resonance, poles=2)
        out = _apply_stereo_chorus(out, mix=chorus_mix)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 6. GremlinSynth


class GremlinSynth(_DownspoutBaseSynth):
    """Chaotic FM / noise / circuit-bent glitch synthesizer."""

    def __init__(
        self,
        *,
        chaos: float = 0.55,
        bitcrush: float = 0.35,
        fm_drive: float = 2.2,
        attack_s: float = 0.005,
        release_s: float = 0.25,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.chaos: float = float(np.clip(chaos, 0.0, 1.0))
        self.bitcrush: float = float(np.clip(bitcrush, 0.0, 1.0))
        self.fm_drive: float = float(np.clip(fm_drive, 0.0, 8.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.005, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "chaos": ParameterSpec("chaos", self.chaos, 0.0, 1.0),
            "bitcrush": ParameterSpec("bitcrush", self.bitcrush, 0.0, 1.0),
            "fm_drive": ParameterSpec("fm_drive", self.fm_drive, 0.0, 8.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 1.5, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.005, 3.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.15, 0.7, self.release_s).astype(
                np.float64
            )
            block = 256
            n_blk = max(1, (n_s + block - 1) // block)
            r = 3.6 + 0.39 * self.chaos
            x = float(rng.uniform(0.2, 0.8))
            steps = np.empty(n_blk, dtype=np.float64)
            for b in range(n_blk):
                x = r * x * (1.0 - x)
                steps[b] = x
            if n_blk == 1:
                c_env = np.full(n_s, steps[0], dtype=np.float64)
            else:
                block_x = np.linspace(
                    0.0, float(max(1, n_s - 1)), n_blk, dtype=np.float64
                )
                c_env = np.interp(np.arange(n_s, dtype=np.float64), block_x, steps)
            mod = self.fm_drive * np.sin(2.0 * np.pi * f_hz * (1.5 + c_env * 2.0) * t)
            sig = np.sin(2.0 * np.pi * f_hz * t + mod) + (
                0.18 * self.chaos * rng.standard_normal(n_s)
            )
            if self.bitcrush > 0.05:
                levels = max(4.0, 2.0 ** (12.0 - 8.0 * self.bitcrush))
                sig = np.round(sig * levels) / levels
            sat_sig = oversampled_saturate(
                sig,
                lambda s: np.tanh(s * np.float32(1.4)),
                oversample=4,
                sample_rate=SAMPLE_RATE,
                linear_threshold=0.05,
            ).astype(np.float64)
            _mix_mono(out, s0, sat_sig * env * vel * 0.58 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 7. MagnetoSynth


class MagnetoSynth(_DownspoutBaseSynth):
    """Electromagnetic induction / tape-hum & bowed-coil engine synthesizer."""

    def __init__(
        self,
        *,
        hum_level: float = 0.25,
        coil_saturation: float = 0.55,
        flutter_hz: float = 6.5,
        attack_s: float = 0.06,
        release_s: float = 0.45,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.hum_level: float = float(np.clip(hum_level, 0.0, 1.0))
        self.coil_saturation: float = float(np.clip(coil_saturation, 0.0, 1.0))
        self.flutter_hz: float = float(np.clip(flutter_hz, 0.5, 20.0))
        self.attack_s: float = max(0.005, float(attack_s))
        self.release_s: float = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "hum_level": ParameterSpec("hum_level", self.hum_level, 0.0, 1.0),
            "coil_saturation": ParameterSpec(
                "coil_saturation", self.coil_saturation, 0.0, 1.0
            ),
            "flutter_hz": ParameterSpec(
                "flutter_hz", self.flutter_hz, 0.5, 20.0, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.005, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.01, 4.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.2, 0.85, self.release_s).astype(
                np.float64
            )
            flut = 1.0 + 0.006 * np.sin(2.0 * np.pi * self.flutter_hz * t)
            ph = 2.0 * np.pi * np.cumsum(f_hz * flut) / float(SAMPLE_RATE)
            coil = np.sin(ph) + 0.38 * np.sin(3.0 * ph) + 0.16 * np.sin(5.0 * ph)
            hum = (
                self.hum_level
                * 0.22
                * (
                    np.sin(2.0 * np.pi * 60.0 * t)
                    + 0.5 * np.sin(2.0 * np.pi * 120.0 * t)
                )
            )
            sig = (
                oversampled_saturate(
                    (coil + hum) * (1.0 + 2.5 * self.coil_saturation),
                    np.tanh,
                    oversample=4,
                    sample_rate=SAMPLE_RATE,
                    linear_threshold=0.05,
                ).astype(np.float64)
                * env
            )
            _mix_mono(out, s0, sig * vel * 0.58 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 8. MosaicSynth


class MosaicSynth(_DownspoutBaseSynth):
    """Micro-granular / mosaic tile re-synthesizer."""

    def __init__(
        self,
        *,
        tile_ms: float = 45.0,
        scatter: float = 0.45,
        harmonic_tilt: float = 0.5,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.tile_ms: float = float(np.clip(tile_ms, 8.0, 200.0))
        self.scatter: float = float(np.clip(scatter, 0.0, 1.0))
        self.harmonic_tilt: float = float(np.clip(harmonic_tilt, 0.0, 1.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "tile_ms": ParameterSpec("tile_ms", self.tile_ms, 8.0, 200.0, unit="ms"),
            "scatter": ParameterSpec("scatter", self.scatter, 0.0, 1.0),
            "harmonic_tilt": ParameterSpec(
                "harmonic_tilt", self.harmonic_tilt, 0.0, 1.0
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
        tile_n = max(64, round(self.tile_ms * 0.001 * SAMPLE_RATE))
        hop = max(32, tile_n // 2)
        win = np.hanning(tile_n)
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            env = _adsr(n_s, gate_s, 0.04, 0.15, 0.85, 0.35).astype(np.float64)
            pos = 0
            while pos + tile_n <= n_s:
                ratio = (
                    float(rng.choice([0.5, 1.0, 1.5, 2.0]))
                    if float(rng.random()) < self.scatter
                    else 1.0
                )
                gt = (pos + np.arange(tile_n, dtype=np.float64)) / float(SAMPLE_RATE)
                grain = (
                    np.sin(2.0 * np.pi * f_hz * ratio * gt)
                    + self.harmonic_tilt
                    * 0.45
                    * np.sin(2.0 * np.pi * 2.0 * f_hz * ratio * gt)
                ) * win
                tile_pan = float(
                    np.clip(
                        pan + float(rng.uniform(-0.6, 0.6)) * self.scatter, -1.0, 1.0
                    )
                )
                g_env = float(env[min(n_s - 1, pos + tile_n // 2)])
                _mix_mono(
                    out, s0 + pos, grain * g_env * vel * 0.48 * self.gain, pan=tile_pan
                )
                pos += hop
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 9. PaddySynth


class PaddySynth(_DownspoutBaseSynth):
    """Shimmering ambient bell-swell & pad synthesizer."""

    def __init__(
        self,
        *,
        shimmer: float = 0.65,
        attack_s: float = 0.3,
        release_s: float = 1.1,
        cutoff_hz: float = 4800.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.shimmer: float = float(np.clip(shimmer, 0.0, 1.0))
        self.attack_s: float = max(0.01, float(attack_s))
        self.release_s: float = max(0.05, float(release_s))
        self.cutoff_hz: float = float(np.clip(cutoff_hz, 400.0, 14000.0))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "shimmer": ParameterSpec("shimmer", self.shimmer, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.01, 4.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.05, 6.0, unit="s"
            ),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", self.cutoff_hz, 400.0, 14000.0, unit="Hz"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.35, 0.82, self.release_s).astype(
                np.float64
            )
            pad = (
                0.65 * np.sin(2.0 * np.pi * f_hz * t)
                + 0.35 * np.sin(2.0 * np.pi * f_hz * 1.004 * t)
                + self.shimmer * 0.3 * np.sin(2.0 * np.pi * f_hz * 2.0 * t)
                + self.shimmer
                * 0.2
                * np.sin(2.0 * np.pi * f_hz * 3.005 * t)
                * np.exp(-t / 1.4)
            )
            _mix_mono(out, s0, pad * env * vel * 0.52 * self.gain, pan=pan)
        out = _apply_liquid_lowpass(out, self.cutoff_hz, 0.15, poles=2)
        out = _apply_stereo_chorus(out, rate_hz=0.4, mix=0.45)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 10. PrattSynth


class PrattSynth(_DownspoutBaseSynth):
    """Chebyshev / polynomial waveshaping harmonic synthesizer."""

    def __init__(
        self,
        *,
        order: int = 5,
        index: float = 0.75,
        even_balance: float = 0.5,
        attack_s: float = 0.015,
        release_s: float = 0.3,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.order: int = max(2, min(9, int(order)))
        self.index: float = float(np.clip(index, 0.05, 1.0))
        self.even_balance: float = float(np.clip(even_balance, 0.0, 1.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "order": ParameterSpec("order", float(self.order), 2.0, 9.0),
            "index": ParameterSpec("index", self.index, 0.05, 1.0),
            "even_balance": ParameterSpec("even_balance", self.even_balance, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 2.0, unit="s"),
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.22, 0.72, self.release_s).astype(
                np.float64
            )
            x = np.cos(2.0 * np.pi * f_hz * t) * (self.index * (0.35 + 0.65 * env))
            t_prev2 = np.ones_like(x)
            t_prev1 = x.copy()
            sig = t_prev1.copy()
            for k in range(2, self.order + 1):
                tk = 2.0 * x * t_prev1 - t_prev2
                w = (self.even_balance if (k % 2 == 0) else 1.0) / float(k)
                sig += w * tk
                t_prev2, t_prev1 = t_prev1, tk
            sig -= float(np.mean(sig))
            _mix_mono(out, s0, sig * env * vel * 0.55 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 11. SnatchSynth


class SnatchSynth(_DownspoutBaseSynth):
    """Micro-sample capture & rhythmic slice-playback instrument."""

    def __init__(
        self,
        *,
        source: AudioBuffer | None = None,
        slices: int = 8,
        reverse_chance: float = 0.25,
        attack_s: float = 0.005,
        release_s: float = 0.12,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.slices: int = max(2, min(32, int(slices)))
        self.reverse_chance: float = float(np.clip(reverse_chance, 0.0, 1.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.005, float(release_s))
        if source is not None:
            self._buf = np.mean(np.asarray(source.data, dtype=np.float64), axis=0)
        else:
            n_b = int(1.0 * SAMPLE_RATE)
            t = np.arange(n_b, dtype=np.float64) / float(SAMPLE_RATE)
            rng = np.random.default_rng(self.seed)
            self._buf = (
                0.55 * np.sin(2.0 * np.pi * (110.0 + 330.0 * t) * t)
                + 0.35 * np.sin(2.0 * np.pi * 440.0 * t) * np.sin(2.0 * np.pi * 8.0 * t)
                + 0.15
                * rng.standard_normal(n_b)
                * (0.5 + 0.5 * np.sin(2.0 * np.pi * 16.0 * t))
            )

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "slices": ParameterSpec("slices", float(self.slices), 2.0, 32.0),
            "reverse_chance": ParameterSpec(
                "reverse_chance", self.reverse_chance, 0.0, 1.0
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 1.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.005, 2.0, unit="s"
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
        slice_len = max(64, self._buf.size // self.slices)
        for s0, n_s, gate_s, f_hz, vel, pan, midi_p in spans:
            sl_i = midi_p % self.slices
            seg = self._buf[sl_i * slice_len : (sl_i + 1) * slice_len].copy()
            if float(rng.random()) < self.reverse_chance:
                seg = seg[::-1]
            if tuning is not None and seg.size > 1:
                std_hz = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
                ratio = float(np.clip(f_hz / max(std_hz, 1e-6), 0.25, 4.0))
                if abs(ratio - 1.0) > 1e-4:
                    pos = np.remainder(
                        np.arange(n_s, dtype=np.float64) * ratio, float(seg.size - 1)
                    )
                    sig = np.interp(pos, np.arange(seg.size, dtype=np.float64), seg)
                else:
                    reps = (n_s + seg.size - 1) // max(1, seg.size)
                    sig = np.tile(seg, reps)[:n_s]
            else:
                reps = (n_s + seg.size - 1) // max(1, seg.size)
                sig = np.tile(seg, reps)[:n_s]
            env = _adsr(n_s, gate_s, self.attack_s, 0.08, 0.9, self.release_s).astype(
                np.float64
            )
            _mix_mono(out, s0, sig * env * vel * 0.7 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 12. StrataSynth


class StrataSynth(_DownspoutBaseSynth):
    """Layered geological / spectral harmonic strata pad synthesizer."""

    def __init__(
        self,
        *,
        strata_count: int = 5,
        spread: float = 0.65,
        attack_s: float = 0.28,
        release_s: float = 1.0,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.strata_count: int = max(2, min(8, int(strata_count)))
        self.spread: float = float(np.clip(spread, 0.0, 1.0))
        self.attack_s: float = max(0.01, float(attack_s))
        self.release_s: float = max(0.05, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "strata_count": ParameterSpec(
                "strata_count", float(self.strata_count), 2.0, 8.0
            ),
            "spread": ParameterSpec("spread", self.spread, 0.0, 1.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.01, 4.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.05, 6.0, unit="s"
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
        ratios = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.3, 0.85, self.release_s).astype(
                np.float64
            )
            for k in range(self.strata_count):
                r = ratios[k]
                f = f_hz * r
                if f >= SAMPLE_RATE * 0.42:
                    continue
                lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * (0.15 + 0.09 * k) * t + k)
                layer = np.sin(2.0 * np.pi * f * t) * lfo / (1.0 + 0.45 * k)
                l_pan = float(
                    np.clip(
                        pan
                        + ((k / max(1, self.strata_count - 1)) - 0.5)
                        * 1.4
                        * self.spread,
                        -1.0,
                        1.0,
                    )
                )
                _mix_mono(out, s0, layer * env * vel * 0.45 * self.gain, pan=l_pan)
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 13. TrajectorySynth


class TrajectorySynth(_DownspoutBaseSynth):
    """2D polygon-bounce billiard trajectory phase / vector synthesizer."""

    def __init__(
        self,
        *,
        sides: int = 5,
        angle_rad: float = 0.78,
        speed: float = 1.0,
        attack_s: float = 0.015,
        release_s: float = 0.35,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        self.sides: int = max(3, min(12, int(sides)))
        self.angle_rad: float = float(angle_rad)
        self.speed: float = float(np.clip(speed, 0.25, 4.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.01, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "sides": ParameterSpec("sides", float(self.sides), 3.0, 12.0),
            "angle_rad": ParameterSpec(
                "angle_rad", self.angle_rad, 0.0, 6.2832, unit="rad"
            ),
            "speed": ParameterSpec("speed", self.speed, 0.25, 4.0),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 2.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.01, 4.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            env = _adsr(n_s, gate_s, self.attack_s, 0.2, 0.8, self.release_s).astype(
                np.float32, copy=False
            )
            base_f = f_hz * self.speed
            phase_off = 0.18 * math.sin(self.angle_rad)
            os_factor = 1 if n_s < 8 else (8 if base_f >= 1000.0 else 4)
            n_os = n_s * os_factor
            sr_os = float(SAMPLE_RATE * os_factor)
            t_os = np.arange(n_os, dtype=np.float64) / sr_os
            ph_x = (base_f * t_os) % 1.0
            ph_y = (base_f * t_os + phase_off) % 1.0
            px = 2.0 * np.abs(2.0 * ph_x - 1.0) - 1.0
            py = 2.0 * np.abs(2.0 * ph_y - 1.0) - 1.0
            theta = np.arctan2(py, px) + self.angle_rad
            sector = 2.0 * math.pi / self.sides
            poly_r = np.cos(math.pi / self.sides) / np.maximum(
                0.35,
                np.cos((theta % sector) - math.pi / self.sides),
            )
            stereo_os = np.empty((2, n_os), dtype=np.float32)
            stereo_os[0] = np.tanh(px * poly_r).astype(np.float32)
            stereo_os[1] = np.tanh(py * poly_r).astype(np.float32)
            if os_factor > 1:
                import soxr

                down = soxr.resample(
                    np.ascontiguousarray(stereo_os.T, dtype=np.float32),
                    sr_os,
                    float(SAMPLE_RATE),
                    quality="HQ",
                ).T.astype(np.float32, copy=False)
                if down.shape[1] < n_s:
                    down = np.pad(down, ((0, 0), (0, n_s - down.shape[1])))
                stereo = down[:, :n_s]
            else:
                stereo = stereo_os
            scale = env * np.float32(vel * 0.55 * self.gain)
            s1 = min(total, s0 + n_s)
            m = s1 - s0
            if m > 0:
                gl = np.float32(math.cos((pan + 1.0) * 0.25 * math.pi))
                gr = np.float32(math.sin((pan + 1.0) * 0.25 * math.pi))
                out[0, s0:s1] += stereo[0, :m] * scale[:m] * gl
                out[1, s0:s1] += stereo[1, :m] * scale[:m] * gr
        return self._finalize(out, cc_events, tl, total)


# ------------------------------------------------------------------ 14. TuneySynth


class TuneySynth(_DownspoutBaseSynth):
    """Pitched melodic chiptune / toy-box synthesizer (``tuney-vst``)."""

    WAVEFORMS: tuple[str, ...] = ("pulse25", "pulse50", "triangle", "toy_bell")

    def __init__(
        self,
        *,
        waveform: str = "pulse25",
        arpeggio_semitones: int = 0,
        arp_hz: float = 15.0,
        attack_s: float = 0.004,
        release_s: float = 0.16,
        gain: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__(gain=gain, seed=seed)
        wf = str(waveform).strip().lower()
        if wf not in self.WAVEFORMS:
            raise ParameterValidationError(
                f"TuneySynth waveform must be one of {self.WAVEFORMS}, got {waveform!r}"
            )
        self.waveform: str = wf
        self.arpeggio_semitones: int = max(0, min(12, int(arpeggio_semitones)))
        self.arp_hz: float = float(np.clip(arp_hz, 4.0, 40.0))
        self.attack_s: float = max(0.002, float(attack_s))
        self.release_s: float = max(0.005, float(release_s))

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "arpeggio_semitones": ParameterSpec(
                "arpeggio_semitones", float(self.arpeggio_semitones), 0.0, 12.0
            ),
            "arp_hz": ParameterSpec("arp_hz", self.arp_hz, 4.0, 40.0, unit="Hz"),
            "attack_s": ParameterSpec("attack_s", self.attack_s, 0.002, 1.0, unit="s"),
            "release_s": ParameterSpec(
                "release_s", self.release_s, 0.005, 2.0, unit="s"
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
        for s0, n_s, gate_s, f_hz, vel, pan, _mp in spans:
            t = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
            env = _adsr(n_s, gate_s, self.attack_s, 0.12, 0.72, self.release_s).astype(
                np.float64
            )
            if self.arpeggio_semitones > 0:
                arp_step = (np.floor(t * self.arp_hz).astype(np.int64)) % 2
                f_inst = f_hz * np.where(
                    arp_step == 1, 2.0 ** (self.arpeggio_semitones / 12.0), 1.0
                )
                inc = np.clip(f_inst / float(SAMPLE_RATE), 1e-6, 0.45)
                ph = np.cumsum(inc) % 1.0
            else:
                inc = np.full(
                    n_s,
                    float(np.clip(f_hz / float(SAMPLE_RATE), 1e-6, 0.45)),
                    dtype=np.float64,
                )
                ph = (f_hz * t) % 1.0

            def _blep_res(p_arr: np.ndarray, dt_arr: np.ndarray) -> np.ndarray:
                res = np.zeros_like(p_arr)
                m1 = p_arr < dt_arr
                u1 = np.where(m1, p_arr / np.maximum(dt_arr, 1e-12), 0.0)
                res = np.where(m1, u1 + u1 - u1 * u1 - 1.0, res)
                m2 = p_arr > (1.0 - dt_arr)
                u2 = np.where(m2, (p_arr - 1.0) / np.maximum(dt_arr, 1e-12), 0.0)
                res = np.where(m2, u2 * u2 + u2 + u2 + 1.0, res)
                return res

            if self.waveform in ("pulse25", "pulse50"):
                pw = 0.25 if self.waveform == "pulse25" else 0.5
                sig = (
                    np.where(ph < pw, 1.0, -1.0)
                    + _blep_res(ph, inc)
                    - _blep_res((ph - pw) % 1.0, inc)
                    - (2.0 * pw - 1.0)
                )
            elif self.waveform == "triangle":
                sig = 2.0 * np.abs(2.0 * ph - 1.0) - 1.0
            else:
                w = 2.0 * np.pi * f_hz * t
                sig = (
                    np.sin(w)
                    + 0.45 * np.sin(2.76 * w) * np.exp(-t / 0.18)
                    + 0.25 * np.sin(5.4 * w) * np.exp(-t / 0.08)
                )
            sig = np.round(sig * 32.0) / 32.0
            sig = (
                _sosfilt(
                    _biquad_bandpass_sos(min(6000.0, f_hz * 3.0), 0.7), sig, axis=0
                )
                * 0.4
                + sig * 0.6
            )
            _mix_mono(out, s0, sig * env * vel * 0.52 * self.gain, pan=pan)
        return self._finalize(out, cc_events, tl, total)


__all__ = [
    "BasilicoSynth",
    "CampioneSynth",
    "FathomSynth",
    "FloozySynth",
    "GenieSynth",
    "GremlinSynth",
    "MagnetoSynth",
    "MosaicSynth",
    "PaddySynth",
    "PrattSynth",
    "SnatchSynth",
    "StrataSynth",
    "TrajectorySynth",
    "TuneySynth",
]
