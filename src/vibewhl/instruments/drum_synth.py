"""Pure-Python modular DrumSynth engine conforming to InstrumentProtocol (7 models + ds_patch)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    oversampled_process,
    oversampled_saturate,
    polyblep_square_bank_os,
)
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    apply_note_expression_post,
    build_note_expression_curves,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

DrumSynthModel = Literal["kick", "snare", "clap", "hat", "cymbal", "tom", "fm_perc"]
DRUM_SYNTH_MODELS: tuple[DrumSynthModel, ...] = (
    "kick",
    "snare",
    "clap",
    "hat",
    "cymbal",
    "tom",
    "fm_perc",
)

DEFAULT_GM_MODEL_MAP: dict[int, DrumSynthModel] = {
    35: "kick",
    36: "kick",
    38: "snare",
    40: "snare",
    39: "clap",
    42: "hat",
    44: "hat",
    46: "hat",
    49: "cymbal",
    51: "cymbal",
    52: "cymbal",
    55: "cymbal",
    41: "tom",
    43: "tom",
    45: "tom",
    47: "tom",
    48: "tom",
    50: "tom",
    56: "fm_perc",
    75: "fm_perc",
}


@dataclass(frozen=True)
class DrumSynthPatch:
    """Declarative patch for one DrumSynth voice model."""

    model: DrumSynthModel = "kick"
    pitch_hz: float = 55.0
    pitch_env_st: float = 24.0
    pitch_decay_ms: float = 45.0
    decay_ms: float = 280.0
    tone_hz: float = 4500.0
    snap: float = 0.5
    noise_mix: float = 0.25
    fm_ratio: float = 2.4
    fm_index: float = 3.0
    drive: float = 0.2
    gain_db: float = 0.0
    pan: float = 0.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "pitch_hz": float(self.pitch_hz),
            "pitch_env_st": float(self.pitch_env_st),
            "pitch_decay_ms": float(self.pitch_decay_ms),
            "decay_ms": float(self.decay_ms),
            "tone_hz": float(self.tone_hz),
            "snap": float(self.snap),
            "noise_mix": float(self.noise_mix),
            "fm_ratio": float(self.fm_ratio),
            "fm_index": float(self.fm_index),
            "drive": float(self.drive),
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DrumSynthPatch:
        model = str(data.get("model", "kick")).strip().lower()
        if model not in DRUM_SYNTH_MODELS:
            raise ValueError(
                f"Unknown DrumSynth model {model!r}. Valid: {', '.join(DRUM_SYNTH_MODELS)}"
            )
        return cls(
            model=model,  # type: ignore[arg-type]
            pitch_hz=float(data.get("pitch_hz", 55.0)),
            pitch_env_st=float(data.get("pitch_env_st", 24.0)),
            pitch_decay_ms=float(data.get("pitch_decay_ms", 45.0)),
            decay_ms=float(data.get("decay_ms", 280.0)),
            tone_hz=float(data.get("tone_hz", 4500.0)),
            snap=float(data.get("snap", 0.5)),
            noise_mix=float(data.get("noise_mix", 0.25)),
            fm_ratio=float(data.get("fm_ratio", 2.4)),
            fm_index=float(data.get("fm_index", 3.0)),
            drive=float(data.get("drive", 0.2)),
            gain_db=float(data.get("gain_db", 0.0)),
            pan=float(data.get("pan", 0.0)),
            seed=int(data.get("seed", 42)),
        )


_MODEL_DEFAULTS: dict[DrumSynthModel, dict[str, Any]] = {
    "kick": {
        "pitch_hz": 50.0,
        "pitch_env_st": 28.0,
        "pitch_decay_ms": 42.0,
        "decay_ms": 340.0,
        "tone_hz": 3200.0,
        "snap": 0.45,
        "noise_mix": 0.05,
        "drive": 0.25,
    },
    "snare": {
        "pitch_hz": 185.0,
        "pitch_env_st": 9.0,
        "pitch_decay_ms": 25.0,
        "decay_ms": 210.0,
        "tone_hz": 5500.0,
        "snap": 0.65,
        "noise_mix": 0.58,
        "drive": 0.2,
    },
    "clap": {
        "pitch_hz": 1100.0,
        "pitch_env_st": 0.0,
        "pitch_decay_ms": 15.0,
        "decay_ms": 230.0,
        "tone_hz": 2600.0,
        "snap": 0.7,
        "noise_mix": 1.0,
        "drive": 0.18,
    },
    "hat": {
        "pitch_hz": 680.0,
        "pitch_env_st": 0.0,
        "pitch_decay_ms": 10.0,
        "decay_ms": 75.0,
        "tone_hz": 9500.0,
        "snap": 0.5,
        "noise_mix": 0.45,
        "drive": 0.1,
    },
    "cymbal": {
        "pitch_hz": 520.0,
        "pitch_env_st": 0.0,
        "pitch_decay_ms": 10.0,
        "decay_ms": 950.0,
        "tone_hz": 8500.0,
        "snap": 0.4,
        "noise_mix": 0.5,
        "drive": 0.12,
    },
    "tom": {
        "pitch_hz": 125.0,
        "pitch_env_st": 12.0,
        "pitch_decay_ms": 55.0,
        "decay_ms": 320.0,
        "tone_hz": 2800.0,
        "snap": 0.35,
        "noise_mix": 0.08,
        "drive": 0.18,
    },
    "fm_perc": {
        "pitch_hz": 260.0,
        "pitch_env_st": 7.0,
        "pitch_decay_ms": 30.0,
        "decay_ms": 240.0,
        "tone_hz": 6200.0,
        "snap": 0.5,
        "noise_mix": 0.1,
        "fm_ratio": 2.73,
        "fm_index": 4.2,
        "drive": 0.2,
    },
}


def ds_patch(model: DrumSynthModel = "kick", **overrides: Any) -> DrumSynthPatch:
    """Create a ``DrumSynthPatch`` starting from sensible defaults for ``model``."""
    key = str(model).strip().lower()
    if key not in _MODEL_DEFAULTS:
        raise ValueError(
            f"Unknown DrumSynth model {model!r}. Valid: {', '.join(DRUM_SYNTH_MODELS)}"
        )
    params = dict(_MODEL_DEFAULTS[key])  # type: ignore[index]
    params["model"] = key
    params.update(overrides)
    return DrumSynthPatch.from_dict(params)


@lru_cache(maxsize=256)
def _cached_butter_sos(
    order: int,
    cutoffs: tuple[float, ...],
    btype: str,
    sr: int,
) -> np.ndarray:
    from scipy.signal import butter

    wn: float | list[float] = cutoffs[0] if len(cutoffs) == 1 else list(cutoffs)
    return np.asarray(
        butter(order, wn, btype=btype, fs=sr, output="sos"), dtype=np.float64
    )


def _synth_drum_voice(
    patch: DrumSynthPatch,
    *,
    velocity: int = 100,
    sr: int = SAMPLE_RATE,
    hit_index: int = 0,
    _metal_cache: dict[tuple[float, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Synthesize one mono float32 drum hit for ``patch``."""
    from scipy.signal import sosfilt

    vel_norm = float(np.clip(velocity, 1, 127)) / 127.0
    decay_s = max(0.015, float(patch.decay_ms) * 1e-3 * (0.75 + 0.35 * vel_norm))
    n = max(64, round((decay_s * 2.5 + 0.04) * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(int(patch.seed) + int(hit_index) * 997)
    noise = rng.standard_normal(n)

    model = patch.model
    amp_env = np.exp(-t / max(0.005, decay_s * 0.45))
    # Short anti-click attack
    att = min(n, max(1, int(0.001 * sr)))
    amp_env[:att] *= np.linspace(0.0, 1.0, att)

    if model in ("kick", "tom"):
        p_tau = max(0.002, float(patch.pitch_decay_ms) * 1e-3)
        freq = float(patch.pitch_hz) * np.power(
            2.0, (float(patch.pitch_env_st) * np.exp(-t / p_tau)) / 12.0
        )
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        body = np.sin(phase) * amp_env
        click_env = np.exp(-t / 0.004)
        click = noise * click_env * float(patch.snap) * 0.35
        sig = body + click * (0.5 + 0.5 * vel_norm)
    elif model == "snare":
        p_tau = max(0.002, float(patch.pitch_decay_ms) * 1e-3)
        freq = float(patch.pitch_hz) * np.power(
            2.0, (float(patch.pitch_env_st) * np.exp(-t / p_tau)) / 12.0
        )
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        body = np.sin(phase) * np.exp(-t / max(0.01, decay_s * 0.3))
        hp_hz = round(float(np.clip(patch.tone_hz * 0.25, 200.0, sr * 0.4)), 2)
        sos_hp = _cached_butter_sos(2, (hp_hz,), "highpass", sr)
        snare_noise = sosfilt(sos_hp, noise) * amp_env
        nm = float(np.clip(patch.noise_mix, 0.0, 1.0))
        sig = (1.0 - nm * 0.65) * body + nm * snare_noise
    elif model == "clap":
        # Multi-burst handclap envelope (3 micro-bursts + diffused tail)
        env_c = np.zeros(n, dtype=np.float64)
        for burst_ms in (0.0, 11.0, 22.0):
            s0 = round(burst_ms * 1e-3 * sr)
            if s0 < n:
                rem = n - s0
                env_c[s0:] += np.exp(-np.arange(rem) / max(1.0, 0.009 * sr))
        tail_s0 = round(0.030 * sr)
        if tail_s0 < n:
            rem = n - tail_s0
            env_c[tail_s0:] += 0.7 * np.exp(
                -np.arange(rem) / max(1.0, decay_s * 0.5 * sr)
            )
        bp_lo = round(float(np.clip(patch.tone_hz * 0.45, 200.0, sr * 0.4)), 2)
        bp_hi = round(float(np.clip(patch.tone_hz * 1.4, bp_lo + 100.0, sr * 0.45)), 2)
        sos_bp = _cached_butter_sos(2, (bp_lo, bp_hi), "bandpass", sr)
        sig = sosfilt(sos_bp, noise) * env_c
    elif model in ("hat", "cymbal"):
        # 6 inharmonic metallic band-limited PolyBLEP square oscillators + high-passed noise
        ratios = (2.0, 3.0, 4.16, 5.43, 6.79, 8.21)
        base_f = max(80.0, float(patch.pitch_hz))
        cache_key = (base_f, sr)
        cached = _metal_cache.get(cache_key) if _metal_cache is not None else None
        if cached is not None and cached.size >= n:
            metal = cached[:n]
        else:
            freqs = tuple(base_f * r for r in ratios if base_f * r < sr * 0.45)
            if freqs:
                bank = polyblep_square_bank_os(
                    freqs, n, sample_rate=sr, oversample=4
                ).astype(np.float64, copy=False)
                metal = bank * (float(len(freqs)) / float(len(ratios)))
            else:
                metal = np.zeros(n, dtype=np.float64)
            if _metal_cache is not None:
                _metal_cache[cache_key] = metal
        nm = float(np.clip(patch.noise_mix, 0.0, 1.0))
        raw = (1.0 - nm) * metal + nm * noise
        hp_hz = round(float(np.clip(patch.tone_hz * 0.6, 1500.0, sr * 0.44)), 2)
        sos_hp = _cached_butter_sos(2, (hp_hz,), "highpass", sr)
        sig = sosfilt(sos_hp, raw) * amp_env
    else:  # fm_perc
        p_tau = max(0.002, float(patch.pitch_decay_ms) * 1e-3)
        carrier_f = float(patch.pitch_hz) * np.power(
            2.0, (float(patch.pitch_env_st) * np.exp(-t / p_tau)) / 12.0
        )
        mod_f = carrier_f * max(0.1, float(patch.fm_ratio))
        mod_env = np.exp(-t / max(0.005, decay_s * 0.35))
        mod_phase = 2.0 * np.pi * np.cumsum(mod_f) / float(sr)
        car_phase = 2.0 * np.pi * np.cumsum(carrier_f) / float(sr)
        sig = (
            np.sin(car_phase + float(patch.fm_index) * mod_env * np.sin(mod_phase))
            * amp_env
        )

    # Tone lowpass filter (velocity-brightened)
    cut_hz = round(
        float(np.clip(patch.tone_hz * (0.65 + 0.55 * vel_norm), 80.0, sr * 0.45)), 2
    )
    if cut_hz < sr * 0.44 and model not in ("hat", "cymbal"):
        sos_lp = _cached_butter_sos(2, (cut_hz,), "lowpass", sr)
        sig = sosfilt(sos_lp, sig)

    # Soft saturation drive (4x oversampled to suppress harmonic aliasing)
    drv = max(0.0, float(patch.drive))
    if drv > 1e-4:
        k32 = np.float32(1.0 + drv * 8.0)
        inv_tanh_k32 = np.float32(1.0 / float(np.tanh(float(k32))))
        sig = oversampled_saturate(
            sig.astype(np.float32, copy=False),
            lambda x: np.tanh(x * k32) * inv_tanh_k32,
            oversample=4,
            sample_rate=sr,
            linear_threshold=0.05,
        ).astype(np.float64, copy=False)

    # Normalize with nominal per-voice headroom & scale by velocity + patch gain_db
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = sig * (0.75 / peak)
    gain_lin = (10.0 ** (float(patch.gain_db) / 20.0)) * (0.25 + 0.75 * vel_norm)
    return (sig * gain_lin).astype(np.float32)


def _soft_knee_bus_ceiling(arr: np.ndarray) -> np.ndarray:
    """Apply stereo-linked smooth tanh soft-knee limiting above 0.8 linear."""
    if arr.ndim == 2:
        mag = np.max(np.abs(arr), axis=1, keepdims=True)
    else:
        mag = np.abs(arr)
    over = mag > 0.8
    if not np.any(over):
        return arr
    target = np.where(over, 0.8 + 0.2 * np.tanh((mag - 0.8) / 0.2), mag)
    gain = np.where(over, target / np.maximum(mag, 1e-12), 1.0)
    return arr * gain


@dataclass
class DrumSynth(ExpressiveInstrumentMixin):
    """Modular pure-Python DrumSynth conforming to ``InstrumentProtocol``."""

    _thread_safe: bool = field(default=True, init=False, repr=False, compare=False)
    model: DrumSynthModel | None = None
    patches: dict[int, DrumSynthPatch] = field(default_factory=dict)
    gain_db: float = 0.0
    name: str = "drum_synth"
    choke_groups: dict[int, int] = field(default_factory=dict)
    pad_fx: dict[int, Any] = field(default_factory=dict)
    pad_output_bus: dict[int, str] = field(default_factory=dict)
    ds_patches: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model is not None:
            m = str(self.model).strip().lower()
            if m not in DRUM_SYNTH_MODELS:
                raise ParameterValidationError(
                    f"Unknown DrumSynth model {self.model!r}. Valid: {', '.join(DRUM_SYNTH_MODELS)}"
                )
            self.model = m  # type: ignore[assignment]
        if not self.patches and self.model is None:
            self.patches = {
                note: ds_patch(mdl) for note, mdl in DEFAULT_GM_MODEL_MAP.items()
            }

    def load_ds_patch(self, pitch: int, path_or_text: str | Path) -> DrumSynth:
        """Bind a DrumSynth v2.0 ``.ds`` file path or INI text to a MIDI pad ``pitch``."""
        p_int = int(pitch)
        if not (0 <= p_int <= 127):
            raise ParameterValidationError(f"MIDI pitch must be in 0..127, got {pitch}")
        self.ds_patches[p_int] = str(path_or_text)
        return self

    def set_choke_group(self, pitch: int, group: int) -> DrumSynth:
        """Assign ``pitch`` to a mutually-exclusive choke group ID."""
        self.choke_groups[int(pitch)] = int(group)
        return self

    def set_pad_fx(self, pitch: int, fx: Any) -> DrumSynth:
        """Attach an ``FXChain`` or audio callable to a single drum pad."""
        self.pad_fx[int(pitch)] = fx
        return self

    def multiout_targets(self) -> tuple[str, ...]:
        """Return sorted unique explicit output bus names configured on pads."""
        return tuple(sorted({str(v) for v in self.pad_output_bus.values() if v}))

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain_db": ParameterSpec(
                name="gain_db",
                default=0.0,
                min_value=-48.0,
                max_value=24.0,
                unit="dB",
                description="Master output gain in dB",
            ),
            "tone_freq_hz": ParameterSpec(
                name="tone_freq_hz",
                default=55.0,
                min_value=20.0,
                max_value=8000.0,
                unit="Hz",
                description="Drum voice body oscillator base frequency",
            ),
            "tone_decay_ms": ParameterSpec(
                name="tone_decay_ms",
                default=180.0,
                min_value=5.0,
                max_value=4000.0,
                unit="ms",
                description="Drum voice body decay time",
            ),
            "pitch_env_semitones": ParameterSpec(
                name="pitch_env_semitones",
                default=24.0,
                min_value=-48.0,
                max_value=72.0,
                unit="semitones",
                description="Pitch envelope sweep depth",
            ),
            "pitch_decay_ms": ParameterSpec(
                name="pitch_decay_ms",
                default=35.0,
                min_value=1.0,
                max_value=1000.0,
                unit="ms",
                description="Pitch envelope decay time",
            ),
            "noise_level": ParameterSpec(
                name="noise_level",
                default=0.25,
                min_value=0.0,
                max_value=1.0,
                description="Noise generator blend level",
            ),
            "noise_decay_ms": ParameterSpec(
                name="noise_decay_ms",
                default=120.0,
                min_value=5.0,
                max_value=4000.0,
                unit="ms",
                description="Noise envelope decay time",
            ),
            "noise_cutoff_hz": ParameterSpec(
                name="noise_cutoff_hz",
                default=4000.0,
                min_value=100.0,
                max_value=20000.0,
                unit="Hz",
                description="Noise filter cutoff frequency",
            ),
            "click_level": ParameterSpec(
                name="click_level",
                default=0.2,
                min_value=0.0,
                max_value=1.0,
                description="Transient attack click level",
            ),
            "drive": ParameterSpec(
                name="drive",
                default=1.0,
                min_value=0.5,
                max_value=10.0,
                description="Output saturation drive",
            ),
        }

    def _resolve_patch(self, pitch: int) -> DrumSynthPatch:
        if pitch in self.patches:
            return self.patches[pitch]
        if self.model is not None:
            return ds_patch(self.model)
        mdl = DEFAULT_GM_MODEL_MAP.get(pitch, "fm_perc")
        return ds_patch(mdl)

    def parameters(self) -> dict[str, float]:
        return {"gain_db": float(self.gain_db)}

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gain_db": ParameterSpec(
                name="gain_db",
                default=0.0,
                min_value=-48.0,
                max_value=24.0,
                unit="dB",
                description="Master output gain in dB",
            )
        }

    def _render_core(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.5,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
        collect_stems: bool = False,
        default_bus: str = "master",
    ) -> dict[str, AudioBuffer]:
        tl = timeline if timeline is not None else Timeline(bpm=120.0)
        sr = SAMPLE_RATE

        if duration_seconds is not None:
            total_s = float(duration_seconds)
        elif duration_beats is not None:
            total_s = tl.beats_to_seconds(float(duration_beats))
        elif notes:
            last_end = max(float(n.start_beat) + float(n.duration_beats) for n in notes)
            total_s = tl.beats_to_seconds(last_end) + float(tail_seconds)
        else:
            total_s = 0.5
        total_samples = max(1, round(total_s * sr))

        auto_map = dict(param_automation) if param_automation else {}
        # Evaluate master gain_db automation if provided
        gain_curve: np.ndarray | None = None
        if "gain_db" in auto_map:
            raw_g = auto_map["gain_db"]
            if hasattr(raw_g, "evaluate"):
                g_arr = np.asarray(raw_g.evaluate(tl, total_samples), dtype=np.float64)
            elif isinstance(raw_g, np.ndarray):
                g_arr = np.asarray(raw_g, dtype=np.float64).reshape(-1)
                if g_arr.size < total_samples:
                    g_arr = np.pad(g_arr, (0, total_samples - g_arr.size), mode="edge")
                else:
                    g_arr = g_arr[:total_samples]
            else:
                g_arr = np.full(total_samples, float(raw_g), dtype=np.float64)
            gain_curve = np.power(10.0, g_arr / 20.0).astype(np.float32)
        master_gain = float(10.0 ** (float(self.gain_db) / 20.0))

        # Index CC and pitch-bend events by beat for lookup at note onset
        cc_sorted = sorted(cc_events or (), key=lambda c: float(c.beat))
        pb_sorted = sorted(pitch_bends or (), key=lambda p: float(p.beat))

        def _cc_at(controller: int, beat: float, default: int) -> int:
            val = default
            for ev in cc_sorted:
                if float(ev.beat) > beat + 1e-9:
                    break
                if int(ev.controller) == controller:
                    val = int(ev.value)
            return val

        def _pb_at(beat: float) -> float:
            st = 0.0
            for ev in pb_sorted:
                if float(ev.beat) > beat + 1e-9:
                    break
                st = float(ev.semitones)
            return st

        # Sort notes chronologically so choke groups cut earlier hits cleanly
        sorted_notes = sorted(
            enumerate(notes), key=lambda pair: float(pair[1].start_beat)
        )
        # Precompute choke cut sample for each note index
        choke_cut_sample: dict[int, int] = {}
        if self.choke_groups:
            last_in_group: dict[int, int] = {}
            for order_i, (_, note) in enumerate(sorted_notes):
                grp = self.choke_groups.get(int(note.pitch))
                if grp is not None:
                    if grp in last_in_group:
                        prev_i = last_in_group[grp]
                        choke_cut_sample[prev_i] = max(
                            0, int(tl.beats_to_samples(float(note.start_beat)))
                        )
                    last_in_group[grp] = order_i

        # Only allocate per-pad buffers for pads with per-pad FX; otherwise mix
        # directly into destination stem/mix buffers to avoid N_pads full-song copies.
        pad_buffers: dict[int, np.ndarray] = {}
        stems: dict[str, np.ndarray] = {}
        ds_cache: dict[str, AudioBuffer] = {}
        metal_cache: dict[tuple[float, int], np.ndarray] = {}
        hit_cache: dict[tuple[Any, ...], np.ndarray] = {}

        for order_i, (hit_idx, note) in enumerate(sorted_notes):
            start_idx = max(0, int(tl.beats_to_samples(float(note.start_beat))))
            if start_idx >= total_samples:
                continue
            pitch = int(note.pitch)
            beat = float(note.start_beat)

            cc7 = _cc_at(7, beat, 127) / 127.0
            cc11 = _cc_at(11, beat, 127) / 127.0
            cc10 = (_cc_at(10, beat, 64) - 64.0) / 64.0
            cc74 = _cc_at(74, beat, 64)
            pb_st = _pb_at(beat)
            tuning_ratio = 1.0
            if tuning is not None and hasattr(tuning, "note_to_freq"):
                et_hz = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
                t_hz = float(tuning.note_to_freq(pitch))
                if et_hz > 0.0 and t_hz > 0.0:
                    tuning_ratio = t_hz / et_hz

            if pitch in self.ds_patches:
                ds_src = self.ds_patches[pitch]
                if ds_src not in ds_cache:
                    from vibewhl.instruments.drumsynth import render_drumsynth

                    ds_cache[ds_src] = render_drumsynth(ds_src)
                ds_buf = ds_cache[ds_src]
                vel_scale = 0.25 + 0.75 * (
                    float(np.clip(note.velocity, 1, 127)) / 127.0
                )
                seg_len = min(total_samples - start_idx, ds_buf.num_samples)
                if seg_len <= 0:
                    continue
                seg = (
                    ds_buf.data[:, :seg_len] * np.float32(vel_scale * cc7 * cc11)
                ).copy()
                patch_pan = 0.0
            else:
                patch = self._resolve_patch(pitch)
                overrides: dict[str, Any] = {}
                prefix = f"pad_{pitch}."
                for k, curve in auto_map.items():
                    if k.startswith(prefix):
                        sub = k[len(prefix) :]
                        if hasattr(curve, "evaluate"):
                            c_arr = np.asarray(curve.evaluate(tl, total_samples))
                            val = float(c_arr[min(start_idx, c_arr.size - 1)])
                        elif hasattr(curve, "__len__"):
                            val = float(curve[min(start_idx, len(curve) - 1)])
                        else:
                            val = float(curve)
                        if sub in (
                            "pitch_hz",
                            "decay_ms",
                            "tone_hz",
                            "snap",
                            "noise_mix",
                            "drive",
                            "gain_db",
                            "pan",
                        ):
                            overrides[sub] = val
                if abs(pb_st) > 1e-4 or abs(tuning_ratio - 1.0) > 1e-4:
                    base_p = float(overrides.get("pitch_hz", patch.pitch_hz))
                    overrides["pitch_hz"] = (
                        base_p * (2.0 ** (pb_st / 12.0)) * tuning_ratio
                    )
                if cc74 != 64:
                    base_t = float(overrides.get("tone_hz", patch.tone_hz))
                    overrides["tone_hz"] = float(
                        np.clip(
                            base_t * (2.0 ** ((cc74 - 64.0) / 32.0)), 120.0, sr * 0.45
                        )
                    )
                if overrides:
                    d = patch.to_dict()
                    d.update(overrides)
                    patch = DrumSynthPatch.from_dict(d)

                uses_noise = patch.model in ("snare", "clap", "hat", "cymbal") or (
                    patch.model in ("kick", "tom") and float(patch.snap) > 1e-6
                )
                rr_slot = (hit_idx & 3) if uses_noise else 0
                hit_key = (
                    patch.model,
                    round(float(patch.pitch_hz), 3),
                    round(float(patch.pitch_env_st), 3),
                    round(float(patch.pitch_decay_ms), 3),
                    round(float(patch.decay_ms), 3),
                    round(float(patch.tone_hz), 2),
                    round(float(patch.snap), 4),
                    round(float(patch.noise_mix), 4),
                    round(float(patch.fm_ratio), 4),
                    round(float(patch.fm_index), 4),
                    round(float(patch.drive), 4),
                    round(float(patch.gain_db), 3),
                    int(patch.seed),
                    int(note.velocity),
                    sr,
                    rr_slot,
                )
                mono = hit_cache.get(hit_key)
                if mono is None:
                    mono = _synth_drum_voice(
                        patch,
                        velocity=int(note.velocity),
                        sr=sr,
                        hit_index=rr_slot,
                        _metal_cache=metal_cache,
                    )
                    hit_cache[hit_key] = mono
                seg_len = min(total_samples - start_idx, mono.shape[0])
                if seg_len <= 0:
                    continue
                seg = np.vstack([mono[:seg_len], mono[:seg_len]]) * np.float32(
                    cc7 * cc11
                )
                patch_pan = float(patch.pan)

            # Apply choke group fade-out if a subsequent note in the same group triggers
            cut_at = choke_cut_sample.get(order_i)
            if cut_at is not None and cut_at < start_idx + seg_len:
                rel_cut = max(0, cut_at - start_idx)
                fade_n = min(rel_cut, max(1, round(0.005 * sr)))
                if fade_n > 0:
                    fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                    seg[:, rel_cut - fade_n : rel_cut] *= fade[np.newaxis, :]
                seg = seg[:, :rel_cut]
                seg_len = seg.shape[1]
                if seg_len <= 0:
                    continue

            _, expr_timbre, expr_pres, mod_x, mod_y = build_note_expression_curves(
                note, prev_pitch=None, start_idx=start_idx, voice_len=seg_len, tl=tl
            )
            seg = apply_note_expression_post(
                seg,
                timbre_curve=expr_timbre,
                pressure_curve=expr_pres,
                mod_x_offset=mod_x,
                mod_y_offset=mod_y,
                resample_pitch=False,
            )
            pan = float(np.clip(patch_pan + float(note.pan) + cc10, -1.0, 1.0))
            ang = (pan + 1.0) * (np.pi / 4.0)
            seg[0] *= float(np.cos(ang)) * np.sqrt(2.0)
            seg[1] *= float(np.sin(ang)) * np.sqrt(2.0)
            if pitch in self.pad_fx:
                target_buf = pad_buffers.get(pitch)
                if target_buf is None:
                    target_buf = np.zeros((2, total_samples), dtype=np.float32)
                    pad_buffers[pitch] = target_buf
            else:
                bus_key = (
                    self.pad_output_bus.get(pitch, default_bus)
                    if collect_stems
                    else "mix"
                )
                target_buf = stems.get(bus_key)
                if target_buf is None:
                    target_buf = np.zeros((2, total_samples), dtype=np.float32)
                    stems[bus_key] = target_buf
            target_buf[:, start_idx : start_idx + seg_len] += seg

        # Apply per-pad FX (only for pads that have pad_fx) and sum into stems
        for pitch, pbuf in pad_buffers.items():
            buf = AudioBuffer(pbuf, sr)
            fx_stage = self.pad_fx.get(pitch)
            if fx_stage is not None:
                proc_fn = getattr(fx_stage, "process", fx_stage)
                buf = proc_fn(buf).pad_or_trim(total_samples)
            bus_key = (
                self.pad_output_bus.get(pitch, default_bus) if collect_stems else "mix"
            )
            if bus_key not in stems:
                stems[bus_key] = np.zeros((2, total_samples), dtype=np.float32)
            stems[bus_key] += buf.data

        if not stems:
            key = default_bus if collect_stems else "mix"
            stems[key] = np.zeros((2, total_samples), dtype=np.float32)

        out_stems: dict[str, AudioBuffer] = {}
        for k, arr in stems.items():
            if gain_curve is not None:
                arr = arr * gain_curve[np.newaxis, :]
            elif abs(master_gain - 1.0) > 1e-6:
                arr = arr * np.float32(master_gain)
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > 0.8:
                arr = oversampled_process(
                    arr,
                    _soft_knee_bus_ceiling,
                    oversample=4,
                    frames_first=True,
                    chunk_size=65536,
                ).astype(np.float32)
                post_peak = float(np.max(np.abs(arr)))
                if post_peak > 1.0:
                    arr = arr * np.float32(1.0 / post_peak)
            out_stems[k] = AudioBuffer(arr, sr)
        return out_stems

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.5,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        return self._render_core(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            tuning=tuning,
            param_automation=param_automation,
            collect_stems=False,
        )["mix"]

    def render_stems(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.5,
        default_bus: str = "master",
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]:
        """Render drum pads grouped by ``pad_output_bus`` (fallback ``default_bus``)."""
        return self._render_core(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            tuning=tuning,
            param_automation=param_automation,
            collect_stems=True,
            default_bus=default_bus,
        )

    def inspect(self) -> dict[str, Any]:
        """Return read-only DrumSynth model and per-pitch patch metadata."""
        return {
            "name": self.name,
            "model": self.model,
            "gain_db": float(self.gain_db),
            "patches": {int(k): v.to_dict() for k, v in sorted(self.patches.items())},
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        from vibewhl.core.presets import Preset

        return Preset(
            name=name or self.name,
            kind="drum_synth",
            tags=list(tags or []),
            params={
                "model": self.model,
                "gain_db": float(self.gain_db),
                "patches": {str(int(k)): v.to_dict() for k, v in self.patches.items()},
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> DrumSynth:
        if preset.kind != "drum_synth":
            raise ValueError(
                f"DrumSynth.from_preset() requires kind='drum_synth', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        patches_raw = raw.get("patches", {})
        patches = {
            int(k): DrumSynthPatch.from_dict(v)
            for k, v in patches_raw.items()
            if isinstance(v, Mapping)
        }
        return cls(
            model=raw.get("model"),
            patches=patches,
            gain_db=float(raw.get("gain_db", 0.0)),
            name=preset.name,
        )
