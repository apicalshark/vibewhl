"""Sample playback, Multi-Zone Sampler, and Beat Slicer instruments."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import librosa
import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments.protocol import ExpressiveInstrumentMixin, ParameterSpec
from vibewhl.instruments.sfz import (
    _apply_pitch_bend_resample,
    _apply_sfz_filter,
    _build_cc_curve,
    _build_pitch_bend_curve,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset


def reverse_buffer(buf: AudioBuffer) -> AudioBuffer:
    """Return a time-reversed copy of `buf` (built-in `reverseBuffer`)."""
    return AudioBuffer(buf.data[:, ::-1].copy())


def time_stretch(buf: AudioBuffer, rate: float) -> AudioBuffer:
    """Pitch-preserving time stretch (`rate > 1.0` speeds up, `rate < 1.0` slows down)."""
    if rate <= 0.0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if buf.num_samples == 0 or abs(rate - 1.0) < 1e-4:
        return AudioBuffer(buf.data.copy())
    left = librosa.effects.time_stretch(buf.data[0].astype(np.float32), rate=float(rate))
    right = librosa.effects.time_stretch(buf.data[1].astype(np.float32), rate=float(rate))
    length = min(len(left), len(right))
    return AudioBuffer(np.vstack([left[:length], right[:length]]).astype(np.float32))


def _resolve_audio_source(source: str | Path | AudioBuffer) -> AudioBuffer:
    if isinstance(source, AudioBuffer):
        return source
    p = Path(source)
    if p.exists() and p.is_file():
        if p.suffix.lower() == ".ds":
            from vibewhl.instruments.drumsynth import render_drumsynth

            return render_drumsynth(p)
        return AudioBuffer.load_wav(p)
    key = str(source)
    from vibewhl.instruments.drum_kit import DRUM_PRESETS, render_drum_preset

    if key in DRUM_PRESETS:
        return render_drum_preset(key)
    from vibewhl.instruments.sample_library import load_sample

    return load_sample(key)


def _adsr_envelope(
    total_samples: int,
    note_samples: int,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
) -> np.ndarray:
    """Compute a click-free ADSR amplitude envelope of length `total_samples`."""
    env = np.zeros(total_samples, dtype=np.float32)
    att_n = max(1, round(attack_s * SAMPLE_RATE))
    dec_n = max(1, round(decay_s * SAMPLE_RATE))
    rel_n = max(1, round(release_s * SAMPLE_RATE))
    sus = float(np.clip(sustain, 0.0, 1.0))

    gate_end = min(total_samples, max(1, note_samples))
    a_end = min(gate_end, att_n)
    if a_end > 0:
        env[:a_end] = np.linspace(0.0, 1.0, a_end, dtype=np.float32)

    d_end = min(gate_end, a_end + dec_n)
    if d_end > a_end:
        env[a_end:d_end] = np.linspace(1.0, sus, d_end - a_end, dtype=np.float32)

    if gate_end > d_end:
        env[d_end:gate_end] = sus

    rel_start_val = float(env[gate_end - 1]) if gate_end > 0 else 0.0
    r_end = min(total_samples, gate_end + rel_n)
    if r_end > gate_end:
        env[gate_end:r_end] = (
            rel_start_val * (np.linspace(1.0, 0.0, r_end - gate_end, dtype=np.float32) ** 1.5)
        )
    return env


def _tile_with_crossfade(src: np.ndarray, target_len: int) -> np.ndarray:
    """Loop `src` `(2, M)` to `target_len` with smooth raised-cosine seam crossfades."""
    src_len = src.shape[1]
    if src_len >= target_len:
        return src[:, :target_len].copy()
    xf = min(256, src_len // 8)
    if xf < 2:
        reps = (target_len + src_len - 1) // src_len
        return np.tile(src, (1, reps))[:, :target_len]

    out = np.zeros((2, target_len), dtype=np.float32)
    head = min(src_len, target_len)
    out[:, :head] = src[:, :head]
    pos = head
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
    fade_out = 1.0 - fade_in
    while pos < target_len:
        c = min(xf, src_len, pos)
        out[:, pos - c : pos] = out[:, pos - c : pos] * fade_out[:c] + src[:, :c] * fade_in[:c]
        rem = min(src_len - c, target_len - pos)
        if rem > 0:
            out[:, pos : pos + rem] = src[:, c : c + rem]
            pos += rem
        else:
            break
    return out


def _apply_declick_fadeout(seg: np.ndarray, max_fade: int = 96) -> None:
    """Apply a short in-place raised-cosine fade-out to prevent truncation clicks."""
    n = seg.shape[1]
    f = min(max_fade, n // 4)
    if f > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
        seg[:, -f:] *= ramp[np.newaxis, :]


def _loop_with_crossfade(
    src: np.ndarray,
    target_len: int,
    *,
    loop_start: int = 0,
    loop_end: int | None = None,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Loop stereo `(2, N)` array to `target_len` with equal-power sine/cosine boundary crossfades."""
    src_len = src.shape[1]
    if src_len == 0 or target_len <= 0:
        return np.zeros((2, max(0, target_len)), dtype=np.float32)

    ls = max(0, min(int(loop_start), src_len - 2))
    le_raw = src_len if loop_end is None or loop_end <= ls else int(loop_end)
    le = max(ls + 2, min(le_raw, src_len))
    if target_len <= le:
        return src[:, :target_len].copy()

    loop_seg = src[:, ls:le]
    loop_len = loop_seg.shape[1]

    max_xf = loop_len // 4 if loop_len >= 8 else loop_len // 2
    xf = max(0, min(int(crossfade_samples), max_xf))
    out = np.zeros((2, target_len), dtype=np.float32)
    head = min(le, target_len)
    out[:, :head] = src[:, :head]
    pos = head

    if xf > 1:
        theta = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
        fade_out = np.cos(theta)[np.newaxis, :]
        fade_in = np.sin(theta)[np.newaxis, :]
        stride = max(1, loop_len - xf)
        while pos < target_len:
            c = min(xf, pos)
            if c > 0:
                out[:, pos - c : pos] = (
                    out[:, pos - c : pos] * fade_out[:, :c]
                    + loop_seg[:, :c] * fade_in[:, :c]
                )
            rem_need = target_len - pos
            copy_n = min(stride, rem_need)
            if copy_n > 0:
                out[:, pos : pos + copy_n] = loop_seg[:, xf : xf + copy_n]
            pos += max(1, copy_n)
    else:
        while pos < target_len:
            take = min(loop_len, target_len - pos)
            out[:, pos : pos + take] = loop_seg[:, :take]
            pos += take

    return out


def _eval_note_expression_curve(
    points: Sequence[tuple[float, float]] | None,
    note_start_beat: float,
    start_idx: int,
    voice_len: int,
    tl: Timeline,
    *,
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Interpolate a per-note `(beat_offset, value)` expression curve over `[0, voice_len)`."""
    if not points or voice_len <= 0:
        return None
    sorted_pts = sorted(points, key=lambda pt: pt[0])
    xs = np.array(
        [tl.beats_to_samples(note_start_beat + float(b_off)) - start_idx for b_off, _ in sorted_pts],
        dtype=np.float64,
    )
    ys = np.array([float(val) for _, val in sorted_pts], dtype=np.float64)
    if clip_range is not None:
        ys = np.clip(ys, clip_range[0], clip_range[1])
    idx = np.arange(voice_len, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _cc10_to_pan(cc10_seg: np.ndarray) -> np.ndarray:
    """Map normalized MIDI CC10 (`0..1`, center `64/127`) to `[-1.0, 1.0]` stereo pan."""
    return np.clip((cc10_seg.astype(np.float32) * 127.0 - 64.0) / 63.0, -1.0, 1.0)


def _apply_equal_power_pan(voice: np.ndarray, pan: float | np.ndarray) -> None:
    """Apply constant-power stereo panning in-place to `(2, N)` float32 `voice`."""
    if isinstance(pan, np.ndarray):
        p_norm = np.clip(pan, -1.0, 1.0).astype(np.float32, copy=False)
        if float(np.max(np.abs(p_norm))) <= 1e-3:
            return
        angle = (p_norm + 1.0) * (np.pi / 4.0)
        sqrt2 = np.float32(math.sqrt(2.0))
        voice[0] *= np.cos(angle) * sqrt2
        voice[1] *= np.sin(angle) * sqrt2
    else:
        if abs(pan) <= 1e-3:
            return
        p_norm_f = float(np.clip(pan, -1.0, 1.0))
        angle_f = (p_norm_f + 1.0) * (np.pi / 4.0)
        voice[0] *= float(np.cos(angle_f)) * math.sqrt(2.0)
        voice[1] *= float(np.sin(angle_f)) * math.sqrt(2.0)


def _pitch_resample_stereo(stereo: np.ndarray, semitones: float) -> np.ndarray:
    """Resample `(2, N)` float32 stereo audio by `semitones` using soxr VHQ float rates."""
    if abs(semitones) < 1e-4 or stereo.shape[1] == 0:
        return stereo
    ratio = float(2.0 ** (semitones / 12.0))
    # Resample from effective rate `SAMPLE_RATE * ratio` to `SAMPLE_RATE` -> plays faster (higher pitch)
    src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
    pitched_fc = soxr.resample(
        np.ascontiguousarray(stereo.T), src_rate, float(SAMPLE_RATE), quality="VHQ"
    )
    return np.ascontiguousarray(pitched_fc.T, dtype=np.float32)


def _apply_voice_filter(
    voice: np.ndarray,
    *,
    note_n: int,
    filter_type: str,
    cutoff_hz: float | None,
    resonance_db: float,
    flt_env_amount: float,
    flt_attack_s: float,
    flt_decay_s: float,
    flt_sustain: float,
    flt_release_s: float,
    cc74_seg: np.ndarray | None,
    timbre_seg: np.ndarray | None = None,
) -> np.ndarray:
    """Apply optional multi-mode filter with filter ADSR envelope, CC74, and per-note timbre modulation."""
    has_env = abs(flt_env_amount) > 1e-4
    has_cc74 = cc74_seg is not None
    has_timbre = timbre_seg is not None
    if cutoff_hz is None and not has_env and not has_cc74 and not has_timbre:
        return voice

    voice_len = voice.shape[1]
    if cutoff_hz is None and has_timbre and timbre_seg is not None and not has_env:
        fc_curve = 250.0 * np.power(18000.0 / 250.0, np.clip(timbre_seg.astype(np.float64), 0.0, 1.0))
    else:
        base_fc = float(cutoff_hz) if cutoff_hz is not None else 18000.0
        fc_curve = np.full(voice_len, base_fc, dtype=np.float64)
        if has_timbre and timbre_seg is not None:
            fc_curve = fc_curve * np.power(2.0, (np.clip(timbre_seg.astype(np.float64), 0.0, 1.0) - 0.5) * 4.0)

    if has_env:
        flt_env = _adsr_envelope(
            voice_len,
            note_n,
            flt_attack_s,
            flt_decay_s,
            flt_sustain,
            flt_release_s,
        ).astype(np.float64)
        if abs(flt_env_amount) <= 10.0:
            fc_curve = fc_curve * np.power(2.0, flt_env_amount * flt_env)
        else:
            fc_curve = fc_curve + flt_env_amount * flt_env

    if has_cc74 and cc74_seg is not None:
        fc_curve = fc_curve * np.power(2.0, (cc74_seg.astype(np.float64) - 0.5) * 4.0)

    fc_curve = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
    return _apply_sfz_filter(
        voice,
        fil_type=filter_type,
        cutoff_hz=float(fc_curve[0]),
        resonance_db=resonance_db,
        cutoff_curve_hz=fc_curve,
    )


def _sustain_pedal_lookup(
    cc_events: Sequence[CCEvent] | None,
    tl: Timeline,
    total_samples: int,
    *,
    channel: int | None = None,
) -> tuple[list[int], list[int]]:
    downs = sorted(
        tl.beats_to_samples(c.beat)
        for c in (cc_events or [])
        if c.controller == 64
        and c.value >= 64
        and (channel is None or int(c.channel) == channel)
    )
    ups = sorted(
        tl.beats_to_samples(c.beat)
        for c in (cc_events or [])
        if c.controller == 64
        and c.value < 64
        and (channel is None or int(c.channel) == channel)
    )
    return downs, ups


def _sustained_end(sample_idx: int, downs: list[int], ups: list[int], total_samples: int) -> int:
    if not downs:
        return sample_idx
    downs_before = [d for d in downs if d <= sample_idx]
    if not downs_before:
        return sample_idx
    last_down = downs_before[-1]
    ups_after = [u for u in ups if u > last_down]
    if not ups_after:
        return max(sample_idx, total_samples)
    return max(sample_idx, ups_after[0]) if ups_after[0] > sample_idx else sample_idx


class SampleInstrument(ExpressiveInstrumentMixin):
    """Pitched / one-shot / crossfade-looped audio sampler with filter, CC, pitch bend, and tuning."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        root_note: Annotated[int, Param(min=0, max=127, unit="MIDI note", description="Unity-pitch MIDI root note")] = 60,
        start_frac: Annotated[float, Param(min=0.0, max=0.99, unit="ratio", description="Normalized sample trim start")] = 0.0,
        end_frac: Annotated[float, Param(min=0.01, max=1.0, unit="ratio", description="Normalized sample trim end")] = 1.0,
        reverse: bool = False,
        loop: bool = False,
        loop_start: int | None = None,
        loop_end: int | None = None,
        loop_crossfade_ms: Annotated[float, Param(min=0.0, unit="ms", description="Loop boundary crossfade duration")] = 10.0,
        loop_crossfade_samples: Annotated[
            int | None, Param(min=0, unit="samples", description="Optional loop crossfade length in samples (overrides loop_crossfade_ms)")
        ] = None,
        attack_s: Annotated[float, Param(min=0.0, unit="s", description="Envelope attack time")] = 0.003,
        decay_s: Annotated[float, Param(min=0.0, unit="s", description="Envelope decay time")] = 0.1,
        sustain: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Envelope sustain level")] = 1.0,
        release_s: Annotated[float, Param(min=0.0, unit="s", description="Envelope release time")] = 0.08,
        one_shot: bool = False,
        filter_type: str = "lpf_2p",
        cutoff_hz: float | None = None,
        resonance_db: float = 0.0,
        flt_env_amount: float = 0.0,
        flt_attack_s: float | None = None,
        flt_decay_s: float | None = None,
        flt_sustain: float | None = None,
        flt_release_s: float | None = None,
    ) -> None:
        buf = _resolve_audio_source(source)
        self.source: str | None = str(source) if isinstance(source, (str, Path)) else None
        self.start_frac = float(np.clip(start_frac, 0.0, 0.99))
        self.end_frac = float(np.clip(end_frac, 0.01, 1.0))
        self.reverse = bool(reverse)
        s_idx = round(self.start_frac * buf.num_samples)
        e_idx = round(self.end_frac * buf.num_samples)
        e_idx = max(s_idx + 1, min(buf.num_samples, e_idx))
        trimmed = AudioBuffer(buf.data[:, s_idx:e_idx].copy())
        self.buffer: AudioBuffer = reverse_buffer(trimmed) if self.reverse else trimmed
        self.root_note = int(root_note)
        self.loop = bool(loop)
        self.loop_start = int(loop_start) if loop_start is not None else None
        self.loop_end = int(loop_end) if loop_end is not None else None
        self.loop_crossfade_ms = max(0.0, float(loop_crossfade_ms))
        self.loop_crossfade_samples: int | None = (
            max(0, int(loop_crossfade_samples)) if loop_crossfade_samples is not None else None
        )
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)
        self.one_shot = bool(one_shot)
        self.filter_type = str(filter_type).lower()
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db = max(0.0, float(resonance_db))
        self.flt_env_amount = float(flt_env_amount)
        self.flt_attack_s = self.attack_s if flt_attack_s is None else float(flt_attack_s)
        self.flt_decay_s = self.decay_s if flt_decay_s is None else float(flt_decay_s)
        self.flt_sustain = self.sustain if flt_sustain is None else float(flt_sustain)
        self.flt_release_s = self.release_s if flt_release_s is None else float(flt_release_s)

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"
            ),
            "attack_s": ParameterSpec("attack_s", 0.003, min_value=0.0, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", 0.1, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", 1.0, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", 0.08, min_value=0.0, max_value=None, unit="s"),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz",
                self.cutoff_hz if self.cutoff_hz is not None else SAMPLE_RATE * 0.45,
                min_value=25.0,
                max_value=SAMPLE_RATE * 0.45,
                unit="Hz",
            ),
            "attack_s": ParameterSpec("attack_s", self.attack_s, min_value=0.0, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", self.sustain, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", self.release_s, min_value=0.0, max_value=None, unit="s"),
        }

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this SampleInstrument configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            raise ValueError(
                "Cannot serialize SampleInstrument constructed from an in-memory AudioBuffer without a source path/ID."
            )
        params: dict[str, Any] = {
            "root_note": self.root_note,
            "start_frac": self.start_frac,
            "end_frac": self.end_frac,
            "reverse": self.reverse,
            "loop": self.loop,
            "attack_s": self.attack_s,
            "decay_s": self.decay_s,
            "sustain": self.sustain,
            "release_s": self.release_s,
            "one_shot": self.one_shot,
        }
        if self.loop_start is not None:
            params["loop_start"] = self.loop_start
        if self.loop_end is not None:
            params["loop_end"] = self.loop_end
        if abs(self.loop_crossfade_ms - 10.0) > 1e-6:
            params["loop_crossfade_ms"] = self.loop_crossfade_ms
        if self.loop_crossfade_samples is not None:
            params["loop_crossfade_samples"] = self.loop_crossfade_samples
        if self.filter_type != "lpf_2p":
            params["filter_type"] = self.filter_type
        if self.cutoff_hz is not None:
            params["cutoff_hz"] = self.cutoff_hz
        if self.resonance_db > 0.0:
            params["resonance_db"] = self.resonance_db
        if abs(self.flt_env_amount) > 1e-6:
            params["flt_env_amount"] = self.flt_env_amount
        return Preset(
            name=name or Path(self.source).stem,
            kind="sampler",
            tags=list(tags or []),
            instrument=self.source,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> SampleInstrument:
        """Reconstruct a ``SampleInstrument`` from a ``Preset`` preserving all settings."""
        if not preset.instrument:
            raise ValueError(f"Sampler preset '{preset.name}' requires `instrument` sample ID/path.")
        return cls(preset.instrument, **preset.params)

    def _pitch_sample(
        self,
        pitch: int,
        fine_pitch_cents: float = 0.0,
        *,
        semitones: float | None = None,
    ) -> np.ndarray:
        if semitones is not None:
            semis = float(semitones)
        else:
            semis = float(pitch - self.root_note) + (float(fine_pitch_cents) / 100.0)
        return _pitch_resample_stereo(self.buffer.data, semis)

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None, Param(min=0.0, unit="beats", description="Optional render length in beats")
        ] = None,
        duration_seconds: Annotated[
            float | None, Param(min=0.0, unit="s", description="Optional render length in seconds")
        ] = None,
        tail_seconds: Annotated[
            float, Param(min=0.0, unit="s", description="Extra decay tail appended after the last note")
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render pitched/looped `NoteEvent`s to a canonical stereo AudioBuffer."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(self.release_s, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or self.buffer.num_samples == 0:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        att_full = auto.get("attack_s")
        dec_full = auto.get("decay_s")
        sus_full = auto.get("sustain")
        rel_full = auto.get("release_s")

        # Per-channel CC7, CC10, CC11, CC74, CC64, and pitch-bend caches
        cc7_by_channel: dict[int, np.ndarray | None] = {}
        cc10_by_channel: dict[int, np.ndarray | None] = {}
        cc11_by_channel: dict[int, np.ndarray | None] = {}
        cc74_by_channel: dict[int, np.ndarray | None] = {}
        sustain_by_channel: dict[int, tuple[list[int], list[int]]] = {}
        pb_by_channel: dict[int, tuple[np.ndarray | None, float]] = {}

        def _get_cc7(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc7_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 7 and int(c.channel) == channel]
                cc7_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 7, 100, tl, total_samples) if ch_ev else None
                )
            return cc7_by_channel[channel]

        def _get_cc10(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc10_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 10 and int(c.channel) == channel]
                cc10_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 10, 64, tl, total_samples, hold_default_before_first=True)
                    if ch_ev
                    else None
                )
            return cc10_by_channel[channel]

        def _get_cc11(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc11_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 11 and int(c.channel) == channel]
                cc11_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 11, 127, tl, total_samples) if ch_ev else None
                )
            return cc11_by_channel[channel]

        def _get_cc74(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc74_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 74 and int(c.channel) == channel]
                cc74_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 74, 64, tl, total_samples, hold_default_before_first=True)
                    if ch_ev
                    else None
                )
            return cc74_by_channel[channel]

        def _get_sustain(channel: int) -> tuple[list[int], list[int]]:
            if not cc_events:
                return [], []
            if channel not in sustain_by_channel:
                sustain_by_channel[channel] = _sustain_pedal_lookup(
                    cc_events, tl, total_samples, channel=channel
                )
            return sustain_by_channel[channel]

        def _get_pb(channel: int) -> tuple[np.ndarray | None, float]:
            if not pitch_bends:
                return None, 1.0
            if channel not in pb_by_channel:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == channel]
                if ch_pbs:
                    curve = _build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    if float(np.max(np.abs(curve))) > 1e-4:
                        min_ratio = float(2.0 ** (float(np.min(curve)) / 12.0))
                        pb_by_channel[channel] = (curve, min_ratio)
                    else:
                        pb_by_channel[channel] = (None, 1.0)
                else:
                    pb_by_channel[channel] = (None, 1.0)
            return pb_by_channel[channel]

        out = np.zeros((2, total_samples), dtype=np.float32)
        pitch_cache: dict[float, np.ndarray] = {}
        xf_samples_base = (
            self.loop_crossfade_samples
            if self.loop_crossfade_samples is not None
            else round(self.loop_crossfade_ms * 0.001 * SAMPLE_RATE)
        )

        for note in notes:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            ch = int(note.channel)
            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                semis = hz_to_semitone_offset(target_hz, self.root_note)
            else:
                semis = float(note.pitch - self.root_note)
            semis_key = round(semis, 4)
            if semis_key not in pitch_cache:
                pitch_cache[semis_key] = self._pitch_sample(int(note.pitch), semitones=semis)
            src = pitch_cache[semis_key]
            src_len = src.shape[1]
            if src_len == 0:
                continue

            att_s = float(att_full[start_idx]) if att_full is not None else self.attack_s
            dec_s = float(dec_full[start_idx]) if dec_full is not None else self.decay_s
            sus_v = float(sus_full[start_idx]) if sus_full is not None else self.sustain
            rel_s = float(rel_full[start_idx]) if rel_full is not None else self.release_s

            ratio = float(2.0 ** (semis / 12.0))
            end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
            if not self.one_shot:
                sustain_downs, sustain_ups = _get_sustain(ch)
                end_idx = _sustained_end(end_idx, sustain_downs, sustain_ups, total_samples)
            note_n = max(1, end_idx - start_idx)
            rel_n = round(rel_s * SAMPLE_RATE)

            pb_curve, pb_min_ratio = _get_pb(ch)
            expr = note.expression
            expr_pitch_pts = expr.pitch if expr is not None and expr.pitch else None
            eff_min_ratio = pb_min_ratio
            if expr_pitch_pts:
                min_expr_cents = min(float(c) for _, c in expr_pitch_pts)
                eff_min_ratio = min(eff_min_ratio, float(2.0 ** (min_expr_cents / 1200.0)))

            max_frames = total_samples - start_idx
            if self.one_shot:
                voice_len = (
                    min(max_frames, math.ceil(src_len / max(1e-6, eff_min_ratio)) + 2)
                    if (pb_curve is not None or expr_pitch_pts)
                    else min(src_len, max_frames)
                )
            else:
                voice_len = min(note_n + rel_n, max_frames)
            if voice_len <= 0:
                continue

            pb_seg: np.ndarray | None = (
                pb_curve[start_idx : start_idx + voice_len].copy() if pb_curve is not None else None
            )
            if expr_pitch_pts:
                expr_pitch_cents = _eval_note_expression_curve(
                    expr_pitch_pts, note.start_beat, start_idx, voice_len, tl
                )
                if expr_pitch_cents is not None:
                    expr_semis = expr_pitch_cents / np.float32(100.0)
                    pb_seg = expr_semis if pb_seg is None else (pb_seg + expr_semis)

            has_pb = pb_seg is not None and pb_seg.size > 0 and float(np.max(np.abs(pb_seg))) > 1e-4

            need_src_len = voice_len
            if has_pb and pb_seg is not None:
                pb_ratios = np.power(2.0, pb_seg.astype(np.float64) / 12.0)
                need_src_len = max(voice_len, math.ceil(float(np.sum(pb_ratios))) + 4)

            if self.loop:
                ls = round(self.loop_start / ratio) if self.loop_start is not None else 0
                le = round(self.loop_end / ratio) if self.loop_end is not None else None
                eff_le = src_len if le is None or le <= ls else min(le, src_len)
                if need_src_len > eff_le:
                    src_ready = _loop_with_crossfade(
                        src,
                        need_src_len,
                        loop_start=ls,
                        loop_end=le,
                        crossfade_samples=xf_samples_base,
                    )
                else:
                    src_ready = src
            else:
                src_ready = src

            if has_pb and pb_seg is not None:
                voice = _apply_pitch_bend_resample(src_ready, pb_seg, voice_len)
                voice_len = voice.shape[1]
            else:
                take = min(voice_len, src_ready.shape[1])
                voice = src_ready[:, :take].copy()
                voice_len = take

            if voice_len <= 0:
                continue

            if not self.one_shot:
                env = _adsr_envelope(
                    voice_len,
                    note_n,
                    att_s,
                    dec_s,
                    sus_v,
                    rel_s,
                )
                voice = voice * env[np.newaxis, :]
                if voice_len <= note_n and voice_len == max_frames:
                    _apply_declick_fadeout(voice)
            elif voice_len < src_len:
                _apply_declick_fadeout(voice)

            timbre_seg = (
                _eval_note_expression_curve(
                    expr.timbre, note.start_beat, start_idx, voice_len, tl, clip_range=(0.0, 1.0)
                )
                if expr is not None and expr.timbre
                else None
            )
            cc74_full = _get_cc74(ch)
            voice = _apply_voice_filter(
                voice,
                note_n=note_n,
                filter_type=self.filter_type,
                cutoff_hz=self.cutoff_hz,
                resonance_db=self.resonance_db,
                flt_env_amount=self.flt_env_amount,
                flt_attack_s=self.flt_attack_s,
                flt_decay_s=self.flt_decay_s,
                flt_sustain=self.flt_sustain,
                flt_release_s=self.flt_release_s,
                cc74_seg=cc74_full[start_idx : start_idx + voice_len] if cc74_full is not None else None,
                timbre_seg=timbre_seg,
            )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice *= vel_gain
            if expr is not None and expr.pressure:
                pres_seg = _eval_note_expression_curve(
                    expr.pressure, note.start_beat, start_idx, voice_len, tl, clip_range=(0.0, 1.0)
                )
                if pres_seg is not None:
                    voice *= pres_seg[np.newaxis, :]
            cc7_full = _get_cc7(ch)
            if cc7_full is not None:
                voice *= cc7_full[start_idx : start_idx + voice_len][np.newaxis, :]
            cc11_full = _get_cc11(ch)
            if cc11_full is not None:
                voice *= cc11_full[start_idx : start_idx + voice_len][np.newaxis, :]

            cc10_full = _get_cc10(ch)
            if cc10_full is not None:
                pan_curve = np.clip(
                    float(note.pan) + _cc10_to_pan(cc10_full[start_idx : start_idx + voice_len]),
                    -1.0,
                    1.0,
                )
                _apply_equal_power_pan(voice, pan_curve)
            else:
                _apply_equal_power_pan(voice, float(note.pan))

            out[:, start_idx : start_idx + voice_len] += voice

        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)


@dataclass
class SampleZone:
    """A single key/velocity/round-robin zone inside a `MultiZoneSampler`."""

    source: str | Path | AudioBuffer
    lokey: int = 0
    hikey: int = 127
    root_note: int = 60
    lovel: int = 0
    hivel: int = 127
    rr_group: int | None = None
    loop: bool = False
    loop_start: int | None = None
    loop_end: int | None = None
    loop_crossfade_ms: float = 15.0
    one_shot: bool = False
    start_frac: float = 0.0
    end_frac: float = 1.0
    reverse: bool = False
    gain_db: float = 0.0
    pan: float = 0.0
    tune_cents: float = 0.0
    attack_s: float | None = None
    decay_s: float | None = None
    sustain: float | None = None
    release_s: float | None = None
    buffer: AudioBuffer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        buf = _resolve_audio_source(self.source)
        s_idx = round(float(np.clip(self.start_frac, 0.0, 0.99)) * buf.num_samples)
        e_idx = round(float(np.clip(self.end_frac, 0.01, 1.0)) * buf.num_samples)
        e_idx = max(s_idx + 1, min(buf.num_samples, e_idx))
        trimmed = AudioBuffer(buf.data[:, s_idx:e_idx].copy())
        self.buffer = reverse_buffer(trimmed) if self.reverse else trimmed
        self.lokey = int(np.clip(self.lokey, 0, 127))
        self.hikey = int(np.clip(self.hikey, 0, 127))
        self.root_note = int(np.clip(self.root_note, 0, 127))
        self.lovel = int(np.clip(self.lovel, 0, 127))
        self.hivel = int(np.clip(self.hivel, 0, 127))
        self.loop_crossfade_ms = max(0.0, float(self.loop_crossfade_ms))


class MultiZoneSampler(ExpressiveInstrumentMixin):
    """Programmatic in-memory multi-zone sampler with key/velocity splits, round-robin, crossfaded loops, and multi-mode filter."""

    def __init__(
        self,
        zones: Sequence[SampleZone] = (),
        *,
        attack_s: float = 0.005,
        decay_s: float = 0.15,
        sustain: float = 0.85,
        release_s: float = 0.2,
        filter_type: str = "lpf_2p",
        cutoff_hz: float | None = None,
        resonance_db: float = 0.0,
        flt_env_amount: float = 0.0,
        flt_attack_s: float | None = None,
        flt_decay_s: float | None = None,
        flt_sustain: float | None = None,
        flt_release_s: float | None = None,
    ) -> None:
        self.zones: list[SampleZone] = list(zones)
        self.attack_s = max(0.001, float(attack_s))
        self.decay_s = max(0.0, float(decay_s))
        self.sustain = float(np.clip(sustain, 0.0, 1.0))
        self.release_s = max(0.005, float(release_s))
        self.filter_type = str(filter_type).lower()
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db = max(0.0, float(resonance_db))
        self.flt_env_amount = float(flt_env_amount)
        self.flt_attack_s = self.attack_s if flt_attack_s is None else float(flt_attack_s)
        self.flt_decay_s = self.decay_s if flt_decay_s is None else float(flt_decay_s)
        self.flt_sustain = self.sustain if flt_sustain is None else float(flt_sustain)
        self.flt_release_s = self.release_s if flt_release_s is None else float(flt_release_s)
        self._pitched_cache: dict[tuple[int, float], np.ndarray] = {}

    def add_zone(self, zone: SampleZone) -> MultiZoneSampler:
        """Append a `SampleZone` to this sampler."""
        self.zones.append(zone)
        return self

    def _select_zones(
        self,
        pitch: int,
        velocity: int,
        rr_counters: dict[tuple[int, int], int],
    ) -> list[tuple[int, SampleZone]]:
        """Select matching `(zone_idx, SampleZone)` pairs applying round-robin per `rr_group`."""
        direct: list[tuple[int, SampleZone]] = []
        grouped: dict[int, list[tuple[int, SampleZone]]] = {}
        for idx, z in enumerate(self.zones):
            if z.lokey <= pitch <= z.hikey and z.lovel <= velocity <= z.hivel:
                if z.rr_group is None:
                    direct.append((idx, z))
                else:
                    grouped.setdefault(int(z.rr_group), []).append((idx, z))

        selected = list(direct)
        for grp_id, members in grouped.items():
            key = (pitch, grp_id)
            rr_idx = rr_counters.get(key, 0)
            rr_counters[key] = rr_idx + 1
            selected.append(members[rr_idx % len(members)])
        return selected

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
        """Render `notes` across matching key/velocity/round-robin zones."""
        tl = timeline or Timeline()
        max_rel = max(
            [self.release_s, *(z.release_s for z in self.zones if z.release_s is not None)],
            default=self.release_s,
        )
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(max_rel, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not self.zones:
            return AudioBuffer.silence(max(0, total_samples))

        # Per-channel CC11, CC74, CC64, and pitch-bend caches
        cc11_by_channel: dict[int, np.ndarray | None] = {}
        cc74_by_channel: dict[int, np.ndarray | None] = {}
        sustain_by_channel: dict[int, tuple[list[int], list[int]]] = {}
        pb_by_channel: dict[int, tuple[np.ndarray | None, float]] = {}

        def _get_cc11(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc11_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 11 and int(c.channel) == channel]
                cc11_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 11, 127, tl, total_samples) if ch_ev else None
                )
            return cc11_by_channel[channel]

        def _get_cc74(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc74_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 74 and int(c.channel) == channel]
                cc74_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 74, 64, tl, total_samples, hold_default_before_first=True)
                    if ch_ev
                    else None
                )
            return cc74_by_channel[channel]

        def _get_sustain(channel: int) -> tuple[list[int], list[int]]:
            if not cc_events:
                return [], []
            if channel not in sustain_by_channel:
                sustain_by_channel[channel] = _sustain_pedal_lookup(
                    cc_events, tl, total_samples, channel=channel
                )
            return sustain_by_channel[channel]

        def _get_pb(channel: int) -> tuple[np.ndarray | None, float]:
            if not pitch_bends:
                return None, 1.0
            if channel not in pb_by_channel:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == channel]
                if ch_pbs:
                    curve = _build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    if float(np.max(np.abs(curve))) > 1e-4:
                        min_ratio = float(2.0 ** (float(np.min(curve)) / 12.0))
                        pb_by_channel[channel] = (curve, min_ratio)
                    else:
                        pb_by_channel[channel] = (None, 1.0)
                else:
                    pb_by_channel[channel] = (None, 1.0)
            return pb_by_channel[channel]

        out = np.zeros((2, total_samples), dtype=np.float32)
        rr_counters: dict[tuple[int, int], int] = {}

        for note in sorted(notes, key=lambda n: (n.start_beat, n.pitch)):
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            vel = int(np.clip(note.velocity, 1, 127))
            matched = self._select_zones(int(note.pitch), vel, rr_counters)
            if not matched:
                continue

            ch = int(note.channel)
            pb_curve, pb_min_ratio = _get_pb(ch)
            sustain_downs, sustain_ups = _get_sustain(ch)
            cc74_full = _get_cc74(ch)
            cc11_full = _get_cc11(ch)
            max_frames = total_samples - start_idx

            for z_idx, zone in matched:
                if zone.buffer.num_samples == 0:
                    continue

                if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                    target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                    semis = hz_to_semitone_offset(target_hz, zone.root_note) + zone.tune_cents / 100.0
                else:
                    semis = float(note.pitch - zone.root_note) + zone.tune_cents / 100.0

                pkey = (z_idx, round(semis, 4))
                src = self._pitched_cache.get(pkey)
                if src is None:
                    src = _pitch_resample_stereo(zone.buffer.data, semis)
                    self._pitched_cache[pkey] = src
                src_len = src.shape[1]
                if src_len == 0:
                    continue

                ratio = float(2.0 ** (semis / 12.0))
                att_s = self.attack_s if zone.attack_s is None else zone.attack_s
                dec_s = self.decay_s if zone.decay_s is None else zone.decay_s
                sus = self.sustain if zone.sustain is None else zone.sustain
                rel_s = self.release_s if zone.release_s is None else zone.release_s

                end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
                if not zone.one_shot:
                    end_idx = _sustained_end(end_idx, sustain_downs, sustain_ups, total_samples)
                note_n = max(1, end_idx - start_idx)
                rel_n = round(rel_s * SAMPLE_RATE)

                if zone.one_shot:
                    voice_len = (
                        min(max_frames, math.ceil(src_len / max(1e-6, pb_min_ratio)) + 2)
                        if pb_curve is not None
                        else min(src_len, max_frames)
                    )
                else:
                    voice_len = min(note_n + rel_n, max_frames)
                if voice_len <= 0:
                    continue

                pb_seg = pb_curve[start_idx : start_idx + voice_len] if pb_curve is not None else None
                has_pb = pb_seg is not None and pb_seg.size > 0 and float(np.max(np.abs(pb_seg))) > 1e-4

                need_src_len = voice_len
                if has_pb and pb_seg is not None:
                    pb_ratios = np.power(2.0, pb_seg.astype(np.float64) / 12.0)
                    need_src_len = max(voice_len, math.ceil(float(np.sum(pb_ratios))) + 4)

                if zone.loop:
                    ls = round(zone.loop_start / ratio) if zone.loop_start is not None else 0
                    le = round(zone.loop_end / ratio) if zone.loop_end is not None else None
                    eff_le = src_len if le is None or le <= ls else min(le, src_len)
                    if need_src_len > eff_le:
                        xf_n = round(zone.loop_crossfade_ms * 0.001 * SAMPLE_RATE)
                        src_ready = _loop_with_crossfade(
                            src,
                            need_src_len,
                            loop_start=ls,
                            loop_end=le,
                            crossfade_samples=xf_n,
                        )
                    else:
                        src_ready = src
                else:
                    src_ready = src

                if has_pb and pb_seg is not None:
                    voice = _apply_pitch_bend_resample(src_ready, pb_seg, voice_len)
                    voice_len = voice.shape[1]
                else:
                    take = min(voice_len, src_ready.shape[1])
                    voice = src_ready[:, :take].copy()
                    voice_len = take

                if voice_len <= 0:
                    continue

                if not zone.one_shot:
                    env = _adsr_envelope(voice_len, note_n, att_s, dec_s, sus, rel_s)
                    voice *= env[np.newaxis, :]
                    if voice_len <= note_n and voice_len == max_frames:
                        _apply_declick_fadeout(voice)
                elif voice_len < src_len:
                    _apply_declick_fadeout(voice)

                voice = _apply_voice_filter(
                    voice,
                    note_n=note_n,
                    filter_type=self.filter_type,
                    cutoff_hz=self.cutoff_hz,
                    resonance_db=self.resonance_db,
                    flt_env_amount=self.flt_env_amount,
                    flt_attack_s=self.flt_attack_s,
                    flt_decay_s=self.flt_decay_s,
                    flt_sustain=self.flt_sustain,
                    flt_release_s=self.flt_release_s,
                    cc74_seg=cc74_full[start_idx : start_idx + voice_len] if cc74_full is not None else None,
                )

                vel_gain = vel / 127.0
                zone_gain = float(10.0 ** (zone.gain_db / 20.0)) * vel_gain
                voice *= zone_gain

                if cc11_full is not None:
                    voice *= cc11_full[start_idx : start_idx + voice_len][np.newaxis, :]

                comb_pan = float(np.clip(zone.pan + note.pan, -1.0, 1.0))
                if abs(comb_pan) > 1e-3:
                    angle = (comb_pan + 1.0) * (np.pi / 4.0)
                    voice[0] *= float(np.cos(angle)) * math.sqrt(2.0)
                    voice[1] *= float(np.sin(angle)) * math.sqrt(2.0)

                out[:, start_idx : start_idx + voice_len] += voice

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)


@dataclass
class SliceConfig:
    """Per-slice gain, pan, and pitch tuning overrides for `BeatSlicer`."""

    gain_db: float = 0.0
    pan: float = 0.0
    tune_semitones: float = 0.0


class BeatSlicer(ExpressiveInstrumentMixin):
    """Transient or grid-based audio beat slicer with one-shot mode, choke groups, and per-slice FX."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        num_slices: Annotated[
            int | None, Param(min=1, unit="slices", description="Optional equal-grid slice count (None = transient detection)")
        ] = None,
        base_note: Annotated[int, Param(min=0, max=127, unit="MIDI note", description="MIDI note mapped to slice 0")] = 48,
        fade_ms: Annotated[float, Param(min=0.0, unit="ms", description="Edge de-click fade duration per slice")] = 4.0,
        one_shot: bool = False,
        choke_groups: dict[int, Sequence[int]] | None = None,
        choke_fade_ms: Annotated[float, Param(min=0.5, unit="ms", description="Choke fade-out duration")] = 4.0,
        exclusive: bool = False,
        slice_fx: dict[int, Any] | None = None,
        slice_configs: Mapping[int, SliceConfig | Mapping[str, float]] | None = None,
    ) -> None:
        self.source: str | None = str(source) if isinstance(source, (str, Path)) else None
        self.num_slices: int | None = int(num_slices) if num_slices is not None else None
        self.fade_ms: float = float(fade_ms)
        self.buffer = _resolve_audio_source(source)
        self.base_note = int(base_note)
        self._fade_n = max(1, round(self.fade_ms * 0.001 * SAMPLE_RATE))
        self.one_shot = bool(one_shot)
        self.choke_groups: dict[int, list[int]] = (
            {int(k): [int(t) for t in v] for k, v in choke_groups.items()}
            if choke_groups is not None
            else {}
        )
        self.choke_fade_ms: float = max(0.5, float(choke_fade_ms))
        self.exclusive: bool = bool(exclusive)
        self.slice_fx: dict[int, Any] = {int(k): v for k, v in (slice_fx or {}).items()}
        self.slice_configs: dict[int, SliceConfig] = {}
        if slice_configs:
            for k, cfg in slice_configs.items():
                if isinstance(cfg, SliceConfig):
                    self.slice_configs[int(k)] = SliceConfig(
                        gain_db=float(cfg.gain_db),
                        pan=float(np.clip(cfg.pan, -1.0, 1.0)),
                        tune_semitones=float(cfg.tune_semitones),
                    )
                else:
                    self.slice_configs[int(k)] = SliceConfig(
                        gain_db=float(cfg.get("gain_db", 0.0)),
                        pan=float(np.clip(cfg.get("pan", 0.0), -1.0, 1.0)),
                        tune_semitones=float(cfg.get("tune_semitones", 0.0)),
                    )
        self.slices: list[AudioBuffer] = self._build_slices(self.num_slices, self.fade_ms)

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"
            ),
            "pitch_semitones": ParameterSpec(
                "pitch_semitones", 0.0, min_value=-24.0, max_value=24.0, unit="semitones"
            ),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return self.default_parameter_specs()

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this BeatSlicer configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            raise ValueError(
                "Cannot serialize BeatSlicer constructed from an in-memory AudioBuffer without a source path/ID."
            )
        params: dict[str, Any] = {
            "base_note": self.base_note,
            "fade_ms": self.fade_ms,
        }
        if self.num_slices is not None:
            params["num_slices"] = self.num_slices
        if self.one_shot:
            params["one_shot"] = True
        if self.choke_groups:
            params["choke_groups"] = {
                str(k): [int(t) for t in v] for k, v in sorted(self.choke_groups.items())
            }
        if abs(self.choke_fade_ms - 4.0) > 1e-6:
            params["choke_fade_ms"] = self.choke_fade_ms
        if self.exclusive:
            params["exclusive"] = True
        if self.slice_configs:
            params["slice_configs"] = {
                str(k): {
                    "gain_db": cfg.gain_db,
                    "pan": cfg.pan,
                    "tune_semitones": cfg.tune_semitones,
                }
                for k, cfg in sorted(self.slice_configs.items())
            }
        return Preset(
            name=name or Path(self.source).stem,
            kind="beat_slicer",
            tags=list(tags or []),
            instrument=self.source,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> BeatSlicer:
        """Reconstruct a ``BeatSlicer`` from a ``Preset`` preserving all settings."""
        source = preset.instrument
        if not source:
            for key in ("path", "sfz_path", "sf2_path", "source"):
                if preset.params.get(key):
                    source = str(preset.params[key])
                    break
        if not source:
            raise ValueError(f"BeatSlicer preset '{preset.name}' requires `instrument` sample ID/path.")
        slicer_params = {
            k: v for k, v in preset.params.items() if k not in ("path", "sfz_path", "sf2_path", "source")
        }
        if isinstance(slicer_params.get("choke_groups"), Mapping):
            slicer_params["choke_groups"] = {
                int(k): [int(t) for t in v] for k, v in slicer_params["choke_groups"].items()
            }
        if isinstance(slicer_params.get("slice_configs"), Mapping):
            slicer_params["slice_configs"] = {
                int(k): v for k, v in slicer_params["slice_configs"].items()
            }
        return cls(source, **slicer_params)

    def set_choke_group(self, trigger_note: int, target_notes: Sequence[int]) -> BeatSlicer:
        """Configure `trigger_note` (MIDI note) to cleanly choke `target_notes` on hit."""
        self.choke_groups[int(trigger_note)] = [int(n) for n in target_notes]
        return self

    def set_slice(
        self,
        slice_index: int,
        *,
        gain_db: float | None = None,
        pan: float | None = None,
        tune_semitones: float | None = None,
        fx: Any | None = None,
    ) -> BeatSlicer:
        """Configure per-slice `gain_db`, `pan`, `tune_semitones`, and optional `fx` for `slice_index` (0-based)."""
        idx = int(slice_index)
        cfg = self.slice_configs.get(idx)
        if cfg is None:
            cfg = SliceConfig()
            self.slice_configs[idx] = cfg
        if gain_db is not None:
            cfg.gain_db = float(gain_db)
        if pan is not None:
            cfg.pan = float(np.clip(pan, -1.0, 1.0))
        if tune_semitones is not None:
            cfg.tune_semitones = float(tune_semitones)
        if fx is not None:
            self.set_slice_fx(idx, fx)
        return self

    def set_slice_fx(self, slice_index: int, fx: Any | None) -> BeatSlicer:
        """Assign or clear an `FXChain` for `slice_index` (0-based)."""
        idx = int(slice_index)
        if fx is None:
            self.slice_fx.pop(idx, None)
        else:
            self.slice_fx[idx] = fx
        return self

    def _build_slices(self, num_slices: int | None, fade_ms: float) -> list[AudioBuffer]:
        n = self.buffer.num_samples
        if n == 0:
            return []

        if num_slices is not None and num_slices > 0:
            boundaries = np.linspace(0, n, int(num_slices) + 1, dtype=int).tolist()
        else:
            mono = 0.5 * (self.buffer.data[0] + self.buffer.data[1])
            onsets = librosa.onset.onset_detect(y=mono, sr=SAMPLE_RATE, units="samples")
            pts = sorted({0, *(int(x) for x in onsets if 256 < x < n - 256), n})
            boundaries = pts if len(pts) >= 2 else [0, n]

        fade_n = max(1, round(fade_ms * 0.001 * SAMPLE_RATE))
        result: list[AudioBuffer] = []
        for s, e in pairwise(boundaries):
            if e <= s:
                continue
            seg = self.buffer.data[:, s:e].copy()
            f = min(fade_n, seg.shape[1] // 4)
            if f > 1:
                fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
                seg[:, :f] *= fade_in[np.newaxis, :]
                seg[:, -f:] *= fade_in[::-1][np.newaxis, :]
            result.append(AudioBuffer(seg))
        return result

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None, Param(min=0.0, unit="beats", description="Optional render length in beats")
        ] = None,
        duration_seconds: Annotated[
            float | None, Param(min=0.0, unit="s", description="Optional render length in seconds")
        ] = None,
        tail_seconds: Annotated[
            float, Param(min=0.0, unit="s", description="Extra decay tail appended after the last note")
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Trigger slices via MIDI notes (`base_note + slice_index`)."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_sec = max(tl.beats_to_seconds(n.start_beat + n.duration_beats) for n in notes)
            if self.one_shot and self.slices:
                for n in notes:
                    idx = int(n.pitch) - self.base_note
                    if 0 <= idx < len(self.slices):
                        sl_end = tl.beats_to_seconds(n.start_beat) + (
                            self.slices[idx].num_samples / float(SAMPLE_RATE)
                        )
                        end_sec = max(end_sec, sl_end)
            total_sec = end_sec + max(0.25, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or not self.slices:
            return AudioBuffer.silence(max(0, total_samples))

        auto = self._evaluate_param_automation(
            param_automation, tl, total_samples, aliases={"cutoff": "cutoff_hz"}
        )
        pitch_auto = auto.get("pitch_semitones")

        pb_by_ch: dict[int, np.ndarray | None] = {}
        if pitch_bends:
            for ch in {int(n.channel) for n in notes}:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == ch]
                if ch_pbs:
                    curve = self._build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    pb_by_ch[ch] = curve if float(np.max(np.abs(curve))) > 1e-4 else None
                else:
                    pb_by_ch[ch] = None

        sustain_by_ch: dict[int, tuple[list[int], list[int]]] = {}
        cc10_by_ch: dict[int, np.ndarray | None] = {}
        if cc_events:
            for ch in {int(n.channel) for n in notes}:
                sustain_by_ch[ch] = self._extract_sustain_windows(cc_events, tl, channel=ch)
                ch_cc10 = [c for c in cc_events if int(c.controller) == 10 and int(c.channel) == ch]
                cc10_by_ch[ch] = (
                    self._build_cc_curve(
                        ch_cc10, 10, 64, tl, total_samples, channel=ch, hold_default_before_first=True
                    )
                    if ch_cc10
                    else None
                )

        sorted_notes = sorted(notes, key=lambda n: n.start_beat)
        present_pitches = {int(n.pitch) for n in sorted_notes}
        chokable_pitches = {
            target
            for trig, targets in self.choke_groups.items()
            if trig in present_pitches
            for target in targets
        }
        fade_n = max(8, round((self.choke_fade_ms / 1000.0) * SAMPLE_RATE))

        # Pre-process slices with any configured per-slice FXChain
        processed_slices: dict[int, AudioBuffer] = {}

        def _get_slice(idx: int) -> AudioBuffer:
            if idx not in processed_slices:
                sl = self.slices[idx]
                fx = self.slice_fx.get(idx)
                processed_slices[idx] = fx.process(sl) if fx is not None else sl
            return processed_slices[idx]

        out = np.zeros((2, total_samples), dtype=np.float32)
        # Retained ringing slices that may be choked: [pitch, start_idx, seg_copy]
        scheduled: list[list[Any]] = []

        for note in sorted_notes:
            pitch = int(note.pitch)
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            # Flush finished retained slices
            if scheduled:
                still_active: list[list[Any]] = []
                for voice in scheduled:
                    v_start = voice[1]
                    v_seg = voice[2]
                    if v_start + v_seg.shape[1] <= start_idx:
                        out[:, v_start : v_start + v_seg.shape[1]] += v_seg
                    else:
                        still_active.append(voice)
                scheduled = still_active

            idx = pitch - self.base_note
            valid_slice = 0 <= idx < len(self.slices)

            # Choke target ringing slices (explicit choke_groups or exclusive mono-slice mode)
            choke_targets = self.choke_groups.get(pitch)
            choke_all = self.exclusive and valid_slice
            if (choke_targets or choke_all) and scheduled:
                target_set = set(choke_targets) if choke_targets else set()
                for voice in scheduled:
                    v_pitch, v_start, v_seg = voice
                    if (choke_all or v_pitch in target_set) and v_start < start_idx:
                        v_end = v_start + v_seg.shape[1]
                        if v_end > start_idx:
                            cut_offset = start_idx - v_start
                            rem = v_seg.shape[1] - cut_offset
                            f_len = min(fade_n, rem)
                            if f_len > 0:
                                ramp = (
                                    0.5
                                    * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len, dtype=np.float32)))
                                )
                                v_seg[:, cut_offset : cut_offset + f_len] *= ramp[np.newaxis, :]
                            if cut_offset + f_len < v_seg.shape[1]:
                                voice[2] = v_seg[:, : cut_offset + f_len]

            if not valid_slice:
                continue
            sl = _get_slice(idx)
            slice_cfg = self.slice_configs.get(idx)
            ch = int(note.channel)

            tuning_semis = self._resolve_semitone_offset(
                note.pitch, note.pitch, note.fine_pitch_cents, tuning
            )
            if slice_cfg is not None:
                tuning_semis += slice_cfg.tune_semitones
            pb_curve = pb_by_ch.get(ch)
            expr = note.expression
            expr_pitch_pts = expr.pitch if expr is not None and expr.pitch else None
            has_pitch_mod = (
                abs(tuning_semis) > 1e-4
                or pb_curve is not None
                or pitch_auto is not None
                or bool(expr_pitch_pts)
            )

            if self.one_shot:
                if has_pitch_mod:
                    min_semis = tuning_semis
                    if pb_curve is not None and start_idx < pb_curve.size:
                        min_semis += float(np.min(pb_curve[start_idx:]))
                    if pitch_auto is not None and start_idx < pitch_auto.size:
                        min_semis += float(np.min(pitch_auto[start_idx:]))
                    if expr_pitch_pts:
                        min_semis += min(float(c) for _, c in expr_pitch_pts) / 100.0
                    min_ratio = float(2.0 ** (min(0.0, min_semis) / 12.0))
                    max_len = min(
                        math.ceil(sl.num_samples / max(1e-6, min_ratio)) + 2,
                        total_samples - start_idx,
                    )
                else:
                    max_len = min(sl.num_samples, total_samples - start_idx)
            else:
                dur_n = tl.note_duration_samples(note)
                if ch in sustain_by_ch:
                    s_downs, s_ups = sustain_by_ch[ch]
                    s_off = self._extend_for_sustain(
                        start_idx + dur_n, s_downs, s_ups, total_samples
                    )
                    dur_n = max(dur_n, s_off - start_idx)
                max_len = min(dur_n, total_samples - start_idx)
            if max_len <= 0:
                continue

            if has_pitch_mod:
                shift_curve = np.full(max_len, tuning_semis, dtype=np.float32)
                if pb_curve is not None:
                    shift_curve += pb_curve[start_idx : start_idx + max_len]
                if pitch_auto is not None:
                    shift_curve += pitch_auto[start_idx : start_idx + max_len]
                if expr_pitch_pts:
                    expr_cents = _eval_note_expression_curve(
                        expr_pitch_pts, note.start_beat, start_idx, max_len, tl
                    )
                    if expr_cents is not None:
                        shift_curve += expr_cents / np.float32(100.0)
                seg = self._apply_pitch_bend_resample(sl.data, shift_curve, max_len)
                seg_len = seg.shape[1]
            else:
                seg_len = min(sl.num_samples, max_len)
                seg = sl.data[:, :seg_len].copy()

            if seg_len <= 0:
                continue
            if (seg_len < sl.num_samples and not has_pitch_mod) or (
                not self.one_shot and has_pitch_mod and seg_len == max_len
            ):
                _apply_declick_fadeout(seg, max_fade=self._fade_n)

            if expr is not None and expr.timbre:
                timbre_seg = _eval_note_expression_curve(
                    expr.timbre, note.start_beat, start_idx, seg_len, tl, clip_range=(0.0, 1.0)
                )
                if timbre_seg is not None:
                    fc_curve = 250.0 * np.power(
                        18000.0 / 250.0, np.clip(timbre_seg.astype(np.float64), 0.0, 1.0)
                    )
                    seg = _apply_sfz_filter(
                        seg,
                        fil_type="lpf_2p",
                        cutoff_hz=float(fc_curve[0]),
                        resonance_db=0.0,
                        cutoff_curve_hz=fc_curve,
                    )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            if slice_cfg is not None and abs(slice_cfg.gain_db) > 1e-6:
                vel_gain *= float(10.0 ** (slice_cfg.gain_db / 20.0))
            seg *= vel_gain
            if expr is not None and expr.pressure:
                pres_seg = _eval_note_expression_curve(
                    expr.pressure, note.start_beat, start_idx, seg_len, tl, clip_range=(0.0, 1.0)
                )
                if pres_seg is not None:
                    seg *= pres_seg[np.newaxis, :]

            base_pan = float(note.pan) + (slice_cfg.pan if slice_cfg is not None else 0.0)
            cc10_full = cc10_by_ch.get(ch)
            if cc10_full is not None:
                pan_curve = np.clip(
                    base_pan + _cc10_to_pan(cc10_full[start_idx : start_idx + seg_len]),
                    -1.0,
                    1.0,
                )
                _apply_equal_power_pan(seg, pan_curve)
            else:
                _apply_equal_power_pan(seg, float(np.clip(base_pan, -1.0, 1.0)))

            if self.exclusive or pitch in chokable_pitches:
                scheduled.append([pitch, start_idx, seg])
            else:
                out[:, start_idx : start_idx + seg_len] += seg

        for _, v_start, v_seg in scheduled:
            out[:, v_start : v_start + v_seg.shape[1]] += v_seg

        if cc_events:
            out = self._apply_expression_ccs(out, cc_events, tl, total_samples)
        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)
