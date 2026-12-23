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
    if target_len <= src_len:
        return src[:, :target_len].copy()

    ls = max(0, min(int(loop_start), src_len - 2))
    le_raw = src_len if loop_end is None or loop_end <= ls else int(loop_end)
    le = max(ls + 2, min(le_raw, src_len))
    loop_seg = src[:, ls:le]
    loop_len = loop_seg.shape[1]

    xf = max(0, min(int(crossfade_samples), loop_len // 2))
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
) -> np.ndarray:
    """Apply optional multi-mode filter with filter ADSR envelope and CC74 modulation."""
    has_env = abs(flt_env_amount) > 1e-4
    has_cc74 = cc74_seg is not None
    if cutoff_hz is None and not has_env and not has_cc74:
        return voice

    voice_len = voice.shape[1]
    base_fc = float(cutoff_hz) if cutoff_hz is not None else 18000.0
    fc_curve = np.full(voice_len, base_fc, dtype=np.float64)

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
        pitch_cache: dict[float, np.ndarray] = {}
        xf_samples_base = round(self.loop_crossfade_ms * 0.001 * SAMPLE_RATE)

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
            max_frames = total_samples - start_idx
            if self.one_shot:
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

            if self.loop and need_src_len > src_len:
                ls = round(self.loop_start / ratio) if self.loop_start is not None else 0
                le = round(self.loop_end / ratio) if self.loop_end is not None else None
                src_ready = _loop_with_crossfade(
                    src,
                    need_src_len,
                    loop_start=ls,
                    loop_end=le,
                    crossfade_samples=xf_samples_base,
                )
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
            )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice *= vel_gain
            cc11_full = _get_cc11(ch)
            if cc11_full is not None:
                voice *= cc11_full[start_idx : start_idx + voice_len][np.newaxis, :]
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                voice[0] *= float(np.cos(angle)) * math.sqrt(2.0)
                voice[1] *= float(np.sin(angle)) * math.sqrt(2.0)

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

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec(
                "cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"
            ),
            "resonance_db": ParameterSpec("resonance_db", 0.0, min_value=0.0, max_value=None, unit="dB"),
            "flt_env_amount": ParameterSpec("flt_env_amount", 0.0, min_value=None, max_value=None),
            "attack_s": ParameterSpec("attack_s", 0.005, min_value=0.001, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", 0.15, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", 0.85, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", 0.2, min_value=0.005, max_value=None, unit="s"),
            "flt_attack_s": ParameterSpec("flt_attack_s", 0.005, min_value=0.0, max_value=None, unit="s"),
            "flt_decay_s": ParameterSpec("flt_decay_s", 0.15, min_value=0.0, max_value=None, unit="s"),
            "flt_sustain": ParameterSpec("flt_sustain", 0.85, min_value=0.0, max_value=1.0),
            "flt_release_s": ParameterSpec("flt_release_s", 0.2, min_value=0.0, max_value=None, unit="s"),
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
            "resonance_db": ParameterSpec("resonance_db", self.resonance_db, min_value=0.0, max_value=None, unit="dB"),
            "flt_env_amount": ParameterSpec("flt_env_amount", self.flt_env_amount, min_value=None, max_value=None),
            "attack_s": ParameterSpec("attack_s", self.attack_s, min_value=0.001, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", self.sustain, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", self.release_s, min_value=0.005, max_value=None, unit="s"),
            "flt_attack_s": ParameterSpec("flt_attack_s", self.flt_attack_s, min_value=0.0, max_value=None, unit="s"),
            "flt_decay_s": ParameterSpec("flt_decay_s", self.flt_decay_s, min_value=0.0, max_value=None, unit="s"),
            "flt_sustain": ParameterSpec("flt_sustain", self.flt_sustain, min_value=0.0, max_value=1.0),
            "flt_release_s": ParameterSpec("flt_release_s", self.flt_release_s, min_value=0.0, max_value=None, unit="s"),
        }

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this MultiZoneSampler configuration and all zones to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        serialized_zones: list[dict[str, Any]] = []
        for idx, zone in enumerate(self.zones):
            zone_source = str(zone.source) if isinstance(zone.source, (str, Path)) else None
            if zone_source is None:
                raise ValueError(
                    f"Cannot serialize MultiZoneSampler zone {idx} constructed from an in-memory "
                    "AudioBuffer without a source path/ID."
                )
            serialized_zones.append(
                {
                    "source": zone_source,
                    "lokey": int(zone.lokey),
                    "hikey": int(zone.hikey),
                    "root_note": int(zone.root_note),
                    "lovel": int(zone.lovel),
                    "hivel": int(zone.hivel),
                    "rr_group": int(zone.rr_group) if zone.rr_group is not None else None,
                    "loop": bool(zone.loop),
                    "loop_start": int(zone.loop_start) if zone.loop_start is not None else None,
                    "loop_end": int(zone.loop_end) if zone.loop_end is not None else None,
                    "loop_crossfade_ms": float(zone.loop_crossfade_ms),
                    "one_shot": bool(zone.one_shot),
                    "start_frac": float(zone.start_frac),
                    "end_frac": float(zone.end_frac),
                    "reverse": bool(zone.reverse),
                    "gain_db": float(zone.gain_db),
                    "pan": float(zone.pan),
                    "tune_cents": float(zone.tune_cents),
                    "attack_s": float(zone.attack_s) if zone.attack_s is not None else None,
                    "decay_s": float(zone.decay_s) if zone.decay_s is not None else None,
                    "sustain": float(zone.sustain) if zone.sustain is not None else None,
                    "release_s": float(zone.release_s) if zone.release_s is not None else None,
                }
            )

        params: dict[str, Any] = {
            "zones": serialized_zones,
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
            "filter_type": str(self.filter_type),
            "cutoff_hz": float(self.cutoff_hz) if self.cutoff_hz is not None else None,
            "resonance_db": float(self.resonance_db),
            "flt_env_amount": float(self.flt_env_amount),
            "flt_attack_s": float(self.flt_attack_s),
            "flt_decay_s": float(self.flt_decay_s),
            "flt_sustain": float(self.flt_sustain),
            "flt_release_s": float(self.flt_release_s),
        }
        return Preset(
            name=name or "multi_zone_sampler",
            kind="multi_zone_sampler",
            tags=list(tags or []),
            instrument="multi_zone_sampler",
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> MultiZoneSampler:
        """Reconstruct a ``MultiZoneSampler`` from a ``Preset`` preserving global settings and zones."""
        if preset.kind != "multi_zone_sampler":
            raise ValueError(
                f"MultiZoneSampler.from_preset() expected kind='multi_zone_sampler', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        raw_zones = raw.pop("zones", [])
        if not isinstance(raw_zones, Sequence) or isinstance(raw_zones, (str, bytes)):
            raise TypeError(
                f"MultiZoneSampler preset '{preset.name}' field 'zones' must be a list of zone dicts."
            )
        zones: list[SampleZone] = []
        for idx, z in enumerate(raw_zones):
            if not isinstance(z, Mapping):
                raise TypeError(
                    f"MultiZoneSampler preset '{preset.name}' zone {idx} must be a mapping, got {type(z).__name__}."
                )
            if not z.get("source"):
                raise ValueError(
                    f"MultiZoneSampler preset '{preset.name}' zone {idx} requires a 'source' sample ID/path."
                )
            zones.append(SampleZone(**dict(z)))
        return cls(zones=zones, **raw)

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

                if zone.loop and need_src_len > src_len:
                    ls = round(zone.loop_start / ratio) if zone.loop_start is not None else 0
                    le = round(zone.loop_end / ratio) if zone.loop_end is not None else None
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
        slice_fx: dict[int, Any] | None = None,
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
        self.slice_fx: dict[int, Any] = {int(k): v for k, v in (slice_fx or {}).items()}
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
        return cls(source, **slicer_params)

    def set_choke_group(self, trigger_note: int, target_notes: Sequence[int]) -> BeatSlicer:
        """Configure `trigger_note` (MIDI note) to cleanly choke `target_notes` on hit."""
        self.choke_groups[int(trigger_note)] = [int(n) for n in target_notes]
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
        if cc_events:
            for ch in {int(n.channel) for n in notes}:
                sustain_by_ch[ch] = self._extract_sustain_windows(cc_events, tl, channel=ch)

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

            # Choke target ringing slices
            choke_targets = self.choke_groups.get(pitch)
            if choke_targets and scheduled:
                target_set = set(choke_targets)
                for voice in scheduled:
                    v_pitch, v_start, v_seg = voice
                    if v_pitch in target_set and v_start < start_idx:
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

            idx = pitch - self.base_note
            if not (0 <= idx < len(self.slices)):
                continue
            sl = _get_slice(idx)
            ch = int(note.channel)
            if self.one_shot:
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

            tuning_semis = self._resolve_semitone_offset(
                note.pitch, note.pitch, note.fine_pitch_cents, tuning
            )
            pb_curve = pb_by_ch.get(ch)
            has_pitch_mod = (
                abs(tuning_semis) > 1e-4 or pb_curve is not None or pitch_auto is not None
            )

            if has_pitch_mod:
                shift_curve = np.full(max_len, tuning_semis, dtype=np.float32)
                if pb_curve is not None:
                    shift_curve += pb_curve[start_idx : start_idx + max_len]
                if pitch_auto is not None:
                    shift_curve += pitch_auto[start_idx : start_idx + max_len]
                seg = self._apply_pitch_bend_resample(sl.data, shift_curve, max_len)
                seg_len = seg.shape[1]
            else:
                seg_len = min(sl.num_samples, max_len)
                seg = sl.data[:, :seg_len].copy()

            if seg_len <= 0:
                continue
            if seg_len < sl.num_samples and not has_pitch_mod:
                _apply_declick_fadeout(seg, max_fade=self._fade_n)
            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            seg *= vel_gain
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle)) * math.sqrt(2.0)
                seg[1] *= float(np.sin(angle)) * math.sqrt(2.0)

            if pitch in chokable_pitches:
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
