"""Sample playback (AudioFileProcessor) and Beat Slicer (SlicerT) instruments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import librosa
import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.protocol import ExpressiveInstrumentMixin, ParameterSpec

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
        env[gate_end:r_end] = np.linspace(rel_start_val, 0.0, r_end - gate_end, dtype=np.float32)
    return env


class SampleInstrument(ExpressiveInstrumentMixin):
    """Pitched / one-shot / looped audio sampler (pitched/looped audio port)."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        root_note: int = 60,
        start_frac: float = 0.0,
        end_frac: float = 1.0,
        reverse: bool = False,
        loop: bool = False,
        attack_s: float = 0.003,
        decay_s: float = 0.1,
        sustain: float = 1.0,
        release_s: float = 0.08,
        one_shot: bool = False,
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
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)
        self.one_shot = bool(one_shot)

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec("cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"),
            "attack_s": ParameterSpec("attack_s", 0.003, min_value=0.0, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", 0.1, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", 1.0, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", 0.08, min_value=0.0, max_value=None, unit="s"),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec("cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"),
            "attack_s": ParameterSpec("attack_s", self.attack_s, min_value=0.0, max_value=None, unit="s"),
            "decay_s": ParameterSpec("decay_s", self.decay_s, min_value=0.0, max_value=None, unit="s"),
            "sustain": ParameterSpec("sustain", self.sustain, min_value=0.0, max_value=1.0),
            "release_s": ParameterSpec("release_s", self.release_s, min_value=0.0, max_value=None, unit="s"),
        }

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this SampleInstrument configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            raise ValueError("Cannot serialize SampleInstrument constructed from an in-memory AudioBuffer without a source path/ID.")
        return Preset(
            name=name or Path(self.source).stem,
            kind="sampler",
            tags=list(tags or []),
            instrument=self.source,
            params={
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
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> SampleInstrument:
        """Reconstruct a ``SampleInstrument`` from a ``Preset`` preserving all settings."""
        if not preset.instrument:
            raise ValueError(f"Sampler preset '{preset.name}' requires `instrument` sample ID/path.")
        return cls(preset.instrument, **preset.params)

    def _pitch_sample_semitones(self, semitones: float) -> np.ndarray:
        if abs(semitones) < 1e-4:
            return self.buffer.data
        ratio = float(2.0 ** (semitones / 12.0))
        # Resample to effective rate `SAMPLE_RATE / ratio` -> plays faster (higher pitch)
        frames_ch = self.buffer.to_frames_channels()
        out_sr = max(4000, round(SAMPLE_RATE / ratio))
        pitched_fc = soxr.resample(frames_ch, SAMPLE_RATE, out_sr, quality="HQ")
        return np.ascontiguousarray(pitched_fc.T, dtype=np.float32)

    def _pitch_sample(self, pitch: int) -> np.ndarray:
        return self._pitch_sample_semitones(float(pitch - self.root_note))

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

        out = np.zeros((2, total_samples), dtype=np.float32)
        pitch_cache: dict[float, np.ndarray] = {}

        for note in notes:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            semis = round(
                self._resolve_semitone_offset(note.pitch, self.root_note, note.fine_pitch_cents, tuning),
                3,
            )
            if semis not in pitch_cache:
                pitch_cache[semis] = self._pitch_sample_semitones(semis)
            src = pitch_cache[semis]
            src_len = src.shape[1]
            if src_len == 0:
                continue

            att_s = float(att_full[start_idx]) if att_full is not None else self.attack_s
            dec_s = float(dec_full[start_idx]) if dec_full is not None else self.decay_s
            sus_v = float(sus_full[start_idx]) if sus_full is not None else self.sustain
            rel_s = float(rel_full[start_idx]) if rel_full is not None else self.release_s

            note_n = tl.beats_to_samples(note.duration_beats)
            ch = int(note.channel)
            if ch in sustain_by_ch:
                s_downs, s_ups = sustain_by_ch[ch]
                s_off = self._extend_for_sustain(start_idx + note_n, s_downs, s_ups, total_samples)
                note_n = max(note_n, s_off - start_idx)

            rel_n = round(rel_s * SAMPLE_RATE)
            voice_len = src_len if self.one_shot else (note_n + rel_n)
            voice_len = min(voice_len, total_samples - start_idx)
            if voice_len <= 0:
                continue

            pb_curve = pb_by_ch.get(ch)
            pb_seg = pb_curve[start_idx : start_idx + voice_len] if pb_curve is not None else None
            has_pb = pb_seg is not None and pb_seg.size > 0 and float(np.max(np.abs(pb_seg))) > 1e-4

            if self.loop and voice_len > src_len:
                need_src = int(voice_len * 2) if has_pb else voice_len
                reps = (need_src + src_len - 1) // src_len
                work_src = np.tile(src, (1, reps))
            else:
                work_src = src

            if has_pb and pb_seg is not None:
                voice = self._apply_pitch_bend_resample(work_src, pb_seg, voice_len)
                voice_len = voice.shape[1]
            else:
                take = min(voice_len, work_src.shape[1])
                voice = work_src[:, :take].copy()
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

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice = voice * vel_gain
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                voice[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                voice[1] *= float(np.sin(angle)) * np.sqrt(2.0)
            out[:, start_idx : start_idx + voice_len] += voice

        if cc_events:
            out = self._apply_expression_ccs(out, cc_events, tl, total_samples)
        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)


class BeatSlicer(ExpressiveInstrumentMixin):
    """Transient or grid-based audio beat slicer (transient/grid beat slicer port)."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        num_slices: int | None = None,
        base_note: int = 48,
        fade_ms: float = 4.0,
    ) -> None:
        self.source: str | None = str(source) if isinstance(source, (str, Path)) else None
        self.num_slices: int | None = int(num_slices) if num_slices is not None else None
        self.fade_ms: float = float(fade_ms)
        self.buffer = _resolve_audio_source(source)
        self.base_note = int(base_note)
        self.slices: list[AudioBuffer] = self._build_slices(self.num_slices, self.fade_ms)

    @classmethod
    def default_parameter_specs(cls) -> dict[str, ParameterSpec]:
        return {
            "gain": ParameterSpec("gain", 1.0, min_value=0.0, max_value=None),
            "cutoff_hz": ParameterSpec("cutoff_hz", SAMPLE_RATE * 0.45, min_value=25.0, max_value=SAMPLE_RATE * 0.45, unit="Hz"),
            "pitch_semitones": ParameterSpec("pitch_semitones", 0.0, min_value=-24.0, max_value=24.0, unit="semitones"),
        }

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return self.default_parameter_specs()

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this BeatSlicer configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        if self.source is None:
            raise ValueError("Cannot serialize BeatSlicer constructed from an in-memory AudioBuffer without a source path/ID.")
        params: dict[str, Any] = {
            "base_note": self.base_note,
            "fade_ms": self.fade_ms,
        }
        if self.num_slices is not None:
            params["num_slices"] = self.num_slices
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
        return cls(source, **slicer_params)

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
                seg[:, :f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
                seg[:, -f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
            result.append(AudioBuffer(seg))
        return result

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
        """Trigger slices via MIDI notes (`base_note + slice_index`)."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(0.25, float(tail_seconds))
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

        out = np.zeros((2, total_samples), dtype=np.float32)
        for note in notes:
            idx = int(note.pitch) - self.base_note
            if not (0 <= idx < len(self.slices)):
                continue
            sl = self.slices[idx]
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue

            dur_n = tl.beats_to_samples(note.duration_beats)
            ch = int(note.channel)
            if ch in sustain_by_ch:
                s_downs, s_ups = sustain_by_ch[ch]
                s_off = self._extend_for_sustain(start_idx + dur_n, s_downs, s_ups, total_samples)
                dur_n = max(dur_n, s_off - start_idx)

            max_len = min(dur_n, total_samples - start_idx)
            if max_len <= 0:
                continue

            tuning_semis = self._resolve_semitone_offset(note.pitch, note.pitch, note.fine_pitch_cents, tuning)
            pb_curve = pb_by_ch.get(ch)
            has_pitch_mod = (
                abs(tuning_semis) > 1e-4
                or pb_curve is not None
                or pitch_auto is not None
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
            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            seg = seg * vel_gain
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                seg[1] *= float(np.sin(angle)) * np.sqrt(2.0)
            out[:, start_idx : start_idx + seg_len] += seg

        if cc_events:
            out = self._apply_expression_ccs(out, cc_events, tl, total_samples)
        if "gain" in auto:
            out = (out * auto["gain"][np.newaxis, :]).astype(np.float32)
        if "cutoff_hz" in auto:
            out = self._apply_block_lowpass(out, auto["cutoff_hz"])

        return AudioBuffer(out)
