"""Sample playback (AudioFileProcessor) and Beat Slicer (SlicerT) instruments."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import librosa
import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline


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


class SampleInstrument:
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
        s_idx = round(float(np.clip(start_frac, 0.0, 0.99)) * buf.num_samples)
        e_idx = round(float(np.clip(end_frac, 0.01, 1.0)) * buf.num_samples)
        e_idx = max(s_idx + 1, min(buf.num_samples, e_idx))
        trimmed = AudioBuffer(buf.data[:, s_idx:e_idx].copy())
        self.buffer: AudioBuffer = reverse_buffer(trimmed) if reverse else trimmed
        self.root_note = int(root_note)
        self.loop = bool(loop)
        self.attack_s = float(attack_s)
        self.decay_s = float(decay_s)
        self.sustain = float(sustain)
        self.release_s = float(release_s)
        self.one_shot = bool(one_shot)

    def _pitch_sample(self, pitch: int, fine_pitch_cents: float = 0.0) -> np.ndarray:
        semis = float(pitch - self.root_note) + (float(fine_pitch_cents) / 100.0)
        if abs(semis) < 1e-4:
            return self.buffer.data
        ratio = float(2.0 ** (semis / 12.0))
        # Resample from effective rate `SAMPLE_RATE * ratio` to `SAMPLE_RATE` -> plays faster (higher pitch)
        frames_ch = self.buffer.to_frames_channels()
        src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
        pitched_fc = soxr.resample(frames_ch, src_rate, float(SAMPLE_RATE), quality="VHQ")
        return np.ascontiguousarray(pitched_fc.T, dtype=np.float32)

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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

        out = np.zeros((2, total_samples), dtype=np.float32)
        pitch_cache: dict[tuple[int, float], np.ndarray] = {}

        for note in notes:
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            pkey = (int(note.pitch), round(float(note.fine_pitch_cents), 3))
            if pkey not in pitch_cache:
                pitch_cache[pkey] = self._pitch_sample(pkey[0], pkey[1])
            src = pitch_cache[pkey]
            src_len = src.shape[1]
            if src_len == 0:
                continue

            end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
            note_n = max(1, end_idx - start_idx)
            rel_n = round(self.release_s * SAMPLE_RATE)
            max_frames = total_samples - start_idx
            voice_len = src_len if self.one_shot else (note_n + rel_n)
            voice_len = min(voice_len, max_frames)
            if voice_len <= 0:
                continue

            if self.loop and voice_len > src_len:
                voice = _tile_with_crossfade(src, voice_len)
            else:
                take = min(voice_len, src_len)
                voice = src[:, :take].copy()
                voice_len = take

            if not self.one_shot:
                env = _adsr_envelope(
                    voice_len,
                    note_n,
                    self.attack_s,
                    self.decay_s,
                    self.sustain,
                    self.release_s,
                )
                voice = voice * env[np.newaxis, :]
                if voice_len <= note_n and voice_len == max_frames:
                    _apply_declick_fadeout(voice)
            elif voice_len < src_len:
                _apply_declick_fadeout(voice)

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice *= vel_gain
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                voice[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                voice[1] *= float(np.sin(angle)) * np.sqrt(2.0)

            out[:, start_idx : start_idx + voice_len] += voice

        return AudioBuffer(out)


class BeatSlicer:
    """Transient or grid-based audio beat slicer (transient/grid beat slicer port)."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        num_slices: int | None = None,
        base_note: int = 48,
        fade_ms: float = 4.0,
    ) -> None:
        self.buffer = _resolve_audio_source(source)
        self.base_note = int(base_note)
        self._fade_n = max(1, round(fade_ms * 0.001 * SAMPLE_RATE))
        self.slices: list[AudioBuffer] = self._build_slices(num_slices, fade_ms)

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
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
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

        out = np.zeros((2, total_samples), dtype=np.float32)
        for note in notes:
            idx = int(note.pitch) - self.base_note
            if not (0 <= idx < len(self.slices)):
                continue
            sl = self.slices[idx]
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
            dur_n = max(1, end_idx - start_idx)
            max_len = min(
                sl.num_samples,
                dur_n,
                total_samples - start_idx,
            )
            if max_len <= 0:
                continue
            seg = sl.data[:, :max_len].copy()
            if max_len < sl.num_samples:
                _apply_declick_fadeout(seg, max_fade=self._fade_n)
            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            seg *= vel_gain
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                seg[0] *= float(np.cos(angle)) * np.sqrt(2.0)
                seg[1] *= float(np.sin(angle)) * np.sqrt(2.0)
            out[:, start_idx : start_idx + max_len] += seg

        return AudioBuffer(out)
