"""Non-destructive monophonic pitch-map note editor for AudioClip (E5).

Segments monophonic audio into editable :class:`PitchNote` blobs with per-note
pitch shift, pitch drift scaling, vibrato depth, formant shift, gain, and timing
controls, renders non-destructively back to stereo :class:`AudioBuffer`, and
exports expressive :class:`NoteEvent` sequences with :class:`NoteExpression`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline


@dataclass(frozen=True)
class PitchNote:
    """Single editable monophonic note blob inside an :class:`AudioPitchMap`."""

    start_sec: float
    end_sec: float
    detected_midi: float
    pitch_shift_semitones: float = 0.0
    drift_scale: float = 1.0
    vibrato_depth: float = 1.0
    formant_shift_semitones: float = 0.0
    gain_db: float = 0.0
    time_offset_sec: float = 0.0
    duration_scale: float = 1.0
    confidence: float = 1.0
    muted: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_sec) or self.start_sec < 0.0:
            raise ParameterValidationError(
                f"PitchNote.start_sec must be finite and >= 0, got {self.start_sec}"
            )
        if not math.isfinite(self.end_sec) or self.end_sec <= self.start_sec:
            raise ParameterValidationError(
                f"PitchNote.end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})"
            )
        if not math.isfinite(self.duration_scale) or self.duration_scale <= 0.0:
            raise ParameterValidationError(
                f"PitchNote.duration_scale must be > 0, got {self.duration_scale}"
            )

    @property
    def duration_sec(self) -> float:
        return float(self.end_sec - self.start_sec)

    @property
    def target_midi(self) -> float:
        return float(self.detected_midi + self.pitch_shift_semitones)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(float(self.start_sec), 6),
            "end_sec": round(float(self.end_sec), 6),
            "detected_midi": round(float(self.detected_midi), 4),
            "pitch_shift_semitones": round(float(self.pitch_shift_semitones), 4),
            "drift_scale": round(float(self.drift_scale), 4),
            "vibrato_depth": round(float(self.vibrato_depth), 4),
            "formant_shift_semitones": round(float(self.formant_shift_semitones), 4),
            "gain_db": round(float(self.gain_db), 4),
            "time_offset_sec": round(float(self.time_offset_sec), 6),
            "duration_scale": round(float(self.duration_scale), 4),
            "confidence": round(float(self.confidence), 4),
            "muted": bool(self.muted),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PitchNote:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            detected_midi=float(data["detected_midi"]),
            pitch_shift_semitones=float(data.get("pitch_shift_semitones", 0.0)),
            drift_scale=float(data.get("drift_scale", 1.0)),
            vibrato_depth=float(data.get("vibrato_depth", 1.0)),
            formant_shift_semitones=float(data.get("formant_shift_semitones", 0.0)),
            gain_db=float(data.get("gain_db", 0.0)),
            time_offset_sec=float(data.get("time_offset_sec", 0.0)),
            duration_scale=float(data.get("duration_scale", 1.0)),
            confidence=float(data.get("confidence", 1.0)),
            muted=bool(data.get("muted", False)),
        )


def _estimate_frame_f0_autocorr(
    frame: np.ndarray,
    sr: int,
    fmin_hz: float,
    fmax_hz: float,
) -> tuple[float, float]:
    """Lightweight normalized autocorrelation F0 estimator returning ``(hz, confidence)``."""
    energy = float(np.dot(frame, frame))
    if energy < 1e-8:
        return 0.0, 0.0
    x = frame - float(np.mean(frame))
    n = len(x)
    min_lag = max(2, int(sr / max(fmax_hz, 20.0)))
    max_lag = min(n - 2, int(sr / max(fmin_hz, 20.0)))
    if max_lag <= min_lag:
        return 0.0, 0.0
    # FFT-based autocorrelation
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    ac0 = float(ac[0])
    if ac0 <= 1e-12:
        return 0.0, 0.0
    sub = ac[min_lag : max_lag + 1] / ac0
    peak_rel = int(np.argmax(sub))
    conf = float(sub[peak_rel])
    if conf < 0.35:
        return 0.0, conf
    lag = min_lag + peak_rel
    # Parabolic interpolation around lag
    if 0 < peak_rel < len(sub) - 1:
        y0, y1, y2 = (
            float(sub[peak_rel - 1]),
            float(sub[peak_rel]),
            float(sub[peak_rel + 1]),
        )
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag_f = lag + 0.5 * (y0 - y2) / denom
        else:
            lag_f = float(lag)
    else:
        lag_f = float(lag)
    return float(sr) / max(lag_f, 1.0), conf


@dataclass
class AudioPitchMap:
    """Non-destructive monophonic pitch-map attached to an :class:`AudioClip`."""

    notes: list[PitchNote] = field(default_factory=list)
    sample_rate: int = SAMPLE_RATE

    @classmethod
    def analyze(
        cls,
        buf: AudioBuffer,
        *,
        fmin_hz: float = 65.0,
        fmax_hz: float = 1200.0,
        min_note_sec: float = 0.05,
        pitch_change_semitones: float = 0.75,
        rms_threshold_db: float = -45.0,
    ) -> AudioPitchMap:
        """Segment monophonic ``buf`` into editable :class:`PitchNote` blobs."""
        sr = int(buf.sample_rate)
        n = buf.num_samples
        if n < 512:
            return cls(notes=[], sample_rate=sr)
        mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
        win = 2048
        hop = 512
        rms_thresh = 10.0 ** (float(rms_threshold_db) / 20.0)
        n_frames = max(1, 1 + (max(0, n - win)) // hop)
        midis = np.full(n_frames, np.nan, dtype=np.float64)
        confs = np.zeros(n_frames, dtype=np.float64)
        hann = np.hanning(win)

        for i in range(n_frames):
            s0 = i * hop
            s1 = min(n, s0 + win)
            seg = np.zeros(win, dtype=np.float64)
            seg[: s1 - s0] = mono[s0:s1]
            rms = math.sqrt(float(np.mean(seg * seg)))
            if rms < rms_thresh:
                continue
            hz, conf = _estimate_frame_f0_autocorr(seg * hann, sr, fmin_hz, fmax_hz)
            if hz > 0.0:
                midis[i] = 69.0 + 12.0 * math.log2(hz / 440.0)
                confs[i] = conf

        # Segment contiguous voiced frames with pitch stability
        notes: list[PitchNote] = []
        i = 0
        while i < n_frames:
            if not math.isfinite(midis[i]):
                i += 1
                continue
            start_f = i
            anchor = float(midis[i])
            vals = [anchor]
            c_vals = [float(confs[i])]
            i += 1
            while i < n_frames and math.isfinite(midis[i]):
                med = float(np.median(vals))
                if abs(float(midis[i]) - med) > float(pitch_change_semitones):
                    break
                vals.append(float(midis[i]))
                c_vals.append(float(confs[i]))
                i += 1
            t0 = (start_f * hop) / float(sr)
            t1 = min(n / float(sr), ((i - 1) * hop + win) / float(sr))
            if t1 - t0 >= float(min_note_sec):
                notes.append(
                    PitchNote(
                        start_sec=round(t0, 6),
                        end_sec=round(t1, 6),
                        detected_midi=round(float(np.median(vals)), 4),
                        confidence=round(float(np.mean(c_vals)), 4),
                    )
                )
        return cls(notes=notes, sample_rate=sr)

    def edit_note(self, index: int, **kwargs: Any) -> AudioPitchMap:
        """Return a new :class:`AudioPitchMap` with note ``index`` updated."""
        if index < 0 or index >= len(self.notes):
            raise LookupValidationError(
                f"AudioPitchMap note index {index} out of range (0..{len(self.notes) - 1})"
            )
        updated = list(self.notes)
        updated[index] = replace(updated[index], **kwargs)
        return AudioPitchMap(notes=updated, sample_rate=self.sample_rate)

    def quantize_pitch(
        self,
        *,
        scale_pitch_classes: Sequence[int] | None = None,
        amount: float = 1.0,
    ) -> AudioPitchMap:
        """Snap each note's pitch toward nearest chromatic or scale pitch by ``amount``."""
        amt = float(np.clip(amount, 0.0, 1.0))
        pcs = (
            sorted({int(p) % 12 for p in scale_pitch_classes})
            if scale_pitch_classes
            else None
        )
        out: list[PitchNote] = []
        for note in self.notes:
            cur = note.detected_midi + note.pitch_shift_semitones
            if pcs is None:
                target = round(cur)
            else:
                base_oct = math.floor(cur / 12.0)
                candidates = [
                    (base_oct + d) * 12 + pc for d in (-1, 0, 1) for pc in pcs
                ]
                target = min(candidates, key=lambda c: abs(c - cur))
            delta = (float(target) - cur) * amt
            out.append(
                replace(
                    note,
                    pitch_shift_semitones=note.pitch_shift_semitones + delta,
                )
            )
        return AudioPitchMap(notes=out, sample_rate=self.sample_rate)

    def render(self, buf: AudioBuffer) -> AudioBuffer:
        """Non-destructively render pitch, formant, gain, and timing edits onto ``buf``."""
        if not self.notes or buf.num_samples == 0:
            return buf
        from vibewhl.core.warp import pitch_shift_buffer, time_stretch_buffer

        sr = int(buf.sample_rate)
        n = buf.num_samples
        out = buf.data.astype(np.float64, copy=True)
        xfade = max(32, int(0.008 * sr))

        for note in self.notes:
            s0 = max(0, min(n, round(note.start_sec * sr)))
            s1 = max(s0, min(n, round(note.end_sec * sr)))
            seg_len = s1 - s0
            if seg_len <= 0:
                continue
            if note.muted:
                out[:, s0:s1] = 0.0
                continue
            no_op = (
                abs(note.pitch_shift_semitones) < 1e-5
                and abs(note.formant_shift_semitones) < 1e-5
                and abs(note.gain_db) < 1e-5
                and abs(note.time_offset_sec) < 1e-6
                and abs(note.duration_scale - 1.0) < 1e-5
            )
            if no_op:
                continue

            seg_buf = AudioBuffer(
                np.ascontiguousarray(buf.data[:, s0:s1], dtype=np.float32),
                sample_rate=sr,
            )
            if (
                abs(note.pitch_shift_semitones) >= 1e-5
                or abs(note.formant_shift_semitones) >= 1e-5
            ):
                seg_buf = pitch_shift_buffer(
                    seg_buf,
                    semitones=float(note.pitch_shift_semitones),
                    formant_shift=float(note.formant_shift_semitones)
                    if abs(note.formant_shift_semitones) >= 1e-5
                    else None,
                )
            if abs(note.duration_scale - 1.0) >= 1e-5:
                rate = 1.0 / max(0.25, min(4.0, float(note.duration_scale)))
                seg_buf = time_stretch_buffer(seg_buf, rate=rate, mode="tones")
            if abs(note.gain_db) >= 1e-5:
                seg_buf = seg_buf.apply_gain_db(float(note.gain_db))

            # Clear original span with short fade, then overlap-add edited note at target offset
            fade_clear = min(xfade, seg_len // 2)
            clear_mask = np.zeros(seg_len, dtype=np.float64)
            if fade_clear > 0:
                clear_mask[:fade_clear] = np.linspace(1.0, 0.0, fade_clear)
                clear_mask[-fade_clear:] = np.linspace(0.0, 1.0, fade_clear)
            out[:, s0:s1] *= clear_mask[np.newaxis, :]

            dst0 = s0 + round(note.time_offset_sec * sr)
            seg_arr = seg_buf.data.astype(np.float64, copy=True)
            slen = seg_arr.shape[1]
            fade_in = min(xfade, slen // 2)
            if fade_in > 0:
                ramp = np.linspace(0.0, 1.0, fade_in)
                seg_arr[:, :fade_in] *= ramp[np.newaxis, :]
                seg_arr[:, -fade_in:] *= ramp[::-1][np.newaxis, :]

            src_start = max(0, -dst0)
            out_start = max(0, dst0)
            count = min(slen - src_start, n - out_start)
            if count > 0:
                out[:, out_start : out_start + count] += seg_arr[
                    :, src_start : src_start + count
                ]

        return AudioBuffer(
            np.ascontiguousarray(out[:CHANNELS], dtype=np.float32), sample_rate=sr
        )

    def to_note_events(
        self,
        timeline: Timeline | None = None,
        *,
        bpm: float = 120.0,
        start_beat: float = 0.0,
    ) -> list[NoteEvent]:
        """Export pitch-map notes as MIDI :class:`NoteEvent` with :class:`NoteExpression`."""
        tl = timeline if timeline is not None else Timeline(bpm=float(bpm))
        events: list[NoteEvent] = []
        for note in self.notes:
            if note.muted:
                continue
            t0 = max(0.0, note.start_sec + note.time_offset_sec)
            t1 = max(t0 + 0.01, t0 + note.duration_sec * note.duration_scale)
            b0 = float(start_beat) + float(tl.seconds_to_beats(t0))
            b1 = float(start_beat) + float(tl.seconds_to_beats(t1))
            target = note.target_midi
            midi_int = int(np.clip(round(target), 0, 127))
            fine_semi = float(target - midi_int)
            fine_cents = round(fine_semi * 100.0, 4)
            expr = NoteExpression(pitch=[(0.0, fine_cents)])
            events.append(
                NoteEvent(
                    pitch=midi_int,
                    start_beat=round(b0, 6),
                    duration_beats=max(0.02, round(b1 - b0, 6)),
                    velocity=int(
                        np.clip(round(100.0 * (10.0 ** (note.gain_db / 40.0))), 1, 127)
                    ),
                    fine_pitch_cents=fine_cents,
                    expression=expr,
                )
            )
        return events

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": int(self.sample_rate),
            "notes": [n.to_dict() for n in self.notes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioPitchMap:
        return cls(
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            notes=[PitchNote.from_dict(n) for n in data.get("notes", ())],
        )


__all__ = ["AudioPitchMap", "PitchNote"]
