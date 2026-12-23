"""Native librosa-backed musical analysis and Ableton-style audio-to-MIDI transcription.

All ``librosa`` imports are performed lazily inside functions so that importing
``vibewhl.analysis`` or ``vibewhl.core.musical_analysis`` never eagerly loads
``librosa`` / ``numba`` and preserves the ADR 0005 ``dawdreamer`` import-order rule.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import NoteEvent
from vibewhl.theory.harmony import Key

__all__ = [
    "KeyEstimate",
    "MusicalAnalysisReport",
    "OnsetResult",
    "TempoResult",
    "analyze_musical",
    "audio_to_midi",
    "detect_key",
    "detect_onsets",
    "detect_tempo",
    "transcribe_drums",
    "transcribe_harmony",
    "transcribe_melody",
]

_NOTE_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

# Krumhansl-Schmuckler major & minor key-finding profiles (C-rooted).
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Pre-normalized Krumhansl-Schmuckler templates for all 24 keys (12 major, 12 minor).
_KEY_TEMPLATES: list[tuple[str, Literal["major", "minor"], np.ndarray]] = []
for _idx, _tonic in enumerate(_NOTE_NAMES):
    _maj = np.roll(_KS_MAJOR, _idx)
    _maj = (_maj - np.mean(_maj)) / float(np.linalg.norm(_maj - np.mean(_maj)))
    _KEY_TEMPLATES.append((_tonic, "major", _maj))
    _min = np.roll(_KS_MINOR, _idx)
    _min = (_min - np.mean(_min)) / float(np.linalg.norm(_min - np.mean(_min)))
    _KEY_TEMPLATES.append((_tonic, "minor", _min))

_ANALYSIS_SR = 22050
_SILENCE_RMS_FLOOR = 1e-5


@dataclass(frozen=True)
class TempoResult:
    """Estimated tempo (BPM), beat timestamps, and rhythmic confidence."""

    bpm: float
    beat_times: list[float]
    beat_frames: list[int]
    confidence: float
    duration_analyzed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OnsetResult:
    """Detected acoustic onset timestamps, frame indices, and normalized strengths."""

    onset_times: list[float]
    onset_frames: list[int]
    onset_strengths: list[float]
    duration_analyzed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KeyEstimate:
    """Estimated musical key (tonic + major/minor mode) with confidence and chroma."""

    tonic: str
    mode: Literal["major", "minor"]
    confidence: float
    correlation: float
    chroma: list[float]
    second_best: tuple[str, str, float] | None = None

    @property
    def label(self) -> str:
        """Human-readable key label, e.g. ``'C major'`` or ``'A minor'``."""
        return f"{self.tonic} {self.mode}"

    def to_key(self) -> Key:
        """Convert to a ``vibewhl.theory.Key`` instance."""
        return Key(tonic=self.tonic, mode=self.mode)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label
        return data


@dataclass(frozen=True)
class MusicalAnalysisReport:
    """Combined musical analysis report: tempo, beat grid, key/mode, and onsets."""

    sample_rate: int
    duration_seconds: float
    duration_analyzed_sec: float
    tempo: TempoResult
    key: KeyEstimate
    onsets: OnsetResult

    @property
    def bpm(self) -> float:
        return self.tempo.bpm

    @property
    def beat_times(self) -> list[float]:
        return self.tempo.beat_times

    @property
    def onset_times(self) -> list[float]:
        return self.onsets.onset_times

    @property
    def key_label(self) -> str:
        return self.key.label

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "duration_analyzed_sec": self.duration_analyzed_sec,
            "tempo": self.tempo.to_dict(),
            "key": self.key.to_dict(),
            "onsets": self.onsets.to_dict(),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def summary_text(self) -> str:
        return "\n".join(
            [
                (
                    f"Musical Analysis ({self.duration_analyzed_sec:.2f}s / "
                    f"{self.duration_seconds:.2f}s @ {self.sample_rate} Hz)"
                ),
                (
                    f"  Tempo:  {self.tempo.bpm:.2f} BPM "
                    f"({len(self.tempo.beat_times)} beats, "
                    f"confidence={self.tempo.confidence:.2f})"
                ),
                (
                    f"  Key:    {self.key.label} "
                    f"(confidence={self.key.confidence:.2f}, r={self.key.correlation:+.3f})"
                ),
                f"  Onsets: {len(self.onsets.onset_times)} detected",
            ]
        )


def _prepare_mono_audio(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
) -> tuple[np.ndarray, int, float, float]:
    """Normalize input audio to 1D float32 mono and apply optional duration cap."""
    if isinstance(audio, (str, Path)):
        buf = AudioBuffer.load_wav(audio)
        sr = buf.sample_rate
        data = buf.data
    elif isinstance(audio, AudioBuffer):
        sr = audio.sample_rate
        data = audio.data
    else:
        sr = int(sample_rate)
        data = np.asarray(audio, dtype=np.float32)

    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr!r}")
    if max_duration_sec is not None and (
        not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0
    ):
        raise ValueError(
            f"max_duration_sec must be finite and > 0, got {max_duration_sec!r}"
        )

    if data.ndim == 1:
        mono = data.astype(np.float32, copy=False)
    elif data.ndim == 2:
        if data.shape[0] <= data.shape[1] and data.shape[0] <= 8:
            mono = np.mean(data, axis=0, dtype=np.float32)
        else:
            mono = np.mean(data, axis=1, dtype=np.float32)
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {data.shape}")

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    total_sec = float(mono.size) / float(sr)
    if max_duration_sec is not None:
        max_samples = min(mono.size, round(max_duration_sec * sr))
        mono = mono[:max_samples]
    analyzed_sec = float(mono.size) / float(sr)
    return mono, sr, total_sec, analyzed_sec


def _resample_for_analysis(
    mono: np.ndarray, sr: int, target_sr: int = _ANALYSIS_SR
) -> tuple[np.ndarray, int]:
    """Resample mono float32 signal to ``target_sr`` when higher for fast/accurate librosa DSP."""
    if mono.size == 0 or sr <= target_sr:
        return mono, sr
    resampled = soxr.resample(mono, sr, target_sr, quality="HQ").astype(
        np.float32, copy=False
    )
    return resampled, target_sr


def _is_silent(mono: np.ndarray) -> bool:
    if mono.size == 0:
        return True
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    return rms < _SILENCE_RMS_FLOOR


def _quantize_beat(value: float, grid: float | None) -> float:
    if grid is None or grid <= 0.0:
        return value
    return round(value / grid) * grid


def _resolve_bpm(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    bpm: float | None,
    sample_rate: int,
    max_duration_sec: float | None,
) -> float:
    if bpm is not None:
        val = float(bpm)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"bpm must be finite and > 0, got {bpm!r}")
        return val
    est = detect_tempo(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    return est.bpm if est.bpm > 0.0 else 120.0


def detect_tempo(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    start_bpm: float = 120.0,
    tightness: float = 100.0,
    hop_length: int = 512,
) -> TempoResult:
    """Estimate tempo (BPM), beat grid timestamps, and rhythmic confidence.

    ``librosa`` is imported lazily inside this function.
    """
    mono, sr, _total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    if _is_silent(mono) or mono.size < hop_length * 2:
        return TempoResult(
            bpm=0.0,
            beat_times=[],
            beat_frames=[],
            confidence=0.0,
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=y_sr, hop_length=hop_length)
    if onset_env.size < 4 or float(np.max(onset_env)) <= 1e-8:
        return TempoResult(
            bpm=0.0,
            beat_times=[],
            beat_frames=[],
            confidence=0.0,
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    tempo_raw, beat_frames_arr = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=y_sr,
        hop_length=hop_length,
        start_bpm=float(start_bpm),
        tightness=float(tightness),
        units="frames",
    )
    bpm_est = float(np.asarray(tempo_raw).reshape(-1)[0])
    if not math.isfinite(bpm_est) or bpm_est <= 0.0:
        bpm_est = 0.0

    beat_frames = [int(f) for f in beat_frames_arr]
    beat_times_arr = librosa.frames_to_time(
        beat_frames_arr, sr=y_sr, hop_length=hop_length
    )
    beat_times = [round(float(t), 6) for t in beat_times_arr]

    # Confidence combines inter-beat interval consistency and onset strength at beats.
    confidence = 0.0
    if len(beat_times) >= 2 and bpm_est > 0.0:
        ibis = np.diff(np.asarray(beat_times, dtype=np.float64))
        expected_ibi = 60.0 / bpm_est
        rel_err = np.abs(ibis - expected_ibi) / max(expected_ibi, 1e-6)
        regularity = float(np.clip(1.0 - float(np.mean(rel_err)) * 2.0, 0.0, 1.0))
        valid_frames = [f for f in beat_frames if 0 <= f < onset_env.size]
        if valid_frames:
            beat_strength = float(np.mean(onset_env[valid_frames]))
            mean_env = float(np.mean(onset_env)) + 1e-8
            peak_ratio = float(np.clip(beat_strength / (mean_env * 2.5), 0.0, 1.0))
        else:
            peak_ratio = 0.0
        confidence = round(
            float(np.clip(0.65 * regularity + 0.35 * peak_ratio, 0.0, 1.0)), 4
        )

    return TempoResult(
        bpm=round(bpm_est, 3),
        beat_times=beat_times,
        beat_frames=beat_frames,
        confidence=confidence,
        duration_analyzed_sec=round(analyzed_sec, 6),
    )


def detect_onsets(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    hop_length: int = 512,
    backtrack: bool = False,
    delta: float = 0.07,
    wait: int = 0,
) -> OnsetResult:
    """Detect acoustic onset timestamps and normalized peak strengths.

    ``librosa`` is imported lazily inside this function.
    """
    mono, sr, _total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    if _is_silent(mono) or mono.size < hop_length * 2:
        return OnsetResult(
            onset_times=[],
            onset_frames=[],
            onset_strengths=[],
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=y_sr, hop_length=hop_length)
    max_env = float(np.max(onset_env)) if onset_env.size else 0.0
    if max_env <= 1e-8:
        return OnsetResult(
            onset_times=[],
            onset_frames=[],
            onset_strengths=[],
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    frames_arr = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=y_sr,
        hop_length=hop_length,
        backtrack=bool(backtrack),
        delta=float(delta),
        wait=max(0, int(wait)),
        units="frames",
    )
    times_arr = librosa.frames_to_time(frames_arr, sr=y_sr, hop_length=hop_length)
    frames = [int(f) for f in frames_arr]
    times = [round(float(t), 6) for t in times_arr]
    strengths = [
        round(float(onset_env[min(max(f, 0), onset_env.size - 1)] / max_env), 4)
        for f in frames
    ]
    return OnsetResult(
        onset_times=times,
        onset_frames=frames,
        onset_strengths=strengths,
        duration_analyzed_sec=round(analyzed_sec, 6),
    )


def detect_key(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    hop_length: int = 512,
    use_hpss: bool = True,
) -> KeyEstimate:
    """Estimate musical key (tonic + major/minor mode) via Krumhansl-Schmuckler chroma profiles.

    ``librosa`` is imported lazily inside this function.
    """
    mono, sr, _total_sec, _analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    if _is_silent(mono) or mono.size < hop_length:
        return KeyEstimate(
            tonic="C",
            mode="major",
            confidence=0.0,
            correlation=0.0,
            chroma=[0.0] * 12,
            second_best=None,
        )

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    y_harm = y
    if use_hpss and y.size >= 4096:
        y_h, _ = librosa.effects.hpss(y)
        if float(np.sqrt(np.mean(y_h.astype(np.float64) ** 2))) > _SILENCE_RMS_FLOOR:
            y_harm = y_h

    # CQT chroma gives sharper pitch-class separation; fall back to STFT on tiny clips.
    if y_harm.size >= 4096:
        chroma_mat = librosa.feature.chroma_cqt(
            y=y_harm, sr=y_sr, hop_length=hop_length
        )
    else:
        chroma_mat = librosa.feature.chroma_stft(
            y=y_harm, sr=y_sr, hop_length=hop_length
        )

    chroma_vec = np.mean(chroma_mat, axis=1).astype(np.float64)
    chroma_sum = float(np.sum(chroma_vec))
    if chroma_sum <= 1e-12:
        return KeyEstimate(
            tonic="C",
            mode="major",
            confidence=0.0,
            correlation=0.0,
            chroma=[0.0] * 12,
            second_best=None,
        )

    chroma_norm_list = [round(float(v / chroma_sum), 5) for v in chroma_vec]
    centered = chroma_vec - float(np.mean(chroma_vec))
    denom = float(np.linalg.norm(centered))
    if denom <= 1e-12:
        return KeyEstimate(
            tonic="C",
            mode="major",
            confidence=0.0,
            correlation=0.0,
            chroma=chroma_norm_list,
            second_best=None,
        )
    unit_chroma = centered / denom

    scored: list[tuple[float, str, Literal["major", "minor"]]] = []
    for tonic, mode, tmpl in _KEY_TEMPLATES:
        corr = float(np.dot(unit_chroma, tmpl))
        scored.append((corr, tonic, mode))
    scored.sort(key=lambda item: item[0], reverse=True)

    best_corr, best_tonic, best_mode = scored[0]
    runner_corr, runner_tonic, runner_mode = scored[1]

    # Calibrated confidence in [0, 1] combining correlation strength and margin over runner-up.
    strength = max(0.0, best_corr)
    margin = max(0.0, best_corr - runner_corr)
    margin_boost = min(1.0, 0.55 + 2.5 * margin)
    confidence = round(float(np.clip(strength * margin_boost, 0.0, 1.0)), 4)

    return KeyEstimate(
        tonic=best_tonic,
        mode=best_mode,
        confidence=confidence,
        correlation=round(best_corr, 4),
        chroma=chroma_norm_list,
        second_best=(runner_tonic, runner_mode, round(runner_corr, 4)),
    )


def analyze_musical(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    hop_length: int = 512,
) -> MusicalAnalysisReport:
    """Run tempo, beat grid, key/mode, and onset analysis on an audio clip.

    ``max_duration_sec=None`` analyzes the full clip; pass a positive float to cap analysis length.
    """
    mono, sr, total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    tempo = detect_tempo(
        mono,
        sample_rate=sr,
        max_duration_sec=None,
        hop_length=hop_length,
    )
    key = detect_key(
        mono,
        sample_rate=sr,
        max_duration_sec=None,
        hop_length=hop_length,
    )
    onsets = detect_onsets(
        mono,
        sample_rate=sr,
        max_duration_sec=None,
        hop_length=hop_length,
    )
    return MusicalAnalysisReport(
        sample_rate=sr,
        duration_seconds=round(total_sec, 6),
        duration_analyzed_sec=round(analyzed_sec, 6),
        tempo=tempo,
        key=key,
        onsets=onsets,
    )


def transcribe_melody(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    fmin: float = 65.41,
    fmax: float = 2093.0,
    hop_length: int = 512,
    min_note_beats: float = 0.125,
    quantize_beats: float | None = None,
    name: str = "transcribed_melody",
) -> Pattern:
    """Transcribe a monophonic melody to a ``Pattern`` using ``librosa.pyin``.

    ``librosa`` is imported lazily inside this function.
    """
    mono, sr, _total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    eff_bpm = _resolve_bpm(mono, bpm=bpm, sample_rate=sr, max_duration_sec=None)
    beats_per_sec = eff_bpm / 60.0
    total_beats = analyzed_sec * beats_per_sec

    if _is_silent(mono) or mono.size < 2048:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    f0, voiced_flag, _voiced_prob = librosa.pyin(
        y,
        fmin=float(max(30.0, fmin)),
        fmax=float(min(y_sr * 0.45, fmax)),
        sr=y_sr,
        frame_length=2048,
        hop_length=hop_length,
    )

    frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    max_rms = float(np.max(frame_rms)) if frame_rms.size else 1.0
    if max_rms <= 1e-8:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    n_frames = int(f0.size)
    midi_frames = np.full(n_frames, -1, dtype=np.int32)
    for idx in range(n_frames):
        if voiced[idx]:
            m = round(69.0 + 12.0 * math.log2(float(f0[idx]) / 440.0))
            if 0 <= m <= 127:
                midi_frames[idx] = m

    # Bridge single-frame unvoiced dropouts inside sustained notes.
    for idx in range(1, n_frames - 1):
        if (
            midi_frames[idx] < 0
            and midi_frames[idx - 1] >= 0
            and midi_frames[idx - 1] == midi_frames[idx + 1]
        ):
            midi_frames[idx] = midi_frames[idx - 1]

    # Segment contiguous runs with the same quantized semitone pitch.
    frame_dur_sec = float(hop_length) / float(y_sr)
    notes: list[NoteEvent] = []
    seg_start = -1
    seg_pitch = -1

    def _flush_segment(start_idx: int, end_idx: int, pitch: int) -> None:
        if pitch < 0 or end_idx <= start_idx:
            return
        start_sec = start_idx * frame_dur_sec
        end_sec = end_idx * frame_dur_sec
        start_beat = start_sec * beats_per_sec
        dur_beats = (end_sec - start_sec) * beats_per_sec
        if dur_beats < min_note_beats:
            return
        if quantize_beats is not None and quantize_beats > 0.0:
            q_start = _quantize_beat(start_beat, quantize_beats)
            q_end = _quantize_beat(start_beat + dur_beats, quantize_beats)
            start_beat = max(0.0, q_start)
            dur_beats = max(quantize_beats, q_end - start_beat)
        seg_rms_slice = frame_rms[start_idx : min(end_idx, frame_rms.size)]
        norm_amp = (
            float(np.mean(seg_rms_slice) / max_rms) if seg_rms_slice.size else 0.7
        )
        vel = int(np.clip(round(30.0 + 97.0 * min(1.0, norm_amp)), 1, 127))
        notes.append(
            NoteEvent(
                pitch=int(pitch),
                start_beat=round(float(start_beat), 6),
                duration_beats=round(float(max(1e-3, dur_beats)), 6),
                velocity=vel,
                channel=0,
            )
        )

    for idx in range(n_frames):
        p = int(midi_frames[idx])
        if p != seg_pitch:
            if seg_pitch >= 0:
                _flush_segment(seg_start, idx, seg_pitch)
            seg_start = idx
            seg_pitch = p
    if seg_pitch >= 0:
        _flush_segment(seg_start, n_frames, seg_pitch)

    notes.sort(key=lambda n: (n.start_beat, n.pitch))
    return Pattern(notes=notes, name=name, length_beats=round(max(0.0, total_beats), 6))


def transcribe_drums(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    hop_length: int = 512,
    delta: float = 0.07,
    quantize_beats: float | None = None,
    default_duration_beats: float = 0.25,
    name: str = "transcribed_drums",
) -> Pattern:
    """Transcribe percussive drum hits to GM drum ``NoteEvent``s (channel 9).

    Classifies each detected onset via sub/mid/high spectral band energies and decay:
    - Kick: MIDI 36 (dominant energy < 180 Hz)
    - Snare: MIDI 38 (dominant mid energy 180–2500 Hz)
    - Closed Hi-Hat: MIDI 42 (dominant high energy > 2500 Hz, short decay)
    - Open Hi-Hat: MIDI 46 (dominant high energy > 2500 Hz, longer decay)
    """
    mono, sr, _total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    eff_bpm = _resolve_bpm(mono, bpm=bpm, sample_rate=sr, max_duration_sec=None)
    beats_per_sec = eff_bpm / 60.0
    total_beats = analyzed_sec * beats_per_sec

    if _is_silent(mono) or mono.size < hop_length * 2:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    # Use percussive component when it retains meaningful energy; otherwise keep raw mono.
    y_perc = y
    if y.size >= 4096:
        _, cand_perc = librosa.effects.hpss(y)
        if (
            float(np.sqrt(np.mean(cand_perc.astype(np.float64) ** 2)))
            > _SILENCE_RMS_FLOOR
        ):
            y_perc = cand_perc

    onset_env = librosa.onset.onset_strength(y=y_perc, sr=y_sr, hop_length=hop_length)
    max_env = float(np.max(onset_env)) if onset_env.size else 0.0
    if max_env <= 1e-8:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=y_sr,
        hop_length=hop_length,
        backtrack=False,
        delta=float(delta),
        units="frames",
    )
    if onset_frames.size == 0:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    onset_samples = librosa.frames_to_samples(onset_frames, hop_length=hop_length)
    peak_ref = float(np.max(np.abs(mono))) + 1e-8

    notes: list[NoteEvent] = []
    for frame_idx, sample_idx in zip(onset_frames, onset_samples, strict=True):
        # Analyze on the original full-bandwidth mono buffer for accurate >2.5 kHz air band.
        orig_idx = round(float(sample_idx) * (float(sr) / float(y_sr)))
        orig_win = max(512, int(0.06 * sr))
        orig_tail = max(1024, int(0.18 * sr))
        start_s = max(0, orig_idx - int(0.005 * sr))
        seg = mono[start_s : min(mono.size, start_s + orig_win)]
        if seg.size < 64:
            continue

        n_fft = 1 << (seg.size - 1).bit_length()
        window = np.hanning(seg.size).astype(np.float64)
        spec = np.abs(np.fft.rfft(seg.astype(np.float64) * window, n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

        low_e = float(np.sum(spec[(freqs >= 25.0) & (freqs < 180.0)]))
        mid_e = float(np.sum(spec[(freqs >= 180.0) & (freqs < 2500.0)]))
        high_e = float(np.sum(spec[freqs >= 2500.0]))
        total_e = low_e + mid_e + high_e + 1e-18

        low_ratio = low_e / total_e
        high_ratio = high_e / total_e
        centroid = float(np.sum(freqs * spec) / (float(np.sum(spec)) + 1e-18))

        if low_ratio >= 0.45 and centroid < 400.0:
            gm_pitch = 36  # Acoustic Bass Drum / Kick
        elif high_ratio >= 0.50 or centroid >= 3500.0:
            # Distinguish closed hat (42) vs open hat (46) via tail-to-attack RMS ratio.
            tail_seg = mono[
                min(mono.size, start_s + orig_win) : min(mono.size, start_s + orig_tail)
            ]
            head_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) + 1e-12
            tail_rms = (
                float(np.sqrt(np.mean(tail_seg.astype(np.float64) ** 2)))
                if tail_seg.size >= 64
                else 0.0
            )
            gm_pitch = 46 if (tail_rms / head_rms) > 0.35 else 42
        else:
            gm_pitch = 38  # Acoustic Snare

        hit_peak = float(np.max(np.abs(seg)))
        env_norm = float(onset_env[min(int(frame_idx), onset_env.size - 1)] / max_env)
        amp_norm = min(1.0, 0.5 * (hit_peak / peak_ref) + 0.5 * env_norm)
        velocity = int(np.clip(round(25.0 + 102.0 * amp_norm), 1, 127))

        onset_sec = float(sample_idx) / float(y_sr)
        start_beat = onset_sec * beats_per_sec
        if quantize_beats is not None and quantize_beats > 0.0:
            start_beat = max(0.0, _quantize_beat(start_beat, quantize_beats))
        dur = max(1e-3, float(default_duration_beats))

        notes.append(
            NoteEvent(
                pitch=gm_pitch,
                start_beat=round(float(start_beat), 6),
                duration_beats=round(dur, 6),
                velocity=velocity,
                channel=9,
            )
        )

    notes.sort(key=lambda n: (n.start_beat, n.pitch))
    return Pattern(notes=notes, name=name, length_beats=round(max(0.0, total_beats), 6))


def transcribe_harmony(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    hop_length: int = 512,
    fmin: float = 65.41,
    n_octaves: int = 5,
    threshold: float = 0.35,
    min_note_beats: float = 0.25,
    max_polyphony: int = 6,
    quantize_beats: float | None = None,
    name: str = "transcribed_harmony",
) -> Pattern:
    """Transcribe polyphonic chords/harmony via CQT + chroma peak tracking.

    ``librosa`` is imported lazily inside this function.
    """
    mono, sr, _total_sec, analyzed_sec = _prepare_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    eff_bpm = _resolve_bpm(mono, bpm=bpm, sample_rate=sr, max_duration_sec=None)
    beats_per_sec = eff_bpm / 60.0
    total_beats = analyzed_sec * beats_per_sec

    if _is_silent(mono) or mono.size < 2048:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    import librosa

    y, y_sr = _resample_for_analysis(mono, sr)
    y_harm = y
    if y.size >= 4096:
        y_h, _ = librosa.effects.hpss(y)
        if float(np.sqrt(np.mean(y_h.astype(np.float64) ** 2))) > _SILENCE_RMS_FLOOR:
            y_harm = y_h

    n_bins = max(12, int(n_octaves) * 12)
    # Clamp n_bins so highest CQT bin stays strictly below Nyquist.
    base_midi = round(69.0 + 12.0 * math.log2(float(fmin) / 440.0))
    while n_bins > 12 and fmin * (2.0 ** ((n_bins - 1) / 12.0)) >= y_sr * 0.48:
        n_bins -= 1

    cqt_mag = np.abs(
        librosa.cqt(
            y=y_harm,
            sr=y_sr,
            hop_length=hop_length,
            fmin=float(fmin),
            n_bins=n_bins,
            bins_per_octave=12,
        )
    )
    # Compensate L2 filter-length scaling (~1/sqrt(f)) so equal-amplitude notes match across octaves.
    freq_comp = (2.0 ** (np.arange(n_bins, dtype=np.float64) / 24.0))[:, np.newaxis]
    cqt_mag = cqt_mag * freq_comp
    chroma = librosa.feature.chroma_cqt(
        C=cqt_mag,
        sr=y_sr,
        hop_length=hop_length,
        fmin=float(fmin),
        bins_per_octave=12,
    )

    global_max = float(np.max(cqt_mag)) if cqt_mag.size else 0.0
    if global_max <= 1e-8:
        return Pattern(notes=[], name=name, length_beats=max(0.0, total_beats))

    cqt_norm = cqt_mag / global_max
    n_frames = int(cqt_norm.shape[1])
    active_matrix = np.zeros((n_bins, n_frames), dtype=bool)
    eff_thresh = float(np.clip(threshold, 0.05, 0.95))
    poly_cap = max(1, int(max_polyphony))

    for t in range(n_frames):
        col = cqt_norm[:, t]
        col_max = float(np.max(col))
        if col_max < eff_thresh * 0.5:
            continue
        ch_col = chroma[:, t]
        ch_max = float(np.max(ch_col)) + 1e-12
        frame_cut = max(eff_thresh * col_max, eff_thresh * 0.4)

        # Find local semitone spectral peaks reinforced by chroma energy.
        peaks: list[tuple[float, int]] = []
        for b in range(n_bins):
            val = float(col[b])
            if val < frame_cut:
                continue
            left = float(col[b - 1]) if b > 0 else 0.0
            right = float(col[b + 1]) if b + 1 < n_bins else 0.0
            if val >= left and val >= right:
                pc = (base_midi + b) % 12
                ch_weight = float(ch_col[pc] / ch_max)
                if ch_weight >= 0.25:
                    peaks.append((val * (0.6 + 0.4 * ch_weight), b))

        peaks.sort(key=lambda item: item[0], reverse=True)
        selected: list[int] = []
        for _score, b in peaks:
            # Suppress weak 2nd/3rd harmonic overtones (+12, +19 semitones) of an already selected fundamental.
            is_overtone = False
            for fund in selected:
                diff = b - fund
                if diff in (12, 19) and float(col[b]) < 0.72 * float(col[fund]):
                    is_overtone = True
                    break
            if is_overtone:
                continue
            selected.append(b)
            if len(selected) >= poly_cap:
                break

        for b in selected:
            active_matrix[b, t] = True

    # Bridge 1-frame gaps per pitch bin.
    for b in range(n_bins):
        row = active_matrix[b]
        for t in range(1, n_frames - 1):
            if not row[t] and row[t - 1] and row[t + 1]:
                row[t] = True

    frame_dur_sec = float(hop_length) / float(y_sr)
    notes: list[NoteEvent] = []
    for b in range(n_bins):
        midi_pitch = base_midi + b
        if not (0 <= midi_pitch <= 127):
            continue
        row = active_matrix[b]
        in_note = False
        start_f = 0
        for t in range(n_frames + 1):
            is_on = bool(row[t]) if t < n_frames else False
            if is_on and not in_note:
                start_f = t
                in_note = True
            elif not is_on and in_note:
                end_f = t
                in_note = False
                start_beat = (start_f * frame_dur_sec) * beats_per_sec
                dur_beats = ((end_f - start_f) * frame_dur_sec) * beats_per_sec
                if dur_beats < min_note_beats:
                    continue
                if quantize_beats is not None and quantize_beats > 0.0:
                    q_start = _quantize_beat(start_beat, quantize_beats)
                    q_end = _quantize_beat(start_beat + dur_beats, quantize_beats)
                    start_beat = max(0.0, q_start)
                    dur_beats = max(quantize_beats, q_end - start_beat)
                mean_mag = float(np.mean(cqt_norm[b, start_f:end_f]))
                vel = int(np.clip(round(30.0 + 97.0 * min(1.0, mean_mag)), 1, 127))
                notes.append(
                    NoteEvent(
                        pitch=int(midi_pitch),
                        start_beat=round(float(start_beat), 6),
                        duration_beats=round(float(max(1e-3, dur_beats)), 6),
                        velocity=vel,
                        channel=0,
                    )
                )

    notes.sort(key=lambda n: (n.start_beat, n.pitch))
    return Pattern(notes=notes, name=name, length_beats=round(max(0.0, total_beats), 6))


def audio_to_midi(
    audio: AudioBuffer | np.ndarray | Path | str,
    *,
    mode: Literal["melody", "drums", "harmony"] = "melody",
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    quantize_beats: float | None = None,
    **kwargs: Any,
) -> Pattern:
    """Deprecated wrapper around :func:`vibewhl.core.transcription.audio_to_midi`.

    .. deprecated:: 0.3.2
        Use :func:`vibewhl.core.transcription.audio_to_midi` (or ``vibewhl.audio_to_midi``)
        instead. Scheduled for removal in ``v0.4.0``.
    """
    import warnings

    from vibewhl.core.transcription import audio_to_midi as _canonical_audio_to_midi

    warnings.warn(
        "vibewhl.core.musical_analysis.audio_to_midi() is deprecated; "
        "import audio_to_midi from vibewhl.core.transcription (or vibewhl.core) instead. "
        "Scheduled for removal in v0.4.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    normalized = str(mode).strip().lower()
    if normalized not in ("melody", "drums", "harmony"):
        raise ValueError(
            f"Unknown audio_to_midi mode {mode!r}; expected 'melody', 'drums', or 'harmony'."
        )

    source: AudioBuffer | Path | str
    if isinstance(audio, np.ndarray):
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.vstack([arr, arr])
        elif arr.ndim == 2 and arr.shape[0] != 2 and arr.shape[1] in (1, 2):
            source = AudioBuffer.from_frames_channels(arr, sample_rate=int(sample_rate))
        else:
            source = AudioBuffer(arr)
            if int(sample_rate) != SAMPLE_RATE:
                source = AudioBuffer.from_frames_channels(
                    arr.T, sample_rate=int(sample_rate)
                )
        if not isinstance(audio, AudioBuffer) and arr.ndim == 1:
            source = AudioBuffer.from_frames_channels(
                arr.T, sample_rate=int(sample_rate)
            )
    else:
        source = audio

    if max_duration_sec is not None:
        if max_duration_sec <= 0.0:
            raise ValueError(f"max_duration_sec must be > 0, got {max_duration_sec}")
        if isinstance(source, AudioBuffer):
            max_samples = round(max_duration_sec * source.sample_rate)
            if source.num_samples > max_samples:
                source = AudioBuffer(source.data[:, :max_samples].copy())

    pattern = _canonical_audio_to_midi(
        source,
        mode=normalized,  # type: ignore[arg-type]
        bpm=bpm,
        **kwargs,
    )
    if quantize_beats is not None and quantize_beats > 0.0:
        pattern = pattern.quantize(float(quantize_beats))
    return pattern
