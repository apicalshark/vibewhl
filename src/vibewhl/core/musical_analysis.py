"""Native librosa-backed musical analysis and Ableton-style audio-to-MIDI transcription.

All ``librosa`` imports are performed lazily inside functions so that importing
``vibewhl.analysis`` or ``vibewhl.core.musical_analysis`` never eagerly loads
``librosa`` / ``numba`` and preserves the ADR 0005 ``dawdreamer`` import-order rule.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError, VibewhlDeprecationWarning
from vibewhl.core.pattern import Pattern
from vibewhl.core.transcription import (
    _compute_safe_chroma,
    _normalize_mono_audio,
    _resample_for_analysis,
)
from vibewhl.theory.harmony import Key

MusicalEventMode = Literal["full", "summary", "none"]
_VALID_MUSICAL_EVENT_MODES: tuple[str, ...] = ("full", "summary", "none")

__all__ = [
    "KeyEstimate",
    "MusicalAnalysisReport",
    "OnsetResult",
    "TempoResult",
    "analyze_musical",
    "detect_key",
    "detect_onsets",
    "detect_tempo",
]

_DEPRECATED_TRANSCRIPTION_EXPORTS: frozenset[str] = frozenset(
    {
        "audio_to_midi",
        "transcribe_drums",
        "transcribe_harmony",
        "transcribe_melody",
    }
)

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

_SILENCE_RMS_FLOOR = 1e-5


@dataclass(frozen=True)
class TempoResult:
    """Estimated tempo (BPM), beat timestamps, and rhythmic confidence."""

    bpm: float
    beat_times: list[float]
    beat_frames: list[int]
    confidence: float
    duration_analyzed_sec: float

    def to_tempo_points(
        self,
        *,
        mode: Literal["step", "ramp"] = "step",
        start_beat: float = 0.0,
        min_bpm: float = 20.0,
        max_bpm: float = 300.0,
        beats_per_segment: int = 1,
    ) -> list[tuple[float, float]]:
        """Convert detected ``beat_times`` into ``Timeline.tempo_points``."""
        from vibewhl.core.timeline import _beat_times_to_tempo_points

        return _beat_times_to_tempo_points(
            self.beat_times,
            mode=mode,
            start_beat=start_beat,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            beats_per_segment=beats_per_segment,
        )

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

    def to_dict(
        self,
        *,
        event_mode: MusicalEventMode = "full",
        max_events: int = 64,
    ) -> dict[str, Any]:
        if event_mode not in _VALID_MUSICAL_EVENT_MODES:
            raise ParameterValidationError(
                f"Invalid event_mode {event_mode!r}; expected one of: full, summary, none.",
                parameter="event_mode",
                value=event_mode,
                valid_range="full, summary, none",
            )
        if (
            isinstance(max_events, bool)
            or not isinstance(max_events, int)
            or max_events < 0
        ):
            raise ParameterValidationError(
                f"max_events must be an integer >= 0, got {max_events!r}.",
                parameter="max_events",
                value=max_events,
                valid_range=">= 0",
            )
        beat_count = len(self.tempo.beat_times)
        onset_count = len(self.onsets.onset_times)
        tempo_dict = self.tempo.to_dict()
        onsets_dict = self.onsets.to_dict()
        if event_mode == "none":
            tempo_dict["beat_times"] = []
            tempo_dict["beat_frames"] = []
            onsets_dict["onset_times"] = []
            onsets_dict["onset_frames"] = []
            onsets_dict["onset_strengths"] = []
            events_truncated = (beat_count > 0) or (onset_count > 0)
        elif event_mode == "summary":
            tempo_dict["beat_times"] = tempo_dict["beat_times"][:max_events]
            tempo_dict["beat_frames"] = tempo_dict["beat_frames"][:max_events]
            onsets_dict["onset_times"] = onsets_dict["onset_times"][:max_events]
            onsets_dict["onset_frames"] = onsets_dict["onset_frames"][:max_events]
            onsets_dict["onset_strengths"] = onsets_dict["onset_strengths"][:max_events]
            events_truncated = (beat_count > max_events) or (onset_count > max_events)
        else:
            events_truncated = False
        tempo_dict["beat_count"] = beat_count
        onsets_dict["onset_count"] = onset_count
        return {
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "duration_analyzed_sec": self.duration_analyzed_sec,
            "event_mode": event_mode,
            "beat_count": beat_count,
            "onset_count": onset_count,
            "events_truncated": events_truncated,
            "tempo": tempo_dict,
            "key": self.key.to_dict(),
            "onsets": onsets_dict,
        }

    def to_json(
        self,
        *,
        indent: int = 2,
        event_mode: MusicalEventMode = "full",
        max_events: int = 64,
        compact: bool = False,
    ) -> str:
        payload = self.to_dict(event_mode=event_mode, max_events=max_events)
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=indent, allow_nan=False)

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
    mono, sr, total_sec, analyzed_sec, _ = _normalize_mono_audio(
        audio, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    return mono, sr, total_sec, analyzed_sec


def _is_silent(mono: np.ndarray) -> bool:
    if mono.size == 0:
        return True
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    return rms < _SILENCE_RMS_FLOOR


def _detect_tempo_from_onset_env(
    onset_env: np.ndarray,
    *,
    y_sr: int,
    analyzed_sec: float,
    start_bpm: float = 120.0,
    tightness: float = 100.0,
    hop_length: int = 512,
) -> TempoResult:
    if onset_env.size < 4 or float(np.max(onset_env)) <= 1e-8:
        return TempoResult(
            bpm=0.0,
            beat_times=[],
            beat_frames=[],
            confidence=0.0,
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    import librosa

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
    return _detect_tempo_from_onset_env(
        onset_env,
        y_sr=y_sr,
        analyzed_sec=analyzed_sec,
        start_bpm=start_bpm,
        tightness=tightness,
        hop_length=hop_length,
    )


def _detect_onsets_from_onset_env(
    onset_env: np.ndarray,
    *,
    y_sr: int,
    analyzed_sec: float,
    hop_length: int = 512,
    backtrack: bool = False,
    delta: float = 0.07,
    wait: int = 0,
) -> OnsetResult:
    max_env = float(np.max(onset_env)) if onset_env.size else 0.0
    if max_env <= 1e-8:
        return OnsetResult(
            onset_times=[],
            onset_frames=[],
            onset_strengths=[],
            duration_analyzed_sec=round(analyzed_sec, 6),
        )

    import librosa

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
    return _detect_onsets_from_onset_env(
        onset_env,
        y_sr=y_sr,
        analyzed_sec=analyzed_sec,
        hop_length=hop_length,
        backtrack=backtrack,
        delta=delta,
        wait=wait,
    )


def _detect_key_from_resampled(
    y: np.ndarray,
    *,
    y_sr: int,
    hop_length: int = 512,
    use_hpss: bool = True,
) -> KeyEstimate:
    import librosa

    if use_hpss and y.size >= 4096:
        # Spectrogram-domain float32 HPSS + direct harmonic chroma_stft avoids ISTFT + CQT.
        from vibewhl.core._hpss import hpss_spectrogram_f32

        n_fft = 2048
        eff_hop = max(int(hop_length), n_fft // 4)
        stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=eff_hop)).astype(
            np.float32, copy=False
        )
        s_harm, _ = hpss_spectrogram_f32(stft_mag)
        s_use = (
            s_harm
            if float(np.sqrt(np.mean(s_harm.astype(np.float64) ** 2)))
            > _SILENCE_RMS_FLOOR
            else stft_mag
        )
        chroma_mat = librosa.feature.chroma_stft(
            S=s_use**2, sr=y_sr, n_fft=n_fft, hop_length=eff_hop
        )
    else:
        # Bounded-octave CQT chroma with safe STFT fallback (zero CQT warnings on short clips).
        chroma_mat = _compute_safe_chroma(y, sample_rate=y_sr, hop_length=hop_length)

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

    y, y_sr = _resample_for_analysis(mono, sr)
    return _detect_key_from_resampled(
        y, y_sr=y_sr, hop_length=hop_length, use_hpss=use_hpss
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
    is_silent = _is_silent(mono)
    if is_silent or mono.size < hop_length:
        return MusicalAnalysisReport(
            sample_rate=sr,
            duration_seconds=round(total_sec, 6),
            duration_analyzed_sec=round(analyzed_sec, 6),
            tempo=TempoResult(
                bpm=0.0,
                beat_times=[],
                beat_frames=[],
                confidence=0.0,
                duration_analyzed_sec=round(analyzed_sec, 6),
            ),
            key=KeyEstimate(
                tonic="C",
                mode="major",
                confidence=0.0,
                correlation=0.0,
                chroma=[0.0] * 12,
                second_best=None,
            ),
            onsets=OnsetResult(
                onset_times=[],
                onset_frames=[],
                onset_strengths=[],
                duration_analyzed_sec=round(analyzed_sec, 6),
            ),
        )

    import librosa

    # Resample once and compute onset strength once across tempo, beat, onset, and key stages.
    y, y_sr = _resample_for_analysis(mono, sr)
    if mono.size < hop_length * 2:
        tempo = TempoResult(
            bpm=0.0,
            beat_times=[],
            beat_frames=[],
            confidence=0.0,
            duration_analyzed_sec=round(analyzed_sec, 6),
        )
        onsets = OnsetResult(
            onset_times=[],
            onset_frames=[],
            onset_strengths=[],
            duration_analyzed_sec=round(analyzed_sec, 6),
        )
    else:
        onset_env = librosa.onset.onset_strength(y=y, sr=y_sr, hop_length=hop_length)
        tempo = _detect_tempo_from_onset_env(
            onset_env,
            y_sr=y_sr,
            analyzed_sec=analyzed_sec,
            hop_length=hop_length,
        )
        onsets = _detect_onsets_from_onset_env(
            onset_env,
            y_sr=y_sr,
            analyzed_sec=analyzed_sec,
            hop_length=hop_length,
        )
    key = _detect_key_from_resampled(y, y_sr=y_sr, hop_length=hop_length)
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
    """Deprecated wrapper around :func:`vibewhl.core.transcription.audio_to_midi`.

    .. deprecated:: 0.3.2
        Use ``vibewhl.core.transcription.audio_to_midi(audio, mode="melody", ...)``
        instead. Scheduled for removal in ``v0.4.0``.
    """
    del hop_length
    from vibewhl.core.transcription import audio_to_midi as _canonical_audio_to_midi

    warnings.warn(
        "vibewhl.core.musical_analysis.transcribe_melody() is deprecated; "
        "use vibewhl.core.transcription.audio_to_midi(..., mode='melody') instead. "
        "Scheduled for removal in v0.4.0.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return _canonical_audio_to_midi(
        audio,
        mode="melody",
        bpm=bpm,
        sample_rate=sample_rate,
        max_duration_sec=max_duration_sec,
        fmin=fmin,
        fmax=fmax,
        min_note_beats=min_note_beats,
        quantize_beats=quantize_beats,
        name=name,
    )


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
    """Deprecated wrapper around :func:`vibewhl.core.transcription.audio_to_midi`.

    .. deprecated:: 0.3.2
        Use ``vibewhl.core.transcription.audio_to_midi(audio, mode="drums", ...)``
        instead. Scheduled for removal in ``v0.4.0``.
    """
    del hop_length, delta
    from vibewhl.core.transcription import audio_to_midi as _canonical_audio_to_midi

    warnings.warn(
        "vibewhl.core.musical_analysis.transcribe_drums() is deprecated; "
        "use vibewhl.core.transcription.audio_to_midi(..., mode='drums') instead. "
        "Scheduled for removal in v0.4.0.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return _canonical_audio_to_midi(
        audio,
        mode="drums",
        bpm=bpm,
        sample_rate=sample_rate,
        max_duration_sec=max_duration_sec,
        note_duration_beats=default_duration_beats,
        quantize_beats=quantize_beats,
        name=name,
    )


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
    """Deprecated wrapper around :func:`vibewhl.core.transcription.audio_to_midi`.

    .. deprecated:: 0.3.2
        Use ``vibewhl.core.transcription.audio_to_midi(audio, mode="harmony", ...)``
        instead. Scheduled for removal in ``v0.4.0``.
    """
    del hop_length, fmin, n_octaves, min_note_beats
    from vibewhl.core.transcription import audio_to_midi as _canonical_audio_to_midi

    warnings.warn(
        "vibewhl.core.musical_analysis.transcribe_harmony() is deprecated; "
        "use vibewhl.core.transcription.audio_to_midi(..., mode='harmony') instead. "
        "Scheduled for removal in v0.4.0.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return _canonical_audio_to_midi(
        audio,
        mode="harmony",
        bpm=bpm,
        sample_rate=sample_rate,
        max_duration_sec=max_duration_sec,
        chroma_threshold=threshold,
        max_chord_notes=max_polyphony,
        quantize_beats=quantize_beats,
        name=name,
    )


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
    from vibewhl.core.transcription import audio_to_midi as _canonical_audio_to_midi

    warnings.warn(
        "vibewhl.core.musical_analysis.audio_to_midi() is deprecated; "
        "import audio_to_midi from vibewhl.core.transcription (or vibewhl.core) instead. "
        "Scheduled for removal in v0.4.0.",
        VibewhlDeprecationWarning,
        stacklevel=2,
    )
    return _canonical_audio_to_midi(
        audio,
        mode=mode,
        bpm=bpm,
        sample_rate=sample_rate,
        max_duration_sec=max_duration_sec,
        quantize_beats=quantize_beats,
        **kwargs,
    )


def __dir__() -> list[str]:
    return sorted(
        name for name in globals() if name not in _DEPRECATED_TRANSCRIPTION_EXPORTS
    )
