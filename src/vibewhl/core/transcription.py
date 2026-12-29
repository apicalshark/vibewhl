"""Offline audio-to-MIDI transcription bridges powered by librosa and scipy.

Supports three transcription modes on top of ``vibewhl``'s existing runtime stack:
- ``"melody"``: Monophonic F0 tracking via ``librosa.pyin`` with onset/pitch segmentation.
- ``"drums"``: Percussive HPSS + transient detection + 3-band spectral drum classification.
- ``"harmony"``: Harmonic HPSS + constant-Q chroma chord extraction per beat or onset window.

Per ADR 0005, ``librosa`` is imported lazily inside functions after ``vibewhl.__init__``
has initialized ``dawdreamer`` to prevent Linux LLVM symbol collisions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soxr
from scipy.ndimage import median_filter

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.theory.groove import GrooveTemplate, extract_groove

TranscriptionMode = Literal["melody", "drums", "harmony"]


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured result returned by :func:`transcribe_audio`."""

    pattern: Pattern
    timeline: Timeline
    bpm: float
    mode: TranscriptionMode
    tempo_detected: bool


_VALID_MODES: frozenset[str] = frozenset({"melody", "drums", "harmony"})
_DEFAULT_DRUM_PITCHES: dict[str, int] = {
    "kick": 36,
    "snare": 38,
    "hat": 42,
}
_SILENCE_RMS: float = 1e-6
_MIN_ANALYSIS_SAMPLES: int = 1024
_ANALYSIS_SR: int = 22050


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


def resolve_audio_source(source: AudioBuffer | str | Path) -> tuple[AudioBuffer, str]:
    """Resolve an ``AudioBuffer``, file path, or bundled sample key into ``(AudioBuffer, label)``."""
    if isinstance(source, AudioBuffer):
        return source, ""
    if not isinstance(source, (str, Path)):
        raise TypeValidationError(
            f"source must be an AudioBuffer, str, or Path, got {type(source).__name__}",
            parameter="source",
            expected_type="AudioBuffer | str | Path",
            actual_type=type(source).__name__,
        )
    from vibewhl.core._hooks import (
        get_drumsynth_renderer,
        get_sample_library_handlers,
    )

    p = Path(source)
    if p.exists() and p.is_file():
        if p.suffix.lower() == ".ds":
            render_drumsynth = get_drumsynth_renderer()
            return render_drumsynth(p), p.stem
        return AudioBuffer.load_wav(p), p.stem

    key = str(source)
    load_sample, _, _ = get_sample_library_handlers()
    buf = load_sample(key)
    return buf, Path(key).stem


def to_mono_float32(buf: AudioBuffer) -> np.ndarray:
    """Mix stereo ``AudioBuffer`` down to contiguous mono ``float32``."""
    if buf.num_samples == 0:
        return np.empty(0, dtype=np.float32)
    return (0.5 * (buf.data[0] + buf.data[1])).astype(np.float32, copy=False)


def _normalize_mono_audio(
    source: AudioBuffer | np.ndarray | str | Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
) -> tuple[np.ndarray, int, float, float, str]:
    """Normalize ``AudioBuffer``, 1D/2D ``ndarray``, path, or sample key to mono ``float32``.

    Returns ``(mono, sr, total_sec, analyzed_sec, label)`` with explicit empty-buffer
    handling (``0.0`` duration, zero warnings) and optional ``max_duration_sec``
    truncation applied after resolving paths/sample keys.
    """
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise ParameterValidationError(
            f"sample_rate must be positive, got {sample_rate!r}",
            parameter="sample_rate",
            value=sample_rate,
            valid_range="> 0 (int)",
        )
    sr_in = int(sample_rate)
    if max_duration_sec is not None:
        validate_finite_float(
            "max_duration_sec", max_duration_sec, strictly_positive=True
        )

    label = ""
    if isinstance(source, AudioBuffer):
        sr = int(source.sample_rate)
        mono = to_mono_float32(source)
    elif isinstance(source, (str, Path)):
        buf, label = resolve_audio_source(source)
        sr = int(buf.sample_rate)
        mono = to_mono_float32(buf)
    elif isinstance(source, np.ndarray):
        sr = sr_in
        arr = np.asarray(source, dtype=np.float32)
        if arr.size == 0:
            if arr.ndim not in (1, 2):
                raise ParameterValidationError(
                    f"Expected 1D or 2D audio array, got shape {arr.shape}",
                    parameter="source",
                    value=arr.shape,
                )
            mono = np.empty(0, dtype=np.float32)
        elif arr.ndim == 1:
            mono = arr.astype(np.float32, copy=False)
        elif arr.ndim == 2:
            if arr.shape[0] <= arr.shape[1] and arr.shape[0] <= 8:
                mono = np.mean(arr, axis=0, dtype=np.float32)
            else:
                mono = np.mean(arr, axis=1, dtype=np.float32)
        else:
            raise ParameterValidationError(
                f"Expected 1D or 2D audio array, got shape {arr.shape}",
                parameter="source",
                value=arr.shape,
            )
    else:
        raise TypeValidationError(
            f"source must be an AudioBuffer, ndarray, str, or Path, got {type(source).__name__}",
            parameter="source",
            expected_type="AudioBuffer | np.ndarray | str | Path",
            actual_type=type(source).__name__,
        )

    if mono.size == 0:
        return np.empty(0, dtype=np.float32), sr, 0.0, 0.0, label

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    total_sec = float(mono.size) / float(sr)
    if max_duration_sec is not None:
        max_samples = min(mono.size, round(float(max_duration_sec) * sr))
        mono = mono[:max_samples]
    analyzed_sec = float(mono.size) / float(sr)
    return mono, sr, total_sec, analyzed_sec, label


def _compute_safe_chroma(
    y: np.ndarray,
    *,
    sample_rate: int,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute 12-bin chroma using bounded-octave CQT with safe STFT fallback.

    Avoids librosa's ``n_fft=1024 is too large`` CQT ``UserWarning`` on short clips.
    Lazily imports ``librosa`` per ADR 0005.
    """
    import librosa

    c1_hz = float(librosa.note_to_hz("C1"))
    fmin_hz = c1_hz
    n_octaves = 7
    min_cqt_samples = 1024
    while n_octaves > 2 and (y.size >> n_octaves) < min_cqt_samples:
        fmin_hz *= 2.0
        n_octaves -= 1
    if (y.size >> n_octaves) < min_cqt_samples:
        n_fft = min(2048, 1 << max(0, y.size.bit_length() - 1))
        n_fft = max(256, n_fft)
        y_in = np.pad(y, (0, n_fft - y.size)) if y.size < n_fft else y
        return librosa.feature.chroma_stft(
            y=y_in, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
        )
    return librosa.feature.chroma_cqt(
        y=y,
        sr=sample_rate,
        hop_length=hop_length,
        fmin=fmin_hz,
        n_octaves=n_octaves,
    )


def _validate_positive_bpm(bpm: float) -> float:
    """Validate that ``bpm`` is a finite strictly positive float."""
    try:
        return validate_finite_float("bpm", bpm, strictly_positive=True)
    except ParameterValidationError as exc:
        raise ParameterValidationError(
            f"bpm must be finite and > 0, got {bpm}",
            parameter="bpm",
            value=bpm,
            valid_range="> 0 (finite)",
        ) from exc


def resolve_analysis_timeline(
    mono: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    timeline: Timeline | None = None,
    bpm: float | None = None,
) -> Timeline:
    """Resolve a ``Timeline`` from an explicit timeline, explicit BPM, or ``librosa.beat.beat_track``."""
    if timeline is not None:
        return timeline
    if bpm is not None:
        bpm_val = _validate_positive_bpm(bpm)
        return Timeline(bpm=bpm_val)

    if (
        mono.size < _MIN_ANALYSIS_SAMPLES
        or float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) <= _SILENCE_RMS
    ):
        return Timeline(bpm=120.0)

    import librosa

    tempo, _ = librosa.beat.beat_track(y=mono, sr=sample_rate)
    tempo_arr = np.asarray(tempo, dtype=np.float64).reshape(-1)
    est_bpm = float(tempo_arr[0]) if tempo_arr.size > 0 else 120.0
    if not np.isfinite(est_bpm) or est_bpm <= 0.0:
        est_bpm = 120.0
    est_bpm = float(np.clip(est_bpm, 30.0, 300.0))
    return Timeline(bpm=est_bpm)


def _energy_to_velocity(
    energy: float, ref_energy: float, *, min_vel: int = 24, max_vel: int = 127
) -> int:
    if ref_energy <= 1e-12 or energy <= 0.0:
        return max(1, min_vel)
    ratio = float(np.clip(energy / ref_energy, 0.0, 1.0))
    # Mild square-root compression gives musically usable dynamics across soft/loud hits.
    scaled = min_vel + (max_vel - min_vel) * (ratio**0.65)
    return int(np.clip(round(scaled), 1, 127))


def _transcribe_melody(
    mono: np.ndarray,
    tl: Timeline,
    *,
    sample_rate: int = SAMPLE_RATE,
    fmin: float = 65.41,
    fmax: float = 2093.0,
    hop_length: int = 256,
    frame_length: int = 1024,
    min_note_beats: float = 0.06,
    channel: int = 0,
    total_sec: float | None = None,
) -> list[NoteEvent]:
    if mono.size < frame_length:
        return []

    import librosa

    fmin_eff = float(max(30.0, fmin))
    fmax_eff = float(min(sample_rate * 0.4, fmax))
    fmin_yin = float(max(25.0, fmin_eff * 0.92))
    fmax_yin = float(min(sample_rate * 0.45, fmax_eff * 1.08))

    f0 = librosa.yin(
        mono,
        fmin=fmin_yin,
        fmax=fmax_yin,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        trough_threshold=0.15,
    )
    n_frames = int(f0.size)
    if n_frames == 0:
        return []

    rms = librosa.feature.rms(y=mono, frame_length=frame_length, hop_length=hop_length)[
        0
    ]
    if rms.size < n_frames:
        rms = np.pad(rms, (0, n_frames - rms.size), mode="edge")
    rms = rms[:n_frames]
    peak_rms = float(np.max(rms)) if rms.size > 0 else 0.0
    if peak_rms <= 1e-6:
        return []

    flatness = librosa.feature.spectral_flatness(
        y=mono, n_fft=frame_length, hop_length=hop_length
    )[0]
    if flatness.size < n_frames:
        flatness = np.pad(flatness, (0, n_frames - flatness.size), mode="edge")
    flatness = flatness[:n_frames]

    rms_gate = max(1e-5, peak_rms * 0.08)
    voiced = (
        np.isfinite(f0)
        & (f0 >= fmin_eff * 0.97)
        & (f0 <= fmax_eff * 1.03)
        & (rms >= rms_gate)
        & (flatness < 0.35)
    )
    if not np.any(voiced):
        return []

    midi_float = np.full(n_frames, np.nan, dtype=np.float64)
    midi_float[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)

    # Quantize voiced frames to integer MIDI pitches and suppress single-frame glitches.
    pitches = np.full(n_frames, -1, dtype=np.int32)
    pitches[voiced] = np.clip(np.rint(midi_float[voiced]).astype(np.int32), 0, 127)
    if n_frames >= 3:
        # Median-filter only contiguous voiced runs so unvoiced gaps stay intact.
        idx = 0
        while idx < n_frames:
            if pitches[idx] < 0:
                idx += 1
                continue
            end = idx + 1
            while end < n_frames and pitches[end] >= 0:
                end += 1
            if end - idx >= 3:
                pitches[idx:end] = median_filter(
                    pitches[idx:end], size=3, mode="nearest"
                )
            idx = end

    voiced_rms = rms[pitches >= 0]
    ref_rms = (
        float(np.percentile(voiced_rms, 95))
        if voiced_rms.size > 0
        else float(np.max(rms))
    )
    if ref_rms <= 1e-12:
        ref_rms = float(np.max(rms))

    # Detect onsets so repeated notes of the same pitch are segmented cleanly.
    onset_frames = {
        int(f)
        for f in librosa.onset.onset_detect(
            y=mono,
            sr=sample_rate,
            hop_length=hop_length,
            units="frames",
        )
    }

    frame_times = librosa.frames_to_time(
        np.arange(n_frames + 1), sr=sample_rate, hop_length=hop_length
    )
    eff_total_sec = (
        float(total_sec) if total_sec is not None else mono.size / float(sample_rate)
    )

    notes: list[NoteEvent] = []
    seg_start: int | None = None
    seg_pitch: int = -1

    def _flush(start_idx: int, end_idx: int, pitch: int) -> None:
        if pitch < 0 or end_idx <= start_idx:
            return
        t0 = float(min(frame_times[start_idx], eff_total_sec))
        t1 = float(min(frame_times[end_idx], eff_total_sec))
        b0 = tl.seconds_to_beats(t0)
        b1 = tl.seconds_to_beats(t1)
        dur = b1 - b0
        if dur < min_note_beats:
            return
        seg_energy = float(np.mean(rms[start_idx:end_idx]))
        vel = _energy_to_velocity(seg_energy, ref_rms)
        notes.append(
            NoteEvent(
                pitch=int(pitch),
                start_beat=max(0.0, float(b0)),
                duration_beats=float(dur),
                velocity=vel,
                channel=int(channel),
            )
        )

    for i in range(n_frames):
        p = int(pitches[i])
        if p < 0:
            if seg_start is not None:
                _flush(seg_start, i, seg_pitch)
                seg_start = None
                seg_pitch = -1
            continue

        if seg_start is None:
            seg_start = i
            seg_pitch = p
            continue

        # Start a new note when pitch changes or a clear onset re-articulates the same pitch
        # (ignoring onsets that occur during the initial 80 ms attack ramp of the current note).
        is_rearticulation = (
            i in onset_frames and (frame_times[i] - frame_times[seg_start]) >= 0.08
        )
        if p != seg_pitch or is_rearticulation:
            _flush(seg_start, i, seg_pitch)
            seg_start = i
            seg_pitch = p

    if seg_start is not None:
        _flush(seg_start, n_frames, seg_pitch)

    notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return notes


def _classify_drum_hit(
    mono: np.ndarray,
    onset_sample: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    drum_pitches: Mapping[str, int],
) -> tuple[int, float]:
    """Classify a single percussive hit by low / mid / high spectral band energy."""
    win_len = 2048
    pre = min(128, onset_sample)
    start = max(0, onset_sample - pre)
    end = min(mono.size, start + win_len)
    seg = mono[start:end].astype(np.float64, copy=False)
    if seg.size < 64:
        return int(drum_pitches.get("snare", 38)), float(
            np.sqrt(np.mean(seg**2))
        ) if seg.size else 0.0

    window = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * window, n=win_len)) ** 2
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sample_rate))

    low_mask = (freqs >= 20.0) & (freqs < 200.0)
    mid_mask = (freqs >= 200.0) & (freqs < 3500.0)
    high_mask = (freqs >= 3500.0) & (freqs <= min(18000.0, sample_rate * 0.48))

    low_e = float(np.sum(spec[low_mask]))
    mid_e = float(np.sum(spec[mid_mask]))
    high_e = float(np.sum(spec[high_mask]))

    if low_e >= mid_e and low_e >= high_e:
        voice = "kick"
    elif high_e >= mid_e and high_e > low_e:
        voice = "hat"
    else:
        voice = "snare"

    rms = float(np.sqrt(np.mean(seg**2)))
    return int(
        np.clip(drum_pitches.get(voice, _DEFAULT_DRUM_PITCHES[voice]), 0, 127)
    ), rms


def _transcribe_drums(
    mono: np.ndarray,
    tl: Timeline,
    *,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = 256,
    drum_pitches: Mapping[str, int] | None = None,
    note_duration_beats: float = 0.25,
    channel: int = 9,
    analysis_mono: np.ndarray | None = None,
    analysis_sr: int | None = None,
) -> list[NoteEvent]:
    if mono.size < _MIN_ANALYSIS_SAMPLES:
        return []

    import librosa

    pitches_map: dict[str, int] = dict(_DEFAULT_DRUM_PITCHES)
    if drum_pitches is not None:
        for k, v in drum_pitches.items():
            pitches_map[str(k).lower()] = int(v)

    y_ana = analysis_mono if analysis_mono is not None else mono
    sr_ana = int(analysis_sr) if analysis_sr is not None else int(sample_rate)
    n_fft = 1024 if sr_ana <= _ANALYSIS_SR else 2048
    scaled_hop = (
        max(64, round(hop_length * (float(sr_ana) / float(sample_rate))))
        if sr_ana != sample_rate
        else hop_length
    )
    # Use 75% overlap (hop >= n_fft // 4) to avoid 8x+ oversampled HPSS median filtering.
    ana_hop = max(n_fft // 4, scaled_hop)

    # Spectrogram-domain decimated float32 HPSS avoids ISTFT + re-STFT round-trips.
    from vibewhl.core._hpss import hpss_spectrogram_f32

    stft_mag = np.abs(
        librosa.stft(
            y_ana.astype(np.float32, copy=False), n_fft=n_fft, hop_length=ana_hop
        )
    ).astype(np.float32, copy=False)
    _, s_perc = hpss_spectrogram_f32(stft_mag)
    s_use = s_perc if float(np.sqrt(np.mean(s_perc**2))) > _SILENCE_RMS else stft_mag
    mel_s = librosa.feature.melspectrogram(S=s_use**2, sr=sr_ana)
    onset_env = librosa.onset.onset_strength(
        S=librosa.power_to_db(mel_s, ref=np.max), sr=sr_ana, hop_length=ana_hop
    )
    if onset_env.size == 0 or float(np.max(onset_env)) <= 1e-9:
        return []

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr_ana,
        hop_length=ana_hop,
        units="frames",
    )
    if onset_frames.size == 0:
        return []

    onset_times = librosa.frames_to_time(onset_frames, sr=sr_ana, hop_length=ana_hop)
    onset_samples = np.rint(onset_times * float(sample_rate)).astype(np.int64)
    strengths = onset_env[np.clip(onset_frames, 0, onset_env.size - 1)]
    ref_strength = float(np.max(strengths)) if strengths.size > 0 else 1.0

    # Classify using full-rate original mono window at each detected percussive onset so kick sub-bass
    # fundamentals remain intact while HPSS prevents sustained harmonic pads from false-triggering.
    hits: list[tuple[int, int, float]] = []
    for sample_idx, strength in zip(onset_samples, strengths, strict=False):
        s_idx = int(np.clip(int(sample_idx), 0, mono.size - 1))
        pitch, hit_rms = _classify_drum_hit(
            mono, s_idx, sample_rate=sample_rate, drum_pitches=pitches_map
        )
        if hit_rms <= _SILENCE_RMS:
            continue
        hits.append((s_idx, pitch, float(strength)))

    if not hits:
        return []

    notes: list[NoteEvent] = []
    dur = max(0.05, float(note_duration_beats))
    for s_idx, pitch, strength in hits:
        beat = tl.seconds_to_beats(float(s_idx) / float(sample_rate))
        vel = _energy_to_velocity(strength, ref_strength, min_vel=32, max_vel=127)
        notes.append(
            NoteEvent(
                pitch=pitch,
                start_beat=max(0.0, float(beat)),
                duration_beats=dur,
                velocity=vel,
                channel=int(channel),
            )
        )

    notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return notes


def _transcribe_harmony(
    mono: np.ndarray,
    tl: Timeline,
    *,
    sample_rate: int = SAMPLE_RATE,
    hop_length: int = 512,
    segment_by: str = "beat",
    step_beats: float = 1.0,
    chroma_threshold: float = 0.5,
    max_chord_notes: int = 4,
    chord_octave: int = 4,
    channel: int = 0,
    total_sec: float | None = None,
) -> list[NoteEvent]:
    if mono.size < 1024:
        return []

    import librosa

    from vibewhl.core._hpss import hpss_spectrogram_f32

    eff_total_sec = (
        float(total_sec) if total_sec is not None else mono.size / float(sample_rate)
    )
    y_ana, sr_ana = _resample_for_analysis(mono, int(sample_rate))
    if y_ana.size < 1024:
        return []
    scaled_hop = (
        max(64, round(int(hop_length) * (float(sr_ana) / float(sample_rate))))
        if sr_ana != int(sample_rate)
        else int(hop_length)
    )
    n_fft = 2048 if y_ana.size >= 2048 else 1024
    # Use 75% overlap (hop >= n_fft // 4) to avoid 8x+ oversampled HPSS median filtering.
    eff_hop = max(scaled_hop, n_fft // 4)
    # Spectrogram-domain decimated float32 HPSS avoids ISTFT + re-STFT round-trips.
    stft_mag = np.abs(
        librosa.stft(
            y_ana.astype(np.float32, copy=False), n_fft=n_fft, hop_length=eff_hop
        )
    ).astype(np.float32, copy=False)
    s_harm, _ = hpss_spectrogram_f32(stft_mag)
    rms = librosa.feature.rms(S=s_harm, frame_length=n_fft, hop_length=eff_hop)[0]
    if (
        rms.size == 0
        or float(np.sqrt(np.mean(rms.astype(np.float64) ** 2))) <= _SILENCE_RMS
    ):
        return []

    chroma = librosa.feature.chroma_stft(
        S=s_harm**2, sr=sr_ana, n_fft=n_fft, hop_length=eff_hop
    )
    n_frames = chroma.shape[1]
    if n_frames == 0:
        return []

    if rms.size < n_frames:
        rms = np.pad(rms, (0, n_frames - rms.size), mode="edge")
    rms = rms[:n_frames]
    ref_rms = float(np.percentile(rms, 95)) if rms.size > 0 else float(np.max(rms))
    if ref_rms <= _SILENCE_RMS:
        return []

    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=sr_ana, hop_length=eff_hop
    )
    frame_beats = tl.seconds_to_beats_array(frame_times)
    total_beats = tl.seconds_to_beats(eff_total_sec)
    if total_beats <= 0.0:
        return []

    # Build segmentation boundaries in beats.
    boundaries_beats: list[float] = []
    if segment_by == "onset":
        mel_h = librosa.feature.melspectrogram(S=s_harm**2, sr=sample_rate)
        onset_env_h = librosa.onset.onset_strength(
            S=librosa.power_to_db(mel_h, ref=np.max),
            sr=sample_rate,
            hop_length=eff_hop,
        )
        onset_times = librosa.onset.onset_detect(
            onset_envelope=onset_env_h,
            sr=sample_rate,
            hop_length=eff_hop,
            units="time",
        )
        pts = sorted(
            {
                0.0,
                *(
                    float(tl.seconds_to_beats(float(t)))
                    for t in onset_times
                    if 0.0 < float(t) < eff_total_sec
                ),
                float(total_beats),
            }
        )
        boundaries_beats = pts if len(pts) >= 2 else [0.0, float(total_beats)]
    else:
        step_val = validate_finite_float(
            "step_beats", step_beats, strictly_positive=True
        )
        step = max(0.25, step_val)
        cur = 0.0
        while cur < total_beats - 1e-6:
            boundaries_beats.append(cur)
            cur += step
        boundaries_beats.append(float(total_beats))

    base_midi = int(np.clip((int(chord_octave) + 1) * 12, 24, 96))
    thresh = float(np.clip(chroma_threshold, 0.1, 0.95))
    max_notes = max(1, int(max_chord_notes))

    # Collect per-window chords and merge consecutive windows with identical pitch-class sets.
    windows: list[tuple[float, float, tuple[int, ...], float]] = []
    for i in range(len(boundaries_beats) - 1):
        b0 = boundaries_beats[i]
        b1 = boundaries_beats[i + 1]
        if b1 - b0 < 0.05:
            continue
        mask = (frame_beats >= b0) & (frame_beats < b1)
        if not np.any(mask):
            continue
        win_rms = float(np.mean(rms[mask]))
        if win_rms <= max(_SILENCE_RMS, ref_rms * 0.05):
            continue
        mean_chroma = np.mean(chroma[:, mask], axis=1)
        peak_c = float(np.max(mean_chroma))
        if peak_c <= 1e-9:
            continue
        norm_c = mean_chroma / peak_c
        # Select pitch classes above threshold, ordered by strength then capped at max_chord_notes.
        active = [pc for pc in range(12) if float(norm_c[pc]) >= thresh]
        active.sort(key=lambda pc: float(norm_c[pc]), reverse=True)
        chosen_pcs = tuple(sorted(active[:max_notes]))
        if not chosen_pcs:
            continue

        if windows and windows[-1][2] == chosen_pcs and abs(windows[-1][1] - b0) < 1e-4:
            prev_b0, _, prev_pcs, prev_rms = windows[-1]
            windows[-1] = (prev_b0, b1, prev_pcs, 0.5 * (prev_rms + win_rms))
        else:
            windows.append((b0, b1, chosen_pcs, win_rms))

    notes: list[NoteEvent] = []
    for b0, b1, pcs, win_rms in windows:
        vel = _energy_to_velocity(win_rms, ref_rms, min_vel=28, max_vel=127)
        dur = max(0.05, float(b1 - b0))
        for pc in pcs:
            midi_pitch = int(np.clip(base_midi + pc, 0, 127))
            notes.append(
                NoteEvent(
                    pitch=midi_pitch,
                    start_beat=max(0.0, float(b0)),
                    duration_beats=dur,
                    velocity=vel,
                    channel=int(channel),
                )
            )

    notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return notes


def transcribe_audio(
    source: AudioBuffer | np.ndarray | str | Path,
    *,
    mode: TranscriptionMode = "melody",
    timeline: Timeline | None = None,
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    name: str | None = None,
    fmin: float = 65.41,
    fmax: float = 2093.0,
    min_note_beats: float = 0.06,
    drum_pitches: Mapping[str, int] | None = None,
    note_duration_beats: float = 0.25,
    segment_by: Literal["beat", "onset"] = "beat",
    step_beats: float = 1.0,
    chroma_threshold: float = 0.5,
    max_chord_notes: int = 4,
    chord_octave: int = 4,
    channel: int | None = None,
    quantize_beats: float | None = None,
) -> TranscriptionResult:
    """Transcribe audio into a structured :class:`TranscriptionResult` with resolved timeline and BPM."""
    mode_norm = str(mode).strip().lower()
    if mode_norm not in _VALID_MODES:
        valid = ", ".join(sorted(_VALID_MODES))
        raise ParameterValidationError(
            f"Invalid transcription mode {mode!r}; expected one of: {valid}",
            parameter="mode",
            value=mode,
            hint=f"Choose one of: {valid}.",
        )
    if bpm is not None:
        _validate_positive_bpm(bpm)
    if quantize_beats is not None:
        validate_finite_float("quantize_beats", quantize_beats, strictly_positive=True)
    validate_finite_float("step_beats", step_beats, strictly_positive=True)

    tempo_detected = timeline is None and bpm is None
    mono, sr, _total_sec, analyzed_sec, default_label = _normalize_mono_audio(
        source, sample_rate=sample_rate, max_duration_sec=max_duration_sec
    )
    pat_name = (
        name if name is not None else (default_label or f"transcribed_{mode_norm}")
    )

    if (
        mono.size == 0
        or float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) <= _SILENCE_RMS
    ):
        tl_empty = resolve_analysis_timeline(
            mono, sample_rate=sr, timeline=timeline, bpm=bpm
        )
        pat_empty = Pattern(
            notes=[],
            name=pat_name,
            length_beats=tl_empty.seconds_to_beats(analyzed_sec)
            if mono.size > 0
            else 0.0,
        )
        return TranscriptionResult(
            pattern=pat_empty,
            timeline=tl_empty,
            bpm=float(tl_empty.bpm),
            mode=mode_norm,  # type: ignore[arg-type]
            tempo_detected=tempo_detected,
        )

    # Downsample >22,050 Hz once for fast librosa analysis while keeping full-rate mono/sr/duration.
    ana_mono, ana_sr = _resample_for_analysis(mono, sr, _ANALYSIS_SR)
    tl = resolve_analysis_timeline(
        ana_mono, sample_rate=ana_sr, timeline=timeline, bpm=bpm
    )
    length_beats = tl.seconds_to_beats(analyzed_sec)

    if mode_norm == "melody":
        notes = _transcribe_melody(
            ana_mono,
            tl,
            sample_rate=ana_sr,
            fmin=fmin,
            fmax=fmax,
            hop_length=256,
            frame_length=1024,
            min_note_beats=min_note_beats,
            channel=0 if channel is None else int(channel),
            total_sec=analyzed_sec,
        )
    elif mode_norm == "drums":
        notes = _transcribe_drums(
            mono,
            tl,
            sample_rate=sr,
            drum_pitches=drum_pitches,
            note_duration_beats=note_duration_beats,
            channel=9 if channel is None else int(channel),
            analysis_mono=ana_mono,
            analysis_sr=ana_sr,
        )
    else:
        notes = _transcribe_harmony(
            ana_mono,
            tl,
            sample_rate=ana_sr,
            hop_length=256 if ana_sr <= _ANALYSIS_SR else 512,
            segment_by=segment_by,
            step_beats=step_beats,
            chroma_threshold=chroma_threshold,
            max_chord_notes=max_chord_notes,
            chord_octave=chord_octave,
            channel=0 if channel is None else int(channel),
            total_sec=analyzed_sec,
        )

    pattern = Pattern(
        notes=notes,
        name=pat_name,
        length_beats=max(
            length_beats,
            max((n.start_beat + n.duration_beats for n in notes), default=0.0),
        ),
    )
    if quantize_beats is not None:
        pattern = pattern.quantize(float(quantize_beats))
    return TranscriptionResult(
        pattern=pattern,
        timeline=tl,
        bpm=float(tl.bpm),
        mode=mode_norm,  # type: ignore[arg-type]
        tempo_detected=tempo_detected,
    )


def audio_to_midi(
    source: AudioBuffer | np.ndarray | str | Path,
    *,
    mode: TranscriptionMode = "melody",
    timeline: Timeline | None = None,
    bpm: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float | None = None,
    name: str | None = None,
    fmin: float = 65.41,
    fmax: float = 2093.0,
    min_note_beats: float = 0.06,
    drum_pitches: Mapping[str, int] | None = None,
    note_duration_beats: float = 0.25,
    segment_by: Literal["beat", "onset"] = "beat",
    step_beats: float = 1.0,
    chroma_threshold: float = 0.5,
    max_chord_notes: int = 4,
    chord_octave: int = 4,
    channel: int | None = None,
    quantize_beats: float | None = None,
) -> Pattern:
    """Transcribe an audio buffer, array, or file into a MIDI ``Pattern``."""
    return transcribe_audio(
        source,
        mode=mode,
        timeline=timeline,
        bpm=bpm,
        sample_rate=sample_rate,
        max_duration_sec=max_duration_sec,
        name=name,
        fmin=fmin,
        fmax=fmax,
        min_note_beats=min_note_beats,
        drum_pitches=drum_pitches,
        note_duration_beats=note_duration_beats,
        segment_by=segment_by,
        step_beats=step_beats,
        chroma_threshold=chroma_threshold,
        max_chord_notes=max_chord_notes,
        chord_octave=chord_octave,
        channel=channel,
        quantize_beats=quantize_beats,
    ).pattern


def extract_groove_from_audio(
    source: AudioBuffer | str | Path,
    *,
    name: str = "extracted",
    timeline: Timeline | None = None,
    bpm: float | None = None,
    grid_beats: float = 0.25,
    beats_per_bar: int = 4,
) -> GrooveTemplate:
    """Extract a ``GrooveTemplate`` directly from audio onsets and transient strengths.

    Lazily imports ``librosa`` per ADR 0005, detects percussive/transient onset
    positions and strengths, converts timestamps to musical beats using ``timeline``,
    ``bpm``, or ``librosa.beat.beat_track``, and delegates statistical swing/accent
    estimation to :func:`vibewhl.theory.groove.extract_groove`.
    """
    validate_finite_float("grid_beats", grid_beats, strictly_positive=True)
    if (
        isinstance(beats_per_bar, bool)
        or not isinstance(beats_per_bar, int)
        or beats_per_bar <= 0
    ):
        raise ParameterValidationError(
            f"beats_per_bar must be > 0, got {beats_per_bar}",
            parameter="beats_per_bar",
            value=beats_per_bar,
            valid_range="> 0 (int)",
        )

    buf, _ = resolve_audio_source(source)
    mono = to_mono_float32(buf)
    if (
        mono.size < 1024
        or float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) <= 1e-6
    ):
        return GrooveTemplate(name=name, timing_jitter_beats=0.0, velocity_jitter=0)

    import librosa

    tl = resolve_analysis_timeline(
        mono, sample_rate=buf.sample_rate, timeline=timeline, bpm=bpm
    )
    hop_length = 256
    onset_env = librosa.onset.onset_strength(
        y=mono, sr=buf.sample_rate, hop_length=hop_length
    )
    if onset_env.size == 0 or float(np.max(onset_env)) <= 1e-9:
        return GrooveTemplate(name=name, timing_jitter_beats=0.0, velocity_jitter=0)

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=buf.sample_rate,
        hop_length=hop_length,
        units="frames",
    )
    if onset_frames.size == 0:
        return GrooveTemplate(name=name, timing_jitter_beats=0.0, velocity_jitter=0)

    onset_samples = librosa.frames_to_samples(onset_frames, hop_length=hop_length)
    strengths = onset_env[np.clip(onset_frames, 0, onset_env.size - 1)]
    max_strength = float(np.max(strengths))
    if max_strength <= 1e-12:
        return GrooveTemplate(name=name, timing_jitter_beats=0.0, velocity_jitter=0)

    proxy_notes: list[NoteEvent] = []
    for sample_idx, strength in zip(onset_samples, strengths, strict=False):
        beat = tl.samples_to_beats(int(sample_idx))
        ratio = float(np.clip(float(strength) / max_strength, 0.0, 1.0))
        vel = int(np.clip(round(32.0 + 95.0 * ratio), 1, 127))
        proxy_notes.append(
            NoteEvent(
                pitch=42,
                start_beat=max(0.0, float(beat)),
                duration_beats=float(grid_beats),
                velocity=vel,
                channel=9,
            )
        )

    return extract_groove(
        proxy_notes,
        name=name,
        grid_beats=grid_beats,
        beats_per_bar=beats_per_bar,
    )


_COMMON_CHORD_QUALITIES: tuple[str, ...] = (
    "",
    "m",
    "dim",
    "aug",
    "sus2",
    "sus4",
    "7",
    "maj7",
    "m7",
    "m7b5",
    "dim7",
)
_EXTENDED_CHORD_QUALITIES: tuple[str, ...] = (
    *_COMMON_CHORD_QUALITIES,
    "6",
    "m6",
    "mMaj7",
    "7sus4",
    "add9",
    "madd9",
    "9",
    "maj9",
    "m9",
    "11",
    "13",
)
_PC_NAMES_SHARP: tuple[str, ...] = (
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


def extract_chords_from_audio(
    source: AudioBuffer | np.ndarray | str | Path,
    *,
    timeline: Timeline | None = None,
    bpm: float | None = None,
    beat_resolution: float = 1.0,
    vocabulary: Literal["common", "extended"] = "common",
    transition_penalty: float = 0.25,
    min_energy_db: float = -45.0,
    detect_slash_bass: bool = True,
    max_duration_sec: float | None = None,
) -> Any:
    """Extract a smoothed :class:`~vibewhl.core.playlist.ChordLane` directly from audio chroma.

    Uses lazy ``librosa`` HPSS, ``_compute_safe_chroma``, low-frequency bass
    chroma for optional slash-bass detection, and Viterbi decoding with a
    configurable ``transition_penalty`` before merging adjacent identical chords.
    Silent or empty inputs return an empty ``ChordLane`` with zero warnings.
    """
    from vibewhl.core._hooks import get_chord_lane_factory
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.theory.harmony import CHORD_INTERVALS, Chord

    build_chord_lane = get_chord_lane_factory()

    if vocabulary not in ("common", "extended"):
        raise ParameterValidationError(
            f"vocabulary must be 'common' or 'extended', got {vocabulary!r}"
        )
    res_beats = float(beat_resolution)
    if not math.isfinite(res_beats) or res_beats <= 0.0:
        raise ParameterValidationError(
            f"beat_resolution must be finite and > 0, got {beat_resolution!r}"
        )
    pen = float(transition_penalty)
    if not math.isfinite(pen) or pen < 0.0:
        raise ParameterValidationError(
            f"transition_penalty must be finite and >= 0, got {transition_penalty!r}"
        )

    mono, sr, _, analyzed_sec, _ = _normalize_mono_audio(
        source, max_duration_sec=max_duration_sec
    )
    if (
        mono.size < _MIN_ANALYSIS_SAMPLES
        or analyzed_sec <= 0.0
        or float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) < _SILENCE_RMS
    ):
        return build_chord_lane()

    y, ana_sr = _resample_for_analysis(mono, sr)
    if y.size < _MIN_ANALYSIS_SAMPLES:
        return build_chord_lane()

    tl = (
        timeline
        if timeline is not None
        else Timeline(bpm=float(bpm) if bpm is not None else 120.0)
    )

    import librosa

    from vibewhl.core._hpss import hpss_spectrogram_f32

    hop_length = 512
    n_fft = min(4096, max(512, 1 << (int(y.size) - 1).bit_length()))
    y_f32 = y.astype(np.float32, copy=False)
    y_in = np.pad(y_f32, (0, n_fft - y_f32.size)) if y_f32.size < n_fft else y_f32
    stft_mag = np.abs(librosa.stft(y_in, n_fft=n_fft, hop_length=hop_length)).astype(
        np.float32, copy=False
    )
    s_harm, _ = hpss_spectrogram_f32(stft_mag)
    if float(np.sqrt(np.mean(s_harm.astype(np.float64) ** 2))) <= _SILENCE_RMS:
        s_harm = stft_mag

    chroma = librosa.feature.chroma_stft(
        S=s_harm**2, sr=ana_sr, n_fft=n_fft, hop_length=hop_length
    )
    n_frames = chroma.shape[1]
    if n_frames == 0:
        return build_chord_lane()

    # Low-frequency bass chroma (< 260 Hz) for slash-bass detection
    freqs = librosa.fft_frequencies(sr=ana_sr, n_fft=n_fft)
    bass_mask = (freqs >= 35.0) & (freqs <= 260.0)
    bass_chroma = np.zeros((12, s_harm.shape[1]), dtype=np.float64)
    if np.any(bass_mask):
        bass_freqs = freqs[bass_mask]
        bass_mags = s_harm[bass_mask, :]
        midi_bins = np.round(
            69.0 + 12.0 * np.log2(np.maximum(bass_freqs, 1.0) / 440.0)
        ).astype(int)
        pc_bins = midi_bins % 12
        for pc in range(12):
            sel = pc_bins == pc
            if np.any(sel):
                bass_chroma[pc] = np.sum(bass_mags[sel, :], axis=0)
    if bass_chroma.shape[1] != n_frames:
        m = min(bass_chroma.shape[1], n_frames)
        bass_chroma = bass_chroma[:, :m]
        chroma = chroma[:, :m]
        n_frames = m

    # Frame RMS energy for silence gating directly from harmonic spectrogram
    rms = librosa.feature.rms(S=s_harm, frame_length=n_fft, hop_length=hop_length)[0]
    if rms.size != n_frames:
        m = min(rms.size, n_frames)
        rms = rms[:m]
        chroma = chroma[:, :m]
        bass_chroma = bass_chroma[:, :m]
        n_frames = m

    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=ana_sr, hop_length=hop_length
    )
    frame_beats = np.array(
        [tl.seconds_to_beats(float(t)) for t in frame_times], dtype=np.float64
    )
    total_beats = max(
        float(frame_beats[-1]) if frame_beats.size else 0.0,
        tl.seconds_to_beats(analyzed_sec),
    )
    n_windows = max(1, math.ceil(total_beats / res_beats))
    energy_floor = 10.0 ** (float(min_energy_db) / 20.0)

    win_chroma = np.zeros((n_windows, 12), dtype=np.float64)
    win_bass = np.zeros((n_windows, 12), dtype=np.float64)
    win_active = np.zeros(n_windows, dtype=bool)
    for w_idx in range(n_windows):
        b0 = w_idx * res_beats
        b1 = (w_idx + 1) * res_beats
        mask = (frame_beats >= b0) & (frame_beats < b1)
        if not np.any(mask):
            continue
        if float(np.mean(rms[mask])) < energy_floor:
            continue
        c_vec = np.mean(chroma[:, mask], axis=1).astype(np.float64)
        if float(np.linalg.norm(c_vec)) <= 1e-8:
            continue
        win_chroma[w_idx] = c_vec / float(np.linalg.norm(c_vec))
        win_bass[w_idx] = np.mean(bass_chroma[:, mask], axis=1).astype(np.float64)
        win_active[w_idx] = True

    if not np.any(win_active):
        return build_chord_lane()

    qualities = (
        _COMMON_CHORD_QUALITIES if vocabulary == "common" else _EXTENDED_CHORD_QUALITIES
    )
    states: list[tuple[int, str] | None] = [None]  # state 0 = No-chord
    templates_list: list[np.ndarray] = [np.zeros(12, dtype=np.float64)]
    complexity_penalty = [0.0]
    for q_rank, qual in enumerate(qualities):
        ivs = CHORD_INTERVALS[qual]
        rel_pcs = tuple(dict.fromkeys(iv % 12 for iv in ivs))
        for root_pc in range(12):
            vec = np.zeros(12, dtype=np.float64)
            for iv in rel_pcs:
                vec[(root_pc + iv) % 12] = 1.0
            vec /= float(np.linalg.norm(vec))
            states.append((root_pc, qual))
            templates_list.append(vec)
            # Slight preference for simpler triads over 7th/extended on ties
            complexity_penalty.append(0.015 * max(0, len(rel_pcs) - 3) + 1e-4 * q_rank)

    tpl_mat = np.vstack(templates_list)  # (S, 12)
    comp_arr = np.asarray(complexity_penalty, dtype=np.float64)
    n_states = len(states)

    # Emission scores (n_windows, n_states)
    emissions = win_chroma @ tpl_mat.T - comp_arr[np.newaxis, :]
    emissions[:, 0] = 0.25  # No-chord baseline threshold
    for w_idx in range(n_windows):
        if not win_active[w_idx]:
            emissions[w_idx, :] = -10.0
            emissions[w_idx, 0] = 1.0

    # Viterbi decoding with uniform switch penalty
    dp = np.empty((n_windows, n_states), dtype=np.float64)
    back = np.zeros((n_windows, n_states), dtype=np.int32)
    dp[0] = emissions[0]
    for t in range(1, n_windows):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = prev[best_prev_idx]
        # Either stay in state s (cost 0) or switch from best_prev_idx (cost -pen)
        stay = prev
        switch = best_prev_val - pen
        use_stay = stay >= switch
        dp[t] = np.where(use_stay, stay, switch) + emissions[t]
        back[t] = np.where(use_stay, np.arange(n_states, dtype=np.int32), best_prev_idx)

    path = [0] * n_windows
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_windows - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])

    # Build chords and merge adjacent identical chords
    block_specs: list[tuple[float, float, Chord]] = []
    for w_idx, s_idx in enumerate(path):
        st = states[s_idx]
        if st is None:
            continue
        root_pc, qual = st
        ivs = CHORD_INTERVALS[qual]
        chord_pcs = {(root_pc + iv) % 12 for iv in ivs}
        bass_pc = root_pc
        if detect_slash_bass:
            b_vec = win_bass[w_idx]
            if float(np.max(b_vec)) > 1e-8:
                cand_bass = int(np.argmax(b_vec))
                if (
                    cand_bass != root_pc
                    and cand_bass in chord_pcs
                    and b_vec[cand_bass] > 1.35 * max(float(b_vec[root_pc]), 1e-12)
                ):
                    bass_pc = cand_bass
        sym = f"{_PC_NAMES_SHARP[root_pc]}{qual}"
        if bass_pc != root_pc:
            sym = f"{sym}/{_PC_NAMES_SHARP[bass_pc]}"
        chord_obj = Chord(
            symbol=sym,
            root_pc=root_pc,
            quality=qual,
            intervals=ivs,
            bass_pc=bass_pc,
        )
        b_start = w_idx * res_beats
        b_dur = min(res_beats, max(1e-6, total_beats - b_start))
        if (
            block_specs
            and abs((block_specs[-1][0] + block_specs[-1][1]) - b_start) <= 1e-6
            and block_specs[-1][2].root_pc == chord_obj.root_pc
            and block_specs[-1][2].quality == chord_obj.quality
            and block_specs[-1][2].bass_pc == chord_obj.bass_pc
        ):
            prev_s, prev_d, prev_c = block_specs[-1]
            block_specs[-1] = (prev_s, prev_d + b_dur, prev_c)
        else:
            block_specs.append((b_start, b_dur, chord_obj))
    return build_chord_lane(block_specs)
