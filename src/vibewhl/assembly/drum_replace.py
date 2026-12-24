"""Assembly-layer drum replacement and Session stem-separation helpers (ADR 0010).

Pairs ``vibewhl.core.stems`` (Layer 1) with ``DrumKit`` / ``InstrumentProtocol``
(Layer 2) and ``Session`` (Layer 3).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.stems import (
    DRUM_CLASS_MIDI_NOTES,
    DrumClass,
    DrumTransientAnalysis,
    StemMode,
    StemSeparationBackend,
    StemSeparationResult,
    analyze_drum_transients,
    separate_stems,
)
from vibewhl.core.timeline import NoteEvent, Timeline


@dataclass(frozen=True)
class DrumReplaceResult:
    """Result of transient-triggered drum replacement."""

    audio: AudioBuffer
    replaced_only: AudioBuffer
    dry: AudioBuffer
    analysis: DrumTransientAnalysis
    pattern: Pattern


def _resample_stereo_if_needed(
    arr: np.ndarray, src_sr: int, target_sr: int
) -> np.ndarray:
    """Resample ``(2, N)`` float32 audio when ``src_sr != target_sr`` via soxr VHQ."""
    if src_sr <= 0 or target_sr <= 0 or src_sr == target_sr or arr.shape[1] == 0:
        return arr
    import soxr

    resampled = soxr.resample(
        np.ascontiguousarray(arr.T, dtype=np.float32),
        float(src_sr),
        float(target_sr),
        quality="VHQ",
    )
    return np.ascontiguousarray(resampled.T, dtype=np.float32)


def _to_stereo_array(buf: AudioBuffer, target_sr: int) -> np.ndarray:
    """Convert an AudioBuffer to channels-first ``(2, M)`` float32 at ``target_sr``."""
    arr = np.asarray(buf.data, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 2:
        pass
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[1] == 2:
        arr = arr.T.copy()
    else:
        arr = arr[:2, :]
    buf_sr = int(getattr(buf, "sample_rate", target_sr) or target_sr)
    return _resample_stereo_if_needed(arr, buf_sr, target_sr)


def _ensure_stereo_len(buf: AudioBuffer, n_samples: int, sr: int) -> np.ndarray:
    """Return channels-first ``(2, n_samples)`` float32 array resampled to ``sr``."""
    arr = _to_stereo_array(buf, sr)
    out = np.zeros((2, n_samples), dtype=np.float32)
    ln = min(n_samples, arr.shape[1])
    if ln > 0:
        out[:, :ln] = arr[:, :ln]
    return out


def replace_drums(
    buf: AudioBuffer,
    replacement: Any,
    *,
    bpm: float = 120.0,
    dry_wet: float = 1.0,
    classes: Sequence[DrumClass] | None = None,
    threshold_db: float = -28.0,
    min_gap_ms: float = 45.0,
    sensitivity: float = 0.5,
    velocity_curve: float = 1.0,
    note_duration_beats: float = 0.25,
) -> DrumReplaceResult:
    """Analyze drum transients in ``buf``, trigger ``replacement`` hits, and blend dry/wet.

    ``replacement`` may be:
    - Any instrument conforming to ``InstrumentProtocol`` (e.g. ``DrumKit``, ``DrumSynth``), or
    - A mapping of ``DrumClass`` (``'kick'``, ``'snare'``, ``'hat'``, ``'perc'``) or MIDI note
      int to an ``AudioBuffer`` one-shot sample.
    """
    sr = int(buf.sample_rate)
    n_samples = int(buf.num_samples)
    dry_arr = _ensure_stereo_len(buf, n_samples, sr)
    analysis = analyze_drum_transients(
        buf,
        bpm=bpm,
        threshold_db=threshold_db,
        min_gap_ms=min_gap_ms,
        sensitivity=sensitivity,
    )

    allowed = set(classes) if classes is not None else None
    curve = max(0.1, float(velocity_curve))
    notes: list[NoteEvent] = []
    filtered_hits = []
    for hit in analysis.hits:
        if allowed is not None and hit.drum_class not in allowed:
            continue
        scaled_vel = int(
            np.clip(round(127.0 * ((hit.velocity / 127.0) ** curve)), 1, 127)
        )
        notes.append(
            NoteEvent(
                pitch=hit.midi_note,
                start_beat=hit.beat,
                duration_beats=max(0.05, float(note_duration_beats)),
                velocity=scaled_vel,
            )
        )
        filtered_hits.append((hit, scaled_vel))

    pat = Pattern(name="replaced_drums", notes=notes)
    wet_arr = np.zeros((2, n_samples), dtype=np.float32)

    if filtered_hits:
        if isinstance(replacement, Mapping):
            for hit, vel in filtered_hits:
                sample = replacement.get(hit.drum_class)
                if sample is None:
                    sample = replacement.get(hit.midi_note)
                if sample is None:
                    sample = replacement.get(DRUM_CLASS_MIDI_NOTES[hit.drum_class])
                if sample is None:
                    continue
                s_data = _to_stereo_array(sample, sr)
                s0 = hit.sample_index
                s1 = min(n_samples, s0 + s_data.shape[1])
                ln = s1 - s0
                if ln > 0:
                    wet_arr[:, s0:s1] += s_data[:, :ln] * (vel / 127.0)
        elif hasattr(replacement, "render"):
            tl = Timeline(bpm=analysis.bpm)
            dur_sec = max(
                analysis.duration_sec, (n_samples / float(sr)) if sr > 0 else 0.1
            )
            dur_beats = max(0.25, float(tl.seconds_to_beats(dur_sec)))
            rendered = replacement.render(
                notes,
                timeline=tl,
                duration_beats=dur_beats,
            )
            wet_arr = _ensure_stereo_len(rendered, n_samples, sr)
        else:
            raise TypeError(
                "replacement must be an InstrumentProtocol (with .render) or a Mapping of drum samples."
            )

    mix = float(np.clip(dry_wet, 0.0, 1.0))
    blended = (1.0 - mix) * dry_arr + mix * wet_arr
    return DrumReplaceResult(
        audio=AudioBuffer(blended, sr),
        replaced_only=AudioBuffer(wet_arr, sr),
        dry=AudioBuffer(dry_arr, sr),
        analysis=analysis,
        pattern=pat,
    )


def separate_session_stems(
    session: Any,
    audio: AudioBuffer,
    *,
    mode: StemMode = "4stem",
    backend: str | StemSeparationBackend = "dsp",
    prefix: str = "stem",
    bus: str | None = None,
    **kwargs: Any,
) -> StemSeparationResult:
    """Separate ``audio`` into stems and add each stem as an audio track on ``session``."""
    res = separate_stems(audio, mode=mode, backend=backend, **kwargs)
    for stem_name, stem_buf in res.stems.items():
        track_name = f"{prefix}_{stem_name}" if prefix else stem_name
        session.add_track(track_name, audio=stem_buf, bus=bus or "master")
    return res


def replace_session_drums(
    session: Any,
    audio: AudioBuffer,
    replacement: Any,
    *,
    track_name: str = "drums_replaced",
    dry_wet: float = 1.0,
    bus: str | None = None,
    **kwargs: Any,
) -> DrumReplaceResult:
    """Run drum replacement on ``audio`` at ``session.bpm`` and add the result as a track."""
    bpm = float(getattr(session, "bpm", 120.0))
    res = replace_drums(audio, replacement, bpm=bpm, dry_wet=dry_wet, **kwargs)
    session.add_track(track_name, audio=res.audio, bus=bus or "master")
    return res
