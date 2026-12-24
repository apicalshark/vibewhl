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
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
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


def _phase_align_hit(
    dry_mono: np.ndarray,
    hit_mono: np.ndarray,
    center_idx: int,
    max_shift: int = 64,
) -> tuple[int, float]:
    """Return ``(sample_shift, polarity)`` maximizing correlation between dry and replacement transient."""
    n_dry = dry_mono.shape[0]
    win = min(512, hit_mono.shape[0], n_dry - max(0, center_idx))
    if win < 32:
        return 0, 1.0
    ref = dry_mono[max(0, center_idx) : max(0, center_idx) + win].astype(np.float64)
    cand = hit_mono[:win].astype(np.float64)
    ref_norm = float(np.linalg.norm(ref))
    cand_norm = float(np.linalg.norm(cand))
    if ref_norm < 1e-7 or cand_norm < 1e-7:
        return 0, 1.0
    best_shift = 0
    best_corr = float(np.dot(ref, cand)) / (ref_norm * cand_norm)
    best_pol = 1.0 if best_corr >= 0.0 else -1.0
    best_abs = abs(best_corr)
    step = max(1, max_shift // 16)
    for shift in range(-max_shift, max_shift + 1, step):
        s0 = center_idx + shift
        if s0 < 0 or s0 + win > n_dry:
            continue
        seg = dry_mono[s0 : s0 + win].astype(np.float64)
        denom = float(np.linalg.norm(seg)) * cand_norm
        if denom < 1e-9:
            continue
        c = float(np.dot(seg, cand)) / denom
        if abs(c) > best_abs:
            best_abs = abs(c)
            best_shift = shift
            best_pol = 1.0 if c >= 0.0 else -1.0
    return best_shift, best_pol


def replace_drums(
    buf: AudioBuffer,
    replacement: Any,
    *,
    bpm: float = 120.0,
    timeline: Timeline | None = None,
    dry_wet: float = 1.0,
    phase_align: bool = False,
    classes: Sequence[DrumClass] | None = None,
    threshold_db: float = -28.0,
    min_gap_ms: float = 45.0,
    sensitivity: float = 0.5,
    velocity_curve: float = 1.0,
    note_duration_beats: float = 0.25,
) -> DrumReplaceResult:
    """Analyze drum transients in ``buf``, trigger ``replacement`` hits, and blend dry/wet.

    When ``timeline`` is provided, transient timestamps are mapped onto the
    variable tempo map via ``timeline.seconds_to_beats``. When ``phase_align=True``
    (recommended when blending/doubling with ``0 < dry_wet < 1``), replacement
    one-shots are micro-aligned in sample offset and polarity to avoid phase
    cancellation against the dry drum hit.
    """
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"buf must be an AudioBuffer, got {type(buf).__name__}.",
            parameter="buf",
            expected_type="AudioBuffer",
            hint="Pass an AudioBuffer instance to replace_drums().",
        )
    if not isinstance(replacement, Mapping) and not (
        hasattr(replacement, "render")
        and callable(getattr(replacement, "render", None))
    ):
        raise TypeValidationError(
            "replacement must be an InstrumentProtocol (with .render) or a Mapping of drum samples.",
            parameter="replacement",
            expected_type="InstrumentProtocol | Mapping",
            hint="Pass a DrumKit/DrumSynth/Instrument or a dict mapping drum classes/MIDI notes to AudioBuffers.",
        )
    if timeline is None:
        validate_finite_float("bpm", bpm, strictly_positive=True)
    dry_wet_val = validate_finite_float(
        "dry_wet", dry_wet, min_value=0.0, max_value=1.0
    )
    validate_finite_float("threshold_db", threshold_db)
    validate_finite_float("min_gap_ms", min_gap_ms, min_value=0.0)
    validate_finite_float("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
    curve_val = validate_finite_float(
        "velocity_curve", velocity_curve, strictly_positive=True
    )
    dur_beats_val = validate_finite_float(
        "note_duration_beats", note_duration_beats, strictly_positive=True
    )
    if classes is not None:
        if isinstance(classes, (str, bytes)):
            raise TypeValidationError(
                f"classes must be a sequence of drum class names, got {type(classes).__name__}.",
                parameter="classes",
                expected_type="Sequence[str]",
                hint=f"Pass a list/tuple of drum classes from {sorted(DRUM_CLASS_MIDI_NOTES)}.",
            )
        unknown_classes = [c for c in classes if c not in DRUM_CLASS_MIDI_NOTES]
        if unknown_classes:
            raise ParameterValidationError(
                f"Unknown drum class(es): {unknown_classes}. Allowed: {sorted(DRUM_CLASS_MIDI_NOTES)}.",
                parameter="classes",
                value=list(classes),
                hint=f"Choose drum classes from {sorted(DRUM_CLASS_MIDI_NOTES)}.",
            )

    sr = int(buf.sample_rate)
    n_samples = int(buf.num_samples)
    dry_arr = _ensure_stereo_len(buf, n_samples, sr)
    eff_bpm = float(timeline.bpm) if timeline is not None else float(bpm)
    analysis = analyze_drum_transients(
        buf,
        bpm=eff_bpm,
        threshold_db=threshold_db,
        min_gap_ms=min_gap_ms,
        sensitivity=sensitivity,
    )

    allowed = set(classes) if classes is not None else None
    curve = max(0.1, curve_val)
    notes: list[NoteEvent] = []
    filtered_hits = []
    for hit in analysis.hits:
        if allowed is not None and hit.drum_class not in allowed:
            continue
        scaled_vel = int(
            np.clip(round(127.0 * ((hit.velocity / 127.0) ** curve)), 1, 127)
        )
        hit_beat = (
            float(timeline.seconds_to_beats(hit.time_sec))
            if timeline is not None
            else hit.beat
        )
        notes.append(
            NoteEvent(
                pitch=hit.midi_note,
                start_beat=round(hit_beat, 6),
                duration_beats=max(0.05, dur_beats_val),
                velocity=scaled_vel,
            )
        )
        filtered_hits.append((hit, scaled_vel))

    pat = Pattern(name="replaced_drums", notes=notes)
    wet_arr = np.zeros((2, n_samples), dtype=np.float32)

    if filtered_hits:
        if isinstance(replacement, Mapping):
            dry_mono = 0.5 * (dry_arr[0] + dry_arr[1])
            for hit, vel in filtered_hits:
                sample = replacement.get(hit.drum_class)
                if sample is None:
                    sample = replacement.get(hit.midi_note)
                if sample is None:
                    sample = replacement.get(DRUM_CLASS_MIDI_NOTES[hit.drum_class])
                if sample is None:
                    continue
                s_data = _to_stereo_array(sample, sr)
                shift, pol = (0, 1.0)
                if phase_align:
                    hit_mono = 0.5 * (s_data[0] + s_data[1])
                    shift, pol = _phase_align_hit(dry_mono, hit_mono, hit.sample_index)
                s0 = max(0, hit.sample_index + shift)
                s1 = min(n_samples, s0 + s_data.shape[1])
                ln = s1 - s0
                if ln > 0:
                    wet_arr[:, s0:s1] += s_data[:, :ln] * (pol * vel / 127.0)
        elif hasattr(replacement, "render"):
            tl = timeline if timeline is not None else Timeline(bpm=analysis.bpm)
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
            if phase_align and n_samples > 64:
                dry_mono = 0.5 * (dry_arr[0] + dry_arr[1])
                wet_mono = 0.5 * (wet_arr[0] + wet_arr[1])
                if float(np.dot(dry_mono, wet_mono)) < 0.0:
                    wet_arr = -wet_arr
        else:
            raise TypeValidationError(
                "replacement must be an InstrumentProtocol (with .render) or a Mapping of drum samples."
            )

    mix = float(np.clip(dry_wet_val, 0.0, 1.0))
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
    phase_align: bool = False,
    bus: str | None = None,
    **kwargs: Any,
) -> DrumReplaceResult:
    """Run drum replacement on ``audio`` aligned to ``session.timeline`` and add the result as a track."""
    tl = getattr(session, "timeline", None)
    bpm = float(getattr(session, "bpm", 120.0))
    res = replace_drums(
        audio,
        replacement,
        bpm=bpm,
        timeline=tl,
        dry_wet=dry_wet,
        phase_align=phase_align,
        **kwargs,
    )
    session.add_track(track_name, audio=res.audio, bus=bus or "master")
    return res
