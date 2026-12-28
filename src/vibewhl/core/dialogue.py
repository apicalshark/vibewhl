"""Synchronized multitrack ripple pause tightening for dialogue and podcast editing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import Timeline


@dataclass(frozen=True)
class PauseEdit:
    """Single shared-silence interval shortened across all dialogue tracks."""

    original_start_sec: float
    original_end_sec: float
    removed_start_sec: float
    removed_end_sec: float
    removed_sec: float


@dataclass
class TightenPausesResult:
    """Output of :func:`tighten_multitrack_pauses`."""

    tracks: dict[str, AudioBuffer]
    clips: dict[str, list[AudioClip]] = field(default_factory=dict)
    pauses_tightened: list[PauseEdit] = field(default_factory=list)
    total_removed_sec: float = 0.0
    original_duration_sec: float = 0.0
    new_duration_sec: float = 0.0


def _splice_with_crossfade(
    data: np.ndarray,
    keep_spans: list[tuple[int, int]],
    crossfade_samples: int,
) -> np.ndarray:
    """Concatenate kept sample spans with smooth raised-cosine crossfades."""
    if not keep_spans:
        return np.zeros((2, 0), dtype=np.float32)
    segments = [
        data[:, s:e].astype(np.float32, copy=True) for s, e in keep_spans if e > s
    ]
    if not segments:
        return np.zeros((2, 0), dtype=np.float32)
    if len(segments) == 1:
        return segments[0]

    out = segments[0]
    for seg in segments[1:]:
        xf = min(crossfade_samples, out.shape[1] // 2, seg.shape[1] // 2)
        if xf <= 0:
            out = np.concatenate([out, seg], axis=1)
        else:
            t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
            fade_out = np.cos(t)[np.newaxis, :]
            fade_in = np.sin(t)[np.newaxis, :]
            blended = out[:, -xf:] * fade_out + seg[:, :xf] * fade_in
            out = np.concatenate([out[:, :-xf], blended, seg[:, xf:]], axis=1)
    return out.astype(np.float32)


def _render_clip_track_to_buffer(
    clips: Sequence[AudioClip],
    timeline: Timeline,
) -> AudioBuffer:
    if not clips:
        return AudioBuffer.silence(0)
    rendered: list[tuple[int, AudioBuffer]] = []
    max_end = 0
    for clip in clips:
        start_samp = max(0, timeline.beats_to_samples(float(clip.start_beat)))
        seg = clip.render_segment(timeline)
        end_samp = start_samp + seg.num_samples
        max_end = max(max_end, end_samp)
        rendered.append((start_samp, seg))
    out = np.zeros((2, max_end), dtype=np.float32)
    for start_samp, seg in rendered:
        if seg.num_samples > 0:
            out[:, start_samp : start_samp + seg.num_samples] += seg.data
    return AudioBuffer(out)


def _ripple_shift_clips(
    clips: Sequence[AudioClip],
    edits: Sequence[PauseEdit],
    timeline: Timeline,
) -> list[AudioClip]:
    """Ripple-shift clips in lockstep with removed shared-pause intervals."""
    if not clips or not edits:
        return list(clips)
    shifted: list[AudioClip] = []
    for clip in clips:
        clip_start_sec = float(timeline.beats_to_seconds(float(clip.start_beat)))
        cumulative_removed = 0.0
        for ed in edits:
            if ed.removed_end_sec <= clip_start_sec:
                cumulative_removed += ed.removed_sec
            elif ed.removed_start_sec < clip_start_sec < ed.removed_end_sec:
                cumulative_removed += clip_start_sec - ed.removed_start_sec
        new_start_sec = max(0.0, clip_start_sec - cumulative_removed)
        new_start_beat = float(timeline.seconds_to_beats(new_start_sec))
        shifted.append(
            AudioClip(
                source=clip.source,
                start_beat=new_start_beat,
                trim_start_sec=clip.trim_start_sec,
                trim_end_sec=clip.trim_end_sec,
                length_beats=clip.length_beats,
                loop=clip.loop,
                gain_db=clip.gain_db,
                pan=clip.pan,
                phase_invert=clip.phase_invert,
                fade_in_ms=clip.fade_in_ms,
                fade_out_ms=clip.fade_out_ms,
                fx=clip.fx,
                fx_tail_sec=clip.fx_tail_sec,
                gain_envelope=clip.gain_envelope,
                pan_envelope=clip.pan_envelope,
            )
        )
    return shifted


def tighten_multitrack_pauses(
    tracks: Mapping[str, AudioBuffer | Sequence[AudioClip]],
    *,
    threshold_db: float = -42.0,
    max_gap_ms: float = 400.0,
    min_pause_ms: float | None = None,
    crossfade_ms: float = 15.0,
    keep_edges: bool = True,
    timeline: Timeline | None = None,
) -> TightenPausesResult:
    """Detect shared pauses across multiple tracks and ripple-tighten them in sync.

    A pause is only tightened where **all** tracks are simultaneously below
    ``threshold_db`` for longer than ``max_gap_ms`` (or ``min_pause_ms``). The excess
    duration is removed from the middle of each shared pause and all subsequent audio
    (and optional clips) shifts earlier by the exact same offset across every track,
    preserving sample-accurate speaker alignment.
    """
    if not isinstance(tracks, Mapping) or not tracks:
        raise ParameterValidationError(
            "tracks must be a non-empty mapping of track name to AudioBuffer or Sequence[AudioClip].",
            parameter="tracks",
        )
    thresh_db = validate_finite_float(
        "threshold_db", threshold_db, min_value=-100.0, max_value=0.0
    )
    max_gap = validate_finite_float(
        "max_gap_ms", max_gap_ms, min_value=0.0, max_value=30000.0
    )
    min_pause = (
        max_gap
        if min_pause_ms is None
        else validate_finite_float(
            "min_pause_ms", min_pause_ms, min_value=max_gap, max_value=60000.0
        )
    )
    xf_ms = validate_finite_float(
        "crossfade_ms", crossfade_ms, min_value=0.0, max_value=500.0
    )

    tl = timeline or Timeline()
    buffers: dict[str, AudioBuffer] = {}
    clip_tracks: dict[str, list[AudioClip]] = {}
    for name, value in tracks.items():
        if isinstance(value, AudioBuffer):
            buffers[name] = validate_audio_buffer(value, parameter=f"tracks[{name!r}]")
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            clip_list = list(value)
            for idx, item in enumerate(clip_list):
                if not isinstance(item, AudioClip):
                    raise TypeValidationError(
                        f"tracks[{name!r}][{idx}] must be AudioClip, got {type(item).__name__}"
                    )
            clip_tracks[name] = clip_list
            buffers[name] = _render_clip_track_to_buffer(clip_list, tl)
        else:
            raise TypeValidationError(
                f"tracks[{name!r}] must be AudioBuffer or Sequence[AudioClip], got {type(value).__name__}"
            )

    max_len = max(b.num_samples for b in buffers.values())
    orig_dur = max_len / float(SAMPLE_RATE)
    if max_len == 0:
        return TightenPausesResult(
            tracks={k: AudioBuffer.silence(0) for k in buffers},
            clips=clip_tracks,
            pauses_tightened=[],
            total_removed_sec=0.0,
            original_duration_sec=0.0,
            new_duration_sec=0.0,
        )

    # Pad all tracks to common length and compute combined max-RMS envelope (5 ms frames)
    frame_len = max(64, round(0.005 * SAMPLE_RATE))
    n_frames = (max_len + frame_len - 1) // frame_len
    padded_arrays: dict[str, np.ndarray] = {}
    combined_rms = np.zeros(n_frames, dtype=np.float64)

    for name, buf in buffers.items():
        if buf.num_samples == max_len:
            arr = buf.data.astype(np.float32, copy=False)
        else:
            arr = np.zeros((2, max_len), dtype=np.float32)
            arr[:, : buf.num_samples] = buf.data
        padded_arrays[name] = arr
        mono_sq = 0.5 * (
            arr[0].astype(np.float64) ** 2 + arr[1].astype(np.float64) ** 2
        )
        if n_frames * frame_len > max_len:
            mono_sq = np.pad(
                mono_sq, (0, n_frames * frame_len - max_len), mode="constant"
            )
        rms_f = np.sqrt(mono_sq.reshape(n_frames, frame_len).mean(axis=1))
        np.maximum(combined_rms, rms_f, out=combined_rms)

    thresh_lin = 10.0 ** (thresh_db / 20.0)
    is_silent = combined_rms < thresh_lin

    # Extract contiguous shared-silence intervals
    max_gap_samps = round((max_gap / 1000.0) * SAMPLE_RATE)
    min_pause_samps = round((min_pause / 1000.0) * SAMPLE_RATE)
    xf_samps = round((xf_ms / 1000.0) * SAMPLE_RATE)

    removed_spans: list[tuple[int, int]] = []
    edits: list[PauseEdit] = []
    i = 0
    while i < n_frames:
        if not is_silent[i]:
            i += 1
            continue
        j = i
        while j < n_frames and is_silent[j]:
            j += 1
        start_samp = i * frame_len
        end_samp = min(max_len, j * frame_len)
        span_len = end_samp - start_samp
        is_leading_or_trailing = start_samp == 0 or end_samp >= max_len
        if span_len > min_pause_samps and (
            not keep_edges or not is_leading_or_trailing
        ):
            excess = span_len - max_gap_samps
            if excess > 0:
                # Remove from the middle of the pause so speech tails/onsets remain intact
                keep_before = max_gap_samps // 2
                rem_start = start_samp + keep_before
                rem_end = rem_start + excess
                removed_spans.append((rem_start, rem_end))
                edits.append(
                    PauseEdit(
                        original_start_sec=round(start_samp / float(SAMPLE_RATE), 6),
                        original_end_sec=round(end_samp / float(SAMPLE_RATE), 6),
                        removed_start_sec=round(rem_start / float(SAMPLE_RATE), 6),
                        removed_end_sec=round(rem_end / float(SAMPLE_RATE), 6),
                        removed_sec=round(excess / float(SAMPLE_RATE), 6),
                    )
                )
        i = j

    if not removed_spans:
        return TightenPausesResult(
            tracks={k: AudioBuffer(v.copy()) for k, v in padded_arrays.items()},
            clips=clip_tracks,
            pauses_tightened=[],
            total_removed_sec=0.0,
            original_duration_sec=round(orig_dur, 6),
            new_duration_sec=round(orig_dur, 6),
        )

    # Build kept sample spans (complement of removed_spans)
    keep_spans: list[tuple[int, int]] = []
    cursor = 0
    for r_start, r_end in removed_spans:
        if r_start > cursor:
            keep_spans.append((cursor, r_start))
        cursor = r_end
    if cursor < max_len:
        keep_spans.append((cursor, max_len))

    out_tracks: dict[str, AudioBuffer] = {}
    for name, arr in padded_arrays.items():
        spliced = _splice_with_crossfade(arr, keep_spans, xf_samps)
        out_tracks[name] = AudioBuffer(spliced)

    out_clips = {
        name: _ripple_shift_clips(clist, edits, tl)
        for name, clist in clip_tracks.items()
    }
    new_len = next(iter(out_tracks.values())).num_samples
    new_dur = new_len / float(SAMPLE_RATE)
    total_removed = max(0.0, orig_dur - new_dur)
    return TightenPausesResult(
        tracks=out_tracks,
        clips=out_clips,
        pauses_tightened=edits,
        total_removed_sec=round(total_removed, 6),
        original_duration_sec=round(orig_dur, 6),
        new_duration_sec=round(new_dur, 6),
    )


__all__ = [
    "PauseEdit",
    "TightenPausesResult",
    "tighten_multitrack_pauses",
]
