"""Synchronized multitrack ripple pause tightening for dialogue and podcast editing."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import Timeline


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


@dataclass(frozen=True)
class PauseEdit:
    """Single shared-silence interval shortened across all dialogue tracks."""

    original_start_sec: float
    original_end_sec: float
    removed_start_sec: float
    removed_end_sec: float
    removed_sec: float
    crossfade_overlap_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "original_start_sec": self.original_start_sec,
                "original_end_sec": self.original_end_sec,
                "removed_start_sec": self.removed_start_sec,
                "removed_end_sec": self.removed_end_sec,
                "removed_sec": self.removed_sec,
                "crossfade_overlap_sec": self.crossfade_overlap_sec,
            }
        )

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


@dataclass
class TightenPausesResult:
    """Output of :func:`tighten_multitrack_pauses`."""

    tracks: dict[str, AudioBuffer]
    clips: dict[str, list[AudioClip]] = field(default_factory=dict)
    pauses_tightened: list[PauseEdit] = field(default_factory=list)
    total_removed_sec: float = 0.0
    original_duration_sec: float = 0.0
    new_duration_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "tracks": {
                    name: {
                        "num_samples": buf.num_samples,
                        "sample_rate": buf.sample_rate,
                        "duration_seconds": buf.duration_seconds,
                    }
                    for name, buf in self.tracks.items()
                },
                "clips": {
                    name: [
                        {
                            "start_beat": float(clip.start_beat),
                            "length_beats": clip.length_beats,
                        }
                        for clip in clist
                    ]
                    for name, clist in self.clips.items()
                },
                "pauses_tightened": [ed.to_dict() for ed in self.pauses_tightened],
                "total_removed_sec": self.total_removed_sec,
                "original_duration_sec": self.original_duration_sec,
                "new_duration_sec": self.new_duration_sec,
            }
        )

    def to_json(self, *, compact: bool = False) -> str:
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


def _compute_splice_crossfades(
    keep_spans: list[tuple[int, int]],
    crossfade_samples: int,
) -> tuple[list[tuple[int, int]], list[int], int]:
    """Filter valid spans and compute exact per-junction crossfade lengths and total output samples."""
    valid_spans = [(s, e) for s, e in keep_spans if e > s]
    if not valid_spans:
        return [], [], 0
    if len(valid_spans) == 1:
        s0, e0 = valid_spans[0]
        return valid_spans, [], e0 - s0

    xf_list: list[int] = []
    cur_len = valid_spans[0][1] - valid_spans[0][0]
    for s, e in valid_spans[1:]:
        seg_len = e - s
        xf = min(crossfade_samples, cur_len // 2, seg_len // 2)
        xf = max(0, xf)
        xf_list.append(xf)
        cur_len += seg_len - xf
    return valid_spans, xf_list, cur_len


def _splice_with_crossfade(
    data: np.ndarray,
    keep_spans: list[tuple[int, int]],
    crossfade_samples: int,
) -> np.ndarray:
    """Concatenate kept sample spans with smooth raised-cosine crossfades in O(n) time."""
    valid_spans, xf_list, total_out = _compute_splice_crossfades(
        keep_spans, crossfade_samples
    )
    if not valid_spans or total_out <= 0:
        return np.zeros((2, 0), dtype=np.float32)

    src = data.astype(np.float32, copy=False)
    if len(valid_spans) == 1:
        s0, e0 = valid_spans[0]
        return np.ascontiguousarray(src[:, s0:e0], dtype=np.float32)

    out = np.empty((2, total_out), dtype=np.float32)
    s0, e0 = valid_spans[0]
    write_pos = e0 - s0
    out[:, :write_pos] = src[:, s0:e0]

    fade_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for (s, e), xf in zip(valid_spans[1:], xf_list, strict=True):
        seg_len = e - s
        if xf > 0:
            curves = fade_cache.get(xf)
            if curves is None:
                t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
                curves = (np.cos(t)[np.newaxis, :], np.sin(t)[np.newaxis, :])
                fade_cache[xf] = curves
            fade_out, fade_in = curves
            out[:, write_pos - xf : write_pos] *= fade_out
            out[:, write_pos - xf : write_pos] += src[:, s : s + xf] * fade_in
            rem = seg_len - xf
            if rem > 0:
                out[:, write_pos : write_pos + rem] = src[:, s + xf : e]
                write_pos += rem
        else:
            out[:, write_pos : write_pos + seg_len] = src[:, s:e]
            write_pos += seg_len

    return out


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
    """Ripple-shift clips in lockstep with removed shared-pause intervals and crossfade overlaps."""
    if not clips or not edits:
        return list(clips)
    shifted: list[AudioClip] = []
    for clip in clips:
        clip_start_sec = float(timeline.beats_to_seconds(float(clip.start_beat)))
        cumulative_removed = 0.0
        for ed in edits:
            if ed.removed_end_sec <= clip_start_sec:
                cumulative_removed += ed.removed_sec + ed.crossfade_overlap_sec
            elif ed.removed_start_sec < clip_start_sec < ed.removed_end_sec:
                cumulative_removed += clip_start_sec - ed.removed_start_sec
        new_start_sec = max(0.0, clip_start_sec - cumulative_removed)
        new_start_beat = float(timeline.seconds_to_beats(new_start_sec))
        shifted.append(dataclasses.replace(clip, start_beat=new_start_beat))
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
    if timeline is not None and not isinstance(timeline, Timeline):
        raise TypeValidationError(
            f"timeline must be a Timeline or None, got {type(timeline).__name__}",
            parameter="timeline",
            expected_type="Timeline",
            actual_type=type(timeline).__name__,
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
        if not isinstance(name, str) or not name.strip():
            raise ParameterValidationError(
                f"Track key must be a non-empty string, got {name!r}.",
                parameter="tracks",
                value=name,
            )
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
    raw_edit_meta: list[tuple[int, int, int, int, int]] = []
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
                raw_edit_meta.append((start_samp, end_samp, rem_start, rem_end, excess))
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

    # Build kept sample spans (complement of removed_spans) and map each edit to its junction crossfade
    keep_spans: list[tuple[int, int]] = []
    edit_junction_indices: list[int | None] = []
    cursor = 0
    for r_start, r_end in removed_spans:
        had_before = r_start > cursor
        if had_before:
            keep_spans.append((cursor, r_start))
        if had_before and r_end < max_len:
            edit_junction_indices.append(len(keep_spans) - 1)
        else:
            edit_junction_indices.append(None)
        cursor = r_end
    if cursor < max_len:
        keep_spans.append((cursor, max_len))

    _, xf_list, _ = _compute_splice_crossfades(keep_spans, xf_samps)
    edits: list[PauseEdit] = []
    for (start_samp, end_samp, rem_start, rem_end, excess), j_idx in zip(
        raw_edit_meta, edit_junction_indices, strict=True
    ):
        overlap_samps = (
            xf_list[j_idx] if (j_idx is not None and j_idx < len(xf_list)) else 0
        )
        edits.append(
            PauseEdit(
                original_start_sec=round(start_samp / float(SAMPLE_RATE), 6),
                original_end_sec=round(end_samp / float(SAMPLE_RATE), 6),
                removed_start_sec=round(rem_start / float(SAMPLE_RATE), 6),
                removed_end_sec=round(rem_end / float(SAMPLE_RATE), 6),
                removed_sec=round(excess / float(SAMPLE_RATE), 6),
                crossfade_overlap_sec=round(overlap_samps / float(SAMPLE_RATE), 6),
            )
        )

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
