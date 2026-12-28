"""Guide-to-target audio timing and pitch alignment (Sakoe-Chiba banded DTW).

Clean-room Layer 1 (``vibewhl.core``) alignment engine for vocal doubles,
backing stacks, and multi-take alignment. Uses pure NumPy/SciPy feature
extraction + Sakoe-Chiba banded Dynamic Time Warping constrained by
``max_shift_ms`` to emit strictly monotonic :class:`~vibewhl.core.warp.WarpMarker`
sequences, and optionally transfers F0 pitch contours from a guide to a target
via :class:`~vibewhl.core.pitch_map.AudioPitchMap`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal as sp_signal

from vibewhl.core.buffer import AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.pitch_map import AudioPitchMap, PitchNote
from vibewhl.core.playlist import AudioClip, _seconds_to_beats
from vibewhl.core.timeline import Timeline
from vibewhl.core.warp import WarpMarker


@dataclass(frozen=True)
class AlignmentReport:
    """Diagnostic summary returned by guide-to-target alignment helpers."""

    warp_markers: tuple[WarpMarker, ...]
    mean_shift_ms: float
    max_shift_ms_applied: float
    dtw_cost: float
    pitch_shift_semitones_mean: float = 0.0
    pitch_notes_aligned: int = 0
    timing_tightness: float = 1.0
    pitch_tightness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize alignment diagnostics to a JSON-safe dictionary."""
        return {
            "num_warp_markers": len(self.warp_markers),
            "warp_markers": [m.to_dict() for m in self.warp_markers],
            "mean_shift_ms": round(float(self.mean_shift_ms), 4),
            "max_shift_ms_applied": round(float(self.max_shift_ms_applied), 4),
            "dtw_cost": round(float(self.dtw_cost), 6),
            "pitch_shift_semitones_mean": round(
                float(self.pitch_shift_semitones_mean), 4
            ),
            "pitch_notes_aligned": int(self.pitch_notes_aligned),
            "timing_tightness": round(float(self.timing_tightness), 4),
            "pitch_tightness": round(float(self.pitch_tightness), 4),
        }


def _extract_alignment_features(
    buf: AudioBuffer,
    *,
    hop_samples: int,
    win_samples: int,
) -> np.ndarray:
    """Extract normalized multi-band log-magnitude + onset-flux features ``(T, F)``."""
    sr = int(buf.sample_rate)
    mono = 0.5 * (
        buf.data[0].astype(np.float64, copy=False)
        + buf.data[1].astype(np.float64, copy=False)
    )
    n = mono.shape[0]
    if n < win_samples:
        padded = np.zeros(win_samples, dtype=np.float64)
        padded[:n] = mono
        mono = padded

    noverlap = max(0, win_samples - hop_samples)
    freqs, _, zxx = sp_signal.stft(
        mono,
        fs=float(sr),
        window="hann",
        nperseg=win_samples,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx)
    if mag.shape[1] == 0:
        return np.zeros((1, 8), dtype=np.float64)

    # 6 log-spaced frequency bands covering vocal/instrument fundamentals + formants
    band_edges = np.array([60.0, 180.0, 450.0, 1000.0, 2200.0, 4800.0, 12000.0])
    n_frames = mag.shape[1]
    feats = np.zeros((n_frames, 8), dtype=np.float64)
    for b in range(6):
        mask = (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
        if np.any(mask):
            band_energy = np.mean(mag[mask, :], axis=0)
            feats[:, b] = np.log1p(100.0 * band_energy)

    # Overall log-RMS energy
    rms = np.sqrt(np.mean(mag * mag, axis=0) + 1e-12)
    feats[:, 6] = np.log1p(100.0 * rms)

    # Positive spectral flux (onset envelope)
    log_mag = np.log1p(50.0 * mag)
    diff = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])
    feats[:, 7] = np.mean(np.maximum(diff, 0.0), axis=0)

    # Per-feature z-score standardization (safe on silent features)
    mean = np.mean(feats, axis=0, keepdims=True)
    std = np.std(feats, axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    return (feats - mean) / std


def _sakoe_chiba_banded_dtw_kernel(
    feat_guide: np.ndarray,
    feat_target: np.ndarray,
    centers: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, float]:
    """O(R) rolling-row Sakoe-Chiba banded DTW kernel with compact int8 backpointers."""
    n_g = feat_guide.shape[0]
    n_t = feat_target.shape[0]
    n_f = feat_guide.shape[1]
    width = 2 * radius + 1
    inf = np.inf

    prev_cost = np.full(width, inf, dtype=np.float64)
    curr_cost = np.full(width, inf, dtype=np.float64)
    ptr = np.full((n_t, width), -1, dtype=np.int8)

    prev_base = 0
    for i in range(n_t):
        for w in range(width):
            curr_cost[w] = inf
        center_j = int(centers[i])
        base_i = center_j - radius
        j_lo = max(base_i, 0)
        j_hi = center_j + radius
        if j_hi >= n_g:
            j_hi = n_g - 1

        for j in range(j_lo, j_hi + 1):
            col = j - base_i
            dist_sq = 0.0
            for f in range(n_f):
                diff = feat_guide[j, f] - feat_target[i, f]
                dist_sq += diff * diff
            d = math.sqrt(dist_sq)

            if i == 0 and j == 0:
                curr_cost[col] = d
                ptr[0, col] = 0
                continue

            best_prev = inf
            best_dir = -1
            if i > 0 and j > 0:
                pcol = (j - 1) - prev_base
                if 0 <= pcol < width and prev_cost[pcol] < best_prev:
                    best_prev = prev_cost[pcol]
                    best_dir = 0
            if i > 0:
                pcol = j - prev_base
                if 0 <= pcol < width and prev_cost[pcol] < best_prev:
                    best_prev = prev_cost[pcol]
                    best_dir = 1
            if j > 0:
                lcol = col - 1
                if lcol >= 0 and curr_cost[lcol] < best_prev:
                    best_prev = curr_cost[lcol]
                    best_dir = 2

            if best_dir >= 0:
                curr_cost[col] = d + best_prev
                ptr[i, col] = best_dir

        prev_cost, curr_cost = curr_cost, prev_cost
        prev_base = base_i

    end_col = (n_g - 1) - prev_base
    total_cost = prev_cost[end_col] if 0 <= end_col < width else inf
    return ptr, total_cost


def _sakoe_chiba_banded_dtw(
    feat_guide: np.ndarray,
    feat_target: np.ndarray,
    band_radius: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Sakoe-Chiba banded DTW path mapping target frames to guide frames.

    Returns ``(guide_idx, target_idx, normalized_cost)`` where both index arrays
    are non-decreasing from ``(0, 0)`` to ``(n_guide - 1, n_target - 1)``.
    """
    from vibewhl.core._denormal import _get_jit_kernel

    n_g = feat_guide.shape[0]
    n_t = feat_target.shape[0]
    if n_g == 0 or n_t == 0:
        return np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), 0.0
    if n_g == 1 or n_t == 1:
        g_idx = np.linspace(0, n_g - 1, max(n_g, n_t)).round().astype(np.int64)
        t_idx = np.linspace(0, n_t - 1, max(n_g, n_t)).round().astype(np.int64)
        return g_idx, t_idx, 0.0

    # Ensure band is wide enough to connect (0, 0) to (n_g - 1, n_t - 1)
    radius = max(int(band_radius), abs(n_g - n_t) + 1, 1)
    ratio = (n_g - 1) / max(n_t - 1, 1)
    centers = np.rint(np.arange(n_t, dtype=np.float64) * ratio).astype(np.int64)

    fg = np.ascontiguousarray(feat_guide, dtype=np.float64)
    ft = np.ascontiguousarray(feat_target, dtype=np.float64)
    kernel = _get_jit_kernel(_sakoe_chiba_banded_dtw_kernel)
    ptr, total_cost_raw = kernel(fg, ft, centers, radius)
    total_cost = float(total_cost_raw)

    if not math.isfinite(total_cost):
        # Fallback to linear diagonal if disconnected
        steps = max(n_g, n_t)
        return (
            np.linspace(0, n_g - 1, steps).round().astype(np.int64),
            np.linspace(0, n_t - 1, steps).round().astype(np.int64),
            0.0,
        )

    # Backtrack from (n_t - 1, n_g - 1)
    g_path: list[int] = []
    t_path: list[int] = []
    i = n_t - 1
    j = n_g - 1
    width = 2 * radius + 1
    while i > 0 or j > 0:
        g_path.append(j)
        t_path.append(i)
        col = j - (int(centers[i]) - radius)
        if not (0 <= col < width):
            break
        direction = int(ptr[i, col])
        if direction == 0:
            i -= 1
            j -= 1
        elif direction == 1:
            i -= 1
        elif direction == 2:
            j -= 1
        else:
            break
    g_path.append(0)
    t_path.append(0)

    g_path.reverse()
    t_path.reverse()
    norm_cost = total_cost / max(len(g_path), 1)
    return (
        np.asarray(g_path, dtype=np.int64),
        np.asarray(t_path, dtype=np.int64),
        float(norm_cost),
    )


def align_audio_warp_markers(
    guide: AudioBuffer,
    target: AudioBuffer,
    *,
    timeline: Timeline | None = None,
    max_shift_ms: float = 120.0,
    timing_tightness: float = 1.0,
    hop_ms: float = 10.0,
    min_marker_spacing_ms: float = 40.0,
) -> tuple[list[WarpMarker], AlignmentReport]:
    """Align ``target`` timing to ``guide`` via Sakoe-Chiba banded DTW.

    Emits strictly monotonic beat-anchored :class:`~vibewhl.core.warp.WarpMarker`
    instances whose per-marker timing shifts are bounded by ``max_shift_ms`` and
    scaled linearly by ``timing_tightness`` (``0.0`` = identity, ``1.0`` = full
    alignment to the guide).
    """
    validate_audio_buffer(guide, parameter="guide")
    validate_audio_buffer(target, parameter="target")
    if not math.isfinite(max_shift_ms) or max_shift_ms <= 0.0:
        raise ParameterValidationError(
            f"max_shift_ms must be finite and > 0, got {max_shift_ms}"
        )
    if not math.isfinite(timing_tightness) or not (0.0 <= timing_tightness <= 1.0):
        raise ParameterValidationError(
            f"timing_tightness must be in [0.0, 1.0], got {timing_tightness}"
        )
    if not math.isfinite(hop_ms) or hop_ms <= 0.0:
        raise ParameterValidationError(f"hop_ms must be finite and > 0, got {hop_ms}")
    if not math.isfinite(min_marker_spacing_ms) or min_marker_spacing_ms <= 0.0:
        raise ParameterValidationError(
            f"min_marker_spacing_ms must be finite and > 0, got {min_marker_spacing_ms}"
        )

    tl = timeline if timeline is not None else Timeline(bpm=120.0)
    sr = int(target.sample_rate)
    dur_target = target.duration_seconds
    if dur_target <= 0.0 or guide.duration_seconds <= 0.0:
        markers = [
            WarpMarker(0.0, 0.0),
            WarpMarker(
                max(dur_target, 1e-3), _seconds_to_beats(tl, max(dur_target, 1e-3))
            ),
        ]
        report = AlignmentReport(
            warp_markers=tuple(markers),
            mean_shift_ms=0.0,
            max_shift_ms_applied=0.0,
            dtw_cost=0.0,
            timing_tightness=float(timing_tightness),
        )
        return markers, report

    hop_samples = max(64, round(hop_ms * 0.001 * sr))
    win_samples = max(hop_samples * 2, 1024)
    hop_sec = hop_samples / float(sr)

    feat_g = _extract_alignment_features(
        guide, hop_samples=hop_samples, win_samples=win_samples
    )
    feat_t = _extract_alignment_features(
        target, hop_samples=hop_samples, win_samples=win_samples
    )

    max_shift_sec = float(max_shift_ms) * 0.001
    band_radius = max(1, round(max_shift_sec / hop_sec))
    g_idx, t_idx, dtw_cost = _sakoe_chiba_banded_dtw(feat_g, feat_t, band_radius)

    # Collapse duplicate target frames by averaging their matched guide times
    n_t_frames = feat_t.shape[0]
    mapped_guide_sec = np.zeros(n_t_frames, dtype=np.float64)
    counts = np.zeros(n_t_frames, dtype=np.float64)
    np.add.at(mapped_guide_sec, t_idx, g_idx.astype(np.float64) * hop_sec)
    np.add.at(counts, t_idx, 1.0)
    valid = counts > 0
    t_frame_sec = np.arange(n_t_frames, dtype=np.float64) * hop_sec
    mapped_guide_sec[valid] /= counts[valid]
    mapped_guide_sec[~valid] = t_frame_sec[~valid]

    # Smooth the raw DTW shift curve slightly to avoid micro-jitter
    raw_shift = mapped_guide_sec - t_frame_sec
    if n_t_frames >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
        raw_shift = np.convolve(
            np.pad(raw_shift, (2, 2), mode="edge"), kernel, mode="valid"
        )
    # Clamp strictly to [-max_shift_sec, +max_shift_sec] and scale by timing_tightness
    clamped_shift = np.clip(raw_shift, -max_shift_sec, max_shift_sec)
    applied_shift = clamped_shift * float(timing_tightness)

    # Subsample candidate markers with at least min_marker_spacing_ms between anchors
    min_step_frames = max(1, round((min_marker_spacing_ms * 0.001) / hop_sec))
    sample_indices = list(range(0, n_t_frames, min_step_frames))
    if sample_indices[-1] != n_t_frames - 1:
        sample_indices.append(n_t_frames - 1)

    # Build strictly monotonic (source_sec, dest_sec) pairs anchored at 0 and dur_target
    pairs: list[tuple[float, float]] = [(0.0, 0.0)]
    min_eps = 1e-4
    for idx in sample_indices:
        src_s = float(t_frame_sec[idx])
        if src_s <= pairs[-1][0] + min_eps or src_s >= dur_target - min_eps:
            continue
        dst_s = src_s + float(applied_shift[idx])
        # Enforce strict monotonicity while staying within max_shift_sec
        dst_s = max(dst_s, pairs[-1][1] + min_eps)
        dst_s = min(dst_s, src_s + max_shift_sec)
        dst_s = max(dst_s, max(0.0, src_s - max_shift_sec))
        if dst_s > pairs[-1][1] + min_eps:
            pairs.append((src_s, dst_s))

    # End anchor
    end_shift = float(applied_shift[-1]) if applied_shift.size else 0.0
    end_dst = max(pairs[-1][1] + min_eps, dur_target + end_shift)
    end_dst = min(end_dst, dur_target + max_shift_sec)
    end_dst = max(end_dst, pairs[-1][1] + min_eps)
    pairs.append((float(dur_target), float(end_dst)))

    markers = [
        WarpMarker(
            source_sec=round(src_s, 6),
            dest_beat=round(_seconds_to_beats(tl, dst_s), 6),
        )
        for src_s, dst_s in pairs
    ]

    # Compute diagnostics on interior + end markers
    shifts_ms = [abs(dst_s - src_s) * 1000.0 for src_s, dst_s in pairs[1:]]
    mean_shift_ms = float(np.mean(shifts_ms)) if shifts_ms else 0.0
    max_shift_applied = float(np.max(shifts_ms)) if shifts_ms else 0.0

    report = AlignmentReport(
        warp_markers=tuple(markers),
        mean_shift_ms=mean_shift_ms,
        max_shift_ms_applied=max_shift_applied,
        dtw_cost=dtw_cost,
        timing_tightness=float(timing_tightness),
    )
    return markers, report


def align_audio_pitch_map(
    guide: AudioBuffer,
    target: AudioBuffer,
    *,
    pitch_tightness: float = 1.0,
    preserve_vibrato: bool = True,
    fmin_hz: float = 65.0,
    fmax_hz: float = 1200.0,
) -> tuple[AudioPitchMap, int, float]:
    """Transfer guide F0 pitch targets onto ``target``'s :class:`AudioPitchMap`.

    Each detected :class:`PitchNote` in ``target`` is matched to the temporally
    overlapping note in ``guide`` with the largest overlap duration, and shifted
    toward the guide's detected MIDI pitch scaled by ``pitch_tightness``.
    When ``preserve_vibrato=True``, natural vibrato depth (``1.0``) is retained;
    when ``preserve_vibrato=False``, ``vibrato_depth`` is attenuated toward
    ``1.0 - pitch_tightness``.

    Returns ``(aligned_pitch_map, num_notes_aligned, mean_abs_pitch_shift_st)``.
    """
    validate_audio_buffer(guide, parameter="guide")
    validate_audio_buffer(target, parameter="target")
    if not math.isfinite(pitch_tightness) or not (0.0 <= pitch_tightness <= 1.0):
        raise ParameterValidationError(
            f"pitch_tightness must be in [0.0, 1.0], got {pitch_tightness}"
        )
    if not math.isfinite(fmin_hz) or fmin_hz <= 0.0:
        raise ParameterValidationError(
            f"fmin_hz must be finite and > 0, got {fmin_hz}",
            parameter="fmin_hz",
            value=fmin_hz,
        )
    if not math.isfinite(fmax_hz) or fmax_hz <= fmin_hz:
        raise ParameterValidationError(
            f"fmax_hz must be finite and > fmin_hz ({fmin_hz}), got {fmax_hz}",
            parameter="fmax_hz",
            value=fmax_hz,
        )

    guide_map = AudioPitchMap.analyze(guide, fmin_hz=fmin_hz, fmax_hz=fmax_hz)
    target_map = AudioPitchMap.analyze(target, fmin_hz=fmin_hz, fmax_hz=fmax_hz)

    if not target_map.notes or not guide_map.notes:
        return target_map, 0, 0.0

    aligned_notes: list[PitchNote] = []
    abs_shifts: list[float] = []
    aligned_count = 0
    vib_depth = 1.0 if preserve_vibrato else max(0.0, 1.0 - float(pitch_tightness))

    for t_note in target_map.notes:
        best_g: PitchNote | None = None
        best_overlap = 0.0
        for g_note in guide_map.notes:
            overlap = min(t_note.end_sec, g_note.end_sec) - max(
                t_note.start_sec, g_note.start_sec
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_g = g_note

        if best_g is not None and best_overlap > 0.0:
            delta_st = (best_g.detected_midi - t_note.detected_midi) * float(
                pitch_tightness
            )
            aligned_notes.append(
                dataclasses.replace(
                    t_note,
                    pitch_shift_semitones=round(
                        t_note.pitch_shift_semitones + delta_st, 4
                    ),
                    vibrato_depth=round(vib_depth, 4),
                )
            )
            abs_shifts.append(abs(delta_st))
            aligned_count += 1
        else:
            aligned_notes.append(t_note)

    mean_shift_st = float(np.mean(abs_shifts)) if abs_shifts else 0.0
    return (
        AudioPitchMap(notes=aligned_notes, sample_rate=target_map.sample_rate),
        aligned_count,
        mean_shift_st,
    )


def _resolve_alignment_buffer(
    source: AudioBuffer | AudioClip, name: str
) -> AudioBuffer:
    if isinstance(source, AudioBuffer):
        return source
    if isinstance(source, AudioClip):
        if isinstance(source.source, AudioBuffer):
            return source.source
        from vibewhl.core.stream import read_audio_file

        return read_audio_file(source.source)
    raise ParameterValidationError(
        f"{name} must be an AudioBuffer or AudioClip, got {type(source).__name__}"
    )


def align_clip_to_guide(
    guide: AudioBuffer | AudioClip,
    target: AudioBuffer | AudioClip,
    *,
    timeline: Timeline | None = None,
    max_shift_ms: float = 120.0,
    timing_tightness: float = 1.0,
    pitch_tightness: float = 0.0,
    preserve_vibrato: bool = True,
    start_beat: float | None = None,
    warp_mode: str = "complex",
) -> tuple[AudioClip, AlignmentReport]:
    """Align a target clip or buffer to a guide in timing and optionally pitch.

    Returns a new non-destructive :class:`~vibewhl.core.playlist.AudioClip` with
    beat-anchored :class:`~vibewhl.core.warp.WarpMarker`s (and an attached
    :class:`~vibewhl.core.pitch_map.AudioPitchMap` when ``pitch_tightness > 0``)
    alongside an :class:`AlignmentReport`. The input ``target`` clip is never
    mutated.
    """
    if not math.isfinite(pitch_tightness) or not (0.0 <= pitch_tightness <= 1.0):
        raise ParameterValidationError(
            f"pitch_tightness must be in [0.0, 1.0], got {pitch_tightness}",
            parameter="pitch_tightness",
            value=pitch_tightness,
        )
    if start_beat is not None and (
        not math.isfinite(float(start_beat)) or float(start_beat) < 0.0
    ):
        raise ParameterValidationError(
            f"start_beat must be finite and >= 0, got {start_beat}",
            parameter="start_beat",
            value=start_beat,
        )
    guide_buf = _resolve_alignment_buffer(guide, "guide")
    target_buf = _resolve_alignment_buffer(target, "target")
    validate_audio_buffer(guide_buf, parameter="guide")
    validate_audio_buffer(target_buf, parameter="target")

    markers, base_report = align_audio_warp_markers(
        guide_buf,
        target_buf,
        timeline=timeline,
        max_shift_ms=max_shift_ms,
        timing_tightness=timing_tightness,
    )

    pitch_map: AudioPitchMap | None = None
    notes_aligned = 0
    mean_pitch_st = 0.0
    if pitch_tightness > 0.0:
        pitch_map, notes_aligned, mean_pitch_st = align_audio_pitch_map(
            guide_buf,
            target_buf,
            pitch_tightness=pitch_tightness,
            preserve_vibrato=preserve_vibrato,
        )

    if isinstance(target, AudioClip):
        clip_start = (
            float(start_beat) if start_beat is not None else float(target.start_beat)
        )
        aligned_clip = dataclasses.replace(
            target,
            start_beat=clip_start,
            warp_markers=[(m.source_sec, m.dest_beat) for m in markers],
            warp_units="beats",
            warp_mode=warp_mode,
            pitch_map=pitch_map if pitch_map is not None else target.pitch_map,
        )
    else:
        clip_start = float(start_beat) if start_beat is not None else 0.0
        aligned_clip = AudioClip(
            source=target_buf,
            start_beat=clip_start,
            warp_markers=markers,
            warp_units="beats",
            warp_mode=warp_mode,
            pitch_map=pitch_map,
        )

    report = AlignmentReport(
        warp_markers=base_report.warp_markers,
        mean_shift_ms=base_report.mean_shift_ms,
        max_shift_ms_applied=base_report.max_shift_ms_applied,
        dtw_cost=base_report.dtw_cost,
        pitch_shift_semitones_mean=mean_pitch_st,
        pitch_notes_aligned=notes_aligned,
        timing_tightness=float(timing_tightness),
        pitch_tightness=float(pitch_tightness),
    )
    return aligned_clip, report


__all__ = [
    "AlignmentReport",
    "align_audio_pitch_map",
    "align_audio_warp_markers",
    "align_clip_to_guide",
]
