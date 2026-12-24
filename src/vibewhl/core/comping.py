"""Non-destructive take lanes, comping, strip silence, and transient splitting."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core._asset_resolver import (
    AssetReference,
    iter_fx_assets,
    resolve_asset_path,
)
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue
from vibewhl.core.warp import detect_onsets_cached


@dataclass
class CompRegion:
    """One active comped time span referencing a take index inside a :class:`TakeLane`."""

    start_beat: float
    end_beat: float
    take_index: int
    crossfade_ms: float | None = None
    gain_db: float = 0.0
    mute: bool = False

    def __post_init__(self) -> None:
        self.start_beat = float(self.start_beat)
        self.end_beat = float(self.end_beat)
        if not np.isfinite(self.start_beat) or self.start_beat < 0.0:
            raise ParameterValidationError(
                f"CompRegion.start_beat must be finite and >= 0, got {self.start_beat}"
            )
        if not np.isfinite(self.end_beat) or self.end_beat <= self.start_beat:
            raise ParameterValidationError(
                f"CompRegion.end_beat ({self.end_beat}) must be > start_beat ({self.start_beat})"
            )
        if isinstance(self.take_index, bool) or not isinstance(self.take_index, int):
            raise TypeValidationError(
                f"CompRegion.take_index must be an int, got {type(self.take_index).__name__}"
            )
        if self.take_index < 0:
            raise ParameterValidationError(
                f"CompRegion.take_index must be >= 0, got {self.take_index}"
            )
        if self.crossfade_ms is not None:
            cf = float(self.crossfade_ms)
            if not np.isfinite(cf) or cf < 0.0:
                raise ParameterValidationError(
                    f"CompRegion.crossfade_ms must be finite and >= 0, got {self.crossfade_ms}"
                )
            self.crossfade_ms = cf
        self.gain_db = float(self.gain_db)
        if not np.isfinite(self.gain_db):
            raise ParameterValidationError(
                f"CompRegion.gain_db must be finite, got {self.gain_db}"
            )
        self.mute = bool(self.mute)


@dataclass
class TakeLane:
    """Non-destructive multi-take comping lane with equal-power boundary crossfades."""

    name: str = ""
    takes: list[AudioClip] = field(default_factory=list)
    comp_regions: list[CompRegion] = field(default_factory=list)
    default_crossfade_ms: float = 10.0
    mute: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name)
        cf = float(self.default_crossfade_ms)
        if not np.isfinite(cf) or cf < 0.0:
            raise ParameterValidationError(
                f"TakeLane.default_crossfade_ms must be >= 0, got {self.default_crossfade_ms}"
            )
        self.default_crossfade_ms = cf
        self.mute = bool(self.mute)
        self.takes = list(self.takes)
        self.comp_regions = sorted(
            self.comp_regions, key=lambda r: (r.start_beat, r.end_beat)
        )

    def add_take(self, clip: AudioClip) -> int:
        """Append an :class:`AudioClip` take and return its 0-based take index."""
        if not isinstance(clip, AudioClip):
            raise TypeValidationError(
                f"TakeLane.add_take expects an AudioClip, got {type(clip).__name__}"
            )
        self.takes.append(clip)
        return len(self.takes) - 1

    def add_comp_region(
        self,
        start_beat: float,
        end_beat: float,
        take_index: int,
        *,
        crossfade_ms: float | None = None,
        gain_db: float = 0.0,
        mute: bool = False,
    ) -> CompRegion:
        """Add a comp region referencing ``take_index`` and keep regions sorted."""
        region = CompRegion(
            start_beat=start_beat,
            end_beat=end_beat,
            take_index=take_index,
            crossfade_ms=crossfade_ms,
            gain_db=gain_db,
            mute=mute,
        )
        self.comp_regions.append(region)
        self.comp_regions.sort(key=lambda r: (r.start_beat, r.end_beat))
        return region

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external audio and clip FX assets referenced by all takes in this lane."""
        label = f"TakeLane:{self.name}" if self.name else "TakeLane"
        for clip in self.takes:
            src_path = getattr(clip, "source_path", None)
            if isinstance(src_path, (str, Path)) and src_path:
                resolved = resolve_asset_path(
                    src_path,
                    asset_type="audio",
                    source_surface=label,
                    must_exist=False,
                )
                yield AssetReference(
                    original_path=str(src_path),
                    asset_type="audio",
                    source_surface=label,
                    resolved_path=resolved,
                )
            yield from iter_fx_assets(getattr(clip, "fx", None), surface_prefix=label)

    def validate(self, *, location: str = "take_lane") -> list[ValidationIssue]:
        """Validate take indices and non-overlapping comp regions."""
        issues: list[ValidationIssue] = []
        n_takes = len(self.takes)
        active = sorted(
            [r for r in self.comp_regions if not r.mute],
            key=lambda r: (r.start_beat, r.end_beat),
        )
        for idx, region in enumerate(self.comp_regions):
            if not (0 <= region.take_index < n_takes):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_comp_take_index",
                        location=f"{location}.comp_regions[{idx}]",
                        message=(
                            f"CompRegion references take_index={region.take_index}, "
                            f"but TakeLane has only {n_takes} take(s)."
                        ),
                        hint="Add the missing take or update CompRegion.take_index.",
                    )
                )
        for idx in range(1, len(active)):
            prev = active[idx - 1]
            curr = active[idx]
            if curr.start_beat < prev.end_beat - 1e-9:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="overlapping_comp_regions",
                        location=f"{location}.comp_regions[{idx}]",
                        message=(
                            f"CompRegion [{curr.start_beat}, {curr.end_beat}) overlaps "
                            f"previous region [{prev.start_beat}, {prev.end_beat})."
                        ),
                        hint="Adjust comp region boundaries so active regions are contiguous.",
                    )
                )
        return issues

    def flatten(self, timeline: Timeline | None = None) -> list[AudioClip]:
        """Resolve active comp regions into standard non-destructive :class:`AudioClip`s.

        Adjacent comp regions receive equal-power boundary crossfade ramps of
        ``region.crossfade_ms`` (or ``default_crossfade_ms``) so playback and
        rendering transition smoothly without clicks.
        """
        if self.mute or not self.takes:
            return []
        tl = timeline or Timeline()
        active = sorted(
            [r for r in self.comp_regions if not r.mute],
            key=lambda r: (r.start_beat, r.end_beat),
        )
        if not active:
            # Default: active take 0 if no comp regions were explicitly defined
            first = self.takes[0]
            return [] if first.mute else [first]

        # Filter active regions to valid, non-muted takes first so boundary
        # negotiation operates on the actual emitted clip sequence.
        resolved_items: list[
            tuple[CompRegion, AudioClip, float, float, float, float, float]
        ] = []
        for region in active:
            if not (0 <= region.take_index < len(self.takes)):
                raise IndexError(
                    f"CompRegion.take_index={region.take_index} out of range "
                    f"(TakeLane has {len(self.takes)} takes)"
                )
            take = self.takes[region.take_index]
            if take.mute:
                continue
            src_buf = take.source
            assert isinstance(src_buf, AudioBuffer)
            base_trim_start = float(take.trim_start_sec)
            base_trim_end = (
                src_buf.duration_seconds
                if take.trim_end_sec is None
                else float(take.trim_end_sec)
            )
            reg_start_sec = tl.beats_to_seconds(region.start_beat)
            reg_end_sec = tl.beats_to_seconds(region.end_beat)
            take_start_sec = tl.beats_to_seconds(float(take.start_beat))
            resolved_items.append(
                (
                    region,
                    take,
                    reg_start_sec,
                    reg_end_sec,
                    take_start_sec,
                    base_trim_start,
                    base_trim_end,
                )
            )

        n_items = len(resolved_items)
        # Negotiate one symmetric crossfade half-span (in seconds) per internal boundary.
        boundary_contiguous: list[bool] = [False] * max(0, n_items - 1)
        boundary_half_sec: list[float] = [0.0] * max(0, n_items - 1)
        for idx in range(n_items - 1):
            l_reg, _l_take, l_start, l_end, l_tstart, l_t0, l_t1 = resolved_items[idx]
            r_reg, _r_take, r_start, r_end, r_tstart, _r_t0, _r_t1 = resolved_items[
                idx + 1
            ]
            if abs(l_reg.end_beat - r_reg.start_beat) < 1e-6:
                boundary_contiguous[idx] = True
                l_cf_ms = (
                    self.default_crossfade_ms
                    if l_reg.crossfade_ms is None
                    else float(l_reg.crossfade_ms)
                )
                r_cf_ms = (
                    self.default_crossfade_ms
                    if r_reg.crossfade_ms is None
                    else float(r_reg.crossfade_ms)
                )
                req_half = 0.5 * min(l_cf_ms, r_cf_ms) / 1000.0
                # Available source handles beyond the shared boundary on both takes.
                l_avail_end = l_tstart + max(0.0, l_t1 - l_t0)
                l_handle_after = max(0.0, l_avail_end - l_end)
                r_handle_before = max(0.0, r_start - r_tstart)
                l_dur = max(0.0, l_end - l_start)
                r_dur = max(0.0, r_end - r_start)
                boundary_half_sec[idx] = max(
                    0.0,
                    min(
                        req_half,
                        l_handle_after,
                        r_handle_before,
                        r_start,
                        0.5 * l_dur,
                        0.5 * r_dur,
                    ),
                )

        clips: list[AudioClip] = []
        for idx, (
            region,
            take,
            reg_start_sec,
            reg_end_sec,
            take_start_sec,
            base_trim_start,
            base_trim_end,
        ) in enumerate(resolved_items):
            has_prev = idx > 0 and boundary_contiguous[idx - 1]
            has_next = idx + 1 < n_items and boundary_contiguous[idx]
            prev_half = boundary_half_sec[idx - 1] if has_prev else 0.0
            next_half = boundary_half_sec[idx] if has_next else 0.0
            prev_cf_ms = 2.0 * prev_half * 1000.0
            next_cf_ms = 2.0 * next_half * 1000.0

            ext_start_sec = max(0.0, reg_start_sec - prev_half)
            ext_end_sec = reg_end_sec + next_half

            clip_start_sec = max(ext_start_sec, take_start_sec)
            rel_start_sec = clip_start_sec - take_start_sec
            rel_end_sec = max(rel_start_sec, ext_end_sec - take_start_sec)

            src_buf = take.source
            assert isinstance(src_buf, AudioBuffer)
            new_trim_start = min(base_trim_end, base_trim_start + rel_start_sec)
            new_trim_end = min(base_trim_end, base_trim_start + rel_end_sec)
            if new_trim_end <= new_trim_start + 1e-6:
                continue

            # Convert clip start back to beats (tempo-map-aware when tempo points exist)
            if take_start_sec > ext_start_sec:
                clip_start_beat = float(take.start_beat)
            elif not has_prev or prev_half <= 0.0:
                clip_start_beat = region.start_beat
            elif tl.tempo_points:
                from vibewhl.core.playlist import _seconds_to_beats

                clip_start_beat = max(0.0, _seconds_to_beats(tl, clip_start_sec))
            else:
                clip_start_beat = max(0.0, clip_start_sec / tl.seconds_per_beat)
            use_equal_power = (has_prev and prev_cf_ms > 0.0) or (
                has_next and next_cf_ms > 0.0
            )
            clips.append(
                AudioClip(
                    source=src_buf,
                    start_beat=clip_start_beat,
                    trim_start_sec=new_trim_start,
                    trim_end_sec=new_trim_end,
                    gain_db=float(take.gain_db) + float(region.gain_db),
                    pan=float(take.pan),
                    fade_in_ms=prev_cf_ms if has_prev else float(take.fade_in_ms),
                    fade_out_ms=next_cf_ms if has_next else float(take.fade_out_ms),
                    declick=take.declick,
                    fade_curve="equal_power" if use_equal_power else take.fade_curve,
                    fx=take.fx,
                    fx_tail_sec=take.fx_tail_sec,
                    gain_envelope=take.gain_envelope,
                    pan_envelope=take.pan_envelope,
                )
            )
        return clips

    def resolve_clips(self, timeline: Timeline | None = None) -> list[AudioClip]:
        """Alias for :meth:`flatten` used during live Playlist/Session rendering."""
        return self.flatten(timeline=timeline)


def strip_silence(
    clip_or_buf: AudioClip | AudioBuffer,
    *,
    open_threshold_db: float = -40.0,
    close_threshold_db: float = -48.0,
    min_silence_ms: float = 150.0,
    min_region_ms: float = 50.0,
    pre_roll_ms: float = 10.0,
    post_roll_ms: float = 30.0,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 10.0,
    timeline: Timeline | None = None,
) -> list[AudioClip]:
    """Non-destructively split an ``AudioClip`` or ``AudioBuffer`` into active non-silent clips.

    Uses dual-threshold hysteresis (opens above ``open_threshold_db``, closes after
    staying below ``close_threshold_db`` for ``min_silence_ms``), drops regions shorter
    than ``min_region_ms``, applies ``pre_roll_ms``/``post_roll_ms``, and returns trimmed
    :class:`AudioClip` views referencing the original source buffer.
    """
    tl = timeline or Timeline()
    if isinstance(clip_or_buf, AudioClip):
        clip = clip_or_buf
        src_buf = clip.source
        assert isinstance(src_buf, AudioBuffer)
        base_trim_start = float(clip.trim_start_sec)
        base_trim_end = (
            src_buf.duration_seconds
            if clip.trim_end_sec is None
            else float(clip.trim_end_sec)
        )
        base_start_beat = float(clip.start_beat)
        seg = clip.render_segment(tl)
        extra_kwargs: dict[str, Any] = {
            "gain_db": float(clip.gain_db),
            "pan": float(clip.pan),
            "fx": clip.fx,
            "fx_tail_sec": float(clip.fx_tail_sec),
            "gain_envelope": clip.gain_envelope,
            "pan_envelope": clip.pan_envelope,
        }
    elif isinstance(clip_or_buf, AudioBuffer):
        src_buf = clip_or_buf
        base_trim_start = 0.0
        base_trim_end = src_buf.duration_seconds
        base_start_beat = 0.0
        seg = src_buf
        extra_kwargs = {}
    else:
        raise TypeValidationError(
            f"strip_silence expects AudioClip or AudioBuffer, got {type(clip_or_buf).__name__}"
        )

    if seg.num_samples == 0:
        return []
    open_db = float(open_threshold_db)
    close_db = min(open_db, float(close_threshold_db))
    open_lin = 10.0 ** (open_db / 20.0)
    close_lin = 10.0 ** (close_db / 20.0)

    # 5 ms RMS analysis frames
    frame_len = max(64, round(0.005 * SAMPLE_RATE))
    n = seg.num_samples
    n_frames = (n + frame_len - 1) // frame_len
    mono_sq = 0.5 * (
        seg.data[0].astype(np.float64) ** 2 + seg.data[1].astype(np.float64) ** 2
    )
    if n_frames * frame_len > n:
        mono_sq = np.pad(mono_sq, (0, n_frames * frame_len - n), mode="constant")
    rms_frames = np.sqrt(mono_sq.reshape(n_frames, frame_len).mean(axis=1))

    min_sil_frames = max(
        1, round((float(min_silence_ms) / 1000.0) * SAMPLE_RATE / frame_len)
    )
    min_reg_samps = max(1, round((float(min_region_ms) / 1000.0) * SAMPLE_RATE))
    pre_samps = max(0, round((float(pre_roll_ms) / 1000.0) * SAMPLE_RATE))
    post_samps = max(0, round((float(post_roll_ms) / 1000.0) * SAMPLE_RATE))

    regions: list[tuple[int, int]] = []
    in_region = False
    reg_start_frame = 0
    below_count = 0
    last_active_frame = 0

    for fi in range(n_frames):
        val = float(rms_frames[fi])
        if not in_region:
            if val >= open_lin:
                in_region = True
                reg_start_frame = fi
                last_active_frame = fi
                below_count = 0
        else:
            if val >= close_lin:
                last_active_frame = fi
                below_count = 0
            else:
                below_count += 1
                if below_count >= min_sil_frames:
                    s0 = reg_start_frame * frame_len
                    s1 = min(n, (last_active_frame + 1) * frame_len)
                    if s1 - s0 >= min_reg_samps:
                        regions.append((s0, s1))
                    in_region = False
                    below_count = 0

    if in_region:
        s0 = reg_start_frame * frame_len
        s1 = min(n, (last_active_frame + 1) * frame_len)
        if s1 - s0 >= min_reg_samps:
            regions.append((s0, s1))

    if not regions:
        return []

    # Expand with pre/post roll and merge any newly overlapping regions
    expanded: list[tuple[int, int]] = []
    for s0, s1 in regions:
        e0 = max(0, s0 - pre_samps)
        e1 = min(n, s1 + post_samps)
        if expanded and e0 <= expanded[-1][1]:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], e1))
        else:
            expanded.append((e0, e1))

    base_start_sec = tl.beats_to_seconds(base_start_beat)
    out_clips: list[AudioClip] = []
    for s0, s1 in expanded:
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)
        trim_s = min(base_trim_end, base_trim_start + t0)
        trim_e = min(base_trim_end, base_trim_start + t1)
        if trim_e <= trim_s + 1e-6:
            continue
        clip_beat = base_start_beat + (t0 / tl.seconds_per_beat)
        if tl.tempo_points:
            from vibewhl.core.playlist import _seconds_to_beats

            clip_beat = _seconds_to_beats(tl, base_start_sec + t0)
        out_clips.append(
            AudioClip(
                source=src_buf,
                start_beat=clip_beat,
                trim_start_sec=trim_s,
                trim_end_sec=trim_e,
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                **extra_kwargs,
            )
        )
    return out_clips


def split_on_transients(
    clip_or_buf: AudioClip | AudioBuffer,
    *,
    min_slice_ms: float = 40.0,
    backtrack: bool = True,
    hop_length: int = 512,
    fade_in_ms: float = 0.0,
    fade_out_ms: float = 0.0,
    declick: bool = False,
    timeline: Timeline | None = None,
) -> list[AudioClip]:
    """Non-destructively slice an ``AudioClip`` or ``AudioBuffer`` at detected transients.

    Reuses :func:`vibewhl.core.warp.detect_onsets_cached` and returns trimmed
    :class:`AudioClip` views positioned at their original timeline offsets.
    """
    tl = timeline or Timeline()
    if isinstance(clip_or_buf, AudioClip):
        clip = clip_or_buf
        src_buf = clip.source
        assert isinstance(src_buf, AudioBuffer)
        base_trim_start = float(clip.trim_start_sec)
        base_trim_end = (
            src_buf.duration_seconds
            if clip.trim_end_sec is None
            else float(clip.trim_end_sec)
        )
        base_start_beat = float(clip.start_beat)
        seg = clip.render_segment(tl)
        extra_kwargs: dict[str, Any] = {
            "gain_db": float(clip.gain_db),
            "pan": float(clip.pan),
            "fx": clip.fx,
            "fx_tail_sec": float(clip.fx_tail_sec),
            "gain_envelope": clip.gain_envelope,
            "pan_envelope": clip.pan_envelope,
        }
    elif isinstance(clip_or_buf, AudioBuffer):
        src_buf = clip_or_buf
        base_trim_start = 0.0
        base_trim_end = src_buf.duration_seconds
        base_start_beat = 0.0
        seg = src_buf
        extra_kwargs = {}
    else:
        raise TypeValidationError(
            f"split_on_transients expects AudioClip or AudioBuffer, got {type(clip_or_buf).__name__}"
        )

    n = seg.num_samples
    if n == 0:
        return []

    onsets = detect_onsets_cached(
        seg.data,
        sample_rate=SAMPLE_RATE,
        backtrack=backtrack,
        hop_length=hop_length,
    )
    min_slice_samps = max(1, round((float(min_slice_ms) / 1000.0) * SAMPLE_RATE))
    boundaries: list[int] = [0]
    for pt in onsets:
        if pt - boundaries[-1] >= min_slice_samps and (n - pt) >= min_slice_samps:
            boundaries.append(pt)
    boundaries.append(n)

    base_start_sec = tl.beats_to_seconds(base_start_beat)
    slices: list[AudioClip] = []
    for i in range(len(boundaries) - 1):
        s0, s1 = boundaries[i], boundaries[i + 1]
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)
        trim_s = min(base_trim_end, base_trim_start + t0)
        trim_e = min(base_trim_end, base_trim_start + t1)
        if trim_e <= trim_s + 1e-6:
            continue
        clip_beat = base_start_beat + (t0 / tl.seconds_per_beat)
        if tl.tempo_points:
            from vibewhl.core.playlist import _seconds_to_beats

            clip_beat = _seconds_to_beats(tl, base_start_sec + t0)
        slices.append(
            AudioClip(
                source=src_buf,
                start_beat=clip_beat,
                trim_start_sec=trim_s,
                trim_end_sec=trim_e,
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                declick=bool(declick),
                **extra_kwargs,
            )
        )
    return slices


__all__ = [
    "CompRegion",
    "TakeLane",
    "split_on_transients",
    "strip_silence",
]
