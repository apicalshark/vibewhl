"""Non-destructive take lanes, comping, strip silence, and transient splitting."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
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
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue
from vibewhl.core.warp import detect_onsets_cached

TakeClip = AudioClip | PatternClip


def _subtract_muted_section_ranges(
    start_beat: float, end_beat: float, sections: Any | None
) -> list[tuple[float, float]]:
    """Return unmuted sub-intervals of ``[start_beat, end_beat)`` after removing muted sections."""
    if sections is None:
        return [(start_beat, end_beat)]
    muted_ranges = sorted(
        (float(s.start_beat), float(s.end_beat))
        for s in getattr(sections, "sections", ())
        if getattr(s, "mute", False)
        and float(s.end_beat) > start_beat + 1e-9
        and float(s.start_beat) < end_beat - 1e-9
    )
    if not muted_ranges:
        return [(start_beat, end_beat)]
    spans: list[tuple[float, float]] = []
    cursor = start_beat
    for ms, me in muted_ranges:
        if ms > cursor + 1e-9:
            spans.append((cursor, min(end_beat, ms)))
        cursor = max(cursor, me)
        if cursor >= end_beat - 1e-9:
            break
    if cursor < end_beat - 1e-9:
        spans.append((cursor, end_beat))
    return spans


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
    """Non-destructive multi-take comping lane for homogeneous AudioClip or PatternClip takes."""

    name: str = ""
    takes: list[TakeClip] = field(default_factory=list)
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
        has_audio = False
        has_midi = False
        for clip in self.takes:
            if isinstance(clip, AudioClip):
                has_audio = True
            elif isinstance(clip, PatternClip):
                has_midi = True
            else:
                raise TypeValidationError(
                    f"TakeLane takes must be AudioClip or PatternClip, got {type(clip).__name__}"
                )
        if has_audio and has_midi:
            raise TypeValidationError(
                "TakeLane cannot mix AudioClip and PatternClip takes in the same lane"
            )
        self.comp_regions = sorted(
            self.comp_regions, key=lambda r: (r.start_beat, r.end_beat)
        )

    @property
    def is_midi(self) -> bool:
        """True when this lane holds PatternClip (MIDI) takes."""
        return bool(self.takes and isinstance(self.takes[0], PatternClip))

    def add_take(self, clip: TakeClip) -> int:
        """Append an :class:`AudioClip` or :class:`PatternClip` take and return its 0-based take index."""
        if not isinstance(clip, (AudioClip, PatternClip)):
            raise TypeValidationError(
                f"TakeLane.add_take expects an AudioClip or PatternClip, got {type(clip).__name__}"
            )
        if self.takes and isinstance(clip, PatternClip) != isinstance(
            self.takes[0], PatternClip
        ):
            raise TypeValidationError(
                "TakeLane cannot mix AudioClip and PatternClip takes in the same lane"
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

    def flatten(
        self,
        timeline: Timeline | None = None,
        *,
        sections: Any | None = None,
    ) -> list[TakeClip]:
        """Resolve active comp regions into standard non-destructive :class:`AudioClip` or :class:`PatternClip` objects.

        For audio takes, adjacent comp regions receive equal-power boundary crossfade ramps of
        ``region.crossfade_ms`` (or ``default_crossfade_ms``). For MIDI (``PatternClip``) takes,
        active takes are sliced to each comp region's beat span (respecting muted ``sections``)
        while preserving ``transpose``, ``gain_db``, ``follow_chords``, ``follow_key``,
        ``key_mode``, ``seed``, ``track_lane``, ``groove``, and ``midi_fx``.
        """
        if self.mute or not self.takes:
            return []
        tl = timeline or Timeline()
        active = sorted(
            [r for r in self.comp_regions if not r.mute],
            key=lambda r: (r.start_beat, r.end_beat),
        )
        if self.is_midi:
            if not active:
                first = self.takes[0]
                assert isinstance(first, PatternClip)
                if first.mute:
                    return []
                unmuted_spans = _subtract_muted_section_ranges(
                    float(first.start_beat), float(first.end_beat), sections
                )
                if (
                    len(unmuted_spans) == 1
                    and abs(unmuted_spans[0][0] - float(first.start_beat)) < 1e-9
                    and abs(unmuted_spans[0][1] - float(first.end_beat)) < 1e-9
                ):
                    return [first]
                midi_out: list[TakeClip] = []
                for s_b, e_b in unmuted_spans:
                    midi_out.append(
                        PatternClip(
                            pattern=first.pattern,
                            start_beat=s_b,
                            length_beats=e_b - s_b,
                            offset_beats=float(first.offset_beats)
                            + (s_b - float(first.start_beat)),
                            transpose=first.transpose,
                            gain_db=float(first.gain_db),
                            mute=False,
                            follow_chords=first.follow_chords,
                            follow_key=first.follow_key,
                            key_mode=first.key_mode,
                            seed=first.seed,
                            track_lane=first.track_lane,
                            groove=first.groove,
                            groove_amount=first.groove_amount,
                            groove_quantize=first.groove_quantize,
                            midi_fx=first.midi_fx,
                        )
                    )
                return midi_out

            midi_clips: list[TakeClip] = []
            for region in active:
                if not (0 <= region.take_index < len(self.takes)):
                    raise ParameterValidationError(
                        f"CompRegion.take_index={region.take_index} out of range "
                        f"(TakeLane has {len(self.takes)} takes)"
                    )
                take = self.takes[region.take_index]
                assert isinstance(take, PatternClip)
                if take.mute:
                    continue
                span_start = max(float(region.start_beat), float(take.start_beat))
                span_end = min(float(region.end_beat), float(take.end_beat))
                if span_end <= span_start + 1e-9:
                    continue
                for s_b, e_b in _subtract_muted_section_ranges(
                    span_start, span_end, sections
                ):
                    if e_b <= s_b + 1e-9:
                        continue
                    midi_clips.append(
                        PatternClip(
                            pattern=take.pattern,
                            start_beat=s_b,
                            length_beats=e_b - s_b,
                            offset_beats=float(take.offset_beats)
                            + (s_b - float(take.start_beat)),
                            transpose=take.transpose,
                            gain_db=float(take.gain_db) + float(region.gain_db),
                            mute=False,
                            follow_chords=take.follow_chords,
                            follow_key=take.follow_key,
                            key_mode=take.key_mode,
                            seed=take.seed,
                            track_lane=take.track_lane,
                            groove=take.groove,
                            groove_amount=take.groove_amount,
                            groove_quantize=take.groove_quantize,
                            midi_fx=take.midi_fx,
                        )
                    )
            return midi_clips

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
                raise ParameterValidationError(
                    f"CompRegion.take_index={region.take_index} out of range "
                    f"(TakeLane has {len(self.takes)} takes)"
                )
            take = self.takes[region.take_index]
            assert isinstance(take, AudioClip)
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
            rel_b0 = max(0.0, float(region.start_beat) - float(take.start_beat))
            rel_b1 = max(rel_b0, float(region.end_beat) - float(take.start_beat))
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
                    gain_envelope=_slice_optional_lane(
                        take.gain_envelope, rel_b0, rel_b1, tl
                    ),
                    pan_envelope=_slice_optional_lane(
                        take.pan_envelope, rel_b0, rel_b1, tl
                    ),
                    pitch_envelope=_slice_optional_lane(
                        take.pitch_envelope, rel_b0, rel_b1, tl
                    ),
                    fx_envelopes=_slice_optional_fx_envelopes(
                        take.fx_envelopes, rel_b0, rel_b1, tl
                    ),
                )
            )
        return list(clips)

    def resolve_clips(self, timeline: Timeline | None = None) -> list[TakeClip]:
        """Alias for :meth:`flatten` used during live Playlist/Session rendering."""
        return self.flatten(timeline=timeline)


def _slice_optional_lane(
    lane: Any | None, start_beat: float, end_beat: float, timeline: Timeline
) -> Any | None:
    """Slice an optional AutomationLane to ``[start_beat, end_beat]``, rebased to beat 0."""
    if lane is None:
        return None
    if end_beat <= start_beat:
        return lane
    return lane.slice(start_beat, end_beat, timeline=timeline)


def _slice_optional_fx_envelopes(
    fx_envelopes: dict[int | str, dict[str, Any]] | None,
    start_beat: float,
    end_beat: float,
    timeline: Timeline,
) -> dict[int | str, dict[str, Any]] | None:
    """Slice an optional AudioClip.fx_envelopes mapping to ``[start_beat, end_beat]``."""
    if not fx_envelopes:
        return None
    out: dict[int | str, dict[str, Any]] = {}
    for stage_key, pmap in fx_envelopes.items():
        sliced_map = {
            pname: _slice_optional_lane(lane, start_beat, end_beat, timeline)
            for pname, lane in pmap.items()
        }
        out[stage_key] = sliced_map
    return out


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
        rel_b0 = t0 / tl.seconds_per_beat
        rel_b1 = t1 / tl.seconds_per_beat
        slice_kwargs = dict(extra_kwargs)
        if isinstance(clip_or_buf, AudioClip):
            slice_kwargs["gain_envelope"] = _slice_optional_lane(
                clip_or_buf.gain_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["pan_envelope"] = _slice_optional_lane(
                clip_or_buf.pan_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["pitch_envelope"] = _slice_optional_lane(
                clip_or_buf.pitch_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["fx_envelopes"] = _slice_optional_fx_envelopes(
                clip_or_buf.fx_envelopes, rel_b0, rel_b1, tl
            )
        out_clips.append(
            AudioClip(
                source=src_buf,
                start_beat=clip_beat,
                trim_start_sec=trim_s,
                trim_end_sec=trim_e,
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                **slice_kwargs,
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
        rel_b0 = t0 / tl.seconds_per_beat
        rel_b1 = t1 / tl.seconds_per_beat
        slice_kwargs = dict(extra_kwargs)
        if isinstance(clip_or_buf, AudioClip):
            slice_kwargs["gain_envelope"] = _slice_optional_lane(
                clip_or_buf.gain_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["pan_envelope"] = _slice_optional_lane(
                clip_or_buf.pan_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["pitch_envelope"] = _slice_optional_lane(
                clip_or_buf.pitch_envelope, rel_b0, rel_b1, tl
            )
            slice_kwargs["fx_envelopes"] = _slice_optional_fx_envelopes(
                clip_or_buf.fx_envelopes, rel_b0, rel_b1, tl
            )
        slices.append(
            AudioClip(
                source=src_buf,
                start_beat=clip_beat,
                trim_start_sec=trim_s,
                trim_end_sec=trim_e,
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                declick=bool(declick),
                **slice_kwargs,
            )
        )
    return slices


@dataclass
class PhaseLockedCompGroup:
    """Phase-locked multitrack comp group sharing identical cut/crossfade boundaries.

    Ensures multi-mic recordings (e.g. drum kits, stereo acoustic pairs) switch
    takes at identical sample boundaries and optionally propagates warp markers
    from ``q_reference_track`` across all member tracks.
    """

    name: str
    track_names: list[str]
    comp_regions: list[CompRegion] = field(default_factory=list)
    default_crossfade_ms: float = 15.0
    phase_locked: bool = True
    q_reference_track: str | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ParameterValidationError(
                "PhaseLockedCompGroup.name must be non-empty.",
                parameter="name",
                value=self.name,
            )
        if isinstance(self.track_names, (str, bytes)):
            raise TypeValidationError(
                "PhaseLockedCompGroup.track_names must be a sequence of track names, not a string."
            )
        cleaned = [str(t).strip() for t in self.track_names if str(t).strip()]
        if not cleaned:
            raise ParameterValidationError(
                "PhaseLockedCompGroup.track_names must contain at least one track name.",
                parameter="track_names",
                value=self.track_names,
            )
        # Preserve order while deduplicating
        self.track_names = list(dict.fromkeys(cleaned))
        if (
            not math.isfinite(float(self.default_crossfade_ms))
            or float(self.default_crossfade_ms) < 0.0
        ):
            raise ParameterValidationError(
                f"default_crossfade_ms must be >= 0, got {self.default_crossfade_ms}",
                parameter="default_crossfade_ms",
                value=self.default_crossfade_ms,
            )
        self.default_crossfade_ms = float(self.default_crossfade_ms)
        self.phase_locked = bool(self.phase_locked)
        if self.q_reference_track is not None:
            ref = str(self.q_reference_track).strip()
            if ref not in self.track_names:
                raise ParameterValidationError(
                    f"q_reference_track {ref!r} must be one of track_names {self.track_names}.",
                    parameter="q_reference_track",
                    value=ref,
                )
            self.q_reference_track = ref

    def add_region(
        self,
        start_beat: float,
        end_beat: float,
        take_index: int,
        *,
        crossfade_ms: float | None = None,
        gain_db: float = 0.0,
        mute: bool = False,
    ) -> CompRegion:
        """Add a shared :class:`CompRegion` synchronized across all member tracks."""
        reg = CompRegion(
            start_beat=float(start_beat),
            end_beat=float(end_beat),
            take_index=int(take_index),
            crossfade_ms=(
                self.default_crossfade_ms
                if crossfade_ms is None
                else float(crossfade_ms)
            ),
            gain_db=float(gain_db),
            mute=bool(mute),
        )
        self.comp_regions.append(reg)
        self.comp_regions.sort(key=lambda r: (float(r.start_beat), float(r.end_beat)))
        return reg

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
        """Alias for :meth:`add_region` aligned with :meth:`TakeLane.add_comp_region`."""
        return self.add_region(
            start_beat,
            end_beat,
            take_index,
            crossfade_ms=crossfade_ms,
            gain_db=gain_db,
            mute=mute,
        )

    def validate(
        self,
        take_lanes: Mapping[str, TakeLane],
        *,
        location: str | None = None,
    ) -> list[ValidationIssue]:
        """Return structured :class:`ValidationIssue` entries aligned with :meth:`TakeLane.validate`."""
        loc = location or f"comp_group:{self.name}"
        issues: list[ValidationIssue] = []
        counts: dict[str, int] = {}
        for tname in self.track_names:
            lane = take_lanes.get(tname)
            if lane is None:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="missing_comp_group_lane",
                        location=f"{loc}.tracks.{tname}",
                        message=f"Missing TakeLane for group member track {tname!r}.",
                        hint=f"Attach a TakeLane for track {tname!r} before flattening.",
                    )
                )
                continue
            counts[tname] = len(lane.takes)
            for idx, reg in enumerate(self.comp_regions):
                if reg.take_index < 0 or reg.take_index >= len(lane.takes):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_comp_take_index",
                            location=f"{loc}.comp_regions[{idx}]",
                            message=(
                                f"Track {tname!r} has {len(lane.takes)} take(s); "
                                f"comp region references take_index={reg.take_index}."
                            ),
                            hint="Add the missing take or update CompRegion.take_index.",
                        )
                    )
        if self.phase_locked and len(set(counts.values())) > 1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="mismatched_phase_locked_takes",
                    location=loc,
                    message=(
                        f"Phase-locked comp group {self.name!r} has mismatched take counts: {counts}."
                    ),
                    hint="Ensure all tracks in a phase-locked comp group have the same number of takes.",
                )
            )
        active = sorted(
            [r for r in self.comp_regions if not r.mute],
            key=lambda r: (r.start_beat, r.end_beat),
        )
        for idx in range(1, len(active)):
            prev = active[idx - 1]
            curr = active[idx]
            if curr.start_beat < prev.end_beat - 1e-9:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="overlapping_comp_regions",
                        location=f"{loc}.comp_regions[{idx}]",
                        message=(
                            f"CompRegion [{curr.start_beat}, {curr.end_beat}) overlaps "
                            f"previous region [{prev.start_beat}, {prev.end_beat})."
                        ),
                        hint="Adjust comp region boundaries so active regions are contiguous.",
                    )
                )
        return issues

    def validate_take_lanes(
        self,
        take_lanes: Mapping[str, TakeLane],
        *,
        strict: bool = False,
    ) -> list[str]:
        """Validate that all member tracks exist in ``take_lanes`` and have compatible takes."""
        issues: list[str] = []
        counts: dict[str, int] = {}
        for tname in self.track_names:
            lane = take_lanes.get(tname)
            if lane is None:
                issues.append(f"Missing TakeLane for group member track {tname!r}.")
                continue
            counts[tname] = len(lane.takes)
            for reg in self.comp_regions:
                if reg.take_index < 0 or reg.take_index >= len(lane.takes):
                    issues.append(
                        f"Track {tname!r} has {len(lane.takes)} take(s); "
                        f"comp region references take_index={reg.take_index}."
                    )
        if self.phase_locked and len(set(counts.values())) > 1:
            issues.append(
                f"Phase-locked comp group {self.name!r} has mismatched take counts: {counts}."
            )
        if strict and issues:
            raise ParameterValidationError(
                "; ".join(issues),
                parameter="take_lanes",
            )
        return issues

    def flatten(
        self,
        take_lanes: Mapping[str, TakeLane],
        timeline: Timeline,
        *,
        quantize_grid_beats: float | None = None,
        quantize_strength: float = 1.0,
    ) -> dict[str, list[AudioClip | PatternClip]]:
        """Flatten all member tracks with synchronized comp regions and optional Q-reference warp."""
        self.validate_take_lanes(take_lanes, strict=True)

        # Optional phase-locked warp propagation from q_reference_track
        warped_lanes: dict[str, TakeLane] = {}
        if self.q_reference_track is not None and quantize_grid_beats is not None:
            from vibewhl.core.warp import (
                apply_phase_locked_warp,
                quantize_multitrack_warp_markers,
            )

            ref_lane = take_lanes[self.q_reference_track]
            n_takes = len(ref_lane.takes)
            per_track_takes: dict[str, list[AudioClip | PatternClip]] = {
                tname: list(take_lanes[tname].takes) for tname in self.track_names
            }
            for take_idx in range(n_takes):
                ref_clip = per_track_takes[self.q_reference_track][take_idx]
                if not isinstance(ref_clip, AudioClip):
                    continue
                member_bufs: dict[str, AudioBuffer] = {}
                for tname in self.track_names:
                    c = per_track_takes[tname][take_idx]
                    if isinstance(c, AudioClip):
                        if isinstance(c.source, AudioBuffer):
                            member_bufs[tname] = c.source
                        else:
                            member_bufs[tname] = AudioBuffer.load_wav(c.source)
                if len(member_bufs) >= 1 and self.q_reference_track in member_bufs:
                    markers = quantize_multitrack_warp_markers(
                        member_bufs,
                        timeline=timeline,
                        grid=float(quantize_grid_beats),
                        strength=float(quantize_strength),
                        master_key=self.q_reference_track,
                    )
                    if markers:
                        warped = apply_phase_locked_warp(
                            member_bufs,
                            markers,
                            timeline=timeline,
                        )
                        if isinstance(warped, dict):
                            for tname, w_buf in warped.items():
                                orig = per_track_takes[tname][take_idx]
                                if isinstance(orig, AudioClip):
                                    per_track_takes[tname][take_idx] = replace(
                                        orig,
                                        source=w_buf,
                                    )
            for tname in self.track_names:
                orig_lane = take_lanes[tname]
                warped_lanes[tname] = TakeLane(
                    takes=per_track_takes[tname],
                    comp_regions=list(self.comp_regions),
                    default_crossfade_ms=self.default_crossfade_ms,
                    mute=orig_lane.mute,
                    name=orig_lane.name,
                )
        else:
            for tname in self.track_names:
                orig_lane = take_lanes[tname]
                warped_lanes[tname] = TakeLane(
                    takes=list(orig_lane.takes),
                    comp_regions=list(self.comp_regions),
                    default_crossfade_ms=self.default_crossfade_ms,
                    mute=orig_lane.mute,
                    name=orig_lane.name,
                )

        return {
            tname: list(warped_lanes[tname].flatten(timeline=timeline))
            for tname in self.track_names
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "track_names": list(self.track_names),
            "comp_regions": [
                {
                    "start_beat": float(r.start_beat),
                    "end_beat": float(r.end_beat),
                    "take_index": int(r.take_index),
                    "crossfade_ms": (
                        float(r.crossfade_ms) if r.crossfade_ms is not None else None
                    ),
                    "gain_db": float(r.gain_db),
                    "mute": bool(r.mute),
                }
                for r in self.comp_regions
            ],
            "default_crossfade_ms": float(self.default_crossfade_ms),
            "phase_locked": bool(self.phase_locked),
            "q_reference_track": self.q_reference_track,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhaseLockedCompGroup:
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"PhaseLockedCompGroup.from_dict expects a mapping, got {type(data).__name__}."
            )
        if "name" not in data or data["name"] is None:
            raise ParameterValidationError(
                "PhaseLockedCompGroup.from_dict requires a non-empty 'name' field.",
                parameter="name",
                value=None,
            )
        if not isinstance(data["name"], str):
            raise TypeValidationError(
                f"PhaseLockedCompGroup 'name' must be a string, got {type(data['name']).__name__}."
            )
        raw_tracks = data.get("track_names", [])
        if isinstance(raw_tracks, (str, bytes)) or not isinstance(
            raw_tracks, (list, tuple)
        ):
            raise TypeValidationError(
                "PhaseLockedCompGroup 'track_names' must be a list of track names."
            )
        raw_regions = data.get("comp_regions", [])
        if not isinstance(raw_regions, (list, tuple)):
            raise TypeValidationError(
                "PhaseLockedCompGroup 'comp_regions' must be a list of region mappings."
            )
        regions: list[CompRegion] = []
        for idx, r in enumerate(raw_regions):
            if not isinstance(r, Mapping):
                raise TypeValidationError(
                    f"PhaseLockedCompGroup comp_regions[{idx}] must be a mapping."
                )
            for req_key in ("start_beat", "end_beat", "take_index"):
                if req_key not in r or r[req_key] is None:
                    raise ParameterValidationError(
                        f"PhaseLockedCompGroup comp_regions[{idx}] missing required field {req_key!r}.",
                        parameter=req_key,
                        value=None,
                    )
            try:
                sb = float(r["start_beat"])
                eb = float(r["end_beat"])
                raw_ti = r["take_index"]
                if isinstance(raw_ti, bool) or not isinstance(raw_ti, int):
                    raise TypeValidationError(
                        f"comp_regions[{idx}].take_index must be an int, got {type(raw_ti).__name__}."
                    )
                cf = (
                    float(r["crossfade_ms"])
                    if r.get("crossfade_ms") is not None
                    else None
                )
                gdb = float(r.get("gain_db", 0.0))
            except (TypeError, ValueError) as exc:
                raise ParameterValidationError(
                    f"Invalid numeric value in comp_regions[{idx}]: {exc}",
                    parameter="comp_regions",
                    value=r,
                ) from exc
            regions.append(
                CompRegion(
                    start_beat=sb,
                    end_beat=eb,
                    take_index=raw_ti,
                    crossfade_ms=cf,
                    gain_db=gdb,
                    mute=bool(r.get("mute", False)),
                )
            )
        try:
            def_cf = float(data.get("default_crossfade_ms", 15.0))
        except (TypeError, ValueError) as exc:
            raise ParameterValidationError(
                f"Invalid default_crossfade_ms: {exc}",
                parameter="default_crossfade_ms",
                value=data.get("default_crossfade_ms"),
            ) from exc
        return cls(
            name=data["name"],
            track_names=[str(t) for t in raw_tracks],
            comp_regions=regions,
            default_crossfade_ms=def_cf,
            phase_locked=bool(data.get("phase_locked", True)),
            q_reference_track=(
                str(data["q_reference_track"])
                if data.get("q_reference_track") is not None
                else None
            ),
        )


__all__ = [
    "CompRegion",
    "PhaseLockedCompGroup",
    "TakeLane",
    "split_on_transients",
    "strip_silence",
]
