"""Transactional Session ripple editing mixin (F2)."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vibewhl.core.errors import LookupValidationError, ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionRippleMixin(_SessionMixinHost):
    """Transactional all-tracks and per-track ripple insert/delete editing."""

    def ripple_insert_time(
        self,
        at_beat: float,
        delta_beats: float,
        *,
        tracks: Sequence[str] | None = None,
    ) -> Any:
        """Insert ``delta_beats`` of time starting at ``at_beat`` transactionally.

        When ``tracks`` is ``None`` (all-tracks ripple), shifts clips across all
        tracks, sections, markers, chord lane, key map, track automation lanes,
        timeline tempo points, meter map, and expands ``session.bars``.
        When ``tracks`` is given (per-track ripple), shifts only those tracks'
        clips and per-track automation lanes.
        """
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if at_b < 0.0:
            raise ParameterValidationError(f"at_beat must be >= 0, got {at_beat}")
        if delta_b <= 0.0:
            raise ParameterValidationError(
                f"delta_beats must be > 0, got {delta_beats}"
            )

        target_tracks: set[str] | None = None
        if tracks is not None:
            target_tracks = set()
            for t in tracks:
                if t not in self.tracks:
                    raise LookupValidationError(
                        f"Unknown track {t!r} in ripple_insert_time"
                    )
                target_tracks.add(str(t))

        # Snapshot state for transactional rollback on any failure
        snap_playlist = copy.deepcopy(self.playlist)
        snap_tempo_points = copy.deepcopy(self.tempo_points)
        snap_meter_map = copy.deepcopy(self.meter_map)
        snap_bars = self.bars
        snap_track_clips = {k: copy.deepcopy(v.clips) for k, v in self.tracks.items()}
        snap_track_autos = {
            k: (copy.deepcopy(v.volume_automation), copy.deepcopy(v.pan_automation))
            for k, v in self.tracks.items()
        }
        try:
            self.playlist.insert_time(at_b, delta_b, tracks=target_tracks)
            for t_name, trk in self.tracks.items():
                if target_tracks is not None and t_name not in target_tracks:
                    continue
                if getattr(trk, "_playlist", None) is not self.playlist:
                    for clip in trk.clips:
                        if float(clip.start_beat) >= at_b - 1e-9:
                            clip.start_beat = float(clip.start_beat) + delta_b
                if trk.volume_automation is not None:
                    trk.volume_automation.insert_time(at_b, delta_b)
                if trk.pan_automation is not None:
                    trk.pan_automation.insert_time(at_b, delta_b)

            if target_tracks is None:
                tl = self.timeline
                tl.insert_time(at_b, delta_b)
                self.tempo_points = list(tl.tempo_points)
                self.meter_map = tl.meter_map
                bpb = max(1.0, float(self.beats_per_bar))
                self.bars = float(self.bars) + delta_b / bpb
        except Exception:
            self.playlist = snap_playlist
            self.tempo_points = snap_tempo_points
            self.meter_map = snap_meter_map
            self.bars = snap_bars
            for k, clips in snap_track_clips.items():
                self.tracks[k].clips = clips
            for k, (va, pa) in snap_track_autos.items():
                self.tracks[k].volume_automation = va
                self.tracks[k].pan_automation = pa
            raise
        return self

    def ripple_delete_range(
        self,
        start_beat: float,
        end_beat: float,
        *,
        tracks: Sequence[str] | None = None,
    ) -> Any:
        """Delete ``[start_beat, end_beat)`` and close the gap transactionally."""
        s_b = float(start_beat)
        e_b = float(end_beat)
        if s_b < 0.0 or e_b <= s_b:
            raise ParameterValidationError(
                f"ripple_delete_range requires 0 <= start_beat < end_beat, got [{start_beat}, {end_beat})"
            )
        delta_b = e_b - s_b

        target_tracks: set[str] | None = None
        if tracks is not None:
            target_tracks = set()
            for t in tracks:
                if t not in self.tracks:
                    raise LookupValidationError(
                        f"Unknown track {t!r} in ripple_delete_range"
                    )
                target_tracks.add(str(t))

        snap_playlist = copy.deepcopy(self.playlist)
        snap_tempo_points = copy.deepcopy(self.tempo_points)
        snap_meter_map = copy.deepcopy(self.meter_map)
        snap_bars = self.bars
        snap_track_clips = {k: copy.deepcopy(v.clips) for k, v in self.tracks.items()}
        snap_track_autos = {
            k: (copy.deepcopy(v.volume_automation), copy.deepcopy(v.pan_automation))
            for k, v in self.tracks.items()
        }
        try:
            self.playlist.delete_range(s_b, e_b, tracks=target_tracks)
            for t_name, trk in self.tracks.items():
                if target_tracks is not None and t_name not in target_tracks:
                    continue
                if getattr(trk, "_playlist", None) is not self.playlist:
                    kept: list[Any] = []
                    for clip in trk.clips:
                        c_start = float(clip.start_beat)
                        c_end = float(getattr(clip, "end_beat", c_start))
                        if c_start >= s_b - 1e-9 and c_end <= e_b + 1e-9:
                            continue
                        if c_start >= e_b - 1e-9:
                            clip.start_beat = max(0.0, c_start - delta_b)
                        elif c_start < s_b and c_end > s_b:
                            from vibewhl.core.playlist import AudioClip, PatternClip

                            if (
                                isinstance(clip, (PatternClip, AudioClip))
                                and clip.length_beats is not None
                            ):
                                cut = min(c_end, e_b) - s_b
                                clip.length_beats = max(
                                    1e-4,
                                    float(clip.length_beats) - cut,
                                )
                        kept.append(clip)
                    trk.clips = kept
                if trk.volume_automation is not None:
                    trk.volume_automation.delete_range(s_b, e_b)
                if trk.pan_automation is not None:
                    trk.pan_automation.delete_range(s_b, e_b)

            if target_tracks is None:
                tl = self.timeline
                tl.delete_range(s_b, e_b)
                self.tempo_points = list(tl.tempo_points)
                self.meter_map = tl.meter_map
                bpb = max(1.0, float(self.beats_per_bar))
                self.bars = max(0.25, float(self.bars) - delta_b / bpb)
        except Exception:
            self.playlist = snap_playlist
            self.tempo_points = snap_tempo_points
            self.meter_map = snap_meter_map
            self.bars = snap_bars
            for k, clips in snap_track_clips.items():
                self.tracks[k].clips = clips
            for k, (va, pa) in snap_track_autos.items():
                self.tracks[k].volume_automation = va
                self.tracks[k].pan_automation = pa
            raise
        return self


__all__ = ["_SessionRippleMixin"]
