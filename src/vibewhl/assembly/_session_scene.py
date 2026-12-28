"""Dedicated helper for applying a ``SceneMatrix`` arrangement to a ``Session``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import vibewhl.assembly._session_mix_helpers as _mix_h
from vibewhl.core.errors import TypeValidationError
from vibewhl.core.scene_matrix import CompiledSceneMatrix, SceneMatrix
from vibewhl.core.timeline import Timeline

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vibewhl.assembly.session import Session
    from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent


def apply_scene_matrix_to_session(
    session: Session,
    matrix: SceneMatrix | CompiledSceneMatrix,
    *,
    bars: float | None = None,
    start_scene: int = 0,
    seed: int = 0,
    replace_clips: bool = True,
    update_bars: bool = True,
    apply_tempo: bool = True,
    apply_meter: bool = True,
) -> CompiledSceneMatrix:
    """Compile (if needed) and apply a ``SceneMatrix`` arrangement to ``session``.

    Places compiled clips onto matching tracks and ``session.playlist``, installs
    compiled ``SectionsLane`` markers, and optionally updates ``session.tempo_points``,
    ``session.bpm``, ``session.meter_map``, ``session.beats_per_bar``, and ``session.bars``.
    """
    if isinstance(matrix, SceneMatrix):
        eff_bars = float(session.bars) if bars is None else float(bars)
        default_meter: tuple[int, int] | None = None
        if session.meter_map is not None and session.meter_map.changes:
            first_mc = session.meter_map.changes[0]
            default_meter = (int(first_mc.numerator), int(first_mc.denominator))
        else:
            default_meter = (int(session.beats_per_bar), 4)
        compiled = matrix.compile_arrangement(
            bars=eff_bars,
            start_scene=start_scene,
            seed=seed,
            default_bpm=float(session.bpm),
            default_meter=default_meter,
        )
    elif isinstance(matrix, CompiledSceneMatrix):
        compiled = matrix
    else:
        raise TypeValidationError(
            "apply_scene_matrix() expects a SceneMatrix or CompiledSceneMatrix",
            expected_type="SceneMatrix | CompiledSceneMatrix",
            actual_type=type(matrix).__name__,
        )

    if replace_clips:
        for track_name in compiled.playlist.clips_by_track:
            session.playlist.clips_by_track.pop(track_name, None)

    for track_name, clip_list in compiled.playlist.clips_by_track.items():
        for clip in clip_list:
            session.playlist.add_clip(track_name, copy.deepcopy(clip))

    session.playlist.sections = copy.deepcopy(compiled.sections)

    if apply_tempo and compiled.tempo_points:
        session.tempo_points = list(compiled.tempo_points)
        if abs(compiled.tempo_points[0][0]) <= 1e-9:
            session.bpm = float(compiled.tempo_points[0][1])

    if apply_meter and compiled.meter_changes:
        meter_map = compiled.to_meter_map()
        if meter_map is not None:
            session.meter_map = meter_map
            first_num, first_den = compiled.meter_changes[0][1]
            if first_den == 4:
                session.beats_per_bar = int(first_num)

    if update_bars and compiled.total_bars > 0.0:
        session.bars = float(compiled.total_bars)

    return compiled


def apply_track_midi_post(
    track: object,
    notes: Sequence[NoteEvent],
    cc_events: Sequence[CCEvent],
    pitch_bends: Sequence[PitchBendEvent],
    sections: object,
    key_resolver: object,
    limit: float,
    clip_ctrl: bool,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Apply optional track ``midi_fx`` and ``articulation_map`` to collected MIDI events."""

    from vibewhl.core.playlist import filter_events_for_muted_sections

    t: Any = track
    n_list: list[Any] = list(notes)
    cc_list: list[Any] = list(cc_events)
    pb_list: list[Any] = list(pitch_bends)

    if t.midi_fx is not None:
        n_list, cc_list, pb_list = t.midi_fx.process(
            n_list,
            cc_list,
            pb_list,
            key_resolver=key_resolver,
        )
        n_list, cc_list, pb_list = filter_events_for_muted_sections(
            n_list,
            cc_list,
            pb_list,
            sections,  # type: ignore[arg-type]
        )
        n_list = [e for e in n_list if float(e.start_beat) < limit]
        if clip_ctrl:
            cc_list = [e for e in cc_list if float(e.beat) < limit]
            pb_list = [e for e in pb_list if float(e.beat) < limit]

    art_map = getattr(t, "articulation_map", None)
    if art_map is not None:
        n_list, cc_list = art_map.realize_events(n_list, cc_list)
        n_list = [e for e in n_list if float(e.start_beat) < limit]
        if clip_ctrl:
            cc_list = [e for e in cc_list if float(e.beat) < limit]

    return n_list, cc_list, pb_list


def resolve_track_midi_events(
    session: object,
    track: object,
    tl: object,
    *,
    total_beats: float | None = None,
    clip_controllers: bool = False,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Resolve post-MIDI-FX note, CC, and pitch-bend events for ``track``."""
    from contextlib import nullcontext

    import vibewhl.assembly._session_mix_helpers as _mix_h
    from vibewhl.core.playlist import (
        expand_pattern_clip,
        filter_events_for_muted_sections,
    )

    s: Any = session
    t: Any = track
    timeline: Any = tl
    limit = float(
        total_beats if total_beats is not None else timeline.bars_to_beats(s.bars)
    )
    clip_ctrl = bool(clip_controllers)
    cache = getattr(s, "_render_midi_cache", None)
    cache_lock = getattr(s, "_render_midi_cache_lock", None) or nullcontext()
    cache_key = (t.name, round(limit, 9), clip_ctrl)
    if cache is not None:
        with cache_lock:
            if (hit := cache.get(cache_key)) is not None:
                return hit

    sections = s.playlist.sections
    notes: list[NoteEvent] = []
    cc_events: list[CCEvent] = []
    pitch_bends: list[PitchBendEvent] = []
    for pc in _mix_h.collect_track_pattern_clips(
        s._merged_clips(t), s.playlist, t.name, timeline
    ):
        if (
            pc.mute
            or float(pc.start_beat) >= limit
            or not sections.has_unmuted_overlap(
                float(pc.start_beat), min(float(pc.end_beat), limit)
            )
        ):
            continue
        follow = bool(pc.follow_chords or t.follow_chords)
        n, cc, bends = expand_pattern_clip(
            pc,
            chord_lane=s.playlist.chord_lane if follow else None,
            follow_chords=follow,
            key_map=s.playlist.key_map,
            follow_key=bool(pc.follow_key or t.follow_key),
            key_mode=pc.key_mode if pc.follow_key else t.key_mode,
            track_name=t.name,
            meter_map=timeline.meter_map,
            groove_pool=getattr(s, "grooves", None),
        )
        n, cc, bends = filter_events_for_muted_sections(n, cc, bends, sections)
        notes.extend(e for e in n if float(e.start_beat) < limit)
        cc_events.extend(e for e in cc if not clip_ctrl or float(e.beat) < limit)
        pitch_bends.extend(e for e in bends if not clip_ctrl or float(e.beat) < limit)
    if notes:
        notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        if hasattr(s, "_apply_track_groove_to_notes"):
            notes = s._apply_track_groove_to_notes(t, notes, timeline)
            notes = [e for e in notes if float(e.start_beat) < limit]
    if t.midi_fx is not None or t.articulation_map is not None:
        notes, cc_events, pitch_bends = apply_track_midi_post(
            t,
            notes,
            cc_events,
            pitch_bends,
            sections,
            s.playlist.key_map.key_at,
            limit,
            clip_ctrl,
        )
    result = (notes, cc_events, pitch_bends)
    if cache is not None:
        with cache_lock:
            cache[cache_key] = result
    return result


def resolve_track_aftertouch_events(
    session: Any,
    track: Any,
    tl: Timeline,
    *,
    total_beats: float | None = None,
    clip_controllers: bool = False,
) -> tuple[list[Any], list[Any]]:
    """Resolve clip-offset and muted-section-filtered channel & polyphonic aftertouch for ``track``."""
    from vibewhl.core.playlist import (
        expand_pattern_clip_aftertouch,
        filter_aftertouch_for_muted_sections,
    )

    s: Any = session
    t: Any = track
    timeline: Any = tl
    limit = float(
        total_beats if total_beats is not None else timeline.bars_to_beats(s.bars)
    )
    clip_ctrl = bool(clip_controllers)
    sections = s.playlist.sections
    at_events: list[Any] = []
    poly_events: list[Any] = []
    for pc in _mix_h.collect_track_pattern_clips(
        s._merged_clips(t), s.playlist, t.name, timeline
    ):
        if (
            pc.mute
            or float(pc.start_beat) >= limit
            or not sections.has_unmuted_overlap(
                float(pc.start_beat), min(float(pc.end_beat), limit)
            )
        ):
            continue
        at, poly = expand_pattern_clip_aftertouch(pc)
        at, poly = filter_aftertouch_for_muted_sections(at, poly, sections)
        at_events.extend(e for e in at if not clip_ctrl or float(e.beat) < limit)
        poly_events.extend(e for e in poly if not clip_ctrl or float(e.beat) < limit)
    at_events.sort(key=lambda e: float(e.beat))
    poly_events.sort(key=lambda e: (float(e.beat), int(e.pitch)))
    return at_events, poly_events
