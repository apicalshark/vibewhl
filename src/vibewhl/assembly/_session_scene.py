"""Dedicated helper for applying a ``SceneMatrix`` arrangement to a ``Session``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from vibewhl.core.errors import TypeValidationError
from vibewhl.core.scene_matrix import CompiledSceneMatrix, SceneMatrix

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
    from typing import Any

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
