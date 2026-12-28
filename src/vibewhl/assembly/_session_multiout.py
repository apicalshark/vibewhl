"""Live multi-out instrument routing, validation, and DAG helpers for ``Session``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.playlist import Pattern
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.core.validation import ValidationReport
from vibewhl.instruments.protocol import MultiOutInstrumentProtocol
from vibewhl.theory._suggestions import format_unknown_name_error

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session, Track


def is_live_multiout_track(track: Track) -> bool:
    """Return True if ``track`` owns a live ``MultiOutInstrumentProtocol`` with explicit targets or sends."""
    inst = getattr(track, "instrument", None)
    if inst is None or not isinstance(inst, MultiOutInstrumentProtocol):
        return False
    return bool(inst.multiout_targets() or inst.multiout_sends())


def collect_multiout_dag_edges(session: Session) -> list[tuple[str, str]]:
    """Return ``(track_name, bus_name)`` DAG edges implied by live multi-out instruments."""
    edges: list[tuple[str, str]] = []
    for t_name, track in session.tracks.items():
        if not is_live_multiout_track(track):
            continue
        inst = track.instrument
        assert isinstance(inst, MultiOutInstrumentProtocol)
        for target in inst.multiout_targets():
            if target != "master" and target in session.buses:
                edges.append((t_name, target))
        for send_map in inst.multiout_sends().values():
            for send_target in send_map:
                if send_target != "master" and send_target in session.buses:
                    edges.append((t_name, send_target))
    return edges


def validate_multiout_tracks(
    session: Session,
    report: ValidationReport,
    non_aux_buses: list[str],
    all_buses: list[str],
) -> None:
    """Validate that live multi-out instrument bus targets and sends exist and are valid."""
    for name, track in session.tracks.items():
        inst = getattr(track, "instrument", None)
        if inst is None or not isinstance(inst, MultiOutInstrumentProtocol):
            continue
        if (
            is_live_multiout_track(track)
            and track.fx is not None
            and getattr(track.fx, "_stages", None)
        ):
            report.add_warning(
                code="multiout_track_insert_fx",
                location=f"track:{name}.fx",
                message=(
                    f"Live multi-out track '{name}' has insert FX; each routed stem "
                    "will be processed independently through the track insert chain."
                ),
                hint=(
                    "For bus-level glue across all stems, place insert FX on the "
                    "destination buses instead of the multi-out track."
                ),
            )
        for target in inst.multiout_targets():
            if target == "master":
                continue
            if target not in session.buses:
                avail = ", ".join(["master", *non_aux_buses])
                report.add_error(
                    code="unknown_multiout_bus",
                    location=f"track:{name}.instrument.output_bus",
                    message=format_unknown_name_error(
                        f"Multi-out track '{name}' routes a stem to unknown bus",
                        target,
                        ["master", *non_aux_buses],
                    ),
                    hint=f"Call add_bus('{target}') or route to one of: {avail}.",
                )
            elif session.buses[target].is_aux:
                avail = ", ".join(["master", *non_aux_buses])
                report.add_error(
                    code="aux_multiout_bus_target",
                    location=f"track:{name}.instrument.output_bus",
                    message=(
                        f"Multi-out track '{name}' cannot route a stem's main output "
                        f"to aux bus '{target}'."
                    ),
                    hint=(
                        f"Send to '{target}' via pad/layer sends and set output_bus "
                        f"to one of: {avail}."
                    ),
                )
        for stem_bus, send_map in inst.multiout_sends().items():
            for send_target in send_map:
                if send_target not in session.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_multiout_send",
                        location=f"track:{name}.instrument.sends.{stem_bus}.{send_target}",
                        message=format_unknown_name_error(
                            f"Multi-out track '{name}' stem '{stem_bus}' sends to unknown bus",
                            send_target,
                            all_buses,
                        ),
                        hint=(
                            f"Call add_aux('{send_target}') / add_bus('{send_target}') "
                            f"or choose from: {avail}."
                        ),
                    )


def render_live_multiout_stems(
    session: Session,
    track: Track,
    tl: Timeline,
    total_samples: int,
    param_curves: dict[tuple[str, str, str, Any], np.ndarray],
) -> dict[str, AudioBuffer] | None:
    """Render a live multi-out instrument track into ``{bus_name: AudioBuffer}`` stems."""
    if not is_live_multiout_track(track):
        return None
    inst = track.instrument
    assert isinstance(inst, MultiOutInstrumentProtocol)

    total_beats = tl.bars_to_beats(session.bars)
    all_notes, all_cc, all_pb = session._resolve_track_midi_events(
        track, tl, total_beats=total_beats
    )

    synth_auto = {
        str(extra): curve
        for (k, o, cat, extra), curve in param_curves.items()
        if k == "track" and o == track.name and cat == "synth"
    }

    stems = inst.render_stems(
        all_notes,
        timeline=tl,
        duration_seconds=float(total_samples) / float(SAMPLE_RATE),
        tail_seconds=0.0,
        default_bus=track.bus,
        cc_events=all_cc or None,
        pitch_bends=all_pb or None,
        tuning=track.tuning if track.tuning is not None else session.tuning,
        param_automation=synth_auto or None,
    )
    return {bus_name: buf.pad_or_trim(total_samples) for bus_name, buf in stems.items()}


def route_live_multiout_stems(
    session: Session,
    track: Track,
    node_name: str,
    stems: dict[str, AudioBuffer],
    *,
    total: int,
    is_audible: bool,
    active_buses: set[str],
    audible_buses: set[str] | None,
    tracks_to_master: set[str],
    bus_accum: dict[str, np.ndarray],
    mix_raw_arr: np.ndarray,
    rendered_stems: dict[str, AudioBuffer],
    accum_inplace: Callable[..., None],
    pdc_plan: dict[str, Any] | None = None,
) -> None:
    """Accumulate live multi-out stems and per-stem sends into Session buses/master."""
    from vibewhl.assembly._session_pdc import pdc_bus_delta, pdc_master_delta

    inst = track.instrument
    sends_map = (
        inst.multiout_sends() if isinstance(inst, MultiOutInstrumentProtocol) else {}
    )
    t_lat = (
        int(pdc_plan["track_out_lat"].get(node_name, 0))
        if pdc_plan is not None and pdc_plan.get("max_graph_lat", 0) > 0
        else 0
    )
    for target_bus, stem_buf in stems.items():
        aligned_stem = stem_buf.pad_or_trim(total)
        rendered_stems[f"{node_name}:{target_bus}"] = aligned_stem

        # Route per-stem aux sends if configured on the instrument pads/layers.
        for send_target, gain_db in sends_map.get(target_bus, {}).items():
            if send_target not in session.buses:
                continue
            if session._is_effectively_muted("bus", send_target):
                continue
            if send_target in active_buses and (
                is_audible
                or (audible_buses is not None and send_target not in audible_buses)
            ):
                scaled = aligned_stem.apply_gain_db(float(gain_db))
                off = (
                    pdc_bus_delta(pdc_plan, send_target, t_lat)
                    if pdc_plan is not None
                    else 0
                )
                if off > 0:
                    accum_inplace(bus_accum[send_target], scaled, off)
                else:
                    accum_inplace(bus_accum[send_target], scaled)

        if target_bus == "master":
            if node_name in tracks_to_master:
                off = pdc_master_delta(pdc_plan, t_lat) if pdc_plan is not None else 0
                if off > 0:
                    accum_inplace(mix_raw_arr, aligned_stem, off)
                else:
                    accum_inplace(mix_raw_arr, aligned_stem)
        elif target_bus in session.buses:
            if session.buses[target_bus].is_aux:
                raise ParameterValidationError(
                    f"Multi-out track '{node_name}' cannot route main output to Aux bus '{target_bus}'."
                )
            if target_bus in active_buses and (
                is_audible
                or (audible_buses is not None and target_bus not in audible_buses)
            ):
                off = (
                    pdc_bus_delta(pdc_plan, target_bus, t_lat)
                    if pdc_plan is not None
                    else 0
                )
                if off > 0:
                    accum_inplace(bus_accum[target_bus], aligned_stem, off)
                else:
                    accum_inplace(bus_accum[target_bus], aligned_stem)
        else:
            raise ParameterValidationError(
                f"Multi-out track '{node_name}' routes a stem to unknown Bus '{target_bus}'."
            )


def try_render_and_route_multiout(
    session: Session,
    track: Track,
    node_name: str,
    tl: Timeline,
    total: int,
    param_curves: dict[tuple[str, str, str, Any], np.ndarray],
    *,
    audible_tracks: set[str] | None,
    active_buses: set[str],
    audible_buses: set[str] | None,
    tracks_to_master: set[str],
    bus_accum: dict[str, np.ndarray],
    mix_raw_arr: np.ndarray,
    rendered_post_fx: dict[str, AudioBuffer],
    rendered_stems: dict[str, AudioBuffer],
    accum_inplace: Callable[..., None],
    apply_channel_strip: Callable[
        [AudioBuffer],
        tuple[
            AudioBuffer,
            AudioBuffer,
            AudioBuffer,
            AudioBuffer | None,
            AudioBuffer | None,
        ],
    ]
    | None = None,
    route_track_sends: Callable[
        [AudioBuffer, AudioBuffer | None, AudioBuffer | None, AudioBuffer], None
    ]
    | None = None,
    pdc_plan: dict[str, Any] | None = None,
) -> bool:
    """If ``track`` is a live multi-out instrument, render & route its stems and return True."""
    stems = render_live_multiout_stems(session, track, tl, total, param_curves)
    if stems is None:
        return False
    processed_stems: dict[str, AudioBuffer] = {}
    summed = np.zeros((CHANNELS, total), dtype=np.float32)
    summed_post_fx = np.zeros((CHANNELS, total), dtype=np.float32)
    for target_bus, s_buf in stems.items():
        if apply_channel_strip is not None:
            (
                stem_aligned,
                stem_post_fx,
                stem_pre_fx,
                stem_pre_fader,
                stem_unpanned,
            ) = apply_channel_strip(s_buf)
            processed_stems[target_bus] = stem_aligned
            accum_inplace(summed, stem_aligned)
            accum_inplace(summed_post_fx, stem_post_fx)
            if route_track_sends is not None:
                route_track_sends(
                    stem_aligned, stem_pre_fader, stem_unpanned, stem_pre_fx
                )
        else:
            processed_stems[target_bus] = s_buf
            accum_inplace(summed, s_buf)
            accum_inplace(summed_post_fx, s_buf)
    sum_buf = AudioBuffer(summed)
    rendered_post_fx[node_name] = AudioBuffer(summed_post_fx)
    rendered_stems[node_name] = sum_buf
    is_audible = audible_tracks is None or node_name in audible_tracks
    route_live_multiout_stems(
        session,
        track,
        node_name,
        processed_stems,
        total=total,
        is_audible=is_audible,
        active_buses=active_buses,
        audible_buses=audible_buses,
        tracks_to_master=tracks_to_master,
        bus_accum=bus_accum,
        mix_raw_arr=mix_raw_arr,
        rendered_stems=rendered_stems,
        accum_inplace=accum_inplace,
        pdc_plan=pdc_plan,
    )
    return True


def add_drum_kit_impl(
    session: Session,
    name: str,
    kit: Any,
    notes: Sequence[NoteEvent] | Pattern | None = None,
    *,
    default_bus: str | None = None,
    parent_bus: str | None = None,
    per_pad: bool = False,
    create_buses: bool = True,
    gain_db: float = 0.0,
    pan: float = 0.0,
    tail_seconds: float = 0.0,
) -> dict[str, Track]:
    """Attach a ``DrumKit`` to ``Session`` in live PatternClip mode (``notes=None``) or static stem mode."""
    render_stems = getattr(kit, "render_stems", None)
    if not callable(render_stems):
        raise TypeValidationError(
            f"add_drum_kit() expects a DrumKit with render_stems(), got {type(kit).__name__}"
        )

    eff_default_bus = default_bus or name

    if (
        create_buses
        and parent_bus
        and parent_bus != "master"
        and parent_bus not in session.buses
    ):
        session.add_bus(parent_bus)

    # Live multi-out PatternClip mode when notes is None.
    if notes is None:
        targets = (
            list(kit.multiout_targets())
            if isinstance(kit, MultiOutInstrumentProtocol)
            else []
        )
        all_needed = [eff_default_bus, *targets]
        if create_buses:
            for b_name in all_needed:
                if b_name != "master" and b_name not in session.buses:
                    out_bus = (
                        parent_bus if (parent_bus and parent_bus != b_name) else None
                    )
                    session.add_bus(b_name, output_bus=out_bus)
        live_track = session.add_track(
            name,
            instrument=kit,
            trim_db=gain_db,
            pan=pan,
            bus=eff_default_bus,
        )
        return {name: live_track}

    # Static pre-rendered stems mode (backward-compatible).
    if isinstance(notes, Pattern):
        note_list: list[NoteEvent] = list(notes.notes)
    else:
        note_list = list(notes)

    tl = session.timeline
    total_beats = float(session.bars) * float(tl.beats_per_bar)
    stems: dict[str, AudioBuffer] = render_stems(
        note_list,
        timeline=tl,
        duration_beats=total_beats,
        tail_seconds=tail_seconds,
        default_bus=eff_default_bus,
        per_pad=per_pad,
    )

    created_tracks: dict[str, Track] = {}
    for bus_name, stem_buf in stems.items():
        if create_buses and bus_name != "master" and bus_name not in session.buses:
            out_bus = parent_bus if (parent_bus and parent_bus != bus_name) else None
            session.add_bus(bus_name, output_bus=out_bus)
        track_name = bus_name if bus_name == name else f"{name}_{bus_name}"
        created_tracks[bus_name] = session.add_track(
            track_name,
            stem_buf,
            trim_db=gain_db,
            pan=pan,
            bus=bus_name,
        )
    return created_tracks
