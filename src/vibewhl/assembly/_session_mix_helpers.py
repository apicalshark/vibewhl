"""Shared helper functions extracted from session mix-graph, track, and validation modules."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.assembly._session_models import SendRoute, _normalize_sends
from vibewhl.core.automation import (
    AutomationLane,
    apply_gain_db_curve,
    apply_pan_automation,
    apply_pan_curve,
    apply_width_automation,
    apply_width_curve,
)
from vibewhl.core.buffer import CHANNELS, AudioBuffer, PanLaw, PanMode
from vibewhl.core.errors import validate_finite_float
from vibewhl.core.playlist import Clip, PatternClip
from vibewhl.core.timeline import NoteEvent, Timeline

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session


def _clone_clip_for_attachment(clip: Clip) -> Clip:
    """Clone a Clip on attachment while preserving FL-style shared Pattern identity."""
    if isinstance(clip, PatternClip):
        memo: dict[int, Any] = {id(clip.pattern): clip.pattern}
        return copy.deepcopy(clip, memo)
    return copy.deepcopy(clip)


def apply_static_gain_db_helper(
    buf: AudioBuffer, parameter: str, gain_db: float
) -> AudioBuffer:
    """Validate finiteness and apply static dB gain when non-zero."""
    val = validate_finite_float(parameter, gain_db)
    if abs(val) > 1e-12:
        return buf.apply_gain_db(val)
    return buf


def apply_width_only_helper(
    buf: AudioBuffer,
    w_curve: np.ndarray | None,
    static_width: float,
    tl: Timeline,
    *,
    width_automation: AutomationLane | None = None,
) -> AudioBuffer:
    """Apply stereo width modulation, automation, or static width."""
    if w_curve is not None:
        return apply_width_curve(buf, w_curve)
    if width_automation is not None:
        return apply_width_automation(buf, width_automation, tl)
    width_val = validate_finite_float("width", static_width, min_value=0.0)
    if abs(width_val - 1.0) > 1e-6:
        return buf.apply_width(width_val)
    return buf


def apply_width_pan_helper(
    buf: AudioBuffer,
    w_curve: np.ndarray | None,
    p_curve: np.ndarray | None,
    static_width: float,
    static_pan: float,
    tl: Timeline,
    default_pan_law: PanLaw,
    *,
    pan_automation: AutomationLane | None = None,
    width_automation: AutomationLane | None = None,
    pan_mode: PanMode = "balance",
    pan_law: PanLaw | None = None,
    pan_l: float | np.ndarray = -1.0,
    pan_r: float | np.ndarray = 1.0,
) -> AudioBuffer:
    """Apply width followed by pan modulation, automation, or static pan."""
    buf = apply_width_only_helper(
        buf, w_curve, static_width, tl, width_automation=width_automation
    )
    eff_law: PanLaw = pan_law if pan_law is not None else default_pan_law
    has_dual_curves = isinstance(pan_l, np.ndarray) or isinstance(pan_r, np.ndarray)
    if p_curve is not None:
        return apply_pan_curve(
            buf,
            p_curve,
            mode=pan_mode,
            pan_law=eff_law,
            pan_l=pan_l,
            pan_r=pan_r,
        )
    if pan_automation is not None:
        return apply_pan_automation(
            buf,
            pan_automation,
            tl,
            mode=pan_mode,
            pan_law=eff_law,
            pan_l=pan_l,
            pan_r=pan_r,
        )
    pan_val = validate_finite_float("pan", static_pan, min_value=-1.0, max_value=1.0)
    if has_dual_curves:
        from vibewhl.core.buffer import apply_stereo_pan_array

        return AudioBuffer(
            apply_stereo_pan_array(
                buf.data,
                pan_val,
                mode=pan_mode,
                pan_law=eff_law,
                pan_l=pan_l,
                pan_r=pan_r,
            )
        )
    if (
        abs(pan_val) > 1e-6
        or pan_mode == "dual"
        or (pan_mode == "balance" and eff_law not in ("-3db_compensated", "0db"))
    ):
        return buf.apply_pan(
            pan_val,
            mode=pan_mode,
            pan_law=eff_law,
            pan_l=float(pan_l),
            pan_r=float(pan_r),
        )
    return buf


def split_notes_by_keymap_tuning(
    notes: list[NoteEvent],
    track_tuning: Any,
    session_tuning: Any,
    key_map: Any,
) -> list[tuple[Any, list[NoteEvent]]]:
    """Partition notes into contiguous spans sharing an effective tuning system."""
    if track_tuning is not None:
        return [(track_tuning, notes)]
    km_markers = key_map.markers if hasattr(key_map, "markers") else list(key_map)
    if not any(m.tuning is not None for m in km_markers):
        return [(session_tuning, notes)]

    sorted_markers = sorted(km_markers, key=lambda m: float(m.start_beat))
    tuning_spans: list[tuple[Any, list[NoteEvent]]] = []
    for note in notes:
        active_marker = None
        nb = float(note.start_beat)
        for m in sorted_markers:
            if float(m.start_beat) <= nb + 1e-9:
                active_marker = m
            else:
                break
        eff_tuning = (
            active_marker.tuning
            if active_marker is not None and active_marker.tuning is not None
            else session_tuning
        )
        same_as_prev = False
        if tuning_spans:
            prev_tuning = tuning_spans[-1][0]
            if eff_tuning is prev_tuning:
                same_as_prev = True
            else:
                try:
                    same_as_prev = bool(eff_tuning == prev_tuning)
                except (TypeError, ValueError):
                    same_as_prev = False
        if same_as_prev:
            tuning_spans[-1][1].append(note)
        else:
            tuning_spans.append((eff_tuning, [note]))
    return tuning_spans


def warn_unsupported_note_expressions(
    report: Any,
    track_name: str,
    instrument: Any,
    live_pattern_clips: list[Any],
) -> None:
    """Emit a validation warning if active per-note expressions are unsupported."""
    from vibewhl.core.playlist import PatternClip
    from vibewhl.instruments.protocol import note_active_expressions

    active_exprs: set[str] = set()
    for clip in live_pattern_clips:
        if isinstance(clip, PatternClip):
            for note in clip.pattern.notes:
                active_exprs.update(note_active_expressions(note))
    if not active_exprs:
        return
    sup_fn = getattr(instrument, "supported_note_expressions", None)
    supported = set(sup_fn()) if callable(sup_fn) else set()
    unsupported = sorted(active_exprs - supported)
    if unsupported:
        report.add_warning(
            code="unsupported_note_expression",
            location=f"track:{track_name}.instrument",
            message=(
                f"Track '{track_name}' ({type(instrument).__name__}) does not "
                f"support active per-note expression field(s): "
                f"{', '.join(unsupported)}."
            ),
            hint=(
                "Switch to an ExpressiveInstrumentMixin engine or implement "
                "supported_note_expressions() on this custom instrument."
            ),
        )


def apply_send_gain_helper(
    src: AudioBuffer,
    curve: np.ndarray | None,
    pan_curve: np.ndarray | None,
    route: Any,
    default_pan_law: PanLaw,
) -> AudioBuffer:
    """Apply send gain and send pan (modulated or static) to a send tap buffer."""
    if curve is not None:
        c64 = curve.astype(np.float64)
        gain = np.where(
            np.isfinite(c64) & (c64 > -120.0), np.power(10.0, c64 / 20.0), 0.0
        )
        out = AudioBuffer(
            (src.data.astype(np.float64) * gain[np.newaxis, :]).astype(np.float32)
        )
    elif curve is None:
        gain_val = validate_finite_float("SendRoute.gain_db", route.gain_db)
        if gain_val <= -120.0:
            return AudioBuffer.silence(src.num_samples)
        if abs(gain_val) > 1e-12:
            out = src.apply_gain_db(gain_val)
        else:
            out = src
    eff_send_law: PanLaw = (
        route.pan_law if route.pan_law is not None else default_pan_law
    )
    if pan_curve is not None:
        return apply_pan_curve(
            out,
            pan_curve,
            mode=route.pan_mode,
            pan_law=eff_send_law,
            pan_l=route.pan_l,
            pan_r=route.pan_r,
        )
    if (
        route.pan is not None
        or route.pan_mode == "dual"
        and (route.pan_l is not None or route.pan_r is not None)
    ):
        return out.apply_pan(
            0.0 if route.pan is None else route.pan,
            mode=route.pan_mode,
            pan_law=eff_send_law,
            pan_l=route.pan_l,
            pan_r=route.pan_r,
        )
    return out


def accumulate_buffer_into(
    acc: np.ndarray, total: int, src_buf: AudioBuffer, offset_samples: int
) -> None:
    """Accumulate ``src_buf`` into ``acc`` at ``offset_samples`` with bounds clamping."""
    if src_buf.num_samples == 0:
        return
    off = int(offset_samples)
    if off >= total:
        return
    src_start = max(0, -off)
    dst_start = max(0, off)
    count = min(src_buf.num_samples - src_start, total - dst_start)
    if count > 0:
        acc[:, dst_start : dst_start + count] += src_buf.data[
            :, src_start : src_start + count
        ]


def validate_session_tuning(report: Any, tuning: Any) -> None:
    """Validate optional session-level tuning object."""
    if tuning is None:
        return
    has_note_to_hz = callable(getattr(tuning, "note_to_hz", None))
    if not has_note_to_hz and not callable(tuning):
        report.add_error(
            code="invalid_tuning",
            location="tuning",
            message=(
                "Session 'tuning' must expose a callable .note_to_hz(pitch) "
                f"method or be a callable(pitch)->hz, got {type(tuning).__name__}."
            ),
            hint=(
                "Pass a TuningSystem (e.g. TuningSystem.preset('24-TET')), "
                "an object implementing TuningProtocol, a callable(midi_note)->hz, or None."
            ),
        )


def collect_track_audio_clips(
    clips: list[Any], playlist: Any, track_name: str, tl: Any
) -> list[Any]:
    """Collect track AudioClips plus live-resolved TakeLane comp clips."""
    from vibewhl.core.playlist import AudioClip

    audio_clips = [c for c in clips if isinstance(c, AudioClip)]
    take_lane = (
        playlist.take_lane_for(track_name)
        if hasattr(playlist, "take_lane_for")
        else None
    )
    if take_lane is not None:
        audio_clips.extend(take_lane.flatten(timeline=tl))
        audio_clips.sort(key=lambda c: float(c.start_beat))
    return audio_clips


def validate_take_lanes(playlist: Any, report: Any) -> None:
    """Validate any TakeLanes registered on the Session playlist."""
    take_lanes = getattr(playlist, "take_lanes", None)
    if not isinstance(take_lanes, dict):
        return
    for track_name, lane in take_lanes.items():
        val_fn = getattr(lane, "validate", None)
        if callable(val_fn):
            report.extend(val_fn(location=f"playlist.take_lanes[{track_name!r}]"))


def validate_session_mix_params_helper(session: Any, report: Any) -> None:
    """Defensively validate finiteness & bounds of Session/Track/Bus/VCA/Send/Sidechain mix params."""
    from vibewhl.core.errors import (
        ParameterValidationError,
        validate_finite_float,
        validate_optional_finite_float,
    )
    from vibewhl.core.routing_types import _normalize_sends

    def _chk(
        location: str,
        name: str,
        value: Any,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        strictly_positive: bool = False,
        optional: bool = False,
    ) -> None:
        try:
            fn = validate_optional_finite_float if optional else validate_finite_float
            fn(
                name,
                value,
                min_value=min_value,
                max_value=max_value,
                strictly_positive=strictly_positive,
                location=location,
            )
        except ParameterValidationError as exc:
            report.add_error(
                code="invalid_mix_parameter",
                location=location,
                message=str(exc),
                hint=exc.hint or f"Set {name} to a valid finite number.",
            )

    _chk("session.master_gain_db", "Session.master_gain_db", session.master_gain_db)
    _chk(
        "session.master_width",
        "Session.master_width",
        session.master_width,
        min_value=0.0,
    )
    for v_name, vca in session.vca_groups.items():
        _chk(f"vca:{v_name}.fader_db", "VCAGroup.fader_db", vca.fader_db)

    for kind, mapping in (("track", session.tracks), ("bus", session.buses)):
        label = "Track" if kind == "track" else "Bus"
        for name, obj in mapping.items():
            _chk(f"{kind}:{name}.trim_db", f"{label}.trim_db", obj.trim_db)
            _chk(f"{kind}:{name}.fader_db", f"{label}.fader_db", obj.fader_db)
            _chk(f"{kind}:{name}.width", f"{label}.width", obj.width, min_value=0.0)
            for pan_attr in ("pan", "pan_l", "pan_r"):
                _chk(
                    f"{kind}:{name}.{pan_attr}",
                    f"{label}.{pan_attr}",
                    getattr(obj, pan_attr),
                    min_value=-1.0,
                    max_value=1.0,
                )
            try:
                sends = _normalize_sends(obj.sends)
            except (TypeError, ValueError):
                sends = {}
            for send in sends.values():
                _chk(
                    f"{kind}:{name}.sends.{send.target}.gain_db",
                    "SendRoute.gain_db",
                    send.gain_db,
                )

    for idx, route in enumerate(session.sidechains):
        _chk(
            f"sidechain[{idx}].threshold_db",
            "SidechainRoute.threshold_db",
            route.threshold_db,
        )
        for pos_attr in ("ratio", "attack_ms", "release_ms", "freq_hz", "q"):
            _chk(
                f"sidechain[{idx}].{pos_attr}",
                f"SidechainRoute.{pos_attr}",
                getattr(route, pos_attr),
                strictly_positive=True,
            )
        for nn_attr in ("max_depth_db", "max_cut_db"):
            _chk(
                f"sidechain[{idx}].{nn_attr}",
                f"SidechainRoute.{nn_attr}",
                getattr(route, nn_attr),
                min_value=0.0,
            )
        for opt_hz in ("low_hz", "high_hz", "key_hp_hz", "key_lp_hz"):
            _chk(
                f"sidechain[{idx}].{opt_hz}",
                f"SidechainRoute.{opt_hz}",
                getattr(route, opt_hz),
                strictly_positive=True,
                optional=True,
            )


def lookup_send_curve(
    param_curves: dict[tuple[Any, ...], np.ndarray],
    owner_kind: str,
    owner: str,
    category: str,
    target: str,
) -> np.ndarray | None:
    """Look up a send or send_pan modulation curve with case-insensitive target fallback."""
    curve = param_curves.get((owner_kind, owner, category, target))
    if curve is not None:
        return curve
    low = str(target).lower()
    for (k, o, cat, extra), arr in param_curves.items():
        if (
            k == owner_kind
            and o == owner
            and cat == category
            and str(extra).lower() == low
        ):
            return arr
    return None


def effective_sends_helper(
    param_curves: dict[tuple[Any, ...], np.ndarray],
    owner_kind: str,
    owner: str,
    configured: Any,
) -> dict[str, SendRoute]:
    """Merge configured sends with any implicit send targets referenced by modulation curves."""
    out = _normalize_sends(configured)
    existing_lower = {k.lower(): k for k in out}
    for k, o, category, extra in param_curves:
        if k == owner_kind and o == owner and category in ("send", "send_pan"):
            target = str(extra)
            if target.lower() not in existing_lower:
                out[target] = SendRoute(target=target, gain_db=0.0)
                existing_lower[target.lower()] = target
    return out


def apply_trim_param_helper(
    buf: AudioBuffer,
    param_curves: dict[tuple[Any, ...], np.ndarray],
    owner_kind: str,
    owner: str,
    static_trim_db: float,
) -> AudioBuffer:
    """Apply pre-insert trim_db (or modulated curve) to a Track or Bus buffer."""
    curve = param_curves.get((owner_kind, owner, "trim_db", None))
    if curve is None and owner_kind == "track":
        curve = param_curves.get(("track", owner, "gain_db", None))
    if curve is not None:
        return apply_gain_db_curve(buf, curve)
    return apply_static_gain_db_helper(
        buf, f"{owner_kind}:{owner}.trim_db", static_trim_db
    )


def apply_fader_param_helper(
    buf: AudioBuffer,
    param_curves: dict[tuple[Any, ...], np.ndarray],
    owner_kind: str,
    owner: str,
    static_fader_db: float,
    vcas: list[Any],
    tl: Timeline,
    total: int,
) -> AudioBuffer:
    """Apply post-insert fader_db plus any assigned VCA group fader/automation offsets."""
    curve = param_curves.get((owner_kind, owner, "fader_db", None))
    if curve is None and owner_kind == "bus":
        curve = param_curves.get(("bus", owner, "gain_db", None))
    loc = f"{owner_kind}:{owner}.fader_db"
    if not vcas:
        if curve is not None:
            return apply_gain_db_curve(buf, curve)
        return apply_static_gain_db_helper(buf, loc, static_fader_db)
    combined: float | np.ndarray = (
        curve.astype(np.float64)
        if curve is not None
        else validate_finite_float(loc, static_fader_db)
    )
    for vca in vcas:
        v_curve = param_curves.get(("vca", vca.name, "fader_db", None))
        v_val: float | np.ndarray = (
            v_curve.astype(np.float64)
            if v_curve is not None
            else validate_finite_float(f"vca:{vca.name}.fader_db", vca.fader_db)
        )
        if vca.volume_automation is not None and vca.volume_automation.points:
            v_val = v_val + vca.volume_automation.evaluate(
                tl, total, default=0.0
            ).astype(np.float64)
        combined = combined + v_val
    if isinstance(combined, np.ndarray):
        return apply_gain_db_curve(buf, combined)
    return apply_static_gain_db_helper(buf, loc, combined)


def accum_inplace_helper(dst: np.ndarray, src: AudioBuffer) -> None:
    """Accumulate `src` into `dst` in place up to their shared frame count."""
    n = min(dst.shape[1], src.num_samples)
    if n > 0:
        dst[:, :n] += src.data[:, :n]


def route_node_sends_helper(
    session: Session,
    *,
    owner_kind: str,
    owner_name: str,
    sends: dict[str, SendRoute],
    main_buf: AudioBuffer,
    pre_fader_buf: AudioBuffer | None,
    post_fader_unpanned: AudioBuffer | None,
    is_audible: bool,
    active_buses: set[str],
    audible_buses: set[str] | None,
    bus_accum: dict[str, np.ndarray],
    sidechain_trigger_accum_arr: dict[str, np.ndarray],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    cur_bus_contributors: dict[str, set[tuple[str, str]]],
    cur_sc_contributors: dict[str, set[tuple[str, str]]],
    param_curves: dict[tuple[Any, ...], np.ndarray],
    total: int,
    pre_fx_buf: AudioBuffer | None = None,
) -> None:
    """Route all post-fader, pre-fader, pre-FX, and sidechain-only sends for a track or bus."""
    label = "Track" if owner_kind == "track" else "Bus"
    for send in sends.values():
        if getattr(send, "mute", False):
            continue
        if owner_kind == "bus" and send.target == "master":
            continue
        if session.buses.get(send.target) is None:
            raise ValueError(
                f"{label} '{owner_name}' sends to unknown Bus '{send.target}'."
            )
        if session._is_effectively_muted("bus", send.target):
            continue
        pan_curve = lookup_send_curve(
            param_curves, owner_kind, owner_name, "send_pan", send.target
        )
        has_indep_pan = send.pan is not None or pan_curve is not None
        tap = getattr(send, "tap", None)
        if tap == "pre_fx" and pre_fx_buf is not None:
            src = pre_fx_buf
        elif send.pre_fader:
            assert pre_fader_buf is not None
            src = pre_fader_buf
        elif has_indep_pan and post_fader_unpanned is not None:
            src = post_fader_unpanned
        else:
            src = main_buf
        scaled = apply_send_gain_helper(
            src,
            lookup_send_curve(
                param_curves, owner_kind, owner_name, "send", send.target
            ),
            pan_curve,
            send,
            session.pan_law,
        )
        if send.sidechain_only:
            cur = sidechain_trigger_accum_arr.get(send.target)
            if cur is None:
                cur = np.zeros((CHANNELS, total), dtype=np.float32)
                sidechain_trigger_accum_arr[send.target] = cur
            accum_inplace_helper(cur, scaled)
            sidechain_trigger_accum[send.target] = AudioBuffer(cur)
            cur_sc_contributors.setdefault(send.target, set()).add(
                (owner_kind, owner_name)
            )
        elif send.target in active_buses and (
            is_audible
            or (audible_buses is not None and send.target not in audible_buses)
        ):
            accum_inplace_helper(bus_accum[send.target], scaled)
            cur_bus_contributors[send.target].add((owner_kind, owner_name))
