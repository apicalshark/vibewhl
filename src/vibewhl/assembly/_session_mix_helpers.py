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
    apply_volume_automation,
    apply_width_automation,
    apply_width_curve,
)
from vibewhl.core.buffer import CHANNELS, AudioBuffer, PanLaw, PanMode
from vibewhl.core.errors import ParameterValidationError, validate_finite_float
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


def apply_channel_delay_helper(
    buf: AudioBuffer, delay_ms: float, total: int
) -> AudioBuffer:
    """Apply signed post-strip channel delay in milliseconds with bounds clamping."""
    if total <= 0 or buf.num_samples == 0:
        return buf
    ms = float(delay_ms)
    if abs(ms) <= 1e-12:
        return buf
    from vibewhl.core.buffer import SAMPLE_RATE

    shift_samples = round(ms * SAMPLE_RATE / 1000.0)
    if shift_samples == 0:
        return buf
    shifted = np.zeros((CHANNELS, total), dtype=np.float32)
    accumulate_buffer_into(shifted, total, buf, shift_samples)
    return AudioBuffer(shifted)


def apply_mute_gate_helper(
    buf: AudioBuffer,
    mute_lane: AutomationLane | None,
    mute_curve: np.ndarray | None,
    tl: Timeline,
    total: int,
) -> AudioBuffer:
    """Apply step-gate muting (>= 0.5 mutes) from ``mute_lane`` and/or modulated ``mute_curve``."""
    if buf.num_samples == 0 or total <= 0:
        return buf
    if mute_lane is None and mute_curve is None:
        return buf
    n = buf.num_samples
    gate = np.ones(n, dtype=np.float32)
    if mute_lane is not None and mute_lane.points:
        lane_vals = mute_lane.evaluate(tl, n, default=0.0)
        gate[lane_vals >= 0.5] = 0.0
    if mute_curve is not None and mute_curve.size > 0:
        mc = np.asarray(mute_curve, dtype=np.float64).reshape(-1)
        if mc.size < n:
            mc = np.pad(mc, (0, n - mc.size), mode="edge")
        gate[mc[:n] >= 0.5] = 0.0
    if np.all(gate == 1.0):
        return buf
    return AudioBuffer((buf.data * gate[np.newaxis, :]).astype(np.float32))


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
    """Collect track AudioClips plus live-resolved audio TakeLane comp clips."""
    from vibewhl.core.playlist import AudioClip

    audio_clips = [c for c in clips if isinstance(c, AudioClip)]
    take_lane = (
        playlist.take_lane_for(track_name)
        if hasattr(playlist, "take_lane_for")
        else None
    )
    if take_lane is not None and not getattr(take_lane, "is_midi", False):
        audio_clips.extend(
            c for c in take_lane.flatten(timeline=tl) if isinstance(c, AudioClip)
        )
        audio_clips.sort(key=lambda c: float(c.start_beat))
    return audio_clips


def collect_track_pattern_clips(
    clips: list[Any], playlist: Any, track_name: str, tl: Any
) -> list[PatternClip]:
    """Collect track PatternClips plus live-resolved MIDI TakeLane comp clips."""
    pattern_clips = [c for c in clips if isinstance(c, PatternClip)]
    take_lane = (
        playlist.take_lane_for(track_name)
        if hasattr(playlist, "take_lane_for")
        else None
    )
    if take_lane is not None and getattr(take_lane, "is_midi", False):
        sections = getattr(playlist, "sections", None)
        pattern_clips.extend(
            c
            for c in take_lane.flatten(timeline=tl, sections=sections)
            if isinstance(c, PatternClip)
        )
        pattern_clips.sort(key=lambda c: float(c.start_beat))
    return pattern_clips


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
    *,
    pdc_offset: int = 0,
) -> AudioBuffer:
    """Apply post-insert fader_db plus any assigned VCA group fader/automation offsets."""
    from vibewhl.assembly._session_pdc import shift_curve_right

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
        if v_curve is not None:
            vc_arr = v_curve.astype(np.float64)
            v_val: float | np.ndarray = (
                shift_curve_right(vc_arr, pdc_offset) if pdc_offset > 0 else vc_arr
            )
        else:
            v_val = validate_finite_float(f"vca:{vca.name}.fader_db", vca.fader_db)
        if vca.volume_automation is not None and vca.volume_automation.points:
            auto_arr = vca.volume_automation.evaluate(tl, total, default=0.0).astype(
                np.float64
            )
            if pdc_offset > 0:
                auto_arr = shift_curve_right(auto_arr, pdc_offset)
            v_val = v_val + auto_arr
        combined = combined + v_val
    if isinstance(combined, np.ndarray):
        return apply_gain_db_curve(buf, combined)
    return apply_static_gain_db_helper(buf, loc, combined)


def accum_inplace_helper(
    dst: np.ndarray, src: AudioBuffer, offset_samples: int = 0
) -> None:
    """Accumulate `src` into `dst` in place starting at `offset_samples`."""
    if offset_samples <= 0:
        n = min(dst.shape[1], src.num_samples)
        if n > 0:
            dst[:, :n] += src.data[:, :n]
        return
    if offset_samples >= dst.shape[1]:
        return
    n = min(dst.shape[1] - offset_samples, src.num_samples)
    if n > 0:
        dst[:, offset_samples : offset_samples + n] += src.data[:, :n]


def apply_legacy_automation_clips_helper(
    session: Any,
    track: Any,
    node_name: str,
    aligned: AudioBuffer,
    post_fader_unpanned: AudioBuffer | None,
    tl: Timeline,
    eff_track_law: PanLaw,
    *,
    pdc_offset: int = 0,
) -> tuple[AudioBuffer, AudioBuffer | None]:
    """Apply legacy track-local volume/pan AutomationClips respecting muted sections."""
    from vibewhl.assembly._session_pdc import shift_curve_right
    from vibewhl.core.buffer import apply_stereo_pan_array
    from vibewhl.core.playlist import AutomationClip

    sections = session.playlist.sections
    for ac in session._merged_clips(track):
        if not isinstance(ac, AutomationClip) or ac.mute:
            continue
        clip_start, clip_end = float(ac.start_beat), float(ac.end_beat)
        spans = sections.active_spans(clip_start, clip_end)
        if not spans or not ac.lane.points:
            continue
        legacy_cat = session._legacy_clip_category(node_name, ac.target)
        if legacy_cat is None:
            continue
        if len(spans) == 1 and spans[0] == (clip_start, clip_end):
            lane = ac.resolve_lane(
                tl, start_beat=0.0, end_beat=float(ac.length_beats)
            ).shift(clip_start)
            if not lane.points:
                continue
            if legacy_cat == "volume":
                if pdc_offset > 0:
                    vc = shift_curve_right(
                        lane.evaluate(tl, aligned.num_samples, default=0.0), pdc_offset
                    )
                    aligned = apply_gain_db_curve(aligned, vc)
                    if post_fader_unpanned is not None:
                        post_fader_unpanned = apply_gain_db_curve(
                            post_fader_unpanned, vc
                        )
                else:
                    aligned = apply_volume_automation(aligned, lane, tl)
                    if post_fader_unpanned is not None:
                        post_fader_unpanned = apply_volume_automation(
                            post_fader_unpanned, lane, tl
                        )
            elif legacy_cat == "pan":
                if pdc_offset > 0:
                    pc = shift_curve_right(
                        lane.evaluate(tl, aligned.num_samples, default=0.0), pdc_offset
                    )
                    aligned = apply_pan_curve(
                        aligned,
                        pc,
                        mode=track.pan_mode,
                        pan_law=eff_track_law,
                        pan_l=track.pan_l,
                        pan_r=track.pan_r,
                    )
                else:
                    aligned = apply_pan_automation(
                        aligned,
                        lane,
                        tl,
                        mode=track.pan_mode,
                        pan_law=eff_track_law,
                        pan_l=track.pan_l,
                        pan_r=track.pan_r,
                    )
        else:
            out_data = aligned.data.copy()
            unpanned_data = (
                post_fader_unpanned.data.copy()
                if post_fader_unpanned is not None
                else None
            )
            n_samp = aligned.num_samples
            for span_lo, span_hi in spans:
                s0 = max(0, min(n_samp, tl.beats_to_samples(span_lo) + pdc_offset))
                s1 = max(s0, min(n_samp, tl.beats_to_samples(span_hi) + pdc_offset))
                if s1 <= s0:
                    continue
                span_lane = ac.resolve_lane(
                    tl,
                    start_beat=span_lo - clip_start,
                    end_beat=span_hi - clip_start,
                ).shift(span_lo)
                if not span_lane.points:
                    continue
                if legacy_cat == "volume":
                    db_curve = span_lane.evaluate(tl, n_samp, default=0.0)
                    if pdc_offset > 0:
                        db_curve = shift_curve_right(db_curve, pdc_offset)
                    lin = (10.0 ** (db_curve[s0:s1] / 20.0)).astype(np.float32)
                    out_data[:, s0:s1] *= lin[np.newaxis, :]
                    if unpanned_data is not None:
                        unpanned_data[:, s0:s1] *= lin[np.newaxis, :]
                elif legacy_cat == "pan":
                    pan_curve_full = span_lane.evaluate(tl, n_samp, default=0.0)
                    if pdc_offset > 0:
                        pan_curve_full = shift_curve_right(pan_curve_full, pdc_offset)
                    pan_curve = np.clip(pan_curve_full, -1.0, 1.0)[s0:s1]
                    out_data[:, s0:s1] = apply_stereo_pan_array(
                        out_data[:, s0:s1],
                        pan_curve,
                        mode=track.pan_mode,
                        pan_law=eff_track_law,
                        pan_l=track.pan_l,
                        pan_r=track.pan_r,
                    )
            aligned = AudioBuffer(out_data)
            if unpanned_data is not None:
                post_fader_unpanned = AudioBuffer(unpanned_data)
    return aligned, post_fader_unpanned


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
    pdc_plan: dict[str, Any] | None = None,
) -> None:
    """Route all post-fader, pre-fader, pre-FX, and sidechain-only sends for a track or bus."""
    label = "Track" if owner_kind == "track" else "Bus"
    for send in sends.values():
        if getattr(send, "mute", False):
            continue
        if owner_kind == "bus" and send.target == "master":
            continue
        is_bus_target = session.buses.get(send.target) is not None
        is_track_sc_target = (
            send.sidechain_only and session.tracks.get(send.target) is not None
        )
        if not is_bus_target and not is_track_sc_target:
            raise ValueError(
                f"{label} '{owner_name}' sends to unknown Bus '{send.target}'."
            )
        if (
            is_bus_target
            and not send.sidechain_only
            and session._is_effectively_muted("bus", send.target)
        ):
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
            sc_key = f"bus:{send.target}" if is_bus_target else f"track:{send.target}"
            src_lat = 0
            if pdc_plan is not None and pdc_plan["max_graph_lat"] > 0:
                if owner_kind == "track":
                    src_lat = (
                        0
                        if tap == "pre_fx"
                        else pdc_plan["track_out_lat"].get(owner_name, 0)
                    )
                else:
                    src_lat = (
                        pdc_plan["bus_in_lat"].get(owner_name, 0)
                        if tap == "pre_fx"
                        else pdc_plan["bus_out_lat"].get(owner_name, 0)
                    )
            for key_name in (sc_key, send.target):
                cur = sidechain_trigger_accum_arr.get(key_name)
                if cur is None:
                    cur = np.zeros((CHANNELS, total), dtype=np.float32)
                    sidechain_trigger_accum_arr[key_name] = cur
                sc_delta = (
                    max(0, pdc_plan["sc_accum_lat"].get(key_name, 0) - src_lat)
                    if pdc_plan is not None and pdc_plan["max_graph_lat"] > 0
                    else 0
                )
                accum_inplace_helper(cur, scaled, sc_delta)
                sidechain_trigger_accum[key_name] = AudioBuffer(cur)
                cur_sc_contributors.setdefault(key_name, set()).add(
                    (owner_kind, owner_name)
                )
        elif send.target in active_buses and (
            is_audible
            or (audible_buses is not None and send.target not in audible_buses)
        ):
            bus_delta = 0
            if pdc_plan is not None and pdc_plan["max_graph_lat"] > 0:
                if owner_kind == "track":
                    src_lat = (
                        0
                        if tap == "pre_fx"
                        else pdc_plan["track_out_lat"].get(owner_name, 0)
                    )
                else:
                    src_lat = (
                        pdc_plan["bus_in_lat"].get(owner_name, 0)
                        if tap == "pre_fx"
                        else pdc_plan["bus_out_lat"].get(owner_name, 0)
                    )
                bus_delta = max(0, pdc_plan["bus_in_lat"].get(send.target, 0) - src_lat)
            accum_inplace_helper(bus_accum[send.target], scaled, bus_delta)
            cur_bus_contributors[send.target].add((owner_kind, owner_name))


def validate_sidechain_routes_helper(session: Any) -> None:
    """Validate sidechain target and trigger references up front."""
    for sc in session.sidechains:
        if session._resolve_sidechain_target_node(sc.target) is None:
            raise ParameterValidationError(
                f"Sidechain route targets unknown Track/Bus '{sc.target}'."
            )
        trig_kind, trig_val = session._parse_trigger_spec(
            sc.trigger, trigger_tap=sc.trigger_tap, default_track_tap="post_fx"
        )
        if (
            trig_kind == "unknown"
            or (
                trig_kind in ("pre_fx", "post_fx")
                and str(trig_val) not in session.tracks
            )
            or (trig_kind == "bus" and str(trig_val) not in session.buses)
        ):
            raise ParameterValidationError(
                f"Sidechain route uses unknown trigger Track/Bus '{sc.trigger}'."
            )


def apply_node_sidechains_and_delay_helper(
    session: Any,
    node_kind: str,
    node_name: str,
    buf: AudioBuffer,
    post_fader_unpanned: AudioBuffer | None,
    delay_ms: float,
    resolve_trigger: Any,
    total: int,
    *,
    pre_fader: AudioBuffer | None = None,
) -> tuple[AudioBuffer, AudioBuffer | None, AudioBuffer | None]:
    """Apply matching sidechain routes and signed post-strip channel delay."""
    for route in session.sidechains:
        if session._resolve_sidechain_target_node(route.target) == (
            node_kind,
            node_name,
        ):
            trig = resolve_trigger(route)
            if trig is not None:
                buf = session._apply_sidechain_route(buf, trig, route, total)
                if pre_fader is not None:
                    pre_fader = session._apply_sidechain_route(
                        pre_fader, trig, route, total
                    )
                if post_fader_unpanned is not None:
                    post_fader_unpanned = session._apply_sidechain_route(
                        post_fader_unpanned, trig, route, total
                    )
    buf = apply_channel_delay_helper(buf, delay_ms, total)
    if post_fader_unpanned is not None:
        post_fader_unpanned = apply_channel_delay_helper(
            post_fader_unpanned, delay_ms, total
        )
    return buf, pre_fader, post_fader_unpanned
