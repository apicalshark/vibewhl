"""Forward plugin delay compensation (PDC) helpers for Session mix-graph rendering."""

from __future__ import annotations

from typing import Any

import numpy as np

from vibewhl.assembly._session_models import _normalize_sends
from vibewhl.core.buffer import CHANNELS, AudioBuffer


def fx_latency_samples(fx: Any) -> int:
    """Return non-negative reported latency in samples for an FX chain/rack/processor."""
    if fx is None:
        return 0
    lat = getattr(fx, "latency_samples", 0)
    if callable(lat):
        lat = lat()
    return max(0, int(lat or 0))


def track_uses_frozen_pre_fader(
    t_name: str,
    track: Any,
    validated_fingerprints: dict[str, tuple[int, str]] | None = None,
) -> bool:
    """Return True if a track will use frozen pre_fader audio (skipping live FX)."""
    if not (track.is_frozen and track.frozen_audio is not None):
        return False
    fs = track.freeze_state
    if fs is None or fs.mode != "pre_fader":
        return False
    if fs.fingerprint is None:
        return True
    if validated_fingerprints is not None:
        cfp = validated_fingerprints.get(t_name)
        if cfp is not None and cfp[0] == id(fs):
            return bool(cfp[1] == fs.fingerprint)
    return True


def compute_pdc_latency_plan(
    session: Any,
    *,
    render_waves: list[list[tuple[str, str]]],
    active_tracks: set[str],
    active_buses: set[str],
    audible_tracks: set[str] | None,
    audible_buses: set[str] | None,
    tracks_to_master: set[str],
    buses_to_master: set[str],
    validated_fingerprints: dict[str, tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Compute DAG-wide forward plugin delay compensation (PDC) offsets in samples."""
    if not getattr(session, "delay_compensation", True):
        return {
            "track_out_lat": {},
            "bus_in_lat": {},
            "bus_out_lat": {},
            "sc_accum_lat": {},
            "master_in_lat": 0,
            "master_out_lat": 0,
            "max_graph_lat": 0,
        }

    track_out_lat: dict[str, int] = {}
    bus_in_lat: dict[str, int] = {}
    bus_out_lat: dict[str, int] = {}
    sc_accum_lat: dict[str, int] = {}
    master_in_lat = 0

    for wave in render_waves:
        for nk, nn in wave:
            if nk == "track":
                if nn not in active_tracks:
                    continue
                track = session.tracks[nn]
                own = (
                    0
                    if track_uses_frozen_pre_fader(nn, track, validated_fingerprints)
                    else fx_latency_samples(track.fx)
                )
                track_out_lat[nn] = own
                is_aud = audible_tracks is None or nn in audible_tracks
                for send in _normalize_sends(track.sends).values():
                    if getattr(send, "mute", False):
                        continue
                    src_lat = 0 if getattr(send, "tap", None) == "pre_fx" else own
                    if send.sidechain_only:
                        is_bus_t = session.buses.get(send.target) is not None
                        sc_key = (
                            f"bus:{send.target}" if is_bus_t else f"track:{send.target}"
                        )
                        for key_name in (sc_key, send.target):
                            if src_lat > sc_accum_lat.get(key_name, 0):
                                sc_accum_lat[key_name] = src_lat
                    elif (
                        send.target in active_buses
                        and not session._is_effectively_muted("bus", send.target)
                        and (
                            is_aud
                            or (
                                audible_buses is not None
                                and send.target not in audible_buses
                            )
                        )
                    ) and src_lat > bus_in_lat.get(send.target, 0):
                        bus_in_lat[send.target] = src_lat
                if track.bus == "master":
                    if nn in tracks_to_master and own > master_in_lat:
                        master_in_lat = own
                elif (
                    track.bus in active_buses
                    and (
                        is_aud
                        or (
                            audible_buses is not None and track.bus not in audible_buses
                        )
                    )
                    and own > bus_in_lat.get(track.bus, 0)
                ):
                    bus_in_lat[track.bus] = own
                from vibewhl.instruments.protocol import MultiOutInstrumentProtocol

                inst = getattr(track, "instrument", None)
                if isinstance(inst, MultiOutInstrumentProtocol) and (
                    inst.multiout_targets() or inst.multiout_sends()
                ):
                    for mo_target in inst.multiout_targets():
                        if mo_target == "master":
                            if nn in tracks_to_master and own > master_in_lat:
                                master_in_lat = own
                        elif (
                            mo_target in active_buses
                            and (
                                is_aud
                                or (
                                    audible_buses is not None
                                    and mo_target not in audible_buses
                                )
                            )
                            and own > bus_in_lat.get(mo_target, 0)
                        ):
                            bus_in_lat[mo_target] = own
                    for mo_send_map in inst.multiout_sends().values():
                        for mo_send_target in mo_send_map:
                            if (
                                mo_send_target in active_buses
                                and not session._is_effectively_muted(
                                    "bus", mo_send_target
                                )
                                and (
                                    is_aud
                                    or (
                                        audible_buses is not None
                                        and mo_send_target not in audible_buses
                                    )
                                )
                                and own > bus_in_lat.get(mo_send_target, 0)
                            ):
                                bus_in_lat[mo_send_target] = own
            else:
                if nn not in active_buses:
                    continue
                bus = session.buses[nn]
                b_in = bus_in_lat.get(nn, 0)
                bus_in_lat[nn] = b_in
                b_own = fx_latency_samples(bus.fx)
                b_out = b_in + b_own
                bus_out_lat[nn] = b_out
                b_aud = audible_buses is None or nn in audible_buses
                for send in _normalize_sends(bus.sends).values():
                    if getattr(send, "mute", False) or send.target == "master":
                        continue
                    src_lat = b_in if getattr(send, "tap", None) == "pre_fx" else b_out
                    if send.sidechain_only:
                        is_bus_t = session.buses.get(send.target) is not None
                        sc_key = (
                            f"bus:{send.target}" if is_bus_t else f"track:{send.target}"
                        )
                        for key_name in (sc_key, send.target):
                            if src_lat > sc_accum_lat.get(key_name, 0):
                                sc_accum_lat[key_name] = src_lat
                    elif (
                        send.target in active_buses
                        and not session._is_effectively_muted("bus", send.target)
                        and (
                            b_aud
                            or (
                                audible_buses is not None
                                and send.target not in audible_buses
                            )
                        )
                    ) and src_lat > bus_in_lat.get(send.target, 0):
                        bus_in_lat[send.target] = src_lat
                out_target = bus.output_bus
                if out_target is None or out_target == "master":
                    if nn in buses_to_master and b_out > master_in_lat:
                        master_in_lat = b_out
                elif (
                    out_target in active_buses
                    and (
                        b_aud
                        or (
                            audible_buses is not None
                            and out_target not in audible_buses
                        )
                    )
                    and b_out > bus_in_lat.get(out_target, 0)
                ):
                    bus_in_lat[out_target] = b_out

    master_own = fx_latency_samples(session.master_fx)
    master_out_lat = master_in_lat + master_own
    max_graph_lat = max(
        [
            master_out_lat,
            *track_out_lat.values(),
            *bus_out_lat.values(),
            *sc_accum_lat.values(),
        ],
        default=0,
    )
    return {
        "track_out_lat": track_out_lat,
        "bus_in_lat": bus_in_lat,
        "bus_out_lat": bus_out_lat,
        "sc_accum_lat": sc_accum_lat,
        "master_in_lat": master_in_lat,
        "master_out_lat": master_out_lat,
        "max_graph_lat": max_graph_lat,
    }


def shift_curve_right(curve: np.ndarray, offset: int) -> np.ndarray:
    """Shift a 1-D control curve right by `offset` samples, pre-padding with `curve[0]`."""
    if offset <= 0 or curve.size == 0:
        return curve
    n = curve.size
    out = np.empty_like(curve)
    if offset >= n:
        out[:] = curve[0]
    else:
        out[:offset] = curve[0]
        out[offset:] = curve[: n - offset]
    return out


def align_buffer_latency(
    buf: AudioBuffer, src_lat: int, dst_lat: int, length: int
) -> AudioBuffer:
    """Time-align `buf` from latency `src_lat` to `dst_lat` over `length` samples."""
    delta = int(dst_lat) - int(src_lat)
    if delta == 0:
        return buf
    out = np.zeros((CHANNELS, length), dtype=np.float32)
    src = buf.data
    src_n = src.shape[1]
    if delta > 0:
        if delta < length:
            n = min(src_n, length - delta)
            if n > 0:
                out[:, delta : delta + n] = src[:, :n]
    else:
        adv = -delta
        if adv < src_n:
            n = min(src_n - adv, length)
            if n > 0:
                out[:, :n] = src[:, adv : adv + n]
    return AudioBuffer._from_trusted(out)


def trim_latency_buffer(
    buf: AudioBuffer, latency_samples: int, total: int
) -> AudioBuffer:
    """Trim leading `latency_samples` from `buf` and return exact length `total`."""
    lat = max(0, int(latency_samples))
    if lat == 0 and buf.num_samples == total:
        return buf
    out = np.zeros((CHANNELS, total), dtype=np.float32)
    src = buf.data
    if lat < src.shape[1]:
        n = min(src.shape[1] - lat, total)
        if n > 0:
            out[:, :n] = src[:, lat : lat + n]
    return AudioBuffer._from_trusted(out)


_POST_FX_PARAM_CATEGORIES = frozenset(
    {"fader_db", "pan", "pan_l", "pan_r", "width", "mute"}
)


def shift_pdc_curves(
    p_c: dict[tuple[Any, ...], np.ndarray],
    f_c: dict[tuple[str, str, int], dict[str, np.ndarray]],
    pdc_plan: dict[str, Any],
    *,
    session: Any | None = None,
) -> None:
    """Shift track/bus/master control curves in place by their PDC arrival offsets."""
    if pdc_plan["max_graph_lat"] <= 0:
        return
    track_out_lat_map: dict[str, int] = pdc_plan["track_out_lat"]
    bus_in_lat_map: dict[str, int] = pdc_plan["bus_in_lat"]
    bus_out_lat_map: dict[str, int] = pdc_plan["bus_out_lat"]

    def _is_pre_fx_send(okind: str, owner: str, target: Any) -> bool:
        if session is None or target is None:
            return False
        node = (
            session.tracks.get(owner) if okind == "track" else session.buses.get(owner)
        )
        if node is None:
            return False
        sends = _normalize_sends(getattr(node, "sends", None))
        route = sends.get(str(target))
        return route is not None and getattr(route, "tap", None) == "pre_fx"

    for k, arr in list(p_c.items()):
        if len(k) < 3:
            continue
        okind, owner, cat = k[0], k[1], k[2]
        extra = k[3] if len(k) > 3 else None
        off = 0
        if okind == "track":
            if cat in _POST_FX_PARAM_CATEGORIES or (
                cat in ("send", "send_pan")
                and not _is_pre_fx_send("track", owner, extra)
            ):
                off = track_out_lat_map.get(owner, 0)
        elif okind == "bus":
            if cat in _POST_FX_PARAM_CATEGORIES or cat == "gain_db":
                off = bus_out_lat_map.get(owner, bus_in_lat_map.get(owner, 0))
            elif cat in ("send", "send_pan"):
                off = (
                    bus_in_lat_map.get(owner, 0)
                    if _is_pre_fx_send("bus", owner, extra)
                    else bus_out_lat_map.get(owner, bus_in_lat_map.get(owner, 0))
                )
            else:
                off = bus_in_lat_map.get(owner, 0)
        if off > 0:
            p_c[k] = shift_curve_right(arr, off)
    master_in_off = int(pdc_plan["master_in_lat"])
    for fk, pmap in list(f_c.items()):
        off = (
            bus_in_lat_map.get(fk[1], 0)
            if fk[0] == "bus"
            else (master_in_off if fk[0] == "master" else 0)
        )
        if off > 0:
            f_c[fk] = {pk: shift_curve_right(parr, off) for pk, parr in pmap.items()}


def resolve_shifted_bus_lane(
    owner_kind: str,
    owner: str,
    curve: np.ndarray | None,
    lane: Any,
    tl: Any,
    internal_total: int,
    default: float,
    pdc_plan: dict[str, Any],
) -> tuple[np.ndarray | None, Any]:
    """Shift an unmodulated track/bus post-FX AutomationLane by its PDC output offset."""
    if pdc_plan["max_graph_lat"] > 0 and curve is None and lane is not None:
        if owner_kind == "track":
            off = pdc_plan["track_out_lat"].get(owner, 0)
        elif owner_kind == "bus":
            off = pdc_plan["bus_out_lat"].get(
                owner, pdc_plan["bus_in_lat"].get(owner, 0)
            )
        else:
            off = 0
        if off > 0:
            return (
                shift_curve_right(
                    lane.evaluate(tl, internal_total, default=default), off
                ),
                None,
            )
    return curve, lane


def finalize_pdc_outputs(
    mix_raw: AudioBuffer,
    rendered_stems: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    param_curves: dict[tuple[Any, ...], np.ndarray],
    fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
    pdc_plan: dict[str, Any],
    total: int,
    out_curves: dict[str, Any] | None,
) -> AudioBuffer:
    """Trim leading PDC latency from outputs and slice exported curves back to `total`."""
    if pdc_plan["max_graph_lat"] > 0:
        mix_raw = trim_latency_buffer(mix_raw, pdc_plan["master_out_lat"], total)
        track_out_lat = pdc_plan["track_out_lat"]
        for tn, sbuf in list(rendered_stems.items()):
            lat = track_out_lat.get(tn)
            if lat is None and ":" in tn:
                lat = track_out_lat.get(tn.split(":", 1)[0], 0)
            rendered_stems[tn] = trim_latency_buffer(sbuf, int(lat or 0), total)
        for bn, bbuf in list(rendered_buses.items()):
            rendered_buses[bn] = trim_latency_buffer(
                bbuf, pdc_plan["bus_out_lat"].get(bn, 0), total
            )
    if out_curves is not None:
        if pdc_plan["max_graph_lat"] > 0:
            out_curves["param"] = {
                k: (v[:total] if v.size > total else v) for k, v in param_curves.items()
            }
            out_curves["fx"] = {
                fk: {
                    pk: (pv[:total] if pv.size > total else pv)
                    for pk, pv in pmap.items()
                }
                for fk, pmap in fx_curves.items()
            }
        else:
            out_curves["param"] = param_curves
            out_curves["fx"] = fx_curves
    return mix_raw


def pdc_bus_delta(pdc_plan: dict[str, Any], target_bus: str, src_lat: int) -> int:
    """Return sample delay needed to align `src_lat` to `target_bus` input latency."""
    if pdc_plan["max_graph_lat"] <= 0:
        return 0
    return max(0, int(pdc_plan["bus_in_lat"].get(target_bus, 0)) - int(src_lat))


def pdc_master_delta(pdc_plan: dict[str, Any], src_lat: int) -> int:
    """Return sample delay needed to align `src_lat` to master summing input latency."""
    if pdc_plan["max_graph_lat"] <= 0:
        return 0
    return max(0, int(pdc_plan["master_in_lat"]) - int(src_lat))


def resolve_pdc_sidechain_trigger(
    session: Any,
    route: Any,
    *,
    internal_total: int,
    tl: Any,
    source_cache: dict[str, AudioBuffer],
    rendered_post_fx: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    rendered_stems: dict[str, AudioBuffer],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    pdc_plan: dict[str, Any],
) -> AudioBuffer | None:
    """Resolve and PDC-align a sidechain trigger buffer to its target node's latency."""
    trig_buf: AudioBuffer | None = None
    trig_lat = 0
    if route.trigger in sidechain_trigger_accum and route.trigger_tap is None:
        trig_buf = sidechain_trigger_accum[route.trigger]
        trig_lat = pdc_plan["sc_accum_lat"].get(route.trigger, 0)
    else:
        kind, val = session._parse_trigger_spec(
            route.trigger,
            trigger_tap=route.trigger_tap,
            default_track_tap="post_fx",
        )
        if kind == "post_fx":
            trig_lat = pdc_plan["track_out_lat"].get(str(val), 0)
        elif kind == "bus":
            trig_lat = pdc_plan["bus_out_lat"].get(str(val), 0)
        if (
            kind == "post_fx"
            and route.trigger_tap is None
            and not str(route.trigger).lower().startswith(("post_fx:", "post:"))
            and str(val) in rendered_stems
        ):
            trig_buf = rendered_stems[str(val)]
        else:
            trig_buf = session._trigger_buffer(
                route.trigger,
                internal_total,
                source_cache=source_cache,
                tl=tl,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )
    if trig_buf is not None and pdc_plan["max_graph_lat"] > 0:
        target_node = session._resolve_sidechain_target_node(route.target)
        if target_node is not None:
            tk, tn = target_node
            target_lat = (
                pdc_plan["track_out_lat"].get(tn, 0)
                if tk == "track"
                else pdc_plan["bus_out_lat"].get(tn, 0)
            )
            trig_buf = align_buffer_latency(
                trig_buf, trig_lat, target_lat, internal_total
            )
    return trig_buf


def make_fx_sidechain_resolver(
    session: Any,
    *,
    target_in_lat: int,
    internal_total: int,
    tl: Any,
    source_cache: dict[str, AudioBuffer],
    rendered_post_fx: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    rendered_stems: dict[str, AudioBuffer],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    pdc_plan: dict[str, Any],
) -> Any:
    """Build a PDC-aligned ``sidechain_resolver(key) -> AudioBuffer | None`` callback."""

    def _resolve(key: str) -> AudioBuffer | None:
        raw = str(key).strip()
        if not raw:
            return None
        trig_buf: AudioBuffer | None = None
        trig_lat = 0
        if raw in sidechain_trigger_accum:
            trig_buf = sidechain_trigger_accum[raw]
            trig_lat = pdc_plan["sc_accum_lat"].get(raw, 0)
        else:
            kind, val = session._parse_trigger_spec(raw, default_track_tap="post_fx")
            if kind == "post_fx":
                trig_lat = pdc_plan["track_out_lat"].get(str(val), 0)
            elif kind == "bus":
                trig_lat = pdc_plan["bus_out_lat"].get(str(val), 0)
            if (
                kind == "post_fx"
                and not raw.lower().startswith(("post_fx:", "post:"))
                and str(val) in rendered_stems
            ):
                trig_buf = rendered_stems[str(val)]
            else:
                trig_buf = session._trigger_buffer(
                    raw,
                    internal_total,
                    source_cache=source_cache,
                    tl=tl,
                    rendered_post_fx=rendered_post_fx,
                    rendered_buses=rendered_buses,
                    rendered_stems=rendered_stems,
                    sidechain_trigger_accum=sidechain_trigger_accum,
                    default_track_tap="post_fx",
                )
        if trig_buf is not None and pdc_plan["max_graph_lat"] > 0:
            trig_buf = align_buffer_latency(
                trig_buf, trig_lat, target_in_lat, internal_total
            )
        return trig_buf

    return _resolve


def make_mix_graph_sidechain_resolvers(
    session: Any,
    *,
    internal_total: int,
    tl: Any,
    source_cache: dict[str, AudioBuffer],
    rendered_post_fx: dict[str, AudioBuffer],
    rendered_buses: dict[str, AudioBuffer],
    rendered_stems: dict[str, AudioBuffer],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    pdc_plan: dict[str, Any],
) -> tuple[Any, Any]:
    """Return ``(resolve_route_trigger, make_fx_sc_resolver)`` for ``_session_mix_graph``."""

    def _resolve_route(route: Any) -> AudioBuffer | None:
        return resolve_pdc_sidechain_trigger(
            session,
            route,
            internal_total=internal_total,
            tl=tl,
            source_cache=source_cache,
            rendered_post_fx=rendered_post_fx,
            rendered_buses=rendered_buses,
            rendered_stems=rendered_stems,
            sidechain_trigger_accum=sidechain_trigger_accum,
            pdc_plan=pdc_plan,
        )

    def _make_fx_res(lat: int) -> Any:
        return make_fx_sidechain_resolver(
            session,
            target_in_lat=lat,
            internal_total=internal_total,
            tl=tl,
            source_cache=source_cache,
            rendered_post_fx=rendered_post_fx,
            rendered_buses=rendered_buses,
            rendered_stems=rendered_stems,
            sidechain_trigger_accum=sidechain_trigger_accum,
            pdc_plan=pdc_plan,
        )

    return _resolve_route, _make_fx_res


def apply_sidechain_route_helper(
    target_buf: AudioBuffer,
    trigger_buf: AudioBuffer,
    route: Any,
    total: int,
) -> AudioBuffer:
    """Apply a SidechainRoute (fullband, multiband, dynamic_eq, spectral, vocal_rider)."""
    from vibewhl.fx.effects import dynamic_eq
    from vibewhl.fx.routing import multiband_sidechain_duck, sidechain_duck

    if route.mode == "multiband":
        return multiband_sidechain_duck(
            target=target_buf,
            trigger=trigger_buf,
            threshold_db=route.threshold_db,
            ratio=route.ratio,
            max_depth_db=route.max_depth_db,
            attack_ms=route.attack_ms,
            release_ms=route.release_ms,
            low_hz=route.low_hz,
            high_hz=route.high_hz,
            key_hp_hz=route.key_hp_hz,
            key_lp_hz=route.key_lp_hz,
        ).pad_or_trim(total)
    if route.mode == "dynamic_eq":
        return dynamic_eq(
            target_buf,
            freq_hz=route.freq_hz,
            q=route.q,
            threshold_db=route.threshold_db,
            max_cut_db=route.max_cut_db,
            ratio=route.ratio,
            attack_ms=route.attack_ms,
            release_ms=route.release_ms,
            trigger=trigger_buf,
        ).pad_or_trim(total)
    if route.mode == "spectral":
        from vibewhl.fx.spectral_dynamics import spectral_sidechain_duck

        return spectral_sidechain_duck(
            target_buf,
            sidechain=trigger_buf,
            threshold_db=route.threshold_db,
            ratio=route.ratio,
            max_reduction_db=route.max_depth_db,
            min_hz=route.low_hz if route.low_hz is not None else 200.0,
            max_hz=route.high_hz if route.high_hz is not None else 8000.0,
            attack_ms=route.attack_ms,
            release_ms=route.release_ms,
        ).pad_or_trim(total)
    if route.mode == "vocal_rider":
        from vibewhl.fx.spectral_dynamics import vocal_rider

        return vocal_rider(
            target_buf,
            sidechain=trigger_buf,
            target_db=route.target_db,
            sensitivity=route.sensitivity,
            max_boost_db=route.max_boost_db,
            max_cut_db=route.max_cut_db,
            speed_ms=route.speed_ms,
            silence_threshold_db=route.silence_threshold_db,
        ).pad_or_trim(total)
    return sidechain_duck(
        target=target_buf,
        trigger=trigger_buf,
        threshold_db=route.threshold_db,
        ratio=route.ratio,
        attack_ms=route.attack_ms,
        release_ms=route.release_ms,
    ).pad_or_trim(total)


def rewrite_session_fx_sidechain_keys(
    session: Any,
    old_name: str,
    new_name: str | None,
    *,
    kind: str,
) -> None:
    """Cascade track/bus rename or removal to symbolic sidechain keys in all FXChains."""
    from vibewhl.fx._stage_ops import rewrite_fx_sidechain_keys

    eff_kind = "bus" if kind == "bus" else "track"
    for trk in session.tracks.values():
        if trk.fx is not None:
            rewrite_fx_sidechain_keys(trk.fx, old_name, new_name, kind=eff_kind)  # type: ignore[arg-type]
    for bus in session.buses.values():
        if bus.fx is not None:
            rewrite_fx_sidechain_keys(bus.fx, old_name, new_name, kind=eff_kind)  # type: ignore[arg-type]
    if getattr(session, "master_fx", None) is not None:
        rewrite_fx_sidechain_keys(session.master_fx, old_name, new_name, kind=eff_kind)  # type: ignore[arg-type]
