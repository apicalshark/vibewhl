"""Wave-parallel mix graph helpers and DawDreamer/Faust main-thread scheduling."""

from __future__ import annotations

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._parallel_render import (
    ensure_dawdreamer_preloaded,
    object_requires_main_thread,
    single_threaded_blas_guard,
)
from vibewhl.assembly._session_freeze import track_freeze_fingerprint
from vibewhl.assembly._session_mix_helpers import (
    accumulate_buffer_into,
    apply_legacy_automation_clips_helper,
    apply_mute_gate_helper,
    apply_node_sidechains_and_delay_helper,
    apply_trim_param_helper,
    lookup_send_curve,
)
from vibewhl.assembly._session_pdc import align_buffer_latency, shift_curve_right
from vibewhl.core.automation import apply_gain_db_curve, apply_volume_automation
from vibewhl.core.buffer import AudioBuffer, PanLaw

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import SendRoute, Track
    from vibewhl.assembly.session import Session
    from vibewhl.core.timeline import Timeline

_FAUST_FX_MODULES = frozenset(
    {
        "vibewhl.fx.reverb",
        "vibewhl.fx.studio_reverb",
    }
)


def _obj_uses_dawdreamer(obj: Any, _seen: set[int] | None = None) -> bool:
    return object_requires_main_thread(obj, _seen)


def _fx_uses_dawdreamer(fx: Any, _seen: set[int] | None = None) -> bool:
    if fx is None:
        return False
    return object_requires_main_thread(fx, _seen)


def node_uses_dawdreamer(
    session: Any, node_kind: str, node_name: str, node: Any
) -> bool:
    """Return True if a track or bus node may invoke DawDreamer/Faust (requires main thread)."""
    seen: set[int] = set()
    if node_kind == "track" and _obj_uses_dawdreamer(
        getattr(node, "instrument", None), seen
    ):
        return True
    if _fx_uses_dawdreamer(getattr(node, "fx", None), seen):
        return True
    if node_kind == "track":
        merged_clips = (
            session._merged_clips(node)
            if callable(getattr(session, "_merged_clips", None))
            else getattr(node, "clips", ())
        )
        for clip in merged_clips:
            clip_fx = getattr(clip, "fx", None)
            if clip_fx is not None and _fx_uses_dawdreamer(clip_fx, seen):
                return True
    return False


def ensure_dawdreamer_on_main_thread() -> None:
    """Preload dawdreamer on the main thread before spawning worker threads (ADR 0005/JUCE)."""
    ensure_dawdreamer_preloaded()


def execute_wave_jobs(
    worker_jobs: list[tuple[tuple[str, str], Any]],
    main_jobs: list[tuple[tuple[str, str], Any]],
    executor: Any,
    max_workers: int,
) -> tuple[dict[tuple[str, str], Any], Any]:
    """Run worker-safe wave jobs concurrently with main-thread-only jobs on the caller thread."""
    from vibewhl.core.faust_util import wave_execution_guard

    results: dict[tuple[str, str], Any] = {}
    can_parallel = (
        bool(worker_jobs)
        and max_workers > 1
        and (len(worker_jobs) > 1 or bool(main_jobs))
    )
    if can_parallel:
        ensure_dawdreamer_on_main_thread()
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=max_workers)
        worker_cap = max(1, max_workers - 1) if main_jobs else max_workers
        sem = threading.Semaphore(worker_cap) if len(worker_jobs) > worker_cap else None

        def _run_capped(jfn: Any, jargs: tuple[Any, ...]) -> Any:
            if sem is None:
                return jfn(*jargs)
            with sem:
                return jfn(*jargs)

        with single_threaded_blas_guard(), wave_execution_guard():
            futs = [
                (jkey, executor.submit(_run_capped, jfn, tuple(jargs)))
                for jkey, (jfn, *jargs) in worker_jobs
            ]
            try:
                for jkey, (jfn, *jargs) in main_jobs:
                    results[jkey] = jfn(*jargs)
            except BaseException:
                for _, fut in futs:
                    fut.cancel()
                for _, fut in futs:
                    if not fut.cancelled():
                        with contextlib.suppress(Exception):
                            fut.result()
                raise
            for jkey, fut in futs:
                results[jkey] = fut.result()
    else:
        for jkey, (jfn, *jargs) in worker_jobs:
            results[jkey] = jfn(*jargs)
        for jkey, (jfn, *jargs) in main_jobs:
            results[jkey] = jfn(*jargs)
    return results, executor


def compute_track_node_helper(
    session: Any,
    *,
    node_name: str,
    track: Track,
    track_sends: dict[str, SendRoute],
    has_synth_mod: bool,
    cached_source: AudioBuffer | None,
    validated_fingerprints: dict[str, tuple[int, str]] | None,
    tl: Timeline,
    total: int,
    param_curves: dict[Any, Any],
    apply_track_channel_strip: Any,
) -> tuple[Any, ...]:
    """Compute a single track node (source render + channel strip) for wave execution."""
    used_frozen = used_frozen_fx = clear_freeze = False
    new_source: AudioBuffer | None = None
    if track.is_frozen and track.frozen_audio is not None:
        fs = track.freeze_state
        if fs is None:
            clear_freeze = True
        else:
            ok = fs.fingerprint is None
            if not ok:
                cfp = (
                    validated_fingerprints.get(node_name)
                    if validated_fingerprints is not None
                    else None
                )
                cur_fp = (
                    cfp[1]
                    if cfp is not None and cfp[0] == id(fs)
                    else track_freeze_fingerprint(
                        cast("Session", session), track, fs.mode
                    )
                )
                ok = cur_fp == fs.fingerprint
            if ok:
                aligned = track.frozen_audio.pad_or_trim(total)
                used_frozen = True
                used_frozen_fx = fs.mode == "pre_fader"
                if not used_frozen_fx:
                    new_source = aligned
            else:
                clear_freeze = True
    if not used_frozen:
        if cached_source is not None and not has_synth_mod:
            aligned = cached_source
        else:
            aligned = session._assemble_track_source(track, tl, total, param_curves)
            if not has_synth_mod:
                new_source = aligned
    aligned, post_fx, pre_fx_buf, pre_fader, post_fader_unp = apply_track_channel_strip(
        aligned,
        track,
        node_name,
        track_sends,
        used_frozen_fx=used_frozen_fx,
    )
    return (
        aligned,
        post_fx,
        pre_fx_buf,
        pre_fader,
        post_fader_unp,
        new_source,
        clear_freeze,
    )


def compute_bus_node_helper(
    session: Any,
    *,
    b_name: str,
    bus: Any,
    b_buf: AudioBuffer,
    bus_sends: dict[str, SendRoute],
    tl: Timeline,
    total: int,
    param_curves: dict[Any, Any],
    fx_curves: dict[Any, Any],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    apply_fader_param: Any,
    apply_width_only: Any,
    apply_width_pan: Any,
    resolve_sidechain_trigger: Any,
    bus_in_lat: int = 0,
    bus_out_lat: int | None = None,
    sc_accum_lat: dict[str, int] | None = None,
    sidechain_resolver: Any = None,
) -> tuple[AudioBuffer, AudioBuffer, AudioBuffer | None, AudioBuffer]:
    """Compute a single bus node (FX + fader/pan/width/sidechain/delay) for wave execution."""
    b_buf = apply_trim_param_helper(b_buf, param_curves, "bus", b_name, bus.trim_db)
    bus_pre_fx = b_buf
    if bus.fx is not None:
        sc_key = (
            f"bus:{b_name}" if f"bus:{b_name}" in sidechain_trigger_accum else b_name
        )
        b_sc = sidechain_trigger_accum.get(sc_key)
        if b_sc is not None and sc_accum_lat is not None:
            b_sc = align_buffer_latency(
                b_sc, sc_accum_lat.get(sc_key, 0), bus_in_lat, total
            )
        b_buf = bus.fx.process(
            b_buf,
            param_curves=session._fx_curves_for(fx_curves, "bus", b_name),
            timeline=tl,
            sidechain_trigger=b_sc,
            sidechain_resolver=sidechain_resolver,
        ).pad_or_trim(total)
    if bus.phase_invert:
        b_buf = AudioBuffer(-b_buf.data)
    bus_pre_fader = b_buf
    needs_unp = any(
        (not s.pre_fader)
        and (
            s.pan is not None
            or lookup_send_curve(param_curves, "bus", b_name, "send_pan", s.target)
            is not None
        )
        for s in bus_sends.values()
    )
    b_faded = apply_fader_param(b_buf, "bus", b_name, bus.fader_db)
    bus_post_fader_unp = (
        apply_width_only(
            b_faded,
            "bus",
            b_name,
            bus.width,
            width_automation=bus.width_automation,
        )
        if needs_unp
        else None
    )
    b_buf = apply_width_pan(
        b_faded,
        "bus",
        b_name,
        bus.width,
        bus.pan,
        pan_automation=bus.pan_automation,
        width_automation=bus.width_automation,
        pan_mode=bus.pan_mode,
        pan_law=bus.pan_law,
        pan_l=bus.pan_l,
        pan_r=bus.pan_r,
    )
    post_bus_lat = bus_out_lat if bus_out_lat is not None else bus_in_lat
    if bus.volume_automation is not None:
        if post_bus_lat > 0:
            vol_curve = shift_curve_right(
                bus.volume_automation.evaluate(tl, total, default=0.0), post_bus_lat
            )
            b_buf = apply_gain_db_curve(b_buf, vol_curve)
            if bus_post_fader_unp is not None:
                bus_post_fader_unp = apply_gain_db_curve(bus_post_fader_unp, vol_curve)
        else:
            b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)
            if bus_post_fader_unp is not None:
                bus_post_fader_unp = apply_volume_automation(
                    bus_post_fader_unp, bus.volume_automation, tl
                )
    b_mute_c = param_curves.get(("bus", b_name, "mute", None))
    if post_bus_lat > 0 and b_mute_c is None and bus.mute_automation is not None:
        b_mute_c = shift_curve_right(
            bus.mute_automation.evaluate(tl, total, default=0.0), post_bus_lat
        )
        b_mute_lane = None
    else:
        b_mute_lane = bus.mute_automation
    b_buf = apply_mute_gate_helper(b_buf, b_mute_lane, b_mute_c, tl, total)
    if bus_post_fader_unp is not None:
        bus_post_fader_unp = apply_mute_gate_helper(
            bus_post_fader_unp, b_mute_lane, b_mute_c, tl, total
        )
    b_buf, _, bus_post_fader_unp = apply_node_sidechains_and_delay_helper(
        session,
        "bus",
        b_name,
        b_buf,
        bus_post_fader_unp,
        bus.delay_ms,
        resolve_sidechain_trigger,
        total,
    )
    return b_buf, bus_pre_fader, bus_post_fader_unp, bus_pre_fx


def apply_track_channel_strip_helper(
    session: Any,
    raw_buf: AudioBuffer,
    track: Track,
    node_name: str,
    track_sends: dict[str, SendRoute],
    *,
    tl: Timeline,
    total: int,
    param_curves: dict[Any, Any],
    fx_curves: dict[Any, Any],
    sidechain_trigger_accum: dict[str, AudioBuffer],
    apply_fader_param: Any,
    apply_width_only: Any,
    apply_width_pan: Any,
    resolve_sidechain_trigger: Any,
    used_frozen_fx: bool = False,
    apply_offset: bool = False,
    sc_accum_lat: dict[str, int] | None = None,
    sidechain_resolver: Any = None,
    track_out_lat: int = 0,
    capture_pre_fader: bool = False,
) -> tuple[
    AudioBuffer,
    AudioBuffer,
    AudioBuffer,
    AudioBuffer | None,
    AudioBuffer | None,
]:
    """Run a track's channel strip (offset, trim, FX, fader, width/pan, automation, mute, sidechain/delay)."""
    aligned = raw_buf
    if apply_offset and track.offset_samples != 0:
        shifted = np.zeros((2, total), dtype=np.float32)
        accumulate_buffer_into(shifted, total, aligned, track.offset_samples)
        aligned = AudioBuffer(shifted)
    pre_fx_buf = aligned
    if not used_frozen_fx:
        aligned = apply_trim_param_helper(
            aligned, param_curves, "track", node_name, track.trim_db
        )
        pre_fx_buf = aligned
        if track.fx is not None:
            sc_key = (
                f"track:{node_name}"
                if f"track:{node_name}" in sidechain_trigger_accum
                else node_name
            )
            sc_trig = sidechain_trigger_accum.get(sc_key)
            if sc_trig is not None and sc_accum_lat is not None:
                sc_trig = align_buffer_latency(
                    sc_trig, sc_accum_lat.get(sc_key, 0), 0, total
                )
            aligned = track.fx.process(
                aligned,
                param_curves=session._fx_curves_for(fx_curves, "track", node_name),
                timeline=tl,
                sidechain_trigger=sc_trig,
                sidechain_resolver=sidechain_resolver,
            ).pad_or_trim(total)
        if track.phase_invert:
            aligned = AudioBuffer(-aligned.data)
    post_fx = aligned.pad_or_trim(total)
    pre_fader = aligned
    needs_unpanned_post_fader = any(
        (not s.pre_fader)
        and (
            s.pan is not None
            or lookup_send_curve(param_curves, "track", node_name, "send_pan", s.target)
            is not None
        )
        for s in track_sends.values()
    )
    faded = apply_fader_param(aligned, "track", node_name, track.fader_db)
    post_fader_unpanned = (
        apply_width_only(
            faded,
            "track",
            node_name,
            track.width,
            width_automation=track.width_automation,
        )
        if needs_unpanned_post_fader
        else None
    )
    eff_track_law: PanLaw = (
        track.pan_law if track.pan_law is not None else session.pan_law
    )
    aligned = apply_width_pan(
        faded,
        "track",
        node_name,
        track.width,
        track.pan,
        pan_automation=track.pan_automation,
        width_automation=track.width_automation,
        pan_mode=track.pan_mode,
        pan_law=eff_track_law,
        pan_l=track.pan_l,
        pan_r=track.pan_r,
    )
    if track.volume_automation is not None:
        if track_out_lat > 0:
            vol_curve = shift_curve_right(
                track.volume_automation.evaluate(tl, total, default=0.0), track_out_lat
            )
            aligned = apply_gain_db_curve(aligned, vol_curve)
            if post_fader_unpanned is not None:
                post_fader_unpanned = apply_gain_db_curve(
                    post_fader_unpanned, vol_curve
                )
        else:
            aligned = apply_volume_automation(aligned, track.volume_automation, tl)
            if post_fader_unpanned is not None:
                post_fader_unpanned = apply_volume_automation(
                    post_fader_unpanned, track.volume_automation, tl
                )
    aligned, post_fader_unpanned = apply_legacy_automation_clips_helper(
        session,
        track,
        node_name,
        aligned,
        post_fader_unpanned,
        tl,
        eff_track_law,
        pdc_offset=track_out_lat,
    )
    mute_curve = param_curves.get(("track", node_name, "mute", None))
    if track_out_lat > 0 and mute_curve is None and track.mute_automation is not None:
        mute_curve = shift_curve_right(
            track.mute_automation.evaluate(tl, total, default=0.0), track_out_lat
        )
        t_mute_lane = None
    else:
        t_mute_lane = track.mute_automation
    aligned = apply_mute_gate_helper(aligned, t_mute_lane, mute_curve, tl, total)
    if post_fader_unpanned is not None:
        post_fader_unpanned = apply_mute_gate_helper(
            post_fader_unpanned, t_mute_lane, mute_curve, tl, total
        )
    has_pre_fader_send = capture_pre_fader or any(
        send.pre_fader for send in track_sends.values()
    )
    aligned = aligned.pad_or_trim(total)
    pre_fader_aligned = pre_fader.pad_or_trim(total) if has_pre_fader_send else None
    if post_fader_unpanned is not None:
        post_fader_unpanned = post_fader_unpanned.pad_or_trim(total)
    aligned, pre_fader_aligned, post_fader_unpanned = (
        apply_node_sidechains_and_delay_helper(
            session,
            "track",
            node_name,
            aligned,
            post_fader_unpanned,
            track.delay_ms,
            resolve_sidechain_trigger,
            total,
            pre_fader=pre_fader_aligned,
        )
    )
    return aligned, post_fx, pre_fx_buf, pre_fader_aligned, post_fader_unpanned


def record_tap_capture_helper(
    tap_capture: dict[str, dict[str, AudioBuffer]] | None,
    track_name: str,
    *,
    pre_fx: AudioBuffer | None,
    pre_fader: AudioBuffer | None,
    post_fader: AudioBuffer,
    internal_total: int,
) -> None:
    """Record pre_fx, pre_fader, and post_fader tap buffers for a track when requested."""
    if tap_capture is None:
        return
    tap_capture[track_name] = {
        "pre_fx": (
            pre_fx if pre_fx is not None else AudioBuffer.silence(internal_total)
        ),
        "pre_fader": pre_fader if pre_fader is not None else post_fader,
        "post_fader": post_fader,
    }


def finalize_tap_capture_helper(
    tap_capture: dict[str, dict[str, AudioBuffer]] | None,
    pdc_plan: dict[str, Any],
    max_pdc: int,
    total: int,
) -> None:
    """Trim captured track tap buffers (pre_fx, pre_fader, post_fader) to output length."""
    if tap_capture is None:
        return
    from vibewhl.assembly._session_pdc import trim_latency_buffer

    for tn, tdict in list(tap_capture.items()):
        t_lat = pdc_plan["track_out_lat"].get(tn, 0) if max_pdc > 0 else 0
        tap_capture[tn] = {
            "pre_fx": trim_latency_buffer(tdict["pre_fx"], 0, total),
            "pre_fader": trim_latency_buffer(tdict["pre_fader"], t_lat, total),
            "post_fader": trim_latency_buffer(tdict["post_fader"], t_lat, total),
        }


def commit_bus_wave_node_helper(
    *,
    nn: str,
    mode: str,
    meta: tuple[Any, ...],
    computed: dict[tuple[str, str], Any],
    audible_buses: set[str] | None,
    cache: Any,
    rendered_buses: dict[str, AudioBuffer],
    route_sends: Any,
    pdc_plan: dict[str, Any],
    max_pdc: int,
    buses_to_master: set[str],
    active_buses: set[str],
    mix_raw_arr: np.ndarray,
    bus_accum: dict[str, np.ndarray],
    accum_inplace: Any,
) -> None:
    """Commit a computed or reused bus wave node into stems, sends, and downstream accumulators."""
    from vibewhl.assembly._session_pdc import pdc_bus_delta, pdc_master_delta

    bus, bus_sends = meta[1], meta[2]
    b_is_audible = audible_buses is None or nn in audible_buses
    if mode == "reused":
        cb = meta[3]
        b_buf = cb["buf"]
        bus_pre_fader = cb["pre_fader"]
        bus_post_fader_unpanned = cb["post_fader_unpanned"]
        bus_pre_fx = cb.get("pre_fx")
    else:
        b_buf, bus_pre_fader, bus_post_fader_unpanned, bus_pre_fx = computed[
            ("bus", nn)
        ]
        cache.mark_changed("bus", nn)
    cache.record_bus(
        nn,
        buf=b_buf,
        pre_fader=bus_pre_fader,
        post_fader_unpanned=bus_post_fader_unpanned,
        pre_fx=bus_pre_fx,
    )
    rendered_buses[nn] = b_buf
    route_sends(
        "bus",
        nn,
        bus_sends,
        b_buf,
        bus_pre_fader,
        bus_post_fader_unpanned,
        bus_pre_fx,
        b_is_audible,
    )
    out_target = bus.output_bus
    b_lat = pdc_plan["bus_out_lat"].get(nn, 0) if max_pdc else 0
    if out_target is None or out_target == "master":
        if nn in buses_to_master:
            accum_inplace(mix_raw_arr, b_buf, pdc_master_delta(pdc_plan, b_lat))
    elif out_target in active_buses and (
        b_is_audible or (audible_buses is not None and out_target not in audible_buses)
    ):
        accum_inplace(
            bus_accum[out_target], b_buf, pdc_bus_delta(pdc_plan, out_target, b_lat)
        )
        cache.cur_bus_contributors[out_target].add(("bus", nn))
