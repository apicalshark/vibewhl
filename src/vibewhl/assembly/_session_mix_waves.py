"""Wave-parallel mix graph helpers and DawDreamer/Faust main-thread scheduling."""

from __future__ import annotations

import contextlib
import importlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

from vibewhl.assembly._session_freeze import track_freeze_fingerprint
from vibewhl.assembly._session_mix_helpers import (
    apply_mute_gate_helper,
    apply_node_sidechains_and_delay_helper,
    apply_trim_param_helper,
    lookup_send_curve,
)
from vibewhl.core.automation import apply_volume_automation
from vibewhl.core.buffer import AudioBuffer

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import SendRoute, Track
    from vibewhl.assembly.session import Session
    from vibewhl.core.timeline import Timeline

_FAUST_MODULES = frozenset(
    {
        "vibewhl.instruments.faust_synths",
        "vibewhl.instruments.faust_sfx",
        "vibewhl.instruments.parameterized_synths",
        "vibewhl.instruments.electric_piano",
        "vibewhl.instruments.physical_synth",
    }
)
_FAUST_FX_MODULES = frozenset(
    {
        "vibewhl.fx.reverb",
        "vibewhl.fx.studio_reverb",
        "vibewhl.fx.routing",
        "vibewhl.fx._builders_core",
    }
)


def _obj_uses_dawdreamer(obj: Any, _seen: set[int] | None = None) -> bool:
    if obj is None:
        return False
    oid = id(obj)
    if _seen is None:
        _seen = set()
    if oid in _seen:
        return False
    _seen.add(oid)
    if any(cls.__module__ in _FAUST_MODULES for cls in type(obj).__mro__):
        return True
    for attr in ("instrument", "_synth", "_inner"):
        sub = getattr(obj, attr, None)
        if sub is not None and _obj_uses_dawdreamer(sub, _seen):
            return True
    for attr in ("layers", "instruments", "children"):
        sub = getattr(obj, attr, None)
        if isinstance(sub, (list, tuple)):
            for item in sub:
                inst = getattr(item, "instrument", item)
                if _obj_uses_dawdreamer(inst, _seen):
                    return True
    return False


def _fx_uses_dawdreamer(fx: Any) -> bool:
    if fx is None:
        return False
    for st in getattr(fx, "_stages", ()):
        proc = getattr(st, "processor", None)
        if proc is not None and (
            getattr(proc, "__module__", "") in _FAUST_FX_MODULES
            or type(proc).__module__ in _FAUST_FX_MODULES
        ):
            return True
        nm = str(getattr(st, "name", "")).lower()
        if any(tok in nm for tok in ("faust", "reverb", "zita", "sidechain")):
            return True
    return False


def node_uses_dawdreamer(
    session: Any, node_kind: str, node_name: str, node: Any
) -> bool:
    """Return True if a track or bus node may invoke DawDreamer/Faust (requires main thread)."""
    if node_kind == "track" and _obj_uses_dawdreamer(getattr(node, "instrument", None)):
        return True
    if _fx_uses_dawdreamer(getattr(node, "fx", None)):
        return True
    return any(
        session._resolve_sidechain_target_node(sc.target) == (node_kind, node_name)
        for sc in session.sidechains
    )


def ensure_dawdreamer_on_main_thread() -> None:
    """Preload dawdreamer on the main thread before spawning worker threads (ADR 0005/JUCE)."""
    if (
        "dawdreamer" not in sys.modules
        and threading.current_thread() is threading.main_thread()
    ):
        with contextlib.suppress(ImportError):
            importlib.import_module("dawdreamer")


def execute_wave_jobs(
    worker_jobs: list[tuple[tuple[str, str], Any]],
    main_jobs: list[tuple[tuple[str, str], Any]],
    executor: Any,
    max_workers: int,
) -> tuple[dict[tuple[str, str], Any], Any]:
    """Run worker-safe wave jobs concurrently, then run main-thread-only jobs on the caller thread."""
    results: dict[tuple[str, str], Any] = {}
    if len(worker_jobs) > 1:
        ensure_dawdreamer_on_main_thread()
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=max_workers)
        futs = [
            (jkey, executor.submit(jfn, *jargs)) for jkey, (jfn, *jargs) in worker_jobs
        ]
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
) -> tuple[AudioBuffer, AudioBuffer, AudioBuffer | None, AudioBuffer]:
    """Compute a single bus node (FX + fader/pan/width/sidechain/delay) for wave execution."""
    b_buf = apply_trim_param_helper(b_buf, param_curves, "bus", b_name, bus.trim_db)
    bus_pre_fx = b_buf
    if bus.fx is not None:
        b_sc = sidechain_trigger_accum.get(
            f"bus:{b_name}"
        ) or sidechain_trigger_accum.get(b_name)
        b_buf = bus.fx.process(
            b_buf,
            param_curves=session._fx_curves_for(fx_curves, "bus", b_name),
            timeline=tl,
            sidechain_trigger=b_sc,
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
    if bus.volume_automation is not None:
        b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)
        if bus_post_fader_unp is not None:
            bus_post_fader_unp = apply_volume_automation(
                bus_post_fader_unp, bus.volume_automation, tl
            )
    b_mute_c = param_curves.get(("bus", b_name, "mute", None))
    b_buf = apply_mute_gate_helper(b_buf, bus.mute_automation, b_mute_c, tl, total)
    if bus_post_fader_unp is not None:
        bus_post_fader_unp = apply_mute_gate_helper(
            bus_post_fader_unp, bus.mute_automation, b_mute_c, tl, total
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
