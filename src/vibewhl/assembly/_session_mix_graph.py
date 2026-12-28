"""Session mixin: _SessionMixGraphMixin."""

import threading
from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._parallel_render import (
    chunk_render_waves,
    compute_mix_graph_retention_sets,
    estimate_reclaimed_buffer_bytes,
    release_process_memory,
    resolve_gc_reclaim_threshold_bytes,
    resolve_render_workers,
)
from vibewhl.assembly._session_freeze import track_freeze_fingerprint  # noqa: F401
from vibewhl.assembly._session_mix_helpers import (
    accum_inplace_helper,
    apply_fader_param_helper,
    apply_width_only_helper,
    apply_width_pan_helper,
    effective_sends_helper,
    route_node_sends_helper,
    validate_sidechain_routes_helper,
)
from vibewhl.assembly._session_mix_waves import (
    apply_track_channel_strip_helper,
    compute_bus_node_helper,
    compute_track_node_helper,
    execute_wave_jobs,
    node_uses_dawdreamer,
)
from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendRoute,
    Track,
)
from vibewhl.assembly._session_multiout import (
    is_live_multiout_track,
    try_render_and_route_multiout,
)
from vibewhl.assembly._session_pdc import (
    finalize_pdc_outputs,
    pdc_bus_delta,
    pdc_master_delta,
    resolve_shifted_bus_lane,
    shift_pdc_curves,
)
from vibewhl.assembly._session_variants import MixGraphCacheState
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import (
    CHANNELS,
    AudioBuffer,
    PanLaw,
    PanMode,
)
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.assembly.session import Session
else:
    _SessionMixinHost = object


class _SessionMixGraphMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _render_mix_graph(
        self,
        tl: Timeline,
        total: int,
        *,
        bus_order: list[str],
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        audible_tracks: set[str] | None = None,
        needed_tracks: set[str] | None = None,
        audible_buses: set[str] | None = None,
        needed_buses: set[str] | None = None,
        post_master_fx: FXChain | None = None,
        out_curves: dict[str, Any] | None = None,
        validated_fingerprints: dict[str, tuple[int, str]] | None = None,
        mute_overrides: dict[tuple[str, str], bool] | None = None,
        base_cache: dict[str, Any] | None = None,
        out_cache: dict[str, Any] | None = None,
        tap_capture: dict[str, dict[str, AudioBuffer]] | None = None,
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        """Render tracks, sidechains, buses/auxes, and pre-master FX into ``mix_raw``."""
        del bus_order
        prev_midi_cache = getattr(self, "_render_midi_cache", None)
        prev_midi_cache_lock = getattr(self, "_render_midi_cache_lock", None)
        prev_mute_overrides: Any = getattr(self, "_mute_overrides", None)
        self._render_midi_cache = {}
        self._render_midi_cache_lock: Any = threading.Lock()
        self._mute_overrides: Any = (
            mute_overrides if mute_overrides is not None else prev_mute_overrides
        )
        try:
            return self._render_mix_graph_impl(
                tl,
                total,
                mod_entries=mod_entries,
                audible_tracks=audible_tracks,
                needed_tracks=needed_tracks,
                audible_buses=audible_buses,
                needed_buses=needed_buses,
                post_master_fx=post_master_fx,
                out_curves=out_curves,
                validated_fingerprints=validated_fingerprints,
                base_cache=base_cache,
                out_cache=out_cache,
                tap_capture=tap_capture,
            )
        finally:
            self._render_midi_cache = prev_midi_cache
            self._render_midi_cache_lock = prev_midi_cache_lock
            if mute_overrides is not None:
                self._mute_overrides = prev_mute_overrides

    def _render_mix_graph_impl(
        self,
        tl: Timeline,
        total: int,
        *,
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        audible_tracks: set[str] | None = None,
        needed_tracks: set[str] | None = None,
        audible_buses: set[str] | None = None,
        needed_buses: set[str] | None = None,
        post_master_fx: FXChain | None = None,
        out_curves: dict[str, Any] | None = None,
        validated_fingerprints: dict[str, tuple[int, str]] | None = None,
        base_cache: dict[str, Any] | None = None,
        out_cache: dict[str, Any] | None = None,
        tap_capture: dict[str, dict[str, AudioBuffer]] | None = None,
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        if mod_entries is None:
            mod_entries = self._collect_modulation_entries(
                tl, post_master_fx=post_master_fx
            )
        render_waves = self._render_waves(tl, entries=mod_entries)

        # Validate sidechain targets/triggers up front.
        validate_sidechain_routes_helper(self)

        (
            active_tracks,
            active_buses,
            audible_tracks,
            audible_buses,
            tracks_to_master,
            buses_to_master,
        ) = cast(Any, self)._resolve_mix_graph_nodes(
            needed_tracks,
            needed_buses,
            audible_tracks,
            audible_buses,
            mod_entries=mod_entries,
        )

        pdc_plan = self._compute_pdc_latency_plan(
            render_waves=render_waves,
            active_tracks=active_tracks,
            active_buses=active_buses,
            audible_tracks=audible_tracks,
            audible_buses=audible_buses,
            tracks_to_master=tracks_to_master,
            buses_to_master=buses_to_master,
            validated_fingerprints=validated_fingerprints,
        )
        max_pdc = int(pdc_plan["max_graph_lat"])
        internal_total = total + max_pdc if max_pdc > 0 else total

        rendered_stems: dict[str, AudioBuffer] = {}
        rendered_post_fx: dict[str, AudioBuffer] = {}
        rendered_buses: dict[str, AudioBuffer] = {}
        source_cache: dict[str, AudioBuffer] = {}
        retain_all_intermediates, retain_src_tracks, retain_pfx_tracks = (
            compute_mix_graph_retention_sets(self, mod_entries, out_cache)
        )
        bus_accum: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros((CHANNELS, internal_total), dtype=np.float32)
        )
        sidechain_trigger_accum_arr: dict[str, np.ndarray] = {}
        sidechain_trigger_accum: dict[str, AudioBuffer] = {}
        mix_raw_arr = np.zeros((CHANNELS, internal_total), dtype=np.float32)

        param_curves: dict[tuple[Any, ...], np.ndarray] = {}
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}

        # Variant cache state: capture when out_cache is provided, reuse when base_cache matches total.
        cache = MixGraphCacheState(
            cast("Session", self),
            total,
            active_tracks,
            active_buses,
            base_cache=base_cache,
            out_cache=out_cache,
            pdc_plan=pdc_plan,
        )

        def _refresh_curves_for(nodes: set[tuple[str, str]]) -> None:
            p_c, f_c = self._build_curves(
                tl,
                internal_total,
                source_cache=source_cache,
                entries=mod_entries,
                post_master_fx=post_master_fx,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                target_nodes=nodes,
            )
            shift_pdc_curves(p_c, f_c, pdc_plan, session=self)
            param_curves.update(p_c)
            fx_curves.update(f_c)

        def _param_curve(
            owner_kind: str, owner: str, category: str, extra: Any = None
        ) -> np.ndarray | None:
            return param_curves.get((owner_kind, owner, category, extra))

        def _apply_width_only(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_width: float,
            *,
            width_automation: AutomationLane | None = None,
        ) -> AudioBuffer:
            w_curve, width_automation = resolve_shifted_bus_lane(
                owner_kind,
                owner,
                _param_curve(owner_kind, owner, "width"),
                width_automation,
                tl,
                internal_total,
                static_width,
                pdc_plan,
            )
            return apply_width_only_helper(
                buf,
                w_curve,
                static_width,
                tl,
                width_automation=width_automation,
            )

        def _apply_width_pan(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_width: float,
            static_pan: float,
            *,
            pan_automation: AutomationLane | None = None,
            width_automation: AutomationLane | None = None,
            pan_mode: PanMode = "balance",
            pan_law: PanLaw | None = None,
            pan_l: float = -1.0,
            pan_r: float = 1.0,
        ) -> AudioBuffer:
            pan_l_c = _param_curve(owner_kind, owner, "pan_l")
            pan_r_c = _param_curve(owner_kind, owner, "pan_r")
            w_curve, width_automation = resolve_shifted_bus_lane(
                owner_kind,
                owner,
                _param_curve(owner_kind, owner, "width"),
                width_automation,
                tl,
                internal_total,
                static_width,
                pdc_plan,
            )
            p_curve, pan_automation = resolve_shifted_bus_lane(
                owner_kind,
                owner,
                _param_curve(owner_kind, owner, "pan"),
                pan_automation,
                tl,
                internal_total,
                static_pan,
                pdc_plan,
            )
            return apply_width_pan_helper(
                buf,
                w_curve,
                p_curve,
                static_width,
                static_pan,
                tl,
                self.pan_law,
                pan_automation=pan_automation,
                width_automation=width_automation,
                pan_mode=pan_mode,
                pan_law=pan_law,
                pan_l=pan_l_c if pan_l_c is not None else pan_l,
                pan_r=pan_r_c if pan_r_c is not None else pan_r,
            )

        def _apply_fader_param(
            buf: AudioBuffer, owner_kind: str, owner: str, static_fader_db: float
        ) -> AudioBuffer:
            pdc_off = 0
            if max_pdc > 0:
                if owner_kind == "track":
                    pdc_off = pdc_plan["track_out_lat"].get(owner, 0)
                elif owner_kind == "bus":
                    pdc_off = pdc_plan["bus_out_lat"].get(
                        owner, pdc_plan["bus_in_lat"].get(owner, 0)
                    )
            return apply_fader_param_helper(
                buf,
                param_curves,
                owner_kind,
                owner,
                static_fader_db,
                self._vca_groups_for(owner_kind, owner),
                tl,
                internal_total,
                pdc_offset=pdc_off,
            )

        _accum_inplace = accum_inplace_helper

        from vibewhl.assembly._session_pdc import make_mix_graph_sidechain_resolvers

        _resolve_sidechain_trigger, _make_fx_sc_res = (
            make_mix_graph_sidechain_resolvers(
                self,
                internal_total=internal_total,
                tl=tl,
                source_cache=source_cache,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                pdc_plan=pdc_plan,
            )
        )

        # Pre-evaluate VCA group modulation curves before processing member tracks/buses.
        if self.vca_groups:
            _refresh_curves_for({("vca", v_name) for v_name in self.vca_groups})

        def _apply_track_channel_strip(
            raw_buf: AudioBuffer,
            track: Track,
            node_name: str,
            track_sends: dict[str, SendRoute],
            *,
            used_frozen_fx: bool = False,
            apply_offset: bool = False,
        ) -> tuple[
            AudioBuffer,
            AudioBuffer,
            AudioBuffer,
            AudioBuffer | None,
            AudioBuffer | None,
        ]:
            t_out_lat = (
                pdc_plan["track_out_lat"].get(node_name, 0) if max_pdc > 0 else 0
            )
            return apply_track_channel_strip_helper(
                self,
                raw_buf,
                track,
                node_name,
                track_sends,
                tl=tl,
                total=internal_total,
                param_curves=param_curves,
                fx_curves=fx_curves,
                sidechain_trigger_accum=sidechain_trigger_accum,
                apply_fader_param=_apply_fader_param,
                apply_width_only=_apply_width_only,
                apply_width_pan=_apply_width_pan,
                resolve_sidechain_trigger=_resolve_sidechain_trigger,
                used_frozen_fx=used_frozen_fx,
                apply_offset=apply_offset,
                sc_accum_lat=pdc_plan["sc_accum_lat"] if max_pdc > 0 else None,
                sidechain_resolver=_make_fx_sc_res(0),
                track_out_lat=t_out_lat,
                capture_pre_fader=(tap_capture is not None),
            )

        def _compute_track_node(
            node_name: str,
            track: Track,
            track_sends: dict[str, SendRoute],
            has_synth_mod: bool,
            cached_source: AudioBuffer | None,
        ) -> tuple[Any, ...]:
            return compute_track_node_helper(
                self,
                node_name=node_name,
                track=track,
                track_sends=track_sends,
                has_synth_mod=has_synth_mod,
                cached_source=cached_source,
                validated_fingerprints=validated_fingerprints,
                tl=tl,
                total=internal_total,
                param_curves=param_curves,
                apply_track_channel_strip=_apply_track_channel_strip,
            )

        def _compute_bus_node(
            b_name: str, bus: Any, b_buf: AudioBuffer, bus_sends: dict[str, SendRoute]
        ) -> tuple[AudioBuffer, AudioBuffer, AudioBuffer | None, AudioBuffer]:
            b_lat = pdc_plan["bus_in_lat"].get(b_name, 0) if max_pdc > 0 else 0
            b_out_lat = pdc_plan["bus_out_lat"].get(b_name, b_lat) if max_pdc > 0 else 0
            return compute_bus_node_helper(
                self,
                b_name=b_name,
                bus=bus,
                b_buf=b_buf,
                bus_sends=bus_sends,
                tl=tl,
                total=internal_total,
                param_curves=param_curves,
                fx_curves=fx_curves,
                sidechain_trigger_accum=sidechain_trigger_accum,
                apply_fader_param=_apply_fader_param,
                apply_width_only=_apply_width_only,
                apply_width_pan=_apply_width_pan,
                resolve_sidechain_trigger=_resolve_sidechain_trigger,
                bus_in_lat=b_lat,
                bus_out_lat=b_out_lat,
                sc_accum_lat=pdc_plan["sc_accum_lat"] if max_pdc > 0 else None,
                sidechain_resolver=_make_fx_sc_res(b_lat),
            )

        def _route_sends(
            okind: str,
            oname: str,
            sends: dict[str, SendRoute],
            main_b: AudioBuffer,
            pre_f: AudioBuffer | None,
            unp: AudioBuffer | None,
            pre_fx: AudioBuffer | None,
            is_aud: bool,
        ) -> None:
            route_node_sends_helper(
                cast("Session", self),
                owner_kind=okind,
                owner_name=oname,
                sends=sends,
                main_buf=main_b,
                pre_fader_buf=pre_f,
                post_fader_unpanned=unp,
                pre_fx_buf=pre_fx,
                is_audible=is_aud,
                active_buses=active_buses,
                audible_buses=audible_buses,
                bus_accum=bus_accum,
                sidechain_trigger_accum_arr=sidechain_trigger_accum_arr,
                sidechain_trigger_accum=sidechain_trigger_accum,
                cur_bus_contributors=cache.cur_bus_contributors,
                cur_sc_contributors=cache.cur_sc_contributors,
                param_curves=param_curves,
                total=internal_total,
                pdc_plan=pdc_plan if max_pdc > 0 else None,
            )

        # Process Tracks and Buses in deterministic bounded-RAM topological sub-waves.
        max_workers = resolve_render_workers()
        gc_threshold_bytes = resolve_gc_reclaim_threshold_bytes()
        reclaimed_bytes = 0
        executor: Any = None
        try:
            for wave in chunk_render_waves(render_waves, max_workers):
                active_wave: list[tuple[str, str]] = []
                for nk, nn in wave:
                    if nk == "track":
                        if nn in active_tracks:
                            active_wave.append((nk, nn))
                    elif nn in active_buses:
                        active_wave.append((nk, nn))
                    else:
                        bus_accum.pop(nn, None)
                if not active_wave:
                    continue
                _refresh_curves_for(set(active_wave))

                wave_meta: dict[tuple[str, str], Any] = {}
                worker_jobs: list[tuple[tuple[str, str], Any]] = []
                main_jobs: list[tuple[tuple[str, str], Any]] = []
                for nk, nn in active_wave:
                    if nk == "track":
                        track = self.tracks[nn]
                        t_sends = effective_sends_helper(
                            param_curves, "track", nn, track.sends
                        )
                        if is_live_multiout_track(track):
                            wave_meta[(nk, nn)] = ("multiout", track, t_sends)
                            continue
                        cached_t = cache.try_reuse_track(nn, param_curves, fx_curves)
                        if cached_t is not None:
                            wave_meta[(nk, nn)] = ("reused", track, t_sends, cached_t)
                            continue
                        has_smod = any(
                            k == "track" and o == nn and cat == "synth"
                            for (k, o, cat, _) in param_curves
                        )
                        wave_meta[(nk, nn)] = ("compute", track, t_sends)
                        job = (
                            (nk, nn),
                            (
                                _compute_track_node,
                                nn,
                                track,
                                t_sends,
                                has_smod,
                                source_cache.get(nn),
                            ),
                        )
                        if node_uses_dawdreamer(self, "track", nn, track):
                            main_jobs.append(job)
                        else:
                            worker_jobs.append(job)
                    else:
                        bus = self.buses[nn]
                        b_raw = bus_accum.pop(nn, None)
                        b_in = (
                            AudioBuffer._from_trusted(b_raw)
                            if b_raw is not None
                            else AudioBuffer.silence(internal_total)
                        )
                        b_sends = effective_sends_helper(
                            param_curves, "bus", nn, bus.sends
                        )
                        cached_b = cache.try_reuse_bus(nn, param_curves, fx_curves)
                        if cached_b is not None:
                            wave_meta[(nk, nn)] = ("reused", bus, b_sends, cached_b)
                            continue
                        wave_meta[(nk, nn)] = ("compute", bus, b_sends)
                        b_job = ((nk, nn), (_compute_bus_node, nn, bus, b_in, b_sends))
                        if node_uses_dawdreamer(self, "bus", nn, bus):
                            main_jobs.append(b_job)
                        else:
                            worker_jobs.append(b_job)

                computed, executor = execute_wave_jobs(
                    worker_jobs, main_jobs, executor, max_workers
                )

                # Commit wave results deterministically in wave order on main thread.
                for nk, nn in active_wave:
                    meta = wave_meta[(nk, nn)]
                    mode = meta[0]
                    if nk == "track":
                        track, track_sends = meta[1], meta[2]
                        is_audible = audible_tracks is None or nn in audible_tracks

                        if mode == "multiout":

                            def _build_mo_callbacks(
                                _t: Track,
                                _n: str,
                                _s: dict[str, SendRoute],
                                _a: bool,
                            ) -> tuple[Any, Any]:
                                def _strip(
                                    raw_b: AudioBuffer,
                                ) -> tuple[
                                    AudioBuffer,
                                    AudioBuffer,
                                    AudioBuffer,
                                    AudioBuffer | None,
                                    AudioBuffer | None,
                                ]:
                                    return _apply_track_channel_strip(
                                        raw_b, _t, _n, _s, apply_offset=True
                                    )

                                def _sends(
                                    mb: AudioBuffer,
                                    pf: AudioBuffer | None,
                                    up: AudioBuffer | None,
                                    pfx: AudioBuffer,
                                ) -> None:
                                    _route_sends(
                                        "track",
                                        _n,
                                        _s,
                                        mb,
                                        pf,
                                        up,
                                        pfx.pad_or_trim(internal_total),
                                        _a,
                                    )

                                return _strip, _sends

                            _apply_mo_strip, _route_mo_sends = _build_mo_callbacks(
                                track, nn, track_sends, is_audible
                            )
                            if try_render_and_route_multiout(
                                cast("Session", self),
                                track,
                                nn,
                                tl,
                                internal_total,
                                param_curves,
                                audible_tracks=audible_tracks,
                                active_buses=active_buses,
                                audible_buses=audible_buses,
                                tracks_to_master=tracks_to_master,
                                bus_accum=bus_accum,
                                mix_raw_arr=mix_raw_arr,
                                rendered_post_fx=rendered_post_fx,
                                rendered_stems=rendered_stems,
                                accum_inplace=_accum_inplace,
                                apply_channel_strip=_apply_mo_strip,
                                route_track_sends=_route_mo_sends,
                                pdc_plan=pdc_plan if max_pdc > 0 else None,
                            ):
                                if tap_capture is not None:
                                    tap_capture[nn] = {
                                        "pre_fx": rendered_stems.get(
                                            nn, AudioBuffer.silence(internal_total)
                                        ),
                                        "pre_fader": rendered_post_fx.get(
                                            nn, AudioBuffer.silence(internal_total)
                                        ),
                                        "post_fader": rendered_stems.get(
                                            nn, AudioBuffer.silence(internal_total)
                                        ),
                                    }
                                cache.mark_changed("track", nn)
                                continue
                        if mode == "reused":
                            ct = meta[3]
                            aligned = ct["stem"]
                            rendered_post_fx[nn] = ct["post_fx"]
                            pre_fader_aligned = ct["pre_fader"]
                            post_fader_unpanned = ct["post_fader_unpanned"]
                            if nn in cache.base_source_cache:
                                source_cache[nn] = cache.base_source_cache[nn]
                            pre_fx_for_sends = source_cache.get(nn)
                        else:
                            (
                                aligned,
                                post_fx,
                                pre_fx_buf,
                                pre_fader_aligned,
                                post_fader_unpanned,
                                new_src,
                                clear_freeze,
                            ) = computed[(nk, nn)]
                            if clear_freeze:
                                track.freeze_state = None
                            if new_src is not None and (
                                retain_all_intermediates or nn in retain_src_tracks
                            ):
                                source_cache[nn] = new_src
                            if retain_all_intermediates or nn in retain_pfx_tracks:
                                rendered_post_fx[nn] = post_fx
                            pre_fx_for_sends = pre_fx_buf.pad_or_trim(internal_total)
                            cache.mark_changed("track", nn)
                        cache.record_track(
                            nn,
                            stem=aligned,
                            post_fx=rendered_post_fx.get(nn, aligned),
                            pre_fader=pre_fader_aligned,
                            post_fader_unpanned=post_fader_unpanned,
                        )
                        if is_audible:
                            rendered_stems[nn] = aligned
                        if tap_capture is not None:
                            tap_capture[nn] = {
                                "pre_fx": (
                                    pre_fx_for_sends
                                    if pre_fx_for_sends is not None
                                    else AudioBuffer.silence(internal_total)
                                ),
                                "pre_fader": (
                                    pre_fader_aligned
                                    if pre_fader_aligned is not None
                                    else aligned
                                ),
                                "post_fader": aligned,
                            }
                        _route_sends(
                            "track",
                            nn,
                            track_sends,
                            aligned,
                            pre_fader_aligned,
                            post_fader_unpanned,
                            pre_fx_for_sends,
                            is_audible,
                        )
                        t_lat = pdc_plan["track_out_lat"].get(nn, 0) if max_pdc else 0
                        if (
                            track.bus != "master"
                            and track.bus in self.buses
                            and not self.buses[track.bus].is_aux
                        ):
                            if track.bus in active_buses and (
                                is_audible
                                or (
                                    audible_buses is not None
                                    and track.bus not in audible_buses
                                )
                            ):
                                _accum_inplace(
                                    bus_accum[track.bus],
                                    aligned,
                                    pdc_bus_delta(pdc_plan, track.bus, t_lat),
                                )
                                cache.cur_bus_contributors[track.bus].add(("track", nn))
                        elif track.bus == "master":
                            if nn in tracks_to_master:
                                _accum_inplace(
                                    mix_raw_arr,
                                    aligned,
                                    pdc_master_delta(pdc_plan, t_lat),
                                )
                        else:
                            target_bus = self.buses.get(track.bus)
                            if target_bus is None:
                                raise ValueError(
                                    f"Track '{nn}' routes to unknown Bus '{track.bus}'."
                                )
                            if target_bus.is_aux:
                                raise ValueError(
                                    f"Track '{nn}' cannot route main output to Aux bus '{track.bus}'."
                                )
                            if track.bus in active_buses:
                                _accum_inplace(
                                    bus_accum[track.bus],
                                    aligned,
                                    pdc_bus_delta(pdc_plan, track.bus, t_lat),
                                )
                                cache.cur_bus_contributors[track.bus].add(("track", nn))
                    else:
                        bus, bus_sends = meta[1], meta[2]
                        b_is_audible = audible_buses is None or nn in audible_buses
                        if mode == "reused":
                            cb = meta[3]
                            b_buf = cb["buf"]
                            bus_pre_fader = cb["pre_fader"]
                            bus_post_fader_unpanned = cb["post_fader_unpanned"]
                            bus_pre_fx = cb.get("pre_fx")
                        else:
                            (
                                b_buf,
                                bus_pre_fader,
                                bus_post_fader_unpanned,
                                bus_pre_fx,
                            ) = computed[(nk, nn)]
                            cache.mark_changed("bus", nn)
                        cache.record_bus(
                            nn,
                            buf=b_buf,
                            pre_fader=bus_pre_fader,
                            post_fader_unpanned=bus_post_fader_unpanned,
                            pre_fx=bus_pre_fx,
                        )
                        rendered_buses[nn] = b_buf
                        _route_sends(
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
                                _accum_inplace(
                                    mix_raw_arr,
                                    b_buf,
                                    pdc_master_delta(pdc_plan, b_lat),
                                )
                        elif out_target in active_buses and (
                            b_is_audible
                            or (
                                audible_buses is not None
                                and out_target not in audible_buses
                            )
                        ):
                            _accum_inplace(
                                bus_accum[out_target],
                                b_buf,
                                pdc_bus_delta(pdc_plan, out_target, b_lat),
                            )
                            cache.cur_bus_contributors[out_target].add(("bus", nn))
                reclaimed_bytes += estimate_reclaimed_buffer_bytes(computed)
                computed.clear()
                if reclaimed_bytes >= gc_threshold_bytes:
                    release_process_memory()
                    reclaimed_bytes = 0
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        # 5a. Refresh master/post_master curves and apply optional Pre-Master Bus FX
        mix_raw = AudioBuffer._from_trusted(mix_raw_arr)
        _refresh_curves_for({("master", "master"), ("post_master", "post_master")})
        if self.master_fx is not None:
            mix_raw = self.master_fx.process(
                mix_raw,
                param_curves=self._fx_curves_for(fx_curves, "master", "master"),
                timeline=tl,
            ).pad_or_trim(internal_total)

        mix_raw = finalize_pdc_outputs(
            mix_raw,
            rendered_stems,
            rendered_buses,
            param_curves,
            fx_curves,
            pdc_plan,
            total,
            out_curves,
        )
        if tap_capture is not None:
            from vibewhl.assembly._session_pdc import trim_latency_buffer

            for tn, tdict in list(tap_capture.items()):
                t_lat = pdc_plan["track_out_lat"].get(tn, 0) if max_pdc > 0 else 0
                tap_capture[tn] = {
                    "pre_fx": trim_latency_buffer(tdict["pre_fx"], 0, total),
                    "pre_fader": trim_latency_buffer(tdict["pre_fader"], t_lat, total),
                    "post_fader": trim_latency_buffer(
                        tdict["post_fader"], t_lat, total
                    ),
                }

        cache.finalize_out_cache(
            active_tracks=active_tracks,
            active_buses=active_buses,
            tracks_to_master=tracks_to_master,
            buses_to_master=buses_to_master,
            source_cache=source_cache,
            rendered_post_fx=rendered_post_fx,
            rendered_stems=rendered_stems,
            rendered_buses=rendered_buses,
            sidechain_trigger_accum=sidechain_trigger_accum,
            param_curves=param_curves,
            fx_curves=fx_curves,
            mix_raw=mix_raw,
        )

        return mix_raw, rendered_stems, rendered_buses
