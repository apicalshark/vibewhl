"""Session mixin: _SessionMixGraphMixin."""

from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._parallel_render import (
    chunk_render_waves,
    compute_mix_graph_retention_sets,
    release_process_memory,
    resolve_render_workers,
)
from vibewhl.assembly._session_freeze import track_freeze_fingerprint  # noqa: F401
from vibewhl.assembly._session_mix_helpers import (
    accum_inplace_helper,
    accumulate_buffer_into,
    apply_fader_param_helper,
    apply_legacy_automation_clips_helper,
    apply_mute_gate_helper,
    apply_node_sidechains_and_delay_helper,
    apply_trim_param_helper,
    apply_width_only_helper,
    apply_width_pan_helper,
    effective_sends_helper,
    lookup_send_curve,
    route_node_sends_helper,
    validate_sidechain_routes_helper,
)
from vibewhl.assembly._session_mix_waves import (
    compute_bus_node_helper,
    compute_track_node_helper,
    execute_wave_jobs,
    node_uses_dawdreamer,
)
from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendRoute,
    SidechainRoute,
    Track,
)
from vibewhl.assembly._session_multiout import (
    is_live_multiout_track,
    try_render_and_route_multiout,
)
from vibewhl.assembly._session_variants import MixGraphCacheState
from vibewhl.core.automation import (
    AutomationLane,
    apply_volume_automation,
)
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
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        """Render tracks, sidechains, buses/auxes, and pre-master FX into ``mix_raw``."""
        del bus_order
        prev_midi_cache = getattr(self, "_render_midi_cache", None)
        prev_mute_overrides: Any = getattr(self, "_mute_overrides", None)
        self._render_midi_cache = {}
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
            )
        finally:
            self._render_midi_cache = prev_midi_cache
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
            needed_tracks, needed_buses, audible_tracks, audible_buses
        )

        rendered_stems: dict[str, AudioBuffer] = {}
        rendered_post_fx: dict[str, AudioBuffer] = {}
        rendered_buses: dict[str, AudioBuffer] = {}
        source_cache: dict[str, AudioBuffer] = {}
        retain_all_intermediates, retain_src_tracks, retain_pfx_tracks = (
            compute_mix_graph_retention_sets(self, mod_entries, out_cache)
        )
        bus_accum: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros((CHANNELS, total), dtype=np.float32)
        )
        sidechain_trigger_accum_arr: dict[str, np.ndarray] = {}
        sidechain_trigger_accum: dict[str, AudioBuffer] = {}
        mix_raw_arr = np.zeros((CHANNELS, total), dtype=np.float32)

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
        )

        def _refresh_curves_for(nodes: set[tuple[str, str]]) -> None:
            p_c, f_c = self._build_curves(
                tl,
                total,
                source_cache=source_cache,
                entries=mod_entries,
                post_master_fx=post_master_fx,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                target_nodes=nodes,
            )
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
            return apply_width_only_helper(
                buf,
                _param_curve(owner_kind, owner, "width"),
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
            return apply_width_pan_helper(
                buf,
                _param_curve(owner_kind, owner, "width"),
                _param_curve(owner_kind, owner, "pan"),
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
            return apply_fader_param_helper(
                buf,
                param_curves,
                owner_kind,
                owner,
                static_fader_db,
                self._vca_groups_for(owner_kind, owner),
                tl,
                total,
            )

        _accum_inplace = accum_inplace_helper

        def _resolve_sidechain_trigger(route: SidechainRoute) -> AudioBuffer | None:
            if route.trigger in sidechain_trigger_accum and route.trigger_tap is None:
                return sidechain_trigger_accum[route.trigger]
            kind, val = self._parse_trigger_spec(
                route.trigger,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )
            if (
                kind == "post_fx"
                and route.trigger_tap is None
                and not str(route.trigger).lower().startswith(("post_fx:", "post:"))
                and str(val) in rendered_stems
            ):
                return rendered_stems[str(val)]
            return self._trigger_buffer(
                route.trigger,
                total,
                source_cache=source_cache,
                tl=tl,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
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
                    sc_trig = sidechain_trigger_accum.get(
                        f"track:{node_name}"
                    ) or sidechain_trigger_accum.get(node_name)
                    aligned = track.fx.process(
                        aligned,
                        param_curves=self._fx_curves_for(fx_curves, "track", node_name),
                        timeline=tl,
                        sidechain_trigger=sc_trig,
                    ).pad_or_trim(total)
                if track.phase_invert:
                    aligned = AudioBuffer(-aligned.data)
            post_fx = aligned.pad_or_trim(total)
            pre_fader = aligned
            needs_unpanned_post_fader = any(
                (not s.pre_fader)
                and (
                    s.pan is not None
                    or lookup_send_curve(
                        param_curves, "track", node_name, "send_pan", s.target
                    )
                    is not None
                )
                for s in track_sends.values()
            )
            faded = _apply_fader_param(aligned, "track", node_name, track.fader_db)
            post_fader_unpanned = (
                _apply_width_only(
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
                track.pan_law if track.pan_law is not None else self.pan_law
            )
            aligned = _apply_width_pan(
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
                aligned = apply_volume_automation(aligned, track.volume_automation, tl)
                if post_fader_unpanned is not None:
                    post_fader_unpanned = apply_volume_automation(
                        post_fader_unpanned, track.volume_automation, tl
                    )
            aligned, post_fader_unpanned = apply_legacy_automation_clips_helper(
                self, track, node_name, aligned, post_fader_unpanned, tl, eff_track_law
            )
            mute_curve = param_curves.get(("track", node_name, "mute", None))
            aligned = apply_mute_gate_helper(
                aligned, track.mute_automation, mute_curve, tl, total
            )
            if post_fader_unpanned is not None:
                post_fader_unpanned = apply_mute_gate_helper(
                    post_fader_unpanned, track.mute_automation, mute_curve, tl, total
                )
            has_pre_fader_send = any(send.pre_fader for send in track_sends.values())
            aligned = aligned.pad_or_trim(total)
            pre_fader_aligned = (
                pre_fader.pad_or_trim(total) if has_pre_fader_send else None
            )
            if post_fader_unpanned is not None:
                post_fader_unpanned = post_fader_unpanned.pad_or_trim(total)
            aligned, pre_fader_aligned, post_fader_unpanned = (
                apply_node_sidechains_and_delay_helper(
                    self,
                    "track",
                    node_name,
                    aligned,
                    post_fader_unpanned,
                    track.delay_ms,
                    _resolve_sidechain_trigger,
                    total,
                    pre_fader=pre_fader_aligned,
                )
            )
            return aligned, post_fx, pre_fx_buf, pre_fader_aligned, post_fader_unpanned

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
                total=total,
                param_curves=param_curves,
                apply_track_channel_strip=_apply_track_channel_strip,
            )

        def _compute_bus_node(
            b_name: str, bus: Any, b_buf: AudioBuffer, bus_sends: dict[str, SendRoute]
        ) -> tuple[AudioBuffer, AudioBuffer, AudioBuffer | None, AudioBuffer]:
            return compute_bus_node_helper(
                self,
                b_name=b_name,
                bus=bus,
                b_buf=b_buf,
                bus_sends=bus_sends,
                tl=tl,
                total=total,
                param_curves=param_curves,
                fx_curves=fx_curves,
                sidechain_trigger_accum=sidechain_trigger_accum,
                apply_fader_param=_apply_fader_param,
                apply_width_only=_apply_width_only,
                apply_width_pan=_apply_width_pan,
                resolve_sidechain_trigger=_resolve_sidechain_trigger,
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
                total=total,
            )

        # Process Tracks and Buses in deterministic bounded-RAM topological sub-waves.
        max_workers = resolve_render_workers()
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
                            else AudioBuffer.silence(total)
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
                                        pfx.pad_or_trim(total),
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
                                total,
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
                            ):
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
                            pre_fx_for_sends = pre_fx_buf.pad_or_trim(total)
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
                                _accum_inplace(bus_accum[track.bus], aligned)
                                cache.cur_bus_contributors[track.bus].add(("track", nn))
                        elif track.bus == "master":
                            if nn in tracks_to_master:
                                _accum_inplace(mix_raw_arr, aligned)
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
                                _accum_inplace(bus_accum[track.bus], aligned)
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
                        if out_target is None or out_target == "master":
                            if nn in buses_to_master:
                                _accum_inplace(mix_raw_arr, b_buf)
                        elif out_target in active_buses and (
                            b_is_audible
                            or (
                                audible_buses is not None
                                and out_target not in audible_buses
                            )
                        ):
                            _accum_inplace(bus_accum[out_target], b_buf)
                            cache.cur_bus_contributors[out_target].add(("bus", nn))
                computed.clear()
                if len(wave) >= 2:
                    release_process_memory()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        # 5a. Refresh master/post_master curves and apply optional Pre-Master Bus FX
        mix_raw = AudioBuffer._from_trusted(mix_raw_arr)
        _refresh_curves_for({("master", "master"), ("post_master", "post_master")})
        if out_curves is not None:
            out_curves["param"] = param_curves
            out_curves["fx"] = fx_curves
        if self.master_fx is not None:
            mix_raw = self.master_fx.process(
                mix_raw,
                param_curves=self._fx_curves_for(fx_curves, "master", "master"),
                timeline=tl,
            ).pad_or_trim(total)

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
