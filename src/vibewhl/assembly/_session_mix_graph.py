"""Session mixin: _SessionMixGraphMixin."""

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._session_freeze import track_freeze_fingerprint
from vibewhl.assembly._session_mix_helpers import (
    accum_inplace_helper,
    apply_fader_param_helper,
    apply_trim_param_helper,
    apply_width_only_helper,
    apply_width_pan_helper,
    effective_sends_helper,
    lookup_send_curve,
    route_node_sends_helper,
)
from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendRoute,
    SidechainRoute,
)
from vibewhl.assembly._session_variants import MixGraphCacheState
from vibewhl.core.automation import (
    AutomationLane,
    apply_pan_automation,
    apply_volume_automation,
)
from vibewhl.core.buffer import (
    CHANNELS,
    AudioBuffer,
    PanLaw,
    PanMode,
    apply_stereo_pan_array,
)
from vibewhl.core.playlist import AutomationClip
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
        render_order = self._render_order(tl, entries=mod_entries)

        # Validate sidechain targets/triggers up front.
        for sc in self.sidechains:
            if self._resolve_sidechain_target_node(sc.target) is None:
                raise ValueError(
                    f"Sidechain route targets unknown Track/Bus '{sc.target}'."
                )
            trig_kind, trig_val = self._parse_trigger_spec(
                sc.trigger, trigger_tap=sc.trigger_tap, default_track_tap="post_fx"
            )
            if (
                trig_kind == "unknown"
                or (
                    trig_kind in ("pre_fx", "post_fx")
                    and str(trig_val) not in self.tracks
                )
                or (trig_kind == "bus" and str(trig_val) not in self.buses)
            ):
                raise ValueError(
                    f"Sidechain route uses unknown trigger Track/Bus '{sc.trigger}'."
                )

        active_tracks, active_buses, tracks_to_master, buses_to_master = (
            self._resolve_active_mix_nodes(
                needed_tracks, needed_buses, audible_tracks, audible_buses
            )
        )

        rendered_stems: dict[str, AudioBuffer] = {}
        rendered_post_fx: dict[str, AudioBuffer] = {}
        rendered_buses: dict[str, AudioBuffer] = {}
        source_cache: dict[str, AudioBuffer] = {}
        bus_accum: dict[str, np.ndarray] = {
            b_name: np.zeros((CHANNELS, total), dtype=np.float32)
            for b_name in self.buses
        }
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
                pan_l=pan_l,
                pan_r=pan_r,
            )

        def _send_pan_curve(
            owner_kind: str, owner: str, target: str
        ) -> np.ndarray | None:
            return lookup_send_curve(
                param_curves, owner_kind, owner, "send_pan", target
            )

        def _effective_sends(
            owner_kind: str, owner: str, configured: Any
        ) -> dict[str, SendRoute]:
            return effective_sends_helper(param_curves, owner_kind, owner, configured)

        def _apply_trim_param(
            buf: AudioBuffer, owner_kind: str, owner: str, static_trim_db: float
        ) -> AudioBuffer:
            return apply_trim_param_helper(
                buf, param_curves, owner_kind, owner, static_trim_db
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

        # Process Tracks and Buses in unified cycle-checked DAG topological order.
        for node_kind, node_name in render_order:
            if node_kind == "track":
                if node_name not in active_tracks:
                    continue
                track = self.tracks[node_name]
                _refresh_curves_for({("track", node_name)})
                has_synth_mod = any(
                    k == "track" and o == node_name and cat == "synth"
                    for (k, o, cat, _) in param_curves
                )
                from vibewhl.assembly._session_multiout import (
                    try_render_and_route_multiout,
                )

                if try_render_and_route_multiout(
                    cast("Session", self),
                    track,
                    node_name,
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
                ):
                    cache.mark_changed("track", node_name)
                    continue

                track_sends = _effective_sends("track", node_name, track.sends)
                cached_track = cache.try_reuse_track(node_name, param_curves, fx_curves)
                reused_track = False
                if cached_track is not None:
                    aligned = cached_track["stem"]
                    rendered_post_fx[node_name] = cached_track["post_fx"]
                    pre_fader_aligned = cached_track["pre_fader"]
                    post_fader_unpanned = cached_track["post_fader_unpanned"]
                    if node_name in cache.base_source_cache:
                        source_cache[node_name] = cache.base_source_cache[node_name]
                    reused_track = True

                if not reused_track:
                    used_frozen_source = False
                    used_frozen_fx = False
                    if track.is_frozen and track.frozen_audio is not None:
                        fs = track.freeze_state
                        if fs is not None and fs.fingerprint is None:
                            aligned = track.frozen_audio.pad_or_trim(total)
                            used_frozen_source = True
                            used_frozen_fx = fs.mode == "pre_fader"
                            if not used_frozen_fx:
                                source_cache[node_name] = aligned
                        elif fs is not None:
                            cached_fp_entry = (
                                validated_fingerprints.get(node_name)
                                if validated_fingerprints is not None
                                else None
                            )
                            if cached_fp_entry is not None and cached_fp_entry[0] == id(
                                fs
                            ):
                                cur_fp = cached_fp_entry[1]
                            else:
                                cur_fp = track_freeze_fingerprint(
                                    cast("Session", self), track, fs.mode
                                )
                            if cur_fp == fs.fingerprint:
                                aligned = track.frozen_audio.pad_or_trim(total)
                                used_frozen_source = True
                                used_frozen_fx = fs.mode == "pre_fader"
                                if not used_frozen_fx:
                                    source_cache[node_name] = aligned
                            else:
                                track.freeze_state = None
                        else:
                            track.freeze_state = None
                    if not used_frozen_source:
                        if node_name in source_cache and not has_synth_mod:
                            aligned = source_cache[node_name]
                        else:
                            aligned = self._assemble_track_source(
                                track, tl, total, param_curves
                            )
                            if not has_synth_mod:
                                source_cache[node_name] = aligned
                    pre_fx_buf = aligned
                    if not used_frozen_fx:
                        # Pre-insert input trim (trim_db; legacy track gain_db aliases here).
                        aligned = _apply_trim_param(
                            aligned, "track", node_name, track.trim_db
                        )
                        pre_fx_buf = aligned
                        if track.fx is not None:
                            aligned = track.fx.process(
                                aligned,
                                param_curves=self._fx_curves_for(
                                    fx_curves, "track", node_name
                                ),
                                timeline=tl,
                            ).pad_or_trim(total)
                        if track.phase_invert:
                            aligned = AudioBuffer(-aligned.data)
                    rendered_post_fx[node_name] = aligned.pad_or_trim(total)
                    # Pre-fader tap: post-inserts/FX/phase, before post-insert fader/width/pan/volume.
                    pre_fader = aligned
                    needs_unpanned_post_fader = any(
                        (not s.pre_fader)
                        and (
                            s.pan is not None
                            or _send_pan_curve("track", node_name, s.target) is not None
                        )
                        for s in track_sends.values()
                    )
                    faded = _apply_fader_param(
                        aligned, "track", node_name, track.fader_db
                    )
                    post_fader_unpanned = None
                    if needs_unpanned_post_fader:
                        post_fader_unpanned = _apply_width_only(
                            faded,
                            "track",
                            node_name,
                            track.width,
                            width_automation=track.width_automation,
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
                        aligned = apply_volume_automation(
                            aligned, track.volume_automation, tl
                        )
                        if post_fader_unpanned is not None:
                            post_fader_unpanned = apply_volume_automation(
                                post_fader_unpanned, track.volume_automation, tl
                            )
                    sections = self.playlist.sections
                    for ac in self._merged_clips(track):
                        if not isinstance(ac, AutomationClip) or ac.mute:
                            continue
                        clip_start = float(ac.start_beat)
                        clip_end = float(ac.end_beat)
                        spans = sections.active_spans(clip_start, clip_end)
                        if not spans or not ac.lane.points:
                            continue
                        legacy_cat = self._legacy_clip_category(node_name, ac.target)
                        if legacy_cat is None:
                            continue
                        if len(spans) == 1 and spans[0] == (clip_start, clip_end):
                            lane = ac.lane.slice(0.0, float(ac.length_beats), tl).shift(
                                clip_start
                            )
                            if not lane.points:
                                continue
                            if legacy_cat == "volume":
                                aligned = apply_volume_automation(aligned, lane, tl)
                                if post_fader_unpanned is not None:
                                    post_fader_unpanned = apply_volume_automation(
                                        post_fader_unpanned, lane, tl
                                    )
                            elif legacy_cat == "pan":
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
                            if not ac.lane.points:
                                continue
                            out_data = aligned.data.copy()
                            unpanned_data = (
                                post_fader_unpanned.data.copy()
                                if post_fader_unpanned is not None
                                else None
                            )
                            n_samp = aligned.num_samples
                            for span_lo, span_hi in spans:
                                s0 = max(0, min(n_samp, tl.beats_to_samples(span_lo)))
                                s1 = max(s0, min(n_samp, tl.beats_to_samples(span_hi)))
                                if s1 <= s0:
                                    continue
                                span_lane = ac.lane.slice(
                                    span_lo - clip_start, span_hi - clip_start, tl
                                ).shift(span_lo)
                                if not span_lane.points:
                                    continue
                                if legacy_cat == "volume":
                                    db_curve = span_lane.evaluate(
                                        tl, n_samp, default=0.0
                                    )
                                    lin = (10.0 ** (db_curve[s0:s1] / 20.0)).astype(
                                        np.float32
                                    )
                                    out_data[:, s0:s1] *= lin[np.newaxis, :]
                                    if unpanned_data is not None:
                                        unpanned_data[:, s0:s1] *= lin[np.newaxis, :]
                                elif legacy_cat == "pan":
                                    pan_curve = np.clip(
                                        span_lane.evaluate(tl, n_samp, default=0.0),
                                        -1.0,
                                        1.0,
                                    )[s0:s1]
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

                    effective_sends = _effective_sends("track", node_name, track.sends)
                    has_pre_fader_send = any(
                        send.pre_fader for send in effective_sends.values()
                    )
                    aligned = aligned.pad_or_trim(total)
                    pre_fader_aligned = (
                        pre_fader.pad_or_trim(total) if has_pre_fader_send else None
                    )
                    if post_fader_unpanned is not None:
                        post_fader_unpanned = post_fader_unpanned.pad_or_trim(total)
                    for route in self.sidechains:
                        if self._resolve_sidechain_target_node(route.target) == (
                            "track",
                            node_name,
                        ):
                            trig = _resolve_sidechain_trigger(route)
                            if trig is not None:
                                aligned = self._apply_sidechain_route(
                                    aligned, trig, route, total
                                )
                                if pre_fader_aligned is not None:
                                    pre_fader_aligned = self._apply_sidechain_route(
                                        pre_fader_aligned, trig, route, total
                                    )
                                if post_fader_unpanned is not None:
                                    post_fader_unpanned = self._apply_sidechain_route(
                                        post_fader_unpanned, trig, route, total
                                    )
                    cache.mark_changed("track", node_name)

                cache.record_track(
                    node_name,
                    stem=aligned,
                    post_fx=rendered_post_fx[node_name],
                    pre_fader=pre_fader_aligned,
                    post_fader_unpanned=post_fader_unpanned,
                )

                rendered_stems[node_name] = aligned
                is_audible = audible_tracks is None or node_name in audible_tracks

                route_node_sends_helper(
                    cast("Session", self),
                    owner_kind="track",
                    owner_name=node_name,
                    sends=track_sends,
                    main_buf=aligned,
                    pre_fader_buf=pre_fader_aligned,
                    post_fader_unpanned=post_fader_unpanned,
                    pre_fx_buf=source_cache.get(node_name)
                    if reused_track
                    else pre_fx_buf.pad_or_trim(total),
                    is_audible=is_audible,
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

                if (
                    track.bus != "master"
                    and track.bus in self.buses
                    and not self.buses[track.bus].is_aux
                ):
                    if track.bus in active_buses and (
                        is_audible
                        or (
                            audible_buses is not None and track.bus not in audible_buses
                        )
                    ):
                        _accum_inplace(bus_accum[track.bus], aligned)
                        cache.cur_bus_contributors[track.bus].add(("track", node_name))
                elif track.bus == "master":
                    if node_name in tracks_to_master:
                        _accum_inplace(mix_raw_arr, aligned)
                else:
                    target_bus = self.buses.get(track.bus)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' routes to unknown Bus '{track.bus}'."
                        )
                    if target_bus.is_aux:
                        raise ValueError(
                            f"Track '{node_name}' cannot route main output to Aux bus '{track.bus}'."
                        )
                    if track.bus in active_buses:
                        _accum_inplace(bus_accum[track.bus], aligned)
                        cache.cur_bus_contributors[track.bus].add(("track", node_name))
            else:
                b_name = node_name
                bus = self.buses[b_name]
                b_buf = AudioBuffer._from_trusted(bus_accum.pop(b_name))
                if b_name not in active_buses or self._is_effectively_muted(
                    "bus", b_name
                ):
                    continue
                b_is_audible = audible_buses is None or b_name in audible_buses
                _refresh_curves_for({("bus", b_name)})
                bus_sends = _effective_sends("bus", b_name, bus.sends)

                cached_bus = cache.try_reuse_bus(b_name, param_curves, fx_curves)
                reused_bus = False
                if cached_bus is not None:
                    b_buf = cached_bus["buf"]
                    bus_pre_fader = cached_bus["pre_fader"]
                    bus_post_fader_unpanned = cached_bus["post_fader_unpanned"]
                    reused_bus = True

                bus_pre_fx: AudioBuffer | None = None
                if not reused_bus:
                    # Bus strip aligned with Track: trim_db -> FX -> phase_invert -> pre-fader tap -> fader_db -> width/pan -> volume automation.
                    b_buf = _apply_trim_param(b_buf, "bus", b_name, bus.trim_db)
                    bus_pre_fx = b_buf
                    if bus.fx is not None:
                        b_buf = bus.fx.process(
                            b_buf,
                            param_curves=self._fx_curves_for(fx_curves, "bus", b_name),
                            timeline=tl,
                            sidechain_trigger=sidechain_trigger_accum.get(b_name),
                        ).pad_or_trim(total)
                    if bus.phase_invert:
                        b_buf = AudioBuffer(-b_buf.data)
                    bus_pre_fader = b_buf
                    bus_needs_unpanned_post_fader = any(
                        (not s.pre_fader)
                        and (
                            s.pan is not None
                            or _send_pan_curve("bus", b_name, s.target) is not None
                        )
                        for s in bus_sends.values()
                    )
                    b_faded = _apply_fader_param(b_buf, "bus", b_name, bus.fader_db)
                    bus_post_fader_unpanned = None
                    if bus_needs_unpanned_post_fader:
                        bus_post_fader_unpanned = _apply_width_only(
                            b_faded,
                            "bus",
                            b_name,
                            bus.width,
                            width_automation=bus.width_automation,
                        )
                    b_buf = _apply_width_pan(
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
                        b_buf = apply_volume_automation(
                            b_buf, bus.volume_automation, tl
                        )
                        if bus_post_fader_unpanned is not None:
                            bus_post_fader_unpanned = apply_volume_automation(
                                bus_post_fader_unpanned, bus.volume_automation, tl
                            )

                    for route in self.sidechains:
                        if self._resolve_sidechain_target_node(route.target) == (
                            "bus",
                            b_name,
                        ):
                            trig = _resolve_sidechain_trigger(route)
                            if trig is not None:
                                b_buf = self._apply_sidechain_route(
                                    b_buf, trig, route, total
                                )
                                if bus_post_fader_unpanned is not None:
                                    bus_post_fader_unpanned = (
                                        self._apply_sidechain_route(
                                            bus_post_fader_unpanned, trig, route, total
                                        )
                                    )
                    cache.mark_changed("bus", b_name)

                cache.record_bus(
                    b_name,
                    buf=b_buf,
                    pre_fader=bus_pre_fader,
                    post_fader_unpanned=bus_post_fader_unpanned,
                )

                rendered_buses[b_name] = b_buf

                route_node_sends_helper(
                    cast("Session", self),
                    owner_kind="bus",
                    owner_name=b_name,
                    sends=bus_sends,
                    main_buf=b_buf,
                    pre_fader_buf=bus_pre_fader,
                    post_fader_unpanned=bus_post_fader_unpanned,
                    pre_fx_buf=bus_pre_fx,
                    is_audible=b_is_audible,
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

                out_target = bus.output_bus
                if out_target is None or out_target == "master":
                    if b_name in buses_to_master:
                        _accum_inplace(mix_raw_arr, b_buf)
                elif out_target in active_buses and (
                    b_is_audible
                    or (audible_buses is not None and out_target not in audible_buses)
                ):
                    _accum_inplace(bus_accum[out_target], b_buf)
                    cache.cur_bus_contributors[out_target].add(("bus", b_name))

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
