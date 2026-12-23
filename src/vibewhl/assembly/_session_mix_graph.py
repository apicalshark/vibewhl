"""Session mixin: _SessionMixGraphMixin."""

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._session_freeze import (
    track_freeze_fingerprint,
)
from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendRoute,
    SidechainRoute,
    _normalize_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
    apply_gain_db_curve,
    apply_pan_automation,
    apply_pan_curve,
    apply_volume_automation,
    apply_width_automation,
    apply_width_curve,
)
from vibewhl.core.buffer import (
    CHANNELS,
    AudioBuffer,
    PanLaw,
    PanMode,
    apply_stereo_pan_array,
)
from vibewhl.core.playlist import (
    AutomationClip,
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
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        """Render tracks, sidechains, buses/auxes, and pre-master FX into ``mix_raw``."""
        del bus_order
        prev_midi_cache = getattr(self, "_render_midi_cache", None)
        self._render_midi_cache = {}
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
            )
        finally:
            self._render_midi_cache = prev_midi_cache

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
            w_curve = _param_curve(owner_kind, owner, "width")
            if w_curve is not None:
                buf = apply_width_curve(buf, w_curve)
            elif width_automation is not None:
                buf = apply_width_automation(buf, width_automation, tl)
            elif abs(float(static_width) - 1.0) > 1e-6:
                buf = buf.apply_width(static_width)
            return buf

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
            buf = _apply_width_only(
                buf,
                owner_kind,
                owner,
                static_width,
                width_automation=width_automation,
            )
            eff_law: PanLaw = pan_law if pan_law is not None else self.pan_law
            p_curve = _param_curve(owner_kind, owner, "pan")
            if p_curve is not None:
                buf = apply_pan_curve(
                    buf,
                    p_curve,
                    mode=pan_mode,
                    pan_law=eff_law,
                    pan_l=pan_l,
                    pan_r=pan_r,
                )
            elif pan_automation is not None:
                buf = apply_pan_automation(
                    buf,
                    pan_automation,
                    tl,
                    mode=pan_mode,
                    pan_law=eff_law,
                    pan_l=pan_l,
                    pan_r=pan_r,
                )
            elif (
                abs(float(static_pan)) > 1e-6
                or pan_mode == "dual"
                or (
                    pan_mode == "balance" and eff_law not in ("-3db_compensated", "0db")
                )
            ):
                buf = buf.apply_pan(
                    static_pan,
                    mode=pan_mode,
                    pan_law=eff_law,
                    pan_l=pan_l,
                    pan_r=pan_r,
                )
            return buf

        def _send_curve(owner_kind: str, owner: str, target: str) -> np.ndarray | None:
            curve = _param_curve(owner_kind, owner, "send", target)
            if curve is not None:
                return curve
            low = str(target).lower()
            for (k, o, category, extra), arr in param_curves.items():
                if (
                    k == owner_kind
                    and o == owner
                    and category == "send"
                    and str(extra).lower() == low
                ):
                    return arr
            return None

        def _send_pan_curve(
            owner_kind: str, owner: str, target: str
        ) -> np.ndarray | None:
            curve = _param_curve(owner_kind, owner, "send_pan", target)
            if curve is not None:
                return curve
            low = str(target).lower()
            for (k, o, category, extra), arr in param_curves.items():
                if (
                    k == owner_kind
                    and o == owner
                    and category == "send_pan"
                    and str(extra).lower() == low
                ):
                    return arr
            return None

        def _apply_send_gain(
            src: AudioBuffer,
            owner_kind: str,
            owner: str,
            route: SendRoute,
        ) -> AudioBuffer:
            curve = _send_curve(owner_kind, owner, route.target)
            if curve is not None:
                c64 = curve.astype(np.float64)
                gain = np.where(
                    np.isfinite(c64) & (c64 > -120.0), np.power(10.0, c64 / 20.0), 0.0
                )
                out = AudioBuffer(
                    (src.data.astype(np.float64) * gain[np.newaxis, :]).astype(
                        np.float32
                    )
                )
            elif not np.isfinite(route.gain_db) or route.gain_db <= -120.0:
                return AudioBuffer.silence(src.num_samples)
            elif abs(route.gain_db) > 1e-12:
                out = src.apply_gain_db(route.gain_db)
            else:
                out = src
            eff_send_law: PanLaw = (
                route.pan_law if route.pan_law is not None else self.pan_law
            )
            pan_curve = _send_pan_curve(owner_kind, owner, route.target)
            if pan_curve is not None:
                out = apply_pan_curve(
                    out,
                    pan_curve,
                    mode=route.pan_mode,
                    pan_law=eff_send_law,
                    pan_l=route.pan_l,
                    pan_r=route.pan_r,
                )
            elif (
                route.pan is not None
                or route.pan_mode == "dual"
                and (route.pan_l is not None or route.pan_r is not None)
            ):
                out = out.apply_pan(
                    0.0 if route.pan is None else route.pan,
                    mode=route.pan_mode,
                    pan_law=eff_send_law,
                    pan_l=route.pan_l,
                    pan_r=route.pan_r,
                )
            return out

        def _effective_sends(
            owner_kind: str, owner: str, configured: Any
        ) -> dict[str, SendRoute]:
            out = _normalize_sends(configured)
            existing_lower = {k.lower(): k for k in out}
            for key in param_curves:
                k, o, category, extra = key
                if k == owner_kind and o == owner and category in ("send", "send_pan"):
                    target = str(extra)
                    if target.lower() not in existing_lower:
                        out[target] = SendRoute(target=target, gain_db=0.0)
                        existing_lower[target.lower()] = target
            return out

        def _apply_trim_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_trim_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "trim_db")
            if curve is None and owner_kind == "track":
                curve = _param_curve("track", owner, "gain_db")
            if curve is not None:
                return apply_gain_db_curve(buf, curve)
            if abs(float(static_trim_db)) > 1e-12:
                return buf.apply_gain_db(float(static_trim_db))
            return buf

        def _apply_fader_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_fader_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "fader_db")
            if curve is None and owner_kind == "bus":
                curve = _param_curve("bus", owner, "gain_db")
            vcas = self._vca_groups_for(owner_kind, owner)
            if not vcas:
                if curve is not None:
                    return apply_gain_db_curve(buf, curve)
                if abs(float(static_fader_db)) > 1e-12:
                    return buf.apply_gain_db(float(static_fader_db))
                return buf
            combined: float | np.ndarray = (
                curve.astype(np.float64)
                if curve is not None
                else float(static_fader_db)
            )
            for vca in vcas:
                v_curve = _param_curve("vca", vca.name, "fader_db")
                v_val: float | np.ndarray = (
                    v_curve.astype(np.float64)
                    if v_curve is not None
                    else float(vca.fader_db)
                )
                if vca.volume_automation is not None and vca.volume_automation.points:
                    v_auto = vca.volume_automation.evaluate(
                        tl, total, default=0.0
                    ).astype(np.float64)
                    v_val = v_val + v_auto
                combined = combined + v_val
            if isinstance(combined, np.ndarray):
                return apply_gain_db_curve(buf, combined)
            if abs(float(combined)) > 1e-12:
                return buf.apply_gain_db(float(combined))
            return buf

        def _accum_inplace(dst: np.ndarray, src: AudioBuffer) -> None:
            n = min(dst.shape[1], src.num_samples)
            if n > 0:
                dst[:, :n] += src.data[:, :n]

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
                used_frozen_source = False
                used_frozen_fx = False
                if track.is_frozen and track.frozen_audio is not None:
                    fs = track.freeze_state
                    cur_fp = (
                        track_freeze_fingerprint(cast("Session", self), track, fs.mode)
                        if fs is not None
                        else None
                    )
                    if fs is not None and (
                        fs.fingerprint is None or cur_fp == fs.fingerprint
                    ):
                        aligned = track.frozen_audio.pad_or_trim(total)
                        used_frozen_source = True
                        used_frozen_fx = fs.mode == "pre_fader"
                        if not used_frozen_fx:
                            source_cache[node_name] = aligned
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
                if not used_frozen_fx:
                    # Pre-insert input trim (trim_db; legacy track gain_db aliases here).
                    aligned = _apply_trim_param(
                        aligned, "track", node_name, track.trim_db
                    )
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
                track_sends = _effective_sends("track", node_name, track.sends)
                needs_unpanned_post_fader = any(
                    (not s.pre_fader)
                    and (
                        s.pan is not None
                        or _send_pan_curve("track", node_name, s.target) is not None
                    )
                    for s in track_sends.values()
                )
                faded = _apply_fader_param(aligned, "track", node_name, track.fader_db)
                post_fader_unpanned: AudioBuffer | None = None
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
                                db_curve = span_lane.evaluate(tl, n_samp, default=0.0)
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

                rendered_stems[node_name] = aligned
                is_audible = audible_tracks is None or node_name in audible_tracks

                for send in track_sends.values():
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' sends to unknown Bus '{send.target}'."
                        )
                    if self._is_effectively_muted("bus", send.target):
                        continue
                    has_indep_pan = (
                        send.pan is not None
                        or _send_pan_curve("track", node_name, send.target) is not None
                    )
                    if send.pre_fader:
                        assert pre_fader_aligned is not None
                        src = pre_fader_aligned
                    elif has_indep_pan and post_fader_unpanned is not None:
                        src = post_fader_unpanned
                    else:
                        src = aligned
                    scaled = _apply_send_gain(src, "track", node_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum_arr.get(send.target)
                        if cur is None:
                            cur = np.zeros((CHANNELS, total), dtype=np.float32)
                            sidechain_trigger_accum_arr[send.target] = cur
                        _accum_inplace(cur, scaled)
                        sidechain_trigger_accum[send.target] = AudioBuffer(cur)
                    elif send.target in active_buses and (
                        is_audible
                        or (
                            audible_buses is not None
                            and send.target not in audible_buses
                        )
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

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
                # Bus strip aligned with Track: trim_db -> FX -> phase_invert -> pre-fader tap -> fader_db -> width/pan -> volume automation.
                b_buf = _apply_trim_param(b_buf, "bus", b_name, bus.trim_db)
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
                bus_sends = _effective_sends("bus", b_name, bus.sends)
                bus_needs_unpanned_post_fader = any(
                    (not s.pre_fader)
                    and (
                        s.pan is not None
                        or _send_pan_curve("bus", b_name, s.target) is not None
                    )
                    for s in bus_sends.values()
                )
                b_faded = _apply_fader_param(b_buf, "bus", b_name, bus.fader_db)
                bus_post_fader_unpanned: AudioBuffer | None = None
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
                    b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)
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
                                bus_post_fader_unpanned = self._apply_sidechain_route(
                                    bus_post_fader_unpanned, trig, route, total
                                )

                rendered_buses[b_name] = b_buf

                for send in bus_sends.values():
                    if send.target == "master":
                        continue
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Bus '{b_name}' sends to unknown Bus '{send.target}'."
                        )
                    if self._is_effectively_muted("bus", send.target):
                        continue
                    has_indep_pan = (
                        send.pan is not None
                        or _send_pan_curve("bus", b_name, send.target) is not None
                    )
                    if send.pre_fader:
                        src = bus_pre_fader
                    elif has_indep_pan and bus_post_fader_unpanned is not None:
                        src = bus_post_fader_unpanned
                    else:
                        src = b_buf
                    scaled = _apply_send_gain(src, "bus", b_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum_arr.get(send.target)
                        if cur is None:
                            cur = np.zeros((CHANNELS, total), dtype=np.float32)
                            sidechain_trigger_accum_arr[send.target] = cur
                        _accum_inplace(cur, scaled)
                        sidechain_trigger_accum[send.target] = AudioBuffer(cur)
                    elif send.target in active_buses and (
                        b_is_audible
                        or (
                            audible_buses is not None
                            and send.target not in audible_buses
                        )
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

                out_target = bus.output_bus
                if out_target is None or out_target == "master":
                    if b_name in buses_to_master:
                        _accum_inplace(mix_raw_arr, b_buf)
                elif out_target in active_buses and (
                    b_is_audible
                    or (audible_buses is not None and out_target not in audible_buses)
                ):
                    _accum_inplace(bus_accum[out_target], b_buf)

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

        return mix_raw, rendered_stems, rendered_buses
