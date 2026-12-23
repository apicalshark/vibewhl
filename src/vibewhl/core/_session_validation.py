"""Preflight validation for Session."""

from __future__ import annotations

from vibewhl.core._session_models import (
    ModulationRoute,
    ValidationReport,
    _normalize_sends,
)
from vibewhl.core._suggestions import format_unknown_name_error
from vibewhl.core.buffer import (
    AudioBuffer,
    validate_m4a_export_options,
)
from vibewhl.core.playlist import (
    AutomationClip,
    PatternClip,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    MasterLook,
    resolve_master_look,
)


class _SessionValidationMixin:
    """Preflight validation for Session."""

    def validate(
        self,
        *,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
    ) -> ValidationReport:
        """Preflight-validate Session routing, modulations, instruments, and export tools.

        Performs zero Faust compilation, zero audio synthesis, and zero disk writes.
        """
        report = ValidationReport()
        tl = self.timeline
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )

        # 1. Master look / chain
        if master_chain is not None and master_look is not None:
            report.add_error(
                code="conflicting_master_look_and_chain",
                location="master_look",
                message="Pass either 'master_look' or 'master_chain', not both.",
                hint="Provide only one of master_look or master_chain.",
            )
        elif master_look is not None and not isinstance(master_look, FXChain):
            try:
                resolve_master_look(master_look)
            except ValueError as exc:
                report.add_error(
                    code="invalid_master_look",
                    location="master_look",
                    message=str(exc),
                    hint="Pass a valid MASTER_LOOKS key, MasterLook, FXChain, or None.",
                )

        non_aux_buses = sorted(
            name for name, b in self.buses.items() if not b.is_aux
        )
        all_buses = sorted(self.buses.keys())
        all_tracks = sorted(self.tracks.keys())

        # 2. Track routing, sends, and pattern instruments
        for name, track in self.tracks.items():
            if track.bus != "master":
                if track.bus not in self.buses:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="unknown_track_bus",
                        location=f"track:{name}.bus",
                        message=format_unknown_name_error(
                            f"Track '{name}' routes to unknown bus",
                            track.bus,
                            ["master", *non_aux_buses],
                        ),
                        hint=f"Call add_bus('{track.bus}') or route to one of: {avail}.",
                    )
                elif self.buses[track.bus].is_aux:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="aux_track_bus_target",
                        location=f"track:{name}.bus",
                        message=(
                            f"Track '{name}' cannot route its main output to aux bus "
                            f"'{track.bus}'."
                        ),
                        hint=(
                            f"Send to '{track.bus}' via sends={{'{track.bus}': -6.0}} "
                            f"and set bus to one of: {avail}."
                        ),
                    )

            try:
                track_sends = _normalize_sends(track.sends)
            except TypeError as exc:
                report.add_error(
                    code="invalid_track_send",
                    location=f"track:{name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                track_sends = {}
            for send in track_sends.values():
                if send.target not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_track_send",
                        location=f"track:{name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Track '{name}' sends to unknown bus",
                            send.target,
                            all_buses,
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )

            clips = self._merged_clips(track)
            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and not self.playlist.sections.is_muted_at(float(c.start_beat))
                and float(c.start_beat) < total_beats
            ]
            if live_pattern_clips and track.instrument is None:
                report.add_error(
                    code="missing_pattern_instrument",
                    location=f"track:{name}.instrument",
                    message=(
                        f"Track '{name}' has {len(live_pattern_clips)} live PatternClip(s) "
                        "but no instrument."
                    ),
                    hint="Pass instrument= to add_track() or add_instrument_track().",
                )

        # 3. Bus output_bus and sends
        for b_name, bus in self.buses.items():
            if (
                bus.output_bus is not None
                and bus.output_bus != "master"
                and bus.output_bus not in self.buses
            ):
                avail = ", ".join(["master", *all_buses])
                report.add_error(
                    code="unknown_bus_output",
                    location=f"bus:{b_name}.output_bus",
                    message=(
                        f"Bus '{b_name}' routes to unknown Bus '{bus.output_bus}'."
                    ),
                    hint=f"Call add_bus('{bus.output_bus}') or route to one of: {avail}.",
                )
            try:
                bus_sends = _normalize_sends(bus.sends)
            except TypeError as exc:
                report.add_error(
                    code="invalid_bus_send",
                    location=f"bus:{b_name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                bus_sends = {}
            for send in bus_sends.values():
                if send.target != "master" and send.target not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_bus_send",
                        location=f"bus:{b_name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Bus '{b_name}' sends to unknown Bus",
                            send.target,
                            ["master", *all_buses],
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )

        # 4. Sidechain routes (unknown targets/triggers and bus-to-track sidechains)
        sc_candidates = sorted(set(all_tracks) | set(all_buses))
        valid_sc_names = ", ".join(sc_candidates) or "(none)"
        for idx, route in enumerate(self.sidechains):
            target_is_track = route.target in self.tracks
            target_is_bus = route.target in self.buses
            trigger_is_track = route.trigger in self.tracks
            trigger_is_bus = route.trigger in self.buses

            if not (target_is_track or target_is_bus):
                report.add_error(
                    code="unknown_sidechain_target",
                    location=f"sidechain[{idx}].target",
                    message=format_unknown_name_error(
                        "Sidechain target",
                        route.target,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )
            if not (trigger_is_track or trigger_is_bus):
                report.add_error(
                    code="unknown_sidechain_trigger",
                    location=f"sidechain[{idx}].trigger",
                    message=format_unknown_name_error(
                        "Sidechain trigger",
                        route.trigger,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )

        # 5. Modulations (session, track, bus, and non-legacy AutomationClips)
        bus_mod_send_edges: list[tuple[str, str]] = []

        def _check_modulation(
            ctx_kind: str | None,
            ctx_owner: str | None,
            route: ModulationRoute,
            location: str,
        ) -> None:
            if not route.enabled:
                return
            if route.source is None:
                report.add_error(
                    code="missing_modulation_source",
                    location=f"{location}.source",
                    message=f"Modulation route for '{route.target}' has no source.",
                    hint="Provide an LFO, EnvelopeFollower, ADSRModulator, MacroKnob, or AutomationLane.",
                )
            if route.mode is not None and route.mode not in (
                "add",
                "replace",
                "multiply",
            ):
                report.add_error(
                    code="invalid_modulation_mode",
                    location=f"{location}.mode",
                    message=(
                        f"Unknown modulation mode '{route.mode}' on '{route.target}'."
                    ),
                    hint="Use one of: add, replace, multiply.",
                )
            if route.trigger is not None and not isinstance(
                route.trigger, AudioBuffer
            ):
                if isinstance(route.trigger, str):
                    trig_kind, trig_name = self._parse_trigger_spec(
                        route.trigger, trigger_tap=route.trigger_tap
                    )
                    if trig_kind == "unknown":
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger '{route.trigger}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif trig_kind in ("pre_fx", "post_fx") and trig_name not in self.tracks:
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Track '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif trig_kind == "bus" and trig_name not in self.buses:
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Bus '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                else:
                    report.add_error(
                        code="invalid_modulation_trigger",
                        location=f"{location}.trigger",
                        message=(
                            f"Modulation trigger for '{route.target}' must be a Track/Bus name, "
                            f"AudioBuffer, or None; got {type(route.trigger).__name__}."
                        ),
                        hint="Pass a Track/Bus name string, an AudioBuffer, or None.",
                    )
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                    allow_faust_compile=False,
                    post_master_fx=effective_post,
                )
            except ValueError as exc:
                report.add_error(
                    code="invalid_modulation_target",
                    location=f"{location}.target",
                    message=str(exc),
                    hint="Check target owner name, FX stage index/name, and parameter name.",
                )
                return
            if cat == "send":
                send_dst = str(extra)
                if send_dst not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_modulation_send_target",
                        location=f"{location}.target",
                        message=(
                            f"Modulation target '{route.target}' references unknown send "
                            f"destination Bus '{send_dst}'."
                        ),
                        hint=(
                            f"Call add_aux('{send_dst}') / add_bus('{send_dst}') "
                            f"or target an existing Bus: {avail}."
                        ),
                    )
                elif okind == "bus":
                    bus_mod_send_edges.append((owner, send_dst))

        for idx, route in enumerate(self.modulations):
            _check_modulation(None, None, route, f"modulation[{idx}]")
        for tname, track in self.tracks.items():
            for idx, route in enumerate(track.modulations):
                _check_modulation(
                    "track", tname, route, f"track:{tname}.modulations[{idx}]"
                )
        for bname, bus in self.buses.items():
            for idx, route in enumerate(bus.modulations):
                _check_modulation(
                    "bus", bname, route, f"bus:{bname}.modulations[{idx}]"
                )
        for tname, track in self.tracks.items():
            for idx, ac in enumerate(self._merged_clips(track)):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                if self.playlist.sections.is_muted_at(float(ac.start_beat)):
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                if not ac.lane.points:
                    continue
                _check_modulation(
                    "track",
                    tname,
                    ModulationRoute(target=target_raw, source=ac.lane),
                    f"track:{tname}.clips[{idx}]",
                )

        # 6. Bus DAG cycle detection (using valid bus edges so all issues are reported together)
        if self.buses:
            names = list(self.buses)
            index = {n: i for i, n in enumerate(names)}
            adj: dict[str, set[str]] = {n: set() for n in names}
            deps: dict[str, set[str]] = {n: set() for n in names}
            self_loops: set[str] = set()

            def _add_valid_edge(src: str, dst: str) -> None:
                if src not in self.buses or dst not in self.buses:
                    return
                if src == dst:
                    self_loops.add(src)
                    return
                if dst not in adj[src]:
                    adj[src].add(dst)
                    deps[dst].add(src)

            for b_name, bus in self.buses.items():
                if bus.output_bus is not None and bus.output_bus != "master":
                    _add_valid_edge(b_name, str(bus.output_bus))
                try:
                    b_sends = _normalize_sends(bus.sends).values()
                except TypeError:
                    b_sends = ()
                for send in b_sends:
                    if send.target in self.buses:
                        _add_valid_edge(b_name, send.target)
            for src, dst in bus_mod_send_edges:
                _add_valid_edge(src, dst)
            for route in self.sidechains:
                if route.target in self.buses and route.trigger in self.buses:
                    _add_valid_edge(route.trigger, route.target)

            for node in sorted(self_loops, key=lambda x: index[x]):
                report.add_error(
                    code="bus_routing_cycle",
                    location=f"bus:{node}",
                    message=f"Bus routing cycle detected: {node} -> {node}.",
                    hint="Remove the self-referencing output_bus, send, or sidechain edge.",
                )

            import heapq

            heap: list[tuple[int, int, str]] = []
            for n in names:
                if not deps[n]:
                    priority = 1 if self.buses[n].is_aux else 0
                    heapq.heappush(heap, (priority, index[n], n))
            order: list[str] = []
            while heap:
                _, _, n = heapq.heappop(heap)
                order.append(n)
                for nxt in adj[n]:
                    deps[nxt].discard(n)
                    if not deps[nxt]:
                        priority = 1 if self.buses[nxt].is_aux else 0
                        heapq.heappush(heap, (priority, index[nxt], nxt))
            if len(order) != len(names):
                remaining = [n for n in names if n not in set(order)]
                rem_set = set(remaining)
                color: dict[str, int] = {}
                stack: list[str] = []
                cycle_path: list[str] | None = None

                def _dfs(node: str) -> list[str] | None:
                    color[node] = 1
                    stack.append(node)
                    for nxt in sorted(adj[node], key=lambda x: index[x]):
                        if nxt not in rem_set:
                            continue
                        state = color.get(nxt, 0)
                        if state == 0:
                            found = _dfs(nxt)
                            if found is not None:
                                return found
                        elif state == 1:
                            start = stack.index(nxt)
                            return stack[start:] + [nxt]
                    stack.pop()
                    color[node] = 2
                    return None

                for n in remaining:
                    if color.get(n, 0) == 0:
                        cycle_path = _dfs(n)
                        if cycle_path is not None:
                            break
                cycle_nodes = (
                    cycle_path
                    if cycle_path is not None
                    else remaining + [remaining[0]]
                )
                cycle_desc = " -> ".join(cycle_nodes)
                report.add_error(
                    code="bus_routing_cycle",
                    location="buses",
                    message=f"Bus routing cycle detected: {cycle_desc}.",
                    hint="Break the cycle in Bus.output_bus, Bus.sends, or bus sidechains.",
                )

        # 6b. Unified Track/Bus/Sidechain/Modulator DAG cycle check
        if not report.errors:
            try:
                self._render_order(self.timeline)
            except ValueError as exc:
                if "cycle" in str(exc).lower():
                    report.add_error(
                        code="routing_cycle",
                        location="routing",
                        message=str(exc),
                        hint="Break the cycle across tracks, buses, sidechains, or modulator triggers.",
                    )

        # 7. Export preflight (M4A / ffmpeg)
        if export_m4a:
            try:
                validate_m4a_export_options(bitrate=m4a_bitrate, codec=m4a_codec)
            except ValueError as exc:
                report.add_error(
                    code="invalid_m4a_export_option",
                    location="export.m4a",
                    message=str(exc),
                    hint="Pass a valid bitrate (e.g. '320k') and codec (e.g. 'aac').",
                )
            except RuntimeError as exc:
                report.add_error(
                    code="missing_ffmpeg",
                    location="export.m4a",
                    message=str(exc),
                    hint="Install ffmpeg and ensure it is available on PATH, or set export_m4a=False.",
                )

        return report

