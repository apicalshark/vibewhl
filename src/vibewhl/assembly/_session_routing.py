"""Session mixin: _SessionRoutingMixin."""

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._session_models import (
    ModulationRoute,
    _normalize_sends,
)
from vibewhl.core._dag import topological_sort_with_cycle, topological_waves_with_cycle
from vibewhl.core.modulation import (
    ModulatorRoute,
    evaluate_modulation_graph,
)
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.theory._suggestions import format_unknown_name_error

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.assembly.session import Session
else:
    _SessionMixinHost = object


class _SessionRoutingMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _resolve_sidechain_target_node(self, target: str) -> tuple[str, str] | None:
        raw = str(target).strip()
        m = re.match(r"^(track|bus|aux):(.*)$", raw, flags=re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            name = m.group(2).strip()
            kind = "bus" if tag in ("bus", "aux") else "track"
            if kind == "track" and name in self.tracks:
                return ("track", name)
            if kind == "bus" and name in self.buses:
                return ("bus", name)
            return None
        if raw in self.tracks:
            return ("track", raw)
        if raw in self.buses:
            return ("bus", raw)
        return None

    def _build_render_graph(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> tuple[
        list[tuple[str, str]],
        dict[tuple[str, str], set[tuple[str, str]]],
        dict[tuple[str, str], set[tuple[str, str]]],
        Callable[[tuple[str, str]], int],
        Callable[[tuple[str, str]], str],
    ]:
        """Build unified DAG across Tracks, Buses, Sidechains, and Modulators."""
        from vibewhl.assembly._session_folders import sync_summing_folders

        sync_summing_folders(self)
        tl_eff = tl or self.timeline
        bus_names = list(self.buses)
        nodes: list[tuple[str, str]] = [
            *(("track", n) for n in self.tracks),
            *(("bus", n) for n in self.buses),
        ]
        adj: dict[tuple[str, str], set[tuple[str, str]]] = {
            node: set() for node in nodes
        }
        deps: dict[tuple[str, str], set[tuple[str, str]]] = {
            node: set() for node in nodes
        }

        def _fmt_node(node: tuple[str, str]) -> str:
            kind, name = node
            return name if kind == "bus" else f"{kind}:{name}"

        def add_edge(src: tuple[str, str], dst: tuple[str, str]) -> None:
            if src == dst:
                if src[0] == "bus":
                    raise ValueError(
                        f"Bus routing cycle detected: {src[1]} -> {src[1]}"
                    )
                raise ValueError(
                    f"Routing cycle detected: {_fmt_node(src)} -> {_fmt_node(src)}"
                )
            if dst not in adj or src not in adj:
                return
            if dst not in adj[src]:
                adj[src].add(dst)
                deps[dst].add(src)

        # 1. Track -> Bus audio edges (submix routing + sends).
        for t_name, track in self.tracks.items():
            t_node = ("track", t_name)
            if (
                track.bus != "master"
                and track.bus in self.buses
                and not self.buses[track.bus].is_aux
            ):
                add_edge(t_node, ("bus", track.bus))
            for send in _normalize_sends(track.sends).values():
                if send.target in self.buses:
                    add_edge(t_node, ("bus", send.target))
                elif send.sidechain_only and send.target in self.tracks:
                    add_edge(t_node, ("track", send.target))
        from vibewhl.assembly._session_multiout import collect_multiout_dag_edges

        for t_name, target_bus in collect_multiout_dag_edges(cast("Session", self)):
            add_edge(("track", t_name), ("bus", target_bus))

        # 2. Bus -> Bus audio edges (output_bus + sends).
        for b_name, bus in self.buses.items():
            b_node = ("bus", b_name)
            if bus.output_bus is not None and bus.output_bus != "master":
                if bus.output_bus not in self.buses:
                    raise ValueError(
                        format_unknown_name_error(
                            "bus",
                            str(bus.output_bus),
                            ["master", *bus_names],
                            prefix=f"Bus '{b_name}' routes to unknown Bus '{bus.output_bus}'.",
                            extra_hint="Add it with add_bus() first.",
                        )
                    )
                add_edge(b_node, ("bus", str(bus.output_bus)))
            for send in _normalize_sends(bus.sends).values():
                if send.target in self.buses:
                    add_edge(b_node, ("bus", send.target))
                elif send.sidechain_only and send.target in self.tracks:
                    add_edge(b_node, ("track", send.target))
                elif send.target == "master":
                    continue
                else:
                    raise ValueError(
                        format_unknown_name_error(
                            "bus",
                            send.target,
                            ["master", *bus_names],
                            prefix=f"Bus '{b_name}' sends to unknown Bus '{send.target}'.",
                            extra_hint="Add it with add_aux()/add_bus() first.",
                        )
                    )

        # 3. Modulation entries: send edges, modulator cycle validation, and EnvelopeFollower trigger edges.
        mod_entries = (
            entries if entries is not None else self._collect_modulation_entries(tl_eff)
        )
        mod_routes: list[ModulatorRoute] = []
        mod_trigger_deps: dict[str, set[tuple[str, str]]] = {}

        def _trigger_dep_node(
            trigger: Any, trigger_tap: str | None, *, default_track_tap: str
        ) -> tuple[str, str] | None:
            kind, val = self._parse_trigger_spec(
                trigger, trigger_tap=trigger_tap, default_track_tap=default_track_tap
            )
            if kind == "bus" and str(val) in self.buses:
                return ("bus", str(val))
            if kind == "post_fx" and str(val) in self.tracks:
                return ("track", str(val))
            return None

        mod_id_to_name = {id(m): nm for nm, m in self.modulators.items()}
        for ctx_kind, ctx_owner, route in mod_entries:
            if not route.enabled:
                continue
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target, default_owner_kind=ctx_kind, default_owner=ctx_owner
                )
            except ValueError:
                continue
            if okind == "mod":
                mod_routes.append(
                    ModulatorRoute(
                        source=route.source,
                        target=owner,
                        param=str(extra),
                        enabled=True,
                    )
                )
                dep_node = _trigger_dep_node(
                    route.trigger, route.trigger_tap, default_track_tap="pre_fx"
                )
                if dep_node is not None:
                    mod_trigger_deps.setdefault(owner, set()).add(dep_node)
                continue
            if (
                okind in ("track", "bus")
                and cat in ("send", "send_pan")
                and str(extra) in self.buses
            ):
                add_edge((okind, owner), ("bus", str(extra)))
            if okind in ("track", "bus"):
                target_node = (okind, owner)
                dep_node = _trigger_dep_node(
                    route.trigger, route.trigger_tap, default_track_tap="pre_fx"
                )
                if dep_node is not None:
                    add_edge(dep_node, target_node)
                src_mod = mod_id_to_name.get(id(route.source))
                if src_mod is not None:
                    for mdep in mod_trigger_deps.get(src_mod, ()):
                        add_edge(mdep, target_node)

        # Validate modulator graph cycles eagerly (zero-length dry run).
        if self.modulators or mod_routes:
            evaluate_modulation_graph(self.modulators, mod_routes, tl_eff, 0)

        # 4. SidechainRoute dependencies (Track->Track, Track->Bus, Bus->Track, Bus->Bus).
        for sc in self.sidechains:
            dst_node = self._resolve_sidechain_target_node(sc.target)
            if dst_node is None:
                continue
            src_node = _trigger_dep_node(
                sc.trigger, sc.trigger_tap, default_track_tap="post_fx"
            )
            if src_node is not None:
                add_edge(src_node, dst_node)

        # 5. Symbolic sidechain keys inside track/bus FXChains.
        from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

        for kind_n, obj_map in (("track", self.tracks), ("bus", self.buses)):
            for n_name, node_obj in obj_map.items():
                fx_obj = getattr(node_obj, "fx", None)
                if fx_obj is None:
                    continue
                for sc_key in collect_fx_sidechain_keys(fx_obj):
                    src_node = _trigger_dep_node(
                        sc_key, None, default_track_tap="post_fx"
                    )
                    if src_node is not None:
                        add_edge(src_node, (kind_n, n_name))

        def _priority(node: tuple[str, str]) -> int:
            kind, name = node
            if kind == "track":
                return 0
            return 2 if self.buses[name].is_aux else 1

        return nodes, adj, deps, _priority, _fmt_node

    @staticmethod
    def _raise_routing_cycle(
        cycle_nodes: list[tuple[str, str]],
        fmt_node: Callable[[tuple[str, str]], str],
    ) -> None:
        if all(k == "bus" for k, _ in cycle_nodes):
            cycle_desc = " -> ".join(nm for _, nm in cycle_nodes)
            raise ValueError(
                f"Bus routing cycle detected: {cycle_desc} "
                "(check Bus.output_bus and Bus.sends edges)"
            )
        cycle_desc = " -> ".join(fmt_node(n) for n in cycle_nodes)
        raise ValueError(
            f"Routing cycle detected: {cycle_desc} "
            "(check Track/Bus routing, SidechainRoute, and EnvelopeFollower triggers)"
        )

    def _render_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[tuple[str, str]]:
        """Unified cycle-checked topological sort across Tracks, Buses, Sidechains, and Modulators."""
        nodes, adj, deps, priority, fmt_node = self._build_render_graph(
            tl, entries=entries
        )
        result = topological_sort_with_cycle(nodes, adj, deps, priority=priority)
        if result.cycle is not None:
            self._raise_routing_cycle(result.cycle, fmt_node)
        return result.order

    def _render_waves(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[list[tuple[str, str]]]:
        """Unified cycle-checked topological waves for parallel mix-graph execution."""
        nodes, adj, deps, priority, fmt_node = self._build_render_graph(
            tl, entries=entries
        )
        result = topological_waves_with_cycle(nodes, adj, deps, priority=priority)
        if result.cycle is not None:
            self._raise_routing_cycle(result.cycle, fmt_node)
        return result.waves

    def _bus_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[str]:
        """Kahn topological sort for buses (derived from the unified Session DAG)."""
        return [
            name
            for kind, name in self._render_order(tl, entries=entries)
            if kind == "bus"
        ]

    def _fx_curves_for(
        self,
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
        owner_kind: str,
        owner: str,
    ) -> dict[Any, dict[str, Any]] | None:
        out: dict[Any, dict[str, Any]] = {}
        for (kind, name, stage_idx), pmap in fx_curves.items():
            if kind == owner_kind and name == owner and pmap:
                out[stage_idx] = pmap
        return out or None

    def _resolve_mix_graph_nodes(
        self,
        needed_tracks: set[str] | None,
        needed_buses: set[str] | None,
        audible_tracks: set[str] | None,
        audible_buses: set[str] | None,
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> tuple[set[str], set[str], set[str], set[str], set[str], set[str]]:
        """Resolve rendered (active) vs audible vs master-routed tracks and buses."""
        from vibewhl.assembly._session_folders import sync_summing_folders

        sync_summing_folders(self)
        solo_tracks = {
            name for name in self.tracks if self._is_effectively_soloed("track", name)
        }
        solo_buses = {
            name for name in self.buses if self._is_effectively_soloed("bus", name)
        }
        any_solo = bool(solo_tracks or solo_buses)
        eff_audible_tracks: set[str]
        eff_audible_buses: set[str]
        active_tracks: set[str]
        active_buses: set[str]
        tracks_to_master: set[str]
        buses_to_master: set[str]

        fwd: dict[tuple[str, str], set[tuple[str, str]]] = {}
        rev: dict[tuple[str, str], set[tuple[str, str]]] = {}

        def _add_flow(u: tuple[str, str], v: tuple[str, str]) -> None:
            fwd.setdefault(u, set()).add(v)
            rev.setdefault(v, set()).add(u)

        for t_name, t in self.tracks.items():
            if self._is_effectively_muted("track", t_name):
                continue
            if (
                t.bus != "master"
                and t.bus in self.buses
                and not self.buses[t.bus].is_aux
            ):
                _add_flow(("track", t_name), ("bus", t.bus))
            for send in _normalize_sends(t.sends).values():
                if not send.sidechain_only and send.target in self.buses:
                    _add_flow(("track", t_name), ("bus", send.target))
        from vibewhl.assembly._session_multiout import collect_multiout_dag_edges

        for t_name, target_bus in collect_multiout_dag_edges(cast("Session", self)):
            if not self._is_effectively_muted("track", t_name):
                _add_flow(("track", t_name), ("bus", target_bus))
        for b_name, b in self.buses.items():
            if self._is_effectively_muted("bus", b_name):
                continue
            if (
                b.output_bus is not None
                and b.output_bus != "master"
                and b.output_bus in self.buses
            ):
                _add_flow(("bus", b_name), ("bus", b.output_bus))
            for send in _normalize_sends(b.sends).values():
                if not send.sidechain_only and send.target in self.buses:
                    _add_flow(("bus", b_name), ("bus", send.target))

        if needed_tracks is not None or needed_buses is not None:
            active_tracks = (
                set(needed_tracks)
                if needed_tracks is not None
                else {
                    n for n in self.tracks if not self._is_effectively_muted("track", n)
                }
            )
            active_buses = (
                set(needed_buses)
                if needed_buses is not None
                else {n for n in self.buses if not self._is_effectively_muted("bus", n)}
            )
            eff_audible_tracks = (
                set(audible_tracks)
                if audible_tracks is not None
                else set(active_tracks)
            )
            eff_audible_buses = (
                set(audible_buses) if audible_buses is not None else set(active_buses)
            )
            tracks_to_master = set(eff_audible_tracks)
            buses_to_master = set(eff_audible_buses)
        elif not any_solo:
            active_tracks = {
                n for n in self.tracks if not self._is_effectively_muted("track", n)
            }
            active_buses = {
                n for n in self.buses if not self._is_effectively_muted("bus", n)
            }
            eff_audible_tracks = set(active_tracks)
            eff_audible_buses = set(active_buses)
            tracks_to_master = set(active_tracks)
            buses_to_master = set(active_buses)
        else:
            solo_safe_tracks = {
                n
                for n, t in self.tracks.items()
                if t.solo_safe and not self._is_effectively_muted("track", n)
            }
            solo_safe_buses = {
                n
                for n, b in self.buses.items()
                if b.solo_safe and not self._is_effectively_muted("bus", n)
            }
            eff_solo_tracks = solo_tracks | solo_safe_tracks
            eff_solo_buses = solo_buses | solo_safe_buses

            upstream_of_solo_bus: set[tuple[str, str]] = set()
            q = [
                ("bus", bn)
                for bn in eff_solo_buses
                if not self._is_effectively_muted("bus", bn)
            ]
            while q:
                cur = q.pop()
                for prev in rev.get(cur, ()):
                    if prev not in upstream_of_solo_bus:
                        upstream_of_solo_bus.add(prev)
                        q.append(prev)

            downstream_of_solo: set[tuple[str, str]] = set()
            q2 = [
                *(
                    ("track", tn)
                    for tn in eff_solo_tracks
                    if not self._is_effectively_muted("track", tn)
                ),
                *(
                    ("bus", bn)
                    for bn in eff_solo_buses
                    if not self._is_effectively_muted("bus", bn)
                ),
            ]
            while q2:
                cur = q2.pop()
                for nxt in fwd.get(cur, ()):
                    if nxt not in downstream_of_solo:
                        downstream_of_solo.add(nxt)
                        q2.append(nxt)

            active_tracks = {
                n
                for n in self.tracks
                if not self._is_effectively_muted("track", n)
                and (n in eff_solo_tracks or ("track", n) in upstream_of_solo_bus)
            }
            active_buses = {
                n
                for n in self.buses
                if not self._is_effectively_muted("bus", n)
                and (
                    n in eff_solo_buses
                    or ("bus", n) in upstream_of_solo_bus
                    or ("bus", n) in downstream_of_solo
                )
            }
            eff_audible_tracks = set(active_tracks)
            eff_audible_buses = set(active_buses)
            tracks_to_master = {n for n in active_tracks if n in eff_solo_tracks}
            buses_to_master = {
                n
                for n in active_buses
                if n in eff_solo_buses or ("bus", n) in downstream_of_solo
            }

        # Fixed-point closure: keep sidechain triggers and sidechain_only send
        # sources (including muted ghost triggers and unsoloed sources) active
        # for keying without adding them to audible or master sets.
        if needed_tracks is None and needed_buses is None:

            def _pull_bus_upstream(bus_name: str) -> bool:
                changed_local = False
                q_up = [("bus", bus_name)]
                seen_up = {("bus", bus_name)}
                while q_up:
                    cur = q_up.pop()
                    for prev in rev.get(cur, ()):
                        if prev in seen_up:
                            continue
                        seen_up.add(prev)
                        pk, pn = prev
                        if pk == "track" and pn not in active_tracks:
                            active_tracks.add(pn)
                            changed_local = True
                        elif pk == "bus" and pn not in active_buses:
                            active_buses.add(pn)
                            changed_local = True
                        q_up.append(prev)
                return changed_local

            eff_mod_entries = (
                mod_entries
                if mod_entries is not None
                else self._collect_modulation_entries(self.timeline)
            )
            mod_trigger_edges: list[tuple[str, str, str, str | None]] = []
            for ctx_kind, ctx_owner, m_route in eff_mod_entries:
                if not m_route.enabled or not isinstance(m_route.trigger, str):
                    continue
                try:
                    m_okind, m_owner, _, _ = self._resolve_target(
                        m_route.target,
                        default_owner_kind=ctx_kind,
                        default_owner=ctx_owner,
                    )
                except ValueError:
                    continue
                mod_trigger_edges.append(
                    (m_okind, m_owner, m_route.trigger, m_route.trigger_tap)
                )

            sc_changed = True
            while sc_changed:
                sc_changed = False
                for sc_route in self.sidechains:
                    resolved_target = self._resolve_sidechain_target_node(
                        sc_route.target
                    )
                    if resolved_target is None:
                        continue
                    t_kind, t_name = resolved_target
                    target_active = (t_kind == "track" and t_name in active_tracks) or (
                        t_kind == "bus" and t_name in active_buses
                    )
                    if not target_active:
                        continue
                    trig_kind, trig_val = self._parse_trigger_spec(
                        sc_route.trigger,
                        trigger_tap=sc_route.trigger_tap,
                        default_track_tap="post_fx",
                    )
                    if (
                        trig_kind in ("pre_fx", "post_fx")
                        and str(trig_val) in self.tracks
                        and str(trig_val) not in active_tracks
                    ):
                        active_tracks.add(str(trig_val))
                        sc_changed = True
                    elif trig_kind == "bus" and str(trig_val) in self.buses:
                        bn = str(trig_val)
                        if bn not in active_buses:
                            active_buses.add(bn)
                            sc_changed = True
                        if _pull_bus_upstream(bn):
                            sc_changed = True
                for m_okind, m_owner, m_trig, m_tap in mod_trigger_edges:
                    m_target_active = (
                        (m_okind == "track" and m_owner in active_tracks)
                        or (m_okind == "bus" and m_owner in active_buses)
                        or m_okind in ("master", "post_master", "mod")
                    )
                    if not m_target_active:
                        continue
                    trig_kind, trig_val = self._parse_trigger_spec(
                        m_trig,
                        trigger_tap=m_tap,
                        default_track_tap="pre_fx",
                    )
                    if (
                        trig_kind in ("pre_fx", "post_fx")
                        and str(trig_val) in self.tracks
                        and str(trig_val) not in active_tracks
                    ):
                        active_tracks.add(str(trig_val))
                        sc_changed = True
                    elif trig_kind == "bus" and str(trig_val) in self.buses:
                        bn = str(trig_val)
                        if bn not in active_buses:
                            active_buses.add(bn)
                            sc_changed = True
                        if _pull_bus_upstream(bn):
                            sc_changed = True
                for t_name, t in self.tracks.items():
                    if t_name in active_tracks:
                        continue
                    if any(
                        s.sidechain_only
                        and (s.target in active_buses or s.target in active_tracks)
                        for s in _normalize_sends(t.sends).values()
                    ):
                        active_tracks.add(t_name)
                        sc_changed = True
                for b_name, b in self.buses.items():
                    if b_name in active_buses:
                        continue
                    if any(
                        s.sidechain_only
                        and (s.target in active_buses or s.target in active_tracks)
                        for s in _normalize_sends(b.sends).values()
                    ):
                        active_buses.add(b_name)
                        sc_changed = True
                        if _pull_bus_upstream(b_name):
                            sc_changed = True
                from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

                for t_name in list(active_tracks):
                    trk_fx = self.tracks[t_name].fx
                    for sc_key in collect_fx_sidechain_keys(trk_fx):
                        k_kind, k_val = self._parse_trigger_spec(
                            sc_key, default_track_tap="post_fx"
                        )
                        if (
                            k_kind in ("pre_fx", "post_fx")
                            and str(k_val) in self.tracks
                            and str(k_val) not in active_tracks
                        ):
                            active_tracks.add(str(k_val))
                            sc_changed = True
                        elif (
                            k_kind == "bus"
                            and str(k_val) in self.buses
                            and str(k_val) not in active_buses
                        ):
                            active_buses.add(str(k_val))
                            sc_changed = True
                            _pull_bus_upstream(str(k_val))
                for b_name in list(active_buses):
                    bus_fx = self.buses[b_name].fx
                    for sc_key in collect_fx_sidechain_keys(bus_fx):
                        k_kind, k_val = self._parse_trigger_spec(
                            sc_key, default_track_tap="post_fx"
                        )
                        if (
                            k_kind in ("pre_fx", "post_fx")
                            and str(k_val) in self.tracks
                            and str(k_val) not in active_tracks
                        ):
                            active_tracks.add(str(k_val))
                            sc_changed = True
                        elif (
                            k_kind == "bus"
                            and str(k_val) in self.buses
                            and str(k_val) not in active_buses
                        ):
                            active_buses.add(str(k_val))
                            sc_changed = True
                            _pull_bus_upstream(str(k_val))

        return (
            active_tracks,
            active_buses,
            eff_audible_tracks,
            eff_audible_buses,
            tracks_to_master,
            buses_to_master,
        )

    def _resolve_active_mix_nodes(
        self,
        needed_tracks: set[str] | None,
        needed_buses: set[str] | None,
        audible_tracks: set[str] | None,
        audible_buses: set[str] | None,
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        active_t, active_b, _, _, to_master_t, to_master_b = (
            self._resolve_mix_graph_nodes(
                needed_tracks,
                needed_buses,
                audible_tracks,
                audible_buses,
                mod_entries=mod_entries,
            )
        )
        return active_t, active_b, to_master_t, to_master_b

    def _compute_pdc_latency_plan(
        self,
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
        from vibewhl.assembly._session_pdc import compute_pdc_latency_plan

        return compute_pdc_latency_plan(
            self,
            render_waves=render_waves,
            active_tracks=active_tracks,
            active_buses=active_buses,
            audible_tracks=audible_tracks,
            audible_buses=audible_buses,
            tracks_to_master=tracks_to_master,
            buses_to_master=buses_to_master,
            validated_fingerprints=validated_fingerprints,
        )

    def _preview_delay_margins_beats(
        self,
        needed_tracks: set[str],
        needed_buses: set[str],
        tl_orig: Timeline,
    ) -> tuple[float, float]:
        """Compute preview preroll/postroll margins (in beats) from channel delays and PDC latency."""
        from vibewhl.core.buffer import SAMPLE_RATE

        max_pos_delay_sec = max(
            [0.0]
            + [max(0.0, float(self.tracks[n].delay_ms)) / 1000.0 for n in needed_tracks]
            + [max(0.0, float(self.buses[n].delay_ms)) / 1000.0 for n in needed_buses]
        )
        max_neg_delay_sec = max(
            [0.0]
            + [
                max(0.0, -float(self.tracks[n].delay_ms)) / 1000.0
                for n in needed_tracks
            ]
            + [max(0.0, -float(self.buses[n].delay_ms)) / 1000.0 for n in needed_buses]
        )
        if getattr(self, "delay_compensation", True):
            waves = self._render_waves(tl_orig)
            pdc = self._compute_pdc_latency_plan(
                render_waves=waves,
                active_tracks=needed_tracks,
                active_buses=needed_buses,
                audible_tracks=needed_tracks,
                audible_buses=needed_buses,
                tracks_to_master=needed_tracks,
                buses_to_master=needed_buses,
            )
            pdc_sec = float(pdc["max_graph_lat"]) / float(SAMPLE_RATE)
            if pdc_sec > 0.0:
                max_pos_delay_sec += pdc_sec
                max_neg_delay_sec += pdc_sec
        pos_margin_beats = (
            tl_orig.seconds_to_beats(max_pos_delay_sec)
            if max_pos_delay_sec > 0.0
            else 0.0
        )
        neg_margin_beats = (
            tl_orig.seconds_to_beats(max_neg_delay_sec)
            if max_neg_delay_sec > 0.0
            else 0.0
        )
        return pos_margin_beats, neg_margin_beats
