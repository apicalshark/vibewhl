"""Render ordering, target listing, and preview routing for Session."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from vibewhl.core._session_models import (
    ModulationRoute,
    _normalize_sends,
)
from vibewhl.core._suggestions import format_unknown_name_error
from vibewhl.core.modulation import (
    EnvelopeFollower,
    ModulatorRoute,
    evaluate_modulation_graph,
)
from vibewhl.core.timeline import Timeline


class _SessionRoutingMixin:
    """Render ordering, target listing, and preview routing for Session."""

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

    def _render_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[tuple[str, str]]:
        """Unified cycle-checked topological sort across Tracks, Buses, Sidechains, and Modulators."""
        import heapq

        tl_eff = tl or self.timeline
        bus_names = list(self.buses)
        nodes: list[tuple[str, str]] = [
            *(("track", n) for n in self.tracks),
            *(("bus", n) for n in self.buses),
        ]
        index = {node: i for i, node in enumerate(nodes)}
        adj: dict[tuple[str, str], set[tuple[str, str]]] = {node: set() for node in nodes}
        deps: dict[tuple[str, str], set[tuple[str, str]]] = {node: set() for node in nodes}

        def _fmt_node(node: tuple[str, str]) -> str:
            kind, name = node
            return name if kind == "bus" else f"{kind}:{name}"

        def add_edge(src: tuple[str, str], dst: tuple[str, str]) -> None:
            if src == dst:
                if src[0] == "bus":
                    raise ValueError(f"Bus routing cycle detected: {src[1]} -> {src[1]}")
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
            entries
            if entries is not None
            else self._collect_modulation_entries(tl_eff)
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
            if okind in ("track", "bus") and cat == "send" and str(extra) in self.buses:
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

        def _priority(node: tuple[str, str]) -> int:
            kind, name = node
            if kind == "track":
                return 0
            return 2 if self.buses[name].is_aux else 1

        heap: list[tuple[int, int, tuple[str, str]]] = []
        for node in nodes:
            if not deps[node]:
                heapq.heappush(heap, (_priority(node), index[node], node))

        order: list[tuple[str, str]] = []
        while heap:
            _, _, node = heapq.heappop(heap)
            order.append(node)
            for nxt in adj[node]:
                deps[nxt].discard(node)
                if not deps[nxt]:
                    heapq.heappush(heap, (_priority(nxt), index[nxt], nxt))

        if len(order) != len(nodes):
            remaining = [node for node in nodes if node not in set(order)]
            rem_set = set(remaining)
            color: dict[tuple[str, str], int] = {}
            stack: list[tuple[str, str]] = []
            cycle_path: list[tuple[str, str]] | None = None

            def _dfs(node: tuple[str, str]) -> list[tuple[str, str]] | None:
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
                        return [*stack[start:], nxt]
                stack.pop()
                color[node] = 2
                return None

            for node in remaining:
                if color.get(node, 0) == 0:
                    cycle_path = _dfs(node)
                    if cycle_path is not None:
                        break
            cycle_nodes = (
                cycle_path if cycle_path is not None else [*remaining, remaining[0]]
            )
            if all(k == "bus" for k, _ in cycle_nodes):
                cycle_desc = " -> ".join(nm for _, nm in cycle_nodes)
                raise ValueError(
                    f"Bus routing cycle detected: {cycle_desc} "
                    "(check Bus.output_bus and Bus.sends edges)"
                )
            cycle_desc = " -> ".join(_fmt_node(n) for n in cycle_nodes)
            raise ValueError(
                f"Routing cycle detected: {cycle_desc} "
                "(check Track/Bus routing, SidechainRoute, and EnvelopeFollower triggers)"
            )
        return order

    def _bus_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[str]:
        """Kahn topological sort for buses (derived from the unified Session DAG)."""
        return [name for kind, name in self._render_order(tl, entries=entries) if kind == "bus"]

    def list_targets(
        self,
        owner: str | None = None,
        include_aliases: bool = False,
    ) -> list[dict[str, Any]]:
        """Enumerate valid canonical modulation targets for tracks, buses, and master.

        Every returned ``target`` string resolves cleanly in ``Session._resolve_target()``.
        Pass ``owner`` (e.g. ``"lead"``, ``"track:lead"``, ``"bus:drums"``, ``"master"``)
        to filter results to a specific owner, and ``include_aliases=True`` to include
        accepted parameter aliases.
        """
        filter_kind: str | None = None
        filter_name: str | None = None
        if owner is not None:
            raw_owner = str(owner).strip()
            m = re.match(r"^(track|bus|aux|master):(.*)$", raw_owner, flags=re.IGNORECASE)
            if m:
                tag = m.group(1).lower()
                tail = m.group(2).strip()
                if tag == "master":
                    filter_kind, filter_name = "master", "master"
                else:
                    filter_kind = "bus" if tag == "aux" else tag
                    filter_name = tail
            elif raw_owner.lower() == "master":
                filter_kind, filter_name = "master", "master"
            else:
                filter_name = raw_owner

        def _matches(kind: str, name: str) -> bool:
            if filter_kind is None and filter_name is None:
                return True
            if filter_kind is not None and kind != filter_kind:
                return False
            return not (filter_name is not None and name != filter_name)

        targets: list[dict[str, Any]] = []

        # 1. Track targets
        for name, track in self.tracks.items():
            if not _matches("track", name):
                continue
            prefix = self._canonical_owner_prefix("track", name)
            channel_specs = (
                ("trim_db", float(track.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                ("gain_db", float(track.gain_db), sorted(self._PARAM_GAIN - {"gain_db"})),
                ("fader_db", float(track.fader_db), sorted(self._PARAM_FADER - {"fader_db"})),
                ("pan", float(track.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(track.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry: dict[str, Any] = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(track.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": "send",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(float(route.gain_db)),
                }
                if include_aliases:
                    entry["aliases"] = []
                    entry["target_aliases"] = [
                        f"{prefix}.send.{send_target}",
                        f"{prefix}.sends:{send_target}",
                    ]
                targets.append(entry)

            targets.extend(
                self._collect_fx_targets(
                    "track", name, track.fx, include_aliases=include_aliases
                )
            )

            synth_defaults = self._synth_parameter_defaults(track)
            if synth_defaults:
                for param_name in synth_defaults:
                    base_val = self._target_base("track", name, "synth", param_name)
                    if not math.isfinite(base_val):
                        continue
                    entry = {
                        "target": f"{prefix}.synth:{param_name}",
                        "owner_kind": "track",
                        "owner": name,
                        "category": "synth",
                        "param": param_name,
                        "base": float(base_val),
                    }
                    if include_aliases:
                        entry["aliases"] = []
                        entry["target_aliases"] = [
                            f"{prefix}.synth.{param_name}",
                            f"{prefix}.inst:{param_name}",
                            f"{prefix}.instrument:{param_name}",
                        ]
                    targets.append(entry)

        # 2. Bus targets
        for name, bus in self.buses.items():
            if not _matches("bus", name):
                continue
            prefix = self._canonical_owner_prefix("bus", name)
            channel_specs = (
                ("trim_db", float(bus.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                ("gain_db", float(bus.gain_db), sorted(self._PARAM_GAIN - {"gain_db"})),
                ("fader_db", float(bus.fader_db), sorted(self._PARAM_FADER - {"fader_db"})),
                ("pan", float(bus.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(bus.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(bus.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": "send",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(float(route.gain_db)),
                }
                if include_aliases:
                    entry["aliases"] = []
                    entry["target_aliases"] = [
                        f"{prefix}.send.{send_target}",
                        f"{prefix}.sends:{send_target}",
                    ]
                targets.append(entry)

            targets.extend(
                self._collect_fx_targets(
                    "bus", name, bus.fx, include_aliases=include_aliases
                )
            )

        # 3. Master FX targets
        if _matches("master", "master"):
            targets.extend(
                self._collect_fx_targets(
                    "master", "master", self.master_fx, include_aliases=include_aliases
                )
            )

        return targets

    def _resolve_preview_routing(
        self,
        tracks: Sequence[str] | None,
        tl: Timeline,
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Resolve ``(audible_tracks, needed_tracks, audible_buses, needed_buses)``."""
        if tracks is None:
            any_solo = any(t.solo for t in self.tracks.values())
            audible_tracks = {
                name
                for name, t in self.tracks.items()
                if not t.mute and (not any_solo or t.solo)
            }
            needed_tracks = set(audible_tracks)
            audible_buses = {
                name for name, b in self.buses.items() if not b.mute
            }
            needed_buses = set(audible_buses)
            return audible_tracks, needed_tracks, audible_buses, needed_buses

        selected_list = [tracks] if isinstance(tracks, str) else [str(n) for n in tracks]
        for name in selected_list:
            if name not in self.tracks:
                available = ", ".join(self.tracks) or "(none)"
                raise KeyError(
                    f"Unknown track '{name}' in render_preview(tracks=...). "
                    f"Available: {available}"
                )

        audible_tracks = {
            name for name in selected_list if not self.tracks[name].mute
        }
        mod_entries = self._collect_modulation_entries(tl)

        # Collect sends driven by modulation/automation routes as well as static sends.
        mod_sends: dict[tuple[str, str], set[str]] = {}
        env_triggers: dict[tuple[str, str], set[str]] = {}
        for ctx_kind, ctx_owner, route in mod_entries:
            if not route.enabled:
                continue
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                )
            except ValueError:
                continue
            if cat == "send" and str(extra) in self.buses:
                mod_sends.setdefault((okind, owner), set()).add(str(extra))
            if (
                isinstance(route.source, EnvelopeFollower)
                and isinstance(route.trigger, str)
                and route.trigger in self.tracks
            ):
                env_triggers.setdefault((okind, owner), set()).add(route.trigger)

        # 1. Reachable audible buses from audible_tracks.
        audible_buses: set[str] = set()
        queue: list[str] = []
        for tname in audible_tracks:
            t = self.tracks[tname]
            if (
                t.bus != "master"
                and t.bus in self.buses
                and not self.buses[t.bus].is_aux
                and not self.buses[t.bus].mute
                and t.bus not in audible_buses
            ):
                audible_buses.add(t.bus)
                queue.append(t.bus)
            for send in _normalize_sends(t.sends).values():
                if (
                    not send.sidechain_only
                    and send.target in self.buses
                    and not self.buses[send.target].mute
                    and send.target not in audible_buses
                ):
                    audible_buses.add(send.target)
                    queue.append(send.target)
            for target_b in mod_sends.get(("track", tname), ()):
                if not self.buses[target_b].mute and target_b not in audible_buses:
                    audible_buses.add(target_b)
                    queue.append(target_b)

        while queue:
            bname = queue.pop()
            b = self.buses[bname]
            if (
                b.output_bus is not None
                and b.output_bus != "master"
                and b.output_bus in self.buses
                and not self.buses[b.output_bus].mute
                and b.output_bus not in audible_buses
            ):
                audible_buses.add(b.output_bus)
                queue.append(b.output_bus)
            for send in _normalize_sends(b.sends).values():
                if (
                    not send.sidechain_only
                    and send.target in self.buses
                    and not self.buses[send.target].mute
                    and send.target not in audible_buses
                ):
                    audible_buses.add(send.target)
                    queue.append(send.target)
            for target_b in mod_sends.get(("bus", bname), ()):
                if not self.buses[target_b].mute and target_b not in audible_buses:
                    audible_buses.add(target_b)
                    queue.append(target_b)

        # 2. Fixed-point closure for sidechain triggers (track/bus), sidechain_only sends,
        #    and EnvelopeFollower triggers.
        needed_tracks = set(audible_tracks)
        needed_buses = set(audible_buses)

        def _add_feeders_of_bus(bus_name: str) -> bool:
            changed_local = False
            for tname, t in self.tracks.items():
                if t.mute or tname in needed_tracks:
                    continue
                feeds = (
                    (t.bus == bus_name and not self.buses[bus_name].is_aux)
                    or any(
                        s.target == bus_name and not s.sidechain_only
                        for s in _normalize_sends(t.sends).values()
                    )
                    or bus_name in mod_sends.get(("track", tname), ())
                )
                if feeds:
                    needed_tracks.add(tname)
                    changed_local = True
            for bname, b in self.buses.items():
                if b.mute or bname in needed_buses:
                    continue
                feeds = (
                    b.output_bus == bus_name
                    or any(
                        s.target == bus_name and not s.sidechain_only
                        for s in _normalize_sends(b.sends).values()
                    )
                    or bus_name in mod_sends.get(("bus", bname), ())
                )
                if feeds:
                    needed_buses.add(bname)
                    changed_local = True
            return changed_local

        changed = True
        while changed:
            changed = False
            for route in self.sidechains:
                if route.target in needed_tracks or route.target in needed_buses:
                    if (
                        route.trigger in self.tracks
                        and not self.tracks[route.trigger].mute
                        and route.trigger not in needed_tracks
                    ):
                        needed_tracks.add(route.trigger)
                        changed = True
                    if (
                        route.trigger in self.buses
                        and not self.buses[route.trigger].mute
                        and route.trigger not in needed_buses
                    ):
                        needed_buses.add(route.trigger)
                        changed = True
            # Trigger-only buses need their feeding tracks/buses rendered.
            for bname in list(needed_buses):
                if bname not in audible_buses and _add_feeders_of_bus(bname):
                    changed = True
            # sidechain_only sends into any needed bus.
            for tname, t in self.tracks.items():
                if t.mute or tname in needed_tracks:
                    continue
                if any(
                    s.sidechain_only and s.target in needed_buses
                    for s in _normalize_sends(t.sends).values()
                ):
                    needed_tracks.add(tname)
                    changed = True
            for bname, b in self.buses.items():
                if b.mute or bname in needed_buses:
                    continue
                if any(
                    s.sidechain_only and s.target in needed_buses
                    for s in _normalize_sends(b.sends).values()
                ):
                    needed_buses.add(bname)
                    changed = True
            # EnvelopeFollower track triggers for any needed track/bus.
            for tname in list(needed_tracks):
                for trig in env_triggers.get(("track", tname), ()):
                    if not self.tracks[trig].mute and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True
            for bname in list(needed_buses):
                for trig in env_triggers.get(("bus", bname), ()):
                    if not self.tracks[trig].mute and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True

        return audible_tracks, needed_tracks, audible_buses, needed_buses

