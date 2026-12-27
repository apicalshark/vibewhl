"""Session mixin: _SessionPreviewWindowMixin."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendRoute,
    SidechainRoute,
    _normalize_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.modulation import (
    EnvelopeFollower,
    MacroKnob,
    ModulatorRoute,
    evaluate_modulation_graph,
    evaluate_modulator,
    modulator_context_needs,
)


def _is_dynamic_modulator(mod: Any) -> bool:
    """Return True for modulators that require live audio/note/trigger evaluation in preview."""
    if mod is None:
        return False
    if isinstance(mod, MacroKnob):
        return True
    return any(modulator_context_needs(mod))


_SIDECHAIN_PREFIX_RE = re.compile(
    r"^(track|bus|aux|pre_fx|post_fx):(.*)$", flags=re.IGNORECASE
)


def _normalize_preview_sidechain_ref(raw: str) -> tuple[str | None, str]:
    """Strip ``track:``/``bus:``/``aux:``/``pre_fx:``/``post_fx:`` prefix into ``(kind_hint, name)``."""
    text = str(raw).strip()
    m = _SIDECHAIN_PREFIX_RE.match(text)
    if m:
        tag = m.group(1).lower()
        name = m.group(2).strip()
        kind = "bus" if tag in ("bus", "aux") else "track"
        return kind, name
    return None, text


def _preview_sidechain_ref_in_sets(
    raw: str, needed_tracks: set[str], needed_buses: set[str]
) -> bool:
    """Return True if a (possibly prefixed) sidechain ref resolves into needed tracks/buses."""
    kind_hint, name = _normalize_preview_sidechain_ref(raw)
    if kind_hint == "track":
        return name in needed_tracks
    if kind_hint == "bus":
        return name in needed_buses
    return name in needed_tracks or name in needed_buses


def _filter_preview_sends(
    sends: Any,
    needed_tracks: set[str],
    needed_buses: set[str],
    *,
    allow_master: bool = False,
) -> list[SendRoute]:
    """Retain active sends targeting needed buses, optional master, or sidechain_only needed tracks."""
    return [
        s
        for s in _normalize_sends(sends).values()
        if s.target in needed_buses
        or (allow_master and s.target == "master")
        or (s.sidechain_only and s.target in needed_tracks)
    ]


def _filter_preview_sidechains(
    sidechains: Sequence[SidechainRoute],
    needed_tracks: set[str],
    needed_buses: set[str],
) -> list[SidechainRoute]:
    """Retain SidechainRoutes whose normalized target and trigger are in needed sets."""
    return [
        sc
        for sc in sidechains
        if _preview_sidechain_ref_in_sets(sc.target, needed_tracks, needed_buses)
        and _preview_sidechain_ref_in_sets(sc.trigger, needed_tracks, needed_buses)
    ]


from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionPreviewWindowMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _resolve_preview_range(
        self,
        *,
        section: str | None,
        bars: tuple[float, float] | None,
        beats: tuple[float, float] | None,
        tl: Timeline,
    ) -> tuple[float, float]:
        """Validate and resolve preview range selectors into ``(start_beat, end_beat)``."""
        provided = sum(x is not None for x in (section, bars, beats))
        if provided > 1:
            raise ValueError(
                "render_preview() accepts at most one of 'section', 'bars', or 'beats'"
            )
        if section is not None:
            sec = self.playlist.sections.get(section)
            start_beat = float(sec.start_beat)
            end_beat = float(sec.end_beat)
        elif bars is not None:
            if len(bars) != 2:
                raise ValueError(
                    f"render_preview() bars must be a (start, end) pair, got {bars!r}"
                )
            b0, b1 = float(bars[0]), float(bars[1])
            if b0 < 0.0:
                raise ValueError(f"render_preview() bars start must be >= 0, got {b0}")
            if b1 <= b0:
                raise ValueError(
                    f"render_preview() bars requires end > start, got ({b0}, {b1})"
                )
            start_beat = float(tl._bars_to_beats(b0))
            end_beat = float(tl._bars_to_beats(b1))
        elif beats is not None:
            if len(beats) != 2:
                raise ValueError(
                    f"render_preview() beats must be a (start, end) pair, got {beats!r}"
                )
            start_beat, end_beat = float(beats[0]), float(beats[1])
            if start_beat < 0.0:
                raise ValueError(
                    f"render_preview() beats start must be >= 0, got {start_beat}"
                )
            if end_beat <= start_beat:
                raise ValueError(
                    f"render_preview() beats requires end > start, got ({start_beat}, {end_beat})"
                )
        else:
            start_beat = 0.0
            end_beat = float(tl._bars_to_beats(self.bars))
            if end_beat <= start_beat:
                raise ValueError(
                    f"Session has non-positive duration ({self.bars} bars)"
                )
        return start_beat, end_beat

    def _rebase_tempo_points(
        self, ws: float, we: float
    ) -> tuple[float, list[tuple[float, float]]]:
        """Rebase ``(self.bpm, self.tempo_points)`` onto ``[ws, we]`` starting at beat 0."""
        if not self.tempo_points:
            return float(self.bpm), []
        pts = sorted((float(b), float(v)) for b, v in self.tempo_points)
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, float(self.bpm)))

        def _bpm_at(beat: float, *, side: Literal["left", "right"]) -> float:
            if beat <= pts[0][0]:
                if side == "right":
                    last = 0
                    while last + 1 < len(pts) and pts[last + 1][0] <= beat:
                        last += 1
                    return pts[last][1]
                return pts[0][1]
            if beat >= pts[-1][0]:
                return pts[-1][1]
            # Handle exact knot matches (including step tempo changes where b0 == b1).
            exact = [i for i, (b, _) in enumerate(pts) if abs(b - beat) <= 1e-12]
            if exact:
                return pts[exact[-1] if side == "right" else exact[0]][1]
            for i in range(len(pts) - 1):
                b0, v0 = pts[i]
                b1, v1 = pts[i + 1]
                if b0 < beat < b1:
                    frac = (beat - b0) / (b1 - b0)
                    return v0 + frac * (v1 - v0)
            return pts[-1][1]

        bpm_start = _bpm_at(ws, side="right")
        bpm_end = _bpm_at(we, side="left")
        rebased: list[tuple[float, float]] = [(0.0, bpm_start)]
        for b, v in pts:
            if ws < b < we:
                rebased.append((b - ws, v))
        rebased.append((we - ws, bpm_end))
        if all(abs(v - bpm_start) <= 1e-9 for _, v in rebased):
            return bpm_start, []
        return bpm_start, rebased

    def _resolve_preview_routing(
        self,
        tracks: Sequence[str] | None,
        tl: Timeline,
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Resolve ``(audible_tracks, needed_tracks, audible_buses, needed_buses)``."""
        if tracks is None:
            active_tracks, active_buses, tracks_to_master, buses_to_master = (
                self._resolve_active_mix_nodes(None, None, None, None)
            )
            return tracks_to_master, active_tracks, buses_to_master, active_buses

        selected_list = (
            [tracks] if isinstance(tracks, str) else [str(n) for n in tracks]
        )
        for name in selected_list:
            if name not in self.tracks:
                available = ", ".join(self.tracks) or "(none)"
                raise KeyError(
                    f"Unknown track '{name}' in render_preview(tracks=...). "
                    f"Available: {available}"
                )

        audible_tracks = {
            name
            for name in selected_list
            if not self._is_effectively_muted("track", name)
        }
        mod_entries = self._collect_modulation_entries(tl)

        # Collect sends driven by modulation/automation routes as well as static sends.
        mod_sends: dict[tuple[str, str], set[str]] = {}
        env_triggers: dict[tuple[str, str], set[tuple[str, str]]] = {}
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
            resolved_src = (
                self.modulators.get(route.source)
                if isinstance(route.source, str)
                else route.source
            )
            if _is_dynamic_modulator(resolved_src) and isinstance(route.trigger, str):
                trig_kind, trig_name = self._parse_trigger_spec(
                    route.trigger, trigger_tap=route.trigger_tap
                )
                if trig_kind in ("pre_fx", "post_fx") and trig_name in self.tracks:
                    env_triggers.setdefault((okind, owner), set()).add(
                        ("track", trig_name)
                    )
                elif trig_kind == "bus" and trig_name in self.buses:
                    env_triggers.setdefault((okind, owner), set()).add(
                        ("bus", trig_name)
                    )
                elif route.trigger in self.tracks:
                    env_triggers.setdefault((okind, owner), set()).add(
                        ("track", route.trigger)
                    )
                elif route.trigger in self.buses:
                    env_triggers.setdefault((okind, owner), set()).add(
                        ("bus", route.trigger)
                    )

        # 1. Reachable audible buses from audible_tracks.
        audible_buses = set()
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
                if _preview_sidechain_ref_in_sets(
                    route.target, needed_tracks, needed_buses
                ):
                    trig_hint, trig_name = _normalize_preview_sidechain_ref(
                        route.trigger
                    )
                    if (
                        trig_hint in (None, "track")
                        and trig_name in self.tracks
                        and trig_name not in needed_tracks
                    ):
                        needed_tracks.add(trig_name)
                        changed = True
                    if (
                        trig_hint in (None, "bus")
                        and trig_name in self.buses
                        and trig_name not in needed_buses
                    ):
                        needed_buses.add(trig_name)
                        changed = True
            from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

            for sc_fx in [
                *(self.tracks[tn].fx for tn in list(needed_tracks)),
                *(self.buses[bn].fx for bn in list(needed_buses)),
            ]:
                for sc_key in collect_fx_sidechain_keys(sc_fx):
                    k_kind, k_val = self._parse_trigger_spec(
                        sc_key, default_track_tap="post_fx"
                    )
                    if (
                        k_kind in ("pre_fx", "post_fx")
                        and str(k_val) in self.tracks
                        and str(k_val) not in needed_tracks
                    ):
                        needed_tracks.add(str(k_val))
                        changed = True
                    elif (
                        k_kind == "bus"
                        and str(k_val) in self.buses
                        and str(k_val) not in needed_buses
                    ):
                        needed_buses.add(str(k_val))
                        changed = True
            # Trigger-only buses need their feeding tracks/buses rendered.
            for bname in list(needed_buses):
                if bname not in audible_buses and _add_feeders_of_bus(bname):
                    changed = True
            # sidechain_only sends into any needed track or bus (including muted ghost senders).
            for tname, t in self.tracks.items():
                if tname in needed_tracks:
                    continue
                if any(
                    s.sidechain_only
                    and not s.mute
                    and (s.target in needed_buses or s.target in needed_tracks)
                    for s in _normalize_sends(t.sends).values()
                ):
                    needed_tracks.add(tname)
                    changed = True
            for bname, b in self.buses.items():
                if bname in needed_buses:
                    continue
                if any(
                    s.sidechain_only
                    and not s.mute
                    and (s.target in needed_buses or s.target in needed_tracks)
                    for s in _normalize_sends(b.sends).values()
                ):
                    needed_buses.add(bname)
                    changed = True
            # EnvelopeFollower track/bus triggers for any needed track/bus (including muted triggers).
            for tname in list(needed_tracks):
                for tkind, trig in env_triggers.get(("track", tname), ()):
                    if tkind == "track" and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True
                    elif tkind == "bus" and trig not in needed_buses:
                        needed_buses.add(trig)
                        changed = True
            for bname in list(needed_buses):
                for tkind, trig in env_triggers.get(("bus", bname), ()):
                    if tkind == "track" and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True
                    elif tkind == "bus" and trig not in needed_buses:
                        needed_buses.add(trig)
                        changed = True

        return audible_tracks, needed_tracks, audible_buses, needed_buses

    def _slice_automation_lane(
        self,
        lane: AutomationLane | None,
        ws: float,
        we: float,
        tl_orig: Timeline,
    ) -> AutomationLane | None:
        if lane is None:
            return None
        sliced = lane.slice(ws, we, tl_orig)
        if tl_orig.tempo_points and sliced._smooth_source is not None:
            # Avoid evaluating original-beat sliced source against a rebased tempo map.
            sliced._smooth_source = None
            sliced._smooth_points_snapshot = None
        return sliced

    def _window_modulation_route(
        self,
        route: ModulationRoute,
        *,
        ctx_kind: str | None,
        ctx_owner: str | None,
        tl_orig: Timeline,
        render_start_sample: int,
        req_end_sample: int,
        window_total_samples: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        post_master_fx: FXChain | None = None,
        pre_eval_mod_curves: Mapping[str, np.ndarray] | None = None,
        dynamic_mod_names: set[str] | None = None,
    ) -> ModulationRoute | None:
        """Return a windowed copy of ``route`` if its target is active, else ``None``."""
        if not route.enabled:
            return None
        try:
            owner_kind, owner, _, _ = self._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
                post_master_fx=post_master_fx,
            )
        except ValueError:
            return None
        if owner_kind == "track" and owner not in needed_tracks:
            return None
        if owner_kind == "bus" and owner not in needed_buses:
            return None
        if owner_kind == "vca" and owner not in self.vca_groups:
            return None

        new_sample_range: tuple[int, int] | None = None
        if route.sample_range is not None:
            s0 = max(
                0,
                min(
                    window_total_samples,
                    int(route.sample_range[0]) - render_start_sample,
                ),
            )
            s1 = max(
                0,
                min(
                    window_total_samples,
                    int(route.sample_range[1]) - render_start_sample,
                ),
            )
            new_sample_range = (s0, s1)

        def _slice_trigger(trig: Any) -> Any:
            if isinstance(trig, AudioBuffer):
                s0 = max(0, min(trig.num_samples, render_start_sample))
                s1 = max(s0, min(trig.num_samples, req_end_sample))
                return AudioBuffer(trig.data[:, s0:s1].copy()).pad_or_trim(
                    window_total_samples
                )
            if isinstance(trig, np.ndarray):
                arr = np.asarray(trig)
                if arr.ndim == 0 or arr.shape[-1] == 0:
                    return arr.copy()
                n_trig = int(arr.shape[-1])
                s0 = max(0, min(n_trig, render_start_sample))
                s1 = max(s0, min(n_trig, req_end_sample))
                sliced = arr[..., s0:s1].copy()
                if sliced.shape[-1] < window_total_samples:
                    pad_widths = [(0, 0)] * (sliced.ndim - 1) + [
                        (0, window_total_samples - sliced.shape[-1])
                    ]
                    sliced = np.pad(sliced, pad_widths)
                return sliced
            return trig

        src = route.source
        if isinstance(src, EnvelopeFollower):
            return replace(
                route,
                trigger=_slice_trigger(route.trigger),
                sample_range=new_sample_range,
            )

        if _is_dynamic_modulator(src):
            return replace(
                route,
                trigger=_slice_trigger(route.trigger),
                sample_range=new_sample_range,
            )

        if isinstance(src, (int, float, np.integer, np.floating)):
            return replace(route, sample_range=new_sample_range)

        # Check if source references a registered Session modulator (by object or name).
        reg_mod_name: str | None = None
        if isinstance(src, str) and src in self.modulators:
            reg_mod_name = src
        else:
            for mname, mobj in self.modulators.items():
                if src is mobj:
                    reg_mod_name = mname
                    break

        if reg_mod_name is not None:
            if dynamic_mod_names is not None and reg_mod_name in dynamic_mod_names:
                return replace(
                    route,
                    trigger=_slice_trigger(route.trigger),
                    sample_range=new_sample_range,
                )
            if pre_eval_mod_curves is not None and reg_mod_name in pre_eval_mod_curves:
                src_obj = self.modulators[reg_mod_name]
                effective_mode = route.mode
                if effective_mode is None:
                    effective_mode = (
                        "replace"
                        if isinstance(src_obj, (AutomationLane, MacroKnob))
                        else "add"
                    )
                return replace(
                    route,
                    source=pre_eval_mod_curves[reg_mod_name].copy(),
                    mode=effective_mode,
                    sample_range=new_sample_range,
                )

        # Preserve exact phase/values across the active window by evaluating on tl_orig
        # and slicing [render_start_sample : req_end_sample]. Resolve mode before replacing
        # an AutomationLane with a numpy array so default "replace" semantics are preserved.
        effective_mode = route.mode
        if effective_mode is None:
            effective_mode = (
                "replace" if isinstance(src, (AutomationLane, MacroKnob)) else "add"
            )
        if isinstance(src, np.ndarray):
            arr = np.asarray(src, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                win_arr = np.zeros(window_total_samples, dtype=np.float32)
            else:
                if arr.size < req_end_sample:
                    arr = np.pad(arr, (0, req_end_sample - arr.size), mode="edge")
                win_arr = arr[render_start_sample:req_end_sample].copy()
            return replace(
                route,
                source=win_arr,
                mode=effective_mode,
                sample_range=new_sample_range,
            )

        ctrl = evaluate_modulator(
            src,
            tl_orig,
            req_end_sample,
            trigger=None,
            target=route.target,
        )
        ctrl_arr = np.asarray(ctrl, dtype=np.float32).reshape(-1)
        if ctrl_arr.size < req_end_sample:
            ctrl_arr = np.pad(ctrl_arr, (0, req_end_sample - ctrl_arr.size))
        win_arr = ctrl_arr[render_start_sample:req_end_sample].copy()
        return replace(
            route,
            source=win_arr,
            mode=effective_mode,
            sample_range=new_sample_range,
        )

    def _pre_evaluate_static_modulators(
        self,
        *,
        tl_orig: Timeline,
        render_start_sample: int,
        req_end_sample: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        post_master_fx: FXChain | None = None,
    ) -> tuple[dict[str, np.ndarray], set[str]]:
        """Pre-evaluate timeline-only registered modulators on ``tl_orig`` and slice to the window.

        Returns ``(pre_eval_mod_curves, dynamic_mod_names)`` where dynamic modulators
        (``EnvelopeFollower``, ``ADSRModulator``, ``MacroKnob``, and any downstream
        modulators driven by them) are deferred to live evaluation in ``win_session``.
        """
        if not self.modulators:
            return {}, set()

        mod_id_to_name = {id(m): nm for nm, m in self.modulators.items()}

        def _mod_name(ref: Any) -> str | None:
            if isinstance(ref, str) and ref in self.modulators:
                return ref
            return mod_id_to_name.get(id(ref))

        dynamic_mods: set[str] = {
            nm for nm, m in self.modulators.items() if _is_dynamic_modulator(m)
        }

        all_mod_routes: list[ModulatorRoute] = []
        raw_sources: list[tuple[str | None, str | None, ModulationRoute]] = [
            (None, None, r) for r in self.modulations
        ]
        for tname in needed_tracks:
            for r in self.tracks[tname].modulations:
                raw_sources.append(("track", tname, r))
        for bname in needed_buses:
            for r in self.buses[bname].modulations:
                raw_sources.append(("bus", bname, r))

        for ctx_kind, ctx_owner, route in raw_sources:
            if not route.enabled or route.source is None:
                continue
            try:
                okind, owner, _, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                    post_master_fx=post_master_fx,
                )
            except ValueError:
                continue
            if okind != "mod":
                continue
            all_mod_routes.append(
                ModulatorRoute(
                    source=route.source,
                    target=owner,
                    param=str(extra),
                    depth=float(route.depth),
                    base=route.base,
                    mode=route.mode,
                    enabled=route.enabled,
                    min_value=route.min_value,
                    max_value=route.max_value,
                    target_key=route.target,
                )
            )
            if _is_dynamic_modulator(route.source):
                dynamic_mods.add(owner)

        # Propagate dynamic status downstream through mod-to-mod routes.
        changed = True
        while changed:
            changed = False
            for mr in all_mod_routes:
                src_name = _mod_name(mr.source)
                if src_name in dynamic_mods and mr.target not in dynamic_mods:
                    dynamic_mods.add(mr.target)
                    changed = True

        static_registry = {
            nm: m for nm, m in self.modulators.items() if nm not in dynamic_mods
        }
        if not static_registry:
            return {}, dynamic_mods

        static_routes = [mr for mr in all_mod_routes if mr.target in static_registry]
        full_curves = evaluate_modulation_graph(
            static_registry,
            static_routes,
            tl_orig,
            req_end_sample,
        )
        sliced_curves: dict[str, np.ndarray] = {}
        for nm, arr in full_curves.items():
            ctrl_arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            if ctrl_arr.size < req_end_sample:
                ctrl_arr = np.pad(ctrl_arr, (0, req_end_sample - ctrl_arr.size))
            sliced_curves[nm] = ctrl_arr[render_start_sample:req_end_sample].copy()
        return sliced_curves, dynamic_mods
