"""Session mixin: _SessionModRoutesMixin."""

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.assembly._session_models import (
    ModulationRoute,
    SidechainRoute,
)
from vibewhl.assembly._session_targets import _has_universal_target_prefix
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.modulation import MacroKnob, MacroRouteDisabledError
from vibewhl.core.playlist import (
    AutomationClip,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionModRoutesMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def add_modulator(self, name: str, modulator: Any) -> Any:
        """Register a named modulator on the Session for nested modulation routing."""
        self.modulators[str(name)] = modulator
        return modulator

    def _ensure_modulator_name(self, modulator: Any) -> str:
        for existing_name, existing_mod in self.modulators.items():
            if existing_mod is modulator:
                return existing_name
        base = getattr(modulator, "name", None) or type(modulator).__name__.lower()
        cand = str(base)
        suffix = 1
        while cand in self.modulators:
            cand = f"{base}_{suffix}"
            suffix += 1
        self.modulators[cand] = modulator
        return cand

    def add_modulation(
        self,
        target: str | Any | None = None,
        param_or_source: Any = None,
        source_arg: Any = None,
        *,
        param: str | None = None,
        source: Any = None,
        track: str | None = None,
        bus: str | None = None,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        trigger: Any = None,
        trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None,
    ) -> ModulationRoute:
        """Attach an AutomationLane/Modulator to any Track, Bus, Send, Modulator, or FX stage parameter.

        Supported forms::

            session.add_modulation("bass.pan", LFO("sine", rate_hz=0.5), depth=0.4)
            session.add_modulation("bass", "fx:0.feedback", lfo, depth=0.3)
            session.add_modulation("bass", "send:hall", source=lane)
            session.add_modulation(track="bass", param="send:hall", source=lane)
            session.add_modulation(lfo, "depth", macro, mode="replace")
        """
        owner_kind: str | None = None
        owner_name: str | None = None
        if track is not None and bus is not None:
            raise TypeValidationError(
                "add_modulation() accepts at most one of 'track=' or 'bus=', not both"
            )
        if track is not None:
            owner_kind, owner_name = "track", str(track)
        elif bus is not None:
            owner_kind, owner_name = "bus", str(bus)

        # Object-targeted nested modulation form: (target_modulator, param_str, source)
        if (
            target is not None
            and not isinstance(target, str)
            and hasattr(target, "evaluate")
            and (source_arg is not None or source is not None)
        ):
            mod_name = self._ensure_modulator_name(target)
            if isinstance(param_or_source, str):
                if param is not None:
                    raise TypeValidationError(
                        "add_modulation() received multiple values for 'param'"
                    )
                param = param_or_source
                param_or_source = None
                if source_arg is not None:
                    if source is not None:
                        raise TypeValidationError(
                            "add_modulation() received multiple values for 'source'"
                        )
                    source = source_arg
                    source_arg = None
            if param is None:
                raise ParameterValidationError(
                    "add_modulation() targeting a modulator object requires param="
                )
            target = f"mod:{mod_name}.{param}"
            param = None
        elif target is not None and not isinstance(target, str):
            raise TypeValidationError(
                f"add_modulation() expected 'target' to be a str, got {type(target).__name__}. "
                "Use add_modulation(target, source) or add_modulation(target, param, source)."
            )

        if param_or_source is not None:
            if isinstance(param_or_source, str):
                if param is not None:
                    raise TypeValidationError(
                        "add_modulation() received multiple values for 'param' "
                        "(both positional and keyword 'param=')"
                    )
                param = param_or_source
                if source_arg is not None:
                    if source is not None:
                        raise TypeValidationError(
                            "add_modulation() received multiple values for 'source' "
                            "(both positional and keyword 'source=')"
                        )
                    source = source_arg
            else:
                if source_arg is not None:
                    raise TypeValidationError(
                        "add_modulation() expected a parameter name (str) as the second argument "
                        "when three positional arguments are given; use add_modulation(target, param, source)"
                    )
                if source is not None:
                    raise TypeValidationError(
                        "add_modulation() received multiple values for 'source' "
                        "(both positional and keyword 'source=')"
                    )
                source = param_or_source
        elif source_arg is not None:
            if source is not None:
                raise TypeValidationError(
                    "add_modulation() received multiple values for 'source' "
                    "(both positional and keyword 'source=')"
                )
            source = source_arg

        if source is None:
            raise ParameterValidationError(
                "add_modulation() requires a source (Modulator or AutomationLane)"
            )
        if isinstance(source, str):
            raise TypeValidationError(
                "add_modulation() expected a Modulator or AutomationLane for 'source', got str"
            )
        if mode is not None and mode not in ("add", "replace", "multiply"):
            raise ParameterValidationError(
                f"Unknown modulation mode '{mode}'. Valid: add, replace, multiply"
            )
        if trigger_tap is not None and trigger_tap not in ("pre_fx", "post_fx", "bus"):
            raise ParameterValidationError(
                f"Unknown trigger_tap '{trigger_tap}'. Valid: pre_fx, post_fx, bus"
            )

        owner_prefix = (
            f"bus:{owner_name}"
            if owner_kind == "bus" and owner_name is not None
            else owner_name
        )
        if target is None:
            if owner_prefix is not None:
                target = f"{owner_prefix}.{param or 'gain_db'}"
            elif param is not None:
                raise ParameterValidationError(
                    "add_modulation() needs a target/owner when param is given"
                )
            else:
                raise ParameterValidationError("add_modulation() requires target")
        else:
            target = str(target)
            if owner_kind is not None and owner_prefix is not None:
                # With explicit track=/bus=, attach either a relative param or
                # an already-qualified target belonging to another owner.
                prefixed = _has_universal_target_prefix(target)
                named = any(
                    target.startswith((nm + ".", nm + ":"))
                    for nm in (*self.tracks.keys(), *self.buses.keys())
                )
                if param is not None:
                    target = f"{owner_prefix}.{param}"
                elif not prefixed and not named:
                    target = f"{owner_prefix}.{target}"
            elif param is not None:
                target = f"{target}.{param}"

        # Validate the universal target immediately for clear early feedback.
        self._resolve_target(target)
        if isinstance(source, MacroKnob) and source.routes:
            try:
                source._find_route(target)
            except MacroRouteDisabledError:
                pass
            except KeyError as exc:
                defined = ", ".join(r.target for r in source.routes)
                raise ParameterValidationError(
                    f"MacroKnob '{source.name}' has no route matching target '{target}'. "
                    f"Defined routes: [{defined}]"
                ) from exc
        route = ModulationRoute(
            target=target,
            source=source,
            depth=float(depth),
            base=None if base is None else float(base),
            mode=mode,
            enabled=bool(enabled),
            min_value=min_value,
            max_value=max_value,
            trigger=trigger,
            trigger_tap=trigger_tap,
        )
        self.modulations.append(route)
        return route

    def add_macro(
        self,
        macro: Any,
        *,
        enabled: bool = True,
        track: str | None = None,
        bus: str | None = None,
    ) -> list[ModulationRoute]:
        """Attach every enabled route of a :class:`MacroKnob` as a session modulation."""
        routes = getattr(macro, "routes", None)
        if routes is None:
            raise TypeValidationError(
                f"add_macro() expects a MacroKnob-like object with routes, got {type(macro).__name__}"
            )
        added: list[ModulationRoute] = []
        for macro_route in routes:
            if not getattr(macro_route, "enabled", True):
                continue
            target = str(macro_route.target)
            if track is not None or bus is not None:
                owner = str(track if track is not None else bus)
                owner_prefix = "track" if track is not None else "bus"
                prefixed = _has_universal_target_prefix(target)
                named = any(
                    target.startswith((nm + ".", nm + ":"))
                    for nm in (*self.tracks.keys(), *self.buses.keys())
                )
                if not prefixed and not named:
                    target = f"{owner_prefix}:{owner}.{target}"
            added.append(
                self.add_modulation(
                    target=target,
                    source=macro,
                    depth=1.0,
                    mode="replace",
                    enabled=enabled,
                )
            )
        return added

    def add_automation(
        self,
        target: str | None = None,
        param_or_lane: str | AutomationLane | None = None,
        lane_arg: AutomationLane | None = None,
        *,
        param: str | None = None,
        lane: AutomationLane | None = None,
        source: AutomationLane | None = None,
        track: str | None = None,
        bus: str | None = None,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        trigger: Any = None,
    ) -> ModulationRoute:
        """Attach an :class:`AutomationLane` to any universal target."""
        if target is not None and not isinstance(target, str):
            raise TypeValidationError(
                f"add_automation() expected 'target' to be a str, got {type(target).__name__}. "
                "Use add_automation(target, lane) or add_automation(target, param, lane)."
            )
        if lane is not None and source is not None:
            raise TypeValidationError(
                "add_automation() received both 'lane=' and 'source='; pass only 'lane='"
            )
        kw_lane: Any = lane if lane is not None else source

        resolved_lane: Any = None
        if param_or_lane is not None:
            if isinstance(param_or_lane, str):
                if param is not None:
                    raise TypeValidationError(
                        "add_automation() received multiple values for 'param' "
                        "(both positional and keyword 'param=')"
                    )
                param = param_or_lane
                if lane_arg is not None:
                    if kw_lane is not None:
                        raise TypeValidationError(
                            "add_automation() received multiple values for 'lane' "
                            "(both positional and keyword)"
                        )
                    resolved_lane = lane_arg
                else:
                    resolved_lane = kw_lane
            else:
                if lane_arg is not None:
                    raise TypeValidationError(
                        "add_automation() expected a parameter name (str) as the second argument "
                        "when three positional arguments are given; use add_automation(target, param, lane)"
                    )
                if kw_lane is not None:
                    raise TypeValidationError(
                        "add_automation() received multiple values for 'lane' "
                        "(both positional and keyword)"
                    )
                resolved_lane = param_or_lane
        elif lane_arg is not None:
            if kw_lane is not None:
                raise TypeValidationError(
                    "add_automation() received multiple values for 'lane' "
                    "(both positional and keyword)"
                )
            resolved_lane = lane_arg
        else:
            resolved_lane = kw_lane

        if resolved_lane is None:
            raise ParameterValidationError(
                "add_automation() requires an AutomationLane"
            )
        if not isinstance(resolved_lane, AutomationLane):
            raise TypeValidationError(
                f"add_automation() expects an AutomationLane, got {type(resolved_lane).__name__}. "
                "Use add_modulation() for modulators such as LFO or EnvelopeFollower."
            )

        return self.add_modulation(
            target=target,
            param=param,
            source=resolved_lane,
            track=track,
            bus=bus,
            depth=depth,
            base=base,
            mode=mode,
            enabled=enabled,
            min_value=min_value,
            max_value=max_value,
            trigger=trigger,
        )

    def add_sidechain(
        self,
        *,
        target: str,
        trigger: str,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
        mode: Literal[
            "fullband", "multiband", "dynamic_eq", "spectral", "vocal_rider"
        ] = "fullband",
        trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None,
        low_hz: float | None = None,
        high_hz: float | None = None,
        max_depth_db: float = 9.0,
        key_hp_hz: float | None = None,
        key_lp_hz: float | None = None,
        freq_hz: float = 3200.0,
        q: float = 1.4,
        max_cut_db: float = 5.0,
        target_db: float = -18.0,
        sensitivity: float = 0.7,
        max_boost_db: float = 6.0,
        speed_ms: float = 80.0,
        silence_threshold_db: float = -50.0,
    ) -> SidechainRoute:
        route = SidechainRoute(
            target=target,
            trigger=trigger,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            mode=mode,
            trigger_tap=trigger_tap,
            low_hz=low_hz,
            high_hz=high_hz,
            max_depth_db=max_depth_db,
            key_hp_hz=key_hp_hz,
            key_lp_hz=key_lp_hz,
            freq_hz=freq_hz,
            q=q,
            max_cut_db=max_cut_db,
            target_db=target_db,
            sensitivity=sensitivity,
            max_boost_db=max_boost_db,
            speed_ms=speed_ms,
            silence_threshold_db=silence_threshold_db,
        )
        self.sidechains.append(route)
        return route

    def remove_modulation(
        self, modulation: ModulationRoute | int | str
    ) -> ModulationRoute | list[ModulationRoute]:
        """Remove a modulation by ModulationRoute object, integer index, or target string."""
        if isinstance(modulation, ModulationRoute):
            for i, r in enumerate(self.modulations):
                if r is modulation:
                    return self.modulations.pop(i)
            for track in self.tracks.values():
                for i, r in enumerate(track.modulations):
                    if r is modulation:
                        return track.modulations.pop(i)
            for bus in self.buses.values():
                for i, r in enumerate(bus.modulations):
                    if r is modulation:
                        return bus.modulations.pop(i)
            raise ParameterValidationError("ModulationRoute not found in Session")
        if isinstance(modulation, int) and not isinstance(modulation, bool):
            return self.modulations.pop(modulation)
        if isinstance(modulation, str):
            target_str = modulation.strip()
            try:
                resolved_target = self._resolve_target(target_str)
            except ValueError:
                resolved_target = None

            def _filter_routes(
                routes: list[ModulationRoute],
                ctx_kind: str | None = None,
                ctx_owner: str | None = None,
            ) -> tuple[list[ModulationRoute], list[ModulationRoute]]:
                rem: list[ModulationRoute] = []
                keep: list[ModulationRoute] = []
                for r in routes:
                    matched = r.target.strip() == target_str
                    if not matched and resolved_target is not None:
                        try:
                            matched = (
                                self._resolve_target(
                                    r.target,
                                    default_owner_kind=ctx_kind,
                                    default_owner=ctx_owner,
                                )
                                == resolved_target
                            )
                        except ValueError:
                            matched = False
                    if matched:
                        rem.append(r)
                    else:
                        keep.append(r)
                return rem, keep

            removed: list[ModulationRoute] = []
            rem_s, keep_s = _filter_routes(self.modulations)
            removed.extend(rem_s)
            self.modulations = keep_s
            for tname, track in self.tracks.items():
                rem_t, keep_t = _filter_routes(
                    track.modulations, ctx_kind="track", ctx_owner=tname
                )
                if rem_t:
                    removed.extend(rem_t)
                    track.modulations = keep_t
            for bname, bus in self.buses.items():
                rem_b, keep_b = _filter_routes(
                    bus.modulations, ctx_kind="bus", ctx_owner=bname
                )
                if rem_b:
                    removed.extend(rem_b)
                    bus.modulations = keep_b
            if not removed:
                raise LookupValidationError(
                    f"No modulation found for target '{modulation}'"
                )
            return removed
        raise TypeValidationError(
            f"remove_modulation() expected ModulationRoute, int, or str; got {type(modulation).__name__}"
        )

    def remove_sidechain(
        self,
        sidechain: SidechainRoute | int | None = None,
        *,
        target: str | None = None,
        trigger: str | None = None,
    ) -> SidechainRoute | list[SidechainRoute]:
        """Remove a sidechain by SidechainRoute object, index, or target/trigger filter."""
        if sidechain is not None:
            if isinstance(sidechain, SidechainRoute):
                for i, sc in enumerate(self.sidechains):
                    if sc is sidechain:
                        return self.sidechains.pop(i)
                for i, sc in enumerate(self.sidechains):
                    if sc == sidechain:
                        return self.sidechains.pop(i)
                raise ParameterValidationError("SidechainRoute not found in Session")
            if isinstance(sidechain, int) and not isinstance(sidechain, bool):
                return self.sidechains.pop(sidechain)
            raise TypeValidationError(
                f"remove_sidechain() expected SidechainRoute or int; got {type(sidechain).__name__}"
            )
        if target is None and trigger is None:
            raise ParameterValidationError(
                "remove_sidechain() requires a SidechainRoute, index, or target=/trigger= filter"
            )
        removed: list[SidechainRoute] = []
        kept: list[SidechainRoute] = []
        for sc in self.sidechains:
            if (target is None or sc.target == target) and (
                trigger is None or sc.trigger == trigger
            ):
                removed.append(sc)
            else:
                kept.append(sc)
        if not removed:
            raise LookupValidationError(
                f"No sidechain found matching target={target!r}, trigger={trigger!r}"
            )
        self.sidechains = kept
        return removed

    def _routes_matching(
        self,
        routes: Sequence[ModulationRoute],
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
        trigger_name: str | None = None,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
    ) -> set[int]:
        """Return object ids of routes matching the given owner, send destination, or trigger."""
        matched: set[int] = set()
        for r in routes:
            if (
                trigger_name is not None
                and isinstance(r.trigger, str)
                and r.trigger == trigger_name
            ):
                matched.add(id(r))
                continue
            try:
                okind, own, cat, extra = self._resolve_target(
                    r.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                )
            except ValueError:
                continue
            if (
                owner_kind is not None
                and owner is not None
                and okind == owner_kind
                and own == owner
            ):
                matched.add(id(r))
                continue
            if send_target is not None and cat == "send" and str(extra) == send_target:
                matched.add(id(r))
        return matched

    def _automation_clips_matching(
        self,
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
    ) -> dict[str, set[int]]:
        """Return `{track_name: {id(clip), ...}}` for AutomationClips resolving to owner/send."""
        matched: dict[str, set[int]] = {}
        for tname, clips in self.playlist.clips_by_track.items():
            for c in clips:
                if not isinstance(c, AutomationClip):
                    continue
                target_raw = c.target.strip()
                if not target_raw:
                    continue
                try:
                    okind, own, cat, extra = self._resolve_target(
                        target_raw,
                        default_owner_kind="track",
                        default_owner=tname,
                    )
                except ValueError:
                    continue
                hit = False
                if (
                    owner_kind is not None
                    and owner is not None
                    and okind == owner_kind
                    and own == owner
                ):
                    hit = True
                if (
                    send_target is not None
                    and cat == "send"
                    and str(extra) == send_target
                ):
                    hit = True
                if hit:
                    matched.setdefault(tname, set()).add(id(c))
        return matched

    def _prune_invalid_modulations(self) -> None:
        """Drop any modulation routes whose targets no longer resolve."""

        def _is_valid(
            route: ModulationRoute,
            ctx_kind: str | None = None,
            ctx_owner: str | None = None,
        ) -> bool:
            try:
                self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                )
                return True
            except ValueError:
                return False

        self.modulations = [r for r in self.modulations if _is_valid(r)]
        for track in self.tracks.values():
            track.modulations = [
                r for r in track.modulations if _is_valid(r, "track", track.name)
            ]
        for bus in self.buses.values():
            bus.modulations = [
                r for r in bus.modulations if _is_valid(r, "bus", bus.name)
            ]

    @staticmethod
    def _rewrite_owner_target(
        raw_target: str, old_name: str, new_name: str, *, owner_kind: str
    ) -> str:
        raw = str(raw_target).strip()
        prefix = ""
        body = raw
        m = re.match(r"^(track|bus|aux):", raw, flags=re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            tag_kind = "bus" if tag in ("bus", "aux") else "track"
            if tag_kind != owner_kind:
                return raw_target
            prefix = raw[: m.end()]
            body = raw[m.end() :]
        if body == old_name:
            return f"{prefix}{new_name}"
        if body.startswith((old_name + ".", old_name + ":")):
            return f"{prefix}{new_name}{body[len(old_name) :]}"
        return raw_target

    @staticmethod
    def _rewrite_send_target(raw_target: str, old_name: str, new_name: str) -> str:
        pattern = re.compile(
            r"((?:^|[.:])(?:send|sends)[.:])" + re.escape(old_name) + r"$",
            flags=re.IGNORECASE,
        )
        return pattern.sub(lambda m: f"{m.group(1)}{new_name}", str(raw_target).strip())
