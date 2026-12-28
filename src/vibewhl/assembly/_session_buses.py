"""Session mixin: _SessionBusesMixin."""

import copy
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import (
    Bus,
    MixLinkGroup,
    ModulationRoute,
    SendsSpec,
    VCAGroup,
    _remove_send_target,
    _rename_send_target,
    _snapshot_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.buffer import PanLaw, PanMode
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.core.playlist import (
    AutomationClip,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionBusesMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def add_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        pan_mode: PanMode = "balance",
        pan_law: PanLaw | None = None,
        pan_l: float = -1.0,
        pan_r: float = 1.0,
        width: float = 1.0,
        phase_invert: bool = False,
        delay_ms: float = 0.0,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        mute_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        solo_safe: bool = False,
        overwrite: bool = False,
        isolate: bool = True,
    ) -> Bus:
        """Create a submix Bus that sums any Track with `bus=name`.

        ``output_bus`` routes this bus into another Bus (forming a DAG) or to
        ``"master"``/``None`` for the master mix.
        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ParameterValidationError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_bus() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ParameterValidationError(
                    "add_bus() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        if isolate:
            if fx is not None:
                fx = fx.clone() if hasattr(fx, "clone") else copy.deepcopy(fx)
            if volume_automation is not None:
                volume_automation = copy.deepcopy(volume_automation)
            if pan_automation is not None:
                pan_automation = copy.deepcopy(pan_automation)
            if width_automation is not None:
                width_automation = copy.deepcopy(width_automation)
            if mute_automation is not None:
                mute_automation = copy.deepcopy(mute_automation)
        bus = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            pan_mode=pan_mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
            width=width,
            phase_invert=phase_invert,
            delay_ms=delay_ms,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            mute_automation=mute_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=False,
            mute=mute,
            solo=solo,
            solo_safe=solo_safe,
        )
        self.buses[name] = bus
        if existed:
            self._prune_invalid_modulations()
        return bus

    def add_aux(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        pan_mode: PanMode = "balance",
        pan_law: PanLaw | None = None,
        pan_l: float = -1.0,
        pan_r: float = 1.0,
        width: float = 1.0,
        phase_invert: bool = False,
        delay_ms: float = 0.0,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        mute_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        solo_safe: bool = False,
        overwrite: bool = False,
        isolate: bool = True,
    ) -> Bus:
        """Create a shared Send/Return Aux Bus (e.g., Concert Hall Reverb, Ping-Pong Delay).

        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ParameterValidationError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_aux() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ParameterValidationError(
                    "add_aux() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        if isolate:
            if fx is not None:
                fx = fx.clone() if hasattr(fx, "clone") else copy.deepcopy(fx)
            if volume_automation is not None:
                volume_automation = copy.deepcopy(volume_automation)
            if pan_automation is not None:
                pan_automation = copy.deepcopy(pan_automation)
            if width_automation is not None:
                width_automation = copy.deepcopy(width_automation)
            if mute_automation is not None:
                mute_automation = copy.deepcopy(mute_automation)
        aux = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            pan_mode=pan_mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
            width=width,
            phase_invert=phase_invert,
            delay_ms=delay_ms,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            mute_automation=mute_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=True,
            mute=mute,
            solo=solo,
            solo_safe=solo_safe,
        )
        self.buses[name] = aux
        if existed:
            for track in self.tracks.values():
                if track.bus == name:
                    track.bus = "master"
            self._prune_invalid_modulations()
        return aux

    def replace_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        delay_ms: float = 0.0,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        mute_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        is_aux: bool | None = None,
    ) -> Bus:
        """Replace an existing Bus/Aux in place and prune stale modulation targets."""
        if name not in self.buses:
            raise LookupValidationError(f"Unknown bus '{name}'")
        resolved_aux = self.buses[name].is_aux if is_aux is None else bool(is_aux)
        fn = self.add_aux if resolved_aux else self.add_bus
        return fn(
            name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            gain_db=gain_db,
            pan=pan,
            width=width,
            delay_ms=delay_ms,
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            mute_automation=mute_automation,
            output_bus=output_bus,
            modulations=modulations,
            mute=mute,
            overwrite=True,
        )

    def remove_bus(self, name: str) -> Bus:
        """Remove a Bus/Aux and cascade cleanup across tracks, buses, sends, modulations, automation clips, and sidechains."""
        if name not in self.buses:
            raise LookupValidationError(f"Unknown bus '{name}'")
        drop_session = self._routes_matching(
            self.modulations, owner_kind="bus", owner=name, send_target=name
        )
        drop_per_track = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="bus",
                owner=name,
                send_target=name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        drop_per_bus = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="bus",
                owner=name,
                send_target=name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
            if bname != name
        }
        drop_auto_clips = self._automation_clips_matching(
            owner_kind="bus", owner=name, send_target=name
        )

        removed = self.buses.pop(name)
        for track in self.tracks.values():
            if track.bus == name:
                track.bus = "master"
            track.sends = _remove_send_target(track.sends, name)
        for other in self.buses.values():
            if other.output_bus == name:
                other.output_bus = None
            other.sends = _remove_send_target(other.sends, name)
        for vca in self.vca_groups.values():
            vca.members = [m for m in vca.members if m not in (name, f"bus:{name}")]
        for lg in self.link_groups.values():
            lg.members = [m for m in lg.members if m not in (name, f"bus:{name}")]
        for fld in self.folders.values():
            if fld.bus == name:
                fld.bus = None
                if fld.kind == "summing":
                    fld.kind = "organizational"

        if drop_auto_clips:
            for tname, clip_ids in drop_auto_clips.items():
                if tname in self.playlist.clips_by_track:
                    self.playlist.clips_by_track[tname] = [
                        c
                        for c in self.playlist.clips_by_track[tname]
                        if id(c) not in clip_ids
                    ]

        if drop_session:
            self.modulations = [
                r for r in self.modulations if id(r) not in drop_session
            ]
        for tname, drop_ids in drop_per_track.items():
            if drop_ids:
                self.tracks[tname].modulations = [
                    r for r in self.tracks[tname].modulations if id(r) not in drop_ids
                ]
        for bname, drop_ids in drop_per_bus.items():
            if drop_ids:
                self.buses[bname].modulations = [
                    r for r in self.buses[bname].modulations if id(r) not in drop_ids
                ]
        if name not in self.tracks:
            self.sidechains = [
                sc for sc in self.sidechains if sc.target != name and sc.trigger != name
            ]
        from vibewhl.assembly._session_pdc import rewrite_session_fx_sidechain_keys

        rewrite_session_fx_sidechain_keys(self, name, None, kind="bus")
        return removed

    def rename_bus(self, old_name: str, new_name: str) -> Bus:
        """Rename a Bus/Aux and cascade across track.bus, sends, output_bus, modulations, automation clips, and sidechains."""
        if old_name not in self.buses:
            raise LookupValidationError(f"Unknown bus '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ParameterValidationError("Bus name cannot be empty")
        if new_name == old_name:
            return self.buses[old_name]
        if new_name in self.buses:
            raise ParameterValidationError(f"Bus '{new_name}' already exists")

        session_owner_hits = self._routes_matching(
            self.modulations, owner_kind="bus", owner=old_name
        )
        session_send_hits = self._routes_matching(
            self.modulations, send_target=old_name
        )
        track_owner_hits = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="bus",
                owner=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        track_send_hits = {
            tname: self._routes_matching(
                t.modulations,
                send_target=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        bus_owner_hits = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="bus",
                owner=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        bus_send_hits = {
            bname: self._routes_matching(
                b.modulations,
                send_target=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        clip_owner_hits = self._automation_clips_matching(
            owner_kind="bus", owner=old_name
        )
        clip_send_hits = self._automation_clips_matching(send_target=old_name)

        bus = self.buses[old_name]
        rebuilt: dict[str, Bus] = {}
        for k, v in self.buses.items():
            rebuilt[new_name if k == old_name else k] = v
        self.buses = rebuilt
        bus.name = new_name

        for track in self.tracks.values():
            if track.bus == old_name:
                track.bus = new_name
            track.sends = _rename_send_target(track.sends, old_name, new_name)
        for other in self.buses.values():
            if other.output_bus == old_name:
                other.output_bus = new_name
            other.sends = _rename_send_target(other.sends, old_name, new_name)
        for vca in self.vca_groups.values():
            vca.members = [
                (
                    new_name
                    if m == old_name
                    else (f"bus:{new_name}" if m == f"bus:{old_name}" else m)
                )
                for m in vca.members
            ]
        for lg in self.link_groups.values():
            lg.members = [
                (
                    new_name
                    if m == old_name
                    else (f"bus:{new_name}" if m == f"bus:{old_name}" else m)
                )
                for m in lg.members
            ]
        for fld in self.folders.values():
            if fld.bus == old_name:
                fld.bus = new_name

        def _rewrite_bus_routes(
            routes: list[ModulationRoute], owner_hits: set[int], send_hits: set[int]
        ) -> None:
            for r in routes:
                if id(r) in owner_hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="bus"
                    )
                if id(r) in send_hits:
                    r.target = self._rewrite_send_target(r.target, old_name, new_name)

        _rewrite_bus_routes(self.modulations, session_owner_hits, session_send_hits)
        for tname in self.tracks:
            _rewrite_bus_routes(
                self.tracks[tname].modulations,
                track_owner_hits[tname],
                track_send_hits[tname],
            )
        for bname in list(bus_owner_hits):
            eff_name = new_name if bname == old_name else bname
            _rewrite_bus_routes(
                self.buses[eff_name].modulations,
                bus_owner_hits[bname],
                bus_send_hits[bname],
            )
        for tname, clips in self.playlist.clips_by_track.items():
            owner_ids = clip_owner_hits.get(tname, set())
            send_ids = clip_send_hits.get(tname, set())
            if not owner_ids and not send_ids:
                continue
            for c in clips:
                if isinstance(c, AutomationClip):
                    if id(c) in owner_ids:
                        c.target = self._rewrite_owner_target(
                            c.target, old_name, new_name, owner_kind="bus"
                        )
                    if id(c) in send_ids:
                        c.target = self._rewrite_send_target(
                            c.target, old_name, new_name
                        )
        if old_name not in self.tracks:
            for sc in self.sidechains:
                if sc.target == old_name:
                    sc.target = new_name
                if sc.trigger == old_name:
                    sc.trigger = new_name
        from vibewhl.assembly._session_pdc import rewrite_session_fx_sidechain_keys

        rewrite_session_fx_sidechain_keys(self, old_name, new_name, kind="bus")
        return bus

    def _validate_vca_member(self, member: str) -> str:
        raw = str(member).strip()
        if not raw:
            raise ParameterValidationError("VCA member name cannot be empty")
        if raw.startswith("track:"):
            tname = raw[6:].strip()
            if tname not in self.tracks:
                raise LookupValidationError(f"Unknown track '{tname}' for VCA group")
            return f"track:{tname}"
        if raw.startswith("bus:"):
            bname = raw[4:].strip()
            if bname not in self.buses:
                raise LookupValidationError(f"Unknown bus '{bname}' for VCA group")
            return f"bus:{bname}"
        if raw not in self.tracks and raw not in self.buses:
            raise LookupValidationError(
                f"Unknown track or bus '{raw}' for VCA group; add it first."
            )
        return raw

    def add_vca_group(
        self,
        name: str,
        members: Sequence[str] = (),
        *,
        fader_db: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        volume_automation: AutomationLane | None = None,
        overwrite: bool = False,
    ) -> VCAGroup:
        """Register a :class:`VCAGroup` linking member Track/Bus faders."""
        vca_name = str(name).strip()
        if not vca_name:
            raise ParameterValidationError("VCA group name cannot be empty")
        if vca_name in self.vca_groups and not overwrite:
            raise ParameterValidationError(
                f"VCA group '{vca_name}' already exists; pass overwrite=True to replace."
            )
        validated = [self._validate_vca_member(m) for m in members]
        group = VCAGroup(
            name=vca_name,
            members=validated,
            fader_db=fader_db,
            mute=mute,
            solo=solo,
            volume_automation=volume_automation,
        )
        self.vca_groups[vca_name] = group
        return group

    def assign_vca(
        self,
        vca_name: str,
        *members: str | Sequence[str],
    ) -> VCAGroup:
        """Assign one or more Track/Bus names to an existing :class:`VCAGroup`."""
        if vca_name not in self.vca_groups:
            raise LookupValidationError(f"Unknown VCA group '{vca_name}'")
        group = self.vca_groups[vca_name]
        flat: list[str] = []
        for item in members:
            if isinstance(item, str):
                flat.append(item)
            else:
                flat.extend(str(x) for x in item)
        for m in flat:
            validated = self._validate_vca_member(m)
            if validated not in group.members:
                group.members.append(validated)
        return group

    def _vca_groups_for(self, owner_kind: str, owner: str) -> list[VCAGroup]:
        """Return all VCA groups that include ``(owner_kind, owner)``."""
        if not self.vca_groups:
            return []
        qualified = f"{owner_kind}:{owner}"
        out: list[VCAGroup] = []
        for vca in self.vca_groups.values():
            if qualified in vca.members or owner in vca.members:
                out.append(vca)
        return out

    def add_link_group(
        self,
        name: str,
        members: Sequence[str] = (),
        *,
        link_pan: bool = True,
        link_width: bool = True,
        link_phase: bool = True,
        link_mute: bool = True,
        link_solo: bool = True,
        link_sends: bool = True,
        link_comping: bool = False,
        enabled: bool = True,
        overwrite: bool = False,
    ) -> MixLinkGroup:
        """Register a :class:`MixLinkGroup` linking mixer controls across tracks/buses."""
        grp_name = str(name).strip()
        if not grp_name:
            raise ParameterValidationError("MixLinkGroup name cannot be empty")
        if grp_name in self.link_groups and not overwrite:
            raise ParameterValidationError(
                f"MixLinkGroup '{grp_name}' already exists; pass overwrite=True to replace."
            )
        validated = [self._validate_vca_member(m) for m in members]
        group = MixLinkGroup(
            name=grp_name,
            members=validated,
            link_pan=link_pan,
            link_width=link_width,
            link_phase=link_phase,
            link_mute=link_mute,
            link_solo=link_solo,
            link_sends=link_sends,
            link_comping=link_comping,
            enabled=enabled,
        )
        self.link_groups[grp_name] = group
        return group

    def add_comp_region(
        self,
        track_name: str,
        start_beat: float,
        end_beat: float,
        take_index: int,
        *,
        crossfade_ms: float | None = None,
        gain_db: float = 0.0,
        mute: bool = False,
    ) -> Any:
        """Add a ``CompRegion`` to ``track_name``'s TakeLane and propagate to comp-linked tracks."""
        lane = self.playlist.take_lane_for(track_name)
        if lane is None:
            raise LookupValidationError(
                f"Track '{track_name}' has no TakeLane registered on Session.playlist"
            )
        region = lane.add_comp_region(
            start_beat,
            end_beat,
            take_index,
            crossfade_ms=crossfade_ms,
            gain_db=gain_db,
            mute=mute,
        )
        seen: set[str] = {track_name}
        for grp in self._link_groups_for("track", track_name):
            if not grp.link_comping:
                continue
            for member in grp.members:
                resolved = self._resolve_link_member_obj(member)
                if resolved is None or resolved[0] != "track":
                    continue
                target_track = resolved[1]
                if target_track in seen:
                    continue
                seen.add(target_track)
                target_lane = self.playlist.take_lane_for(target_track)
                if target_lane is not None:
                    target_lane.add_comp_region(
                        start_beat,
                        end_beat,
                        take_index,
                        crossfade_ms=crossfade_ms,
                        gain_db=gain_db,
                        mute=mute,
                    )
        return region

    def sync_link_group_comp(self, group_name: str, source_track: str) -> int:
        """Copy ``source_track``'s comp regions to all track members of ``group_name`` (ignoring buses)."""
        import copy as _copy

        if group_name not in self.link_groups:
            raise LookupValidationError(f"Unknown MixLinkGroup '{group_name}'")
        src_lane = self.playlist.take_lane_for(source_track)
        if src_lane is None:
            raise LookupValidationError(
                f"Source track '{source_track}' has no TakeLane registered on Session.playlist"
            )
        grp = self.link_groups[group_name]
        synced = 0
        seen: set[str] = {source_track}
        for member in grp.members:
            resolved = self._resolve_link_member_obj(member)
            if resolved is None or resolved[0] != "track":
                continue
            target_track = resolved[1]
            if target_track in seen:
                continue
            seen.add(target_track)
            target_lane = self.playlist.take_lane_for(target_track)
            if target_lane is not None:
                target_lane.comp_regions = _copy.deepcopy(src_lane.comp_regions)
                synced += 1
        return synced

    def remove_link_group(self, name: str) -> MixLinkGroup:
        """Remove and return a registered :class:`MixLinkGroup`."""
        if name not in self.link_groups:
            raise LookupValidationError(f"Unknown MixLinkGroup '{name}'")
        return self.link_groups.pop(name)

    def _resolve_link_member_obj(self, member: str) -> tuple[str, str, object] | None:
        raw = str(member).strip()
        if raw.startswith("track:"):
            tn = raw[6:].strip()
            return ("track", tn, self.tracks[tn]) if tn in self.tracks else None
        if raw.startswith("bus:"):
            bn = raw[4:].strip()
            return ("bus", bn, self.buses[bn]) if bn in self.buses else None
        if raw in self.tracks:
            return ("track", raw, self.tracks[raw])
        if raw in self.buses:
            return ("bus", raw, self.buses[raw])
        return None

    def _link_groups_for(self, owner_kind: str, owner: str) -> list[MixLinkGroup]:
        if not self.link_groups:
            return []
        qualified = f"{owner_kind}:{owner}"
        return [
            g
            for g in self.link_groups.values()
            if g.enabled and (qualified in g.members or owner in g.members)
        ]

    def apply_link_group(
        self,
        name: str,
        *,
        pan: float | None = None,
        width: float | None = None,
        phase_invert: bool | None = None,
        mute: bool | None = None,
        solo: bool | None = None,
        sends: SendsSpec = None,
    ) -> MixLinkGroup:
        """Propagate linked mixer parameters to all members of a :class:`MixLinkGroup`."""
        if name not in self.link_groups:
            raise LookupValidationError(f"Unknown MixLinkGroup '{name}'")
        group = self.link_groups[name]
        if not group.enabled:
            return group
        for member in group.members:
            resolved = self._resolve_link_member_obj(member)
            if resolved is None:
                continue
            _, _, obj = resolved
            if pan is not None and group.link_pan:
                obj.pan = float(pan)  # type: ignore[attr-defined]
            if width is not None and group.link_width:
                obj.width = float(width)  # type: ignore[attr-defined]
            if phase_invert is not None and group.link_phase:
                obj.phase_invert = bool(phase_invert)  # type: ignore[attr-defined]
            if mute is not None and group.link_mute:
                obj.mute = bool(mute)  # type: ignore[attr-defined]
            if solo is not None and group.link_solo:
                obj.solo = bool(solo)  # type: ignore[attr-defined]
            if sends is not None and group.link_sends:
                obj.sends = _snapshot_sends(sends)  # type: ignore[attr-defined]
        return group

    def _is_effectively_muted(self, owner_kind: str, owner: str) -> bool:
        overrides = getattr(self, "_mute_overrides", None)
        if overrides is not None:
            key = (owner_kind, owner)
            if key in overrides:
                if overrides[key]:
                    return True
                return any(vca.mute for vca in self._vca_groups_for(owner_kind, owner))
        obj = self.tracks[owner] if owner_kind == "track" else self.buses[owner]
        if obj.mute:
            return True
        if any(vca.mute for vca in self._vca_groups_for(owner_kind, owner)):
            return True
        for grp in self._link_groups_for(owner_kind, owner):
            if not grp.link_mute:
                continue
            for member in grp.members:
                res = self._resolve_link_member_obj(member)
                if res is not None and bool(getattr(res[2], "mute", False)):
                    return True
        return False

    def _is_effectively_soloed(self, owner_kind: str, owner: str) -> bool:
        obj = self.tracks[owner] if owner_kind == "track" else self.buses[owner]
        if obj.solo:
            return True
        if any(vca.solo for vca in self._vca_groups_for(owner_kind, owner)):
            return True
        for grp in self._link_groups_for(owner_kind, owner):
            if not grp.link_solo:
                continue
            for member in grp.members:
                res = self._resolve_link_member_obj(member)
                if res is not None and bool(getattr(res[2], "solo", False)):
                    return True
        return False
