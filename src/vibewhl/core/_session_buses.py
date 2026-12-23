"""Bus and aux CRUD methods for Session."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

from vibewhl.core._session_models import (
    Bus,
    ModulationRoute,
    SendsSpec,
    _remove_send_target,
    _rename_send_target,
    _snapshot_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.playlist import (
    AutomationClip,
)
from vibewhl.fx.chain import FXChain


class _SessionBusesMixin:
    """Bus and aux CRUD methods for Session."""

    def add_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overwrite: bool = False,
    ) -> Bus:
        """Create a submix Bus that sums any Track with `bus=name`.

        ``output_bus`` routes this bus into another Bus (forming a DAG) or to
        ``"master"``/``None`` for the master mix.
        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ValueError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_bus() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_bus() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        bus = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=False,
            mute=mute,
            solo=solo,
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
        width: float = 1.0,
        phase_invert: bool = False,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overwrite: bool = False,
    ) -> Bus:
        """Create a shared Send/Return Aux Bus (e.g., Concert Hall Reverb, Ping-Pong Delay).

        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ValueError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_aux() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_aux() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        aux = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=True,
            mute=mute,
            solo=solo,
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
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        is_aux: bool | None = None,
    ) -> Bus:
        """Replace an existing Bus/Aux in place and prune stale modulation targets."""
        if name not in self.buses:
            raise KeyError(f"Unknown bus '{name}'")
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
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=modulations,
            mute=mute,
            overwrite=True,
        )

    def remove_bus(self, name: str) -> Bus:
        """Remove a Bus/Aux and cascade cleanup across tracks, buses, sends, modulations, automation clips, and sidechains."""
        if name not in self.buses:
            raise KeyError(f"Unknown bus '{name}'")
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
                sc
                for sc in self.sidechains
                if sc.target != name and sc.trigger != name
            ]
        return removed

    def rename_bus(self, old_name: str, new_name: str) -> Bus:
        """Rename a Bus/Aux and cascade across track.bus, sends, output_bus, modulations, automation clips, and sidechains."""
        if old_name not in self.buses:
            raise KeyError(f"Unknown bus '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError("Bus name cannot be empty")
        if new_name == old_name:
            return self.buses[old_name]
        if new_name in self.buses:
            raise ValueError(f"Bus '{new_name}' already exists")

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
        return bus

