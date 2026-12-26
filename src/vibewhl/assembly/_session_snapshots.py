"""In-memory MixSnapshot capture, selective recall, and diff mixin for Session (F3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import SendRoute, _normalize_sends
from vibewhl.core.errors import LookupValidationError, ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object

_VALID_INCLUDE_SCOPES: frozenset[str] = frozenset(
    {
        "levels",
        "pan",
        "width",
        "mute_solo",
        "sends",
        "vca",
        "master",
        "phase",
        "delay",
    }
)


@dataclass
class MixSnapshot:
    """In-memory snapshot of mixer faders, pan, width, mute/solo, sends, phase, delay, VCA, and master state."""

    name: str
    tracks: dict[str, dict[str, Any]] = field(default_factory=dict)
    buses: dict[str, dict[str, Any]] = field(default_factory=dict)
    vca_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    master: dict[str, Any] = field(default_factory=dict)


def _serialize_send_route(route: SendRoute) -> dict[str, Any]:
    return {
        "target": str(route.target),
        "gain_db": float(route.gain_db),
        "pre_fader": bool(route.pre_fader),
        "tap": route.tap,
        "mute": bool(route.mute),
        "sidechain_only": bool(route.sidechain_only),
        "pan": None if route.pan is None else float(route.pan),
        "pan_mode": route.pan_mode,
        "pan_law": route.pan_law,
        "pan_l": None if route.pan_l is None else float(route.pan_l),
        "pan_r": None if route.pan_r is None else float(route.pan_r),
    }


def _deserialize_send_route(key: str, raw: Any) -> SendRoute:
    if isinstance(raw, Mapping):
        raw_pan = raw.get("pan")
        raw_pan_l = raw.get("pan_l")
        raw_pan_r = raw.get("pan_r")
        return SendRoute(
            target=str(raw.get("target") or key),
            gain_db=float(raw.get("gain_db", 0.0)),
            pre_fader=bool(raw.get("pre_fader", False)),
            tap=raw.get("tap"),
            mute=bool(raw.get("mute", False)),
            sidechain_only=bool(raw.get("sidechain_only", False)),
            pan=None if raw_pan is None else float(raw_pan),
            pan_mode=raw.get("pan_mode", "balance"),
            pan_law=raw.get("pan_law"),
            pan_l=None if raw_pan_l is None else float(raw_pan_l),
            pan_r=None if raw_pan_r is None else float(raw_pan_r),
        )
    return SendRoute(target=str(key), gain_db=float(raw))


def _normalize_snapshot_sends(raw_sends: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_sends, Mapping):
        return {}
    return {
        str(k): _serialize_send_route(_deserialize_send_route(str(k), v))
        for k, v in raw_sends.items()
    }


def _snapshot_channel(ch: Any) -> dict[str, Any]:
    raw_sends = getattr(ch, "sends", None)
    normalized = _normalize_sends(raw_sends) if raw_sends else {}
    sends_snap: dict[str, dict[str, Any]] = {
        k: _serialize_send_route(route) for k, route in normalized.items()
    }
    pan_l = getattr(ch, "pan_l", -1.0)
    pan_r = getattr(ch, "pan_r", 1.0)
    return {
        "trim_db": float(ch.trim_db),
        "fader_db": float(ch.fader_db),
        "pan": float(ch.pan),
        "pan_mode": getattr(ch, "pan_mode", "balance"),
        "pan_law": getattr(ch, "pan_law", None),
        "pan_l": -1.0 if pan_l is None else float(pan_l),
        "pan_r": 1.0 if pan_r is None else float(pan_r),
        "width": float(ch.width),
        "phase_invert": bool(getattr(ch, "phase_invert", False)),
        "delay_ms": float(getattr(ch, "delay_ms", 0.0)),
        "mute": bool(ch.mute),
        "solo": bool(ch.solo),
        "solo_safe": bool(getattr(ch, "solo_safe", False)),
        "sends": sends_snap,
    }


def _apply_channel_snapshot(
    ch: Any, snap: dict[str, Any], scopes: frozenset[str]
) -> None:
    if "levels" in scopes:
        ch.trim_db = float(snap["trim_db"])
        ch.fader_db = float(snap["fader_db"])
    if "pan" in scopes:
        ch.pan = float(snap["pan"])
        if "pan_mode" in snap:
            ch.pan_mode = snap.get("pan_mode", "balance")
        if "pan_law" in snap:
            ch.pan_law = snap.get("pan_law")
        if "pan_l" in snap and snap.get("pan_l") is not None:
            ch.pan_l = float(snap["pan_l"])
        if "pan_r" in snap and snap.get("pan_r") is not None:
            ch.pan_r = float(snap["pan_r"])
    if "width" in scopes:
        ch.width = float(snap["width"])
    if "phase" in scopes and "phase_invert" in snap:
        ch.phase_invert = bool(snap.get("phase_invert", False))
    if "delay" in scopes and "delay_ms" in snap:
        ch.delay_ms = float(snap.get("delay_ms", 0.0))
    if "mute_solo" in scopes:
        ch.mute = bool(snap["mute"])
        ch.solo = bool(snap["solo"])
        ch.solo_safe = bool(snap.get("solo_safe", False))
    if "sends" in scopes and isinstance(snap.get("sends"), Mapping):
        rebuilt: dict[str, SendRoute] = {}
        for k, raw_send in snap["sends"].items():
            route = _deserialize_send_route(str(k), raw_send)
            rebuilt[route.target or str(k)] = route
        ch.sends = rebuilt


class _SessionSnapshotMixin(_SessionMixinHost):
    """In-memory mix snapshot capture, selective recall, and comparison."""

    def _snapshots_store(self) -> dict[str, MixSnapshot]:
        store = getattr(self, "_mix_snapshots", None)
        if store is None:
            store = {}
            self._mix_snapshots = store
        return store

    def capture_mix_snapshot(self, name: str) -> MixSnapshot:
        """Capture the current mixer state under ``name``."""
        key = str(name).strip()
        if not key:
            raise ParameterValidationError("MixSnapshot name must be non-empty")
        snap = MixSnapshot(
            name=key,
            tracks={t: _snapshot_channel(obj) for t, obj in self.tracks.items()},
            buses={b: _snapshot_channel(obj) for b, obj in self.buses.items()},
            vca_groups={
                v: {
                    "fader_db": float(obj.fader_db),
                    "mute": bool(obj.mute),
                    "solo": bool(obj.solo),
                }
                for v, obj in self.vca_groups.items()
            },
            master={
                "master_gain_db": float(self.master_gain_db),
                "master_width": float(self.master_width),
            },
        )
        self._snapshots_store()[key] = snap
        return snap

    def list_mix_snapshots(self) -> list[str]:
        """Return captured mix snapshot names in insertion order."""
        return list(self._snapshots_store().keys())

    def recall_mix_snapshot(
        self,
        name: str,
        *,
        include: Sequence[str] | None = None,
    ) -> Any:
        """Recall a previously captured mix snapshot, optionally restricted to ``include`` scopes."""
        store = self._snapshots_store()
        if name not in store:
            raise LookupValidationError(f"Unknown mix snapshot {name!r}")
        if include is None:
            scopes = _VALID_INCLUDE_SCOPES
        else:
            scopes = frozenset(str(s).strip().lower() for s in include)
            unknown = scopes - _VALID_INCLUDE_SCOPES
            if unknown:
                raise ParameterValidationError(
                    f"Unknown recall_mix_snapshot include scope(s): {sorted(unknown)}. "
                    f"Valid: {sorted(_VALID_INCLUDE_SCOPES)}"
                )
        snap = store[name]
        for t_name, t_snap in snap.tracks.items():
            if t_name in self.tracks:
                _apply_channel_snapshot(self.tracks[t_name], t_snap, scopes)
        for b_name, b_snap in snap.buses.items():
            if b_name in self.buses:
                _apply_channel_snapshot(self.buses[b_name], b_snap, scopes)
        if "vca" in scopes:
            for v_name, v_snap in snap.vca_groups.items():
                if v_name in self.vca_groups:
                    vca = self.vca_groups[v_name]
                    vca.fader_db = float(v_snap["fader_db"])
                    vca.mute = bool(v_snap["mute"])
                    vca.solo = bool(v_snap["solo"])
        if "master" in scopes:
            if "master_gain_db" in snap.master:
                self.master_gain_db = float(snap.master["master_gain_db"])
            if "master_width" in snap.master:
                self.master_width = float(snap.master["master_width"])
        return self

    def diff_mix_snapshots(self, name_a: str, name_b: str) -> dict[str, Any]:
        """Return structured differences between two captured mix snapshots."""
        store = self._snapshots_store()
        if name_a not in store:
            raise LookupValidationError(f"Unknown mix snapshot {name_a!r}")
        if name_b not in store:
            raise LookupValidationError(f"Unknown mix snapshot {name_b!r}")
        a = store[name_a]
        b = store[name_b]

        def _diff_maps(
            ma: dict[str, dict[str, Any]], mb: dict[str, dict[str, Any]]
        ) -> dict[str, dict[str, tuple[Any, Any]]]:
            diffs: dict[str, dict[str, tuple[Any, Any]]] = {}
            for key in sorted(set(ma) | set(mb)):
                da = ma.get(key, {})
                db = mb.get(key, {})
                ch_diff: dict[str, tuple[Any, Any]] = {}
                for field_k in sorted(set(da) | set(db)):
                    va = da.get(field_k)
                    vb = db.get(field_k)
                    if field_k == "sends":
                        va = _normalize_snapshot_sends(va)
                        vb = _normalize_snapshot_sends(vb)
                    if va != vb:
                        ch_diff[field_k] = (va, vb)
                if ch_diff:
                    diffs[key] = ch_diff
            return diffs

        master_diff = {
            k: (a.master.get(k), b.master.get(k))
            for k in sorted(set(a.master) | set(b.master))
            if a.master.get(k) != b.master.get(k)
        }
        return {
            "tracks": _diff_maps(a.tracks, b.tracks),
            "buses": _diff_maps(a.buses, b.buses),
            "vca_groups": _diff_maps(a.vca_groups, b.vca_groups),
            "master": master_diff,
        }


__all__ = ["MixSnapshot", "_SessionSnapshotMixin"]
