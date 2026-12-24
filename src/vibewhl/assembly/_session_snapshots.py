"""In-memory MixSnapshot capture, selective recall, and diff mixin for Session (F3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vibewhl.core.errors import LookupValidationError, ParameterValidationError

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object

_VALID_INCLUDE_SCOPES: frozenset[str] = frozenset(
    {"levels", "pan", "width", "mute_solo", "sends", "vca", "master"}
)


@dataclass
class MixSnapshot:
    """In-memory snapshot of mixer faders, pan, width, mute/solo, sends, VCA, and master state."""

    name: str
    tracks: dict[str, dict[str, Any]] = field(default_factory=dict)
    buses: dict[str, dict[str, Any]] = field(default_factory=dict)
    vca_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    master: dict[str, Any] = field(default_factory=dict)


def _snapshot_channel(ch: Any) -> dict[str, Any]:
    sends_snap: dict[str, float] = {}
    for k, v in (getattr(ch, "sends", None) or {}).items():
        sends_snap[str(k)] = float(v.gain_db) if hasattr(v, "gain_db") else float(v)
    return {
        "gain_db": float(ch.gain_db),
        "trim_db": float(ch.trim_db),
        "fader_db": float(ch.fader_db),
        "pan": float(ch.pan),
        "width": float(ch.width),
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
    if "width" in scopes:
        ch.width = float(snap["width"])
    if "mute_solo" in scopes:
        ch.mute = bool(snap["mute"])
        ch.solo = bool(snap["solo"])
        ch.solo_safe = bool(snap.get("solo_safe", False))
    if "sends" in scopes and isinstance(snap.get("sends"), dict):
        for k, g_db in snap["sends"].items():
            if k in ch.sends and hasattr(ch.sends[k], "gain_db"):
                ch.sends[k].gain_db = float(g_db)
            else:
                ch.sends[k] = float(g_db)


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
