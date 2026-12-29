"""Session mixin & helpers for hierarchical FolderTrack management and phase-locked multitrack warp."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.assembly._session_models import FolderTrack, Track
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.playlist import AudioClip
from vibewhl.core.validation import ValidationReport
from vibewhl.core.warp import (
    WarpMarker,
    apply_phase_locked_warp,
    quantize_multitrack_warp_markers,
)

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.fx.chain import FXChain
else:
    _SessionMixinHost = object


def _ancestor_folders(session: Any, folder_name: str | None) -> list[FolderTrack]:
    """Return ``[folder, parent, grandparent, ...]`` walking up ``session.folders`` safely."""
    folders: dict[str, FolderTrack] = getattr(session, "folders", {})
    out: list[FolderTrack] = []
    seen: set[str] = set()
    cur = folder_name
    while cur is not None and cur in folders and cur not in seen:
        seen.add(cur)
        fld = folders[cur]
        out.append(fld)
        cur = fld.parent
    return out


def _nearest_summing_bus(session: Any, folder_name: str | None) -> str | None:
    """Return the backing bus name of ``folder_name`` or its nearest summing ancestor."""
    for fld in _ancestor_folders(session, folder_name):
        if fld.kind == "summing" and fld.bus and fld.bus != "master":
            return fld.bus
    return None


def _folder_bus_snapshot(folder: FolderTrack) -> tuple[Any, ...]:
    return (
        float(folder.gain_db),
        float(folder.pan),
        bool(folder.muted),
        bool(folder.solo),
        folder.fx,
        folder.parent,
    )


def sync_summing_folders(session: Any) -> None:
    """Synchronize summing ``FolderTrack`` controls with their backing ``Bus`` objects.

    Only fields modified on the ``FolderTrack`` since the previous sync are pushed
    to the backing ``Bus``, preserving direct edits to the ``Bus`` when the
    corresponding folder attribute was untouched.
    """
    folders: dict[str, FolderTrack] = getattr(session, "folders", {})
    buses: dict[str, Any] = getattr(session, "buses", {})
    for folder in folders.values():
        if folder.kind != "summing" or not folder.bus or folder.bus not in buses:
            continue
        bus = buses[folder.bus]
        cur = _folder_bus_snapshot(folder)
        prev = getattr(folder, "_synced_bus_state", None)
        if prev is None or cur[0] != prev[0]:
            bus.fader_db = float(folder.gain_db)
        if prev is None or cur[1] != prev[1]:
            bus.pan = float(folder.pan)
        if prev is None or cur[2] != prev[2]:
            bus.mute = bool(folder.muted)
        if prev is None or cur[3] != prev[3]:
            bus.solo = bool(folder.solo)
        if prev is None or cur[4] is not prev[4]:
            bus.fx = folder.fx
        if prev is None or cur[5] != prev[5]:
            parent_bus = _nearest_summing_bus(session, folder.parent)
            bus.output_bus = (
                parent_bus
                if (
                    parent_bus is not None
                    and parent_bus in buses
                    and parent_bus != folder.bus
                )
                else None
            )
        folder._synced_bus_state = cur


def folder_effective_flag(
    session: Any,
    owner_kind: str,
    owner: str,
    flag_attr: Literal["muted", "solo"],
) -> bool:
    """Return True if any enclosing ``FolderTrack`` has ``flag_attr`` set."""
    folders: dict[str, FolderTrack] = getattr(session, "folders", {})
    if not folders:
        return False
    if owner_kind == "track":
        track = session.tracks.get(owner)
        if track is None:
            return False
        start_folders: list[str] = []
        if track.folder and track.folder in folders:
            start_folders.append(track.folder)
        for fname, fld in folders.items():
            if owner in fld.children and fname not in start_folders:
                start_folders.append(fname)
        for fname in start_folders:
            for anc in _ancestor_folders(session, fname):
                if bool(getattr(anc, flag_attr, False)):
                    return True
        return False
    if owner_kind == "bus":
        for fname, fld in folders.items():
            if fld.kind == "summing" and fld.bus == owner:
                for anc in _ancestor_folders(session, fname):
                    if bool(getattr(anc, flag_attr, False)):
                        return True
        return False
    return False


def _collect_folder_tracks(
    session: Any,
    folder_name: str,
    *,
    recursive: bool = True,
    _visited: set[str] | None = None,
) -> list[str]:
    """Return ordered unique track names belonging to ``folder_name``."""
    visited = _visited if _visited is not None else set()
    if folder_name in visited or folder_name not in session.folders:
        return []
    visited.add(folder_name)
    folder = session.folders[folder_name]
    out: list[str] = []
    seen: set[str] = set()
    for ch in folder.children:
        if ch in session.tracks and ch not in seen:
            seen.add(ch)
            out.append(ch)
    for tname, track in session.tracks.items():
        if getattr(track, "folder", None) == folder_name and tname not in seen:
            seen.add(tname)
            out.append(tname)
    if recursive:
        for sub_name, sub in session.folders.items():
            if sub.parent == folder_name:
                for tname in _collect_folder_tracks(
                    session, sub_name, recursive=True, _visited=visited
                ):
                    if tname not in seen:
                        seen.add(tname)
                        out.append(tname)
    return out


def _quantize_tracks_phase_locked(
    session: Any,
    track_names: Sequence[str],
    *,
    grid: str | float = "1/16",
    strength: float = 1.0,
    swing: float = 0.0,
    groove: Any | None = None,
    warp_mode: str = "beats",
    master_track: str | None = None,
    threshold_db: float = -24.0,
    min_gap_ms: float = 40.0,
    sensitivity: float = 0.5,
) -> list[WarpMarker]:
    """Quantize audio buffers/clips across ``track_names`` using shared phase-locked warp markers."""
    tl = session.timeline
    audio_map: dict[str, AudioBuffer] = {}
    clip_targets: dict[str, AudioClip] = {}

    for tname in track_names:
        track = session.tracks.get(tname)
        if track is None:
            continue
        if track.audio is not None and track.audio.num_samples > 0:
            audio_map[tname] = track.audio
        else:
            clips = [
                c for c in session._merged_clips(track) if isinstance(c, AudioClip)
            ]
            if clips and isinstance(clips[0].source, AudioBuffer):
                audio_map[tname] = clips[0].source
                clip_targets[tname] = clips[0]

    if not audio_map:
        return []

    if master_track is not None and master_track not in audio_map:
        raise LookupValidationError(
            f"master_track {master_track!r} has no warpable audio in group {list(track_names)!r}"
        )

    markers = quantize_multitrack_warp_markers(
        audio_map,
        timeline=tl,
        grid=grid,
        strength=strength,
        swing=swing,
        groove=groove,
        threshold_db=threshold_db,
        min_gap_ms=min_gap_ms,
        sensitivity=sensitivity,
        master_key=master_track,
    )
    if len(markers) < 2:
        return markers

    warped = apply_phase_locked_warp(
        audio_map,
        markers,
        timeline=tl,
        warp_mode=warp_mode,
    )
    assert isinstance(warped, dict)
    for tname, new_buf in warped.items():
        track = session.tracks[tname]
        if tname in clip_targets:
            clip = clip_targets[tname]
            clip.source = new_buf
            clip.warp_markers = None
        else:
            track.audio = new_buf
    return markers


def validate_folders_helper(session: Any, report: ValidationReport) -> None:
    """Validate ``Session.folders`` hierarchy, parent links, cycles, and member tracks."""
    folders: dict[str, FolderTrack] = getattr(session, "folders", {})
    for fname, folder in folders.items():
        if folder.parent is not None:
            if folder.parent == fname:
                report.add_error(
                    code="folder_cycle",
                    location=f"folder:{fname}.parent",
                    message=f"Folder '{fname}' cannot be its own parent.",
                    hint="Set parent=None or point to an ancestor folder without cycles.",
                )
            elif folder.parent not in folders:
                report.add_error(
                    code="unknown_folder_parent",
                    location=f"folder:{fname}.parent",
                    message=f"Folder '{fname}' references unknown parent folder '{folder.parent}'.",
                    hint="Call add_folder() for the parent folder first or set parent=None.",
                )
            else:
                # Cycle detection
                seen: set[str] = {fname}
                cur: str | None = folder.parent
                while cur is not None and cur in folders:
                    if cur in seen:
                        report.add_error(
                            code="folder_cycle",
                            location=f"folder:{fname}.parent",
                            message=f"Folder hierarchy cycle detected involving '{fname}' and '{cur}'.",
                            hint="Break the cyclic parent chain between folders.",
                        )
                        break
                    seen.add(cur)
                    cur = folders[cur].parent

        for child in folder.children:
            if child not in session.tracks:
                report.add_error(
                    code="unknown_folder_child",
                    location=f"folder:{fname}.children",
                    message=f"Folder '{fname}' references unknown track '{child}'.",
                    hint="Add the track or remove it from the folder's children list.",
                )

        if (
            folder.kind == "summing"
            and folder.bus is not None
            and folder.bus != "master"
            and folder.bus not in session.buses
        ):
            report.add_error(
                code="unknown_folder_bus",
                location=f"folder:{fname}.bus",
                message=f"Summing folder '{fname}' references unknown bus '{folder.bus}'.",
                hint="Ensure the backing submix bus exists in Session.buses.",
            )

    for tname, track in session.tracks.items():
        tf = getattr(track, "folder", None)
        if tf is not None and tf not in folders:
            report.add_error(
                code="unknown_track_folder",
                location=f"track:{tname}.folder",
                message=f"Track '{tname}' references unknown folder '{tf}'.",
                hint="Call add_folder() first or set track.folder=None.",
            )


def format_folder_tree_lines(
    tree: Sequence[dict[str, Any]], *, indent: int = 1
) -> list[str]:
    """Format ``Session.get_folder_tree()`` into indented text lines for ``inspect_text()``."""
    lines: list[str] = []
    pad = "  " * indent
    for node in tree:
        kind = node.get("kind", "organizational")
        bus_s = f" -> bus:{node['bus']}" if node.get("bus") else ""
        flags: list[str] = []
        if node.get("muted"):
            flags.append("M")
        if node.get("solo"):
            flags.append("S")
        flag_s = f" [{','.join(flags)}]" if flags else ""
        tracks = node.get("tracks", [])
        tr_s = f" tracks={tracks}" if tracks else ""
        lines.append(f"{pad}- [{kind}] {node['name']}{bus_s}{tr_s}{flag_s}")
        sub = node.get("subfolders") or []
        if sub:
            lines.extend(format_folder_tree_lines(sub, indent=indent + 1))
    return lines


class _SessionFoldersMixin(_SessionMixinHost):
    """Session mixin for hierarchical FolderTracks and phase-locked multitrack warp."""

    def add_folder(
        self,
        name: str,
        *,
        kind: Literal["organizational", "summing"] = "organizational",
        parent: str | None = None,
        children: Sequence[str] = (),
        fx: FXChain | None = None,
        gain_db: float = 0.0,
        pan: float = 0.0,
        muted: bool = False,
        solo: bool = False,
        color: str | None = None,
        bus: str | None = None,
    ) -> FolderTrack:
        """Create and register a :class:`FolderTrack` on this Session.

        When ``kind="summing"``, automatically creates a backing submix :class:`Bus`
        (unless ``bus`` already exists) and routes child tracks through it.
        """
        fname = str(name).strip()
        if not fname:
            raise ParameterValidationError("Folder name cannot be empty")
        if fname in self.folders:
            raise ParameterValidationError(f"Folder '{fname}' already exists")
        if parent is not None and parent not in self.folders:
            raise LookupValidationError(f"Unknown parent folder '{parent}'")

        backing_bus: str | None = bus
        if kind == "summing":
            if backing_bus is None:
                backing_bus = fname if fname not in self.buses else f"folder:{fname}"
            if backing_bus not in self.buses:
                parent_bus = _nearest_summing_bus(self, parent) or "master"
                self.add_bus(
                    backing_bus,
                    fx=fx,
                    fader_db=gain_db,
                    pan=pan,
                    mute=muted,
                    solo=solo,
                    output_bus=None if parent_bus == "master" else parent_bus,
                )

        folder = FolderTrack(
            name=fname,
            kind=kind,
            parent=parent,
            children=[],
            bus=backing_bus,
            gain_db=gain_db,
            pan=pan,
            fx=fx,
            muted=muted,
            solo=solo,
            color=color,
        )
        if kind == "summing" and backing_bus and backing_bus in self.buses:
            folder._synced_bus_state = _folder_bus_snapshot(folder)
        self.folders[fname] = folder
        for ch in children:
            self.assign_to_folder(str(ch), fname)
        return folder

    def sync_folder_bus(self, name: str | None = None) -> None:
        """Synchronize summing ``FolderTrack`` controls with their backing ``Bus``."""
        if name is not None and name not in self.folders:
            raise LookupValidationError(f"Unknown folder '{name}'")
        sync_summing_folders(self)

    def rename_folder(self, old_name: str, new_name: str) -> FolderTrack:
        """Rename a :class:`FolderTrack` and cascade across tracks and subfolders."""
        if old_name not in self.folders:
            raise LookupValidationError(f"Unknown folder '{old_name}'")
        target_name = str(new_name).strip()
        if not target_name:
            raise ParameterValidationError("Folder name cannot be empty")
        if target_name == old_name:
            return self.folders[old_name]
        if target_name in self.folders:
            raise ParameterValidationError(f"Folder '{target_name}' already exists")

        folder = self.folders[old_name]
        rebuilt: dict[str, FolderTrack] = {}
        for k, v in self.folders.items():
            rebuilt[target_name if k == old_name else k] = v
        self.folders = rebuilt
        folder.name = target_name
        for track in self.tracks.values():
            if track.folder == old_name:
                track.folder = target_name
        for sub in self.folders.values():
            if sub.parent == old_name:
                sub.parent = target_name
        return folder

    def remove_folder(
        self,
        name: str,
        *,
        remove_bus: bool = False,
    ) -> FolderTrack:
        """Remove a :class:`FolderTrack`, detaching its tracks and reparenting child folders."""
        if name not in self.folders:
            raise LookupValidationError(f"Unknown folder '{name}'")
        descendant_tracks = set(_collect_folder_tracks(self, name, recursive=True))
        folder = self.folders.pop(name)
        parent_folder = (
            self.folders.get(folder.parent) if folder.parent is not None else None
        )
        parent_summing_bus = _nearest_summing_bus(self, folder.parent)
        for track in self.tracks.values():
            if track.folder == name:
                track.folder = folder.parent
                if (
                    parent_folder is not None
                    and track.name not in parent_folder.children
                ):
                    parent_folder.children.append(track.name)
                if folder.kind == "summing" and folder.bus and track.bus == folder.bus:
                    track.bus = parent_summing_bus or "master"
                elif parent_summing_bus is not None and track.bus == "master":
                    track.bus = parent_summing_bus
            elif (
                track.name in descendant_tracks
                and folder.kind == "summing"
                and folder.bus
                and track.bus == folder.bus
            ):
                track.bus = parent_summing_bus or "master"
        for sub in self.folders.values():
            if sub.parent == name:
                sub.parent = folder.parent
                if (
                    sub.kind == "summing"
                    and sub.bus
                    and sub.bus in self.buses
                    and folder.bus
                    and self.buses[sub.bus].output_bus == folder.bus
                ):
                    self.buses[sub.bus].output_bus = (
                        parent_summing_bus
                        if (
                            parent_summing_bus is not None
                            and parent_summing_bus in self.buses
                            and parent_summing_bus != sub.bus
                        )
                        else None
                    )
                    sub._synced_bus_state = _folder_bus_snapshot(sub)
        if remove_bus and folder.bus and folder.bus in self.buses:
            self.remove_bus(folder.bus)
        return folder

    def assign_to_folder(
        self,
        track_name: str,
        folder_name: str | None,
    ) -> Track:
        """Assign ``track_name`` to ``folder_name`` (or detach when ``folder_name=None``)."""
        if track_name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{track_name}'")
        track = self.tracks[track_name]
        prev_folder_name = track.folder
        prev_summing_bus = (
            _nearest_summing_bus(self, prev_folder_name)
            if prev_folder_name is not None
            else None
        )
        # Remove from previous folder
        if prev_folder_name is not None and prev_folder_name in self.folders:
            prev = self.folders[prev_folder_name]
            if track_name in prev.children:
                prev.children.remove(track_name)
        if folder_name is None:
            track.folder = None
            if prev_summing_bus is not None and track.bus == prev_summing_bus:
                track.bus = "master"
            return track
        if folder_name not in self.folders:
            raise LookupValidationError(f"Unknown folder '{folder_name}'")
        folder = self.folders[folder_name]
        track.folder = folder_name
        if track_name not in folder.children:
            folder.children.append(track_name)
        new_summing_bus = _nearest_summing_bus(self, folder_name)
        if new_summing_bus is not None:
            track.bus = new_summing_bus
        elif prev_summing_bus is not None and track.bus == prev_summing_bus:
            track.bus = "master"
        return track

    def get_folder_tree(self) -> list[dict[str, Any]]:
        """Return a nested list of dicts representing the Session's folder hierarchy."""

        def _build_node(fname: str, visited: set[str]) -> dict[str, Any]:
            folder = self.folders[fname]
            visited.add(fname)
            direct_tracks = [t for t in folder.children if t in self.tracks]
            for tname, tr in self.tracks.items():
                if tr.folder == fname and tname not in direct_tracks:
                    direct_tracks.append(tname)
            subfolders = [
                _build_node(sub_name, visited)
                for sub_name, sub in self.folders.items()
                if sub.parent == fname and sub_name not in visited
            ]
            return {
                "name": folder.name,
                "kind": folder.kind,
                "parent": folder.parent,
                "bus": folder.bus,
                "gain_db": float(folder.gain_db),
                "pan": float(folder.pan),
                "muted": bool(folder.muted),
                "solo": bool(folder.solo),
                "color": folder.color,
                "tracks": direct_tracks,
                "subfolders": subfolders,
            }

        visited: set[str] = set()
        roots = [
            fname
            for fname, folder in self.folders.items()
            if folder.parent is None or folder.parent not in self.folders
        ]
        return [_build_node(fname, visited) for fname in roots if fname not in visited]

    def quantize_folder_phase_locked(
        self,
        folder_name: str,
        *,
        grid: str | float = "1/16",
        strength: float = 1.0,
        swing: float = 0.0,
        groove: Any | None = None,
        warp_mode: str = "beats",
        recursive: bool = True,
        master_track: str | None = None,
        threshold_db: float = -24.0,
        min_gap_ms: float = 40.0,
        sensitivity: float = 0.5,
    ) -> list[WarpMarker]:
        """Phase-locked multitrack warp quantization across all tracks in ``folder_name``."""
        if folder_name not in self.folders:
            raise LookupValidationError(f"Unknown folder '{folder_name}'")
        members = _collect_folder_tracks(self, folder_name, recursive=recursive)
        return _quantize_tracks_phase_locked(
            self,
            members,
            grid=grid,
            strength=strength,
            swing=swing,
            groove=groove,
            warp_mode=warp_mode,
            master_track=master_track,
            threshold_db=threshold_db,
            min_gap_ms=min_gap_ms,
            sensitivity=sensitivity,
        )

    def quantize_link_group_phase_locked(
        self,
        group_name: str,
        *,
        grid: str | float = "1/16",
        strength: float = 1.0,
        swing: float = 0.0,
        groove: Any | None = None,
        warp_mode: str = "beats",
        master_track: str | None = None,
        threshold_db: float = -24.0,
        min_gap_ms: float = 40.0,
        sensitivity: float = 0.5,
    ) -> list[WarpMarker]:
        """Phase-locked multitrack warp quantization across a :class:`MixLinkGroup`'s track members."""
        if group_name not in self.link_groups:
            raise LookupValidationError(f"Unknown link group '{group_name}'")
        group = self.link_groups[group_name]
        track_members = [m for m in group.members if m in self.tracks]
        return _quantize_tracks_phase_locked(
            self,
            track_members,
            grid=grid,
            strength=strength,
            swing=swing,
            groove=groove,
            warp_mode=warp_mode,
            master_track=master_track,
            threshold_db=threshold_db,
            min_gap_ms=min_gap_ms,
            sensitivity=sensitivity,
        )


def cascade_group_members(
    session: Any, old_name: str, new_name: str | None, *, prefix: str
) -> None:
    """Remove or rename ``old_name`` / ``{prefix}:{old_name}`` across VCA and link groups."""
    old_qual = f"{prefix}:{old_name}"
    for grp in (*session.vca_groups.values(), *session.link_groups.values()):
        if new_name is None:
            grp.members = [m for m in grp.members if m not in (old_name, old_qual)]
        else:
            new_qual = f"{prefix}:{new_name}"
            grp.members = [
                new_name if m == old_name else (new_qual if m == old_qual else m)
                for m in grp.members
            ]
