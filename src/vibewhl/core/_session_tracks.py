"""Track and clip CRUD methods for Session."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from vibewhl.core._session_models import (
    ModulationRoute,
    SendsSpec,
    Track,
    _snapshot_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AutomationClip,
    Clip,
    PatternClip,
    _resolve_add_clip_args,
)
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain


class _SessionTracksMixin:
    """Track and clip CRUD methods for Session."""

    def add_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        offset_beats: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overwrite: bool = False,
    ) -> Track:
        """Add a Track from a pre-rendered buffer (v1/v2), an instrument, and/or clips.

        Backward compatible: ``add_track(name, audio_buffer)`` is unchanged.
        An instrument passed positionally (any object with ``render(notes, ...)``)
        is treated as ``instrument=``. ``pattern=`` wraps a Pattern/notes in a
        PatternClip at beat 0. At least one source is required.
        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.tracks
        if existed and not overwrite:
            raise ValueError(
                f"Track '{name}' already exists; pass overwrite=True or use replace_track()"
            )
        if audio is not None and not isinstance(audio, AudioBuffer):
            if callable(getattr(audio, "render", None)):
                if instrument is not None:
                    raise TypeError(
                        "add_track(): pass the instrument either positionally or as instrument="
                    )
                instrument, audio = audio, None
            else:
                raise TypeError(
                    "add_track() audio must be an AudioBuffer or an instrument with render(); "
                    f"got {type(audio).__name__}"
                )
        if instrument is not None and not callable(getattr(instrument, "render", None)):
            raise TypeError(
                f"add_track() instrument {type(instrument).__name__} has no callable render(notes, ...)"
            )
        clip_list: list[Clip] = list(clips or [])
        for c in clip_list:
            if not isinstance(c, Clip):
                raise TypeError(
                    f"add_track() clips must be Clip instances, got {type(c).__name__}"
                )
        if pattern is not None:
            pat = (
                pattern
                if isinstance(pattern, Pattern)
                else Pattern(notes=list(pattern))
            )
            clip_list.append(PatternClip(pattern=pat, start_beat=0.0))
        if audio is None and instrument is None and not clip_list:
            raise ValueError(
                "add_track() requires an audio buffer, instrument, pattern, or clips"
            )
        if not existed and name in self.playlist.clips_by_track:
            existing = self.playlist.clips_by_track[name]
            clip_list = list(existing) + [
                clip for clip in clip_list if all(clip is not old for old in existing)
            ]
        clip_list.sort(key=lambda c: float(c.start_beat))
        if gain_db is not None:
            warnings.warn(
                "Session.add_track() argument 'gain_db' is deprecated and applies pre-FX "
                "(input trim). Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(trim_db)) > 1e-12
                and abs(float(trim_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_track() received both 'trim_db' and deprecated 'gain_db' with different values."
                )
            trim_db = float(gain_db)
        offset_samples = self.timeline.beats_to_samples(offset_beats)
        track = Track(
            name=name,
            audio=audio,
            trim_db=trim_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            offset_samples=offset_samples,
            fx=fx,
            bus=bus,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            modulations=list(modulations or []),
            mute=mute,
            solo=solo,
            instrument=instrument,
            clips=[],
            follow_chords=follow_chords,
            fader_db=fader_db,
            midi_fx=midi_fx,
        )
        if existed:
            old_track = self.tracks[name]
            old_track._playlist = None
            old_track.__dict__["clips"] = list(
                self.playlist.clips_by_track.get(name, [])
            )
        self.tracks[name] = track
        # Playlist.clips_by_track is the single canonical clip store for session-managed tracks.
        self.playlist.clips_by_track[name] = list(clip_list)
        track._playlist = self.playlist
        if existed:
            self._prune_invalid_modulations()
        return track

    def replace_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        offset_beats: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
    ) -> Track:
        """Replace an existing Track in place and prune stale modulation targets."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        return self.add_track(
            name,
            audio,
            instrument=instrument,
            clips=clips,
            pattern=pattern,
            follow_chords=follow_chords,
            trim_db=trim_db,
            fader_db=fader_db,
            gain_db=gain_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            offset_beats=offset_beats,
            fx=fx,
            midi_fx=midi_fx,
            bus=bus,
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            modulations=modulations,
            mute=mute,
            solo=solo,
            overwrite=True,
        )

    def remove_track(self, name: str) -> Track:
        """Remove a Track, its playlist clips, and dependent modulations/sidechains/automation clips."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        # Classify routes and AutomationClips before mutating self.tracks so target ownership is exact.
        drop_session = self._routes_matching(
            self.modulations,
            owner_kind="track",
            owner=name,
            trigger_name=name,
        )
        drop_per_track = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="track",
                owner=name,
                trigger_name=name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
            if tname != name
        }
        drop_per_bus = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="track",
                owner=name,
                trigger_name=name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        drop_auto_clips = self._automation_clips_matching(
            owner_kind="track", owner=name
        )

        removed = self.tracks.pop(name)
        removed_clips = self.playlist.clips_by_track.pop(name, [])
        removed._playlist = None
        removed.__dict__["clips"] = list(removed_clips)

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
        if name not in self.buses:
            self.sidechains = [
                sc
                for sc in self.sidechains
                if sc.target != name and sc.trigger != name
            ]
        return removed

    def rename_track(self, old_name: str, new_name: str) -> Track:
        """Rename a Track and cascade the rename across clips, modulations, and sidechains."""
        if old_name not in self.tracks:
            raise KeyError(f"Unknown track '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError("Track name cannot be empty")
        if new_name == old_name:
            return self.tracks[old_name]
        if new_name in self.tracks:
            raise ValueError(f"Track '{new_name}' already exists")

        # Resolve modulation and AutomationClip ownership before renaming.
        session_hits = self._routes_matching(
            self.modulations, owner_kind="track", owner=old_name
        )
        track_hits = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="track",
                owner=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        bus_hits = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="track",
                owner=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        clip_owner_hits = self._automation_clips_matching(
            owner_kind="track", owner=old_name
        )

        track = self.tracks[old_name]
        rebuilt: dict[str, Track] = {}
        for k, v in self.tracks.items():
            rebuilt[new_name if k == old_name else k] = v
        self.tracks = rebuilt
        track.name = new_name

        if old_name in self.playlist.clips_by_track:
            clips = self.playlist.clips_by_track.pop(old_name)
            self.playlist.clips_by_track[new_name] = clips

        for r in self.modulations:
            if id(r) in session_hits:
                r.target = self._rewrite_owner_target(
                    r.target, old_name, new_name, owner_kind="track"
                )
            if isinstance(r.trigger, str) and r.trigger == old_name:
                r.trigger = new_name
        for tname, hits in track_hits.items():
            eff_name = new_name if tname == old_name else tname
            for r in self.tracks[eff_name].modulations:
                if id(r) in hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="track"
                    )
                if isinstance(r.trigger, str) and r.trigger == old_name:
                    r.trigger = new_name
        for bname, hits in bus_hits.items():
            for r in self.buses[bname].modulations:
                if id(r) in hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="track"
                    )
                if isinstance(r.trigger, str) and r.trigger == old_name:
                    r.trigger = new_name
        for orig_tname, clip_ids in clip_owner_hits.items():
            eff_tname = new_name if orig_tname == old_name else orig_tname
            for c in self.playlist.clips_by_track.get(eff_tname, []):
                if isinstance(c, AutomationClip) and id(c) in clip_ids:
                    c.target = self._rewrite_owner_target(
                        c.target, old_name, new_name, owner_kind="track"
                    )
        if old_name not in self.buses:
            for sc in self.sidechains:
                if sc.target == old_name:
                    sc.target = new_name
                if sc.trigger == old_name:
                    sc.trigger = new_name
        return track

    def add_instrument_track(
        self,
        name: str,
        instrument: Any,
        *,
        pattern: Pattern | list[NoteEvent] | None = None,
        clips: list[Clip] | None = None,
        follow_chords: bool = False,
        **kwargs: Any,
    ) -> Track:
        """Add a Track owned by an Instrument, rendered from its PatternClips."""
        return self.add_track(
            name,
            instrument=instrument,
            pattern=pattern,
            clips=clips,
            follow_chords=follow_chords,
            **kwargs,
        )

    def add_drum_kit(
        self,
        name: str,
        kit: Any,
        notes: Sequence[NoteEvent] | Pattern | None = None,
        *,
        default_bus: str | None = None,
        parent_bus: str | None = None,
        per_pad: bool = False,
        create_buses: bool = True,
        gain_db: float = 0.0,
        pan: float = 0.0,
        tail_seconds: float = 0.0,
    ) -> dict[str, Track]:
        """Render a multi-out `DrumKit` via `render_stems()` and route each stem into its `Session` Bus."""
        render_stems = getattr(kit, "render_stems", None)
        if not callable(render_stems):
            raise TypeError(
                f"add_drum_kit() expects a DrumKit with render_stems(), got {type(kit).__name__}"
            )
        if isinstance(notes, Pattern):
            note_list: list[NoteEvent] = list(notes.notes)
        elif notes is not None:
            note_list = list(notes)
        else:
            note_list = []

        tl = self.timeline
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        stems: dict[str, AudioBuffer] = render_stems(
            note_list,
            timeline=tl,
            duration_beats=total_beats,
            tail_seconds=tail_seconds,
            default_bus=default_bus or name,
            per_pad=per_pad,
        )

        if create_buses and parent_bus and parent_bus != "master" and parent_bus not in self.buses:
            self.add_bus(parent_bus)

        created_tracks: dict[str, Track] = {}
        for bus_name, stem_buf in stems.items():
            if create_buses and bus_name != "master" and bus_name not in self.buses:
                out_bus = parent_bus if (parent_bus and parent_bus != bus_name) else None
                self.add_bus(bus_name, output_bus=out_bus)
            track_name = bus_name if bus_name == name else f"{name}_{bus_name}"
            created_tracks[bus_name] = self.add_track(
                track_name,
                stem_buf,
                trim_db=gain_db,
                pan=pan,
                bus=bus_name,
            )
        return created_tracks

    def add_clip(
        self,
        track_name: str | Clip | None = None,
        clip: Clip | str | None = None,
        *,
        track: str | None = None,
    ) -> Clip:
        """Place a clip on a track's Playlist lane (track must exist).

        Canonical forms::

            session.add_clip("lead", clip)
            session.add_clip(clip, track="lead")
        """
        resolved_track, resolved_clip = _resolve_add_clip_args(
            track_name, clip, track, method_name="Session.add_clip"
        )
        if resolved_track not in self.tracks:
            raise KeyError(
                f"Unknown track '{resolved_track}'. Add it with add_track() first."
            )
        return self.playlist.add_clip(resolved_track, resolved_clip)

    def remove_clip(self, track_name: str, clip: Clip | int) -> Clip:
        """Remove a clip (object or index) from a track's canonical Playlist lane."""
        if track_name not in self.tracks:
            raise KeyError(f"Unknown track '{track_name}'")
        return self.playlist.remove_clip(track_name, clip)

    def place_pattern(
        self,
        pattern: Pattern,
        start_beat: float,
        *,
        tracks: Sequence[str] | Mapping[str, str] | None = None,
        length_beats: float | None = None,
        offset_beats: float = 0.0,
        gain_db: float = 0.0,
        transpose: int = 0,
        follow_chords: bool = False,
        mute: bool = False,
        seed: int = 0,
        midi_fx: MidiFXChain | None = None,
    ) -> list[PatternClip]:
        """Place a single-track or multi-track Pattern onto one or more Session Tracks."""
        if pattern.tracks:
            if tracks is None:
                lane_to_track = {lane: lane for lane in pattern.tracks}
            elif isinstance(tracks, Mapping):
                lane_to_track = {str(k): str(v) for k, v in tracks.items()}
            else:
                lane_to_track = {str(name): str(name) for name in tracks}
        else:
            if not tracks or isinstance(tracks, Mapping):
                raise ValueError(
                    "place_pattern() requires tracks=[...] for a single-track Pattern"
                )
            lane_to_track = {str(name): str(name) for name in tracks}

        placed: list[PatternClip] = []
        for lane_name, target_track in lane_to_track.items():
            if target_track not in self.tracks:
                raise KeyError(f"Unknown Track '{target_track}' in place_pattern()")
            clip = PatternClip(
                pattern=pattern,
                start_beat=float(start_beat),
                length_beats=length_beats,
                offset_beats=offset_beats,
                gain_db=gain_db,
                transpose=transpose,
                follow_chords=follow_chords,
                mute=mute,
                seed=seed,
                track_lane=lane_name if pattern.tracks else None,
                midi_fx=midi_fx,
            )
            self.add_clip(target_track, clip)
            placed.append(clip)
        return placed

