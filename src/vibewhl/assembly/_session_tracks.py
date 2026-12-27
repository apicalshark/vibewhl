"""Session mixin: _SessionTracksMixin."""

import copy
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np

import vibewhl.assembly._session_mix_helpers as _mix_h
from vibewhl.assembly._session_models import (
    ModulationRoute,
    SendsSpec,
    Track,
    _snapshot_sends,
)
from vibewhl.assembly._session_scene import apply_track_midi_post
from vibewhl.core.articulation import ArticulationMap
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import AudioBuffer, PanLaw, PanMode
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AutomationClip,
    Clip,
    KeyMode,
    OverlapMode,
    PatternClip,
    _resolve_add_clip_args,
    assemble_audio_clips,
    expand_pattern_clip,
    filter_events_for_muted_sections,
    mask_audio_for_muted_sections,
    render_instrument_notes,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.instruments._tuning import TuningProtocol

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.assembly.session import Session
else:
    _SessionMixinHost = object


class _SessionTracksMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def add_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        follow_key: bool = False,
        key_mode: KeyMode = "snap",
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
        offset_beats: float = 0.0,
        delay_ms: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        articulation_map: ArticulationMap | None = None,
        tuning: TuningProtocol | Callable[[int], float] | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        mute_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        solo_safe: bool = False,
        overlap_mode: OverlapMode = "crossfade",
        overwrite: bool = False,
        isolate: bool = True,
    ) -> Track:
        """Add a Track from an AudioBuffer, instrument, pattern, and/or clips (raises on duplicate name unless overwrite=True)."""
        existed = name in self.tracks
        if existed and not overwrite:
            raise ParameterValidationError(
                f"Track '{name}' already exists; pass overwrite=True or use replace_track()"
            )
        if audio is not None and not isinstance(audio, AudioBuffer):
            if callable(getattr(audio, "render", None)):
                if instrument is not None:
                    raise TypeValidationError(
                        "add_track(): pass the instrument either positionally or as instrument="
                    )
                instrument, audio = audio, None
            else:
                raise TypeValidationError(
                    "add_track() audio must be an AudioBuffer or an instrument with render(); "
                    f"got {type(audio).__name__}"
                )
        if instrument is not None and not callable(getattr(instrument, "render", None)):
            raise TypeValidationError(
                f"add_track() instrument {type(instrument).__name__} has no callable render(notes, ...)"
            )
        clip_list: list[Clip] = list(clips or [])
        for c in clip_list:
            if not isinstance(c, Clip):
                raise TypeValidationError(
                    f"add_track() clips must be Clip instances, got {type(c).__name__}"
                )
        if isolate:
            clip_list = [_mix_h._clone_clip_for_attachment(c) for c in clip_list]
        if pattern is not None:
            pat = (
                pattern
                if isinstance(pattern, Pattern)
                else Pattern(notes=list(pattern))
            )
            clip_list.append(PatternClip(pattern=pat, start_beat=0.0))
        if audio is None and instrument is None and not clip_list:
            raise ParameterValidationError(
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
                raise ParameterValidationError(
                    "add_track() received both 'trim_db' and deprecated 'gain_db' with different values."
                )
            trim_db = float(gain_db)
        offset_samples = self.timeline.beats_to_samples(offset_beats)
        if isolate:
            if fx is not None:
                fx = fx.clone() if hasattr(fx, "clone") else copy.deepcopy(fx)
            if midi_fx is not None:
                midi_fx = (
                    midi_fx.clone()
                    if hasattr(midi_fx, "clone")
                    else copy.deepcopy(midi_fx)
                )
            if volume_automation is not None:
                volume_automation = copy.deepcopy(volume_automation)
            if pan_automation is not None:
                pan_automation = copy.deepcopy(pan_automation)
            if width_automation is not None:
                width_automation = copy.deepcopy(width_automation)
            if mute_automation is not None:
                mute_automation = copy.deepcopy(mute_automation)
        track = Track(
            name=name,
            audio=audio,
            trim_db=trim_db,
            pan=pan,
            pan_mode=pan_mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
            width=width,
            phase_invert=phase_invert,
            offset_samples=offset_samples,
            delay_ms=delay_ms,
            fx=fx,
            bus=bus,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            mute_automation=mute_automation,
            modulations=list(modulations or []),
            mute=mute,
            solo=solo,
            solo_safe=solo_safe,
            instrument=instrument,
            clips=[],
            follow_chords=follow_chords,
            follow_key=follow_key,
            key_mode=key_mode,
            fader_db=fader_db,
            midi_fx=midi_fx,
            articulation_map=articulation_map,
            tuning=tuning,
            overlap_mode=overlap_mode,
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
        follow_key: bool = False,
        key_mode: KeyMode = "snap",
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
        offset_beats: float = 0.0,
        delay_ms: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        articulation_map: ArticulationMap | None = None,
        tuning: TuningProtocol | Callable[[int], float] | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        mute_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        solo_safe: bool = False,
        overlap_mode: OverlapMode = "crossfade",
        isolate: bool = True,
    ) -> Track:
        """Replace an existing Track in place and prune stale modulation targets."""
        if name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{name}'")
        return self.add_track(
            name,
            audio,
            instrument=instrument,
            clips=clips,
            pattern=pattern,
            follow_chords=follow_chords,
            follow_key=follow_key,
            key_mode=key_mode,
            trim_db=trim_db,
            fader_db=fader_db,
            gain_db=gain_db,
            pan=pan,
            pan_mode=pan_mode,
            pan_law=pan_law,
            pan_l=pan_l,
            pan_r=pan_r,
            width=width,
            phase_invert=phase_invert,
            offset_beats=offset_beats,
            delay_ms=delay_ms,
            fx=fx,
            midi_fx=midi_fx,
            articulation_map=articulation_map,
            tuning=tuning,
            bus=bus,
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            mute_automation=mute_automation,
            modulations=modulations,
            mute=mute,
            solo=solo,
            solo_safe=solo_safe,
            overlap_mode=overlap_mode,
            overwrite=True,
            isolate=isolate,
        )

    def remove_track(self, name: str) -> Track:
        """Remove a Track, its playlist clips, and dependent modulations/sidechains/automation clips."""
        if name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{name}'")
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
                sc for sc in self.sidechains if sc.target != name and sc.trigger != name
            ]
        for vca in self.vca_groups.values():
            vca.members = [m for m in vca.members if m not in (name, f"track:{name}")]
        if name not in self.buses:
            for cm in getattr(self, "_cue_mixes", {}).values():
                if name in cm.sends:
                    cm.sends.pop(name, None)
        lc = getattr(self, "_listen_config", None)
        if lc is not None and (
            lc.target == f"track:{name}"
            or (lc.target == name and name not in self.buses)
        ):
            lc.target = None
        return removed

    def rename_track(self, old_name: str, new_name: str) -> Track:
        """Rename a Track and cascade the rename across clips, modulations, and sidechains."""
        if old_name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ParameterValidationError("Track name cannot be empty")
        if new_name == old_name:
            return self.tracks[old_name]
        if new_name in self.tracks:
            raise ParameterValidationError(f"Track '{new_name}' already exists")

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
        for vca in self.vca_groups.values():
            vca.members = [
                (
                    new_name
                    if m == old_name
                    else (f"track:{new_name}" if m == f"track:{old_name}" else m)
                )
                for m in vca.members
            ]
        if old_name not in self.buses:
            for cm in getattr(self, "_cue_mixes", {}).values():
                if old_name in cm.sends:
                    rebuilt_sends = {}
                    for k, send_route in cm.sends.items():
                        if k == old_name:
                            if getattr(send_route, "target", None) == old_name:
                                send_route.target = new_name
                            rebuilt_sends[new_name] = send_route
                        else:
                            rebuilt_sends[k] = send_route
                    cm.sends = rebuilt_sends
        lc = getattr(self, "_listen_config", None)
        if lc is not None:
            if lc.target == f"track:{old_name}":
                lc.target = f"track:{new_name}"
            elif lc.target == old_name and old_name not in self.buses:
                lc.target = new_name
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
        """Attach a multi-out ``DrumKit`` in live ``PatternClip`` mode (``notes=None``) or static stem mode."""
        from vibewhl.assembly._session_multiout import add_drum_kit_impl

        return add_drum_kit_impl(
            cast("Session", self),
            name,
            kit,
            notes,
            default_bus=default_bus,
            parent_bus=parent_bus,
            per_pad=per_pad,
            create_buses=create_buses,
            gain_db=gain_db,
            pan=pan,
            tail_seconds=tail_seconds,
        )

    def add_take_lane(self, track_name: str, lane: Any) -> Any:
        """Attach a ``TakeLane`` to ``track_name`` on this session's playlist."""
        if track_name not in self.tracks:
            raise LookupValidationError(f"Track '{track_name}' not found.")
        return self.playlist.add_take_lane(track_name, lane)

    def add_clip(
        self,
        track_name: str | Clip | None = None,
        clip: Clip | str | None = None,
        *,
        track: str | None = None,
        isolate: bool = True,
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
            raise LookupValidationError(
                f"Unknown track '{resolved_track}'. Add it with add_track() first."
            )
        if isolate:
            resolved_clip = _mix_h._clone_clip_for_attachment(resolved_clip)
        return self.playlist.add_clip(resolved_track, resolved_clip)

    def remove_clip(self, track_name: str, clip: Clip | int) -> Clip:
        """Remove a clip (object or index) from a track's canonical Playlist lane."""
        if track_name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{track_name}'")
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
                raise ParameterValidationError(
                    "place_pattern() requires tracks=[...] for a single-track Pattern"
                )
            lane_to_track = {str(name): str(name) for name in tracks}

        placed: list[PatternClip] = []
        for lane_name, target_track in lane_to_track.items():
            if target_track not in self.tracks:
                raise LookupValidationError(
                    f"Unknown Track '{target_track}' in place_pattern()"
                )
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
            attached = self.add_clip(target_track, clip)
            assert isinstance(attached, PatternClip)
            placed.append(attached)
        return placed

    def _merged_clips(self, track: Track) -> list[Clip]:
        """Return sorted clips for `track` from the single canonical Playlist store."""
        if track._playlist is self.playlist:
            out = list(self.playlist.clips_by_track.get(track.name, []))
            out.sort(key=lambda c: float(c.start_beat))
            return out
        # Fallback for standalone Track objects inserted directly into session.tracks.
        seen: set[int] = set()
        out = []
        standalone_clips = track.__dict__.get("clips", [])
        for c in [*standalone_clips, *self.playlist.clips_by_track.get(track.name, [])]:
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
        out.sort(key=lambda c: float(c.start_beat))
        return out

    def _resolve_track_midi_events(
        self,
        track: Track,
        tl: Timeline,
        *,
        total_beats: float | None = None,
        clip_controllers: bool = False,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        """Resolve post-MIDI-FX note, CC, and pitch-bend events for ``track``."""
        limit = float(
            total_beats if total_beats is not None else tl.bars_to_beats(self.bars)
        )
        clip_ctrl = bool(clip_controllers)
        cache = getattr(self, "_render_midi_cache", None)
        cache_lock = getattr(self, "_render_midi_cache_lock", None) or nullcontext()
        cache_key = (track.name, round(limit, 9), clip_ctrl)
        if cache is not None:
            with cache_lock:
                if (hit := cache.get(cache_key)) is not None:
                    return hit

        sections = self.playlist.sections
        notes: list[NoteEvent] = []
        cc_events: list[CCEvent] = []
        pitch_bends: list[PitchBendEvent] = []
        for pc in _mix_h.collect_track_pattern_clips(
            self._merged_clips(track), self.playlist, track.name, tl
        ):
            if (
                pc.mute
                or float(pc.start_beat) >= limit
                or not sections.has_unmuted_overlap(
                    float(pc.start_beat), min(float(pc.end_beat), limit)
                )
            ):
                continue
            follow = bool(pc.follow_chords or track.follow_chords)
            n, cc, bends = expand_pattern_clip(
                pc,
                chord_lane=self.playlist.chord_lane if follow else None,
                follow_chords=follow,
                key_map=self.playlist.key_map,
                follow_key=bool(pc.follow_key or track.follow_key),
                key_mode=pc.key_mode if pc.follow_key else track.key_mode,
                track_name=track.name,
                meter_map=tl.meter_map,
            )
            n, cc, bends = filter_events_for_muted_sections(n, cc, bends, sections)
            notes.extend(e for e in n if float(e.start_beat) < limit)
            cc_events.extend(e for e in cc if not clip_ctrl or float(e.beat) < limit)
            pitch_bends.extend(
                e for e in bends if not clip_ctrl or float(e.beat) < limit
            )
        if notes:
            notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        if track.midi_fx is not None or track.articulation_map is not None:
            notes, cc_events, pitch_bends = apply_track_midi_post(
                track,
                notes,
                cc_events,
                pitch_bends,
                sections,
                self.playlist.key_map.key_at,
                limit,
                clip_ctrl,
            )
        result = (notes, cc_events, pitch_bends)
        if cache is not None:
            with cache_lock:
                cache[cache_key] = result
        return result

    def _assemble_track_source(
        self,
        track: Track,
        tl: Timeline,
        total: int,
        param_curves: dict[tuple[Any, ...], np.ndarray] | None = None,
        *,
        total_beats: float | None = None,
    ) -> AudioBuffer:
        """Sum legacy audio + instrument PatternClips + AudioClips into one fixed-size buffer."""
        if total <= 0:
            return AudioBuffer.silence(0)

        clips = self._merged_clips(track)
        pattern_clips = _mix_h.collect_track_pattern_clips(
            clips, self.playlist, track.name, tl
        )
        audio_clips = _mix_h.collect_track_audio_clips(
            clips, self.playlist, track.name, tl
        )
        acc = np.zeros((2, total), dtype=np.float32)

        if track.audio is not None:
            _mix_h.accumulate_buffer_into(acc, total, track.audio, track.offset_samples)

        total_beats_eff = float(
            total_beats if total_beats is not None else tl.bars_to_beats(self.bars)
        )
        sections = self.playlist.sections
        if any(
            not c.mute
            and float(c.start_beat) < total_beats_eff
            and sections.has_unmuted_overlap(
                float(c.start_beat), min(float(c.end_beat), total_beats_eff)
            )
            for c in pattern_clips
        ):
            if track.instrument is None:
                raise ParameterValidationError(
                    f"Track '{track.name}' has PatternClips but no instrument; "
                    "pass instrument= to add_track()/add_instrument_track()"
                )
            notes, cc_events, pitch_bends = self._resolve_track_midi_events(
                track, tl, total_beats=total_beats_eff
            )
            if notes:
                synth_automation: dict[str, Any] = (
                    {
                        str(extra): arr
                        for (kind, owner, cat, extra), arr in param_curves.items()
                        if kind == "track" and owner == track.name and cat == "synth"
                    }
                    if param_curves
                    else {}
                )
                session_tuning = self.tuning
                if session_tuning is None and (
                    isinstance(self.tuning_system, TuningProtocol)
                    or callable(self.tuning_system)
                ):
                    session_tuning = self.tuning_system

                for span_tuning, span_notes in _mix_h.split_notes_by_keymap_tuning(
                    notes, track.tuning, session_tuning, self.playlist.key_map
                ):
                    _mix_h.accumulate_buffer_into(
                        acc,
                        total,
                        render_instrument_notes(
                            track.instrument,
                            span_notes,
                            tl,
                            total_beats_eff,
                            cc_events=cc_events,
                            pitch_bends=pitch_bends,
                            param_automation=synth_automation or None,
                            tuning=span_tuning,
                        ),
                        track.offset_samples,
                    )

        if audio_clips:
            clips_buf = assemble_audio_clips(
                audio_clips,
                tl,
                total,
                overlap_mode=track.overlap_mode,
                section_muted=lambda c: (
                    not sections.has_unmuted_overlap(
                        float(c.start_beat),
                        min(float(c.end_beat_for(tl)), total_beats_eff),
                    )
                ),
            )
            _mix_h.accumulate_buffer_into(
                acc,
                total,
                mask_audio_for_muted_sections(
                    clips_buf, clip_start_beat=0.0, sections=sections, timeline=tl
                ),
                track.offset_samples,
            )

        return AudioBuffer(acc)
