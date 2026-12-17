"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 4x True-Peak Mastering
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vibewhl.core.automation import (
    AutomationLane,
    AutomationPoint,
    apply_pan_automation,
    apply_volume_automation,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    Clip,
    PatternClip,
    Playlist,
    clip_summary,
    expand_pattern_clip,
    render_instrument_notes,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus, resolve_master_look
from vibewhl.fx.routing import sidechain_duck


@dataclass
class Track:
    """An isolated musical lane within a Session with a full studio channel strip.

    Source may be a pre-rendered `audio` buffer (v1/v2 backward compatible),
    an `instrument` rendered from PatternClips in `clips`, an audio-clip
    lane in `clips`, or any combination (summed). Always emits one Stem.
    """

    name: str
    audio: AudioBuffer | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    width: float = 1.0
    phase_invert: bool = False
    offset_samples: int = 0
    fx: FXChain | None = None
    bus: str = "master"
    sends: dict[str, float] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    pan_automation: AutomationLane | None = None
    mute: bool = False
    solo: bool = False
    instrument: Any | None = None
    clips: list[Clip] = field(default_factory=list)
    follow_chords: bool = False


@dataclass
class Bus:
    """A shared audio path that sums Tracks (submix) or Aux sends for collective processing."""

    name: str
    fx: FXChain | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    width: float = 1.0
    sends: dict[str, float] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    is_aux: bool = False
    mute: bool = False


@dataclass
class SidechainRoute:
    """A Sidechain Route where `trigger` (Track or Bus) modulates `target` (Track or Bus)."""

    target: str
    trigger: str
    threshold_db: float = -24.0
    ratio: float = 6.0
    attack_ms: float = 5.0
    release_ms: float = 120.0


@dataclass
class RenderBundle:
    """Audio output emitted by Session.render()."""

    mix: AudioBuffer
    stems: dict[str, AudioBuffer]
    mix_path: Path
    stems_dir: Path
    bus_stems: dict[str, AudioBuffer] = field(default_factory=dict)


@dataclass
class Session:
    """Coordinates Timeline, Tracks, Buses, Aux Returns, Sidechains, Automation, and Mastering."""

    bpm: float = 120.0
    bars: float = 8.0
    beats_per_bar: int = 4
    title: str = "vibewhl session"
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    tracks: dict[str, Track] = field(default_factory=dict)
    buses: dict[str, Bus] = field(default_factory=dict)
    sidechains: list[SidechainRoute] = field(default_factory=list)
    master_fx: FXChain | None = None
    post_master_fx: FXChain | None = None
    playlist: Playlist = field(default_factory=Playlist)

    @property
    def timeline(self) -> Timeline:
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
        )

    @property
    def total_samples(self) -> int:
        return self.timeline.bars_to_samples(self.bars)

    def add_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        gain_db: float = 0.0,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        offset_beats: float = 0.0,
        fx: FXChain | None = None,
        bus: str = "master",
        sends: dict[str, float] | None = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        mute: bool = False,
        solo: bool = False,
    ) -> Track:
        """Add a Track from a pre-rendered buffer (v1/v2), an instrument, and/or clips.

        Backward compatible: ``add_track(name, audio_buffer)`` is unchanged.
        An instrument passed positionally (any object with ``render(notes, ...)``)
        is treated as ``instrument=``. ``pattern=`` wraps a Pattern/notes in a
        PatternClip at beat 0. At least one source is required.
        """
        if audio is not None and not isinstance(audio, AudioBuffer):
            if callable(getattr(audio, "render", None)):
                if instrument is not None:
                    raise TypeError("add_track(): pass the instrument either positionally or as instrument=")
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
                raise TypeError(f"add_track() clips must be Clip instances, got {type(c).__name__}")
        if pattern is not None:
            pat = pattern if isinstance(pattern, Pattern) else Pattern(notes=list(pattern))
            clip_list.append(PatternClip(pattern=pat, start_beat=0.0))
        if audio is None and instrument is None and not clip_list:
            raise ValueError("add_track() requires an audio buffer, instrument, pattern, or clips")
        offset_samples = self.timeline.beats_to_samples(offset_beats)
        track = Track(
            name=name,
            audio=audio,
            gain_db=gain_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            offset_samples=offset_samples,
            fx=fx,
            bus=bus,
            sends=dict(sends or {}),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            mute=mute,
            solo=solo,
            instrument=instrument,
            clips=clip_list,
            follow_chords=follow_chords,
        )
        self.tracks[name] = track
        # Register clips on the Session playlist too (render/inspect merge both
        # views deduped by identity). Re-adding a name replaces its old clips.
        self.playlist.clips_by_track[name] = list(clip_list)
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
            name, instrument=instrument, pattern=pattern, clips=clips, follow_chords=follow_chords, **kwargs
        )

    def add_clip(self, track_name: str, clip: Clip) -> Clip:
        """Place a clip on a track's Playlist lane (track must exist)."""
        if track_name not in self.tracks:
            raise KeyError(f"Unknown track '{track_name}'. Add it with add_track() first.")
        return self.playlist.add_clip(track_name, clip)

    def _merged_clips(self, track: Track) -> list[Clip]:
        """Track.clips + playlist clips for the track, deduped by identity, sorted."""
        seen: set[int] = set()
        out: list[Clip] = []
        for c in [*track.clips, *self.playlist.clips_by_track.get(track.name, [])]:
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
        out.sort(key=lambda c: float(c.start_beat))
        return out

    def _assemble_track_source(self, track: Track, tl: Timeline, total: int) -> AudioBuffer:
        """Sum legacy audio + instrument PatternClips + AudioClips into one pre-strip buffer."""
        clips = self._merged_clips(track)
        pattern_clips = [c for c in clips if isinstance(c, PatternClip)]
        audio_clips = [c for c in clips if isinstance(c, AudioClip)]

        def _section_muted(clip: Clip) -> bool:
            return self.playlist.sections.is_muted_at(float(clip.start_beat))

        buf = AudioBuffer.silence(total)
        if track.audio is not None:
            buf = buf.mix(track.audio, offset_samples=track.offset_samples)

        live_pattern_clips = [c for c in pattern_clips if not c.mute and not _section_muted(c)]
        if live_pattern_clips:
            if track.instrument is None:
                raise ValueError(
                    f"Track '{track.name}' has PatternClips but no instrument; "
                    "pass instrument= to add_track()/add_instrument_track()"
                )
            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                )
                notes.extend(n)
                cc_events.extend(cc)
                pitch_bends.extend(bends)
            notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
            total_beats = float(self.bars) * float(tl.beats_per_bar)
            rendered = render_instrument_notes(
                track.instrument, notes, tl, total_beats, cc_events=cc_events, pitch_bends=pitch_bends
            )
            buf = buf.mix(rendered)

        for ac in audio_clips:
            if ac.mute or _section_muted(ac):
                continue
            seg = ac.render_segment(tl)
            buf = buf.mix(seg, offset_samples=tl.beats_to_samples(float(ac.start_beat)))

        if abs(track.gain_db) > 1e-12:
            buf = buf.apply_gain_db(track.gain_db)
        return buf.pad_or_trim(total)

    def add_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        gain_db: float = 0.0,
        pan: float = 0.0,
        width: float = 1.0,
        sends: dict[str, float] | None = None,
        volume_automation: AutomationLane | None = None,
        mute: bool = False,
    ) -> Bus:
        """Create a submix Bus that sums any Track with `bus=name`."""
        bus = Bus(
            name=name,
            fx=fx,
            gain_db=gain_db,
            pan=pan,
            width=width,
            sends=dict(sends or {}),
            volume_automation=volume_automation,
            is_aux=False,
            mute=mute,
        )
        self.buses[name] = bus
        return bus

    def add_aux(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        gain_db: float = 0.0,
        volume_automation: AutomationLane | None = None,
        mute: bool = False,
    ) -> Bus:
        """Create a shared Send/Return Aux Bus (e.g., Concert Hall Reverb, Ping-Pong Delay)."""
        aux = Bus(
            name=name,
            fx=fx,
            gain_db=gain_db,
            volume_automation=volume_automation,
            is_aux=True,
            mute=mute,
        )
        self.buses[name] = aux
        return aux

    def add_sidechain(
        self,
        *,
        target: str,
        trigger: str,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
    ) -> SidechainRoute:
        route = SidechainRoute(
            target=target,
            trigger=trigger,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
        )
        self.sidechains.append(route)
        return route

    @staticmethod
    def _fx_stage_names(chain: FXChain | None) -> list[str]:
        if chain is None:
            return []
        names: list[str] = []
        for stage in getattr(chain, "_stages", []):
            nm = getattr(stage, "__name__", None)
            names.append(nm if nm and nm != "<lambda>" else type(stage).__name__)
        return names

    def inspect(self) -> dict[str, Any]:
        """Return a structured, read-only session summary (ADR 0008 introspection).

        Covers Timeline/tempo, Meter Map (current beats_per_bar; changes land
        in Phase 5), Tuning System (12-TET default until Phase 5), Tracks with
        instruments/clips/FX stages, Playlist clips/Sections/Chord Lane, and
        Bus/Aux routing with sidechains. Existing keys are preserved.
        """
        tl = self.timeline
        tracks: dict[str, Any] = {}
        for name, t in self.tracks.items():
            tracks[name] = {
                "gain_db": t.gain_db,
                "pan": t.pan,
                "width": t.width,
                "bus": t.bus,
                "sends": dict(t.sends),
                "mute": t.mute,
                "solo": t.solo,
                "has_volume_automation": t.volume_automation is not None,
                "has_pan_automation": t.pan_automation is not None,
                "offset_samples": t.offset_samples,
                "phase_invert": t.phase_invert,
                "fx_stages": self._fx_stage_names(t.fx),
                "instrument": type(t.instrument).__name__ if t.instrument is not None else None,
                "has_audio": t.audio is not None,
                "follow_chords": t.follow_chords,
                "clips": [clip_summary(c, tl) for c in self._merged_clips(t)],
            }
        playlist_clips: dict[str, Any] = {
            track_name: [clip_summary(c, tl) for c in clips]
            for track_name, clips in self.playlist.clips_by_track.items()
        }
        # Tracks may own clips not registered on the playlist (direct Track.clips appends).
        for name, t in self.tracks.items():
            merged = [clip_summary(c, tl) for c in self._merged_clips(t)]
            if merged:
                playlist_clips[name] = merged
        return {
            "title": self.title,
            "bpm": self.bpm,
            "bars": self.bars,
            "beats_per_bar": self.beats_per_bar,
            "duration_seconds": tl.bars_to_seconds(self.bars),
            "tempo_points": [list(p) for p in self.tempo_points],
            "total_samples": self.total_samples,
            "timeline": {
                "bpm": self.bpm,
                "beats_per_bar": self.beats_per_bar,
                "tempo_points": [list(p) for p in self.tempo_points],
                "duration_seconds": tl.bars_to_seconds(self.bars),
                "total_samples": self.total_samples,
            },
            "meter_map": {"beats_per_bar": self.beats_per_bar, "changes": []},
            "tuning_system": {"name": "12-TET", "status": "default"},
            "tracks": tracks,
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "gain_db": b.gain_db,
                    "pan": b.pan,
                    "width": b.width,
                    "sends": dict(b.sends),
                    "mute": b.mute,
                    "fx_stages": self._fx_stage_names(b.fx),
                }
                for name, b in self.buses.items()
            },
            "sidechains": [
                {"target": s.target, "trigger": s.trigger, "ratio": s.ratio}
                for s in self.sidechains
            ],
            "master_fx_stages": self._fx_stage_names(self.master_fx),
            "post_master_fx_stages": self._fx_stage_names(self.post_master_fx),
            "playlist": {
                "clips": playlist_clips,
                "sections": [
                    {
                        "name": s.name,
                        "start_beat": float(s.start_beat),
                        "length_beats": float(s.length_beats),
                        "end_beat": float(s.end_beat),
                        "mute": bool(s.mute),
                    }
                    for s in self.playlist.sections.sections
                ],
                "chord_lane": [
                    {
                        "start_beat": float(b.start_beat),
                        "duration_beats": float(b.duration_beats),
                        "end_beat": float(b.end_beat),
                        "chord": b.chord.symbol if hasattr(b.chord, "symbol") else str(b.chord),
                    }
                    for b in self.playlist.chord_lane.blocks
                ],
            },
        }

    def render(
        self,
        out_dir: str | Path,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | None = None,
        post_master_fx: FXChain | None = None,
    ) -> RenderBundle:
        """Render all tracks, buses, aux returns, automation, sidechains, and master bus.

        ``post_master_fx`` (kwarg overrides the ``Session.post_master_fx`` field) runs
        *after* LUFS/true-peak mastering -- e.g. ``FXChain().hard_cut(...)`` to gate
        reverb/limiter tails to exact digital silence. Because nothing limits after
        it, only attenuating stages (cuts/fades) preserve the ceiling guarantee.
        ``mix.wav`` is staged to a temp file in the output dir and atomically
        ``os.replace``-d into place, so an unprocessed mix never appears at the
        final path.
        """
        # Validate master_look before mutating out_dir or writing stems
        resolved_look = resolve_master_look(master_look)

        out_root = Path(out_dir)
        stems_dir = out_root / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)

        tl = self.timeline
        total = self.total_samples
        any_solo = any(t.solo for t in self.tracks.values())
        rendered_stems: dict[str, AudioBuffer] = {}

        # 1. Process each Track channel strip (align -> FX -> phase -> width -> pan -> automation)
        for name, track in self.tracks.items():
            if track.mute or (any_solo and not track.solo):
                continue
            aligned = self._assemble_track_source(track, tl, total)
            if track.fx is not None:
                aligned = track.fx.process(aligned).pad_or_trim(total)
            if track.phase_invert:
                aligned = AudioBuffer(-aligned.data)
            if abs(track.width - 1.0) > 1e-6:
                aligned = aligned.apply_width(track.width)
            if track.pan_automation is not None:
                aligned = apply_pan_automation(aligned, track.pan_automation, tl)
            elif abs(track.pan) > 1e-6:
                aligned = aligned.apply_pan(track.pan)
            if track.volume_automation is not None:
                aligned = apply_volume_automation(aligned, track.volume_automation, tl)
            # Playlist AutomationClips (clip-relative lanes shifted to absolute beats)
            for ac in self._merged_clips(track):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                if self.playlist.sections.is_muted_at(float(ac.start_beat)):
                    continue
                lane = AutomationLane(
                    points=[
                        AutomationPoint(beat=p.beat + float(ac.start_beat), value=p.value)
                        for p in ac.lane.points
                        if 0.0 <= p.beat <= float(ac.length_beats)
                    ],
                    curve=ac.lane.curve,
                )
                if not lane.points:
                    continue
                target = ac.target.strip().lower()
                if (
                    target in ("volume", "gain", "volume_db") or target.endswith(("volume", "gain")) or ac.target == name
                ):
                    aligned = apply_volume_automation(aligned, lane, tl)
                elif target == "pan" or target.endswith(("_pan", ".pan")):
                    aligned = apply_pan_automation(aligned, lane, tl)
                else:
                    raise ValueError(
                        f"AutomationClip target '{ac.target}' on track '{name}' is not "
                        "'volume'/'gain'/'pan'/track-name (Phase 2 universal targets not yet available)"
                    )
            rendered_stems[name] = aligned

        # 2. Track-level Sidechain Routes
        for route in self.sidechains:
            if route.target in rendered_stems and route.trigger in rendered_stems:
                rendered_stems[route.target] = sidechain_duck(
                    target=rendered_stems[route.target],
                    trigger=rendered_stems[route.trigger],
                    threshold_db=route.threshold_db,
                    ratio=route.ratio,
                    attack_ms=route.attack_ms,
                    release_ms=route.release_ms,
                ).pad_or_trim(total)

        # 3. Save isolated Track stems & accumulate into Submix Buses / Aux Sends / Master
        bus_accum: dict[str, AudioBuffer] = {
            b_name: AudioBuffer.silence(total) for b_name in self.buses
        }
        mix_raw = AudioBuffer.silence(total)

        for name, stem in rendered_stems.items():
            stem.save_wav(stems_dir / f"{name}.wav")
            track = self.tracks[name]

            # Post-fader sends to Aux buses
            for aux_name, send_db in track.sends.items():
                if aux_name in bus_accum and not self.buses[aux_name].mute:
                    bus_accum[aux_name] = bus_accum[aux_name].mix(stem, gain_db=send_db)

            # Route to Submix Bus or directly to Master
            if track.bus != "master" and track.bus in self.buses and not self.buses[track.bus].is_aux:
                bus_accum[track.bus] = bus_accum[track.bus].mix(stem)
            else:
                mix_raw = mix_raw.mix(stem)

        # 4. Process Submix Buses (non-aux) -> feed Aux sends -> apply Bus-level sidechains
        rendered_buses: dict[str, AudioBuffer] = {}
        for b_name, bus in self.buses.items():
            if bus.is_aux or bus.mute:
                continue
            b_buf = bus_accum[b_name]
            if bus.fx is not None:
                b_buf = bus.fx.process(b_buf).pad_or_trim(total)
            if abs(bus.width - 1.0) > 1e-6:
                b_buf = b_buf.apply_width(bus.width)
            if abs(bus.pan) > 1e-6:
                b_buf = b_buf.apply_pan(bus.pan)
            if abs(bus.gain_db) > 1e-6:
                b_buf = b_buf.apply_gain_db(bus.gain_db)
            if bus.volume_automation is not None:
                b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)
            rendered_buses[b_name] = b_buf

            for aux_name, send_db in bus.sends.items():
                if aux_name in bus_accum and not self.buses[aux_name].mute:
                    bus_accum[aux_name] = bus_accum[aux_name].mix(b_buf, gain_db=send_db)

        # Bus-level Sidechain Routes (e.g. duck entire "inst" bus against "vocals" or "drums")
        all_sources = {**rendered_stems, **rendered_buses}
        for route in self.sidechains:
            if route.target in rendered_buses and route.trigger in all_sources:
                rendered_buses[route.target] = sidechain_duck(
                    target=rendered_buses[route.target],
                    trigger=all_sources[route.trigger],
                    threshold_db=route.threshold_db,
                    ratio=route.ratio,
                    attack_ms=route.attack_ms,
                    release_ms=route.release_ms,
                ).pad_or_trim(total)

        for b_buf in rendered_buses.values():
            mix_raw = mix_raw.mix(b_buf)

        # 5. Process Shared Aux Return Buses (Reverb, Delay, Parallel Crush) -> Master
        for b_name, bus in self.buses.items():
            if not bus.is_aux or bus.mute:
                continue
            aux_buf = bus_accum[b_name]
            if bus.fx is not None:
                aux_buf = bus.fx.process(aux_buf).pad_or_trim(total)
            if abs(bus.gain_db) > 1e-6:
                aux_buf = aux_buf.apply_gain_db(bus.gain_db)
            if bus.volume_automation is not None:
                aux_buf = apply_volume_automation(aux_buf, bus.volume_automation, tl)
            rendered_buses[b_name] = aux_buf
            mix_raw = mix_raw.mix(aux_buf)

        # 6. Optional Pre-Master Bus FX + Iterative LUFS & 4x True-Peak Mastering
        if self.master_fx is not None:
            mix_raw = self.master_fx.process(mix_raw).pad_or_trim(total)

        mix_mastered = master_bus(
            mix_raw,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            look=resolved_look,
        )
        effective_post = post_master_fx if post_master_fx is not None else self.post_master_fx
        if effective_post is not None:
            mix_mastered = effective_post.process(mix_mastered).pad_or_trim(total)

        # Atomic mix.wav publish: stage beside the target, then os.replace.
        final_mix_path = out_root / "mix.wav"
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".mix-", suffix=".wav", dir=str(out_root))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            mix_mastered.save_wav(tmp_path)
            os.replace(tmp_path, final_mix_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        mix_path = final_mix_path

        return RenderBundle(
            mix=mix_mastered,
            stems=rendered_stems,
            mix_path=mix_path,
            stems_dir=stems_dir,
            bus_stems=rendered_buses,
        )
