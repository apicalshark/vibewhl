"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 4x True-Peak Mastering
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vibewhl.core.automation import (
    AutomationLane,
    apply_pan_automation,
    apply_volume_automation,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus, resolve_master_look
from vibewhl.fx.routing import sidechain_duck


@dataclass
class Track:
    """An isolated musical lane within a Session with a full studio channel strip."""

    name: str
    audio: AudioBuffer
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
        audio: AudioBuffer,
        *,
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
        )
        self.tracks[name] = track
        return track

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

    def inspect(self) -> dict[str, Any]:
        """Return a structured console summary (inspired by studio console's session.inspect)."""
        return {
            "title": self.title,
            "bpm": self.bpm,
            "bars": self.bars,
            "beats_per_bar": self.beats_per_bar,
            "duration_seconds": self.timeline.bars_to_seconds(self.bars),
            "tracks": {
                name: {
                    "gain_db": t.gain_db,
                    "pan": t.pan,
                    "width": t.width,
                    "bus": t.bus,
                    "sends": dict(t.sends),
                    "mute": t.mute,
                    "solo": t.solo,
                    "has_volume_automation": t.volume_automation is not None,
                    "has_pan_automation": t.pan_automation is not None,
                }
                for name, t in self.tracks.items()
            },
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "gain_db": b.gain_db,
                    "pan": b.pan,
                    "width": b.width,
                    "sends": dict(b.sends),
                    "mute": b.mute,
                }
                for name, b in self.buses.items()
            },
            "sidechains": [
                {"target": s.target, "trigger": s.trigger, "ratio": s.ratio}
                for s in self.sidechains
            ],
        }

    def render(
        self,
        out_dir: str | Path,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | None = None,
    ) -> RenderBundle:
        """Render all tracks, buses, aux returns, automation, sidechains, and master bus."""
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
            aligned = (
                AudioBuffer.silence(total)
                .mix(
                    track.audio,
                    offset_samples=track.offset_samples,
                    gain_db=track.gain_db,
                )
                .pad_or_trim(total)
            )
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
        mix_path = mix_mastered.save_wav(out_root / "mix.wav")

        return RenderBundle(
            mix=mix_mastered,
            stems=rendered_stems,
            mix_path=mix_path,
            stems_dir=stems_dir,
            bus_stems=rendered_buses,
        )
