"""LYNX-inspired Studio Workflow templates, smart role-to-preset mapper, and Piano Roll tools.

Provides reusable production helpers for every future `vibewhl` session:
- `create_studio_session`: pre-wired 4-bus + 2-aux studio console template (Drums, Bass,
  Keys, Leads + dark HPF/LPF Room Reverb aux & Ducked Dark Echo aux)
- `preset_for_role`: smart channel-name -> recommended (synth_preset, chain_preset, pan) mapper
- Piano Roll note tools: `chop_notes`, `flam_notes`, `humanize_notes`
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from vibewhl.core.meter import MeterMap
from vibewhl.core.session import Session
from vibewhl.core.timeline import NoteEvent
from vibewhl.fx.chain import FXChain
from vibewhl.fx.studio_chains import ducked_dark_echo, get_channel_chain

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol


@dataclass(frozen=True)
class RoleSpec:
    """Recommended instrument, channel FX chain, bus, and pan for a musical role."""

    role: str
    synth_preset: str
    chain_preset: str
    bus: str
    pan: float = 0.0


_ROLE_MAP: tuple[tuple[tuple[str, ...], RoleSpec], ...] = (
    (
        ("sub", "808"),
        RoleSpec("sub", "sub_bass", "sub_glue", "bass", 0.0),
    ),
    (
        ("reese",),
        RoleSpec("reese", "lynx_reese", "round_low", "bass", 0.0),
    ),
    (
        ("bass",),
        RoleSpec("bass", "grit_saw_bass", "round_low", "bass", 0.0),
    ),
    (
        ("piano", "keys", "epiano", "rhodes"),
        RoleSpec("keys", "rave_piano", "glass_keys", "keys", -0.12),
    ),
    (
        ("pad", "strings", "choir", "juno"),
        RoleSpec("pad", "lynx_pad", "soft_felt", "keys", 0.0),
    ),
    (
        ("bell", "celesta", "music_box", "mallet", "marimba", "glock"),
        RoleSpec("bell", "lynx_bell", "glass_keys", "leads", 0.16),
    ),
    (
        ("pluck", "arp", "chip"),
        RoleSpec("pluck", "lynx_pluck", "wide_stage", "leads", 0.14),
    ),
    (
        ("guitar", "gtr"),
        RoleSpec("guitar", "overdrive_guitar", "growl", "keys", 0.0),
    ),
    (
        ("supersaw", "saw", "lead", "melody", "vocal"),
        RoleSpec("lead", "lynx_lead", "wide_stage", "leads", 0.15),
    ),
)


def preset_for_role(channel_name: str) -> RoleSpec:
    """Map a musical track/channel name to a smooth anti-harshness RoleSpec."""
    low = channel_name.strip().lower()
    for keywords, spec in _ROLE_MAP:
        if any(k in low for k in keywords):
            return spec
    return RoleSpec("lead", "lynx_lead", "wide_stage", "leads", 0.0)


def create_studio_session(
    *,
    bpm: float = 120.0,
    bars: float = 16.0,
    beats_per_bar: int = 4,
    title: str = "vibewhl studio session",
    meter_map: MeterMap | None = None,
    tuning: TuningProtocol | Callable[[int], float] | None = None,
) -> Session:
    """Create a Session pre-wired with the LYNX-inspired 4-bus + 2-aux anti-harshness console.

    Buses created:
    - `drums`: `tight_kit` chain (center, punchy transient shaper + 2.8 kHz de-harsh)
    - `bass`: `round_low` chain (center, mono below 140 Hz, warm low-end)
    - `keys`: `glass_keys` chain (clean 300 Hz / 2.8 kHz carve, stereo width)
    - `leads`: `wide_stage` chain (clean anti-harsh presence + stereo spread)

    Shared Aux Returns created:
    - `aux_room`: Dark HPF/LPF studio room reverb (200 Hz–5.0 kHz, zero mud/fizz)
    - `aux_echo`: Tempo-synced dark ducked ping-pong echo (280 Hz–5.5 kHz)
    """
    session = Session(
        bpm=bpm,
        bars=bars,
        beats_per_bar=beats_per_bar,
        title=title,
        meter_map=meter_map,
        tuning=tuning,
    )
    session.add_bus("drums", fx=get_channel_chain("tight_kit", bpm=bpm))
    session.add_bus("bass", fx=get_channel_chain("round_low", bpm=bpm))
    session.add_bus("keys", fx=get_channel_chain("glass_keys", bpm=bpm), pan=-0.10)
    session.add_bus("leads", fx=get_channel_chain("wide_stage", bpm=bpm), pan=0.12)

    session.add_aux(
        "aux_room",
        fx=FXChain().convolution_reverb(
            preset="tight_room",
            rt60_sec=1.3,
            pre_delay_ms=18.0,
            wet=1.0,
            dry=0.0,
            hp_hz=200.0,
            lp_hz=5000.0,
        ),
        gain_db=-6.0,
    )
    session.add_aux(
        "aux_echo",
        fx=FXChain().add_stage(
            lambda b: ducked_dark_echo(
                b,
                bpm=bpm,
                note="4n",
                feedback=0.35,
                mix=1.0,
                hp_hz=280.0,
                lp_hz=5500.0,
                duck_amount=0.45,
                wet_only=True,
            )
        ),
        gain_db=-8.0,
    )
    return session


# ------------------------------------------------------------------ Piano Roll Note Tools


def chop_notes(
    notes: Sequence[NoteEvent],
    *,
    step_beats: float = 0.25,
    gate: float = 0.85,
) -> list[NoteEvent]:
    """Slice each NoteEvent into rhythmic equal-length sub-notes (Piano Roll Chop tool)."""
    step = max(1e-4, float(step_beats))
    g = float(np.clip(gate, 0.1, 1.0))
    out: list[NoteEvent] = []
    for n in notes:
        t = n.start_beat
        end = n.start_beat + n.duration_beats
        while t < end - 1e-6:
            dur = min(step, end - t) * g
            out.append(
                n.model_copy(deep=True, update={"start_beat": t, "duration_beats": dur})
            )
            t += step
    return out


def flam_notes(
    notes: Sequence[NoteEvent],
    *,
    offset_beats: float = 0.04,
    grace_velocity_scale: float = 0.62,
) -> list[NoteEvent]:
    """Prepend a softer grace note before each note (Piano Roll Flam tool)."""
    off = max(0.005, float(offset_beats))
    scale = float(np.clip(grace_velocity_scale, 0.1, 1.0))
    out: list[NoteEvent] = []
    for n in notes:
        g_start = max(0.0, n.start_beat - off)
        g_vel = max(1, min(127, round(n.velocity * scale)))
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "start_beat": g_start,
                    "duration_beats": off * 0.9,
                    "velocity": g_vel,
                },
            )
        )
        out.append(n)
    return sorted(out, key=lambda e: (e.start_beat, e.pitch))


def humanize_notes(
    notes: Sequence[NoteEvent],
    *,
    timing_beats: float = 0.015,
    velocity_range: int = 8,
    seed: int = 42,
) -> list[NoteEvent]:
    """Apply deterministic micro-timing and velocity humanization (Piano Roll Humanize tool)."""
    rng = np.random.default_rng(seed)
    out: list[NoteEvent] = []
    for n in notes:
        dt = float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
        dv = int(rng.integers(-velocity_range, velocity_range + 1)) if velocity_range > 0 else 0
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "start_beat": max(0.0, n.start_beat + dt),
                    "velocity": max(1, min(127, n.velocity + dv)),
                },
            )
        )
    return out
