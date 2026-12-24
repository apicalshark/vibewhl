"""LYNX-inspired Studio Workflow templates, smart role-to-preset mapper, and Piano Roll tools.

Provides reusable production helpers for every future `vibewhl` session:
- `create_studio_session`: pre-wired 4-bus + 2-aux studio console template (Drums, Bass,
  Keys, Leads + dark HPF/LPF Room Reverb aux & Ducked Dark Echo aux)
- `preset_for_role`: smart channel-name -> recommended (synth_preset, chain_preset, pan) mapper
- Piano Roll note tools: `chop_notes`, `flam_notes`
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vibewhl.assembly.session import Session
from vibewhl.core.meter import MeterMap
from vibewhl.core.midi_fx import chop_notes, flam_notes
from vibewhl.core.workflow import (
    _ROLE_MAP,  # noqa: F401
    RoleSpec,
    humanize_notes,
    preset_for_role,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.studio_chains import ducked_dark_echo, get_track_chain

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol

__all__ = [
    "RoleSpec",
    "chop_notes",
    "create_studio_session",
    "flam_notes",
    "humanize_notes",
    "preset_for_role",
]


def create_studio_session(
    *,
    bpm: float = 120.0,
    bars: float = 16.0,
    beats_per_bar: int = 4,
    title: str = "vibewhl studio session",
    genre: str | None = None,
    meter_map: MeterMap | None = None,
    tuning: TuningProtocol | Callable[[int], float] | None = None,
) -> Session:
    """Create a Session pre-wired with the canonical 4-bus + 2-aux studio console.

    Buses created:
    - `drums`: `tight_kit` chain (center, punchy transient shaper + 2.8 kHz de-harsh)
    - `bass`: `round_low` chain (center, mono below 140 Hz, warm low-end)
    - `keys`: `glass_keys` chain (clean 300 Hz / 2.8 kHz carve, stereo width)
    - `leads`: `wide_stage` chain (clean anti-harsh presence + stereo spread)

    Shared Aux Returns created:
    - `aux_room`: Dark HPF/LPF studio room reverb (200 Hz–5.0 kHz, zero mud/fizz)
    - `aux_echo`: Tempo-synced dark ducked ping-pong echo (280 Hz–5.5 kHz)

    If ``genre`` is provided (e.g. ``"jazz_lofi"``, ``"orchestral"``), ``aux_room``
    uses that genre palette's reverb preset.
    """
    reverb_preset = "tight_room"
    if genre is not None:
        from vibewhl.instruments.genres import get_genre_palette

        reverb_preset = get_genre_palette(genre).reverb_preset

    session = Session(
        bpm=bpm,
        bars=bars,
        beats_per_bar=beats_per_bar,
        title=title,
        meter_map=meter_map,
        tuning=tuning,
    )
    session.add_bus("drums", fx=get_track_chain("tight_kit", bpm=bpm))
    session.add_bus("bass", fx=get_track_chain("round_low", bpm=bpm))
    session.add_bus("keys", fx=get_track_chain("glass_keys", bpm=bpm), pan=-0.10)
    session.add_bus("leads", fx=get_track_chain("wide_stage", bpm=bpm), pan=0.12)

    session.add_aux(
        "aux_room",
        fx=FXChain().convolution_reverb(
            preset=reverb_preset,
            rt60_sec=1.3,
            pre_delay_ms=18.0,
            wet=1.0,
            dry=0.0,
            hp_hz=200.0,
            lp_hz=5000.0,
        ),
        fader_db=-6.0,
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
        fader_db=-8.0,
    )
    return session
