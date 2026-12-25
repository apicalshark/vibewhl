"""Circus Rave / Happy Hardcore / Denpa 185 BPM Ultimate Benchmark.

117 bars, 4/4, 185 BPM constant (~2:32), pure instrumental:
  1. Intro (8 bars, Db Major): 0.5s metal friction riser cold open -> manic circus supersaw -> HPF sweep + Cartoon Pop
  2. Verse 1 (16 bars, Bb Minor): ultra-dry mechanical staccato piano, chopped L/R guitar, pluck bass, calliope, cartoon SFX gaps -> 16th hats + 8-bit arp -> hard mute
  3. Pre-Chorus 1 (8 bars, Bb Minor -> Ab7): wide pad + swelling piano -> 8th/16th/32nd snare/kick roll + risers -> Bar 8 vacuum silence + reverse suck
  4. Chorus 1 (16 bars, Db Major): Marusa progression (GbM7 -> F7 -> Bbm7 -> Db7), 100% wide supersaws, octave dual leads, glitch stutter fill
  5. Interlude (8 bars, Db Major): 8-bit chiptune square lead, Jersey Club bouncy kick, clock ticking, Quiz Ding-Dong + Boing, power-down glitch
  6. Verse 2 (20 bars, Bb Minor): Half-time (92.5 BPM feel), auto-panned eerie music box, coin clinks, Bars 9-10 Vinyl Brake / Tape Stop, Bars 11-20 dark pad + rumble + bitcrush
  7. Bridge (16 bars, Bb Minor -> A7 pivot): piercing Warning Siren / Buzzer -> narrow radio BPF mechanical 4/4 -> gradual BPF open -> 32nd roll + A7 pivot -> hard silence
  8. Final Chorus (16 bars, D Major +1 semitone): transposed Marusa, screaming D6 synth, relentless crash/ride wall, synth bus tube saturation, glitch stutters
  9. Outro (9 bars, D Major): transposed Intro circus riff + SFX chaos -> Bar 9 Beat 1 massive D Major tutti hit + sub drop -> <50ms hard cut to absolute -inf dB silence

Run:
    uv run python examples/circus_rave_benchmark.py
"""

from __future__ import annotations

import gc
import math
import shutil
from pathlib import Path

import numpy as np
import pyloudnorm as pyln

import vibewhl  # noqa: F401
from vibewhl import (
    SAMPLE_RATE,
    SFX,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    Chord,
    DrumKit,
    FXChain,
    NoteEvent,
    Session,
    StudioBundle,
    Synth,
    Timeline,
    measure_true_peak_dbtp,
    note_to_midi,
)
from vibewhl.assembly import RenderTask, render_tasks_parallel
from vibewhl.core.timeline import sustain_pedal_events
from vibewhl.fx.studio_chains import (
    de_harsh_eq,
    ducked_dark_echo,
    get_track_chain,
    goal_knob,
)
from vibewhl.instruments.foley import (
    boing,
    cartoon_pop,
    clock_tick,
    coin_pendulum,
    metal_friction_riser,
    pitch_up_sweep,
    power_down_glitch,
    quiz_correct,
    quiz_wrong,
    reverse_crash,
    reverse_suck,
    slide_whistle,
    squeaky_toy,
    white_noise_downlifter,
    white_noise_riser,
)
from vibewhl.instruments.sfz import clear_sfz_caches

BPM = 185.0
BEATS_PER_BAR = 4
PRE_ROLL_BEATS = 2.0  # 0.649s cold-open pre-roll for the 0.5s metal friction riser
MUSICAL_BARS = 117
TOTAL_BARS = MUSICAL_BARS + (PRE_ROLL_BEATS / BEATS_PER_BAR)  # 117.5 bars (~152.4s)
OUT_DIR = Path("outputs/circus_rave_benchmark")


# Section start bars (0-indexed musical bars)
INTRO_BAR = 0
V1_BAR = 8
PRE1_BAR = 24
CH1_BAR = 32
INT_BAR = 48
V2_BAR = 56
BR_BAR = 76
CH2_BAR = 92
OUT_BAR = 108

# Drum MIDI pad mapping
KICK = 36
SNARE = 38
CLAP = 39
CHH = 42
OHH = 46
CRASH = 49
RIDE = 51
PERC = 37


def b(bar: float, beat: float = 0.0) -> float:
    """Convert 0-indexed musical (bar, beat) to absolute session beat."""
    return PRE_ROLL_BEATS + bar * 4.0 + beat


def place(
    clips: list[AudioClip],
    clip: AudioBuffer,
    _tl: Timeline,
    start_beat: float,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Append a one-shot AudioBuffer onto an AudioClip lane at `start_beat`."""
    if clip.num_samples == 0:
        return
    clips.append(
        AudioClip(
            source=clip,
            start_beat=max(0.0, float(start_beat)),
            gain_db=20.0 * math.log10(max(float(gain), 1e-6)),
            pan=float(np.clip(pan, -1.0, 1.0)),
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            declick=False,
        )
    )


def _circus_riff_melody(start_bar: int, transpose: int = 0) -> list[NoteEvent]:
    """Iconic 8-bar manic circus supersaw melody with chromatic passing notes & glide feel."""
    # (bar_offset, beat, pitch_name, dur, vel)
    raw = [
        # Bar 0 (Gb): manic chromatic neighbor bounce
        (0, 0.00, "Bb5", 0.48, 118),
        (0, 0.50, "A5", 0.24, 108),
        (0, 0.75, "Bb5", 0.24, 114),
        (0, 1.00, "Db6", 0.48, 122),
        (0, 1.50, "Bb5", 0.45, 114),
        (0, 2.00, "Gb5", 0.48, 112),
        (0, 2.50, "F5", 0.48, 110),
        (0, 3.00, "Gb5", 0.48, 114),
        (0, 3.50, "Ab5", 0.48, 118),
        # Bar 1 (Ab)
        (1, 0.00, "C6", 0.48, 120),
        (1, 0.50, "B5", 0.24, 110),
        (1, 0.75, "C6", 0.24, 116),
        (1, 1.00, "Eb6", 0.48, 124),
        (1, 1.50, "C6", 0.45, 114),
        (1, 2.00, "Ab5", 0.48, 112),
        (1, 2.50, "G5", 0.48, 110),
        (1, 3.00, "Ab5", 0.48, 116),
        (1, 3.50, "Bb5", 0.48, 120),
        # Bar 2 (F7/A): carnival diminished/dominant climb with A natural!
        (2, 0.00, "C6", 0.48, 122),
        (2, 0.50, "A5", 0.48, 116),
        (2, 1.00, "F5", 0.48, 112),
        (2, 1.50, "G5", 0.24, 110),
        (2, 1.75, "A5", 0.24, 116),
        (2, 2.00, "C6", 0.48, 120),
        (2, 2.50, "B5", 0.24, 114),
        (2, 2.75, "C6", 0.24, 118),
        (2, 3.00, "Eb6", 0.48, 125),
        (2, 3.50, "C6", 0.48, 118),
        # Bar 3 (Bbm): snappy resolution + pickup
        (3, 0.00, "Db6", 0.72, 124),
        (3, 0.75, "C6", 0.24, 114),
        (3, 1.00, "Bb5", 0.48, 118),
        (3, 1.50, "A5", 0.48, 116),
        (3, 2.00, "Bb5", 0.95, 122),
        (3, 3.00, "F5", 0.48, 110),
        (3, 3.50, "Ab5", 0.48, 116),
        # Bar 4 (Gb): higher consequent burst
        (4, 0.00, "Bb5", 0.48, 120),
        (4, 0.50, "Db6", 0.48, 124),
        (4, 1.00, "F6", 0.48, 126),
        (4, 1.50, "Eb6", 0.48, 120),
        (4, 2.00, "Db6", 0.48, 118),
        (4, 2.50, "C6", 0.48, 116),
        (4, 3.00, "Bb5", 0.48, 116),
        (4, 3.50, "Ab5", 0.48, 114),
        # Bar 5 (Ab)
        (5, 0.00, "C6", 0.48, 122),
        (5, 0.50, "Eb6", 0.48, 125),
        (5, 1.00, "Ab5", 0.48, 114),
        (5, 1.50, "Bb5", 0.48, 116),
        (5, 2.00, "C6", 0.48, 120),
        (5, 2.50, "Db6", 0.48, 122),
        (5, 3.00, "C6", 0.48, 118),
        (5, 3.50, "Bb5", 0.48, 116),
        # Bar 6 (F7/A): manic chromatic carnival sprint!
        (6, 0.00, "A5", 0.24, 114),
        (6, 0.25, "Bb5", 0.24, 116),
        (6, 0.50, "B5", 0.24, 118),
        (6, 0.75, "C6", 0.24, 120),
        (6, 1.00, "Db6", 0.24, 122),
        (6, 1.25, "D6", 0.24, 124),
        (6, 1.50, "Eb6", 0.48, 126),
        (6, 2.00, "C6", 0.48, 120),
        (6, 2.50, "A5", 0.48, 116),
        (6, 3.00, "F5", 0.48, 114),
        (6, 3.50, "A5", 0.48, 120),
        # Bar 7 (Bbm): hits beats 1-2, leaves beats 3-4 for HPF sweep / Outro chaos
        (7, 0.00, "Bb5", 0.95, 126),
        (7, 1.00, "F5", 0.45, 116),
        (7, 1.50, "Bb5", 0.45, 122),
    ]
    # Sparkling, front-and-center Happy Hardcore / J-Core register (silky de-harshed synths!)
    return [
        NoteEvent(
            pitch=note_to_midi(p) + transpose,
            start_beat=b(start_bar + bo, bt),
            duration_beats=dur,
            velocity=vel,
        )
        for bo, bt, p, dur, vel in raw
    ]


def _chorus_melody(start_bar: int, transpose: int = 0) -> list[NoteEvent]:
    """16-bar euphoric Marusa J-Core / Denpa dual-lead hook (C5-Db6 in Db, C#5-D6 in D)."""
    raw = [
        # Half 1 (Bars 0-7): GbM7 -> F7 -> Bbm7 -> Db7 -> GbM7 -> F7 -> Gb/Ab -> Db
        (0, 0.00, "Bb5", 0.46, 118),
        (0, 0.50, "C6", 0.46, 120),
        (0, 1.00, "Db6", 0.70, 125),
        (0, 1.75, "Bb5", 0.24, 112),
        (0, 2.00, "F5", 0.46, 110),
        (0, 2.50, "Gb5", 0.46, 114),
        (0, 3.00, "Ab5", 0.46, 116),
        (0, 3.50, "Bb5", 0.46, 120),
        # Bar 1 (F7 — bittersweet A natural hook!)
        (1, 0.00, "C6", 0.46, 122),
        (1, 0.50, "A5", 0.46, 120),
        (1, 1.00, "F5", 0.46, 114),
        (1, 1.50, "A5", 0.46, 118),
        (1, 2.00, "C6", 0.70, 124),
        (1, 2.75, "Bb5", 0.24, 114),
        (1, 3.00, "A5", 0.46, 118),
        (1, 3.50, "C6", 0.46, 122),
        # Bar 2 (Bbm7)
        (2, 0.00, "Db6", 0.70, 126),
        (2, 0.75, "C6", 0.24, 114),
        (2, 1.00, "Bb5", 0.46, 120),
        (2, 1.50, "F5", 0.46, 114),
        (2, 2.00, "Ab5", 0.46, 116),
        (2, 2.50, "Bb5", 0.46, 118),
        (2, 3.00, "Db6", 0.46, 124),
        (2, 3.50, "C6", 0.46, 118),
        # Bar 3 (Db7 — bluesy Cb/B natural!)
        (3, 0.00, "B5", 0.46, 122),
        (3, 0.50, "Ab5", 0.46, 116),
        (3, 1.00, "F5", 0.46, 114),
        (3, 1.50, "Ab5", 0.46, 116),
        (3, 2.00, "B5", 0.46, 122),
        (3, 2.50, "Db6", 0.46, 125),
        (3, 3.00, "C6", 0.46, 120),
        (3, 3.50, "Bb5", 0.46, 116),
        # Bar 4 (GbM7)
        (4, 0.00, "Bb5", 0.46, 120),
        (4, 0.50, "Db6", 0.46, 124),
        (4, 1.00, "C6", 0.46, 120),
        (4, 1.50, "Bb5", 0.46, 118),
        (4, 2.00, "Ab5", 0.46, 116),
        (4, 2.50, "Gb5", 0.46, 114),
        (4, 3.00, "F5", 0.46, 112),
        (4, 3.50, "Gb5", 0.46, 116),
        # Bar 5 (F7)
        (5, 0.00, "A5", 0.46, 120),
        (5, 0.50, "C6", 0.46, 124),
        (5, 1.00, "Db6", 0.46, 125),
        (5, 1.50, "C6", 0.46, 120),
        (5, 2.00, "A5", 0.46, 118),
        (5, 2.50, "Bb5", 0.46, 120),
        (5, 3.00, "C6", 0.46, 124),
        (5, 3.50, "A5", 0.46, 118),
        # Bar 6 (Gb -> Ab cadence)
        (6, 0.00, "Bb5", 0.46, 120),
        (6, 0.50, "Gb5", 0.46, 114),
        (6, 1.00, "Bb5", 0.46, 120),
        (6, 1.50, "Db6", 0.46, 124),
        (6, 2.00, "C6", 0.46, 122),
        (6, 2.50, "Ab5", 0.46, 116),
        (6, 3.00, "C6", 0.46, 124),
        (6, 3.50, "Db6", 0.46, 126),
        # Bar 7 (Db cadence + stutter fill pickup)
        (7, 0.00, "Db6", 1.40, 126),
        (7, 1.50, "C6", 0.45, 118),
        (7, 2.00, "Bb5", 0.45, 116),
        (7, 2.50, "Ab5", 0.45, 114),
        (7, 3.00, "Db6", 0.45, 124),
        (7, 3.50, "C6", 0.45, 120),
        # Half 2 (Bars 8-15): heightened Denpa syncopation & energetic octave jumps!
        (8, 0.00, "Db6", 0.46, 125),
        (8, 0.50, "Bb5", 0.24, 116),
        (8, 0.75, "Db6", 0.24, 122),
        (8, 1.00, "C6", 0.46, 120),
        (8, 1.50, "Bb5", 0.46, 118),
        (8, 2.00, "Ab5", 0.46, 116),
        (8, 2.50, "Bb5", 0.46, 118),
        (8, 3.00, "C6", 0.46, 122),
        (8, 3.50, "Db6", 0.46, 126),
        # Bar 9 (F7)
        (9, 0.00, "C6", 0.46, 124),
        (9, 0.50, "A5", 0.24, 118),
        (9, 0.75, "C6", 0.24, 122),
        (9, 1.00, "Db6", 0.46, 126),
        (9, 1.50, "C6", 0.46, 122),
        (9, 2.00, "A5", 0.46, 120),
        (9, 2.50, "F5", 0.46, 114),
        (9, 3.00, "A5", 0.46, 120),
        (9, 3.50, "C6", 0.46, 124),
        # Bar 10 (Bbm7)
        (10, 0.00, "Db6", 0.46, 126),
        (10, 0.50, "C6", 0.46, 120),
        (10, 1.00, "Bb5", 0.46, 118),
        (10, 1.50, "Db6", 0.46, 124),
        (10, 2.00, "C6", 0.46, 120),
        (10, 2.50, "Bb5", 0.46, 118),
        (10, 3.00, "Ab5", 0.46, 116),
        (10, 3.50, "Bb5", 0.46, 120),
        # Bar 11 (Db7)
        (11, 0.00, "B5", 0.70, 124),
        (11, 0.75, "Ab5", 0.24, 114),
        (11, 1.00, "F5", 0.46, 114),
        (11, 1.50, "Ab5", 0.46, 118),
        (11, 2.00, "B5", 0.46, 122),
        (11, 2.50, "Db6", 0.46, 126),
        (11, 3.00, "B5", 0.46, 122),
        (11, 3.50, "Ab5", 0.46, 116),
        # Bar 12 (GbM7)
        (12, 0.00, "Bb5", 0.46, 122),
        (12, 0.50, "C6", 0.46, 124),
        (12, 1.00, "Db6", 0.46, 126),
        (12, 1.50, "Bb5", 0.46, 120),
        (12, 2.00, "Gb5", 0.46, 114),
        (12, 2.50, "Bb5", 0.46, 118),
        (12, 3.00, "Db6", 0.46, 125),
        (12, 3.50, "C6", 0.46, 120),
        # Bar 13 (F7)
        (13, 0.00, "C6", 0.46, 124),
        (13, 0.50, "A5", 0.46, 120),
        (13, 1.00, "F5", 0.46, 116),
        (13, 1.50, "C6", 0.46, 124),
        (13, 2.00, "Db6", 0.46, 126),
        (13, 2.50, "C6", 0.46, 122),
        (13, 3.00, "A5", 0.46, 120),
        (13, 3.50, "C6", 0.46, 124),
        # Bar 14 (Gb -> Ab)
        (14, 0.00, "Db6", 0.46, 126),
        (14, 0.50, "Bb5", 0.46, 120),
        (14, 1.00, "Gb5", 0.46, 116),
        (14, 1.50, "Bb5", 0.46, 120),
        (14, 2.00, "C6", 0.46, 124),
        (14, 2.50, "Ab5", 0.46, 118),
        (14, 3.00, "C6", 0.46, 125),
        (14, 3.50, "Db6", 0.46, 127),
        # Bar 15 (Db resolution)
        (15, 0.00, "Db6", 1.85, 127),
    ]
    # Sparkling, front-and-center Happy Hardcore / J-Core register (silky de-harshed synths!)
    return [
        NoteEvent(
            pitch=note_to_midi(p) + transpose,
            start_beat=b(start_bar + bo, bt),
            duration_beats=dur,
            velocity=vel,
        )
        for bo, bt, p, dur, vel in raw
    ]


def _add_chord_stabs(
    target: list[NoteEvent],
    chord_sym: str,
    bar: int,
    *,
    beats: tuple[float, ...],
    dur: float,
    octave: int = 4,
    vel: int = 104,
) -> None:
    ch = Chord.parse(chord_sym)
    voicing = ch.voicing(octave=octave, spread=False)
    for bt in beats:
        for p in voicing:
            target.append(
                NoteEvent(
                    pitch=p, start_beat=b(bar, bt), duration_beats=dur, velocity=vel
                )
            )


def main() -> None:
    session = Session(
        bpm=BPM,
        bars=TOTAL_BARS,
        beats_per_bar=BEATS_PER_BAR,
        title="Circus Rave / Happy Hardcore / Denpa 185 BPM Benchmark",
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(TOTAL_BARS)

    # =========================================================================
    # 1. NOTE LISTS FOR ALL INSTRUMENT LANES
    # =========================================================================
    kick_notes: list[NoteEvent] = []
    drums_notes: list[NoteEvent] = []  # Snare, hats, claps, perc (non-kick)
    cymbal_wall_notes: list[
        NoteEvent
    ] = []  # Dedicated Final Chorus + Outro ride/crash wall
    v2_drums_notes: list[
        NoteEvent
    ] = []  # Verse 2 half-time drums (routed to Tape Stop bus!)

    sub_bass_notes: list[NoteEvent] = []
    grit_bass_notes: list[NoteEvent] = []
    pluck_bass_notes: list[NoteEvent] = []
    v2_sub_notes: list[
        NoteEvent
    ] = []  # Verse 2 slow sine sub (routed to Tape Stop bus!)

    supersaw_chords_notes: list[NoteEvent] = []
    circus_lead_notes: list[NoteEvent] = []
    lead_l_notes: list[NoteEvent] = []  # Bright Pulse/Square Lead (L)
    lead_r_notes: list[NoteEvent] = []  # Thick Formant Saw Lead (R)
    screaming_lead_notes: list[
        NoteEvent
    ] = []  # Final Chorus + Outro D6 screaming layer

    staccato_piano_notes: list[NoteEvent] = []
    sustain_piano_notes: list[NoteEvent] = []
    guitar_l_notes: list[NoteEvent] = []
    guitar_r_notes: list[NoteEvent] = []
    calliope_notes: list[NoteEvent] = []
    chiptune_notes: list[NoteEvent] = []
    chiptune_arp_notes: list[NoteEvent] = []
    wide_pad_notes: list[NoteEvent] = []
    music_box_notes: list[NoteEvent] = []
    dark_pad_notes: list[NoteEvent] = []
    bridge_arp_notes: list[NoteEvent] = []

    # SFX stereo canvases
    sfx_front: list[AudioClip] = []  # Transitions, cartoon, quiz, siren
    sfx_v2: list[AudioClip] = []  # Verse 2 coin pendulum (routed to Tape Stop!)
    sfx_rumble: list[AudioClip] = []  # Verse 2 Oppression rumble

    # =========================================================================
    # SECTION 1: INTRO (Bars 0-7 | Db Major | Energy 95% -> 30%)
    # =========================================================================
    # Cold open: 0.5s warm low-Q metal friction riser landing squarely on Bar 0 Beat 1
    place(
        sfx_front,
        metal_friction_riser(0.50),
        tl,
        b(0, 0.0) - (0.50 / tl.seconds_per_beat),
        gain=0.72,
    )

    intro_chords = ["Gb", "Ab", "F7/A", "Bbm", "Gb", "Ab", "F7/A", "Bbm"]
    for i, sym in enumerate(intro_chords):
        bar = INTRO_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        is_last = i == 7
        beats_active = (0.0, 1.0) if is_last else (0.0, 1.0, 2.0, 3.0)

        # 4-on-the-floor Hardcore Kick + Off-beat Open Hi-hat + Snare 2 & 4
        for bt in beats_active:
            kick_notes.append(
                NoteEvent(
                    pitch=KICK, start_beat=b(bar, bt), duration_beats=0.25, velocity=124
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=OHH,
                    start_beat=b(bar, bt + 0.5),
                    duration_beats=0.25,
                    velocity=102,
                )
            )
        if not is_last:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 1.0),
                    duration_beats=0.25,
                    velocity=114,
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 3.0),
                    duration_beats=0.25,
                    velocity=118,
                )
            )
            if i == 3:
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.5),
                        duration_beats=0.20,
                        velocity=112,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.75),
                        duration_beats=0.20,
                        velocity=120,
                    )
                )
        else:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 1.0),
                    duration_beats=0.25,
                    velocity=116,
                )
            )
        if i in (0, 4):
            drums_notes.append(
                NoteEvent(
                    pitch=CRASH,
                    start_beat=b(bar, 0.0),
                    duration_beats=1.5,
                    velocity=118,
                )
            )

        # Off-beat Sidechain Bass (Sub + Gritty Saw)
        offbeats = (0.5, 1.5) if is_last else (0.5, 1.5, 2.5, 3.5)
        for ob in offbeats:
            sub_bass_notes.append(
                NoteEvent(
                    pitch=bass_p,
                    start_beat=b(bar, ob),
                    duration_beats=0.44,
                    velocity=120,
                )
            )
            grit_bass_notes.append(
                NoteEvent(
                    pitch=bass_p + 12,
                    start_beat=b(bar, ob),
                    duration_beats=0.42,
                    velocity=112,
                )
            )

        # Hyper-Unison Supersaw Chords
        _add_chord_stabs(
            supersaw_chords_notes,
            sym,
            bar,
            beats=(0.0, 1.0) if is_last else (0.0, 1.0, 2.0, 3.0),
            dur=0.88,
            octave=4,
            vel=108,
        )

    # Iconic manic circus supersaw lead
    circus_lead_notes.extend(_circus_riff_melody(INTRO_BAR, transpose=0))

    # Intro Bar 8 (bar 7) beats 3-4: Cartoon Pop + Reverse Impact into Verse 1
    place(sfx_front, cartoon_pop(0.14), tl, b(7, 2.75), gain=0.95)
    place(
        sfx_front,
        reverse_suck(0.36, root_midi=note_to_midi("Bb2")),
        tl,
        b(7, 2.90),
        gain=0.90,
    )

    # =========================================================================
    # SECTION 2: VERSE 1 (Bars 8-23 | Bb Minor | Energy 65% -> 75%)
    # =========================================================================
    v1_chords = [
        "Bbm",
        "Gb",
        "Ab",
        "Db",
        "Bbm",
        "Gb",
        "F7",
        "Bbm",
        "Bbm",
        "Gb",
        "Ab",
        "Db",
        "Gb",
        "Ab",
        "F7",
        "Bbm",
    ]
    for i, sym in enumerate(v1_chords):
        bar = V1_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        is_last = i == 15  # Bar 23 beats 3-4: Hard Mute!
        max_bt = 2.0 if is_last else 4.0

        # Tight mechanical 4-on-the-floor kick & dry snare
        for bt in (0.0, 1.0, 2.0, 3.0):
            if bt < max_bt:
                kick_notes.append(
                    NoteEvent(
                        pitch=KICK,
                        start_beat=b(bar, bt),
                        duration_beats=0.22,
                        velocity=116,
                    )
                )
        if not is_last:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 1.0),
                    duration_beats=0.20,
                    velocity=108,
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 3.0),
                    duration_beats=0.20,
                    velocity=112,
                )
            )
            if i >= 8:
                # Bars 9-16 of Verse 1: continuous 16th Closed Hi-hat with groove accents
                for step in range(16):
                    bt = step * 0.25
                    vel = 104 if step % 4 == 0 else (86 if step % 2 == 0 else 64)
                    drums_notes.append(
                        NoteEvent(
                            pitch=CHH,
                            start_beat=b(bar, bt),
                            duration_beats=0.12,
                            velocity=vel,
                        )
                    )
            else:
                # Bars 1-8: crisp off-beat hat accents + playful 16th ghost hat skips in bars 5-8
                for bt in (0.5, 1.5, 2.5, 3.5):
                    drums_notes.append(
                        NoteEvent(
                            pitch=CHH,
                            start_beat=b(bar, bt),
                            duration_beats=0.12,
                            velocity=82,
                        )
                    )
                if i >= 4:
                    for bt in (0.75, 2.25, 2.75):
                        drums_notes.append(
                            NoteEvent(
                                pitch=CHH,
                                start_beat=b(bar, bt),
                                duration_beats=0.10,
                                velocity=68,
                            )
                        )
            # Crisp percussion micro-fills at Verse 1 bars 4, 8, and 12 (snare/clap/rim turnaround!)
            if i == 3:
                drums_notes.append(
                    NoteEvent(
                        pitch=PERC,
                        start_beat=b(bar, 2.50),
                        duration_beats=0.12,
                        velocity=92,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.50),
                        duration_beats=0.12,
                        velocity=98,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=CLAP,
                        start_beat=b(bar, 3.75),
                        duration_beats=0.12,
                        velocity=108,
                    )
                )
            elif i == 7:
                drums_notes.append(
                    NoteEvent(
                        pitch=PERC,
                        start_beat=b(bar, 2.25),
                        duration_beats=0.12,
                        velocity=90,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=PERC,
                        start_beat=b(bar, 2.50),
                        duration_beats=0.12,
                        velocity=96,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.50),
                        duration_beats=0.10,
                        velocity=106,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.75),
                        duration_beats=0.10,
                        velocity=114,
                    )
                )
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 3.875),
                        duration_beats=0.10,
                        velocity=120,
                    )
                )
            elif i == 11:
                for idx_f, (bt_f, pad_f, vel_f) in enumerate(
                    (
                        (3.25, PERC, 96),
                        (3.50, SNARE, 106),
                        (3.625, CLAP, 102),
                        (3.75, SNARE, 116),
                    )
                ):
                    drums_notes.append(
                        NoteEvent(
                            pitch=pad_f,
                            start_beat=b(bar, bt_f),
                            duration_beats=0.10,
                            velocity=vel_f + idx_f,
                        )
                    )
        else:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 1.0),
                    duration_beats=0.20,
                    velocity=114,
                )
            )
            for step in range(8):
                drums_notes.append(
                    NoteEvent(
                        pitch=CHH,
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.12,
                        velocity=92,
                    )
                )

        # Tight Staccato Pluck Bass: evolving 16th-note syncopation + playful turnaround licks!
        bass_pat = (
            (0.0, 0.75, 1.5, 2.0, 2.75, 3.5)
            if i < 4
            else (0.0, 0.5, 0.75, 1.5, 2.0, 2.25, 2.75, 3.5)
        )
        for bt in bass_pat:
            if bt < max_bt:
                oct_up = 12 if bt in (0.75, 2.25, 2.75) else 0
                vel_b = 114 if bt in (0.0, 1.5, 2.0) else 98
                pluck_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p + oct_up,
                        start_beat=b(bar, bt),
                        duration_beats=0.18,
                        velocity=vel_b,
                    )
                )
        # Playful 16th-note bass pickup licks at bars 3, 7, 11!
        if i in (2, 6, 10):
            for bt_l, semi in ((3.25, 3), (3.50, 5), (3.75, 7)):
                pluck_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p + semi,
                        start_beat=b(bar, bt_l),
                        duration_beats=0.16,
                        velocity=102,
                    )
                )

        # Release-Cut Staccato Piano: evolving 16th-note syncopated chords & ghost accents!
        if i < 4:
            piano_pattern = (0.0, 0.5, 0.75, 1.25, 1.5, 2.0, 2.5, 3.0, 3.25)
        elif i < 8:
            piano_pattern = (0.0, 0.25, 0.75, 1.0, 1.5, 1.75, 2.25, 2.5, 3.0, 3.25)
        else:
            piano_pattern = (0.0, 0.5, 0.75, 1.25, 1.5, 2.0, 2.25, 2.75, 3.0, 3.5, 3.75)
        voicing = ch.voicing(octave=4, spread=False)
        for bt in piano_pattern:
            if bt < max_bt:
                # Leave Bar 9, 11, 13, 15 beats 3-4 clean for Cartoon SFX gaps!
                if i in (1, 3, 5, 7) and bt >= 2.75:
                    continue
                is_ghost = bt in (0.25, 1.75, 2.25, 3.75)
                for p in voicing:
                    staccato_piano_notes.append(
                        NoteEvent(
                            pitch=p + (12 if bt == 3.75 else 0),
                            start_beat=b(bar, bt),
                            duration_beats=0.15,
                            velocity=92 if is_ghost else 108,
                        )
                    )

        # Chopped / Stutter Electric Guitar alternating L / R in 16th/32nd gated riffs
        gtr_voicing = [bass_p + 12, bass_p + 19]  # Power chord 5th
        if i % 2 == 0:
            for bt in (0.0, 0.25, 0.5, 1.0, 1.25, 1.5):
                if bt < max_bt:
                    for p in gtr_voicing:
                        guitar_l_notes.append(
                            NoteEvent(
                                pitch=p,
                                start_beat=b(bar, bt),
                                duration_beats=0.22,
                                velocity=104,
                            )
                        )
            for bt in (2.0, 2.25, 2.5, 3.0, 3.25):
                if bt < max_bt:
                    for p in gtr_voicing:
                        guitar_r_notes.append(
                            NoteEvent(
                                pitch=p,
                                start_beat=b(bar, bt),
                                duration_beats=0.22,
                                velocity=104,
                            )
                        )
        else:
            for bt in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
                if bt < max_bt:
                    for p in gtr_voicing:
                        guitar_r_notes.append(
                            NoteEvent(
                                pitch=p,
                                start_beat=b(bar, bt),
                                duration_beats=0.22,
                                velocity=104,
                            )
                        )
            if i >= 8 and not is_last:
                for bt in (2.0, 2.25, 2.5, 2.75, 3.0, 3.25):
                    for p in gtr_voicing:
                        guitar_l_notes.append(
                            NoteEvent(
                                pitch=p,
                                start_beat=b(bar, bt),
                                duration_beats=0.22,
                                velocity=106,
                            )
                        )

        # Calliope / Circus Organ cheeky offbeat accents on odd bars (warm mid octave)
        if i in (1, 3, 5, 7, 9, 11, 13):
            calliope_notes.append(
                NoteEvent(
                    pitch=voicing[-1],
                    start_beat=b(bar, 1.5),
                    duration_beats=0.25,
                    velocity=92,
                )
            )
            calliope_notes.append(
                NoteEvent(
                    pitch=voicing[0],
                    start_beat=b(bar, 2.0),
                    duration_beats=0.25,
                    velocity=96,
                )
            )

        # Bars 9-16 of Verse 1: fast 8-Bit Square Arpeggio (16th notes, bright crisp octave!)
        if i >= 8:
            arp_notes = [
                voicing[0] + 12,
                voicing[1] + 12,
                voicing[-1] + 12,
                voicing[0] + 24,
            ]
            steps = 8 if is_last else 16
            for step in range(steps):
                chiptune_arp_notes.append(
                    NoteEvent(
                        pitch=arp_notes[step % len(arp_notes)],
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.20,
                        velocity=90,
                    )
                )

    # Verse 1 Dual Leads: snappy Denpa melodic phrases leaving 2-bar gaps for Cartoon SFX!
    v1_melody = [
        # Phrase 1 (Bars 8-9 -> Slide Whistle UP gap at bar 9 beats 3-4)
        (0, 0.0, "Bb4", 0.45, 112),
        (0, 0.5, "Db5", 0.45, 114),
        (0, 1.0, "F5", 0.45, 118),
        (0, 1.5, "Eb5", 0.23, 110),
        (0, 1.75, "Db5", 0.23, 112),
        (0, 2.0, "C5", 0.45, 110),
        (0, 2.5, "Bb4", 0.45, 110),
        (0, 3.0, "Gb4", 0.45, 108),
        (0, 3.5, "Bb4", 0.45, 112),
        (1, 0.0, "Db5", 0.45, 116),
        (1, 0.5, "Bb4", 0.45, 112),
        (1, 1.0, "Gb5", 0.45, 120),
        (1, 1.5, "F5", 0.45, 116),
        (1, 2.0, "Db5", 0.65, 114),
        # Phrase 2 (Bars 10-11 -> Boing gap at bar 11 beats 3-4)
        (2, 0.0, "Eb5", 0.45, 116),
        (2, 0.5, "Db5", 0.45, 114),
        (2, 1.0, "C5", 0.45, 112),
        (2, 1.5, "Ab4", 0.45, 108),
        (2, 2.0, "Bb4", 0.45, 112),
        (2, 2.5, "C5", 0.45, 114),
        (2, 3.0, "Db5", 0.90, 118),
        (3, 0.0, "F5", 0.45, 120),
        (3, 0.5, "Eb5", 0.45, 116),
        (3, 1.0, "Db5", 0.45, 114),
        (3, 1.5, "C5", 0.45, 112),
        (3, 2.0, "Db5", 0.65, 118),
        # Phrase 3 (Bars 12-13 -> Slide Whistle DOWN gap at bar 13 beats 3-4)
        (4, 0.0, "Bb4", 0.45, 112),
        (4, 0.5, "Db5", 0.45, 116),
        (4, 1.0, "F5", 0.45, 120),
        (4, 1.5, "Gb5", 0.45, 122),
        (4, 2.0, "F5", 0.45, 118),
        (4, 2.5, "Eb5", 0.45, 114),
        (4, 3.0, "Db5", 0.45, 114),
        (4, 3.5, "Bb4", 0.45, 110),
        (5, 0.0, "Gb5", 0.45, 120),
        (5, 0.5, "F5", 0.45, 116),
        (5, 1.0, "Db5", 0.45, 114),
        (5, 1.5, "Bb4", 0.45, 112),
        (5, 2.0, "Db5", 0.65, 116),
        # Phrase 4 (Bars 14-15 -> Squeaky Toy / Honk gap at bar 15 beats 3-4)
        (6, 0.0, "F5", 0.23, 118),
        (6, 0.25, "F5", 0.23, 116),
        (6, 0.5, "Eb5", 0.45, 116),
        (6, 1.0, "C5", 0.45, 114),
        (6, 1.5, "A4", 0.45, 116),
        (6, 2.0, "C5", 0.45, 116),
        (6, 2.5, "Eb5", 0.45, 120),
        (6, 3.0, "F5", 0.45, 122),
        (6, 3.5, "A5", 0.45, 124),
        (7, 0.0, "Bb5", 0.45, 124),
        (7, 0.5, "F5", 0.45, 118),
        (7, 1.0, "Db5", 0.45, 114),
        (7, 1.5, "C5", 0.45, 112),
        (7, 2.0, "Bb4", 0.65, 116),
        # Bars 16-23 (Second 8 bars: faster Denpa syncopation climbing up!)
        (8, 0.0, "F5", 0.23, 116),
        (8, 0.25, "F5", 0.23, 114),
        (8, 0.5, "Db5", 0.45, 114),
        (8, 1.0, "Bb4", 0.45, 112),
        (8, 1.5, "Db5", 0.45, 116),
        (8, 2.0, "F5", 0.45, 120),
        (8, 2.5, "Gb5", 0.45, 122),
        (8, 3.0, "F5", 0.45, 118),
        (8, 3.5, "Eb5", 0.45, 116),
        (9, 0.0, "Db5", 0.45, 116),
        (9, 0.5, "Bb4", 0.45, 112),
        (9, 1.0, "Db5", 0.45, 116),
        (9, 1.5, "Gb5", 0.45, 122),
        (9, 2.0, "F5", 0.45, 118),
        (9, 2.5, "Db5", 0.45, 114),
        (9, 3.0, "Bb4", 0.85, 112),
        (10, 0.0, "Ab5", 0.45, 122),
        (10, 0.5, "Gb5", 0.45, 118),
        (10, 1.0, "F5", 0.45, 116),
        (10, 1.5, "Eb5", 0.45, 114),
        (10, 2.0, "C5", 0.45, 112),
        (10, 2.5, "Eb5", 0.45, 116),
        (10, 3.0, "Ab5", 0.85, 122),
        (11, 0.0, "F5", 0.45, 118),
        (11, 0.5, "Ab5", 0.45, 122),
        (11, 1.0, "Db6", 0.70, 125),
        (11, 1.75, "C6", 0.23, 116),
        (11, 2.0, "Bb5", 0.45, 120),
        (11, 2.5, "Ab5", 0.45, 116),
        (11, 3.0, "F5", 0.85, 114),
        (12, 0.0, "Gb5", 0.45, 120),
        (12, 0.5, "F5", 0.45, 118),
        (12, 1.0, "Db5", 0.45, 116),
        (12, 1.5, "Gb5", 0.45, 122),
        (12, 2.0, "Bb5", 0.45, 124),
        (12, 2.5, "Ab5", 0.45, 120),
        (12, 3.0, "Gb5", 0.45, 118),
        (12, 3.5, "F5", 0.45, 116),
        (13, 0.0, "Eb5", 0.45, 116),
        (13, 0.5, "Ab5", 0.45, 120),
        (13, 1.0, "C6", 0.45, 124),
        (13, 1.5, "Bb5", 0.45, 120),
        (13, 2.0, "Ab5", 0.45, 118),
        (13, 2.5, "Gb5", 0.45, 116),
        (13, 3.0, "F5", 0.45, 114),
        (13, 3.5, "Eb5", 0.45, 112),
        (14, 0.0, "F5", 0.23, 118),
        (14, 0.25, "G5", 0.23, 118),
        (14, 0.5, "A5", 0.45, 122),
        (14, 1.0, "C6", 0.45, 125),
        (14, 1.5, "A5", 0.45, 120),
        (14, 2.0, "F5", 0.45, 118),
        (14, 2.5, "A5", 0.45, 122),
        (14, 3.0, "C6", 0.45, 126),
        (14, 3.5, "A5", 0.45, 122),
        # Bar 23 beats 1-2 peak, then HARD MUTE beats 3-4!
        (15, 0.0, "Bb5", 0.70, 126),
        (15, 0.75, "F5", 0.23, 116),
        (15, 1.0, "Bb5", 0.80, 126),
    ]
    for bo, bt, p, dur, vel in v1_melody:
        # L Pulse Lead plays full melody; R Formant Saw doubles bars 16-23 & accents
        lead_l_notes.append(
            NoteEvent(
                pitch=p, start_beat=b(V1_BAR + bo, bt), duration_beats=dur, velocity=vel
            )
        )
        if bo >= 8 or bo % 2 == 1:
            lead_r_notes.append(
                NoteEvent(
                    pitch=p,
                    start_beat=b(V1_BAR + bo, bt),
                    duration_beats=dur,
                    velocity=vel - 6,
                )
            )

    # Cartoon & Slapstick SFX in every 2-bar phrase gap of Verse 1 Bars 1-8!
    place(
        sfx_front,
        slide_whistle(0.44, direction="up"),
        tl,
        b(V1_BAR + 1, 2.65),
        gain=0.85,
        pan=-0.25,
    )
    place(
        sfx_front,
        boing(0.55, base_freq=135.0),
        tl,
        b(V1_BAR + 3, 2.75),
        gain=1.05,
        pan=0.25,
    )
    place(
        sfx_front,
        slide_whistle(0.44, direction="down"),
        tl,
        b(V1_BAR + 5, 2.65),
        gain=0.85,
        pan=-0.20,
    )
    place(sfx_front, squeaky_toy(0.22), tl, b(V1_BAR + 7, 2.80), gain=0.85, pan=0.20)
    place(sfx_front, squeaky_toy(0.20), tl, b(V1_BAR + 7, 3.45), gain=0.80, pan=-0.20)
    # Smooth breathy Reverse Suck bridging Verse 1 Bar 16 reverb tail into Pre-Chorus 1 pad!
    place(
        sfx_front,
        reverse_suck(tl.beats_to_seconds(0.65), root_midi=note_to_midi("Gb3")),
        tl,
        b(V1_BAR + 15, 3.35),
        gain=0.85,
    )

    # =========================================================================
    # SECTION 3: PRE-CHORUS 1 (Bars 24-31 | Bb Minor -> Ab7 | Energy 50%->95%->0%)
    # =========================================================================
    pre_chords = ["Gb", "Ab", "Bbm", "Db/F", "Gb", "Eb7/G", "Ab", "Ab7"]
    for i, sym in enumerate(pre_chords):
        bar = PRE1_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        voicing = ch.voicing(octave=4, spread=True)

        # Bars 1-7 + Bar 8 beats 1-2: Wide Synth Pad + swelling sustained Piano chords
        pad_dur = 1.90 if i == 7 else 3.90
        for p in voicing:
            wide_pad_notes.append(
                NoteEvent(
                    pitch=p,
                    start_beat=b(bar, 0.0),
                    duration_beats=pad_dur,
                    velocity=88 + i * 5,
                )
            )
            sustain_piano_notes.append(
                NoteEvent(
                    pitch=p,
                    start_beat=b(bar, 0.0),
                    duration_beats=pad_dur,
                    velocity=84 + i * 5,
                )
            )
        sustain_piano_notes.append(
            NoteEvent(
                pitch=bass_p,
                start_beat=b(bar, 0.0),
                duration_beats=pad_dur,
                velocity=90 + i * 4,
            )
        )

        # Bars 5-7 + Bar 8 beats 1-2: Accelerating Snare & Kick Drum Roll (8th -> 16th -> 32nd)
        if i == 4:
            # 8th-note snare roll + quarter kick
            for step in range(8):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.5),
                        duration_beats=0.20,
                        velocity=72 + step * 3,
                    )
                )
            for bt in (0.0, 1.0, 2.0, 3.0):
                kick_notes.append(
                    NoteEvent(
                        pitch=KICK,
                        start_beat=b(bar, bt),
                        duration_beats=0.22,
                        velocity=100,
                    )
                )
        elif i == 5:
            # 16th-note snare roll + 8th kick
            for step in range(16):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.14,
                        velocity=88 + step * 2,
                    )
                )
            for step in range(8):
                kick_notes.append(
                    NoteEvent(
                        pitch=KICK,
                        start_beat=b(bar, step * 0.5),
                        duration_beats=0.18,
                        velocity=108,
                    )
                )
        elif i == 6:
            # 32nd-note snare roll + 16th kick!
            for step in range(32):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.125),
                        duration_beats=0.08,
                        velocity=102 + int(step * 0.7),
                    )
                )
            for step in range(16):
                kick_notes.append(
                    NoteEvent(
                        pitch=KICK,
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.14,
                        velocity=114,
                    )
                )
        elif i == 7:
            # Bar 8 beats 1-2: peak tension 32nd slam, then beats 3-4 TOTAL SILENCE / VACUUM DROP!
            for step in range(16):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.125),
                        duration_beats=0.08,
                        velocity=120 + (step % 7),
                    )
                )
            for bt in (0.0, 0.5, 1.0, 1.5):
                kick_notes.append(
                    NoteEvent(
                        pitch=KICK,
                        start_beat=b(bar, bt),
                        duration_beats=0.16,
                        velocity=124,
                    )
                )

    # Pre-Chorus emotional soaring lead melody
    pre_melody = [
        (0, 0.0, "Bb5", 1.9, 102),
        (0, 2.0, "Ab5", 1.9, 104),
        (1, 0.0, "Gb5", 1.9, 106),
        (1, 2.0, "F5", 1.9, 108),
        (2, 0.0, "Db5", 1.4, 108),
        (2, 1.5, "F5", 0.45, 110),
        (2, 2.0, "Bb5", 1.9, 114),
        (3, 0.0, "Ab5", 1.9, 114),
        (3, 2.0, "F5", 1.9, 112),
        (4, 0.0, "Gb5", 0.9, 114),
        (4, 1.0, "Ab5", 0.9, 116),
        (4, 2.0, "Bb5", 0.9, 118),
        (4, 3.0, "Db6", 0.9, 120),
        (5, 0.0, "Bb5", 0.9, 118),
        (5, 1.0, "C6", 0.9, 120),
        (5, 2.0, "Db6", 0.9, 122),
        (5, 3.0, "Eb6", 0.9, 124),
        (6, 0.0, "C6", 0.9, 122),
        (6, 1.0, "Db6", 0.9, 124),
        (6, 2.0, "Eb6", 1.9, 126),
        (7, 0.0, "Eb6", 1.85, 127),
    ]
    for bo, bt, p, dur, vel in pre_melody:
        lead_l_notes.append(
            NoteEvent(
                pitch=p,
                start_beat=b(PRE1_BAR + bo, bt),
                duration_beats=dur,
                velocity=vel,
            )
        )
        lead_r_notes.append(
            NoteEvent(
                pitch=p,
                start_beat=b(PRE1_BAR + bo, bt),
                duration_beats=dur,
                velocity=vel - 4,
            )
        )

    # Pre-Chorus Bars 5-8 beats 1-2: Warm White Noise Riser + Low-Pitched Pitch-up Synth Sweep
    # Let reverb/pad tails breathe across beats 2.0-3.15, then smooth Reverse Suck into Chorus 1!
    riser_dur = tl.beats_to_seconds(14.0)  # bars 28..31.5
    place(sfx_front, white_noise_riser(riser_dur), tl, b(PRE1_BAR + 4, 0.0), gain=0.72)
    place(sfx_front, pitch_up_sweep(riser_dur), tl, b(PRE1_BAR + 4, 0.0), gain=0.62)
    suck_dur = tl.beats_to_seconds(0.85)
    place(
        sfx_front,
        reverse_suck(suck_dur, root_midi=note_to_midi("Db3")),
        tl,
        b(PRE1_BAR + 7, 3.15),
        gain=1.05,
    )

    # =========================================================================
    # SECTION 4: CHORUS 1 (Bars 32-47 | Db Major | Marusa | Energy 95%)
    # =========================================================================
    ch1_chords = [
        ("GbM7", None),
        ("F7", None),
        ("Bbm7", None),
        ("Db7", None),
        ("GbM7", None),
        ("F7", None),
        ("Gb", "Ab"),
        ("Db", None),
        ("GbM7", None),
        ("F7", None),
        ("Bbm7", None),
        ("Db7", None),
        ("GbM7", None),
        ("F7", None),
        ("Gb", "Ab"),
        ("Db", None),
    ]
    for i, (sym1, sym2) in enumerate(ch1_chords):
        bar = CH1_BAR + i
        is_last = (
            i == 15
        )  # Bar 47 beats 3-4: drop low drums, crisp synth tail into Interlude!
        beats_kick = (0.0, 1.0) if is_last else (0.0, 1.0, 2.0, 3.0)

        for bt in beats_kick:
            kick_notes.append(
                NoteEvent(
                    pitch=KICK, start_beat=b(bar, bt), duration_beats=0.24, velocity=126
                )
            )
        for bt in (0.5, 1.5) if is_last else (0.5, 1.5, 2.5, 3.5):
            drums_notes.append(
                NoteEvent(
                    pitch=OHH, start_beat=b(bar, bt), duration_beats=0.24, velocity=108
                )
            )
        for step in range(8 if is_last else 16):
            drums_notes.append(
                NoteEvent(
                    pitch=CHH,
                    start_beat=b(bar, step * 0.25),
                    duration_beats=0.10,
                    velocity=82 if step % 2 == 0 else 58,
                )
            )
        drums_notes.append(
            NoteEvent(
                pitch=SNARE, start_beat=b(bar, 1.0), duration_beats=0.22, velocity=118
            )
        )
        if not is_last:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 3.0),
                    duration_beats=0.22,
                    velocity=120,
                )
            )
        if i in (0, 8):
            drums_notes.append(
                NoteEvent(
                    pitch=CRASH,
                    start_beat=b(bar, 0.0),
                    duration_beats=1.6,
                    velocity=122,
                )
            )

        # Harmony: either 1 chord/bar or 2 half-bar chords (Gb -> Ab cadence!)
        halves = [(sym1, 0.0, 2.0), (sym2, 2.0, 2.0)] if sym2 else [(sym1, 0.0, 4.0)]
        for sym, h_start, h_len in halves:
            ch = Chord.parse(sym)
            bass_p = ch.bass_note(octave=2)
            voicing = ch.voicing(octave=4, spread=False)
            offbeats = [h_start + 0.5 + k for k in range(int(h_len))]
            for ob in offbeats:
                if is_last and ob >= 2.0:
                    continue
                sub_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p,
                        start_beat=b(bar, ob),
                        duration_beats=0.44,
                        velocity=122,
                    )
                )
                grit_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p + 12,
                        start_beat=b(bar, ob),
                        duration_beats=0.42,
                        velocity=116,
                    )
                )
            # Wide Supersaw Chords
            for bt in [h_start + k for k in range(int(h_len))]:
                for p in voicing:
                    supersaw_chords_notes.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=b(bar, bt),
                            duration_beats=0.90,
                            velocity=112,
                        )
                    )
            # Bright Staccato Piano rhythmic sparkle (octave 5 dance-piano sheen!)
            for bt in (
                (0.0, 0.75, 1.5) if h_len == 2.0 else (0.0, 0.75, 1.5, 2.0, 2.75, 3.5)
            ):
                if is_last and h_start + bt >= 2.0:
                    continue
                for p in voicing:
                    staccato_piano_notes.append(
                        NoteEvent(
                            pitch=p + 12,
                            start_beat=b(bar, h_start + bt),
                            duration_beats=0.16,
                            velocity=106,
                        )
                    )

        # Calliope circus fills on bars 35, 39, 43 (warm mid octave)
        if i in (3, 7, 11):
            for idx_c, p_name in enumerate(("F4", "Ab4", "Bb4", "Db5")):
                calliope_notes.append(
                    NoteEvent(
                        pitch=p_name,
                        start_beat=b(bar, 2.0 + idx_c * 0.5),
                        duration_beats=0.35,
                        velocity=96,
                    )
                )

    # Dual Leads in OCTAVE UNISON (L: Pulse Lead C5-Db6, R: Formant Saw C5-Db6 + C4-Db5 lower octave body)
    ch1_mel = _chorus_melody(CH1_BAR, transpose=0)
    for ev in ch1_mel:
        lead_l_notes.append(ev)
        lead_r_notes.append(ev)
        # Lower octave reinforcement on R Formant Saw for massive stereo octave unison!
        lead_r_notes.append(
            NoteEvent(
                pitch=ev.pitch - 12,
                start_beat=ev.start_beat,
                duration_beats=ev.duration_beats,
                velocity=max(80, ev.velocity - 14),
            )
        )

    # Reverse crash into Chorus 1 half 2 (bar 40)
    place(
        sfx_front,
        reverse_crash(tl.beats_to_seconds(2.0)),
        tl,
        b(CH1_BAR + 7, 2.0),
        gain=0.75,
    )

    # =========================================================================
    # SECTION 5: INTERLUDE: QUIZ / 8-BIT (Bars 48-55 | Db Major | Energy 85%)
    # =========================================================================
    int_chords = ["Db", "Bbm", "Gb", "Ab", "Db", "Bbm", "Gb", "Ab"]
    for i, sym in enumerate(int_chords):
        bar = INT_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        voicing = ch.voicing(octave=4, spread=False)
        is_last = i == 7

        # Jersey Club bouncy kick pattern: boom-boom-boom-rest-boom-boom (triplet bounce!)
        jc_kicks = (0.0, 1.0, 2.0, 2.667, 3.333) if not is_last else (0.0, 1.0)
        for bt in jc_kicks:
            kick_notes.append(
                NoteEvent(
                    pitch=KICK, start_beat=b(bar, bt), duration_beats=0.22, velocity=120
                )
            )
        # Chopped perc slices & crisp claps
        if not is_last:
            for bt in (0.5, 1.5, 2.333, 3.0, 3.667):
                drums_notes.append(
                    NoteEvent(
                        pitch=PERC if bt in (0.5, 2.333, 3.667) else CLAP,
                        start_beat=b(bar, bt),
                        duration_beats=0.14,
                        velocity=102,
                    )
                )

        # Continuous crisp Clock Ticking on every beat!
        for bt in (0.0, 1.0, 2.0, 3.0):
            if is_last and bt >= 2.0:
                continue
            place(
                sfx_front,
                clock_tick(0.055, is_tock=(int(bt) % 2 == 1)),
                tl,
                b(bar, bt),
                gain=1.45,
                pan=0.22 if int(bt) % 2 else -0.22,
            )

        # 8-Bit Chiptune bouncy octave bass + rapid 16th arpeggios (warm octave!)
        # Pause arp on Bar 4 beats 2.25-4.0 so Quiz Ding-Dong + Boing ring out clearly!
        steps = 8 if is_last else (9 if i == 3 else 16)
        for step in range(steps):
            bt = step * 0.25
            if step % 2 == 0:
                pluck_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p + (12 if (step // 2) % 2 else 0),
                        start_beat=b(bar, bt),
                        duration_beats=0.20,
                        velocity=106,
                    )
                )
            arp_p = voicing[step % len(voicing)]
            chiptune_arp_notes.append(
                NoteEvent(
                    pitch=arp_p, start_beat=b(bar, bt), duration_beats=0.18, velocity=88
                )
            )

    # Piercing 8-Bit Square Wave Chiptune Quiz-Show Melody!
    quiz_melody = [
        (0, 0.0, "Db6", 0.25, 118),
        (0, 0.5, "Ab5", 0.25, 112),
        (0, 1.0, "F5", 0.25, 112),
        (0, 1.5, "Ab5", 0.25, 114),
        (0, 2.0, "Db6", 0.45, 120),
        (0, 2.667, "Eb6", 0.30, 122),
        (0, 3.333, "F6", 0.45, 124),
        (1, 0.0, "Db6", 0.25, 118),
        (1, 0.5, "Bb5", 0.25, 114),
        (1, 1.0, "F5", 0.25, 112),
        (1, 1.5, "Bb5", 0.25, 114),
        (1, 2.0, "Db6", 0.45, 120),
        (1, 2.667, "C6", 0.30, 118),
        (1, 3.333, "Bb5", 0.45, 116),
        (2, 0.0, "Gb5", 0.25, 114),
        (2, 0.5, "Bb5", 0.25, 116),
        (2, 1.0, "Db6", 0.25, 120),
        (2, 1.5, "Bb5", 0.25, 116),
        (2, 2.0, "Gb6", 0.45, 124),
        (2, 2.667, "F6", 0.30, 122),
        (2, 3.333, "Eb6", 0.45, 120),
        (3, 0.0, "C6", 0.45, 120),
        (3, 0.5, "Ab5", 0.45, 116),
        (3, 1.0, "C6", 0.45, 120),
        (3, 1.5, "Eb6", 0.70, 124),
        # Bars 4-7: frantic arcade quiz finale!
        (4, 0.0, "F6", 0.23, 122),
        (4, 0.25, "Eb6", 0.23, 118),
        (4, 0.5, "Db6", 0.23, 120),
        (4, 0.75, "C6", 0.23, 116),
        (4, 1.0, "Db6", 0.45, 122),
        (4, 1.5, "Ab5", 0.45, 116),
        (4, 2.0, "F5", 0.45, 114),
        (4, 2.667, "Ab5", 0.30, 116),
        (4, 3.333, "Db6", 0.45, 122),
        (5, 0.0, "Bb5", 0.23, 118),
        (5, 0.25, "C6", 0.23, 120),
        (5, 0.5, "Db6", 0.23, 122),
        (5, 0.75, "Eb6", 0.23, 124),
        (5, 1.0, "F6", 0.45, 126),
        (5, 1.5, "Db6", 0.45, 120),
        (5, 2.0, "Bb5", 0.45, 118),
        (5, 2.667, "C6", 0.30, 120),
        (5, 3.333, "Db6", 0.45, 122),
        (6, 0.0, "Gb6", 0.45, 126),
        (6, 0.5, "F6", 0.45, 124),
        (6, 1.0, "Eb6", 0.45, 122),
        (6, 1.5, "Db6", 0.45, 120),
        (6, 2.0, "Bb5", 0.45, 118),
        (6, 2.5, "Db6", 0.45, 120),
        (6, 3.0, "Eb6", 0.45, 122),
        (6, 3.5, "F6", 0.45, 124),
        (7, 0.0, "Eb6", 0.45, 122),
        (7, 0.5, "C6", 0.45, 118),
        (7, 1.0, "Ab5", 0.75, 116),
    ]
    for bo, bt, p, dur, vel in quiz_melody:
        # Bright crisp arcade 8-bit lead (silky 8 kHz LPF prevents harshness)
        chiptune_notes.append(
            NoteEvent(
                pitch=p,
                start_beat=b(INT_BAR + bo, bt),
                duration_beats=dur,
                velocity=vel,
            )
        )

    # Bar 4 end (bar 51): Quiz Buzzer Correct ("Ding-Dong!") + Boing/Spring!
    place(sfx_front, quiz_correct(0.95), tl, b(INT_BAR + 3, 2.15), gain=1.25)
    place(
        sfx_front,
        boing(0.55, base_freq=145.0),
        tl,
        b(INT_BAR + 3, 3.20),
        gain=1.10,
        pan=-0.25,
    )
    # Bar 8 end (bar 55): rapid pitch-down Power Down / Glitch dropping energy to zero!
    place(sfx_front, power_down_glitch(0.88), tl, b(INT_BAR + 7, 1.85), gain=1.05)

    # =========================================================================
    # SECTION 6: VERSE 2: HYPNOSIS HALF-TIME (Bars 56-75 | 20 bars | Bb Minor)
    # =========================================================================
    # Half-time (92.5 BPM perceived): Kick Beat 1, Snare/Clap Beat 3, lurching/swung!
    v2_bass_roots = [
        "Bb1",
        "Bb1",
        "Gb1",
        "Gb1",
        "Eb1",
        "Eb1",
        "F1",
        "F1",
        "Bb1",
        "Bb1",  # Bars 1-10 Trance
        "Bb1",
        "Bb1",
        "Gb1",
        "Gb1",
        "Eb1",
        "Eb1",
        "E1",
        "E1",
        "F1",
        "F1",  # Bars 11-20 Oppression (tritone E1!)
    ]
    # Haunting nursery-rhyme music box lullaby motif (4-bar repeating cycle, hypnotic & eerie)
    mbox_cycle = [
        (0, 0.0, "F5", 1.2, 88),
        (0, 1.5, "Db5", 1.0, 82),
        (0, 2.5, "Bb4", 1.2, 80),
        (1, 0.0, "C5", 1.2, 86),
        (1, 1.5, "Db5", 1.0, 84),
        (1, 2.5, "A4", 1.3, 82),
        (2, 0.0, "Gb5", 1.2, 90),
        (2, 1.5, "F5", 1.0, 84),
        (2, 2.5, "Db5", 1.2, 80),
        (3, 0.0, "C5", 1.2, 86),
        (3, 1.5, "A4", 1.0, 82),
        (3, 2.5, "Bb4", 1.3, 84),
    ]
    for i in range(20):
        bar = V2_BAR + i
        # Half-time lurching drums flowing continuously across all 20 bars (no dead-air dropout!)
        v2_drums_notes.append(
            NoteEvent(
                pitch=KICK,
                start_beat=b(bar, 0.0),
                duration_beats=0.30,
                velocity=96 if i < 10 else 108,
            )
        )
        v2_drums_notes.append(
            NoteEvent(
                pitch=CLAP,
                start_beat=b(bar, 2.0),
                duration_beats=0.25,
                velocity=84 if i < 10 else 98,
            )
        )
        # Subtle swung ghost hat for lurching hypnosis feel
        v2_drums_notes.append(
            NoteEvent(
                pitch=CHH,
                start_beat=b(bar, 1.12),
                duration_beats=0.14,
                velocity=52 if i < 10 else 68,
            )
        )
        v2_drums_notes.append(
            NoteEvent(
                pitch=CHH,
                start_beat=b(bar, 3.12),
                duration_beats=0.14,
                velocity=56 if i < 10 else 72,
            )
        )

        # Deep slow Sine Sub Bass (long held 2-bar notes)
        if i % 2 == 0:
            v2_sub_notes.append(
                NoteEvent(
                    pitch=v2_bass_roots[i],
                    start_beat=b(bar, 0.0),
                    duration_beats=7.6,
                    velocity=102 if i < 10 else 116,
                )
            )

        # Coin Pendulum Clinks in Trance (Bars 1-8)
        if i in (0, 2, 4, 6):
            place(sfx_v2, coin_pendulum(1.6, rate_hz=3.08), tl, b(bar, 0.0), gain=0.95)

        # Oppression (Bars 11-20): Dissonant Detuned Dark Pad + Low-End Rumble creep in!
        if i >= 10 and (i - 10) % 2 == 0:
            # Claustrophobic dissonant cluster: Bb2 + B2 (minor 2nd!) + E3 (tritone!) + F3
            for p_name in ("Bb2", "B2", "E3", "F3"):
                dark_pad_notes.append(
                    NoteEvent(
                        pitch=p_name,
                        start_beat=b(bar, 0.0),
                        duration_beats=7.8,
                        velocity=72 + (i - 10) * 5,
                    )
                )

    # Music Box cycles across all 20 bars (Bars 1-10 Trance & Bars 11-20 Oppression)
    for cycle in range(5):
        c_start = V2_BAR + cycle * 4
        for bo, bt, p, dur, vel in mbox_cycle:
            music_box_notes.append(
                NoteEvent(
                    pitch=p,
                    start_beat=b(c_start + bo, bt),
                    duration_beats=dur,
                    velocity=vel,
                )
            )

    # Low-end oppressive rumble swelling across Verse 2 Bars 11-20
    rumble_buf = SFX.render(
        "sub_drop",
        duration_seconds=tl.beats_to_seconds(40.0),
        params={"f_start": 72.0, "f_end": 34.0},
    )
    # Reverse-envelope it so it creeps IN from quiet to oppressive!
    t_r = np.linspace(0.0, 1.0, rumble_buf.num_samples, dtype=np.float32)
    rumble_shaped = AudioBuffer(rumble_buf.data * (t_r**1.8))
    place(sfx_rumble, rumble_shaped, tl, b(V2_BAR + 10, 0.0), gain=0.90)

    # =========================================================================
    # SECTION 7: BRIDGE (Bars 76-91 | 16 bars | Bb Minor -> A7 pivot)
    # =========================================================================
    # Bar 1 Beat 1 (bar 76): Unmistakable warm-filtered Warning Siren + Error Buzzer shattering hypnosis!
    place(sfx_front, quiz_wrong(0.85, mode="siren"), tl, b(BR_BAR, 0.0), gain=0.95)
    place(sfx_front, quiz_wrong(0.55, mode="buzzer"), tl, b(BR_BAR, 0.0), gain=0.80)

    bridge_chords = [
        "Bbm",
        "Gb",
        "Ebm",
        "F7",
        "Bbm",
        "Gb",
        "Ebm",
        "F7",
        "Bbm",
        "Gb",
        "Ab",
        "Db",
        "Gb",
        "Ebm",
        "A7",
        "A7",  # Bars 15-16: A7 dominant pivot to D Major (+1 semitone)!
    ]
    for i, sym in enumerate(bridge_chords):
        bar = BR_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        voicing = ch.voicing(octave=4, spread=False)
        is_last = i == 15  # Bar 91 beat 3.5-4.0: Hard silence!

        # Mechanical 4/4 kick & snare returning at 185 BPM
        for bt in (0.0, 1.0, 2.0, 3.0):
            if is_last and bt >= 3.5:
                continue
            kick_notes.append(
                NoteEvent(
                    pitch=KICK,
                    start_beat=b(bar, bt),
                    duration_beats=0.22,
                    velocity=112 if i < 8 else 124,
                )
            )
        if i < 12:
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 1.0),
                    duration_beats=0.20,
                    velocity=108,
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=SNARE,
                    start_beat=b(bar, 3.0),
                    duration_beats=0.20,
                    velocity=112,
                )
            )
            for step in range(16):
                drums_notes.append(
                    NoteEvent(
                        pitch=CHH,
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.10,
                        velocity=86 if step % 2 == 0 else 60,
                    )
                )
        elif i == 12:
            for step in range(8):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.5),
                        duration_beats=0.16,
                        velocity=92 + step * 3,
                    )
                )
        elif i == 13:
            for step in range(16):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.25),
                        duration_beats=0.12,
                        velocity=102 + step,
                    )
                )
        elif i == 14:
            for step in range(32):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.125),
                        duration_beats=0.08,
                        velocity=112 + (step % 15),
                    )
                )
        elif i == 15:
            # 32nd snare roll up to beat 3.5, then HARD SILENCE on final half-beat!
            for step in range(28):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, step * 0.125),
                        duration_beats=0.08,
                        velocity=120 + (step % 7),
                    )
                )

        # Cold 16th-note Arpeggiated Synth across Bridge
        arp_pitches = [voicing[0], voicing[1], voicing[-1], voicing[0] + 12]
        max_steps = 14 if is_last else 16
        for step in range(max_steps):
            bridge_arp_notes.append(
                NoteEvent(
                    pitch=arp_pitches[step % 4],
                    start_beat=b(bar, step * 0.25),
                    duration_beats=0.20,
                    velocity=102,
                )
            )

        # Off-beat bass intensifies in Bars 9-16
        for ob in (0.5, 1.5, 2.5, 3.5):
            if is_last and ob >= 3.5:
                continue
            sub_bass_notes.append(
                NoteEvent(
                    pitch=bass_p,
                    start_beat=b(bar, ob),
                    duration_beats=0.42,
                    velocity=102 if i < 8 else 122,
                )
            )
            grit_bass_notes.append(
                NoteEvent(
                    pitch=bass_p + 12,
                    start_beat=b(bar, ob),
                    duration_beats=0.40,
                    velocity=96 if i < 8 else 118,
                )
            )

        # Bars 9-16: Chopped Electric Guitar + Staccato Piano stack back in!
        if i >= 8:
            gtr_v = [bass_p + 12, bass_p + 19]
            for bt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                if is_last and bt >= 3.5:
                    continue
                for p in gtr_v:
                    (guitar_l_notes if int(bt) % 2 == 0 else guitar_r_notes).append(
                        NoteEvent(
                            pitch=p,
                            start_beat=b(bar, bt),
                            duration_beats=0.22,
                            velocity=112,
                        )
                    )
                for p in voicing:
                    staccato_piano_notes.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=b(bar, bt),
                            duration_beats=0.16,
                            velocity=108,
                        )
                    )

        # Ascending tense Bridge lead line (bright octave, pivoting sharply to C#6/E6/G6 on A7!)
        if i < 14:
            lead_p = voicing[-1] + 12
            lead_l_notes.append(
                NoteEvent(
                    pitch=lead_p,
                    start_beat=b(bar, 0.0),
                    duration_beats=1.8,
                    velocity=106 + i,
                )
            )
            lead_r_notes.append(
                NoteEvent(
                    pitch=lead_p,
                    start_beat=b(bar, 2.0),
                    duration_beats=1.8,
                    velocity=106 + i,
                )
            )
        elif i == 14:
            # A7 dominant pivot!
            for idx_a, pn in enumerate(("A5", "C#6", "E6", "G6")):
                lead_l_notes.append(
                    NoteEvent(
                        pitch=pn,
                        start_beat=b(bar, idx_a * 1.0),
                        duration_beats=0.90,
                        velocity=120 + idx_a * 2,
                    )
                )
                lead_r_notes.append(
                    NoteEvent(
                        pitch=pn,
                        start_beat=b(bar, idx_a * 1.0),
                        duration_beats=0.90,
                        velocity=120 + idx_a * 2,
                    )
                )
        else:
            # Bar 16 beats 1-3.5: bright A7 climax into +1 semitone D Major!
            lead_l_notes.append(
                NoteEvent(
                    pitch="A5", start_beat=b(bar, 0.0), duration_beats=1.4, velocity=122
                )
            )
            lead_l_notes.append(
                NoteEvent(
                    pitch="C#6",
                    start_beat=b(bar, 1.5),
                    duration_beats=1.9,
                    velocity=125,
                )
            )
            lead_r_notes.append(
                NoteEvent(
                    pitch="E6", start_beat=b(bar, 0.0), duration_beats=1.4, velocity=122
                )
            )
            lead_r_notes.append(
                NoteEvent(
                    pitch="G6", start_beat=b(bar, 1.5), duration_beats=1.9, velocity=125
                )
            )

    # Multiple Warm Risers stacking across Bridge Bars 9-16 + crisp Reverse Suck bridging into Final Chorus!
    br_riser_dur = tl.beats_to_seconds(31.5)
    place(sfx_front, white_noise_riser(br_riser_dur), tl, b(BR_BAR + 8, 0.0), gain=0.72)
    place(
        sfx_front,
        pitch_up_sweep(tl.beats_to_seconds(15.5)),
        tl,
        b(BR_BAR + 12, 0.0),
        gain=0.65,
    )
    place(
        sfx_front,
        reverse_suck(tl.beats_to_seconds(0.55), root_midi=note_to_midi("D3")),
        tl,
        b(BR_BAR + 15, 3.45),
        gain=0.95,
    )

    # =========================================================================
    # SECTION 8: FINAL CHORUS (Bars 92-107 | D Major +1 Semitone | Energy 100%)
    # =========================================================================
    ch2_chords = [
        ("GM7", None),
        ("F#7", None),
        ("Bm7", None),
        ("D7", None),
        ("GM7", None),
        ("F#7", None),
        ("G", "A"),
        ("D", None),
        ("GM7", None),
        ("F#7", None),
        ("Bm7", None),
        ("D7", None),
        ("GM7", None),
        ("F#7", None),
        ("G", "A"),
        ("D", None),
    ]
    for i, (sym1, sym2) in enumerate(ch2_chords):
        bar = CH2_BAR + i
        for bt in (0.0, 1.0, 2.0, 3.0):
            kick_notes.append(
                NoteEvent(
                    pitch=KICK, start_beat=b(bar, bt), duration_beats=0.24, velocity=127
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=OHH,
                    start_beat=b(bar, bt + 0.5),
                    duration_beats=0.24,
                    velocity=114,
                )
            )
            # Relentless continuous Ride/Crash Cymbal wall filling 8kHz+!
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=RIDE, start_beat=b(bar, bt), duration_beats=0.50, velocity=112
                )
            )
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=RIDE,
                    start_beat=b(bar, bt + 0.5),
                    duration_beats=0.45,
                    velocity=98,
                )
            )
        if i % 2 == 0:
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=CRASH,
                    start_beat=b(bar, 0.0),
                    duration_beats=1.8,
                    velocity=122,
                )
            )
        for step in range(16):
            drums_notes.append(
                NoteEvent(
                    pitch=CHH,
                    start_beat=b(bar, step * 0.25),
                    duration_beats=0.10,
                    velocity=90 if step % 2 == 0 else 66,
                )
            )
        drums_notes.append(
            NoteEvent(
                pitch=SNARE, start_beat=b(bar, 1.0), duration_beats=0.22, velocity=122
            )
        )
        drums_notes.append(
            NoteEvent(
                pitch=SNARE, start_beat=b(bar, 3.0), duration_beats=0.22, velocity=124
            )
        )

        halves = [(sym1, 0.0, 2.0), (sym2, 2.0, 2.0)] if sym2 else [(sym1, 0.0, 4.0)]
        for sym, h_start, h_len in halves:
            ch = Chord.parse(sym)
            bass_p = ch.bass_note(octave=2)
            voicing = ch.voicing(octave=4, spread=False)
            for ob in [h_start + 0.5 + k for k in range(int(h_len))]:
                sub_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p,
                        start_beat=b(bar, ob),
                        duration_beats=0.44,
                        velocity=126,
                    )
                )
                grit_bass_notes.append(
                    NoteEvent(
                        pitch=bass_p + 12,
                        start_beat=b(bar, ob),
                        duration_beats=0.42,
                        velocity=122,
                    )
                )
            for bt in [h_start + k for k in range(int(h_len))]:
                for p in voicing:
                    supersaw_chords_notes.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=b(bar, bt),
                            duration_beats=0.90,
                            velocity=118,
                        )
                    )
            for bt in (
                (0.0, 0.75, 1.5) if h_len == 2.0 else (0.0, 0.75, 1.5, 2.0, 2.75, 3.5)
            ):
                for p in voicing:
                    staccato_piano_notes.append(
                        NoteEvent(
                            pitch=p + 12,
                            start_beat=b(bar, h_start + bt),
                            duration_beats=0.16,
                            velocity=110,
                        )
                    )

    # Transposed +1 semitone Dual Leads + Silky High-Octave Synth Layer soaring smoothly up to D6!
    ch2_mel = _chorus_melody(CH2_BAR, transpose=+1)
    for ev in ch2_mel:
        lead_l_notes.append(ev)
        lead_r_notes.append(ev)
        lead_r_notes.append(
            NoteEvent(
                pitch=ev.pitch - 12,
                start_beat=ev.start_beat,
                duration_beats=ev.duration_beats,
                velocity=max(84, ev.velocity - 12),
            )
        )
        # Silky soaring upper sheen up to F#6 (MIDI 90) for euphoric +1 semitone climax
        scream_p = ev.pitch if ev.pitch >= 83 else ev.pitch + 12
        screaming_lead_notes.append(
            NoteEvent(
                pitch=min(90, scream_p),
                start_beat=ev.start_beat,
                duration_beats=ev.duration_beats,
                velocity=100,
            )
        )

    # =========================================================================
    # SECTION 9: OUTRO (Bars 108-116 | 9 bars | D Major | Energy 100% -> Hard 0%)
    # =========================================================================
    outro_chords = ["G", "A", "F#7/A#", "Bm", "G", "A", "F#7/A#", "Bm"]
    for i, sym in enumerate(outro_chords):
        bar = OUT_BAR + i
        ch = Chord.parse(sym)
        bass_p = ch.bass_note(octave=2)
        voicing = ch.voicing(octave=4, spread=False)

        for bt in (0.0, 1.0, 2.0, 3.0):
            kick_notes.append(
                NoteEvent(
                    pitch=KICK, start_beat=b(bar, bt), duration_beats=0.24, velocity=127
                )
            )
            drums_notes.append(
                NoteEvent(
                    pitch=OHH,
                    start_beat=b(bar, bt + 0.5),
                    duration_beats=0.24,
                    velocity=116,
                )
            )
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=RIDE, start_beat=b(bar, bt), duration_beats=0.48, velocity=114
                )
            )
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=RIDE,
                    start_beat=b(bar, bt + 0.5),
                    duration_beats=0.44,
                    velocity=102,
                )
            )
        if i % 2 == 0:
            cymbal_wall_notes.append(
                NoteEvent(
                    pitch=CRASH,
                    start_beat=b(bar, 0.0),
                    duration_beats=1.8,
                    velocity=126,
                )
            )
        drums_notes.append(
            NoteEvent(
                pitch=SNARE, start_beat=b(bar, 1.0), duration_beats=0.22, velocity=124
            )
        )
        drums_notes.append(
            NoteEvent(
                pitch=SNARE, start_beat=b(bar, 3.0), duration_beats=0.22, velocity=126
            )
        )
        if i == 7:
            # Frantic snare fill on bar 115 beats 3-4 right into the Bar 9 Beat 1 tutti slam!
            for step in range(8):
                drums_notes.append(
                    NoteEvent(
                        pitch=SNARE,
                        start_beat=b(bar, 2.0 + step * 0.25),
                        duration_beats=0.14,
                        velocity=116 + step,
                    )
                )

        for ob in (0.5, 1.5, 2.5, 3.5):
            sub_bass_notes.append(
                NoteEvent(
                    pitch=bass_p,
                    start_beat=b(bar, ob),
                    duration_beats=0.44,
                    velocity=127,
                )
            )
            grit_bass_notes.append(
                NoteEvent(
                    pitch=bass_p + 12,
                    start_beat=b(bar, ob),
                    duration_beats=0.42,
                    velocity=124,
                )
            )
        for bt in (0.0, 1.0, 2.0, 3.0):
            for p in voicing:
                supersaw_chords_notes.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=b(bar, bt),
                        duration_beats=0.90,
                        velocity=122,
                    )
                )
        for bt in (0.0, 0.5, 0.75, 1.5, 2.0, 2.5, 3.0, 3.5):
            for p in voicing:
                staccato_piano_notes.append(
                    NoteEvent(
                        pitch=p + 12,
                        start_beat=b(bar, bt),
                        duration_beats=0.16,
                        velocity=112,
                    )
                )

    # Reprise Intro's iconic Circus Supersaw Riff transposed +1 semitone to D Major (bright & sparkling)!
    outro_riff = _circus_riff_melody(OUT_BAR, transpose=+1)
    circus_lead_notes.extend(outro_riff)
    for ev in outro_riff:
        screaming_lead_notes.append(
            NoteEvent(
                pitch=min(90, ev.pitch),
                start_beat=ev.start_beat,
                duration_beats=ev.duration_beats,
                velocity=98,
            )
        )

    # Cartoon SFX Chaos layered across Outro Bars 1-8 (warm, ear-safe levels)!
    place(
        sfx_front,
        slide_whistle(0.40, direction="up"),
        tl,
        b(OUT_BAR + 1, 3.0),
        gain=0.80,
        pan=-0.35,
    )
    place(
        sfx_front,
        boing(0.50, base_freq=145.0),
        tl,
        b(OUT_BAR + 3, 2.75),
        gain=0.95,
        pan=0.35,
    )
    place(sfx_front, squeaky_toy(0.20), tl, b(OUT_BAR + 5, 3.0), gain=0.80, pan=-0.30)
    place(sfx_front, cartoon_pop(0.14), tl, b(OUT_BAR + 6, 3.5), gain=0.95, pan=0.30)
    place(sfx_front, quiz_correct(0.75), tl, b(OUT_BAR + 7, 2.5), gain=0.90, pan=0.0)

    # Bar 9 Beat 1 (bar 116): MASSIVE D MAJOR PUNCHY TUTTI HIT + SUB DROP!
    tutti_beat = b(OUT_BAR + 8, 0.0)
    kick_notes.append(
        NoteEvent(pitch=KICK, start_beat=tutti_beat, duration_beats=0.25, velocity=127)
    )
    drums_notes.append(
        NoteEvent(pitch=SNARE, start_beat=tutti_beat, duration_beats=0.25, velocity=127)
    )
    cymbal_wall_notes.append(
        NoteEvent(pitch=CRASH, start_beat=tutti_beat, duration_beats=0.50, velocity=127)
    )
    sub_bass_notes.append(
        NoteEvent(pitch="D2", start_beat=tutti_beat, duration_beats=0.30, velocity=127)
    )
    grit_bass_notes.append(
        NoteEvent(pitch="D3", start_beat=tutti_beat, duration_beats=0.30, velocity=127)
    )
    for p_name in ("D4", "F#4", "A4", "D5"):
        supersaw_chords_notes.append(
            NoteEvent(
                pitch=p_name, start_beat=tutti_beat, duration_beats=0.30, velocity=127
            )
        )
        staccato_piano_notes.append(
            NoteEvent(
                pitch=p_name, start_beat=tutti_beat, duration_beats=0.25, velocity=127
            )
        )
    lead_l_notes.append(
        NoteEvent(pitch="D5", start_beat=tutti_beat, duration_beats=0.30, velocity=127)
    )
    lead_r_notes.append(
        NoteEvent(pitch="D5", start_beat=tutti_beat, duration_beats=0.30, velocity=127)
    )
    screaming_lead_notes.append(
        NoteEvent(pitch="A5", start_beat=tutti_beat, duration_beats=0.30, velocity=110)
    )
    place(
        sfx_front,
        SFX.render(
            "sub_drop", duration_seconds=0.35, params={"f_start": 110.0, "f_end": 38.0}
        ),
        tl,
        tutti_beat,
        gain=1.25,
    )
    place(sfx_front, white_noise_downlifter(0.25), tl, tutti_beat, gain=0.80)

    # =========================================================================
    # 2. RENDER DRY STEMS FROM MULTI-ENGINE SYNTHS & DRUM KITS
    # =========================================================================
    kit = DrumKit(
        {
            KICK: "b-kick-hardcore",
            SNARE: "b-snare-hardcore",
            CLAP: "b-clap-tight",
            CHH: "b-hat-crisp",
            OHH: "b-openhat-rave",
            CRASH: "b-crash",
            RIDE: "b-ride",
            PERC: "b-perc-rim",
        }
    )

    # Render all DrumKit, SFZ Piano, and Faust Synth stems via unified parallel path
    piano_sfz = StudioBundle.load_sfz("salamander-piano", "*Salamander*.sfz")
    pre_pedal_cc = sustain_pedal_events(
        [b(PRE1_BAR + i, 0.0) for i in range(7)], release_gap_beats=0.06
    )
    stem_tasks = [
        RenderTask(
            "kick",
            instrument=kit,
            notes=kick_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "drums",
            instrument=kit,
            notes=drums_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "cymbal_wall",
            instrument=kit,
            notes=cymbal_wall_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "v2_drums",
            instrument=kit,
            notes=v2_drums_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "staccato_piano",
            instrument=piano_sfz,
            notes=staccato_piano_notes,
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "release_override": 0.028,
                "gain": 1.15,
            },
        ),
        RenderTask(
            "sustain_piano",
            instrument=piano_sfz,
            notes=sustain_piano_notes,
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "cc_events": pre_pedal_cc,
                "gain": 1.10,
            },
        ),
        RenderTask(
            "sub_bass",
            instrument=Synth("sub_bass", num_voices=2),
            notes=sub_bass_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "grit_bass",
            instrument=Synth(
                "grit_saw_bass", num_voices=2, params={"cutoff": 2200.0, "drive": 2.0}
            ),
            notes=grit_bass_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "pluck_bass",
            instrument=Synth("lynx_pluck", num_voices=2),
            notes=pluck_bass_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "v2_sub",
            instrument=Synth("sub_bass", num_voices=2),
            notes=v2_sub_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "supersaw_chords",
            instrument=Synth("lynx_supersaw", num_voices=12, params={"cutoff": 9500.0}),
            notes=supersaw_chords_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "circus_lead",
            instrument=Synth(
                "hyper_supersaw",
                num_voices=1,
                params={
                    "detune": 0.015,
                    "cutoff": 9800.0,
                    "glide": 0.025,
                    "release": 0.08,
                },
            ),
            notes=circus_lead_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "lead_l",
            instrument=Synth(
                "pulse_lead",
                num_voices=2,
                params={"duty": 0.32, "cutoff": 8500.0, "glide": 0.015},
            ),
            notes=lead_l_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "lead_r",
            instrument=Synth(
                "formant_saw_lead", num_voices=4, params={"drive": 1.6, "glide": 0.015}
            ),
            notes=lead_r_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "screaming_lead",
            instrument=Synth("screaming_lead", num_voices=2, params={"glide": 0.012}),
            notes=screaming_lead_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "guitar_l",
            instrument=Synth(
                "overdrive_guitar",
                num_voices=4,
                params={"drive": 2.8, "release": 0.015},
            ),
            notes=guitar_l_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "guitar_r",
            instrument=Synth(
                "overdrive_guitar",
                num_voices=4,
                params={"drive": 2.8, "release": 0.015},
            ),
            notes=guitar_r_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "calliope",
            instrument=Synth("calliope", num_voices=4),
            notes=calliope_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "chiptune",
            instrument=Synth(
                "chiptune_arp",
                num_voices=2,
                params={"pw_rate": 12.33, "cutoff": 8000.0},
            ),
            notes=chiptune_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "chiptune_arp",
            instrument=Synth(
                "chiptune_arp",
                num_voices=4,
                params={"pw_rate": 12.33, "cutoff": 7400.0},
            ),
            notes=chiptune_arp_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "wide_pad",
            instrument=Synth("juno_chorus_pad", num_voices=12),
            notes=wide_pad_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "music_box_raw",
            instrument=Synth("eerie_music_box", num_voices=6, params={"wow": 0.0068}),
            notes=music_box_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "music_box_bell",
            instrument=Synth("lynx_bell", num_voices=6),
            notes=music_box_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "dark_pad",
            instrument=Synth(
                "dissonant_dark_pad", num_voices=8, params={"cutoff": 720.0}
            ),
            notes=dark_pad_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
        RenderTask(
            "bridge_arp",
            instrument=Synth("lynx_pluck", num_voices=4),
            notes=bridge_arp_notes,
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
        ),
    ]
    stems = render_tasks_parallel(stem_tasks)
    del piano_sfz, stem_tasks
    clear_sfz_caches()

    kick_buf = stems.pop("kick")
    drums_buf = stems.pop("drums")
    cymbal_wall_buf = stems.pop("cymbal_wall")
    v2_drums_buf = stems.pop("v2_drums")
    staccato_piano_buf = stems.pop("staccato_piano")
    sustain_piano_buf = stems.pop("sustain_piano")
    sub_bass_buf = stems.pop("sub_bass")
    grit_bass_buf = stems.pop("grit_bass")
    pluck_bass_buf = stems.pop("pluck_bass")
    v2_sub_buf = stems.pop("v2_sub")
    supersaw_chords_buf = stems.pop("supersaw_chords")
    circus_lead_buf = stems.pop("circus_lead")
    lead_l_buf = stems.pop("lead_l")
    lead_r_buf = stems.pop("lead_r")
    screaming_lead_buf = stems.pop("screaming_lead")
    guitar_l_buf = stems.pop("guitar_l")
    guitar_r_buf = stems.pop("guitar_r")
    calliope_buf = stems.pop("calliope")
    chiptune_buf = stems.pop("chiptune")
    chiptune_arp_buf = stems.pop("chiptune_arp")
    wide_pad_buf = stems.pop("wide_pad")
    music_box_buf = AudioBuffer.layer(
        [stems.pop("music_box_raw"), stems.pop("music_box_bell")], weights=[0.72, 0.38]
    )
    dark_pad_buf = stems.pop("dark_pad")
    bridge_arp_buf = stems.pop("bridge_arp")
    del stems
    gc.collect()

    # =========================================================================
    # 3. CONSOLE MIXING, AUTOMATION, FILTER SWEEPS, TAPE STOP & GLITCH FILLS
    # =========================================================================
    # Smooth +1.2 dB climax push for Final Chorus & Outro (NO mid-song hard digital mutes!
    # Natural EDM/J-Core turnarounds let reverb/delay tails & Reverse Suck bridge smoothly.)
    climax_gate_lane = AutomationLane.from_pairs(
        [
            (0.0, 0.0),
            (b(CH2_BAR, -0.05), 0.0),
            (b(CH2_BAR, 0.00), +1.2),
            (b(TOTAL_BARS, 0.0), +1.2),
        ],
        curve="linear",
    )

    # Bridge narrow-radio BPF sweep (Bars 1-8 narrow 650-2400Hz -> Bars 9-16 opening to full bandwidth!)
    bridge_low_lane = AutomationLane.from_pairs(
        [
            (0.0, 20.0),
            (b(BR_BAR, 0.0), 20.0),
            (b(BR_BAR, 0.10), 650.0),
            (b(BR_BAR + 8, 0.0), 650.0),
            (b(BR_BAR + 14, 0.0), 20.0),
            (b(TOTAL_BARS, 0.0), 20.0),
        ],
        curve="smooth",
    )
    bridge_high_lane = AutomationLane.from_pairs(
        [
            (0.0, 20000.0),
            (b(BR_BAR, 0.0), 20000.0),
            (b(BR_BAR, 0.10), 2400.0),
            (b(BR_BAR + 8, 0.0), 2400.0),
            (b(BR_BAR + 14, 0.0), 20000.0),
            (b(TOTAL_BARS, 0.0), 20000.0),
        ],
        curve="smooth",
    )

    # Shared Aux Returns (Bright Silky Abbey Road Plate + Crisp Ping-Pong Delay + Murky Dark Reverb for Verse 2!)
    session.add_aux(
        "plate",
        fx=FXChain().convolution_reverb(
            "studio_plate",
            mix=1.0,
            pre_delay_ms=16.0,
            hp_hz=350.0,
            lp_hz=8200.0,
        ),
        fader_db=-7.5,
    )
    session.add_aux(
        "delay",
        fx=FXChain().ping_pong_delay(
            delay_seconds=tl.beats_to_seconds(0.75),
            feedback=0.28,
            mix=1.0,
            hp_hz=350.0,
            lp_hz=7200.0,
        ),
        fader_db=-10.0,
    )
    session.add_aux(
        "dark_verb",
        fx=FXChain().convolution_reverb(
            "concert_hall",
            mix=1.0,
            pre_delay_ms=30.0,
            hp_hz=260.0,
            lp_hz=2400.0,
        ),
        fader_db=-6.0,
    )
    # Match dark_verb to Verse 2 dynamics continuously (zero dead-air mute at Bar 9-10!) & cut cleanly before Bridge Siren!
    session.buses["dark_verb"].volume_automation = AutomationLane.from_pairs(
        [
            (0.0, -96.0),
            (b(V2_BAR, -0.02), -96.0),
            (b(V2_BAR, 0.0), -7.5),
            (b(V2_BAR + 10, 0.0), -7.5),
            (
                b(V2_BAR + 19, 3.0),
                -2.5,
            ),  # Murky dark reverb swells into Oppression climax!
            (b(BR_BAR, -0.02), -2.5),
            (b(BR_BAR, 0.0), -96.0),
        ],
        curve="linear",
    )

    # Submix Buses (LYNX Channel Chains + Genuine Dynamic EQ 2.8/4.6 kHz + Tight Balanced Low-End!)
    session.add_bus(
        "kick_bus",
        fader_db=+1.5,
        fx=FXChain()
        .mono_below(120.0)
        .peak_eq(2800.0, -2.0, q=1.5)
        .automated_filter(
            mode="bandpass",
            cutoff_lane=bridge_low_lane,
            high_cutoff_lane=bridge_high_lane,
            timeline=tl,
        )
        .compressor(threshold_db=-8.0, ratio=3.5, attack_ms=4.0, release_ms=45.0),
        volume_automation=climax_gate_lane,
    )
    session.add_bus(
        "drums_bus",
        fx=get_track_chain("tight_kit", bpm=BPM)
        .highpass(90.0)
        .dynamic_eq(
            freq_hz=4600.0,
            q=1.5,
            threshold_db=-24.0,
            max_cut_db=3.5,
            ratio=3.0,
            attack_ms=6.0,
            release_ms=80.0,
        )
        .automated_filter(
            mode="bandpass",
            cutoff_lane=bridge_low_lane,
            high_cutoff_lane=bridge_high_lane,
            timeline=tl,
        ),
        volume_automation=climax_gate_lane,
    )
    session.add_bus(
        "bass_bus",
        fader_db=-1.0,
        fx=get_track_chain("round_low", bpm=BPM)
        .mono_below(130.0)
        .automated_filter(
            mode="bandpass",
            cutoff_lane=bridge_low_lane,
            high_cutoff_lane=bridge_high_lane,
            timeline=tl,
        ),
        volume_automation=climax_gate_lane,
    )
    session.add_bus(
        "synths_bus",
        fx=FXChain()
        .highpass(130.0)
        .peak_eq(310.0, -2.0, q=1.1)
        # Genuine Dynamic EQ taming 2.8 kHz & 4.6 kHz bursts (especially 1:05-1:18 & 1:42-2:24!)
        .dynamic_eq(
            freq_hz=2800.0,
            q=1.5,
            threshold_db=-24.0,
            max_cut_db=5.0,
            ratio=3.5,
            attack_ms=6.0,
            release_ms=85.0,
        )
        .dynamic_eq(
            freq_hz=4600.0,
            q=1.5,
            threshold_db=-26.0,
            max_cut_db=4.5,
            ratio=3.5,
            attack_ms=6.0,
            release_ms=85.0,
        )
        .automated_filter(
            mode="bandpass",
            cutoff_lane=bridge_low_lane,
            high_cutoff_lane=bridge_high_lane,
            timeline=tl,
        )
        # Warm Tube Saturation on Synth Bus during Final Chorus & Outro (keeping silky highs intact!)
        .windowed(
            start_beat=b(CH2_BAR, 0.0),
            end_beat=b(TOTAL_BARS, 0.0),
            timeline=tl,
            fn=goal_knob("warm", amount=0.28, bpm=BPM),
        ),
        volume_automation=climax_gate_lane,
    )
    session.add_bus(
        "leads_bus",
        fx=FXChain()
        .highpass(170.0)
        .dynamic_eq(
            freq_hz=2800.0,
            q=1.5,
            threshold_db=-22.0,
            max_cut_db=4.5,
            ratio=3.5,
            attack_ms=6.0,
            release_ms=80.0,
        )
        .dynamic_eq(
            freq_hz=4600.0,
            q=1.6,
            threshold_db=-24.0,
            max_cut_db=4.5,
            ratio=3.5,
            attack_ms=6.0,
            release_ms=80.0,
        )
        .high_shelf(7500.0, +1.5)
        .stereo_width(1.12)
        .add_stage(
            lambda buf: ducked_dark_echo(
                buf,
                bpm=BPM,
                note="8n.",
                feedback=0.26,
                mix=0.14,
                hp_hz=350.0,
                lp_hz=6800.0,
                duck_amount=0.45,
            )
        )
        .automated_filter(
            mode="bandpass",
            cutoff_lane=bridge_low_lane,
            high_cutoff_lane=bridge_high_lane,
            timeline=tl,
        )
        .compressor(threshold_db=-12.0, ratio=3.0, attack_ms=8.0, release_ms=75.0),
        volume_automation=climax_gate_lane,
    )

    # Dedicated Verse 2 Hypnosis Bus: healthy presence, brief continuous Tape Stop bend at Bar 10 end (ZERO silence hole!)
    v2_energy_lane = AutomationLane.from_pairs(
        [
            (0.0, 0.0),
            (
                b(V2_BAR, 0.0),
                -7.5,
            ),  # Present, atmospheric eerie trance (~-8.5 to -9.5 LUFS)
            (b(V2_BAR + 8, 0.0), -8.5),  # Gentle tension dip without dropping out
            (b(V2_BAR + 10, 0.0), -8.0),  # Smooth handoff into Oppression
            (b(V2_BAR + 19, 3.0), -3.5),  # Claustrophobic build before Siren shatters!
            (b(BR_BAR, -0.02), -3.5),
            (b(BR_BAR, 0.0), -96.0),
        ],
        curve="smooth",
    )
    session.add_bus(
        "verse2_bus",
        fx=FXChain()
        .highpass(38.0)
        .low_shelf(115.0, -3.5)
        .tape_stop(
            start_beat=b(V2_BAR + 9, 2.0),
            duration_beats=2.0,
            timeline=tl,
            curve=1.8,
            silence_after_beats=0.0,
        )
        # Gradually intensifying Bitcrusher across Oppression Bars 11-20!
        .windowed(
            start_beat=b(V2_BAR + 12, 0.0),
            end_beat=b(V2_BAR + 16, 0.0),
            timeline=tl,
            fn=FXChain().bitcrusher(bits=9.0, sample_rate_div=2, mix=0.45),
        )
        .windowed(
            start_beat=b(V2_BAR + 16, 0.0),
            end_beat=b(BR_BAR, 0.0),
            timeline=tl,
            fn=FXChain().bitcrusher(bits=5.5, sample_rate_div=4, mix=0.75),
        ),
        volume_automation=v2_energy_lane,
    )

    # Subtle Verse 1 playful LPF sweep on chopped guitar & calliope (opening/closing across bars 1-16!)
    v1_filter_lane = AutomationLane.from_pairs(
        [
            (0.0, 19500.0),
            (b(V1_BAR, 0.0), 2200.0),
            (b(V1_BAR + 4, 0.0), 5400.0),
            (b(V1_BAR + 8, 0.0), 2600.0),
            (b(V1_BAR + 14, 0.0), 7800.0),
            (b(PRE1_BAR, 0.0), 19500.0),
            (b(TOTAL_BARS, 0.0), 19500.0),
        ],
        curve="smooth",
    )

    # Track Strip Placement — Clear 3D Front-to-Back Depth!
    # FOREGROUND (focused center, crisp, drier): Kick, Sub/Grit Bass, Dual Main Leads, Circus Lead
    session.add_track("kick", kick_buf, trim_db=+2.0, bus="kick_bus")
    session.add_track(
        "drums_perc", drums_buf, trim_db=+0.5, bus="drums_bus", sends={"plate": -12.0}
    )
    session.add_track(
        "cymbal_wall",
        cymbal_wall_buf,
        trim_db=-5.0,
        width=1.45,
        fx=FXChain()
        .highpass(4500.0)
        .dynamic_eq(
            freq_hz=5200.0, q=1.4, threshold_db=-26.0, max_cut_db=4.0, ratio=3.5
        )
        .lowpass(15000.0),
        bus="drums_bus",
        sends={"plate": -6.5},
    )

    session.add_track(
        "sub_bass",
        sub_bass_buf,
        trim_db=-1.5,
        fx=FXChain().lowpass(115.0),
        bus="bass_bus",
    )
    session.add_track("grit_saw_bass", grit_bass_buf, trim_db=-1.0, bus="bass_bus")
    session.add_track("pluck_bass", pluck_bass_buf, trim_db=0.0, bus="bass_bus")

    # BACKGROUND (pushed back ~3 dB, softened highs, wider stereo, deeper reverb send!)
    session.add_track(
        "supersaw_chords",
        supersaw_chords_buf,
        trim_db=-4.5,
        width=1.55,
        fx=FXChain().lowpass(7200.0).high_shelf(5500.0, -2.0),
        bus="synths_bus",
        sends={"plate": -5.5},
    )
    # FOREGROUND LEADS (dry, focused, front-plane!)
    session.add_track(
        "circus_lead",
        circus_lead_buf,
        trim_db=+2.2,
        width=1.08,
        bus="leads_bus",
        sends={"plate": -11.5, "delay": -12.5},
    )
    session.add_track(
        "lead_l_pulse",
        lead_l_buf,
        trim_db=+1.8,
        pan=-0.26,
        bus="leads_bus",
        sends={"plate": -12.0, "delay": -12.5},
    )
    session.add_track(
        "lead_r_formant",
        lead_r_buf,
        trim_db=+2.0,
        pan=+0.26,
        bus="leads_bus",
        sends={"plate": -12.0, "delay": -12.5},
    )
    # BACKGROUND SHIMMER LAYER
    session.add_track(
        "screaming_lead",
        screaming_lead_buf,
        trim_db=-4.8,
        width=1.42,
        fx=FXChain()
        .highpass(550.0)
        .dynamic_eq(
            freq_hz=3600.0, q=1.5, threshold_db=-24.0, max_cut_db=4.5, ratio=3.5
        )
        .dynamic_eq(
            freq_hz=5200.0, q=1.6, threshold_db=-26.0, max_cut_db=3.5, ratio=3.0
        )
        .lowpass(10800.0),
        bus="leads_bus",
        sends={"plate": -6.0, "delay": -9.5},
    )

    session.add_track(
        "staccato_piano",
        staccato_piano_buf,
        trim_db=+1.8,
        pan=-0.14,
        fx=FXChain()
        .highpass(180.0)
        .peak_eq(300.0, -1.8, q=1.0)
        .high_shelf(6500.0, +2.2),
        bus="synths_bus",
        sends={"plate": -11.0},
    )
    session.add_track(
        "sustain_piano",
        sustain_piano_buf,
        trim_db=+1.5,
        pan=0.0,
        fx=FXChain()
        .highpass(140.0)
        .peak_eq(300.0, -1.8, q=1.0)
        .high_shelf(6500.0, +1.5),
        bus="synths_bus",
        sends={"plate": -6.0},
    )
    session.add_track(
        "guitar_l",
        guitar_l_buf,
        trim_db=-1.5,
        pan=-0.62,
        fx=FXChain()
        .highpass(220.0)
        .automated_filter(mode="lowpass", cutoff_lane=v1_filter_lane, timeline=tl)
        .trance_gate(bpm=BPM, note="16n", duty=0.58),
        bus="synths_bus",
    )
    session.add_track(
        "guitar_r",
        guitar_r_buf,
        trim_db=-1.5,
        pan=+0.62,
        fx=FXChain()
        .highpass(220.0)
        .automated_filter(mode="lowpass", cutoff_lane=v1_filter_lane, timeline=tl)
        .trance_gate(bpm=BPM, note="16n", duty=0.58),
        bus="synths_bus",
    )
    session.add_track(
        "calliope",
        calliope_buf,
        trim_db=-2.2,
        pan=0.24,
        fx=FXChain().automated_filter(
            mode="lowpass", cutoff_lane=v1_filter_lane, timeline=tl
        ),
        bus="synths_bus",
        sends={"plate": -8.5},
    )
    session.add_track(
        "chiptune_lead",
        chiptune_buf,
        trim_db=+1.2,
        pan=0.0,
        fx=FXChain()
        .highpass(200.0)
        .dynamic_eq(
            freq_hz=3000.0, q=1.5, threshold_db=-24.0, max_cut_db=5.0, ratio=4.0
        )
        .dynamic_eq(
            freq_hz=4800.0, q=1.5, threshold_db=-26.0, max_cut_db=4.5, ratio=4.0
        ),
        bus="leads_bus",
        sends={"plate": -11.0},
    )
    session.add_track(
        "chiptune_arp",
        chiptune_arp_buf,
        trim_db=-5.5,
        pan=-0.32,
        width=1.40,
        fx=FXChain()
        .highpass(260.0)
        .dynamic_eq(
            freq_hz=3200.0, q=1.5, threshold_db=-26.0, max_cut_db=5.0, ratio=4.0
        )
        .lowpass(6200.0),
        bus="synths_bus",
        sends={"plate": -6.5},
    )
    session.add_track(
        "wide_pad",
        wide_pad_buf,
        trim_db=-4.0,
        width=1.55,
        fx=FXChain().lowpass(6500.0),
        bus="synths_bus",
        sends={"plate": -4.5},
    )
    session.add_track(
        "bridge_arp",
        bridge_arp_buf,
        trim_db=-2.5,
        pan=0.22,
        width=1.35,
        fx=FXChain().lowpass(6800.0),
        bus="synths_bus",
        sends={"plate": -6.5, "delay": -9.0},
    )

    # Verse 2 Hypnosis Tracks (balanced low-end so Music Box, Coin Pendulum & Dark Pad shine without sub boom!)
    session.add_track(
        "v2_drums",
        v2_drums_buf,
        trim_db=-2.5,
        bus="verse2_bus",
        sends={"dark_verb": -12.0},
    )
    session.add_track(
        "v2_sub",
        v2_sub_buf,
        trim_db=-4.5,
        fx=FXChain().lowpass(105.0),
        bus="verse2_bus",
    )
    session.add_track(
        "v2_music_box",
        music_box_buf,
        trim_db=+4.5,
        fx=FXChain().auto_pan(bpm=BPM, note="2n", depth=0.92),
        bus="verse2_bus",
        sends={"dark_verb": -6.0},
    )
    session.add_track(
        "v2_dark_pad",
        dark_pad_buf,
        trim_db=+0.5,
        width=1.35,
        fx=FXChain().highpass(160.0),
        bus="verse2_bus",
        sends={"dark_verb": -5.0},
    )
    session.add_track(
        "v2_coin_pendulum",
        clips=sfx_v2,
        trim_db=+3.0,
        bus="verse2_bus",
        sends={"dark_verb": -8.0},
    )
    session.add_track(
        "v2_rumble",
        clips=sfx_rumble,
        trim_db=-6.0,
        fx=FXChain().highpass(42.0).lowpass(110.0),
        bus="verse2_bus",
    )

    # Front SFX & Ear Candy Track (bypasses music_gate & BPF so Reverse Suck, Siren, Cartoon SFX shine, warm & ear-safe!)
    session.add_track(
        "sfx_front",
        clips=sfx_front,
        trim_db=0.0,
        fx=FXChain()
        .add_stage(de_harsh_eq)
        .peak_eq(3200.0, -3.0, q=1.5)
        .lowpass(6200.0),
        bus="master",
    )

    # Heavy Pumping Sidechain Compression: Kick -> Bass, Synths!
    session.add_sidechain(
        target="bass_bus",
        trigger="kick_bus",
        threshold_db=-26.0,
        ratio=8.5,
        attack_ms=3.0,
        release_ms=95.0,
    )
    session.add_sidechain(
        target="synths_bus",
        trigger="kick_bus",
        threshold_db=-24.0,
        ratio=7.5,
        attack_ms=3.0,
        release_ms=105.0,
    )

    # =========================================================================
    # 4. MASTER FX: INTRO HPF SWEEP, CHORUS GLITCH STUTTERS & <50ms HARD CUT!
    # =========================================================================
    # Intro Bar 8 beats 3-4: Fast Master HPF sweep (20Hz -> 2kHz) emptying lows!
    intro_hpf_lane = AutomationLane.from_pairs(
        [
            (0.0, 20.0),
            (b(INTRO_BAR + 7, 1.95), 20.0),
            (b(INTRO_BAR + 7, 3.85), 2000.0),
            (b(V1_BAR, 0.00), 20.0),
            (b(TOTAL_BARS, 0.0), 20.0),
        ],
        curve="smooth",
    )

    # Outro Bar 9 Beat 1 + 25ms -> hard-cut with 8ms fade (33ms pre-master -> ~41ms post-master, strictly <=50ms!)
    hard_cut_beat = tutti_beat + (0.025 / tl.seconds_per_beat)

    session.master_fx = (
        FXChain()
        .highpass(28.0)
        .mono_below(120.0)
        .automated_filter(mode="highpass", cutoff_lane=intro_hpf_lane, timeline=tl)
        # Chorus 1 Bar 8 end: Glitch Stutter fill bridging halves!
        .stutter_glitch(
            start_beat=b(CH1_BAR + 7, 2.5),
            duration_beats=1.5,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
            bits=6.5,
            sample_rate_div=4,
        )
        # Final Chorus frequent Glitch / Bitcrush Stutters at bar turnarounds!
        .stutter_glitch(
            start_beat=b(CH2_BAR + 3, 3.0),
            duration_beats=1.0,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
            bits=6.0,
            sample_rate_div=4,
        )
        .stutter_glitch(
            start_beat=b(CH2_BAR + 7, 2.5),
            duration_beats=1.5,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
            bits=5.5,
            sample_rate_div=5,
        )
        .stutter_glitch(
            start_beat=b(CH2_BAR + 11, 3.0),
            duration_beats=1.0,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
            bits=6.0,
            sample_rate_div=4,
        )
        .stutter_glitch(
            start_beat=b(CH2_BAR + 15, 3.0),
            duration_beats=1.0,
            timeline=tl,
            slice_note="16n",
            accelerate=True,
            bits=5.5,
            sample_rate_div=4,
        )
        # Abrupt Hard Cut on Outro Bar 9 Beat 1 -> absolute digital 0.0 (-inf dB) strictly within <=50ms!
        .hard_cut(cut_beat=hard_cut_beat, timeline=tl, fade_ms=8.0)
    )

    # Post-master zero-tail gate: Session.render applies post_master_fx AFTER
    # mastering (removing any multiband IIR crossover ring so audio hits exact
    # 0.0 by +44ms); the verified render is staged before its files are published.
    post_cut = FXChain().hard_cut(
        cut_beat=tutti_beat + (0.036 / tl.seconds_per_beat), timeline=tl, fade_ms=8.0
    )
    # Session.render() stages mix.wav and stems atomically and applies post_master_fx
    # after mastering with true-peak re-verification.
    del (
        kick_buf,
        drums_buf,
        cymbal_wall_buf,
        v2_drums_buf,
        staccato_piano_buf,
        sustain_piano_buf,
        sub_bass_buf,
        grit_bass_buf,
        pluck_bass_buf,
        v2_sub_buf,
        supersaw_chords_buf,
        circus_lead_buf,
        lead_l_buf,
        lead_r_buf,
        screaming_lead_buf,
        guitar_l_buf,
        guitar_r_buf,
        calliope_buf,
        chiptune_buf,
        chiptune_arp_buf,
        wide_pad_buf,
        music_box_buf,
        dark_pad_buf,
        bridge_arp_buf,
    )
    gc.collect()
    bundle = session.render(
        OUT_DIR,
        target_lufs=-6.8,
        ceiling_dbtp=-1.3,
        master_look="balanced",
        post_master_fx=post_cut,
        export_m4a=shutil.which("ffmpeg") is not None,
    )
    final_mix = bundle.mix
    final_mix_path = OUT_DIR / "mix.wav"

    meter = pyln.Meter(SAMPLE_RATE)
    final_lufs = float(meter.integrated_loudness(final_mix.to_frames_channels()))
    final_tp_dbtp = float(measure_true_peak_dbtp(final_mix))
    tutti_idx = tl.beats_to_samples(tutti_beat)
    cut_50ms_idx = min(final_mix.num_samples, tutti_idx + round(0.050 * SAMPLE_RATE))
    max_after_50ms = (
        float(np.max(np.abs(final_mix.data[:, cut_50ms_idx:])))
        if cut_50ms_idx < final_mix.num_samples
        else 0.0
    )
    if not np.isfinite(final_lufs):
        raise RuntimeError(f"Post-cut LUFS is not finite: {final_lufs}")
    if final_tp_dbtp > -1.0:
        raise RuntimeError(
            f"Post-cut true peak {final_tp_dbtp:.2f} dBTP exceeds -1.0 dBTP ceiling"
        )
    if max_after_50ms != 0.0:
        raise RuntimeError(
            f"Post-cut Outro tail after +50 ms is non-zero: {max_after_50ms:.3e}"
        )

    print(
        f"Rendered Circus Rave Benchmark: {final_mix_path} "
        f"({final_mix.duration_seconds:.2f}s @ {SAMPLE_RATE}Hz | "
        f"{final_lufs:.2f} LUFS | {final_tp_dbtp:.2f} dBTP | "
        f"post-50ms max={max_after_50ms:.1e})"
    )


if __name__ == "__main__":
    main()
