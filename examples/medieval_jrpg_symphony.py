"""100% Acoustic Medieval JRPG Orchestral Symphony — "Crown of the Dawnlit Realm".

~1 minute (28 bars, 4/4, D Dorian -> D Major modulation, 106–118 BPM rubato).
Inspired by classic medieval JRPG overworld & royal castle symphonic overtures.

Rendered exclusively from real recorded concert-hall SFZ sample libraries (Sonatina
Symphonic Orchestra):
- Strings: 1st/2nd Violins Sustain, Violas Sustain & Staccato, Celli Sustain & Staccato,
  Contrabasses Sustain
- Woodwinds: Flute Solo, Oboe Solo, Bassoon Solo
- Brass: Horns Sustain, Trumpets Sustain, Trombones Sustain
- Medieval & Royal Color: Concert Harp, Harpsichord 8', Mixed Chorus, Glockenspiel
- Orchestral Percussion: Timpani, Concert Bass Drum & Snare, Cymbals (Piatti & Roll)

Run:
    uv run python examples/medieval_jrpg_symphony.py
"""

from __future__ import annotations

import gc
from pathlib import Path

import vibewhl  # noqa: F401
from vibewhl import (
    AutomationLane,
    Chord,
    FXChain,
    NoteEvent,
    Session,
    StudioBundle,
    apply_groove,
    note_to_midi,
    voice_lead,
)
from vibewhl.assembly import RenderTask, render_tasks_parallel
from vibewhl.core.timeline import expression_swell
from vibewhl.instruments.sfz import clear_sfz_caches
from vibewhl.theory import strum_chord

BPM = 116.0
BEATS_PER_BAR = 4
BARS = 29.0  # 28 bars of music + 1 bar natural concert-hall decay tail (~60s total)
OUT_DIR = Path("outputs/medieval_jrpg_symphony")


def main() -> None:
    # Real orchestral rubato tempo map (~60s total across 112 beats):
    # Pastoral opening -> brisk heroic march -> noble bridge breath -> triumphant D Major tutti -> majestic ritardando
    tempo_points = [
        (0.0, 108.0),  # Bar 1: Dawn at the castle gate
        (14.0, 104.0),  # Bar 4.5: Breath before the march
        (16.0, 118.0),  # Bar 5: Hero's March enters
        (46.0, 114.0),  # Bar 12.5: Cadential breath
        (48.0, 118.0),  # Bar 13: Courtyard bridge
        (68.0, 114.0),  # Bar 18: Grand dominant swell
        (72.0, 122.0),  # Bar 19: Radiant D Major tutti climax!
        (100.0, 120.0),  # Bar 26: Final dominant approach
        (104.0, 110.0),  # Bar 27: Royal fanfare coda
        (108.0, 92.0),  # Bar 28: Majestic final chord ritardando
        (116.0, 84.0),  # Bar 29: Concert-hall decay tail
    ]
    session = Session(
        bpm=BPM,
        bars=BARS,
        beats_per_bar=BEATS_PER_BAR,
        tempo_points=tempo_points,
        title="Crown of the Dawnlit Realm — Medieval JRPG Symphony (D Dorian -> D Major)",
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(BARS)

    # -----------------------------------------------------------------------
    # 1. Medieval-Modal to Heroic-Major Harmony (28 bars, zero 4-chord loops!)
    # -----------------------------------------------------------------------
    chord_symbols = [
        # Bars 1-4: Dawn at the Castle Gate (D Dorian pedal)
        "Dm9",
        "C/D",
        "G/D",
        "Dm",
        # Bars 5-12: Theme A — Hero's March (stepwise descending Dorian bass -> relative F -> A7sus4)
        "Dm",
        "C",
        "G/B",
        "Dm/A",
        "Bb",
        "F/A",
        "Gm7",
        "A7sus4",
        # Bars 13-18: Theme B — Castle Courtyard & Dominant Preparation
        "Bbmaj7",
        "C",
        "Dm9",
        "G/B",
        "Em7b5",
        "A7",
        # Bars 19-26: Grand Climax — Theme A Reborn in Radiant D Major!
        "D",
        "A/C#",
        "Bm7",
        "F#m/A",
        "G",
        "D/F#",
        "Em7",
        "A7sus4",
        # Bars 27-28: Royal Fanfare Coda
        "A7",
        "Dadd9",
    ]
    chords = [Chord.parse(sym) for sym in chord_symbols]

    # Voice-led orchestral registers for clean separation
    string_mid_voicings = voice_lead(chords, register=(50, 66), voices=3)
    brass_voicings = voice_lead(chords, register=(48, 64), voices=3)
    choir_voicings = voice_lead(chords, register=(55, 72), voices=3)

    # -----------------------------------------------------------------------
    # 2. Compose Expressive Orchestral Parts
    # -----------------------------------------------------------------------
    vln1_notes: list[NoteEvent] = []
    vln2_notes: list[NoteEvent] = []
    viola_sus_notes: list[NoteEvent] = []
    viola_stacc_notes: list[NoteEvent] = []
    celli_sus_notes: list[NoteEvent] = []
    celli_stacc_notes: list[NoteEvent] = []
    basses_notes: list[NoteEvent] = []

    flute_notes: list[NoteEvent] = []
    oboe_notes: list[NoteEvent] = []
    bassoon_notes: list[NoteEvent] = []

    horns_notes: list[NoteEvent] = []
    trumpets_notes: list[NoteEvent] = []
    trombones_notes: list[NoteEvent] = []

    harp_notes: list[NoteEvent] = []
    harpsichord_notes: list[NoteEvent] = []
    chorus_notes: list[NoteEvent] = []
    glock_notes: list[NoteEvent] = []

    timpani_notes: list[NoteEvent] = []
    perc_notes: list[NoteEvent] = []
    cymbals_notes: list[NoteEvent] = []

    # --- A. INTRO (Bars 1-4, beats 0..16): Pastoral Castle Dawn in D Dorian ---
    # Concert Harp: delicate medieval modal arpeggios (intimate p dynamic for wide LRA arc!)
    for bar in range(4):
        b0 = bar * 4.0
        ch = chords[bar]
        arp_pitches = [ch.bass_note(octave=3), *ch.voicing(octave=4, spread=True)]
        harp_notes.extend(
            strum_chord(arp_pitches, b0, 3.6, velocity=50, spread_beats=0.22)
        )
        if bar < 3:
            harp_notes.extend(
                strum_chord(
                    list(reversed(arp_pitches[-3:])),
                    b0 + 2.0,
                    1.8,
                    velocity=42,
                    spread_beats=0.18,
                )
            )

    # Harpsichord 8': delicate courtly baroque filigree on Intro & Theme B
    harpsi_intro = [
        ("D4", 0.0, 0.45, 44),
        ("A4", 0.5, 0.45, 40),
        ("F5", 1.0, 0.9, 46),
        ("E5", 2.0, 0.9, 42),
        ("D5", 3.0, 0.9, 40),
        ("C4", 4.0, 0.45, 44),
        ("G4", 4.5, 0.45, 40),
        ("E5", 5.0, 0.9, 46),
        ("D5", 6.0, 0.9, 42),
        ("C5", 7.0, 0.9, 40),
        ("B3", 8.0, 0.45, 44),
        ("G4", 8.5, 0.45, 40),
        ("D5", 9.0, 0.9, 48),
        ("B4", 10.0, 0.9, 44),
        ("G4", 11.0, 0.9, 40),
        ("A3", 12.0, 0.45, 46),
        ("F4", 12.5, 0.45, 42),
        ("A4", 13.0, 1.5, 48),
    ]
    for p, b, d, v in harpsi_intro:
        harpsichord_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Solo Oboe: plaintive medieval Dorian call (Bars 1-4)
    oboe_intro = [
        ("A4", 1.0, 1.5, 56),
        ("C5", 2.5, 0.5, 58),
        ("D5", 3.0, 1.0, 60),
        ("E5", 4.0, 1.5, 62),
        ("D5", 5.5, 0.5, 58),
        ("C5", 6.0, 1.5, 54),
        ("B4", 8.0, 1.5, 60),
        ("A4", 9.5, 0.5, 56),
        ("G4", 10.0, 1.5, 52),
        ("A4", 12.0, 2.5, 58),
    ]
    for p, b, d, v in oboe_intro:
        oboe_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Flute Solo echoes Oboe softly on bars 3-4
    flute_intro = [
        ("D5", 9.0, 1.0, 52),
        ("G5", 10.0, 1.5, 56),
        ("F5", 11.5, 0.5, 54),
        ("E5", 12.0, 1.5, 56),
        ("D5", 13.5, 1.0, 52),
    ]
    for p, b, d, v in flute_intro:
        flute_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Warm Celli D3 drone in Intro (soft pp foundation)
    for bar in range(4):
        celli_sus_notes.append(
            NoteEvent(
                pitch="D3",
                start_beat=bar * 4.0,
                duration_beats=3.9,
                velocity=44 + bar * 4,
            )
        )
        basses_notes.append(
            NoteEvent(
                pitch="D2",
                start_beat=bar * 4.0,
                duration_beats=3.9,
                velocity=40 + bar * 4,
            )
        )

    # Noble Horn pickup into the March (Bar 4 beat 3-4)
    horns_notes.extend(
        [
            NoteEvent(pitch="A3", start_beat=14.5, duration_beats=0.5, velocity=76),
            NoteEvent(pitch="D4", start_beat=15.0, duration_beats=0.5, velocity=82),
            NoteEvent(pitch="E4", start_beat=15.5, duration_beats=0.5, velocity=86),
        ]
    )

    # --- B. THEME A (Bars 5-12, beats 16..48): The Hero's March (D Dorian) ---
    # Soaring heroic JRPG melody on 1st Violins + Flute (octave/unison doubling)
    theme_a_melody = [
        # Bar 5 (Dm): heroic dotted-quarter + eighth motif
        ("F5", 16.0, 1.5, 92),
        ("E5", 17.5, 0.5, 86),
        ("D5", 18.0, 1.0, 88),
        ("A4", 19.0, 1.0, 84),
        # Bar 6 (C): rising answer
        ("C5", 20.0, 1.5, 90),
        ("D5", 21.5, 0.5, 88),
        ("E5", 22.0, 1.5, 92),
        ("G5", 23.5, 0.5, 90),
        # Bar 7 (G/B): bright Dorian B-natural color!
        ("B5", 24.0, 1.5, 96),
        ("A5", 25.5, 0.5, 92),
        ("G5", 26.0, 1.0, 90),
        ("E5", 27.0, 1.0, 86),
        # Bar 8 (Dm/A): noble cadence with breath on beat 4
        ("F5", 28.0, 2.5, 92),
        ("E5", 31.0, 0.5, 82),
        ("D5", 31.5, 0.5, 84),
        # Bar 9 (Bb): warm relative major lift
        ("D5", 32.0, 1.5, 90),
        ("F5", 33.5, 0.5, 92),
        ("Bb5", 34.0, 1.5, 98),
        ("A5", 35.5, 0.5, 94),
        # Bar 10 (F/A): lyrical descent
        ("A5", 36.0, 1.5, 94),
        ("G5", 37.5, 0.5, 90),
        ("F5", 38.0, 1.0, 90),
        ("C5", 39.0, 1.0, 84),
        # Bar 11 (Gm7): building intensity
        ("D5", 40.0, 1.0, 88),
        ("G5", 41.0, 1.0, 92),
        ("Bb5", 42.0, 1.0, 96),
        ("A5", 43.0, 1.0, 94),
        # Bar 12 (A7sus4): expectant dominant suspension with breath
        ("G5", 44.0, 1.5, 94),
        ("A5", 45.5, 1.5, 98),
    ]
    for p, b, d, v in theme_a_melody:
        vln1_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )
        flute_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=max(60, v - 8))
        )

    # 2nd Violins: lush 3rds/6ths counter-harmony under Theme A
    theme_a_vln2 = [
        ("D5", 16.0, 1.5, 76),
        ("C5", 17.5, 0.5, 72),
        ("A4", 18.0, 2.0, 74),
        ("G4", 20.0, 1.5, 74),
        ("B4", 21.5, 0.5, 74),
        ("C5", 22.0, 2.0, 78),
        ("D5", 24.0, 1.5, 80),
        ("C5", 25.5, 0.5, 76),
        ("B4", 26.0, 2.0, 76),
        ("A4", 28.0, 2.5, 78),
        ("Bb4", 32.0, 1.5, 78),
        ("D5", 33.5, 0.5, 80),
        ("F5", 34.0, 2.0, 84),
        ("F5", 36.0, 1.5, 82),
        ("E5", 37.5, 0.5, 78),
        ("C5", 38.0, 2.0, 76),
        ("Bb4", 40.0, 1.0, 76),
        ("D5", 41.0, 1.0, 80),
        ("G5", 42.0, 2.0, 84),
        ("E5", 44.0, 3.0, 84),
    ]
    for p, b, d, v in theme_a_vln2:
        vln2_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Bassoon Solo: cheeky/noble medieval contrapuntal bassoon answers in Theme A
    bassoon_a = [
        ("D3", 18.0, 0.5, 78),
        ("F3", 18.5, 0.5, 80),
        ("A3", 19.0, 1.0, 82),
        ("C3", 22.0, 0.5, 78),
        ("E3", 22.5, 0.5, 80),
        ("G3", 23.0, 1.0, 82),
        ("D3", 29.0, 0.5, 80),
        ("E3", 29.5, 0.5, 82),
        ("F3", 30.0, 0.5, 84),
        ("A3", 30.5, 0.5, 86),
        ("G3", 46.0, 0.5, 82),
        ("F3", 46.5, 0.5, 84),
        ("E3", 47.0, 1.0, 86),
    ]
    for p, b, d, v in bassoon_a:
        bassoon_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Driving Medieval March Staccato Strings (Violas & Celli) in Theme A (Bars 5-12)
    # Rhythmic pattern: Quarter, Eighth-Eighth, Quarter, Quarter (heroic march, NOT 16th spam!)
    for bar in range(4, 12):
        b0 = bar * 4.0
        ch = chords[bar]
        bass_p = ch.bass_note(octave=2)
        voicing = string_mid_voicings[bar]
        march_hits = [
            (0.0, 0.45, 84),
            (1.0, 0.3, 72),
            (1.5, 0.3, 76),
            (2.0, 0.45, 82),
            (3.0, 0.4, 74),
        ]
        for offset, dur, vel in march_hits:
            celli_stacc_notes.append(
                NoteEvent(
                    pitch=bass_p + 12 if bass_p < 38 else bass_p,
                    start_beat=b0 + offset,
                    duration_beats=dur,
                    velocity=vel,
                )
            )
            viola_stacc_notes.append(
                NoteEvent(
                    pitch=voicing[0],
                    start_beat=b0 + offset,
                    duration_beats=dur,
                    velocity=vel - 6,
                )
            )
            viola_stacc_notes.append(
                NoteEvent(
                    pitch=voicing[1],
                    start_beat=b0 + offset,
                    duration_beats=dur,
                    velocity=vel - 10,
                )
            )
        # Warm sustained bass foundation underneath
        basses_notes.append(
            NoteEvent(
                pitch=max(28, bass_p), start_beat=b0, duration_beats=3.8, velocity=76
            )
        )
        celli_sus_notes.append(
            NoteEvent(
                pitch=bass_p + 12 if bass_p < 40 else bass_p,
                start_beat=b0,
                duration_beats=3.8,
                velocity=70,
            )
        )

    # Noble Horns counter-fanfare in Theme A
    horns_a = [
        ("D4", 16.0, 2.0, 82),
        ("C4", 20.0, 2.0, 80),
        ("B3", 24.0, 2.0, 84),
        ("A3", 28.0, 2.5, 84),
        ("Bb3", 32.0, 2.0, 84),
        ("C4", 36.0, 2.0, 84),
        ("D4", 40.0, 2.0, 86),
        ("E4", 44.0, 1.5, 90),
        ("D4", 45.5, 0.5, 86),
        ("E4", 46.0, 1.5, 92),
    ]
    for p, b, d, v in horns_a:
        horns_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Medieval Snare March & Timpani in Theme A (Bars 5-12)
    for bar in range(4, 12):
        b0 = bar * 4.0
        # Snare on C#3: crisp military march cadence
        for off, vel in ((0.0, 74), (1.5, 62), (2.0, 76), (3.0, 68), (3.5, 64)):
            perc_notes.append(
                NoteEvent(
                    pitch="C#3", start_beat=b0 + off, duration_beats=0.25, velocity=vel
                )
            )
        # Timpani on beat 1 (and beat 3 on cadence bars)
        root_midi = chords[bar].bass_note(octave=2)
        timp_midi = (
            root_midi
            if 36 <= root_midi <= 48
            else (root_midi + 12 if root_midi < 36 else root_midi - 12)
        )
        timpani_notes.append(
            NoteEvent(pitch=timp_midi, start_beat=b0, duration_beats=1.2, velocity=82)
        )
        if bar in (7, 11):
            timpani_notes.append(
                NoteEvent(
                    pitch=timp_midi,
                    start_beat=b0 + 2.0,
                    duration_beats=0.8,
                    velocity=78,
                )
            )
            timpani_notes.append(
                NoteEvent(
                    pitch=timp_midi,
                    start_beat=b0 + 3.0,
                    duration_beats=0.8,
                    velocity=86,
                )
            )

    # --- C. THEME B (Bars 13-18, beats 48..72): Castle Courtyard & Royal Preparation ---
    # Oboe leads bars 13-14; 1st Violins soar bars 15-18
    oboe_b = [
        ("D5", 48.0, 1.5, 84),
        ("F5", 49.5, 0.5, 86),
        ("A5", 50.0, 1.5, 88),
        ("G5", 51.5, 0.5, 84),
        ("G5", 52.0, 1.5, 86),
        ("F5", 53.5, 0.5, 82),
        ("E5", 54.0, 1.5, 82),
        ("C5", 55.5, 0.5, 78),
    ]
    for p, b, d, v in oboe_b:
        oboe_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    vln1_b = [
        # Soft sustain echo on bars 13-14, then soaring lead on bars 15-18
        ("F5", 48.0, 3.8, 72),
        ("E5", 52.0, 3.8, 74),
        ("F5", 56.0, 1.5, 92),
        ("G5", 57.5, 0.5, 94),
        ("A5", 58.0, 1.5, 98),
        ("D5", 59.5, 0.5, 90),
        ("G5", 60.0, 1.5, 96),
        ("A5", 61.5, 0.5, 98),
        ("B5", 62.0, 1.5, 102),
        ("G5", 63.5, 0.5, 94),
        ("Bb5", 64.0, 1.5, 100),
        ("A5", 65.5, 0.5, 96),
        ("G5", 66.0, 1.5, 96),
        ("E5", 67.5, 0.5, 92),
        ("A5", 68.0, 2.0, 104),
        ("G5", 70.0, 1.0, 100),
        ("A5", 71.0, 1.0, 106),
    ]
    for p, b, d, v in vln1_b:
        vln1_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Flute doubles Violins on bars 15-18 for bright lift
    for p, b, d, v in vln1_b[2:]:
        flute_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=max(65, v - 8))
        )

    # Strings & Harpsichord & Harp accompaniment in Theme B (Bars 13-18)
    for bar in range(12, 18):
        b0 = bar * 4.0
        ch = chords[bar]
        bass_p = ch.bass_note(octave=2)
        voicing = string_mid_voicings[bar]
        vel = 76 + (bar - 12) * 4
        basses_notes.append(
            NoteEvent(
                pitch=max(28, bass_p), start_beat=b0, duration_beats=3.9, velocity=vel
            )
        )
        celli_sus_notes.append(
            NoteEvent(
                pitch=bass_p + 12 if bass_p < 40 else bass_p,
                start_beat=b0,
                duration_beats=3.9,
                velocity=vel,
            )
        )
        for vp in voicing[:2]:
            viola_sus_notes.append(
                NoteEvent(pitch=vp, start_beat=b0, duration_beats=3.9, velocity=vel - 6)
            )
        vln2_notes.append(
            NoteEvent(
                pitch=voicing[2] + 12 if voicing[2] < 60 else voicing[2],
                start_beat=b0,
                duration_beats=3.9,
                velocity=vel - 4,
            )
        )
        # Harp sweeping arpeggio on bars 13, 15, 17, 18
        if bar in (12, 14, 16, 17):
            arp_p = [ch.bass_note(octave=3), *ch.voicing(octave=4, spread=True)]
            harp_notes.extend(
                strum_chord(arp_p, b0, 3.4, velocity=76, spread_beats=0.16)
            )
        # Baroque Harpsichord flourish on bars 13-16
        if bar < 16:
            hc_p = ch.voicing(octave=4)
            harpsichord_notes.extend(
                [
                    NoteEvent(
                        pitch=hc_p[0], start_beat=b0, duration_beats=0.5, velocity=64
                    ),
                    NoteEvent(
                        pitch=hc_p[1],
                        start_beat=b0 + 0.5,
                        duration_beats=0.5,
                        velocity=60,
                    ),
                    NoteEvent(
                        pitch=hc_p[2],
                        start_beat=b0 + 1.0,
                        duration_beats=0.9,
                        velocity=66,
                    ),
                    NoteEvent(
                        pitch=hc_p[1],
                        start_beat=b0 + 2.0,
                        duration_beats=0.9,
                        velocity=62,
                    ),
                    NoteEvent(
                        pitch=hc_p[0],
                        start_beat=b0 + 3.0,
                        duration_beats=0.9,
                        velocity=60,
                    ),
                ]
            )

    # Brass swell & dramatic preparation into the D Major key change (Bars 15-18)
    for bar in range(14, 18):
        b0 = bar * 4.0
        bv = brass_voicings[bar]
        vel = 80 + (bar - 14) * 7
        horns_notes.append(
            NoteEvent(pitch=bv[1], start_beat=b0, duration_beats=3.8, velocity=vel)
        )
        horns_notes.append(
            NoteEvent(pitch=bv[2], start_beat=b0, duration_beats=3.8, velocity=vel - 4)
        )
        if bar >= 16:
            trombones_notes.append(
                NoteEvent(pitch=bv[0], start_beat=b0, duration_beats=3.8, velocity=vel)
            )
            trombones_notes.append(
                NoteEvent(
                    pitch=bv[1], start_beat=b0, duration_beats=3.8, velocity=vel - 4
                )
            )

    # Bar 18 (beats 68-72): Snare roll + Cymbal swell + Timpani crescendo into Grand Climax!
    perc_notes.append(
        NoteEvent(pitch="D3", start_beat=68.0, duration_beats=3.8, velocity=92)
    )  # Snare roll
    cymbals_notes.append(
        NoteEvent(pitch="D3", start_beat=68.0, duration_beats=3.8, velocity=88)
    )  # Cymbal roll mf
    for off, vel in ((68.0, 78), (69.0, 84), (70.0, 92), (71.0, 100), (71.5, 106)):
        timpani_notes.append(
            NoteEvent(pitch="A2", start_beat=off, duration_beats=0.6, velocity=vel)
        )

    # --- D. GRAND CLIMAX (Bars 19-26, beats 72..104): Theme A Reborn in Radiant D Major! ---
    # Triumphant major-mode soaring melody (1st Violins + Flute + Glockenspiel sparkle)
    climax_melody = [
        # Bar 19 (D): radiant F#5 arrival!
        ("F#5", 72.0, 1.5, 108),
        ("E5", 73.5, 0.5, 100),
        ("D5", 74.0, 1.0, 102),
        ("A4", 75.0, 1.0, 96),
        # Bar 20 (A/C#): soaring upward
        ("C#5", 76.0, 1.5, 104),
        ("D5", 77.5, 0.5, 102),
        ("E5", 78.0, 1.5, 108),
        ("A5", 79.5, 0.5, 106),
        # Bar 21 (Bm7): noble peak
        ("B5", 80.0, 1.5, 112),
        ("A5", 81.5, 0.5, 106),
        ("F#5", 82.0, 1.0, 106),
        ("D5", 83.0, 1.0, 100),
        # Bar 22 (F#m/A): breath before octave lift
        ("F#5", 84.0, 2.5, 106),
        ("E5", 87.0, 0.5, 98),
        ("F#5", 87.5, 0.5, 102),
        # Bar 23 (G): OCTAVE LIFT — glorious JRPG overworld horizon!
        ("G5", 88.0, 1.5, 112),
        ("A5", 89.5, 0.5, 110),
        ("B5", 90.0, 1.5, 116),
        ("D6", 91.5, 0.5, 114),
        # Bar 24 (D/F#): cascading triumph
        ("D6", 92.0, 1.5, 116),
        ("C#6", 93.5, 0.5, 110),
        ("A5", 94.0, 1.0, 110),
        ("F#5", 95.0, 1.0, 104),
        # Bar 25 (Em7): heroic climb
        ("G5", 96.0, 1.0, 108),
        ("A5", 97.0, 1.0, 110),
        ("B5", 98.0, 1.0, 114),
        ("C#6", 99.0, 1.0, 116),
        # Bar 26 (A7sus4): grand dominant crest
        ("D6", 100.0, 1.5, 118),
        ("C#6", 101.5, 1.0, 112),
        ("B5", 102.5, 1.5, 114),
    ]
    for p, b, d, v in climax_melody:
        vln1_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )
        flute_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=max(78, v - 6))
        )
    # Glockenspiel sparkling accents on key melodic peaks
    for p, b, d, v in (
        ("F#5", 72.0, 1.5, 86),
        ("A5", 79.5, 1.0, 86),
        ("B5", 80.0, 1.5, 90),
        ("G5", 88.0, 1.5, 90),
        ("B5", 90.0, 1.5, 94),
        ("D6", 92.0, 1.5, 96),
        ("D6", 100.0, 1.5, 98),
    ):
        glock_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Full String Choir + Staccato Drive + Brass Fanfare + Mixed Chorus in Grand Climax (Bars 19-26)
    for bar in range(18, 26):
        b0 = bar * 4.0
        ch = chords[bar]
        bass_p = ch.bass_note(octave=2)
        sv = string_mid_voicings[bar]
        bv = brass_voicings[bar]
        cv = choir_voicings[bar]

        # Lush sustained strings
        basses_notes.append(
            NoteEvent(
                pitch=max(28, bass_p), start_beat=b0, duration_beats=3.9, velocity=98
            )
        )
        celli_sus_notes.append(
            NoteEvent(
                pitch=bass_p + 12 if bass_p < 40 else bass_p,
                start_beat=b0,
                duration_beats=3.9,
                velocity=96,
            )
        )
        for vp in sv[:2]:
            viola_sus_notes.append(
                NoteEvent(pitch=vp, start_beat=b0, duration_beats=3.9, velocity=92)
            )
        vln2_notes.append(
            NoteEvent(
                pitch=sv[2] + 12 if sv[2] < 60 else sv[2],
                start_beat=b0,
                duration_beats=3.9,
                velocity=94,
            )
        )

        # Energetic staccato inner pulse in Violas & Celli
        for off, dur, vel in (
            (0.0, 0.4, 92),
            (1.0, 0.3, 82),
            (1.5, 0.3, 86),
            (2.0, 0.4, 90),
            (3.0, 0.35, 84),
        ):
            celli_stacc_notes.append(
                NoteEvent(
                    pitch=bass_p + 12 if bass_p < 38 else bass_p,
                    start_beat=b0 + off,
                    duration_beats=dur,
                    velocity=vel,
                )
            )
            viola_stacc_notes.append(
                NoteEvent(
                    pitch=sv[0],
                    start_beat=b0 + off,
                    duration_beats=dur,
                    velocity=vel - 6,
                )
            )

        # Majestic Trombones foundation
        trombones_notes.append(
            NoteEvent(pitch=bv[0], start_beat=b0, duration_beats=3.8, velocity=94)
        )
        trombones_notes.append(
            NoteEvent(pitch=bv[1], start_beat=b0, duration_beats=3.8, velocity=90)
        )

        # Ethereal Mixed Chorus halo
        for cp in cv:
            chorus_notes.append(
                NoteEvent(pitch=cp, start_beat=b0, duration_beats=3.9, velocity=96)
            )

        # Concert Harp shimmering sweeps every 2 bars
        if bar in (18, 20, 22, 24):
            arp_p = [ch.bass_note(octave=3), *ch.voicing(octave=4, spread=True)]
            harp_notes.extend(
                strum_chord(arp_p, b0, 3.5, velocity=86, spread_beats=0.14)
            )

        # Full Orchestral Percussion: Snare march + Concert Bass Drum + Timpani
        for off, vel in ((0.0, 86), (1.5, 74), (2.0, 88), (3.0, 78), (3.5, 76)):
            perc_notes.append(
                NoteEvent(
                    pitch="C#3", start_beat=b0 + off, duration_beats=0.25, velocity=vel
                )
            )
        if bar in (18, 20, 22, 24):
            perc_notes.append(
                NoteEvent(pitch="C3", start_beat=b0, duration_beats=1.5, velocity=96)
            )  # Concert Bass Drum
        timp_midi = (
            bass_p
            if 36 <= bass_p <= 48
            else (bass_p + 12 if bass_p < 36 else bass_p - 12)
        )
        timpani_notes.append(
            NoteEvent(pitch=timp_midi, start_beat=b0, duration_beats=1.2, velocity=98)
        )
        timpani_notes.append(
            NoteEvent(
                pitch=timp_midi, start_beat=b0 + 2.0, duration_beats=1.0, velocity=90
            )
        )

    # Piatti Cymbal Crashes on Climax arrival (Bar 19) and Octave Lift (Bar 23)
    cymbals_notes.append(
        NoteEvent(pitch="G3", start_beat=72.0, duration_beats=3.5, velocity=98)
    )
    cymbals_notes.append(
        NoteEvent(pitch="G3", start_beat=88.0, duration_beats=3.5, velocity=102)
    )

    # Heroic Horns & Trumpets Royal Fanfare Counter-Melody (Bars 19-26)
    horns_climax = [
        ("A4", 72.0, 2.0, 98),
        ("F#4", 74.0, 1.5, 94),
        ("A4", 75.5, 0.5, 96),
        ("E4", 76.0, 2.0, 96),
        ("A4", 78.0, 2.0, 100),
        ("F#4", 80.0, 2.0, 102),
        ("D4", 82.0, 2.0, 96),
        ("C#4", 84.0, 2.0, 98),
        ("A3", 86.0, 1.5, 94),
        ("B4", 88.0, 2.0, 104),
        ("G4", 90.0, 2.0, 102),
        ("A4", 92.0, 2.0, 104),
        ("F#4", 94.0, 2.0, 100),
        ("G4", 96.0, 2.0, 102),
        ("B4", 98.0, 2.0, 106),
        ("A4", 100.0, 3.5, 108),
    ]
    for p, b, d, v in horns_climax:
        horns_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    trumpets_climax = [
        # Regal fanfare punctuation (spacious, never cluttered!)
        ("D5", 72.0, 1.5, 96),
        ("F#5", 73.5, 0.5, 94),
        ("A5", 74.0, 1.5, 100),
        ("E5", 78.0, 1.5, 96),
        ("F#5", 80.0, 2.0, 100),
        ("G5", 88.0, 1.5, 104),
        ("B5", 90.0, 1.5, 108),
        ("A5", 92.0, 2.0, 106),
        ("B5", 98.0, 1.5, 108),
        ("A5", 100.0, 3.5, 112),
    ]
    for p, b, d, v in trumpets_climax:
        trumpets_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # --- E. ROYAL FANFARE CODA (Bars 27-28, beats 104..112): Grand Cadence ---
    # Bar 27 (A7): heroic triplet/fanfare cadence -> Bar 28 (Dadd9): triumphant sustained chord!
    vln1_notes.extend(
        [
            NoteEvent(pitch="C#6", start_beat=104.0, duration_beats=2.0, velocity=114),
            NoteEvent(pitch="E6", start_beat=106.0, duration_beats=2.0, velocity=116),
            NoteEvent(pitch="D6", start_beat=108.0, duration_beats=3.9, velocity=118),
        ]
    )
    vln2_notes.extend(
        [
            NoteEvent(pitch="A5", start_beat=104.0, duration_beats=2.0, velocity=104),
            NoteEvent(pitch="G5", start_beat=106.0, duration_beats=2.0, velocity=106),
            NoteEvent(pitch="F#5", start_beat=108.0, duration_beats=3.9, velocity=110),
        ]
    )
    flute_notes.extend(
        [
            NoteEvent(pitch="C#6", start_beat=104.0, duration_beats=2.0, velocity=104),
            NoteEvent(pitch="E6", start_beat=106.0, duration_beats=2.0, velocity=108),
            NoteEvent(pitch="D6", start_beat=108.0, duration_beats=3.9, velocity=110),
        ]
    )
    glock_notes.extend(
        [
            NoteEvent(pitch="A5", start_beat=104.0, duration_beats=1.5, velocity=92),
            NoteEvent(pitch="D6", start_beat=108.0, duration_beats=3.5, velocity=102),
        ]
    )

    # Coda Brass Royal Fanfare
    trumpets_notes.extend(
        [
            NoteEvent(pitch="A5", start_beat=104.0, duration_beats=1.0, velocity=108),
            NoteEvent(pitch="G5", start_beat=105.0, duration_beats=0.5, velocity=104),
            NoteEvent(pitch="A5", start_beat=105.5, duration_beats=0.5, velocity=108),
            NoteEvent(pitch="B5", start_beat=106.0, duration_beats=1.0, velocity=110),
            NoteEvent(pitch="C#6", start_beat=107.0, duration_beats=1.0, velocity=114),
            NoteEvent(pitch="D6", start_beat=108.0, duration_beats=3.8, velocity=116),
        ]
    )
    horns_notes.extend(
        [
            NoteEvent(pitch="E4", start_beat=104.0, duration_beats=2.0, velocity=106),
            NoteEvent(pitch="A4", start_beat=106.0, duration_beats=2.0, velocity=110),
            NoteEvent(pitch="A4", start_beat=108.0, duration_beats=3.8, velocity=112),
            NoteEvent(pitch="D4", start_beat=108.0, duration_beats=3.8, velocity=110),
        ]
    )
    trombones_notes.extend(
        [
            NoteEvent(pitch="A3", start_beat=104.0, duration_beats=3.8, velocity=104),
            NoteEvent(pitch="E3", start_beat=104.0, duration_beats=3.8, velocity=100),
            NoteEvent(pitch="D3", start_beat=108.0, duration_beats=3.8, velocity=110),
            NoteEvent(pitch="A3", start_beat=108.0, duration_beats=3.8, velocity=108),
        ]
    )

    # Coda Low Strings & Choir
    for bar, b_root, mid_notes in (
        (26, "A2", ("E4", "G4", "C#5")),
        (27, "D2", ("F#4", "A4", "D5")),
    ):
        b0 = bar * 4.0
        basses_notes.append(
            NoteEvent(pitch=b_root, start_beat=b0, duration_beats=3.9, velocity=104)
        )
        celli_sus_notes.append(
            NoteEvent(
                pitch=note_to_midi(b_root) + 12,
                start_beat=b0,
                duration_beats=3.9,
                velocity=102,
            )
        )
        viola_sus_notes.append(
            NoteEvent(
                pitch=mid_notes[0], start_beat=b0, duration_beats=3.9, velocity=98
            )
        )
        viola_sus_notes.append(
            NoteEvent(
                pitch=mid_notes[1], start_beat=b0, duration_beats=3.9, velocity=96
            )
        )
        for cn in mid_notes:
            chorus_notes.append(
                NoteEvent(pitch=cn, start_beat=b0, duration_beats=3.9, velocity=104)
            )

    # Coda Percussion & Harp Grand Finale
    perc_notes.extend(
        [
            NoteEvent(pitch="C#3", start_beat=104.0, duration_beats=0.25, velocity=92),
            NoteEvent(pitch="C#3", start_beat=105.0, duration_beats=0.25, velocity=86),
            NoteEvent(pitch="C#3", start_beat=106.0, duration_beats=0.25, velocity=94),
            NoteEvent(pitch="C#3", start_beat=107.0, duration_beats=0.25, velocity=98),
            NoteEvent(
                pitch="C3", start_beat=108.0, duration_beats=2.5, velocity=112
            ),  # Final Concert Bass Drum boom
        ]
    )
    timpani_notes.extend(
        [
            NoteEvent(pitch="A2", start_beat=104.0, duration_beats=0.8, velocity=96),
            NoteEvent(pitch="A2", start_beat=106.0, duration_beats=0.8, velocity=102),
            NoteEvent(pitch="A2", start_beat=107.0, duration_beats=0.8, velocity=108),
            NoteEvent(pitch="D2", start_beat=108.0, duration_beats=3.5, velocity=116),
        ]
    )
    cymbals_notes.append(
        NoteEvent(pitch="G3", start_beat=108.0, duration_beats=3.8, velocity=112)
    )  # Final Piatti crash
    harp_notes.extend(
        strum_chord(
            [
                note_to_midi(p)
                for p in ("D3", "A3", "D4", "E4", "F#4", "A4", "D5", "F#5", "A5", "D6")
            ],
            108.0,
            3.8,
            velocity=94,
            spread_beats=0.09,
        )
    )

    # Humanize rhythmic parts slightly for organic concert-hall feel
    viola_stacc_notes = apply_groove(
        viola_stacc_notes, "cinematic_rubato", beats_per_bar=BEATS_PER_BAR, seed=11
    )
    celli_stacc_notes = apply_groove(
        celli_stacc_notes, "cinematic_rubato", beats_per_bar=BEATS_PER_BAR, seed=19
    )
    harpsichord_notes = apply_groove(
        harpsichord_notes, "cinematic_rubato", beats_per_bar=BEATS_PER_BAR, seed=23
    )

    # Expressive CC11 orchestral breathing curves (wide dynamic arc: pp intro -> mf march -> ff tutti)
    orch_cc = (
        expression_swell(
            0.0, 16.0, start_val=48, peak_val=68, end_val=58, controller=11
        )
        + expression_swell(
            16.0, 48.0, start_val=82, peak_val=106, end_val=92, controller=11
        )
        + expression_swell(
            48.0, 72.0, start_val=78, peak_val=120, end_val=124, controller=11
        )
        + expression_swell(
            72.0, 104.0, start_val=112, peak_val=127, end_val=120, controller=11
        )
        + expression_swell(
            104.0, 116.0, start_val=120, peak_val=127, end_val=88, controller=11
        )
    )

    # -----------------------------------------------------------------------
    # 3. Render 100% Real Recorded Acoustic SFZ Instruments (SSO)
    # -----------------------------------------------------------------------
    vln1_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/1st Violins Sustain.sfz"
    )
    vln2_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/2nd Violins Sustain.sfz"
    )
    viola_sus_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Violas Sustain.sfz"
    )
    viola_stacc_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Violas Staccato.sfz"
    )
    celli_sus_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Celli Sustain.sfz"
    )
    celli_stacc_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Celli Staccato.sfz"
    )
    basses_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Basses Sustain.sfz"
    )

    flute_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Flute Solo 1 Sustain (looped).sfz"
    )
    oboe_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Oboe Solo Sustain (looped).sfz"
    )
    bassoon_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Bassoon Solo Sustain (looped).sfz"
    )

    horns_sfz = StudioBundle.load_sfz("sso", "*Brass - Performance/Horns Sustain.sfz")
    trumpets_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Trumpets Sustain (looped).sfz"
    )
    trombones_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Trombones Sustain (looped).sfz"
    )

    harp_sfz = StudioBundle.load_sfz("sso", "*Concert Harp.sfz")
    harpsichord_sfz = StudioBundle.load_sfz("sso", "*Harpsichord/Harpsichord 8'.sfz")
    chorus_sfz = StudioBundle.load_sfz("sso", "*Chorus - Performance/Mixed Chorus.sfz")
    glock_sfz = StudioBundle.load_sfz("sso", "*Percussion/Glockenspiel.sfz")

    timpani_sfz = StudioBundle.load_sfz("sso", "*Percussion/Timpani.sfz")
    perc_sfz = StudioBundle.load_sfz("sso", "*Percussion/Bass Drum & Snare.sfz")
    cymbals_sfz = StudioBundle.load_sfz("sso", "*Percussion/Cymbals & Tamtam.sfz")

    stems = render_tasks_parallel(
        [
            RenderTask(
                "vln1",
                instrument=vln1_sfz,
                notes=vln1_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.95,
                },
            ),
            RenderTask(
                "vln2",
                instrument=vln2_sfz,
                notes=vln2_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.85,
                },
            ),
            RenderTask(
                "viola_sus",
                instrument=viola_sus_sfz,
                notes=viola_sus_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.82,
                },
            ),
            RenderTask(
                "viola_stacc",
                instrument=viola_stacc_sfz,
                notes=viola_stacc_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.88,
                },
            ),
            RenderTask(
                "celli_sus",
                instrument=celli_sus_sfz,
                notes=celli_sus_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.88,
                },
            ),
            RenderTask(
                "celli_stacc",
                instrument=celli_stacc_sfz,
                notes=celli_stacc_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.90,
                },
            ),
            RenderTask(
                "basses",
                instrument=basses_sfz,
                notes=basses_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.90,
                },
            ),
            RenderTask(
                "flute",
                instrument=flute_sfz,
                notes=flute_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.90,
                },
            ),
            RenderTask(
                "oboe",
                instrument=oboe_sfz,
                notes=oboe_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.92,
                },
            ),
            RenderTask(
                "bassoon",
                instrument=bassoon_sfz,
                notes=bassoon_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.90,
                },
            ),
            RenderTask(
                "horns",
                instrument=horns_sfz,
                notes=horns_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.92,
                },
            ),
            RenderTask(
                "trumpets",
                instrument=trumpets_sfz,
                notes=trumpets_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.88,
                },
            ),
            RenderTask(
                "trombones",
                instrument=trombones_sfz,
                notes=trombones_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.88,
                },
            ),
            RenderTask(
                "harp",
                instrument=harp_sfz,
                notes=harp_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.95,
                },
            ),
            RenderTask(
                "harpsichord",
                instrument=harpsichord_sfz,
                notes=harpsichord_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.80,
                },
            ),
            RenderTask(
                "chorus",
                instrument=chorus_sfz,
                notes=chorus_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 1.0,
                },
            ),
            RenderTask(
                "glock",
                instrument=glock_sfz,
                notes=glock_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.85,
                },
            ),
            RenderTask(
                "timpani",
                instrument=timpani_sfz,
                notes=timpani_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.95,
                },
            ),
            RenderTask(
                "perc",
                instrument=perc_sfz,
                notes=perc_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.92,
                },
            ),
            RenderTask(
                "cymbals",
                instrument=cymbals_sfz,
                notes=cymbals_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.85,
                },
            ),
        ]
    )
    clear_sfz_caches()

    # -----------------------------------------------------------------------
    # 4. Studio Console Orchestral Stage Mixing (Abbey Road Reverb + Buses)
    # -----------------------------------------------------------------------
    session.add_aux(
        "concert_hall",
        fx=FXChain().convolution_reverb(
            "concert_hall",
            mix=1.0,
            pre_delay_ms=26.0,
            hp_hz=320.0,
            lp_hz=6800.0,
        ),
        fader_db=-7.2,
    )
    session.add_bus(
        "strings",
        fx=FXChain()
        .highpass(42.0)
        .mono_below(160.0)
        .peak_eq(280.0, -2.5, q=1.0)
        .peak_eq(3200.0, +1.5, q=0.9)
        .high_shelf(8000.0, +2.0),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -5.5), (16.0, -1.0), (48.0, -1.5), (72.0, +1.5), (104.0, +2.0)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "woodwinds",
        fx=FXChain()
        .highpass(160.0)
        .peak_eq(3000.0, +1.5, q=0.9)
        .high_shelf(8500.0, +1.5),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -3.5), (16.0, 0.0), (48.0, -0.5), (72.0, +1.0)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "brass",
        fx=FXChain()
        .highpass(60.0)
        .mono_below(160.0)
        .peak_eq(300.0, -2.2, q=1.0)
        .high_shelf(7000.0, +1.2),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -4.0), (16.0, -1.0), (64.0, 0.0), (72.0, +1.2), (104.0, +1.8)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "percussion",
        fx=FXChain().highpass(34.0).mono_below(160.0),
    )

    # Concert Hall Stage Positioning (balanced stereo spread with rock-solid low-end mono core)
    session.add_track(
        "violins_1",
        stems.pop("vln1"),
        trim_db=+2.2,
        pan=-0.34,
        bus="strings",
        sends={"concert_hall": -6.0},
    )
    session.add_track(
        "violins_2",
        stems.pop("vln2"),
        trim_db=-1.5,
        pan=-0.18,
        bus="strings",
        sends={"concert_hall": -6.5},
    )
    session.add_track(
        "violas_sus",
        stems.pop("viola_sus"),
        trim_db=-3.0,
        pan=-0.04,
        bus="strings",
        sends={"concert_hall": -6.5},
    )
    session.add_track(
        "violas_stacc",
        stems.pop("viola_stacc"),
        trim_db=-1.5,
        pan=-0.08,
        bus="strings",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "celli_sus",
        stems.pop("celli_sus"),
        trim_db=-2.8,
        pan=0.18,
        bus="strings",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "celli_stacc",
        stems.pop("celli_stacc"),
        trim_db=-1.5,
        pan=0.16,
        bus="strings",
        sends={"concert_hall": -8.5},
    )
    session.add_track(
        "contrabasses",
        stems.pop("basses"),
        trim_db=-2.8,
        pan=0.14,
        fx=FXChain().mono_below(180.0),
        bus="strings",
        sends={"concert_hall": -11.0},
    )

    session.add_track(
        "flute_solo",
        stems.pop("flute"),
        trim_db=+0.8,
        pan=-0.16,
        bus="woodwinds",
        sends={"concert_hall": -6.0},
    )
    session.add_track(
        "oboe_solo",
        stems.pop("oboe"),
        trim_db=+1.0,
        pan=0.14,
        bus="woodwinds",
        sends={"concert_hall": -6.0},
    )
    session.add_track(
        "bassoon_solo",
        stems.pop("bassoon"),
        trim_db=-0.5,
        pan=0.20,
        bus="woodwinds",
        sends={"concert_hall": -7.0},
    )

    session.add_track(
        "french_horns",
        stems.pop("horns"),
        trim_db=+0.5,
        pan=-0.22,
        bus="brass",
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "trumpets",
        stems.pop("trumpets"),
        trim_db=-0.5,
        pan=0.24,
        bus="brass",
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "trombones",
        stems.pop("trombones"),
        trim_db=-2.5,
        pan=0.20,
        bus="brass",
        sends={"concert_hall": -6.5},
    )

    session.add_track(
        "concert_harp",
        stems.pop("harp"),
        trim_db=+0.5,
        pan=-0.36,
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -3.5), (16.0, 0.0), (72.0, +1.0)], curve="smooth"
        ),
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "harpsichord",
        stems.pop("harpsichord"),
        trim_db=-4.0,
        pan=0.30,
        fx=FXChain().highpass(200.0).lowpass(9500.0),
        sends={"concert_hall": -6.5},
    )
    # Mixed Chorus SFZ has ~-30dB internal attenuation, so give it clean makeup gain for a subtle halo
    session.add_track(
        "mixed_chorus",
        stems.pop("chorus"),
        trim_db=+10.5,
        pan=0.0,
        fx=FXChain().highpass(260.0).lowpass(6500.0),
        sends={"concert_hall": -4.5},
    )
    session.add_track(
        "glockenspiel",
        stems.pop("glock"),
        trim_db=-1.5,
        pan=-0.28,
        sends={"concert_hall": -4.5},
    )

    session.add_track(
        "timpani",
        stems.pop("timpani"),
        trim_db=-1.5,
        pan=-0.06,
        bus="percussion",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "snare_bass_drum",
        stems.pop("perc"),
        trim_db=-2.5,
        pan=0.04,
        bus="percussion",
        sends={"concert_hall": -7.5},
    )
    session.add_track(
        "cymbals",
        stems.pop("cymbals"),
        trim_db=-4.5,
        pan=0.16,
        bus="percussion",
        sends={"concert_hall": -5.5},
    )

    del stems
    gc.collect()

    # Natural, open orchestral mastering (-14.0 LUFS preserves JRPG symphonic dynamics!)
    session.master_fx = FXChain().highpass(28.0).mono_below(180.0).mono_below(150.0)
    bundle = session.render(OUT_DIR, target_lufs=-14.0, ceiling_dbtp=-1.0)

    print(f"Rendered: {bundle.mix_path} ({dur_sec:.1f}s)")


if __name__ == "__main__":
    main()
