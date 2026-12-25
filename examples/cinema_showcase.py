"""100% Acoustic Orchestral Cinema Piece — "Letters in Autumn" (F Major, 3/4, 78 BPM rubato).

Zero electronic synths. Zero synthetic noise risers. Zero 4-chord AI trailer loops.
Rendered exclusively from real recorded concert-hall SFZ sample libraries:
- Salamander Grand Piano V3 (Yamaha C5 Concert Grand, 16 velocity layers FLAC)
- Sonatina Symphonic Orchestra (1st Violins Sustain/Pizzicato, Violas, Celli, Basses,
  Solo Cello, Alto Flute Solo, Oboe Solo, Horn Solo, Concert Harp, Celeste, Timpani)

Run:
    uv run python examples/cinema_showcase.py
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
from vibewhl.core.timeline import expression_swell, sustain_pedal_events
from vibewhl.instruments.sfz import clear_sfz_caches
from vibewhl.theory import strum_chord

BPM = 78.0
BEATS_PER_BAR = 3  # Lyrical 3/4 waltz / pastoral film-score meter
BARS = 28.0
OUT_DIR = Path("outputs/cinema_showcase")


def main() -> None:
    # Real rubato tempo map: breathes gently at phrase cadences & slows into the coda
    tempo_points = [
        (0.0, 76.0),
        (12.0, 79.0),
        (21.0, 74.0),  # Bar 8 cadence breath
        (24.0, 80.0),  # Phrase B flowing
        (45.0, 75.0),  # Bar 16 turnaround breath
        (48.0, 82.0),  # Phrase C emotional swell
        (69.0, 76.0),  # Bar 24 peak pull-back
        (72.0, 72.0),  # Coda tender slowdown
        (84.0, 62.0),  # Final ritardando
    ]
    session = Session(
        bpm=BPM,
        bars=BARS,
        beats_per_bar=BEATS_PER_BAR,
        tempo_points=tempo_points,
        title="Letters in Autumn — 100% Acoustic SFZ Orchestra (F Major, 3/4)",
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(BARS)

    # -----------------------------------------------------------------------
    # 1. Genuine Film-Score Harmony (28 bars, NO 4-chord AI loop!)
    #    Descending/stepwise basslines, secondary dominants, suspensions, coda
    # -----------------------------------------------------------------------
    chord_symbols = [
        # Phrase A (Bars 1-8): Nostalgic Awakening (F -> E -> C# -> D -> G -> C -> F)
        "Fmaj9",
        "Em7b5",
        "A7",
        "Dm9",
        "Gm7",
        "C7sus4",
        "C7",
        "Fmaj7",
        # Phrase B (Bars 9-16): Woodwind Dialogue (Bb -> A -> G -> E -> F -> D -> G -> C)
        "Bbmaj7",
        "Am7",
        "Gm7",
        "C7/E",
        "Fmaj7",
        "Dm7",
        "G9",
        "C7sus4",
        # Phrase C (Bars 17-24): Emotional Swell (Dm -> Dm/C -> Bb -> A7 -> Bb -> C/Bb -> Am -> Gm9 -> C7)
        "Dm9",
        "Dm7/C",
        "Bbmaj7",
        "A7",
        "Bbmaj7",
        "C/Bb",
        "Am7",
        "Gm9",
        # Coda (Bars 25-28): Tender Resolution over F pedal
        "C7sus4",
        "Fmaj9",
        "Bbmaj7/F",
        "Fadd9",
    ]
    chords = [Chord.parse(sym) for sym in chord_symbols]

    # Voice-led orchestral registers (clean separation, zero mud)
    piano_lh_voicings = voice_lead(chords, register=(48, 67), voices=3)
    viola_voicings = voice_lead(chords, register=(50, 65), voices=2)
    violin_voicings = voice_lead(chords, register=(62, 79), voices=2)

    # -----------------------------------------------------------------------
    # 2. Compose Expressive Acoustic Parts (Theme, Counterpoint, Breaths)
    # -----------------------------------------------------------------------
    piano_notes: list[NoteEvent] = []
    piano_pedal_beats: list[float] = []
    solo_cello_notes: list[NoteEvent] = []
    vln_sus_notes: list[NoteEvent] = []
    vln_pizz_notes: list[NoteEvent] = []
    viola_notes: list[NoteEvent] = []
    celli_notes: list[NoteEvent] = []
    basses_notes: list[NoteEvent] = []
    flute_notes: list[NoteEvent] = []
    oboe_notes: list[NoteEvent] = []
    horn_notes: list[NoteEvent] = []
    harp_notes: list[NoteEvent] = []
    celeste_notes: list[NoteEvent] = []
    timpani_notes: list[NoteEvent] = []

    # Piano Left Hand: warm lyrical 3/4 waltz accompaniment (root -> gentle inner voices)
    for bar, chord in enumerate(chords):
        b0 = bar * 3.0
        bass = chord.bass_note(octave=2)
        voicing = piano_lh_voicings[bar]
        piano_pedal_beats.append(b0)

        if bar < 24:
            base_vel = 52 if bar < 8 else (64 if bar < 16 else 78)
            piano_notes.append(
                NoteEvent(
                    pitch=bass, start_beat=b0, duration_beats=2.8, velocity=base_vel
                )
            )
            # Delicate rolling inner voices on beats 2 & 3 (NOT a rigid chord slam!)
            piano_notes.append(
                NoteEvent(
                    pitch=voicing[0],
                    start_beat=b0 + 1.0,
                    duration_beats=1.8,
                    velocity=base_vel - 8,
                )
            )
            piano_notes.append(
                NoteEvent(
                    pitch=voicing[1],
                    start_beat=b0 + 1.5,
                    duration_beats=1.4,
                    velocity=base_vel - 10,
                )
            )
            piano_notes.append(
                NoteEvent(
                    pitch=voicing[2],
                    start_beat=b0 + 2.0,
                    duration_beats=0.9,
                    velocity=base_vel - 6,
                )
            )
        elif bar == 24:
            # Bar 25: suspended dominant C7sus4 with gentle roll & breath
            piano_notes.extend(
                strum_chord([bass, *voicing], b0, 2.6, velocity=68, spread_beats=0.14)
            )
        elif bar in (25, 26):
            piano_notes.append(
                NoteEvent(pitch=bass, start_beat=b0, duration_beats=2.9, velocity=54)
            )
            piano_notes.extend(
                strum_chord(voicing, b0 + 1.0, 1.9, velocity=48, spread_beats=0.10)
            )
        else:
            # Final bar 28: one tender rolled Fadd9 chord fading into the hall
            piano_notes.extend(
                strum_chord(
                    [
                        note_to_midi("F2"),
                        note_to_midi("C3"),
                        note_to_midi("A4"),
                        note_to_midi("G5"),
                        note_to_midi("C6"),
                    ],
                    b0,
                    2.9,
                    velocity=56,
                    spread_beats=0.18,
                )
            )

    # Piano Right Hand Cantabile Theme (Phrase A: Bars 1-8, with real pickups & rests)
    piano_melody_a = [
        # Bar 1-4 (antecedent)
        ("C5", 0.5, 0.5, 62),
        ("A5", 1.0, 1.5, 72),
        ("G5", 2.5, 0.5, 66),
        ("F5", 3.0, 1.5, 68),
        ("E5", 4.5, 0.5, 62),
        ("D5", 5.0, 1.0, 60),
        ("E5", 6.0, 2.0, 70),
        ("C#5", 8.0, 1.0, 64),
        ("D5", 9.0, 2.5, 68),  # Breath on beat 3.5
        # Bar 5-8 (consequent)
        ("D5", 12.0, 1.0, 64),
        ("F5", 13.0, 1.0, 70),
        ("A5", 14.0, 1.0, 74),
        ("G5", 15.0, 2.0, 72),
        ("F5", 17.0, 1.0, 66),
        ("E5", 18.0, 1.5, 68),
        ("D5", 19.5, 0.5, 60),
        ("E5", 20.0, 1.0, 62),
        ("F5", 21.0, 2.5, 64),
    ]
    for p, b, d, v in piano_melody_a:
        piano_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Solo Cello: lyrical counter-melody entering Bar 5 (bars 5-8) & returning in Coda (bars 26-28)
    solo_cello_lines = [
        ("A3", 12.0, 2.0, 66),
        ("Bb3", 14.0, 1.0, 68),
        ("C4", 15.0, 1.5, 72),
        ("A3", 16.5, 1.5, 66),
        ("G3", 18.0, 2.0, 68),
        ("C3", 20.0, 1.0, 62),
        ("F3", 21.0, 2.8, 64),
        # Tender return in Coda
        ("A3", 75.0, 2.5, 62),
        ("G3", 78.0, 2.5, 58),
        ("F3", 81.0, 2.9, 54),
    ]
    for p, b, d, v in solo_cello_lines:
        solo_cello_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Phrase B (Bars 9-16): Alto Flute & Oboe conversational duet + delicate Violin Pizzicato
    flute_lines = [
        ("D5", 24.0, 1.5, 72),
        ("F5", 25.5, 0.5, 74),
        ("A5", 26.0, 1.0, 78),
        ("G5", 27.0, 2.0, 74),
        ("E5", 29.0, 1.0, 68),
        ("F5", 30.0, 1.5, 72),
        ("D5", 31.5, 1.5, 66),
        ("C5", 33.0, 2.5, 68),
        # Flute echoes Oboe in bars 15-16
        ("A5", 42.0, 1.5, 78),
        ("B5", 43.5, 0.5, 80),
        ("C6", 44.0, 1.0, 82),
        ("G5", 45.0, 2.6, 74),
    ]
    for p, b, d, v in flute_lines:
        flute_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    oboe_lines = [
        # Oboe answers Flute on Bars 13-15
        ("A4", 36.0, 1.5, 70),
        ("C5", 37.5, 0.5, 74),
        ("F5", 38.0, 1.0, 76),
        ("E5", 39.0, 1.5, 74),
        ("D5", 40.5, 1.5, 70),
        ("D5", 42.0, 2.0, 72),
        ("C5", 44.0, 1.0, 68),
    ]
    for p, b, d, v in oboe_lines:
        oboe_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Delicate Violin Pizzicato pulse in Phrase B (beats 2 & 3, airy and playful)
    for bar in range(8, 16):
        b0 = bar * 3.0
        vv = violin_voicings[bar]
        vln_pizz_notes.append(
            NoteEvent(pitch=vv[0], start_beat=b0 + 1.0, duration_beats=0.4, velocity=62)
        )
        vln_pizz_notes.append(
            NoteEvent(pitch=vv[1], start_beat=b0 + 2.0, duration_beats=0.4, velocity=58)
        )

    # Phrase C (Bars 17-25): Full Symphonic String Choir + Noble French Horn + Timpani
    for bar in range(8, 28):
        b0 = bar * 3.0
        chord = chords[bar]
        bass_p = chord.bass_note(octave=2)
        vv = viola_voicings[bar]
        # Warm low strings enter softly in Phrase B (bars 9-16), bloom fully in Phrase C (bars 17-25)
        vel = 56 if bar < 16 else (86 if bar < 25 else 54)
        celli_notes.append(
            NoteEvent(
                pitch=bass_p + 12 if bass_p < 40 else bass_p,
                start_beat=b0,
                duration_beats=2.95,
                velocity=vel,
            )
        )
        if bar >= 16:
            basses_notes.append(
                NoteEvent(
                    pitch=max(28, bass_p - 12 if bass_p >= 40 else bass_p),
                    start_beat=b0,
                    duration_beats=2.95,
                    velocity=vel - 4,
                )
            )
            for vp in vv:
                viola_notes.append(
                    NoteEvent(
                        pitch=vp, start_beat=b0, duration_beats=2.95, velocity=vel - 6
                    )
                )

    # 1st Violins Soaring Cantabile Theme in Phrase C (Bars 17-26)
    violin_melody_c = [
        ("A5", 48.0, 2.0, 88),
        ("G5", 50.0, 1.0, 84),
        ("F5", 51.0, 2.0, 86),
        ("E5", 53.0, 1.0, 82),
        ("D5", 54.0, 1.5, 84),
        ("F5", 55.5, 1.5, 90),
        ("E5", 57.0, 2.5, 88),  # Breath
        ("F5", 60.0, 1.5, 92),
        ("G5", 61.5, 1.5, 96),
        ("A5", 63.0, 2.0, 100),
        ("Bb5", 65.0, 1.0, 102),
        ("C6", 66.0, 2.0, 104),
        ("A5", 68.0, 1.0, 94),
        ("G5", 69.0, 2.5, 92),
        ("G5", 72.0, 2.2, 86),  # Bar 25 C7sus4 suspension (leaves beat 3 breath!)
        ("F5", 75.0, 2.9, 72),  # Bar 26 tender resolution
        ("F5", 78.0, 2.9, 60),
    ]
    for p, b, d, v in violin_melody_c:
        vln_sus_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Noble French Horn Solo carrying warm counter-theme in Phrase C (Bars 17-25)
    horn_lines = [
        ("D4", 48.0, 2.8, 80),
        ("C4", 51.0, 2.8, 82),
        ("D4", 54.0, 2.0, 84),
        ("F4", 56.0, 1.0, 86),
        ("E4", 57.0, 2.6, 84),
        ("D4", 60.0, 2.8, 88),
        ("E4", 63.0, 2.8, 92),
        ("F4", 66.0, 2.0, 94),
        ("E4", 68.0, 1.0, 88),
        ("D4", 69.0, 2.8, 86),
        ("C4", 72.0, 2.2, 82),
    ]
    for p, b, d, v in horn_lines:
        horn_notes.append(
            NoteEvent(pitch=p, start_beat=b, duration_beats=d, velocity=v)
        )

    # Sparse Concert Harp & Celeste color accents (ONLY at key phrase turns, never spammed!)
    for turn_bar in (7, 15, 20, 25, 27):
        b0 = turn_bar * 3.0
        ch_notes = chords[turn_bar].voicing(octave=4, spread=True)
        harp_notes.extend(
            strum_chord(ch_notes, b0, 2.5, velocity=64, spread_beats=0.22)
        )
    for bar, note_name in ((25, "A5"), (26, "G5"), (27, "C6")):
        celeste_notes.append(
            NoteEvent(
                pitch=note_name,
                start_beat=bar * 3.0 + 1.0,
                duration_beats=1.8,
                velocity=56,
            )
        )

    # Subtle Orchestral Timpani grounded hits at emotional peak (Bars 17, 21, 23, 25, 26)
    for bar, pitch_name, vel in (
        (16, "D2", 72),
        (20, "Bb2", 76),
        (22, "A2", 78),
        (24, "C2", 82),
        (25, "F2", 68),
    ):
        timpani_notes.append(
            NoteEvent(
                pitch=pitch_name, start_beat=bar * 3.0, duration_beats=1.8, velocity=vel
            )
        )

    # Humanize with cinematic rubato feel
    piano_notes = apply_groove(
        piano_notes, "cinematic_rubato", beats_per_bar=BEATS_PER_BAR, seed=17
    )
    vln_pizz_notes = apply_groove(
        vln_pizz_notes, "cinematic_rubato", beats_per_bar=BEATS_PER_BAR, seed=29
    )

    # Expressive MIDI CC curves (CC64 piano sustain + CC11 orchestral breathing swells)
    piano_cc = sustain_pedal_events(piano_pedal_beats, release_gap_beats=0.06)
    orch_cc = (
        expression_swell(0.0, 24.0, start_val=64, peak_val=92, controller=11)
        + expression_swell(24.0, 48.0, start_val=72, peak_val=104, controller=11)
        + expression_swell(
            48.0, 74.0, start_val=88, peak_val=124, end_val=90, controller=11
        )
        + expression_swell(
            74.0, 84.0, start_val=84, peak_val=84, end_val=45, controller=11
        )
    )

    # -----------------------------------------------------------------------
    # 3. Render 100% Real Recorded Acoustic SFZ Instruments (ZERO Synths!)
    # -----------------------------------------------------------------------
    piano_sfz = StudioBundle.load_sfz("salamander-piano", "*Salamander*.sfz")
    solo_cello_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Cello Solo Sustain.sfz"
    )
    vln_sus_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/1st Violins Sustain.sfz"
    )
    vln_pizz_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/1st Violins Pizzicato.sfz"
    )
    viola_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Violas Sustain.sfz"
    )
    celli_sfz = StudioBundle.load_sfz("sso", "*Strings - Performance/Celli Sustain.sfz")
    basses_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Basses Sustain.sfz"
    )
    flute_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Alto Flute Solo Sustain (looped).sfz"
    )
    oboe_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Oboe Solo Sustain (looped).sfz"
    )
    horn_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Horn Solo Sustain (looped).sfz"
    )
    harp_sfz = StudioBundle.load_sfz("sso", "*Concert Harp.sfz")
    celeste_sfz = StudioBundle.load_sfz("sso", "*Percussion/Celeste.sfz")
    timpani_sfz = StudioBundle.load_sfz("sso", "*Percussion/Timpani.sfz")

    stems = render_tasks_parallel(
        [
            RenderTask(
                "piano",
                instrument=piano_sfz,
                notes=piano_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": piano_cc,
                    "gain": 1.0,
                },
            ),
            RenderTask(
                "solo_cello",
                instrument=solo_cello_sfz,
                notes=solo_cello_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.95,
                },
            ),
            RenderTask(
                "vln_sus",
                instrument=vln_sus_sfz,
                notes=vln_sus_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.95,
                },
            ),
            RenderTask(
                "vln_pizz",
                instrument=vln_pizz_sfz,
                notes=vln_pizz_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.9,
                },
            ),
            RenderTask(
                "viola",
                instrument=viola_sfz,
                notes=viola_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.85,
                },
            ),
            RenderTask(
                "celli",
                instrument=celli_sfz,
                notes=celli_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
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
                    "gain": 0.95,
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
                    "gain": 0.90,
                },
            ),
            RenderTask(
                "horn",
                instrument=horn_sfz,
                notes=horn_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.95,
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
                "celeste",
                instrument=celeste_sfz,
                notes=celeste_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.95,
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
        ]
    )
    clear_sfz_caches()

    # -----------------------------------------------------------------------
    # 4. studio console-Style Orchestral Stage Mixing Console
    #    True concert-hall seating pan + shared Concert Hall Convolution Aux
    # -----------------------------------------------------------------------
    session.add_aux(
        "concert_hall",
        fx=FXChain().convolution_reverb(
            "concert_hall",
            mix=1.0,
            pre_delay_ms=26.0,
            hp_hz=240.0,
            lp_hz=6800.0,
        ),
        fader_db=-5.5,
    )
    session.add_bus(
        "strings",
        fx=FXChain()
        .highpass(42.0)
        .peak_eq(320.0, -1.5, q=1.0)
        .high_shelf(8000.0, +1.2),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -3.0), (24.0, -2.0), (48.0, 0.0), (66.0, +1.2), (75.0, -2.5)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "woodwinds",
        fx=FXChain().highpass(160.0).peak_eq(2800.0, +1.0, q=0.9),
    )
    session.add_bus(
        "brass_perc",
        fx=FXChain().highpass(34.0).mono_below(110.0),
    )

    # Orchestral Concert Hall Stage Positioning (Pan L -> R)
    session.add_track(
        "grand_piano",
        stems.pop("piano"),
        trim_db=+1.5,
        pan=-0.12,
        fx=FXChain().highpass(45.0).peak_eq(260.0, -1.2, q=1.0),
        sends={"concert_hall": -7.5},
    )
    session.add_track(
        "solo_cello",
        stems.pop("solo_cello"),
        trim_db=+0.5,
        pan=0.22,
        bus="strings",
        sends={"concert_hall": -6.0},
    )
    session.add_track(
        "violins_1",
        stems.pop("vln_sus"),
        trim_db=+0.5,
        pan=-0.48,
        bus="strings",
        sends={"concert_hall": -5.0},
    )
    session.add_track(
        "violins_pizz",
        stems.pop("vln_pizz"),
        trim_db=-1.0,
        pan=-0.42,
        bus="strings",
        sends={"concert_hall": -7.0},
    )
    session.add_track(
        "violas",
        stems.pop("viola"),
        trim_db=-2.0,
        pan=-0.12,
        bus="strings",
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "celli",
        stems.pop("celli"),
        trim_db=-0.5,
        pan=0.35,
        bus="strings",
        sends={"concert_hall": -6.5},
    )
    session.add_track(
        "contrabasses",
        stems.pop("basses"),
        trim_db=-1.0,
        pan=0.52,
        fx=FXChain().mono_below(120.0),
        bus="strings",
        sends={"concert_hall": -9.0},
    )

    session.add_track(
        "alto_flute",
        stems.pop("flute"),
        trim_db=+0.5,
        pan=-0.18,
        bus="woodwinds",
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "oboe",
        stems.pop("oboe"),
        trim_db=-0.5,
        pan=0.18,
        bus="woodwinds",
        sends={"concert_hall": -5.5},
    )
    session.add_track(
        "french_horn",
        stems.pop("horn"),
        trim_db=+0.5,
        pan=-0.28,
        bus="brass_perc",
        sends={"concert_hall": -4.5},
    )
    session.add_track(
        "concert_harp",
        stems.pop("harp"),
        trim_db=-1.0,
        pan=-0.55,
        sends={"concert_hall": -5.0},
    )
    session.add_track(
        "celeste",
        stems.pop("celeste"),
        trim_db=-2.0,
        pan=0.42,
        sends={"concert_hall": -4.5},
    )
    session.add_track(
        "timpani",
        stems.pop("timpani"),
        trim_db=-1.5,
        pan=-0.08,
        bus="brass_perc",
        sends={"concert_hall": -7.0},
    )

    del stems
    gc.collect()

    # Natural, open classical/film-score mastering target (-15 LUFS preserves full acoustic dynamics!)
    session.master_fx = FXChain().highpass(26.0).mono_below(130.0)
    bundle = session.render(OUT_DIR, target_lufs=-15.0, ceiling_dbtp=-1.0)

    print(f"Rendered: {bundle.mix_path}")


if __name__ == "__main__":
    main()
