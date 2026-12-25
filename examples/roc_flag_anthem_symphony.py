"""100% Acoustic Symphonic Military Orchestra & Grand Choir — National Flag Anthem of the ROC (中華民國國旗歌).

Composed by Huang Tzu (黃自), Lyrics by Tai Chuan-hsien (戴傳賢).
Ceremonial symphonic military-band & chorus arrangement in C Major (4/4, ~90 BPM, ~58s),
modeled on the iconic grand ceremonial flag-raising recording:
- Starts immediately on Bar 1 ("山川壯麗") with monumental Tutti Brass, Strings, Mixed Chorus,
  and crisp Military Marching Snare cadence.
- Dramatic snare tacet & noble string/choral swell on "創業維艱，緬懷諸先烈，守成不易" (Bars 9-11),
  followed by an explosive snare roll + timpani + cymbal buildup on "莫徒務近功" (Bar 12).
- Blazing C-Major Tutti climaxes on "同心同德，貫徹始終，青天白日滿地紅" (Bars 13-20) with soaring
  Trumpets, Piccolo, High Violins, heroic Trombone/Horn counterlines, Piatti Crash Cymbals,
  and a broad stately final cadence.

Rendered exclusively from real recorded concert-hall SFZ sample libraries (Sonatina Symphonic Orchestra).

Run:
    uv run python examples/roc_flag_anthem_symphony.py
"""

from __future__ import annotations

import gc
from pathlib import Path

import vibewhl  # noqa: F401
from vibewhl import (
    AutomationLane,
    FXChain,
    NoteEvent,
    Session,
    StudioBundle,
    note_to_midi,
)
from vibewhl.assembly import RenderTask, render_tasks_parallel
from vibewhl.core.timeline import expression_swell
from vibewhl.instruments.sfz import clear_sfz_caches

BPM = 90.0
BEATS_PER_BAR = 4
BARS = 21.5  # 20-bar anthem + 1.5-bar grand final chord & concert-hall decay (~58.5s)
OUT_DIR = Path("outputs/roc_flag_anthem_symphony")
TRANSPOSE = 0  # Bright, triumphant C Major (exact key of the ceremonial reference)


def _snare_flam(notes: list[NoteEvent], beat: float, vel: int = 78) -> None:
    """Gentle orchestral snare flam: soft p-layer grace stroke before main stroke."""
    if beat >= 0.06:
        notes.append(
            NoteEvent(
                pitch="C#3",
                start_beat=beat - 0.05,
                duration_beats=0.045,
                velocity=max(36, min(52, vel - 36)),
            )
        )
    notes.append(
        NoteEvent(
            pitch="C#3", start_beat=beat, duration_beats=0.16, velocity=min(110, vel)
        )
    )


def _snare_drag(notes: list[NoteEvent], beat: float, vel: int = 76) -> None:
    """Soft orchestral snare pickup leading gently into an accented beat."""
    if beat >= 0.07:
        notes.append(
            NoteEvent(
                pitch="C#3",
                start_beat=beat - 0.06,
                duration_beats=0.045,
                velocity=max(36, min(48, vel - 38)),
            )
        )
    notes.append(
        NoteEvent(
            pitch="C#3", start_beat=beat, duration_beats=0.16, velocity=min(108, vel)
        )
    )


def main() -> None:
    # Stately, weighty ceremonial military-symphonic tempo map (~58s across 88 beats):
    # Starts directly on Bar 1 (beat 0.0) with commanding march weight (~90-91 BPM),
    # noble solemnity in Section B (~87.5 BPM), driving tutti in Section C, broad finale ritardando.
    tempo_points = [
        (0.0, 91.5),  # Bar 1-4: 山川壯麗，物產豐隆，炎黃世冑，東亞稱雄
        (16.0, 90.0),  # Bar 5-8: 毋自暴自棄，毋故步自封，光我民族，促進大同
        (32.0, 87.5),  # Bar 9-11: 創業維艱，緬懷諸先烈，守成不易 (noble solemnity)
        (46.0, 88.5),  # Bar 12: 莫徒務近功 (building into climax)
        (48.0, 90.0),  # Bar 13-16: 同心同德 (1st Tutti Climax!)
        (64.0, 91.0),  # Bar 17-19: 同心同德 (Grand Finale Tutti!)
        (76.0, 84.0),  # Bar 20: 青天白日滿地紅 stately ritardando
        (78.0, 76.0),  # Bar 20 beat 3: Monumental final C-Major chord
        (86.0, 76.0),  # Bar 21.5: Concert-hall decay tail
    ]
    session = Session(
        bpm=BPM,
        bars=BARS,
        beats_per_bar=BEATS_PER_BAR,
        tempo_points=tempo_points,
        title="National Flag Anthem of the ROC - Symphonic Military Orchestra & Chorus (C Major)",
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(BARS)

    # -----------------------------------------------------------------------
    # 1. Exact Verbatim Melody of Huang Tzu's National Flag Anthem (C Major)
    #    Starts immediately at beat 0.0 (no separate intro, matching ceremonial ref)
    # -----------------------------------------------------------------------
    anthem_melody_c: list[tuple[float, float, str]] = [
        # Bar 1: 山川壯麗
        (0.0, 1.0, "E4"),
        (1.0, 0.75, "C4"),
        (1.75, 0.25, "E4"),
        (2.0, 1.0, "G4"),
        (3.0, 1.0, "G4"),
        # Bar 2: 物產豐隆
        (4.0, 1.0, "C5"),
        (5.0, 0.75, "B4"),
        (5.75, 0.25, "A4"),
        (6.0, 1.0, "A4"),
        (7.0, 1.0, "G4"),
        # Bar 3: 炎黃世冑
        (8.0, 1.0, "A4"),
        (9.0, 1.0, "G4"),
        (10.0, 1.0, "G4"),
        (11.0, 0.75, "E4"),
        (11.75, 0.25, "C4"),
        # Bar 4: 東亞稱雄
        (12.0, 0.75, "F4"),
        (12.75, 0.25, "F4"),
        (13.0, 1.0, "E4"),
        (14.0, 1.85, "D4"),
        # Bar 5: 毋自暴自棄
        (16.0, 1.0, "E4"),
        (17.0, 0.75, "C4"),
        (17.75, 0.25, "E4"),
        (18.0, 1.0, "G4"),
        (19.0, 1.0, "G4"),
        # Bar 6: 毋故步自封
        (20.0, 1.0, "C5"),
        (21.0, 0.75, "B4"),
        (21.75, 0.25, "A4"),
        (22.0, 1.0, "A4"),
        (23.0, 1.0, "G4"),
        # Bar 7: 光我民族
        (24.0, 1.0, "A4"),
        (25.0, 1.0, "G4"),
        (26.0, 1.0, "G4"),
        (27.0, 0.5, "F4"),
        (27.5, 0.5, "E4"),
        # Bar 8: 促進大同
        (28.0, 0.75, "D4"),
        (28.75, 0.25, "E4"),
        (29.0, 1.0, "D4"),
        (30.0, 1.85, "C4"),
        # Bar 9: 創業維艱
        (32.0, 1.5, "D4"),
        (33.5, 0.5, "E4"),
        (34.0, 1.0, "F4"),
        (35.0, 1.0, "F4"),
        # Bar 10: 緬懷諸先烈
        (36.0, 1.0, "A4"),
        (37.0, 0.75, "A4"),
        (37.75, 0.25, "A4"),
        (38.0, 0.75, "G4"),
        (38.75, 0.25, "F4"),
        (39.0, 1.0, "E4"),
        # Bar 11: 守成不易
        (40.0, 1.5, "E4"),
        (41.5, 0.5, "G4"),
        (42.0, 1.0, "C5"),
        (43.0, 1.0, "C5"),
        # Bar 12: 莫徒務近功
        (44.0, 0.75, "D5"),
        (44.75, 0.25, "C5"),
        (45.0, 0.5, "B4"),
        (45.5, 0.5, "A4"),
        (46.0, 1.85, "G4"),
        # Bar 13: 同心同德
        (48.0, 1.5, "E5"),
        (49.5, 0.5, "E5"),
        (50.0, 0.75, "D5"),
        (50.75, 0.25, "C5"),
        (51.0, 1.0, "B4"),
        # Bar 14: 貫徹始終
        (52.0, 1.5, "D5"),
        (53.5, 0.5, "C5"),
        (54.0, 0.75, "B4"),
        (54.75, 0.25, "A4"),
        (55.0, 1.0, "G4"),
        # Bar 15: 青天白日滿
        (56.0, 1.0, "C5"),
        (57.0, 0.5, "C5"),
        (57.5, 0.5, "G4"),
        (58.0, 0.5, "A4"),
        (58.5, 0.5, "G4"),
        (59.0, 0.5, "F4"),
        (59.5, 0.5, "E4"),
        # Bar 16: 地紅 (1st ending)
        (60.0, 1.0, "D4"),
        (61.0, 0.75, "E4"),
        (61.75, 0.25, "F4"),
        (62.0, 1.80, "E4"),
        # Bar 17: 同心同德 (Grand Finale repeat)
        (64.0, 1.5, "E5"),
        (65.5, 0.5, "E5"),
        (66.0, 0.75, "D5"),
        (66.75, 0.25, "C5"),
        (67.0, 1.0, "B4"),
        # Bar 18: 貫徹始終
        (68.0, 1.5, "D5"),
        (69.5, 0.5, "C5"),
        (70.0, 0.75, "B4"),
        (70.75, 0.25, "A4"),
        (71.0, 1.0, "G4"),
        # Bar 19: 青天白日滿
        (72.0, 1.0, "C5"),
        (73.0, 0.5, "C5"),
        (73.5, 0.5, "G4"),
        (74.0, 0.5, "B4"),
        (74.5, 0.5, "A4"),
        (75.0, 0.5, "G4"),
        (75.5, 0.5, "F4"),
        # Bar 20: 地紅! (Final monumental cadence held cleanly to Bar 21 beat 4)
        (76.0, 1.0, "E4"),
        (77.0, 0.75, "F4"),
        (77.75, 0.25, "D4"),
        (78.0, 5.5, "C4"),
    ]

    # Exact Huang Tzu Harmonic Progression (C Major)
    harmony_c: list[tuple[float, float, str, tuple[str, str, str]]] = [
        # Bar 1: C -> C/E
        (0.0, 2.0, "C2", ("G3", "C4", "E4")),
        (2.0, 2.0, "E2", ("G3", "C4", "E4")),
        # Bar 2: F -> C
        (4.0, 2.0, "F2", ("A3", "C4", "F4")),
        (6.0, 2.0, "C2", ("G3", "C4", "E4")),
        # Bar 3: F -> G7/F -> C/E -> C
        (8.0, 1.0, "F2", ("A3", "C4", "F4")),
        (9.0, 1.0, "F2", ("B3", "D4", "G4")),
        (10.0, 1.0, "E2", ("G3", "C4", "G4")),
        (11.0, 1.0, "C2", ("G3", "C4", "E4")),
        # Bar 4: G7 -> C/G -> G
        (12.0, 1.0, "G2", ("B3", "D4", "F4")),
        (13.0, 1.0, "G2", ("C4", "E4", "G4")),
        (14.0, 2.0, "G2", ("B3", "D4", "G4")),
        # Bar 5: C -> C/E
        (16.0, 2.0, "C2", ("G3", "C4", "E4")),
        (18.0, 2.0, "E2", ("G3", "C4", "E4")),
        # Bar 6: F -> C
        (20.0, 2.0, "F2", ("A3", "C4", "F4")),
        (22.0, 2.0, "C2", ("G3", "C4", "E4")),
        # Bar 7: C/E -> C7/E -> F/A -> F
        (24.0, 1.0, "E2", ("A3", "C4", "E4")),
        (25.0, 1.0, "E2", ("Bb3", "C4", "G4")),
        (26.0, 2.0, "F2", ("A3", "C4", "F4")),
        # Bar 8: G7 -> C
        (28.0, 2.0, "G2", ("B3", "D4", "F4")),
        (30.0, 2.0, "C2", ("G3", "C4", "E4")),
        # Bar 9: G -> G7
        (32.0, 2.0, "G2", ("B3", "D4", "G4")),
        (34.0, 2.0, "G2", ("B3", "D4", "F4")),
        # Bar 10: G7 -> C/E -> C
        (36.0, 2.0, "G2", ("B3", "F4", "A4")),
        (38.0, 1.0, "E2", ("G3", "C4", "G4")),
        (39.0, 1.0, "C2", ("G3", "C4", "E4")),
        # Bar 11: C -> G/B -> Am
        (40.0, 1.5, "C2", ("G3", "C4", "E4")),
        (41.5, 0.5, "B2", ("G3", "D4", "G4")),
        (42.0, 2.0, "A2", ("A3", "C4", "E4")),
        # Bar 12: D7 -> G (iconic secondary dominant!)
        (44.0, 2.0, "D2", ("A3", "D4", "F#4")),
        (46.0, 2.0, "G2", ("B3", "D4", "G4")),
        # Bar 13: C (full tutti!)
        (48.0, 4.0, "C2", ("G3", "C4", "E4")),
        # Bar 14: F -> Dm7/F -> G7/F
        (52.0, 2.0, "F2", ("A3", "C4", "F4")),
        (54.0, 1.0, "F2", ("A3", "D4", "F4")),
        (55.0, 1.0, "F2", ("B3", "D4", "G4")),
        # Bar 15: C/E -> F
        (56.0, 2.0, "E2", ("G3", "C4", "G4")),
        (58.0, 2.0, "F2", ("A3", "C4", "F4")),
        # Bar 16: G7 -> C
        (60.0, 2.0, "G2", ("B3", "D4", "F4")),
        (62.0, 2.0, "C2", ("G3", "C4", "E4")),
        # Bar 17: C (Grand Finale repeat!)
        (64.0, 4.0, "C2", ("G3", "C4", "E4")),
        # Bar 18: F -> Dm7/F -> G7/F
        (68.0, 2.0, "F2", ("A3", "C4", "F4")),
        (70.0, 1.0, "F2", ("A3", "D4", "F4")),
        (71.0, 1.0, "F2", ("B3", "D4", "G4")),
        # Bar 19: C/E -> F
        (72.0, 2.0, "E2", ("G3", "C4", "G4")),
        (74.0, 2.0, "F2", ("A3", "C4", "F4")),
        # Bar 20: C/G -> G7 -> C (grand triumphant final chord!)
        (76.0, 1.0, "G2", ("G3", "C4", "E4")),
        (77.0, 1.0, "G2", ("B3", "D4", "F4")),
        (78.0, 5.5, "C2", ("G3", "C4", "E4")),
    ]

    # -----------------------------------------------------------------------
    # 2. Orchestrate as Grand Symphonic Military Orchestra + Mixed Chorus
    # -----------------------------------------------------------------------
    vln1_notes: list[NoteEvent] = []
    vln2_notes: list[NoteEvent] = []
    viola_notes: list[NoteEvent] = []
    celli_notes: list[NoteEvent] = []
    basses_notes: list[NoteEvent] = []

    piccolo_notes: list[NoteEvent] = []
    flutes_notes: list[NoteEvent] = []
    clarinets_notes: list[NoteEvent] = []

    trumpets_notes: list[NoteEvent] = []
    horns_notes: list[NoteEvent] = []
    trombones_notes: list[NoteEvent] = []
    tuba_notes: list[NoteEvent] = []

    chorus_notes: list[NoteEvent] = []

    snare_notes: list[NoteEvent] = []
    bass_drum_notes: list[NoteEvent] = []
    cymbals_notes: list[NoteEvent] = []
    timpani_notes: list[NoteEvent] = []

    # --- ANTHEM MELODY DISTRIBUTION (Bars 1-20, beats 0..84) ---
    for beat_rel, dur, pitch in anthem_melody_c:
        # Dynamic arc matching the ceremonial recording:
        # A1+A2 (0..32): Commanding ceremonial march f
        # B (32..44): Noble, warm, solemn mf -> f swell
        # B-end (44..48): Driving crescendo ff
        # C1 (48..64): Blazing Tutti Climax ff
        # C2 (64..84): Monumental Grand Finale fff!
        if beat_rel < 32.0:
            base_vel = 98 if beat_rel < 16.0 else 104
        elif beat_rel < 44.0:
            base_vel = 90
        elif beat_rel < 48.0:
            base_vel = 108
        elif beat_rel < 64.0:
            base_vel = 114
        else:
            base_vel = 122

        # Full, connected singing duration across brass, winds, strings, and chorus
        legato_dur = dur * 0.98

        # 1st Violins: lush, soaring symphonic melody (+1 octave blazing in Section C!)
        vln1_p = note_to_midi(pitch) + (12 if beat_rel >= 48.0 else 0)
        vln1_notes.append(
            NoteEvent(
                pitch=vln1_p,
                start_beat=beat_rel,
                duration_beats=legato_dur,
                velocity=base_vel,
            )
        )
        # Also double lower octave in C2 for massive string weight
        if beat_rel >= 64.0:
            vln1_notes.append(
                NoteEvent(
                    pitch=pitch,
                    start_beat=beat_rel,
                    duration_beats=legato_dur,
                    velocity=base_vel - 8,
                )
            )

        # Trumpets Sustain: broad, heroic brass lead right in front throughout!
        if beat_rel < 32.0 or beat_rel >= 44.0:
            tpt_vel = min(127, base_vel + 6)
            trumpets_notes.append(
                NoteEvent(
                    pitch=pitch,
                    start_beat=beat_rel,
                    duration_beats=legato_dur,
                    velocity=tpt_vel,
                )
            )
        else:
            # Warm singing trumpet lead in Bars 9-11 (never buried!)
            trumpets_notes.append(
                NoteEvent(
                    pitch=pitch,
                    start_beat=beat_rel,
                    duration_beats=legato_dur,
                    velocity=98,
                )
            )

        # Flutes & Piccolo: broad ceremonial top line (+1 octave!)
        flutes_notes.append(
            NoteEvent(
                pitch=note_to_midi(pitch) + 12,
                start_beat=beat_rel,
                duration_beats=legato_dur,
                velocity=max(76, base_vel - 10),
            )
        )
        if beat_rel >= 48.0:
            piccolo_notes.append(
                NoteEvent(
                    pitch=note_to_midi(pitch) + 12,
                    start_beat=beat_rel,
                    duration_beats=legato_dur,
                    velocity=max(84, base_vel - 8),
                )
            )

        # Clarinets: warm orchestral wind body doubling melody
        clarinets_notes.append(
            NoteEvent(
                pitch=pitch,
                start_beat=beat_rel,
                duration_beats=legato_dur,
                velocity=max(74, base_vel - 12),
            )
        )

        # Grand Mixed Chorus: sings the melody proudly throughout the entire anthem!
        chorus_notes.append(
            NoteEvent(
                pitch=pitch,
                start_beat=beat_rel,
                duration_beats=legato_dur,
                velocity=min(124, base_vel + 4),
            )
        )

    # --- FULL SYMPHONIC HARMONY, MILITARY MARCH PULSE & CHORAL SATB VOICING ---
    for beat_rel, dur, bass_p, inner in harmony_c:
        if beat_rel < 32.0:
            vel = 90 if beat_rel < 16.0 else 96
        elif beat_rel < 44.0:
            vel = 84
        elif beat_rel < 48.0:
            vel = 102
        elif beat_rel < 64.0:
            vel = 110
        else:
            vel = 118

        d_sus = dur * 0.98

        # Full Symphonic Strings (Massive warm foundation!)
        basses_notes.append(
            NoteEvent(
                pitch=bass_p, start_beat=beat_rel, duration_beats=d_sus, velocity=vel
            )
        )
        celli_notes.append(
            NoteEvent(
                pitch=note_to_midi(bass_p) + 12,
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel,
            )
        )
        viola_notes.append(
            NoteEvent(
                pitch=inner[0],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 6,
            )
        )
        viola_notes.append(
            NoteEvent(
                pitch=inner[1],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 8,
            )
        )
        vln2_notes.append(
            NoteEvent(
                pitch=inner[1],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 4,
            )
        )
        vln2_notes.append(
            NoteEvent(
                pitch=inner[2],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 6,
            )
        )

        # Grand Mixed Chorus SATB Harmony (gentle background support so melody leads clearly)
        chorus_notes.append(
            NoteEvent(
                pitch=inner[0],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=max(54, vel - 18),
            )
        )
        chorus_notes.append(
            NoteEvent(
                pitch=inner[1],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=max(54, vel - 18),
            )
        )
        chorus_notes.append(
            NoteEvent(
                pitch=note_to_midi(bass_p) + 12,
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=max(52, vel - 20),
            )
        )

        # French Horns, Trombones, Tuba: broad, full-length sustained brass harmony
        horns_notes.append(
            NoteEvent(
                pitch=inner[0],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 2,
            )
        )
        horns_notes.append(
            NoteEvent(
                pitch=inner[1],
                start_beat=beat_rel,
                duration_beats=d_sus,
                velocity=vel - 4,
            )
        )
        if beat_rel < 32.0 or beat_rel >= 42.0:
            trombones_notes.append(
                NoteEvent(
                    pitch=note_to_midi(bass_p) + 12,
                    start_beat=beat_rel,
                    duration_beats=d_sus,
                    velocity=vel,
                )
            )
            trombones_notes.append(
                NoteEvent(
                    pitch=inner[0],
                    start_beat=beat_rel,
                    duration_beats=d_sus,
                    velocity=vel - 4,
                )
            )
            tuba_notes.append(
                NoteEvent(
                    pitch=bass_p,
                    start_beat=beat_rel,
                    duration_beats=d_sus,
                    velocity=vel,
                )
            )
        else:
            # Warm noble low-brass sustain in Bars 9-11
            tuba_notes.append(
                NoteEvent(
                    pitch=bass_p, start_beat=beat_rel, duration_beats=d_sus, velocity=76
                )
            )

    # --- ICONIC HEROIC BRASS FANFARE COUNTERLINES & TURNAROUNDS (matching ref!) ---
    brass_fanfare_c: list[tuple[float, float, str, int]] = [
        # Bar 4 turnaround into Bar 5 (東亞稱雄 -> 毋自暴自棄)
        (14.5, 0.48, "G3", 102),
        (15.0, 0.48, "A3", 104),
        (15.5, 0.48, "B3", 108),
        # Bar 12 epic fanfare launch into 同心同德!
        (46.0, 0.74, "G3", 112),
        (46.75, 0.24, "G3", 108),
        (47.0, 0.48, "A3", 116),
        (47.5, 0.48, "B3", 120),
        # Bar 16 iconic rising brass/low-string turnaround into Grand Finale repeat!
        (62.0, 0.48, "C3", 114),
        (62.5, 0.48, "E3", 118),
        (63.0, 0.48, "G3", 120),
        (63.5, 0.48, "B3", 124),
        # Bar 13-14 & 17-18 broad heroic low-brass counterline
        (48.0, 1.95, "C4", 110),
        (50.0, 1.95, "G3", 108),
        (52.0, 1.95, "A3", 110),
        (54.0, 0.98, "A3", 112),
        (55.0, 0.98, "B3", 114),
        (64.0, 1.95, "C4", 116),
        (66.0, 1.95, "G3", 114),
        (68.0, 1.95, "A3", 116),
        (70.0, 0.98, "A3", 118),
        (71.0, 0.98, "B3", 120),
    ]
    for bt_rel, d, p, v in brass_fanfare_c:
        trombones_notes.append(
            NoteEvent(pitch=p, start_beat=bt_rel, duration_beats=d, velocity=v)
        )
        horns_notes.append(
            NoteEvent(pitch=p, start_beat=bt_rel, duration_beats=d, velocity=v - 4)
        )

    # --- MILITARY MARCH PERCUSSION ARC (EXACTLY MATCHING GYhYAb3it40!) ---
    for bar_idx in range(20):
        b0 = bar_idx * 4.0
        s_vel = 98 if bar_idx < 8 else (112 if bar_idx < 16 else 120)
        bd_vel = 104 if bar_idx < 8 else (114 if bar_idx < 16 else 124)

        # 1) MARCHING SNARE DRUM:
        #    - Bars 1-8 (A1+A2): Crisp, authoritative military march cadence right from beat 0!
        #    - Bars 9-11 (B: 創業維艱..守成不易): TACET (dramatic orchestral contrast!)
        #    - Bar 12 (莫徒務近功): Massive snare roll launching into 同心同德!
        #    - Bars 13-20 (C1+C2): Driving full military snare cadence + rolls at Bar 16 & Finale!
        if 8 <= bar_idx <= 10:
            pass  # Snare tacet during solemn Bars 9-11!
        elif bar_idx == 11:
            # Bar 12 (莫徒務近功): crisp pickup into huge building snare roll!
            _snare_flam(snare_notes, b0, 102)
            _snare_flam(snare_notes, b0 + 1.0, 106)
            snare_notes.append(
                NoteEvent(
                    pitch="D3", start_beat=b0 + 2.0, duration_beats=1.90, velocity=108
                )
            )  # Explosive snare roll into 同心同德!
            cymbals_notes.append(
                NoteEvent(
                    pitch="C3", start_beat=b0 + 2.0, duration_beats=1.90, velocity=110
                )
            )  # Cymbal swell
        elif bar_idx in (3, 7, 15):
            # Phrase cadence turnarounds: march beats 1-2, then tight roll into next section!
            _snare_flam(snare_notes, b0, min(92, s_vel - 14))
            snare_notes.append(
                NoteEvent(
                    pitch="C#3", start_beat=b0 + 0.75, duration_beats=0.14, velocity=48
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 1.0,
                    duration_beats=0.16,
                    velocity=min(86, s_vel - 18),
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="D3",
                    start_beat=b0 + 2.0,
                    duration_beats=1.90,
                    velocity=min(98, s_vel - 6),
                )
            )
            if bar_idx == 15:
                cymbals_notes.append(
                    NoteEvent(
                        pitch="C3",
                        start_beat=b0 + 2.0,
                        duration_beats=1.90,
                        velocity=108,
                    )
                )
        elif bar_idx == 19:
            # Final Bar 20 (滿地紅!): beat 1, beat 2, beat 3 huge crash + sustained ceremonial roll!
            _snare_flam(snare_notes, b0, 96)
            snare_notes.append(
                NoteEvent(
                    pitch="C#3", start_beat=b0 + 0.75, duration_beats=0.14, velocity=54
                )
            )
            _snare_drag(snare_notes, b0 + 1.0, 98)
            snare_notes.append(
                NoteEvent(
                    pitch="C#3", start_beat=b0 + 1.75, duration_beats=0.14, velocity=58
                )
            )
            _snare_flam(snare_notes, b0 + 2.0, 106)
            snare_notes.append(
                NoteEvent(
                    pitch="D3", start_beat=b0 + 2.25, duration_beats=4.9, velocity=102
                )
            )  # Grand final snare roll!
        else:
            # Warm, gentle Ceremonial Snare March Cadence (soft p-layer consecutive pickups!)
            main_v = 74 if bar_idx < 8 else (84 if bar_idx < 16 else 92)
            soft_v = 48 if bar_idx < 8 else (54 if bar_idx < 16 else 60)
            _snare_flam(snare_notes, b0, main_v)
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 1.0,
                    duration_beats=0.16,
                    velocity=main_v - 6,
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 1.5,
                    duration_beats=0.14,
                    velocity=soft_v - 4,
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 1.75,
                    duration_beats=0.14,
                    velocity=soft_v,
                )
            )
            _snare_drag(snare_notes, b0 + 2.0, main_v + 2)
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 3.0,
                    duration_beats=0.16,
                    velocity=main_v - 6,
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 3.5,
                    duration_beats=0.14,
                    velocity=soft_v - 4,
                )
            )
            snare_notes.append(
                NoteEvent(
                    pitch="C#3",
                    start_beat=b0 + 3.75,
                    duration_beats=0.14,
                    velocity=soft_v,
                )
            )

        # 2) CONCERT / MARCHING BASS DRUM (Deep ceremonial pulse on 1 & 3; tacet in Bars 9-11)
        if 8 <= bar_idx <= 10:
            pass
        elif bar_idx == 11:
            bass_drum_notes.extend(
                [
                    NoteEvent(
                        pitch="C3", start_beat=b0, duration_beats=0.9, velocity=106
                    ),
                    NoteEvent(
                        pitch="C3",
                        start_beat=b0 + 2.0,
                        duration_beats=0.9,
                        velocity=112,
                    ),
                    NoteEvent(
                        pitch="C3",
                        start_beat=b0 + 3.0,
                        duration_beats=0.8,
                        velocity=118,
                    ),
                ]
            )
        elif bar_idx == 19:
            bass_drum_notes.extend(
                [
                    NoteEvent(
                        pitch="C3", start_beat=b0, duration_beats=0.9, velocity=118
                    ),
                    NoteEvent(
                        pitch="C3",
                        start_beat=b0 + 1.0,
                        duration_beats=0.9,
                        velocity=122,
                    ),
                    NoteEvent(
                        pitch="C3",
                        start_beat=b0 + 2.0,
                        duration_beats=4.0,
                        velocity=127,
                    ),  # Monumental final Bass Drum boom!
                ]
            )
        else:
            bass_drum_notes.append(
                NoteEvent(
                    pitch="C3", start_beat=b0, duration_beats=0.9, velocity=bd_vel
                )
            )
            bass_drum_notes.append(
                NoteEvent(
                    pitch="C3",
                    start_beat=b0 + 2.0,
                    duration_beats=0.9,
                    velocity=bd_vel - 4,
                )
            )

        # 3) PIATTI CRASH CYMBALS (Grand ceremonial arrivals & Finale beats!)
        if bar_idx in (0, 4, 12):
            cymbals_notes.append(
                NoteEvent(
                    pitch="G3",
                    start_beat=b0,
                    duration_beats=3.0,
                    velocity=100 if bar_idx < 12 else 118,
                )
            )
        elif bar_idx in (16, 17, 18):
            cymbals_notes.append(
                NoteEvent(pitch="G3", start_beat=b0, duration_beats=2.5, velocity=118)
            )
            if bar_idx == 18:
                cymbals_notes.append(
                    NoteEvent(
                        pitch="G3",
                        start_beat=b0 + 2.0,
                        duration_beats=2.0,
                        velocity=112,
                    )
                )
        elif bar_idx == 19:
            cymbals_notes.append(
                NoteEvent(
                    pitch="G3", start_beat=b0 + 2.0, duration_beats=5.5, velocity=126
                )
            )  # Grand Finale crash!

        # 4) TIMPANI (Grounded C-Major ceremonial punches: C3=48, G2=43, F2=41, D2=38)
        timp_map = {
            0: "C3",
            1: "F2",
            3: "G2",
            4: "C3",
            5: "F2",
            7: "G2",
            8: "G2",
            10: "C3",
            11: "G2",
            12: "C3",
            13: "F2",
            14: "C3",
            15: "G2",
            16: "C3",
            17: "F2",
            18: "C3",
            19: "G2",
        }
        if bar_idx in timp_map:
            t_pitch = note_to_midi(timp_map[bar_idx])
            t_vel = (
                96
                if bar_idx < 8
                else (88 if bar_idx < 11 else (112 if bar_idx < 16 else 120))
            )
            timpani_notes.append(
                NoteEvent(
                    pitch=t_pitch, start_beat=b0, duration_beats=1.1, velocity=t_vel
                )
            )
            if bar_idx in (11, 15):
                timpani_notes.append(
                    NoteEvent(
                        pitch=t_pitch,
                        start_beat=b0 + 2.0,
                        duration_beats=0.7,
                        velocity=t_vel + 6,
                    )
                )
                timpani_notes.append(
                    NoteEvent(
                        pitch=t_pitch,
                        start_beat=b0 + 3.0,
                        duration_beats=0.7,
                        velocity=t_vel + 10,
                    )
                )
                timpani_notes.append(
                    NoteEvent(
                        pitch=t_pitch,
                        start_beat=b0 + 3.5,
                        duration_beats=0.45,
                        velocity=t_vel + 12,
                    )
                )
        if bar_idx == 19:
            timpani_notes.append(
                NoteEvent(
                    pitch=note_to_midi("C3"),
                    start_beat=b0 + 2.0,
                    duration_beats=4.5,
                    velocity=126,
                )
            )

    # Expressive CC11 orchestral arc (proud opening -> noble B swell -> explosive C1/C2 climaxes!)
    orch_cc = (
        expression_swell(
            0.0, 32.0, start_val=104, peak_val=114, end_val=106, controller=11
        )
        + expression_swell(
            32.0, 48.0, start_val=88, peak_val=120, end_val=124, controller=11
        )
        + expression_swell(
            48.0, 64.0, start_val=116, peak_val=124, end_val=118, controller=11
        )
        + expression_swell(
            64.0, 88.0, start_val=122, peak_val=127, end_val=118, controller=11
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
    viola_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Violas Sustain.sfz"
    )
    celli_sfz = StudioBundle.load_sfz("sso", "*Strings - Performance/Celli Sustain.sfz")
    basses_sfz = StudioBundle.load_sfz(
        "sso", "*Strings - Performance/Basses Sustain.sfz"
    )

    piccolo_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Piccolo Solo Sustain (looped).sfz"
    )
    flutes_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Flutes Sustain (looped).sfz"
    )
    clarinets_sfz = StudioBundle.load_sfz(
        "sso", "*Woodwinds - Performance/Clarinets Sustain (looped).sfz"
    )

    trumpets_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Trumpets Sustain (looped).sfz"
    )
    horns_sfz = StudioBundle.load_sfz("sso", "*Brass - Performance/Horns Sustain.sfz")
    trombones_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Trombones Sustain (looped).sfz"
    )
    tuba_sfz = StudioBundle.load_sfz(
        "sso", "*Brass - Performance/Tuba Sustain (looped).sfz"
    )

    chorus_sfz = StudioBundle.load_sfz("sso", "*Chorus - Performance/Mixed Chorus.sfz")

    perc_sfz = StudioBundle.load_sfz("sso", "*Percussion/Bass Drum & Snare.sfz")
    cymbals_sfz = StudioBundle.load_sfz("sso", "*Percussion/Cymbals & Tamtam.sfz")
    timpani_sfz = StudioBundle.load_sfz("sso", "*Percussion/Timpani.sfz")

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
                    "gain": 0.86,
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
                    "gain": 0.84,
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
                    "gain": 0.88,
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
                "piccolo",
                instrument=piccolo_sfz,
                notes=piccolo_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.88,
                },
            ),
            RenderTask(
                "flutes",
                instrument=flutes_sfz,
                notes=flutes_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.86,
                },
            ),
            RenderTask(
                "clarinets",
                instrument=clarinets_sfz,
                notes=clarinets_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.84,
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
                    "gain": 0.96,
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
                    "gain": 0.94,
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
                    "gain": 0.92,
                },
            ),
            RenderTask(
                "tuba",
                instrument=tuba_sfz,
                notes=tuba_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "cc_events": orch_cc,
                    "gain": 0.94,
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
                "snare",
                instrument=perc_sfz,
                notes=snare_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.98,
                },
            ),
            RenderTask(
                "bass_drum",
                instrument=perc_sfz,
                notes=bass_drum_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.98,
                },
            ),
            RenderTask(
                "cymbals",
                instrument=cymbals_sfz,
                notes=cymbals_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_seconds": dur_sec,
                    "gain": 0.90,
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
    # 4. Grand Ceremonial Concert-Hall Military Symphony Mixing
    # -----------------------------------------------------------------------
    session.add_aux(
        "concert_hall",
        fx=FXChain().convolution_reverb(
            "concert_hall",
            mix=1.0,
            pre_delay_ms=20.0,
            hp_hz=320.0,
            lp_hz=6800.0,
        ),
        fader_db=-8.5,
    )

    session.add_bus(
        "strings",
        fx=FXChain()
        .highpass(42.0)
        .mono_below(160.0)
        .peak_eq(280.0, -2.5, q=1.0)
        .peak_eq(3400.0, +1.5, q=0.9)
        .high_shelf(8000.0, +1.5),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, -1.5), (32.0, +0.5), (48.0, +1.0), (64.0, +1.8)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "woodwinds",
        fx=FXChain()
        .highpass(180.0)
        .peak_eq(3200.0, +1.2, q=0.9)
        .high_shelf(8000.0, +1.5),
    )
    session.add_bus(
        "brass",
        fx=(
            FXChain()
            .highpass(55.0)
            .mono_below(160.0)
            .peak_eq(280.0, -2.5, q=1.0)
            .peak_eq(3000.0, +2.0, q=0.9)
            .high_shelf(7500.0, +1.4)
            .compressor(threshold_db=-14.0, ratio=2.4, attack_ms=18.0, release_ms=120.0)
        ),
        volume_automation=AutomationLane.from_pairs(
            [(0.0, +0.5), (32.0, -2.5), (44.0, +0.5), (48.0, +1.2), (64.0, +2.2)],
            curve="smooth",
        ),
    )
    session.add_bus(
        "percussion",
        fx=FXChain()
        .highpass(34.0)
        .mono_below(150.0)
        .compressor(threshold_db=-12.0, ratio=2.8, attack_ms=12.0, release_ms=95.0),
    )

    # Strings (1st Violins soaring melody in front; inner/low strings warm support behind)
    session.add_track(
        "violins_1",
        stems.pop("vln1"),
        trim_db=+5.0,
        pan=-0.26,
        bus="strings",
        sends={"concert_hall": -7.5},
    )
    session.add_track(
        "violins_2",
        stems.pop("vln2"),
        trim_db=-5.5,
        pan=-0.18,
        bus="strings",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "violas",
        stems.pop("viola"),
        trim_db=-6.0,
        pan=-0.04,
        bus="strings",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "celli",
        stems.pop("celli"),
        trim_db=-5.0,
        pan=0.18,
        bus="strings",
        sends={"concert_hall": -9.0},
    )
    session.add_track(
        "contrabasses",
        stems.pop("basses"),
        trim_db=-5.0,
        pan=0.14,
        bus="strings",
        sends={"concert_hall": -12.0},
    )

    # Woodwinds (Melody doubling clearly audible up front!)
    session.add_track(
        "piccolo",
        stems.pop("piccolo"),
        trim_db=+0.5,
        pan=-0.20,
        bus="woodwinds",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "flutes",
        stems.pop("flutes"),
        trim_db=+2.0,
        pan=-0.12,
        bus="woodwinds",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "clarinets",
        stems.pop("clarinets"),
        trim_db=+1.2,
        pan=0.14,
        bus="woodwinds",
        sends={"concert_hall": -8.5},
    )

    # Military Brass (Trumpets soaring lead in front; Horns/Trombones/Tuba warm foundation behind)
    session.add_track(
        "trumpets",
        stems.pop("trumpets"),
        trim_db=+5.5,
        pan=0.14,
        bus="brass",
        sends={"concert_hall": -8.0},
    )
    session.add_track(
        "french_horns",
        stems.pop("horns"),
        trim_db=-3.0,
        pan=-0.24,
        bus="brass",
        sends={"concert_hall": -8.5},
    )
    session.add_track(
        "trombones",
        stems.pop("trombones"),
        trim_db=-4.0,
        pan=0.26,
        bus="brass",
        sends={"concert_hall": -9.0},
    )
    session.add_track(
        "tuba",
        stems.pop("tuba"),
        trim_db=-4.5,
        pan=0.10,
        bus="brass",
        sends={"concert_hall": -11.5},
    )

    # Grand Mixed Chorus (Singing melody clearly without crowding the brass)
    session.add_track(
        "mixed_chorus",
        stems.pop("chorus"),
        trim_db=+9.0,
        pan=0.0,
        fx=FXChain().highpass(240.0).peak_eq(2800.0, +1.5, q=0.9).lowpass(7000.0),
        sends={"concert_hall": -6.5},
    )

    # Marching Percussion (Warm, gentle military rhythm sitting cleanly BEHIND the melody!)
    session.add_track(
        "marching_snare",
        stems.pop("snare"),
        trim_db=-4.2,
        pan=0.0,
        fx=FXChain().highpass(180.0).lowpass(7200.0).peak_eq(3600.0, -1.5, q=1.0),
        bus="percussion",
        sends={"concert_hall": -11.5},
    )
    session.add_track(
        "marching_bass_drum",
        stems.pop("bass_drum"),
        trim_db=-3.5,
        pan=0.0,
        fx=FXChain().highpass(34.0).peak_eq(70.0, +2.0, q=1.1).lowpass(1600.0),
        bus="percussion",
        sends={"concert_hall": -14.0},
    )
    session.add_track(
        "crash_cymbals",
        stems.pop("cymbals"),
        trim_db=-6.5,
        pan=0.16,
        fx=FXChain().highpass(450.0).high_shelf(6500.0, +1.2),
        bus="percussion",
        sends={"concert_hall": -9.0},
    )
    session.add_track(
        "timpani",
        stems.pop("timpani"),
        trim_db=-4.5,
        pan=-0.10,
        bus="percussion",
        sends={"concert_hall": -11.0},
    )

    del stems
    gc.collect()

    # Monumental ceremonial mastering (-12.5 LUFS, -1.0 dBTP)
    session.master_fx = FXChain().highpass(28.0).mono_below(140.0)
    bundle = session.render(OUT_DIR, target_lufs=-12.5, ceiling_dbtp=-1.0)

    print(f"Rendered: {bundle.mix_path} ({dur_sec:.1f}s)")


if __name__ == "__main__":
    main()
