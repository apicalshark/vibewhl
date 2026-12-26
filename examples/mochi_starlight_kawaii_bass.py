"""Mochi Starlight — Kawaii Future Bass in Eb Major -> F Major Climax (150 BPM, 84 bars).

Iteration 3 (Release-Ready Polish):
- Inverted & perfected brightness curve: silky Buildups (~1200-1500 Hz, harshness < -14 dB)
  exploding into sparkling, glassy Drops (~1600-2100 Hz) with wobble-synced white-noise fizz!
- True macro-dynamic arc (LRA 6-8 LU): Intro -14.5 -> Verse 1a -13.0 -> Verse 1b -11.5 ->
  Drop 1 -8.3 -> Breakdown -14.5 -> Drop 2 -7.8 LUFS.
- Lush stereo verses (phase_corr ~0.82-0.88) via ping-pong plucks, widened Rhodes/piano, panned percussion.
- Extended 8-bar Buildup 2 with fakeout break + unforgettable Lead hook.
- Glass-pluck sparkle counter-melody carries the verse/breakdown melody and answers the drop lead in its gaps.
- Massive Drop 2 escalation: Drop 2a Jersey Club bounce switch-up -> Drop 2b +2 semitone Key Lift (F Major)!
- Humanized warm Intro + lush crash/reverb-wash Outro dissolve.
"""

from __future__ import annotations

import gc
import json
import shutil
from functools import partial
from pathlib import Path

import numpy as np
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
)

import vibewhl as v
from vibewhl.assembly import RenderTask, render_tasks_parallel
from vibewhl.assets import get_starter_sfz
from vibewhl.core.analysis import analyze_audio
from vibewhl.core.automation import AutomationPoint
from vibewhl.fx.effects import automated_filter, future_bass_wobble, lomm
from vibewhl.fx.master import MasterLook
from vibewhl.fx.reverb import shimmer_reverb
from vibewhl.fx.routing import sidechain_duck
from vibewhl.instruments.drum_kit import render_drum_preset
from vibewhl.instruments.foley import render_foley
from vibewhl.instruments.sfz import clear_sfz_caches

VERSION = "v23"
BPM = 150.0
TOTAL_BEATS = 344.0  # 84 bars (336 beats) + 2 bars tail
OUT_DIR = Path("outputs/mochi_starlight")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def m(name: str) -> int:
    return v.note_to_midi(name)


def soft_polish_transient(buf: v.AudioBuffer, lp_hz: float = 15500.0) -> v.AudioBuffer:
    """Smooth harsh single-sample digital jumps on white-noise drum transients without losing snap."""
    board = Pedalboard([LowpassFilter(cutoff_frequency_hz=lp_hz)])
    y = board(buf.data, v.SAMPLE_RATE)
    ramp = min(32, y.shape[1])
    if ramp > 0:
        y[:, :ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)[np.newaxis, :]
    y = np.tanh(y * 1.05) / np.tanh(1.05)
    return v.AudioBuffer(y.astype(np.float32, copy=False))


def place_oneshot(
    canvas: np.ndarray,
    clip: v.AudioBuffer,
    beat: float,
    tl: v.Timeline,
    *,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Mix a stereo one-shot AudioBuffer into a (2, N) float32 canvas at `beat`."""
    start = round(tl.beats_to_seconds(beat) * v.SAMPLE_RATE)
    if start >= canvas.shape[1] or start < 0:
        return
    src = clip.data
    end = min(canvas.shape[1], start + src.shape[1])
    length = end - start
    if length <= 0:
        return
    ang = (pan + 1.0) * np.pi * 0.25
    gl = float(np.cos(ang) * np.sqrt(2.0) * gain)
    gr = float(np.sin(ang) * np.sqrt(2.0) * gain)
    canvas[0, start:end] += src[0, :length] * gl
    canvas[1, start:end] += src[1, :length] * gr


def pitch_shift_oneshot(clip: v.AudioBuffer, semitones: float) -> v.AudioBuffer:
    """Resample-based pitch shift for crisp percussion/foley pitch variations."""
    if abs(semitones) < 1e-4:
        return clip
    import soxr

    ratio = 2.0 ** (semitones / 12.0)
    in_sr = round(v.SAMPLE_RATE * ratio)
    shifted = soxr.resample(clip.data.T, in_sr, v.SAMPLE_RATE, quality="HQ").astype(
        np.float32
    )
    return v.AudioBuffer(np.ascontiguousarray(shifted.T, dtype=np.float32))


def stereo_ping_pong(
    buf: v.AudioBuffer,
    left_sec: float,
    right_sec: float,
    feedback: float = 0.24,
    wet: float = 0.20,
) -> v.AudioBuffer:
    """Clean, phase-safe stereo ping-pong delay for lush width in Verses and Hooks."""
    d_l = Pedalboard([Delay(delay_seconds=left_sec, feedback=feedback, mix=1.0)])
    d_r = Pedalboard([Delay(delay_seconds=right_sec, feedback=feedback, mix=1.0)])
    mono = 0.5 * (buf.data[0] + buf.data[1])
    wl = d_l(mono[np.newaxis, :], v.SAMPLE_RATE)[0]
    wr = d_r(mono[np.newaxis, :], v.SAMPLE_RATE)[0]
    out = np.vstack([buf.data[0] + wl * wet, buf.data[1] + wr * wet]).astype(np.float32)
    return v.AudioBuffer(out)


def apply_section_gain(
    buf: v.AudioBuffer, tl: v.Timeline, gains_by_beat: list[tuple[float, float]]
) -> v.AudioBuffer:
    """Apply smooth musical macro-dynamics envelope (beat, db) to a stem."""
    n = buf.num_samples
    pts_s = [round(tl.beats_to_seconds(b) * v.SAMPLE_RATE) for b, _ in gains_by_beat]
    pts_g = [10.0 ** (db / 20.0) for _, db in gains_by_beat]
    env = np.interp(np.arange(n, dtype=np.float64), pts_s, pts_g).astype(np.float32)
    return v.AudioBuffer((buf.data * env[np.newaxis, :]).astype(np.float32, copy=False))


# ---------------------------------------------------------------------------
# Harmonic Architecture (Eb Major -> F Major Final Climax!)
# ---------------------------------------------------------------------------
CHORD_CYCLE_A = [
    (0.0, 4.0, m("Ab1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (4.0, 2.0, m("G1"), [m("G3"), m("B3"), m("Eb4"), m("F4"), m("Bb4")]),
    (6.0, 2.0, m("C2"), [m("G3"), m("Bb3"), m("D4"), m("Eb4"), m("G4")]),
    (8.0, 2.0, m("F1"), [m("F3"), m("Ab3"), m("C4"), m("Eb4"), m("G4")]),
    (10.0, 2.0, m("Bb1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (12.0, 2.0, m("Eb2"), [m("G3"), m("Bb3"), m("D4"), m("F4"), m("Bb4")]),
    (14.0, 1.0, m("Bb1"), [m("Ab3"), m("Db4"), m("F4"), m("Ab4")]),
    (15.0, 1.0, m("Eb2"), [m("G3"), m("Db4"), m("F4"), m("Bb4")]),
]

CHORD_CYCLE_B = [
    (0.0, 3.0, m("Ab1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (3.0, 1.0, m("A1"), [m("A3"), m("C4"), m("Eb4"), m("Gb4"), m("A4")]),
    (4.0, 2.0, m("Bb1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (6.0, 2.0, m("B1"), [m("F3"), m("G3"), m("B3"), m("D4"), m("G4")]),
    (8.0, 2.0, m("C2"), [m("G3"), m("Bb3"), m("D4"), m("Eb4"), m("G4")]),
    (10.0, 2.0, m("F1"), [m("F3"), m("Ab3"), m("C4"), m("Eb4"), m("G4")]),
    # Mario Cadence! Cbmaj9 -> Dbmaj9 -> Ebmaj9
    (12.0, 1.5, m("B1"), [m("Gb3"), m("Bb3"), m("Db4"), m("Eb4"), m("Gb4")]),
    (13.5, 1.5, m("Db2"), [m("Ab3"), m("C4"), m("Eb4"), m("F4"), m("Ab4")]),
    (15.0, 1.0, m("Eb2"), [m("G3"), m("Bb3"), m("D4"), m("F4"), m("Bb4")]),
]

CHORD_BUILDUP_8 = [
    (0.0, 8.0, m("F1"), [m("F3"), m("Ab3"), m("C4"), m("Eb4"), m("G4")]),
    (8.0, 8.0, m("G1"), [m("G3"), m("Bb3"), m("D4"), m("F4"), m("A4")]),
    (16.0, 8.0, m("Ab1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (24.0, 6.0, m("Bb1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
]

CHORD_BREAKDOWN = [
    (0.0, 4.0, m("C2"), [m("G3"), m("Bb3"), m("D4"), m("Eb4"), m("G4")]),
    (4.0, 4.0, m("B1"), [m("G3"), m("B3"), m("D4"), m("F4"), m("G4")]),
    (8.0, 4.0, m("Bb1"), [m("Ab3"), m("Db4"), m("F4"), m("Ab4")]),
    (12.0, 4.0, m("Eb2"), [m("G3"), m("Db4"), m("F4"), m("Bb4")]),
    (16.0, 4.0, m("Ab1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (20.0, 4.0, m("A1"), [m("A3"), m("C4"), m("Eb4"), m("Gb4"), m("A4")]),
    (24.0, 4.0, m("Bb1"), [m("Ab3"), m("C4"), m("Eb4"), m("G4"), m("Bb4")]),
    (28.0, 4.0, m("Bb1"), [m("Ab3"), m("C4"), m("D4"), m("F4"), m("Ab4")]),
]


def build_song_chords() -> list[tuple[float, float, int, list[int], str]]:
    """84-bar architecture:
    Intro (0-32) | Verse 1a (32-64) | Verse 1b (64-96) | Buildup 1 (96-128) |
    Drop 1 (128-192) | Breakdown (192-224) | Buildup 2 (224-256, FULL 8 BARS!) |
    Drop 2a Jersey Bounce (256-288) | Drop 2b +2st F Major Climax (288-320) |
    Outro in F Major (320-336).
    """
    out: list[tuple[float, float, int, list[int], str]] = []

    def add_cycle(offset: float, cycle: list, section: str, transpose: int = 0) -> None:
        for sb, dur, bass, voicing in cycle:
            out.append(
                (
                    offset + sb,
                    dur,
                    bass + transpose,
                    [p + transpose for p in voicing],
                    section,
                )
            )

    add_cycle(0.0, CHORD_CYCLE_A, "intro")
    add_cycle(16.0, CHORD_CYCLE_A, "intro")
    add_cycle(32.0, CHORD_CYCLE_A, "verse1a")
    add_cycle(48.0, CHORD_CYCLE_B, "verse1a")
    add_cycle(64.0, CHORD_CYCLE_A, "verse1b")
    add_cycle(80.0, CHORD_CYCLE_B, "verse1b")
    add_cycle(96.0, CHORD_BUILDUP_8, "build1")
    add_cycle(128.0, CHORD_CYCLE_A, "drop1a")
    add_cycle(144.0, CHORD_CYCLE_B, "drop1a")
    add_cycle(160.0, CHORD_CYCLE_A, "drop1b")
    add_cycle(176.0, CHORD_CYCLE_B, "drop1b")
    add_cycle(192.0, CHORD_BREAKDOWN, "break")
    add_cycle(224.0, CHORD_BUILDUP_8, "build2")
    # Drop 2a: Jersey Club Future Bounce in Eb Major
    add_cycle(256.0, CHORD_CYCLE_A, "drop2a", transpose=0)
    add_cycle(272.0, CHORD_CYCLE_B, "drop2a", transpose=0)
    # Drop 2b: Euphoric +2 semitone Key Lift to F Major!
    add_cycle(288.0, CHORD_CYCLE_A, "drop2b", transpose=2)
    add_cycle(304.0, CHORD_CYCLE_B, "drop2b", transpose=2)
    # Outro resolves warmly in F Major (+2 semitones)
    out.append(
        (320.0, 4.0, m("Bb1"), [m("Bb3"), m("D4"), m("F4"), m("A4"), m("C5")], "outro")
    )
    out.append(
        (324.0, 4.0, m("C2"), [m("Bb3"), m("D4"), m("F4"), m("A4"), m("C5")], "outro")
    )
    out.append(
        (
            328.0,
            8.0,
            m("F2"),
            [m("F3"), m("A3"), m("C4"), m("E4"), m("G4"), m("C5")],
            "outro",
        )
    )
    return out


# ---------------------------------------------------------------------------
# Melodic Motifs (Humanized Intro/Outro + Unforgettable Anthem Hook!)
# ---------------------------------------------------------------------------
def build_music_box_notes() -> list[v.NoteEvent]:
    rng = np.random.default_rng(42)
    notes: list[v.NoteEvent] = []
    motif_16 = [
        ("G5", 0.0, 0.75, 82),
        ("Bb5", 0.75, 0.75, 86),
        ("C6", 1.5, 1.0, 90),
        ("Bb5", 2.5, 0.5, 78),
        ("G5", 3.0, 1.0, 80),
        ("F5", 4.0, 0.75, 78),
        ("G5", 4.75, 0.75, 84),
        ("Bb5", 5.5, 0.5, 88),
        ("D6", 6.0, 1.0, 92),
        ("C6", 7.0, 1.0, 84),
        ("Bb5", 8.0, 0.5, 82),
        ("Ab5", 8.5, 0.5, 78),
        ("G5", 9.0, 1.0, 82),
        ("F5", 10.0, 0.75, 80),
        ("G5", 10.75, 0.75, 84),
        ("Ab5", 11.5, 0.5, 86),
        ("G5", 12.0, 1.5, 88),
        ("F5", 13.5, 0.5, 76),
        ("Eb5", 14.0, 1.5, 82),
    ]
    # Also layer sparkling music-box counter-melody on Drop 1b (160, 176) & Drop 2b (+2st F Major, 288, 304)!
    for offset, vel_scale, tr in [
        (0.0, 0.85, 0),
        (16.0, 0.94, 0),
        (160.0, 0.92, 0),
        (176.0, 0.96, 0),
        (192.0, 0.85, 0),
        (208.0, 0.92, 0),
        (288.0, 0.96, 2),
        (304.0, 1.00, 2),
    ]:
        for nm, sb, dur, vel in motif_16:
            jitter = float(rng.uniform(-0.018, 0.018))
            v_jit = int(rng.integers(-4, 5))
            notes.append(
                v.NoteEvent(
                    pitch=m(nm) + tr,
                    start_beat=max(0.0, offset + sb + jitter),
                    duration_beats=dur,
                    velocity=max(40, min(120, int(vel * vel_scale) + v_jit)),
                )
            )
    # Outro in F Major (+2 semitones) with gentle ritardando feel
    outro_mel = [
        ("A5", 320.0, 0.75, 78),
        ("C6", 320.75, 0.75, 82),
        ("D6", 321.5, 1.5, 84),
        ("C6", 323.0, 1.0, 76),
        ("Bb5", 324.0, 0.75, 78),
        ("A5", 324.75, 0.75, 80),
        ("G5", 325.5, 1.5, 76),
        ("A5", 327.0, 1.0, 74),
        ("F5", 328.0, 2.0, 78),
        ("C6", 330.0, 1.5, 72),
        ("A5", 331.5, 1.5, 68),
        ("F6", 333.0, 3.0, 70),
    ]
    for nm, sb, dur, vel in outro_mel:
        notes.append(
            v.NoteEvent(pitch=m(nm), start_beat=sb, duration_beats=dur, velocity=vel)
        )
    return notes


def build_verse_pluck_notes(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> list[v.NoteEvent]:
    """Playful syncopated Kawaii pluck counter-melody in Verse 1a (sparse) & Verse 1b (full)."""
    notes: list[v.NoteEvent] = []
    for sb, dur, _bass, voicing, sec in song_chords:
        if sec == "verse1a":
            pat = [(1.5, 0.25, -1), (3.0, 0.25, -2)]
            vel = 74
        elif sec == "verse1b":
            pat = [
                (0.5, 0.25, -1),
                (1.0, 0.25, -2),
                (1.75, 0.25, -1),
                (2.5, 0.25, -3),
                (3.0, 0.25, -2),
                (3.5, 0.25, -1),
            ]
            vel = 94
        else:
            continue
        for offset, pdur, idx in pat:
            if offset < dur - 0.1:
                p = voicing[idx] + 12
                notes.append(
                    v.NoteEvent(
                        pitch=p,
                        start_beat=sb + offset,
                        duration_beats=pdur,
                        velocity=vel,
                    )
                )
    return notes


def build_drop_lead_notes() -> list[v.NoteEvent]:
    """Super-sticky, instantly singable Kawaii Future Bass Anthem Hook!
    Features the signature 3-note starlight leap (G5-Bb5-Eb6!) with call-and-response breathing gaps.
    """
    notes: list[v.NoteEvent] = []

    # Hook A (16 beats): Earworm syncopated motif with crisp breathing gaps at 2.5-4.0 and 13.0-16.0
    hook_a = [
        # Signature Starlight Hook!
        ("G5", 0.0, 0.35, 114),
        ("Bb5", 0.5, 0.35, 118),
        ("Eb6", 1.0, 0.70, 124),
        ("F6", 1.75, 0.22, 118),
        ("Eb6", 2.0, 0.45, 116),
        # Bar 1: Bouncy turn into Cm9
        ("B5", 4.0, 0.35, 114),
        ("D6", 4.5, 0.35, 118),
        ("F6", 5.0, 0.65, 122),
        ("Eb6", 5.75, 0.22, 114),
        ("D6", 6.0, 0.70, 118),
        ("C6", 7.0, 0.45, 112),
        # Bar 2: Playful cascade on Fm9 -> Bb13sus4
        ("G5", 8.0, 0.35, 112),
        ("Ab5", 8.5, 0.35, 114),
        ("C6", 9.0, 0.65, 120),
        ("Bb5", 9.75, 0.22, 110),
        ("Ab5", 10.0, 0.35, 114),
        ("Bb5", 10.5, 0.35, 118),
        ("Eb6", 11.0, 0.75, 124),
        # Bar 3: Clean landing with a wide-open breathing gap at 13.25..16.0!
        ("D6", 12.0, 0.55, 118),
        ("Bb5", 12.75, 0.45, 112),
    ]

    # Hook B (16 beats): Soaring anthem answer + euphoric Mario Cadence lift!
    hook_b = [
        ("G5", 0.0, 0.35, 114),
        ("Bb5", 0.5, 0.35, 118),
        ("Eb6", 1.0, 0.60, 124),
        ("F6", 1.75, 0.22, 120),
        ("G6", 2.0, 0.75, 126),
        ("F6", 2.85, 0.20, 116),
        ("Eb6", 3.1, 0.55, 118),
        # Bar 1
        ("D6", 4.0, 0.60, 118),
        ("C6", 4.75, 0.22, 112),
        ("Bb5", 5.0, 0.65, 114),
        ("B5", 6.0, 0.35, 116),
        ("D6", 6.5, 0.35, 120),
        ("G6", 7.0, 0.75, 126),
        # Bar 2
        ("Eb6", 8.0, 0.60, 120),
        ("D6", 8.75, 0.22, 112),
        ("C6", 9.0, 0.65, 116),
        ("Ab5", 10.0, 0.35, 114),
        ("C6", 10.5, 0.35, 118),
        ("Eb6", 11.0, 0.70, 122),
        # Bar 3: Mario Cadence!
        ("Db6", 12.0, 0.65, 120),
        ("Eb6", 12.75, 0.65, 122),
        ("F6", 13.5, 0.65, 124),
        ("Ab6", 14.25, 0.65, 126),
        ("G6", 15.0, 0.85, 127),
    ]

    # Drop 1 (Eb Major)
    for offset, hook in [
        (128.0, hook_a),
        (144.0, hook_b),
        (160.0, hook_a),
        (176.0, hook_b),
    ]:
        for nm, sb, dur, vel in hook:
            notes.append(
                v.NoteEvent(
                    pitch=m(nm),
                    start_beat=offset + sb,
                    duration_beats=dur,
                    velocity=vel,
                )
            )

    # Drop 2a (Beats 256-288, Eb Major Jersey Bounce — tighter staccato articulation!)
    for offset, hook in [(256.0, hook_a), (272.0, hook_b)]:
        for nm, sb, dur, vel in hook:
            notes.append(
                v.NoteEvent(
                    pitch=m(nm),
                    start_beat=offset + sb,
                    duration_beats=dur * 0.88,
                    velocity=vel,
                )
            )

    # Fresh melodic turnaround flourish for the second half of Drop 2b (F Major climax!)
    hook_b_climax = list(hook_b[:-5]) + [
        ("Db6", 12.0, 0.45, 120),
        ("Eb6", 12.5, 0.45, 122),
        ("F6", 13.0, 0.45, 124),
        ("G6", 13.5, 0.45, 125),
        ("Ab6", 14.0, 0.50, 126),
        ("Bb6", 14.55, 0.45, 127),
        ("G6", 15.05, 0.90, 127),
    ]

    # Drop 2b (Beats 288-320, +2 SEMITONE KEY LIFT TO F MAJOR + Sparkle Climax!)
    for offset, hook in [(288.0, hook_a), (304.0, hook_b_climax)]:
        for nm, sb, dur, vel in hook:
            p = m(nm) + 2
            notes.append(
                v.NoteEvent(
                    pitch=p,
                    start_beat=offset + sb,
                    duration_beats=dur,
                    velocity=min(127, vel + 3),
                )
            )

    return notes


def build_sparkle_counter_notes() -> list[v.NoteEvent]:
    """Glass-pluck sparkle counter-melody filling the former vocal-chop gaps.

    Carries the verse/breakdown melody and answers the drop lead inside its
    breathing gaps with short crystal stabs -- the classic Kawaii Future
    Bass pluck-hook role, re-timbered from vocal chops to glass pluck.
    """
    notes: list[v.NoteEvent] = []
    rng = np.random.default_rng(217)

    def add_phrase(
        base_beat: float,
        items: list[tuple[str, float, float, int]],
        transpose: int = 0,
        vel_scale: float = 1.0,
    ) -> None:
        for nm, sb, dur, vel in items:
            jitter = float(rng.uniform(-0.012, 0.012))
            v_jit = int(rng.integers(-4, 5))
            notes.append(
                v.NoteEvent(
                    pitch=m(nm) + transpose,
                    start_beat=max(0.0, base_beat + sb + jitter),
                    duration_beats=dur,
                    velocity=max(40, min(127, int(vel * vel_scale) + v_jit)),
                )
            )

    # Subtle intro echoes
    add_phrase(
        12.0,
        [("Bb5", 0.0, 0.45, 72), ("G5", 0.75, 0.45, 68), ("Eb5", 1.5, 0.65, 64)],
        vel_scale=0.75,
    )
    add_phrase(
        28.0,
        [("C6", 0.0, 0.45, 76), ("Bb5", 0.75, 0.45, 72), ("G5", 1.5, 0.65, 70)],
        vel_scale=0.75,
    )

    # Verse sparkle melody (sparse in Verse 1a, full sparkle in Verse 1b)
    verse_16 = [
        ("G5", 0.0, 0.35, 96),
        ("Bb5", 0.5, 0.35, 100),
        ("C6", 1.0, 0.55, 104),
        ("Bb5", 2.0, 0.35, 94),
        ("G5", 2.5, 0.35, 92),
        ("F5", 4.0, 0.35, 94),
        ("G5", 4.5, 0.35, 98),
        ("D6", 6.0, 0.55, 104),
        ("C6", 6.75, 0.45, 98),
        ("Ab5", 8.0, 0.35, 96),
        ("G5", 8.5, 0.35, 94),
        ("F5", 9.0, 0.45, 96),
        ("Bb5", 10.5, 0.45, 102),
        ("C6", 11.25, 0.35, 104),
        ("Eb6", 12.0, 0.60, 108),
        ("D6", 13.0, 0.35, 98),
        ("Bb5", 13.5, 0.35, 96),
        ("G5", 14.25, 0.42, 98),
        ("Bb5", 15.0, 0.45, 102),
    ]
    for off, scale in [(32.0, 0.80), (48.0, 0.84), (64.0, 0.96), (80.0, 1.0)]:
        add_phrase(off, verse_16, vel_scale=scale)

    # Pre-drop golden fakeout sparkle runs
    add_phrase(
        126.0,
        [
            ("Bb5", 0.0, 0.30, 120),
            ("C6", 0.42, 0.30, 122),
            ("Eb6", 0.85, 0.40, 125),
            ("G6", 1.38, 0.42, 127),
        ],
    )
    add_phrase(
        254.0,
        [
            ("C6", 0.0, 0.30, 122),
            ("Eb6", 0.42, 0.30, 124),
            ("F6", 0.85, 0.36, 126),
            ("Bb6", 1.35, 0.45, 127),
        ],
    )

    # Drop call-and-response crystal stabs inside the lead's breathing gaps
    drop_stab_a = [
        ("Bb5", 2.75, 0.30, 114),
        ("C6", 3.15, 0.30, 116),
        ("Eb6", 3.55, 0.32, 118),
        ("C6", 13.35, 0.30, 118),
        ("Eb6", 13.85, 0.30, 120),
        ("F6", 14.35, 0.30, 124),
        ("G6", 14.85, 0.35, 126),
        ("Eb6", 15.40, 0.38, 122),
    ]
    drop_stab_b = [
        ("C6", 3.65, 0.28, 114),
        ("Bb5", 7.65, 0.28, 116),
        ("Eb6", 11.65, 0.28, 118),
    ]
    for off, stab in [
        (128.0, drop_stab_a),
        (144.0, drop_stab_b),
        (160.0, drop_stab_a),
        (176.0, drop_stab_b),
    ]:
        add_phrase(off, stab, vel_scale=0.92)
    add_phrase(256.0, drop_stab_a, vel_scale=0.95)
    add_phrase(272.0, drop_stab_b, vel_scale=0.95)
    add_phrase(288.0, drop_stab_a, transpose=2, vel_scale=1.0)
    add_phrase(304.0, drop_stab_b, transpose=2, vel_scale=1.0)

    # Breakdown intimate sparkle echoes
    break_phrase = [
        ("G5", 2.0, 0.75, 82),
        ("Bb5", 3.0, 0.65, 84),
        ("G5", 6.0, 0.85, 82),
        ("F5", 7.25, 0.55, 78),
        ("Ab5", 10.0, 0.75, 84),
        ("Bb5", 11.0, 0.75, 86),
        ("Bb5", 14.0, 0.95, 82),
        ("C6", 18.0, 0.75, 88),
        ("Bb5", 19.0, 0.65, 84),
        ("Eb6", 22.0, 0.85, 90),
        ("C6", 23.0, 0.65, 84),
        ("Bb5", 26.0, 1.10, 86),
        ("G5", 28.0, 1.30, 82),
    ]
    add_phrase(192.0, break_phrase, vel_scale=0.85)
    return notes


def build_chiptune_arp_notes(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> list[v.NoteEvent]:
    notes: list[v.NoteEvent] = []
    active_sections = {
        "verse1b",
        "build1",
        "drop1a",
        "drop1b",
        "build2",
        "drop2a",
        "drop2b",
    }
    for sb, dur, _bass, voicing, sec in song_chords:
        if sec not in active_sections:
            continue
        arp_pitches = [p + 12 for p in voicing]
        if sec in {"drop2a", "drop2b"}:
            arp_pitches.append(voicing[0] + 24)
        step = 0.25
        n_steps = round(dur / step)
        base_vel = (
            96 if sec.startswith("drop") else (62 if sec.startswith("build") else 70)
        )
        for i in range(n_steps):
            if sec == "verse1b" and (i % 4 == 3):
                continue
            p = arp_pitches[i % len(arp_pitches)]
            vel = base_vel + (10 if i % 4 == 0 else -6)
            notes.append(
                v.NoteEvent(
                    pitch=p,
                    start_beat=sb + i * step,
                    duration_beats=step * 0.70,
                    velocity=vel,
                )
            )
    return notes


def build_piano_notes(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> list[v.NoteEvent]:
    notes: list[v.NoteEvent] = []
    run = ["Eb4", "G4", "Bb4", "D5", "F5", "G5", "Bb5", "Eb6"]
    for i, nm in enumerate(run):
        notes.append(
            v.NoteEvent(
                pitch=m(nm),
                start_beat=28.0 + i * 0.5,
                duration_beats=0.65,
                velocity=74 + i * 3,
            )
        )

    for sb, dur, _bass, voicing, sec in song_chords:
        if sec in {"verse1a", "verse1b"}:
            hits = (
                [0.0, 1.5, 3.0]
                if dur >= 3.5
                else ([0.0, 1.25] if dur >= 1.9 else [0.0])
            )
            for hi, h in enumerate(hits):
                if h >= dur:
                    continue
                hdur = min(0.70, dur - h)
                vel = 80 if hi == 0 else 72
                for idx, p in enumerate(voicing):
                    notes.append(
                        v.NoteEvent(
                            pitch=p,
                            start_beat=sb + h + idx * 0.015,
                            duration_beats=hdur,
                            velocity=vel,
                        )
                    )
        elif sec == "break":
            for idx, p in enumerate(voicing):
                notes.append(
                    v.NoteEvent(
                        pitch=p,
                        start_beat=sb + idx * 0.04,
                        duration_beats=dur * 0.94,
                        velocity=72 + idx * 2,
                    )
                )
            notes.append(
                v.NoteEvent(
                    pitch=voicing[-1] + 12,
                    start_beat=sb + 2.0,
                    duration_beats=1.8,
                    velocity=70,
                )
            )
        elif sec == "drop2a":
            # Jersey Club bounce staccato piano stabs!
            for h in (0.0, 1.0, 2.0, 2.66, 3.33):
                if h < dur:
                    for p in voicing:
                        notes.append(
                            v.NoteEvent(
                                pitch=p + 12,
                                start_beat=sb + h,
                                duration_beats=0.28,
                                velocity=102,
                            )
                        )
        elif sec == "drop2b":
            for h in (0.0, 1.5):
                if h < dur:
                    for p in voicing:
                        notes.append(
                            v.NoteEvent(
                                pitch=p + 12,
                                start_beat=sb + h,
                                duration_beats=0.40,
                                velocity=104,
                            )
                        )
    return notes


def build_rhodes_notes(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> list[v.NoteEvent]:
    rng = np.random.default_rng(7)
    notes: list[v.NoteEvent] = []
    for sb, dur, _bass, voicing, sec in song_chords:
        if sec in {"intro", "verse1a", "verse1b", "break", "outro"}:
            vel = 74 if sec in {"intro", "break", "outro"} else 72
            for idx, p in enumerate(voicing):
                jitter = (
                    float(rng.uniform(-0.012, 0.012))
                    if sec in {"intro", "break", "outro"}
                    else 0.0
                )
                v_jit = int(rng.integers(-3, 4))
                notes.append(
                    v.NoteEvent(
                        pitch=p,
                        start_beat=max(0.0, sb + idx * 0.028 + jitter),
                        duration_beats=dur * 0.96,
                        velocity=vel + v_jit,
                    )
                )
    return notes


def build_supersaw_and_wobble(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> tuple[
    list[v.NoteEvent], list[tuple[float, float, float, str, float, float, float]]
]:
    """Lush, bright, open Kawaii Supersaw chords + glossy Future Bass LFO wobble."""
    notes: list[v.NoteEvent] = []
    wobble_segs: list[tuple[float, float, float, str, float, float, float]] = []

    for sb, dur, _bass, voicing, sec in song_chords:
        if sec in {"build1", "build2"}:
            for p in voicing:
                notes.append(
                    v.NoteEvent(
                        pitch=p, start_beat=sb, duration_beats=dur * 0.97, velocity=84
                    )
                )
                notes.append(
                    v.NoteEvent(
                        pitch=p + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.97,
                        velocity=70,
                    )
                )
        elif sec.startswith("drop"):
            for p in voicing:
                notes.append(
                    v.NoteEvent(
                        pitch=p, start_beat=sb, duration_beats=dur * 0.98, velocity=108
                    )
                )
            # Sparkling upper-octave voicing doubles for glassy top-end air!
            for p in voicing[-3:]:
                notes.append(
                    v.NoteEvent(
                        pitch=p + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.98,
                        velocity=94,
                    )
                )

    # Drop 1 (128-192): Glossy, bright Kawaii Future Bass wobble (never closes below 1900 Hz!)
    for base in (128.0, 144.0, 160.0, 176.0):
        wobble_segs.extend(
            [
                (base + 0.0, base + 2.0, 1.5, "saw_down", 2100.0, 18500.0, 0.34),
                (base + 2.0, base + 3.0, 0.5, "saw_down", 1900.0, 18000.0, 0.50),
                (base + 3.0, base + 4.0, 1.0 / 3.0, "sine", 2100.0, 17500.0, 0.44),
                (base + 4.0, base + 5.5, 1.5, "saw_down", 2200.0, 18800.0, 0.30),
                (base + 5.5, base + 6.5, 0.5, "tri", 1950.0, 18000.0, 0.48),
                (base + 6.5, base + 8.0, 0.75, "saw_down", 2100.0, 18500.0, 0.42),
                (base + 8.0, base + 9.5, 0.75, "saw_down", 2000.0, 18500.0, 0.46),
                (base + 9.5, base + 11.0, 0.75, "saw_down", 2000.0, 18800.0, 0.46),
                (base + 11.0, base + 12.0, 0.5, "saw_up", 1950.0, 18800.0, 0.48),
                (base + 12.0, base + 14.0, 2.0, "saw_down", 2600.0, 19000.0, 0.24),
                (
                    base + 14.0,
                    base + 16.0,
                    1.0 / 3.0,
                    "saw_down",
                    2100.0,
                    18500.0,
                    0.48,
                ),
            ]
        )

    # Drop 2a (256-288): Jersey Club / Future Bounce bouncy rhythmic chop wobble!
    for base in (256.0, 272.0):
        for bar_off in (0.0, 4.0, 8.0, 12.0):
            b = base + bar_off
            wobble_segs.extend(
                [
                    (b + 0.0, b + 1.0, 1.0, "saw_down", 2200.0, 18800.0, 0.46),
                    (b + 1.0, b + 2.0, 1.0, "saw_down", 2200.0, 18800.0, 0.46),
                    (b + 2.0, b + 2.66, 0.66, "saw_down", 2100.0, 19000.0, 0.52),
                    (b + 2.66, b + 3.33, 0.67, "saw_down", 2100.0, 19000.0, 0.52),
                    (b + 3.33, b + 4.0, 0.67, "saw_down", 2100.0, 19000.0, 0.52),
                ]
            )

    # Drop 2b (288-320): F Major Key-Lift Anthemic Wide-Open Climax!
    for base in (288.0, 304.0):
        wobble_segs.extend(
            [
                (base + 0.0, base + 1.5, 0.75, "saw_down", 2300.0, 19200.0, 0.40),
                (base + 1.5, base + 2.5, 0.5, "saw_down", 2100.0, 19000.0, 0.48),
                (base + 2.5, base + 4.0, 0.25, "sine", 2400.0, 18800.0, 0.42),
                (base + 4.0, base + 6.0, 2.0, "saw_down", 2600.0, 19200.0, 0.24),
                (base + 6.0, base + 8.0, 1.0 / 3.0, "saw_down", 2200.0, 19000.0, 0.46),
                (base + 8.0, base + 10.0, 1.0, "saw_down", 2300.0, 19000.0, 0.38),
                (base + 10.0, base + 12.0, 0.5, "tri", 2400.0, 19200.0, 0.46),
                (base + 12.0, base + 15.0, 1.5, "saw_down", 2800.0, 19500.0, 0.22),
                (base + 15.0, base + 16.0, 0.25, "saw_down", 2400.0, 19500.0, 0.48),
            ]
        )

    return notes, wobble_segs


def build_bass_notes(
    song_chords: list[tuple[float, float, int, list[int], str]],
) -> tuple[list[v.NoteEvent], list[v.NoteEvent]]:
    sub_notes: list[v.NoteEvent] = []
    mid_notes: list[v.NoteEvent] = []

    for sb, dur, bass, _voicing, sec in song_chords:
        if sec == "verse1b":
            sub_notes.append(
                v.NoteEvent(
                    pitch=bass,
                    start_beat=sb,
                    duration_beats=min(1.8, dur * 0.9),
                    velocity=86,
                )
            )
            if dur >= 3.0:
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb + 2.5,
                        duration_beats=0.5,
                        velocity=76,
                    )
                )
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass, start_beat=sb + 3.0, duration_beats=0.9, velocity=82
                    )
                )
        elif sec == "drop2a":
            # Jersey Club bounce sub pattern!
            if dur >= 3.5:
                for kb, kdur in [
                    (0.0, 0.85),
                    (1.0, 0.85),
                    (2.0, 0.58),
                    (2.66, 0.58),
                    (3.33, 0.60),
                ]:
                    sub_notes.append(
                        v.NoteEvent(
                            pitch=bass,
                            start_beat=sb + kb,
                            duration_beats=kdur,
                            velocity=110,
                        )
                    )
                mid_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.95,
                        velocity=94,
                    )
                )
            else:
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass,
                        start_beat=sb,
                        duration_beats=dur * 0.92,
                        velocity=108,
                    )
                )
                mid_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.92,
                        velocity=92,
                    )
                )
        elif sec.startswith("drop"):
            if dur >= 3.5:
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass, start_beat=sb, duration_beats=1.4, velocity=112
                    )
                )
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass,
                        start_beat=sb + 1.5,
                        duration_beats=1.0,
                        velocity=106,
                    )
                )
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb + 2.5,
                        duration_beats=0.45,
                        velocity=98,
                    )
                )
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass,
                        start_beat=sb + 3.0,
                        duration_beats=0.95,
                        velocity=110,
                    )
                )
                mid_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.95,
                        velocity=94,
                    )
                )
            elif dur >= 1.9:
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass,
                        start_beat=sb,
                        duration_beats=dur * 0.95,
                        velocity=110,
                    )
                )
                mid_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.95,
                        velocity=92,
                    )
                )
            else:
                sub_notes.append(
                    v.NoteEvent(
                        pitch=bass,
                        start_beat=sb,
                        duration_beats=dur * 0.92,
                        velocity=108,
                    )
                )
                mid_notes.append(
                    v.NoteEvent(
                        pitch=bass + 12,
                        start_beat=sb,
                        duration_beats=dur * 0.92,
                        velocity=90,
                    )
                )
    return sub_notes, mid_notes


# ---------------------------------------------------------------------------
# Drum & Foley Arrangement
# ---------------------------------------------------------------------------
def render_drums_and_foley(
    tl: v.Timeline, total_samples: int
) -> dict[str, v.AudioBuffer]:
    kick_c = np.zeros((2, total_samples), dtype=np.float32)
    snare_c = np.zeros((2, total_samples), dtype=np.float32)
    build_snare_c = np.zeros((2, total_samples), dtype=np.float32)
    hat_c = np.zeros((2, total_samples), dtype=np.float32)
    foley_c = np.zeros((2, total_samples), dtype=np.float32)
    sc_key = np.zeros((2, total_samples), dtype=np.float32)

    # Pre-render & transient-polish crisp drum one-shots
    kick_main = soft_polish_transient(
        render_drum_preset("b-kick-punchy"), lp_hz=12500.0
    )
    kick_soft = soft_polish_transient(render_drum_preset("b-kick-house"), lp_hz=10500.0)
    snare_crack = soft_polish_transient(
        render_drum_preset("b-snare-crack"), lp_hz=13500.0
    )
    snare_trap = soft_polish_transient(
        render_drum_preset("b-snare-trap"), lp_hz=11000.0
    )
    clap_wide = soft_polish_transient(render_drum_preset("b-clap-wide"), lp_hz=14500.0)
    hat_crisp = soft_polish_transient(render_drum_preset("b-hat-crisp"), lp_hz=16000.0)
    hat_tight = soft_polish_transient(render_drum_preset("b-hat-tight"), lp_hz=15000.0)
    openhat = soft_polish_transient(render_drum_preset("b-openhat"), lp_hz=16000.0)
    crash = soft_polish_transient(render_drum_preset("b-crash"), lp_hz=16000.0)
    rim = soft_polish_transient(render_drum_preset("b-perc-rim"), lp_hz=13500.0)
    tom = soft_polish_transient(render_drum_preset("b-perc-tom"), lp_hz=8500.0)
    shaker = soft_polish_transient(render_drum_preset("b-shaker"), lp_hz=15500.0)

    # Pre-render kawaii foley & transition FX
    f_water_hi = render_foley(
        "water_drop", f_start=620.0, f_end=2150.0, duration_seconds=0.20
    )
    f_water_lo = render_foley(
        "water_drop", f_start=460.0, f_end=1550.0, duration_seconds=0.22
    )
    f_squeak = render_foley("bed_squeak", base_hz=1520.0, duration_seconds=0.24)
    f_pop = render_foley("cartoon_pop")
    f_sparkle_eb = render_foley(
        "sparkle_chime", root_midi=m("Eb6"), duration_seconds=0.90
    )
    f_sparkle_f = render_foley(
        "sparkle_chime", root_midi=m("F6"), duration_seconds=0.95
    )
    f_sparkle_ab = render_foley(
        "sparkle_chime", root_midi=m("Ab5"), duration_seconds=0.85
    )
    f_quiz = render_foley("quiz_correct")
    f_rev_suck = render_foley("reverse_suck", duration_seconds=0.70, root_midi=m("Eb4"))
    f_rev_suck_f = render_foley(
        "reverse_suck", duration_seconds=0.85, root_midi=m("F4")
    )
    f_riser_8 = render_foley(
        "white_noise_riser", duration_seconds=tl.beats_to_seconds(28.0)
    )
    f_pitch_up = render_foley(
        "pitch_up_sweep", duration_seconds=tl.beats_to_seconds(8.0)
    )
    f_down = render_foley("white_noise_downlifter", duration_seconds=2.6)
    f_vinyl = v.SFX().render(
        "vinyl_crackle", duration_seconds=tl.beats_to_seconds(36.0)
    )

    def hit_kick(b: float, gain: float = 1.0, soft: bool = False) -> None:
        buf = kick_soft if soft else kick_main
        place_oneshot(kick_c, buf, b, tl, gain=gain)
        place_oneshot(sc_key, buf, b, tl, gain=gain)

    def hit_snare(b: float, gain: float = 1.0, big: bool = True) -> None:
        if big:
            place_oneshot(snare_c, snare_crack, b, tl, gain=gain * 0.98)
            place_oneshot(snare_c, clap_wide, b + 0.008, tl, gain=gain * 0.90)
            place_oneshot(sc_key, snare_crack, b, tl, gain=gain * 0.85)
        else:
            place_oneshot(snare_c, snare_trap, b, tl, gain=gain * 0.45)
            place_oneshot(snare_c, rim, b, tl, gain=gain * 0.44, pan=0.25)

    # --- Intro Foley (Bars 0-8) — warm & organic ---
    place_oneshot(foley_c, f_vinyl, 0.0, tl, gain=0.11)
    place_oneshot(foley_c, f_sparkle_eb, 0.0, tl, gain=0.20, pan=-0.30)
    place_oneshot(foley_c, f_water_hi, 7.5, tl, gain=0.22, pan=0.42)
    place_oneshot(foley_c, f_water_lo, 15.5, tl, gain=0.22, pan=-0.42)
    place_oneshot(foley_c, f_sparkle_ab, 16.0, tl, gain=0.18, pan=0.30)
    place_oneshot(foley_c, f_rev_suck, 30.2, tl, gain=0.32)
    place_oneshot(snare_c, rim, 31.0, tl, gain=0.42, pan=-0.35)
    place_oneshot(snare_c, rim, 31.5, tl, gain=0.52, pan=0.35)

    # --- Verse 1 (Bars 8-24, Beats 32-96) — Wide stereo percussion + escalating brightness! ---
    for bar in range(8, 24):
        b0 = bar * 4.0
        half2 = bar >= 16
        prog_v = (bar - 8) / 16.0
        hit_kick(b0 + 0.0, gain=0.66 if half2 else 0.48, soft=not half2)
        if bar % 2 == 0:
            hit_kick(b0 + 1.5, gain=0.48 if half2 else 0.34, soft=True)
        else:
            hit_kick(b0 + 3.5, gain=0.44, soft=True)
        hit_snare(b0 + 2.0, gain=0.64 if half2 else 0.46, big=half2)

        # Wide stereo hi-hats & escalating crispness across Verse 1b
        for step in range(8):
            hb = b0 + step * 0.5 + (0.04 if step % 2 == 1 else 0.0)
            vel_g = (0.26 + 0.14 * prog_v) if step % 2 == 0 else (0.14 + 0.08 * prog_v)
            hat_src = hat_crisp if half2 else hat_tight
            place_oneshot(
                hat_c, hat_src, hb, tl, gain=vel_g, pan=-0.42 if step % 2 == 0 else 0.42
            )
        if half2:
            place_oneshot(hat_c, openhat, b0 + 3.5, tl, gain=0.28, pan=0.48)
            place_oneshot(hat_c, shaker, b0 + 1.0, tl, gain=0.26, pan=-0.50)
            place_oneshot(hat_c, shaker, b0 + 3.0, tl, gain=0.26, pan=0.50)

        if bar in (11, 19):
            place_oneshot(foley_c, f_water_hi, b0 + 3.25, tl, gain=0.26, pan=0.45)
        if bar in (15, 23):
            place_oneshot(foley_c, f_pop, b0 + 3.5, tl, gain=0.24, pan=-0.45)

    # --- Helper for Silky, Non-Harsh 8-Bar Buildup Snare Roll ---
    def add_buildup_8(start_beat: float, with_squeak: bool = False) -> None:
        place_oneshot(foley_c, f_riser_8, start_beat, tl, gain=0.20)
        place_oneshot(foley_c, f_pitch_up, start_beat + 22.0, tl, gain=0.14)
        roll_spec = [
            (start_beat + 0.0, start_beat + 16.0, 1.0),
            (start_beat + 16.0, start_beat + 24.0, 0.5),
            (start_beat + 24.0, start_beat + 28.0, 0.25),
            (start_beat + 28.0, start_beat + 30.0, 0.125),
        ]
        for r_start, r_end, step in roll_spec:
            cur = r_start
            while cur < r_end - 1e-4:
                prog = (cur - start_beat) / 30.0
                # Gentler pitch rise (+1.8 st max) -> zero upper-mid screech!
                s_pitch = pitch_shift_oneshot(snare_trap, prog * 1.8)
                cut_n = min(s_pitch.num_samples, round(0.085 * v.SAMPLE_RATE))
                s_short = s_pitch.data[:, :cut_n].copy()
                s_short *= (
                    np.linspace(1.0, 0.0, cut_n, dtype=np.float32)[np.newaxis, :] ** 2.0
                )
                place_oneshot(
                    build_snare_c,
                    v.AudioBuffer(s_short),
                    cur,
                    tl,
                    gain=0.10 + 0.20 * prog,
                    pan=float(0.38 * np.sin(cur * 1.9)),
                )
                cur += step
        if with_squeak:
            place_oneshot(
                foley_c, f_squeak, start_beat + 29.6, tl, gain=0.18, pan=-0.35
            )
            place_oneshot(foley_c, f_pop, start_beat + 31.5, tl, gain=0.30, pan=0.35)
        else:
            place_oneshot(
                foley_c, f_water_hi, start_beat + 31.5, tl, gain=0.32, pan=-0.30
            )

    add_buildup_8(96.0, with_squeak=False)

    # --- Drop Drums Helper (Massive, sparkling, with Jersey Bounce in Drop 2a & 16th hats in Drop 2b!) ---
    def populate_drop_drums(start_bar: int, end_bar: int, is_drop2: bool) -> None:
        place_oneshot(hat_c, crash, start_bar * 4.0, tl, gain=0.62, pan=-0.20)
        place_oneshot(hat_c, crash, (start_bar + 8) * 4.0, tl, gain=0.64, pan=0.20)
        place_oneshot(foley_c, f_sparkle_eb, start_bar * 4.0, tl, gain=0.34)
        place_oneshot(
            foley_c,
            f_sparkle_f if is_drop2 else f_sparkle_ab,
            (start_bar + 8) * 4.0,
            tl,
            gain=0.36,
        )

        for bar in range(start_bar, end_bar):
            b0 = bar * 4.0
            rel = bar - start_bar
            jersey_mode = is_drop2 and (rel < 8)
            if jersey_mode:
                # Iconic Jersey Club / Future Bounce 5-hit kick groove (tight & punchy!)
                for kb in (0.0, 1.0, 2.0, 2.66, 3.33):
                    place_oneshot(
                        kick_c,
                        kick_main,
                        b0 + kb,
                        tl,
                        gain=0.80 if kb in (0.0, 2.0) else 0.72,
                    )
                    if kb in (0.0, 2.0):
                        place_oneshot(sc_key, kick_main, b0 + kb, tl, gain=0.85)
                hit_snare(b0 + 2.0, gain=0.96, big=True)
                if rel % 2 == 1:
                    place_oneshot(
                        foley_c,
                        f_squeak,
                        b0 + 2.66,
                        tl,
                        gain=0.36,
                        pan=0.38 if rel % 4 == 1 else -0.38,
                    )
            else:
                hit_kick(b0 + 0.0, gain=1.0)
                hit_kick(b0 + 1.5, gain=0.88)
                if rel % 2 == 1:
                    hit_kick(b0 + 3.25, gain=0.84)
                else:
                    hit_kick(b0 + 3.5, gain=0.80)
                hit_snare(b0 + 2.0, gain=1.0, big=True)

            # 4-bar exciting tom/snare fill on bars 3, 7, 11, 15 of Drop!
            if rel % 4 == 3:
                place_oneshot(
                    snare_c,
                    pitch_shift_oneshot(tom, 5.0),
                    b0 + 3.0,
                    tl,
                    gain=0.58,
                    pan=-0.40,
                )
                place_oneshot(
                    snare_c,
                    pitch_shift_oneshot(tom, 2.0),
                    b0 + 3.33,
                    tl,
                    gain=0.62,
                    pan=0.0,
                )
                place_oneshot(
                    snare_c,
                    pitch_shift_oneshot(tom, -2.0),
                    b0 + 3.66,
                    tl,
                    gain=0.66,
                    pan=0.40,
                )

            # Sparkling hi-hats & shaker air energy!
            hat_step = 0.25 if (is_drop2 and rel >= 8) else 0.5
            n_h = round(4.0 / hat_step)
            for i in range(n_h):
                hb = b0 + i * hat_step
                g = 0.46 if (i % 2 == 0) else 0.28
                place_oneshot(
                    hat_c, hat_crisp, hb, tl, gain=g, pan=-0.34 if i % 2 == 0 else 0.34
                )

            place_oneshot(hat_c, openhat, b0 + 1.5, tl, gain=0.40, pan=0.42)
            place_oneshot(hat_c, shaker, b0 + 0.5, tl, gain=0.32, pan=-0.45)
            place_oneshot(hat_c, shaker, b0 + 2.5, tl, gain=0.32, pan=0.45)
            if rel % 4 == 3:
                for k in range(6):
                    place_oneshot(
                        hat_c,
                        hat_tight,
                        b0 + 3.25 + k * 0.125,
                        tl,
                        gain=0.26 + k * 0.03,
                        pan=-0.48 + k * 0.19,
                    )

            # Kawaii Ear Candy
            if not jersey_mode and rel in (1, 5, 9, 13):
                place_oneshot(
                    foley_c,
                    f_squeak,
                    b0 + 3.25,
                    tl,
                    gain=0.32,
                    pan=-0.38 if rel % 4 == 1 else 0.38,
                )
            if rel in (2, 10):
                place_oneshot(foley_c, f_water_hi, b0 + 2.75, tl, gain=0.30, pan=0.40)
            if rel in (6, 14):
                place_oneshot(foley_c, f_pop, b0 + 2.75, tl, gain=0.28, pan=-0.40)
            if rel == 7:
                place_oneshot(foley_c, f_quiz, b0 + 3.0, tl, gain=0.28, pan=0.28)
                # Reverse swell right into the +2st F Major Key Lift on Drop 2!
                if is_drop2:
                    place_oneshot(foley_c, f_rev_suck_f, b0 + 2.5, tl, gain=0.42)

    populate_drop_drums(32, 48, is_drop2=False)

    # --- Breakdown Foley (Bars 48-56) ---
    place_oneshot(foley_c, f_down, 192.0, tl, gain=0.26)
    place_oneshot(hat_c, crash, 192.0, tl, gain=0.38, pan=0.0)
    place_oneshot(foley_c, f_vinyl, 192.0, tl, gain=0.09)
    place_oneshot(foley_c, f_sparkle_eb, 192.5, tl, gain=0.22, pan=-0.30)
    place_oneshot(foley_c, f_water_lo, 207.5, tl, gain=0.22, pan=0.40)

    # --- Buildup 2 (Bars 56-64, FULL 8 BARS!) ---
    add_buildup_8(224.0, with_squeak=True)

    # --- Drop 2 (Bars 64-80: Jersey Bounce + F Major Key-Lift Climax!) ---
    populate_drop_drums(64, 80, is_drop2=True)

    # --- Smooth Lush Outro Transition (Bar 80 / Beat 320.0) ---
    place_oneshot(foley_c, f_rev_suck_f, 318.2, tl, gain=0.34)
    place_oneshot(hat_c, crash, 320.0, tl, gain=0.52, pan=0.0)
    place_oneshot(foley_c, f_down, 320.0, tl, gain=0.30)
    place_oneshot(foley_c, f_sparkle_f, 320.2, tl, gain=0.26, pan=0.22)
    place_oneshot(foley_c, f_water_hi, 335.5, tl, gain=0.24, pan=0.0)

    return {
        "kick": v.AudioBuffer(kick_c),
        "snare": v.AudioBuffer(snare_c),
        "build_snare": v.AudioBuffer(build_snare_c),
        "hats": v.AudioBuffer(hat_c),
        "foley": v.AudioBuffer(foley_c),
        "sc_key": v.AudioBuffer(sc_key),
    }


def make_wobble_fizz_layer(
    saw_buf: v.AudioBuffer,
    wobble_segs: list[tuple[float, float, float, str, float, float, float]],
    tl: v.Timeline,
    kick_buf: v.AudioBuffer,
) -> v.AudioBuffer:
    """Glassy stereo air-fizz white-noise layer (7.5-17 kHz) gated by the exact Drop supersaw wobble!"""
    n = saw_buf.num_samples
    rng = np.random.default_rng(1337)
    noise = rng.standard_normal((2, n)).astype(np.float32) * 0.22
    # Bandpass to pure silky air-fizz (7.8 kHz - 14.8 kHz) without grainy hiss
    fizz_eq = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=7800.0),
            HighpassFilter(cutoff_frequency_hz=7800.0),
            LowpassFilter(cutoff_frequency_hz=14800.0),
        ]
    )
    fizz = v.AudioBuffer(fizz_eq(noise, v.SAMPLE_RATE))
    # Gate strictly to Drop 1 (128-192) & Drop 2 (256-320)
    gate = apply_section_gain(
        fizz,
        tl,
        [
            (0.0, -80.0),
            (127.8, -80.0),
            (128.0, 0.0),
            (191.8, 0.0),
            (192.2, -80.0),
            (255.8, -80.0),
            (256.0, 0.0),
            (319.8, 0.0),
            (320.5, -80.0),
            (TOTAL_BEATS, -80.0),
        ],
    )
    wob_fizz = future_bass_wobble(
        gate, segments=wobble_segs, timeline=tl, q=0.8, hop=64
    )
    return sidechain_duck(
        wob_fizz,
        kick_buf,
        threshold_db=-22.0,
        ratio=6.0,
        attack_ms=1.5,
        release_ms=68.0,
    )


def main() -> None:
    tl = v.Timeline(bpm=BPM)
    total_sec = tl.beats_to_seconds(TOTAL_BEATS)
    total_samples = round(total_sec * v.SAMPLE_RATE)
    song_chords = build_song_chords()

    print(f"Rendering Mochi Starlight {VERSION} ({BPM} BPM, {total_sec:.1f}s)...")

    # 1. Drums & Foley
    drums = render_drums_and_foley(tl, total_samples)
    kick_buf = drums["kick"]
    snare_buf = drums["snare"]
    build_snare_buf = drums["build_snare"]
    hats_buf = drums["hats"]
    foley_buf = drums["foley"]
    sc_key = drums["sc_key"]

    kick_fx = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=32.0),
            PeakFilter(cutoff_frequency_hz=60.0, gain_db=1.2, q=1.2),
            PeakFilter(cutoff_frequency_hz=260.0, gain_db=-3.8, q=1.6),
            PeakFilter(cutoff_frequency_hz=4500.0, gain_db=3.0, q=1.3),
        ]
    )
    kick_buf = v.AudioBuffer(kick_fx(kick_buf.data, v.SAMPLE_RATE))

    snare_fx = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=150.0),
            PeakFilter(cutoff_frequency_hz=240.0, gain_db=1.5, q=1.2),
            PeakFilter(cutoff_frequency_hz=3400.0, gain_db=-1.2, q=1.4),
            HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=4.5, q=0.7),
            Reverb(
                room_size=0.34, damping=0.40, wet_level=0.16, dry_level=1.0, width=0.92
            ),
        ]
    )
    snare_buf = v.AudioBuffer(
        (np.tanh(snare_fx(snare_buf.data, v.SAMPLE_RATE) * 0.55) * 0.85).astype(
            np.float32
        )
    )

    # Silky non-harsh Buildup Snare Roll EQ (eliminates 3-5 kHz buildup harshness!)
    build_snare_fx = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=200.0),
            PeakFilter(cutoff_frequency_hz=3200.0, gain_db=-12.0, q=0.8),
            LowpassFilter(cutoff_frequency_hz=4000.0),
            Reverb(
                room_size=0.46, damping=0.58, wet_level=0.24, dry_level=1.0, width=0.88
            ),
        ]
    )
    build_snare_buf = v.AudioBuffer(build_snare_fx(build_snare_buf.data, v.SAMPLE_RATE))

    hats_fx = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=800.0),
            HighShelfFilter(cutoff_frequency_hz=7500.0, gain_db=5.0, q=0.7),
        ]
    )
    hats_buf = v.AudioBuffer(hats_fx(hats_buf.data, v.SAMPLE_RATE))

    # Tame riser harshness on foley bus so buildups stay smooth!
    foley_fx = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=220.0),
            PeakFilter(cutoff_frequency_hz=3300.0, gain_db=-11.5, q=0.8),
            LowpassFilter(cutoff_frequency_hz=6800.0),
        ]
    )
    foley_buf = v.AudioBuffer(foley_fx(foley_buf.data, v.SAMPLE_RATE))

    # 2..8. Render all melodic/chord/bass/piano/EP stems via unified parallel path
    #       and run heavy Pedalboard/wobble/lomm/shimmer/ping-pong DSP concurrently,
    #       releasing raw intermediates immediately to keep peak RAM bounded.
    saw_notes, wobble_segs = build_supersaw_and_wobble(song_chords)
    sub_notes, mid_notes = build_bass_notes(song_chords)
    lead_notes = build_drop_lead_notes()
    arp_notes = build_chiptune_arp_notes(song_chords)
    piano_sfz = v.SFZInstrument(get_starter_sfz("bright_piano"))

    build_lp_lane = v.AutomationLane(
        points=[
            AutomationPoint(beat=0.0, value=19800.0),
            AutomationPoint(beat=95.5, value=19800.0),
            AutomationPoint(beat=96.0, value=700.0),
            AutomationPoint(beat=125.8, value=4500.0),
            AutomationPoint(beat=126.0, value=19800.0),
            AutomationPoint(beat=223.5, value=19800.0),
            AutomationPoint(beat=224.0, value=750.0),
            AutomationPoint(beat=253.8, value=4600.0),
            AutomationPoint(beat=254.0, value=19800.0),
        ]
    )

    raw_stems = render_tasks_parallel(
        [
            RenderTask(
                "piano",
                instrument=piano_sfz,
                notes=build_piano_notes(song_chords),
                render_kwargs={
                    "timeline": tl,
                    "duration_beats": TOTAL_BEATS,
                    "gain": 0.18,
                },
            ),
            RenderTask(
                "saw",
                instrument=v.Synth("kawaii_supersaw", num_voices=24),
                notes=saw_notes,
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "sub",
                instrument=v.Synth("sub_808", num_voices=4),
                notes=sub_notes,
                render_kwargs={
                    "timeline": tl,
                    "duration_beats": TOTAL_BEATS,
                    "slide_time_ms": 45.0,
                },
            ),
            RenderTask(
                "mid",
                instrument=v.Synth("grit_saw_bass", num_voices=4),
                notes=mid_notes,
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "lead",
                instrument=v.Synth(
                    "kawaii_lead",
                    num_voices=6,
                    params={"glide": 0.025, "scoop_amt": 0.036, "vibrato": 0.45},
                ),
                notes=lead_notes,
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "sparkle",
                instrument=v.Synth(
                    "kawaii_glass_pluck", num_voices=8, params={"bright": 1.25}
                ),
                notes=build_sparkle_counter_notes(),
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "pluck",
                instrument=v.Synth("lynx_pluck", num_voices=8),
                notes=build_verse_pluck_notes(song_chords),
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "arp",
                instrument=v.Synth("chiptune_arp", num_voices=8),
                notes=arp_notes,
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "mbox",
                instrument=v.Synth("music_box", num_voices=10),
                notes=build_music_box_notes(),
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
            RenderTask(
                "rhodes",
                instrument=v.Synth("rhodes_ep", num_voices=12),
                notes=build_rhodes_notes(song_chords),
                render_kwargs={"timeline": tl, "duration_beats": TOTAL_BEATS},
            ),
        ]
    )
    del piano_sfz
    clear_sfz_caches()

    def _fx_saw(saw_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        buf = automated_filter(
            saw_raw, mode="lowpass", cutoff_lane=build_lp_lane, timeline=tl, q=0.95
        )
        buf = future_bass_wobble(buf, segments=wobble_segs, timeline=tl, q=1.0, hop=64)
        buf = lomm(buf, mix=0.42, low_hz=230.0, high_hz=2400.0)
        saw_eq = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=190.0),
                PeakFilter(cutoff_frequency_hz=320.0, gain_db=-4.8, q=1.1),
                PeakFilter(cutoff_frequency_hz=680.0, gain_db=-2.8, q=0.9),
                PeakFilter(cutoff_frequency_hz=2600.0, gain_db=-2.2, q=1.2),
                HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=6.8, q=0.7),
                Reverb(
                    room_size=0.44,
                    damping=0.34,
                    wet_level=0.18,
                    dry_level=1.0,
                    width=1.0,
                ),
            ]
        )
        buf = v.AudioBuffer(saw_eq(buf.data, v.SAMPLE_RATE))
        s_mid = 0.5 * (buf.data[0] + buf.data[1])
        buf = v.AudioBuffer(
            np.vstack(
                [0.88 * buf.data[0] + 0.12 * s_mid, 0.88 * buf.data[1] + 0.12 * s_mid]
            ).astype(np.float32)
        )
        return sidechain_duck(
            buf, duck_key, threshold_db=-22.5, ratio=6.5, attack_ms=1.5, release_ms=58.0
        )

    def _fx_sub(sub_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        sub_mono = 0.5 * (sub_raw.data[0] + sub_raw.data[1])
        sub_clean = np.vstack([sub_mono, sub_mono]).astype(np.float32)
        sub_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=30.0),
                LowpassFilter(cutoff_frequency_hz=130.0),
            ]
        )
        return sidechain_duck(
            v.AudioBuffer(sub_fx(sub_clean, v.SAMPLE_RATE)),
            duck_key,
            threshold_db=-24.0,
            ratio=7.5,
            attack_ms=2.0,
            release_ms=92.0,
        )

    def _fx_mid(mid_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        mid_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=160.0),
                LowpassFilter(cutoff_frequency_hz=1400.0),
            ]
        )
        return sidechain_duck(
            v.AudioBuffer(mid_fx(mid_raw.data, v.SAMPLE_RATE)),
            duck_key,
            threshold_db=-24.0,
            ratio=6.0,
            attack_ms=3.0,
            release_ms=92.0,
        )

    def _fx_lead(lead_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        lead_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=260.0),
                PeakFilter(cutoff_frequency_hz=900.0, gain_db=1.2, q=1.0),
                PeakFilter(cutoff_frequency_hz=2900.0, gain_db=-3.8, q=1.0),
                HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=4.2, q=0.7),
                Compressor(
                    threshold_db=-16.0, ratio=3.0, attack_ms=4.0, release_ms=68.0
                ),
                Chorus(
                    rate_hz=1.4, depth=0.16, centre_delay_ms=6.5, feedback=0.0, mix=0.18
                ),
                Reverb(
                    room_size=0.46,
                    damping=0.38,
                    wet_level=0.22,
                    dry_level=1.0,
                    width=0.95,
                ),
            ]
        )
        buf = v.AudioBuffer(lead_fx(lead_raw.data, v.SAMPLE_RATE))
        buf = stereo_ping_pong(
            buf,
            tl.beats_to_seconds(0.5),
            tl.beats_to_seconds(0.75),
            feedback=0.22,
            wet=0.16,
        )
        return sidechain_duck(
            buf, duck_key, threshold_db=-24.0, ratio=2.5, attack_ms=4.0, release_ms=78.0
        )

    def _fx_sparkle(
        sparkle_raw: v.AudioBuffer, duck_key: v.AudioBuffer
    ) -> v.AudioBuffer:
        sparkle_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=300.0),
                PeakFilter(cutoff_frequency_hz=1100.0, gain_db=1.0, q=1.0),
                PeakFilter(cutoff_frequency_hz=2850.0, gain_db=-3.5, q=0.95),
                HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=3.5, q=0.7),
                Compressor(
                    threshold_db=-18.0, ratio=3.2, attack_ms=4.0, release_ms=62.0
                ),
                Chorus(
                    rate_hz=1.6, depth=0.20, centre_delay_ms=7.0, feedback=0.0, mix=0.22
                ),
                Reverb(
                    room_size=0.48,
                    damping=0.40,
                    wet_level=0.24,
                    dry_level=1.0,
                    width=0.95,
                ),
            ]
        )
        buf = v.AudioBuffer(sparkle_fx(sparkle_raw.data, v.SAMPLE_RATE))
        buf = stereo_ping_pong(
            buf,
            tl.beats_to_seconds(0.375),
            tl.beats_to_seconds(0.5),
            feedback=0.26,
            wet=0.28,
        )
        buf = apply_section_gain(
            buf,
            tl,
            [
                (0.0, -10.5),
                (31.0, -10.5),
                (32.0, -3.5),
                (95.5, -3.0),
                (125.5, -1.5),
                (191.5, -1.0),
                (192.5, -6.5),
                (223.5, -6.5),
                (253.5, -1.5),
                (320.0, 0.0),
                (321.0, -12.0),
                (TOTAL_BEATS, -12.0),
            ],
        )
        return sidechain_duck(
            buf, duck_key, threshold_db=-24.0, ratio=2.4, attack_ms=4.0, release_ms=78.0
        )

    def _fx_pluck(pluck_raw: v.AudioBuffer) -> v.AudioBuffer:
        pluck_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=380.0),
                HighShelfFilter(cutoff_frequency_hz=6000.0, gain_db=4.2, q=0.7),
            ]
        )
        return stereo_ping_pong(
            v.AudioBuffer(pluck_fx(pluck_raw.data, v.SAMPLE_RATE)),
            tl.beats_to_seconds(0.25),
            tl.beats_to_seconds(0.5),
            feedback=0.28,
            wet=0.36,
        )

    def _fx_arp(arp_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        arp_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=600.0),
                HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=4.5, q=0.7),
                Reverb(
                    room_size=0.40,
                    damping=0.38,
                    wet_level=0.22,
                    dry_level=1.0,
                    width=1.0,
                ),
            ]
        )
        buf = v.AudioBuffer(
            (arp_fx(arp_raw.data, v.SAMPLE_RATE) * 0.48).astype(np.float32)
        )
        buf = stereo_ping_pong(
            buf,
            tl.beats_to_seconds(0.25),
            tl.beats_to_seconds(0.375),
            feedback=0.22,
            wet=0.25,
        )
        buf = apply_section_gain(
            buf,
            tl,
            [
                (0.0, -6.0),
                (64.0, -5.0),
                (95.5, 0.5),
                (96.0, -12.0),
                (127.5, -9.0),
                (128.0, 2.2),
                (191.5, 2.2),
                (192.0, -10.0),
                (224.0, -12.0),
                (255.5, -9.0),
                (256.0, 3.0),
                (TOTAL_BEATS, 2.8),
            ],
        )
        return sidechain_duck(
            buf, duck_key, threshold_db=-24.0, ratio=3.0, attack_ms=4.0, release_ms=80.0
        )

    def _fx_piano(piano_raw: v.AudioBuffer) -> v.AudioBuffer:
        piano_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=230.0),
                PeakFilter(cutoff_frequency_hz=320.0, gain_db=-3.0, q=1.2),
                HighShelfFilter(cutoff_frequency_hz=7000.0, gain_db=3.5, q=0.7),
                Chorus(
                    rate_hz=0.45,
                    depth=0.14,
                    centre_delay_ms=7.0,
                    feedback=0.0,
                    mix=0.18,
                ),
                Reverb(
                    room_size=0.46,
                    damping=0.42,
                    wet_level=0.20,
                    dry_level=1.0,
                    width=0.92,
                ),
            ]
        )
        buf = v.AudioBuffer(piano_fx(piano_raw.data, v.SAMPLE_RATE))
        return apply_section_gain(
            buf,
            tl,
            [
                (0.0, -6.0),
                (32.0, -5.0),
                (191.0, -5.0),
                (192.5, -6.0),
                (255.0, -6.0),
                (256.0, 3.0),
                (319.5, 3.0),
                (320.5, -6.0),
            ],
        )

    def _fx_mbox(mbox_raw: v.AudioBuffer) -> v.AudioBuffer:
        buf = shimmer_reverb(
            mbox_raw, mix=0.18 / 1.18, rt60_sec=2.8, hp_hz=450.0, lp_hz=12000.0
        )
        mbox_eq = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=420.0),
                HighShelfFilter(cutoff_frequency_hz=6800.0, gain_db=3.2, q=0.7),
            ]
        )
        return v.AudioBuffer(mbox_eq(buf.data, v.SAMPLE_RATE))

    def _fx_rhodes(rhodes_raw: v.AudioBuffer, duck_key: v.AudioBuffer) -> v.AudioBuffer:
        rhodes_warm = (np.tanh(rhodes_raw.data * 1.35) / np.tanh(1.35)).astype(
            np.float32
        )
        rhodes_fx = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=170.0),
                PeakFilter(cutoff_frequency_hz=300.0, gain_db=-3.8, q=1.1),
                HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=1.8, q=0.7),
                Chorus(
                    rate_hz=0.65,
                    depth=0.22,
                    centre_delay_ms=8.5,
                    feedback=0.0,
                    mix=0.26,
                ),
                Reverb(
                    room_size=0.48,
                    damping=0.45,
                    wet_level=0.20,
                    dry_level=1.0,
                    width=0.92,
                ),
            ]
        )
        return sidechain_duck(
            v.AudioBuffer(rhodes_fx(rhodes_warm, v.SAMPLE_RATE)),
            duck_key,
            threshold_db=-24.0,
            ratio=2.8,
            attack_ms=4.0,
            release_ms=88.0,
        )

    # Run FX chains in parallel (sidechain_duck uses DawDreamer -> main thread; pure Pedalboard/DSP -> threads)
    fx_stems = render_tasks_parallel(
        [
            RenderTask(
                "saw",
                fn=partial(_fx_saw, raw_stems.pop("saw"), sc_key),
                requires_main_thread=True,
            ),
            RenderTask(
                "sub",
                fn=partial(_fx_sub, raw_stems.pop("sub"), kick_buf),
                requires_main_thread=True,
            ),
            RenderTask(
                "mid",
                fn=partial(_fx_mid, raw_stems.pop("mid"), sc_key),
                requires_main_thread=True,
            ),
            RenderTask(
                "lead",
                fn=partial(_fx_lead, raw_stems.pop("lead"), kick_buf),
                requires_main_thread=True,
            ),
            RenderTask(
                "sparkle",
                fn=partial(_fx_sparkle, raw_stems.pop("sparkle"), kick_buf),
                requires_main_thread=True,
            ),
            RenderTask(
                "pluck",
                fn=partial(_fx_pluck, raw_stems.pop("pluck")),
                requires_main_thread=False,
            ),
            RenderTask(
                "arp",
                fn=partial(_fx_arp, raw_stems.pop("arp"), kick_buf),
                requires_main_thread=True,
            ),
            RenderTask(
                "piano",
                fn=partial(_fx_piano, raw_stems.pop("piano")),
                requires_main_thread=False,
            ),
            RenderTask(
                "mbox",
                fn=partial(_fx_mbox, raw_stems.pop("mbox")),
                requires_main_thread=True,
            ),
            RenderTask(
                "rhodes",
                fn=partial(_fx_rhodes, raw_stems.pop("rhodes"), kick_buf),
                requires_main_thread=True,
            ),
        ]
    )
    del raw_stems
    saw_buf = fx_stems.pop("saw")
    fizz_buf = make_wobble_fizz_layer(saw_buf, wobble_segs, tl, sc_key)
    sub_buf = fx_stems.pop("sub")
    mid_buf = fx_stems.pop("mid")
    lead_buf = fx_stems.pop("lead")
    sparkle_buf = fx_stems.pop("sparkle")
    pluck_buf = fx_stems.pop("pluck")
    arp_buf = fx_stems.pop("arp")
    piano_buf = fx_stems.pop("piano")
    mbox_buf = fx_stems.pop("mbox")
    rhodes_buf = fx_stems.pop("rhodes")
    del fx_stems, sc_key

    # 9. Bus Glue & Sum Stems with True Kawaii Future Bass Macro Contrast!
    drum_sum = (
        kick_buf.pad_or_trim(total_samples).data * float(10.0 ** (-3.2 / 20.0))
        + snare_buf.pad_or_trim(total_samples).data * float(10.0 ** (-3.2 / 20.0))
        + build_snare_buf.pad_or_trim(total_samples).data * float(10.0 ** (-5.5 / 20.0))
        + hats_buf.pad_or_trim(total_samples).data * float(10.0 ** (-2.2 / 20.0))
    ).astype(np.float32)
    import soxr as _soxr

    d_os = _soxr.resample(
        np.ascontiguousarray(drum_sum.T), v.SAMPLE_RATE, v.SAMPLE_RATE * 2, quality="MQ"
    )
    d_os = np.tanh(d_os * 1.45) / np.tanh(1.45) * 0.62
    drum_bus = v.AudioBuffer(
        np.ascontiguousarray(
            _soxr.resample(d_os, v.SAMPLE_RATE * 2, v.SAMPLE_RATE, quality="MQ").T,
            dtype=np.float32,
        )
    ).pad_or_trim(total_samples)

    saw_pk = float(np.max(np.abs(saw_buf.data)))
    if saw_pk > 0.7:
        saw_buf = v.AudioBuffer((saw_buf.data * (0.7 / saw_pk)).astype(np.float32))
    lead_pk = float(np.max(np.abs(lead_buf.data)))
    if lead_pk > 0.7:
        lead_buf = v.AudioBuffer((lead_buf.data * (0.7 / lead_pk)).astype(np.float32))

    mix = np.zeros((2, total_samples), dtype=np.float32)

    def add_stem(buf: v.AudioBuffer, db: float) -> None:
        g = float(10.0 ** (db / 20.0))
        b = buf.pad_or_trim(total_samples)
        mix[:] += b.data * g

    add_stem(drum_bus, 2.9)
    add_stem(foley_buf, -9.8)
    add_stem(
        sub_buf, -7.2
    )  # Rich club sub while keeping sparkling upper-mid/air clarity!
    add_stem(mid_buf, -9.8)
    add_stem(saw_buf, 4.2)  # Lush, bright, huge Kawaii supersaws!
    add_stem(fizz_buf, -14.5)  # Glassy wobble-synced white-noise top-end fizz!
    add_stem(lead_buf, 3.2)  # Singing Kawaii anthem hook!
    add_stem(
        sparkle_buf, -2.5
    )  # Glass-pluck sparkle counter-melody (verse melody + drop answers)!
    add_stem(pluck_buf, -7.8)  # Wide ping-pong Verse counter-melody!
    add_stem(arp_buf, -0.5)  # Dazzling sparkling chiptune arp!
    add_stem(piano_buf, -6.5)
    add_stem(mbox_buf, -9.5)
    add_stem(rhodes_buf, -10.2)
    del (
        kick_buf,
        snare_buf,
        build_snare_buf,
        hats_buf,
        drum_sum,
        d_os,
        drum_bus,
        foley_buf,
        sub_buf,
        mid_buf,
        saw_buf,
        fizz_buf,
        lead_buf,
        sparkle_buf,
        pluck_buf,
        arp_buf,
        piano_buf,
        mbox_buf,
        rhodes_buf,
    )
    gc.collect()

    # Gentle 2.4-second fade out on Outro tail
    fade_start = round(tl.beats_to_seconds(337.0) * v.SAMPLE_RATE)
    if fade_start < total_samples:
        fade_len = total_samples - fade_start
        fade = np.linspace(1.0, 0.0, fade_len, dtype=np.float32) ** 1.6
        mix[:, fade_start:] *= fade[np.newaxis, :]

    # Normalize mix to Drop 1 RMS = 0.25 and apply clean 2x oversampled peak-shaving ONLY on peaks > 0.72
    d1_s0 = round(tl.beats_to_seconds(128.0) * v.SAMPLE_RATE)
    d1_s1 = round(tl.beats_to_seconds(192.0) * v.SAMPLE_RATE)
    d1_rms = float(np.sqrt(np.mean(mix[:, d1_s0:d1_s1] ** 2))) + 1e-9
    mix_ref = (mix * (0.26 / d1_rms)).astype(np.float32)

    # Gentle 2x oversampled soft-clip to tame stray spikes while keeping ~8.5 dB Drop crest & punchy drums!
    m_os = _soxr.resample(
        np.ascontiguousarray(mix_ref.T), v.SAMPLE_RATE, v.SAMPLE_RATE * 2, quality="MQ"
    )
    m_os = np.tanh(m_os * 1.15) / np.tanh(1.15) * 0.80
    glued_mix = v.AudioBuffer(
        np.ascontiguousarray(
            _soxr.resample(m_os, v.SAMPLE_RATE * 2, v.SAMPLE_RATE, quality="MQ").T,
            dtype=np.float32,
        )
    ).pad_or_trim(total_samples)

    # Dynamic buildup de-harshing: smooth crossfade pulling 2.8-4.8 kHz down ONLY during Buildup 1 & 2!
    bu_eq = Pedalboard(
        [
            PeakFilter(cutoff_frequency_hz=3500.0, gain_db=-4.8, q=0.80),
            PeakFilter(cutoff_frequency_hz=4800.0, gain_db=-2.8, q=1.0),
            LowpassFilter(cutoff_frequency_hz=6800.0),
        ]
    )
    bu_tamed = bu_eq(glued_mix.data, v.SAMPLE_RATE)
    bu_mask_pts = [
        (0.0, 0.0),
        (95.5, 0.0),
        (96.5, 0.55),
        (112.0, 0.75),
        (125.5, 1.0),
        (126.2, 0.0),
        (223.5, 0.0),
        (224.5, 0.55),
        (240.0, 0.75),
        (253.5, 1.0),
        (254.2, 0.0),
        (TOTAL_BEATS, 0.0),
    ]
    pts_s = [round(tl.beats_to_seconds(b) * v.SAMPLE_RATE) for b, _ in bu_mask_pts]
    pts_w = [w for _, w in bu_mask_pts]
    w_env = np.interp(np.arange(total_samples, dtype=np.float64), pts_s, pts_w).astype(
        np.float32
    )[np.newaxis, :]
    glued_mix = v.AudioBuffer(
        (glued_mix.data * (1.0 - w_env) + bu_tamed * w_env).astype(np.float32)
    )

    # 10. Master Bus FIRST (gentle MBC + Glossy Kawaii EQ + True Peak -1.0 dBTP),
    #     THEN sculpt the true artistic macro-dynamic arc so master_bus NEVER flattens Intro vs Drop!
    kawaii_look = MasterLook(
        name="kawaii_gloss_v5",
        low_110_db=0.6,
        mud_300_db=-3.2,
        mid_1200_db=-1.6,
        deharsh_2800_db=-3.2,
        pres_4000_db=0.6,
        air_10000_db=4.2,
        mb_ratio_lo=1.20,
        mb_ratio_mid=1.22,
        mb_ratio_hi=1.28,
        tape_warmth=0.03,
        stereo_width=1.08,
    )
    pre_master = apply_section_gain(
        glued_mix,
        tl,
        [
            (0.0, -1.5),
            (31.0, -1.2),
            (32.5, -1.2),
            (63.5, -1.0),
            (64.5, -1.8),
            (95.5, -1.5),
            (96.0, -0.8),
            (125.5, 0.0),
            (126.0, -2.5),
            (127.8, -2.5),
            (128.0, 0.0),
            (191.5, 0.1),
            (192.5, -1.8),
            (223.5, -1.5),
            (224.0, -0.8),
            (253.5, 0.0),
            (254.0, -2.5),
            (255.8, -2.5),
            (256.0, 0.4),
            (287.5, 0.5),
            (288.0, 0.6),
            (319.5, 0.8),
            (320.5, -2.2),
            (344.0, -3.2),
        ],
    )
    mastered_flat = v.master_bus(
        pre_master,
        target_lufs=-7.9,
        ceiling_dbtp=-1.0,
        look=kawaii_look,
    )
    # Final artistic macro-dynamics automation calibrated directly against v4 metrics:
    # Intro -15.5 < Verse 1a -13.5 < Verse 1b -11.8 < Buildup 1 -10.2 < Drop 1 -7.1 < Drop 2a -6.6 < Drop 2b -6.0!
    mastered = apply_section_gain(
        mastered_flat,
        tl,
        [
            (0.0, -5.6),
            (31.0, -5.2),  # Intro: cozy ~-15.5 LUFS
            (32.5, -4.8),
            (63.5, -4.4),  # Verse 1a: intimate bouncy ~-13.5 LUFS
            (64.5, -4.9),
            (
                95.5,
                -4.3,
            ),  # Verse 1b: controlled lift ~-11.8 LUFS (strictly BELOW Buildup 1!)
            (96.0, -2.1),
            (125.5, -0.5),  # Buildup 1: genuine climb ~-10.2 LUFS
            (126.0, -3.8),
            (127.8, -3.8),  # Pre-drop 1 fakeout dip!
            (128.0, -3.2),
            (191.5, -3.1),  # DROP 1: PUNCHY SPARKLE (~-7.1 LUFS, open crest!)
            (192.5, -4.6),
            (223.5, -4.2),  # Breakdown: emotional breathing room ~-15.6 LUFS
            (224.0, -1.8),
            (253.5, -0.2),  # Buildup 2 (8 bars): smooth climb ~-10.0 LUFS
            (254.0, -3.8),
            (255.8, -3.8),  # Pre-drop 2 fakeout dip!
            (256.0, -2.1),
            (
                287.5,
                -2.0,
            ),  # DROP 2a: Jersey Club Future Bounce (~-6.6 LUFS, beats Drop 1!)
            (288.0, -2.3),
            (319.5, -2.2),  # DROP 2b: +2st F MAJOR CLIMAX (~-6.0 LUFS!)
            (320.5, -4.8),
            (344.0, -6.0),  # Outro: warm dissolve ~-17.5 LUFS
        ],
    )
    # Clean final peak polish so track lands tightly right near -1.05 dBTP ceiling!
    tp_now = v.measure_true_peak_dbtp(mastered)
    if tp_now < -1.25:
        mastered = mastered.apply_gain_db(min(1.2, -1.05 - tp_now))

    wav_path = OUT_DIR / f"mochi_starlight_{VERSION}.wav"
    m4a_path = OUT_DIR / f"mochi_starlight_{VERSION}.m4a"
    mastered.save_wav(wav_path)
    if shutil.which("ffmpeg") is not None:
        mastered.save_m4a(m4a_path)
    else:
        print("Skipping M4A export (ffmpeg not found on PATH).", flush=True)

    # 11. Full Audio Analysis + Section Loudness Breakdown
    rep = analyze_audio(mastered)
    print(f"\n=== MASTER ANALYSIS ({VERSION}) ===")
    print(f"Duration:          {rep.duration_seconds:.2f} s")
    print(
        f"Integrated LUFS:   {rep.integrated_lufs:.2f} LUFS (LRA: {rep.lra_lu:.2f} LU)"
    )
    print(
        f"True Peak:         {rep.true_peak_dbtp:.2f} dBTP | Crest: {rep.crest_factor_db:.2f} dB"
    )
    print(
        f"Phase Corr:        {rep.phase_correlation:.3f} | Sub Corr: {rep.sub_bass_correlation:.3f} | Sub Width: {rep.sub_bass_stereo_width:.3f}"
    )
    print(
        f"Spectral Centroid: {rep.spectral_centroid_hz:.0f} Hz | Tilt: {rep.spectral_tilt_db_per_oct:.2f} dB/oct | Harshness: {rep.harshness_index_db:.2f} dB"
    )
    print(
        f"Clicks:            {rep.click_count} | Max Jump: {rep.max_sample_jump:.4f} | NaN/Inf: {rep.has_nan_or_inf}"
    )
    print(
        f"Band Energy (dB):  { {k: round(val, 1) for k, val in rep.band_energy_db.items()} }"
    )

    sections = [
        ("Intro", 0, 32),
        ("Verse 1a", 32, 64),
        ("Verse 1b", 64, 96),
        ("Buildup 1", 96, 128),
        ("Drop 1", 128, 192),
        ("Breakdown", 192, 224),
        ("Buildup 2", 224, 256),
        ("Drop 2a", 256, 288),
        ("Drop 2b", 288, 320),
        ("Outro", 320, 340),
    ]
    print("\n=== SECTION DYNAMICS ===")
    sec_stats = {}
    for name, b0, b1 in sections:
        s0 = round(tl.beats_to_seconds(b0) * v.SAMPLE_RATE)
        s1 = min(total_samples, round(tl.beats_to_seconds(b1) * v.SAMPLE_RATE))
        sub = v.AudioBuffer(mastered.data[:, s0:s1])
        srep = analyze_audio(sub)
        sec_stats[name] = {
            "lufs": round(srep.integrated_lufs, 2),
            "crest_db": round(srep.crest_factor_db, 2),
            "centroid_hz": round(srep.spectral_centroid_hz, 0),
            "harshness_db": round(srep.harshness_index_db, 2),
            "phase_corr": round(srep.phase_correlation, 3),
        }
        print(
            f"  {name:10s}: {srep.integrated_lufs:6.2f} LUFS | crest {srep.crest_factor_db:5.2f} dB | "
            f"cent {srep.spectral_centroid_hz:5.0f} Hz | harsh {srep.harshness_index_db:5.2f} dB | corr {srep.phase_correlation:.3f}"
        )

    metrics_path = OUT_DIR / f"mochi_starlight_{VERSION}_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "version": VERSION,
                "duration_seconds": round(rep.duration_seconds, 2),
                "integrated_lufs": round(rep.integrated_lufs, 2),
                "lra_lu": round(rep.lra_lu, 2),
                "true_peak_dbtp": round(rep.true_peak_dbtp, 2),
                "crest_factor_db": round(rep.crest_factor_db, 2),
                "phase_correlation": round(rep.phase_correlation, 3),
                "sub_bass_correlation": round(rep.sub_bass_correlation, 3),
                "sub_bass_stereo_width": round(rep.sub_bass_stereo_width, 3),
                "spectral_centroid_hz": round(rep.spectral_centroid_hz, 1),
                "spectral_tilt_db_per_oct": round(rep.spectral_tilt_db_per_oct, 2),
                "harshness_index_db": round(rep.harshness_index_db, 2),
                "click_count": rep.click_count,
                "max_sample_jump": round(rep.max_sample_jump, 4),
                "band_energy_db": {
                    k: round(val, 2) for k, val in rep.band_energy_db.items()
                },
                "sections": sec_stats,
            },
            indent=2,
        )
    )
    print(f"\nSaved: {wav_path}, {m4a_path}, {metrics_path}")


if __name__ == "__main__":
    main()
