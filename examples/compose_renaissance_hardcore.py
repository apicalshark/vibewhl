"""Compose — Renaissance Hardcore / Symphonic Artcore / J-Core (183.5 BPM).

Pure-Python procedural composition, multi-engine synthesis, and studio-console
mixing powered by `vibewhl` (Salamander C5 Grand Piano SFZ, GeneralUser GS
Orchestral SoundFont, Faust JIT Synths, Hardcore Kick DSP, Pedalboard FX,
and DawDreamer DAG Sidechain / Mastering).

Specifications:
- Genre: Renaissance Hardcore / Symphonic Artcore / J-Core (100% Instrumental)
- Tempo: 183.5 BPM, 4/4 (Half-time 91.75 BPM feel in Intro & Breakdown)
- Structure: 92 Musical Bars + 2-bar natural reverb tail (~2:02 total)
    1. [0:00 - 0:11] Intro (Bars 0-7, F Minor): Gothic Choir + Cello + Sparse Piano + LPF Sweep + Tubular Bell + 1/8 Silence
    2. [0:11 - 0:31] Verse / Build-up 1 (Bars 8-23, F Minor): Amen/DnB Breakbeat + 16th Virtuoso Piano + Spiccato Strings + Reese Bass + 32nd Snare Roll + Hard Gate Mute
    3. [0:31 - 0:52] Chorus 1 / Drop 1 (Bars 24-39, F Minor): 4/4 Hardcore Kick + Octave Unison Piano + Supersaw + Legato Violins + Brass sfz + Chromatic Run -> Sub Drop
    4. [0:52 - 1:13] Bridge / Breakdown (Bars 40-55, D Minor, Neapolitan 6th Eb): Rubato Solo Piano (CC64 + ±12ms humanize) -> Solo Violin Counterpoint + Filtered Trance Pulse
    5. [1:13 - 1:29] Build-up 2 (Bars 56-67, Dm -> Chromatic -> C#7): 16th-Triplet Storm + Interlocking Hands + Timpani/Snare/Tremolo Rolls + HPF Sweep -> 1-beat Total Silence
    6. [1:29 - 2:02] Final Chorus / Climax & Outro (Bars 68-91, F# Minor +1 semitone): 4/4 Hardcore + Double-Kick Rolls + 1/32 Stutter Glitches + 8-bar Virtuoso Boss Cadenza -> F#m Tutti Slam + Natural Decay

Run (from the repository root):
    uv run python examples/compose_renaissance_hardcore.py [output_dir]
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np

import vibewhl  # noqa: F401
from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    Chord,
    DrumKit,
    FXChain,
    NoteEvent,
    Pattern,
    Session,
    SFZInstrument,
    SoundFont,
    StudioBundle,
    Synth,
    Timeline,
    note_to_midi,
    voice_lead,
)
from vibewhl.assembly import RenderTask, render_tasks_parallel
from vibewhl.assets import ensure_soundfont
from vibewhl.core.timeline import sustain_pedal_events
from vibewhl.fx.effects import stutter_glitch, trance_gate
from vibewhl.instruments.drum_kit import synth_hardcore_kick
from vibewhl.instruments.foley import (
    pitch_up_sweep,
    white_noise_downlifter,
    white_noise_riser,
)
from vibewhl.instruments.sample_library import load_sample
from vibewhl.instruments.sfz import clear_sfz_caches

# ---------------------------------------------------------------------------
# Global Musical Constants
# ---------------------------------------------------------------------------
BPM = 183.5
BEATS_PER_BAR = 4
MUSICAL_BARS = 92
TAIL_BARS = 3  # ~3.9s for clean 2.5s natural piano/hall decay after Bar 91 Beat 1 slam
TOTAL_BARS = MUSICAL_BARS + TAIL_BARS

# Section boundaries (0-indexed bars)
INTRO_BAR = 0  # Bars 0..7   (8 bars,  0:00.0 - 0:10.5)
VERSE1_BAR = 8  # Bars 8..23  (16 bars, 0:10.5 - 0:31.4)
CHORUS1_BAR = 24  # Bars 24..39 (16 bars, 0:31.4 - 0:52.3)
BRIDGE_BAR = 40  # Bars 40..55 (16 bars, 0:52.3 - 1:13.2)
BUILD2_BAR = 56  # Bars 56..67 (12 bars, 1:13.2 - 1:28.9)
CLIMAX_BAR = 68  # Bars 68..83 (16 bars, 1:28.9 - 1:49.8)
CADENZA_BAR = 84  # Bars 84..90 (7 bars,  1:49.8 - 1:59.0)
OUTRO_HIT_BAR = 91  # Bar 91 Beat 1 (Final F#m Slam -> 2.5s natural hall decay)

# Drum MIDI Pads
PAD_KICK_HC = 36
PAD_KICK_DNB = 35
PAD_SNARE_HI = 38
PAD_SNARE_LAYER = 40
PAD_CLAP = 39
PAD_CHH = 42
PAD_OHH = 46
PAD_CRASH = 49
PAD_RIDE = 51
PAD_TOM_HI = 48
PAD_TOM_MID = 45
PAD_TOM_LOW = 41


def b(bar: float, beat: float = 0.0) -> float:
    """Convert 0-indexed (bar, beat) to absolute beat."""
    return float(bar) * BEATS_PER_BAR + float(beat)


def place(
    clips: list[AudioClip],
    clip: AudioBuffer,
    start_beat: float,
    gain_db: float = 0.0,
    pan: float = 0.0,
) -> None:
    """Append an AudioBuffer one-shot onto an AudioClip lane."""
    if clip.num_samples == 0:
        return
    clips.append(
        AudioClip(
            source=clip,
            start_beat=max(0.0, float(start_beat)),
            gain_db=float(gain_db),
            pan=float(np.clip(pan, -1.0, 1.0)),
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            declick=False,
        )
    )


def synth_sub_boom(
    duration_sec: float = 1.8, f_start: float = 92.0, f_end: float = 38.0
) -> AudioBuffer:
    """Synthesize a velvet-smooth, pure-sine cinematic sub-drop (zero distortion/buzz)."""
    n_samples = int(duration_sec * SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    # Smooth, musical pitch glide down to deep sub fundamental
    k = 2.6
    freq = f_end + (f_start - f_end) * np.exp(-k * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    # Soft 12ms cosine attack + clean exponential decay + smooth tail fade-out
    att_n = max(1, int(0.012 * SAMPLE_RATE))
    att = np.ones(n_samples, dtype=np.float64)
    att[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att_n) / att_n))
    tail_n = max(1, int(0.15 * SAMPLE_RATE))
    tail = np.ones(n_samples, dtype=np.float64)
    tail[-tail_n:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(tail_n) / tail_n))
    env = np.exp(-2.6 * t) * att * tail
    # Pure sine fundamental (no tanh/overdrive so tape/limiter never turns it rough)
    sig = np.sin(phase) * env * 0.52
    stereo = np.stack([sig, sig], axis=0).astype(np.float32)
    return (
        FXChain()
        .lowpass(135.0)
        .highpass(28.0)
        .process(AudioBuffer(stereo, SAMPLE_RATE))
    )


def apply_silence_window(
    buf: AudioBuffer,
    tl: Timeline,
    start_beat: float,
    end_beat: float,
    fade_ms: float = 3.0,
) -> AudioBuffer:
    """Hard-mute a stereo AudioBuffer between [start_beat, end_beat] with de-click ramps."""
    data = buf.data.copy()
    s0 = max(0, int(tl.beats_to_seconds(start_beat) * SAMPLE_RATE))
    s1 = min(data.shape[1], int(tl.beats_to_seconds(end_beat) * SAMPLE_RATE))
    if s1 <= s0:
        return buf
    fade = max(1, min(int(fade_ms * 0.001 * SAMPLE_RATE), (s1 - s0) // 2))
    data[:, s0 + fade : s1 - fade] = 0.0
    if fade > 0:
        ramp_down = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        ramp_up = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        data[:, s0 : s0 + fade] *= ramp_down
        data[:, s1 - fade : s1] *= ramp_up
    return AudioBuffer(data, SAMPLE_RATE)


def metric_vel(beat_in_bar: float, is_melody_peak: bool = False, base: int = 92) -> int:
    """Heuristic #1: Piano Velocity Humanization & Metric Accent Weighting.
    Downbeats & melody peaks: 115-127; inner 16th-note arpeggios: 82-100.
    """
    frac = beat_in_bar % 1.0
    if is_melody_peak:
        return 124 if abs(beat_in_bar % 2.0) < 1e-3 else 118
    if abs(beat_in_bar) < 1e-3:
        return min(125, base + 26)
    if abs(beat_in_bar - 2.0) < 1e-3:
        return min(120, base + 20)
    if abs(frac) < 1e-3:
        return min(114, base + 14)
    if abs(frac - 0.5) < 1e-3:
        return min(100, base + 4)
    return max(82, min(95, base - 6))


# ---------------------------------------------------------------------------
# Harmonic Progression Blueprint (92 Bars)
# ---------------------------------------------------------------------------
def build_harmony() -> list[Chord]:
    """92-bar harmonic progression with J-style modal & chromatic modulations."""
    symbols: list[str] = [
        # 1. Intro (Bars 0-7): F Minor over F pedal
        "Fm",
        "Dbmaj7",
        "C7sus4",
        "C7",
        "Fm",
        "Dbmaj7",
        "C7sus4",
        "C7",
        # 2. Verse / Build-up 1 (Bars 8-23): F Minor baroque storm
        "Fm",
        "Db",
        "Cm",
        "Fm",
        "Bbm",
        "Fm",
        "C7",
        "Fm",
        "Fm",
        "Db",
        "Cm",
        "Fm",
        "Bbm",
        "Fm",
        "G7",
        "C7",
        # 3. Chorus 1 / Drop 1 (Bars 24-39): F Minor -> Ab Major -> C7
        "Fm",
        "Dbmaj7",
        "Eb",
        "Abmaj7",
        "Bbm7",
        "Fm",
        "G7",
        "C7",
        "Fm",
        "Dbmaj7",
        "Eb",
        "Abmaj7",
        "Bbm7",
        "Fm",
        "G7",
        "C7",
        # 4. Bridge / Breakdown (Bars 40-55): D Minor + Neapolitan 6th (Eb/G)
        "Dm",
        "Eb/G",
        "C",
        "Dm",
        "Dm",
        "D7",
        "Gm",
        "A7",
        "Dm",
        "Eb/G",
        "C",
        "Dm",
        "Dm",
        "Gm",
        "C#dim7",
        "A7",
        # 5. Build-up 2 (Bars 56-67): Chromatic ascending sequence -> C#7
        "Dm",
        "D",
        "E",
        "F",
        "F#dim7",
        "G",
        "G#dim7",
        "A",
        "A#dim7",
        "B",
        "C#7",
        "C#7",
        # 6A. Final Chorus / Climax (Bars 68-83): Direct +1 semitone -> F# Minor!
        "F#m",
        "E",
        "B",
        "C#7",
        "F#m",
        "Bm",
        "E",
        "C#7",
        "Dmaj7",
        "C#7",
        "F#m",
        "E",
        "Dmaj7",
        "C#7",
        "F#m",
        "C#7",
        # 6B. Virtuoso Boss Cadenza (Bars 84-90): F# Minor climax
        "F#m",
        "Dmaj7",
        "E",
        "C#7",
        "Bm",
        "F#m",
        "C#7",
        # 6C. Final Outro Hit (Bar 91)
        "F#m",
    ]
    assert len(symbols) == MUSICAL_BARS, (
        f"Expected {MUSICAL_BARS} bars, got {len(symbols)}"
    )
    return [Chord.parse(s) for s in symbols]


# ---------------------------------------------------------------------------
# Melodic & Virtuoso Piano Builders
# ---------------------------------------------------------------------------
def build_chorus_theme(
    start_bar: int, transpose: int = 0, octave_boost: int = 0
) -> list[tuple[int, float, float, int]]:
    """Iconic tragic-heroic 16-bar Renaissance Hardcore theme (in F Minor base).
    Returns list of (midi_pitch, start_beat, dur_beats, velocity).
    Uses dotted rhythms, syncopated hemiola accents, and soaring interval leaps.
    """
    # (bar_offset, beat, pitch_str, dur, vel)
    raw = [
        # Bars 0-3: Fm - Dbmaj7 - Eb - Abmaj7 (Antecedent A1)
        (0, 0.00, "C6", 0.75, 125),
        (0, 0.75, "Db6", 0.25, 118),
        (0, 1.00, "C6", 0.50, 122),
        (0, 1.50, "Ab5", 0.50, 116),
        (0, 2.00, "G5", 0.75, 120),
        (0, 2.75, "F5", 0.25, 114),
        (0, 3.00, "G5", 0.50, 118),
        (0, 3.50, "Ab5", 0.50, 122),
        (1, 0.00, "C6", 1.00, 126),
        (1, 1.00, "Db6", 0.50, 120),
        (1, 1.50, "F6", 1.00, 127),
        (1, 2.50, "Eb6", 0.50, 120),
        (1, 3.00, "Db6", 0.50, 118),
        (1, 3.50, "C6", 0.50, 120),
        (2, 0.00, "Bb5", 0.75, 124),
        (2, 0.75, "C6", 0.25, 116),
        (2, 1.00, "Db6", 0.50, 120),
        (2, 1.50, "Eb6", 0.75, 126),
        (2, 2.25, "Db6", 0.25, 116),
        (2, 2.50, "C6", 0.50, 118),
        (2, 3.00, "Bb5", 0.50, 118),
        (2, 3.50, "G5", 0.50, 115),
        (3, 0.00, "Ab5", 1.25, 124),
        (3, 1.25, "Bb5", 0.25, 114),
        (3, 1.50, "C6", 0.50, 120),
        (3, 2.00, "Eb6", 1.00, 126),
        (3, 3.00, "Db6", 0.50, 118),
        (3, 3.50, "C6", 0.50, 120),
        # Bars 4-7: Bbm7 - Fm - G7 - C7 (Consequent A2 with harmonic minor E natural!)
        (4, 0.00, "Db6", 0.75, 126),
        (4, 0.75, "C6", 0.25, 116),
        (4, 1.00, "Bb5", 0.50, 120),
        (4, 1.50, "Ab5", 0.50, 116),
        (4, 2.00, "Bb5", 0.75, 122),
        (4, 2.75, "C6", 0.25, 118),
        (4, 3.00, "Db6", 0.50, 124),
        (4, 3.50, "F6", 0.50, 126),
        (5, 0.00, "C6", 1.25, 125),
        (5, 1.25, "Bb5", 0.25, 116),
        (5, 1.50, "Ab5", 0.50, 118),
        (5, 2.00, "F5", 0.75, 116),
        (5, 2.75, "G5", 0.25, 114),
        (5, 3.00, "Ab5", 0.50, 118),
        (5, 3.50, "C6", 0.50, 122),
        (6, 0.00, "B5", 0.75, 125),
        (6, 0.75, "C6", 0.25, 118),
        (6, 1.00, "D6", 0.50, 122),
        (6, 1.50, "F6", 0.75, 127),
        (6, 2.25, "D6", 0.25, 118),
        (6, 2.50, "B5", 0.50, 120),
        (6, 3.00, "G5", 0.50, 116),
        (6, 3.50, "B5", 0.50, 120),
        (7, 0.00, "C6", 1.00, 126),
        (7, 1.00, "Bb5", 0.50, 118),
        (7, 1.50, "G5", 0.50, 116),
        (7, 2.00, "E5", 0.75, 122),
        (7, 2.75, "G5", 0.25, 116),
        (7, 3.00, "Bb5", 0.50, 120),
        (7, 3.50, "E6", 0.50, 127),
        # Bars 8-11: Higher Soaring Peak B1 (Hemiola 3-3-2 syncopation!)
        (8, 0.00, "F6", 0.75, 127),
        (8, 0.75, "Eb6", 0.75, 123),
        (8, 1.50, "Db6", 0.50, 120),
        (8, 2.00, "C6", 0.75, 124),
        (8, 2.75, "Ab5", 0.75, 118),
        (8, 3.50, "C6", 0.50, 122),
        (9, 0.00, "Db6", 0.75, 126),
        (9, 0.75, "F6", 0.75, 127),
        (9, 1.50, "Ab6", 0.50, 127),
        (9, 2.00, "G6", 0.75, 125),
        (9, 2.75, "F6", 0.25, 120),
        (9, 3.00, "Eb6", 0.50, 122),
        (9, 3.50, "Db6", 0.50, 120),
        (10, 0.00, "Eb6", 0.75, 126),
        (10, 0.75, "Db6", 0.25, 118),
        (10, 1.00, "C6", 0.50, 120),
        (10, 1.50, "Bb5", 0.50, 118),
        (10, 2.00, "G5", 0.75, 120),
        (10, 2.75, "Bb5", 0.25, 116),
        (10, 3.00, "Eb6", 0.50, 124),
        (10, 3.50, "G6", 0.50, 127),
        (11, 0.00, "Ab6", 1.25, 127),
        (11, 1.25, "G6", 0.25, 120),
        (11, 1.50, "F6", 0.50, 122),
        (11, 2.00, "Eb6", 1.00, 124),
        (11, 3.00, "C6", 0.50, 120),
        (11, 3.50, "Ab5", 0.50, 118),
        # Bars 12-15: Final Turnaround B2
        (12, 0.00, "Bb5", 0.75, 124),
        (12, 0.75, "C6", 0.25, 118),
        (12, 1.00, "Db6", 0.50, 122),
        (12, 1.50, "F6", 0.75, 127),
        (12, 2.25, "Eb6", 0.25, 120),
        (12, 2.50, "Db6", 0.50, 122),
        (12, 3.00, "C6", 0.50, 120),
        (12, 3.50, "Bb5", 0.50, 118),
        (13, 0.00, "Ab5", 0.75, 122),
        (13, 0.75, "G5", 0.25, 116),
        (13, 1.00, "F5", 0.50, 118),
        (13, 1.50, "C6", 1.00, 125),
        (13, 2.50, "Bb5", 0.50, 120),
        (13, 3.00, "Ab5", 0.50, 118),
        (13, 3.50, "G5", 0.50, 118),
        (14, 0.00, "F5", 0.50, 120),
        (14, 0.50, "G5", 0.50, 122),
        (14, 1.00, "B5", 0.50, 124),
        (14, 1.50, "D6", 0.50, 126),
        (14, 2.00, "F6", 0.75, 127),
        (14, 2.75, "D6", 0.25, 120),
        (14, 3.00, "B5", 0.50, 122),
        (14, 3.50, "G5", 0.50, 120),
        (15, 0.00, "C6", 1.00, 126),
        (15, 1.00, "E6", 1.00, 127),
        # Bar 15 beats 2..4 reserved for chromatic run in Chorus 1, or soaring pickup in Climax
        (15, 2.00, "G6", 0.50, 126),
        (15, 2.50, "E6", 0.50, 124),
        (15, 3.00, "C6", 0.50, 124),
        (15, 3.50, "G5", 0.50, 122),
    ]
    out: list[tuple[int, float, float, int]] = []
    shift = transpose + 12 * octave_boost
    for bar_off, beat_off, p_str, dur, vel in raw:
        midi = int(np.clip(note_to_midi(p_str) + shift, 36, 106))
        out.append((midi, b(start_bar + bar_off, beat_off), dur, vel))
    return out


def build_all_parts(chords: list[Chord], tl: Timeline) -> dict[str, object]:
    """Compose all musical tracks with zero AI-slop, real counterpoint, and boss-track virtuosity."""
    piano_strict: list[
        NoteEvent
    ] = []  # Strict 100% grid quantized (Intro, Verse, Chorus, Build2, Climax)
    piano_bridge: list[
        NoteEvent
    ] = []  # Rubato humanized + CC64 sustain (Bridge Bars 40-55)
    piano_bridge_pedal_beats: list[float] = []

    strings_legato: list[NoteEvent] = []
    strings_spiccato: list[NoteEvent] = []
    strings_tremolo: list[NoteEvent] = []
    solo_violin: list[NoteEvent] = []
    cello_bass: list[NoteEvent] = []
    brass_sfz: list[NoteEvent] = []
    choir_notes: list[NoteEvent] = []
    tubular_bells: list[NoteEvent] = []
    timpani_notes: list[NoteEvent] = []
    orch_hits: list[NoteEvent] = []

    supersaw_notes: list[NoteEvent] = []
    sub_bass_notes: list[NoteEvent] = []
    reese_bass_notes: list[NoteEvent] = []
    trance_arp_notes: list[NoteEvent] = []

    kick_notes: list[NoteEvent] = []
    kit_notes: list[NoteEvent] = []

    voicings_mid = voice_lead(chords, register=(52, 72), voices=3)
    voicings_hi = voice_lead(chords, register=(64, 81), voices=3)

    # =========================================================================
    # 1. INTRO (Bars 0-7, F Minor, Half-time 91.75 BPM feel over F pedal)
    # =========================================================================
    for bar in range(INTRO_BAR, VERSE1_BAR):
        t0 = b(bar, 0.0)
        ch = chords[bar]
        v_mid = voicings_mid[bar]
        # Dark F tonic pedal in Cello & Contrabass
        cello_bass.append(
            NoteEvent(
                pitch="F2", start_beat=t0, duration_beats=3.9, velocity=72 + bar * 3
            )
        )
        cello_bass.append(
            NoteEvent(
                pitch="F3", start_beat=t0, duration_beats=3.9, velocity=64 + bar * 3
            )
        )
        # Gothic Choir Pad
        for vp in v_mid:
            choir_notes.append(
                NoteEvent(
                    pitch=vp, start_beat=t0, duration_beats=3.9, velocity=58 + bar * 4
                )
            )
        # Sparse, solemn cathedral piano arpeggios & high-mid motif
        arp_pitches = (
            [note_to_midi("F3")] + [p for p in v_mid] + [v_mid[0] + 12, v_mid[2] + 12]
        )
        if bar < 7:
            # Half-time 8th/quarter sparse broken chord
            piano_strict.append(
                NoteEvent(
                    pitch="F2", start_beat=t0, duration_beats=3.5, velocity=76 + bar * 3
                )
            )
            for idx, step in enumerate([0.0, 0.5, 1.0, 2.0, 2.5, 3.0]):
                p = arp_pitches[idx % len(arp_pitches)]
                piano_strict.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t0 + step,
                        duration_beats=1.6,
                        velocity=68 + bar * 3 + (8 if idx in (0, 3) else 0),
                    )
                )
        else:
            # Bar 7: dramatic C7 climb -> Tubular Bell on beat 3.0 -> 1/8 bar silence (beats 3.5-4.0)
            for idx, p_name in enumerate(["C4", "E4", "G4", "Bb4", "C5", "E5"]):
                piano_strict.append(
                    NoteEvent(
                        pitch=p_name,
                        start_beat=t0 + idx * 0.5,
                        duration_beats=0.8,
                        velocity=86 + idx * 5,
                    )
                )
            tubular_bells.append(
                NoteEvent(
                    pitch="F5", start_beat=t0 + 3.0, duration_beats=0.45, velocity=120
                )
            )
            tubular_bells.append(
                NoteEvent(
                    pitch="C6", start_beat=t0 + 3.0, duration_beats=0.45, velocity=114
                )
            )

    # Intro high-mid solo motif (Bar 2-6)
    intro_motif = [
        (2, 0.0, "C6", 1.5, 84),
        (2, 1.5, "Db6", 0.5, 80),
        (2, 2.0, "C6", 1.0, 82),
        (2, 3.0, "Ab5", 1.0, 78),
        (3, 0.0, "G5", 2.0, 86),
        (3, 2.0, "E5", 1.8, 80),
        (4, 0.0, "F5", 1.5, 88),
        (4, 1.5, "G5", 0.5, 86),
        (4, 2.0, "Ab5", 1.0, 92),
        (4, 3.0, "C6", 1.0, 96),
        (5, 0.0, "Db6", 1.5, 100),
        (5, 1.5, "C6", 0.5, 94),
        (5, 2.0, "Bb5", 1.0, 96),
        (5, 3.0, "Ab5", 1.0, 98),
        (6, 0.0, "G5", 2.0, 102),
        (6, 2.0, "C6", 1.5, 108),
    ]
    for bar, beat_off, p_str, dur, vel in intro_motif:
        piano_strict.append(
            NoteEvent(
                pitch=p_str,
                start_beat=b(bar, beat_off),
                duration_beats=dur,
                velocity=vel,
            )
        )

    # =========================================================================
    # 2. VERSE / BUILD-UP 1 (Bars 8-23, F Minor, 183.5 BPM)
    #    Bars 8-15: Amen/DnB Breakbeat + 16th-note Virtuoso Piano (2-octave leaps)
    #    Bars 16-23: + Spiccato Strings (8ths) + Rolling Reese Bass + Snare Roll
    # =========================================================================
    for bar in range(VERSE1_BAR, CHORUS1_BAR):
        t0 = b(bar, 0.0)
        ch = chords[bar]
        root = ch.bass_note(octave=2)
        v_mid = voicings_mid[bar]
        v_hi = voicings_hi[bar]
        is_part2 = bar >= VERSE1_BAR + 8
        is_fill = bar >= CHORUS1_BAR - 2  # Bars 22-23

        # Build a 2-octave virtuoso piano broken-chord pool for this chord
        tone_pool = sorted(
            {
                v_mid[0],
                v_mid[1],
                v_mid[2],
                v_mid[0] + 12,
                v_mid[1] + 12,
                v_mid[2] + 12,
                v_hi[2] + 12,
            }
        )
        # 16th-note baroque-romantic arpeggio pattern with wide 2-octave leaps!
        leap_indices = [0, 2, 4, 6, 5, 3, 1, 4, 2, 5, 6, 4, 3, 5, 2, 1]
        for step in range(16):
            beat_in_bar = step * 0.25
            if bar == CHORUS1_BAR - 1 and beat_in_bar >= 3.5:
                break  # Hard Gate Mute last half-beat!
            p = tone_pool[leap_indices[step] % len(tone_pool)]
            # Wide octave leap accent on beats 0.0, 1.5, 2.0, 3.0 (hemiola flavor)
            is_peak = step in (0, 3, 6, 10, 12)
            vel = metric_vel(
                beat_in_bar, is_melody_peak=is_peak, base=94 if not is_part2 else 100
            )
            piano_strict.append(
                NoteEvent(
                    pitch=p,
                    start_beat=t0 + beat_in_bar,
                    duration_beats=0.23,
                    velocity=vel,
                )
            )

        # Left hand staccato bass & offbeat octave punctuation
        lh_steps = [
            (0.0, root, 114),
            (0.75, root + 12, 92),
            (1.5, root + 7, 102),
            (2.0, root, 110),
            (2.5, root + 12, 96),
            (3.25, root + 7, 94),
        ]
        for beat_off, p, vel in lh_steps:
            if bar == CHORUS1_BAR - 1 and beat_off >= 3.5:
                continue
            piano_strict.append(
                NoteEvent(
                    pitch=p, start_beat=t0 + beat_off, duration_beats=0.22, velocity=vel
                )
            )

        # Bars 16-23: Urgent 8th-note Spiccato Strings + Rolling Reese & Sub Bass
        if is_part2:
            for s8 in range(8):
                bt = s8 * 0.5
                if bar == CHORUS1_BAR - 1 and bt >= 3.5:
                    break
                spic_vel = 108 if s8 % 2 == 0 else 88
                for vp in v_mid:
                    strings_spiccato.append(
                        NoteEvent(
                            pitch=vp,
                            start_beat=t0 + bt,
                            duration_beats=0.22,
                            velocity=spic_vel,
                        )
                    )
            # Rolling Reese Bass & Sub Bass
            if not is_fill:
                for s8 in range(8):
                    bt = s8 * 0.5
                    reese_bass_notes.append(
                        NoteEvent(
                            pitch=root + 12,
                            start_beat=t0 + bt,
                            duration_beats=0.44,
                            velocity=106 if s8 % 2 == 0 else 90,
                        )
                    )
                sub_bass_notes.append(
                    NoteEvent(
                        pitch=root, start_beat=t0, duration_beats=3.85, velocity=112
                    )
                )
            else:
                # Bars 22-23: driving 16th bass build
                for s4 in range(4):
                    if bar == CHORUS1_BAR - 1 and s4 >= 3:
                        break
                    reese_bass_notes.append(
                        NoteEvent(
                            pitch=root + 12,
                            start_beat=t0 + s4,
                            duration_beats=0.85,
                            velocity=114,
                        )
                    )

        # Amen / DnB Hybrid Breakbeat Kit (Bars 8-21)
        if not is_fill:
            # Kick pattern: classic fast DnB / Amen syncopation (0.0, 2.5, occasional 0.5 / 3.5)
            kick_beats = [0.0, 2.5] if bar % 2 == 0 else [0.0, 0.5, 2.5]
            for kb in kick_beats:
                kick_notes.append(
                    NoteEvent(
                        pitch=PAD_KICK_DNB,
                        start_beat=t0 + kb,
                        duration_beats=0.3,
                        velocity=118,
                    )
                )
            # High-pitched crisp Snare on 1.0, 3.0 + ghost snares on 1.75, 2.25, 3.75
            for sb, sv in [
                (1.0, 122),
                (1.75, 76),
                (2.25, 74),
                (3.0, 124),
                (3.75, 82 if bar % 2 == 1 else 70),
            ]:
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_SNARE_HI,
                        start_beat=t0 + sb,
                        duration_beats=0.22,
                        velocity=sv,
                    )
                )
            # Rapid 16th-note Hi-hats + Ride in part 2
            for s16 in range(16):
                bt = s16 * 0.25
                if s16 % 4 == 2 and is_part2:
                    kit_notes.append(
                        NoteEvent(
                            pitch=PAD_OHH,
                            start_beat=t0 + bt,
                            duration_beats=0.22,
                            velocity=92,
                        )
                    )
                else:
                    kit_notes.append(
                        NoteEvent(
                            pitch=PAD_CHH,
                            start_beat=t0 + bt,
                            duration_beats=0.14,
                            velocity=96 if s16 % 2 == 0 else 72,
                        )
                    )
            if is_part2:
                for s8 in range(8):
                    kit_notes.append(
                        NoteEvent(
                            pitch=PAD_RIDE,
                            start_beat=t0 + s8 * 0.5,
                            duration_beats=0.45,
                            velocity=86,
                        )
                    )
            if bar in (VERSE1_BAR, VERSE1_BAR + 8):
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_CRASH, start_beat=t0, duration_beats=2.0, velocity=122
                    )
                )
        else:
            # Bars 22-23: Accelerating Snare Roll (16th -> 32nd notes)
            if bar == CHORUS1_BAR - 2:
                for s16 in range(16):
                    kit_notes.append(
                        NoteEvent(
                            pitch=PAD_SNARE_HI,
                            start_beat=t0 + s16 * 0.25,
                            duration_beats=0.16,
                            velocity=86 + s16 * 2,
                        )
                    )
                    if s16 % 4 == 0:
                        kick_notes.append(
                            NoteEvent(
                                pitch=PAD_KICK_HC,
                                start_beat=t0 + s16 * 0.25,
                                duration_beats=0.25,
                                velocity=110,
                            )
                        )
            else:
                # Bar 23: 32nd-note snare machine-gun until beat 3.5 -> Hard Gate Mute!
                for s32 in range(28):
                    kit_notes.append(
                        NoteEvent(
                            pitch=PAD_SNARE_HI,
                            start_beat=t0 + s32 * 0.125,
                            duration_beats=0.10,
                            velocity=min(127, 96 + s32),
                        )
                    )
                    if s32 % 4 == 0:
                        kit_notes.append(
                            NoteEvent(
                                pitch=PAD_CLAP,
                                start_beat=t0 + s32 * 0.125,
                                duration_beats=0.15,
                                velocity=108,
                            )
                        )

    # =========================================================================
    # 3. CHORUS 1 / DROP 1 (Bars 24-39, F Minor, 183.5 BPM — Hardcore 4/4 Tutti!)
    # =========================================================================
    ch1_melody = build_chorus_theme(CHORUS1_BAR, transpose=0, octave_boost=0)
    for pitch, st, dur, vel in ch1_melody:
        # Skip Bar 39 beats 2..4 so we can insert the blistering descending chromatic run!
        if st >= b(CHORUS1_BAR + 15, 2.0):
            continue
        # Piano Octave Unison!
        piano_strict.append(
            NoteEvent(pitch=pitch, start_beat=st, duration_beats=dur, velocity=vel)
        )
        piano_strict.append(
            NoteEvent(
                pitch=pitch - 12,
                start_beat=st,
                duration_beats=dur,
                velocity=max(96, vel - 10),
            )
        )
        # Supersaw Lead doubling
        supersaw_notes.append(
            NoteEvent(
                pitch=pitch, start_beat=st, duration_beats=dur, velocity=min(124, vel)
            )
        )
        # 1st Violins Legato doubling
        strings_legato.append(
            NoteEvent(
                pitch=pitch,
                start_beat=st,
                duration_beats=dur + 0.05,
                velocity=min(120, vel - 4),
            )
        )

    # Bar 39 beats 2.0..4.0: Blistering descending chromatic run (16th-note triplets!)
    chrom_start = note_to_midi("G6")
    for idx in range(12):
        piano_strict.append(
            NoteEvent(
                pitch=chrom_start - idx,
                start_beat=b(CHORUS1_BAR + 15, 2.0 + idx / 6.0),
                duration_beats=0.16,
                velocity=118 + (idx % 3) * 3,
            )
        )
        piano_strict.append(
            NoteEvent(
                pitch=chrom_start - 12 - idx,
                start_beat=b(CHORUS1_BAR + 15, 2.0 + idx / 6.0),
                duration_beats=0.16,
                velocity=110,
            )
        )

    for bar in range(CHORUS1_BAR, BRIDGE_BAR):
        t0 = b(bar, 0.0)
        ch = chords[bar]
        root = ch.bass_note(octave=2)
        v_mid = voicings_mid[bar]
        # Piano inner chord fills + driving left-hand octaves
        for beat_off in (0.0, 1.0, 2.0, 3.0):
            piano_strict.append(
                NoteEvent(
                    pitch=root,
                    start_beat=t0 + beat_off,
                    duration_beats=0.45,
                    velocity=116 if beat_off in (0.0, 2.0) else 104,
                )
            )
            piano_strict.append(
                NoteEvent(
                    pitch=root + 12,
                    start_beat=t0 + beat_off + 0.5,
                    duration_beats=0.35,
                    velocity=92,
                )
            )
            for vp in v_mid[:2]:
                piano_strict.append(
                    NoteEvent(
                        pitch=vp,
                        start_beat=t0 + beat_off + 0.5,
                        duration_beats=0.35,
                        velocity=88,
                    )
                )

        # Four-on-the-floor Hardcore Kick + Offbeat Open Hi-hat + Layered Clap/Snare on 2 & 4
        for beat_i in range(4):
            kick_notes.append(
                NoteEvent(
                    pitch=PAD_KICK_HC,
                    start_beat=t0 + beat_i,
                    duration_beats=0.35,
                    velocity=127,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_OHH,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.38,
                    velocity=108,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CHH,
                    start_beat=t0 + beat_i + 0.25,
                    duration_beats=0.14,
                    velocity=78,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CHH,
                    start_beat=t0 + beat_i + 0.75,
                    duration_beats=0.14,
                    velocity=82,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_RIDE,
                    start_beat=t0 + beat_i,
                    duration_beats=0.48,
                    velocity=86,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_RIDE,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.48,
                    velocity=80,
                )
            )
        for beat_sn in (1.0, 3.0):
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_SNARE_HI,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.28,
                    velocity=124,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CLAP,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.28,
                    velocity=120,
                )
            )
        if (bar - CHORUS1_BAR) % 4 == 0:
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CRASH, start_beat=t0, duration_beats=2.5, velocity=125
                )
            )
            orch_hits.append(
                NoteEvent(
                    pitch=root + 12, start_beat=t0, duration_beats=1.2, velocity=118
                )
            )

        # Layered Bass: Pure Sub (40-90Hz) + Detuned Rolling Reese (100-500Hz)
        sub_bass_notes.append(
            NoteEvent(pitch=root, start_beat=t0, duration_beats=3.9, velocity=122)
        )
        for s8 in range(8):
            reese_bass_notes.append(
                NoteEvent(
                    pitch=root + 12,
                    start_beat=t0 + s8 * 0.5,
                    duration_beats=0.46,
                    velocity=114 if s8 % 2 == 0 else 98,
                )
            )

        # French Horns & Trombones sfz heavy accents on chord changes
        brass_sfz.append(
            NoteEvent(pitch=root + 12, start_beat=t0, duration_beats=1.4, velocity=118)
        )
        brass_sfz.append(
            NoteEvent(pitch=v_mid[0], start_beat=t0, duration_beats=1.4, velocity=114)
        )
        brass_sfz.append(
            NoteEvent(pitch=v_mid[2], start_beat=t0, duration_beats=1.4, velocity=112)
        )

        # Strings spiccato rhythmic propulsion + Choir Pad
        for s8 in range(8):
            strings_spiccato.append(
                NoteEvent(
                    pitch=v_mid[s8 % len(v_mid)],
                    start_beat=t0 + s8 * 0.5,
                    duration_beats=0.22,
                    velocity=98 if s8 % 2 == 0 else 82,
                )
            )
        for vp in v_mid:
            choir_notes.append(
                NoteEvent(pitch=vp + 12, start_beat=t0, duration_beats=3.9, velocity=86)
            )

        # 32nd-note background Trance Gate Arp notes (gated via DSP later)
        for s4 in range(4):
            trance_arp_notes.append(
                NoteEvent(
                    pitch=v_hi[s4 % len(v_hi)],
                    start_beat=t0 + s4,
                    duration_beats=0.98,
                    velocity=92,
                )
            )

    # =========================================================================
    # 4. BRIDGE / BREAKDOWN (Bars 40-55, D Minor, Neapolitan 6th Eb/G!)
    #    Bars 40-47: Extreme Space — Solo Grand Piano (Rubato ±12ms + CC64)
    #    Bars 48-55: + Solo Violin Counterpoint + Chamber Strings + Quiet Trance Pulse
    # =========================================================================
    for bar in range(BRIDGE_BAR, BUILD2_BAR):
        t0 = b(bar, 0.0)
        ch = chords[bar]
        bass = ch.bass_note(octave=2)
        chord_root = 36 + ch.root_pc
        v_mid = voicings_mid[bar]
        piano_bridge_pedal_beats.append(t0)

        # Chopin Nocturne-style wide left-hand flowing 8th-note arpeggios
        # Keep slash bass on beat 0 while deriving fifth/octave from the chord root (e.g. Eb/G -> G2, Bb2, Eb3)
        fifth = chord_root + 7
        if fifth <= bass:
            fifth += 12
        oct_root = chord_root + 12
        lh_arp = [
            bass,
            fifth,
            oct_root,
            v_mid[0],
            v_mid[1],
            v_mid[2],
            v_mid[1],
            v_mid[0],
        ]
        for idx, p in enumerate(lh_arp):
            vel = 62 if idx == 0 else (50 + (idx % 3) * 4)
            piano_bridge.append(
                NoteEvent(
                    pitch=p,
                    start_beat=t0 + idx * 0.5,
                    duration_beats=0.65,
                    velocity=vel,
                )
            )

        # Bars 48-55: Chamber strings warmth + very quiet Filtered Trance Pulse
        if bar >= BRIDGE_BAR + 8:
            cello_bass.append(
                NoteEvent(
                    pitch=root + 12, start_beat=t0, duration_beats=3.9, velocity=66
                )
            )
            for vp in v_mid[:2]:
                strings_legato.append(
                    NoteEvent(pitch=vp, start_beat=t0, duration_beats=3.9, velocity=62)
                )
            # Quiet Trance Pulse (sustained chord that gets trance-gated + LPF'd)
            trance_arp_notes.append(
                NoteEvent(
                    pitch=v_mid[0] + 12, start_beat=t0, duration_beats=3.9, velocity=54
                )
            )
            trance_arp_notes.append(
                NoteEvent(
                    pitch=v_mid[2] + 12, start_beat=t0, duration_beats=3.9, velocity=50
                )
            )

    # Bridge Piano Right-Hand Lyrical Variation in D Minor (with Neapolitan Eb color!)
    bridge_rh = [
        # Bars 40-43: Dm - Eb (Neapolitan!) - C - Dm
        (0, 0.0, "A5", 1.5, 76),
        (0, 1.5, "Bb5", 0.5, 72),
        (0, 2.0, "A5", 1.0, 74),
        (0, 3.0, "F5", 1.0, 68),
        (1, 0.0, "G5", 1.5, 78),
        (1, 1.5, "Eb5", 1.0, 74),
        (1, 2.5, "Bb5", 1.5, 80),  # Neapolitan Eb!
        (2, 0.0, "G5", 1.5, 74),
        (2, 1.5, "F5", 0.5, 70),
        (2, 2.0, "E5", 1.5, 72),
        (2, 3.5, "G5", 0.5, 68),
        (3, 0.0, "F5", 2.0, 74),
        (3, 2.0, "D5", 1.5, 66),
        # Bars 44-47: Dm - D7 - Gm - A7
        (4, 0.0, "A5", 1.0, 78),
        (4, 1.0, "D6", 1.5, 84),
        (4, 2.5, "C6", 0.5, 76),
        (4, 3.0, "A5", 1.0, 74),
        (5, 0.0, "F#5", 1.5, 80),
        (5, 1.5, "A5", 0.5, 76),
        (5, 2.0, "C6", 1.5, 82),
        (5, 3.5, "A5", 0.5, 74),
        (6, 0.0, "Bb5", 1.5, 84),
        (6, 1.5, "A5", 0.5, 78),
        (6, 2.0, "G5", 1.0, 76),
        (6, 3.0, "D5", 1.0, 70),
        (7, 0.0, "E5", 1.5, 76),
        (7, 1.5, "G5", 0.5, 74),
        (7, 2.0, "C#5", 1.8, 72),
        # Bars 48-55: Emotional swell with Solo Violin Counterpoint
        (8, 0.0, "A5", 1.5, 84),
        (8, 1.5, "Bb5", 0.5, 80),
        (8, 2.0, "A5", 1.0, 82),
        (8, 3.0, "F5", 1.0, 78),
        (9, 0.0, "G5", 1.5, 86),
        (9, 1.5, "Bb5", 1.0, 88),
        (9, 2.5, "Eb6", 1.5, 92),  # High Neapolitan Eb6!
        (10, 0.0, "D6", 1.0, 86),
        (10, 1.0, "C6", 1.0, 84),
        (10, 2.0, "G5", 1.5, 80),
        (10, 3.5, "A5", 0.5, 78),
        (11, 0.0, "F5", 2.0, 82),
        (11, 2.0, "A5", 1.5, 84),
        (12, 0.0, "D6", 1.5, 90),
        (12, 1.5, "C6", 0.5, 86),
        (12, 2.0, "Bb5", 1.0, 88),
        (12, 3.0, "A5", 1.0, 86),
        (13, 0.0, "G5", 1.5, 88),
        (13, 1.5, "A5", 0.5, 86),
        (13, 2.0, "Bb5", 1.5, 92),
        (13, 3.5, "D6", 0.5, 90),
        (14, 0.0, "C#6", 1.5, 94),
        (14, 1.5, "Bb5", 0.5, 88),
        (14, 2.0, "G5", 1.0, 88),
        (14, 3.0, "E5", 1.0, 86),
        (15, 0.0, "A5", 2.0, 96),
        (15, 2.0, "C#6", 1.8, 102),
    ]
    for bar_off, bt, p_str, dur, vel in bridge_rh:
        piano_bridge.append(
            NoteEvent(
                pitch=p_str,
                start_beat=b(BRIDGE_BAR + bar_off, bt),
                duration_beats=dur,
                velocity=vel,
            )
        )

    # Solo Violin Counterpoint (Bars 48-55) — contrary motion answering the piano!
    solo_vln_line = [
        (8, 1.0, "F5", 2.0, 76),
        (8, 3.0, "E5", 1.0, 74),
        (9, 0.0, "Eb5", 2.0, 80),
        (9, 2.0, "G5", 2.0, 84),
        (10, 0.0, "E5", 2.0, 78),
        (10, 2.0, "C5", 2.0, 76),
        (11, 0.0, "D5", 2.5, 80),
        (11, 2.5, "F5", 1.5, 82),
        (12, 0.0, "A5", 2.0, 86),
        (12, 2.0, "F5", 2.0, 84),
        (13, 0.0, "D5", 1.5, 84),
        (13, 1.5, "G5", 2.5, 90),
        (14, 0.0, "G5", 2.0, 92),
        (14, 2.0, "Bb5", 2.0, 96),
        (15, 0.0, "A5", 2.0, 98),
        (15, 2.0, "E6", 1.9, 104),
    ]
    for bar_off, bt, p_str, dur, vel in solo_vln_line:
        solo_violin.append(
            NoteEvent(
                pitch=p_str,
                start_beat=b(BRIDGE_BAR + bar_off, bt),
                duration_beats=dur,
                velocity=vel,
            )
        )

    # Humanize Bridge Piano with ±12ms micro-timing rubato feel!
    piano_bridge = (
        Pattern(notes=piano_bridge)
        .humanize(timing_beats=0.036, velocity_range=6, seed=42)
        .notes
    )  # ±12ms @ 183.5 BPM

    # =========================================================================
    # 5. BUILD-UP 2 (Bars 56-67, 12 bars: Chromatic Ascending Sequence -> C#7)
    #    16th-note Triplets (6 notes/beat) + Interlocking Hands + Timpani/Snare/Tremolo Rolls
    #    Bar 67 Beat 3.0-4.0: Total Silence (1/4 bar vacuum cut!)
    # =========================================================================
    for bar in range(BUILD2_BAR, CLIMAX_BAR):
        t0 = b(bar, 0.0)
        prog = (bar - BUILD2_BAR) / 11.0  # 0.0 -> 1.0 crescendo
        ch = chords[bar]
        root = ch.bass_note(octave=2)
        v_mid = voicings_mid[bar]
        v_hi = voicings_hi[bar]

        # Build 6-note interlocking triplet pool rising chromatically with each bar!
        trip_pool = [v_mid[0], v_mid[1], v_mid[2], v_hi[0], v_hi[1], v_hi[2]]
        max_trips = (
            24 if bar < CLIMAX_BAR - 1 else 18
        )  # Stop at beat 3.0 on Bar 67 for 1-beat Total Silence!
        for k in range(max_trips):
            bt = k / 6.0
            p = trip_pool[k % 6] + (12 if (k // 6) % 2 == 1 and prog > 0.45 else 0)
            vel = int(84 + prog * 38) + (12 if k % 6 == 0 else (6 if k % 3 == 0 else 0))
            piano_strict.append(
                NoteEvent(
                    pitch=p,
                    start_beat=t0 + bt,
                    duration_beats=0.16,
                    velocity=min(127, vel),
                )
            )
            # Alternating left-hand interlocking octave hits on every beat
            if k % 6 == 0:
                piano_strict.append(
                    NoteEvent(
                        pitch=root + 12,
                        start_beat=t0 + bt,
                        duration_beats=0.25,
                        velocity=min(127, int(94 + prog * 32)),
                    )
                )

        # Bar 67 beat 2.75: Massive C#7 slam right before 1-beat silence!
        if bar == CLIMAX_BAR - 1:
            for p_name in ["C#3", "C#4", "F4", "G#4", "B4", "F5", "C#6"]:
                piano_strict.append(
                    NoteEvent(
                        pitch=p_name,
                        start_beat=t0 + 2.5,
                        duration_beats=0.48,
                        velocity=127,
                    )
                )
            orch_hits.append(
                NoteEvent(
                    pitch="C#4", start_beat=t0 + 2.5, duration_beats=0.48, velocity=127
                )
            )
            brass_sfz.append(
                NoteEvent(
                    pitch="C#4", start_beat=t0 + 2.5, duration_beats=0.48, velocity=127
                )
            )
            brass_sfz.append(
                NoteEvent(
                    pitch="G#4", start_beat=t0 + 2.5, duration_beats=0.48, velocity=125
                )
            )
            tubular_bells.append(
                NoteEvent(
                    pitch="C#6", start_beat=t0 + 2.5, duration_beats=0.48, velocity=124
                )
            )

        # Tremolo Strings rising with crescendo
        trem_dur = 3.9 if bar < CLIMAX_BAR - 1 else 2.95
        for vp in v_hi:
            strings_tremolo.append(
                NoteEvent(
                    pitch=vp,
                    start_beat=t0,
                    duration_beats=trem_dur,
                    velocity=int(72 + prog * 52),
                )
            )

        # Timpani Roll (16th-note rolls intensifying)
        n_timp = 16 if bar < CLIMAX_BAR - 1 else 12
        for s16 in range(n_timp):
            timpani_notes.append(
                NoteEvent(
                    pitch=root,
                    start_beat=t0 + s16 * 0.25,
                    duration_beats=0.24,
                    velocity=int(68 + prog * 56),
                )
            )

        # Accelerating Snare Roll (8ths -> 16ths -> 32nds)
        if bar < BUILD2_BAR + 4:
            for s8 in range(8):
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_SNARE_HI,
                        start_beat=t0 + s8 * 0.5,
                        duration_beats=0.2,
                        velocity=int(72 + prog * 30),
                    )
                )
        elif bar < BUILD2_BAR + 8:
            for s16 in range(16):
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_SNARE_HI,
                        start_beat=t0 + s16 * 0.25,
                        duration_beats=0.14,
                        velocity=int(86 + prog * 30),
                    )
                )
                if s16 % 4 == 0:
                    kick_notes.append(
                        NoteEvent(
                            pitch=PAD_KICK_HC,
                            start_beat=t0 + s16 * 0.25,
                            duration_beats=0.25,
                            velocity=112,
                        )
                    )
        else:
            n_s32 = 32 if bar < CLIMAX_BAR - 1 else 24
            for s32 in range(n_s32):
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_SNARE_HI,
                        start_beat=t0 + s32 * 0.125,
                        duration_beats=0.10,
                        velocity=min(127, int(102 + prog * 25)),
                    )
                )
                if s32 % 8 == 0:
                    kick_notes.append(
                        NoteEvent(
                            pitch=PAD_KICK_HC,
                            start_beat=t0 + s32 * 0.125,
                            duration_beats=0.22,
                            velocity=120,
                        )
                    )

        # Rolling Reese & Choir building tension
        reese_bass_notes.append(
            NoteEvent(
                pitch=root + 12,
                start_beat=t0,
                duration_beats=trem_dur,
                velocity=int(84 + prog * 36),
            )
        )
        for vp in v_mid:
            choir_notes.append(
                NoteEvent(
                    pitch=vp + 12,
                    start_beat=t0,
                    duration_beats=trem_dur,
                    velocity=int(68 + prog * 50),
                )
            )

    # =========================================================================
    # 6A. FINAL CHORUS / CLIMAX (Bars 68-83, 16 bars, F# Minor +1 semitone!)
    #     Direct Truck-Driver's Modulation (+1 semitone from F Minor)
    #     Second half (Bars 76-83) adds Double-kick Rolls & 32nd Breakbeat/Tom Fills!
    # =========================================================================
    climax_melody = build_chorus_theme(CLIMAX_BAR, transpose=1, octave_boost=0)
    for pitch, st, dur, vel in climax_melody:
        # Roaring Piano Octave Unison (extra bright high register!)
        piano_strict.append(
            NoteEvent(
                pitch=pitch,
                start_beat=st,
                duration_beats=dur,
                velocity=127 if vel >= 122 else vel,
            )
        )
        piano_strict.append(
            NoteEvent(
                pitch=pitch - 12,
                start_beat=st,
                duration_beats=dur,
                velocity=max(104, vel - 6),
            )
        )
        # Supersaw Lead + 1st Violins Legato full wall
        supersaw_notes.append(
            NoteEvent(pitch=pitch, start_beat=st, duration_beats=dur, velocity=126)
        )
        strings_legato.append(
            NoteEvent(
                pitch=pitch, start_beat=st, duration_beats=dur + 0.05, velocity=124
            )
        )

    for bar in range(CLIMAX_BAR, CADENZA_BAR):
        t0 = b(bar, 0.0)
        rel = bar - CLIMAX_BAR
        ch = chords[bar]
        root = ch.bass_note(octave=2)
        v_mid = voicings_mid[bar]
        v_hi = voicings_hi[bar]
        is_double_kick = rel >= 8  # Second half: double-kick rolls!
        is_fill_bar = rel in (3, 7, 11, 15)

        # Piano inner harmonic fire + driving octaves
        for beat_off in (0.0, 1.0, 2.0, 3.0):
            piano_strict.append(
                NoteEvent(
                    pitch=root,
                    start_beat=t0 + beat_off,
                    duration_beats=0.45,
                    velocity=120,
                )
            )
            piano_strict.append(
                NoteEvent(
                    pitch=root + 12,
                    start_beat=t0 + beat_off + 0.5,
                    duration_beats=0.35,
                    velocity=98,
                )
            )
            for vp in v_mid[:2]:
                piano_strict.append(
                    NoteEvent(
                        pitch=vp,
                        start_beat=t0 + beat_off + 0.5,
                        duration_beats=0.35,
                        velocity=94,
                    )
                )

        # Hardcore 4/4 Kick + Double-kick Rolls in second half
        for beat_i in range(4):
            kick_notes.append(
                NoteEvent(
                    pitch=PAD_KICK_HC,
                    start_beat=t0 + beat_i,
                    duration_beats=0.32,
                    velocity=127,
                )
            )
            if is_double_kick and beat_i in (1, 3):
                kick_notes.append(
                    NoteEvent(
                        pitch=PAD_KICK_HC,
                        start_beat=t0 + beat_i + 0.5,
                        duration_beats=0.25,
                        velocity=118,
                    )
                )
                if rel >= 12 and beat_i == 3:
                    kick_notes.append(
                        NoteEvent(
                            pitch=PAD_KICK_HC,
                            start_beat=t0 + beat_i + 0.75,
                            duration_beats=0.20,
                            velocity=122,
                        )
                    )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_OHH,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.36,
                    velocity=112,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CHH,
                    start_beat=t0 + beat_i + 0.25,
                    duration_beats=0.14,
                    velocity=84,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CHH,
                    start_beat=t0 + beat_i + 0.75,
                    duration_beats=0.14,
                    velocity=88,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_RIDE,
                    start_beat=t0 + beat_i,
                    duration_beats=0.48,
                    velocity=92,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_RIDE,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.48,
                    velocity=86,
                )
            )

        for beat_sn in (1.0, 3.0):
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_SNARE_HI,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.28,
                    velocity=127,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CLAP,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.28,
                    velocity=124,
                )
            )

        # Every 4th bar: crazy 32nd-note Breakbeat / Tom Fill!
        if is_fill_bar:
            toms = [
                PAD_TOM_HI,
                PAD_TOM_HI,
                PAD_TOM_MID,
                PAD_TOM_MID,
                PAD_SNARE_HI,
                PAD_SNARE_HI,
                PAD_TOM_LOW,
                PAD_TOM_LOW,
            ]
            for idx, pad in enumerate(toms):
                kit_notes.append(
                    NoteEvent(
                        pitch=pad,
                        start_beat=t0 + 3.0 + idx * 0.125,
                        duration_beats=0.12,
                        velocity=min(127, 114 + idx * 2),
                    )
                )

        if rel % 4 == 0:
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CRASH, start_beat=t0, duration_beats=2.5, velocity=127
                )
            )
            orch_hits.append(
                NoteEvent(
                    pitch=root + 12, start_beat=t0, duration_beats=1.2, velocity=124
                )
            )
            tubular_bells.append(
                NoteEvent(
                    pitch="F#5" if rel % 8 == 0 else "C#6",
                    start_beat=t0,
                    duration_beats=2.5,
                    velocity=118,
                )
            )

        # Full-load Bass, Brass, Strings, Choir, 32nd Trance Arp
        sub_bass_notes.append(
            NoteEvent(pitch=root, start_beat=t0, duration_beats=3.9, velocity=126)
        )
        for s8 in range(8):
            reese_bass_notes.append(
                NoteEvent(
                    pitch=root + 12,
                    start_beat=t0 + s8 * 0.5,
                    duration_beats=0.46,
                    velocity=120 if s8 % 2 == 0 else 104,
                )
            )
        brass_sfz.append(
            NoteEvent(pitch=root + 12, start_beat=t0, duration_beats=1.5, velocity=124)
        )
        brass_sfz.append(
            NoteEvent(pitch=v_mid[0], start_beat=t0, duration_beats=1.5, velocity=120)
        )
        brass_sfz.append(
            NoteEvent(pitch=v_mid[2], start_beat=t0, duration_beats=1.5, velocity=118)
        )
        for s8 in range(8):
            strings_spiccato.append(
                NoteEvent(
                    pitch=v_mid[s8 % len(v_mid)],
                    start_beat=t0 + s8 * 0.5,
                    duration_beats=0.22,
                    velocity=106 if s8 % 2 == 0 else 90,
                )
            )
        for vp in v_hi:
            choir_notes.append(
                NoteEvent(
                    pitch=vp + 12, start_beat=t0, duration_beats=3.9, velocity=104
                )
            )  # Highest register Choir!
        for s4 in range(4):
            trance_arp_notes.append(
                NoteEvent(
                    pitch=v_hi[s4 % len(v_hi)],
                    start_beat=t0 + s4,
                    duration_beats=0.98,
                    velocity=100,
                )
            )

    # =========================================================================
    # 6B. VIRTUOSO BOSS CADENZA / 尾殺段 (Bars 84-90, F# Minor)
    #     - Bars 84-85: 4-Octave Sweeping Arpeggios
    #     - Bars 86-87: Contrary-Motion Chromatic Scales
    #     - Bars 88-89: 16th-Note Triplet Pinwheel Patterns (風車型音型)
    #     - Bar 90: Hammering High-Register Octave Hits into Bar 91 F#m Slam!
    # =========================================================================
    # F# harmonic minor scale pitches for sweeping runs
    [
        note_to_midi(p)
        for p in [
            "F#2",
            "G#2",
            "A2",
            "B2",
            "C#3",
            "D3",
            "F3",
            "F#3",
            "G#3",
            "A3",
            "B3",
            "C#4",
            "D4",
            "F4",
            "F#4",
            "G#4",
            "A4",
            "B4",
            "C#5",
            "D5",
            "F5",
            "F#5",
            "G#5",
            "A5",
            "B5",
            "C#6",
            "D6",
            "F6",
            "F#6",
            "G#6",
            "A6",
            "B6",
            "C#7",
        ]
    ]

    for bar in range(CADENZA_BAR, OUTRO_HIT_BAR):
        t0 = b(bar, 0.0)
        rel = bar - CADENZA_BAR  # 0..6
        ch = chords[bar]
        root = ch.bass_note(octave=2)
        v_mid = voicings_mid[bar]
        v_hi = voicings_hi[bar]

        if rel in (0, 1):
            # 4-Octave Sweeping Arpeggios (up & down in 16th-note triplets!)
            arp_tones = (
                [
                    note_to_midi("F#3"),
                    note_to_midi("A3"),
                    note_to_midi("C#4"),
                    note_to_midi("F#4"),
                    note_to_midi("A4"),
                    note_to_midi("C#5"),
                    note_to_midi("F#5"),
                    note_to_midi("A5"),
                    note_to_midi("C#6"),
                    note_to_midi("F#6"),
                    note_to_midi("A6"),
                    note_to_midi("C#7"),
                ]
                if rel == 0
                else [
                    note_to_midi("D3"),
                    note_to_midi("F#3"),
                    note_to_midi("A3"),
                    note_to_midi("D4"),
                    note_to_midi("F#4"),
                    note_to_midi("A4"),
                    note_to_midi("D5"),
                    note_to_midi("F#5"),
                    note_to_midi("A5"),
                    note_to_midi("D6"),
                    note_to_midi("F#6"),
                    note_to_midi("A6"),
                ]
            )
            sweep = arp_tones + arp_tones[-2:0:-1]
            for k in range(24):
                p = sweep[k % len(sweep)]
                vel = 124 if k % 6 == 0 else (106 if k % 3 == 0 else 94)
                piano_strict.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t0 + k / 6.0,
                        duration_beats=0.16,
                        velocity=vel,
                    )
                )
            for beat_i in range(4):
                piano_strict.append(
                    NoteEvent(
                        pitch=root,
                        start_beat=t0 + beat_i,
                        duration_beats=0.45,
                        velocity=122,
                    )
                )

        elif rel in (2, 3):
            # Contrary-Motion Chromatic Scales (RH climbs, LH descends, then converge!)
            rh_start = note_to_midi("E5") if rel == 2 else note_to_midi("C#6")
            lh_start = note_to_midi("E4") if rel == 2 else note_to_midi("C#5")
            direction = 1 if rel == 2 else -1
            for s16 in range(16):
                bt = s16 * 0.25
                vel = metric_vel(bt, is_melody_peak=(s16 % 4 == 0), base=104)
                piano_strict.append(
                    NoteEvent(
                        pitch=rh_start + direction * s16,
                        start_beat=t0 + bt,
                        duration_beats=0.22,
                        velocity=vel,
                    )
                )
                piano_strict.append(
                    NoteEvent(
                        pitch=lh_start - direction * s16,
                        start_beat=t0 + bt,
                        duration_beats=0.22,
                        velocity=max(92, vel - 8),
                    )
                )

        elif rel in (4, 5):
            # 16th-Note Triplet Pinwheel Patterns (風車型音型 — classic J boss chart!)
            pin_base = note_to_midi("B5") if rel == 4 else note_to_midi("F#6")
            pinwheel = [0, -3, -5, -7, -5, -3] if rel == 4 else [0, -2, -5, -7, -5, -2]
            for k in range(24):
                bt = k / 6.0
                shift = (k // 6) * (2 if rel == 4 else 1)
                p = pin_base + pinwheel[k % 6] + shift
                vel = 126 if k % 6 == 0 else (112 if k % 3 == 0 else 96)
                piano_strict.append(
                    NoteEvent(
                        pitch=p, start_beat=t0 + bt, duration_beats=0.15, velocity=vel
                    )
                )
                if k % 3 == 0:
                    piano_strict.append(
                        NoteEvent(
                            pitch=root + 12,
                            start_beat=t0 + bt,
                            duration_beats=0.22,
                            velocity=114,
                        )
                    )

        else:
            # Bar 90: Hammering High-Register Octave Hits on C#7 -> F#m!
            oct_seq = ["C#6", "D6", "F6", "G#6", "F6", "G#6", "B6", "C#7"]
            for s8, p_str in enumerate(oct_seq):
                p = note_to_midi(p_str)
                piano_strict.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t0 + s8 * 0.5,
                        duration_beats=0.45,
                        velocity=127,
                    )
                )
                piano_strict.append(
                    NoteEvent(
                        pitch=p - 12,
                        start_beat=t0 + s8 * 0.5,
                        duration_beats=0.45,
                        velocity=124,
                    )
                )
                piano_strict.append(
                    NoteEvent(
                        pitch=root,
                        start_beat=t0 + s8 * 0.5,
                        duration_beats=0.45,
                        velocity=122,
                    )
                )

        # Full-throttle Tutti Backing during Boss Cadenza
        for beat_i in range(4):
            kick_notes.append(
                NoteEvent(
                    pitch=PAD_KICK_HC,
                    start_beat=t0 + beat_i,
                    duration_beats=0.30,
                    velocity=127,
                )
            )
            kick_notes.append(
                NoteEvent(
                    pitch=PAD_KICK_HC,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.22,
                    velocity=120,
                )
            )  # Relentless double-kick!
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_OHH,
                    start_beat=t0 + beat_i + 0.5,
                    duration_beats=0.35,
                    velocity=114,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_RIDE,
                    start_beat=t0 + beat_i,
                    duration_beats=0.45,
                    velocity=96,
                )
            )
        for beat_sn in (1.0, 3.0):
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_SNARE_HI,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.25,
                    velocity=127,
                )
            )
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CLAP,
                    start_beat=t0 + beat_sn,
                    duration_beats=0.25,
                    velocity=124,
                )
            )
        if rel == 6:
            # Final 32nd-note snare/tom barrage on Bar 90 beat 3.0..4.0
            for s32 in range(8):
                kit_notes.append(
                    NoteEvent(
                        pitch=PAD_SNARE_HI,
                        start_beat=t0 + 3.0 + s32 * 0.125,
                        duration_beats=0.10,
                        velocity=127,
                    )
                )

        sub_bass_notes.append(
            NoteEvent(pitch=root, start_beat=t0, duration_beats=3.9, velocity=126)
        )
        for s8 in range(8):
            reese_bass_notes.append(
                NoteEvent(
                    pitch=root + 12,
                    start_beat=t0 + s8 * 0.5,
                    duration_beats=0.45,
                    velocity=122,
                )
            )
        for vp in v_hi:
            strings_legato.append(
                NoteEvent(
                    pitch=vp + 12, start_beat=t0, duration_beats=3.9, velocity=124
                )
            )
            choir_notes.append(
                NoteEvent(
                    pitch=vp + 12, start_beat=t0, duration_beats=3.9, velocity=110
                )
            )
            supersaw_notes.append(
                NoteEvent(
                    pitch=vp + 12, start_beat=t0, duration_beats=3.9, velocity=116
                )
            )
        brass_sfz.append(
            NoteEvent(pitch=root + 12, start_beat=t0, duration_beats=2.0, velocity=126)
        )
        brass_sfz.append(
            NoteEvent(pitch=v_mid[2], start_beat=t0, duration_beats=2.0, velocity=124)
        )
        if rel in (0, 4):
            kit_notes.append(
                NoteEvent(
                    pitch=PAD_CRASH, start_beat=t0, duration_beats=2.5, velocity=127
                )
            )

    # =========================================================================
    # 6C. FINAL OUTRO SLAM (Bar 91 Beat 1: F#m Low-Octave + Tutti + Sub Boom!)
    # =========================================================================
    t_end = b(OUTRO_HIT_BAR, 0.0)
    # Massive F#m piano chord spanning 5 octaves with natural 2.5s string decay
    for p_str in [
        "F#1",
        "F#2",
        "C#3",
        "F#3",
        "A3",
        "C#4",
        "F#4",
        "A4",
        "C#5",
        "F#5",
        "F#6",
    ]:
        piano_strict.append(
            NoteEvent(pitch=p_str, start_beat=t_end, duration_beats=4.5, velocity=127)
        )
    orch_hits.append(
        NoteEvent(pitch="F#3", start_beat=t_end, duration_beats=2.0, velocity=127)
    )
    orch_hits.append(
        NoteEvent(pitch="F#4", start_beat=t_end, duration_beats=2.0, velocity=127)
    )
    brass_sfz.append(
        NoteEvent(pitch="F#2", start_beat=t_end, duration_beats=2.2, velocity=127)
    )
    brass_sfz.append(
        NoteEvent(pitch="C#3", start_beat=t_end, duration_beats=2.2, velocity=124)
    )
    brass_sfz.append(
        NoteEvent(pitch="F#3", start_beat=t_end, duration_beats=2.2, velocity=124)
    )
    strings_legato.append(
        NoteEvent(pitch="F#5", start_beat=t_end, duration_beats=2.8, velocity=125)
    )
    strings_legato.append(
        NoteEvent(pitch="F#6", start_beat=t_end, duration_beats=2.8, velocity=127)
    )
    tubular_bells.append(
        NoteEvent(pitch="F#5", start_beat=t_end, duration_beats=3.5, velocity=127)
    )
    timpani_notes.append(
        NoteEvent(pitch="F#2", start_beat=t_end, duration_beats=2.5, velocity=127)
    )
    kick_notes.append(
        NoteEvent(
            pitch=PAD_KICK_HC, start_beat=t_end, duration_beats=0.35, velocity=127
        )
    )
    kit_notes.append(
        NoteEvent(pitch=PAD_CRASH, start_beat=t_end, duration_beats=4.0, velocity=127)
    )

    return {
        "piano_strict": piano_strict,
        "piano_bridge": piano_bridge,
        "piano_bridge_pedal_beats": piano_bridge_pedal_beats,
        "strings_legato": strings_legato,
        "strings_spiccato": strings_spiccato,
        "strings_tremolo": strings_tremolo,
        "solo_violin": solo_violin,
        "cello_bass": cello_bass,
        "brass_sfz": brass_sfz,
        "choir_notes": choir_notes,
        "tubular_bells": tubular_bells,
        "timpani_notes": timpani_notes,
        "orch_hits": orch_hits,
        "supersaw_notes": supersaw_notes,
        "sub_bass_notes": sub_bass_notes,
        "reese_bass_notes": reese_bass_notes,
        "trance_arp_notes": trance_arp_notes,
        "kick_notes": kick_notes,
        "kit_notes": kit_notes,
    }


def make_real_reverse_crash(duration_sec: float) -> AudioBuffer:
    """Create a clean, warm metallic reverse crash from crash02.ogg (no harsh white noise)."""
    raw = load_sample("drums/crash02.ogg")
    n_samples = max(64, int(duration_sec * SAMPLE_RATE))
    trimmed = raw.pad_or_trim(n_samples).data.copy()
    rev = trimmed[:, ::-1].copy()
    ramp = np.linspace(0.0, 1.0, n_samples, dtype=np.float32) ** 1.6
    rev *= ramp[np.newaxis, :]
    fade_out = min(int(0.008 * SAMPLE_RATE), n_samples // 4)
    if fade_out > 0:
        rev[:, -fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return (
        FXChain().lowpass(5800.0).highpass(260.0).process(AudioBuffer(rev, SAMPLE_RATE))
    )


def build_sfx_clips(tl: Timeline) -> list[AudioClip]:
    """Precision placement of all required SFX & Transitions (tamed noise floor, clean metallic cymbals)."""
    clips: list[AudioClip] = []

    # 1. Intro Bars 4-7: Subtle Warm Noise Riser + Real Metallic Reverse Crash leading into Bar 7.5 Silence
    place(
        clips,
        white_noise_riser(
            tl.beats_to_seconds(13.0), f_start=260.0, f_end=4800.0, q=1.0, seed=11
        ),
        b(4, 0.0),
        gain_db=-16.5,
    )
    place(
        clips,
        make_real_reverse_crash(tl.beats_to_seconds(4.0)),
        b(6, 0.0),
        gain_db=-9.0,
    )

    # 2. Bar 8 (Verse 1 drop): Sub Impact + Subtle Warm Downlifter
    place(
        clips,
        synth_sub_boom(1.6, f_start=92.0, f_end=38.0),
        b(VERSE1_BAR, 0.0),
        gain_db=-4.5,
    )
    place(
        clips,
        white_noise_downlifter(2.0, f_start=4200.0, f_end=220.0, seed=13),
        b(VERSE1_BAR, 0.0),
        gain_db=-17.5,
    )

    # 3. Bars 22-23 (Pre-Chorus 1 build): Pitch Riser + Controlled Noise Riser -> stops at 23.5 (Hard Gate Mute)
    place(
        clips,
        pitch_up_sweep(
            tl.beats_to_seconds(7.5), f_start=174.6, f_end=1396.9, vibrato_depth=0.012
        ),
        b(22, 0.0),
        gain_db=-10.0,
    )
    place(
        clips,
        white_noise_riser(
            tl.beats_to_seconds(7.5), f_start=320.0, f_end=5400.0, q=1.1, seed=14
        ),
        b(22, 0.0),
        gain_db=-15.5,
    )

    # 4. Bar 24 (Chorus 1 Explosion): Massive Sub Boom + Subtle Downlifter
    place(
        clips,
        synth_sub_boom(1.8, f_start=95.0, f_end=38.0),
        b(CHORUS1_BAR, 0.0),
        gain_db=-3.5,
    )
    place(
        clips,
        white_noise_downlifter(2.2, f_start=4800.0, f_end=220.0, seed=15),
        b(CHORUS1_BAR, 0.0),
        gain_db=-16.5,
    )

    # 5. Bar 40 (Bridge Drop-out): Deep Sub Drop + Soft Tail Downlifter
    place(
        clips,
        synth_sub_boom(2.2, f_start=88.0, f_end=38.0),
        b(BRIDGE_BAR, 0.0),
        gain_db=-5.5,
    )
    place(
        clips,
        white_noise_downlifter(2.6, f_start=3800.0, f_end=180.0, seed=16),
        b(BRIDGE_BAR, 0.0),
        gain_db=-18.0,
    )

    # 6. Bars 62-67 (Build-up 2 into Final Climax): Epic Pitch Riser + Controlled Riser + Real Reverse Crash (stops at Bar 67 beat 3.0!)
    place(
        clips,
        pitch_up_sweep(
            tl.beats_to_seconds(23.0), f_start=138.6, f_end=1480.0, vibrato_depth=0.015
        ),
        b(62, 0.0),
        gain_db=-9.5,
    )
    place(
        clips,
        white_noise_riser(
            tl.beats_to_seconds(23.0), f_start=240.0, f_end=5800.0, q=1.1, seed=17
        ),
        b(62, 0.0),
        gain_db=-14.5,
    )
    place(
        clips,
        make_real_reverse_crash(tl.beats_to_seconds(4.0)),
        b(66, 3.0),
        gain_db=-8.5,
    )

    # 7. Bar 68 (Final Climax F#m Explosion): Colossal Sub Boom + Subtle Downlifter
    place(
        clips,
        synth_sub_boom(2.0, f_start=96.0, f_end=38.0),
        b(CLIMAX_BAR, 0.0),
        gain_db=-3.0,
    )
    place(
        clips,
        white_noise_downlifter(2.4, f_start=5000.0, f_end=220.0, seed=19),
        b(CLIMAX_BAR, 0.0),
        gain_db=-16.0,
    )

    # 8. Bar 84 (Boss Cadenza Entry): Real Reverse Crash + Impact
    place(
        clips,
        make_real_reverse_crash(tl.beats_to_seconds(2.0)),
        b(83, 2.0),
        gain_db=-9.5,
    )
    place(
        clips,
        synth_sub_boom(1.5, f_start=120.0, f_end=38.0),
        b(CADENZA_BAR, 0.0),
        gain_db=-2.0,
    )

    # 9. Bar 91 Beat 1 (Final F#m Outro Slam): Ultimate Sub Boom!
    place(
        clips,
        synth_sub_boom(2.4, f_start=92.0, f_end=36.0),
        b(OUTRO_HIT_BAR, 0.0),
        gain_db=-3.0,
    )

    return clips


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/compose")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[compose] Initializing session at {BPM} BPM ({TOTAL_BARS} bars)...")
    session = Session(
        bpm=BPM,
        bars=TOTAL_BARS,
        beats_per_bar=BEATS_PER_BAR,
        title="Compose — Renaissance Hardcore (183.5 BPM, Fm -> Dm -> F#m)",
    )
    tl = session.timeline
    dur_sec = tl.bars_to_seconds(TOTAL_BARS)
    print(f"[Compose] Total render length: {dur_sec:.2f}s")

    # 1. Compose all parts
    chords = build_harmony()
    parts = build_all_parts(chords, tl)

    # 2. Load Soundbanks & Synthesizers
    print(
        "[Compose] Loading Salamander C5 Grand Piano SFZ & GeneralUser GS Orchestra..."
    )
    bundle = StudioBundle("generaluser-gs")
    sfz_piano_path = bundle.list_sfz_patches("salamander-piano")[0]
    sfz_piano = SFZInstrument(sfz_piano_path)
    sf2 = SoundFont(ensure_soundfont("generaluser-gs"))

    # Custom Hardcore Kick: DSP pitch-envelope 250Hz -> 50Hz in 30ms + soft saturation layered with bundled hardcore kick
    hc_kick_dsp = synth_hardcore_kick(
        pitch_start=250.0,
        pitch_end=50.0,
        pitch_decay=0.030,
        decay=0.20,
        click_hz=4200.0,
        click=0.95,
        drive=0.44,
        seed=77,
    )
    hc_kick_sample = load_sample("drums/kick_hardcore01.ogg").pad_or_trim(
        hc_kick_dsp.num_samples
    )
    hc_kick_layered = hc_kick_dsp.mix(hc_kick_sample, gain_db=-4.5)
    dnb_kick_sample = load_sample("drums/kick_distorted01.ogg")

    kick_kit = DrumKit(
        {
            PAD_KICK_HC: hc_kick_layered,
            PAD_KICK_DNB: dnb_kick_sample,
        }
    )

    # Breakbeat / Hybrid Kit
    snare_hi = load_sample("drums/snare_electro01.ogg").mix(
        load_sample("drums/snare_acoustic01.ogg").pad_or_trim(
            load_sample("drums/snare_electro01.ogg").num_samples
        ),
        gain_db=-3.0,
    )
    # Cleanly gain-staged & HF-tamed cymbals (replaces noisy crash01 & +3.1 dBFS clipping hihat_opened01)
    chh_clean = (
        FXChain()
        .lowpass(12000.0)
        .process(load_sample("drums/hihat_closed01.ogg"))
        .apply_gain_db(-4.5)
    )
    ohh_clean = (
        FXChain()
        .lowpass(10500.0)
        .highpass(500.0)
        .process(load_sample("drums/hihat_opened01.ogg"))
        .apply_gain_db(-10.0)
    )
    crash_clean = (
        FXChain()
        .lowpass(10200.0)
        .highpass(320.0)
        .process(load_sample("drums/crash02.ogg"))
        .apply_gain_db(-5.5)
    )
    ride_clean = (
        FXChain()
        .lowpass(10000.0)
        .highpass(450.0)
        .process(load_sample("drums/ride01.ogg"))
        .apply_gain_db(-9.5)
    )

    break_kit = DrumKit(
        {
            PAD_SNARE_HI: snare_hi,
            PAD_CLAP: load_sample("drums/clap01.ogg"),
            PAD_CHH: chh_clean,
            PAD_OHH: ohh_clean,
            PAD_CRASH: crash_clean,
            PAD_RIDE: ride_clean,
            PAD_TOM_HI: load_sample("drums/tom_hi01.ogg"),
            PAD_TOM_MID: load_sample("drums/tom_mid01.ogg"),
            PAD_TOM_LOW: load_sample("drums/tom_low01.ogg"),
        }
    )

    # 3. Render All Dry Stems via Unified Parallel Render Path
    #    - 10 SoundFont (MeltySynth) stems fan out across spawn worker processes
    #    - 2 SFZ pianos + 2 DrumKit stems render concurrently in worker threads
    #    - 4 Faust Synth stems execute safely on the main thread overlapping SF2
    print(
        "[Compose] Rendering Piano, Orchestra (SF2), Synths (Faust), and Drums in parallel..."
    )
    bridge_cc = sustain_pedal_events(
        parts["piano_bridge_pedal_beats"], release_gap_beats=0.06
    )
    trance_lpf_lane = AutomationLane.from_pairs(
        [
            (0.0, 4200.0),
            (b(BRIDGE_BAR, 0.0), 650.0),
            (b(BUILD2_BAR, 0.0), 1800.0),
            (b(CLIMAX_BAR, 0.0), 6800.0),
        ],
        curve="smooth",
    )
    drum_hpf_lane = AutomationLane.from_pairs(
        [
            (0.0, 150.0),
            (b(21, 3.5), 150.0),
            (b(23, 3.5), 620.0),
            (b(24, 0.0), 150.0),
        ],
        curve="linear",
    )

    def _post_piano_strict(buf: AudioBuffer) -> AudioBuffer:
        buf = FXChain().highpass(130.0).process(buf)
        buf = (
            FXChain()
            .lomm(mix=0.42, low_hz=220.0, high_hz=2800.0, up_ratio=3.5, down_ratio=3.0)
            .peak_eq(4200.0, gain_db=2.8, q=0.9)
            .high_shelf(7500.0, gain_db=1.8)
            .process(buf)
        )
        buf = apply_silence_window(buf, tl, b(7, 3.5), b(8, 0.0))
        buf = apply_silence_window(buf, tl, b(23, 3.5), b(24, 0.0))
        return apply_silence_window(buf, tl, b(67, 3.0), b(68, 0.0))

    def _apply_electronic_cuts(buf: AudioBuffer) -> AudioBuffer:
        buf = apply_silence_window(buf, tl, b(23, 3.5), b(24, 0.0))
        buf = apply_silence_window(buf, tl, b(67, 3.0), b(68, 0.0))
        return apply_silence_window(
            buf, tl, b(OUTRO_HIT_BAR, 1.5), b(TOTAL_BARS, 0.0), fade_ms=80.0
        )

    def _post_kit(buf: AudioBuffer) -> AudioBuffer:
        buf = (
            FXChain()
            .highpass(150.0)
            .transient_shaper(attack=0.32, sustain=-0.12)
            .high_shelf(9500.0, gain_db=-1.5)
            .lowpass(13500.0)
            .process(buf)
        )
        buf = (
            FXChain()
            .automated_filter(
                mode="highpass", cutoff_lane=drum_hpf_lane, timeline=tl, q=1.0
            )
            .process(buf)
        )
        buf = stutter_glitch(
            buf,
            start_beat=b(75, 3.5),
            duration_beats=0.5,
            timeline=tl,
            slice_note="32n",
            bits=10.0,
            sample_rate_div=2,
            mix=0.9,
        )
        buf = stutter_glitch(
            buf,
            start_beat=b(83, 3.5),
            duration_beats=0.5,
            timeline=tl,
            slice_note="32n",
            bits=10.0,
            sample_rate_div=2,
            mix=0.9,
        )
        return _apply_electronic_cuts(buf)

    stem_tasks = [
        RenderTask(
            name="piano_strict",
            instrument=sfz_piano,
            notes=parts["piano_strict"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "tail_seconds": 1.5,
                "gain": 0.92,
            },
            postprocess=_post_piano_strict,
        ),
        RenderTask(
            name="piano_bridge",
            instrument=sfz_piano,
            notes=parts["piano_bridge"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "cc_events": bridge_cc,
                "tail_seconds": 1.5,
                "gain": 0.88,
            },
        ),
        RenderTask(
            name="str_legato",
            instrument=sf2,
            notes=parts["strings_legato"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 48},
                "gain": 0.72,
            },
        ),
        RenderTask(
            name="str_spic",
            instrument=sf2,
            notes=parts["strings_spiccato"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 48},
                "gain": 0.70,
            },
        ),
        RenderTask(
            name="str_trem",
            instrument=sf2,
            notes=parts["strings_tremolo"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 44},
                "gain": 0.72,
            },
        ),
        RenderTask(
            name="solo_vln",
            instrument=sf2,
            notes=parts["solo_violin"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 40},
                "gain": 0.75,
            },
        ),
        RenderTask(
            name="cello",
            instrument=sf2,
            notes=parts["cello_bass"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 42},
                "gain": 0.76,
            },
        ),
        RenderTask(
            name="brass",
            instrument=sf2,
            notes=parts["brass_sfz"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 61},
                "gain": 0.74,
            },
        ),
        RenderTask(
            name="choir_sf2",
            instrument=sf2,
            notes=parts["choir_notes"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 52},
                "gain": 0.68,
            },
        ),
        RenderTask(
            name="bells",
            instrument=sf2,
            notes=parts["tubular_bells"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 14},
                "gain": 0.80,
            },
        ),
        RenderTask(
            name="timpani",
            instrument=sf2,
            notes=parts["timpani_notes"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 47},
                "gain": 0.85,
            },
        ),
        RenderTask(
            name="orch_hit",
            instrument=sf2,
            notes=parts["orch_hits"],
            render_kwargs={
                "timeline": tl,
                "duration_seconds": dur_sec,
                "programs": {0: 55},
                "gain": 0.85,
            },
        ),
        RenderTask(
            name="supersaw",
            instrument=Synth("lynx_supersaw", num_voices=10),
            notes=parts["supersaw_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=lambda b_in: _apply_electronic_cuts(
                FXChain()
                .highpass(180.0)
                .peak_eq(3000.0, gain_db=-4.0, q=1.1)
                .stereo_width(1.35)
                .process(b_in)
            ),
        ),
        RenderTask(
            name="sub_bass",
            instrument=Synth("sub_bass", num_voices=4),
            notes=parts["sub_bass_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=lambda b_in: _apply_electronic_cuts(
                FXChain().lowpass(105.0).mono_below(120.0).process(b_in)
            ),
        ),
        RenderTask(
            name="reese_bass",
            instrument=Synth("lynx_reese", num_voices=6),
            notes=parts["reese_bass_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=lambda b_in: _apply_electronic_cuts(
                FXChain()
                .highpass(95.0)
                .lowpass(1200.0)
                .saturate(drive_db=5.5)
                .chorus(rate_hz=0.8, depth=0.35, mix=0.32)
                .process(b_in)
            ),
        ),
        RenderTask(
            name="trance_arp",
            instrument=Synth("arp_pluck", num_voices=8),
            notes=parts["trance_arp_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=lambda b_in: _apply_electronic_cuts(
                FXChain()
                .highpass(240.0)
                .automated_filter(
                    mode="lowpass", cutoff_lane=trance_lpf_lane, timeline=tl, q=1.1
                )
                .process(trance_gate(b_in, bpm=BPM, note="32n", duty=0.52, depth=0.92))
            ),
        ),
        RenderTask(
            name="kick",
            instrument=kick_kit,
            notes=parts["kick_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=lambda b_in: _apply_electronic_cuts(
                FXChain().mono_below(120.0).saturate(drive_db=3.0).process(b_in)
            ),
        ),
        RenderTask(
            name="kit",
            instrument=break_kit,
            notes=parts["kit_notes"],
            render_kwargs={"timeline": tl, "duration_seconds": dur_sec},
            postprocess=_post_kit,
        ),
    ]
    stems = render_tasks_parallel(stem_tasks)
    clear_sfz_caches()
    piano_strict_buf = stems.pop("piano_strict")
    piano_bridge_buf = stems.pop("piano_bridge")
    str_legato_buf = stems.pop("str_legato")
    str_spic_buf = stems.pop("str_spic")
    str_trem_buf = stems.pop("str_trem")
    solo_vln_buf = stems.pop("solo_vln")
    cello_buf = stems.pop("cello")
    brass_buf = stems.pop("brass")
    choir_sf2_buf = stems.pop("choir_sf2")
    bells_buf = stems.pop("bells")
    timpani_buf = stems.pop("timpani")
    orch_hit_buf = stems.pop("orch_hit")
    supersaw_buf = stems.pop("supersaw")
    sub_bass_buf = stems.pop("sub_bass")
    reese_bass_buf = stems.pop("reese_bass")
    trance_arp_buf = stems.pop("trance_arp")
    kick_buf = stems.pop("kick")
    kit_buf = stems.pop("kit")
    del stems, stem_tasks

    # -----------------------------------------------------------------------
    # 4. Studio Console Routing: Buses, Abbey Road Auxes, Automation, Sidechain
    # -----------------------------------------------------------------------
    print(
        "[Compose] Configuring Studio Console Buses, Aux Reverbs & Sidechain Routing..."
    )

    # Shared Aux Returns (Abbey Road Reverb Trick: HPF/LPF dark lush spaces)
    session.add_aux(
        "plate",
        fx=FXChain().convolution_reverb(
            "studio_plate", mix=1.0, hp_hz=350.0, lp_hz=7200.0
        ),
        fader_db=-1.0,
    )
    session.add_aux(
        "hall",
        fx=FXChain().convolution_reverb(
            "concert_hall", mix=1.0, hp_hz=260.0, lp_hz=5800.0
        ),
        fader_db=-1.5,
    )

    # Submix Buses
    session.add_bus("kick_bus", fx=FXChain().mono_below(120.0), fader_db=0.5)
    session.add_bus(
        "drums_bus",
        fx=FXChain().compressor(
            threshold_db=-14.0, ratio=3.0, attack_ms=6.0, release_ms=65.0
        ),
        fader_db=-0.5,
    )
    session.add_bus(
        "bass_bus",
        fx=FXChain()
        .mono_below(120.0)
        .compressor(threshold_db=-16.0, ratio=3.5, attack_ms=8.0, release_ms=70.0),
        fader_db=-0.5,
    )

    # Orchestral Bus: Intro LPF sweep (400Hz -> 20kHz over Bars 4-7) + >120Hz HPF
    orch_lpf_lane = AutomationLane.from_pairs(
        [
            (0.0, 520.0),
            (b(4, 0.0), 520.0),
            (b(7, 2.5), 18500.0),
            (b(TOTAL_BARS, 0.0), 18500.0),
        ],
        curve="smooth",
    )
    session.add_bus(
        "orch_bus",
        fx=FXChain()
        .highpass(120.0)
        .automated_filter(
            mode="lowpass", cutoff_lane=orch_lpf_lane, timeline=tl, q=0.9
        ),
        fader_db=-1.0,
        sends={"hall": -9.5},
    )
    session.add_bus(
        "synth_bus", fx=FXChain().highpass(140.0), fader_db=-1.5, sends={"plate": -12.0}
    )
    session.add_bus("piano_bus", fx=FXChain(), fader_db=0.8)

    # Add Tracks with thoughtful stereo staging & dynamic contrast
    session.add_track("kick", audio=kick_buf, bus="kick_bus", trim_db=0.5, pan=0.0)
    session.add_track(
        "breakbeat_kit",
        audio=kit_buf,
        bus="drums_bus",
        trim_db=-1.2,
        pan=0.0,
        sends={"plate": -16.0},
    )

    session.add_track(
        "sub_bass", audio=sub_bass_buf, bus="bass_bus", trim_db=-1.0, pan=0.0
    )
    session.add_track(
        "reese_bass",
        audio=reese_bass_buf,
        bus="bass_bus",
        trim_db=-3.5,
        pan=0.0,
        width=1.2,
    )

    session.add_track(
        "piano_lead",
        audio=piano_strict_buf,
        bus="piano_bus",
        trim_db=1.2,
        pan=0.0,
        width=1.08,
        sends={"plate": -11.5, "hall": -17.0},
    )
    # Bridge Solo Piano gets +15% richer Hall reverb wetness, drying up toward Bar 55!
    bridge_vol = AutomationLane.from_pairs(
        [
            (0.0, 0.0),
            (b(BRIDGE_BAR, 0.0), 1.5),
            (b(BUILD2_BAR, 0.0), 0.0),
        ],
        curve="smooth",
    )
    session.add_track(
        "piano_bridge",
        audio=piano_bridge_buf,
        bus="piano_bus",
        trim_db=0.5,
        pan=0.0,
        width=1.15,
        sends={"hall": -7.0, "plate": -10.5},
        volume_automation=bridge_vol,
    )

    session.add_track(
        "strings_legato",
        audio=str_legato_buf,
        bus="orch_bus",
        trim_db=-2.8,
        pan=-0.28,
        width=1.25,
    )
    session.add_track(
        "strings_spiccato",
        audio=str_spic_buf,
        bus="orch_bus",
        trim_db=-3.5,
        pan=0.30,
        width=1.20,
    )
    session.add_track(
        "strings_tremolo",
        audio=str_trem_buf,
        bus="orch_bus",
        trim_db=-2.5,
        pan=-0.18,
        width=1.30,
    )
    session.add_track(
        "solo_violin",
        audio=solo_vln_buf,
        bus="orch_bus",
        trim_db=-1.5,
        pan=-0.22,
        sends={"hall": -8.0},
    )
    session.add_track(
        "cello_bass", audio=cello_buf, bus="orch_bus", trim_db=-3.2, pan=0.22
    )
    session.add_track(
        "brass_sfz", audio=brass_buf, bus="orch_bus", trim_db=-3.2, pan=0.18, width=1.18
    )
    session.add_track(
        "choir_pad",
        audio=choir_sf2_buf,
        bus="orch_bus",
        trim_db=-4.2,
        pan=0.0,
        width=1.35,
        sends={"hall": -7.5},
    )
    session.add_track(
        "tubular_bells",
        audio=bells_buf,
        bus="master",
        trim_db=-2.5,
        pan=0.35,
        sends={"hall": -6.0},
    )
    session.add_track(
        "timpani", audio=timpani_buf, bus="orch_bus", trim_db=-2.0, pan=-0.30
    )
    session.add_track(
        "orch_hits", audio=orch_hit_buf, bus="orch_bus", trim_db=-1.5, pan=0.0
    )

    session.add_track(
        "supersaw_lead",
        audio=supersaw_buf,
        bus="synth_bus",
        trim_db=-4.5,
        pan=0.0,
        width=1.30,
    )
    session.add_track(
        "trance_arp",
        audio=trance_arp_buf,
        bus="synth_bus",
        trim_db=-6.5,
        pan=0.12,
        width=1.25,
    )

    # SFX & Transitions Track
    sfx_clips = build_sfx_clips(tl)
    session.add_track(
        "sfx_transitions",
        clips=sfx_clips,
        bus="master",
        trim_db=-1.0,
        sends={"hall": -14.0},
    )

    # Sidechain Pumping triggered by Hardcore Kick (Ducking -4dB to -6dB, Release ~80ms!)
    session.add_sidechain(
        target="bass_bus",
        trigger="kick_bus",
        threshold_db=-25.0,
        ratio=6.5,
        attack_ms=3.0,
        release_ms=80.0,
    )
    session.add_sidechain(
        target="synth_bus",
        trigger="kick_bus",
        threshold_db=-24.0,
        ratio=4.5,
        attack_ms=4.0,
        release_ms=85.0,
    )
    session.add_sidechain(
        target="orch_bus",
        trigger="kick_bus",
        threshold_db=-23.0,
        ratio=3.5,
        attack_ms=5.0,
        release_ms=90.0,
    )

    # Master Bus: Build-up 2 subtle HPF sweep (20Hz -> 180Hz) + De-Harsh EQ + Hardcore Boss Loudness!
    master_hpf_lane = AutomationLane.from_pairs(
        [
            (0.0, 24.0),
            (b(BUILD2_BAR, 0.0), 24.0),
            (b(CLIMAX_BAR - 1, 2.5), 180.0),
            (b(CLIMAX_BAR, 0.0), 24.0),
            (b(TOTAL_BARS, 0.0), 24.0),
        ],
        curve="smooth",
    )
    session.master_fx = (
        FXChain()
        .automated_filter(
            mode="highpass", cutoff_lane=master_hpf_lane, timeline=tl, q=0.75
        )
        .peak_eq(2900.0, gain_db=-1.8, q=1.2)  # Anti-harshness ear-fatigue guard
        .high_shelf(10000.0, gain_db=-1.2)  # Keep cymbals metallic & silky without hiss
    )

    del (
        piano_strict_buf,
        piano_bridge_buf,
        str_legato_buf,
        str_spic_buf,
        str_trem_buf,
        solo_vln_buf,
        cello_buf,
        brass_buf,
        choir_sf2_buf,
        bells_buf,
        timpani_buf,
        orch_hit_buf,
        supersaw_buf,
        sub_bass_buf,
        reese_bass_buf,
        trance_arp_buf,
        kick_buf,
        kit_buf,
    )
    gc.collect()
    print(
        "[Compose] Mixing & Mastering via DawDreamer + Pedalboard Brickwall Limiter..."
    )
    bundle_out = session.render(
        out_dir=out_dir,
        target_lufs=-6.8,
        ceiling_dbtp=-0.8,
        master_look="warm_tape",
        save_bus_stems=False,
        write_report=True,
    )

    mix_wav = Path(bundle_out.mix_path)
    report = bundle_out.report
    assert report is not None
    print("\n================ AUDIO ANALYSIS REPORT ================")
    print(f"Mix WAV:         {mix_wav}")
    print(f"Duration:        {report.duration_seconds:.2f} s")
    print(f"Integrated LUFS: {report.integrated_lufs:.2f} LUFS")
    print(f"True Peak:       {report.true_peak_dbtp:.2f} dBTP")
    print(f"Crest Factor:    {report.crest_factor_db:.2f} dB")
    print(f"Stereo Corr:     {report.phase_correlation:.3f}")
    print(f"Spectral Centr.: {report.spectral_centroid_hz:.1f} Hz")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
