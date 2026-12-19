"""Groove, humanization, strumming, arpeggiation, and phrase dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vibewhl.core.timeline import NoteEvent


@dataclass(frozen=True)
class GrooveTemplate:
    """Rhythmic feel defining swing, microtiming feel, and metric velocity accents."""

    name: str
    swing_16th: float = 0.0  # 0.0 = straight, 0.15 = light swing, 0.33 = triplet swing
    swing_8th: float = 0.0
    timing_jitter_beats: float = 0.008
    velocity_jitter: int = 5
    downbeat_accent: float = 1.08
    backbeat_accent: float = 1.04
    offbeat_soften: float = 0.86


GROOVE_PRESETS: dict[str, GrooveTemplate] = {
    "tight_studio": GrooveTemplate(
        name="tight_studio",
        swing_16th=0.0,
        timing_jitter_beats=0.005,
        velocity_jitter=4,
        downbeat_accent=1.08,
        backbeat_accent=1.05,
        offbeat_soften=0.88,
    ),
    "cinematic_rubato": GrooveTemplate(
        name="cinematic_rubato",
        swing_16th=0.0,
        timing_jitter_beats=0.014,
        velocity_jitter=7,
        downbeat_accent=1.12,
        backbeat_accent=0.96,
        offbeat_soften=0.82,
    ),
    "mpc_swing": GrooveTemplate(
        name="mpc_swing",
        swing_16th=0.14,
        timing_jitter_beats=0.009,
        velocity_jitter=6,
        downbeat_accent=1.10,
        backbeat_accent=1.08,
        offbeat_soften=0.80,
    ),
    "jazz_swing": GrooveTemplate(
        name="jazz_swing",
        swing_8th=0.28,
        timing_jitter_beats=0.012,
        velocity_jitter=8,
        downbeat_accent=1.04,
        backbeat_accent=1.10,
        offbeat_soften=0.84,
    ),
    "jcore_quantized": GrooveTemplate(
        name="jcore_quantized",
        swing_16th=0.0,
        swing_8th=0.0,
        timing_jitter_beats=0.001,
        velocity_jitter=2,
        downbeat_accent=1.12,
        backbeat_accent=1.08,
        offbeat_soften=0.94,
    ),
    "shibuya_bounce": GrooveTemplate(
        name="shibuya_bounce",
        swing_16th=0.10,
        timing_jitter_beats=0.006,
        velocity_jitter=5,
        downbeat_accent=1.09,
        backbeat_accent=1.06,
        offbeat_soften=0.84,
    ),
    "eurobeat_drive": GrooveTemplate(
        name="eurobeat_drive",
        swing_16th=0.0,
        timing_jitter_beats=0.002,
        velocity_jitter=3,
        downbeat_accent=1.08,
        backbeat_accent=1.10,
        offbeat_soften=0.96,
    ),
}


def apply_groove(
    notes: Sequence[NoteEvent],
    groove: str | GrooveTemplate = "tight_studio",
    *,
    beats_per_bar: int = 4,
    seed: int = 42,
) -> list[NoteEvent]:
    """Apply deterministic swing, microtiming, and metric accenting to `notes`."""
    tpl = GROOVE_PRESETS[groove] if isinstance(groove, str) else groove
    rng = np.random.default_rng(seed)
    out: list[NoteEvent] = []

    for n in notes:
        b = n.start_beat
        bar_pos = b % float(beats_per_bar)

        # Swing delay on offbeat 8ths or 16ths
        swing_shift = 0.0
        if tpl.swing_8th > 0.0:
            frac_8 = (b * 2.0) % 2.0
            if abs(frac_8 - 1.0) < 0.15:
                swing_shift += 0.5 * tpl.swing_8th
        if tpl.swing_16th > 0.0:
            frac_16 = (b * 4.0) % 2.0
            if abs(frac_16 - 1.0) < 0.15:
                swing_shift += 0.25 * tpl.swing_16th

        jitter = float(rng.uniform(-tpl.timing_jitter_beats, tpl.timing_jitter_beats))
        new_start = max(0.0, b + swing_shift + jitter)

        # Metric accenting
        accent = 1.0
        if abs(bar_pos - 0.0) < 0.08:
            accent = tpl.downbeat_accent
        elif beats_per_bar >= 4 and (abs(bar_pos - 1.0) < 0.08 or abs(bar_pos - 3.0) < 0.08):
            accent = tpl.backbeat_accent
        elif abs((b * 2.0) - round(b * 2.0)) > 0.08 or abs(bar_pos - round(bar_pos)) > 0.08:
            accent = tpl.offbeat_soften

        dv = int(rng.integers(-tpl.velocity_jitter, tpl.velocity_jitter + 1))
        new_vel = int(np.clip(round(n.velocity * accent) + dv, 1, 127))

        out.append(n.model_copy(deep=True, update={"start_beat": new_start, "velocity": new_vel}))
    return out


def strum_chord(
    pitches: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    velocity: int = 96,
    spread_beats: float = 0.06,
    direction: str = "down",
    channel: int = 0,
) -> list[NoteEvent]:
    """Turn a chord voicing into a realistic guitar/harp/piano strum with staggered onsets."""
    ordered = sorted(pitches) if direction == "down" else sorted(pitches, reverse=True)
    n = len(ordered)
    if n == 0:
        return []
    step = spread_beats / max(1, n - 1) if n > 1 else 0.0
    events: list[NoteEvent] = []
    for i, pitch in enumerate(ordered):
        dt = i * step
        # Slight natural roll-off across strings
        vel = int(np.clip(velocity - i * 2, 1, 127))
        dur = max(0.05, duration_beats - dt)
        events.append(
            NoteEvent(
                pitch=int(pitch),
                start_beat=start_beat + dt,
                duration_beats=dur,
                velocity=vel,
                channel=channel,
            )
        )
    return events


def arpeggiate(
    pitches: Sequence[int],
    start_beat: float,
    total_beats: float,
    *,
    step_beats: float = 0.25,
    pattern: str = "up",
    velocity: int = 92,
    gate: float = 0.85,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate a musical arpeggio over `pitches` across `total_beats`."""
    ordered = sorted(pitches)
    if not ordered or total_beats <= 0 or step_beats <= 0:
        return []
    if pattern == "down":
        seq = list(reversed(ordered))
    elif pattern == "updown" and len(ordered) > 2:
        seq = ordered + list(reversed(ordered[1:-1]))
    elif pattern == "broken" and len(ordered) >= 3:
        seq = [ordered[0], ordered[2], ordered[1], ordered[-1]]
    else:
        seq = ordered

    notes: list[NoteEvent] = []
    n_steps = round(total_beats / step_beats)
    for i in range(n_steps):
        t = start_beat + i * step_beats
        if t >= start_beat + total_beats - 1e-6:
            break
        p = seq[i % len(seq)]
        # Subtle pulse accent on down-steps
        vel = int(np.clip(velocity + (6 if i % len(seq) == 0 else -4), 1, 127))
        notes.append(
            NoteEvent(
                pitch=int(p),
                start_beat=t,
                duration_beats=max(0.04, step_beats * gate),
                velocity=vel,
                channel=channel,
            )
        )
    return notes


def shape_dynamics(
    notes: Sequence[NoteEvent],
    *,
    start_beat: float,
    end_beat: float,
    start_scale: float = 0.7,
    end_scale: float = 1.15,
) -> list[NoteEvent]:
    """Apply a smooth crescendo/decrescendo velocity hairpin across `[start_beat, end_beat]`."""
    span = max(1e-6, end_beat - start_beat)
    out: list[NoteEvent] = []
    for n in notes:
        if start_beat <= n.start_beat <= end_beat:
            t = (n.start_beat - start_beat) / span
            scale = start_scale + t * (end_scale - start_scale)
            vel = int(np.clip(round(n.velocity * scale), 1, 127))
        else:
            vel = n.velocity
        out.append(n.model_copy(deep=True, update={"velocity": vel}))
    return out


def octave_bass(
    bass_midi: int,
    start_beat: float,
    duration_beats: float,
    *,
    step_beats: float = 0.5,
    velocity: int = 104,
    gate: float = 0.78,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate Eurobeat / J-Core / Anisong alternating root-octave bass notes."""
    if duration_beats <= 0 or step_beats <= 0:
        return []
    notes: list[NoteEvent] = []
    n_steps = round(duration_beats / step_beats)
    for i in range(n_steps):
        t = start_beat + i * step_beats
        if t >= start_beat + duration_beats - 1e-6:
            break
        is_off = (i % 2) == 1
        pitch = int(np.clip(bass_midi + (12 if is_off else 0), 0, 127))
        vel = int(np.clip(velocity - (6 if is_off else 0), 1, 127))
        notes.append(
            NoteEvent(
                pitch=pitch,
                start_beat=t,
                duration_beats=max(0.04, step_beats * gate),
                velocity=vel,
                channel=channel,
            )
        )
    return notes


def anime_piano_comp(
    voicing: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    pattern: str = "syncopated",
    velocity: int = 94,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate J-Pop / anime piano comping rhythms over `voicing`.

    Patterns:
    - `'syncopated'`: classic J-Pop `1 — 2& — 4` rhythm (1.5 + 1.5 + 1.0 beats per 4/4 bar).
    - `'driving_8ths'`: energetic rock/idol 8th-note pulse with beat accents.
    - `'ballad_arp'`: broken chord flow across 8th notes.
    """
    ordered = sorted(int(p) for p in voicing)
    if not ordered or duration_beats <= 0:
        return []
    pat = pattern.strip().lower()
    if pat == "ballad_arp":
        return arpeggiate(
            ordered,
            start_beat=start_beat,
            total_beats=duration_beats,
            step_beats=0.5,
            pattern="updown",
            velocity=velocity,
            gate=0.92,
            channel=channel,
        )

    events: list[NoteEvent] = []
    if pat == "driving_8ths":
        step = 0.5
        n_steps = round(duration_beats / step)
        for i in range(n_steps):
            t = start_beat + i * step
            if t >= start_beat + duration_beats - 1e-6:
                break
            vel = int(np.clip(velocity + (6 if i % 4 == 0 else (-4 if i % 2 == 1 else 0)), 1, 127))
            for p in ordered:
                events.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t,
                        duration_beats=step * 0.85,
                        velocity=vel,
                        channel=channel,
                    )
                )
        return events

    # Default: 'syncopated' (1, 2&, 4 per 4-beat bar -> offsets 0.0, 1.5, 3.0)
    bar_offsets = ((0.0, 1.4, 1.05), (1.5, 1.4, 0.96), (3.0, 0.92, 0.92))
    cursor = 0.0
    while cursor < duration_beats - 1e-6:
        for off, dur, vel_scale in bar_offsets:
            t_rel = cursor + off
            if t_rel >= duration_beats - 1e-6:
                break
            clipped_dur = min(dur, duration_beats - t_rel)
            vel = int(np.clip(round(velocity * vel_scale), 1, 127))
            for p in ordered:
                events.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=start_beat + t_rel,
                        duration_beats=max(0.05, clipped_dur),
                        velocity=vel,
                        channel=channel,
                    )
                )
        cursor += 4.0
    return events


def jrock_strum_16th(
    pitches: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    velocity: int = 96,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate a syncopated 16th-note J-Rock / Vocaloid rhythm guitar/synth strum pattern."""
    ordered = sorted(int(p) for p in pitches)
    if not ordered or duration_beats <= 0:
        return []
    # 16th-note slots in one 4/4 bar: (slot_idx, direction, gate_slots, vel_scale)
    hits = (
        (0, "down", 2.5, 1.08),
        (3, "up", 1.5, 0.90),
        (5, "up", 1.0, 0.86),
        (6, "down", 1.8, 1.00),
        (8, "down", 1.8, 1.04),
        (10, "up", 1.5, 0.92),
        (12, "down", 1.0, 1.00),
        (13, "up", 1.5, 0.88),
        (15, "up", 0.9, 0.94),
    )
    events: list[NoteEvent] = []
    bar_start = 0.0
    while bar_start < duration_beats - 1e-6:
        for slot, direction, gate_slots, vscale in hits:
            t_rel = bar_start + slot * 0.25
            if t_rel >= duration_beats - 1e-6:
                break
            dur = min(gate_slots * 0.25, duration_beats - t_rel)
            vel = int(np.clip(round(velocity * vscale), 1, 127))
            events.extend(
                strum_chord(
                    ordered,
                    start_beat=start_beat + t_rel,
                    duration_beats=max(0.05, dur),
                    velocity=vel,
                    spread_beats=0.025,
                    direction=direction,
                    channel=channel,
                )
            )
        bar_start += 4.0
    return events
