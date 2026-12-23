"""Sound preview rendering for ``vibewhl preview`` and ``vibewhl sounds --preview``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.drum_kit import DRUM_PRESETS, render_drum_preset
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.sample_library import load_sample, resolve_sample
from vibewhl.theory import note_to_midi

DEFAULT_SYNTH_PREVIEW_SECONDS: float = 2.0


@dataclass(frozen=True)
class PreviewResult:
    """Rendered audition clip with resolved sound identity and category."""

    sound_id: str
    kind: Literal["synth", "drum", "sample", "drumsynth"]
    buffer: AudioBuffer


def parse_preview_notes(note_spec: str) -> list[int]:
    """Parse a note name (``C4``), MIDI number (``60``), or comma-separated chord (``C4,E4,G4``)."""
    raw_tokens = [tok.strip() for tok in note_spec.split(",") if tok.strip()]
    if not raw_tokens:
        raise ValueError("Note specification cannot be empty.")

    pitches: list[int] = []
    for tok in raw_tokens:
        if tok.isdigit():
            midi = int(tok)
            if not 0 <= midi <= 127:
                raise ValueError(f"MIDI note out of range 0..127: {midi}")
            pitches.append(midi)
        else:
            pitches.append(note_to_midi(tok))
    return pitches


def render_preview(
    sound_id: str,
    *,
    duration: float | None = None,
    note: str = "C4",
) -> PreviewResult:
    """Render a short audition clip for any Faust synth, drum preset, sample, or DrumSynth patch."""
    query = sound_id.strip()
    if not query:
        raise KeyError("Sound ID cannot be empty.")
    if duration is not None and duration <= 0.0:
        raise ValueError(f"duration must be > 0, got {duration}")

    key_lower = query.lower()

    # 1. Faust synth presets (86 synths)
    synth_map = {k.lower(): k for k in SYNTH_PRESETS}
    if key_lower in synth_map:
        preset_name = synth_map[key_lower]
        dur = float(duration) if duration is not None else DEFAULT_SYNTH_PREVIEW_SECONDS
        pitches = parse_preview_notes(note)
        tl = Timeline(bpm=120.0)
        # Hold the note(s) for ~70% of the window so the release tail rings cleanly inside `dur`
        hold_sec = max(0.1, min(dur * 0.72, dur - 0.15)) if dur > 0.25 else dur * 0.8
        hold_beats = tl.seconds_to_beats(hold_sec)
        vel = 96 if len(pitches) == 1 else 82
        notes = [
            NoteEvent(pitch=p, start_beat=0.0, duration_beats=hold_beats, velocity=vel)
            for p in pitches
        ]
        buf = Synth(preset_name).render(notes, timeline=tl, duration_seconds=dur)
        buf = buf.pad_or_trim(round(dur * SAMPLE_RATE))
        return PreviewResult(sound_id=preset_name, kind="synth", buffer=buf)

    # 2. Procedural drum presets (35 presets)
    drum_map = {k.lower(): k for k in DRUM_PRESETS}
    if key_lower in drum_map:
        preset_name = drum_map[key_lower]
        buf = render_drum_preset(preset_name)
        if duration is not None:
            max_samples = round(float(duration) * SAMPLE_RATE)
            if buf.num_samples > max_samples:
                buf = buf.pad_or_trim(max_samples)
        return PreviewResult(sound_id=preset_name, kind="drum", buffer=buf)

    # 3. Bundled audio samples and DrumSynth `.ds` patches (1,014 sounds)
    try:
        entry = resolve_sample(query)
    except KeyError as exc:
        raise KeyError(
            f"Unknown sound '{sound_id}'. Not found in Faust synths ({len(SYNTH_PRESETS)}), "
            f"procedural drum presets ({len(DRUM_PRESETS)}), or bundled samples. "
            "Use `vibewhl sounds --query <term>` to search."
        ) from exc

    buf = load_sample(entry.id)
    if duration is not None:
        max_samples = round(float(duration) * SAMPLE_RATE)
        if buf.num_samples > max_samples:
            buf = buf.pad_or_trim(max_samples)
    kind: Literal["sample", "drumsynth"] = (
        "drumsynth" if entry.kind == "drumsynth" else "sample"
    )
    return PreviewResult(sound_id=entry.id, kind=kind, buffer=buf)
