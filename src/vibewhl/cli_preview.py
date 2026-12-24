"""Sound preview rendering for ``vibewhl preview`` and ``vibewhl sounds --preview``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.instruments.drum_kit import DRUM_PRESETS, render_drum_preset
from vibewhl.instruments.faust_sfx import SFX, SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.foley import FOLEY_PRESETS, render_foley
from vibewhl.instruments.parameterized_synths import (
    FM_PRESETS,
    ORGAN_PRESETS,
    SUBTRACTIVE_PRESETS,
    DrawbarOrgan,
    FMSynth,
    SubtractiveSynth,
)
from vibewhl.instruments.sample_library import (
    list_wavetables,
    load_sample,
    resolve_sample,
)
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory import note_to_midi

DEFAULT_SYNTH_PREVIEW_SECONDS: float = 2.0

PreviewKind = Literal[
    "synth",
    "subtractive",
    "fm",
    "organ",
    "wavetable",
    "drum",
    "faust_sfx",
    "foley",
    "sample",
    "drumsynth",
]

_VALID_PREVIEW_NAMESPACES: frozenset[str] = frozenset(
    {
        "synth",
        "subtractive",
        "fm",
        "organ",
        "wavetable",
        "drum",
        "faust_sfx",
        "foley",
        "sample",
    }
)


@dataclass(frozen=True)
class PreviewResult:
    """Rendered audition clip with resolved sound identity and category."""

    sound_id: str
    kind: PreviewKind
    buffer: AudioBuffer
    alternatives: tuple[str, ...] = ()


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


def _build_preview_notes(
    note: str, duration: float | None
) -> tuple[Timeline, list[NoteEvent], float]:
    dur = float(duration) if duration is not None else DEFAULT_SYNTH_PREVIEW_SECONDS
    pitches = parse_preview_notes(note)
    tl = Timeline(bpm=120.0)
    hold_sec = max(0.1, min(dur * 0.72, dur - 0.15)) if dur > 0.25 else dur * 0.8
    hold_beats = tl.seconds_to_beats(hold_sec)
    vel = 96 if len(pitches) == 1 else 82
    notes = [
        NoteEvent(pitch=p, start_beat=0.0, duration_beats=hold_beats, velocity=vel)
        for p in pitches
    ]
    return tl, notes, dur


def _trim_optional(buf: AudioBuffer, duration: float | None) -> AudioBuffer:
    if duration is None:
        return buf
    max_samples = round(float(duration) * SAMPLE_RATE)
    if buf.num_samples > max_samples:
        return buf.pad_or_trim(max_samples)
    return buf


def _render_by_namespace(
    ns: str,
    key: str,
    *,
    duration: float | None,
    note: str,
    alternatives: tuple[str, ...] = (),
) -> PreviewResult:
    key_lower = key.lower()
    if ns == "synth":
        m = {k.lower(): k for k in SYNTH_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown Faust synth '{key}'. Use `vibewhl sounds --category synths --query <term>` to search."
            )
        preset = m[key_lower]
        tl, notes, dur = _build_preview_notes(note, duration)
        buf = Synth(preset).render(notes, timeline=tl, duration_seconds=dur)
        return PreviewResult(
            sound_id=preset,
            kind="synth",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            alternatives=alternatives,
        )
    if ns == "subtractive":
        m = {k.lower(): k for k in SUBTRACTIVE_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown subtractive synth preset '{key}'. Use `vibewhl sounds --category subtractive` to list presets."
            )
        preset = m[key_lower]
        tl, notes, dur = _build_preview_notes(note, duration)
        buf = SubtractiveSynth(preset=preset).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset,
            kind="subtractive",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            alternatives=alternatives,
        )
    if ns == "fm":
        m = {k.lower(): k for k in FM_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown FM synth preset '{key}'. Use `vibewhl sounds --category fm` to list presets."
            )
        preset = m[key_lower]
        tl, notes, dur = _build_preview_notes(note, duration)
        buf = FMSynth(preset=preset).render(notes, timeline=tl, duration_seconds=dur)
        return PreviewResult(
            sound_id=preset,
            kind="fm",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            alternatives=alternatives,
        )
    if ns == "organ":
        m = {k.lower(): k for k in ORGAN_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown organ preset '{key}'. Use `vibewhl sounds --category organ` to list presets."
            )
        preset = m[key_lower]
        tl, notes, dur = _build_preview_notes(note, duration)
        buf = DrawbarOrgan(preset=preset).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset,
            kind="organ",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            alternatives=alternatives,
        )
    if ns == "wavetable":
        wt_list = list_wavetables()
        m = {w.lower(): w for w in wt_list}
        if key_lower not in m:
            raise KeyError(
                f"Unknown wavetable '{key}'. Use `vibewhl sounds --category wavetables` to list wavetables."
            )
        wt = m[key_lower]
        tl, notes, dur = _build_preview_notes(note, duration)
        buf = WavetableSynth(wavetable=wt).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=wt,
            kind="wavetable",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            alternatives=alternatives,
        )
    if ns == "drum":
        m = {k.lower(): k for k in DRUM_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown drum preset '{key}'. Use `vibewhl sounds --category kits` to list presets."
            )
        preset = m[key_lower]
        buf = _trim_optional(render_drum_preset(preset), duration)
        return PreviewResult(
            sound_id=preset, kind="drum", buffer=buf, alternatives=alternatives
        )
    if ns == "faust_sfx":
        m = {k.lower(): k for k in SFX_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown Faust SFX preset '{key}'. Use `vibewhl sounds --category sfx` to list presets."
            )
        preset = m[key_lower]
        raw_buf = (
            SFX.render(preset, duration_seconds=float(duration))
            if duration is not None
            else SFX.render(preset)
        )
        buf = _trim_optional(raw_buf, duration)
        return PreviewResult(
            sound_id=preset, kind="faust_sfx", buffer=buf, alternatives=alternatives
        )
    if ns == "foley":
        m = {k.lower(): k for k in FOLEY_PRESETS}
        if key_lower not in m:
            raise KeyError(
                f"Unknown foley preset '{key}'. Use `vibewhl sounds --category foley` to list presets."
            )
        preset = m[key_lower]
        buf = _trim_optional(render_foley(preset), duration)
        return PreviewResult(
            sound_id=preset, kind="foley", buffer=buf, alternatives=alternatives
        )
    if ns == "sample":
        try:
            entry = resolve_sample(key)
        except ValueError as exc:
            raise ValueError(
                f"{exc} Use `vibewhl sounds --query {key}` to inspect matching sample IDs."
            ) from exc
        buf = _trim_optional(load_sample(entry.id), duration)
        kind: PreviewKind = "drumsynth" if entry.kind == "drumsynth" else "sample"
        return PreviewResult(
            sound_id=entry.id, kind=kind, buffer=buf, alternatives=alternatives
        )
    raise KeyError(
        f"Unknown preview namespace '{ns}'. Valid namespaces: "
        f"{', '.join(sorted(_VALID_PREVIEW_NAMESPACES))}."
    )


def render_preview(
    sound_id: str,
    *,
    duration: float | None = None,
    note: str = "C4",
) -> PreviewResult:
    """Render an audition clip for any synth, wavetable, drum, SFX, foley, or sample ID.

    Supports optional namespace prefixes (``synth:``, ``subtractive:``, ``fm:``,
    ``organ:``, ``wavetable:``, ``drum:``, ``faust_sfx:``, ``foley:``, ``sample:``)
    and deterministic bare-name resolution order with collision hints.
    """
    query = sound_id.strip()
    if not query:
        raise KeyError("Sound ID cannot be empty.")
    if duration is not None and duration <= 0.0:
        raise ValueError(f"duration must be > 0, got {duration}")

    if ":" in query:
        prefix, rest = query.split(":", 1)
        ns = prefix.strip().lower()
        if ns in _VALID_PREVIEW_NAMESPACES:
            return _render_by_namespace(ns, rest.strip(), duration=duration, note=note)

    key_lower = query.lower()
    ordered_tables: tuple[tuple[str, set[str]], ...] = (
        ("synth", {k.lower() for k in SYNTH_PRESETS}),
        ("subtractive", {k.lower() for k in SUBTRACTIVE_PRESETS}),
        ("fm", {k.lower() for k in FM_PRESETS}),
        ("organ", {k.lower() for k in ORGAN_PRESETS}),
        ("wavetable", {w.lower() for w in list_wavetables()}),
        ("drum", {k.lower() for k in DRUM_PRESETS}),
        ("faust_sfx", {k.lower() for k in SFX_PRESETS}),
        ("foley", {k.lower() for k in FOLEY_PRESETS}),
    )
    matched_ns = [ns for ns, keys in ordered_tables if key_lower in keys]
    if matched_ns:
        winner = matched_ns[0]
        alts = tuple(f"{ns}:{query}" for ns in matched_ns[1:])
        return _render_by_namespace(
            winner, query, duration=duration, note=note, alternatives=alts
        )

    # Fallback: bundled samples and DrumSynth `.ds` patches
    try:
        return _render_by_namespace("sample", query, duration=duration, note=note)
    except KeyError as exc:
        raise KeyError(
            f"Unknown sound '{sound_id}'. Not found in Faust synths ({len(SYNTH_PRESETS)}), "
            f"parameterized synths, wavetables, drum presets ({len(DRUM_PRESETS)}), "
            f"Faust SFX ({len(SFX_PRESETS)}), foley ({len(FOLEY_PRESETS)}), or bundled samples. "
            f"Use `vibewhl sounds --query {query}` to search."
        ) from exc
