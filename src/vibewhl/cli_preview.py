"""Sound preview rendering for ``vibewhl preview`` and ``vibewhl sounds --preview``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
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
from vibewhl.instruments.physical_synth import PHYSICAL_PRESETS, PhysicalSynth
from vibewhl.instruments.sample_library import (
    list_wavetables,
    load_sample,
    resolve_sample,
)
from vibewhl.instruments.spectral_synth import SPECTRAL_PRESETS, SpectralSynth
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory import note_to_midi

DEFAULT_SYNTH_PREVIEW_SECONDS: float = 2.0

PreviewKind = Literal[
    "synth",
    "subtractive",
    "fm",
    "organ",
    "wavetable",
    "physical",
    "spectral",
    "drum",
    "faust_sfx",
    "foley",
    "sample",
    "drumsynth",
]


@dataclass(frozen=True)
class SoundFamilySpec:
    """Declarative specification for a sound family shared by `sounds` and `preview`."""

    namespace: str
    category: str
    label: str
    list_presets: Callable[[], list[str]]
    search_presets: Callable[[str | None], list[str]] | None = None

    def match(self, query: str | None) -> list[str]:
        if self.search_presets is not None:
            return self.search_presets(query)
        names = sorted(self.list_presets())
        if query is None:
            return names
        return [n for n in names if query in n.lower()]


def _search_drum_presets(query: str | None) -> list[str]:
    return sorted(
        name
        for name, meta in DRUM_PRESETS.items()
        if query is None
        or query in f"{name} {meta.name} {meta.category} {' '.join(meta.tags)}".lower()
    )


SOUND_FAMILIES: tuple[SoundFamilySpec, ...] = (
    SoundFamilySpec("synth", "synths", "Synths", lambda: sorted(SYNTH_PRESETS)),
    SoundFamilySpec(
        "subtractive",
        "subtractive",
        "Subtractive Synths",
        lambda: sorted(SUBTRACTIVE_PRESETS),
    ),
    SoundFamilySpec("fm", "fm", "FM Synths", lambda: sorted(FM_PRESETS)),
    SoundFamilySpec("organ", "organ", "Drawbar Organs", lambda: sorted(ORGAN_PRESETS)),
    SoundFamilySpec(
        "wavetable",
        "wavetables",
        "Bundled Wavetables",
        lambda: list(list_wavetables()),
    ),
    SoundFamilySpec(
        "physical",
        "physical",
        "Physical Synths",
        lambda: sorted(PHYSICAL_PRESETS),
    ),
    SoundFamilySpec(
        "spectral",
        "spectral",
        "Spectral Synths",
        lambda: sorted(SPECTRAL_PRESETS),
    ),
    SoundFamilySpec(
        "drum",
        "kits",
        "vibewhl Procedural Kits",
        lambda: sorted(DRUM_PRESETS),
        search_presets=_search_drum_presets,
    ),
    SoundFamilySpec("faust_sfx", "sfx", "Faust SFX", lambda: sorted(SFX_PRESETS)),
    SoundFamilySpec(
        "foley", "foley", "Procedural Foley", lambda: sorted(FOLEY_PRESETS)
    ),
)

SOUND_FAMILY_CATEGORIES: tuple[str, ...] = tuple(f.category for f in SOUND_FAMILIES)

_VALID_PREVIEW_NAMESPACES: frozenset[str] = frozenset(
    {*(f.namespace for f in SOUND_FAMILIES), "sample"}
)


@dataclass(frozen=True)
class PreviewResult:
    """Rendered audition clip with resolved sound identity and category."""

    sound_id: str
    kind: PreviewKind
    buffer: AudioBuffer
    hint: str | None = None


def parse_preview_notes(note_spec: str) -> list[int]:
    """Parse a note name (``C4``), MIDI number (``60``), or comma-separated chord (``C4,E4,G4``)."""
    raw_tokens = [tok.strip() for tok in note_spec.split(",") if tok.strip()]
    if not raw_tokens:
        raise ParameterValidationError("Note specification cannot be empty.")

    pitches: list[int] = []
    for tok in raw_tokens:
        if tok.isdigit():
            midi = int(tok)
            if not 0 <= midi <= 127:
                raise ParameterValidationError(f"MIDI note out of range 0..127: {midi}")
            pitches.append(midi)
        else:
            pitches.append(note_to_midi(tok))
    return pitches


def _build_preview_notes(
    note: str,
    duration: float | None,
) -> tuple[list[NoteEvent], Timeline, float]:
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
    return notes, tl, dur


def _trim_to_duration(buf: AudioBuffer, duration: float | None) -> AudioBuffer:
    if duration is None:
        return buf
    max_samples = round(float(duration) * SAMPLE_RATE)
    if buf.num_samples > max_samples:
        return buf.pad_or_trim(max_samples)
    return buf


def _all_family_maps() -> list[tuple[str, dict[str, str]]]:
    return [
        (fam.namespace, {k.lower(): k for k in fam.list_presets()})
        for fam in SOUND_FAMILIES
    ]


def _render_family(
    namespace: str,
    preset_name: str,
    *,
    duration: float | None,
    note: str,
    hint: str | None = None,
) -> PreviewResult:
    if namespace == "synth":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = Synth(preset_name).render(notes, timeline=tl, duration_seconds=dur)
        return PreviewResult(
            sound_id=preset_name,
            kind="synth",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "subtractive":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = SubtractiveSynth.from_preset(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="subtractive",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "fm":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = FMSynth.from_preset(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="fm",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "organ":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = DrawbarOrgan.from_preset(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="organ",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "wavetable":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = WavetableSynth(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="wavetable",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "physical":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = PhysicalSynth(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="physical",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "spectral":
        notes, tl, dur = _build_preview_notes(note, duration)
        buf = SpectralSynth(preset_name).render(
            notes, timeline=tl, duration_seconds=dur
        )
        return PreviewResult(
            sound_id=preset_name,
            kind="spectral",
            buffer=buf.pad_or_trim(round(dur * SAMPLE_RATE)),
            hint=hint,
        )
    if namespace == "drum":
        buf = _trim_to_duration(render_drum_preset(preset_name), duration)
        return PreviewResult(sound_id=preset_name, kind="drum", buffer=buf, hint=hint)
    if namespace == "faust_sfx":
        if duration is not None:
            buf = SFX.render(preset_name, duration_seconds=float(duration))
            buf = _trim_to_duration(buf, duration)
        else:
            buf = SFX.render(preset_name)
        return PreviewResult(
            sound_id=preset_name, kind="faust_sfx", buffer=buf, hint=hint
        )
    if namespace == "foley":
        buf = _trim_to_duration(render_foley(preset_name), duration)
        return PreviewResult(sound_id=preset_name, kind="foley", buffer=buf, hint=hint)
    raise LookupValidationError(f"Unsupported preview namespace '{namespace}'")


def _render_sample_query(
    query: str,
    *,
    original_id: str,
    duration: float | None,
) -> PreviewResult:
    try:
        entry = resolve_sample(query)
    except ValueError as exc:
        msg = str(exc)
        if "list_samples(" in msg:
            msg = msg.replace(
                f"Use list_samples(query={query!r}) to inspect matches.",
                f"Use `vibewhl sounds --query {query}` to inspect matches.",
            )
            if "list_samples(" in msg:
                msg = (
                    f"Ambiguous sample query '{query}'. "
                    f"Use `vibewhl sounds --query {query}` to inspect matches."
                )
        raise ParameterValidationError(msg) from exc
    except KeyError as exc:
        raise LookupValidationError(
            f"Unknown sound '{original_id}'. Not found in Faust synths ({len(SYNTH_PRESETS)}), "
            f"parameterized synths, wavetables, drums ({len(DRUM_PRESETS)}), "
            f"SFX ({len(SFX_PRESETS)}), Foley ({len(FOLEY_PRESETS)}), or bundled samples. "
            "Use `vibewhl sounds --query <term>` to search."
        ) from exc

    buf = _trim_to_duration(load_sample(entry.id), duration)
    kind: Literal["sample", "drumsynth"] = (
        "drumsynth" if entry.kind == "drumsynth" else "sample"
    )
    return PreviewResult(sound_id=entry.id, kind=kind, buffer=buf)


def render_preview(
    sound_id: str,
    *,
    duration: float | None = None,
    note: str = "C4",
) -> PreviewResult:
    """Render a short audition clip for any registry sound family or bundled sample.

    Supports explicit namespace prefixes (``synth:``, ``subtractive:``, ``fm:``,
    ``organ:``, ``wavetable:``, ``physical:``, ``spectral:``, ``drum:``,
    ``faust_sfx:``, ``foley:``, ``sample:``)
    and deterministic bare-name resolution across all sound families.
    """
    query = sound_id.strip()
    if not query:
        raise LookupValidationError("Sound ID cannot be empty.")
    if duration is not None and duration <= 0.0:
        raise ParameterValidationError(f"duration must be > 0, got {duration}")

    family_maps = _all_family_maps()

    # Explicit namespace prefix resolution
    if ":" in query:
        ns_raw, key_raw = query.split(":", 1)
        ns = ns_raw.strip().lower()
        key = key_raw.strip()
        if ns in _VALID_PREVIEW_NAMESPACES:
            if not key:
                raise LookupValidationError(
                    f"Missing sound name after namespace '{ns}:'."
                )
            if ns == "sample":
                return _render_sample_query(
                    key, original_id=sound_id, duration=duration
                )
            fmap = dict(family_maps)[ns]
            key_lower = key.lower()
            if key_lower not in fmap:
                raise LookupValidationError(
                    f"Unknown {ns} sound '{key}'. Use `vibewhl sounds --query {key}` to search."
                )
            return _render_family(ns, fmap[key_lower], duration=duration, note=note)

    key_lower = query.lower()
    matches: list[tuple[str, str]] = [
        (ns, fmap[key_lower]) for ns, fmap in family_maps if key_lower in fmap
    ]
    if matches:
        chosen_ns, chosen_name = matches[0]
        hint: str | None = None
        if len(matches) > 1:
            others = ", ".join(f"{ns}:{nm}" for ns, nm in matches[1:])
            hint = f"Also available as: {others}"
        return _render_family(
            chosen_ns,
            chosen_name,
            duration=duration,
            note=note,
            hint=hint,
        )

    return _render_sample_query(query, original_id=sound_id, duration=duration)
