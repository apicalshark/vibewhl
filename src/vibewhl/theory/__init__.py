"""Music theory, harmony, tuning, meter, voice leading, and groove primitives for vibewhl."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vibewhl.theory.events import (
        NoteEvent,
        NoteExpression,
    )
    from vibewhl.theory.groove import (
        GROOVE_PRESETS,
        RHYTHM_PATTERNS,
        GrooveTemplate,
        RhythmPattern,
        anime_piano_comp,
        apply_groove,
        arpeggiate,
        extract_groove,
        humanize_notes_grouped,
        jrock_strum_16th,
        octave_bass,
        polyrhythm_events,
        quantize_notes,
        render_rhythm_pattern,
        shape_dynamics,
        strum_chord,
        tuplet_events,
    )
    from vibewhl.theory.harmony import (
        CHORD_INTERVALS,
        MAQAM_QUARTER_TONE_CENTS,
        PROGRESSION_PRESETS,
        SCALES,
        Chord,
        Key,
        ProgressionPreset,
        blackadder_chord,
        insert_passing_diminished,
        list_progressions,
        midi_to_note,
        note_to_midi,
        pitch_class,
        tritone_substitute,
        voice_lead,
    )
    from vibewhl.theory.meter import (
        VALID_DENOMINATORS,
        AccentLevel,
        MeterChange,
        MeterChangeInput,
        MeterMap,
        PolymeterOverlay,
        default_accent_grouping,
    )
    from vibewhl.theory.tuning import (
        TUNING_PRESETS,
        KeyboardMapping,
        ParsedSCL,
        TuningSystem,
        parse_kbm,
        parse_scl,
    )

_LAZY_IMPORTS: dict[str, str] = {
    "NoteEvent": "vibewhl.theory.events",
    "NoteExpression": "vibewhl.theory.events",
    "GROOVE_PRESETS": "vibewhl.theory.groove",
    "RHYTHM_PATTERNS": "vibewhl.theory.groove",
    "GrooveTemplate": "vibewhl.theory.groove",
    "RhythmPattern": "vibewhl.theory.groove",
    "anime_piano_comp": "vibewhl.theory.groove",
    "apply_groove": "vibewhl.theory.groove",
    "arpeggiate": "vibewhl.theory.groove",
    "extract_groove": "vibewhl.theory.groove",
    "humanize_notes_grouped": "vibewhl.theory.groove",
    "jrock_strum_16th": "vibewhl.theory.groove",
    "octave_bass": "vibewhl.theory.groove",
    "polyrhythm_events": "vibewhl.theory.groove",
    "quantize_notes": "vibewhl.theory.groove",
    "render_rhythm_pattern": "vibewhl.theory.groove",
    "shape_dynamics": "vibewhl.theory.groove",
    "strum_chord": "vibewhl.theory.groove",
    "tuplet_events": "vibewhl.theory.groove",
    "CHORD_INTERVALS": "vibewhl.theory.harmony",
    "MAQAM_QUARTER_TONE_CENTS": "vibewhl.theory.harmony",
    "PROGRESSION_PRESETS": "vibewhl.theory.harmony",
    "SCALES": "vibewhl.theory.harmony",
    "Chord": "vibewhl.theory.harmony",
    "Key": "vibewhl.theory.harmony",
    "ProgressionPreset": "vibewhl.theory.harmony",
    "blackadder_chord": "vibewhl.theory.harmony",
    "insert_passing_diminished": "vibewhl.theory.harmony",
    "list_progressions": "vibewhl.theory.harmony",
    "midi_to_note": "vibewhl.theory.harmony",
    "note_to_midi": "vibewhl.theory.harmony",
    "pitch_class": "vibewhl.theory.harmony",
    "tritone_substitute": "vibewhl.theory.harmony",
    "voice_lead": "vibewhl.theory.harmony",
    "VALID_DENOMINATORS": "vibewhl.theory.meter",
    "AccentLevel": "vibewhl.theory.meter",
    "MeterChange": "vibewhl.theory.meter",
    "MeterChangeInput": "vibewhl.theory.meter",
    "MeterMap": "vibewhl.theory.meter",
    "PolymeterOverlay": "vibewhl.theory.meter",
    "default_accent_grouping": "vibewhl.theory.meter",
    "TUNING_PRESETS": "vibewhl.theory.tuning",
    "KeyboardMapping": "vibewhl.theory.tuning",
    "ParsedSCL": "vibewhl.theory.tuning",
    "TuningSystem": "vibewhl.theory.tuning",
    "parse_kbm": "vibewhl.theory.tuning",
    "parse_scl": "vibewhl.theory.tuning",
}

__all__ = [
    "CHORD_INTERVALS",
    "GROOVE_PRESETS",
    "MAQAM_QUARTER_TONE_CENTS",
    "PROGRESSION_PRESETS",
    "RHYTHM_PATTERNS",
    "SCALES",
    "TUNING_PRESETS",
    "VALID_DENOMINATORS",
    "AccentLevel",
    "Chord",
    "GrooveTemplate",
    "Key",
    "KeyboardMapping",
    "MeterChange",
    "MeterChangeInput",
    "MeterMap",
    "NoteEvent",
    "NoteExpression",
    "ParsedSCL",
    "PolymeterOverlay",
    "ProgressionPreset",
    "RhythmPattern",
    "TuningSystem",
    "anime_piano_comp",
    "apply_groove",
    "arpeggiate",
    "blackadder_chord",
    "default_accent_grouping",
    "extract_groove",
    "humanize_notes_grouped",
    "insert_passing_diminished",
    "jrock_strum_16th",
    "list_progressions",
    "midi_to_note",
    "note_to_midi",
    "octave_bass",
    "parse_kbm",
    "parse_scl",
    "pitch_class",
    "polyrhythm_events",
    "quantize_notes",
    "render_rhythm_pattern",
    "shape_dynamics",
    "strum_chord",
    "tritone_substitute",
    "tuplet_events",
    "voice_lead",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
