"""Music theory, harmony, voice leading, and groove primitives for vibewhl."""

from vibewhl.theory.groove import (
    GROOVE_PRESETS,
    GrooveTemplate,
    apply_groove,
    arpeggiate,
    shape_dynamics,
    strum_chord,
)
from vibewhl.theory.harmony import (
    CHORD_INTERVALS,
    SCALES,
    Chord,
    Key,
    midi_to_note,
    note_to_midi,
    pitch_class,
    voice_lead,
)

__all__ = [
    "CHORD_INTERVALS",
    "GROOVE_PRESETS",
    "SCALES",
    "Chord",
    "GrooveTemplate",
    "Key",
    "apply_groove",
    "arpeggiate",
    "midi_to_note",
    "note_to_midi",
    "pitch_class",
    "shape_dynamics",
    "strum_chord",
    "voice_lead",
]
