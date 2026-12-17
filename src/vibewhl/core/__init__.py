"""Core audio buffer, timeline, pattern/playlist, and multi-track session primitives."""

from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import effect_catalog, instrument_catalog
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    ChordBlock,
    ChordLane,
    Clip,
    PatternClip,
    Playlist,
    Section,
    SectionLane,
    SectionsLane,
)
from vibewhl.core.session import Bus, RenderBundle, Session, SidechainRoute, Track
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    NoteExpression,
    PitchBendEvent,
    Timeline,
)

__all__ = [
    "SAMPLE_RATE",
    "AudioBuffer",
    "AudioClip",
    "AutomationClip",
    "AutomationLane",
    "AutomationPoint",
    "Bus",
    "CCEvent",
    "ChordBlock",
    "ChordLane",
    "Clip",
    "NoteEvent",
    "NoteExpression",
    "Pattern",
    "PatternClip",
    "PitchBendEvent",
    "Playlist",
    "RenderBundle",
    "Section",
    "SectionLane",
    "SectionsLane",
    "Session",
    "SidechainRoute",
    "Timeline",
    "Track",
    "effect_catalog",
    "instrument_catalog",
]
