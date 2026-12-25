"""Private leaf helpers shared by MIDI FX, sequencer, and pattern modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vibewhl.theory.harmony import Key

if TYPE_CHECKING:
    from vibewhl.core.timeline import NoteEvent

__all__ = [
    "_CallableNoteProcessor",
    "_SeededCallableNoteProcessor",
    "bjorklund_pattern",
    "clamp_pitch",
    "clamp_velocity",
    "resolve_key",
]


def clamp_pitch(pitch: float) -> int:
    """Clamp a MIDI pitch value to the canonical ``0..127`` integer range."""
    return max(0, min(127, round(float(pitch))))


def clamp_velocity(velocity: float) -> int:
    """Clamp a MIDI velocity value to the canonical ``1..127`` integer range."""
    return max(1, min(127, round(float(velocity))))


def resolve_key(key: Key | str, mode: str = "major") -> Key:
    """Resolve a :class:`Key` instance or string specification into a :class:`Key`."""
    if isinstance(key, Key):
        return key
    raw = str(key).strip()
    parts = raw.split(None, 1)
    if len(parts) == 2:
        return Key(parts[0], parts[1])
    return Key(raw, mode)


def bjorklund_pattern(pulses: int, steps: int, rotation: int = 0) -> list[bool]:
    """Compute a deterministic Euclidean rhythm bitmask of length ``steps``."""
    if steps <= 0:
        return []
    if pulses <= 0:
        return [False] * steps
    if pulses >= steps:
        return [True] * steps
    pattern = [((i * pulses) % steps) < pulses for i in range(steps)]
    rot = int(rotation) % steps
    if rot:
        pattern = pattern[-rot:] + pattern[:-rot]
    return pattern


class _CallableNoteProcessor:
    """Mixin delegating ``__call__(notes)`` to ``process_notes(notes)``."""

    if TYPE_CHECKING:

        def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]: ...

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


class _SeededCallableNoteProcessor:
    """Mixin delegating ``__call__(notes, *, seed=None)`` to ``process_notes``."""

    if TYPE_CHECKING:

        def process_notes(
            self,
            notes: Sequence[NoteEvent],
            *,
            seed: int | None = None,
        ) -> list[NoteEvent]: ...

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        *,
        seed: int | None = None,
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)
