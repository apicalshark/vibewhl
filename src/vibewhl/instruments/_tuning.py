"""Lightweight TuningSystem protocol and frequency helpers for Phase 4 instruments.

Designed so Phase 4 instruments (`Synth`, `SFZInstrument`, `WavetableSynth`) accept
any Phase 5 `TuningSystem` (or any custom object exposing `note_to_hz`) without
hard-coupling to a single tuning implementation.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TuningProtocol(Protocol):
    """Minimal protocol satisfied by `TuningSystem` and custom microtonal tunings."""

    def note_to_hz(self, midi_note: int, *args: Any, **kwargs: Any) -> float: ...


def validate_tuning(tuning: Any | None) -> None:
    """Validate that ``tuning`` is ``None``, satisfies ``TuningProtocol``, or is callable(midi_note)."""
    if tuning is None:
        return
    if isinstance(tuning, TuningProtocol) and callable(
        getattr(tuning, "note_to_hz", None)
    ):
        return
    if callable(tuning):
        try:
            inspect.signature(tuning).bind(60)
            return
        except ValueError:
            # Builtins/C-extensions without inspectable signatures are allowed if callable.
            return
        except TypeError as exc:
            raise TypeError(
                f"Tuning callable {tuning!r} must accept a MIDI note argument: {exc}"
            ) from exc
    raise TypeError(
        "Expected tuning satisfying TuningProtocol (.note_to_hz) or callable(midi_note)->hz, "
        f"got {type(tuning).__name__}"
    )


def _accepts_two_positional(fn: Callable[..., Any]) -> bool:
    try:
        inspect.signature(fn).bind(0, 0.0)
        return True
    except (TypeError, ValueError):
        return False


def resolve_note_hz(
    pitch: int,
    fine_pitch_cents: float = 0.0,
    tuning: TuningProtocol | Callable[[int], float] | None = None,
) -> float:
    """Resolve a MIDI note number + optional fine pitch cents into Hz.

    Supports:
    - ``tuning=None``: standard 12-TET (A4 = 440.0 Hz).
    - Object with ``note_to_hz(pitch, fine_pitch_cents)`` or ``note_to_hz(pitch)``.
    - Plain callable ``tuning(pitch) -> float`` returning Hz.
    """
    cents = float(fine_pitch_cents)
    if tuning is None:
        return 440.0 * (2.0 ** ((float(pitch) - 69.0 + cents / 100.0) / 12.0))

    if hasattr(tuning, "note_to_hz"):
        fn = tuning.note_to_hz
        if _accepts_two_positional(fn):
            return float(fn(int(pitch), cents))
        base_hz = float(fn(int(pitch)))
        return base_hz * (2.0 ** (cents / 1200.0)) if abs(cents) > 1e-9 else base_hz

    if callable(tuning):
        base_hz = float(tuning(int(pitch)))
        return base_hz * (2.0 ** (cents / 1200.0)) if abs(cents) > 1e-9 else base_hz

    raise TypeError(
        f"Expected tuning with .note_to_hz(pitch) or callable(pitch)->hz, got {type(tuning).__name__}"
    )


def hz_to_semitone_offset(target_hz: float, reference_midi: int) -> float:
    """Return exact semitone offset from 12-TET `reference_midi` to `target_hz`."""
    ref_hz = 440.0 * (2.0 ** ((float(reference_midi) - 69.0) / 12.0))
    return 12.0 * math.log2(max(1e-6, float(target_hz)) / ref_hz)
