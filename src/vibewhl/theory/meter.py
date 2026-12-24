"""Odd meters, compound meters, additive Aksak groupings, and polymetric grids.

Pure-Python + Pydantic v2 module designed to embed directly into
``vibewhl.core.timeline.Timeline`` as ``meter_map: MeterMap | None = None``.

Canonical beat unit: **quarter-note beats** (matching ``Timeline.bpm``).
For example:
    - 4/4 -> 4.0 beats per bar (subdivision 1.0)
    - 3/4 -> 3.0 beats per bar (subdivision 1.0)
    - 5/4 -> 5.0 beats per bar (subdivision 1.0)
    - 6/8 -> 3.0 beats per bar (subdivision 0.5)
    - 7/8 -> 3.5 beats per bar (subdivision 0.5)
    - 9/8 -> 4.5 beats per bar (subdivision 0.5)
    - 11/16 -> 2.75 beats per bar (subdivision 0.25)
    - 12/8 -> 6.0 beats per bar (subdivision 0.5)
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from functools import cached_property
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "VALID_DENOMINATORS",
    "AccentLevel",
    "MeterChange",
    "MeterChangeInput",
    "MeterMap",
    "PolymeterOverlay",
    "default_accent_grouping",
]

AccentLevel = Literal["downbeat", "group_accent", "beat", "offbeat"]

VALID_DENOMINATORS: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32})
_EPS: float = 1e-9

# Default smart additive/compound accent groupings (sum == numerator).
_DEFAULT_GROUPINGS: dict[tuple[int, int], tuple[int, ...]] = {
    (4, 4): (2, 2),
    (3, 4): (3,),
    (5, 4): (3, 2),
    (6, 8): (3, 3),
    (7, 8): (2, 2, 3),
    (9, 8): (2, 2, 2, 3),  # Aksak; pass (3, 3, 3) explicitly for compound triple
    (11, 16): (3, 3, 3, 2),
    (12, 8): (3, 3, 3, 3),
}


def default_accent_grouping(numerator: int, denominator: int) -> tuple[int, ...]:
    """Return a musically idiomatic default accent grouping for ``numerator/denominator``."""
    if numerator < 1:
        raise ValueError(f"numerator must be >= 1, got {numerator}")
    if denominator not in VALID_DENOMINATORS:
        raise ValueError(
            f"denominator must be a power of 2 in {sorted(VALID_DENOMINATORS)}, got {denominator}"
        )

    known = _DEFAULT_GROUPINGS.get((numerator, denominator))
    if known is not None:
        return known

    if numerator <= 3:
        return (numerator,)
    if denominator in (8, 16) and numerator % 3 == 0:
        return (3,) * (numerator // 3)
    if numerator % 2 == 0:
        return (2,) * (numerator // 2)
    pairs = (numerator - 3) // 2
    return (2,) * pairs + (3,)


class MeterChange(BaseModel):
    """A time signature change taking effect at 0-indexed ``bar``."""

    model_config = ConfigDict(frozen=True)

    bar: int = Field(ge=0, description="0-indexed bar where this meter takes effect.")
    numerator: int = Field(
        ge=1, description="Number of denominator-value pulses per bar."
    )
    denominator: int = Field(
        description="Note value of one pulse (power of 2: 1, 2, 4, 8, 16, 32)."
    )
    accent_grouping: tuple[int, ...] | None = Field(
        default=None,
        description="Additive pulse grouping summing to numerator (e.g. (2, 2, 3) for 7/8).",
    )

    @field_validator("denominator")
    @classmethod
    def _validate_denominator(cls, v: int) -> int:
        if v not in VALID_DENOMINATORS:
            raise ValueError(
                f"denominator must be in {sorted(VALID_DENOMINATORS)}, got {v}"
            )
        return v

    @model_validator(mode="after")
    def _normalize_and_validate_grouping(self) -> MeterChange:
        if self.accent_grouping is None:
            resolved = default_accent_grouping(self.numerator, self.denominator)
            object.__setattr__(self, "accent_grouping", resolved)
            return self

        grouping = tuple(int(g) for g in self.accent_grouping)
        if any(g < 1 for g in grouping):
            raise ValueError(f"accent_grouping entries must be >= 1, got {grouping}")
        if sum(grouping) != self.numerator:
            raise ValueError(
                f"sum(accent_grouping) ({sum(grouping)}) must equal numerator ({self.numerator})"
            )
        object.__setattr__(self, "accent_grouping", grouping)
        return self

    @property
    def beats_per_bar(self) -> float:
        """Bar length in canonical quarter-note beats."""
        return self.numerator * (4.0 / self.denominator)

    @property
    def subdivision_beats(self) -> float:
        """Length of one denominator pulse in canonical quarter-note beats."""
        return 4.0 / self.denominator

    @property
    def accent_beat_offsets(self) -> tuple[float, ...]:
        """Quarter-note beat offsets from bar start where each accent group begins."""
        assert self.accent_grouping is not None
        sub = self.subdivision_beats
        offsets: list[float] = []
        cursor = 0
        for group_len in self.accent_grouping:
            offsets.append(cursor * sub)
            cursor += group_len
        return tuple(offsets)

    @property
    def label(self) -> str:
        """Human-readable signature label, e.g. ``'7/8'``."""
        return f"{self.numerator}/{self.denominator}"


class PolymeterOverlay(BaseModel):
    """Independent secondary meter projected across a canonical beat span."""

    model_config = ConfigDict(frozen=True)

    numerator: int = Field(ge=1)
    denominator: int
    accent_grouping: tuple[int, ...] | None = None
    phase_offset_beats: float = Field(
        default=0.0,
        description="Starting beat offset where the secondary downbeat aligns.",
    )

    @field_validator("denominator")
    @classmethod
    def _validate_denominator(cls, v: int) -> int:
        if v not in VALID_DENOMINATORS:
            raise ValueError(
                f"denominator must be in {sorted(VALID_DENOMINATORS)}, got {v}"
            )
        return v

    @model_validator(mode="after")
    def _normalize_grouping(self) -> PolymeterOverlay:
        mc = MeterChange(
            bar=0,
            numerator=self.numerator,
            denominator=self.denominator,
            accent_grouping=self.accent_grouping,
        )
        object.__setattr__(self, "accent_grouping", mc.accent_grouping)
        return self

    def grid(
        self, start_beat: float, end_beat: float
    ) -> list[tuple[float, AccentLevel]]:
        """Return ``(beat, accent_level)`` pulse markers within ``[start_beat, end_beat)``."""
        if end_beat < start_beat:
            raise ValueError(
                f"end_beat ({end_beat}) must be >= start_beat ({start_beat})"
            )
        mc = MeterChange(
            bar=0,
            numerator=self.numerator,
            denominator=self.denominator,
            accent_grouping=self.accent_grouping,
        )
        sub = mc.subdivision_beats
        group_starts: set[int] = set()
        cursor = 0
        assert mc.accent_grouping is not None
        for g in mc.accent_grouping:
            group_starts.add(cursor)
            cursor += g

        first_idx = int((start_beat - self.phase_offset_beats - _EPS) // sub)
        while self.phase_offset_beats + first_idx * sub < start_beat - _EPS:
            first_idx += 1

        markers: list[tuple[float, AccentLevel]] = []
        idx = first_idx
        while True:
            beat = self.phase_offset_beats + idx * sub
            if beat >= end_beat - _EPS:
                break
            pulse_in_bar = idx % mc.numerator
            if pulse_in_bar == 0:
                level: AccentLevel = "downbeat"
            elif pulse_in_bar in group_starts:
                level = "group_accent"
            else:
                level = "beat"
            markers.append((round(beat, 12), level))
            idx += 1
        return markers


MeterChangeInput = (
    MeterChange
    | tuple[int, int, int]
    | tuple[int, int, int, tuple[int, ...] | list[int] | None]
    | dict[str, Any]
)


def _coerce_meter_change(item: MeterChangeInput) -> MeterChange:
    if isinstance(item, MeterChange):
        return item
    if isinstance(item, dict):
        return MeterChange.model_validate(item)
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            bar, num, den = item
            return MeterChange(bar=bar, numerator=num, denominator=den)
        if len(item) == 4:
            bar, num, den, grouping = item
            return MeterChange(
                bar=bar,
                numerator=num,
                denominator=den,
                accent_grouping=tuple(grouping) if grouping is not None else None,
            )
    raise ValueError(f"Invalid MeterChange specification: {item!r}")


class MeterMap(BaseModel):
    """Sorted timeline map of meter changes supporting exact bar/beat/pulse math.

    If the first explicit change occurs at ``bar > 0`` (or if ``changes`` is empty),
    ``4/4`` is implicitly prepended at bar 0 so every non-negative bar has a well-defined meter.
    """

    model_config = ConfigDict(frozen=True)

    changes: tuple[MeterChange, ...] = Field(
        default_factory=lambda: (MeterChange(bar=0, numerator=4, denominator=4),)
    )

    @field_validator("changes", mode="before")
    @classmethod
    def _coerce_and_sort_changes(cls, value: Any) -> tuple[MeterChange, ...]:
        if value is None:
            return (MeterChange(bar=0, numerator=4, denominator=4),)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError("changes must be a sequence of MeterChange or tuples")  # noqa: TRY004

        parsed = [_coerce_meter_change(item) for item in value]
        if not parsed:
            return (MeterChange(bar=0, numerator=4, denominator=4),)

        seen_bars: set[int] = set()
        for mc in parsed:
            if mc.bar in seen_bars:
                raise ValueError(f"Duplicate meter change at bar {mc.bar}")
            seen_bars.add(mc.bar)

        parsed.sort(key=lambda mc: mc.bar)
        if parsed[0].bar > 0:
            parsed.insert(0, MeterChange(bar=0, numerator=4, denominator=4))
        return tuple(parsed)

    @classmethod
    def uniform(
        cls,
        numerator: int,
        denominator: int,
        accent_grouping: tuple[int, ...] | None = None,
    ) -> MeterMap:
        """Create a single-meter map starting at bar 0."""
        return cls(
            changes=(
                MeterChange(
                    bar=0,
                    numerator=numerator,
                    denominator=denominator,
                    accent_grouping=accent_grouping,
                ),
            )
        )

    @cached_property
    def _change_bars(self) -> tuple[int, ...]:
        return tuple(mc.bar for mc in self.changes)

    @cached_property
    def _change_start_beats(self) -> tuple[float, ...]:
        starts: list[float] = [0.0]
        for prev, curr in zip(self.changes, self.changes[1:], strict=False):
            bars_in_segment = curr.bar - prev.bar
            starts.append(starts[-1] + bars_in_segment * prev.beats_per_bar)
        return tuple(starts)

    def meter_at_bar(self, bar: int) -> MeterChange:
        """Return the active ``MeterChange`` for 0-indexed ``bar``."""
        if bar < 0:
            raise ValueError(f"bar must be >= 0, got {bar}")
        idx = bisect_right(self._change_bars, bar) - 1
        return self.changes[idx]

    def bar_start_beat(self, bar: int) -> float:
        """Return the exact cumulative quarter-note beat at the start of 0-indexed ``bar``."""
        if bar < 0:
            raise ValueError(f"bar must be >= 0, got {bar}")
        idx = bisect_right(self._change_bars, bar) - 1
        anchor = self.changes[idx]
        anchor_beat = self._change_start_beats[idx]
        return anchor_beat + (bar - anchor.bar) * anchor.beats_per_bar

    def bar_beat_to_beats(self, bar: int, beat: float = 0.0) -> float:
        """Convert 0-indexed ``bar`` + quarter-note ``beat`` offset to cumulative beats."""
        return self.bar_start_beat(bar) + float(beat)

    def bar_pulse_to_beats(self, bar: int, pulse: float = 0.0) -> float:
        """Convert 0-indexed ``bar`` + denominator ``pulse`` offset to cumulative beats.

        Example: in ``7/8``, ``pulse=0`` -> 0.0 beats, ``pulse=2`` -> 1.0 beat, ``pulse=4`` -> 2.0 beats.
        """
        mc = self.meter_at_bar(bar)
        return self.bar_start_beat(bar) + float(pulse) * mc.subdivision_beats

    def beats_to_bar_beat(self, total_beats: float) -> tuple[int, float]:
        """Exact inverse of :meth:`bar_beat_to_beats`.

        Returns ``(bar, beat_in_bar)`` where ``bar`` is 0-indexed and
        ``beat_in_bar`` is in quarter-note beats with ``0 <= beat_in_bar < beats_per_bar``.
        """
        beats = float(total_beats)
        if beats < -_EPS:
            raise ValueError(f"total_beats must be >= 0, got {total_beats}")
        beats = max(beats, 0.0)

        idx = bisect_right(self._change_start_beats, beats + _EPS) - 1
        anchor = self.changes[idx]
        anchor_beat = self._change_start_beats[idx]
        bpb = anchor.beats_per_bar

        rel = max(0.0, beats - anchor_beat)
        bars_elapsed = int((rel + _EPS) // bpb)
        bar = anchor.bar + bars_elapsed
        beat_in_bar = rel - bars_elapsed * bpb
        if abs(beat_in_bar) < _EPS:
            beat_in_bar = 0.0
        return bar, beat_in_bar

    def meter_at_beat(self, total_beats: float) -> MeterChange:
        """Return the active ``MeterChange`` at cumulative quarter-note beat ``total_beats``."""
        bar, _ = self.beats_to_bar_beat(total_beats)
        return self.meter_at_bar(bar)

    def accent_level_at_beat(
        self, total_beats: float, *, tolerance: float = 0.08
    ) -> AccentLevel:
        """Classify the metric accent level at ``total_beats``.

        Returns one of ``"downbeat"``, ``"group_accent"``, ``"beat"``, or ``"offbeat"``.
        """
        bar, beat_in_bar = self.beats_to_bar_beat(total_beats)
        mc = self.meter_at_bar(bar)
        bpb = mc.beats_per_bar

        if beat_in_bar <= tolerance or (bpb - beat_in_bar) <= tolerance:
            return "downbeat"

        for offset in mc.accent_beat_offsets[1:]:
            if abs(beat_in_bar - offset) <= tolerance:
                return "group_accent"

        sub = mc.subdivision_beats
        pulse_pos = beat_in_bar / sub
        if abs(pulse_pos - round(pulse_pos)) * sub <= tolerance:
            return "beat"

        return "offbeat"

    def accent_weight_at_beat(
        self,
        total_beats: float,
        *,
        downbeat: float = 1.12,
        group_accent: float = 1.06,
        beat: float = 1.0,
        offbeat: float = 0.88,
        tolerance: float = 0.08,
    ) -> float:
        """Return numeric velocity multiplier for the metric accent level at ``total_beats``."""
        level = self.accent_level_at_beat(total_beats, tolerance=tolerance)
        return {
            "downbeat": downbeat,
            "group_accent": group_accent,
            "beat": beat,
            "offbeat": offbeat,
        }[level]

    def polymetric_grid(
        self,
        secondary_numerator: int,
        secondary_denominator: int,
        start_beat: float,
        end_beat: float,
        *,
        accent_grouping: tuple[int, ...] | None = None,
        phase_offset_beats: float = 0.0,
    ) -> list[tuple[float, AccentLevel]]:
        """Generate a polymetric overlay grid across ``[start_beat, end_beat)``."""
        overlay = PolymeterOverlay(
            numerator=secondary_numerator,
            denominator=secondary_denominator,
            accent_grouping=accent_grouping,
            phase_offset_beats=phase_offset_beats,
        )
        return overlay.grid(start_beat, end_beat)

    def insert_time(self, at_beat: float, delta_beats: float) -> MeterMap:
        """Return a new ``MeterMap`` with changes at or after ``at_beat`` shifted forward by ``delta_beats``."""
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if delta_b <= 0.0:
            return self
        at_bar, _ = self.beats_to_bar_beat(at_b)
        bar_len = max(1e-6, float(self.meter_at_bar(at_bar).beats_per_bar))
        delta_bars = max(0, round(delta_b / bar_len))
        if delta_bars == 0:
            return self
        new_changes: list[MeterChange] = []
        for mc in self.changes:
            if mc.bar >= at_bar and mc.bar > 0:
                new_changes.append(
                    MeterChange(
                        bar=mc.bar + delta_bars,
                        numerator=mc.numerator,
                        denominator=mc.denominator,
                        accent_grouping=mc.accent_grouping,
                    )
                )
            else:
                new_changes.append(mc)
        return MeterMap(changes=tuple(new_changes))

    def delete_range(self, start_beat: float, end_beat: float) -> MeterMap:
        """Return a new ``MeterMap`` with changes inside ``(start_beat, end_beat)`` removed and later ones shifted."""
        s_b = float(start_beat)
        e_b = float(end_beat)
        if e_b <= s_b:
            return self
        s_bar, _ = self.beats_to_bar_beat(s_b)
        e_bar, _ = self.beats_to_bar_beat(e_b)
        delta_bars = max(0, e_bar - s_bar)
        if delta_bars == 0:
            return self
        by_bar: dict[int, MeterChange] = {}
        for mc in self.changes:
            if s_bar < mc.bar < e_bar:
                continue
            new_bar = (
                max(0, mc.bar - delta_bars)
                if mc.bar >= e_bar and mc.bar > 0
                else mc.bar
            )
            by_bar[new_bar] = MeterChange(
                bar=new_bar,
                numerator=mc.numerator,
                denominator=mc.denominator,
                accent_grouping=mc.accent_grouping,
            )
        return MeterMap(changes=tuple(sorted(by_bar.values(), key=lambda c: c.bar)))
