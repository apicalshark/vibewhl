"""Structured DAW interchange compatibility reporting for MIDI and .dawproject I/O (Phase 6)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "InterchangeIssue",
    "InterchangeReport",
]


class InterchangeIssue(BaseModel):
    """A single conversion approximation, warning, or dropped feature during DAW interchange."""

    severity: Literal["info", "warning", "dropped"]
    category: str = Field(
        description="Subsystem category, e.g. 'notes', 'effects', 'automation', 'meter'."
    )
    item: str = Field(
        description="Human-readable name of the affected track, clip, device, or feature."
    )
    detail: str = Field(
        default="",
        description="Explanation of how the item was approximated or why it was dropped.",
    )


class InterchangeReport(BaseModel):
    """Structured import/export compatibility report inspired by open DAW interchange workflows."""

    format: str = Field(description="Format identifier, e.g. 'dawproject' or 'midi'.")
    direction: Literal["import", "export"]
    converted: list[str] = Field(
        default_factory=list, description="Items converted faithfully."
    )
    approximated: list[InterchangeIssue] = Field(
        default_factory=list, description="Items converted with known approximations."
    )
    dropped: list[InterchangeIssue] = Field(
        default_factory=list,
        description="Items omitted because the target format/engine does not support them.",
    )
    info: list[InterchangeIssue] = Field(
        default_factory=list,
        description="Informational notes recorded during conversion.",
    )

    def add_info(self, category: str, item: str, detail: str = "") -> None:
        self.info.append(
            InterchangeIssue(
                severity="info", category=category, item=item, detail=detail
            )
        )

    def add_converted(self, item: str) -> None:
        self.converted.append(item)

    def add_approximated(self, category: str, item: str, detail: str = "") -> None:
        self.approximated.append(
            InterchangeIssue(
                severity="warning", category=category, item=item, detail=detail
            )
        )

    def add_dropped(self, category: str, item: str, detail: str = "") -> None:
        self.dropped.append(
            InterchangeIssue(
                severity="dropped", category=category, item=item, detail=detail
            )
        )

    @property
    def is_lossless(self) -> bool:
        """True when zero items were approximated or dropped."""
        return not self.approximated and not self.dropped

    def summary(self) -> str:
        """Return a concise multi-line human-readable report."""
        lines = [
            (
                f"[{self.format.upper()} {self.direction}] "
                f"converted={len(self.converted)}, "
                f"approximated={len(self.approximated)}, "
                f"dropped={len(self.dropped)}"
            )
        ]
        for issue in self.approximated:
            lines.append(f"  ~ [{issue.category}] {issue.item}: {issue.detail}")
        for issue in self.dropped:
            lines.append(f"  x [{issue.category}] {issue.item}: {issue.detail}")
        for issue in self.info:
            lines.append(f"  i [{issue.category}] {issue.item}: {issue.detail}")
        return "\n".join(lines)
