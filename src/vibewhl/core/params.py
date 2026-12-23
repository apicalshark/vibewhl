"""Shared leaf parameter metadata (`Param`, `ParameterSpec`).

Lives in Layer 1 (`vibewhl.core.params`) with zero internal `vibewhl` imports so
`core`, `fx`, `instruments`, and `assembly` can all reference parameter metadata
without introducing upward imports or circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "Param",
    "ParameterSpec",
]


@dataclass(frozen=True)
class Param:
    """Co-located parameter metadata for ``typing.Annotated`` signatures."""

    min: float | None = None
    max: float | None = None
    unit: str | None = None
    description: str | None = None
    choices: tuple[Any, ...] | None = None
    step: float | None = None

    @property
    def range(self) -> list[float | None] | None:
        if self.min is None and self.max is None:
            return None
        return [self.min, self.max]


@dataclass(frozen=True)
class ParameterSpec:
    """Metadata for a single automatable instrument parameter.

    ``min_value`` and ``max_value`` are emitted as ``None`` whenever an upstream
    DSP parameter has no physical limit (never invented).
    """

    name: str
    default: float
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    unit: str | None = None
    description: str | None = None

    @property
    def range(self) -> tuple[float | None, float | None] | None:
        """Return ``(min_value, max_value)`` if at least one bound exists, else ``None``."""
        if self.min_value is None and self.max_value is None:
            return None
        return (self.min_value, self.max_value)

    def __getitem__(self, key: str) -> Any:
        if key == "default":
            return self.default
        if key == "min":
            return self.min_value
        if key == "max":
            return self.max_value
        if key == "step":
            return self.step
        if key == "name":
            return self.name
        if key == "unit":
            return self.unit
        if key == "description":
            return self.description
        raise KeyError(key)
