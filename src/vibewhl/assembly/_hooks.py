"""Internal hook storage breaking the ``assembly.session`` <-> ``assembly.dawproject`` cycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_DAWPROJECT_EXPORTER: Callable[..., Any] | None = None
_DAWPROJECT_IMPORTER: Callable[..., Any] | None = None


def register_dawproject_handlers(
    exporter: Callable[..., Any],
    importer: Callable[..., Any],
) -> None:
    """Register lazy or direct ``.dawproject`` exporter and importer handlers."""
    global _DAWPROJECT_EXPORTER, _DAWPROJECT_IMPORTER
    _DAWPROJECT_EXPORTER = exporter
    _DAWPROJECT_IMPORTER = importer


def get_dawproject_handlers() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return the registered ``(export_dawproject, import_dawproject)`` callables."""
    if _DAWPROJECT_EXPORTER is None or _DAWPROJECT_IMPORTER is None:
        raise RuntimeError(
            "dawproject handlers are not registered; import vibewhl.assembly first."
        )
    return _DAWPROJECT_EXPORTER, _DAWPROJECT_IMPORTER
