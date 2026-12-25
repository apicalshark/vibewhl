"""Internal hook storage breaking the ``assembly.session`` <-> ``assembly.dawproject`` cycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_DAWPROJECT_EXPORTER: Callable[..., Any] | None = None
_DAWPROJECT_IMPORTER: Callable[..., Any] | None = None
_RPP_EXPORTER: Callable[..., Any] | None = None
_RPP_IMPORTER: Callable[..., Any] | None = None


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


def register_rpp_handlers(
    exporter: Callable[..., Any],
    importer: Callable[..., Any],
) -> None:
    """Register lazy or direct ``.rpp`` exporter and importer handlers."""
    global _RPP_EXPORTER, _RPP_IMPORTER
    _RPP_EXPORTER = exporter
    _RPP_IMPORTER = importer


def get_rpp_handlers() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return the registered ``(export_rpp, import_rpp)`` callables."""
    if _RPP_EXPORTER is None or _RPP_IMPORTER is None:
        from vibewhl.core.errors import VibewhlError

        raise VibewhlError(
            "RPP handlers are not registered; import vibewhl.assembly first."
        )
    return _RPP_EXPORTER, _RPP_IMPORTER
