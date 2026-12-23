"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 8x True-Peak Mastering
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.core._session_buses import _SessionBusesMixin
from vibewhl.core._session_export import _SessionExportMixin
from vibewhl.core._session_inspect import _SessionInspectMixin
from vibewhl.core._session_mix_graph import _SessionMixGraphMixin
from vibewhl.core._session_mod_routes import _SessionModRoutesMixin
from vibewhl.core._session_models import (
    Bus,
    ModulationRoute,
    PreviewResult,
    RenderBundle,
    SendRoute,
    SidechainRoute,
    Track,
    ValidationIssue,
    ValidationReport,
    _bus_get_gain_db,
    _bus_set_gain_db,
    _normalize_sends,
    _remove_send_target,
    _rename_send_target,
    _resolve_contained_stem_path,
    _safe_stem_filename_map,
    _snapshot_sends,
    _track_get_gain_db,
    _track_set_gain_db,
)
from vibewhl.core._session_modulation import _SessionModulationMixin
from vibewhl.core._session_preview import _SessionPreviewMixin
from vibewhl.core._session_render import _SessionRenderMixin
from vibewhl.core._session_routing import _SessionRoutingMixin
from vibewhl.core._session_targets import _SessionTargetsMixin
from vibewhl.core._session_tracks import _SessionTracksMixin
from vibewhl.core._session_validation import _SessionValidationMixin
from vibewhl.core.meter import MeterMap
from vibewhl.core.playlist import Playlist
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus

_DEFAULT_MASTER_BUS = master_bus
_DEPRECATED_SESSION_ALIASES: frozenset[str] = frozenset({"modulate"})

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol


@dataclass
class Session(
    _SessionTracksMixin,
    _SessionBusesMixin,
    _SessionModRoutesMixin,
    _SessionTargetsMixin,
    _SessionRoutingMixin,
    _SessionModulationMixin,
    _SessionInspectMixin,
    _SessionValidationMixin,
    _SessionMixGraphMixin,
    _SessionPreviewMixin,
    _SessionExportMixin,
    _SessionRenderMixin,
):
    """Coordinates Timeline, Tracks, Buses, Aux Returns, Sidechains, Automation, and Mastering."""

    bpm: float = 120.0
    bars: float = 8.0
    beats_per_bar: int = 4
    title: str = "vibewhl session"
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    meter_map: MeterMap | None = None
    tuning: TuningProtocol | Callable[[int], float] | None = None
    tracks: dict[str, Track] = field(default_factory=dict)
    buses: dict[str, Bus] = field(default_factory=dict)
    sidechains: list[SidechainRoute] = field(default_factory=list)
    master_fx: FXChain | None = None
    master_gain_db: float = 0.0
    master_width: float = 1.0
    modulations: list[ModulationRoute] = field(default_factory=list)
    modulators: dict[str, Any] = field(default_factory=dict)
    post_master_fx: FXChain | None = None
    playlist: Playlist = field(default_factory=Playlist)
    tuning_system: Any | None = None

    @property
    def timeline(self) -> Timeline:
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            meter_map=self.meter_map,
        )

    @property
    def total_samples(self) -> int:
        return self.timeline.bars_to_samples(self.bars)

    def __getattr__(self, name: str) -> Any:
        if name == "modulate":
            def _modulate(*args: Any, **kwargs: Any) -> ModulationRoute:
                warnings.warn(
                    "Session.modulate() is deprecated; use Session.add_modulation() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return self.add_modulation(*args, **kwargs)

            return _modulate
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_SESSION_ALIASES)

    def export_dawproject(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Any:
        """Export this Session to a ``.dawproject`` v1.0 archive and return an ``InterchangeReport``."""
        from vibewhl.core.dawproject import export_dawproject

        return export_dawproject(self, path, metadata=metadata)

    @classmethod
    def from_dawproject(
        cls,
        path: str | Path,
    ) -> tuple[Session, Any]:
        """Import a ``.dawproject`` v1.0 archive into a new ``Session`` and ``InterchangeReport``."""
        from vibewhl.core.dawproject import import_dawproject

        return import_dawproject(path)


__all__ = [
    "_DEFAULT_MASTER_BUS",
    "Bus",
    "ModulationRoute",
    "PreviewResult",
    "RenderBundle",
    "SendRoute",
    "Session",
    "SidechainRoute",
    "Track",
    "ValidationIssue",
    "ValidationReport",
    "_bus_get_gain_db",
    "_bus_set_gain_db",
    "_normalize_sends",
    "_remove_send_target",
    "_rename_send_target",
    "_resolve_contained_stem_path",
    "_safe_stem_filename_map",
    "_snapshot_sends",
    "_track_get_gain_db",
    "_track_set_gain_db",
    "master_bus",
]
