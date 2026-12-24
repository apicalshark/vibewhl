"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 8x True-Peak Mastering
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._render_plan import RenderPlan
from vibewhl.assembly._session_bounce import _SessionBounceMixin
from vibewhl.assembly._session_buses import _SessionBusesMixin
from vibewhl.assembly._session_export import _SessionExportMixin
from vibewhl.assembly._session_freeze import _SessionFreezeMixin
from vibewhl.assembly._session_inspect import _SessionInspectMixin
from vibewhl.assembly._session_inspect_views import _SessionInspectViewsMixin
from vibewhl.assembly._session_mix_graph import _SessionMixGraphMixin
from vibewhl.assembly._session_mod_routes import _SessionModRoutesMixin
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    Bus,
    MixLinkGroup,
    MixVariant,
    ModulationRoute,
    PreviewResult,
    RenderBundle,
    RenderProgressEvent,
    SendRoute,
    SendTap,
    SidechainRoute,
    Track,
    VCAGroup,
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
from vibewhl.assembly._session_modulation import _SessionModulationMixin
from vibewhl.assembly._session_monitor import (
    ControlRoomConfig,
    ReferenceABResult,
    _SessionMonitorMixin,
)
from vibewhl.assembly._session_preview import _SessionPreviewMixin
from vibewhl.assembly._session_preview_window import _SessionPreviewWindowMixin
from vibewhl.assembly._session_render import _SessionRenderMixin
from vibewhl.assembly._session_ripple import _SessionRippleMixin
from vibewhl.assembly._session_routing import _SessionRoutingMixin
from vibewhl.assembly._session_snapshots import MixSnapshot, _SessionSnapshotMixin
from vibewhl.assembly._session_strips import _SessionStripsMixin
from vibewhl.assembly._session_targets import _SessionTargetsMixin
from vibewhl.assembly._session_tracks import _SessionTracksMixin
from vibewhl.assembly._session_validation import _SessionValidationMixin
from vibewhl.core.buffer import PanLaw, validate_pan_law
from vibewhl.core.playlist import Playlist
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus
from vibewhl.theory.meter import MeterMap

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol

_DEPRECATED_SESSION_ALIASES: frozenset[str] = frozenset({"modulate"})


class _SessionMeta(type):
    """Metaclass hiding deprecated Session aliases from ``dir(Session)``."""

    def __dir__(cls) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_SESSION_ALIASES)


@dataclass
class Session(
    _SessionTracksMixin,
    _SessionBounceMixin,
    _SessionFreezeMixin,
    _SessionBusesMixin,
    _SessionStripsMixin,
    _SessionSnapshotMixin,
    _SessionRippleMixin,
    _SessionModRoutesMixin,
    _SessionTargetsMixin,
    _SessionModulationMixin,
    _SessionRoutingMixin,
    _SessionMonitorMixin,
    _SessionInspectMixin,
    _SessionInspectViewsMixin,
    _SessionValidationMixin,
    _SessionMixGraphMixin,
    _SessionPreviewWindowMixin,
    _SessionPreviewMixin,
    _SessionExportMixin,
    _SessionRenderMixin,
    metaclass=_SessionMeta,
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
    vca_groups: dict[str, VCAGroup] = field(default_factory=dict)
    link_groups: dict[str, MixLinkGroup] = field(default_factory=dict)
    sidechains: list[SidechainRoute] = field(default_factory=list)
    master_fx: FXChain | None = None
    master_gain_db: float = 0.0
    master_width: float = 1.0
    pan_law: PanLaw = "-3db_compensated"
    modulations: list[ModulationRoute] = field(default_factory=list)
    modulators: dict[str, Any] = field(default_factory=dict)
    post_master_fx: FXChain | None = None
    playlist: Playlist = field(default_factory=Playlist)
    cache_dir: str | Path | None = None
    tuning_system: InitVar[Any | None] = None
    _render_midi_cache: (
        dict[tuple[str, float], tuple[list[Any], list[Any], list[Any]]] | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _control_room: Any | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _reference_audio: Any | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _reference_name: str | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _mute_overrides: dict[str, bool] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _last_validated_freeze_fingerprints: dict[str, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("master_fx", "post_master_fx") and value is not None:
            from vibewhl.fx.effect_rack import normalize_fx_chain

            value = normalize_fx_chain(value)
        object.__setattr__(self, name, value)

    def __post_init__(self, tuning_system: Any | None) -> None:
        self.pan_law = validate_pan_law(self.pan_law)
        if tuning_system is not None:
            warnings.warn(
                "Session 'tuning_system' is deprecated; use 'tuning' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                self.tuning is not None
                and self.tuning is not tuning_system
                and self.tuning != tuning_system
            ):
                raise ValueError(
                    "Session() received both 'tuning' and deprecated 'tuning_system' "
                    "with different values."
                )
            self.tuning = tuning_system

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

    def clone(self) -> Session:
        """Return an independent deep copy of this Session with isolated FX, tracks, buses, and playlist.

        Preserves intra-session ``Pattern`` identity across clips via ``memo`` while
        isolating cloned patterns from the source session, and re-binds every cloned
        ``Track._playlist`` to the cloned ``Session.playlist``.
        """
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> Session:
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        # Deep-copy playlist first so Track.__deepcopy__ can bind to cloned.playlist
        # and intra-session Pattern identity is preserved across clips via memo.
        cloned_playlist = copy.deepcopy(self.playlist, memo)
        cloned.playlist = cloned_playlist
        cloned.bpm = float(self.bpm)
        cloned.bars = float(self.bars)
        cloned.beats_per_bar = int(self.beats_per_bar)
        cloned.title = str(self.title)
        cloned.tempo_points = copy.deepcopy(self.tempo_points, memo)
        cloned.meter_map = copy.deepcopy(self.meter_map, memo)
        cloned.tuning = copy.deepcopy(self.tuning, memo)
        cloned.tracks = copy.deepcopy(self.tracks, memo)
        cloned.buses = copy.deepcopy(self.buses, memo)
        cloned.vca_groups = copy.deepcopy(self.vca_groups, memo)
        cloned.sidechains = copy.deepcopy(self.sidechains, memo)
        cloned.master_fx = copy.deepcopy(self.master_fx, memo)
        cloned.master_gain_db = float(self.master_gain_db)
        cloned.master_width = float(self.master_width)
        cloned.pan_law = self.pan_law
        cloned.modulations = copy.deepcopy(self.modulations, memo)
        cloned.modulators = copy.deepcopy(self.modulators, memo)
        cloned.post_master_fx = copy.deepcopy(self.post_master_fx, memo)
        cloned.cache_dir = copy.deepcopy(self.cache_dir, memo)
        cloned._render_midi_cache = None
        cloned._control_room = copy.deepcopy(self._control_room, memo)
        cloned._reference_audio = copy.deepcopy(self._reference_audio, memo)
        cloned._reference_name = (
            str(self._reference_name) if self._reference_name is not None else None
        )
        cloned._mute_overrides = copy.deepcopy(self._mute_overrides, memo)
        cloned._last_validated_freeze_fingerprints = dict(
            self._last_validated_freeze_fingerprints
        )
        for track in cloned.tracks.values():
            object.__setattr__(track, "_playlist", cloned_playlist)
        return cloned

    def export_dawproject(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, str] | None = None,
        include_vibewhl_sidecar: bool = True,
    ) -> Any:
        """Export this Session to a ``.dawproject`` v1.0 archive and return an ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_dawproject_handlers

        export_dawproject, _ = get_dawproject_handlers()
        return export_dawproject(
            self,
            path,
            metadata=metadata,
            include_vibewhl_sidecar=include_vibewhl_sidecar,
        )

    @classmethod
    def from_dawproject(
        cls,
        path: str | Path,
        *,
        placeholder_instrument: Callable[[], Any] | None = None,
    ) -> tuple[Session, Any]:
        """Import a ``.dawproject`` v1.0 archive into a new ``Session`` and ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_dawproject_handlers

        _, import_dawproject = get_dawproject_handlers()
        return import_dawproject(path, placeholder_instrument=placeholder_instrument)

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
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def collect_assets(
        self,
        out_dir: str | Path,
        *,
        script_path: str | Path | None = None,
        include_types: Any = None,
        copy_script: bool = True,
        traced_records: Any = None,
    ) -> dict[str, Any]:
        """Collect referenced filesystem assets into a portable bundle with ``vibewhl.assets.json``."""
        from vibewhl.assembly.asset_bundle import collect_session_assets

        return collect_session_assets(
            self,
            out_dir,
            script_path=script_path,
            include_types=include_types,
            copy_script=copy_script,
            traced_records=traced_records,
        )

    def relink_assets(
        self,
        search_dirs: Any,
        *,
        dry_run: bool = False,
        manifest_path: str | Path | None = None,
        allow_external_paths: bool = False,
    ) -> dict[str, Any]:
        """Relink missing filesystem assets by searching ``search_dirs`` (SHA-256 then filename)."""
        from vibewhl.assembly.asset_bundle import relink_session_assets

        return relink_session_assets(
            self,
            search_dirs,
            dry_run=dry_run,
            manifest_path=manifest_path,
            allow_external_paths=allow_external_paths,
        )

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_SESSION_ALIASES)


def _session_get_tuning_system(
    self: Session,
) -> TuningProtocol | Callable[[int], float] | None:
    return self.tuning


def _session_set_tuning_system(self: Session, value: Any | None) -> None:
    warnings.warn(
        "Session.tuning_system is deprecated; use 'tuning' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.tuning = value


Session.tuning_system = property(_session_get_tuning_system, _session_set_tuning_system)  # type: ignore[attr-defined]


__all__ = [
    "_DEFAULT_MASTER_BUS",
    "Bus",
    "ControlRoomConfig",
    "MixLinkGroup",
    "MixSnapshot",
    "MixVariant",
    "ModulationRoute",
    "PreviewResult",
    "ReferenceABResult",
    "RenderBundle",
    "RenderPlan",
    "RenderProgressEvent",
    "SendRoute",
    "SendTap",
    "Session",
    "SidechainRoute",
    "Track",
    "VCAGroup",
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
