"""Typing-only host declaration for Session mixin classes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import (
        Bus,
        FolderTrack,
        MixLinkGroup,
        ModulationRoute,
        SidechainRoute,
        Track,
        VCAGroup,
    )
    from vibewhl.assembly._session_monitor import (
        ControlRoomConfig,
        CueMix,
        ListenConfig,
    )
    from vibewhl.assembly._session_snapshots import MixSnapshot
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.buffer import AudioBuffer, PanLaw
    from vibewhl.core.playlist import Clip, Playlist
    from vibewhl.core.timeline import Timeline
    from vibewhl.core.validation import ValidationReport
    from vibewhl.fx.chain import FXChain
    from vibewhl.instruments._tuning import TuningProtocol
    from vibewhl.theory.groove import GrooveTemplate
    from vibewhl.theory.meter import MeterMap


class _SessionMixinHost:
    """Typed attribute and helper declarations shared across Session mixins."""

    bpm: float
    bars: float
    beats_per_bar: int
    title: str
    tempo_points: list[tuple[float, float]]
    meter_map: MeterMap | None
    tuning: TuningProtocol | Callable[[int], float] | None
    tracks: dict[str, Track]
    buses: dict[str, Bus]
    vca_groups: dict[str, VCAGroup]
    link_groups: dict[str, MixLinkGroup]
    folders: dict[str, FolderTrack]
    sidechains: list[SidechainRoute]
    master_fx: FXChain | None
    master_gain_db: float
    master_width: float
    pan_law: PanLaw
    modulations: list[ModulationRoute]
    modulators: dict[str, Any]
    post_master_fx: FXChain | None
    playlist: Playlist
    cache_dir: str | Path | None
    delay_compensation: bool
    grooves: dict[str, GrooveTemplate]
    groove_track: str | None
    _render_midi_cache: (
        dict[tuple[str, float], tuple[list[Any], list[Any], list[Any]]] | None
    )
    _render_trim_leading_samples: int
    _mix_snapshots: dict[str, MixSnapshot]
    _control_room: ControlRoomConfig | None
    _cue_mixes: dict[str, CueMix]
    _listen_config: ListenConfig | None
    _reference_audio: AudioBuffer | None
    _reference_name: str | None
    _mute_overrides: dict[str, bool] | None
    _last_validated_freeze_fingerprints: dict[str, str]

    @property
    def timeline(self) -> Timeline:
        raise NotImplementedError

    @property
    def total_samples(self) -> int:
        raise NotImplementedError

    # Cross-mixin helper constants (implemented on sibling mixins).
    _PARAM_FADER: ClassVar[frozenset[str]]
    _PARAM_GAIN: ClassVar[frozenset[str]]
    _PARAM_MUTE: ClassVar[frozenset[str]]
    _PARAM_PAN: ClassVar[frozenset[str]]
    _PARAM_PAN_L: ClassVar[frozenset[str]]
    _PARAM_PAN_R: ClassVar[frozenset[str]]
    _PARAM_TRIM: ClassVar[frozenset[str]]
    _PARAM_WIDTH: ClassVar[frozenset[str]]

    # Cross-mixin helper method protocols (implemented on sibling mixins).
    def _apply_sidechain_route(self, *args: Any, **kwargs: Any) -> AudioBuffer:
        raise NotImplementedError

    def render(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def get_track(self, name: str) -> Track:
        raise NotImplementedError

    def remove_bus(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def get_folder_tree(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _assemble_track_source(self, *args: Any, **kwargs: Any) -> AudioBuffer:
        raise NotImplementedError

    def _automation_clips_matching(
        self,
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
    ) -> dict[str, set[int]]:
        raise NotImplementedError

    def _build_curves(
        self, *args: Any, **kwargs: Any
    ) -> tuple[
        dict[tuple[Any, ...], Any],
        dict[tuple[str, str, int], dict[str, Any]],
    ]:
        raise NotImplementedError

    def _bus_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[str]:
        raise NotImplementedError

    def _canonical_owner_prefix(self, owner_kind: str, owner: str) -> str:
        raise NotImplementedError

    @staticmethod
    def _compact_inspect_summary(summary: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _collect_fx_targets(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _collect_modulation_entries(self, *args: Any, **kwargs: Any) -> list[Any]:
        raise NotImplementedError

    def _compute_pdc_latency_plan(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _preview_delay_margins_beats(
        self,
        needed_tracks: set[str],
        needed_buses: set[str],
        tl_orig: Timeline,
    ) -> tuple[float, float]:
        raise NotImplementedError

    def _commit_bounced_track_in_place(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _ensure_frozen_tracks_fresh(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def _fx_curves_for(
        self,
        fx_curves: dict[tuple[str, str, int], dict[str, Any]],
        owner_kind: str,
        owner: str,
    ) -> dict[Any, dict[str, Any]] | None:
        raise NotImplementedError

    def _fx_stage_details(self, fx: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    @staticmethod
    def _fx_stage_names(chain: Any) -> list[str]:
        raise NotImplementedError

    def _format_automation_flags_text(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _format_bus_line_text(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _format_instrument_text(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _format_sends_text(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _format_track_line_text(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _instrument_details(self, instrument: Any) -> dict[str, Any] | None:
        raise NotImplementedError

    @staticmethod
    def _invalidate_track_freeze(track: Track) -> None:
        raise NotImplementedError

    def _is_effectively_muted(self, owner_kind: str, owner: str) -> bool:
        raise NotImplementedError

    def _is_effectively_soloed(self, owner_kind: str, owner: str) -> bool:
        raise NotImplementedError

    def _json_safe(self, value: Any) -> Any:
        raise NotImplementedError

    @staticmethod
    def _legacy_clip_category(track_name: str, raw_target: str) -> str | None:
        raise NotImplementedError

    def _merged_clips(self, track: Track) -> list[Clip]:
        raise NotImplementedError

    def _midi_fx_stage_details(self, midi_fx: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _collect_midi_fx_targets(
        self,
        owner: str,
        chain: Any,
        *,
        include_aliases: bool,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _snapshots_store(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def _modulators_for_inspect(
        cls, modulators: Mapping[str, Any]
    ) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def _parse_trigger_spec(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _pre_evaluate_static_modulators(
        self, *args: Any, **kwargs: Any
    ) -> tuple[dict[str, Any], set[str]]:
        raise NotImplementedError

    def _prune_invalid_modulations(self) -> None:
        raise NotImplementedError

    def _rebase_tempo_points(
        self, ws: float, we: float
    ) -> tuple[float, list[tuple[float, float]]]:
        raise NotImplementedError

    def _render_mix_graph(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _render_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[tuple[str, str]]:
        raise NotImplementedError

    def _render_waves(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[list[tuple[str, str]]]:
        raise NotImplementedError

    def _render_track_for_freeze(self, *args: Any, **kwargs: Any) -> AudioBuffer:
        raise NotImplementedError

    def _resolve_active_mix_nodes(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_export_plan(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_master_options(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_preview_range(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_preview_routing(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_sidechain_target_node(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _resolve_target(
        self,
        raw_target: str,
        *,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
        allow_faust_compile: bool = True,
        post_master_fx: FXChain | None = None,
    ) -> tuple[str, str, str, Any]:
        raise NotImplementedError

    def _resolve_track_midi_events(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[Any], list[Any], list[Any]]:
        raise NotImplementedError

    def _rewrite_owner_target(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _rewrite_send_target(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def _routes_matching(self, *args: Any, **kwargs: Any) -> set[int]:
        raise NotImplementedError

    @staticmethod
    def _sends_for_inspect(sends: Any) -> Any:
        raise NotImplementedError

    def _slice_automation_lane(
        self,
        lane: AutomationLane | None,
        ws: float,
        we: float,
        tl_orig: Timeline,
    ) -> AutomationLane | None:
        raise NotImplementedError

    @staticmethod
    def _synth_parameter_defaults(
        obj: Any, *, allow_compile: bool = True
    ) -> dict[str, float]:
        raise NotImplementedError

    def _target_base(
        self,
        owner_kind: str,
        owner: str,
        category: str,
        extra: Any,
        *,
        post_master_fx: FXChain | None = None,
    ) -> float:
        raise NotImplementedError

    def _trigger_buffer(self, *args: Any, **kwargs: Any) -> AudioBuffer | None:
        raise NotImplementedError

    def _tuning_for_inspect(self, tuning: Any) -> Any:
        raise NotImplementedError

    def _vca_groups_for(self, *args: Any, **kwargs: Any) -> list[VCAGroup]:
        raise NotImplementedError

    def _window_modulation_route(
        self, route: ModulationRoute, *args: Any, **kwargs: Any
    ) -> ModulationRoute | None:
        raise NotImplementedError

    def add_bus(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def add_track(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    @property
    def control_room(self) -> ControlRoomConfig:
        raise NotImplementedError

    @property
    def reference_audio(self) -> AudioBuffer | None:
        raise NotImplementedError

    @property
    def reference_name(self) -> str | None:
        raise NotImplementedError

    def render_preview(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def validate(self, *args: Any, **kwargs: Any) -> ValidationReport:
        raise NotImplementedError

    def list_targets(self, *args: Any, **kwargs: Any) -> Sequence[dict[str, Any]]:
        raise NotImplementedError
