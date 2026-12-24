"""Typing-only host declaration for Session mixin classes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import (
        Bus,
        ModulationRoute,
        SidechainRoute,
        Track,
        VCAGroup,
    )
    from vibewhl.core.buffer import PanLaw
    from vibewhl.core.meter import MeterMap
    from vibewhl.core.playlist import Playlist
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain
    from vibewhl.instruments._tuning import TuningProtocol


class _SessionMixinHost:
    """Typed attribute and helper declarations shared across Session mixins."""

    bpm: float
    bars: float
    beats_per_bar: int
    title: str
    tempo_points: list[tuple[float, float]]
    meter_map: MeterMap | None
    tuning: TuningProtocol | Callable[[int], float] | None
    tuning_system: Any
    tracks: dict[str, Track]
    buses: dict[str, Bus]
    vca_groups: dict[str, VCAGroup]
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
    _render_midi_cache: (
        dict[tuple[str, float], tuple[list[Any], list[Any], list[Any]]] | None
    )

    @property
    def timeline(self) -> Timeline:
        raise NotImplementedError

    @property
    def total_samples(self) -> int:
        raise NotImplementedError

    # Cross-mixin helper methods and constants (implemented on sibling mixins).
    _PARAM_FADER: ClassVar[Any]
    _PARAM_GAIN: ClassVar[Any]
    _PARAM_PAN: ClassVar[Any]
    _PARAM_PAN_L: ClassVar[Any]
    _PARAM_PAN_R: ClassVar[Any]
    _PARAM_TRIM: ClassVar[Any]
    _PARAM_WIDTH: ClassVar[Any]
    _apply_sidechain_route: Any
    _assemble_track_source: Any
    _automation_clips_matching: Any
    _build_curves: Any
    _bus_order: Any
    _canonical_owner_prefix: Any
    _collect_fx_targets: Any
    _collect_modulation_entries: Any
    _commit_bounced_track_in_place: Any
    _ensure_frozen_tracks_fresh: Any
    _fx_curves_for: Any
    _fx_stage_details: Any
    _fx_stage_names: Any
    _format_automation_flags_text: Any
    _format_bus_line_text: Any
    _format_instrument_text: Any
    _format_sends_text: Any
    _format_track_line_text: Any
    _instrument_details: Any
    _invalidate_track_freeze: Any
    _is_effectively_muted: Any
    _is_effectively_soloed: Any
    _json_safe: Any
    _legacy_clip_category: Any
    _merged_clips: Any
    _midi_fx_stage_details: Any
    _modulators_for_inspect: Any
    _parse_trigger_spec: Any
    _pre_evaluate_static_modulators: Any
    _prune_invalid_modulations: Any
    _rebase_tempo_points: Any
    _render_mix_graph: Any
    _render_order: Any
    _render_track_for_freeze: Any
    _resolve_active_mix_nodes: Any
    _resolve_export_plan: Any
    _resolve_master_options: Any
    _resolve_preview_range: Any
    _resolve_preview_routing: Any
    _resolve_sidechain_target_node: Any
    _resolve_target: Any
    _resolve_track_midi_events: Any
    _rewrite_owner_target: Any
    _rewrite_send_target: Any
    _routes_matching: Any
    _sends_for_inspect: Any
    _slice_automation_lane: Any
    _synth_parameter_defaults: Any
    _target_base: Any
    _trigger_buffer: Any
    _tuning_for_inspect: Any
    _vca_groups_for: Any
    _window_modulation_route: Any
    add_bus: Any
    add_track: Any
    control_room: Any
    reference_audio: Any
    reference_name: Any
    render_preview: Any
    validate: Any
