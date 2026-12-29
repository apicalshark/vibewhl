"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 8x True-Peak Mastering
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.assembly._render_plan import RenderPlan
from vibewhl.assembly._session_bounce import _SessionBounceMixin
from vibewhl.assembly._session_buses import _SessionBusesMixin
from vibewhl.assembly._session_export import _SessionExportMixin
from vibewhl.assembly._session_folders import _SessionFoldersMixin
from vibewhl.assembly._session_freeze import _SessionFreezeMixin
from vibewhl.assembly._session_groove import _SessionGrooveMixin
from vibewhl.assembly._session_inspect import _SessionInspectMixin
from vibewhl.assembly._session_inspect_views import _SessionInspectViewsMixin
from vibewhl.assembly._session_mix_graph import _SessionMixGraphMixin
from vibewhl.assembly._session_mod_routes import _SessionModRoutesMixin
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    Bus,
    FolderTrack,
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
    CueMix,
    ListenConfig,
    ReferenceABResult,
    _SessionMonitorMixin,
)
from vibewhl.assembly._session_preview import _SessionPreviewMixin
from vibewhl.assembly._session_preview_window import _SessionPreviewWindowMixin
from vibewhl.assembly._session_render import _SessionRenderMixin
from vibewhl.assembly._session_ripple import _SessionRippleMixin
from vibewhl.assembly._session_routing import _SessionRoutingMixin
from vibewhl.assembly._session_snapshots import MixSnapshot, _SessionSnapshotMixin
from vibewhl.assembly._session_spatial import _SessionSpatialMixin
from vibewhl.assembly._session_strips import _SessionStripsMixin
from vibewhl.assembly._session_targets import _SessionTargetsMixin
from vibewhl.assembly._session_tracks import _SessionTracksMixin
from vibewhl.assembly._session_validation import _SessionValidationMixin
from vibewhl.core.buffer import PanLaw, validate_pan_law
from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.playlist import Playlist
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus
from vibewhl.theory.groove import GrooveTemplate
from vibewhl.theory.meter import MeterMap

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol

_DEPRECATED_SESSION_ALIASES: frozenset[str] = frozenset({"modulate", "tuning_system"})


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
    _SessionSpatialMixin,
    _SessionGrooveMixin,
    _SessionFoldersMixin,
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
    folders: dict[str, FolderTrack] = field(default_factory=dict)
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
    delay_compensation: bool = True
    grooves: dict[str, GrooveTemplate] = field(default_factory=dict)
    groove_track: str | None = None
    mix_variants: dict[str, MixVariant] = field(default_factory=dict)
    render_matrix: dict[str, list[str]] = field(default_factory=dict)
    tuning_system: InitVar[Any | None] = None
    _render_midi_cache: (
        dict[tuple[str, float], tuple[list[Any], list[Any], list[Any]]] | None
    ) = field(
        default=None, init=False, repr=False, compare=False, metadata={"clone": "reset"}
    )
    _render_trim_leading_samples: int = field(
        default=0, init=False, repr=False, compare=False, metadata={"clone": "reset"}
    )
    _mix_snapshots: dict[str, MixSnapshot] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _control_room: Any | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cue_mixes: dict[str, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _listen_config: Any | None = field(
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
    _spatial_placements: dict[str, dict[str, Any]] = field(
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
                VibewhlDeprecationWarning,
                stacklevel=3,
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

    def apply_scene_matrix(
        self,
        matrix: Any,
        *,
        bars: float | None = None,
        start_scene: int = 0,
        seed: int = 0,
        replace_clips: bool = True,
        update_bars: bool = True,
        apply_tempo: bool = True,
        apply_meter: bool = True,
    ) -> Any:
        """Compile and apply a :class:`SceneMatrix` arrangement to this Session."""
        from vibewhl.assembly._session_scene import apply_scene_matrix_to_session

        return apply_scene_matrix_to_session(
            self,
            matrix,
            bars=bars,
            start_scene=start_scene,
            seed=seed,
            replace_clips=replace_clips,
            update_bars=update_bars,
            apply_tempo=apply_tempo,
            apply_meter=apply_meter,
        )

    def preflight_check(self, **kwargs: Any) -> Any:
        """Run unified pre-flight mix diagnostics (hygiene, mono-sum loss, masking, tonal balance, delivery)."""
        from vibewhl.assembly._session_preflight import run_session_preflight

        return run_session_preflight(self, **kwargs)

    def export_pro_cue_sheet(
        self,
        *,
        credits: Any,
        cues: Any | None = None,
        production_title: str | None = None,
        episode_title: str = "",
        production_company: str = "",
        fps: float = 24.0,
        default_usage: str = "BI",
        csv_path: str | Path | None = None,
        json_path: str | Path | None = None,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> Any:
        """Build (and optionally write RapidCue CSV / JSON) a PRO music cue sheet for this Session."""
        from vibewhl.core.pro_cue_sheet import build_pro_cue_sheet_from_session

        sheet = build_pro_cue_sheet_from_session(
            self,
            credits=credits,
            cues=cues,
            production_title=production_title,
            episode_title=episode_title,
            production_company=production_company,
            fps=fps,
            default_usage=default_usage,
        )
        if csv_path is not None:
            sheet.to_rapidcue_csv(csv_path, overwrite=overwrite, dry_run=dry_run)
        if json_path is not None:
            sheet.to_json(json_path, overwrite=overwrite, dry_run=dry_run)
        return sheet

    def add_mix_variant(self, variant: MixVariant) -> MixVariant:
        """Persist a named :class:`MixVariant` on this Session."""
        from vibewhl.assembly._session_render_matrix import add_session_mix_variant

        return add_session_mix_variant(self, variant)

    def remove_mix_variant(self, name: str) -> MixVariant:
        """Remove a persisted :class:`MixVariant` and scrub it from ``render_matrix``."""
        from vibewhl.assembly._session_render_matrix import remove_session_mix_variant

        return remove_session_mix_variant(self, name)

    def set_render_matrix(
        self,
        selections: Mapping[str, Sequence[str]] | Sequence[tuple[str, str]],
        *,
        replace: bool = True,
    ) -> dict[str, list[str]]:
        """Persist region x variant render matrix selections on this Session."""
        from vibewhl.assembly._session_render_matrix import set_session_render_matrix

        return set_session_render_matrix(self, selections, replace=replace)

    def render_matrix_batch(
        self,
        out_dir: str | Path,
        *,
        regions: Sequence[str] | None = None,
        variants: Sequence[str] | None = None,
        **render_kwargs: Any,
    ) -> dict[str, RenderBundle]:
        """Render selected region x variant cells from ``session.render_matrix``."""
        from vibewhl.assembly._session_render_matrix import render_session_matrix

        return render_session_matrix(
            self,
            out_dir,
            regions=regions,
            variants=variants,
            **render_kwargs,
        )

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
        object.__setattr__(cloned, "playlist", cloned_playlist)
        for f in dataclasses.fields(cls):
            if f.name == "playlist":
                continue
            if f.metadata.get("clone") == "reset":
                if f.default_factory is not dataclasses.MISSING:
                    val: Any = f.default_factory()
                elif f.default is not dataclasses.MISSING:
                    val = f.default
                else:
                    val = None
                object.__setattr__(cloned, f.name, val)
                continue
            object.__setattr__(
                cloned, f.name, copy.deepcopy(getattr(self, f.name), memo)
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

    def export_rpp(self, path: str | Path) -> Any:
        """Export this Session to a REAPER ``.rpp`` project and return an ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_rpp_handlers

        export_rpp, _ = get_rpp_handlers()
        return export_rpp(self, path)

    @classmethod
    def from_rpp(
        cls,
        path: str | Path,
        *,
        placeholder_instrument: Callable[[], Any] | None = None,
    ) -> tuple[Session, Any]:
        """Import a REAPER ``.rpp`` project into a new ``Session`` and ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_rpp_handlers

        _, import_rpp = get_rpp_handlers()
        return import_rpp(path, placeholder_instrument=placeholder_instrument)

    def __getattr__(self, name: str) -> Any:
        if name == "modulate":

            def _modulate(*args: Any, **kwargs: Any) -> ModulationRoute:
                warnings.warn(
                    "Session.modulate() is deprecated; use Session.add_modulation() instead.",
                    VibewhlDeprecationWarning,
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

    def normalize_clips(
        self,
        target_dbfs: float = -1.0,
        *,
        mode: str = "peak",
        target: float | None = None,
        max_true_peak_dbtp: float | None = None,
        tracks: Any | None = None,
        common_gain: bool = False,
        per_track: bool = False,
        include_muted: bool = False,
    ) -> dict[str, int]:
        """Non-destructively normalize ``AudioClip.gain_db`` across session tracks."""
        return self.playlist.normalize_clips(
            target_dbfs,
            mode=mode,  # type: ignore[arg-type]
            target=target,
            max_true_peak_dbtp=max_true_peak_dbtp,
            tracks=tracks,
            common_gain=common_gain,
            per_track=per_track,
            include_muted=include_muted,
        )

    def explode_pattern(
        self,
        pattern: Any,
        *,
        by: Literal["pitch", "channel"] = "pitch",
        prefix: str | None = None,
        start_beat: float = 0.0,
        instrument: Any = None,
        pitch_names: Mapping[int, str] | None = None,
        include_controllers: bool = True,
        track: str | None = None,
        bus: str | None = None,
        overwrite: bool = False,
        **track_kwargs: Any,
    ) -> dict[int, Track]:
        """Explode a ``Pattern`` into one ``Track`` per pitch or MIDI channel.

        When ``by == "pitch"`` and ``pitch_names`` is omitted, patterns
        containing GM drum channel (channel 9) notes automatically default to
        ``DEFAULT_DRUM_MAP`` names. ``instrument`` may be a single instrument
        instance, a mapping ``{key: instrument}``, a callable factory
        ``(key) -> instrument`` or ``(key, sub_pattern) -> instrument``, or
        ``None``.
        """
        from vibewhl.core.errors import ParameterValidationError, TypeValidationError
        from vibewhl.core.pattern import Pattern
        from vibewhl.core.playlist import PatternClip
        from vibewhl.theory.harmony import midi_to_note

        if not isinstance(pattern, Pattern):
            raise TypeValidationError(
                f"explode_pattern() requires a Pattern, got {type(pattern).__name__}"
            )
        if by not in ("pitch", "channel"):
            raise ParameterValidationError(
                f"explode_pattern() by must be 'pitch' or 'channel', got {by!r}"
            )

        eff_pitch_names: Mapping[int, str] | None = pitch_names
        if by == "pitch":
            if eff_pitch_names is None:
                src_notes = (
                    pattern.tracks[track]
                    if track is not None and track in pattern.tracks
                    else pattern.notes
                )
                if any(n.channel == 9 for n in src_notes):
                    from vibewhl.instruments.drum_kit import DEFAULT_DRUM_MAP

                    eff_pitch_names = DEFAULT_DRUM_MAP
            parts = pattern.split_by_pitch(
                pitch_names=eff_pitch_names,
                include_controllers=include_controllers,
                track=track,
            )
        else:
            parts = pattern.split_by_channel(track=track)

        base_prefix = prefix if prefix is not None else (pattern.name or "")
        created: dict[int, Track] = {}
        for key, sub_pat in parts.items():
            if by == "pitch":
                label = (
                    str(eff_pitch_names[key])
                    if eff_pitch_names is not None and key in eff_pitch_names
                    else midi_to_note(key)
                )
            else:
                label = f"ch{key + 1}"
            t_name = f"{base_prefix}_{label}" if base_prefix else label
            inst = _resolve_explode_instrument(instrument, key, sub_pat)
            clip = PatternClip(pattern=sub_pat, start_beat=float(start_beat))
            created[key] = self.add_track(
                t_name,
                instrument=inst,
                clips=[clip],
                bus=bus if bus is not None else "master",
                overwrite=overwrite,
                **track_kwargs,
            )
        return created

    def explode_track(
        self,
        track_name: str,
        *,
        by: Literal["pitch", "channel"] = "pitch",
        prefix: str | None = None,
        instrument: Any = ...,
        pitch_names: Mapping[int, str] | None = None,
        include_controllers: bool = True,
        bus: str | None = None,
        mute_source: bool = True,
        overwrite: bool = False,
        **track_kwargs: Any,
    ) -> dict[int, Track]:
        """Explode an existing MIDI ``Track``'s ``PatternClip``s into per-pitch or per-channel tracks."""
        from vibewhl.core.errors import LookupValidationError, ParameterValidationError
        from vibewhl.core.playlist import PatternClip
        from vibewhl.theory.harmony import midi_to_note

        if track_name not in self.tracks:
            raise LookupValidationError(
                f"Unknown track {track_name!r}; available: {sorted(self.tracks)}"
            )
        if by not in ("pitch", "channel"):
            raise ParameterValidationError(
                f"explode_track() by must be 'pitch' or 'channel', got {by!r}"
            )

        src_track = self.tracks[track_name]
        pattern_clips = [
            c for c in self.playlist.clips_for(track_name) if isinstance(c, PatternClip)
        ]
        if not pattern_clips:
            return {}

        eff_pitch_names: Mapping[int, str] | None = pitch_names
        if by == "pitch" and eff_pitch_names is None:
            has_drum_ch = any(
                n.channel == 9
                for clip in pattern_clips
                for n in (
                    clip.pattern.tracks[clip.track_lane]
                    if clip.track_lane is not None
                    and clip.track_lane in clip.pattern.tracks
                    else clip.pattern.notes
                )
            )
            if has_drum_ch:
                from vibewhl.instruments.drum_kit import DEFAULT_DRUM_MAP

                eff_pitch_names = DEFAULT_DRUM_MAP

        clips_by_key: dict[int, list[PatternClip]] = {}
        first_pat_by_key: dict[int, Any] = {}
        for clip in pattern_clips:
            if by == "pitch":
                parts = clip.pattern.split_by_pitch(
                    pitch_names=eff_pitch_names,
                    include_controllers=include_controllers,
                    track=clip.track_lane,
                )
            else:
                parts = clip.pattern.split_by_channel(track=clip.track_lane)
            for key, sub_pat in parts.items():
                first_pat_by_key.setdefault(key, sub_pat)
                clips_by_key.setdefault(key, []).append(
                    dataclasses.replace(clip, pattern=sub_pat, track_lane=None)
                )

        base_prefix = track_name if prefix is None else prefix
        eff_bus = src_track.bus if bus is None else bus
        eff_inst = src_track.instrument if instrument is ... else instrument

        created: dict[int, Track] = {}
        for key in sorted(clips_by_key):
            if by == "pitch":
                label = (
                    str(eff_pitch_names[key])
                    if eff_pitch_names is not None and key in eff_pitch_names
                    else midi_to_note(key)
                )
            else:
                label = f"ch{key + 1}"
            t_name = f"{base_prefix}_{label}" if base_prefix else label
            inst = _resolve_explode_instrument(eff_inst, key, first_pat_by_key[key])
            created[key] = self.add_track(
                t_name,
                instrument=inst,
                clips=list(clips_by_key[key]),
                bus=eff_bus,
                overwrite=overwrite,
                **track_kwargs,
            )
        if mute_source and created:
            src_track.mute = True
        return created

    def adapt_tempo_from_audio(
        self,
        source: Any,
        *,
        mode: Literal["step", "ramp"] = "step",
        start_beat: float = 0.0,
        min_bpm: float = 20.0,
        max_bpm: float = 300.0,
        beats_per_segment: int = 1,
        update_bars: bool = False,
        add_track: str | None = None,
        **detect_kwargs: Any,
    ) -> TempoAdaptationResult:
        """Detect beats from audio, update ``self.bpm`` / ``self.tempo_points``, and return structured results.

        Optionally updates ``self.bars`` to span the analyzed audio and/or adds
        an unwarped :class:`~vibewhl.core.playlist.AudioClip` on track ``add_track``.
        """
        from vibewhl.core.musical_analysis import detect_tempo
        from vibewhl.core.playlist import AudioClip

        tempo_res = detect_tempo(source, **detect_kwargs)
        pts = tempo_res.to_tempo_points(
            mode=mode,
            start_beat=start_beat,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            beats_per_segment=beats_per_segment,
        )
        initial_bpm = float(pts[0][1]) if pts else float(tempo_res.bpm)
        self.bpm = initial_bpm
        self.tempo_points = list(pts)

        if update_bars and tempo_res.duration_analyzed_sec > 0.0:
            total_beats = self.timeline.seconds_to_beats(
                tempo_res.duration_analyzed_sec
            )
            self.bars = max(1, math.ceil(total_beats / float(self.beats_per_bar)))

        added_name: str | None = None
        if add_track is not None:
            clip = AudioClip(
                source=source,
                start_beat=float(start_beat),
                tempo_sync=False,
                follow_tempo=False,
            )
            self.add_track(add_track, clips=[clip])
            added_name = add_track

        return TempoAdaptationResult(
            tempo=tempo_res,
            tempo_points=list(pts),
            initial_bpm=initial_bpm,
            track_name=added_name,
        )

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_SESSION_ALIASES)


@dataclass(frozen=True)
class TempoAdaptationResult:
    """Structured result returned by :meth:`Session.adapt_tempo_from_audio`."""

    tempo: Any
    tempo_points: list[tuple[float, float]]
    initial_bpm: float
    track_name: str | None = None


def _resolve_explode_instrument(instrument: Any, key: int, sub_pattern: Any) -> Any:
    """Resolve instrument spec (None, single instance, mapping, or factory)."""
    if instrument is None:
        return None
    if isinstance(instrument, Mapping):
        return instrument.get(key)
    if callable(instrument) and not callable(getattr(instrument, "render", None)):
        sig = inspect.signature(instrument)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(positional) >= 2:
            return instrument(key, sub_pattern)
        return instrument(key)
    return instrument


def _session_get_tuning_system(
    self: Session,
) -> TuningProtocol | Callable[[int], float] | None:
    return self.tuning


def _session_set_tuning_system(self: Session, value: Any | None) -> None:
    warnings.warn(
        "Session.tuning_system is deprecated; use 'tuning' instead.",
        VibewhlDeprecationWarning,
        stacklevel=3,
    )
    self.tuning = value


Session.tuning_system = property(_session_get_tuning_system, _session_set_tuning_system)  # type: ignore[attr-defined]


__all__ = [
    "_DEFAULT_MASTER_BUS",
    "Bus",
    "ControlRoomConfig",
    "CueMix",
    "ListenConfig",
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
