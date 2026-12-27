"""Session mixin: _SessionExportMixin."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.core.buffer import (
    AudioBuffer,
    ClipGuard,
)
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import (
    ExportBatchItem,
    ExportConfig,
    ExportFormat,
    ExportMetadata,
    ExportResult,
    export_buffer_batch,
)
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_io import (
    KeySignatureEvent,
    MidiExportResult,
    ProgramChangeEvent,
    _derive_key_signatures,
)
from vibewhl.core.midi_io import export_midi as _export_midi_file
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


def _export_mix_batch_with_sidecars(
    mix_buf: AudioBuffer,
    items: Sequence[ExportBatchItem],
    stage_path: Path,
    out_root: Path,
    staged_mix_files: list[tuple[Path, Path]],
) -> list[ExportResult]:
    """Export mix batch and register any written sidecar files for atomic publish/rollback."""
    results = export_buffer_batch(mix_buf, items)
    seen = {staged for staged, _ in staged_mix_files}
    for res in results:
        for sc in res.sidecar_paths:
            if sc not in seen:
                rel = sc.relative_to(stage_path)
                staged_mix_files.append((sc, out_root / rel))
                seen.add(sc)
    return results


class _SessionExportMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _resolve_symbolic_export(
        self,
        *,
        format_name: str,
        include_muted_tracks: bool = False,
        report: InterchangeReport | None = None,
    ) -> tuple[
        dict[str, list[NoteEvent]],
        dict[str, list[CCEvent]],
        dict[str, list[PitchBendEvent]],
        list[KeySignatureEvent],
        list[tuple[float, str]],
        InterchangeReport,
    ]:
        """Resolve active symbolic tracks, controllers, keys, markers, and drop diagnostics."""
        target_label = "Standard MIDI" if format_name == "midi" else "Score"
        active_report = (
            report
            if report is not None
            else InterchangeReport(format=format_name, direction="export")
        )
        tl = self.timeline
        total_beats = tl._bars_to_beats(self.bars)
        any_solo = any(
            self._is_effectively_soloed("track", name) for name in self.tracks
        )

        sections = self.playlist.sections

        tracks_notes: dict[str, list[NoteEvent]] = {}
        tracks_cc: dict[str, list[CCEvent]] = {}
        tracks_bends: dict[str, list[PitchBendEvent]] = {}

        for track in self.tracks.values():
            eff_muted = self._is_effectively_muted("track", track.name)
            eff_soloed = self._is_effectively_soloed("track", track.name)
            if not include_muted_tracks and (
                eff_muted or (any_solo and not eff_soloed and not track.solo_safe)
            ):
                continue
            if track.fx is not None and len(track.fx) > 0:
                active_report.add_dropped(
                    "effects",
                    f"{track.name}:fx_chain",
                    f"Track FXChain ({len(track.fx)} stage(s)) cannot be represented in {target_label}.",
                )
            if track.audio is not None:
                active_report.add_dropped(
                    "audio",
                    f"{track.name}:audio",
                    f"Pre-rendered Track.audio buffer cannot be represented in {target_label}.",
                )
            for lane_name, lane_obj in (
                ("volume_automation", track.volume_automation),
                ("pan_automation", track.pan_automation),
                ("width_automation", track.width_automation),
            ):
                if lane_obj is not None:
                    active_report.add_dropped(
                        "automation",
                        f"{track.name}:{lane_name}",
                        f"Track '{lane_name}' curve is not converted to {target_label}.",
                    )

            clips = self._merged_clips(track)
            for c in clips:
                if getattr(c, "mute", False) or sections.is_muted_at(
                    float(c.start_beat)
                ):
                    continue
                if float(c.start_beat) >= total_beats:
                    continue
                if isinstance(c, AudioClip):
                    active_report.add_dropped(
                        "audio",
                        f"{track.name}:AudioClip@{float(c.start_beat):.3f}",
                        f"{target_label} cannot represent AudioClip audio lanes.",
                    )
                elif isinstance(c, AutomationClip):
                    active_report.add_dropped(
                        "automation",
                        f"{track.name}:AutomationClip@{float(c.start_beat):.3f}",
                        f"{target_label} export does not convert AutomationClip parameter curves.",
                    )

            raw_notes, raw_cc, raw_bends = self._resolve_track_midi_events(
                track, tl, total_beats=total_beats, clip_controllers=True
            )
            if raw_notes or raw_cc or raw_bends:
                notes = sorted(
                    raw_notes, key=lambda e: (e.start_beat, e.pitch, e.channel)
                )
                cc_events = sorted(
                    raw_cc, key=lambda e: (e.beat, e.channel, e.controller)
                )
                pitch_bends = sorted(raw_bends, key=lambda e: (e.beat, e.channel))
                tracks_notes[track.name] = notes
                if cc_events:
                    tracks_cc[track.name] = cc_events
                if pitch_bends:
                    tracks_bends[track.name] = pitch_bends

        for bus in self.buses.values():
            if bus.fx is not None and len(bus.fx) > 0:
                active_report.add_dropped(
                    "effects",
                    f"bus:{bus.name}:fx_chain",
                    f"Bus FXChain ({len(bus.fx)} stage(s)) cannot be represented in {target_label}.",
                )
        if self.master_fx is not None and len(self.master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "master:fx_chain",
                f"Master FXChain ({len(self.master_fx)} stage(s)) cannot be represented in {target_label}.",
            )
        if self.post_master_fx is not None and len(self.post_master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "post_master:fx_chain",
                f"Post-master FXChain ({len(self.post_master_fx)} stage(s)) cannot be represented in {target_label}.",
            )

        derived_keys: list[KeySignatureEvent] = []
        if self.playlist.key_map.markers:
            derived_keys = list(
                _derive_key_signatures(
                    self.playlist.key_map, active_report, max_beat=total_beats
                )
            )

        pl_markers: list[tuple[float, str]] = [
            (float(m.beat), str(m.name))
            for m in getattr(getattr(self.playlist, "markers", None), "markers", ())
            if float(m.beat) <= total_beats + 1e-6
        ]

        return (
            tracks_notes,
            tracks_cc,
            tracks_bends,
            derived_keys,
            pl_markers,
            active_report,
        )

    def _build_score_data(
        self,
        *,
        include_muted_tracks: bool = False,
        report: InterchangeReport | None = None,
    ) -> tuple[Any, InterchangeReport]:
        """Build a ``ScoreData`` snapshot and ``InterchangeReport`` from this Session."""
        from vibewhl.core.score_io import ScoreData, _parse_key_string
        from vibewhl.theory.harmony import Key

        tracks_notes, _cc, _bends, derived_keys, _markers, active_report = (
            self._resolve_symbolic_export(
                format_name="score",
                include_muted_tracks=include_muted_tracks,
                report=report,
            )
        )
        key_sigs: list[tuple[float, Key]] = []
        for ke in derived_keys:
            try:
                key_sigs.append((float(ke.beat), _parse_key_string(str(ke.key))))
            except (TypeError, ValueError):
                continue
        score = ScoreData(
            parts=tracks_notes,
            bpm=float(self.bpm),
            beats_per_bar=int(self.beats_per_bar),
            tempo_points=list(self.tempo_points),
            key_signatures=key_sigs,
            meter_map=self.meter_map,
            title=str(self.title),
        )
        return score, active_report

    def export_score(
        self,
        path: str | Path,
        *,
        include_muted_tracks: bool = False,
        report: InterchangeReport | None = None,
    ) -> InterchangeReport:
        """Export active symbolic tracks in this Session to MusicXML, MXL, ABC, or LilyPond."""
        from vibewhl.core.score_io import export_score as _export_score_file

        score, active_report = self._build_score_data(
            include_muted_tracks=include_muted_tracks, report=report
        )
        file_report = _export_score_file(score, path)
        active_report.converted.extend(file_report.converted)
        active_report.approximated.extend(file_report.approximated)
        active_report.dropped.extend(file_report.dropped)
        active_report.info.extend(file_report.info)
        return active_report

    def export_midi(
        self,
        path: str | Path,
        *,
        ticks_per_beat: int = 480,
        tempo_step_beats: float = 0.25,
        include_muted_tracks: bool = False,
        key_signatures: Sequence[KeySignatureEvent | tuple[float, str]] | None = None,
        program_changes: Mapping[
            str,
            Sequence[ProgramChangeEvent | tuple[float, int] | tuple[float, int, int]],
        ]
        | None = None,
        lyrics: Sequence[tuple[float, str]] | None = None,
        cue_markers: Sequence[tuple[float, str]] | None = None,
        aftertouch_events: Mapping[str, Sequence[Any]] | Sequence[Any] | None = None,
        polytouch_events: Mapping[str, Sequence[Any]] | Sequence[Any] | None = None,
        midi_type: Literal[0, 1] = 1,
        mpe: bool = False,
        mpe_zone: Literal["lower", "upper"] = "lower",
        mpe_member_channels: int = 15,
        mpe_pitch_bend_range: float = 48.0,
        report: InterchangeReport | None = None,
    ) -> MidiExportResult:
        """Export active ``PatternClip`` tracks in this Session to a Type-1 MIDI file."""
        (
            tracks_notes,
            tracks_cc,
            tracks_bends,
            derived_keys,
            pl_markers,
            active_report,
        ) = self._resolve_symbolic_export(
            format_name="midi",
            include_muted_tracks=include_muted_tracks,
            report=report,
        )
        resolved_keys: list[KeySignatureEvent | tuple[float, str]] | None = (
            list(key_signatures)
            if key_signatures is not None
            else (list(derived_keys) if derived_keys else None)
        )
        from vibewhl.assembly._session_scene import resolve_track_aftertouch_events

        tl_export = self.timeline
        total_export_beats = float(tl_export.bars_to_beats(self.bars))
        tracks_at: dict[str, list[Any]] = {}
        tracks_poly: dict[str, list[Any]] = {}
        for trk in self.tracks.values():
            if trk.mute and not include_muted_tracks:
                continue
            if trk.name not in tracks_notes:
                continue
            at_ev, poly_ev = resolve_track_aftertouch_events(
                self,
                trk,
                tl_export,
                total_beats=total_export_beats,
                clip_controllers=True,
            )
            if at_ev:
                tracks_at[trk.name] = at_ev
            if poly_ev:
                tracks_poly[trk.name] = poly_ev

        eff_at: Mapping[str, Sequence[Any]] | Sequence[Any] | None = aftertouch_events
        if aftertouch_events is None:
            eff_at = tracks_at or None
        elif isinstance(aftertouch_events, Mapping) and tracks_at:
            merged_at: dict[str, list[Any]] = {k: list(v) for k, v in tracks_at.items()}
            for k, v in aftertouch_events.items():
                merged_at[str(k)] = list(v)
            eff_at = merged_at

        eff_poly: Mapping[str, Sequence[Any]] | Sequence[Any] | None = polytouch_events
        if polytouch_events is None:
            eff_poly = tracks_poly or None
        elif isinstance(polytouch_events, Mapping) and tracks_poly:
            merged_poly: dict[str, list[Any]] = {
                k: list(v) for k, v in tracks_poly.items()
            }
            for k, v in polytouch_events.items():
                merged_poly[str(k)] = list(v)
            eff_poly = merged_poly

        out_path = _export_midi_file(
            tracks_notes,
            path,
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            ticks_per_beat=ticks_per_beat,
            tempo_points=self.tempo_points or None,
            tempo_step_beats=tempo_step_beats,
            cc_events=tracks_cc or None,
            pitch_bends=tracks_bends or None,
            program_changes=program_changes,
            key_signatures=resolved_keys,
            meter_map=self.meter_map,
            markers=pl_markers or None,
            lyrics=lyrics,
            cue_markers=cue_markers,
            aftertouch_events=eff_at,
            polytouch_events=eff_poly,
            midi_type=midi_type,
            mpe=mpe,
            mpe_zone=mpe_zone,
            mpe_member_channels=mpe_member_channels,
            mpe_pitch_bend_range=mpe_pitch_bend_range,
            report=active_report,
        )
        return MidiExportResult(out_path, report=active_report)

    def export_cues(
        self,
        path: str | Path,
        *,
        format: str | None = None,
        fps: float = 24.0,
        include_sections: bool = True,
        include_markers: bool = True,
        report: InterchangeReport | None = None,
    ) -> InterchangeReport:
        """Export Session markers and/or sections to CSV, EDL, FCPXML, SRT, or WebVTT."""
        from vibewhl.core.timeline_interchange import (
            cues_from_lanes,
            export_timeline_cues,
        )

        cues = cues_from_lanes(
            self.timeline,
            markers=self.playlist.markers if include_markers else None,
            sections=self.playlist.sections if include_sections else None,
        )
        return export_timeline_cues(
            cues,
            path,
            format=format,
            fps=fps,
            title=str(self.title),
            report=report,
        )

    def import_cues(
        self,
        path: str | Path,
        *,
        format: str | None = None,
        fps: float = 24.0,
        replace: bool = False,
    ) -> InterchangeReport:
        """Import timeline cues from CSV, EDL, FCPXML, SRT, or WebVTT onto this Session."""
        from vibewhl.core.timeline_interchange import (
            apply_cues_to_lanes,
            import_timeline_cues,
        )

        cues, report = import_timeline_cues(path, format=format, fps=fps)
        return apply_cues_to_lanes(
            cues,
            self.timeline,
            markers=self.playlist.markers,
            sections=self.playlist.sections,
            replace=replace,
            report=report,
        )

    def _resolve_export_plan(
        self,
        *,
        exports: ExportConfig | Sequence[ExportConfig] | None,
        export_m4a: bool,
        m4a_bitrate: str,
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        metadata: ExportMetadata | Mapping[str, Any] | None,
        include_metadata: bool,
        export_date: str | None = None,
    ) -> tuple[
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    ]:
        """Validate and resolve mix, stem, and bus export plans fail-fast."""
        base_meta = ExportMetadata.coerce(metadata)
        if include_metadata:
            from vibewhl.core.export import CueMarker

            default_key: str | None = None
            key_markers = getattr(
                getattr(self.playlist, "key_map", None), "markers", ()
            )
            if key_markers:
                km0 = key_markers[0]
                default_key = str(
                    getattr(km0, "label", "") or f"{km0.tonic} {km0.mode}"
                ).strip()

            default_cues: list[CueMarker] = []
            tl = self.timeline
            sec_list = getattr(getattr(self.playlist, "sections", None), "sections", ())
            for sec in sec_list:
                pos_samples = max(0, int(tl.beats_to_samples(float(sec.start_beat))))
                default_cues.append(
                    CueMarker(position_samples=pos_samples, label=str(sec.name))
                )
            for mk in getattr(getattr(self.playlist, "markers", None), "markers", ()):
                pos_samples = max(0, int(tl.beats_to_samples(float(mk.beat))))
                default_cues.append(
                    CueMarker(position_samples=pos_samples, label=str(mk.name))
                )

            base_meta = (
                base_meta.merged_with_defaults(
                    title=self.title,
                    bpm=self.bpm,
                    key=default_key,
                    cue_markers=default_cues,
                )
                if base_meta is not None
                else ExportMetadata(
                    title=self.title,
                    bpm=self.bpm,
                    key=default_key,
                    cue_markers=tuple(default_cues),
                )
            )

        def _merge_cfg_meta(cfg: ExportConfig) -> ExportMetadata | None:
            if cfg.metadata is None:
                return base_meta
            if base_meta is None:
                return cfg.metadata
            return cfg.metadata.merged_over(base_meta)

        def _apply_defaults(cfg: ExportConfig, *, default_subtype: str) -> ExportConfig:
            fmt = ExportFormat.parse(cfg.format)
            bit_depth = cfg.bit_depth
            if (
                bit_depth is None
                and fmt
                in (
                    ExportFormat.WAV,
                    ExportFormat.RF64,
                    ExportFormat.W64,
                    ExportFormat.FLAC,
                    ExportFormat.AIFF,
                )
                and not (
                    fmt == ExportFormat.FLAC
                    and default_subtype.strip().upper() in ("FLOAT", "DOUBLE")
                )
            ):
                bit_depth = default_subtype
            eff_quality = (
                m4a_bitrate
                if fmt == ExportFormat.M4A and cfg.quality is None
                else cfg.quality
            )
            eff_clip_guard = clip_guard if cfg.clip_guard is None else cfg.clip_guard
            eff_dither = dither if cfg.dither is None else cfg.dither
            eff_seed = (
                dither_seed
                if cfg.dither_seed is None
                or (
                    cfg.dither_seed == 0
                    and dither_seed is not None
                    and dither_seed != 0
                )
                else cfg.dither_seed
            )
            eff_codec: str | None
            if fmt == ExportFormat.M4A:
                eff_codec = m4a_codec if cfg.m4a_codec is None else cfg.m4a_codec
                eff_max_peak = (
                    m4a_max_peak_dbfs
                    if cfg.m4a_max_peak_dbfs is None
                    else cfg.m4a_max_peak_dbfs
                )
            else:
                eff_codec = cfg.m4a_codec
                eff_max_peak = cfg.m4a_max_peak_dbfs
            return replace(
                cfg,
                bit_depth=bit_depth,
                quality=eff_quality,
                clip_guard=eff_clip_guard,
                dither=eff_dither,
                dither_seed=eff_seed,
                m4a_codec=eff_codec,
                m4a_max_peak_dbfs=eff_max_peak,
            )

        if exports is None:
            configs: list[ExportConfig] = [
                ExportConfig(
                    format=ExportFormat.WAV,
                    bit_depth=mix_subtype,
                    clip_guard=clip_guard,
                    dither=dither,
                    dither_seed=dither_seed,
                )
            ]
        elif isinstance(exports, ExportConfig):
            configs = [exports]
        elif isinstance(exports, Sequence) and not isinstance(exports, (str, bytes)):
            if len(exports) == 0:
                raise ValueError("exports must contain at least one ExportConfig.")
            configs = []
            for item in exports:
                if not isinstance(item, ExportConfig):
                    raise TypeError(
                        f"Each item in exports must be an ExportConfig, got {type(item).__name__}."
                    )
                configs.append(item)
        else:
            raise ValueError(
                f"exports must be an ExportConfig, sequence of ExportConfig, or None; "
                f"got {type(exports).__name__}."
            )

        if export_m4a:
            has_default_m4a = any(
                c.format == ExportFormat.M4A
                and (c.filename is None or c.filename == "mix.m4a")
                for c in configs
            )
            if not has_default_m4a:
                configs.append(
                    ExportConfig(
                        format=ExportFormat.M4A,
                        quality=m4a_bitrate,
                        clip_guard=clip_guard,
                        m4a_codec=m4a_codec,
                        m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                    )
                )

        mix_configs = [
            _apply_defaults(cfg, default_subtype=mix_subtype) for cfg in configs
        ]

        def _disambig_tag(cfg: ExportConfig) -> str:
            parts = [f"{cfg.sample_rate}hz"]
            if cfg.resolved_subtype is not None:
                parts.append(cfg.resolved_subtype.lower())
            elif cfg.resolved_quality is not None:
                parts.append(
                    re.sub(r"[^a-z0-9]+", "", str(cfg.resolved_quality).lower())
                )
            return "_".join(parts)

        unnamed_fmt_counts: dict[ExportFormat, int] = {}
        for cfg in mix_configs:
            if cfg.filename is None:
                fmt = ExportFormat.parse(cfg.format)
                unnamed_fmt_counts[fmt] = unnamed_fmt_counts.get(fmt, 0) + 1

        reserved_names = {"stems", "bus_stems", "report.json"}
        seen_filenames: set[str] = set()
        seen_keys: set[str] = set()
        mix_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []

        for cfg in mix_configs:
            fmt = ExportFormat.parse(cfg.format)
            if cfg.filename is not None:
                if "$" in cfg.filename:
                    from vibewhl.core._wildcards import (
                        WildcardContext,
                        format_bitdepth,
                        resolve_wildcard_template,
                    )
                    from vibewhl.core.buffer import SAMPLE_RATE

                    wctx = WildcardContext(
                        project=self.title or "mix",
                        tempo=self.bpm,
                        date=export_date or "",
                        format=fmt.value,
                        samplerate=cfg.sample_rate or SAMPLE_RATE,
                        bitdepth=format_bitdepth(cfg.resolved_subtype),
                    )
                    filename = resolve_wildcard_template(
                        cfg.filename,
                        wctx,
                        default_ext=f".{fmt.value}",
                    )
                else:
                    filename = cfg.filename
                key = filename
            elif unnamed_fmt_counts[fmt] == 1:
                filename = f"mix.{fmt.value}"
                key = fmt.value
            else:
                tag = _disambig_tag(cfg)
                filename = f"mix_{tag}.{fmt.value}"
                key = filename

            if filename in reserved_names:
                raise ValueError(
                    f"Export filename {filename!r} collides with a reserved render output."
                )
            if filename in seen_filenames:
                raise ValueError(
                    f"Duplicate export filename {filename!r}. Specify distinct filename=... values."
                )
            seen_filenames.add(filename)
            if key in seen_keys:
                key = filename
            seen_keys.add(key)
            mix_plan.append((key, filename, cfg, _merge_cfg_meta(cfg)))

        def _build_stem_plan(
            selected_cfgs: list[ExportConfig],
        ) -> list[tuple[str, str, ExportConfig, ExportMetadata | None]]:
            if not selected_cfgs:
                default_cfg = ExportConfig(
                    format=ExportFormat.WAV,
                    bit_depth=stem_subtype,
                    clip_guard=clip_guard,
                    dither=dither,
                    dither_seed=dither_seed,
                )
                return [("wav", ".wav", default_cfg, base_meta)]
            resolved_cfgs = [
                _apply_defaults(c, default_subtype=stem_subtype) for c in selected_cfgs
            ]
            fmt_counts: dict[ExportFormat, int] = {}
            for c in resolved_cfgs:
                fmt = ExportFormat.parse(c.format)
                fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
            seen_suffixes: set[str] = set()
            for c in resolved_cfgs:
                fmt = ExportFormat.parse(c.format)
                if fmt_counts[fmt] == 1:
                    suffix = f".{fmt.value}"
                    key = fmt.value
                else:
                    tag = _disambig_tag(c)
                    suffix = f"_{tag}.{fmt.value}"
                    key = f"{fmt.value}_{tag}"
                if suffix in seen_suffixes:
                    raise ValueError(
                        f"Duplicate stem export suffix {suffix!r} in exports configuration."
                    )
                seen_suffixes.add(suffix)
                plan.append((key, suffix, c, _merge_cfg_meta(c)))
            return plan

        stem_cfgs = [c for c in configs if c.include_stems]
        bus_cfgs = [c for c in configs if c.include_bus_stems or c.include_stems]
        return mix_plan, _build_stem_plan(stem_cfgs), _build_stem_plan(bus_cfgs)

    def auto_sample_track(
        self,
        track_name: str,
        output_dir: str | Path,
        config: Any | None = None,
        *,
        include_fx: bool = True,
        replace_track: bool = False,
        sfz_filename: str | None = None,
    ) -> Any:
        """Auto-sample an instrument track (optionally baking its FXChain) into WAV + SFZ."""
        from vibewhl.core.errors import ParameterValidationError
        from vibewhl.core.timeline import Timeline
        from vibewhl.instruments.autosampler import (
            AutoSampleConfig,
            _resolve_render_callable,
            auto_sample,
        )

        track = self.get_track(track_name)
        if track.instrument is None:
            raise ParameterValidationError(
                f"Track {track_name!r} has no instrument to auto-sample."
            )
        cfg = (
            config
            if config is not None
            else AutoSampleConfig(name=track.name, bpm=float(self.bpm))
        )
        inst = track.instrument
        fx_chain = track.fx if (include_fx and track.fx is not None) else None
        resolved_render = _resolve_render_callable(inst)

        def _track_renderer(
            note_evt: Any, tl: Timeline, total_samples: int
        ) -> AudioBuffer:
            render_fn, accepts_tl, accepts_ts = resolved_render
            kwargs: dict[str, Any] = {}
            if accepts_tl:
                kwargs["timeline"] = tl
            if accepts_ts:
                kwargs["total_samples"] = total_samples
            buf = render_fn([note_evt], **kwargs).pad_or_trim(total_samples)
            if fx_chain is not None:
                buf = fx_chain.process(buf, timeline=tl).pad_or_trim(total_samples)
            return buf

        result = auto_sample(
            inst,
            output_dir,
            config=cfg,
            sfz_filename=sfz_filename,
            renderer=_track_renderer,
        )
        if replace_track:
            track.instrument = result.to_sfz_instrument()
            if include_fx:
                track.fx = None
            track.freeze_state = None
        return result
