"""Session mixin: _SessionExportMixin."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.core.buffer import (
    ClipGuard,
)
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.midi_io import (
    KeySignatureEvent,
    MidiExportResult,
    ProgramChangeEvent,
)
from vibewhl.core.midi_io import export_midi as _export_midi_file
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    PatternClip,
    expand_pattern_clip,
    filter_events_for_muted_sections,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionExportMixin(_SessionMixinHost):
    """Internal Session mixin."""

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
        report: InterchangeReport | None = None,
    ) -> MidiExportResult:
        """Export active ``PatternClip`` tracks in this Session to a Type-1 MIDI file.

        Expands non-muted ``PatternClip`` instances (respecting muted sections and
        track mute/solo state unless ``include_muted_tracks=True``), preserving
        ``NoteEvent``, ``CCEvent``, ``PitchBendEvent``, ``tempo_points``, and
        ``meter_map``. Audio-only ``AudioClip`` tracks, FX chains, and other
        non-MIDI features are omitted and recorded in the returned
        ``MidiExportResult.report`` (and in ``report`` if supplied).
        """
        active_report = (
            report
            if report is not None
            else InterchangeReport(format="midi", direction="export")
        )
        tl = self.timeline
        total_beats = tl._bars_to_beats(self.bars)
        any_solo = any(t.solo for t in self.tracks.values())

        sections = self.playlist.sections

        tracks_notes: dict[str, list[NoteEvent]] = {}
        tracks_cc: dict[str, list[CCEvent]] = {}
        tracks_bends: dict[str, list[PitchBendEvent]] = {}

        for track in self.tracks.values():
            if not include_muted_tracks and (
                track.mute or (any_solo and not track.solo)
            ):
                continue
            if track.fx is not None and len(track.fx) > 0:
                active_report.add_dropped(
                    "effects",
                    f"{track.name}:fx_chain",
                    f"Track FXChain ({len(track.fx)} stage(s)) cannot be represented in Standard MIDI.",
                )
            if track.audio is not None:
                active_report.add_dropped(
                    "audio",
                    f"{track.name}:audio",
                    "Pre-rendered Track.audio buffer cannot be represented in Standard MIDI.",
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
                        f"Track '{lane_name}' curve is not converted to Standard MIDI.",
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
                        "Standard MIDI cannot represent AudioClip audio lanes.",
                    )
                elif isinstance(c, AutomationClip):
                    active_report.add_dropped(
                        "automation",
                        f"{track.name}:AutomationClip@{float(c.start_beat):.3f}",
                        "Standard MIDI export does not convert AutomationClip parameter curves.",
                    )

            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and float(c.start_beat) < total_beats
                and sections.has_unmuted_overlap(
                    float(c.start_beat), min(float(c.end_beat), total_beats)
                )
            ]
            if not live_pattern_clips:
                continue

            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                fk = bool(pc.follow_key or track.follow_key)
                km = pc.key_mode if pc.follow_key else track.key_mode
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                    key_map=self.playlist.key_map,
                    follow_key=fk,
                    key_mode=km,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                )
                n, cc, bends = filter_events_for_muted_sections(n, cc, bends, sections)
                notes.extend(e for e in n if float(e.start_beat) < total_beats)
                cc_events.extend(e for e in cc if float(e.beat) < total_beats)
                pitch_bends.extend(e for e in bends if float(e.beat) < total_beats)

            if notes and track.midi_fx is not None:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                notes, cc_events, pitch_bends = track.midi_fx.process(
                    notes,
                    cc_events,
                    pitch_bends,
                    key_resolver=self.playlist.key_map.key_at,
                )
                notes, cc_events, pitch_bends = filter_events_for_muted_sections(
                    notes, cc_events, pitch_bends, sections
                )
                notes = [e for e in notes if float(e.start_beat) < total_beats]
                cc_events = [e for e in cc_events if float(e.beat) < total_beats]
                pitch_bends = [e for e in pitch_bends if float(e.beat) < total_beats]

            if notes or cc_events or pitch_bends:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                cc_events.sort(key=lambda e: (e.beat, e.channel, e.controller))
                pitch_bends.sort(key=lambda e: (e.beat, e.channel))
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
                    f"Bus FXChain ({len(bus.fx)} stage(s)) cannot be represented in Standard MIDI.",
                )
        if self.master_fx is not None and len(self.master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "master:fx_chain",
                f"Master FXChain ({len(self.master_fx)} stage(s)) cannot be represented in Standard MIDI.",
            )
        if self.post_master_fx is not None and len(self.post_master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "post_master:fx_chain",
                f"Post-master FXChain ({len(self.post_master_fx)} stage(s)) cannot be represented in Standard MIDI.",
            )

        resolved_keys: list[KeySignatureEvent | tuple[float, str]] | None = (
            list(key_signatures) if key_signatures is not None else None
        )
        if resolved_keys is None and self.playlist.key_map.markers:
            import mido

            derived_keys: list[KeySignatureEvent] = []
            for marker in self.playlist.key_map.markers:
                if float(marker.start_beat) >= total_beats:
                    continue
                mode_l = marker.mode.strip().lower()
                if mode_l in ("major", "ionian"):
                    key_str = marker.tonic
                elif mode_l in ("minor", "aeolian", "natural_minor"):
                    key_str = f"{marker.tonic}m"
                else:
                    active_report.add_dropped(
                        "key_signature",
                        f"key_marker:{marker.tonic} {marker.mode}@{float(marker.start_beat):.3f}",
                        f"MIDI key_signature meta message only supports major/minor, not mode '{marker.mode}'.",
                    )
                    continue
                try:
                    mido.MetaMessage("key_signature", key=key_str, time=0)
                except ValueError:
                    active_report.add_dropped(
                        "key_signature",
                        f"key_marker:{key_str}@{float(marker.start_beat):.3f}",
                        f"Key signature '{key_str}' is not valid in Standard MIDI.",
                    )
                    continue
                derived_keys.append(
                    KeySignatureEvent(key=key_str, beat=float(marker.start_beat))
                )
            if derived_keys:
                resolved_keys = list(derived_keys)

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
            report=active_report,
        )
        return MidiExportResult(out_path, report=active_report)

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
            sec_list = getattr(getattr(self.playlist, "sections", None), "sections", ())
            if sec_list:
                tl = self.timeline
                for sec in sec_list:
                    pos_samples = max(
                        0, int(tl.beats_to_samples(float(sec.start_beat)))
                    )
                    default_cues.append(
                        CueMarker(position_samples=pos_samples, label=str(sec.name))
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
                and fmt in (ExportFormat.WAV, ExportFormat.FLAC, ExportFormat.AIFF)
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
