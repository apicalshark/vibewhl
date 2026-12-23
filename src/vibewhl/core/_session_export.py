"""MIDI export and render export planning for Session."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.midi_io import KeySignatureEvent, ProgramChangeEvent
from vibewhl.core.midi_io import export_midi as _export_midi_file
from vibewhl.core.playlist import (
    Clip,
    PatternClip,
    expand_pattern_clip,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent


class _SessionExportMixin:
    """MIDI export and render export planning for Session."""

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
            Sequence[
                ProgramChangeEvent | tuple[float, int] | tuple[float, int, int]
            ],
        ]
        | None = None,
    ) -> Path:
        """Export active ``PatternClip`` tracks in this Session to a Type-1 MIDI file.

        Expands non-muted ``PatternClip`` instances (respecting muted sections and
        track mute/solo state unless ``include_muted_tracks=True``), preserving
        ``NoteEvent``, ``CCEvent``, ``PitchBendEvent``, ``tempo_points``, and
        ``meter_map``. Audio-only ``AudioClip`` tracks are omitted.
        """
        tl = self.timeline
        total_beats = tl._bars_to_beats(self.bars)
        any_solo = any(t.solo for t in self.tracks.values())

        def _section_muted(clip: Clip) -> bool:
            return self.playlist.sections.is_muted_at(float(clip.start_beat))

        tracks_notes: dict[str, list[NoteEvent]] = {}
        tracks_cc: dict[str, list[CCEvent]] = {}
        tracks_bends: dict[str, list[PitchBendEvent]] = {}

        for track in self.tracks.values():
            if not include_muted_tracks and (
                track.mute or (any_solo and not track.solo)
            ):
                continue
            clips = self._merged_clips(track)
            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and not _section_muted(c)
                and float(c.start_beat) < total_beats
            ]
            if not live_pattern_clips:
                continue

            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                )
                notes.extend(e for e in n if float(e.start_beat) < total_beats)
                cc_events.extend(e for e in cc if float(e.beat) < total_beats)
                pitch_bends.extend(e for e in bends if float(e.beat) < total_beats)

            if notes or cc_events or pitch_bends:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                cc_events.sort(key=lambda e: (e.beat, e.channel, e.controller))
                pitch_bends.sort(key=lambda e: (e.beat, e.channel))
                tracks_notes[track.name] = notes
                if cc_events:
                    tracks_cc[track.name] = cc_events
                if pitch_bends:
                    tracks_bends[track.name] = pitch_bends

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
                    continue
                try:
                    mido.MetaMessage("key_signature", key=key_str, time=0)
                except ValueError:
                    continue
                derived_keys.append(
                    KeySignatureEvent(key=key_str, beat=float(marker.start_beat))
                )
            if derived_keys:
                resolved_keys = derived_keys

        return _export_midi_file(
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
        )

    def _resolve_export_plan(
        self,
        *,
        exports: ExportConfig | Sequence[ExportConfig] | None,
        export_m4a: bool,
        m4a_bitrate: str,
        metadata: ExportMetadata | Mapping[str, Any] | None,
        include_metadata: bool,
    ) -> tuple[
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    ]:
        """Validate and resolve mix, stem, and bus export plans fail-fast."""
        base_meta = ExportMetadata.coerce(metadata)
        if include_metadata:
            base_meta = (
                base_meta.merged_with_defaults(title=self.title, bpm=self.bpm)
                if base_meta is not None
                else ExportMetadata(title=self.title, bpm=self.bpm)
            )

        def _merge_cfg_meta(cfg: ExportConfig) -> ExportMetadata | None:
            if cfg.metadata is None:
                return base_meta
            if base_meta is None:
                return cfg.metadata
            return ExportMetadata(
                title=cfg.metadata.title
                if cfg.metadata.title is not None
                else base_meta.title,
                artist=cfg.metadata.artist
                if cfg.metadata.artist is not None
                else base_meta.artist,
                album=cfg.metadata.album
                if cfg.metadata.album is not None
                else base_meta.album,
                comment=cfg.metadata.comment
                if cfg.metadata.comment is not None
                else base_meta.comment,
                bpm=cfg.metadata.bpm if cfg.metadata.bpm is not None else base_meta.bpm,
            )

        if exports is None:
            configs: list[ExportConfig] = [ExportConfig(format=ExportFormat.WAV)]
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
                configs.append(ExportConfig(format=ExportFormat.M4A, quality=m4a_bitrate))

        def _disambig_tag(cfg: ExportConfig) -> str:
            parts = [f"{cfg.sample_rate}hz"]
            if cfg.resolved_subtype is not None:
                parts.append(cfg.resolved_subtype.lower())
            elif cfg.resolved_quality is not None:
                parts.append(re.sub(r"[^a-z0-9]+", "", str(cfg.resolved_quality).lower()))
            return "_".join(parts)

        unnamed_fmt_counts: dict[ExportFormat, int] = {}
        for cfg in configs:
            if cfg.filename is None:
                fmt = ExportFormat.parse(cfg.format)
                unnamed_fmt_counts[fmt] = unnamed_fmt_counts.get(fmt, 0) + 1

        reserved_names = {"stems", "bus_stems", "report.json"}
        seen_filenames: set[str] = set()
        seen_keys: set[str] = set()
        mix_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []

        for cfg in configs:
            fmt = ExportFormat.parse(cfg.format)
            if cfg.filename is not None:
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
                default_cfg = ExportConfig(format=ExportFormat.WAV)
                return [("wav", ".wav", default_cfg, None)]
            fmt_counts: dict[ExportFormat, int] = {}
            for c in selected_cfgs:
                fmt = ExportFormat.parse(c.format)
                fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
            seen_suffixes: set[str] = set()
            for c in selected_cfgs:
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

