"""Dedicated CLI interchange, audio/symbolic conversion, mastering, and transcription commands.

Registers flat commands on the root Typer ``app`` via
:func:`register_interchange_commands`:

- ``convert`` (audio WAV/FLAC/MP3/OGG/AIFF/M4A & symbolic MIDI/MusicXML/MXL/ABC/LilyPond/MuseScore)
- ``master`` (wraps ``master_bus`` + ``DELIVERY_PRESETS``)
- ``transcribe`` (wraps ``audio_to_midi``)
- ``import-midi``, ``export-midi``
- ``import-score``, ``export-score``
- ``import-rpp``, ``export-rpp``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from vibewhl.core.errors import AssetNotFoundError

_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif", ".m4a"}
)
_AUDIO_EXT_TO_FORMAT: dict[str, str] = {
    ".wav": "wav",
    ".flac": "flac",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".aiff": "aiff",
    ".aif": "aiff",
    ".m4a": "m4a",
}
_MIDI_EXTS: frozenset[str] = frozenset({".mid", ".midi"})
_SCORE_IN_EXTS: frozenset[str] = frozenset(
    {".musicxml", ".xml", ".mxl", ".abc", ".ly", ".mscz", ".mscx"}
)
_SCORE_OUT_EXTS: frozenset[str] = frozenset(
    {".musicxml", ".xml", ".mxl", ".abc", ".ly"}
)
_SYMBOLIC_IN_EXTS: frozenset[str] = _MIDI_EXTS | _SCORE_IN_EXTS
_SYMBOLIC_OUT_EXTS: frozenset[str] = _MIDI_EXTS | _SCORE_OUT_EXTS


def _guard_overwrite(cli: Any, output: Path, *, force: bool, dry_run: bool) -> None:
    if not dry_run and output.exists() and not force:
        raise cli.CLIInvalidArgumentError(
            f"Output file already exists: {output}. Pass --force to overwrite."
        )


def _session_to_notes_map(session: Any) -> dict[str, list[Any]]:
    """Deprecated helper to extract per-track NoteEvents from PatternClips in a Session."""
    import warnings

    warnings.warn(
        "_session_to_notes_map is deprecated; use Session.export_midi() or Session.export_score() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from vibewhl.core.playlist import PatternClip

    tracks_notes: dict[str, list[Any]] = {}
    for tname, track in session.tracks.items():
        collected: list[Any] = []
        for clip in getattr(track, "clips", ()):
            if isinstance(clip, PatternClip):
                offset = float(clip.start_beat)
                for note in clip.pattern.notes:
                    cp = note.model_copy(deep=True)
                    cp.start_beat = float(cp.start_beat) + offset
                    collected.append(cp)
        if collected:
            collected.sort(key=lambda n: (n.start_beat, n.pitch))
            tracks_notes[tname] = collected
    return tracks_notes


def register_interchange_commands(app: typer.Typer, *, cli: Any) -> None:
    """Register all interchange, conversion, mastering, and transcription commands."""

    @app.command("convert")
    def convert_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Input audio (.wav/.flac/.mp3/.ogg/.aiff/.m4a) or symbolic (.mid/.musicxml/.mxl/.abc/.ly/.mscz/.mscx) file."
            ),
        ],
        output: Annotated[
            Path,
            typer.Argument(
                help="Destination file path (target format inferred from extension)."
            ),
        ],
        sample_rate: Annotated[
            int | None,
            typer.Option(
                "--sample-rate",
                help="Optional target sample rate for audio conversion.",
            ),
        ] = None,
        bit_depth: Annotated[
            int | None,
            typer.Option(
                "--bit-depth",
                help="Optional target bit depth (16, 24, 32) for PCM audio.",
            ),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Validate inputs and report planned conversion without writing files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Convert audio files across WAV/FLAC/MP3/OGG/AIFF/M4A or symbolic files across MIDI and score formats."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )

        src_ext = source.suffix.lower()
        dst_ext = output.suffix.lower()
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        if src_ext in _AUDIO_EXTS and dst_ext in _AUDIO_EXTS:
            target_fmt = _AUDIO_EXT_TO_FORMAT[dst_ext]
            if dry_run:
                payload: dict[str, Any] = {
                    "dry_run": True,
                    "kind": "audio",
                    "source": str(source),
                    "output": str(output),
                    "format": target_fmt,
                    "would_overwrite": output.exists(),
                }
                if use_json:
                    cli._emit_json(payload)
                else:
                    typer.echo(
                        f"[dry-run] Would convert audio {source} -> {output} ({target_fmt})"
                    )
                return

            from vibewhl.core.export import ExportConfig, export_buffer
            from vibewhl.core.stream import read_audio_file

            buf = read_audio_file(source)
            cfg_kwargs: dict[str, Any] = {"format": target_fmt}
            if sample_rate is not None:
                cfg_kwargs["sample_rate"] = sample_rate
            if bit_depth is not None:
                cfg_kwargs["bit_depth"] = bit_depth
            output.parent.mkdir(parents=True, exist_ok=True)
            result = export_buffer(buf, output, config=ExportConfig(**cfg_kwargs))
            payload = {
                "kind": "audio",
                "source": str(source),
                "output": str(result.path),
                "format": result.format,
                "sample_rate": int(getattr(result, "sample_rate_hz", buf.sample_rate)),
                "duration_sec": round(float(buf.duration_seconds), 4),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"Converted audio: {source} -> {result.path} ({result.format})"
                )
            return

        if src_ext in _SYMBOLIC_IN_EXTS and dst_ext in _SYMBOLIC_OUT_EXTS:
            if dry_run:
                payload = {
                    "dry_run": True,
                    "kind": "symbolic",
                    "source": str(source),
                    "output": str(output),
                    "would_overwrite": output.exists(),
                }
                if use_json:
                    cli._emit_json(payload)
                else:
                    typer.echo(f"[dry-run] Would convert symbolic {source} -> {output}")
                return

            from vibewhl.core.midi_io import export_midi, import_midi
            from vibewhl.core.score_io import ScoreData, export_score, import_score

            in_report: Any | None = None
            if src_ext in _MIDI_EXTS:
                midi_data = import_midi(source)
                score = ScoreData.from_midi_data(midi_data, title=source.stem)
            else:
                score, in_report = import_score(source)

            output.parent.mkdir(parents=True, exist_ok=True)
            out_report: Any | None = None
            if dst_ext in _MIDI_EXTS:
                export_midi(score.parts, output, bpm=score.bpm)
            else:
                out_report = export_score(score, output)

            payload = {
                "kind": "symbolic",
                "source": str(source),
                "output": str(output),
                "parts": list(score.parts.keys()),
                "bpm": score.bpm,
            }
            if in_report is not None:
                payload["import_report"] = cli._serialize_interchange_report(in_report)
            if out_report is not None:
                payload["export_report"] = cli._serialize_interchange_report(out_report)
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"Converted symbolic: {source} -> {output} ({len(score.parts)} part(s))"
                )
            return

        raise cli.CLIInvalidArgumentError(
            f"Unsupported conversion from '{src_ext}' to '{dst_ext}'. "
            "Provide matching audio formats (.wav/.flac/.mp3/.ogg/.aiff/.m4a) "
            "or symbolic formats (.mid/.musicxml/.mxl/.abc/.ly/.mscz/.mscx)."
        )

    @app.command("master")
    def master_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file to master.")],
        output: Annotated[
            Path, typer.Argument(help="Destination mastered audio file.")
        ],
        preset: Annotated[
            str | None,
            typer.Option(
                "--preset",
                "-p",
                help="Delivery preset name from DELIVERY_PRESETS (e.g. spotify, apple_music, club, broadcast).",
            ),
        ] = None,
        target_lufs: Annotated[
            float | None,
            typer.Option(
                "--target-lufs",
                help="Target integrated loudness in LUFS (overrides preset).",
            ),
        ] = None,
        ceiling_dbtp: Annotated[
            float | None,
            typer.Option(
                "--ceiling-dbtp", help="True-peak ceiling in dBTP (overrides preset)."
            ),
        ] = None,
        look: Annotated[
            str | None,
            typer.Option("--look", help="Optional master look preset name."),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Validate mastering parameters without writing output.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Master an audio file using master_bus and DELIVERY_PRESETS."""
        from vibewhl.fx.master import DELIVERY_PRESETS, master_bus

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        if preset is not None and preset.strip().lower() not in DELIVERY_PRESETS:
            valid = ", ".join(sorted(DELIVERY_PRESETS))
            raise cli.CLIInvalidArgumentError(
                f"Unknown delivery preset '{preset}'. Available presets: {valid}"
            )

        resolved_lufs = target_lufs
        resolved_ceil = ceiling_dbtp
        if preset is not None:
            dp = DELIVERY_PRESETS[preset.strip().lower()]
            if resolved_lufs is None:
                resolved_lufs = float(dp.target_lufs)
            if resolved_ceil is None:
                resolved_ceil = float(dp.ceiling_dbtp)
        if resolved_lufs is None:
            resolved_lufs = -14.0
        if resolved_ceil is None:
            resolved_ceil = -1.0

        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "preset": preset,
                "target_lufs": resolved_lufs,
                "ceiling_dbtp": resolved_ceil,
                "look": look,
                "would_overwrite": output.exists(),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would master {source} -> {output} "
                    f"(target={resolved_lufs:.1f} LUFS, ceiling={resolved_ceil:.1f} dBTP)"
                )
            return

        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        mastered = master_bus(
            buf,
            target_lufs=resolved_lufs,
            ceiling_dbtp=resolved_ceil,
            look=look,
            delivery_preset=preset,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        out_ext = output.suffix.lower()
        target_fmt = _AUDIO_EXT_TO_FORMAT.get(out_ext, "wav")
        export_buffer(mastered, output, config=ExportConfig(format=target_fmt))
        payload = {
            "source": str(source),
            "output": str(output),
            "preset": preset,
            "target_lufs": resolved_lufs,
            "ceiling_dbtp": resolved_ceil,
            "peak_dbfs": round(float(mastered.peak_dbfs()), 2),
            "duration_sec": round(float(mastered.duration_seconds), 4),
        }
        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(
                f"Mastered {source} -> {output} "
                f"(target={resolved_lufs:.1f} LUFS, peak={payload['peak_dbfs']:.2f} dBFS)"
            )

    @app.command("transcribe")
    def transcribe_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file to transcribe.")],
        output: Annotated[
            Path,
            typer.Argument(help="Output MIDI (.mid/.midi) or JSON (.json) path."),
        ],
        mode: Annotated[
            Literal["melody", "drums", "harmony"],
            typer.Option(
                "--mode", "-m", help="Transcription mode: melody, drums, or harmony."
            ),
        ] = "melody",
        bpm: Annotated[
            float | None,
            typer.Option("--bpm", help="Optional tempo override in BPM."),
        ] = None,
        quantize: Annotated[
            float | None,
            typer.Option(
                "--quantize",
                help="Optional beat grid quantization (e.g. 0.25 for 16th notes).",
            ),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Validate inputs without transcribing or writing files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Transcribe an audio file to MIDI notes using audio_to_midi."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )
        valid_transcribe_exts = _MIDI_EXTS | {".json"}
        if output.suffix.lower() not in valid_transcribe_exts:
            raise cli.CLIInvalidArgumentError(
                f"Unsupported transcription output format '{output.suffix}'. "
                f"Expected one of: {', '.join(sorted(valid_transcribe_exts))}"
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "mode": mode,
                "bpm": bpm,
                "quantize": quantize,
                "would_overwrite": output.exists(),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would transcribe {source} ({mode}) -> {output}")
            return

        from vibewhl.core.midi_io import export_midi
        from vibewhl.core.transcription import transcribe_audio

        result = transcribe_audio(
            source,
            mode=mode,
            bpm=bpm,
            quantize_beats=quantize,
        )
        pattern = result.pattern
        eff_bpm = float(result.bpm)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".json":
            notes_data = [
                {
                    "pitch": int(n.pitch),
                    "start_beat": round(float(n.start_beat), 4),
                    "duration_beats": round(float(n.duration_beats), 4),
                    "velocity": int(n.velocity),
                }
                for n in pattern.notes
            ]
            output.write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "bpm": eff_bpm,
                        "tempo_detected": result.tempo_detected,
                        "notes": notes_data,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            export_midi({mode: pattern.notes}, output, bpm=eff_bpm)

        payload = {
            "source": str(source),
            "output": str(output),
            "mode": mode,
            "bpm": eff_bpm,
            "tempo_detected": result.tempo_detected,
            "note_count": len(pattern.notes),
        }
        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(f"Transcribed {len(pattern.notes)} notes ({mode}) -> {output}")

    @app.command("import-midi")
    def import_midi_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Path to a .mid/.midi file.")],
        output: Annotated[
            Path | None,
            typer.Option(
                "-o", "--output", help="Optional path to write MIDI inspection JSON."
            ),
        ] = None,
        scaffold: Annotated[
            Path | None,
            typer.Option(
                "--scaffold",
                help="Optional directory to scaffold a runnable Session script.",
            ),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Inspect MIDI file without writing output or scaffold files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output/scaffold files."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Import and inspect a Standard MIDI File (.mid/.midi), optionally scaffolding a Session."""
        from vibewhl.core.midi_io import import_midi

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(f"MIDI file not found: {source}", path=str(source))
        if output is not None:
            _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        midi_data = import_midi(source)
        tracks_summary = {
            name: len(notes) for name, notes in getattr(midi_data, "tracks", {}).items()
        }
        payload: dict[str, Any] = {
            "source": str(source),
            "bpm": float(getattr(midi_data, "bpm", 120.0) or 120.0),
            "tracks": tracks_summary,
            "total_notes": sum(tracks_summary.values()),
            "dry_run": dry_run,
        }

        if not dry_run:
            if scaffold is not None:
                from vibewhl.cli_templates import scaffold_from_source

                payload["scaffold"] = scaffold_from_source(
                    source, scaffold, force=force, filename="song.py"
                )
            if output is not None:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )
                payload["output"] = str(output)

        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(
                f"Imported MIDI: {source} ({payload['bpm']:g} BPM, "
                f"{len(tracks_summary)} track(s), {payload['total_notes']} notes)"
            )

    @app.command("export-midi")
    def export_midi_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a Session script (.py) or score file to export as MIDI."
            ),
        ],
        output: Annotated[Path, typer.Argument(help="Destination .mid file path.")],
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate inputs without writing the MIDI file."
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Export a vibewhl Session script or score file to a Standard MIDI File (.mid)."""
        from vibewhl.core.midi_io import export_midi
        from vibewhl.core.score_io import import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )
        if output.suffix.lower() not in _MIDI_EXTS:
            raise cli.CLIInvalidArgumentError(
                f"Unsupported MIDI output format '{output.suffix}'. "
                f"Expected one of: {', '.join(sorted(_MIDI_EXTS))}"
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        captured_stdout = ""
        report_obj: Any = None
        if source.suffix.lower() in _SCORE_IN_EXTS:
            score, report_obj = import_score(source)
            tracks_notes = score.parts
            bpm = score.bpm
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                export_midi(tracks_notes, output, bpm=bpm)
        else:
            session, captured_stdout = cli._load_session_from_script_with_stdout(
                source, capture_stdout=use_json, debug=debug_active
            )
            bpm = float(session.bpm)
            if dry_run:
                tracks_notes, _, _, _, _, report_obj = session._resolve_symbolic_export(
                    format_name="midi"
                )
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                tracks_notes, _, _, _, _, _ = session._resolve_symbolic_export(
                    format_name="midi"
                )
                res = session.export_midi(output)
                report_obj = res.report

        payload: dict[str, Any] = {
            "source": str(source),
            "output": str(output),
            "bpm": bpm,
            "tracks": {k: len(v) for k, v in tracks_notes.items()},
            "dry_run": dry_run,
        }
        if report_obj is not None:
            payload["report"] = cli._serialize_interchange_report(report_obj)
        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(payload)
        else:
            prefix = "[dry-run] Would export" if dry_run else "Exported"
            typer.echo(f"{prefix} MIDI: {output} ({len(tracks_notes)} track(s))")
            if report_obj is not None and not report_obj.is_lossless:
                typer.echo(report_obj.summary())

    @app.command("import-score")
    def import_score_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a score file (.musicxml/.xml/.mxl/.abc/.ly/.mscz/.mscx)."
            ),
        ],
        output: Annotated[
            Path | None,
            typer.Option(
                "-o", "--output", help="Optional path to write score inspection JSON."
            ),
        ] = None,
        scaffold: Annotated[
            Path | None,
            typer.Option(
                "--scaffold",
                help="Optional directory to scaffold a runnable Session script.",
            ),
        ] = None,
        written_pitch: Annotated[
            bool,
            typer.Option(
                "--written-pitch",
                help="Keep transposing instruments in written pitch instead of sounding pitch.",
            ),
        ] = False,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Inspect score without writing output or scaffold files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output/scaffold files."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Import a MusicXML, MXL, ABC, LilyPond, or MuseScore file and report compatibility."""
        from vibewhl.core.score_io import import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(
                f"Score file not found: {source}", path=str(source)
            )
        if output is not None:
            _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        score, report = import_score(source)
        if written_pitch and score.is_sounding_pitch and score.part_transpositions:
            score = score.to_written_pitch()

        payload: dict[str, Any] = {
            "source": str(source),
            "title": score.title,
            "composer": score.composer,
            "bpm": score.bpm,
            "parts": {k: len(v) for k, v in score.parts.items()},
            "lyrics_count": len(score.lyrics),
            "is_sounding_pitch": score.is_sounding_pitch,
            "report": cli._serialize_interchange_report(report),
            "dry_run": dry_run,
        }
        if not dry_run:
            if scaffold is not None:
                from vibewhl.cli_templates import scaffold_from_source

                payload["scaffold"] = scaffold_from_source(
                    source, scaffold, force=force, filename="song.py"
                )
            if output is not None:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(
                    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
                )
                payload["output"] = str(output)

        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(
                f"Imported score: {source} ({score.bpm:g} BPM, "
                f"{len(score.parts)} part(s), {len(score.lyrics)} lyrics)"
            )
            typer.echo(report.summary())

    @app.command("export-score")
    def export_score_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a Session script (.py), MIDI (.mid), or score file."
            ),
        ],
        output: Annotated[
            Path,
            typer.Argument(help="Destination score path (.musicxml/.mxl/.abc/.ly)."),
        ],
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate inputs without writing the score file."
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Export a Session script, MIDI file, or score to MusicXML, MXL, ABC, or LilyPond."""
        from vibewhl.core.midi_io import import_midi
        from vibewhl.core.score_io import ScoreData, export_score, import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )
        if output.suffix.lower() not in _SCORE_OUT_EXTS:
            raise cli.CLIInvalidArgumentError(
                f"Unsupported score output format '{output.suffix}'. "
                f"Expected one of: {', '.join(sorted(_SCORE_OUT_EXTS))}"
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        captured_stdout = ""
        src_ext = source.suffix.lower()
        report_obj: Any = None
        if src_ext in _MIDI_EXTS:
            midi_data = import_midi(source)
            score = ScoreData.from_midi_data(midi_data, title=source.stem)
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                report_obj = export_score(score, output)
            parts_list = list(score.parts.keys())
        elif src_ext in _SCORE_IN_EXTS:
            score, _ = import_score(source)
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                report_obj = export_score(score, output)
            parts_list = list(score.parts.keys())
        else:
            session, captured_stdout = cli._load_session_from_script_with_stdout(
                source, capture_stdout=use_json, debug=debug_active
            )
            score, session_report = session._build_score_data()
            parts_list = list(score.parts.keys())
            if dry_run:
                report_obj = session_report
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                report_obj = session.export_score(output)

        report_data = (
            cli._serialize_interchange_report(report_obj)
            if report_obj is not None
            else None
        )
        payload: dict[str, Any] = {
            "source": str(source),
            "output": str(output),
            "parts": parts_list,
            "dry_run": dry_run,
        }
        if report_data is not None:
            payload["report"] = report_data

        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(payload)
        else:
            prefix = "[dry-run] Would export" if dry_run else "Exported"
            typer.echo(f"{prefix} score: {output}")
            if report_obj is not None and not report_obj.is_lossless:
                typer.echo(report_obj.summary())

    @app.command("export-rpp")
    def export_rpp_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a Python script defining `session` or `build_session()`, or a .dawproject/.rpp file."
            ),
        ],
        output: Annotated[Path, typer.Argument(help="Destination .rpp file path.")],
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate source without writing the .rpp file."
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output file if present."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Export a vibewhl Session to a REAPER .rpp file."""
        from vibewhl.assembly.dawproject import import_dawproject
        from vibewhl.assembly.rpp import export_rpp, import_rpp

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        if not source.exists():
            raise AssetNotFoundError(
                f"Source file not found: {source}", path=str(source)
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        captured_stdout = ""
        src_ext = source.suffix.lower()
        if src_ext == ".dawproject":
            session, _ = import_dawproject(source)
        elif src_ext == ".rpp":
            session, _ = import_rpp(source)
        else:
            session, captured_stdout = cli._load_session_from_script_with_stdout(
                source, capture_stdout=use_json, debug=debug_active
            )

        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "tracks": list(session.tracks.keys()),
                "buses": list(session.buses.keys()),
                "would_overwrite": output.exists(),
            }
            if use_json:
                if captured_stdout:
                    sys.stderr.write(captured_stdout)
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would export RPP: {source} -> {output}")
            return

        report = export_rpp(session, output)
        payload = {
            "source": str(source),
            "output": str(output),
            "report": cli._serialize_interchange_report(report),
        }
        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(payload)
        else:
            typer.echo(f"Exported RPP: {output}")
            typer.echo(report.summary())

    @app.command("import-rpp")
    def import_rpp_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Path to a REAPER .rpp file.")],
        output: Annotated[
            Path | None,
            typer.Option(
                "-o", "--output", help="Optional path to write Session inspection JSON."
            ),
        ] = None,
        scaffold: Annotated[
            Path | None,
            typer.Option(
                "--scaffold",
                help="Optional directory to scaffold a runnable Session script.",
            ),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Import and inspect without writing output or scaffold files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f", "--force", help="Overwrite existing output/scaffold files."
            ),
        ] = False,
        json_out: Annotated[
            bool,
            typer.Option("--json", help="Print structured JSON output."),
        ] = False,
        compact: Annotated[
            bool,
            typer.Option(
                "--compact", help="Emit single-line compact JSON without indentation."
            ),
        ] = False,
    ) -> None:
        """Import a REAPER .rpp file into a vibewhl Session and print compatibility summary."""
        from vibewhl.assembly.rpp import import_rpp

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(f"RPP file not found: {source}", path=str(source))
        if output is not None:
            _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        session, report = import_rpp(source)
        payload: dict[str, Any] = {
            "source": str(source),
            "bpm": session.bpm,
            "tracks": list(session.tracks.keys()),
            "buses": list(session.buses.keys()),
            "report": cli._serialize_interchange_report(report),
            "dry_run": dry_run,
        }

        if not dry_run:
            if scaffold is not None:
                from vibewhl.cli_templates import scaffold_from_source

                payload["scaffold"] = scaffold_from_source(
                    source, scaffold, force=force, filename="song.py"
                )
            if output is not None:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(
                    json.dumps(session.inspect(), indent=2) + "\n", encoding="utf-8"
                )
                payload["output"] = str(output)

        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(
                f"Imported RPP: {source} ({session.bpm:g} BPM, "
                f"{len(session.tracks)} track(s), {len(session.buses)} bus(es))"
            )
            typer.echo(report.summary())
