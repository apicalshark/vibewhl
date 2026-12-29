"""Dedicated CLI interchange, audio/symbolic conversion, mastering, and transcription commands.

Registers flat commands on the root Typer ``app`` via
:func:`register_interchange_commands`:

- ``convert`` (audio WAV/FLAC/MP3/OGG/OPUS/AIFF/M4A/RF64/W64 & symbolic MIDI/MusicXML/MXL/ABC/LilyPond/MuseScore)
- ``master`` (wraps ``master_bus`` + ``DELIVERY_PRESETS`` + optional reference Match EQ)
- ``transcribe`` (wraps ``audio_to_midi``)
- ``import-midi``, ``export-midi``
- ``import-score``, ``export-score``
- ``import-rpp``, ``export-rpp``
- ``import-cues``, ``export-cues``
- ``inspect``, ``validate``, ``restore``, ``tag``
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from vibewhl.cli_common import (
    CompactOption,
    ForceOutputOption,
    ForceScaffoldOption,
    JsonOutOption,
    ScaffoldOption,
    finalize_import_outputs,
    require_source_exists,
)
from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    VibewhlDeprecationWarning,
)

_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff", ".aif", ".m4a", ".rf64", ".w64"}
)
_AUDIO_EXT_TO_FORMAT: dict[str, str] = {
    ".wav": "wav",
    ".flac": "flac",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".opus": "opus",
    ".aiff": "aiff",
    ".aif": "aiff",
    ".m4a": "m4a",
    ".rf64": "rf64",
    ".w64": "w64",
}
_MIDI_EXTS: frozenset[str] = frozenset({".mid", ".midi"})
_SCORE_IN_EXTS: frozenset[str] = frozenset(
    {".musicxml", ".xml", ".mxl", ".abc", ".ly", ".mscz", ".mscx"}
)
_SCORE_OUT_EXTS: frozenset[str] = frozenset(
    {".musicxml", ".xml", ".mxl", ".abc", ".ly", ".mscz", ".mscx"}
)
_CUE_EXTS: frozenset[str] = frozenset(
    {".csv", ".edl", ".fcpxml", ".otio", ".srt", ".vtt"}
)
_SYMBOLIC_IN_EXTS: frozenset[str] = _MIDI_EXTS | _SCORE_IN_EXTS
_SYMBOLIC_OUT_EXTS: frozenset[str] = _MIDI_EXTS | _SCORE_OUT_EXTS


def _guard_overwrite(cli: Any, output: Path, *, force: bool, dry_run: bool) -> None:
    _ = dry_run
    if output.exists() and not force:
        raise cli.CLIInvalidArgumentError(
            f"Output file already exists: {output}. Pass --force to overwrite."
        )


def _validate_readable_audio(path: Path, *, label: str = "Audio file") -> None:
    """Verify ``path`` exists and has a valid readable audio header."""
    if not path.is_file():
        raise AssetNotFoundError(f"{label} not found: {path}", path=str(path))
    from vibewhl.core.stream import AudioStreamReader

    with AudioStreamReader(path):
        pass


def register_interchange_commands(app: typer.Typer, *, cli: Any) -> None:
    """Register all interchange, conversion, mastering, and transcription commands."""

    @app.command("convert")
    def convert_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Input audio (.wav/.flac/.mp3/.ogg/.opus/.aiff/.m4a/.rf64/.w64) or symbolic (.mid/.musicxml/.mxl/.abc/.ly/.mscz/.mscx) file."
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
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Convert audio files across WAV/FLAC/MP3/OGG/OPUS/AIFF/M4A/RF64/W64 or symbolic files across MIDI and score formats."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Source file")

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
            "Provide matching audio formats (.wav/.flac/.mp3/.ogg/.opus/.aiff/.m4a/.rf64/.w64) "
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
                help="Delivery preset name from DELIVERY_PRESETS (e.g. spotify, apple_music, club, ebu_r128, atsc_a85).",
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
        reference: Annotated[
            Path | None,
            typer.Option(
                "--reference",
                help="Optional reference audio file for tonal balance Match EQ before mastering.",
            ),
        ] = None,
        match_amount: Annotated[
            float,
            typer.Option(
                "--match-amount",
                help="Match EQ blend strength in [0.0, 1.0] when --reference is provided.",
            ),
        ] = 0.5,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Validate mastering parameters without writing output.",
            ),
        ] = False,
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Master an audio file using master_bus and DELIVERY_PRESETS."""
        from vibewhl.fx.master import DELIVERY_PRESETS, master_bus

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Source file")
        if reference is not None and not reference.exists():
            raise AssetNotFoundError(
                f"Reference file not found: {reference}", path=str(reference)
            )
        if not (0.0 <= float(match_amount) <= 1.0):
            raise cli.CLIInvalidArgumentError(
                f"--match-amount must be in [0.0, 1.0]; got {match_amount!r}."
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
            if reference is not None:
                payload["reference"] = str(reference)
                payload["match_amount"] = float(match_amount)
            if use_json:
                cli._emit_json(payload)
            else:
                ref_note = (
                    f", reference={reference} (match={float(match_amount):.2f})"
                    if reference is not None
                    else ""
                )
                typer.echo(
                    f"[dry-run] Would master {source} -> {output} "
                    f"(target={resolved_lufs:.1f} LUFS, ceiling={resolved_ceil:.1f} dBTP{ref_note})"
                )
            return

        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        if reference is not None:
            from vibewhl.fx.linear_eq import match_eq

            ref_buf = read_audio_file(reference)
            buf = match_eq(buf, reference=ref_buf, amount=float(match_amount))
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
        if reference is not None:
            payload["reference"] = str(reference)
            payload["match_amount"] = float(match_amount)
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
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Transcribe an audio file to MIDI notes using audio_to_midi."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Source file")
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
        scaffold: ScaffoldOption = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Inspect MIDI file without writing output or scaffold files.",
            ),
        ] = False,
        force: ForceScaffoldOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Import and inspect a Standard MIDI File (.mid/.midi), optionally scaffolding a Session."""
        from vibewhl.core.midi_io import import_midi

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="MIDI file")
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

        finalize_import_outputs(
            payload,
            source=source,
            output=output,
            scaffold=scaffold,
            dry_run=dry_run,
            force=force,
        )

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
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Export a vibewhl Session script or score file to a Standard MIDI File (.mid)."""
        from vibewhl.core.midi_io import export_midi
        from vibewhl.core.score_io import import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Source file")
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
        scaffold: ScaffoldOption = None,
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
        force: ForceScaffoldOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Import a MusicXML, MXL, ABC, LilyPond, or MuseScore file and report compatibility."""
        from vibewhl.core.score_io import import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Score file")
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
        finalize_import_outputs(
            payload,
            source=source,
            output=output,
            scaffold=scaffold,
            dry_run=dry_run,
            force=force,
        )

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
            typer.Argument(
                help="Destination score path (.musicxml/.mxl/.abc/.ly/.mscz/.mscx)."
            ),
        ],
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate inputs without writing the score file."
            ),
        ] = False,
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Export a Session script, MIDI file, or score to MusicXML, MXL, ABC, LilyPond, or MuseScore."""
        from vibewhl.core.midi_io import import_midi
        from vibewhl.core.score_io import ScoreData, export_score, import_score

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Source file")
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
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Export a vibewhl Session to a REAPER .rpp file."""
        from vibewhl.assembly.dawproject import import_dawproject
        from vibewhl.assembly.rpp import export_rpp, import_rpp

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Source file")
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
        scaffold: ScaffoldOption = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Import and inspect without writing output or scaffold files.",
            ),
        ] = False,
        force: ForceScaffoldOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Import a REAPER .rpp file into a vibewhl Session and print compatibility summary."""
        from vibewhl.assembly.rpp import import_rpp

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="RPP file")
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

    @app.command("export-cues")
    def export_cues_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a Session script (.py) or timeline cue file (.csv/.edl/.fcpxml/.srt/.vtt)."
            ),
        ],
        output: Annotated[
            Path,
            typer.Argument(help="Destination cue file (.csv/.edl/.fcpxml/.srt/.vtt)."),
        ],
        fmt: Annotated[
            str | None,
            typer.Option(
                "--format",
                help="Explicit cue format override (csv, edl, fcpxml, srt, vtt).",
            ),
        ] = None,
        fps: Annotated[
            float,
            typer.Option(
                "--fps",
                help="Frame rate for EDL/FCPXML timecode formatting (default 24.0).",
            ),
        ] = 24.0,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate inputs without writing the cue file."
            ),
        ] = False,
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Export Session markers and sections (or convert cues) to CSV, CMX3600 EDL, FCPXML, SRT, or WebVTT."""
        from vibewhl.core.timeline_interchange import (
            TIMELINE_CUE_FORMATS,
            cues_from_lanes,
            export_timeline_cues,
            import_timeline_cues,
        )

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Source file")
        if fmt is not None and fmt.strip().lower() not in TIMELINE_CUE_FORMATS:
            valid = ", ".join(sorted(TIMELINE_CUE_FORMATS))
            raise cli.CLIInvalidArgumentError(
                f"Unsupported cue format '{fmt}'. Expected one of: {valid}"
            )
        if fmt is None and output.suffix.lower() not in _CUE_EXTS:
            raise cli.CLIInvalidArgumentError(
                f"Unsupported cue output extension '{output.suffix}'. "
                f"Expected one of: {', '.join(sorted(_CUE_EXTS))}"
            )
        if not math.isfinite(float(fps)) or float(fps) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --fps value {fps!r}; expected a positive finite number."
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        captured_stdout = ""
        report_obj: Any = None
        if source.suffix.lower() in _CUE_EXTS:
            cues, _ = import_timeline_cues(source, fps=fps)
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                report_obj = export_timeline_cues(
                    cues, output, format=fmt, fps=fps, title=source.stem
                )
        else:
            session, captured_stdout = cli._load_session_from_script_with_stdout(
                source, capture_stdout=use_json, debug=debug_active
            )
            cues = cues_from_lanes(
                session.timeline,
                markers=session.playlist.markers,
                sections=session.playlist.sections,
            )
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                report_obj = session.export_cues(output, format=fmt, fps=fps)

        payload: dict[str, Any] = {
            "source": str(source),
            "output": str(output),
            "format": (
                fmt.strip().lower() if fmt else output.suffix.lstrip(".").lower()
            ),
            "cue_count": len(cues),
            "fps": float(fps),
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
            typer.echo(f"{prefix} {len(cues)} cue(s) -> {output}")

    @app.command("import-cues")
    def import_cues_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a timeline cue file (.csv/.edl/.fcpxml/.srt/.vtt)."
            ),
        ],
        output: Annotated[
            Path | None,
            typer.Option(
                "-o", "--output", help="Optional path to write parsed cues JSON."
            ),
        ] = None,
        fmt: Annotated[
            str | None,
            typer.Option(
                "--format",
                help="Explicit cue format override (csv, edl, fcpxml, srt, vtt).",
            ),
        ] = None,
        fps: Annotated[
            float,
            typer.Option(
                "--fps",
                help="Frame rate for EDL/FCPXML timecode parsing (default 24.0).",
            ),
        ] = 24.0,
        dry_run: Annotated[
            bool,
            typer.Option("--dry-run", help="Parse cues without writing output JSON."),
        ] = False,
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Import timeline cues from CSV, CMX3600 EDL, FCPXML, SRT, or WebVTT."""
        from vibewhl.core.timeline_interchange import import_timeline_cues

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Cue file")
        if output is not None:
            _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        cues, report = import_timeline_cues(source, format=fmt, fps=fps)
        cues_payload = [
            {
                "label": c.label,
                "start_seconds": round(float(c.start_seconds), 6),
                "end_seconds": (
                    round(float(c.end_seconds), 6)
                    if c.end_seconds is not None
                    else None
                ),
                "kind": c.kind,
                "color": c.color,
                "notes": c.notes,
                "track": c.track,
            }
            for c in cues
        ]
        payload: dict[str, Any] = {
            "source": str(source),
            "cue_count": len(cues),
            "cues": cues_payload,
            "report": cli._serialize_interchange_report(report),
            "dry_run": dry_run,
        }
        if not dry_run and output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            payload["output"] = str(output)
        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(f"Imported {len(cues)} cue(s) from {source}")
            if not report.is_lossless:
                typer.echo(report.summary())

    @app.command("inspect")
    def inspect_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(help="Path to a Session script (.py) to inspect."),
        ],
        sections: Annotated[
            list[str] | None,
            typer.Option(
                "--section",
                help="Optional inspection section(s) to include (repeatable).",
            ),
        ] = None,
        tracks: Annotated[
            list[str] | None,
            typer.Option(
                "--track",
                help="Optional track name(s) to include (repeatable).",
            ),
        ] = None,
        buses: Annotated[
            list[str] | None,
            typer.Option(
                "--bus",
                help="Optional bus name(s) to include (repeatable).",
            ),
        ] = None,
        summary: Annotated[
            bool,
            typer.Option(
                "--summary",
                help="Emit compact Session inspection view.",
            ),
        ] = False,
        include_targets: Annotated[
            bool,
            typer.Option(
                "--include-targets",
                help="Include automatable parameter targets in inspection output.",
            ),
        ] = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Inspect a vibewhl Session script without rendering audio."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Session script")
        session, captured_stdout = cli._load_session_from_script_with_stdout(
            source, capture_stdout=use_json, debug=debug_active
        )
        data = session.inspect(
            include_targets=include_targets,
            sections=sections,
            tracks=tracks,
            buses=buses,
            compact=summary,
        )
        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(data)
        else:
            if sections or tracks or buses or summary or include_targets:
                typer.echo(json.dumps(data, indent=2, default=str))
            else:
                typer.echo(session.inspect_text())

    @app.command("validate")
    def validate_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Path to a Session script (.py) to preflight-validate."
            ),
        ],
        strict: Annotated[
            bool,
            typer.Option(
                "--strict",
                help="Fail with non-zero exit code on validation warnings as well as errors.",
            ),
        ] = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Preflight-validate a vibewhl Session script without compiling DSP or writing files."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        require_source_exists(source, label="Session script")
        session, captured_stdout = cli._load_session_from_script_with_stdout(
            source, capture_stdout=use_json, debug=debug_active
        )
        report = session.validate()
        errors = [
            {
                "code": i.code,
                "location": i.location,
                "message": i.message,
                "hint": i.hint,
            }
            for i in report.errors
        ]
        warnings_list = [
            {
                "code": i.code,
                "location": i.location,
                "message": i.message,
                "hint": i.hint,
            }
            for i in report.warnings
        ]
        passed = bool(report.ok) and (not strict or len(warnings_list) == 0)
        payload: dict[str, Any] = {
            "source": str(source),
            "ok": passed,
            "strict": strict,
            "error_count": len(errors),
            "warning_count": len(warnings_list),
            "errors": errors,
            "warnings": warnings_list,
        }
        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(payload)
        else:
            status = "OK" if passed else "FAILED"
            typer.echo(
                f"Validation {status}: {source} "
                f"({len(errors)} error(s), {len(warnings_list)} warning(s))"
            )
            for item in errors:
                typer.echo(f"  [ERROR] {item['location']}: {item['message']}")
            for item in warnings_list:
                typer.echo(f"  [WARN]  {item['location']}: {item['message']}")
        if not passed:
            raise typer.Exit(code=1)

    @app.command("restore")
    def restore_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file to restore.")],
        output: Annotated[
            Path, typer.Argument(help="Destination restored audio file.")
        ],
        mode: Annotated[
            str,
            typer.Option(
                "--mode",
                "-m",
                help="Restoration processor or comma-separated chain: denoise, de_hum, de_click, de_reverb, de_plosive, de_clip, de_breath.",
            ),
        ] = "denoise",
        reduction_db: Annotated[
            float,
            typer.Option(
                "--reduction-db",
                help="Noise reduction depth in dB for denoise mode (default 12.0).",
            ),
        ] = 12.0,
        hum_hz: Annotated[
            float,
            typer.Option(
                "--hum-hz",
                help="Mains hum fundamental in Hz for de_hum mode (50.0 or 60.0).",
            ),
        ] = 60.0,
        mix: Annotated[
            float,
            typer.Option(
                "--mix",
                help="Dry/wet blend in [0.0, 1.0] (default 1.0).",
            ),
        ] = 1.0,
        region: Annotated[
            list[str] | None,
            typer.Option(
                "--region",
                help="2D STFT repair region 'start_s,end_s,low_hz,high_hz' (repeatable; for spectral_repair).",
            ),
        ] = None,
        repair_mode: Annotated[
            str,
            typer.Option(
                "--repair-mode",
                help="spectral_repair mode: attenuate or replace (default attenuate).",
            ),
        ] = "attenuate",
        phase_mode: Annotated[
            str,
            typer.Option(
                "--phase-mode",
                help="phase_rotation mode: adaptive or static (default adaptive).",
            ),
        ] = "adaptive",
        angle_deg: Annotated[
            float,
            typer.Option(
                "--angle-deg",
                help="Static phase rotation angle in degrees (default 0.0).",
            ),
        ] = 0.0,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate restoration options without writing output."
            ),
        ] = False,
        force: ForceOutputOption = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Apply pure-Python audio restoration DSP stages to an audio file."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Source file")
        if not (0.0 <= float(mix) <= 1.0):
            raise cli.CLIInvalidArgumentError(
                f"--mix must be in [0.0, 1.0]; got {mix!r}."
            )
        valid_modes = {
            "denoise",
            "de_hum",
            "de_click",
            "de_reverb",
            "de_plosive",
            "de_clip",
            "de_breath",
            "spectral_repair",
            "phase_rotation",
        }
        stages = [s.strip().lower() for s in mode.split(",") if s.strip()]
        if not stages or any(s not in valid_modes for s in stages):
            raise cli.CLIInvalidArgumentError(
                f"Unknown restoration mode '{mode}'. "
                f"Expected comma-separated stages from: {', '.join(sorted(valid_modes))}"
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "stages": stages,
                "mix": float(mix),
                "would_overwrite": output.exists(),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would restore {source} -> {output} ({', '.join(stages)})"
                )
            return

        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file
        from vibewhl.fx import restoration as _rest

        buf = read_audio_file(source)
        for stage in stages:
            if stage == "denoise":
                buf = _rest.spectral_denoise(
                    buf, reduction_db=float(reduction_db), mix=float(mix)
                )
            elif stage == "de_hum":
                buf = _rest.de_hum(buf, base_hz=float(hum_hz), mix=float(mix))
            elif stage == "de_click":
                buf = _rest.de_click(buf, mix=float(mix))
            elif stage == "de_reverb":
                buf = _rest.de_reverb(buf, mix=float(mix))
            elif stage == "de_plosive":
                buf = _rest.de_plosive(buf, mix=float(mix))
            elif stage == "de_clip":
                buf = _rest.de_clip(buf, mix=float(mix))
            elif stage == "de_breath":
                buf = _rest.de_breath(buf, mix=float(mix))
            elif stage == "spectral_repair":
                parsed_regions: list[tuple[float, float, float, float]] = []
                for raw_reg in region or []:
                    parts = [p.strip() for p in raw_reg.split(",")]
                    if len(parts) != 4:
                        raise cli.CLIInvalidArgumentError(
                            f"Invalid --region {raw_reg!r}; expected 'start_s,end_s,low_hz,high_hz'."
                        )
                    parsed_regions.append(
                        (
                            float(parts[0]),
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                        )
                    )
                buf = _rest.spectral_repair(
                    buf,
                    regions=parsed_regions,
                    mode=repair_mode.strip().lower(),  # type: ignore[arg-type]
                    attenuation_db=float(reduction_db),
                    mix=float(mix),
                )
            elif stage == "phase_rotation":
                buf = _rest.phase_rotation(
                    buf,
                    mode=phase_mode.strip().lower(),  # type: ignore[arg-type]
                    angle_deg=float(angle_deg),
                    mix=float(mix),
                )

        output.parent.mkdir(parents=True, exist_ok=True)
        target_fmt = _AUDIO_EXT_TO_FORMAT.get(output.suffix.lower(), "wav")
        export_buffer(buf, output, config=ExportConfig(format=target_fmt))
        payload = {
            "source": str(source),
            "output": str(output),
            "stages": stages,
            "peak_dbfs": round(float(buf.peak_dbfs()), 2),
            "duration_sec": round(float(buf.duration_seconds), 4),
        }
        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(f"Restored {source} -> {output} ({', '.join(stages)})")

    @app.command("tag")
    def tag_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path,
            typer.Argument(
                help="Audio file (.wav/.flac/.mp3/.ogg/.opus/.aiff/.m4a) to read or tag."
            ),
        ],
        title: Annotated[
            str | None, typer.Option("--title", help="Set track title tag.")
        ] = None,
        artist: Annotated[
            str | None, typer.Option("--artist", help="Set artist tag.")
        ] = None,
        album: Annotated[
            str | None, typer.Option("--album", help="Set album tag.")
        ] = None,
        genre: Annotated[
            str | None, typer.Option("--genre", help="Set genre tag.")
        ] = None,
        year: Annotated[
            str | None, typer.Option("--year", help="Set release year/date tag.")
        ] = None,
        bpm: Annotated[str | None, typer.Option("--bpm", help="Set BPM tag.")] = None,
        key: Annotated[
            str | None, typer.Option("--key", help="Set initial musical key tag.")
        ] = None,
        comment: Annotated[
            str | None, typer.Option("--comment", help="Set comment tag.")
        ] = None,
        isrc: Annotated[
            str | None, typer.Option("--isrc", help="Set ISRC tag.")
        ] = None,
        composer: Annotated[
            str | None, typer.Option("--composer", help="Set composer tag.")
        ] = None,
        replaygain: Annotated[
            bool,
            typer.Option(
                "--replaygain",
                help="Measure loudness and write ReplayGain and R128 tags.",
            ),
        ] = False,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Report tag changes without modifying the file."
            ),
        ] = False,
        json_out: JsonOutOption = False,
        compact: CompactOption = False,
    ) -> None:
        """Read or write container metadata tags (ID3, Vorbis, Opus, MP4) on an audio file."""
        from vibewhl.core._tagging import write_container_tags
        from vibewhl.core.export import _compute_replaygain_tags, read_audio_metadata

        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        require_source_exists(source, label="Audio file")
        ext = source.suffix.lower()
        fmt = _AUDIO_EXT_TO_FORMAT.get(ext)
        if fmt is None or fmt in {"rf64", "w64"}:
            raise cli.CLIInvalidArgumentError(
                f"Unsupported tag container format '{source.suffix}'. "
                "Supported formats: .wav, .flac, .mp3, .ogg, .opus, .aiff, .m4a."
            )

        updates: dict[str, str] = {}
        for k, v in (
            ("title", title),
            ("artist", artist),
            ("album", album),
            ("genre", genre),
            ("year", year),
            ("bpm", bpm),
            ("key", key),
            ("comment", comment),
            ("isrc", isrc),
            ("composer", composer),
        ):
            if v is not None:
                updates[k] = v

        if replaygain:
            from vibewhl.core.export import ExportFormat
            from vibewhl.core.stream import read_audio_file

            buf = read_audio_file(source)
            rg = _compute_replaygain_tags(
                buf.data.T, sample_rate=buf.sample_rate, fmt=ExportFormat(fmt)
            )
            updates.update(rg)

        if not updates:
            tags = read_audio_metadata(source)
            payload: dict[str, Any] = {
                "source": str(source),
                "format": fmt,
                "mode": "read",
                "tags": tags,
            }
            if use_json:
                cli._emit_json(payload)
            else:
                if not tags:
                    typer.echo(f"No metadata tags found in {source}")
                else:
                    typer.echo(f"Metadata tags for {source}:")
                    for tk, tv in sorted(tags.items()):
                        typer.echo(f"  {tk}: {tv}")
            return

        if dry_run:
            payload = {
                "dry_run": True,
                "source": str(source),
                "format": fmt,
                "mode": "write",
                "updates": updates,
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would write {len(updates)} tag(s) to {source}: "
                    + ", ".join(sorted(updates))
                )
            return

        written = sorted(write_container_tags(source, fmt, updates))
        after = read_audio_metadata(source)
        payload = {
            "source": str(source),
            "format": fmt,
            "mode": "write",
            "written": written,
            "tags": after,
        }
        if use_json:
            cli._emit_json(payload)
        else:
            typer.echo(f"Wrote {len(written)} tag(s) to {source}: {', '.join(written)}")

    @app.command("master-album")
    def master_album_cmd(
        ctx: typer.Context,
        sources: Annotated[
            list[Path],
            typer.Argument(
                help="Ordered audio files to master and sequence into an album.",
            ),
        ],
        out: Annotated[
            Path,
            typer.Option(
                "--out",
                "-o",
                help="Output directory for mastered tracks, continuous master, CUE, and optional DDP.",
            ),
        ],
        title: str = typer.Option(
            "Untitled Album",
            "--title",
            help="Album title for metadata, CUE sheet, and continuous master filename.",
        ),
        artist: str = typer.Option(
            "",
            "--artist",
            help="Album artist / performer name.",
        ),
        preset: str | None = typer.Option(
            None,
            "--preset",
            help=(
                "Optional delivery preset (spotify, apple_music, youtube, club, "
                "ebu_r128, atsc_a85, podcast_stereo, cd_master)."
            ),
        ),
        target_lufs: float = typer.Option(
            -14.0,
            "--target-lufs",
            help="Target album integrated loudness in LUFS (overridden by --preset).",
        ),
        ceiling_dbtp: float = typer.Option(
            -1.0,
            "--ceiling-dbtp",
            help="True-peak ceiling in dBTP (overridden by --preset).",
        ),
        gap: float = typer.Option(
            2.0,
            "--gap",
            help="Silence gap in seconds between consecutive tracks (ignored when --crossfade > 0).",
        ),
        crossfade: float = typer.Option(
            0.0,
            "--crossfade",
            help="Equal-power crossfade overlap in seconds between consecutive tracks.",
        ),
        formats: Annotated[
            list[str] | None,
            typer.Option(
                "--format",
                "--fmt",
                help="Output audio format(s), e.g. wav, flac, mp3, opus (repeatable).",
            ),
        ] = None,
        legacy_formats: Annotated[
            list[str] | None,
            typer.Option(
                "-f",
                hidden=True,
                help="Deprecated alias for --format/--fmt.",
            ),
        ] = None,
        no_relative: bool = typer.Option(
            False,
            "--no-relative",
            help="Master each track independently instead of preserving relative album loudness.",
        ),
        ddp: bool = typer.Option(
            False,
            "--ddp",
            help="Also write a pure-Python DDP 2.00 image directory.",
        ),
        no_cue: bool = typer.Option(
            False,
            "--no-cue",
            help="Skip generating the multi-track .cue sidecar sheet.",
        ),
        dry_run: bool = typer.Option(
            False,
            "--dry-run",
            help="Preview album mastering plan without writing output files.",
        ),
        force: bool = typer.Option(
            False,
            "--force",
            help="Overwrite existing files in the output directory.",
        ),
        json_out: bool = typer.Option(
            False,
            "--json",
            help="Emit machine-readable JSON output.",
        ),
        compact: bool = typer.Option(
            False,
            "--compact",
            help="Emit compact JSON summary (implies --json).",
        ),
    ) -> None:
        """Master and sequence multiple audio files into an album with CUE, chapters, ReplayGain, and optional DDP."""
        from vibewhl.assembly.album import AlbumMontage
        from vibewhl.core.export import ExportFormat
        from vibewhl.fx.master import resolve_delivery_preset

        use_json = cli._enable_json_if_requested(
            ctx, json_out or compact, compact=compact
        )
        if not sources:
            raise cli.CLIInvalidArgumentError(
                "master-album requires at least one audio source file."
            )
        for src in sources:
            _validate_readable_audio(src, label="Audio file")

        if legacy_formats:
            import warnings

            warnings.warn(
                "Option '-f' in 'master-album' is deprecated; use '--format' or '--fmt' instead.",
                VibewhlDeprecationWarning,
                stacklevel=2,
            )
        combined_formats = [*(formats or []), *(legacy_formats or [])]
        norm_formats = [
            ExportFormat(str(f).strip().lower()).value
            for f in (combined_formats or ["wav"])
        ]
        if not math.isfinite(float(gap)) or float(gap) < 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --gap value {gap!r}; expected a non-negative finite number."
            )
        if not math.isfinite(float(crossfade)) or float(crossfade) < 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --crossfade value {crossfade!r}; expected a non-negative finite number."
            )
        if out.exists() and not out.is_dir():
            raise cli.CLIInvalidArgumentError(
                f"Output path exists and is not a directory: {out}"
            )
        if out.exists() and any(out.iterdir()) and not force:
            raise cli.CLIInvalidArgumentError(
                f"Output directory {out} is not empty. Pass --force to overwrite."
            )
        eff_target = float(target_lufs)
        eff_ceiling = float(ceiling_dbtp)
        if preset is not None:
            resolved = resolve_delivery_preset(preset)
            eff_target = float(resolved.target_lufs)
            eff_ceiling = float(resolved.ceiling_dbtp)

        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "title": title,
                "artist": artist,
                "out": str(out),
                "track_count": len(sources),
                "tracks": [str(s) for s in sources],
                "formats": norm_formats,
                "preset": preset,
                "target_lufs": eff_target,
                "ceiling_dbtp": eff_ceiling,
                "preserve_relative_loudness": not no_relative,
                "gap_seconds": float(gap),
                "crossfade_seconds": float(crossfade),
                "write_cue": not no_cue,
                "write_ddp": bool(ddp),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would master {len(sources)} track(s) for '{title}' "
                    f"to {out} ({', '.join(norm_formats)}, target {eff_target:.1f} LUFS / "
                    f"{eff_ceiling:.1f} dBTP)."
                )
            return

        montage = AlbumMontage(title=title, artist=artist)
        for idx, src in enumerate(sources):
            montage.add_track(
                title=src.stem,
                audio=src,
                gap_seconds=0.0 if idx == 0 else float(gap),
                crossfade_seconds=0.0 if idx == 0 else float(crossfade),
            )

        report = montage.export(
            out,
            formats=norm_formats,
            target_lufs=eff_target,
            ceiling_dbtp=eff_ceiling,
            preserve_relative_loudness=not no_relative,
            delivery_preset=preset,
            write_cue=not no_cue,
            write_ddp=ddp,
        )
        rep_dict = report.to_dict()
        if use_json:
            cli._emit_json(rep_dict)
        else:
            typer.echo(
                f"Mastered album '{report.title}' ({len(report.tracks)} tracks, "
                f"{report.album_lufs:.2f} LUFS, {report.album_true_peak_dbtp:.2f} dBTP) -> {out}"
            )

    @app.command("diff")
    def diff_cmd(
        ctx: typer.Context,
        file_a: Annotated[Path, typer.Argument(help="Reference audio file (A).")],
        file_b: Annotated[Path, typer.Argument(help="Candidate audio file (B).")],
        residual_out: Annotated[
            Path | None,
            typer.Option(
                "--residual-out",
                help="Optional WAV output path to write the (A - B) residual signal.",
            ),
        ] = None,
        align: Annotated[
            bool,
            typer.Option(
                "--align",
                help="Time- and polarity-align B to A via GCC-PHAT before differencing.",
            ),
        ] = False,
        gain_match: Annotated[
            str,
            typer.Option(
                "--gain-match",
                help="Optional gain matching mode before differencing: none, rms, or lufs.",
            ),
        ] = "none",
        max_rms_db: Annotated[
            float | None,
            typer.Option(
                "--max-rms-db",
                help="Fail with exit code 1 if residual RMS dBFS exceeds this threshold.",
            ),
        ] = None,
        max_peak_db: Annotated[
            float | None,
            typer.Option(
                "--max-peak-db",
                help="Fail with exit code 1 if residual peak dBFS exceeds this threshold.",
            ),
        ] = None,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run",
                help="Validate inputs without running diff or writing files.",
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option(
                "-f",
                "--force",
                help="Overwrite existing residual output file if present.",
            ),
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: CompactOption = False,
    ) -> None:
        """Run a pure-core audio null test (A - B) with optional alignment and gain matching."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        for lbl, p in (("file_a", file_a), ("file_b", file_b)):
            _validate_readable_audio(p, label=f"Audio file ({lbl})")
        gm = gain_match.strip().lower()
        if gm not in ("none", "rms", "lufs"):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --gain-match {gain_match!r}; expected none, rms, or lufs."
            )
        if max_rms_db is not None and not math.isfinite(float(max_rms_db)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --max-rms-db {max_rms_db!r}; expected a finite number."
            )
        if max_peak_db is not None and not math.isfinite(float(max_peak_db)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --max-peak-db {max_peak_db!r}; expected a finite number."
            )
        if residual_out is not None:
            _guard_overwrite(cli, residual_out, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "file_a": str(file_a),
                "file_b": str(file_b),
                "align": bool(align),
                "gain_match": gm,
                "residual_out": str(residual_out) if residual_out is not None else None,
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would diff {file_a} vs {file_b} (align={align}, gain_match={gm})"
                )
            return

        from vibewhl.core._null_test import null_test

        rep = null_test(
            file_a,
            file_b,
            align=align,
            gain_match=gm,  # type: ignore[arg-type]
            residual_out=residual_out,
        )
        passed = True
        if max_rms_db is not None and rep.rms_db > float(max_rms_db):
            passed = False
        if max_peak_db is not None and rep.peak_db > float(max_peak_db):
            passed = False
        rep_dict = rep.to_dict()
        rep_dict["passed"] = passed
        rep_dict["ok"] = passed
        if use_json:
            cli._emit_json(rep_dict)
        else:
            typer.echo(
                f"Null test: residual RMS={rep.rms_db:.2f} dBFS, peak={rep.peak_db:.2f} dBFS, "
                f"cancellation={rep.cancellation_db:.2f} dB, corr={rep.correlation:.4f} "
                f"({'PASS' if passed else 'FAIL'})"
            )
        if not passed:
            raise typer.Exit(code=1)

    @app.command("trim")
    def trim_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file.")],
        output: Annotated[Path, typer.Argument(help="Destination trimmed audio file.")],
        threshold_db: Annotated[
            float,
            typer.Option(
                "--threshold-db", help="Silence threshold in dBFS (default -60.0)."
            ),
        ] = -60.0,
        start_sec: Annotated[
            float | None,
            typer.Option("--start", help="Optional explicit start time in seconds."),
        ] = None,
        end_sec: Annotated[
            float | None,
            typer.Option("--end", help="Optional explicit end time in seconds."),
        ] = None,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Trim leading/trailing silence or slice an audio file by time range."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        _validate_readable_audio(source, label="Source file")
        if not math.isfinite(float(threshold_db)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --threshold-db {threshold_db!r}; expected a finite number."
            )
        if start_sec is not None and (
            not math.isfinite(float(start_sec)) or float(start_sec) < 0.0
        ):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --start {start_sec!r}; expected a finite number >= 0."
            )
        if end_sec is not None and (
            not math.isfinite(float(end_sec)) or float(end_sec) < 0.0
        ):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --end {end_sec!r}; expected a finite number >= 0."
            )
        if (
            start_sec is not None
            and end_sec is not None
            and float(end_sec) <= float(start_sec)
        ):
            raise cli.CLIInvalidArgumentError(
                f"--end ({end_sec}) must be greater than --start ({start_sec})."
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "threshold_db": float(threshold_db),
                "start_sec": start_sec,
                "end_sec": end_sec,
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would trim {source} -> {output}")
            return

        from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        if start_sec is not None or end_sec is not None:
            s0 = max(0, round(float(start_sec or 0.0) * SAMPLE_RATE))
            s1 = (
                min(buf.num_samples, round(float(end_sec) * SAMPLE_RATE))
                if end_sec is not None
                else buf.num_samples
            )
            trimmed = AudioBuffer(buf.data[:, s0 : max(s0, s1)].copy())
        else:
            trimmed = buf.trim_silence(threshold_db=float(threshold_db))
        output.parent.mkdir(parents=True, exist_ok=True)
        target_fmt = _AUDIO_EXT_TO_FORMAT.get(output.suffix.lower(), "wav")
        export_buffer(trimmed, output, config=ExportConfig(format=target_fmt))
        out_payload = {
            "source": str(source),
            "output": str(output),
            "input_duration_sec": round(float(buf.duration_seconds), 4),
            "output_duration_sec": round(float(trimmed.duration_seconds), 4),
        }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(
                f"Trimmed {source} -> {output} ({trimmed.duration_seconds:.3f}s)"
            )

    @app.command("split")
    def split_cmd(
        ctx: typer.Context,
        source: Annotated[
            Path, typer.Argument(help="Input audio file to split on silence.")
        ],
        output_dir: Annotated[
            Path, typer.Argument(help="Destination directory for split clips.")
        ],
        threshold_db: Annotated[
            float,
            typer.Option(
                "--threshold-db", help="Silence threshold in dBFS (default -60.0)."
            ),
        ] = -60.0,
        min_silence_ms: Annotated[
            float,
            typer.Option(
                "--min-silence-ms", help="Minimum silence run in ms (default 250.0)."
            ),
        ] = 250.0,
        min_clip_ms: Annotated[
            float,
            typer.Option(
                "--min-clip-ms",
                help="Minimum active clip duration in ms (default 50.0).",
            ),
        ] = 50.0,
        keep_silence_ms: Annotated[
            float,
            typer.Option(
                "--keep-silence-ms", help="Padding silence in ms (default 20.0)."
            ),
        ] = 20.0,
        prefix: Annotated[
            str,
            typer.Option(
                "--prefix", help="Output filename prefix (default source stem)."
            ),
        ] = "",
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing files.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output files.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Split an audio file on silence into numbered WAV segments."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        _validate_readable_audio(source, label="Source file")
        if not math.isfinite(float(threshold_db)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --threshold-db {threshold_db!r}; expected a finite number."
            )
        if not math.isfinite(float(min_silence_ms)) or float(min_silence_ms) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --min-silence-ms {min_silence_ms!r}; expected a finite number > 0."
            )
        if not math.isfinite(float(min_clip_ms)) or float(min_clip_ms) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --min-clip-ms {min_clip_ms!r}; expected a finite number > 0."
            )
        if not math.isfinite(float(keep_silence_ms)) or float(keep_silence_ms) < 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --keep-silence-ms {keep_silence_ms!r}; expected a finite number >= 0."
            )
        if output_dir.exists() and not output_dir.is_dir():
            raise cli.CLIInvalidArgumentError(
                f"Output path exists and is not a directory: {output_dir}"
            )
        stem = prefix or source.stem
        if not force and output_dir.is_dir():
            existing = sorted(output_dir.glob(f"{stem}_[0-9][0-9][0-9].wav"))
            if existing:
                raise cli.CLIInvalidArgumentError(
                    f"Output file already exists: {existing[0]}. Pass --force to overwrite."
                )
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output_dir": str(output_dir),
                "threshold_db": float(threshold_db),
                "min_silence_ms": float(min_silence_ms),
                "min_clip_ms": float(min_clip_ms),
                "keep_silence_ms": float(keep_silence_ms),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would split {source} into {output_dir}")
            return

        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        segments = buf.split_on_silence(
            threshold_db=float(threshold_db),
            min_silence_ms=float(min_silence_ms),
            min_clip_ms=float(min_clip_ms),
            keep_silence_ms=float(keep_silence_ms),
        )
        planned_dests = [
            output_dir / f"{stem}_{idx:03d}.wav" for idx in range(1, len(segments) + 1)
        ]
        # Pre-check all planned output paths before writing any file (no partial writes).
        for dest in planned_dests:
            _guard_overwrite(cli, dest, force=force, dry_run=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for dest, seg in zip(planned_dests, segments, strict=True):
            seg.save_wav(dest)
            written.append(str(dest))
        out_payload = {
            "source": str(source),
            "output_dir": str(output_dir),
            "clip_count": len(written),
            "files": written,
        }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(f"Split {source} into {len(written)} clip(s) in {output_dir}")

    @app.command("concat")
    def concat_cmd(
        ctx: typer.Context,
        sources: Annotated[
            list[Path],
            typer.Argument(help="Two or more input audio files to concatenate."),
        ],
        output: Annotated[
            Path,
            typer.Option("-o", "--output", help="Destination concatenated audio file."),
        ],
        crossfade_ms: Annotated[
            float,
            typer.Option(
                "--crossfade-ms",
                help="Optional crossfade in ms between clips (default 0.0).",
            ),
        ] = 0.0,
        gap_ms: Annotated[
            float,
            typer.Option(
                "--gap-ms",
                help="Optional silence gap in ms between clips (default 0.0).",
            ),
        ] = 0.0,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Concatenate multiple audio files with optional silence gap or crossfade."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not sources:
            raise cli.CLIInvalidArgumentError("At least one input file is required.")
        if not math.isfinite(float(crossfade_ms)) or float(crossfade_ms) < 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --crossfade-ms {crossfade_ms!r}; expected a finite number >= 0."
            )
        if not math.isfinite(float(gap_ms)) or float(gap_ms) < 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --gap-ms {gap_ms!r}; expected a finite number >= 0."
            )
        for s in sources:
            _validate_readable_audio(s, label="Source file")
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "sources": [str(s) for s in sources],
                "output": str(output),
                "crossfade_ms": float(crossfade_ms),
                "gap_ms": float(gap_ms),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would concat {len(sources)} file(s) -> {output}")
            return

        import numpy as _np

        from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file

        bufs = [read_audio_file(s) for s in sources]
        xf_n = max(0, round(float(crossfade_ms) * 1e-3 * SAMPLE_RATE))
        gap_n = max(0, round(float(gap_ms) * 1e-3 * SAMPLE_RATE))
        acc = bufs[0].data.copy()
        for nxt in bufs[1:]:
            if gap_n > 0:
                acc = _np.concatenate(
                    [acc, _np.zeros((2, gap_n), dtype=_np.float32), nxt.data], axis=1
                )
            elif xf_n > 0 and acc.shape[1] >= xf_n and nxt.num_samples >= xf_n:
                fade_out = _np.linspace(1.0, 0.0, xf_n, dtype=_np.float32)[None, :]
                fade_in = 1.0 - fade_out
                overlap = acc[:, -xf_n:] * fade_out + nxt.data[:, :xf_n] * fade_in
                acc = _np.concatenate(
                    [acc[:, :-xf_n], overlap, nxt.data[:, xf_n:]], axis=1
                )
            else:
                acc = _np.concatenate([acc, nxt.data], axis=1)
        out_buf = AudioBuffer(acc)
        output.parent.mkdir(parents=True, exist_ok=True)
        target_fmt = _AUDIO_EXT_TO_FORMAT.get(output.suffix.lower(), "wav")
        export_buffer(out_buf, output, config=ExportConfig(format=target_fmt))
        out_payload = {
            "sources": [str(s) for s in sources],
            "output": str(output),
            "output_duration_sec": round(float(out_buf.duration_seconds), 4),
        }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(
                f"Concatenated {len(sources)} file(s) -> {output} ({out_buf.duration_seconds:.3f}s)"
            )

    @app.command("normalize")
    def normalize_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file.")],
        output: Annotated[
            Path, typer.Argument(help="Destination normalized audio file.")
        ],
        target: Annotated[
            float,
            typer.Option(
                "--target", "-t", help="Target level in dBFS/LUFS/dBTP (default -1.0)."
            ),
        ] = -1.0,
        mode: Annotated[
            str,
            typer.Option(
                "--mode", "-m", help="Normalization mode: peak, lufs, rms, true_peak."
            ),
        ] = "peak",
        max_true_peak: Annotated[
            float | None,
            typer.Option(
                "--max-true-peak", help="Optional 8x VHQ true-peak ceiling in dBTP."
            ),
        ] = None,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Normalize an audio file by peak, RMS, integrated LUFS, or 8x true peak."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        _validate_readable_audio(source, label="Source file")
        m_norm = mode.strip().lower()
        if m_norm not in ("peak", "lufs", "rms", "true_peak"):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --mode {mode!r}; expected peak, lufs, rms, or true_peak."
            )
        if not math.isfinite(float(target)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --target {target!r}; expected a finite number."
            )
        if max_true_peak is not None and not math.isfinite(float(max_true_peak)):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --max-true-peak {max_true_peak!r}; expected a finite number."
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "mode": m_norm,
                "target": float(target),
                "max_true_peak": max_true_peak,
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would normalize {source} -> {output} ({m_norm}={target})"
                )
            return

        from vibewhl.core.export import ExportConfig, export_buffer
        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        normed = buf.normalize(
            mode=m_norm,  # type: ignore[arg-type]
            target=float(target),
            max_true_peak_dbtp=max_true_peak,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        target_fmt = _AUDIO_EXT_TO_FORMAT.get(output.suffix.lower(), "wav")
        export_buffer(normed, output, config=ExportConfig(format=target_fmt))
        out_payload = {
            "source": str(source),
            "output": str(output),
            "mode": m_norm,
            "target": float(target),
            "peak_dbfs": round(float(normed.peak_dbfs()), 3),
        }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(
                f"Normalized {source} -> {output} ({m_norm}={target}, peak={normed.peak_dbfs():.2f} dBFS)"
            )

    @app.command("export-otio")
    def export_otio_cmd(
        ctx: typer.Context,
        script: Annotated[Path, typer.Argument(help="Session Python script (.py).")],
        output: Annotated[Path, typer.Argument(help="Destination .otio file.")],
        fps: Annotated[
            float, typer.Option("--fps", help="Timeline frame rate (default 24.0).")
        ] = 24.0,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Export a Session script to OpenTimelineIO (.otio)."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        state = cli._get_cli_state(ctx)
        debug_active = state.debug or cli._env_debug_enabled()
        if not script.exists():
            raise AssetNotFoundError(f"Script not found: {script}", path=str(script))
        if not math.isfinite(float(fps)) or float(fps) <= 0.0:
            raise ParameterValidationError(
                f"fps must be finite and > 0, got {fps}",
                parameter="fps",
                value=fps,
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)

        session, captured_stdout = cli._load_session_from_script_with_stdout(
            script, capture_stdout=use_json, debug=debug_active
        )
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "script": str(script),
                "output": str(output),
                "fps": float(fps),
                "tracks": list(session.tracks.keys()),
            }
            if use_json:
                if captured_stdout:
                    sys.stderr.write(captured_stdout)
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would export {script} -> {output} (fps={fps})")
            return

        from vibewhl.assembly.otio import export_otio

        rep = export_otio(session, output, fps=float(fps))
        out_payload = {
            "output": str(output),
            "lossless": bool(rep.is_lossless),
            "report": cli._serialize_interchange_report(rep),
        }
        if use_json:
            if captured_stdout:
                sys.stderr.write(captured_stdout)
            cli._emit_json(out_payload)
        else:
            typer.echo(f"Exported OTIO timeline -> {output}")

    @app.command("import-otio")
    def import_otio_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input .otio file.")],
        output: Annotated[
            Path | None,
            typer.Option(
                "-o", "--output", help="Optional path to write Session inspect JSON."
            ),
        ] = None,
        scaffold: Annotated[
            Path | None,
            typer.Option(
                "--scaffold",
                help="Optional directory to scaffold a starter song.py importing this .otio file.",
            ),
        ] = None,
        bpm: Annotated[
            float | None, typer.Option("--bpm", help="Optional BPM override.")
        ] = None,
        allow_external_paths: Annotated[
            bool,
            typer.Option(
                "--allow-external-paths",
                help="Allow media references outside the .otio parent directory.",
            ),
        ] = False,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate and inspect without writing files."
            ),
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Inspect and validate importing an OpenTimelineIO (.otio) timeline."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        if not source.exists():
            raise AssetNotFoundError(f"OTIO file not found: {source}", path=str(source))
        if output is not None:
            _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        from vibewhl.assembly.otio import import_otio

        session, rep = import_otio(
            source, bpm=bpm, allow_external_paths=allow_external_paths
        )
        payload: dict[str, Any] = {
            "source": str(source),
            "title": str(session.title),
            "bpm": float(session.bpm),
            "bars": float(session.bars),
            "beats_per_bar": int(session.beats_per_bar),
            "tracks": list(session.tracks.keys()),
            "marker_count": len(session.playlist.markers.markers),
            "section_count": len(session.playlist.sections.sections),
            "lossless": bool(rep.is_lossless),
            "report": cli._serialize_interchange_report(rep),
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
                f"Imported {source}: {len(session.tracks)} track(s), "
                f"{len(session.playlist.markers.markers)} marker(s), {len(session.playlist.sections.sections)} section(s)"
            )

    @app.command("plot")
    def plot_cmd(
        ctx: typer.Context,
        source: Annotated[Path, typer.Argument(help="Input audio file.")],
        output: Annotated[
            Path, typer.Argument(help="Destination PNG or SVG image file.")
        ],
        kind: Annotated[
            str,
            typer.Option(
                "--kind",
                "-k",
                help="Plot kind: spectrogram, waveform, loudness, spectrum (default spectrogram).",
            ),
        ] = "spectrogram",
        width: Annotated[
            int, typer.Option("--width", help="Plot width in pixels (default 800).")
        ] = 800,
        height: Annotated[
            int, typer.Option("--height", help="Plot height in pixels (default 300).")
        ] = 300,
        db_range: Annotated[
            float,
            typer.Option("--db-range", help="Dynamic range in dB (default 80.0)."),
        ] = 80.0,
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Render a zero-dependency PNG or SVG audio plot."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        _validate_readable_audio(source, label="Source file")
        k_norm = kind.strip().lower()
        if k_norm not in ("spectrogram", "waveform", "loudness", "spectrum"):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --kind {kind!r}; expected spectrogram, waveform, loudness, or spectrum."
            )
        if not (16 <= int(width) <= 8192):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --width {width!r}; expected an integer in 16..8192."
            )
        if not (16 <= int(height) <= 4096):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --height {height!r}; expected an integer in 16..4096."
            )
        if not math.isfinite(float(db_range)) or float(db_range) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --db-range {db_range!r}; expected a finite number > 0."
            )
        _allowed_plot_exts: dict[str, tuple[str, ...]] = {
            "spectrogram": (".png",),
            "waveform": (".png", ".svg"),
            "loudness": (".svg",),
            "spectrum": (".svg",),
        }
        out_ext = output.suffix.lower()
        allowed_exts = _allowed_plot_exts[k_norm]
        if out_ext and out_ext not in allowed_exts:
            raise cli.CLIInvalidArgumentError(
                f"Plot kind '{k_norm}' does not support extension '{out_ext}' (output: {output}). "
                f"Expected one of: {', '.join(allowed_exts)}."
            )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "kind": k_norm,
                "width": int(width),
                "height": int(height),
                "db_range": float(db_range),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(
                    f"[dry-run] Would render {k_norm} plot of {source} -> {output}"
                )
            return

        from vibewhl.core.plotting import (
            render_loudness_svg,
            render_spectrogram_png,
            render_spectrum_svg,
            render_waveform_png,
            render_waveform_svg,
        )
        from vibewhl.core.stream import read_audio_file

        buf = read_audio_file(source)
        if k_norm == "spectrogram":
            render_spectrogram_png(
                buf, output, width=width, height=height, db_range=float(db_range)
            )
        elif k_norm == "waveform":
            if output.suffix.lower() == ".svg":
                render_waveform_svg(buf, output, width=width, height=height)
            else:
                render_waveform_png(buf, output, width=width, height=height)
        elif k_norm == "loudness":
            render_loudness_svg(buf, output, width=width, height=height)
        else:
            render_spectrum_svg(
                buf, output, width=width, height=height, db_range=float(db_range)
            )
        out_payload = {
            "source": str(source),
            "output": str(output),
            "kind": k_norm,
            "width": int(width),
            "height": int(height),
        }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(f"Rendered {k_norm} plot -> {output}")

    @app.command("ir-capture")
    def ir_capture_cmd(
        ctx: typer.Context,
        action: Annotated[
            str,
            typer.Argument(
                help="Action: 'sweep' (generate) or 'deconvolve' (extract IR)."
            ),
        ],
        output: Annotated[
            Path, typer.Option("-o", "--output", help="Destination WAV file.")
        ],
        recorded: Annotated[
            Path | None,
            typer.Option(
                "--recorded",
                help="Recorded sweep response WAV (required for deconvolve).",
            ),
        ] = None,
        recorded_right: Annotated[
            Path | None,
            typer.Option(
                "--recorded-right",
                help="Optional right-excitation WAV for 4-ch true-stereo IR.",
            ),
        ] = None,
        duration_s: Annotated[
            float,
            typer.Option("--duration", help="Sweep duration in seconds (default 5.0)."),
        ] = 5.0,
        f_start: Annotated[
            float,
            typer.Option(
                "--f-start", help="Sweep start frequency in Hz (default 20.0)."
            ),
        ] = 20.0,
        f_end: Annotated[
            float,
            typer.Option(
                "--f-end", help="Sweep end frequency in Hz (default 20000.0)."
            ),
        ] = 20000.0,
        ir_duration_s: Annotated[
            float | None,
            typer.Option(
                "--ir-duration", help="Optional trimmed IR length in seconds."
            ),
        ] = None,
        normalize: Annotated[
            str,
            typer.Option("--normalize", help="IR normalization: peak, l2, or none."),
        ] = "peak",
        dry_run: Annotated[
            bool, typer.Option("--dry-run", help="Validate without writing output.")
        ] = False,
        force: Annotated[
            bool, typer.Option("-f", "--force", help="Overwrite existing output.")
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Print structured JSON output.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit single-line compact JSON.")
        ] = False,
    ) -> None:
        """Generate Farina log-sine sweeps or deconvolve recorded sweeps into impulse responses."""
        use_json = cli._enable_json_if_requested(ctx, json_out, compact=compact)
        act = action.strip().lower()
        if act not in ("sweep", "deconvolve"):
            raise cli.CLIInvalidArgumentError(
                f"Unknown ir-capture action {action!r}; expected 'sweep' or 'deconvolve'."
            )
        if not math.isfinite(float(duration_s)) or float(duration_s) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --duration {duration_s!r}; expected a finite number > 0."
            )
        if not math.isfinite(float(f_start)) or float(f_start) <= 0.0:
            raise cli.CLIInvalidArgumentError(
                f"Invalid --f-start {f_start!r}; expected a finite number > 0."
            )
        if not math.isfinite(float(f_end)) or float(f_end) <= float(f_start):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --f-end {f_end!r}; expected a finite number > --f-start ({f_start})."
            )
        if ir_duration_s is not None and (
            not math.isfinite(float(ir_duration_s)) or float(ir_duration_s) <= 0.0
        ):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --ir-duration {ir_duration_s!r}; expected a finite number > 0."
            )
        norm_mode = normalize.strip().lower()
        if norm_mode not in ("peak", "l2", "none"):
            raise cli.CLIInvalidArgumentError(
                f"Invalid --normalize {normalize!r}; expected peak, l2, or none."
            )
        if act == "deconvolve":
            if recorded is None:
                raise cli.CLIInvalidArgumentError(
                    "--recorded is required for 'ir-capture deconvolve'."
                )
            _validate_readable_audio(recorded, label="Recorded sweep file")
            if recorded_right is not None:
                _validate_readable_audio(
                    recorded_right, label="Recorded right sweep file"
                )
        _guard_overwrite(cli, output, force=force, dry_run=dry_run)
        if dry_run:
            payload: dict[str, Any] = {
                "dry_run": True,
                "action": act,
                "output": str(output),
                "duration_s": float(duration_s),
                "f_start": float(f_start),
                "f_end": float(f_end),
            }
            if use_json:
                cli._emit_json(payload)
            else:
                typer.echo(f"[dry-run] Would run ir-capture {act} -> {output}")
            return

        from vibewhl.core.ir_capture import (
            deconvolve_sine_sweep,
            generate_log_sine_sweep,
        )
        from vibewhl.core.stream import read_audio_file

        if act == "sweep":
            buf = generate_log_sine_sweep(
                duration_s=float(duration_s),
                f_start=float(f_start),
                f_end=float(f_end),
            )
            buf.save_wav(output)
            out_payload: dict[str, Any] = {
                "action": "sweep",
                "output": str(output),
                "duration_sec": round(float(buf.duration_seconds), 4),
            }
        else:
            assert recorded is not None
            rec_buf = read_audio_file(recorded)
            rec_r_buf = (
                read_audio_file(recorded_right) if recorded_right is not None else None
            )
            ir = deconvolve_sine_sweep(
                rec_buf,
                duration_s=float(duration_s),
                f_start=float(f_start),
                f_end=float(f_end),
                ir_duration_s=ir_duration_s,
                normalize=normalize.strip().lower(),  # type: ignore[arg-type]
                recorded_right=rec_r_buf,
            )
            ir.save_wav(output)
            out_payload = {
                "action": "deconvolve",
                "output": str(output),
                "channels": int(ir.data.shape[0]),
                "num_samples": int(ir.num_samples),
            }
        if use_json:
            cli._emit_json(out_payload)
        else:
            typer.echo(f"ir-capture {act} complete -> {output}")

    @app.command("batch-process")
    def batch_process_cmd(
        ctx: typer.Context,
        inputs: Annotated[
            list[str],
            typer.Argument(
                help="Input audio files, directories, or glob patterns to batch process."
            ),
        ],
        output_dir: Annotated[
            Path,
            typer.Option(
                "-o",
                "--output-dir",
                "--out-dir",
                help="Destination directory for processed audio files.",
            ),
        ],
        fx_preset: Annotated[
            str | None,
            typer.Option(
                "--fx-preset",
                help="Optional studio track FXChain preset name (e.g. 'lead_vocal', 'drum_bus').",
            ),
        ] = None,
        master_look: Annotated[
            str | None,
            typer.Option(
                "--master-look",
                help="Optional mastering look preset (e.g. 'balanced', 'warm_tape', 'punchy').",
            ),
        ] = None,
        target_lufs: Annotated[
            float | None,
            typer.Option(
                "--target-lufs",
                help="Optional integrated loudness target in LUFS (e.g. -14.0).",
            ),
        ] = None,
        ceiling_dbtp: Annotated[
            float,
            typer.Option(
                "--ceiling-dbtp",
                help="True-peak ceiling in dBTP when mastering/normalizing (default -1.0).",
            ),
        ] = -1.0,
        fmt: Annotated[
            str,
            typer.Option(
                "--format",
                help="Output format: wav, flac, aiff, mp3, ogg, or m4a (default wav).",
            ),
        ] = "wav",
        subtype: Annotated[
            str | None,
            typer.Option(
                "--subtype",
                help="Optional soundfile subtype (e.g. PCM_16, PCM_24, FLOAT).",
            ),
        ] = None,
        name_template: Annotated[
            str,
            typer.Option(
                "--name-template",
                help="Output filename template supporting {stem}, {ext}, {index}, {lufs}, {sr}.",
            ),
        ] = "{stem}.{ext}",
        recursive: Annotated[
            bool,
            typer.Option(
                "--recursive",
                "-r",
                help="Recurse into subdirectories when an input is a directory.",
            ),
        ] = False,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Validate and plan outputs without writing files."
            ),
        ] = False,
        force: Annotated[
            bool,
            typer.Option("-f", "--force", help="Overwrite existing output files."),
        ] = False,
        json_out: Annotated[
            bool, typer.Option("--json", help="Emit JSON summary.")
        ] = False,
        compact: Annotated[
            bool, typer.Option("--compact", help="Emit compact JSON (implies --json).")
        ] = False,
    ) -> None:
        """Batch-process multiple audio files with FXChain, loudness targeting, and format conversion."""
        use_json = cli._enable_json_if_requested(
            ctx, json_out or compact, compact=compact
        )
        from vibewhl.assembly.batch_processor import batch_process_audio

        chain = None
        if fx_preset is not None:
            from vibewhl.fx.studio_chains import get_track_chain

            chain = get_track_chain(fx_preset)

        report = batch_process_audio(
            inputs,
            output_dir,
            fx=chain,
            master_look=master_look,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            output_format=fmt,
            subtype=subtype,
            name_template=name_template,
            recursive=recursive,
            dry_run=dry_run,
            force=force,
        )
        if use_json:
            if compact:
                typer.echo(report.to_json(compact=True))
            else:
                cli._emit_json(report.to_dict())
        elif dry_run:
            typer.echo(
                f"[dry-run] Would batch-process {report.total} file(s) -> {output_dir} ({report.output_format})"
            )
        else:
            typer.echo(
                f"Batch processed {report.processed}/{report.total} file(s) -> {output_dir} "
                f"(failed={report.failed})"
            )
        if not report.ok:
            raise typer.Exit(code=1)
