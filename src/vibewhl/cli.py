"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import dawdreamer as daw
import pedalboard as pb
import typer
from pydantic import BaseModel, Field
from soundfile import LibsndfileError
from typer.core import TyperGroup

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    list_soundbanks,
    list_starter_sfz,
)
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.instruments._vendor import meltysynth
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    ensure_genre_banks,
    get_genre_palette,
)

__all__ = [
    "CLIError",
    "CLIExitCode",
    "CLIInvalidArgumentError",
    "app",
]


class CLIExitCode(IntEnum):
    """Semantic process exit codes for the vibewhl CLI."""

    OK = 0
    RUNTIME_ERROR = 1
    INVALID_ARGUMENT = 2
    FILE_NOT_FOUND = 3
    CORRUPT_AUDIO = 4


class CLIError(BaseModel):
    """Structured machine-readable error envelope emitted by the vibewhl CLI."""

    error_code: str = Field(
        description=(
            "Stable machine-readable error identifier, e.g. 'INVALID_ARGUMENT', "
            "'FILE_NOT_FOUND', 'CORRUPT_AUDIO', 'IO_ERROR', or 'RUNTIME_ERROR'."
        )
    )
    category: Literal[
        "invalid_argument",
        "file_not_found",
        "corrupt_audio",
        "io_error",
        "runtime_error",
    ] = Field(description="High-level failure category aligned with CLI exit codes.")
    message: str = Field(description="Concise single-line error description.")
    hint: str = Field(
        default="",
        description="Actionable recovery suggestion for users or AI agents.",
    )
    valid_values: list[str] | None = Field(
        default=None,
        description="Optional sorted list of valid values when an argument is invalid.",
    )

    def to_json(self) -> str:
        """Serialize the error envelope to a compact JSON string."""
        return self.model_dump_json()

    def to_plain_text(self) -> str:
        """Format the error as a concise single-line summary for stderr."""
        parts = [f"Error [{self.error_code}]: {self.message}"]
        if self.valid_values and "Available:" not in self.message:
            parts.append(f"Valid values: {', '.join(self.valid_values)}")
        if self.hint:
            parts.append(f"Hint: {self.hint}")
        return " | ".join(parts)


class CLIInvalidArgumentError(ValueError):
    """CLI-level invalid argument error carrying structured hint and valid values."""

    def __init__(
        self,
        message: str,
        *,
        hint: str = "",
        valid_values: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.hint = hint
        self.valid_values = valid_values


@dataclass
class _CLIState:
    json_out: bool = False
    debug: bool = False


_CAUGHT_CLI_EXCEPTIONS = (
    FileNotFoundError,
    LibsndfileError,
    ValueError,
    KeyError,
    OSError,
    RuntimeError,
)


def _single_line(text: str) -> str:
    """Collapse any embedded newlines/extra whitespace into a single line."""
    return " ".join(part.strip() for part in text.splitlines() if part.strip())


def _extract_available_values(message: str) -> list[str] | None:
    """Parse comma-separated values from standard '... Available: a, b, c' messages."""
    marker = "Available:"
    if marker not in message:
        return None
    tail = message.split(marker, 1)[1].strip().rstrip(".")
    values = [item.strip() for item in tail.split(",") if item.strip()]
    return values or None


def _env_debug_enabled() -> bool:
    return os.environ.get("VIBEWHL_DEBUG", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _get_cli_state(ctx: typer.Context) -> _CLIState:
    if isinstance(ctx.obj, _CLIState):
        return ctx.obj
    state = _CLIState(debug=_env_debug_enabled())
    ctx.obj = state
    return state


def _enable_json_if_requested(ctx: typer.Context, local_json: bool) -> bool:
    state = _get_cli_state(ctx)
    if local_json:
        state.json_out = True
    return state.json_out


def _map_exception_to_cli_error(exc: Exception) -> tuple[CLIError, CLIExitCode]:
    """Translate a caught domain or I/O exception into a CLIError and semantic exit code."""
    if isinstance(exc, FileNotFoundError):
        raw = str(exc) or getattr(exc, "filename", "") or "File not found."
        return (
            CLIError(
                error_code="FILE_NOT_FOUND",
                category="file_not_found",
                message=_single_line(raw),
                hint="Verify the file path exists and is readable.",
            ),
            CLIExitCode.FILE_NOT_FOUND,
        )

    if isinstance(exc, LibsndfileError):
        raw = str(exc) or "Unreadable or corrupt audio file."
        return (
            CLIError(
                error_code="CORRUPT_AUDIO",
                category="corrupt_audio",
                message=_single_line(raw),
                hint="Ensure the input is a valid, non-corrupt audio file supported by libsndfile.",
            ),
            CLIExitCode.CORRUPT_AUDIO,
        )

    if isinstance(exc, CLIInvalidArgumentError):
        return (
            CLIError(
                error_code="INVALID_ARGUMENT",
                category="invalid_argument",
                message=_single_line(str(exc)),
                hint=exc.hint or "Check command arguments and retry with a valid value.",
                valid_values=exc.valid_values,
            ),
            CLIExitCode.INVALID_ARGUMENT,
        )

    if isinstance(exc, ValueError):
        msg = _single_line(str(exc)) or "Invalid argument."
        valid_values = _extract_available_values(msg)
        hint = (
            "Choose one of the valid values and retry."
            if valid_values
            else "Check command arguments and retry."
        )
        return (
            CLIError(
                error_code="INVALID_ARGUMENT",
                category="invalid_argument",
                message=msg,
                hint=hint,
                valid_values=valid_values,
            ),
            CLIExitCode.INVALID_ARGUMENT,
        )

    if isinstance(exc, KeyError):
        raw_key = exc.args[0] if len(exc.args) == 1 else str(exc)
        return (
            CLIError(
                error_code="INVALID_ARGUMENT",
                category="invalid_argument",
                message=_single_line(f"Unknown key: {raw_key}"),
                hint="Check the requested name or identifier and retry.",
            ),
            CLIExitCode.INVALID_ARGUMENT,
        )

    if isinstance(exc, OSError):
        raw = str(exc) or exc.__class__.__name__
        return (
            CLIError(
                error_code="IO_ERROR",
                category="io_error",
                message=_single_line(raw),
                hint="Check filesystem permissions, disk space, and target paths.",
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    raw = str(exc) or exc.__class__.__name__
    return (
        CLIError(
            error_code="RUNTIME_ERROR",
            category="runtime_error",
            message=_single_line(raw),
            hint="Re-run with --debug or VIBEWHL_DEBUG=1 for a full Python traceback.",
        ),
        CLIExitCode.RUNTIME_ERROR,
    )


class VibewhlGroup(TyperGroup):
    """Root TyperGroup providing a unified CLI error boundary for all commands."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except _CAUGHT_CLI_EXCEPTIONS as exc:
            state = ctx.obj if isinstance(ctx.obj, _CLIState) else _CLIState()
            if state.debug or _env_debug_enabled():
                raise
            cli_error, exit_code = _map_exception_to_cli_error(exc)
            if state.json_out:
                typer.echo(cli_error.to_json())
            else:
                typer.echo(cli_error.to_plain_text(), err=True)
            raise typer.Exit(code=int(exit_code)) from None


app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
    cls=VibewhlGroup,
    pretty_exceptions_enable=False,
)


@app.callback()
def _main_callback(
    ctx: typer.Context,
    json_out: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit machine-readable JSON output and structured JSON errors on stdout.",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            envvar="VIBEWHL_DEBUG",
            help="Re-raise unexpected exceptions with a standard Python traceback.",
        ),
    ] = False,
) -> None:
    """Configure global CLI options."""
    ctx.obj = _CLIState(json_out=json_out, debug=debug)


@app.command()
def doctor() -> None:
    """Verify native DSP wheels, Faust JIT, and asset cache health."""
    typer.echo(f"Python:       {platform.python_version()} ({platform.platform()})")
    typer.echo(f"Sample Rate:  {SAMPLE_RATE} Hz (canonical stereo float32)")
    typer.echo(f"Pedalboard:   {pb.__version__} (BrickwallLimiter={hasattr(pb, 'BrickwallLimiter')})")
    typer.echo(f"MeltySynth:   vendored MIT (Synthesizer={hasattr(meltysynth, 'Synthesizer')})")

    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    proc = make_faust_processor_quiet(engine, "doctor_check")
    proc.set_dsp_string('import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _; ')
    proc.compile()
    typer.echo("DawDreamer:   OK (libfaust JIT compiled)")

    assets_dir = get_assets_dir(create=False)
    sf_path = assets_dir / "soundfonts" / "GeneralUser-GS.sf2"
    sf_status = f"installed ({sf_path.stat().st_size / 1e6:.1f} MB)" if sf_path.exists() else "not downloaded"
    typer.echo(f"Soundbanks:   {assets_dir} (default SF2: {sf_status}, starter SFZ: {len(list_starter_sfz())} offline)")


@app.command("fetch-assets")
def fetch_assets(
    soundfont: Annotated[str | None, typer.Option(help="Named SF2 SoundFont from registry.")] = DEFAULT_SOUNDFONT,
    sfz: Annotated[str | None, typer.Option(help="Named SFZ bank (sso, vsco2-ce, salamander-piano).")] = None,
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download curated SF2 SoundFont and/or SFZ soundbanks into a local soundbanks directory."""
    if sfz:
        bank_dir = ensure_sfz_bank(sfz, cache_dir=directory, force=force)
        n_sfz = len(list(bank_dir.rglob("*.sfz")))
        typer.echo(f"Ready SFZ bank '{sfz}': {bank_dir} ({n_sfz} .sfz patches)")
    if soundfont:
        path = ensure_soundfont(soundfont, cache_dir=directory, force=force)
        typer.echo(f"Ready SF2 '{soundfont}': {path} ({path.stat().st_size / 1e6:.2f} MB)")


@app.command()
def banks(
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ soundbanks."""
    for key, info in list_soundbanks(cache_dir=directory).items():
        status = "READY" if info["cached"] else "available"
        typer.echo(f"{key:32s} [{status:9s}] {info['license']}")


@app.command()
def genres() -> None:
    """List curated music-genre soundbank & production palettes."""
    for name, g in GENRE_PALETTES.items():
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
def fetch_genre(
    genre: Annotated[str, typer.Argument(help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb).")],
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download all curated SFZ soundbanks for a music genre into the local soundbanks directory."""
    pal = get_genre_palette(genre)
    paths = ensure_genre_banks(genre, cache_dir=directory, force=force)
    typer.echo(f"Ready genre '{pal.name}' ({len(paths)} SFZ banks):")
    for bank_name, p in paths.items():
        typer.echo(f"  - {bank_name}: {p}")


@app.command()
def sounds(
    query: Annotated[str | None, typer.Option(help="Filter sounds by substring.")] = None,
    category: Annotated[str | None, typer.Option(help="Sample category (drums, drumsynth, basses, instruments, etc.).")] = None,
    limit: Annotated[int, typer.Option(min=1, max=200, help="Maximum Sample matches to print.")] = 25,
) -> None:
    """Browse bundled samples/DrumSynth patches, vibewhl kits, synths, and wavetables."""
    from vibewhl.instruments.drum_kit import DRUM_PRESETS
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS
    from vibewhl.instruments.sample_library import (
        list_sample_categories,
        list_samples,
        list_wavetables,
    )

    if not query and not category:
        cats = list_sample_categories()
        total_bundled = sum(cats.values())
        typer.echo(f"Synths ({len(SYNTH_PRESETS)}): {', '.join(sorted(SYNTH_PRESETS))}")
        typer.echo(f"vibewhl Procedural Kits ({len(DRUM_PRESETS)}): {', '.join(sorted(DRUM_PRESETS))}")
        typer.echo(f"Bundled Wavetables ({len(list_wavetables())}): {', '.join(list_wavetables())}")
        typer.echo(f"Bundled Sounds ({total_bundled}):")
        for cat, cnt in cats.items():
            typer.echo(f"  - {cat:16s} {cnt:4d}")
        return

    if category is not None:
        valid_categories = sorted(list_sample_categories())
        if category.lower() not in {c.lower() for c in valid_categories}:
            raise CLIInvalidArgumentError(
                f"Unknown sample category '{category}'.",
                hint="Run 'vibewhl sounds' with no options to browse all bundled categories.",
                valid_values=valid_categories,
            )

    matches = list_samples(category=category, query=query)
    typer.echo(f"Sample matches ({len(matches)} total, showing up to {limit}):")
    for entry in matches[:limit]:
        typer.echo(f"  [{entry.kind:9s}] {entry.id}")


@app.command()
def catalog(
    query: Annotated[str | None, typer.Argument(help="Filter by substring (name, tag, or preset).")] = None,
) -> None:
    """List built-in instrument engines and FXChain stages with parameters and presets."""
    from vibewhl.core.catalog import effect_catalog, instrument_catalog

    instruments = instrument_catalog(query)
    typer.echo(f"Instruments ({len(instruments)}):")
    for name, entry in instruments.items():
        presets = entry.get("presets") or []
        preset_txt = f" | presets: {', '.join(presets[:12])}" + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
        typer.echo(f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}")

    effects = effect_catalog(query)
    typer.echo(f"Effects ({len(effects)}):")
    for name, entry in effects.items():
        req = [p["name"] for p in entry.get("parameters", []) if p.get("required")]
        req_txt = f" | required: {', '.join(req)}" if req else ""
        typer.echo(f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{req_txt}")


@app.command()
def analyze(
    ctx: typer.Context,
    wav_path: Annotated[Path, typer.Argument(help="Path to a WAV file to analyze.")],
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report instead of summary text.")] = False,
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Optional path to write report.json.")] = None,
) -> None:
    """Run deterministic AudioAnalyzer metering on a WAV file."""
    from vibewhl.core.analysis import analyze_audio

    use_json = _enable_json_if_requested(ctx, json_out)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    report = analyze_audio(wav_path)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.to_json() + "\n", encoding="utf-8")
    typer.echo(report.to_json() if use_json else report.summary_text())
