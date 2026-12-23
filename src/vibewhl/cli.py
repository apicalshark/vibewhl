"""Command-line interface for vibewhl (`doctor`, `init`, `render`, `preview`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import inspect
import json
import os
import platform
import re
import runpy
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from enum import IntEnum
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any, Literal, Self, TextIO

import typer
from pydantic import BaseModel, Field
from typer.core import TyperGroup

try:
    from typer._click import exceptions as _click_exceptions
except ImportError:  # pragma: no cover - fallback for Typer < 0.29 backed by click
    import click as _click_exceptions  # type: ignore[no-redef]

_BadParameter = _click_exceptions.BadParameter
_ClickException = _click_exceptions.ClickException
_NoSuchOption = _click_exceptions.NoSuchOption
_UsageError = _click_exceptions.UsageError

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    STUDIO_STARTER_PACK,
    AssetPlanItem,
    ProgressEvent,
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
    ensure_studio_pack,
    get_assets_dir,
    list_soundbanks,
    plan_assets,
    summarize_asset_plan,
)
from vibewhl.core.playback import play_audio
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    ensure_genre_banks,
    get_genre_palette,
    plan_genre_banks,
)

__all__ = [
    "CLIError",
    "CLIExitCode",
    "CLIInvalidArgumentError",
    "app",
]

_DEFAULT_SOUNDFONT = DEFAULT_SOUNDFONT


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
            "'FILE_NOT_FOUND', 'FILE_EXISTS', 'CORRUPT_AUDIO', 'IO_ERROR', or 'RUNTIME_ERROR'."
        )
    )
    category: Literal[
        "invalid_argument",
        "file_not_found",
        "file_exists",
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


_CAUGHT_CLI_EXCEPTIONS: tuple[type[BaseException], ...] = (
    FileNotFoundError,
    zipfile.BadZipFile,
    ValueError,
    KeyError,
    OSError,
    RuntimeError,
)


def _is_libsndfile_error(exc: BaseException) -> bool:
    sf_mod = sys.modules.get("soundfile")
    return bool(sf_mod is not None and isinstance(exc, getattr(sf_mod, "LibsndfileError", ())))


def _is_httpx_error(exc: BaseException) -> bool:
    httpx_mod = sys.modules.get("httpx")
    return bool(httpx_mod is not None and isinstance(exc, getattr(httpx_mod, "HTTPError", ())))


def _is_cli_handled_exception(exc: BaseException) -> bool:
    if isinstance(exc, _CAUGHT_CLI_EXCEPTIONS):
        return True
    return _is_libsndfile_error(exc) or _is_httpx_error(exc)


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


def _get_cli_state(ctx: typer.Context | None) -> _CLIState:
    if ctx is None:
        return _CLIState(debug=_env_debug_enabled())
    if isinstance(ctx.obj, _CLIState):
        return ctx.obj
    state = _CLIState(debug=_env_debug_enabled())
    ctx.obj = state
    return state


def _enable_json_if_requested(ctx: typer.Context | None, local_json: bool) -> bool:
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

    if _is_libsndfile_error(exc):
        raw = str(exc) or "Unreadable or corrupt audio file."
        return (
            CLIError(
                error_code="CORRUPT_AUDIO",
                category="corrupt_audio",
                message=_single_line(raw),
                hint="Provide a valid, non-corrupt WAV or other libsndfile-supported audio file.",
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
        msg_lower = msg.lower()
        valid_values = _extract_available_values(msg)
        if "soundfont" in msg_lower or "sfz" in msg_lower:
            hint = "Run 'vibewhl banks' to list available SoundFont and SFZ bank names."
        elif "genre" in msg_lower:
            hint = "Run 'vibewhl genres' to list available genre palettes."
        elif valid_values:
            hint = "Choose one of the valid values and retry."
        else:
            hint = "Check command arguments and retry."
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

    if _is_httpx_error(exc):
        raw = str(exc) or exc.__class__.__name__
        return (
            CLIError(
                error_code="IO_ERROR",
                category="io_error",
                message=_single_line(raw),
                hint="Check your network connection and retry, or pass '--dir' to use a local soundbanks directory.",
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(exc, zipfile.BadZipFile):
        raw = str(exc) or "Corrupt ZIP archive."
        return (
            CLIError(
                error_code="IO_ERROR",
                category="io_error",
                message=_single_line(raw),
                hint="The downloaded archive appears corrupted. Re-run with '--force' to download a fresh copy.",
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(exc, PermissionError):
        raw = str(exc) or exc.__class__.__name__
        return (
            CLIError(
                error_code="IO_ERROR",
                category="io_error",
                message=_single_line(raw),
                hint="Check read/write permissions for the target path or specify a writable '--dir'.",
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(exc, FileExistsError):
        raw = str(exc) or getattr(exc, "filename", "") or "Target file already exists."
        return (
            CLIError(
                error_code="FILE_EXISTS",
                category="file_exists",
                message=_single_line(raw),
                hint="Pass '--force' to overwrite existing files, or choose a different target path.",
            ),
            CLIExitCode.RUNTIME_ERROR,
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
    hint = (
        "Install ffmpeg and ensure it is available on your PATH."
        if "ffmpeg" in raw.lower()
        else "Run 'vibewhl doctor' to verify your environment, or re-run with --debug or VIBEWHL_DEBUG=1 for a full Python traceback."
    )
    return (
        CLIError(
            error_code="RUNTIME_ERROR",
            category="runtime_error",
            message=_single_line(raw),
            hint=hint,
        ),
        CLIExitCode.RUNTIME_ERROR,
    )


def _args_request_json(args: Sequence[str] | None) -> bool:
    """Return True if '--json' appears anywhere before '--' in CLI arguments."""
    tokens = sys.argv[1:] if args is None else args
    for token in tokens:
        if token == "--":
            return False
        if token == "--json":
            return True
    return False


def _extract_click_choice_values(exc: Exception) -> list[str] | None:
    """Extract allowed choice values from a Click/Typer BadParameter exception."""
    if not isinstance(exc, _BadParameter):
        return None
    param = getattr(exc, "param", None)
    if param is None:
        return None

    type_desc = getattr(param, "type_descriptor", None)
    if type_desc is not None and getattr(type_desc, "is_choice", False):
        raw_choices = getattr(type_desc, "choices", None)
        if raw_choices:
            return [str(choice) for choice in raw_choices]

    param_type = getattr(param, "type", None)
    raw_choices = getattr(param_type, "choices", None)
    if raw_choices:
        return [str(choice) for choice in raw_choices]
    return None


def _map_click_exception_to_cli_error(exc: Exception) -> tuple[CLIError, CLIExitCode]:
    """Translate a Click/Typer parsing or usage error into a CLIError and exit code 2."""
    format_message = getattr(exc, "format_message", None)
    raw_message = format_message() if callable(format_message) else str(exc)
    message = _single_line(str(raw_message)) or "Invalid command-line argument."
    valid_values = _extract_click_choice_values(exc)
    if valid_values:
        hint = "Choose one of the valid values and retry."
    elif isinstance(exc, _NoSuchOption) or "No such command" in message:
        hint = "Run with '--help' to see available commands and options."
    else:
        hint = "Check command arguments and retry, or run with '--help' for usage."
    return (
        CLIError(
            error_code="INVALID_ARGUMENT",
            category="invalid_argument",
            message=message,
            hint=hint,
            valid_values=valid_values,
        ),
        CLIExitCode.INVALID_ARGUMENT,
    )


class VibewhlGroup(TyperGroup):
    """Root TyperGroup providing a unified CLI error boundary for all commands."""

    _json_requested: bool = False

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        prev_json_requested = self._json_requested
        json_requested = _args_request_json(args)
        self._json_requested = json_requested
        try:
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        except (_BadParameter, _UsageError, _ClickException) as exc:
            if not json_requested:
                raise
            cli_error, exit_code = _map_click_exception_to_cli_error(exc)
            typer.echo(cli_error.to_json())
            if standalone_mode:
                sys.exit(int(exit_code))
            return int(exit_code)
        finally:
            self._json_requested = prev_json_requested

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: Any = None,
        **extra: Any,
    ) -> Any:
        json_requested = self._json_requested or _args_request_json(args)
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except (_BadParameter, _UsageError, _ClickException) as exc:
            if not json_requested:
                raise
            cli_error, exit_code = _map_click_exception_to_cli_error(exc)
            typer.echo(cli_error.to_json())
            raise typer.Exit(code=int(exit_code)) from None

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except typer.Exit:
            raise
        except (_BadParameter, _UsageError, _ClickException) as exc:
            state = ctx.obj if isinstance(ctx.obj, _CLIState) else _CLIState()
            if not (state.json_out or self._json_requested):
                raise
            cli_error, exit_code = _map_click_exception_to_cli_error(exc)
            typer.echo(cli_error.to_json())
            raise typer.Exit(code=int(exit_code)) from None
        except Exception as exc:
            if not _is_cli_handled_exception(exc):
                raise
            state = ctx.obj if isinstance(ctx.obj, _CLIState) else _CLIState()
            if state.debug or _env_debug_enabled():
                raise
            cli_error, exit_code = _map_exception_to_cli_error(exc)
            if state.json_out or self._json_requested:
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

_CATALOG_EFFECT_KINDS = ("fx_chain_stage", "standalone", "mastering_preset")
_CATALOG_VALID_KINDS = ("all", "instrument", "instruments", "effect", "effects", *_CATALOG_EFFECT_KINDS)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _emit_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, default=_json_default))


def _format_param(param: dict[str, Any]) -> str:
    name = str(param.get("name", "?"))
    ann = param.get("annotation")
    sig = f"{name}: {ann}" if ann else name
    if param.get("required"):
        sig += " (required)"
    else:
        sig += f" = {param.get('default')!r}"
    choices = param.get("choices")
    if choices:
        sig += f" [choices: {', '.join(str(c) for c in choices)}]"
    return sig


def _default_preview_path(sound_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sound_id).strip("_") or "preview"
    return Path(tempfile.gettempdir()) / f"vibewhl-preview-{safe}.wav"


def _execute_preview(
    sound_id: str,
    *,
    out: Path | None = None,
    play: bool = False,
    duration: float | None = None,
    note: str = "C4",
    use_json: bool = False,
) -> None:
    from vibewhl.cli_preview import render_preview

    result = render_preview(sound_id, duration=duration, note=note)
    buf = result.buffer
    info = (
        f"Preview [{result.kind}] '{result.sound_id}' "
        f"({buf.duration_seconds:.2f}s, {buf.sample_rate} Hz, peak {buf.peak_dbfs():.1f} dBFS)"
    )

    saved_path: Path | None = None
    if out is not None:
        saved_path = buf.save_wav(out)

    if play:
        try:
            pb_res = play_audio(buf, wav_path=saved_path)
        except KeyboardInterrupt:
            if use_json:
                _emit_json(
                    {
                        "sound_id": result.sound_id,
                        "kind": result.kind,
                        "duration_seconds": buf.duration_seconds,
                        "sample_rate": buf.sample_rate,
                        "peak_dbfs": buf.peak_dbfs(),
                        "played": False,
                        "interrupted": True,
                        "path": str(saved_path) if saved_path is not None else None,
                    }
                )
            else:
                typer.echo(f"{info}\nPlayback interrupted.")
            return

        if pb_res.interrupted:
            if use_json:
                _emit_json(
                    {
                        "sound_id": result.sound_id,
                        "kind": result.kind,
                        "duration_seconds": buf.duration_seconds,
                        "sample_rate": buf.sample_rate,
                        "peak_dbfs": buf.peak_dbfs(),
                        "played": False,
                        "interrupted": True,
                        "backend": pb_res.backend,
                        "path": str(saved_path) if saved_path is not None else None,
                    }
                )
            else:
                typer.echo(f"{info}\nPlayback interrupted ({pb_res.backend}).")
            return

        if pb_res.played:
            if use_json:
                _emit_json(
                    {
                        "sound_id": result.sound_id,
                        "kind": result.kind,
                        "duration_seconds": buf.duration_seconds,
                        "sample_rate": buf.sample_rate,
                        "peak_dbfs": buf.peak_dbfs(),
                        "played": True,
                        "backend": pb_res.backend,
                        "path": str(saved_path) if saved_path is not None else None,
                    }
                )
            else:
                msg = f"{info} — played via {pb_res.backend}"
                if saved_path is not None:
                    msg += f" (saved: {saved_path})"
                typer.echo(msg)
            return

        fallback_path = (
            saved_path if saved_path is not None else buf.save_wav(_default_preview_path(result.sound_id))
        )
        reason = pb_res.error or "no local audio playback backend available"
        if use_json:
            _emit_json(
                {
                    "sound_id": result.sound_id,
                    "kind": result.kind,
                    "duration_seconds": buf.duration_seconds,
                    "sample_rate": buf.sample_rate,
                    "peak_dbfs": buf.peak_dbfs(),
                    "played": False,
                    "error": reason,
                    "path": str(fallback_path),
                }
            )
        else:
            typer.echo(f"{info}\nPlayback unavailable ({reason}); wrote WAV preview to: {fallback_path}")
        return

    target = saved_path if saved_path is not None else buf.save_wav(_default_preview_path(result.sound_id))
    if use_json:
        _emit_json(
            {
                "sound_id": result.sound_id,
                "kind": result.kind,
                "duration_seconds": buf.duration_seconds,
                "sample_rate": buf.sample_rate,
                "peak_dbfs": buf.peak_dbfs(),
                "played": False,
                "path": str(target),
            }
        )
    else:
        typer.echo(f"{info}\nSaved WAV preview: {target}")


@app.callback()
def main(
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
            help="Show full Python tracebacks on errors.",
        ),
    ] = False,
) -> None:
    """Headless pure-Python agentic DAW and procedural SFX engine."""
    ctx.obj = _CLIState(json_out=json_out, debug=debug)


@dataclass(frozen=True)
class DoctorCheck:
    """Structured result for a single `vibewhl doctor` health check."""

    name: str
    required: bool
    status: Literal["ok", "warn", "fail"]
    detail: str
    hint: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "required": self.required,
            "status": self.status,
            "detail": self.detail,
            "hint": self.hint,
        }


def _check_python() -> DoctorCheck:
    from vibewhl.core.buffer import SAMPLE_RATE

    return DoctorCheck(
        name="Python",
        required=True,
        status="ok",
        detail=f"{platform.python_version()} ({platform.platform()}); canonical {SAMPLE_RATE} Hz stereo float32",
    )


def _check_pedalboard() -> DoctorCheck:
    try:
        import pedalboard as pb

        has_limiter = hasattr(pb, "BrickwallLimiter")
        detail = f"{pb.__version__} (BrickwallLimiter={has_limiter})"
        if not has_limiter:
            return DoctorCheck(
                name="Pedalboard",
                required=True,
                status="fail",
                detail=detail,
                hint="Reinstall pedalboard>=0.9.20 so BrickwallLimiter is available.",
            )
        return DoctorCheck(name="Pedalboard", required=True, status="ok", detail=detail)
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="Pedalboard",
            required=True,
            status="fail",
            detail=f"Pedalboard check failed: {exc}",
            hint="Reinstall pedalboard>=0.9.20 via 'uv sync'.",
        )


def _check_meltysynth() -> DoctorCheck:
    try:
        from vibewhl.instruments._vendor import meltysynth

        has_synth = hasattr(meltysynth, "Synthesizer")
        detail = f"vendored MIT (Synthesizer={has_synth})"
        if not has_synth:
            return DoctorCheck(
                name="MeltySynth",
                required=True,
                status="fail",
                detail=detail,
                hint="Reinstall vibewhl to restore the vendored py-meltysynth module.",
            )
        return DoctorCheck(name="MeltySynth", required=True, status="ok", detail=detail)
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="MeltySynth",
            required=True,
            status="fail",
            detail=f"MeltySynth check failed: {exc}",
            hint="Reinstall vibewhl to restore the vendored py-meltysynth module.",
        )


def _check_dawdreamer() -> DoctorCheck:
    try:
        import dawdreamer as daw

        from vibewhl.core.buffer import SAMPLE_RATE
        from vibewhl.core.faust_util import make_faust_processor_quiet

        engine = daw.RenderEngine(SAMPLE_RATE, 512)
        proc = make_faust_processor_quiet(engine, "doctor_check")
        proc.set_dsp_string('import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _; ')
        proc.compile()
        return DoctorCheck(
            name="DawDreamer",
            required=True,
            status="ok",
            detail="libfaust JIT compiled",
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="DawDreamer",
            required=True,
            status="fail",
            detail=f"Faust JIT compilation failed: {exc}",
            hint="Verify your dawdreamer/libfaust installation (e.g. 'uv sync --reinstall-package dawdreamer').",
        )


def _check_soundbanks() -> DoctorCheck:
    try:
        from vibewhl.assets import get_assets_dir, list_starter_sfz

        assets_dir = get_assets_dir(create=False)
        sf_path = assets_dir / "soundfonts" / "GeneralUser-GS.sf2"
        sf_installed = sf_path.exists()
        sf_status = f"installed ({sf_path.stat().st_size / 1e6:.1f} MB)" if sf_installed else "not downloaded"
        starter_count = len(list_starter_sfz())
        hint = (
            None
            if sf_installed
            else "Run 'vibewhl fetch-assets' to download the default GeneralUser-GS SoundFont."
        )
        return DoctorCheck(
            name="Soundbanks",
            required=True,
            status="ok",
            detail=f"{assets_dir} (default SF2: {sf_status}, starter SFZ: {starter_count} offline)",
            hint=hint,
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="Soundbanks",
            required=True,
            status="fail",
            detail=f"Soundbanks inspection failed: {exc}",
            hint="Check VIBEWHL_ASSETS_DIR and filesystem permissions.",
        )


def _check_ffmpeg() -> DoctorCheck:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return DoctorCheck(
            name="ffmpeg",
            required=False,
            status="ok",
            detail=f"FFmpeg: found at {ffmpeg_path} (.m4a export: ready)",
        )
    return DoctorCheck(
        name="ffmpeg",
        required=False,
        status="warn",
        detail="FFmpeg: missing on PATH (.m4a export: unavailable)",
        hint="Install ffmpeg and add it to PATH to enable AudioBuffer.save_m4a().",
    )


def _check_fluidsynth() -> DoctorCheck:
    try:
        from vibewhl.instruments import soundfont as soundfont_mod

        if soundfont_mod._HAS_FLUIDSYNTH:
            return DoctorCheck(
                name="libfluidsynth",
                required=False,
                status="ok",
                detail="available (C-speed SoundFont2 acceleration enabled)",
            )
        return DoctorCheck(
            name="libfluidsynth",
            required=False,
            status="warn",
            detail="not available (falling back to vendored py-meltysynth)",
            hint="Install the system libfluidsynth library for ~50x faster SoundFont2 rendering.",
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="libfluidsynth",
            required=False,
            status="warn",
            detail=f"unavailable ({exc}; falling back to vendored py-meltysynth)",
            hint="Install the system libfluidsynth library for ~50x faster SoundFont2 rendering.",
        )


def _run_doctor_checks() -> list[DoctorCheck]:
    return [
        _check_python(),
        _check_pedalboard(),
        _check_meltysynth(),
        _check_dawdreamer(),
        _check_soundbanks(),
        _check_ffmpeg(),
        _check_fluidsynth(),
    ]


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1_000:
        return f"{num_bytes} B"
    if num_bytes < 1_000_000:
        return f"{num_bytes / 1e3:.1f} KB"
    return f"{num_bytes / 1e6:.2f} MB"


def _render_plan_text(
    items: list[AssetPlanItem],
    *,
    assets_dir: Path,
    genre: str | None = None,
) -> None:
    typer.echo("Dry-run plan (offline — no network calls, no files written):")
    if genre is not None:
        typer.echo(f"  Genre:      {genre}")
    typer.echo(f"  Assets dir: {assets_dir}")
    if not items:
        typer.echo("  No assets selected.")
        return

    for item in items:
        if not item.will_download:
            status = "cached"
        elif item.cached:
            status = "re-download"
        else:
            status = "download"

        if item.expected_download_bytes is not None:
            size_parts = [f"expected download {_format_bytes(item.expected_download_bytes)}"]
            if item.expected_unpacked_bytes is not None:
                size_parts.append(f"unpacked {_format_bytes(item.expected_unpacked_bytes)}")
            size_txt = ", ".join(size_parts)
        else:
            size_txt = f">= {_format_bytes(item.min_bytes)} (min_bytes lower bound)"

        sha_txt = "sha256: pinned" if item.sha256_pinned else "sha256: unpinned"
        typer.echo(f"  - {item.key} [{status}] ({size_txt}; {sha_txt})")
        typer.echo(f"    dest: {item.destination}")
        typer.echo(f"    url:  {item.url}")

    summary = summarize_asset_plan(items, assets_dir=assets_dir, dry_run=True, genre=genre)
    est_dl = int(summary["total_estimated_download_bytes"])
    prefix = ">= " if summary["has_lower_bound_estimates"] else ""
    bound_note = " (includes min_bytes lower bounds)" if summary["has_lower_bound_estimates"] else ""
    typer.echo(
        f"Total estimated download: {prefix}{_format_bytes(est_dl)}{bound_note} "
        f"({summary['download_count']} to download, {summary['cached_count']} cached)"
    )


@app.command()
def doctor(
    ctx: typer.Context = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON health report.")] = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, soundbanks, and optional accelerator health."""
    use_json = _enable_json_if_requested(ctx, json_out)
    checks = _run_doctor_checks()
    has_required_failure = any(check.required and check.status == "fail" for check in checks)
    ffmpeg_path = shutil.which("ffmpeg")
    m4a_export_ready = ffmpeg_path is not None

    if use_json:
        payload = {
            "ok": not has_required_failure,
            "checks": [check.to_dict() for check in checks],
            "ffmpeg": {
                "found": m4a_export_ready,
                "path": ffmpeg_path,
                "m4a_export_ready": m4a_export_ready,
            },
        }
        _emit_json(payload)
    else:
        for check in checks:
            tag = f"[{check.status.upper()}]"
            typer.echo(f"{tag:6s} {check.name:14s} {check.detail}")
            if check.hint:
                typer.echo(f"       Hint: {check.hint}")

    if has_required_failure:
        raise typer.Exit(code=1)


@app.command()
def init(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(help="Directory to create the starter project in.")] = Path("."),
    template: Annotated[str, typer.Option("-t", "--template", help="Starter template: house, ambient, or sfx.")] = "house",
    force: Annotated[bool, typer.Option("-f", "--force", help="Overwrite existing files if present.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON output.")] = False,
) -> None:
    """Scaffold an offline starter song project."""
    from vibewhl.cli_templates import scaffold_project

    use_json = _enable_json_if_requested(ctx, json_out)
    script_path = scaffold_project(directory, template=template, force=force)
    if use_json:
        _emit_json({"template": template, "script_path": str(script_path)})
        return
    typer.echo(f"Created starter project ({template}): {script_path}")
    typer.echo(f"Next step: vibewhl render {script_path}")


@app.command()
def render(
    ctx: typer.Context,
    script: Annotated[Path, typer.Argument(help="Path to a Python song script to execute and render.")],
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Output directory or file path (.wav or .m4a).")] = None,
    fmt: Annotated[str | None, typer.Option("--format", help="Output format: wav or m4a.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON output.")] = False,
) -> None:
    """Execute a vibewhl song script and report rendered audio outputs."""
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.session import RenderBundle, Session

    use_json = _enable_json_if_requested(ctx, json_out)
    if not script.exists() or not script.is_file():
        raise FileNotFoundError(f"Script not found: {script}")

    out_suffix = out.suffix.lower() if out is not None else ""
    out_is_file = out is not None and out_suffix in (".wav", ".m4a")
    explicit_fmt = fmt.strip().lower().lstrip(".") if fmt is not None else None
    if explicit_fmt is not None and explicit_fmt not in ("wav", "m4a"):
        raise CLIInvalidArgumentError(
            f"Unsupported format '{fmt}'.",
            hint="Choose one of the supported output formats and retry.",
            valid_values=["wav", "m4a"],
        )
    if out_is_file:
        ext_fmt = out_suffix.lstrip(".")
        if explicit_fmt is not None and explicit_fmt != ext_fmt:
            raise CLIInvalidArgumentError(
                f"Conflicting --format '{explicit_fmt}' and output file extension '{out_suffix}'.",
                hint="Match --format to the output file extension or omit --format.",
                valid_values=["wav", "m4a"],
            )
        norm_fmt = ext_fmt
    else:
        norm_fmt = explicit_fmt or "wav"

    if norm_fmt == "m4a" and shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required for .m4a export, but 'ffmpeg' was not found on PATH."
        )

    captured_bundles: list[RenderBundle] = []
    original_render = Session.render

    def _render_to_file(
        session_obj: Session,
        target_file: Path,
        render_kwargs: dict[str, Any],
    ) -> RenderBundle:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        kwargs_copy = dict(render_kwargs)
        kwargs_copy["export_m4a"] = False
        with tempfile.TemporaryDirectory(dir=target_file.parent, prefix=".vibewhl-render-") as tmp_dir:
            bundle = original_render(session_obj, Path(tmp_dir), **kwargs_copy)
            if target_file.suffix.lower() == ".m4a":
                bundle.mix.save_m4a(target_file)
                bundle.mix_m4a_path = target_file
                bundle.mix_path = target_file
            else:
                shutil.move(str(bundle.mix_path), str(target_file))
                bundle.mix_path = target_file
            bundle.stems = {}
            bundle.stems_dir = None
            return bundle

    def _hooked_render(self: Session, out_dir: str | Path, **kwargs: Any) -> RenderBundle:
        if out is not None and out_is_file:
            bundle = _render_to_file(self, out, kwargs)
            captured_bundles.append(bundle)
            return bundle

        target_dir: str | Path = out if out is not None else out_dir
        if norm_fmt == "m4a":
            kwargs["export_m4a"] = True
        bundle = original_render(self, target_dir, **kwargs)
        if norm_fmt == "m4a" and bundle.mix_m4a_path is None:
            m4a_path = bundle.mix_path.with_suffix(".m4a")
            bundle.mix.save_m4a(m4a_path)
            bundle.mix_m4a_path = m4a_path
        captured_bundles.append(bundle)
        return bundle

    script_resolved = script.resolve()
    script_dir = str(script_resolved.parent)
    added_sys_path = script_dir not in sys.path
    if added_sys_path:
        sys.path.insert(0, script_dir)

    Session.render = _hooked_render  # type: ignore[method-assign]
    try:
        ns = runpy.run_path(str(script_resolved), run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0:
            raise RuntimeError(f"Render failed: script exited with status {code}") from None
        ns = {}
    finally:
        Session.render = original_render  # type: ignore[method-assign]
        if added_sys_path and script_dir in sys.path:
            sys.path.remove(script_dir)

    if not captured_bundles and isinstance(ns, dict):
        session_obj = next((v for v in ns.values() if isinstance(v, Session)), None)
        if session_obj is not None:
            if out is not None and out_is_file:
                bundle = _render_to_file(session_obj, out, {})
            else:
                fallback_dir = out if out is not None else (script_resolved.parent / "outputs")
                bundle = original_render(
                    session_obj,
                    fallback_dir,
                    export_m4a=(norm_fmt == "m4a"),
                )
            captured_bundles.append(bundle)
        else:
            buf_obj = next((v for v in ns.values() if isinstance(v, AudioBuffer)), None)
            if buf_obj is not None:
                if out is not None and out_is_file:
                    out_path = out
                else:
                    base_dir = out if out is not None else (script_resolved.parent / "outputs")
                    out_path = base_dir / f"mix.{norm_fmt}"
                if norm_fmt == "m4a":
                    buf_obj.save_m4a(out_path)
                else:
                    buf_obj.save_wav(out_path)
                if use_json:
                    _emit_json(
                        {
                            "script": str(script),
                            "path": str(out_path),
                            "duration_seconds": buf_obj.duration_seconds,
                            "sample_rate": buf_obj.sample_rate,
                        }
                    )
                else:
                    typer.echo(f"Rendered: {out_path} ({buf_obj.duration_seconds:.2f}s)")
                return

    if use_json:
        _emit_json(
            {
                "script": str(script),
                "bundles": [
                    {
                        "mix_path": str(bundle.mix_path),
                        "mix_m4a_path": str(bundle.mix_m4a_path) if bundle.mix_m4a_path else None,
                        "duration_seconds": bundle.mix.duration_seconds,
                        "sample_rate": bundle.mix.sample_rate,
                        "stems_dir": str(bundle.stems_dir) if bundle.stems_dir else None,
                        "stem_count": len(bundle.stems),
                    }
                    for bundle in captured_bundles
                ],
            }
        )
        return

    if not captured_bundles:
        typer.echo(f"Render complete: executed {script} (no Session.render() outputs captured).")
        return

    typer.echo(f"Render complete ({len(captured_bundles)} bundle(s)):")
    for bundle in captured_bundles:
        if bundle.mix_m4a_path is not None and bundle.mix_path == bundle.mix_m4a_path:
            typer.echo(
                f"  Mix (M4A): {bundle.mix_m4a_path} "
                f"({bundle.mix.duration_seconds:.2f}s, {bundle.mix.sample_rate} Hz)"
            )
        else:
            typer.echo(
                f"  Mix (WAV): {bundle.mix_path} "
                f"({bundle.mix.duration_seconds:.2f}s, {bundle.mix.sample_rate} Hz)"
            )
            if bundle.mix_m4a_path is not None:
                typer.echo(f"  Mix (M4A): {bundle.mix_m4a_path}")
        if bundle.stems:
            typer.echo(f"  Stems ({len(bundle.stems)}): {bundle.stems_dir}")


@app.command()
def preview(
    ctx: typer.Context,
    sound_id: Annotated[str, typer.Argument(help="Faust synth, procedural drum preset, bundled sample, or DrumSynth patch ID.")],
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Write preview clip to this WAV file path.")] = None,
    play: Annotated[bool, typer.Option("--play", help="Play preview locally via available audio backend.")] = False,
    duration: Annotated[float | None, typer.Option("-d", "--duration", min=0.05, max=30.0, help="Preview duration in seconds (default: 2.0s for synths, natural decay for drums/samples).")] = None,
    note: Annotated[str, typer.Option("--note", help="Note or comma-separated chord for synth previews (e.g. C4 or C4,E4,G4).")] = "C4",
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON output.")] = False,
) -> None:
    """Audition any bundled synth, drum preset, audio sample, or DrumSynth patch."""
    use_json = _enable_json_if_requested(ctx, json_out)
    _execute_preview(sound_id, out=out, play=play, duration=duration, note=note, use_json=use_json)


_DIR_OPTION_HELP = (
    "Target soundbanks directory "
    "(--dir, VIBEWHL_ASSETS_DIR, ./soundbanks, or OS user data dir)."
)


def _format_progress_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


class _CLIProgressReporter:
    """Streams transfer and extraction progress to stderr (TTY progressbar or plain lines)."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream
        self._bar: Any = None
        self._active_key: tuple[str, str] | None = None
        self._last_completed = 0
        self._unknown_active = False

    def _out(self) -> TextIO:
        return self._stream if self._stream is not None else sys.stderr

    def _is_tty(self) -> bool:
        out = self._out()
        isatty = getattr(out, "isatty", None)
        return bool(isatty and isatty())

    def _close_bar(self) -> None:
        if self._bar is not None:
            self._bar.__exit__(None, None, None)
            self._bar = None
        if self._unknown_active:
            out = self._out()
            out.write("\n")
            out.flush()
            self._unknown_active = False
        self._active_key = None
        self._last_completed = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._close_bar()

    def __call__(self, event: ProgressEvent) -> None:
        if self._is_tty():
            self._handle_tty(event)
        else:
            self._handle_non_tty(event)

    def _label(self, event: ProgressEvent) -> str:
        verb = "Downloading" if event.phase == "download" else "Extracting"
        return f"{verb} {event.asset}"

    def _item_text(self, event: ProgressEvent) -> str:
        if event.phase == "download":
            if event.total is not None:
                return f"{_format_progress_bytes(event.completed)} / {_format_progress_bytes(event.total)}"
            return _format_progress_bytes(event.completed)
        if event.total is not None:
            return f"{event.completed} / {event.total} files"
        return f"{event.completed} files"

    def _handle_tty(self, event: ProgressEvent) -> None:
        out = self._out()
        key = (event.phase, event.asset)
        is_restart = event.completed == 0 and not event.done
        if self._active_key != key or is_restart:
            self._close_bar()
            self._active_key = key
            self._last_completed = 0
            if event.total is not None and event.total > 0:
                self._bar = typer.progressbar(
                    length=event.total,
                    label=self._label(event),
                    file=out,
                    item_show_func=lambda x: x,
                )
                self._bar.__enter__()

        if self._bar is not None:
            delta = max(0, event.completed - self._last_completed)
            self._last_completed = max(self._last_completed, event.completed)
            self._bar.current_item = self._item_text(event)
            if delta > 0:
                self._bar.update(delta)
            if event.done:
                self._close_bar()
            return

        # Unknown total (e.g. missing Content-Length) or zero-length archive in TTY mode
        status = f"\r{self._label(event)} ... {self._item_text(event)}"
        if event.done:
            out.write(f"{status} (done)\n")
            out.flush()
            self._unknown_active = False
            self._active_key = None
            self._last_completed = 0
        else:
            out.write(status)
            out.flush()
            self._unknown_active = True

    def _handle_non_tty(self, event: ProgressEvent) -> None:
        out = self._out()
        key = (event.phase, event.asset)
        if not event.done:
            if self._active_key != key or event.completed == 0:
                self._active_key = key
                if event.phase == "download":
                    suffix = f" ({_format_progress_bytes(event.total)})" if event.total else ""
                    out.write(f"Downloading {event.asset}{suffix}...\n")
                else:
                    suffix = f" ({event.total} files)" if event.total is not None else ""
                    out.write(f"Extracting {event.asset}{suffix}...\n")
                out.flush()
            return

        if event.phase == "download":
            out.write(f"Downloaded {event.asset} ({_format_progress_bytes(event.completed)}).\n")
        else:
            out.write(f"Extracted {event.asset} ({event.completed} files).\n")
        out.flush()
        self._active_key = None


@app.command("fetch-assets")
def fetch_assets(
    ctx: typer.Context,
    soundfont: Annotated[
        str | None,
        typer.Option(help="Named SF2 SoundFont from registry (defaults to generaluser-gs when no asset flags are given)."),
    ] = None,
    no_soundfont: Annotated[
        bool,
        typer.Option("--no-soundfont", help="Explicitly skip the default SF2 SoundFont download."),
    ] = False,
    sfz: Annotated[
        list[str] | None,
        typer.Option("--sfz", help="Named SFZ bank (repeatable, e.g. --sfz sso --sfz vsco2-ce)."),
    ] = None,
    ir: Annotated[
        list[str] | None,
        typer.Option("--ir", help="Named OpenAIR impulse response from IR_REGISTRY (repeatable)."),
    ] = None,
    studio: Annotated[
        bool,
        typer.Option("--studio", help="Download the curated studio-tier multi-sample SFZ starter pack."),
    ] = False,
    directory: Annotated[
        Path | None,
        typer.Option("--dir", help=_DIR_OPTION_HELP),
    ] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use cached assets only; fail if a requested asset is missing."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview planned downloads, paths, cache status, and size estimates without network or disk writes."),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet", help="Suppress progress bars and status output.")] = False,
) -> None:
    """Download curated SF2 SoundFont, SFZ soundbanks, OpenAIR IRs, or the studio SFZ pack."""
    use_json = _enable_json_if_requested(ctx, json_out)
    if no_soundfont and soundfont is not None:
        raise CLIInvalidArgumentError(
            "Cannot combine --soundfont with --no-soundfont.",
            hint="Pass either --soundfont NAME or --no-soundfont, not both.",
        )

    sfz_list = list(sfz or [])
    if studio:
        sfz_list = [*STUDIO_STARTER_PACK, *sfz_list]
    ir_list = list(ir or [])
    defaulted_sf2 = False
    if soundfont is not None:
        sf_list = [soundfont]
    elif no_soundfont or sfz_list or ir_list or studio:
        sf_list = []
    else:
        sf_list = [DEFAULT_SOUNDFONT]
        defaulted_sf2 = True

    offline_opt: bool | None = True if offline else None
    assets_dir = get_assets_dir(directory, create=False)
    plan = plan_assets(
        soundfonts=sf_list,
        sfz_banks=sfz_list,
        irs=ir_list,
        cache_dir=directory,
        force=force,
    )

    if dry_run:
        if use_json:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True)
            _emit_json(payload)
        elif not quiet:
            _render_plan_text(plan, assets_dir=assets_dir)
        return

    if not plan:
        if use_json:
            payload = summarize_asset_plan([], assets_dir=assets_dir, dry_run=False)
            _emit_json(payload)
        elif not quiet:
            typer.echo("No assets selected.")
        return

    status_lines: list[str] = []
    if not quiet and not use_json:
        if defaulted_sf2:
            status_lines.append(f"No asset flag specified; defaulting to SoundFont '{DEFAULT_SOUNDFONT}'.")
        status_lines.append(f"Assets directory: {assets_dir}")

    fetched_items: list[dict[str, object]] = []
    result_compat: dict[str, Any] = {}
    with _CLIProgressReporter() as reporter:
        progress_cb = None if (quiet or use_json) else reporter
        studio_handled: set[str] = set()
        if studio:
            studio_kwargs: dict[str, Any] = {"cache_dir": directory, "force": force}
            sig_params = inspect.signature(ensure_studio_pack).parameters
            if "on_progress" in sig_params:
                studio_kwargs["on_progress"] = progress_cb
            if "offline" in sig_params and offline_opt is not None:
                studio_kwargs["offline"] = offline_opt
            studio_paths = ensure_studio_pack(**studio_kwargs)
            studio_handled = set(studio_paths)
            for bank_name, bank_dir in studio_paths.items():
                n_sfz = len(list(bank_dir.rglob("*.sfz"))) if bank_dir.is_dir() else 0
                fetched_items.append({"name": bank_name, "kind": "sfz", "path": str(bank_dir), "sfz_patch_count": n_sfz})
                if not quiet and not use_json:
                    status_lines.append(f"Ready SFZ bank '{bank_name}': {bank_dir} ({n_sfz} .sfz patches)")
        for item in plan:
            if item.kind == "sfz":
                if item.name in studio_handled:
                    continue
                kwargs: dict[str, Any] = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_sfz_bank).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                bank_dir = ensure_sfz_bank(item.name, **kwargs)
                n_sfz = len(list(bank_dir.rglob("*.sfz"))) if bank_dir.is_dir() else 0
                fetched_items.append({**item.to_dict(), "path": str(bank_dir), "sfz_patch_count": n_sfz})
                result_compat["sfz"] = {"name": item.name, "path": str(bank_dir), "sfz_patch_count": n_sfz}
                if not quiet and not use_json:
                    status_lines.append(f"Ready SFZ bank '{item.name}': {bank_dir} ({n_sfz} .sfz patches)")
            elif item.kind == "ir":
                kwargs = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_ir).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                ir_path = ensure_ir(item.name, **kwargs)
                size_bytes = ir_path.stat().st_size if ir_path.is_file() else 0
                fetched_items.append({**item.to_dict(), "path": str(ir_path), "size_bytes": size_bytes})
                result_compat["ir"] = {"name": item.name, "path": str(ir_path), "size_bytes": size_bytes}
                if not quiet and not use_json:
                    status_lines.append(f"Ready IR '{item.name}': {ir_path} ({_format_bytes(size_bytes)})")
            elif item.kind == "sf2":
                kwargs = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_soundfont).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                sf_path = ensure_soundfont(item.name, **kwargs)
                size_bytes = sf_path.stat().st_size if sf_path.is_file() else 0
                fetched_items.append({**item.to_dict(), "path": str(sf_path), "size_bytes": size_bytes})
                result_compat["soundfont"] = {"name": item.name, "path": str(sf_path), "size_bytes": size_bytes}
                if not quiet and not use_json:
                    status_lines.append(f"Ready SF2 '{item.name}': {sf_path} ({size_bytes / 1e6:.2f} MB)")

    if use_json:
        _emit_json(
            {
                "dry_run": False,
                "assets_dir": str(assets_dir),
                "item_count": len(fetched_items),
                "items": fetched_items,
                **result_compat,
            }
        )
        return

    for line in status_lines:
        typer.echo(line)


_VALID_BANK_KINDS: tuple[str, ...] = ("starter-sfz", "sf2", "sfz", "ir")
_SOUND_FAMILY_CATEGORIES: tuple[str, ...] = ("synths", "kits", "wavetables")


def _format_fidelity(info: dict[str, object]) -> str:
    parts: list[str] = []
    vel = info.get("velocity_layers")
    rr = info.get("round_robins")
    sr = info.get("sample_rate_hz")
    bits = info.get("bit_depth")
    fmt = info.get("audio_format")
    if isinstance(vel, int) and vel >= 1:
        parts.append(f"{vel}vel")
    if isinstance(rr, int) and rr > 1:
        parts.append(f"{rr}xRR")
    if isinstance(sr, int) and sr > 0:
        sr_txt = f"{sr / 1000:g}kHz"
        if isinstance(bits, int) and bits > 0:
            sr_txt = f"{bits}b/{sr_txt}"
        parts.append(sr_txt)
    if isinstance(fmt, str) and fmt:
        parts.append(fmt)
    return f" ({', '.join(parts)})" if parts else ""


@app.command()
def banks(
    ctx: typer.Context,
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
    tier: Annotated[
        Literal["studio", "standard", "starter", "legacy"] | None,
        typer.Option("--tier", help="Filter by quality tier (studio, standard, starter, legacy)."),
    ] = None,
    kind: Annotated[str | None, typer.Option(help="Filter by bank kind (starter-sfz, sf2, sfz, ir).")] = None,
    query: Annotated[str | None, typer.Option("--query", "-q", help="Filter soundbanks by substring.")] = None,
    ready_only: Annotated[bool, typer.Option("--ready-only", help="Show only ready/cached soundbanks.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ/IR soundbanks."""
    use_json = _enable_json_if_requested(ctx, json_out)
    kind_norm: str | None = None
    if kind is not None:
        kind_norm = kind.strip().lower()
        if kind_norm not in _VALID_BANK_KINDS:
            raise CLIInvalidArgumentError(
                f"Unknown kind '{kind}'.",
                hint="Choose one of the valid bank kinds and retry.",
                valid_values=list(_VALID_BANK_KINDS),
            )

    q = query.strip().lower() if query and query.strip() else None
    all_banks = list_soundbanks(cache_dir=directory, tier=tier)
    filtered: dict[str, dict[str, Any]] = {}
    for key, info in all_banks.items():
        if kind_norm is not None and key.split(":", 1)[0] != kind_norm:
            continue
        if ready_only and not info["cached"]:
            continue
        if q is not None:
            haystack = (
                f"{key} {info.get('category', '')} {info.get('description', '')} "
                f"{info.get('license', '')} {info.get('version', '')}"
            ).lower()
            if q not in haystack:
                continue
        filtered[key] = info

    if use_json:
        _emit_json(filtered)
        return

    if not filtered:
        typer.echo("No matching soundbanks (0 matches).")
        return

    for key, info in filtered.items():
        status = "READY" if info["cached"] else "available"
        tier_tag = str(info.get("tier", "standard"))
        fidelity = _format_fidelity(info)
        typer.echo(f"{key:32s} [{tier_tag:8s}] [{status:9s}]{fidelity} {info['license']}")


@app.command()
def genres(
    ctx: typer.Context,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """List curated music-genre soundbank & production palettes."""
    use_json = _enable_json_if_requested(ctx, json_out)
    if use_json:
        _emit_json({name: asdict(g) for name, g in GENRE_PALETTES.items()})
        return
    for name, g in GENRE_PALETTES.items():
        ir_txt = f" | IR: {g.ir_name}" if g.ir_name else ""
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}{ir_txt}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
def fetch_genre(
    ctx: typer.Context,
    genre: Annotated[str, typer.Argument(help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb).")],
    directory: Annotated[Path | None, typer.Option("--dir", help=_DIR_OPTION_HELP)] = None,
    include_ir: Annotated[bool, typer.Option("--include-ir", help="Also download the genre's curated OpenAIR convolution IR.")] = False,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use cached assets only; fail if a requested asset is missing."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview genre SFZ banks, cache status, paths, and size estimates without downloading."),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet", help="Suppress progress bars and status output.")] = False,
) -> None:
    """Download all curated SFZ soundbanks (and optionally OpenAIR IR) for a music genre."""
    use_json = _enable_json_if_requested(ctx, json_out)
    pal = get_genre_palette(genre)
    assets_dir = get_assets_dir(directory, create=False)
    if dry_run:
        plan = plan_genre_banks(pal.name, cache_dir=directory, force=force, include_ir=include_ir)
        if use_json:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True, genre=pal.name)
            _emit_json(payload)
        elif not quiet:
            _render_plan_text(plan, assets_dir=assets_dir, genre=pal.name)
        return

    offline_opt: bool | None = True if offline else None
    with _CLIProgressReporter() as reporter:
        progress_cb = None if (quiet or use_json) else reporter
        kwargs: dict[str, Any] = {"cache_dir": directory, "force": force}
        sig_params = inspect.signature(ensure_genre_banks).parameters
        if "on_progress" in sig_params:
            kwargs["on_progress"] = progress_cb
        if "include_ir" in sig_params and include_ir:
            kwargs["include_ir"] = True
        if "offline" in sig_params and offline_opt is not None:
            kwargs["offline"] = offline_opt
        paths = ensure_genre_banks(genre, **kwargs)

    if use_json:
        _emit_json(
            {
                "dry_run": False,
                "genre": pal.name,
                "assets_dir": str(assets_dir),
                "palette": asdict(pal),
                "banks": {bank_name: str(p) for bank_name, p in paths.items()},
            }
        )
        return
    if not quiet:
        typer.echo(f"Assets directory: {assets_dir}")
        typer.echo(f"Ready genre '{pal.name}' ({len(paths)} SFZ banks):")
        for bank_name, p in paths.items():
            typer.echo(f"  - {bank_name}: {p}")


@app.command()
def sounds(
    ctx: typer.Context,
    query: Annotated[str | None, typer.Option(help="Filter sounds by substring.")] = None,
    category: Annotated[
        str | None,
        typer.Option(
            help="Sound family (synths, kits, wavetables) or sample category (drums, drumsynth, basses, instruments, etc.)."
        ),
    ] = None,
    limit: Annotated[int, typer.Option(min=1, max=200, help="Maximum Sample matches to print.")] = 25,
    offset: Annotated[int, typer.Option(min=0, help="Number of matching samples to skip.")] = 0,
    preview_id: Annotated[str | None, typer.Option("--preview", help="Render or play a preview of a sound ID.")] = None,
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Optional WAV output path when using --preview.")] = None,
    play: Annotated[bool, typer.Option("--play", help="Play preview locally when using --preview.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """Browse bundled samples/DrumSynth patches, vibewhl kits, synths, and wavetables."""
    from vibewhl.instruments.drum_kit import DRUM_PRESETS
    from vibewhl.instruments.faust_synths import SYNTH_PRESETS
    from vibewhl.instruments.sample_library import (
        list_sample_categories,
        list_samples,
        list_wavetables,
    )

    use_json = _enable_json_if_requested(ctx, json_out)
    cats = list_sample_categories()
    valid_categories = [*_SOUND_FAMILY_CATEGORIES, *cats.keys()]
    cat_norm: str | None = None
    if category is not None:
        cat_norm = category.strip().lower()
        if cat_norm not in valid_categories:
            raise CLIInvalidArgumentError(
                f"Unknown category '{category}'.",
                hint="Run 'vibewhl sounds' with no options to browse all bundled categories.",
                valid_values=valid_categories,
            )

    q = query.strip().lower() if query and query.strip() else None

    if preview_id is not None and q is None and cat_norm is None and offset == 0:
        _execute_preview(preview_id, out=out, play=play, use_json=use_json)
        return

    if q is None and cat_norm is None and offset == 0 and not use_json:
        total_bundled = sum(cats.values())
        typer.echo(f"Synths ({len(SYNTH_PRESETS)}): {', '.join(sorted(SYNTH_PRESETS))}")
        typer.echo(f"vibewhl Procedural Kits ({len(DRUM_PRESETS)}): {', '.join(sorted(DRUM_PRESETS))}")
        typer.echo(f"Bundled Wavetables ({len(list_wavetables())}): {', '.join(list_wavetables())}")
        typer.echo(f"Bundled Sounds ({total_bundled}):")
        for cat, cnt in cats.items():
            typer.echo(f"  - {cat:16s} {cnt:4d}")
        return

    include_synths = cat_norm in (None, "synths")
    include_kits = cat_norm in (None, "kits")
    include_wavetables = cat_norm in (None, "wavetables")
    include_samples = cat_norm is None or cat_norm in cats

    synths = (
        sorted(name for name in SYNTH_PRESETS if q is None or q in name.lower())
        if include_synths
        else []
    )
    kits = (
        sorted(
            name
            for name, meta in DRUM_PRESETS.items()
            if q is None
            or q in f"{name} {meta.name} {meta.category} {' '.join(meta.tags)}".lower()
        )
        if include_kits
        else []
    )
    wavetables = (
        sorted(wt for wt in list_wavetables() if q is None or q in wt.lower())
        if include_wavetables
        else []
    )
    sample_category = cat_norm if cat_norm in cats else None
    matches = list_samples(category=sample_category, query=q) if include_samples else []
    total = len(matches)
    page = matches[offset : offset + limit]

    if use_json:
        sample_items = [
            {
                "id": entry.id,
                "name": entry.name,
                "category": entry.category,
                "kind": entry.kind,
                "tags": list(entry.tags),
            }
            for entry in page
        ]
        payload: dict[str, Any] = {
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": (offset + len(page)) < total,
            "items": sample_items,
            "synths": synths,
            "kits": kits,
            "wavetables": wavetables,
            "samples": sample_items,
            "samples_total": total,
        }
        if q is None and cat_norm is None:
            payload["drum_kits"] = sorted(DRUM_PRESETS)
            payload["categories"] = cats
            payload["sample_categories"] = cats
        _emit_json(payload)
        if preview_id is not None:
            _execute_preview(preview_id, out=out, play=play, use_json=False)
        return

    if include_synths and offset == 0:
        typer.echo(f"Synths ({len(synths)}): {', '.join(synths) if synths else 'none'}")
    if include_kits and offset == 0:
        typer.echo(f"vibewhl Procedural Kits ({len(kits)}): {', '.join(kits) if kits else 'none'}")
    if include_wavetables and offset == 0:
        typer.echo(f"Bundled Wavetables ({len(wavetables)}): {', '.join(wavetables) if wavetables else 'none'}")
    if include_samples:
        if offset == 0:
            typer.echo(f"Sample matches ({total} total, showing up to {limit}):")
        else:
            typer.echo(f"Sample matches ({total} total, offset {offset}, showing {len(page)}):")
        for entry in page:
            typer.echo(f"  [{entry.kind:9s}] {entry.id}")
    if preview_id is not None:
        _execute_preview(preview_id, out=out, play=play, use_json=False)


@app.command()
def catalog(
    ctx: typer.Context,
    query: Annotated[str | None, typer.Argument(help="Filter by substring (name, tag, or preset).")] = None,
    full: Annotated[bool, typer.Option("--full", help="Show untruncated presets and full parameter details in text mode.")] = False,
    kind: Annotated[
        str | None,
        typer.Option("--kind", help="Filter by kind (all, instruments, effects, fx_chain_stage, standalone, mastering_preset)."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print full structured JSON catalog instead of text.")] = False,
) -> None:
    """List built-in instrument engines and FXChain stages with parameters and presets."""
    from vibewhl.core.catalog import effect_catalog, instrument_catalog

    use_json = _enable_json_if_requested(ctx, json_out)
    kind_norm = kind.strip().lower() if kind is not None else "all"
    if kind_norm not in _CATALOG_VALID_KINDS:
        raise CLIInvalidArgumentError(
            f"Invalid --kind '{kind}'.",
            hint="Choose one of the valid catalog kinds and retry.",
            valid_values=list(_CATALOG_VALID_KINDS),
        )

    include_instruments = kind_norm in ("all", "instrument", "instruments")
    include_effects = kind_norm in ("all", "effect", "effects", *_CATALOG_EFFECT_KINDS)

    instruments = instrument_catalog(query) if include_instruments else {}
    effects = effect_catalog(query) if include_effects else {}
    if kind_norm in _CATALOG_EFFECT_KINDS:
        effects = {k: v for k, v in effects.items() if v.get("kind") == kind_norm}

    if use_json:
        _emit_json({"instruments": instruments, "effects": effects})
        return

    if include_instruments:
        typer.echo(f"Instruments ({len(instruments)}):")
        for name, entry in instruments.items():
            presets = entry.get("presets") or []
            if full:
                preset_txt = f" | presets ({len(presets)}): {', '.join(presets)}" if presets else ""
                typer.echo(f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}")
                params = entry.get("parameters") or []
                if params:
                    typer.echo(f"    parameters: {', '.join(_format_param(p) for p in params)}")
                render_params = entry.get("render_parameters") or []
                if render_params:
                    typer.echo(f"    render_parameters: {', '.join(_format_param(p) for p in render_params)}")
            else:
                preset_txt = (
                    f" | presets: {', '.join(presets[:12])}" + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
                    if presets
                    else ""
                )
                typer.echo(f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}")

    if include_effects:
        typer.echo(f"Effects ({len(effects)}):")
        for name, entry in effects.items():
            if full:
                presets = entry.get("presets") or []
                preset_txt = f" | presets ({len(presets)}): {', '.join(presets)}" if presets else ""
                typer.echo(f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{preset_txt}")
                params = entry.get("parameters") or []
                if params:
                    typer.echo(f"    parameters: {', '.join(_format_param(p) for p in params)}")
            else:
                req = [p["name"] for p in entry.get("parameters", []) if p.get("required")]
                req_txt = f" | required: {', '.join(req)}" if req else ""
                typer.echo(f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{req_txt}")


@app.command()
def analyze(
    ctx: typer.Context,
    wav_path: Annotated[Path, typer.Argument(help="Path to a WAV file to analyze.")],
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report instead of summary text.")] = False,
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Optional path to write report.json.")] = None,
    curve_mode: Annotated[
        str,
        typer.Option(
            "--curve-mode",
            help="Loudness curve serialization profile: full, downsampled, or none.",
        ),
    ] = "full",
    compare: Annotated[
        Path | None,
        typer.Option(
            "--compare",
            help="Baseline WAV file or JSON report to diff against.",
        ),
    ] = None,
) -> None:
    """Run deterministic AudioAnalyzer metering on a WAV file."""
    from vibewhl.core.analysis import (
        _validate_curve_options,
        analyze_audio,
        compare_reports,
    )

    use_json = _enable_json_if_requested(ctx, json_out)
    try:
        _validate_curve_options(curve_mode)
    except ValueError as exc:
        raise CLIInvalidArgumentError(
            str(exc),
            hint="Use --curve-mode with one of: full, downsampled, none.",
            valid_values=["full", "downsampled", "none"],
        ) from exc

    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    if compare is not None and not compare.exists():
        raise FileNotFoundError(f"Baseline file not found: {compare}")
    report = analyze_audio(wav_path)

    if compare is not None:
        if compare.suffix.lower() == ".json":
            try:
                baseline_data = json.loads(compare.read_text(encoding="utf-8"))
                diff = compare_reports(baseline_data, report)
            except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
                raise RuntimeError(f"Failed to load baseline report {compare}: {exc}") from exc
        else:
            baseline_report = analyze_audio(compare)
            diff = compare_reports(baseline_report, report)

        diff_json = diff.to_json()
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(diff_json + "\n", encoding="utf-8")
        typer.echo(diff_json if use_json else diff.summary_text())
        return

    report_json = report.to_json(curve_mode=curve_mode)  # type: ignore[arg-type]
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report_json + "\n", encoding="utf-8")
    typer.echo(report_json if use_json else report.summary_text())


def _load_session_from_script(script_path: Path) -> Any:
    """Load a vibewhl.Session from a Python script defining `session` or `build_session()`."""
    import importlib.util

    from vibewhl.core.session import Session

    spec = importlib.util.spec_from_file_location("_vibewhl_user_session", script_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load Python module from: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for attr in ("session", "build_session", "create_session"):
        obj = getattr(module, attr, None)
        if isinstance(obj, Session):
            return obj
        if callable(obj):
            result = obj()
            if isinstance(result, Session):
                return result
    raise ValueError(
        f"Script '{script_path}' must define a `session` Session instance or a "
        "`build_session()` / `create_session()` function returning a Session."
    )


def _serialize_interchange_report(report: Any) -> dict[str, Any]:
    """Serialize an InterchangeReport model including its computed is_lossless property."""
    data: dict[str, Any] = report.model_dump()
    data["is_lossless"] = report.is_lossless
    return data


@app.command("export-dawproject")
def export_dawproject_cmd(
    ctx: typer.Context,
    source: Annotated[
        Path,
        typer.Argument(
            help="Path to a Python script defining `session` or `build_session()`, or an existing .dawproject archive."
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(help="Destination .dawproject file path."),
    ],
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
) -> None:
    """Export a vibewhl Session to a .dawproject v1.0 archive."""
    from vibewhl.core.dawproject import export_dawproject, import_dawproject

    use_json = _enable_json_if_requested(ctx, json_out)
    if not source.exists():
        raise FileNotFoundError(f"Source file not found: {source}")

    if source.suffix.lower() == ".dawproject":
        session, _ = import_dawproject(source)
    else:
        session = _load_session_from_script(source)
    report = export_dawproject(session, output)

    if use_json:
        _emit_json(
            {
                "source": str(source),
                "output": str(output),
                "report": _serialize_interchange_report(report),
            }
        )
        return

    typer.echo(f"Exported: {output}")
    typer.echo(report.summary())


@app.command("import-dawproject")
def import_dawproject_cmd(
    ctx: typer.Context,
    archive: Annotated[
        Path,
        typer.Argument(help="Path to a .dawproject archive to import."),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Optional path to write the imported Session inspection JSON.",
        ),
    ] = None,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
) -> None:
    """Import a .dawproject v1.0 archive into a vibewhl Session and print compatibility summary."""
    from vibewhl.core.dawproject import import_dawproject

    use_json = _enable_json_if_requested(ctx, json_out)
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    session, report = import_dawproject(archive)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(session.inspect(), indent=2) + "\n", encoding="utf-8"
        )
        if not use_json:
            typer.echo(f"Wrote session inspection: {output}")

    if use_json:
        _emit_json(
            {
                "archive": str(archive),
                "output": str(output) if output is not None else None,
                "title": session.title,
                "bpm": session.bpm,
                "bars": session.bars,
                "track_count": len(session.tracks),
                "bus_count": len(session.buses),
                "report": _serialize_interchange_report(report),
            }
        )
        return

    typer.echo(
        f"Imported '{session.title}': {len(session.tracks)} tracks, "
        f"{len(session.buses)} buses, {session.bpm:g} BPM, {session.bars:g} bars"
    )
    typer.echo(report.summary())
