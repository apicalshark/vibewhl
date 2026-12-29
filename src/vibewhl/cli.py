"""Command-line interface for vibewhl (`doctor`, `init`, `render`, `preview`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import os
import platform
import re
import runpy
import shutil
import sys
import tempfile
import traceback
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
from enum import IntEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Annotated, Any, BinaryIO, Literal, Self, TextIO, cast

import typer
from typer.core import TyperGroup

from vibewhl.cli_common import (
    CompactOption,
    JsonOutOption,
)

try:
    from typer._click import exceptions as _click_exceptions
except ImportError:  # pragma: no cover - fallback for Typer < 0.29 backed by click
    import click as _click_exceptions  # type: ignore[no-redef]

_BadParameter = _click_exceptions.BadParameter
_ClickException = _click_exceptions.ClickException
_NoSuchOption = _click_exceptions.NoSuchOption
_UsageError = _click_exceptions.UsageError

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer

from vibewhl.assembly.catalog import CATALOG_EFFECT_KINDS, get_catalog_registry
from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    STUDIO_STARTER_PACK,
    AssetPlanItem,
    ProgressEvent,
    ensure_ir,
    ensure_preset_pack,
    ensure_sfz_bank,
    ensure_soundfont,
    ensure_studio_pack,
    get_assets_dir,
    list_preset_pack_files,
    list_soundbanks,
    plan_assets,
    summarize_asset_plan,
)
from vibewhl.core.errors import (
    AssetNotFoundError,
    DSPExecutionError,
    MissingDependencyError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlError,
)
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
    "CLIScriptError",
    "app",
]


class CLIExitCode(IntEnum):
    """Semantic process exit codes for the vibewhl CLI."""

    OK = 0
    RUNTIME_ERROR = 1
    INVALID_ARGUMENT = 2
    FILE_NOT_FOUND = 3
    CORRUPT_AUDIO = 4


@dataclass
class CLIError:
    """Structured machine-readable error envelope emitted by the vibewhl CLI."""

    error_code: str
    category: Literal[
        "invalid_argument",
        "validation",
        "file_not_found",
        "file_exists",
        "corrupt_audio",
        "io_error",
        "runtime_error",
    ]
    message: str
    hint: str = ""
    valid_values: list[str] | None = None
    exception_type: str | None = None
    file: str | None = None
    line: int | None = None
    location: str | None = None
    issues: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary for this error envelope."""
        data: dict[str, Any] = {"ok": False, **asdict(self)}
        if data.get("issues") is None:
            data.pop("issues", None)
        if data.get("location") is None:
            data.pop("location", None)
        return data

    def to_json(self) -> str:
        """Serialize the error envelope to a compact JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)

    def to_plain_text(self) -> str:
        """Format the error as a concise single-line summary for stderr."""
        parts = [f"Error [{self.error_code}]: {self.message}"]
        if self.file:
            loc = f"{self.file}:{self.line}" if self.line is not None else self.file
            parts.append(f"Location: {loc}")
        elif self.location:
            parts.append(f"Location: {self.location}")
        if self.valid_values and "Available:" not in self.message:
            parts.append(f"Valid values: {', '.join(self.valid_values)}")
        if self.hint:
            parts.append(f"Hint: {self.hint}")
        return " | ".join(parts)


class CLIInvalidArgumentError(ParameterValidationError):
    """CLI-level invalid argument error carrying structured hint and valid values."""

    def __init__(
        self,
        message: str,
        *,
        hint: str = "",
        valid_values: list[str] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="invalid_argument",
            hint=hint or None,
        )
        self.valid_values: list[str] | None = (
            list(valid_values) if valid_values is not None else None
        )


class CLIScriptError(Exception):
    """Wraps an exception raised while executing a user song script in ``render``."""

    def __init__(
        self,
        original: BaseException,
        *,
        script_path: Path,
        file: str | None = None,
        line: int | None = None,
    ) -> None:
        super().__init__(str(original) or original.__class__.__name__)
        self.original = original
        self.script_path = script_path
        self.file = file
        self.line = line


@dataclass
class _CLIState:
    json_out: bool = False
    debug: bool = False
    compact: bool = False


_CAUGHT_CLI_EXCEPTIONS: tuple[type[BaseException], ...] = (
    VibewhlError,
    FileNotFoundError,
    zipfile.BadZipFile,
    ValueError,
    TypeError,
    KeyError,
    OSError,
    RuntimeError,
    CLIScriptError,
)


def _is_libsndfile_error(exc: BaseException) -> bool:
    sf_mod = sys.modules.get("soundfile")
    return bool(
        sf_mod is not None and isinstance(exc, getattr(sf_mod, "LibsndfileError", ()))
    )


def _is_httpx_error(exc: BaseException) -> bool:
    httpx_mod = sys.modules.get("httpx")
    return bool(
        httpx_mod is not None and isinstance(exc, getattr(httpx_mod, "HTTPError", ()))
    )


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


def _enable_json_if_requested(
    ctx: typer.Context | None, local_json: bool, *, compact: bool = False
) -> bool:
    state = _get_cli_state(ctx)
    if local_json:
        state.json_out = True
    if compact:
        state.compact = True
        _set_compact_json(True)
    return state.json_out


def _extract_script_location(
    exc: BaseException,
    script_path: Path,
) -> tuple[str | None, int | None]:
    """Extract the most relevant (file, line) for an exception raised by a user script."""
    if isinstance(exc, SyntaxError):
        err_file = exc.filename or str(script_path)
        return err_file, exc.lineno

    tb = exc.__traceback__
    if tb is None:
        return str(script_path), None

    frames = traceback.extract_tb(tb)
    if not frames:
        return str(script_path), None

    script_resolved = str(script_path.resolve())
    for frame in reversed(frames):
        try:
            frame_resolved = str(Path(frame.filename).resolve())
        except OSError:
            frame_resolved = frame.filename
        if frame_resolved == script_resolved:
            return frame.filename, frame.lineno

    last = frames[-1]
    return last.filename, last.lineno


def _map_script_error_to_cli_error(exc: CLIScriptError) -> tuple[CLIError, CLIExitCode]:
    """Translate a wrapped user-script exception into a structured CLIError."""
    orig = exc.original
    exc_type = orig.__class__.__name__
    err_file = exc.file or str(exc.script_path)
    err_line = exc.line
    loc_suffix = f" at line {err_line}" if err_line is not None else ""

    if isinstance(orig, SyntaxError):
        detail = _single_line(orig.msg or str(orig) or "invalid syntax")
        return (
            CLIError(
                error_code="SCRIPT_SYNTAX_ERROR",
                category="runtime_error",
                message=f"SyntaxError: {detail}",
                hint=f"Fix the Python syntax error in {err_file}{loc_suffix}.",
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(orig, NameError):
        detail = _single_line(str(orig) or "undefined name")
        return (
            CLIError(
                error_code="SCRIPT_ERROR",
                category="runtime_error",
                message=f"NameError: {detail}",
                hint=(
                    f"Check for undefined symbols or missing imports in {err_file}{loc_suffix}."
                ),
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(orig, ImportError):
        detail = _single_line(str(orig) or "import failed")
        return (
            CLIError(
                error_code="SCRIPT_ERROR",
                category="runtime_error",
                message=f"{exc_type}: {detail}",
                hint=(
                    f"Verify the imported module or symbol in {err_file}{loc_suffix} is installed and spelled correctly."
                ),
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(orig, VibewhlError):
        base_err, exit_code = _map_exception_to_cli_error(orig)
        return (
            replace(
                base_err,
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            exit_code,
        )

    if isinstance(orig, TypeError):
        detail = _single_line(str(orig) or "type error")
        return (
            CLIError(
                error_code="SCRIPT_ERROR",
                category="runtime_error",
                message=f"TypeError: {detail}",
                hint=(
                    f"Check function arguments and types in {err_file}{loc_suffix} "
                    "(run 'vibewhl catalog' to inspect instrument and effect signatures)."
                ),
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(orig, AttributeError):
        detail = _single_line(str(orig) or "attribute error")
        return (
            CLIError(
                error_code="SCRIPT_ERROR",
                category="runtime_error",
                message=f"AttributeError: {detail}",
                hint=f"Check object attribute and method names in {err_file}{loc_suffix}.",
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            CLIExitCode.RUNTIME_ERROR,
        )

    if isinstance(
        orig,
        (VibewhlError, FileNotFoundError, ValueError, KeyError, OSError, RuntimeError),
    ):
        base_err, exit_code = _map_exception_to_cli_error(orig)
        return (
            replace(
                base_err,
                exception_type=exc_type,
                file=err_file,
                line=err_line,
            ),
            exit_code,
        )

    detail = _single_line(str(orig) or exc_type)
    return (
        CLIError(
            error_code="SCRIPT_ERROR",
            category="runtime_error",
            message=f"{exc_type}: {detail}",
            hint=(
                f"Inspect {err_file}{loc_suffix}, or re-run with --debug or "
                "VIBEWHL_DEBUG=1 for a full Python traceback."
            ),
            exception_type=exc_type,
            file=err_file,
            line=err_line,
        ),
        CLIExitCode.RUNTIME_ERROR,
    )


def _map_exception_to_cli_error(exc: Exception) -> tuple[CLIError, CLIExitCode]:
    """Translate a caught domain or I/O exception into a CLIError and semantic exit code."""
    if isinstance(exc, CLIScriptError):
        return _map_script_error_to_cli_error(exc)

    from vibewhl.core.errors import (
        AssetNotFoundError,
        CorruptAudioError,
        DSPExecutionError,
        MissingDependencyError,
        SessionValidationError,
    )

    if isinstance(exc, VibewhlError):
        msg = _single_line(exc.message or str(exc)) or exc.__class__.__name__
        err_code = (exc.code or "INVALID_ARGUMENT").upper()
        issues_payload: list[dict[str, Any]] | None = None
        err_file: str | None = None
        err_location: str | None = exc.location if exc.location else None
        category: Literal[
            "invalid_argument",
            "validation",
            "file_not_found",
            "file_exists",
            "corrupt_audio",
            "io_error",
            "runtime_error",
        ]
        if isinstance(exc, AssetNotFoundError):
            err_code = "FILE_NOT_FOUND"
            category = "file_not_found"
            exit_code = CLIExitCode.FILE_NOT_FOUND
            if getattr(exc, "path", None):
                err_file = str(exc.path)
        elif isinstance(exc, CorruptAudioError):
            err_code = "CORRUPT_AUDIO"
            category = "corrupt_audio"
            exit_code = CLIExitCode.CORRUPT_AUDIO
            if getattr(exc, "path", None):
                err_file = str(exc.path)
        elif isinstance(exc, DSPExecutionError):
            err_code = (exc.code or "DSP_EXECUTION_ERROR").upper()
            category = "runtime_error"
            exit_code = CLIExitCode.RUNTIME_ERROR
        elif isinstance(exc, MissingDependencyError):
            issues_payload = exc.to_dict().get("issues") or None
            err_code = "MISSING_DEPENDENCY"
            category = "runtime_error"
            exit_code = CLIExitCode.RUNTIME_ERROR
        elif isinstance(exc, SessionValidationError):
            issues_payload = exc.to_dict().get("issues") or None
            if not exc.code or exc.code == "session_validation_failed":
                err_code = "VALIDATION_ERROR"
            else:
                err_code = exc.code.upper()
            category = "validation"
            exit_code = CLIExitCode.INVALID_ARGUMENT
        elif isinstance(exc, RuntimeError) and not isinstance(exc, ValueError):
            category = "runtime_error"
            exit_code = CLIExitCode.RUNTIME_ERROR
        else:
            category = "invalid_argument"
            exit_code = CLIExitCode.INVALID_ARGUMENT
        valid_vals = getattr(exc, "valid_values", None) or _extract_available_values(
            msg
        )
        hint = exc.hint
        if not hint:
            if isinstance(exc, AssetNotFoundError):
                hint = "Verify the file path exists and is readable."
            else:
                msg_lower = msg.lower()
                if "soundfont" in msg_lower or "sfz" in msg_lower:
                    hint = "Run 'vibewhl banks' to list available SoundFont and SFZ bank names."
                elif "genre" in msg_lower:
                    hint = "Run 'vibewhl genres' to list available genre palettes."
                elif valid_vals:
                    hint = "Choose one of the valid values and retry."
                else:
                    hint = "Check command arguments and retry."
        return (
            CLIError(
                error_code=err_code,
                category=category,
                message=msg,
                hint=hint,
                valid_values=valid_vals,
                file=err_file,
                location=err_location,
                issues=issues_payload,
            ),
            exit_code,
        )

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
                hint=exc.hint
                or "Check command arguments and retry with a valid value.",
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

    if isinstance(exc, TypeError):
        msg = _single_line(str(exc)) or "Invalid argument type."
        return (
            CLIError(
                error_code="INVALID_ARGUMENT",
                category="invalid_argument",
                message=msg,
                hint="Check command argument types and retry.",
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

    @staticmethod
    def _emit_error(cli_error: CLIError, *, json_mode: bool) -> None:
        if json_mode:
            typer.echo(cli_error.to_json())
        else:
            typer.echo(cli_error.to_plain_text(), err=True)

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
        prev_compact = _COMPACT_JSON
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
            self._emit_error(cli_error, json_mode=True)
            if standalone_mode:
                sys.exit(int(exit_code))
            return int(exit_code)
        finally:
            self._json_requested = prev_json_requested
            _set_compact_json(prev_compact)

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
            self._emit_error(cli_error, json_mode=True)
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
            self._emit_error(cli_error, json_mode=True)
            raise typer.Exit(code=int(exit_code)) from None
        except Exception as exc:
            state = ctx.obj if isinstance(ctx.obj, _CLIState) else _CLIState()
            if not _is_cli_handled_exception(exc):
                if (state.json_out or self._json_requested) and not (
                    state.debug or _env_debug_enabled()
                ):
                    fallback_error = CLIError(
                        error_code="INTERNAL_ERROR",
                        category="runtime_error",
                        message=f"{type(exc).__name__}: {exc}",
                        hint="Re-run with --debug or VIBEWHL_DEBUG=1 for a full traceback.",
                    )
                    self._emit_error(fallback_error, json_mode=True)
                    raise typer.Exit(code=int(CLIExitCode.RUNTIME_ERROR)) from None
                raise
            if state.debug or _env_debug_enabled():
                if isinstance(exc, CLIScriptError):
                    raise exc.original
                raise
            cli_error, exit_code = _map_exception_to_cli_error(exc)
            self._emit_error(
                cli_error, json_mode=bool(state.json_out or self._json_requested)
            )
            raise typer.Exit(code=int(exit_code)) from None


app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
    cls=VibewhlGroup,
    pretty_exceptions_enable=False,
)

_CATALOG_EFFECT_KINDS = CATALOG_EFFECT_KINDS

_COMPACT_JSON: bool = False


def _set_compact_json(enabled: bool) -> None:
    global _COMPACT_JSON
    _COMPACT_JSON = bool(enabled)


def _is_compact(ctx: typer.Context | None = None) -> bool:
    if ctx is not None and isinstance(ctx.obj, _CLIState):
        return bool(ctx.obj.compact or _COMPACT_JSON)
    return _COMPACT_JSON


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeValidationError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


@contextlib.contextmanager
def _suppress_native_stderr(enabled: bool) -> Any:
    """Suppress C-level stderr (e.g. libmpg123 warnings) while decoding in --json mode."""
    if not enabled:
        yield
        return
    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        with contextlib.suppress(OSError, ValueError):
            sys.stderr.flush()
        saved_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
    except OSError:
        if saved_fd is not None:
            os.close(saved_fd)
            saved_fd = None
        if devnull_fd is not None:
            os.close(devnull_fd)
            devnull_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            finally:
                os.close(saved_fd)
        if devnull_fd is not None:
            os.close(devnull_fd)


def _emit_json(payload: Any, *, compact: bool | None = None) -> None:
    if isinstance(payload, dict) and "ok" not in payload:
        payload = {"ok": True, **payload}
    use_compact = _COMPACT_JSON if compact is None else compact
    if use_compact:
        typer.echo(
            json.dumps(
                payload,
                separators=(",", ":"),
                default=_json_default,
                allow_nan=False,
            )
        )
    else:
        typer.echo(
            json.dumps(payload, indent=2, default=_json_default, allow_nan=False)
        )


def _format_param(param: dict[str, Any]) -> str:
    name = str(param.get("name", "?"))
    ann = param.get("annotation")
    sig = f"{name}: {ann}" if ann else name
    if param.get("required"):
        sig += " (required)"
    else:
        sig += f" = {param.get('default')!r}"
    meta_bits: list[str] = []
    unit = param.get("unit")
    if isinstance(unit, str) and unit and unit != "none":
        meta_bits.append(f"unit={unit}")
    scale = param.get("scale")
    if isinstance(scale, str) and scale:
        meta_bits.append(f"scale={scale}")
    if meta_bits:
        sig += f" ({', '.join(meta_bits)})"
    choices = param.get("choices")
    if choices:
        preview = ", ".join(str(c) for c in choices[:8])
        if len(choices) > 8:
            preview += f", +{len(choices) - 8} more"
        sig += f" [choices: {preview}]"
    desc = param.get("description")
    if isinstance(desc, str) and desc.strip():
        sig += f" — {desc.strip()}"
    return sig


def _save_default_preview(buf: AudioBuffer, sound_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sound_id).strip("_") or "preview"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"vibewhl-preview-{safe}-",
            suffix=".wav",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            buf.save_wav_file(cast(BinaryIO, fh), name=tmp_path.name)
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _run_preview(
    sound_id: str,
    *,
    out: Path | None = None,
    play: bool = False,
    duration: float | None = None,
    note: str = "C4",
) -> tuple[dict[str, Any], str]:
    """Render and optionally play/save a sound preview, returning (json_payload, plain_text)."""
    from vibewhl.cli_preview import render_preview

    result = render_preview(sound_id, duration=duration, note=note)
    buf = result.buffer
    info = (
        f"Preview [{result.kind}] '{result.sound_id}' "
        f"({buf.duration_seconds:.2f}s, {buf.sample_rate} Hz, peak {buf.peak_dbfs():.1f} dBFS)"
    )
    if result.hint:
        info = f"{info} ({result.hint})"

    saved_path: Path | None = None
    if out is not None:
        from vibewhl.core.export import export_buffer

        saved_path = export_buffer(buf, out).path

    if play:
        from vibewhl.core.playback import play_audio

        playback_wav = (
            saved_path
            if saved_path is not None and saved_path.suffix.lower() == ".wav"
            else None
        )
        try:
            pb_res = play_audio(buf, wav_path=playback_wav)
        except KeyboardInterrupt:
            return (
                {
                    "sound_id": result.sound_id,
                    "kind": result.kind,
                    "duration_seconds": buf.duration_seconds,
                    "sample_rate": buf.sample_rate,
                    "peak_dbfs": buf.peak_dbfs(),
                    "played": False,
                    "interrupted": True,
                    "path": str(saved_path) if saved_path is not None else None,
                },
                f"{info}\nPlayback interrupted.",
            )

        if pb_res.interrupted:
            return (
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
                },
                f"{info}\nPlayback interrupted ({pb_res.backend}).",
            )

        if pb_res.played:
            msg = f"{info} — played via {pb_res.backend}"
            if saved_path is not None:
                msg += f" (saved: {saved_path})"
            return (
                {
                    "sound_id": result.sound_id,
                    "kind": result.kind,
                    "duration_seconds": buf.duration_seconds,
                    "sample_rate": buf.sample_rate,
                    "peak_dbfs": buf.peak_dbfs(),
                    "played": True,
                    "backend": pb_res.backend,
                    "path": str(saved_path) if saved_path is not None else None,
                },
                msg,
            )

        fallback_path = (
            saved_path
            if saved_path is not None
            else _save_default_preview(buf, result.sound_id)
        )
        reason = pb_res.error or "no local audio playback backend available"
        return (
            {
                "sound_id": result.sound_id,
                "kind": result.kind,
                "duration_seconds": buf.duration_seconds,
                "sample_rate": buf.sample_rate,
                "peak_dbfs": buf.peak_dbfs(),
                "played": False,
                "error": reason,
                "path": str(fallback_path),
            },
            f"{info}\nPlayback unavailable ({reason}); wrote WAV preview to: {fallback_path}",
        )

    target = (
        saved_path
        if saved_path is not None
        else _save_default_preview(buf, result.sound_id)
    )
    return (
        {
            "sound_id": result.sound_id,
            "kind": result.kind,
            "duration_seconds": buf.duration_seconds,
            "sample_rate": buf.sample_rate,
            "peak_dbfs": buf.peak_dbfs(),
            "played": False,
            "path": str(target),
        },
        f"{info}\nSaved WAV preview: {target}",
    )


def _execute_preview(
    sound_id: str,
    *,
    out: Path | None = None,
    play: bool = False,
    duration: float | None = None,
    note: str = "C4",
    use_json: bool = False,
) -> None:
    payload, text = _run_preview(
        sound_id, out=out, play=play, duration=duration, note=note
    )
    if use_json:
        _emit_json(payload)
    else:
        typer.echo(text)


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
    compact: Annotated[
        bool,
        typer.Option(
            "--compact",
            help="Emit single-line compact JSON without indentation.",
        ),
    ] = False,
) -> None:
    """Headless pure-Python agentic DAW and procedural SFX engine."""
    _set_compact_json(compact)
    ctx.obj = _CLIState(json_out=json_out, debug=debug, compact=compact)


@dataclass(frozen=True)
class DoctorCheck:
    """Structured result for a single `vibewhl doctor` health check."""

    name: str
    required: bool
    status: Literal["ok", "info", "warn", "fail"]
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
        proc.set_dsp_string(
            'import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _; '
        )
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
        sf_status = (
            f"installed ({sf_path.stat().st_size / 1e6:.1f} MB)"
            if sf_installed
            else "not downloaded"
        )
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
            detail=f"FFmpeg: found at {ffmpeg_path} (optional; .m4a export: ready)",
        )
    return DoctorCheck(
        name="ffmpeg",
        required=False,
        status="info",
        detail="FFmpeg: missing on PATH (optional; .m4a export: unavailable)",
        hint="Optional: add 'ffmpeg' to PATH only if you need opt-in .m4a export or SFZ allow_ffmpeg=True.",
    )


def _check_fluidsynth() -> DoctorCheck:
    try:
        from vibewhl.instruments import soundfont as soundfont_mod

        if soundfont_mod._HAS_FLUIDSYNTH:
            return DoctorCheck(
                name="libfluidsynth",
                required=False,
                status="ok",
                detail="optional accelerator available (opt-in backend='fluidsynth' ready; default remains vendored py-meltysynth)",
            )
        return DoctorCheck(
            name="libfluidsynth",
            required=False,
            status="info",
            detail="optional accelerator not installed (default vendored py-meltysynth active)",
            hint="Optional: install '--extra fluidsynth' with a host libfluidsynth only if you need opt-in backend='fluidsynth'.",
        )
    except Exception as exc:  # noqa: BLE001
        return DoctorCheck(
            name="libfluidsynth",
            required=False,
            status="info",
            detail=f"optional accelerator unavailable ({exc}; default vendored py-meltysynth active)",
            hint="Optional: install '--extra fluidsynth' with a host libfluidsynth only if you need opt-in backend='fluidsynth'.",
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
            size_parts = [
                f"expected download {_format_bytes(item.expected_download_bytes)}"
            ]
            if item.expected_unpacked_bytes is not None:
                size_parts.append(
                    f"unpacked {_format_bytes(item.expected_unpacked_bytes)}"
                )
            size_txt = ", ".join(size_parts)
        else:
            size_txt = f">= {_format_bytes(item.min_bytes)} (min_bytes lower bound)"

        sha_txt = "sha256: pinned" if item.sha256_pinned else "sha256: unpinned"
        typer.echo(f"  - {item.key} [{status}] ({size_txt}; {sha_txt})")
        typer.echo(f"    dest: {item.destination}")
        typer.echo(f"    url:  {item.url}")

    summary = summarize_asset_plan(
        items, assets_dir=assets_dir, dry_run=True, genre=genre
    )
    est_dl = int(cast(int, summary["total_estimated_download_bytes"]))
    prefix = ">= " if summary["has_lower_bound_estimates"] else ""
    bound_note = (
        " (includes min_bytes lower bounds)"
        if summary["has_lower_bound_estimates"]
        else ""
    )
    typer.echo(
        f"Total estimated download: {prefix}{_format_bytes(est_dl)}{bound_note} "
        f"({summary['download_count']} to download, {summary['cached_count']} cached)"
    )


@app.command()
def doctor(
    ctx: typer.Context = None,  # type: ignore[assignment]
    json_out: Annotated[
        bool, typer.Option("--json", help="Print structured JSON health report.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, soundbanks, and optional accelerator health."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    checks = _run_doctor_checks()
    has_required_failure = any(
        check.required and check.status == "fail" for check in checks
    )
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
    directory: Annotated[
        Path, typer.Argument(help="Directory to create the starter Session in.")
    ] = Path(),
    template: Annotated[
        str,
        typer.Option(
            "-t",
            "--template",
            help="Starter or genre template (use --list-templates to see all).",
        ),
    ] = "house",
    from_source: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help="Import source (.mid/.midi, .dawproject, or audio stem directory) to scaffold from.",
        ),
    ] = None,
    list_templates_flag: Annotated[
        bool,
        typer.Option(
            "--list-templates",
            help="List all available offline starter and genre templates.",
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option("-f", "--force", help="Overwrite existing files if present.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned scaffolded files without writing to disk.",
        ),
    ] = False,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print structured JSON output.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Scaffold an offline starter Session script or import from MIDI/DAWproject/stems."""
    from vibewhl.cli_templates import (
        list_templates,
        scaffold_from_source,
        scaffold_session,
    )

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if list_templates_flag:
        entries = list_templates()
        if use_json:
            _emit_json({"templates": entries})
            return
        typer.echo("Available templates:")
        for entry in entries:
            meter_txt = entry.get("meter", "4/4")
            tuning_txt = entry.get("tuning", "12-TET")
            typer.echo(
                f"  {entry['name']:<20} [{entry['category']}] "
                f"{entry['bpm']:g} BPM | {meter_txt} | {tuning_txt} - {entry['description']}"
            )
        return

    if dry_run:
        planned_script = directory / "song.py"
        if planned_script.exists() and not force:
            raise FileExistsError(
                f"Target script already exists: {planned_script}. Pass --force to overwrite."
            )
        if from_source is not None and not from_source.exists():
            raise AssetNotFoundError(
                f"Import source not found: {from_source}", path=str(from_source)
            )
        dry_info: dict[str, Any] = {
            "dry_run": True,
            "script_path": str(planned_script),
            "template": None if from_source is not None else template,
            "from_source": str(from_source) if from_source is not None else None,
            "would_overwrite": planned_script.exists(),
        }
        if use_json:
            _emit_json(dry_info)
            return
        typer.echo(f"[dry-run] Would scaffold Session script: {planned_script}")
        return

    if from_source is not None:
        info = scaffold_from_source(
            from_source, directory, force=force, filename="song.py"
        )
        if use_json:
            _emit_json(info)
            return
        typer.echo(
            f"Scaffolded Session from {info['source_kind']} ({from_source}): {info['script_path']}"
        )
        for asset in info["assets"]:
            typer.echo(f"  Asset: {asset}")
        for warn in info["warnings"]:
            typer.echo(f"  Warning: {warn}")
        typer.echo(f"Next step: vibewhl render {info['script_path']}")
        return

    script_path = scaffold_session(
        directory, template=template, force=force, filename="song.py"
    )
    if use_json:
        _emit_json({"template": template, "script_path": str(script_path)})
        return
    typer.echo(f"Created starter Session ({template}): {script_path}")
    typer.echo(f"Next step: vibewhl render {script_path}")


class _DryRunComplete(Exception):
    """Internal control-flow sentinel raised after Session.render(dry_run=True) completes."""


def _parse_bars_option(raw: str) -> tuple[float, float]:
    """Parse a ``--bars`` range string such as ``0:4``, ``1-4``, or ``0,4``."""
    text = raw.strip()
    parts = re.split(r"[:,\-]", text)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise CLIInvalidArgumentError(
            f"Invalid --bars range '{raw}'. Expected 'start:end' or 'start-end' (e.g. '0:4' or '1-4').",
            hint="Pass two non-negative numbers with end > start, e.g. --bars 0:4 or --bars 1-4.",
        )
    try:
        start = float(parts[0].strip())
        end = float(parts[1].strip())
    except ValueError as exc:
        raise CLIInvalidArgumentError(
            f"Invalid --bars range '{raw}': bar values must be numeric.",
            hint="Pass two non-negative numbers with end > start, e.g. --bars 0:4 or --bars 1-4.",
        ) from exc
    if start < 0.0:
        raise CLIInvalidArgumentError(
            f"Invalid --bars range '{raw}': start bar must be >= 0 (got {start}).",
            hint="Use a non-negative start bar, e.g. --bars 0:4.",
        )
    if end <= start:
        raise CLIInvalidArgumentError(
            f"Invalid --bars range '{raw}': end bar must be greater than start bar (got {start} to {end}).",
            hint="Ensure the end bar is greater than the start bar, e.g. --bars 0:4.",
        )
    return (start, end)


def _parse_tracks_option(raw: str) -> list[str]:
    """Parse a comma-separated ``--tracks`` option into a non-empty list of track names."""
    tracks = [item.strip() for item in raw.split(",") if item.strip()]
    if not tracks:
        raise CLIInvalidArgumentError(
            f"Invalid --tracks value '{raw}': expected at least one track name.",
            hint="Pass a comma-separated list of track names, e.g. --tracks drums,bass.",
        )
    return tracks


def _discover_session_from_namespace(ns: Mapping[str, Any]) -> Any | None:
    """Discover a Session from a script namespace via `session`, `build_session()`, `create_session()`, or values."""
    from vibewhl.assembly.session import Session

    for attr in ("session", "build_session", "create_session"):
        obj = ns.get(attr)
        if isinstance(obj, Session):
            return obj
        if callable(obj):
            result = obj()
            if isinstance(result, Session):
                return result
    return next((v for v in ns.values() if isinstance(v, Session)), None)


class _CLIRenderProgressReporter:
    """Streams RenderProgressEvent updates to stderr when neither --quiet nor --json is set."""

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream if stream is not None else sys.stderr

    def __call__(self, event: Any) -> None:
        stage = getattr(event, "stage", "render")
        completed = getattr(event, "completed", 0)
        total = getattr(event, "total", 0)
        message = getattr(event, "message", "")
        detail = getattr(event, "detail", None)
        suffix = f" ({detail})" if detail else ""
        if total > 0:
            self._stream.write(f"[{completed}/{total} {stage}] {message}{suffix}\n")
        else:
            self._stream.write(f"[{stage}] {message}{suffix}\n")
        self._stream.flush()


def _script_asset_resolver_ctx(
    script_resolved: Path,
    *,
    allow_external_paths: bool = False,
) -> contextlib.AbstractContextManager[Any]:
    """Return an asset resolver context for *script_resolved* if none is active."""
    from vibewhl.core._asset_resolver import (
        MANIFEST_FILENAME,
        asset_resolver_context,
        get_active_asset_resolver,
    )

    if get_active_asset_resolver() is not None:
        return contextlib.nullcontext()
    adjacent_manifest = script_resolved.parent / MANIFEST_FILENAME
    manifest_arg: Path | None = (
        adjacent_manifest if adjacent_manifest.is_file() else None
    )
    return asset_resolver_context(
        manifest_path=manifest_arg,
        base_dir=script_resolved.parent,
        allow_external_paths=allow_external_paths,
    )


def _run_user_script(
    script: Path,
    *,
    run_name: str = "__main__",
    capture_stdout: bool = False,
    debug: bool = False,
    allow_external_paths: bool = False,
) -> tuple[dict[str, Any], str]:
    """Execute a user Python script with managed sys.path, optional stdout capture, and error wrapping."""
    script_resolved = script.resolve()
    script_dir = str(script_resolved.parent)
    added_sys_path = script_dir not in sys.path
    if added_sys_path:
        sys.path.insert(0, script_dir)

    script_stdout_buf = io.StringIO()
    stdout_ctx: contextlib.AbstractContextManager[Any] = (
        contextlib.redirect_stdout(script_stdout_buf)
        if capture_stdout
        else contextlib.nullcontext()
    )
    ns: dict[str, Any] = {}
    try:
        with (
            _script_asset_resolver_ctx(
                script_resolved, allow_external_paths=allow_external_paths
            ),
            stdout_ctx,
        ):
            try:
                ns = runpy.run_path(str(script_resolved), run_name=run_name)
            except _DryRunComplete:
                ns = {}
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                if code != 0:
                    raise DSPExecutionError(
                        f"Script failed: exited with status {code}"
                    ) from None
                ns = {}
            except CLIInvalidArgumentError:
                raise
            except Exception as exc:
                if debug:
                    raise
                err_file, err_line = _extract_script_location(exc, script_resolved)
                raise CLIScriptError(
                    exc,
                    script_path=script_resolved,
                    file=err_file,
                    line=err_line,
                ) from exc
    finally:
        if added_sys_path and script_dir in sys.path:
            sys.path.remove(script_dir)

    return ns, script_stdout_buf.getvalue()


@app.command()
def render(
    ctx: typer.Context,
    scripts: Annotated[
        list[Path],
        typer.Argument(
            help="Path(s) to one or more Python Session scripts to execute and render."
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--out",
            help="Output directory or file path (.wav, .flac, .mp3, .ogg, .aiff, or .m4a).",
        ),
    ] = None,
    fmt: Annotated[
        str | None,
        typer.Option(
            "--format", help="Output format: wav, flac, mp3, ogg, aiff, or m4a."
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate session without rendering audio or writing output files.",
        ),
    ] = False,
    bars: Annotated[
        str | None,
        typer.Option("--bars", help="Bar range to render (e.g. '0:4' or '1-4')."),
    ] = None,
    section: Annotated[
        str | None,
        typer.Option("--section", help="Named section to render."),
    ] = None,
    sections: Annotated[
        str | None,
        typer.Option(
            "--sections",
            help="Comma-separated section names to batch-render into sections/<name>/.",
        ),
    ] = None,
    all_sections: Annotated[
        bool,
        typer.Option(
            "--all-sections",
            help="Batch-render all defined playlist sections into sections/<name>/.",
        ),
    ] = False,
    tail_mode: Annotated[
        str | None,
        typer.Option(
            "--tail-mode",
            help="Tail handling mode: cut, leave, or wrap.",
        ),
    ] = None,
    tracks: Annotated[
        str | None,
        typer.Option(
            "--tracks",
            help="Comma-separated track names to render (e.g. 'drums,bass').",
        ),
    ] = None,
    variants: Annotated[
        str | None,
        typer.Option(
            "--variants",
            help="Comma-separated persisted MixVariant names from session.mix_variants.",
        ),
    ] = None,
    render_matrix: Annotated[
        bool,
        typer.Option(
            "--render-matrix",
            help="Execute persisted region x variant cells from session.render_matrix.",
        ),
    ] = False,
    delivery_preset: Annotated[
        str | None,
        typer.Option(
            "--delivery-preset",
            help="Delivery loudness preset (e.g. 'spotify', 'youtube', 'club', 'ebu_r128').",
        ),
    ] = None,
    bypass_mastering: Annotated[
        bool | None,
        typer.Option(
            "--bypass-mastering/--no-bypass-mastering",
            help="Bypass mastering pipeline.",
        ),
    ] = None,
    master_look: Annotated[
        str | None,
        typer.Option("--master-look", help="Mastering look preset name."),
    ] = None,
    target_lufs: Annotated[
        float | None,
        typer.Option("--target-lufs", help="Target integrated loudness in LUFS."),
    ] = None,
    ceiling_dbtp: Annotated[
        float | None,
        typer.Option("--ceiling-dbtp", help="True-peak ceiling in dBTP."),
    ] = None,
    bus_stems: Annotated[
        bool | None,
        typer.Option("--bus-stems/--no-bus-stems", help="Export bus stems."),
    ] = None,
    report: Annotated[
        bool | None,
        typer.Option("--report/--no-report", help="Write report.json analysis report."),
    ] = None,
    stem_diagnostics: Annotated[
        bool | None,
        typer.Option(
            "--stem-diagnostics/--no-stem-diagnostics",
            help="Write stem_diagnostics.json.",
        ),
    ] = None,
    click_track: Annotated[
        bool | None,
        typer.Option(
            "--click-track/--no-click-track",
            help="Mix a beat-synced metronome click track into the rendered mix.",
        ),
    ] = None,
    click_gain_db: Annotated[
        float | None,
        typer.Option(
            "--click-gain-db",
            help="Gain in dB for the metronome click track (default: -12.0).",
        ),
    ] = None,
    count_in_bars: Annotated[
        int | None,
        typer.Option(
            "--count-in-bars",
            min=0,
            help="Number of count-in click bars to prepend before bar 0.",
        ),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress stage progress output on stderr."),
    ] = False,
    allow_external_paths: Annotated[
        bool,
        typer.Option(
            "--allow-external-paths",
            help="Allow asset manifest entries that resolve outside the script directory.",
        ),
    ] = False,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print structured JSON output.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Execute a vibewhl Session script and report rendered audio outputs."""
    from vibewhl.assembly.session import RenderBundle, Session, ValidationReport
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.export import _EXTENSION_TO_FORMAT, ExportFormat, export_buffer

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    state = _get_cli_state(ctx)
    debug_active = state.debug or _env_debug_enabled()

    if section is not None and bars is not None:
        raise CLIInvalidArgumentError(
            "Cannot combine --section and --bars.",
            hint="Pass either --section or --bars, not both.",
        )
    if sections is not None and all_sections:
        raise CLIInvalidArgumentError(
            "Cannot combine --sections and --all-sections.",
            hint="Pass either --sections or --all-sections, not both.",
        )
    if tail_mode is not None and tail_mode not in ("cut", "leave", "wrap"):
        raise CLIInvalidArgumentError(
            f"Unsupported --tail-mode '{tail_mode}'.",
            hint="Choose one of cut, leave, or wrap.",
            valid_values=["cut", "leave", "wrap"],
        )
    parsed_sections: bool | list[str] | None = None
    if all_sections:
        parsed_sections = True
    elif sections is not None:
        parsed_sections = [s.strip() for s in sections.split(",") if s.strip()]
        if not parsed_sections:
            raise CLIInvalidArgumentError(
                "--sections must contain at least one section name.",
                hint="Pass comma-separated section names, e.g. --sections intro,chorus.",
            )

    valid_formats = [f.value for f in ExportFormat]
    explicit_fmt: ExportFormat | None = None
    if fmt is not None:
        try:
            explicit_fmt = ExportFormat.parse(fmt)
        except (ValueError, TypeError) as exc:
            raise CLIInvalidArgumentError(
                f"Unsupported format '{fmt}'.",
                hint="Choose one of the supported output formats and retry.",
                valid_values=valid_formats,
            ) from exc

    parsed_bars: tuple[float, float] | None = (
        _parse_bars_option(bars) if bars is not None else None
    )
    parsed_tracks: list[str] | None = (
        _parse_tracks_option(tracks) if tracks is not None else None
    )

    if len(scripts) > 1:
        from vibewhl.assembly.render_queue import RenderJob, RenderQueue

        jobs: list[RenderJob] = []
        for idx, sc in enumerate(scripts):
            if not sc.exists() or not sc.is_file():
                raise AssetNotFoundError(
                    f"Script not found: {sc}",
                    path=str(sc),
                )
            job_out: Path | None = None
            if out is not None:
                job_out = out / f"{idx:02d}_{sc.stem}"
            jobs.append(
                RenderJob(
                    script=sc,
                    out=job_out,
                    format=explicit_fmt.value if explicit_fmt is not None else "wav",
                    delivery_preset=delivery_preset,
                    master_look=master_look,
                    target_lufs=target_lufs,
                    ceiling_dbtp=ceiling_dbtp,
                    bypass_mastering=bypass_mastering,
                    bus_stems=bus_stems,
                    report=report,
                    stem_diagnostics=stem_diagnostics,
                    tail_mode=tail_mode,  # type: ignore[arg-type]
                    sections=(
                        True
                        if all_sections
                        else (
                            tuple(parsed_sections)
                            if isinstance(parsed_sections, list)
                            else None
                        )
                    ),
                    section=section,
                    bars=bars,
                    tracks=tuple(parsed_tracks) if parsed_tracks is not None else None,
                    click_track=click_track,
                    click_gain_db=click_gain_db,
                    count_in_bars=count_in_bars,
                    allow_external_paths=allow_external_paths,
                    dry_run=dry_run,
                )
            )
        summary = RenderQueue(jobs).run(max_workers=1, dry_run=dry_run)
        if use_json:
            _emit_json(summary.to_dict())
        else:
            typer.echo(
                f"Batch render complete: {summary.succeeded}/{summary.total} succeeded, {summary.failed} failed."
            )
            for res_item in summary.results:
                typer.echo(
                    f"  [{res_item.status}] {res_item.name}: {', '.join(res_item.outputs) or res_item.error or 'ok'}"
                )
        if not summary.ok:
            raise typer.Exit(code=int(CLIExitCode.RUNTIME_ERROR))
        return

    script = scripts[0]
    if not script.exists() or not script.is_file():
        raise AssetNotFoundError(f"Script not found: {script}", path=str(script))

    out_suffix = out.suffix.lower() if out is not None else ""
    out_is_file = out is not None and out_suffix in _EXTENSION_TO_FORMAT

    if out_is_file:
        assert out is not None
        ext_fmt = ExportFormat.from_path(out)
        if explicit_fmt is not None and explicit_fmt != ext_fmt:
            raise CLIInvalidArgumentError(
                f"Conflicting --format '{explicit_fmt.value}' and output file extension '{out_suffix}'.",
                hint="Match --format to the output file extension or omit --format.",
                valid_values=valid_formats,
            )
        norm_fmt = ext_fmt
    else:
        norm_fmt = explicit_fmt or ExportFormat.WAV

    is_partial = (
        parsed_bars is not None or parsed_tracks is not None or section is not None
    )

    if not dry_run and norm_fmt == ExportFormat.M4A and shutil.which("ffmpeg") is None:
        raise MissingDependencyError(
            "ffmpeg is required for .m4a export, but 'ffmpeg' was not found on PATH."
        )

    progress_cb: Any = (
        _CLIRenderProgressReporter() if (not quiet and not use_json) else None
    )

    def _apply_cli_overrides(render_kwargs: dict[str, Any]) -> dict[str, Any]:
        merged = dict(render_kwargs)
        if delivery_preset is not None:
            merged["delivery_preset"] = delivery_preset
        if bypass_mastering is not None:
            merged["bypass_mastering"] = bypass_mastering
        if master_look is not None:
            merged["master_look"] = master_look
            merged.pop("master_chain", None)
        if target_lufs is not None:
            merged["target_lufs"] = target_lufs
        if ceiling_dbtp is not None:
            merged["ceiling_dbtp"] = ceiling_dbtp
        if bus_stems is not None:
            merged["save_bus_stems"] = bus_stems
        if report is not None:
            merged["write_report"] = report
        if stem_diagnostics is not None:
            merged["write_stem_diagnostics"] = stem_diagnostics
        if click_track is not None:
            merged["click_track"] = click_track
        if click_gain_db is not None:
            merged["click_gain_db"] = click_gain_db
        if count_in_bars is not None:
            merged["count_in_bars"] = count_in_bars
        if tail_mode is not None:
            merged["tail_mode"] = tail_mode
        if parsed_sections is not None:
            merged["sections"] = parsed_sections
        if progress_cb is not None and "on_progress" not in merged:
            merged["on_progress"] = progress_cb
        return merged

    captured_bundles: list[RenderBundle] = []
    captured_reports: list[ValidationReport] = []
    captured_dry_paths: list[str] = []
    original_render = Session.render

    def _validate_requested_tracks(session_obj: Session) -> None:
        if parsed_tracks is None:
            return
        available = sorted(session_obj.tracks.keys())
        missing = [t for t in parsed_tracks if t not in session_obj.tracks]
        if missing:
            raise CLIInvalidArgumentError(
                f"Unknown track(s) in --tracks: {', '.join(missing)}.",
                hint="Choose track names defined in the session and retry.",
                valid_values=available,
            )

    def _export_bundle_format(bundle: RenderBundle, target_file: Path) -> Path:
        exported = export_buffer(bundle.mix, target_file, format=norm_fmt)
        exported_path = Path(exported)
        bundle.exports[norm_fmt.value] = exported_path
        if norm_fmt == ExportFormat.M4A:
            bundle.mix_m4a_path = exported_path
        return exported_path

    def _preflight_render_options(session_obj: Session) -> None:
        _validate_requested_tracks(session_obj)
        if section is not None or parsed_bars is not None:
            session_obj._resolve_preview_range(
                section=section,
                bars=parsed_bars,
                beats=None,
                tl=session_obj.timeline,
            )

    def _render_partial(
        session_obj: Session,
        target_dir: str | Path,
        render_kwargs: dict[str, Any],
    ) -> RenderBundle:
        _preflight_render_options(session_obj)
        merged = _apply_cli_overrides(render_kwargs)
        if norm_fmt == ExportFormat.M4A:
            session_obj.validate(export_m4a=True).raise_for_errors()
        preview_kwargs: dict[str, Any] = {
            "section": section,
            "bars": parsed_bars,
            "tracks": parsed_tracks,
            "master": not bool(merged.get("bypass_mastering", False)),
        }
        for key in (
            "target_lufs",
            "ceiling_dbtp",
            "delivery_preset",
            "post_master_fx",
            "master_look",
            "master_chain",
            "click_track",
            "click_gain_db",
            "count_in_bars",
            "on_progress",
        ):
            if key in merged and merged[key] is not None:
                preview_kwargs[key] = merged[key]

        preview_res = session_obj.render_preview(**preview_kwargs)
        if out is not None and out_is_file:
            target_file = out
        else:
            from vibewhl.core._wildcards import sanitize_token_value

            base_dir = Path(out) if out is not None else Path(target_dir)
            suffix_parts: list[str] = []
            if section is not None:
                suffix_parts.append(sanitize_token_value(section, default="section"))
            if parsed_bars is not None:
                b0 = f"{parsed_bars[0]:g}"
                b1 = f"{parsed_bars[1]:g}"
                suffix_parts.append(f"bars_{b0}-{b1}")
            if parsed_tracks is not None:
                t_slug = "_".join(
                    sanitize_token_value(t, default="track") for t in parsed_tracks
                )
                suffix_parts.append(t_slug)
            stem_label = f"mix_{'_'.join(suffix_parts)}" if suffix_parts else "mix"
            target_file = base_dir / f"{stem_label}.{norm_fmt.value}"
        exported = export_buffer(preview_res.audio, target_file, format=norm_fmt)
        exported_path = Path(exported)
        bundle = RenderBundle(
            mix=preview_res.audio,
            stems={},
            mix_path=exported_path,
            stems_dir=None,  # type: ignore[arg-type]
            mix_m4a_path=exported_path if norm_fmt == ExportFormat.M4A else None,
            exports={norm_fmt.value: exported_path},
        )
        return bundle

    def _render_to_file(
        session_obj: Session,
        target_file: Path,
        render_kwargs: dict[str, Any],
    ) -> RenderBundle:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        kwargs_copy = _apply_cli_overrides(render_kwargs)
        kwargs_copy["export_m4a"] = False
        with tempfile.TemporaryDirectory(
            dir=target_file.parent, prefix=".vibewhl-render-"
        ) as tmp_dir:
            bundle = original_render(session_obj, Path(tmp_dir), **kwargs_copy)
            assert isinstance(bundle, RenderBundle)
            if norm_fmt == ExportFormat.WAV:
                shutil.move(str(bundle.mix_path), str(target_file))
                bundle.mix_path = target_file
                bundle.exports = {"wav": target_file}
            else:
                exported = _export_bundle_format(bundle, target_file)
                bundle.mix_path = exported
                bundle.exports = {norm_fmt.value: exported}
            sidecar_dir = target_file.parent
            if bundle.report_path is not None and bundle.report_path.exists():
                dest_report = sidecar_dir / f"{target_file.stem}.report.json"
                shutil.move(str(bundle.report_path), str(dest_report))
                bundle.report_path = dest_report
            else:
                bundle.report_path = None
            if (
                bundle.stem_diagnostics_path is not None
                and bundle.stem_diagnostics_path.exists()
            ):
                dest_diag = sidecar_dir / f"{target_file.stem}.stem_diagnostics.json"
                shutil.move(str(bundle.stem_diagnostics_path), str(dest_diag))
                bundle.stem_diagnostics_path = dest_diag
            else:
                bundle.stem_diagnostics_path = None
            if (
                bundle.bus_stems_dir is not None
                and bundle.bus_stems_dir.exists()
                and bundle.bus_stems
            ):
                dest_bus_dir = sidecar_dir / f"{target_file.stem}_bus_stems"
                dest_bus_dir.mkdir(parents=True, exist_ok=True)
                for b_file in bundle.bus_stems_dir.iterdir():
                    if b_file.is_file():
                        shutil.move(str(b_file), str(dest_bus_dir / b_file.name))
                bundle.bus_stems_dir = dest_bus_dir
            else:
                bundle.bus_stems_dir = None
                bundle.bus_stems = {}
            bundle.stems = {}
            bundle.stems_dir = None  # type: ignore[assignment]
            return bundle

    def _render_session(
        session_obj: Session,
        target_dir: str | Path,
        render_kwargs: dict[str, Any],
    ) -> RenderBundle | ValidationReport:
        if dry_run or render_kwargs.get("dry_run"):
            _preflight_render_options(session_obj)
            parsed_dry_variants: list[str] | None = (
                [v.strip() for v in variants.split(",") if v.strip()]
                if variants is not None
                else None
            )
            if parsed_dry_variants is not None:
                missing_v = [
                    v for v in parsed_dry_variants if v not in session_obj.mix_variants
                ]
                if missing_v:
                    raise CLIInvalidArgumentError(
                        f"Unknown mix variant(s) in --variants: {', '.join(missing_v)}. "
                        f"Registered: {', '.join(sorted(session_obj.mix_variants)) or '(none)'}."
                    )
            dry_matrix_cells: list[tuple[str, str]] = []
            if render_matrix:
                from vibewhl.assembly._session_render_matrix import (
                    FULL_TIMELINE_REGION,
                    resolve_render_matrix_cells,
                )

                matrix_regions_dry: list[str] | None = None
                if sections is not None:
                    matrix_regions_dry = [
                        s.strip() for s in sections.split(",") if s.strip()
                    ]
                elif section is not None:
                    matrix_regions_dry = [section]
                dry_matrix_cells, _ = resolve_render_matrix_cells(
                    session_obj,
                    regions=matrix_regions_dry,
                    variants=parsed_dry_variants,
                )
            dry_kwargs = _apply_cli_overrides(render_kwargs)
            if parsed_dry_variants is not None and not render_matrix:
                dry_kwargs["variants"] = [
                    session_obj.mix_variants[v] for v in parsed_dry_variants
                ]
            if norm_fmt == ExportFormat.M4A:
                dry_kwargs["export_m4a"] = True
            dry_kwargs["dry_run"] = True
            dry_kwargs.pop("on_progress", None)
            report_obj = original_render(session_obj, target_dir, **dry_kwargs)
            assert isinstance(report_obj, ValidationReport)
            captured_reports.append(report_obj)
            # Compute resolved output paths for --dry-run preview (#41 / G7)
            dest_root = Path(out) if out is not None else Path(target_dir)
            if render_matrix and dry_matrix_cells:
                for reg_name, var_name in dry_matrix_cells:
                    dir_reg = FULL_TIMELINE_REGION if reg_name == "*" else reg_name
                    captured_dry_paths.append(
                        str(dest_root / f"{dir_reg}__{var_name}" / "mix.wav")
                    )
            elif is_partial:
                if out is not None and out_is_file:
                    captured_dry_paths.append(str(out))
                else:
                    from vibewhl.core._wildcards import sanitize_token_value

                    suffix_parts: list[str] = []
                    if section is not None:
                        suffix_parts.append(
                            sanitize_token_value(section, default="section")
                        )
                    if parsed_bars is not None:
                        b0 = f"{parsed_bars[0]:g}"
                        b1 = f"{parsed_bars[1]:g}"
                        suffix_parts.append(f"bars_{b0}-{b1}")
                    if parsed_tracks is not None:
                        t_slug = "_".join(
                            sanitize_token_value(t, default="track")
                            for t in parsed_tracks
                        )
                        suffix_parts.append(t_slug)
                    stem_label = (
                        f"mix_{'_'.join(suffix_parts)}" if suffix_parts else "mix"
                    )
                    captured_dry_paths.append(
                        str(dest_root / f"{stem_label}.{norm_fmt.value}")
                    )
            elif out is not None and out_is_file:
                captured_dry_paths.append(str(out))
                if dry_kwargs.get("write_report"):
                    captured_dry_paths.append(
                        str(out.parent / f"{out.stem}.report.json")
                    )
                if dry_kwargs.get("write_stem_diagnostics"):
                    captured_dry_paths.append(
                        str(out.parent / f"{out.stem}.stem_diagnostics.json")
                    )
                if dry_kwargs.get("save_bus_stems"):
                    for bname in session_obj.buses:
                        captured_dry_paths.append(
                            str(out.parent / f"{out.stem}_bus_stems" / f"{bname}.wav")
                        )
            else:
                captured_dry_paths.append(str(dest_root / "mix.wav"))
                if norm_fmt != ExportFormat.WAV:
                    captured_dry_paths.append(str(dest_root / f"mix.{norm_fmt.value}"))
                for tname in session_obj.tracks:
                    captured_dry_paths.append(str(dest_root / "stems" / f"{tname}.wav"))
                if dry_kwargs.get("save_bus_stems"):
                    for bname in session_obj.buses:
                        captured_dry_paths.append(
                            str(dest_root / "bus_stems" / f"{bname}.wav")
                        )
                if dry_kwargs.get("write_report"):
                    captured_dry_paths.append(str(dest_root / "report.json"))
                if dry_kwargs.get("write_stem_diagnostics"):
                    captured_dry_paths.append(str(dest_root / "stem_diagnostics.json"))
                sec_opt = dry_kwargs.get("sections")
                if sec_opt:
                    sec_names = (
                        [s.name for s in session_obj.playlist.sections.sections]
                        if sec_opt is True
                        else ([sec_opt] if isinstance(sec_opt, str) else list(sec_opt))
                    )
                    for sname in sec_names:
                        captured_dry_paths.append(
                            str(
                                dest_root / "sections" / sname / f"mix.{norm_fmt.value}"
                            )
                        )
            return report_obj

        if is_partial:
            bundle = _render_partial(session_obj, target_dir, render_kwargs)
            captured_bundles.append(bundle)
            return bundle

        if out is not None and out_is_file:
            bundle = _render_to_file(session_obj, out, render_kwargs)
            captured_bundles.append(bundle)
            return bundle

        dest_dir: str | Path = out if out is not None else target_dir
        kwargs_copy = _apply_cli_overrides(render_kwargs)
        parsed_variants: list[str] | None = (
            [v.strip() for v in variants.split(",") if v.strip()]
            if variants is not None
            else None
        )
        if parsed_variants is not None:
            missing_v = [
                v for v in parsed_variants if v not in session_obj.mix_variants
            ]
            if missing_v:
                raise CLIInvalidArgumentError(
                    f"Unknown mix variant(s) in --variants: {', '.join(missing_v)}. "
                    f"Registered: {', '.join(sorted(session_obj.mix_variants)) or '(none)'}."
                )
        if render_matrix:
            matrix_regions: list[str] | None = None
            if sections is not None:
                matrix_regions = [s.strip() for s in sections.split(",") if s.strip()]
            elif section is not None:
                matrix_regions = [section]
            prev_render = Session.render
            Session.render = original_render  # type: ignore[method-assign]
            try:
                matrix_bundles = session_obj.render_matrix_batch(
                    dest_dir,
                    regions=matrix_regions,
                    variants=parsed_variants,
                    **kwargs_copy,
                )
            finally:
                Session.render = prev_render  # type: ignore[method-assign]
            first_bundle = next(iter(matrix_bundles.values()))
            first_bundle.variants.update(matrix_bundles)
            captured_bundles.append(first_bundle)
            return first_bundle
        if parsed_variants is not None:
            kwargs_copy["variants"] = [
                session_obj.mix_variants[v] for v in parsed_variants
            ]
        if norm_fmt == ExportFormat.M4A:
            kwargs_copy["export_m4a"] = True
        bundle = original_render(session_obj, dest_dir, **kwargs_copy)
        assert isinstance(bundle, RenderBundle)
        bundle.exports.setdefault("wav", bundle.mix_path)
        if norm_fmt == ExportFormat.M4A:
            if bundle.mix_m4a_path is None:
                _export_bundle_format(bundle, bundle.mix_path.with_suffix(".m4a"))
            else:
                bundle.exports["m4a"] = bundle.mix_m4a_path
        elif norm_fmt != ExportFormat.WAV:
            _export_bundle_format(
                bundle, bundle.mix_path.with_suffix(f".{norm_fmt.value}")
            )
        captured_bundles.append(bundle)
        return bundle

    def _hooked_render(
        self: Session, out_dir: str | Path | None = None, **kwargs: Any
    ) -> Any:
        effective_dir = (
            out_dir if out_dir is not None else (script_resolved.parent / "outputs")
        )
        result = _render_session(self, effective_dir, kwargs)
        if dry_run and isinstance(result, ValidationReport):
            raise _DryRunComplete()
        return result

    script_resolved = script.resolve()
    Session.render = _hooked_render  # type: ignore[method-assign,assignment]
    ns: dict[str, Any] = {}
    captured_stdout = ""
    standalone_buf: AudioBuffer | None = None
    try:
        with _script_asset_resolver_ctx(
            script_resolved, allow_external_paths=allow_external_paths
        ):
            ns, captured_stdout = _run_user_script(
                script_resolved,
                run_name="__main__",
                capture_stdout=use_json,
                debug=debug_active,
                allow_external_paths=allow_external_paths,
            )

            if not captured_bundles and not captured_reports and isinstance(ns, dict):
                session_obj, extra_stdout = _discover_session_safely(
                    ns,
                    script_resolved,
                    capture_stdout=use_json,
                    debug=debug_active,
                )
                captured_stdout += extra_stdout

                if session_obj is not None:
                    fallback_dir = (
                        out if out is not None else (script_resolved.parent / "outputs")
                    )
                    _render_session(session_obj, fallback_dir, {})
                else:
                    buf_obj = next(
                        (v for v in ns.values() if isinstance(v, AudioBuffer)), None
                    )
                    if buf_obj is not None:
                        if dry_run:
                            captured_reports.append(ValidationReport())
                            if out is not None and out_is_file:
                                captured_dry_paths.append(str(out))
                            else:
                                base_dir = (
                                    out
                                    if out is not None
                                    else (script_resolved.parent / "outputs")
                                )
                                captured_dry_paths.append(
                                    str(base_dir / f"mix.{norm_fmt.value}")
                                )
                        else:
                            standalone_buf = buf_obj
    finally:
        Session.render = original_render  # type: ignore[method-assign]

    if standalone_buf is not None:
        if out is not None and out_is_file:
            out_path = out
        else:
            base_dir = out if out is not None else (script_resolved.parent / "outputs")
            out_path = base_dir / f"mix.{norm_fmt.value}"
        exported = export_buffer(standalone_buf, out_path, format=norm_fmt)
        if use_json:
            audio_payload: dict[str, Any] = {
                "script": str(script),
                "format": norm_fmt.value,
                "path": str(exported),
                "exports": {norm_fmt.value: str(exported)},
                "duration_seconds": standalone_buf.duration_seconds,
                "sample_rate": standalone_buf.sample_rate,
            }
            if captured_stdout:
                audio_payload["script_stdout"] = captured_stdout
            _emit_json(audio_payload)
        else:
            typer.echo(f"Rendered: {exported} ({standalone_buf.duration_seconds:.2f}s)")
        return

    if dry_run:
        if captured_reports:
            dry_report = captured_reports[0]
        else:
            dry_report = ValidationReport()
            dry_report.add_error(
                code="no_render_target",
                location="script",
                message=(
                    f"Script '{script}' did not invoke Session.render() or expose "
                    "a Session or AudioBuffer."
                ),
                hint=(
                    "Define a `session` variable, a `build_session()` function, "
                    "or call `session.render(...)` in the script."
                ),
            )
        dry_exit_code = CLIExitCode.OK
        dry_error_fields: dict[str, Any] = {}
        if not dry_report.ok:
            errs = dry_report.errors
            if errs and all(e.code == "missing_ffmpeg" for e in errs):
                dry_exit_code = CLIExitCode.RUNTIME_ERROR
                err_code = "MISSING_DEPENDENCY"
                err_cat: Literal[
                    "invalid_argument",
                    "validation",
                    "file_not_found",
                    "file_exists",
                    "corrupt_audio",
                    "io_error",
                    "runtime_error",
                ] = "runtime_error"
            else:
                dry_exit_code = CLIExitCode.INVALID_ARGUMENT
                err_code = "VALIDATION_ERROR"
                err_cat = "validation"
            first_err = errs[0] if errs else None
            cli_err = CLIError(
                error_code=err_code,
                category=err_cat,
                message=(
                    first_err.message if first_err is not None else dry_report.summary()
                ),
                hint=(
                    first_err.hint
                    if first_err is not None and first_err.hint
                    else "Fix the validation errors above and retry."
                ),
                issues=(
                    [
                        e.model_dump() if hasattr(e, "model_dump") else asdict(e)
                        for e in errs
                    ]
                    if errs
                    else None
                ),
            )
            dry_error_fields = cli_err.to_dict()
        if use_json:
            dry_payload: dict[str, Any] = {
                "script": str(script),
                "dry_run": True,
                "resolved_paths": captured_dry_paths,
                **dry_report.to_dict(),
                **dry_error_fields,
            }
            if captured_stdout:
                dry_payload["script_stdout"] = captured_stdout
            _emit_json(dry_payload)
        else:
            typer.echo(dry_report.summary())
            if captured_dry_paths:
                typer.echo("Resolved output paths:")
                for rp in captured_dry_paths:
                    typer.echo(f"  {rp}")
        if not dry_report.ok:
            raise typer.Exit(code=int(dry_exit_code))
        return

    if use_json:
        bundles_payload = []
        for bundle in captured_bundles:
            export_path = bundle.exports.get(norm_fmt.value, bundle.mix_path)
            b_entry: dict[str, Any] = {
                "format": norm_fmt.value,
                "mix_path": str(bundle.mix_path),
                "mix_m4a_path": str(bundle.mix_m4a_path)
                if bundle.mix_m4a_path
                else None,
                "export_path": str(export_path),
                "exports": {k: str(v) for k, v in bundle.exports.items()},
                "duration_seconds": bundle.mix.duration_seconds,
                "sample_rate": bundle.mix.sample_rate,
                "stems_dir": str(bundle.stems_dir) if bundle.stems_dir else None,
                "stem_count": len(bundle.stems),
                "bus_stems_dir": (
                    str(bundle.bus_stems_dir) if bundle.bus_stems_dir else None
                ),
                "bus_stem_count": len(bundle.bus_stems),
                "report_path": (
                    str(bundle.report_path) if bundle.report_path else None
                ),
                "stem_diagnostics_path": (
                    str(bundle.stem_diagnostics_path)
                    if bundle.stem_diagnostics_path
                    else None
                ),
            }
            if bundle.report is not None:
                b_entry["report"] = bundle.report.to_dict(curve_mode="none")
            if bundle.variants:
                b_entry["variants"] = {
                    vname: str(vbundle.mix_path)
                    for vname, vbundle in bundle.variants.items()
                }
            bundles_payload.append(b_entry)
        render_payload: dict[str, Any] = {
            "script": str(script),
            "format": norm_fmt.value,
            "bundles": bundles_payload,
        }
        if section is not None:
            render_payload["section"] = section
        if parsed_bars is not None:
            render_payload["bars"] = list(parsed_bars)
        if parsed_tracks is not None:
            render_payload["tracks"] = list(parsed_tracks)
        if captured_stdout:
            render_payload["script_stdout"] = captured_stdout
        _emit_json(render_payload)
        return

    if not captured_bundles:
        typer.echo(
            f"Render complete: executed {script} (no Session.render() outputs captured)."
        )
        return

    typer.echo(f"Render complete ({len(captured_bundles)} bundle(s)):")
    for bundle in captured_bundles:
        fmt_label = norm_fmt.value.upper()
        exported_path = bundle.exports.get(norm_fmt.value)
        if exported_path is not None and bundle.mix_path == exported_path:
            typer.echo(
                f"  Mix ({fmt_label}): {exported_path} "
                f"({bundle.mix.duration_seconds:.2f}s, {bundle.mix.sample_rate} Hz)"
            )
        else:
            typer.echo(
                f"  Mix (WAV): {bundle.mix_path} "
                f"({bundle.mix.duration_seconds:.2f}s, {bundle.mix.sample_rate} Hz)"
            )
            if exported_path is not None and exported_path != bundle.mix_path:
                typer.echo(f"  Mix ({fmt_label}): {exported_path}")
        if bundle.stems:
            typer.echo(f"  Stems ({len(bundle.stems)}): {bundle.stems_dir}")


@app.command()
def preview(
    ctx: typer.Context,
    sound_id: Annotated[
        str,
        typer.Argument(
            help="Faust synth, procedural drum preset, bundled sample, or DrumSynth patch ID."
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option("-o", "--out", help="Write preview clip to this WAV file path."),
    ] = None,
    play: Annotated[
        bool,
        typer.Option(
            "--play", help="Play preview locally via available audio backend."
        ),
    ] = False,
    duration: Annotated[
        float | None,
        typer.Option(
            "-d",
            "--duration",
            min=0.05,
            max=30.0,
            help="Preview duration in seconds (default: 2.0s for synths, natural decay for drums/samples).",
        ),
    ] = None,
    note: Annotated[
        str,
        typer.Option(
            "--note",
            help="Note or comma-separated chord for synth previews (e.g. C4 or C4,E4,G4).",
        ),
    ] = "C4",
    json_out: Annotated[
        bool, typer.Option("--json", help="Print structured JSON output.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Audition any bundled synth, drum preset, audio sample, or DrumSynth patch."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    _execute_preview(
        sound_id, out=out, play=play, duration=duration, note=note, use_json=use_json
    )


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
                    suffix = (
                        f" ({_format_progress_bytes(event.total)})"
                        if event.total
                        else ""
                    )
                    out.write(f"Downloading {event.asset}{suffix}...\n")
                else:
                    suffix = (
                        f" ({event.total} files)" if event.total is not None else ""
                    )
                    out.write(f"Extracting {event.asset}{suffix}...\n")
                out.flush()
            return

        if event.phase == "download":
            out.write(
                f"Downloaded {event.asset} ({_format_progress_bytes(event.completed)}).\n"
            )
        else:
            out.write(f"Extracted {event.asset} ({event.completed} files).\n")
        out.flush()
        self._active_key = None


@app.command("fetch-assets")
def fetch_assets(
    ctx: typer.Context,
    soundfont: Annotated[
        str | None,
        typer.Option(
            help="Named SF2 SoundFont from registry (defaults to generaluser-gs when no asset flags are given)."
        ),
    ] = None,
    no_soundfont: Annotated[
        bool,
        typer.Option(
            "--no-soundfont", help="Explicitly skip the default SF2 SoundFont download."
        ),
    ] = False,
    sfz: Annotated[
        list[str] | None,
        typer.Option(
            "--sfz", help="Named SFZ bank (repeatable, e.g. --sfz sso --sfz vsco2-ce)."
        ),
    ] = None,
    ir: Annotated[
        list[str] | None,
        typer.Option(
            "--ir", help="Named OpenAIR impulse response from IR_REGISTRY (repeatable)."
        ),
    ] = None,
    preset_pack: Annotated[
        list[str] | None,
        typer.Option(
            "--preset-pack",
            help="Named preset/MIDI pack from PRESET_PACK_REGISTRY (repeatable, e.g. --preset-pack aquanode-soundscapes).",
        ),
    ] = None,
    studio: Annotated[
        bool,
        typer.Option(
            "--studio",
            help="Download the curated studio-tier multi-sample SFZ starter pack.",
        ),
    ] = False,
    directory: Annotated[
        Path | None,
        typer.Option("--dir", help=_DIR_OPTION_HELP),
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Force re-download even if already present.")
    ] = False,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Use cached assets only; fail if a requested asset is missing.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned downloads, paths, cache status, and size estimates without network or disk writes.",
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
    quiet: Annotated[
        bool,
        typer.Option("-q", "--quiet", help="Suppress progress bars and status output."),
    ] = False,
) -> None:
    """Download curated SF2 SoundFont, SFZ soundbanks, OpenAIR IRs, or the studio SFZ pack."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if no_soundfont and soundfont is not None:
        raise CLIInvalidArgumentError(
            "Cannot combine --soundfont with --no-soundfont.",
            hint="Pass either --soundfont NAME or --no-soundfont, not both.",
        )

    sfz_list = list(sfz or [])
    if studio:
        sfz_list = [*STUDIO_STARTER_PACK, *sfz_list]
    ir_list = list(ir or [])
    preset_pack_list = list(preset_pack or [])
    defaulted_sf2 = False
    if soundfont is not None:
        sf_list = [soundfont]
    elif no_soundfont or sfz_list or ir_list or preset_pack_list or studio:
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
        preset_packs=preset_pack_list,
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
            status_lines.append(
                f"No asset flag specified; defaulting to SoundFont '{DEFAULT_SOUNDFONT}'."
            )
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
                fetched_items.append(
                    {
                        "name": bank_name,
                        "kind": "sfz",
                        "path": str(bank_dir),
                        "sfz_patch_count": n_sfz,
                    }
                )
                if not quiet and not use_json:
                    status_lines.append(
                        f"Ready SFZ bank '{bank_name}': {bank_dir} ({n_sfz} .sfz patches)"
                    )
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
                fetched_items.append(
                    {**item.to_dict(), "path": str(bank_dir), "sfz_patch_count": n_sfz}
                )
                result_compat["sfz"] = {
                    "name": item.name,
                    "path": str(bank_dir),
                    "sfz_patch_count": n_sfz,
                }
                if not quiet and not use_json:
                    status_lines.append(
                        f"Ready SFZ bank '{item.name}': {bank_dir} ({n_sfz} .sfz patches)"
                    )
            elif item.kind == "ir":
                kwargs = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_ir).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                ir_path = ensure_ir(item.name, **kwargs)
                size_bytes = ir_path.stat().st_size if ir_path.is_file() else 0
                fetched_items.append(
                    {**item.to_dict(), "path": str(ir_path), "size_bytes": size_bytes}
                )
                result_compat["ir"] = {
                    "name": item.name,
                    "path": str(ir_path),
                    "size_bytes": size_bytes,
                }
                if not quiet and not use_json:
                    status_lines.append(
                        f"Ready IR '{item.name}': {ir_path} ({_format_bytes(size_bytes)})"
                    )
            elif item.kind == "sf2":
                kwargs = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_soundfont).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                sf_path = ensure_soundfont(item.name, **kwargs)
                size_bytes = sf_path.stat().st_size if sf_path.is_file() else 0
                fetched_items.append(
                    {**item.to_dict(), "path": str(sf_path), "size_bytes": size_bytes}
                )
                result_compat["soundfont"] = {
                    "name": item.name,
                    "path": str(sf_path),
                    "size_bytes": size_bytes,
                }
                if not quiet and not use_json:
                    status_lines.append(
                        f"Ready SF2 '{item.name}': {sf_path} ({size_bytes / 1e6:.2f} MB)"
                    )
            elif item.kind == "preset-pack":
                kwargs = {"cache_dir": directory, "force": force}
                sig_params = inspect.signature(ensure_preset_pack).parameters
                if "on_progress" in sig_params:
                    kwargs["on_progress"] = progress_cb
                if "offline" in sig_params and offline_opt is not None:
                    kwargs["offline"] = offline_opt
                pack_dir = ensure_preset_pack(item.name, **kwargs)
                n_files = len(list_preset_pack_files(pack_dir))
                fetched_items.append(
                    {
                        **item.to_dict(),
                        "path": str(pack_dir),
                        "preset_file_count": n_files,
                    }
                )
                result_compat["preset_pack"] = {
                    "name": item.name,
                    "path": str(pack_dir),
                    "preset_file_count": n_files,
                }
                if not quiet and not use_json:
                    status_lines.append(
                        f"Ready preset pack '{item.name}': {pack_dir} ({n_files} preset/MIDI files)"
                    )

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


_VALID_BANK_KINDS: tuple[str, ...] = (
    "starter-sfz",
    "sf2",
    "sfz",
    "ir",
    "preset-pack",
)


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
    directory: Annotated[
        Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")
    ] = None,
    tier: Annotated[
        Literal["studio", "standard", "starter", "legacy"] | None,
        typer.Option(
            "--tier", help="Filter by quality tier (studio, standard, starter, legacy)."
        ),
    ] = None,
    kind: Annotated[
        str | None,
        typer.Option(help="Filter by bank kind (starter-sfz, sf2, sfz, ir)."),
    ] = None,
    query: Annotated[
        str | None,
        typer.Option("--query", "-q", help="Filter soundbanks by substring."),
    ] = None,
    ready_only: Annotated[
        bool, typer.Option("--ready-only", help="Show only ready/cached soundbanks.")
    ] = False,
    summary: Annotated[
        bool,
        typer.Option(
            "--summary",
            help="Emit compact summary fields per soundbank in JSON output.",
        ),
    ] = False,
    fields: Annotated[
        str | None,
        typer.Option(
            "--fields",
            help="Comma-separated list of soundbank entry fields to include in JSON output.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum number of soundbanks to return."),
    ] = None,
    offset: Annotated[
        int,
        typer.Option(min=0, help="Number of matching soundbanks to skip."),
    ] = 0,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print JSON output instead of text.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ/IR soundbanks."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    selected_fields: list[str] | None = None
    if fields is not None:
        selected_fields = [f.strip() for f in fields.split(",") if f.strip()]
        if not selected_fields:
            raise CLIInvalidArgumentError(
                "Option --fields must specify at least one field name.",
                hint="Example: --fields tier,category,cached,license",
            )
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

    total_banks = len(filtered)
    items_slice = list(filtered.items())
    if offset:
        items_slice = items_slice[offset:]
    if limit is not None:
        items_slice = items_slice[:limit]
    filtered = dict(items_slice)

    if summary:
        filtered = {
            key: {
                "tier": info.get("tier"),
                "category": info.get("category"),
                "cached": bool(info.get("cached")),
                "license": info.get("license"),
                "description": info.get("description"),
            }
            for key, info in filtered.items()
        }
    if selected_fields is not None:
        filtered = {
            key: {k: info[k] for k in selected_fields if k in info}
            for key, info in filtered.items()
        }

    if use_json:
        if offset > 0 or limit is not None:
            _emit_json(
                {
                    "items": filtered,
                    "pagination": {
                        "total": total_banks,
                        "offset": offset,
                        "limit": limit,
                        "returned": len(filtered),
                        "has_more": (offset + len(filtered)) < total_banks,
                    },
                }
            )
        else:
            _emit_json({"items": filtered})
        return

    if not filtered:
        typer.echo("No matching soundbanks (0 matches).")
        return

    for key, info in filtered.items():
        status = "READY" if info["cached"] else "available"
        tier_tag = str(info.get("tier", "standard"))
        fidelity = _format_fidelity(info)
        typer.echo(
            f"{key:32s} [{tier_tag:8s}] [{status:9s}]{fidelity} {info['license']}"
        )


@app.command()
def genres(
    ctx: typer.Context,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print JSON output instead of text.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """List curated music-genre soundbank & production palettes."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if use_json:
        _emit_json({"items": {name: asdict(g) for name, g in GENRE_PALETTES.items()}})
        return
    for name, g in GENRE_PALETTES.items():
        ir_txt = f" | IR: {g.ir_name}" if g.ir_name else ""
        meter_txt = f"{g.default_meter[0]}/{g.default_meter[1]}"
        typer.echo(
            f"{name:20s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}{ir_txt}"
        )
        typer.echo(
            f"{'':20s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove}, "
            f"Tuning: {g.default_tuning}, Meter: {meter_txt} — {g.description}"
        )


@app.command("fetch-genre")
def fetch_genre(
    ctx: typer.Context,
    genre: Annotated[
        str,
        typer.Argument(
            help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb)."
        ),
    ],
    directory: Annotated[
        Path | None, typer.Option("--dir", help=_DIR_OPTION_HELP)
    ] = None,
    include_ir: Annotated[
        bool,
        typer.Option(
            "--include-ir",
            help="Also download the genre's curated OpenAIR convolution IR.",
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option(help="Force re-download even if already present.")
    ] = False,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Use cached assets only; fail if a requested asset is missing.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview genre SFZ banks, cache status, paths, and size estimates without downloading.",
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
    quiet: Annotated[
        bool,
        typer.Option("-q", "--quiet", help="Suppress progress bars and status output."),
    ] = False,
) -> None:
    """Download all curated SFZ soundbanks (and optionally OpenAIR IR) for a music genre."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    pal = get_genre_palette(genre)
    assets_dir = get_assets_dir(directory, create=False)
    if dry_run:
        plan = plan_genre_banks(
            pal.name, cache_dir=directory, force=force, include_ir=include_ir
        )
        if use_json:
            payload = summarize_asset_plan(
                plan, assets_dir=assets_dir, dry_run=True, genre=pal.name
            )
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
    query: Annotated[
        str | None, typer.Option(help="Filter sounds by substring.")
    ] = None,
    category: Annotated[
        str | None,
        typer.Option(
            help="Sound family (synths, kits, wavetables) or sample category (drums, drumsynth, basses, instruments, etc.)."
        ),
    ] = None,
    limit: Annotated[
        int, typer.Option(min=1, max=200, help="Maximum Sample matches to print.")
    ] = 25,
    offset: Annotated[
        int, typer.Option(min=0, help="Number of matching samples to skip.")
    ] = 0,
    preview_id: Annotated[
        str | None,
        typer.Option("--preview", help="Render or play a preview of a sound ID."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "-o", "--out", help="Optional WAV output path when using --preview."
        ),
    ] = None,
    play: Annotated[
        bool, typer.Option("--play", help="Play preview locally when using --preview.")
    ] = False,
    json_out: Annotated[
        bool, typer.Option("--json", help="Print JSON output instead of text.")
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Browse bundled samples/DrumSynth patches, vibewhl kits, synths, physical/spectral models, and wavetables."""
    from vibewhl.cli_preview import SOUND_FAMILIES, SOUND_FAMILY_CATEGORIES
    from vibewhl.instruments.sample_library import (
        list_sample_categories,
        list_samples,
    )

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    cats = list_sample_categories()
    valid_categories = [*SOUND_FAMILY_CATEGORIES, *cats.keys()]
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
        for fam in SOUND_FAMILIES:
            names = fam.list_presets()
            typer.echo(f"{fam.label} ({len(names)}): {', '.join(names)}")
        typer.echo(f"Bundled Sounds ({total_bundled}):")
        for cat, cnt in cats.items():
            typer.echo(f"  - {cat:16s} {cnt:4d}")
        return

    family_results: dict[str, list[str]] = {}
    for fam in SOUND_FAMILIES:
        include_fam = cat_norm in (None, fam.category)
        family_results[fam.category] = fam.match(q) if include_fam else []

    include_samples = cat_norm is None or cat_norm in cats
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
            **family_results,
        }
        if q is None and cat_norm is None:
            payload["categories"] = cats
        if preview_id is not None:
            preview_payload, _ = _run_preview(preview_id, out=out, play=play)
            payload["preview"] = preview_payload
        _emit_json(payload)
        return

    if offset == 0:
        for fam in SOUND_FAMILIES:
            if cat_norm in (None, fam.category):
                items = family_results[fam.category]
                typer.echo(
                    f"{fam.label} ({len(items)}): {', '.join(items) if items else 'none'}"
                )
    if include_samples:
        if offset == 0:
            typer.echo(f"Sample matches ({total} total, showing up to {limit}):")
        else:
            typer.echo(
                f"Sample matches ({total} total, offset {offset}, showing {len(page)}):"
            )
        for entry in page:
            typer.echo(f"  [{entry.kind:9s}] {entry.id}")
    if preview_id is not None:
        _execute_preview(preview_id, out=out, play=play, use_json=False)


@app.command()
def catalog(
    ctx: typer.Context,
    query: Annotated[
        str | None, typer.Argument(help="Filter by substring (name, tag, or preset).")
    ] = None,
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help="Show untruncated presets and full parameter details in text mode.",
        ),
    ] = False,
    kind: Annotated[
        str | None,
        typer.Option(
            "--kind",
            help=(
                "Filter by kind (all, instruments, effects, midi_fx, modulators, export, subsystems, "
                "or any concrete catalog entry kind)."
            ),
        ),
    ] = None,
    summary: Annotated[
        bool,
        typer.Option(
            "--summary",
            help="Emit compact summary fields per catalog entry in JSON output.",
        ),
    ] = False,
    fields: Annotated[
        str | None,
        typer.Option(
            "--fields",
            help="Comma-separated list of entry fields to include in JSON output.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum number of entries per catalog group."),
    ] = None,
    offset: Annotated[
        int,
        typer.Option(min=0, help="Number of entries to skip per catalog group."),
    ] = 0,
    json_out: Annotated[
        bool,
        typer.Option(
            "--json", help="Print full structured JSON catalog instead of text."
        ),
    ] = False,
    compact: CompactOption = False,
) -> None:
    """List built-in instrument engines, FXChain stages, MIDI FX stages, modulators, export/dither APIs, and subsystems."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    kind_norm = kind.strip().lower() if kind is not None else "all"
    registry = get_catalog_registry()
    valid_kinds = registry.valid_kinds()
    if kind_norm not in valid_kinds:
        raise CLIInvalidArgumentError(
            f"Invalid --kind '{kind}'.",
            hint="Choose one of the valid catalog kinds and retry.",
            valid_values=list(valid_kinds),
        )

    groups = registry.query(query, kind=kind_norm)

    def _slice_group(entries: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        items = list(entries.items())
        if offset:
            items = items[offset:]
        if limit is not None:
            items = items[:limit]
        return dict(items)

    selected_fields: list[str] | None = None
    if fields is not None:
        selected_fields = [f.strip() for f in fields.split(",") if f.strip()]
        if not selected_fields:
            raise CLIInvalidArgumentError(
                "Option --fields must specify at least one field name.",
                hint="Example: --fields name,kind,category,description",
            )

    _INLINE_PRESET_CAP = 48

    def _project_entry(entry: dict[str, Any]) -> dict[str, Any]:
        use_summary = summary or (use_json and not full and selected_fields is None)
        if use_summary:
            projected: dict[str, Any] = {
                "name": entry.get("name"),
                "kind": entry.get("kind"),
                "category": entry.get("category"),
                "tags": entry.get("tags", []),
                "description": entry.get("description", ""),
                "preset_count": len(entry.get("presets") or []),
                "parameter_count": len(entry.get("parameters") or []),
            }
            if "import_path" in entry:
                projected["import_path"] = entry["import_path"]
        elif not full:
            projected = dict(entry)
            # Deduplicate redundant render_parameters when identical to parameters.
            if projected.get("render_parameters") and projected.get(
                "render_parameters"
            ) == projected.get("parameters"):
                projected["render_parameters"] = []
            # Deduplicate empty parameter alias lists.
            if isinstance(projected.get("parameters"), list):
                cleaned_params: list[dict[str, Any]] = []
                for p in projected["parameters"]:
                    if isinstance(p, dict) and p.get("aliases") == []:
                        p_copy = dict(p)
                        p_copy.pop("aliases", None)
                        cleaned_params.append(p_copy)
                    else:
                        cleaned_params.append(p)
                projected["parameters"] = cleaned_params
            # Cap very large inline preset lists (e.g. render_drumsynth 1,000+ patches).
            presets_val = projected.get("presets")
            if (
                isinstance(presets_val, list)
                and len(presets_val) > _INLINE_PRESET_CAP
                and projected.get("name") in ("render_drumsynth", "DrumSynth")
            ):
                projected["preset_count"] = len(presets_val)
                projected["presets"] = presets_val[:_INLINE_PRESET_CAP]
                projected["presets_truncated"] = True
        else:
            projected = entry
        if selected_fields is not None:
            return {k: projected[k] for k in selected_fields if k in projected}
        return projected

    instruments = _slice_group(groups["instruments"])
    effects = _slice_group(groups["effects"])
    midi_fx = _slice_group(groups["midi_fx"])
    modulators = _slice_group(groups["modulators"])
    exports = _slice_group(groups["export"])
    subsystems = _slice_group(groups["subsystems"])

    if use_json:
        cat_payload: dict[str, Any] = {
            "instruments": {k: _project_entry(v) for k, v in instruments.items()},
            "effects": {k: _project_entry(v) for k, v in effects.items()},
            "midi_fx": {k: _project_entry(v) for k, v in midi_fx.items()},
            "modulators": {k: _project_entry(v) for k, v in modulators.items()},
            "export": {k: _project_entry(v) for k, v in exports.items()},
            "subsystems": {k: _project_entry(v) for k, v in subsystems.items()},
        }
        if offset > 0 or limit is not None:
            sliced_map = {
                "instruments": instruments,
                "effects": effects,
                "midi_fx": midi_fx,
                "modulators": modulators,
                "export": exports,
                "subsystems": subsystems,
            }
            cat_payload["pagination"] = {
                gname: {
                    "total": len(groups[gname]),
                    "offset": offset,
                    "limit": limit,
                    "returned": len(sliced_map[gname]),
                    "has_more": (offset + len(sliced_map[gname])) < len(groups[gname]),
                }
                for gname in (
                    "instruments",
                    "effects",
                    "midi_fx",
                    "modulators",
                    "export",
                    "subsystems",
                )
            }
        _emit_json(cat_payload)
        return

    include_instruments = bool(instruments) or kind_norm in (
        "all",
        "instrument",
        "instruments",
        "generator",
    )
    include_effects = bool(effects) or kind_norm in (
        "all",
        "effect",
        "effects",
        *_CATALOG_EFFECT_KINDS,
    )
    include_midi_fx = bool(midi_fx) or kind_norm in (
        "all",
        "midi_fx",
        "midi_fx_stage",
        "midi_fx_rack",
    )
    include_modulators = bool(modulators) or kind_norm in (
        "all",
        "modulator",
        "modulators",
    )
    include_export = bool(exports) or kind_norm in (
        "all",
        "export",
        *registry.GROUP_ENTRY_KINDS["export"],
    )
    include_subsystems = bool(subsystems) or kind_norm in (
        "all",
        "subsystem",
        "subsystems",
    )

    if include_instruments:
        typer.echo(f"Instruments ({len(instruments)}):")
        for name, entry in instruments.items():
            presets = entry.get("presets") or []
            if full:
                preset_txt = (
                    f" | presets ({len(presets)}): {', '.join(presets)}"
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}"
                )
                params = entry.get("parameters") or []
                if params:
                    typer.echo(
                        f"    parameters: {', '.join(_format_param(p) for p in params)}"
                    )
                render_params = entry.get("render_parameters") or []
                if render_params:
                    typer.echo(
                        f"    render_parameters: {', '.join(_format_param(p) for p in render_params)}"
                    )
            else:
                preset_txt = (
                    f" | presets: {', '.join(presets[:12])}"
                    + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}"
                )

    if include_effects:
        typer.echo(f"Effects ({len(effects)}):")
        for name, entry in effects.items():
            if full:
                presets = entry.get("presets") or []
                preset_txt = (
                    f" | presets ({len(presets)}): {', '.join(presets)}"
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{preset_txt}"
                )
                params = entry.get("parameters") or []
                if params:
                    typer.echo(
                        f"    parameters: {', '.join(_format_param(p) for p in params)}"
                    )
            else:
                req = [
                    p["name"] for p in entry.get("parameters", []) if p.get("required")
                ]
                req_txt = f" | required: {', '.join(req)}" if req else ""
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{req_txt}"
                )

    if include_midi_fx:
        typer.echo(f"MIDI FX ({len(midi_fx)}):")
        for name, entry in midi_fx.items():
            aliases = entry.get("aliases") or []
            alias_txt = f" (alias: {', '.join(aliases)})" if aliases else ""
            presets = entry.get("presets") or []
            if full:
                preset_txt = (
                    f" | presets ({len(presets)}): {', '.join(presets)}"
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}]{alias_txt} {entry.get('description', '')}{preset_txt}"
                )
                params = entry.get("parameters") or []
                if params:
                    typer.echo(
                        f"    parameters: {', '.join(_format_param(p) for p in params)}"
                    )
            else:
                preset_txt = (
                    f" | presets: {', '.join(presets[:12])}"
                    + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}]{alias_txt} {entry.get('description', '')}{preset_txt}"
                )

    if include_modulators:
        typer.echo(f"Modulators ({len(modulators)}):")
        for name, entry in modulators.items():
            if full:
                typer.echo(
                    f"  {name:28s} [{entry.get('category', '?')}] {entry.get('description', '')}"
                )
                params = entry.get("parameters") or []
                if params:
                    typer.echo(
                        f"    parameters: {', '.join(_format_param(p) for p in params)}"
                    )
            else:
                typer.echo(
                    f"  {name:28s} [{entry.get('category', '?')}] {entry.get('description', '')}"
                )

    if include_export:
        typer.echo(f"Export ({len(exports)}):")
        for name, entry in exports.items():
            presets = entry.get("presets") or []
            if full:
                preset_txt = (
                    f" | presets ({len(presets)}): {', '.join(presets)}"
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{preset_txt}"
                )
                params = entry.get("parameters") or []
                if params:
                    typer.echo(
                        f"    parameters: {', '.join(_format_param(p) for p in params)}"
                    )
            else:
                preset_txt = (
                    f" | presets: {', '.join(presets[:12])}"
                    + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
                    if presets
                    else ""
                )
                typer.echo(
                    f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{preset_txt}"
                )

    if include_subsystems:
        typer.echo(f"Subsystems ({len(subsystems)}):")
        for name, entry in subsystems.items():
            presets = entry.get("presets") or []
            preset_txt = f" | presets: {', '.join(presets)}" if presets else ""
            typer.echo(
                f"  {name:24s} [{entry.get('kind', '?')}] {entry.get('description', '')}{preset_txt}"
            )


@app.command()
def analyze(
    ctx: typer.Context,
    wav_path: Annotated[Path, typer.Argument(help="Path to a WAV file to analyze.")],
    json_out: Annotated[
        bool, typer.Option("--json", help="Print JSON report instead of summary text.")
    ] = False,
    compact: CompactOption = False,
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Optional path to write report.json."),
    ] = None,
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
    reference: Annotated[
        Path | None,
        typer.Option(
            "--reference",
            help="Reference WAV file to compare tonal balance, loudness, and stereo against.",
        ),
    ] = None,
    genre: Annotated[
        str | None,
        typer.Option(
            "--genre",
            help="Genre palette name (e.g. rock, electronic, orchestral) to compare against.",
        ),
    ] = None,
    pitch: Annotated[
        bool,
        typer.Option(
            "--pitch",
            help=(
                "Enable lightweight pitch/tuner (f0/cents) and coarse key/BPM estimation "
                "(no librosa); use --musical for full beat/onset/key analysis."
            ),
        ),
    ] = False,
    musical: Annotated[
        bool,
        typer.Option(
            "--musical",
            help=(
                "Enable full musical analysis (tempo/BPM, beat grid, key/mode, and onsets "
                "via lazily imported librosa)."
            ),
        ),
    ] = False,
    musical_events: Annotated[
        str,
        typer.Option(
            "--musical-events",
            help="Event array serialization for --musical JSON: full, summary, or none.",
        ),
    ] = "summary",
    max_events: Annotated[
        int,
        typer.Option(
            "--max-events",
            min=0,
            help="Maximum beats/onsets to emit when --musical-events=summary.",
        ),
    ] = 64,
    plot_spectrogram: Annotated[
        Path | None,
        typer.Option(
            "--plot-spectrogram",
            help="Optional PNG output path for a zero-dependency spectrogram plot.",
        ),
    ] = None,
    plot_waveform: Annotated[
        Path | None,
        typer.Option(
            "--plot-waveform",
            help="Optional PNG/SVG output path for a zero-dependency waveform plot.",
        ),
    ] = None,
    plot_loudness: Annotated[
        Path | None,
        typer.Option(
            "--plot-loudness",
            help="Optional SVG output path for a zero-dependency loudness curve plot.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "-f", "--force", help="Overwrite existing plot output files if present."
        ),
    ] = False,
) -> None:
    """Run deterministic AudioAnalyzer metering on a WAV file."""
    from vibewhl.core.analysis import (
        _validate_curve_options,
        analyze_audio,
        compare_reports,
        compare_to_reference,
    )

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    try:
        _validate_curve_options(curve_mode)
    except ValueError as exc:
        raise CLIInvalidArgumentError(
            str(exc),
            hint="Use --curve-mode with one of: full, downsampled, none.",
            valid_values=["full", "downsampled", "none"],
        ) from exc

    musical_events_norm = musical_events.strip().lower()
    if musical_events_norm not in ("full", "summary", "none"):
        raise CLIInvalidArgumentError(
            f"Invalid --musical-events value '{musical_events}'.",
            hint="Use --musical-events with one of: full, summary, none.",
            valid_values=["full", "summary", "none"],
        )

    active_modes = sum(x is not None for x in (compare, reference, genre))
    if active_modes > 1:
        raise CLIInvalidArgumentError(
            "Options --compare, --reference, and --genre are mutually exclusive.",
            hint="Pass at most one of --compare, --reference, or --genre.",
        )

    if not wav_path.exists():
        raise AssetNotFoundError(
            f"Audio file not found: {wav_path}", path=str(wav_path)
        )

    if compare is not None and not compare.exists():
        raise AssetNotFoundError(
            f"Baseline file not found: {compare}", path=str(compare)
        )
    if reference is not None and not reference.exists():
        raise AssetNotFoundError(
            f"Reference file not found: {reference}", path=str(reference)
        )

    for _plot_path, _allowed_exts, _plot_kind in (
        (plot_spectrogram, (".png",), "spectrogram"),
        (plot_waveform, (".png", ".svg"), "waveform"),
        (plot_loudness, (".svg",), "loudness"),
    ):
        if _plot_path is None:
            continue
        _ext = _plot_path.suffix.lower()
        if _ext and _ext not in _allowed_exts:
            raise CLIInvalidArgumentError(
                f"Plot output '{_plot_path}' has unsupported extension '{_ext}' for {_plot_kind}.",
                hint=f"Use one of: {', '.join(_allowed_exts)}.",
                valid_values=list(_allowed_exts),
            )
        if _plot_path.exists() and not force:
            raise FileExistsError(
                f"Plot output file already exists: {_plot_path}. Pass --force to overwrite."
            )

    with _suppress_native_stderr(use_json):
        report = analyze_audio(wav_path, include_pitch=pitch)
        musical_report = None
        if musical:
            from vibewhl.core.musical_analysis import analyze_musical

            musical_report = analyze_musical(wav_path)

    generated_plots: dict[str, str] = {}
    if (
        plot_spectrogram is not None
        or plot_waveform is not None
        or plot_loudness is not None
    ):
        from vibewhl.core.plotting import (
            render_loudness_svg,
            render_spectrogram_png,
            render_waveform_png,
            render_waveform_svg,
        )
        from vibewhl.core.stream import read_audio_file

        plot_buf = read_audio_file(wav_path)
        if plot_spectrogram is not None:
            render_spectrogram_png(plot_buf, plot_spectrogram)
            generated_plots["spectrogram"] = str(plot_spectrogram)
        if plot_waveform is not None:
            if plot_waveform.suffix.lower() == ".svg":
                render_waveform_svg(plot_buf, plot_waveform)
            else:
                render_waveform_png(plot_buf, plot_waveform)
            generated_plots["waveform"] = str(plot_waveform)
        if plot_loudness is not None:
            render_loudness_svg(plot_buf, plot_loudness)
            generated_plots["loudness"] = str(plot_loudness)

    compact_json = _is_compact(ctx)
    if reference is not None or genre is not None:
        with _suppress_native_stderr(use_json):
            comp = compare_to_reference(report, reference=reference, genre=genre)
        comp_dict = comp.to_dict(curve_mode=curve_mode)  # type: ignore[arg-type]
        if pitch:
            comp_dict["pitch"] = {
                "f0_hz": report.f0_hz,
                "nearest_midi_note": report.nearest_midi_note,
                "cents_deviation": report.cents_deviation,
                "pitch_confidence": report.pitch_confidence,
                "musical_key": report.musical_key,
                "estimated_bpm": report.estimated_bpm,
            }
        if musical_report is not None:
            comp_dict["musical"] = musical_report.to_dict(
                event_mode=musical_events_norm,  # type: ignore[arg-type]
                max_events=max_events,
            )
        if output is not None:
            comp_json = (
                json.dumps(comp_dict, separators=(",", ":"), allow_nan=False)
                if compact_json
                else json.dumps(comp_dict, indent=2, allow_nan=False)
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(comp_json + "\n", encoding="utf-8")
        if use_json:
            _emit_json(comp_dict, compact=compact_json)
        else:
            text = comp.summary_text()
            if pitch and (
                report.f0_hz is not None
                or report.musical_key is not None
                or report.estimated_bpm is not None
            ):
                pitch_line = [
                    line
                    for line in report.summary_text().splitlines()
                    if line.startswith("  Pitch/Key:")
                ]
                if pitch_line:
                    text = text + "\n" + pitch_line[0]
            if musical_report is not None:
                text = text + "\n" + musical_report.summary_text()
            typer.echo(text)
        return

    if compare is not None:
        if compare.suffix.lower() == ".json":
            try:
                baseline_data = json.loads(compare.read_text(encoding="utf-8"))
                diff = compare_reports(baseline_data, report)
            except (
                OSError,
                json.JSONDecodeError,
                ValueError,
                TypeError,
                KeyError,
            ) as exc:
                raise DSPExecutionError(
                    f"Failed to load baseline report {compare}: {exc}"
                ) from exc
        else:
            with _suppress_native_stderr(use_json):
                baseline_report = analyze_audio(compare)
            diff = compare_reports(baseline_report, report)

        diff_dict = diff.to_dict()
        if musical_report is not None:
            diff_dict["musical"] = musical_report.to_dict(
                event_mode=musical_events_norm,  # type: ignore[arg-type]
                max_events=max_events,
            )
        if output is not None:
            diff_json = (
                json.dumps(diff_dict, separators=(",", ":"), allow_nan=False)
                if compact_json
                else json.dumps(diff_dict, indent=2, allow_nan=False)
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(diff_json + "\n", encoding="utf-8")
        if use_json:
            _emit_json(diff_dict, compact=compact_json)
        else:
            text_out = diff.summary_text()
            if musical_report is not None:
                text_out = text_out + "\n" + musical_report.summary_text()
            typer.echo(text_out)
        return

    report_dict = report.to_dict(curve_mode=curve_mode)  # type: ignore[arg-type]
    if generated_plots:
        report_dict["plots"] = generated_plots
    if musical_report is not None:
        report_dict["musical"] = musical_report.to_dict(
            event_mode=musical_events_norm,  # type: ignore[arg-type]
            max_events=max_events,
        )
        report_json = (
            json.dumps(report_dict, separators=(",", ":"), allow_nan=False)
            if compact_json
            else json.dumps(report_dict, indent=2, allow_nan=False)
        )
        text_out = report.summary_text() + "\n" + musical_report.summary_text()
    else:
        report_json = report.to_json(curve_mode=curve_mode, compact=compact_json)  # type: ignore[arg-type]
        text_out = report.summary_text()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report_json + "\n", encoding="utf-8")
    if use_json:
        _emit_json(report_dict, compact=compact_json)
    else:
        typer.echo(text_out)


def _discover_session_safely(
    ns: dict[str, Any],
    script_resolved: Path,
    *,
    capture_stdout: bool = False,
    debug: bool = False,
) -> tuple[Any, str]:
    """Discover a Session from a script namespace, wrapping factory errors in CLIScriptError."""
    captured = ""
    try:
        with _script_asset_resolver_ctx(script_resolved):
            if capture_stdout:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    session = _discover_session_from_namespace(ns)
                captured = buf.getvalue()
            else:
                session = _discover_session_from_namespace(ns)
    except CLIInvalidArgumentError:
        raise
    except Exception as exc:
        if debug:
            raise
        err_file, err_line = _extract_script_location(exc, script_resolved)
        raise CLIScriptError(
            exc,
            script_path=script_resolved,
            file=err_file,
            line=err_line,
        ) from exc
    return session, captured


def _load_session_from_script_with_stdout(
    script_path: Path,
    *,
    capture_stdout: bool = False,
    debug: bool = False,
    trace_assets: bool = False,
    audit_assets: bool = False,
    asset_records_out: list[Any] | None = None,
) -> tuple[Any, str]:
    """Load a vibewhl.Session from a Python script and return ``(session, captured_stdout)``."""
    from vibewhl.core._asset_resolver import (
        MANIFEST_FILENAME,
        asset_resolver_context,
    )

    script_resolved = script_path.resolve()
    adjacent_manifest = script_resolved.parent / MANIFEST_FILENAME
    manifest_arg: Path | None = (
        adjacent_manifest if adjacent_manifest.is_file() else None
    )
    with asset_resolver_context(
        manifest_path=manifest_arg,
        base_dir=script_resolved.parent,
        trace=trace_assets,
        audit=audit_assets,
    ) as resolver_state:
        ns, captured_stdout = _run_user_script(
            script_resolved,
            run_name="_vibewhl_user_session",
            capture_stdout=capture_stdout,
            debug=debug,
        )
        session, extra_stdout = _discover_session_safely(
            ns,
            script_resolved,
            capture_stdout=capture_stdout,
            debug=debug,
        )
        if asset_records_out is not None:
            asset_records_out.extend(resolver_state.records)
    captured_stdout += extra_stdout
    if session is not None:
        return session, captured_stdout
    raise ParameterValidationError(
        f"Script '{script_path}' must define a `session` Session instance or a "
        "`build_session()` / `create_session()` function returning a Session."
    )


def _load_session_from_script(
    script_path: Path,
    *,
    debug: bool = False,
) -> Any:
    """Load a vibewhl.Session from a Python script defining `session` or `build_session()`."""
    session, _ = _load_session_from_script_with_stdout(
        script_path, capture_stdout=False, debug=debug
    )
    return session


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
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate inputs and session without writing the .dawproject file.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f", "--force", help="Overwrite existing output file if present."
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Export a vibewhl Session to a .dawproject v1.0 archive."""
    from vibewhl.assembly.dawproject import export_dawproject, import_dawproject

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    state = _get_cli_state(ctx)
    debug_active = state.debug or _env_debug_enabled()
    if not source.exists():
        raise AssetNotFoundError(f"Source file not found: {source}", path=str(source))
    if output.exists() and not force:
        raise CLIInvalidArgumentError(
            f"Output file already exists: {output}. Pass --force to overwrite."
        )

    captured_stdout = ""
    if source.suffix.lower() == ".dawproject":
        session, _ = import_dawproject(source)
    else:
        session, captured_stdout = _load_session_from_script_with_stdout(
            source, capture_stdout=use_json, debug=debug_active
        )
    if dry_run:
        if use_json:
            dry_payload: dict[str, Any] = {
                "dry_run": True,
                "source": str(source),
                "output": str(output),
                "title": session.title,
                "track_count": len(session.tracks),
                "bus_count": len(session.buses),
            }
            if captured_stdout:
                dry_payload["script_stdout"] = captured_stdout
            _emit_json(dry_payload)
            return
        typer.echo(
            f"[dry-run] Would export '{session.title}' ({len(session.tracks)} tracks, "
            f"{len(session.buses)} buses) to {output}"
        )
        return
    report = export_dawproject(session, output)

    if use_json:
        daw_payload: dict[str, Any] = {
            "source": str(source),
            "output": str(output),
            "report": _serialize_interchange_report(report),
        }
        if captured_stdout:
            daw_payload["script_stdout"] = captured_stdout
        _emit_json(daw_payload)
        return

    typer.echo(f"Exported: {output}")
    typer.echo(report.summary())


@app.command("render-queue")
def render_queue_cmd(
    ctx: typer.Context,
    manifest: Annotated[
        Path,
        typer.Argument(help="Path to a YAML or JSON render queue manifest file."),
    ],
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", help="Number of isolated worker processes."),
    ] = 1,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", help="Stop on first failed job."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate all queued jobs without rendering."),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON summary."),
    ] = False,
    compact: CompactOption = False,
) -> None:
    """Execute a declarative YAML/JSON batch render queue with isolated workers."""
    from vibewhl.assembly.render_queue import RenderQueue

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    queue = RenderQueue.from_manifest(manifest)
    summary = queue.run(max_workers=workers, fail_fast=fail_fast, dry_run=dry_run)
    if use_json:
        _emit_json(summary.to_dict())
    else:
        typer.echo(
            f"Render queue complete: {summary.succeeded}/{summary.total} succeeded, {summary.failed} failed."
        )
        for item in summary.results:
            detail = ", ".join(item.outputs) if item.outputs else (item.error or "ok")
            typer.echo(
                f"  [{item.status}] {item.name} ({item.duration_sec:.2f}s): {detail}"
            )
    if not summary.ok:
        raise typer.Exit(code=int(CLIExitCode.RUNTIME_ERROR))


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
    scaffold: Annotated[
        Path | None,
        typer.Option(
            "--scaffold",
            help="Optional directory to scaffold a runnable offline Session script referencing the archive.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate archive and preflight checks without writing output or scaffold files.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f",
            "--force",
            help="Overwrite existing output or scaffold files if present.",
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Import a .dawproject v1.0 archive into a vibewhl Session and print compatibility summary."""
    from vibewhl.assembly.dawproject import import_dawproject

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if not archive.exists():
        raise AssetNotFoundError(f"Archive not found: {archive}", path=str(archive))
    if output is not None and output.exists() and not force:
        raise CLIInvalidArgumentError(
            f"Output file already exists: {output}. Pass --force to overwrite."
        )
    if scaffold is not None and (scaffold / "song.py").exists() and not force:
        raise CLIInvalidArgumentError(
            f"Scaffold file already exists: {scaffold / 'song.py'}. Pass --force to overwrite."
        )

    session, report = import_dawproject(archive)

    if dry_run:
        if use_json:
            dry_imp_payload: dict[str, Any] = {
                "dry_run": True,
                "archive": str(archive),
                "output": str(output) if output is not None else None,
                "scaffold": str(scaffold) if scaffold is not None else None,
                "title": session.title,
                "bpm": session.bpm,
                "bars": session.bars,
                "track_count": len(session.tracks),
                "bus_count": len(session.buses),
                "report": _serialize_interchange_report(report),
            }
            _emit_json(dry_imp_payload)
            return
        typer.echo(
            f"[dry-run] Would import '{session.title}': {len(session.tracks)} tracks, "
            f"{len(session.buses)} buses, {session.bpm:g} BPM, {session.bars:g} bars"
        )
        return

    scaffold_info: dict[str, Any] | None = None
    if scaffold is not None:
        from vibewhl.cli_templates import scaffold_from_source

        scaffold_info = scaffold_from_source(
            archive, scaffold, force=force, filename="song.py"
        )
        if not use_json:
            typer.echo(f"Scaffolded project: {scaffold_info['script_path']}")

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(session.inspect(), indent=2) + "\n", encoding="utf-8"
        )
        if not use_json:
            typer.echo(f"Wrote session inspection: {output}")

    if use_json:
        payload: dict[str, Any] = {
            "archive": str(archive),
            "output": str(output) if output is not None else None,
            "title": session.title,
            "bpm": session.bpm,
            "bars": session.bars,
            "track_count": len(session.tracks),
            "bus_count": len(session.buses),
            "report": _serialize_interchange_report(report),
        }
        if scaffold_info is not None:
            payload["scaffold"] = scaffold_info
        _emit_json(payload)
        return

    typer.echo(
        f"Imported '{session.title}': {len(session.tracks)} tracks, "
        f"{len(session.buses)} buses, {session.bpm:g} BPM, {session.bars:g} bars"
    )
    typer.echo(report.summary())


@app.command("collect")
def collect_cmd(
    ctx: typer.Context,
    script: Annotated[
        Path,
        typer.Argument(
            help="Path to a Python script defining `session` or `build_session()`."
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            help="Output directory for the portable Session bundle.",
        ),
    ],
    asset_types: Annotated[
        list[str] | None,
        typer.Option(
            "--type",
            help="Filter collected asset types (repeatable, e.g. --type audio --type ir).",
        ),
    ] = None,
    no_copy_script: Annotated[
        bool,
        typer.Option(
            "--no-copy-script",
            help="Do not copy the session script into the bundle directory.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview discovered assets and planned bundle paths without copying files.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f",
            "--force",
            help="Overwrite an existing vibewhl.assets.json bundle in --out.",
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Collect a session script and all referenced external assets into a portable bundle."""
    from vibewhl.assembly.asset_bundle import MANIFEST_FILENAME, collect_session_assets
    from vibewhl.core.errors import AssetNotFoundError

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if not script.is_file():
        raise AssetNotFoundError(f"Script not found: {script}", path=str(script))
    existing_manifest = out / MANIFEST_FILENAME
    if existing_manifest.exists() and not force and not dry_run:
        raise FileExistsError(
            f"Bundle manifest already exists: {existing_manifest}. Pass --force to overwrite."
        )

    traced_records: list[Any] = []
    session, _ = _load_session_from_script_with_stdout(
        script,
        capture_stdout=use_json,
        debug=_get_cli_state(ctx).debug,
        trace_assets=True,
        audit_assets=True,
        asset_records_out=traced_records,
    )
    result = collect_session_assets(
        session,
        out,
        script_path=script,
        include_types=asset_types or None,
        copy_script=not no_copy_script,
        traced_records=traced_records,
        dry_run=dry_run,
    )
    if use_json:
        _emit_json(result)
        return
    prefix = "[dry-run] " if dry_run else ""
    typer.echo(
        f"{prefix}Collected {len(result['collected'])} asset(s) into {result['out_dir']} "
        f"(manifest: {result['manifest_path']})"
    )
    if result["missing"]:
        typer.echo(f"Missing assets ({len(result['missing'])}):")
        for m in result["missing"]:
            typer.echo(f"  - {m['original_path']} ({m['type']})")


@app.command("relink")
def relink_cmd(
    ctx: typer.Context,
    target: Annotated[
        Path,
        typer.Argument(
            help="Path to vibewhl.assets.json or a session directory containing it."
        ),
    ],
    search_dir: Annotated[
        list[Path],
        typer.Option(
            "--search-dir",
            "-s",
            help="Directory to scan recursively for moved assets (repeatable).",
        ),
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview relinked paths without modifying vibewhl.assets.json.",
        ),
    ] = False,
    allow_external_paths: Annotated[
        bool,
        typer.Option(
            "--allow-external-paths",
            help=(
                "Write external absolute paths into vibewhl.assets.json instead of "
                "copying relinked assets into the bundle directory."
            ),
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f",
            "--force",
            help="Allow overwriting existing manifest entries when relinking.",
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Relink missing assets in vibewhl.assets.json by SHA-256 hash or filename."""
    from vibewhl.assembly.asset_bundle import relink_session_assets

    _ = force
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    result = relink_session_assets(
        target,
        search_dir,
        dry_run=dry_run,
        allow_external_paths=allow_external_paths,
    )
    if use_json:
        _emit_json(result)
        return
    prefix = "[dry-run] " if dry_run else ""
    typer.echo(
        f"{prefix}Relink summary: {len(result['already_ok'])} ok, "
        f"{len(result['relinked'])} relinked, "
        f"{len(result['still_missing'])} missing"
    )
    for item in result["relinked"]:
        typer.echo(
            f"  [relinked:{item['match_method']}] {item['original_path']} -> {item['new_path']}"
        )
    for item in result["still_missing"]:
        typer.echo(f"  [missing] {item['original_path']}")


def _validate_readable_audio_file(path: Path) -> None:
    """Verify ``path`` exists and has a valid readable audio header."""
    if not path.is_file():
        raise AssetNotFoundError(f"Audio file not found: {path}", path=str(path))
    from vibewhl.core.stream import AudioStreamReader

    with AudioStreamReader(path):
        pass


@app.command(name="separate-stems")
def separate_stems_cmd(
    ctx: typer.Context,
    audio_path: Annotated[
        Path,
        typer.Argument(help="Path to input WAV/audio file to separate into stems."),
    ],
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", "-o", help="Directory to write separated stem WAVs."),
    ] = Path("stems_out"),
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Stem mode: 2stem, 4stem, or 6stem."),
    ] = "4stem",
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Backend: dsp, librosa, or neural."),
    ] = "dsp",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned stem WAV paths without running separation or writing files.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f", "--force", help="Overwrite existing stem WAV files in --out-dir."
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Separate an audio file into 2, 4, or 6 stereo WAV stems."""
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.stems import (
        STEM_MODES,
        get_stem_backend,
        separate_stems,
    )

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if mode not in STEM_MODES:
        raise CLIInvalidArgumentError(
            f"Unsupported stem mode '{mode}'.",
            hint="Choose one of: 2stem, 4stem, 6stem.",
            valid_values=sorted(STEM_MODES),
        )
    # Validate backend early before reading/writing files.
    get_stem_backend(backend)
    _validate_readable_audio_file(audio_path)
    planned_stems = {s: str(out_dir / f"{s}.wav") for s in STEM_MODES[mode]}
    if not force:
        existing = [Path(p) for p in planned_stems.values() if Path(p).exists()]
        if existing:
            raise FileExistsError(
                f"Output stem file already exists: {existing[0]}. Pass --force to overwrite."
            )
    if dry_run:
        payload: dict[str, Any] = {
            "dry_run": True,
            "input": str(audio_path),
            "out_dir": str(out_dir),
            "mode": mode,
            "backend": backend,
            "stems": planned_stems,
        }
        if use_json:
            _emit_json(payload)
            return
        typer.echo(
            f"[dry-run] Would separate {len(planned_stems)} stems ({mode}, backend={backend}) into {out_dir}"
        )
        return

    with _suppress_native_stderr(use_json):
        buf = AudioBuffer.load_wav(audio_path)
    res = separate_stems(buf, mode=cast(Any, mode), backend=backend)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for stem_name, stem_buf in res.stems.items():
        p = out_dir / f"{stem_name}.wav"
        stem_buf.save_wav(p)
        written[stem_name] = str(p)
    payload = {
        "input": str(audio_path),
        "out_dir": str(out_dir),
        "mode": res.mode,
        "backend": res.backend,
        "stems": written,
    }
    if use_json:
        _emit_json(payload)
        return
    typer.echo(
        f"Separated {len(written)} stems ({res.mode}, backend={res.backend}) into {out_dir}"
    )


@app.command(name="replace-drums")
def replace_drums_cmd(
    ctx: typer.Context,
    audio_path: Annotated[
        Path,
        typer.Argument(help="Path to input drum WAV file."),
    ],
    out_path: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output WAV file path."),
    ] = Path("drums_replaced.wav"),
    kit: Annotated[
        str,
        typer.Option("--kit", "-k", help="DrumSynth kit preset name."),
    ] = "808",
    bpm: Annotated[
        float,
        typer.Option("--bpm", help="Tempo in BPM."),
    ] = 120.0,
    dry_wet: Annotated[
        float,
        typer.Option("--dry-wet", help="Dry/wet blend (0.0=dry, 1.0=100% replaced)."),
    ] = 1.0,
    phase_align: Annotated[
        bool,
        typer.Option(
            "--phase-align", help="Phase-align replacement hits against dry hits."
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned output path and validate parameters without writing audio.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f", "--force", help="Overwrite existing output WAV file at --out."
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Detect drum transients and replace/double them using a DrumSynth kit."""
    from vibewhl.assembly.drum_replace import replace_drums
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.instruments.drum_synth import DrumSynth

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        raise CLIInvalidArgumentError(
            f"BPM must be finite and > 0, got {bpm}.",
            hint="Pass a positive --bpm value such as 120.0.",
        )
    if not math.isfinite(float(dry_wet)) or not (0.0 <= float(dry_wet) <= 1.0):
        raise CLIInvalidArgumentError(
            f"dry_wet must be finite and in [0.0, 1.0], got {dry_wet}.",
            hint="Pass a --dry-wet value between 0.0 and 1.0.",
        )
    _validate_readable_audio_file(audio_path)
    inst = DrumSynth(name=kit)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Pass --force to overwrite."
        )
    if dry_run:
        dry_payload: dict[str, Any] = {
            "dry_run": True,
            "input": str(audio_path),
            "output": str(out_path),
            "kit": kit,
            "bpm": bpm,
            "dry_wet": dry_wet,
            "phase_align": phase_align,
            "would_overwrite": out_path.exists(),
        }
        if use_json:
            _emit_json(dry_payload)
            return
        typer.echo(
            f"[dry-run] Would replace drums in {audio_path} using kit '{kit}' -> {out_path}"
        )
        return

    with _suppress_native_stderr(use_json):
        buf = AudioBuffer.load_wav(audio_path)
    res = replace_drums(
        buf,
        inst,
        bpm=bpm,
        dry_wet=dry_wet,
        phase_align=phase_align,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_audio = res.audio
    if out_audio.peak_dbfs() > -0.1:
        out_audio = out_audio.normalize(target_dbfs=-0.5)
    out_audio.save_wav(out_path)
    payload = {
        "input": str(audio_path),
        "output": str(out_path),
        "kit": kit,
        "bpm": bpm,
        "dry_wet": dry_wet,
        "phase_align": phase_align,
        "hits_detected": len(res.analysis.hits),
        "counts_by_class": dict(res.analysis.counts_by_class()),
    }
    if use_json:
        _emit_json(payload)
        return
    typer.echo(
        f"Replaced {len(res.analysis.hits)} drum hits using kit '{kit}' -> {out_path}"
    )


@app.command(name="extract-groove")
def extract_groove_cmd(
    ctx: typer.Context,
    source_path: Annotated[
        Path,
        typer.Argument(help="Path to input audio file or MIDI (.mid) file."),
    ],
    out_path: Annotated[
        Path | None,
        typer.Option(
            "--out", "-o", help="Optional output JSON path for GrooveTemplate."
        ),
    ] = None,
    bpm: Annotated[
        float,
        typer.Option("--bpm", help="Tempo in BPM for transient grid alignment."),
    ] = 120.0,
    grid_beats: Annotated[
        float,
        typer.Option(
            "--grid-beats", help="Groove grid spacing in beats (default 0.25 = 16th)."
        ),
    ] = 0.25,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for the extracted GrooveTemplate."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate inputs and preview planned output without extracting groove.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("-f", "--force", help="Overwrite existing output file at --out."),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Extract a reusable GrooveTemplate from an audio drum loop or MIDI file."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if not math.isfinite(float(bpm)) or float(bpm) <= 0.0:
        raise CLIInvalidArgumentError(
            f"BPM must be positive, got {bpm}.",
            hint="Pass a positive --bpm value such as 120.0.",
        )
    if not math.isfinite(float(grid_beats)) or float(grid_beats) <= 0.0:
        raise CLIInvalidArgumentError(
            f"grid_beats must be positive, got {grid_beats}.",
            hint="Pass a positive --grid-beats value such as 0.25.",
        )
    if not source_path.is_file():
        raise AssetNotFoundError(
            f"Source file not found: {source_path}", path=str(source_path)
        )
    if source_path.suffix.lower() not in (".mid", ".midi"):
        _validate_readable_audio_file(source_path)
    if out_path is not None and out_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Pass --force to overwrite."
        )
    groove_name = name or source_path.stem
    if dry_run:
        dry_payload: dict[str, Any] = {
            "dry_run": True,
            "input": str(source_path),
            "output": str(out_path) if out_path is not None else None,
            "name": groove_name,
            "bpm": bpm,
            "grid_beats": grid_beats,
            "would_overwrite": bool(out_path is not None and out_path.exists()),
        }
        if use_json:
            _emit_json(dry_payload)
            return
        typer.echo(
            f"[dry-run] Would extract groove '{groove_name}' from {source_path} -> {out_path or 'stdout'}"
        )
        return

    from vibewhl.theory.events import NoteEvent
    from vibewhl.theory.groove import extract_groove

    if source_path.suffix.lower() in (".mid", ".midi"):
        from vibewhl.core.midi_io import import_midi

        midi_data = import_midi(source_path)
        notes = [n for trk_notes in midi_data.tracks.values() for n in trk_notes]
    else:
        from vibewhl.core.buffer import AudioBuffer
        from vibewhl.core.stems import analyze_drum_transients

        with _suppress_native_stderr(use_json):
            buf = AudioBuffer.load_wav(source_path)
        analysis = analyze_drum_transients(buf, bpm=bpm)
        notes = [
            NoteEvent(
                pitch=h.midi_note,
                start_beat=max(0.0, h.beat),
                duration_beats=0.25,
                velocity=max(1, min(127, h.velocity)),
            )
            for h in analysis.hits
        ]

    groove = extract_groove(notes, name=groove_name, grid_beats=grid_beats)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            groove.to_json(compact=_is_compact(ctx)) + "\n", encoding="utf-8"
        )

    payload: dict[str, Any] = {
        "input": str(source_path),
        "output": str(out_path) if out_path is not None else None,
        "note_count": len(notes),
        "groove": groove.to_dict(),
    }
    if use_json:
        _emit_json(payload)
        return
    typer.echo(
        f"Extracted groove '{groove.name}' from {len(notes)} hits"
        + (f" -> {out_path}" if out_path is not None else "")
    )


@app.command(name="warp")
def warp_cmd(
    ctx: typer.Context,
    audio_path: Annotated[
        Path,
        typer.Argument(help="Path to input audio file."),
    ],
    out_path: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output warped WAV file path."),
    ] = Path("warped.wav"),
    source_bpm: Annotated[
        float,
        typer.Option("--source-bpm", help="Original tempo of the input audio in BPM."),
    ] = 120.0,
    target_bpm: Annotated[
        float,
        typer.Option("--target-bpm", help="Target tempo in BPM."),
    ] = 120.0,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            "-m",
            help="Warp algorithm mode (beats, tones, texture, repitch, complex, complex_pro).",
        ),
    ] = "complex",
    pitch_semitones: Annotated[
        float,
        typer.Option(
            "--pitch-semitones",
            help="Optional pitch shift in semitones applied after time-stretching.",
        ),
    ] = 0.0,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate parameters and preview planned output without writing audio.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "-f", "--force", help="Overwrite existing output WAV file at --out."
        ),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Time-stretch and optionally pitch-shift an audio file to a target BPM."""
    from vibewhl.core.warp import (
        VALID_WARP_MODES,
        pitch_shift_buffer,
        time_stretch_buffer,
        validate_warp_mode,
    )

    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    if (
        not math.isfinite(float(source_bpm))
        or float(source_bpm) <= 0.0
        or not math.isfinite(float(target_bpm))
        or float(target_bpm) <= 0.0
    ):
        raise CLIInvalidArgumentError(
            f"source_bpm and target_bpm must be positive (got {source_bpm}, {target_bpm}).",
            hint="Pass positive BPM values such as --source-bpm 120 --target-bpm 128.",
        )
    if not math.isfinite(float(pitch_semitones)):
        raise CLIInvalidArgumentError(
            f"pitch_semitones must be finite, got {pitch_semitones}.",
            hint="Pass a finite --pitch-semitones value.",
        )
    try:
        warp_mode = validate_warp_mode(mode)
    except ValueError as exc:
        raise CLIInvalidArgumentError(
            str(exc),
            hint="Choose one of the valid warp modes.",
            valid_values=list(VALID_WARP_MODES),
        ) from exc
    _validate_readable_audio_file(audio_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Pass --force to overwrite."
        )
    rate = float(target_bpm) / float(source_bpm)
    if dry_run:
        dry_payload: dict[str, Any] = {
            "dry_run": True,
            "input": str(audio_path),
            "output": str(out_path),
            "source_bpm": source_bpm,
            "target_bpm": target_bpm,
            "rate": rate,
            "mode": warp_mode,
            "pitch_semitones": pitch_semitones,
            "would_overwrite": out_path.exists(),
        }
        if use_json:
            _emit_json(dry_payload)
            return
        typer.echo(
            f"[dry-run] Would warp {audio_path} ({source_bpm} -> {target_bpm} BPM, mode={warp_mode}) -> {out_path}"
        )
        return

    from vibewhl.core.buffer import AudioBuffer

    with _suppress_native_stderr(use_json):
        buf = AudioBuffer.load_wav(audio_path)
    warped = time_stretch_buffer(buf, rate=rate, mode=warp_mode)
    if abs(pitch_semitones) > 1e-6:
        warped = pitch_shift_buffer(warped, semitones=pitch_semitones)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    warped.save_wav(out_path)

    payload: dict[str, Any] = {
        "input": str(audio_path),
        "output": str(out_path),
        "source_bpm": source_bpm,
        "target_bpm": target_bpm,
        "rate": rate,
        "mode": warp_mode,
        "pitch_semitones": pitch_semitones,
        "duration_seconds": warped.duration_seconds,
        "sample_rate": warped.sample_rate,
    }
    if use_json:
        _emit_json(payload)
        return
    typer.echo(
        f"Warped {audio_path} ({source_bpm} -> {target_bpm} BPM, mode={warp_mode}) -> {out_path}"
    )


@app.command(name="reverse-engineer")
def reverse_engineer_cmd(
    ctx: typer.Context,
    audio_path: Annotated[
        Path,
        typer.Argument(help="Path to reference audio file."),
    ],
    stems_dir: Annotated[
        Path | None,
        typer.Option(
            "--stems-dir",
            help="Optional directory of stem WAV files to reverse-engineer a mixing graph against the reference.",
        ),
    ] = None,
    out_path: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Optional output JSON report path."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate inputs and preview planned analysis without running optimization.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("-f", "--force", help="Overwrite existing output file at --out."),
    ] = False,
    json_out: JsonOutOption = False,
    compact: CompactOption = False,
) -> None:
    """Analyze reference timbre/stereo metrics or reverse-engineer a stem mix graph."""
    use_json = _enable_json_if_requested(ctx, json_out, compact=compact)
    _validate_readable_audio_file(audio_path)
    if stems_dir is not None:
        if not stems_dir.is_dir():
            raise AssetNotFoundError(
                f"Stems directory not found: {stems_dir}", path=str(stems_dir)
            )
        if not list(stems_dir.glob("*.wav")):
            raise AssetNotFoundError(
                f"No .wav stem files found in {stems_dir}", path=str(stems_dir)
            )
    if out_path is not None and out_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Pass --force to overwrite."
        )
    if dry_run:
        dry_payload: dict[str, Any] = {
            "dry_run": True,
            "input": str(audio_path),
            "stems_dir": str(stems_dir) if stems_dir is not None else None,
            "output": str(out_path) if out_path is not None else None,
            "mode": "mix_graph" if stems_dir is not None else "reference_timbre",
            "would_overwrite": bool(out_path is not None and out_path.exists()),
        }
        if use_json:
            _emit_json(dry_payload)
            return
        typer.echo(
            f"[dry-run] Would reverse-engineer {audio_path} ({dry_payload['mode']})"
        )
        return

    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.reverse_engineer import (
        analyze_reference_timbre,
        reverse_engineer_mix,
        stereo_metrics,
    )

    with _suppress_native_stderr(use_json):
        ref_buf = AudioBuffer.load_wav(audio_path)

    if stems_dir is not None:
        stem_files = sorted(stems_dir.glob("*.wav"))
        if not stem_files:
            raise AssetNotFoundError(
                f"No .wav stem files found in {stems_dir}", path=str(stems_dir)
            )
        with _suppress_native_stderr(use_json):
            stems = {p.stem: AudioBuffer.load_wav(p) for p in stem_files}
        re_res = reverse_engineer_mix(stems, ref_buf)
        payload: dict[str, Any] = {
            "input": str(audio_path),
            "stems_dir": str(stems_dir),
            "output": str(out_path) if out_path is not None else None,
            "mode": "mix_graph",
            "result": re_res.to_dict(),
        }
    else:
        with _suppress_native_stderr(use_json):
            timbre = analyze_reference_timbre(ref_buf)
        stereo = stereo_metrics(ref_buf)
        payload = {
            "input": str(audio_path),
            "output": str(out_path) if out_path is not None else None,
            "mode": "reference_timbre",
            "timbre": timbre,
            "stereo": stereo,
        }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_json = (
            json.dumps(
                payload, separators=(",", ":"), default=_json_default, allow_nan=False
            )
            if _is_compact(ctx)
            else json.dumps(payload, indent=2, default=_json_default, allow_nan=False)
        )
        out_path.write_text(raw_json + "\n", encoding="utf-8")

    if use_json:
        _emit_json(payload)
        return
    typer.echo(
        f"Reverse-engineered {audio_path} ({payload['mode']})"
        + (f" -> {out_path}" if out_path is not None else "")
    )


from vibewhl.cli_interchange import (
    register_interchange_commands as _register_interchange_commands,
)

_register_interchange_commands(app, cli=sys.modules[__name__])

if __name__ == "__main__":
    app()
