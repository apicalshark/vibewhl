"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import functools
import inspect
import json
import platform
import shutil
import sys
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any, Literal, ParamSpec, Self, TextIO, TypeVar

import typer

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
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    ensure_genre_banks,
    get_genre_palette,
    plan_genre_banks,
)

_DEFAULT_SOUNDFONT = DEFAULT_SOUNDFONT

P = ParamSpec("P")
R = TypeVar("R")

_CLI_STATE: dict[str, bool] = {"debug": False}


def _is_cli_handled_exception(exc: BaseException) -> bool:
    if isinstance(exc, (ValueError, zipfile.BadZipFile, OSError, RuntimeError)):
        return True
    sf_mod = sys.modules.get("soundfile")
    if sf_mod is not None and isinstance(exc, getattr(sf_mod, "LibsndfileError", ())):
        return True
    httpx_mod = sys.modules.get("httpx")
    return bool(httpx_mod is not None and isinstance(exc, getattr(httpx_mod, "HTTPError", ())))

app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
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


@app.callback()
def main(
    ctx: typer.Context,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Show full Python tracebacks on errors."),
    ] = False,
) -> None:
    """Headless pure-Python agentic DAW and procedural SFX engine."""
    _CLI_STATE["debug"] = debug
    ctx.ensure_object(dict)
    ctx.obj["debug"] = debug


def _is_debug_enabled() -> bool:
    return bool(_CLI_STATE.get("debug", False))


def _hint_for_exception(exc: Exception) -> str:
    msg_lower = str(exc).lower()
    sf_mod = sys.modules.get("soundfile")
    if sf_mod is not None and isinstance(exc, getattr(sf_mod, "LibsndfileError", ())):
        return "Provide a valid WAV or other libsndfile-supported audio file (for example, .wav, .flac, or .ogg)."
    if isinstance(exc, ValueError):
        if "soundfont" in msg_lower or "sfz" in msg_lower:
            return "Run 'vibewhl banks' to list available SoundFont and SFZ bank names."
        if "genre" in msg_lower:
            return "Run 'vibewhl genres' to list available genre palettes."
        return "Check command arguments with '--help', or re-run with '--debug' for details."
    httpx_mod = sys.modules.get("httpx")
    if httpx_mod is not None and isinstance(exc, getattr(httpx_mod, "HTTPError", ())):
        return "Check your network connection and retry, or pass '--dir' to use a local soundbanks directory."
    if isinstance(exc, zipfile.BadZipFile):
        return "The downloaded archive appears corrupted. Re-run with '--force' to download a fresh copy."
    if isinstance(exc, FileNotFoundError):
        return "Check that the file or directory path exists and is spelled correctly."
    if isinstance(exc, PermissionError):
        return "Check read/write permissions for the target path or specify a writable '--dir'."
    if isinstance(exc, OSError):
        return "Verify the target path, permissions, and available disk space, or re-run with '--debug' for details."
    if isinstance(exc, RuntimeError):
        if "ffmpeg" in msg_lower:
            return "Install ffmpeg and ensure it is available on your PATH."
        return "Run 'vibewhl doctor' to verify your environment, or re-run with '--debug' for the full traceback."
    return "Re-run with '--debug' to inspect the full traceback."


def _cli_error_boundary(fn: Callable[P, R]) -> Callable[P, R]:
    """Catch expected user/runtime exceptions at the CLI boundary with concise Error/Hint output."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except typer.Exit:
            raise
        except Exception as exc:
            if not _is_cli_handled_exception(exc) or _is_debug_enabled():
                raise
            message = str(exc).strip() or type(exc).__name__
            hint = _hint_for_exception(exc)
            typer.echo(f"Error: {message}", err=True)
            typer.echo(f"Hint: {hint}", err=True)
            raise typer.Exit(code=1) from None

    return wrapper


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
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON health report.")] = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, soundbanks, and optional accelerator health."""
    checks = _run_doctor_checks()
    has_required_failure = any(check.required and check.status == "fail" for check in checks)
    ffmpeg_path = shutil.which("ffmpeg")
    m4a_export_ready = ffmpeg_path is not None

    if json_out:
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


_DIR_OPTION_HELP = (
    "Target soundbanks directory "
    "(precedence: --dir, VIBEWHL_ASSETS_DIR, existing ./soundbanks, OS user data dir)."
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
                return f"{_format_bytes(event.completed)} / {_format_bytes(event.total)}"
            return _format_bytes(event.completed)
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
                    suffix = f" ({_format_bytes(event.total)})" if event.total else ""
                    out.write(f"Downloading {event.asset}{suffix}...\n")
                else:
                    suffix = f" ({event.total} files)" if event.total is not None else ""
                    out.write(f"Extracting {event.asset}{suffix}...\n")
                out.flush()
            return

        if event.phase == "download":
            out.write(f"Downloaded {event.asset} ({_format_bytes(event.completed)}).\n")
        else:
            out.write(f"Extracted {event.asset} ({event.completed} files).\n")
        out.flush()
        self._active_key = None


@app.command("fetch-assets")
@_cli_error_boundary
def fetch_assets(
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
    if no_soundfont and soundfont is not None:
        raise typer.BadParameter("Cannot combine --soundfont with --no-soundfont.")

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
        if json_out:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True)
            _emit_json(payload)
        elif not quiet:
            _render_plan_text(plan, assets_dir=assets_dir)
        return

    if not plan:
        if json_out:
            payload = summarize_asset_plan([], assets_dir=assets_dir, dry_run=False)
            _emit_json(payload)
        elif not quiet:
            typer.echo("No assets selected.")
        return

    if not quiet and not json_out:
        if defaulted_sf2:
            typer.echo(f"No asset flag specified; defaulting to SoundFont '{DEFAULT_SOUNDFONT}'.")
        typer.echo(f"Assets directory: {assets_dir}")

    fetched_items: list[dict[str, object]] = []
    result_compat: dict[str, Any] = {}
    with _CLIProgressReporter() as reporter:
        progress_cb = None if (quiet or json_out) else reporter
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
                if not quiet and not json_out:
                    typer.echo(f"Ready SFZ bank '{bank_name}': {bank_dir} ({n_sfz} .sfz patches)")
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
                if not quiet and not json_out:
                    typer.echo(f"Ready SFZ bank '{item.name}': {bank_dir} ({n_sfz} .sfz patches)")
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
                if not quiet and not json_out:
                    typer.echo(f"Ready IR '{item.name}': {ir_path} ({_format_bytes(size_bytes)})")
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
                if not quiet and not json_out:
                    typer.echo(f"Ready SF2 '{item.name}': {sf_path} ({size_bytes / 1e6:.2f} MB)")

    if json_out:
        _emit_json(
            {
                "dry_run": False,
                "assets_dir": str(assets_dir),
                "item_count": len(fetched_items),
                "items": fetched_items,
                **result_compat,
            }
        )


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
@_cli_error_boundary
def banks(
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
    kind_norm: str | None = None
    if kind is not None:
        kind_norm = kind.strip().lower()
        if kind_norm not in _VALID_BANK_KINDS:
            typer.echo(
                f"Unknown kind '{kind}'. Valid kinds: {', '.join(_VALID_BANK_KINDS)}",
                err=True,
            )
            raise typer.Exit(code=2)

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

    if json_out:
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
@_cli_error_boundary
def genres(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """List curated music-genre soundbank & production palettes."""
    if json_out:
        _emit_json({name: asdict(g) for name, g in GENRE_PALETTES.items()})
        return
    for name, g in GENRE_PALETTES.items():
        ir_txt = f" | IR: {g.ir_name}" if g.ir_name else ""
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}{ir_txt}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
@_cli_error_boundary
def fetch_genre(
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
    pal = get_genre_palette(genre)
    assets_dir = get_assets_dir(directory, create=False)
    if dry_run:
        plan = plan_genre_banks(pal.name, cache_dir=directory, force=force, include_ir=include_ir)
        if json_out:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True, genre=pal.name)
            _emit_json(payload)
        elif not quiet:
            _render_plan_text(plan, assets_dir=assets_dir, genre=pal.name)
        return

    if not quiet and not json_out:
        typer.echo(f"Assets directory: {assets_dir}")

    offline_opt: bool | None = True if offline else None
    with _CLIProgressReporter() as reporter:
        progress_cb = None if (quiet or json_out) else reporter
        kwargs: dict[str, Any] = {"cache_dir": directory, "force": force}
        sig_params = inspect.signature(ensure_genre_banks).parameters
        if "on_progress" in sig_params:
            kwargs["on_progress"] = progress_cb
        if "include_ir" in sig_params and include_ir:
            kwargs["include_ir"] = True
        if "offline" in sig_params and offline_opt is not None:
            kwargs["offline"] = offline_opt
        paths = ensure_genre_banks(genre, **kwargs)

    if json_out:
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
        typer.echo(f"Ready genre '{pal.name}' ({len(paths)} SFZ banks):")
        for bank_name, p in paths.items():
            typer.echo(f"  - {bank_name}: {p}")


@app.command()
@_cli_error_boundary
def sounds(
    query: Annotated[str | None, typer.Option(help="Filter sounds by substring.")] = None,
    category: Annotated[
        str | None,
        typer.Option(
            help="Sound family (synths, kits, wavetables) or sample category (drums, drumsynth, basses, instruments, etc.)."
        ),
    ] = None,
    limit: Annotated[int, typer.Option(min=1, max=200, help="Maximum Sample matches to print.")] = 25,
    offset: Annotated[int, typer.Option(min=0, help="Number of matching samples to skip.")] = 0,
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

    cats = list_sample_categories()
    valid_categories = [*_SOUND_FAMILY_CATEGORIES, *cats.keys()]
    cat_norm: str | None = None
    if category is not None:
        cat_norm = category.strip().lower()
        if cat_norm not in valid_categories:
            typer.echo(
                f"Unknown category '{category}'. Valid categories: {', '.join(valid_categories)}",
                err=True,
            )
            raise typer.Exit(code=2)

    q = query.strip().lower() if query and query.strip() else None

    if q is None and cat_norm is None and offset == 0 and not json_out:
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

    if json_out:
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


@app.command()
@_cli_error_boundary
def catalog(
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

    kind_norm = kind.strip().lower() if kind is not None else "all"
    if kind_norm not in _CATALOG_VALID_KINDS:
        typer.echo(
            f"Invalid --kind '{kind}'. Valid values: {', '.join(_CATALOG_VALID_KINDS)}",
            err=True,
        )
        raise typer.Exit(code=2)

    include_instruments = kind_norm in ("all", "instrument", "instruments")
    include_effects = kind_norm in ("all", "effect", "effects", *_CATALOG_EFFECT_KINDS)

    instruments = instrument_catalog(query) if include_instruments else {}
    effects = effect_catalog(query) if include_effects else {}
    if kind_norm in _CATALOG_EFFECT_KINDS:
        effects = {k: v for k, v in effects.items() if v.get("kind") == kind_norm}

    if json_out:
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
@_cli_error_boundary
def analyze(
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
    import json

    from vibewhl.core.analysis import (
        _validate_curve_options,
        analyze_audio,
        compare_reports,
    )

    try:
        _validate_curve_options(curve_mode)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc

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
                typer.echo(f"Failed to load baseline report {compare}: {exc}", err=True)
                raise typer.Exit(code=1) from exc
        else:
            baseline_report = analyze_audio(compare)
            diff = compare_reports(baseline_report, report)

        diff_json = diff.to_json()
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(diff_json + "\n", encoding="utf-8")
        typer.echo(diff_json if json_out else diff.summary_text())
        return

    report_json = report.to_json(curve_mode=curve_mode)  # type: ignore[arg-type]
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report_json + "\n", encoding="utf-8")
    typer.echo(report_json if json_out else report.summary_text())
