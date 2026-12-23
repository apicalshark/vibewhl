"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import functools
import json
import platform
import shutil
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, ParamSpec, TypeVar

import typer

_DEFAULT_SOUNDFONT = "generaluser-gs"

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
    if httpx_mod is not None and isinstance(exc, getattr(httpx_mod, "HTTPError", ())):
        return True
    return False

app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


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
            detail=f"available ({ffmpeg_path})",
        )
    return DoctorCheck(
        name="ffmpeg",
        required=False,
        status="warn",
        detail="not found on PATH (optional; required only for .m4a export)",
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


@app.command()
def doctor(
    json_out: Annotated[bool, typer.Option("--json", help="Print structured JSON health report.")] = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, soundbanks, and optional accelerator health."""
    checks = _run_doctor_checks()
    has_required_failure = any(check.required and check.status == "fail" for check in checks)

    if json_out:
        payload = {
            "ok": not has_required_failure,
            "checks": [check.to_dict() for check in checks],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        for check in checks:
            tag = f"[{check.status.upper()}]"
            typer.echo(f"{tag:6s} {check.name:14s} {check.detail}")
            if check.hint:
                typer.echo(f"       Hint: {check.hint}")

    if has_required_failure:
        raise typer.Exit(code=1)


@app.command("fetch-assets")
@_cli_error_boundary
def fetch_assets(
    soundfont: Annotated[str | None, typer.Option(help="Named SF2 SoundFont from registry.")] = _DEFAULT_SOUNDFONT,
    sfz: Annotated[str | None, typer.Option(help="Named SFZ bank (sso, vsco2-ce, salamander-piano).")] = None,
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download curated SF2 SoundFont and/or SFZ soundbanks into a local soundbanks directory."""
    from vibewhl.assets import ensure_sfz_bank, ensure_soundfont

    if sfz:
        bank_dir = ensure_sfz_bank(sfz, cache_dir=directory, force=force)
        n_sfz = len(list(bank_dir.rglob("*.sfz")))
        typer.echo(f"Ready SFZ bank '{sfz}': {bank_dir} ({n_sfz} .sfz patches)")
    if soundfont:
        path = ensure_soundfont(soundfont, cache_dir=directory, force=force)
        typer.echo(f"Ready SF2 '{soundfont}': {path} ({path.stat().st_size / 1e6:.2f} MB)")


_VALID_BANK_KINDS: tuple[str, ...] = ("starter-sfz", "sf2", "sfz", "ir")
_SOUND_FAMILY_CATEGORIES: tuple[str, ...] = ("synths", "kits", "wavetables")


@app.command()
@_cli_error_boundary
def banks(
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
    kind: Annotated[str | None, typer.Option(help="Filter by bank kind (starter-sfz, sf2, sfz, ir).")] = None,
    query: Annotated[str | None, typer.Option(help="Filter soundbanks by substring.")] = None,
    ready_only: Annotated[bool, typer.Option("--ready-only", help="Show only ready/cached soundbanks.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON instead of summary text.")] = False,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ soundbanks."""
    from vibewhl.assets import list_soundbanks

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
    all_banks = list_soundbanks(cache_dir=directory)
    filtered: dict[str, dict[str, str | bool]] = {}
    for key, info in all_banks.items():
        if kind_norm is not None and key.split(":", 1)[0] != kind_norm:
            continue
        if ready_only and not info["cached"]:
            continue
        if q is not None:
            haystack = f"{key} {info.get('license', '')} {info.get('version', '')}".lower()
            if q not in haystack:
                continue
        filtered[key] = info

    if json_out:
        typer.echo(json.dumps(filtered, indent=2))
        return

    if not filtered:
        typer.echo("No matching soundbanks (0 matches).")
        return

    for key, info in filtered.items():
        status = "READY" if info["cached"] else "available"
        typer.echo(f"{key:32s} [{status:9s}] {info['license']}")


@app.command()
@_cli_error_boundary
def genres() -> None:
    """List curated music-genre soundbank & production palettes."""
    from vibewhl.instruments.genres import GENRE_PALETTES

    for name, g in GENRE_PALETTES.items():
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
@_cli_error_boundary
def fetch_genre(
    genre: Annotated[str, typer.Argument(help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb).")],
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download all curated SFZ soundbanks for a music genre into the local soundbanks directory."""
    from vibewhl.instruments.genres import ensure_genre_banks, get_genre_palette

    pal = get_genre_palette(genre)
    paths = ensure_genre_banks(genre, cache_dir=directory, force=force)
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
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON instead of summary text.")] = False,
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

    if q is None and cat_norm is None and not json_out:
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

    if json_out:
        payload: dict[str, object] = {
            "synths": synths,
            "kits": kits,
            "wavetables": wavetables,
            "samples": [
                {
                    "id": entry.id,
                    "name": entry.name,
                    "category": entry.category,
                    "kind": entry.kind,
                }
                for entry in matches[:limit]
            ],
            "samples_total": len(matches),
        }
        if q is None and cat_norm is None:
            payload["sample_categories"] = cats
        typer.echo(json.dumps(payload, indent=2))
        return

    if include_synths:
        typer.echo(f"Synths ({len(synths)}): {', '.join(synths) if synths else 'none'}")
    if include_kits:
        typer.echo(f"vibewhl Procedural Kits ({len(kits)}): {', '.join(kits) if kits else 'none'}")
    if include_wavetables:
        typer.echo(f"Bundled Wavetables ({len(wavetables)}): {', '.join(wavetables) if wavetables else 'none'}")
    if include_samples:
        typer.echo(f"Sample matches ({len(matches)} total, showing up to {limit}):")
        for entry in matches[:limit]:
            typer.echo(f"  [{entry.kind:9s}] {entry.id}")


@app.command()
@_cli_error_boundary
def catalog(
    query: Annotated[str | None, typer.Argument(help="Filter by substring (name, tag, or preset).")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON catalog instead of summary text.")] = False,
) -> None:
    """List built-in instrument engines and FXChain stages with parameters and presets."""
    from vibewhl.core.catalog import effect_catalog, instrument_catalog

    instruments = instrument_catalog(query)
    effects = effect_catalog(query)

    if json_out:
        typer.echo(json.dumps({"instruments": instruments, "effects": effects}, indent=2))
        return

    typer.echo(f"Instruments ({len(instruments)}):")
    for name, entry in instruments.items():
        presets = entry.get("presets") or []
        preset_txt = (
            f" | presets: {', '.join(presets[:12])}" + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
            if presets
            else ""
        )
        typer.echo(f"  {name:20s} [{entry.get('render_kind', '?')}] {entry.get('description', '')}{preset_txt}")

    typer.echo(f"Effects ({len(effects)}):")
    for name, entry in effects.items():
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
