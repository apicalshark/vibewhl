"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`)."""

from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path
from typing import Annotated

import dawdreamer as daw
import pedalboard as pb
import typer

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    AssetPlanItem,
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    list_soundbanks,
    list_starter_sfz,
    plan_assets,
    summarize_asset_plan,
)
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.instruments._vendor import meltysynth
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    ensure_genre_banks,
    get_genre_palette,
    plan_genre_banks,
)

app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
)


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
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON diagnostics instead of text."),
    ] = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, FFmpeg export readiness, and asset cache health."""
    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    proc = make_faust_processor_quiet(engine, "doctor_check")
    proc.set_dsp_string('import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _; ')
    proc.compile()

    ffmpeg_path = shutil.which("ffmpeg")
    m4a_export_ready = ffmpeg_path is not None

    assets_dir = get_assets_dir(create=False)
    sf_path = assets_dir / "soundfonts" / "GeneralUser-GS.sf2"
    sf_installed = sf_path.exists()
    sf_size_bytes = sf_path.stat().st_size if sf_installed else 0
    starter_sfz_count = len(list_starter_sfz())

    if json_out:
        report = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sample_rate": SAMPLE_RATE,
            "pedalboard": {
                "version": pb.__version__,
                "brickwall_limiter": hasattr(pb, "BrickwallLimiter"),
            },
            "meltysynth": {
                "vendored": True,
                "synthesizer": hasattr(meltysynth, "Synthesizer"),
            },
            "dawdreamer": {
                "ok": True,
                "faust_jit": True,
            },
            "ffmpeg": {
                "found": m4a_export_ready,
                "path": ffmpeg_path,
                "m4a_export_ready": m4a_export_ready,
            },
            "soundbanks": {
                "assets_dir": str(assets_dir),
                "default_soundfont": DEFAULT_SOUNDFONT,
                "default_soundfont_installed": sf_installed,
                "default_soundfont_bytes": sf_size_bytes,
                "starter_sfz_count": starter_sfz_count,
            },
        }
        typer.echo(json.dumps(report, indent=2))
        return

    typer.echo(f"Python:       {platform.python_version()} ({platform.platform()})")
    typer.echo(f"Sample Rate:  {SAMPLE_RATE} Hz (canonical stereo float32)")
    typer.echo(f"Pedalboard:   {pb.__version__} (BrickwallLimiter={hasattr(pb, 'BrickwallLimiter')})")
    typer.echo(f"MeltySynth:   vendored MIT (Synthesizer={hasattr(meltysynth, 'Synthesizer')})")
    typer.echo("DawDreamer:   OK (libfaust JIT compiled)")
    if m4a_export_ready:
        typer.echo(f"FFmpeg:       found at {ffmpeg_path} (.m4a export: ready)")
    else:
        typer.echo("FFmpeg:       missing on PATH (.m4a export: unavailable)")
    sf_status = f"installed ({sf_size_bytes / 1e6:.1f} MB)" if sf_installed else "not downloaded"
    typer.echo(f"Soundbanks:   {assets_dir} (default SF2: {sf_status}, starter SFZ: {starter_sfz_count} offline)")


@app.command("fetch-assets")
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
    directory: Annotated[
        Path | None,
        typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR)."),
    ] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview planned downloads, paths, cache status, and size estimates without network or disk writes."),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
) -> None:
    """Download curated SF2 SoundFont, SFZ soundbanks, and/or OpenAIR impulse responses."""
    if no_soundfont and soundfont is not None:
        raise typer.BadParameter("Cannot combine --soundfont with --no-soundfont.")

    sfz_list = list(sfz or [])
    ir_list = list(ir or [])
    if soundfont is not None:
        sf_list = [soundfont]
    elif no_soundfont or sfz_list or ir_list:
        sf_list = []
    else:
        sf_list = [DEFAULT_SOUNDFONT]

    assets_dir = get_assets_dir(directory, create=False)
    try:
        plan = plan_assets(
            soundfonts=sf_list,
            sfz_banks=sfz_list,
            irs=ir_list,
            cache_dir=directory,
            force=force,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        if json_out:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True)
            typer.echo(json.dumps(payload, indent=2))
        else:
            _render_plan_text(plan, assets_dir=assets_dir)
        return

    if not plan:
        if json_out:
            payload = summarize_asset_plan([], assets_dir=assets_dir, dry_run=False)
            typer.echo(json.dumps(payload, indent=2))
        else:
            typer.echo("No assets selected.")
        return

    fetched_items: list[dict[str, object]] = []
    for item in plan:
        if item.kind == "sfz":
            bank_dir = ensure_sfz_bank(item.name, cache_dir=directory, force=force)
            n_sfz = len(list(bank_dir.rglob("*.sfz"))) if bank_dir.is_dir() else 0
            fetched_items.append({**item.to_dict(), "path": str(bank_dir), "sfz_patch_count": n_sfz})
            if not json_out:
                typer.echo(f"Ready SFZ bank '{item.name}': {bank_dir} ({n_sfz} .sfz patches)")
        elif item.kind == "ir":
            ir_path = ensure_ir(item.name, cache_dir=directory, force=force)
            size_bytes = ir_path.stat().st_size if ir_path.is_file() else 0
            fetched_items.append({**item.to_dict(), "path": str(ir_path), "size_bytes": size_bytes})
            if not json_out:
                typer.echo(f"Ready IR '{item.name}': {ir_path} ({_format_bytes(size_bytes)})")
        elif item.kind == "sf2":
            sf_path = ensure_soundfont(item.name, cache_dir=directory, force=force)
            size_bytes = sf_path.stat().st_size if sf_path.is_file() else 0
            fetched_items.append({**item.to_dict(), "path": str(sf_path), "size_bytes": size_bytes})
            if not json_out:
                typer.echo(f"Ready SF2 '{item.name}': {sf_path} ({size_bytes / 1e6:.2f} MB)")

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "dry_run": False,
                    "assets_dir": str(assets_dir),
                    "item_count": len(fetched_items),
                    "items": fetched_items,
                },
                indent=2,
            )
        )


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
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview genre SFZ banks, cache status, paths, and size estimates without downloading."),
    ] = False,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print structured JSON output."),
    ] = False,
) -> None:
    """Download all curated SFZ soundbanks for a music genre into the local soundbanks directory."""
    try:
        pal = get_genre_palette(genre)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    assets_dir = get_assets_dir(directory, create=False)
    if dry_run:
        plan = plan_genre_banks(pal.name, cache_dir=directory, force=force)
        if json_out:
            payload = summarize_asset_plan(plan, assets_dir=assets_dir, dry_run=True, genre=pal.name)
            typer.echo(json.dumps(payload, indent=2))
        else:
            _render_plan_text(plan, assets_dir=assets_dir, genre=pal.name)
        return

    paths = ensure_genre_banks(genre, cache_dir=directory, force=force)
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "dry_run": False,
                    "genre": pal.name,
                    "assets_dir": str(assets_dir),
                    "banks": {bank_name: str(p) for bank_name, p in paths.items()},
                },
                indent=2,
            )
        )
        return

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
    wav_path: Annotated[Path, typer.Argument(help="Path to a WAV file to analyze.")],
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report instead of summary text.")] = False,
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Optional path to write report.json.")] = None,
) -> None:
    """Run deterministic AudioAnalyzer metering on a WAV file."""
    from vibewhl.core.analysis import analyze_audio

    if not wav_path.exists():
        typer.echo(f"File not found: {wav_path}", err=True)
        raise typer.Exit(code=1)
    report = analyze_audio(wav_path)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.to_json() + "\n", encoding="utf-8")
    typer.echo(report.to_json() if json_out else report.summary_text())
