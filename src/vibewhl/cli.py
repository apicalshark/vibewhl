"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`)."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Annotated, Any

import dawdreamer as daw
import pedalboard as pb
import typer

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    ensure_ir,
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

app = typer.Typer(
    name="vibewhl",
    help="Headless pure-Python agentic DAW and procedural SFX engine.",
    no_args_is_help=True,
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


@app.command()
def doctor(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """Verify native DSP wheels, Faust JIT, and asset cache health."""
    from vibewhl.core.faust_util import make_faust_processor_quiet

    engine = daw.RenderEngine(SAMPLE_RATE, 512)
    proc = make_faust_processor_quiet(engine, "doctor_check")
    proc.set_dsp_string('import("stdfaust.lib"); process = os.osc(440.0) * 0.1 <: _, _; ')
    proc.compile()

    assets_dir = get_assets_dir(create=False)
    sf_path = assets_dir / "soundfonts" / "GeneralUser-GS.sf2"
    sf_exists = sf_path.exists()
    sf_size = sf_path.stat().st_size if sf_exists else None
    starter_sfz_count = len(list_starter_sfz())

    if json_out:
        _emit_json(
            {
                "python": {
                    "version": platform.python_version(),
                    "platform": platform.platform(),
                },
                "sample_rate": SAMPLE_RATE,
                "pedalboard": {
                    "version": pb.__version__,
                    "brickwall_limiter": hasattr(pb, "BrickwallLimiter"),
                },
                "meltysynth": {
                    "source": "vendored MIT",
                    "synthesizer": hasattr(meltysynth, "Synthesizer"),
                },
                "dawdreamer": {
                    "ok": True,
                    "libfaust_jit": True,
                },
                "soundbanks": {
                    "assets_dir": str(assets_dir),
                    "default_sf2_path": str(sf_path),
                    "default_sf2_installed": sf_exists,
                    "default_sf2_size_bytes": sf_size,
                    "starter_sfz_count": starter_sfz_count,
                },
            }
        )
        return

    typer.echo(f"Python:       {platform.python_version()} ({platform.platform()})")
    typer.echo(f"Sample Rate:  {SAMPLE_RATE} Hz (canonical stereo float32)")
    typer.echo(f"Pedalboard:   {pb.__version__} (BrickwallLimiter={hasattr(pb, 'BrickwallLimiter')})")
    typer.echo(f"MeltySynth:   vendored MIT (Synthesizer={hasattr(meltysynth, 'Synthesizer')})")
    typer.echo("DawDreamer:   OK (libfaust JIT compiled)")
    sf_status = f"installed ({sf_size / 1e6:.1f} MB)" if sf_exists and sf_size is not None else "not downloaded"
    typer.echo(f"Soundbanks:   {assets_dir} (default SF2: {sf_status}, starter SFZ: {starter_sfz_count} offline)")


@app.command("fetch-assets")
def fetch_assets(
    soundfont: Annotated[
        str | None,
        typer.Option(help="Named SF2 SoundFont from registry (defaults to generaluser-gs when neither --sfz nor --ir is given)."),
    ] = None,
    sfz: Annotated[str | None, typer.Option(help="Named SFZ bank (sso, vsco2-ce, salamander-piano).")] = None,
    ir: Annotated[str | None, typer.Option(help="Named OpenAIR convolution IR (e.g. openair-york-minster).")] = None,
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """Download curated SF2 SoundFont, SFZ soundbanks, and/or OpenAIR IRs into a local soundbanks directory."""
    if soundfont is None and sfz is None and ir is None:
        soundfont = DEFAULT_SOUNDFONT

    result: dict[str, Any] = {}
    text_lines: list[str] = []

    try:
        if sfz:
            bank_dir = ensure_sfz_bank(sfz, cache_dir=directory, force=force)
            n_sfz = len(list(bank_dir.rglob("*.sfz"))) if bank_dir.exists() else 0
            result["sfz"] = {
                "name": sfz,
                "path": str(bank_dir),
                "sfz_patch_count": n_sfz,
            }
            text_lines.append(f"Ready SFZ bank '{sfz}': {bank_dir} ({n_sfz} .sfz patches)")
        if ir:
            ir_path = ensure_ir(ir, cache_dir=directory, force=force)
            ir_size = ir_path.stat().st_size if ir_path.exists() else 0
            result["ir"] = {
                "name": ir,
                "path": str(ir_path),
                "size_bytes": ir_size,
            }
            text_lines.append(f"Ready IR '{ir}': {ir_path} ({ir_size / 1e6:.2f} MB)")
        if soundfont:
            path = ensure_soundfont(soundfont, cache_dir=directory, force=force)
            sf_size = path.stat().st_size if path.exists() else 0
            result["soundfont"] = {
                "name": soundfont,
                "path": str(path),
                "size_bytes": sf_size,
            }
            text_lines.append(f"Ready SF2 '{soundfont}': {path} ({sf_size / 1e6:.2f} MB)")
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if json_out:
        _emit_json(result)
        return
    for line in text_lines:
        typer.echo(line)


@app.command()
def banks(
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ/IR soundbanks."""
    soundbanks = list_soundbanks(cache_dir=directory)
    if json_out:
        _emit_json(soundbanks)
        return
    for key, info in soundbanks.items():
        status = "READY" if info["cached"] else "available"
        typer.echo(f"{key:32s} [{status:9s}] {info['license']}")


@app.command()
def genres(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """List curated music-genre soundbank & production palettes."""
    if json_out:
        _emit_json({name: asdict(g) for name, g in GENRE_PALETTES.items()})
        return
    for name, g in GENRE_PALETTES.items():
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
def fetch_genre(
    genre: Annotated[str, typer.Argument(help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb).")],
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output instead of text.")] = False,
) -> None:
    """Download all curated SFZ soundbanks for a music genre into the local soundbanks directory."""
    try:
        pal = get_genre_palette(genre)
        paths = ensure_genre_banks(genre, cache_dir=directory, force=force)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if json_out:
        _emit_json(
            {
                "genre": pal.name,
                "palette": asdict(pal),
                "banks": {bank_name: str(p) for bank_name, p in paths.items()},
            }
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

    if json_out:
        matches = list_samples(category=category, query=query)
        total = len(matches)
        page = matches[offset : offset + limit]
        payload: dict[str, Any] = {
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": (offset + len(page)) < total,
            "items": [
                {
                    "id": entry.id,
                    "name": entry.name,
                    "category": entry.category,
                    "kind": entry.kind,
                    "tags": list(entry.tags),
                }
                for entry in page
            ],
        }
        if not query and not category:
            payload["synths"] = sorted(SYNTH_PRESETS)
            payload["drum_kits"] = sorted(DRUM_PRESETS)
            payload["wavetables"] = list_wavetables()
            payload["categories"] = list_sample_categories()
        _emit_json(payload)
        return

    if not query and not category and offset == 0:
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
    page = matches[offset : offset + limit]
    if offset == 0:
        typer.echo(f"Sample matches ({len(matches)} total, showing up to {limit}):")
    else:
        typer.echo(f"Sample matches ({len(matches)} total, offset {offset}, showing {len(page)}):")
    for entry in page:
        typer.echo(f"  [{entry.kind:9s}] {entry.id}")


@app.command()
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
                preset_txt = f" | presets: {', '.join(presets[:12])}" + (f" (+{len(presets) - 12} more)" if len(presets) > 12 else "")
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
