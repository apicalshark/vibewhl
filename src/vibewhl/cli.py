"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Annotated, Literal

import dawdreamer as daw
import httpx
import pedalboard as pb
import typer

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    ensure_ir,
    ensure_sfz_bank,
    ensure_soundfont,
    ensure_studio_pack,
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
    soundfont: Annotated[
        str | None,
        typer.Option(help="Named SF2 SoundFont from registry (defaults to generaluser-gs only if no other asset option is passed)."),
    ] = None,
    sfz: Annotated[
        str | None,
        typer.Option(help="Named SFZ bank (e.g. salamander-piano, vsco2-ce, sm-drums, jrhodes3c)."),
    ] = None,
    ir: Annotated[
        str | None,
        typer.Option(help="Named OpenAIR convolution IR (e.g. openair-usina-symphony, openair-terrys-typing-room)."),
    ] = None,
    studio: Annotated[
        bool,
        typer.Option("--studio", help="Download the curated studio-tier multi-sample SFZ starter pack."),
    ] = False,
    directory: Annotated[
        Path | None,
        typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR)."),
    ] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download requested SF2 SoundFont, SFZ bank(s), OpenAIR IR, or studio pack into a local soundbanks directory."""
    if soundfont is None and sfz is None and ir is None and not studio:
        soundfont = DEFAULT_SOUNDFONT

    try:
        if studio:
            paths = ensure_studio_pack(cache_dir=directory, force=force)
            typer.echo(f"Ready studio SFZ pack ({len(paths)} banks):")
            for bank_name, bank_dir in paths.items():
                n_sfz = len(list(bank_dir.rglob("*.sfz")))
                typer.echo(f"  - {bank_name}: {bank_dir} ({n_sfz} .sfz patches)")
        if sfz:
            bank_dir = ensure_sfz_bank(sfz, cache_dir=directory, force=force)
            n_sfz = len(list(bank_dir.rglob("*.sfz")))
            typer.echo(f"Ready SFZ bank '{sfz}': {bank_dir} ({n_sfz} .sfz patches)")
        if ir:
            ir_path = ensure_ir(ir, cache_dir=directory, force=force)
            typer.echo(f"Ready OpenAIR IR '{ir}': {ir_path} ({ir_path.stat().st_size / 1e6:.2f} MB)")
        if soundfont:
            path = ensure_soundfont(soundfont, cache_dir=directory, force=force)
            typer.echo(f"Ready SF2 '{soundfont}': {path} ({path.stat().st_size / 1e6:.2f} MB)")
    except (ValueError, RuntimeError, httpx.HTTPError, OSError) as exc:
        typer.echo(f"Asset fetch failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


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
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
    tier: Annotated[
        Literal["studio", "standard", "starter", "legacy"] | None,
        typer.Option("--tier", help="Filter by quality tier (studio, standard, starter, legacy)."),
    ] = None,
    kind: Annotated[
        Literal["sfz", "sf2", "ir"] | None,
        typer.Option("--kind", help="Filter by asset kind (sfz, sf2, ir)."),
    ] = None,
    query: Annotated[str | None, typer.Option("--query", "-q", help="Filter banks by substring.")] = None,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ/IR soundbanks."""
    entries = list_soundbanks(cache_dir=directory, tier=tier, kind=kind)
    q = query.strip().lower() if query else None
    for key, info in entries.items():
        if q is not None:
            hay = f"{key} {info.get('category', '')} {info.get('description', '')} {info.get('license', '')}".lower()
            if q not in hay:
                continue
        status = "READY" if info["cached"] else "available"
        tier_tag = str(info.get("tier", "standard"))
        fidelity = _format_fidelity(info)
        desc = str(info.get("description") or info.get("license", ""))
        typer.echo(f"{key:34s} [{tier_tag:8s}] [{status:9s}]{fidelity} {desc}")


@app.command()
def genres() -> None:
    """List curated music-genre soundbank & production palettes."""
    for name, g in GENRE_PALETTES.items():
        ir_txt = f" | IR: {g.ir_name}" if g.ir_name else ""
        typer.echo(f"{name:15s} | SFZ: {', '.join(g.sfz_banks)} | Synths: {', '.join(g.synths) or 'none'}{ir_txt}")
        typer.echo(f"{'':15s} | Target: {g.target_lufs} LUFS, Groove: {g.default_groove} — {g.description}")


@app.command("fetch-genre")
def fetch_genre(
    genre: Annotated[str, typer.Argument(help="Genre palette name (e.g. orchestral, rock, jazz_lofi, acoustic_folk, electronic, hiphop_rnb).")],
    directory: Annotated[Path | None, typer.Option("--dir", help="Target soundbanks directory (default: ./soundbanks or VIBEWHL_ASSETS_DIR).")] = None,
    include_ir: Annotated[bool, typer.Option("--include-ir", help="Also download the genre's curated OpenAIR convolution IR.")] = False,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
) -> None:
    """Download all curated SFZ soundbanks (and optionally OpenAIR IR) for a music genre."""
    try:
        pal = get_genre_palette(genre)
        paths = ensure_genre_banks(genre, cache_dir=directory, force=force, include_ir=include_ir)
    except (ValueError, RuntimeError, httpx.HTTPError, OSError) as exc:
        typer.echo(f"Genre fetch failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Ready genre '{pal.name}' ({len(paths)} assets):")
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
