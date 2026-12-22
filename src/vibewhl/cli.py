"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`)."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated

import dawdreamer as daw
import pedalboard as pb
import typer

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


_VALID_BANK_KINDS: tuple[str, ...] = ("starter-sfz", "sf2", "sfz", "ir")
_SOUND_FAMILY_CATEGORIES: tuple[str, ...] = ("synths", "kits", "wavetables")


@app.command()
def banks(
    directory: Annotated[Path | None, typer.Option("--dir", help="Soundbanks directory to inspect.")] = None,
    kind: Annotated[str | None, typer.Option(help="Filter by bank kind (starter-sfz, sf2, sfz, ir).")] = None,
    query: Annotated[str | None, typer.Option(help="Filter soundbanks by substring.")] = None,
    ready_only: Annotated[bool, typer.Option("--ready-only", help="Show only ready/cached soundbanks.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON instead of summary text.")] = False,
) -> None:
    """List bundled starter SFZ patches and registered downloadable SF2/SFZ soundbanks."""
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
