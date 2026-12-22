"""Command-line interface for vibewhl (`doctor`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from types import TracebackType
from typing import Annotated, Any, Self, TextIO

import dawdreamer as daw
import pedalboard as pb
import typer

from vibewhl.assets import (
    DEFAULT_SOUNDFONT,
    ProgressEvent,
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


_DIR_OPTION_HELP = (
    "Target soundbanks directory "
    "(precedence: --dir, VIBEWHL_ASSETS_DIR, existing ./soundbanks, OS user data dir)."
)


def _format_bytes(num_bytes: int) -> str:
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
def fetch_assets(
    soundfont: Annotated[str | None, typer.Option(help="Named SF2 SoundFont from registry.")] = None,
    sfz: Annotated[str | None, typer.Option(help="Named SFZ bank (sso, vsco2-ce, salamander-piano).")] = None,
    ir: Annotated[str | None, typer.Option(help="Named OpenAIR impulse response WAV (e.g. openair-york-minster).")] = None,
    directory: Annotated[Path | None, typer.Option("--dir", help=_DIR_OPTION_HELP)] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet", help="Suppress progress bars and status output.")] = False,
) -> None:
    """Download curated SF2 SoundFonts, SFZ banks, or OpenAIR IRs into the resolved soundbanks directory."""
    if soundfont is None and sfz is None and ir is None:
        soundfont = DEFAULT_SOUNDFONT
        if not quiet:
            typer.echo(f"No asset flag specified; defaulting to SoundFont '{DEFAULT_SOUNDFONT}'.")

    assets_dir = get_assets_dir(directory, create=False)
    if not quiet:
        typer.echo(f"Assets directory: {assets_dir}")

    try:
        with _CLIProgressReporter() as reporter:
            progress_cb = None if quiet else reporter
            if sfz:
                bank_dir = ensure_sfz_bank(
                    sfz, cache_dir=directory, force=force, on_progress=progress_cb
                )
                if not quiet:
                    n_sfz = len(list(bank_dir.rglob("*.sfz")))
                    typer.echo(f"Ready SFZ bank '{sfz}': {bank_dir} ({n_sfz} .sfz patches)")
            if soundfont:
                path = ensure_soundfont(
                    soundfont, cache_dir=directory, force=force, on_progress=progress_cb
                )
                if not quiet:
                    typer.echo(f"Ready SF2 '{soundfont}': {path} ({path.stat().st_size / 1e6:.2f} MB)")
            if ir:
                ir_path = ensure_ir(
                    ir, cache_dir=directory, force=force, on_progress=progress_cb
                )
                if not quiet:
                    typer.echo(f"Ready IR '{ir}': {ir_path} ({_format_bytes(ir_path.stat().st_size)})")
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None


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
    directory: Annotated[Path | None, typer.Option("--dir", help=_DIR_OPTION_HELP)] = None,
    force: Annotated[bool, typer.Option(help="Force re-download even if already present.")] = False,
    quiet: Annotated[bool, typer.Option("-q", "--quiet", help="Suppress progress bars and status output.")] = False,
) -> None:
    """Download all curated SFZ soundbanks for a music genre into the resolved soundbanks directory."""
    try:
        pal = get_genre_palette(genre)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    assets_dir = get_assets_dir(directory, create=False)
    if not quiet:
        typer.echo(f"Assets directory: {assets_dir}")

    try:
        with _CLIProgressReporter() as reporter:
            progress_cb = None if quiet else reporter
            paths = ensure_genre_banks(
                genre, cache_dir=directory, force=force, on_progress=progress_cb
            )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if not quiet:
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
