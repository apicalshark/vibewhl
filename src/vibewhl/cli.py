"""Command-line interface for vibewhl (`doctor`, `init`, `render`, `preview`, `sounds`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `catalog`, `analyze`)."""

from __future__ import annotations

import platform
import re
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any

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
from vibewhl.core.playback import detect_playback_backends, play_audio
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


def _check_dir_writable(path: Path) -> tuple[bool, str]:
    """Check whether ``path`` (or its nearest existing ancestor) is writable without leaving files."""
    if path.exists():
        if not path.is_dir():
            return False, "path exists and is not a directory"
        probe_dir = path
        existed = True
    else:
        probe_dir = next((p for p in path.parents if p.exists()), None)  # type: ignore[assignment]
        if probe_dir is None or not probe_dir.is_dir():
            return False, "no writable parent directory exists"
        existed = False

    try:
        with tempfile.NamedTemporaryFile(
            dir=probe_dir,
            prefix=".vibewhl-doctor-",
            delete=True,
        ):
            pass
    except OSError as exc:
        reason = exc.strerror or str(exc)
        return False, f"not writable ({reason})"

    return True, "writable" if existed else "writable (will be created on demand)"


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
) -> None:
    from vibewhl.cli_preview import render_preview

    try:
        result = render_preview(sound_id, duration=duration, note=note)
    except (KeyError, ValueError) as exc:
        typer.echo(f"Preview error: {exc}", err=True)
        raise typer.Exit(code=1) from None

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
            typer.echo(f"{info}\nPlayback interrupted.")
            return

        if pb_res.interrupted:
            typer.echo(f"{info}\nPlayback interrupted ({pb_res.backend}).")
            return
        if pb_res.played:
            msg = f"{info} — played via {pb_res.backend}"
            if saved_path is not None:
                msg += f" (saved: {saved_path})"
            typer.echo(msg)
            return

        # Headless fallback: no playback backend or backend failed
        fallback_path = saved_path if saved_path is not None else buf.save_wav(_default_preview_path(result.sound_id))
        reason = pb_res.error or "no local audio playback backend available"
        typer.echo(
            f"{info}\nPlayback unavailable ({reason}); wrote WAV preview to: {fallback_path}"
        )
        return

    # Headless default: write WAV to requested or temp path
    target = saved_path if saved_path is not None else buf.save_wav(_default_preview_path(result.sound_id))
    typer.echo(f"{info}\nSaved WAV preview: {target}")


@app.command()
def doctor() -> None:
    """Verify native DSP wheels, Faust JIT, ffmpeg, soundbank writability, and playback backends."""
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

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        typer.echo(f"FFmpeg:       OK ({ffmpeg_bin}, .m4a export enabled)")
    else:
        typer.echo("FFmpeg:       WARNING (not found on PATH; .m4a export unavailable)")

    assets_dir = get_assets_dir(create=False)
    writable, write_detail = _check_dir_writable(assets_dir)
    write_tag = "OK" if writable else "WARNING"
    sf_path = assets_dir / "soundfonts" / "GeneralUser-GS.sf2"
    sf_status = f"installed ({sf_path.stat().st_size / 1e6:.1f} MB)" if sf_path.exists() else "not downloaded"
    typer.echo(f"Soundbanks:   {assets_dir} (default SF2: {sf_status}, starter SFZ: {len(list_starter_sfz())} offline)")
    typer.echo(f"SoundbankDir: {write_tag} ({write_detail})")

    backends = detect_playback_backends()
    if backends:
        typer.echo(f"Playback:     OK ({', '.join(backends)})")
    else:
        typer.echo("Playback:     WARNING (no local audio player found; preview will write WAV files)")


@app.command()
def init(
    directory: Annotated[Path, typer.Argument(help="Directory to create the starter project in.")] = Path("."),
    template: Annotated[str, typer.Option("-t", "--template", help="Starter template: house, ambient, or sfx.")] = "house",
    force: Annotated[bool, typer.Option("-f", "--force", help="Overwrite existing files if present.")] = False,
) -> None:
    """Scaffold an offline starter song project."""
    from vibewhl.cli_templates import scaffold_project

    try:
        script_path = scaffold_project(directory, template=template, force=force)
    except (ValueError, FileExistsError) as exc:
        typer.echo(f"Init failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"Created starter project ({template}): {script_path}")
    typer.echo(f"Next step: vibewhl render {script_path}")


@app.command()
def render(
    script: Annotated[Path, typer.Argument(help="Path to a Python song script to execute and render.")],
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Output directory or file path (.wav or .m4a).")] = None,
    fmt: Annotated[str, typer.Option("--format", help="Output format: wav or m4a.")] = "wav",
) -> None:
    """Execute a vibewhl song script and report rendered audio outputs."""
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.session import RenderBundle, Session

    if not script.exists() or not script.is_file():
        typer.echo(f"Script not found: {script}", err=True)
        raise typer.Exit(code=1)

    norm_fmt = fmt.strip().lower().lstrip(".")
    if norm_fmt not in ("wav", "m4a"):
        typer.echo(f"Unsupported format '{fmt}'. Supported formats: wav, m4a.", err=True)
        raise typer.Exit(code=1)

    out_is_file = out is not None and out.suffix.lower() in (".wav", ".m4a")
    if out is not None and out.suffix.lower() == ".m4a":
        norm_fmt = "m4a"

    if norm_fmt == "m4a" and shutil.which("ffmpeg") is None:
        typer.echo(
            "Error: ffmpeg is required for .m4a export, but 'ffmpeg' was not found on PATH.\n"
            "Install ffmpeg and ensure it is on your PATH, or re-run with `--format wav`.",
            err=True,
        )
        raise typer.Exit(code=1)

    captured_bundles: list[RenderBundle] = []
    original_render = Session.render

    def _hooked_render(self: Session, out_dir: str | Path, **kwargs: Any) -> RenderBundle:
        target_dir: str | Path = out_dir
        if out is not None:
            target_dir = out.parent if out_is_file else out
        if norm_fmt == "m4a" and not out_is_file:
            kwargs["export_m4a"] = True
        bundle = original_render(self, target_dir, **kwargs)
        if out is not None and out_is_file:
            if out.suffix.lower() == ".m4a":
                bundle.mix.save_m4a(out)
                bundle.mix_m4a_path = out
            elif bundle.mix_path.resolve() != out.resolve():
                bundle.mix.save_wav(out)
                bundle.mix_path = out
        elif norm_fmt == "m4a" and bundle.mix_m4a_path is None:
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
            typer.echo(f"Render failed: script exited with status {code}", err=True)
            raise typer.Exit(code=code) from None
        ns = {}
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Render failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from None
    finally:
        Session.render = original_render  # type: ignore[method-assign]
        if added_sys_path and script_dir in sys.path:
            sys.path.remove(script_dir)

    # Fallback if script constructed a Session or AudioBuffer without calling Session.render()
    if not captured_bundles and isinstance(ns, dict):
        session_obj = next((v for v in ns.values() if isinstance(v, Session)), None)
        if session_obj is not None:
            fallback_dir = (out.parent if out_is_file else out) if out is not None else (script_resolved.parent / "outputs")
            try:
                bundle = original_render(
                    session_obj,
                    fallback_dir,
                    export_m4a=(norm_fmt == "m4a" and not out_is_file),
                )
                if out is not None and out_is_file:
                    if out.suffix.lower() == ".m4a":
                        bundle.mix.save_m4a(out)
                        bundle.mix_m4a_path = out
                    elif bundle.mix_path.resolve() != out.resolve():
                        bundle.mix.save_wav(out)
                        bundle.mix_path = out
                captured_bundles.append(bundle)
            except Exception as exc:  # noqa: BLE001
                typer.echo(f"Render failed: {type(exc).__name__}: {exc}", err=True)
                raise typer.Exit(code=1) from None
        else:
            buf_obj = next((v for v in ns.values() if isinstance(v, AudioBuffer)), None)
            if buf_obj is not None:
                if out is not None and out_is_file:
                    out_path = out
                else:
                    base_dir = out if out is not None else (script_resolved.parent / "outputs")
                    out_path = base_dir / f"mix.{norm_fmt}"
                try:
                    if norm_fmt == "m4a":
                        buf_obj.save_m4a(out_path)
                    else:
                        buf_obj.save_wav(out_path)
                except Exception as exc:  # noqa: BLE001
                    typer.echo(f"Render failed: {type(exc).__name__}: {exc}", err=True)
                    raise typer.Exit(code=1) from None
                typer.echo(f"Rendered: {out_path} ({buf_obj.duration_seconds:.2f}s)")
                return

    if not captured_bundles:
        typer.echo(f"Render complete: executed {script} (no Session.render() outputs captured).")
        return

    typer.echo(f"Render complete ({len(captured_bundles)} bundle(s)):")
    for bundle in captured_bundles:
        typer.echo(f"  Mix (WAV): {bundle.mix_path} ({bundle.mix.duration_seconds:.2f}s, {bundle.mix.sample_rate} Hz)")
        if bundle.mix_m4a_path is not None:
            typer.echo(f"  Mix (M4A): {bundle.mix_m4a_path}")
        if bundle.stems:
            typer.echo(f"  Stems ({len(bundle.stems)}): {bundle.stems_dir}")


@app.command()
def preview(
    sound_id: Annotated[str, typer.Argument(help="Faust synth, procedural drum preset, bundled sample, or DrumSynth patch ID.")],
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Write preview clip to this WAV file path.")] = None,
    play: Annotated[bool, typer.Option("--play", help="Play preview locally via available audio backend.")] = False,
    duration: Annotated[float | None, typer.Option("-d", "--duration", min=0.05, max=30.0, help="Preview duration in seconds (default: 2.0s for synths, natural decay for drums/samples).")] = None,
    note: Annotated[str, typer.Option("--note", help="Note or comma-separated chord for synth previews (e.g. C4 or C4,E4,G4).")] = "C4",
) -> None:
    """Audition any bundled synth, drum preset, audio sample, or DrumSynth patch."""
    _execute_preview(sound_id, out=out, play=play, duration=duration, note=note)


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
    preview_id: Annotated[str | None, typer.Option("--preview", help="Render or play a preview of a sound ID.")] = None,
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Optional WAV output path when using --preview.")] = None,
    play: Annotated[bool, typer.Option("--play", help="Play preview locally when using --preview.")] = False,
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
        if preview_id is None:
            cats = list_sample_categories()
            total_bundled = sum(cats.values())
            typer.echo(f"Synths ({len(SYNTH_PRESETS)}): {', '.join(sorted(SYNTH_PRESETS))}")
            typer.echo(f"vibewhl Procedural Kits ({len(DRUM_PRESETS)}): {', '.join(sorted(DRUM_PRESETS))}")
            typer.echo(f"Bundled Wavetables ({len(list_wavetables())}): {', '.join(list_wavetables())}")
            typer.echo(f"Bundled Sounds ({total_bundled}):")
            for cat, cnt in cats.items():
                typer.echo(f"  - {cat:16s} {cnt:4d}")
            return
    else:
        matches = list_samples(category=category, query=query)
        typer.echo(f"Sample matches ({len(matches)} total, showing up to {limit}):")
        for entry in matches[:limit]:
            typer.echo(f"  [{entry.kind:9s}] {entry.id}")

    if preview_id is not None:
        _execute_preview(preview_id, out=out, play=play)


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
