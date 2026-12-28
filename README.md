# vibewhl

<!-- [![CI](https://github.com/apicalshark/vibewhl/actions/workflows/ci.yml/badge.svg)](https://github.com/apicalshark/vibewhl/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vibewhl.svg)](https://pypi.org/project/vibewhl/)
[![Python](https://img.shields.io/pypi/pyversions/vibewhl.svg)](https://pypi.org/project/vibewhl/) -->
[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)

**Headless, deterministic, pure-Python Digital Audio Workstation (DAW) and procedural SFX engine.**

`vibewhl` lets scripts and AI agents compose, synthesize, mix, and master multi-track music and sound effects using standard Python wheels—with **zero VST3/AU/DLL plugins, zero GUI/X11, zero Docker, and zero text-to-audio diffusion models**.

---

## Features

- **Canonical 48 kHz Stereo Float32 Engine (`AudioBuffer`)** — Every module operates deterministically on `(2, N)` `float32` stereo buffers at `48,000 Hz` with automatic boundary resampling (`soxr`) and channel normalization.
- **86 Faust DSP Synths, Parameterized Engines & Procedural SFX** — Polyphonic JIT-compiled Faust synthesizers (`supersaw`, `reese_bass`, `acid_303`, `fm_bell`, `pluck`, `rhodes_ep`, `cinema_braaam`, `choir_pad`, etc.), parameterized engines (`SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`, `GranularSynth`), procedural SFX (`riser`, `downlifter`, `sub_drop`, `impact`, `laser`, `wind`, `vinyl_crackle`, `shimmer`), and foley generators (`vibewhl.instruments`). Browse all presets with `vibewhl sounds` or `vibewhl catalog`.
- **SoundFont2 (`.sf2`) & Multi-Sample SFZ (`.sfz`)** — Offline `.sf2` playback via vendored MIT `py-meltysynth` by default (with explicit opt-in `--extra fluidsynth` / `backend="fluidsynth"` C-speed acceleration per ADR 0012) plus a native pure-Python `.sfz` engine supporting velocity layers, round-robins, loop points, keyswitches, and CC1/CC11 expression.
- **Bundled Offline Sound Library** — Ships with **1,014** ready-to-use bundled samples (including 764 DrumSynth `.ds` patches), **35** procedural drum presets, **4** bandlimited mipmap wavetables (`moog`, `saw`, `sqr`, `tri`), and **21** offline starter `.sfz` patches—plus CLI downloaders for **4** GM SoundFonts, **69** curated CC0/CC-BY SFZ banks, and **15** genre palettes (`vibewhl.instruments`, `vibewhl banks`, `vibewhl genres`).
- **Console-Style Mixing, Arrangement & Mastering (`Session`)** — Full Track strips (`trim_db` pre-FX input trim, `fader_db` post-FX output fader, constant-power & dual-pan `pan_l`/`pan_r`, M/S width, phase invert, `TakeLane` comping, multi-out routing), `replace_track` / `remove_track` mutations, submix `Bus`es, shared send/return Aux `Bus`es, breakpoint `AutomationLane`s, `Playlist` / `Pattern` / `Section` arrangement, `MidiFXChain` MIDI processing, `Session.validate()`, `Session.inspect()`, `Session.inspect_text()`, and `Session.list_targets()` diagnostics, `FXChain` (299 studio FX stages across 280 `FX_STAGE_REGISTRY` stages: Pedalboard + Faust split-band de-esser + true-stereo `fftconvolve` convolution reverb + Restoration, Spatial, Spectral & Vocal FX + Aquanode FX & Spectral Suite + Downspout FX & Analyzer Suite + SWTD Audio FX Suite + `AudioEffectRack`), DawDreamer DAG `SidechainRoute` ducking, `vibewhl.core` (`AudioAnalyzer`, `compare_reports`, `analyze_musical`), and 2-pass ITU-R BS.1770 mastering with **10** mastering looks (`±0.15 LU` with `BrickwallLimiter(true_peak=True)` verified via 8× `soxr` `VHQ` oversampling `<= -1.0 dBTP`) plus delivery presets (`--delivery-preset`, `--format`, `--section`, `--bars`, `--tracks`, `--bypass-mastering`, `--master-look`, `--target-lufs`, `--ceiling-dbtp`, `--dry-run`, `--bus-stems`, `--report`, `--stem-diagnostics`, `--quiet`).
- **Track Freeze, Streaming I/O, Elastic Warp, Restoration FX, Score Interchange & Local Playback** — Deterministic Track Freeze (`freeze_track`, `unfreeze_track`, `invalidate_freeze`, `bounce_in_place`, `bounce_tracks`), constant-memory Streaming I/O (`AudioStreamReader`, `AudioStreamWriter`), Elastic Warp (`WarpMarker`, `apply_warp_markers`, `time_stretch_buffer`, `pitch_shift_buffer`), Restoration FX (`de_hum`, `de_click`, `de_plosive`, `spectral_denoise`, `de_reverb`), MusicXML/ABC Score Interchange (`import_score`, `export_score`), and headless-safe Local Playback (`play_audio`).
- **Music Theory, Groove & MIDI I/O** — `Key`, `Chord`, `voice_lead`, `strum_chord`, `arpeggiate`, `GrooveTemplate` (`apply_groove`), `shape_dynamics`, `.mid` import/export, and validated JSON `Preset` snapshots.

---

## Installation

Requires **Python 3.11 or 3.12**.

```bash
# With uv (recommended)
uv add vibewhl

# Or with pip
pip install vibewhl
```

Verify your environment and native DSP wheels:

```bash
vibewhl doctor
```

---

## Quickstart

Render a 4-bar stereo mix (`mix.wav`) and isolated stems (`stems/*.wav`) completely offline:

```python
from pathlib import Path
from vibewhl import (
    Chord,
    DrumKit,
    FXChain,
    NoteEvent,
    SFX,
    Session,
    Synth,
    note_to_midi,
    voice_lead,
)

session = Session(bpm=124.0, bars=4.0, title="Quickstart Groove")
tl = session.timeline

# 1. Procedural four-on-the-floor drums
kit = DrumKit()
drum_notes = []
for bar in range(4):
    base = bar * 4.0
    for beat in range(4):
        drum_notes.append(NoteEvent(pitch=36, start_beat=base + beat, duration_beats=0.5, velocity=112))
    drum_notes.append(NoteEvent(pitch=38, start_beat=base + 1.0, duration_beats=0.5, velocity=98))
    drum_notes.append(NoteEvent(pitch=38, start_beat=base + 3.0, duration_beats=0.5, velocity=100))
    for step in range(8):
        drum_notes.append(NoteEvent(pitch=42, start_beat=base + step * 0.5, duration_beats=0.25, velocity=76))

drums_buf = kit.render(drum_notes, timeline=tl, duration_beats=16.0)

# 2. Voice-led supersaw chords
prog = voice_lead(
    [Chord.parse("Am9"), Chord.parse("Fmaj7"), Chord.parse("Cmaj7"), Chord.parse("G6")],
    register=(52, 76),
)
pad_notes = [
    NoteEvent(pitch=midi, start_beat=i * 4.0, duration_beats=3.8, velocity=86)
    for i, voicing in enumerate(prog)
    for midi in voicing
]
pad_buf = Synth("supersaw").render(pad_notes, timeline=tl, duration_beats=16.0)

# 3. Sub bass
bass_roots = ["A1", "F1", "C2", "G1"]
bass_notes = [
    NoteEvent(pitch=note_to_midi(root), start_beat=i * 4.0, duration_beats=3.75, velocity=100)
    for i, root in enumerate(bass_roots)
]
bass_buf = Synth("reese_bass").render(bass_notes, timeline=tl, duration_beats=16.0)

# 4. Procedural transition riser on bar 4
riser_buf = SFX.render("riser", duration_seconds=tl.beats_to_seconds(4.0))

# 5. Mix, sidechain-duck pad & bass to drums, and master to -14 LUFS / -1.0 dBTP
session.add_track("drums", drums_buf, trim_db=-5.0)
session.add_track(
    "pad",
    pad_buf,
    trim_db=-8.0,
    fx=FXChain().highpass(160.0).reverb(room_size=0.6, mix=0.25),
)
session.add_track("bass", bass_buf, trim_db=-6.0, fx=FXChain().lowpass(240.0))
session.add_track("riser", riser_buf, trim_db=-10.0, offset_beats=12.0)
session.add_sidechain(target="pad", trigger="drums", threshold_db=-24.0, ratio=4.0)
session.add_sidechain(target="bass", trigger="drums", threshold_db=-22.0, ratio=5.0)

bundle = session.render(Path("outputs/quickstart"), target_lufs=-14.0, ceiling_dbtp=-1.0)
print(f"Mastered mix: {bundle.mix_path}")
print(f"Stems:        {sorted(bundle.stems.keys())}")
```

---

## CLI Reference

```bash
# Check Python, Pedalboard, MeltySynth, DawDreamer/Faust JIT, and local soundbanks
vibewhl doctor

# Browse bundled synths, drum kits, wavetables, samples, and DrumSynth patches
vibewhl sounds
vibewhl sounds --category drums --query kick

# List bundled starter SFZ patches and downloadable SF2/SFZ registries (supports --fields, --summary, --limit/--offset, --compact)
vibewhl banks

# List curated genre production palettes (orchestral, rock, jazz_lofi, electronic, etc.)
vibewhl genres

# Inspect built-in instrument engines (191) and FXChain stages (299)
vibewhl catalog
vibewhl catalog --kind modulators
vibewhl catalog reverb
vibewhl catalog --summary --limit 10 --offset 0 --compact

# Scaffold a starter project directory (writes my_track/song.py) and render it
# (supports --delivery-preset, --format, --section, --bars, --tracks, --bypass-mastering, --master-look, --target-lufs, --ceiling-dbtp, --dry-run, --bus-stems, --report, --stem-diagnostics, --quiet; --json and --compact on every subcommand; --dry-run and --force overwrite guards on mutating commands)
vibewhl init my_track
vibewhl render my_track/song.py --delivery-preset spotify --dry-run
vibewhl render my_track/song.py

# Audition any bundled synth, physical/spectral preset, drum preset, sample, or DrumSynth patch
vibewhl preview supersaw --note C4,E4,G4 --duration 1.0 -o preview.wav

# Export/import DAWproject (.dawproject), REAPER (.rpp), MIDI, scores, and convert/master/transcribe audio
vibewhl export-dawproject my_track/song.py my_track.dawproject
vibewhl import-dawproject my_track.dawproject -o imported_session.json
vibewhl export-rpp my_track/song.py my_track.rpp
vibewhl import-rpp my_track.rpp -o imported_rpp.json
vibewhl export-otio my_track/song.py my_track.otio
vibewhl import-otio my_track.otio --json
vibewhl convert my_track/outputs/mix.wav my_track/outputs/mix.flac
vibewhl master my_track/outputs/mix.wav my_track/outputs/mastered.wav --preset spotify
vibewhl transcribe my_track/outputs/mix.wav my_track/outputs/melody.mid --mode melody
vibewhl extract-groove my_track/outputs/mix.wav --json
vibewhl warp my_track/outputs/mix.wav -o my_track/outputs/warped.wav --source-bpm 120 --target-bpm 126 --mode complex
vibewhl reverse-engineer my_track/outputs/mix.wav --json
vibewhl import-midi my_track/outputs/melody.mid --json
vibewhl export-midi my_track/song.py my_track/outputs/song.mid
vibewhl export-score my_track/outputs/melody.mid my_track/outputs/song.musicxml
vibewhl import-score my_track/outputs/song.musicxml --json
vibewhl export-cues my_track/song.py my_track/outputs/cues.edl
vibewhl import-cues my_track/outputs/cues.edl --json
vibewhl inspect my_track/song.py --json
vibewhl validate my_track/song.py --strict
vibewhl restore my_track/outputs/mix.wav my_track/outputs/restored.wav --mode denoise
vibewhl tag my_track/outputs/mix.flac --title "Demo" --replaygain
vibewhl master-album my_track/outputs/mix.wav my_track/outputs/restored.wav --out my_track/outputs/album_out --title "Demo EP" --preset spotify --dry-run
vibewhl batch-process my_track/outputs/mix.wav --out-dir my_track/outputs/batch_out --dry-run

# Collect portable asset bundles, relink moved assets, and run batch render queues (`vibewhl render-queue queue.yaml --json`)
vibewhl collect my_track/song.py --out my_track_bundle
vibewhl relink my_track_bundle --search-dir ./soundbanks --dry-run

# Run deterministic AudioAnalyzer metering, musical analysis (--musical), serialize curves, and diff against a baseline
vibewhl analyze my_track/outputs/mix.wav
vibewhl analyze my_track/outputs/mix.wav --json --curve-mode downsampled -o my_track/outputs/report.json
vibewhl analyze my_track/outputs/mix.wav --compare my_track/outputs/report.json
vibewhl diff my_track/outputs/mix.wav my_track/outputs/restored.wav --align --json
vibewhl trim my_track/outputs/mix.wav my_track/outputs/trimmed.wav
vibewhl split my_track/outputs/mix.wav my_track/outputs/split_clips
vibewhl concat my_track/outputs/mix.wav my_track/outputs/trimmed.wav -o my_track/outputs/concat.wav
vibewhl normalize my_track/outputs/mix.wav my_track/outputs/normalized.wav --mode lufs --target -14.0
vibewhl plot my_track/outputs/mix.wav my_track/outputs/spectrogram.png --kind spectrogram
vibewhl ir-capture sweep -o my_track/outputs/sweep.wav --duration 1.0

# Separate mixes into 4- or 6-stem WAVs and replace/double drum transients (`vibewhl separate-stems`, `vibewhl replace-drums`)
vibewhl separate-stems my_track/outputs/mix.wav --out-dir my_track/outputs/sep_stems --mode 4stem
vibewhl replace-drums my_track/outputs/mix.wav --out my_track/outputs/replaced_drums.wav --bpm 120

# Preview (--dry-run) or download a SoundFont2 / multi-sample SFZ bank into soundbanks
vibewhl fetch-assets --soundfont generaluser-gs --dry-run
vibewhl fetch-assets --sfz sso --dry-run

# Preview (--dry-run) or download all curated SFZ banks for a genre palette
vibewhl fetch-genre orchestral --dry-run
```

### Soundbank Storage & Version Locking

Downloaded SF2 and SFZ soundbanks are pinned to immutable commit SHAs / release tags with SHA-256 verification and versioned `.vibewhl-bank.json` manifests. Storage follows a predictable precedence chain (and never uses `~/.cache/`):

1. Explicit `--dir` / `assets_dir=` argument
2. `VIBEWHL_ASSETS_DIR` environment variable
3. Existing project-local `./soundbanks/` directory (if already present)
4. OS-standard user data directory via `platformdirs`:
   - Linux: `~/.local/share/vibewhl/soundbanks`
   - macOS: `~/Library/Application Support/vibewhl/soundbanks`
   - Windows: `%LOCALAPPDATA%\vibewhl\soundbanks`

---

## Architecture Notes

- **LLVM Import Order (Linux):** `import vibewhl` installs a lazy `sys.meta_path` import guard (`_DawdreamerLLVMImportGuard`) that automatically loads `dawdreamer` before `librosa`/`numba`/`llvmlite` to avoid LLVM runtime symbol clashes (`SIGSEGV`) on Linux without eagerly slowing down lightweight CLI commands. Always import `vibewhl` (or `dawdreamer`) first when combining with `librosa`/`numba`.
- **Buffer Contract:** Internal DSP operates on `AudioBuffer` wrapping `(2, N)` `float32` NumPy arrays at `48,000 Hz`. Use `buf.to_frames_channels()` / `AudioBuffer.from_frames_channels()` when interfacing with `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
- **True-Peak Mastering:** `master_bus` uses `pedalboard.BrickwallLimiter(ceiling_db=..., true_peak=True)` with an iterative `pyloudnorm` loudness loop (`±0.15 LU`) and 8× `soxr` `VHQ` oversampled true-peak verification.

See [`GLOSSARY.md`](GLOSSARY.md), [`SPEC.md`](SPEC.md), and [`docs/adr/`](docs/adr/) for detailed design records.

---

## Development

```bash
# Clone and install with dev dependencies
git clone https://github.com/apicalshark/vibewhl.git
cd vibewhl
uv sync --group dev

# Lint
uv run ruff check src tests

# Test suite
uv run pytest

# Build wheel & sdist
uv build
```

---

## License

`vibewhl` is licensed under the **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)).
See [`NOTICE`](NOTICE) for third-party component and bundled sample attributions.
