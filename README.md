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
- **86 Faust DSP Synths & 8 Procedural SFX** — Polyphonic JIT-compiled Faust synthesizers (`supersaw`, `reese_bass`, `acid_303`, `fm_bell`, `pluck`, `rhodes_ep`, `cinema_braaam`, `choir_pad`, etc.) and parameterized SFX (`riser`, `downlifter`, `sub_drop`, `impact`, `laser`, `wind`, `vinyl_crackle`, `shimmer`). Browse all presets with `vibewhl sounds` or `vibewhl catalog`.
- **SoundFont2 (`.sf2`) & Multi-Sample SFZ (`.sfz`)** — Offline `.sf2` playback via vendored MIT `py-meltysynth` (with automatic `fluidsynth` C-speed acceleration when `libfluidsynth` is present) plus a native pure-Python `.sfz` engine supporting velocity layers, round-robins, loop points, keyswitches, and CC1/CC11 expression.
- **Bundled Offline Sound Library** — Ships with **1,014** ready-to-use bundled samples (including 764 DrumSynth `.ds` patches), **35** procedural drum presets, **4** bandlimited mipmap wavetables (`moog`, `saw`, `sqr`, `tri`), and **21** offline starter `.sfz` patches—plus CLI downloaders for **4** GM SoundFonts, **69** curated CC0/CC-BY SFZ banks, and **8** genre palettes (`vibewhl banks`, `vibewhl genres`).
- **Console-Style Mixing, Arrangement & Mastering (`Session`)** — Full channel strips (gain, constant-power pan, M/S width, phase invert), submix `Bus`es, shared send/return Aux `Bus`es, breakpoint `AutomationLane`s, `Playlist` / `Pattern` / `Section` arrangement, `Session.inspect_text()` topology summaries, `FXChain` (110 studio FX stages across Pedalboard + Faust split-band de-esser + true-stereo `fftconvolve` convolution reverb), DawDreamer DAG `SidechainRoute` ducking, and 2-pass ITU-R BS.1770 mastering with **10** mastering looks (`±0.2 LUFS` with `BrickwallLimiter(true_peak=True)` verified via 8× `soxr` oversampling `<= -1.0 dBTP`).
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
session.add_track("drums", drums_buf, fader_db=-6.0)
session.add_track(
    "pad",
    pad_buf,
    fader_db=-8.0,
    fx=FXChain().highpass(160.0).reverb(room_size=0.6, wet_level=0.25),
)
session.add_track("bass", bass_buf, fader_db=-6.0, fx=FXChain().lowpass(240.0))
session.add_track("riser", riser_buf, fader_db=-10.0, offset_beats=12.0)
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

# List bundled starter SFZ patches and downloadable SF2/SFZ registries
vibewhl banks

# List curated genre production palettes (orchestral, rock, jazz_lofi, electronic, etc.)
vibewhl genres

# Inspect built-in instrument engines (20) and FXChain stages (110)
vibewhl catalog
vibewhl catalog reverb

# Scaffold a starter project, render it to audio, and audition a bundled sound
vibewhl init my_track
vibewhl render my_track/song.py
vibewhl preview supersaw -o preview.wav

# Export a song script to .dawproject, or import an archive and write Session inspection JSON
vibewhl export-dawproject my_track/song.py my_track.dawproject
vibewhl import-dawproject my_track.dawproject -o imported_session.json

# Run deterministic AudioAnalyzer metering on a rendered WAV file
vibewhl analyze my_track/outputs/mix.wav
vibewhl analyze my_track/outputs/mix.wav --json -o my_track/outputs/report.json

# Download a SoundFont2 or multi-sample SFZ bank into the resolved soundbanks directory
vibewhl fetch-assets --soundfont generaluser-gs
vibewhl fetch-assets --sfz sso

# Download all curated SFZ banks for a genre palette
vibewhl fetch-genre orchestral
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

- **LLVM Import Order (Linux):** `import vibewhl` imports `dawdreamer` before `librosa`/`numba` to avoid LLVM runtime symbol clashes (`SIGSEGV`) on Linux. Always import `vibewhl` (or `dawdreamer`) first when combining with `librosa`/`numba`.
- **Buffer Contract:** Internal DSP operates on `AudioBuffer` wrapping `(2, N)` `float32` NumPy arrays at `48,000 Hz`. Use `buf.to_frames_channels()` / `AudioBuffer.from_frames_channels()` when interfacing with `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
- **True-Peak Mastering:** `master_bus` uses `pedalboard.BrickwallLimiter(ceiling_db=..., true_peak=True)` with an iterative `pyloudnorm` loudness loop and 8× `soxr` oversampled true-peak verification.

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
