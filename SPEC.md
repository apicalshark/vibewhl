# SPEC.md — `vibewhl` Autonomous Music Production Package

> Verified against primary-source research in [`reference/`](./reference/README.md). Domain vocabulary is defined in [`GLOSSARY.md`](./GLOSSARY.md), agent engineering rules in [`AGENTS.md`](./AGENTS.md), and key trade-offs in [`docs/adr/`](./docs/adr/).

## 1. Mission & Immutable Constraints

Build **`vibewhl`**, a self-contained, pure-Python headless Digital Audio Workstation (DAW) and procedural sound effects engine managed strictly via **`uv`**.

### Hard Architectural Rules
1. **Pure `uv` Packaging Only:** Initialize and manage everything with `uv` (`pyproject.toml` + `uv.lock`). Zero Docker, zero system package managers (`apt`/`brew`), and zero manual post-install steps. All commands run via `uv run ...`.
2. **Zero External VST3 / GUI Binaries:** Do NOT use `.vst3`, `.au`, `.dll`, X11, or `Xvfb`. Rely strictly on pure PyPI wheels and vendored pure-Python MIT modules:
   - **`pedalboard`** (Spotify's native C++ studio FX: parametric EQ via `PeakFilter`/`LowShelfFilter`/`HighShelfFilter`, filters, `Compressor`, `BrickwallLimiter`, `Reverb`, `Chorus`, `Distortion`, `Delay`, `PitchShift`, `Gain`).
   - **`dawdreamer`** (bundled `libfaust` DSP compiler for custom synths, SFX, de-esser, and DAG audio graph routing for sidechain compression).
   - **Vendored `py-meltysynth`** (`sinshu/py-meltysynth`, MIT — NOT on PyPI) for SoundFont2 `.sf2` drums, pianos, strings, and guitars, with optional `pyTinySoundFont` fast-path behind a shared renderer interface.
3. **Zero Text-to-Audio Diffusion:** Never use text-to-audio diffusion APIs. Every sound must be deterministically synthesized via Faust DSP or SF2/SFZ/sample playback.
4. **Standardized Memory Buffer (`AudioBuffer`):** Every internal audio module MUST operate at **48,000 Hz**, **`float32`**, stereo NumPy arrays of shape **`(2, num_samples)`**. Resample (via `soxr`) and upmix mono buffers at module boundaries; transpose via explicit helpers when calling `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
5. **LLVM Import Safety:** `vibewhl/__init__.py` MUST import `dawdreamer` before any module that imports `librosa` or `numba` to avoid LLVM symbol-clash `SIGSEGV` on Linux.
6. **Render Output (`Render Bundle`):** Every `Session.render()` call outputs:
   - `mix.wav` (mastered stereo **Mix**)
   - `stems/*.wav` (isolated **Stems** per **Track**)

---

## 2. Verified Dependency Contract (`pyproject.toml`)

- Python: `>=3.11,<3.13` (pinned to `3.12` in `.python-version`).
- Core runtime: `numpy>=1.26.0`, `scipy>=1.12.0`, `soxr>=1.0.0`, `soundfile>=0.12.1`, `pydantic>=2.7.0`, `pyyaml>=6.0.1`, `pedalboard>=0.9.20`, `dawdreamer>=0.9.0`, `librosa>=0.11.0,<1.0`, `pyloudnorm>=0.2.0`, `typer>=0.12.0`, `httpx>=0.27.0`, `mido>=1.3.3`, `pyfluidsynth>=1.4.0`.
- Optional extras:
  - `fast-sf2`: `pyTinySoundFont>=0.0.1`
- Dev group: `pytest>=8.0.0`, `ruff>=0.8.0`.
- Licensing note: `dawdreamer` and `pedalboard` are GPLv3; vendored `py-meltysynth` is MIT.

---

## 3. Repository Layout

```text
vibewhl/
├── AGENTS.md
├── GLOSSARY.md
├── SPEC.md
├── docs/adr/                       # Architecture Decision Records
├── reference/                      # Primary-source online research library
├── .agents/
│   ├── rules/vibewhl-dev.md
│   └── skills/vibe-producer/SKILL.md
├── pyproject.toml
├── src/vibewhl/
│   ├── __init__.py                 # Imports dawdreamer first (ADR 0005); curated lazy root facade (38 active exports in `__all__`, e.g. `Session`, `Synth`, `SoundFont`, `SFX`, `FXChain`, `Playlist`, `Pattern`, `Section`, `Key`, `Chord`) + `_DEPRECATED_EXPORTS` -> canonical subpackages (ADR 0010)
│   ├── cli.py                      # `vibewhl doctor`, `init`, `preview`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`, `export-dawproject`, `import-dawproject`
│   ├── assets.py                   # 4-step `get_assets_dir()` (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing `./soundbanks/` -> `platformdirs`, never `~/.cache/`) + 21 starter SFZ, 4 SF2, 69 SFZ banks
│   ├── analysis.py                 # Deprecated compatibility shim -> `vibewhl.core` (removed in v0.4.0)
│   ├── foley.py                    # Deprecated compatibility shim -> `vibewhl.instruments` (removed in v0.4.0)
│   ├── genres.py                   # Deprecated compatibility shim -> `vibewhl.instruments` / `vibewhl.core` / `vibewhl.fx` / `vibewhl.theory` (removed in v0.4.0)
│   ├── core/                       # Canonical `vibewhl.core` lazy facade (buffers, timeline, MIDI/presets/modulation, analysis, SMS, sessions)
│   │   ├── __init__.py             # Lazy re-exports for all `vibewhl.core` public symbols
│   │   ├── buffer.py               # AudioBuffer validating (2, N) float32 @ 48000 Hz + resampling/channel helpers
│   │   ├── timeline.py             # BPM, bars/beats <-> exact sample index conversion, NoteEvent structures
│   │   ├── pattern.py              # Reusable `Pattern` note/CC/pitch-bend containers and pure value transforms
│   │   ├── playlist.py             # Hybrid `Playlist`, `PatternClip`/`AudioClip`, `Section` lane, and `ChordLane`
│   │   ├── catalog.py              # `instrument_catalog()` (20 instruments) & `effect_catalog()` (110 FX stages)
│   │   ├── analysis.py             # Deterministic `AudioAnalyzer` / `analyze_audio()` metering for `vibewhl analyze`
│   │   └── session.py              # Session, Track, Bus orchestration, `Session.inspect_text()` -> Render Bundle
│   ├── instruments/                # Canonical `vibewhl.instruments` lazy facade (synths, SF2/SFZ, samplers, foley, genre palettes)
│   │   ├── __init__.py             # Lazy re-exports for all `vibewhl.instruments` public symbols
│   │   ├── _vendor/meltysynth.py   # Vendored sinshu/py-meltysynth (MIT)
│   │   ├── soundfont.py            # SF2 engine (array("f") zero-copy bridge + optional fast-sf2 backend)
│   │   ├── drum_kit.py             # `DrumKit` + 35 procedural `DRUM_PRESETS`
│   │   ├── foley.py                # Procedural foley & cartoon SFX (`FOLEY_PRESETS`, `render_foley`, etc.)
│   │   ├── genres.py               # 8 curated `GENRE_PALETTES` (`vibewhl genres`)
│   │   ├── faust_synths.py         # 86 Faust synths (`SYNTH_PRESETS`: `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`, etc.; browse via `vibewhl sounds` / `vibewhl catalog`)
│   │   └── faust_sfx.py            # 8 Faust SFX: riser, downlifter, sub_drop, impact, laser, wind, vinyl_crackle, shimmer
│   ├── fx/                         # Canonical `vibewhl.fx` lazy facade (FXChain, routing, racks, studio chains, vocal DSP, mastering)
│   │   ├── __init__.py             # Lazy re-exports for all `vibewhl.fx` public symbols
│   │   ├── chain.py                # Chainable Pedalboard wrapper + Faust split-band de-esser (62 cataloged FX stages)
│   │   ├── routing.py              # DawDreamer DAG sidechain ducking, parallel saturation, dynamic vocal pocket
│   │   └── master.py               # Iterative pyloudnorm LUFS + BrickwallLimiter(true_peak=True) + 4x soxr dBTP verify + 10 `MASTER_LOOKS`
│   └── theory/                     # Canonical `vibewhl.theory` lazy facade (harmony, groove/rhythm, meter, microtonal tuning)
│       ├── __init__.py             # Lazy re-exports for all `vibewhl.theory` public symbols
│       ├── harmony.py              # `Key`, `Chord`, `voice_lead`, progressions, scales & maqam
│       ├── groove.py               # `GrooveTemplate`, `apply_groove`, `RHYTHM_PATTERNS`, strum/comp helpers
│       ├── meter.py                # `MeterMap`, `MeterChange`, `PolymeterOverlay`
│       └── tuning.py               # `TuningSystem`, `TUNING_PRESETS`, Scala `.scl`/`.kbm` parsers
└── tests/
    ├── test_core_fx.py
    └── test_instruments.py
```

---

## 4. Phased Execution Plan

1. **Milestone 1 — Core, FX & Session (`core/`, `fx/`):**
   - `AudioBuffer`, `Timeline`, `NoteEvent`, `FXChain` (Pedalboard + Faust de-esser), `routing.py` (DawDreamer 4-in/2-out sidechain ducking), `master_bus` (iterative LUFS `±0.2` + `BrickwallLimiter(true_peak=True)` + `soxr` 4× `<= -1.0 dBTP`), and `Session.render()` emitting the **Render Bundle**.
   - Gate: `uv run pytest tests/test_core_fx.py` + `uv run ruff check src tests`.
2. **Milestone 2 — Instruments, SoundFont & Procedural SFX (`instruments/`, `assets.py`):**
   - `assets.py` resolving soundbanks via 4-step `get_assets_dir()` precedence (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing project-local `./soundbanks/` -> OS-standard `platformdirs` user data directory, never `~/.cache/`) plus 21 bundled offline starter `.sfz` patches, 4 GM SoundFonts, and 69 downloadable SFZ banks.
   - Vendored `py-meltysynth` SF2 renderer (`array("f")` zero-copy bridge), 86 polyphonic Faust synths (`SYNTH_PRESETS`, e.g. `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`), 35 procedural drum presets (`DRUM_PRESETS`), 10 mastering looks (`MASTER_LOOKS`), 8 genre palettes (`GENRE_PALETTES`), and 8 procedural Faust SFX (`riser`, `downlifter`, `sub_drop`, `impact`, `laser`, `wind`, `vinyl_crackle`, `shimmer`).
   - Gate: `uv run pytest tests/test_instruments.py` rendering an 8-bar arrangement mixing SF2 drums, Faust bass/lead, and a 4-bar riser.
3. **Milestone 3 — CLI (`cli.py`):**
   - CLI: `uv run vibewhl doctor`, `uv run vibewhl init`, `uv run vibewhl preview`, `uv run vibewhl fetch-assets`, `uv run vibewhl banks`, `uv run vibewhl genres`, `uv run vibewhl fetch-genre`, `uv run vibewhl sounds`, `uv run vibewhl catalog`, `uv run vibewhl analyze`, `uv run vibewhl export-dawproject`, `uv run vibewhl import-dawproject`.
