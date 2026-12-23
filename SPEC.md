# SPEC.md — `vibewhl` Autonomous Music Production Package

> Verified against primary-source research in [`reference/`](./reference/README.md). Domain vocabulary is defined in [`GLOSSARY.md`](./GLOSSARY.md), agent engineering rules in [`AGENTS.md`](./AGENTS.md), and key trade-offs in [`docs/adr/`](./docs/adr/).

## 1. Mission & Immutable Constraints

Build **`vibewhl`**, a self-contained, pure-Python headless Digital Audio Workstation (DAW) and procedural sound effects engine managed strictly via **`uv`**.

### Hard Architectural Rules
1. **Pure `uv` Packaging Only:** Initialize and manage everything with `uv` (`pyproject.toml` + `uv.lock`). Zero Docker, zero system package managers (`apt`/`brew`), and zero manual post-install steps. All commands run via `uv run ...`.
2. **Zero External VST3 / GUI Binaries:** Do NOT use `.vst3`, `.au`, `.dll`, X11, or `Xvfb`. Rely strictly on pure PyPI wheels and vendored pure-Python MIT modules:
   - **`pedalboard`** (Spotify's native C++ studio FX: parametric EQ via `PeakFilter`/`LowShelfFilter`/`HighShelfFilter`, filters, `Compressor`, `BrickwallLimiter`, `Reverb`, `Chorus`, `Distortion`, `Delay`, `PitchShift`, `Gain`).
   - **`dawdreamer`** (bundled `libfaust` DSP compiler for custom synths, SFX, de-esser, and DAG audio graph routing for sidechain compression).
   - **Vendored `py-meltysynth`** (`sinshu/py-meltysynth`, MIT — NOT on PyPI) as the default pure-Python SoundFont2 `.sf2` engine, with explicit opt-in `--extra fluidsynth` (`pyfluidsynth>=1.4.0`, `backend="fluidsynth"`) C-speed acceleration per ADR 0012.
3. **Zero Text-to-Audio Diffusion:** Never use text-to-audio diffusion APIs. Every sound must be deterministically synthesized via Faust DSP or SF2/SFZ/sample playback.
4. **Standardized Memory Buffer (`AudioBuffer`):** Every internal audio module MUST operate at **48,000 Hz**, **`float32`**, stereo NumPy arrays of shape **`(2, num_samples)`**. Resample (via `soxr`) and upmix mono buffers at module boundaries; transpose via explicit helpers when calling `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
5. **LLVM Import Safety:** `vibewhl/__init__.py` MUST import `dawdreamer` before any module that imports `librosa` or `numba` to avoid LLVM symbol-clash `SIGSEGV` on Linux.
6. **Render Output (`Render Bundle`):** Every `Session.render()` call outputs:
   - `mix.wav` (mastered stereo **Mix**)
   - `stems/*.wav` (isolated **Stems** per **Track**)

---

## 2. Verified Dependency Contract (`pyproject.toml`)

- Python: `>=3.11,<3.13` (pinned to `3.12` in `.python-version`).
- Core runtime (14): `numpy>=1.26.0`, `scipy>=1.12.0`, `soxr>=1.0.0`, `soundfile>=0.12.1`, `pydantic>=2.7.0`, `pyyaml>=6.0.1`, `pedalboard>=0.9.20`, `dawdreamer>=0.9.0`, `librosa>=0.11.0,<1.0`, `pyloudnorm>=0.2.0`, `typer>=0.12.0`, `httpx>=0.27.0`, `platformdirs>=4.2.0`, `mido>=1.3.3`.
- Optional extras:
  - `fluidsynth`: `pyfluidsynth>=1.4.0` (explicit opt-in host FluidSynth acceleration; ADR 0012)
- Dev group (6): `import-linter>=2.0`, `mypy>=1.15.0`, `pytest>=8.0.0`, `pytest-xdist>=3.6.0`, `ruff>=0.8.0`, `twine>=6.0.0`.
- Licensing note: `dawdreamer` and `pedalboard` are GPLv3; vendored `py-meltysynth` is MIT.

---

## 3. Repository Layout & Layer Dependency Rules

```text
vibewhl/
├── AGENTS.md
├── GLOSSARY.md
├── SPEC.md
├── docs/adr/                       # Architecture Decision Records (incl. ADR 0010 layered DAG)
├── reference/                      # Primary-source online research library
├── .agents/
│   ├── rules/vibewhl-dev.md
│   └── skills/vibe-producer/SKILL.md
├── pyproject.toml
├── src/vibewhl/
│   ├── __init__.py                 # Imports dawdreamer first; exports Session, Synth, SoundFont, SFX, FXChain, Playlist, Pattern, Section
│   ├── cli.py                      # `vibewhl doctor`, `vibewhl init`, `vibewhl render`, `vibewhl preview`, `vibewhl fetch-assets`, `vibewhl banks`, `vibewhl genres`, `vibewhl fetch-genre`, `vibewhl sounds`, `vibewhl catalog`, `vibewhl analyze`, `vibewhl export-dawproject`, `vibewhl import-dawproject`
│   ├── analysis.py                 # Canonical `vibewhl.analysis` facade (`AudioAnalyzer`, `analyze_audio`, `compare_reports`)
│   ├── genres.py                   # Canonical `vibewhl.genres` facade (`GENRE_PALETTES`, `configure_genre_console`, genre generators)
│   ├── foley.py                    # Canonical `vibewhl.foley` procedural foley & transition generators
│   ├── assets.py                   # 4-step `get_assets_dir()` (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing `./soundbanks/` -> `platformdirs`, never `~/.cache/`) + 21 starter SFZ, 4 SF2, 69 SFZ banks
│   ├── theory/                     # Layer 0: pure music theory, meter, tuning, groove, and note events (never imports `core`)
│   │   ├── events.py               # Canonical `NoteEvent` & `NoteExpression` leaf primitives
│   │   ├── meter.py                # Canonical `MeterMap`, `MeterChange`, `PolymeterOverlay`
│   │   ├── harmony.py              # Pitch parsing, scales, chords, Roman numerals, voice leading
│   │   ├── groove.py               # Groove templates, humanization, strumming, arpeggiation, rhythm patterns
│   │   └── tuning.py               # 12-TET, Scala `.scl`/`.kbm`, maqam, raga, pelog/slendro tuning systems
│   ├── core/                       # Layer 1: audio buffer, timeline, patterns, playlist, leaf DSP/params, preset schemas, analysis, export
│   │   ├── buffer.py               # AudioBuffer validating (2, N) float32 @ 48000 Hz + resampling/channel helpers
│   │   ├── dsp.py                  # Shared leaf DSP/metering helpers (RBJ time-varying biquads, true-peak dBTP, LUFS, time-stretch)
│   │   ├── params.py               # Shared leaf parameter metadata (`Param`, `ParameterSpec`)
│   │   ├── timeline.py             # BPM, bars/beats <-> exact sample index conversion, `Timeline`, `CCEvent`, `PitchBendEvent`
│   │   ├── midi_fx.py              # `MidiFXChain` non-destructive MIDI FX processing
│   │   ├── pattern.py              # Reusable `Pattern` note/CC/pitch-bend containers and pure value transforms
│   │   ├── playlist.py             # Hybrid `Playlist`, `PatternClip`/`AudioClip`, `Section` lane, and `ChordLane`
│   │   ├── presets.py              # Pure Pydantic preset schemas (`Preset`, `FXStageSpec`, `NoteSpec`, `CCSpec`, `PitchBendSpec`)
│   │   └── analysis.py             # Deterministic `AudioAnalyzer` / `analyze_audio()` / `compare_reports()` metering for `vibewhl analyze`
│   ├── instruments/                # Layer 2: playable synthesis and sample engines
│   │   ├── _vendor/meltysynth.py   # Vendored sinshu/py-meltysynth (MIT; excluded from boundary/lint checks)
│   │   ├── soundfont.py            # SF2 engine (vendored `py-meltysynth` default + opt-in `--extra fluidsynth` backend)
│   │   ├── drum_kit.py             # `DrumKit` + 35 procedural `DRUM_PRESETS`
│   │   ├── genres.py               # 8 curated `GENRE_PALETTES` (re-exported canonically via `vibewhl.genres` / `vibewhl genres`)
│   │   ├── parameterized_synths.py # `SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`
│   │   ├── granular.py             # `GranularSynth`
│   │   ├── faust_synths.py         # 86 Faust synths (`SYNTH_PRESETS`: `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`, etc.; browse via `vibewhl sounds` / `vibewhl catalog`)
│   │   └── faust_sfx.py            # 8 Faust SFX: riser, downlifter, sub_drop, impact, laser, wind, vinyl_crackle, shimmer
│   ├── fx/                         # Layer 2: studio effects, routing, mastering, and FX preset builders
│   │   ├── chain.py                # Chainable Pedalboard wrapper + Faust split-band de-esser (132 cataloged FX stages)
│   │   ├── routing.py              # DawDreamer DAG sidechain ducking, parallel saturation, dynamic vocal pocket
│   │   ├── master.py               # Iterative pyloudnorm LUFS (`±0.15 LU`) + BrickwallLimiter(true_peak=True) + 8x soxr VHQ dBTP verify + 10 `MASTER_LOOKS`
│   │   └── presets.py              # Lossless `FXChain` <-> `Preset` serialization and allowlisted builders
│   └── assembly/                   # Layer 3: multi-backend orchestration, discovery catalogs, registry, workflow, and `.dawproject` interchange
│       ├── session.py              # Session (`trim_db`/`fader_db`, `replace_track`, `remove_track`, `Session.validate()`, `Session.inspect()`, `Session.inspect_text()`, `list_targets()`), Track, Bus -> Render Bundle
│       ├── dawproject.py           # Pure-Python `.dawproject` v1.0 XML/ZIP import and export
│       ├── catalog.py              # `instrument_catalog()` (20 instruments) & `effect_catalog()` (132 FX stages)
│       ├── registry.py             # `InstrumentRegistry` & `get_instrument_registry()`
│       ├── presets.py              # Multi-instrument `build_instrument_from_preset()` and preset assembly helpers
│       └── workflow.py             # `create_studio_session()` 4-bus + 2-aux studio console template
└── tests/
    ├── test_core_fx.py
    ├── test_instruments.py
    └── test_import_boundaries.py   # Automated AST DAG & circular-import boundary enforcement
```

### Layer Dependency DAG (ADR 0010)
All non-vendored modules under `src/vibewhl/` MUST strictly follow the acyclic dependency hierarchy:

```text
theory (0) -> core (1) -> fx / instruments / assets (2) -> assembly (3) -> cli / root (4)
```

- **Downward-only runtime imports:** Higher layers may import lower layers; lower layers MUST NOT import higher layers (top-level or function-body). `if TYPE_CHECKING:` blocks and `src/vibewhl/instruments/_vendor/` are excluded.
- **Zero runtime circular SCCs:** No circular dependency cycles across any non-vendored modules.
- **Peer Layer 2 isolation:** `instruments` MUST NOT import private (`_`-prefixed) helpers from `fx`, and `fx` MUST NOT import `instruments`. Shared DSP and metering helpers belong in `vibewhl.core.dsp`.
- **CI enforcement:** `uv run pytest tests/test_import_boundaries.py` verifies all boundary rules on every pull request.

---

## 4. Phased Execution Plan

1. **Milestone 1 — Core, FX & Session (`core/`, `fx/`):**
   - `AudioBuffer`, `Timeline`, `NoteEvent`, `FXChain` (Pedalboard + Faust de-esser), `routing.py` (DawDreamer 4-in/2-out sidechain ducking), `master_bus` (iterative LUFS `±0.15 LU` + `BrickwallLimiter(true_peak=True)` + `soxr` 8× `VHQ` `<= -1.0 dBTP`), and `Session.render()` emitting the **Render Bundle**.
   - Gate: `uv run pytest tests/test_core_fx.py` + `uv run ruff check src tests`.
2. **Milestone 2 — Instruments, SoundFont & Procedural SFX (`instruments/`, `assets.py`):**
   - `assets.py` resolving soundbanks via 4-step `get_assets_dir()` precedence (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing project-local `./soundbanks/` -> OS-standard `platformdirs` user data directory, never `~/.cache/`) plus 21 bundled offline starter `.sfz` patches, 4 GM SoundFonts, and 69 downloadable SFZ banks.
   - Vendored `py-meltysynth` SF2 renderer (`array("f")` zero-copy bridge), 86 polyphonic Faust synths (`SYNTH_PRESETS`, e.g. `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`), 35 procedural drum presets (`DRUM_PRESETS`), 10 mastering looks (`MASTER_LOOKS`), 8 genre palettes (`GENRE_PALETTES`), and 8 procedural Faust SFX (`riser`, `downlifter`, `sub_drop`, `impact`, `laser`, `wind`, `vinyl_crackle`, `shimmer`).
   - Gate: `uv run pytest tests/test_instruments.py` rendering an 8-bar arrangement mixing SF2 drums, Faust bass/lead, and a 4-bar riser.
3. **Milestone 3 — CLI (`cli.py`):**
   - CLI: `uv run vibewhl doctor`, `uv run vibewhl init <dir>`, `uv run vibewhl render <script>`, `uv run vibewhl preview <sound_id>`, `uv run vibewhl fetch-assets [--dry-run]`, `uv run vibewhl banks`, `uv run vibewhl genres`, `uv run vibewhl fetch-genre <genre> [--dry-run]`, `uv run vibewhl sounds`, `uv run vibewhl catalog`, `uv run vibewhl analyze <wav> [--compare <baseline>] [--curve-mode full|downsampled|none]`, `uv run vibewhl export-dawproject <script> <output.dawproject>`, `uv run vibewhl import-dawproject <archive.dawproject> [-o <session.json>]`.
