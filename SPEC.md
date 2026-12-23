# SPEC.md — `vibewhl` Autonomous Music Production Package

> Verified against primary-source research in [`reference/`](./reference/README.md). Domain vocabulary is defined in [`GLOSSARY.md`](./GLOSSARY.md), agent engineering rules in [`AGENTS.md`](./AGENTS.md), and key trade-offs in [`docs/adr/`](./docs/adr/).

## 1. Mission & Immutable Constraints

Build **`vibewhl`**, a self-contained, pure-Python headless Digital Audio Workstation (DAW) and procedural sound effects engine managed strictly via **`uv`**.

### Hard Architectural Rules
1. **Pure `uv` Packaging Only:** Initialize and manage everything with `uv` (`pyproject.toml` + `uv.lock`). Zero Docker, zero system package managers (`apt`/`brew`), and zero manual post-install steps. All commands run via `uv run ...`.
2. **Zero External VST3 / GUI Binaries:** Do NOT use `.vst3`, `.au`, `.dll`, X11, or `Xvfb`. Rely strictly on pure PyPI wheels and vendored pure-Python MIT modules:
   - **`pedalboard`** (Spotify's native C++ studio FX: parametric EQ via `PeakFilter`/`LowShelfFilter`/`HighShelfFilter`, filters, `Compressor`, `BrickwallLimiter`, `Reverb`, `Chorus`, `Distortion`, `Delay`, `PitchShift`, `Gain`).
   - **`dawdreamer`** (bundled `libfaust` DSP compiler for custom synths, SFX, de-esser, and DAG audio graph routing for sidechain compression).
   - **Dual-Backend SoundFont2 Engine:** `pyfluidsynth>=1.4.0` C-speed acceleration when `libfluidsynth` is present, with vendored MIT **`py-meltysynth`** (`sinshu/py-meltysynth`, NOT on PyPI) as the zero-system-dependency pure-Python fallback (ADR 0010).
3. **Zero Text-to-Audio Diffusion:** Never use text-to-audio diffusion APIs. Every sound must be deterministically synthesized via Faust DSP or SF2/SFZ/sample playback.
4. **Standardized Memory Buffer (`AudioBuffer`):** Every internal audio module MUST operate at **48,000 Hz**, **`float32`**, stereo NumPy arrays of shape **`(2, num_samples)`**. Resample (via `soxr`) and upmix mono buffers at module boundaries; transpose via explicit helpers when calling `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
5. **LLVM Import Safety:** `vibewhl/__init__.py` MUST import `dawdreamer` before any module that imports `librosa` or `numba` to avoid LLVM symbol-clash `SIGSEGV` on Linux.
6. **Render Output (`Render Bundle`):** Every `Session.render()` call outputs:
   - `mix.wav` (mastered stereo **Mix**)
   - `stems/*.wav` (isolated **Stems** per **Track**)

---

## 2. Verified Dependency Contract (`pyproject.toml`)

- Python: `>=3.11,<3.13` (pinned to `3.12` in `.python-version`).
- Core runtime (16): `numpy>=1.26.0`, `scipy>=1.12.0`, `soxr>=1.0.0`, `soundfile>=0.12.1`, `pydantic>=2.7.0`, `pyyaml>=6.0.1`, `pedalboard>=0.9.20`, `dawdreamer>=0.9.0`, `librosa>=0.11.0,<1.0`, `pyloudnorm>=0.2.0`, `typer>=0.12.0`, `httpx>=0.27.0`, `platformdirs>=4.2.0`, `mido>=1.3.3`, `setuptools<85`, `pyfluidsynth>=1.4.0`.
- Optional extras: none.
- Dev group (4): `pytest>=8.0.0`, `pytest-xdist>=3.6.0`, `ruff>=0.8.0`, `twine>=6.0.0`.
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
│   ├── __init__.py                 # Imports dawdreamer first; exports Session, Synth, SoundFont, SFX, FXChain, Playlist, Pattern, Section
│   ├── analysis.py                 # Compatibility facade for core.analysis
│   ├── assets.py                   # 4-step `get_assets_dir()` (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing `./soundbanks/` -> `platformdirs`, never `~/.cache/`) + 21 starter SFZ, 4 SF2, 69 SFZ banks
│   ├── cli.py                      # `vibewhl doctor`, `init`, `preview`, `fetch-assets`, `banks`, `genres`, `fetch-genre`, `sounds`, `catalog`, `analyze`, `export-dawproject`, `import-dawproject` (plus `cli_preview.py`, `cli_templates.py`)
│   ├── foley.py / genres.py        # Top-level facades for procedural foley and genre palettes
│   ├── core/                       # Engine core: `buffer.py`, `timeline.py`, `meter.py`, `pattern.py`, `playlist.py`, `session.py` (`Session.inspect_text()`), `automation.py`, `modulation.py`, `midi_fx.py`, `midi_io.py`, `dawproject.py`, `interchange.py`, `export.py`, `dither.py`, `playback.py`, `presets.py`, `registry.py`, `workflow.py`, `faust_util.py`, `sms_synth.py`, `reverse_engineer.py`, `analysis.py` (`AudioAnalyzer`), `catalog.py` (`instrument_catalog()` (20 instruments) & `effect_catalog()` (110 FX stages))
│   ├── instruments/                # Instrument engines: `_vendor/meltysynth.py`, `soundfont.py` (dual-backend `auto`/`fluidsynth`/`meltysynth`), `sfz.py`, `drum_kit.py` (35 procedural `DRUM_PRESETS`), `drumsynth.py`, `faust_synths.py` (86 Faust synths `SYNTH_PRESETS`), `faust_world.py`, `faust_sfx.py` (8 Faust SFX), `parameterized_synths.py`, `wavetable.py`, `granular.py`, `sampler.py`, `sample_library.py`, `foley.py`, `studio.py`, `genres.py` (8 curated `GENRE_PALETTES`), `protocol.py`
│   ├── fx/                         # Mixing & mastering DSP: `chain.py` (110 cataloged FX stages), `routing.py` (DawDreamer DAG sidechain & parallel routing), `master.py` (iterative `pyloudnorm` `±0.15 LU` + `BrickwallLimiter(true_peak=True)` + 8x `soxr` `VHQ` dBTP verify + 10 `MASTER_LOOKS`), `console.py`, `dynamics.py`, `effects.py`, `reverb.py`, `saturation.py`, `amp_cab.py`, `vocal_dsp.py`, `studio_chains.py`, `racks.py`, `oversample.py`, `validation.py`
│   └── theory/                     # Music theory primitives: `harmony.py`, `groove.py`, `meter.py`, `tuning.py`
└── tests/                          # Unit, DSP gate, interchange, docs-drift, and invariant contract test suites
```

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
   - CLI: `uv run vibewhl doctor`, `uv run vibewhl init`, `uv run vibewhl preview`, `uv run vibewhl fetch-assets`, `uv run vibewhl banks`, `uv run vibewhl genres`, `uv run vibewhl fetch-genre`, `uv run vibewhl sounds`, `uv run vibewhl catalog`, `uv run vibewhl analyze`, `uv run vibewhl export-dawproject`, `uv run vibewhl import-dawproject`.
