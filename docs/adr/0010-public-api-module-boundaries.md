# ADR 0010: Public API Module Boundaries & Deprecation Schedule

## Status
Accepted

## Context
As `vibewhl` grew across core DAW primitives, DSP effects, instruments, music theory, and asset management, five overlapping import layers emerged:
- Root `vibewhl/__init__.py` exposed 38 active symbols in `__all__` alongside 262 `_DEPRECATED_EXPORTS` targeting 43 mixed leaf and facade modules.
- Undocumented top-level facade modules (`vibewhl.analysis`, `vibewhl.foley`, `vibewhl.genres`) overlapped the subpackage facades (`vibewhl.core`, `vibewhl.instruments`, `vibewhl.fx`, `vibewhl.theory`) and caused symbol drift (`core.analysis`, `instruments.foley`, and `instruments.genres` symbols missing from subpackage roots).
- `vibewhl.fx/__init__.py` re-exported `MidiFXChain` and `MidiFXStage` from `vibewhl.core.midi_fx`, creating a cross-layer boundary violation.
- Documentation (`SPEC.md`, `ADR 0009`, `.agents/skills/vibe-producer/SKILL.md`) cited conflicting import paths.

Human developers and coding agents need a single, deterministic, well-documented public import boundary.

## Decision

### 1. Canonical Public API Surface
The canonical public Python API of `vibewhl` consists strictly of:
- **`vibewhl` (root package)**: Curated high-frequency production primitives (at most 40 symbols in `__all__`, including `Session`, `Track`, `Bus`, `Pattern`, `Playlist`, `Section`, `NoteEvent`, `Timeline`, `AudioBuffer`, `FXChain`, `Synth`, `DrumKit`, `SoundFont`, `SFZInstrument`, `SampleInstrument`, `SFX`, `StudioBundle`, `Key`, `Chord`, `voice_lead`, `apply_groove`, `master_bus`, `create_studio_session`, `__version__`).
- **`vibewhl.core`**: Core DAW engine primitives — audio buffers, timelines, patterns, playlists, sessions, automation, presets, MIDI I/O, MIDI FX (`MidiFXChain`, `MidiFXStage`), modulation, catalogs, analysis (`AudioAnalyzer`, `analyze_audio`, `AudioAnalysisReport`, `ReportDiff`, `compare_reports`), SMS synthesis, mix reverse engineering, dither, export, and `.dawproject` interchange.
- **`vibewhl.fx`**: Audio DSP effects, `FXChain`, `FXStage`, `ParallelFX`, `FrequencySplitFX`, `MidSideFX`, sidechain/parallel routing, studio channel chains, amp/cab modeling, vocal DSP, convolution/algorithmic reverb, and mastering (`master_bus`, `MASTER_LOOKS`).
- **`vibewhl.instruments`**: Sound generators and sample/soundbank players — `Synth`, `SFX`, `DrumKit`, `SoundFont`, `SFZInstrument`, `SampleInstrument`, `MultiZoneSampler`, `BeatSlicer`, `GranularSynth`, `WavetableSynth`, parameterized synths (`SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`), procedural foley (`FOLEY_PRESETS`, `render_foley`, `bed_squeak`, `sparkle_chime`, `water_drop`, etc.), genre palettes (`GENRE_PALETTES`, `GenrePalette`, `get_genre_palette`, `plan_genre_banks`, `ensure_genre_banks`, `configure_genre_console`), sample library helpers, and instrument protocols.
- **`vibewhl.theory`**: Harmony (`Key`, `Chord`, `voice_lead`, progressions, maqam/scales), groove & rhythm (`GrooveTemplate`, `apply_groove`, `RHYTHM_PATTERNS`, strum/comp helpers), meter (`MeterMap`, `MeterChange`, `PolymeterOverlay`), and microtonal tuning (`TuningSystem`, Scala `.scl`/`.kbm` parsers).
- **`vibewhl.assets`**: Soundbank/IR registry, 4-step `get_assets_dir()` resolution, starter SFZ helpers, and asset planning/fetching utilities.
- **`vibewhl.cli`**: Typer CLI entrypoint (`app`) for `uv run vibewhl ...`.

Leaf submodules (e.g., `vibewhl.core.session`, `vibewhl.fx.effects`, `vibewhl.instruments.foley`) are internal implementation modules unless explicitly imported for advanced/internal usage; callers and documentation should prefer the root package and the four canonical subpackage facades.

### 2. Acyclic Subpackage Boundaries
- Subpackage facades (`vibewhl.core`, `vibewhl.fx`, `vibewhl.instruments`, `vibewhl.theory`) MUST only re-export symbols defined within their own subpackage namespace (`vibewhl.<subpkg>.*`).
- Cross-layer re-exports are forbidden. `MidiFXChain` and `MidiFXStage` belong to `vibewhl.core`; accessing them on `vibewhl.fx` emits a `DeprecationWarning` redirecting to `vibewhl.core` during `v0.3.x`.

### 3. Lazy Loading & ADR 0005 LLVM Import Order
- `vibewhl/__init__.py` MUST preserve eager `import dawdreamer` at the top of the module (per ADR 0005) before any `librosa` or `numba` import can occur.
- `vibewhl/__init__.py` and all four canonical subpackage `__init__.py` files MUST use PEP 562 module-level `__getattr__` / `__dir__` with `_LAZY_IMPORTS` so importing a package or CLI command does not eagerly load heavy DSP stacks (`scipy`, `librosa`, `pedalboard`, `httpx`).
- Submodules that call `librosa` (such as `vibewhl.instruments.sampler`, `vibewhl.core.reverse_engineer`, and `vibewhl.fx.vocal_dsp`) MUST import `librosa` lazily inside the functions/methods that require it.

### 4. Deprecation Policy & `v0.4.0` Removal Schedule
No existing import path is removed in `v0.3.x`. All deprecated entrypoints remain functional while emitting `DeprecationWarning` naming the canonical replacement, and are scheduled for removal in **`v0.4.0`**:
1. **Deprecated root re-exports (`vibewhl._DEPRECATED_EXPORTS`)**: Every entry redirects exclusively to a canonical subpackage root (`vibewhl.core`, `vibewhl.fx`, `vibewhl.instruments`, `vibewhl.theory`) or `vibewhl.assets`.
2. **Deprecated top-level facade modules**:
   - `vibewhl.analysis` → import from `vibewhl.core` (removed in `v0.4.0`).
   - `vibewhl.foley` → import from `vibewhl.instruments` (removed in `v0.4.0`).
   - `vibewhl.genres` → import from `vibewhl.instruments` (palettes/banks/world synths/hardcore kick), `vibewhl.core` (`build_anime_structure`), `vibewhl.fx` (genre FX), or `vibewhl.theory` (genre theory/groove helpers) (removed in `v0.4.0`).
3. **Deprecated cross-layer re-exports**:
   - `vibewhl.fx.MidiFXChain` / `vibewhl.fx.MidiFXStage` → import from `vibewhl.core` (removed in `v0.4.0`).

## Consequences
- **Positive:** One unambiguous import hierarchy for humans, tests, and coding agents; automated contract tests prevent export drift, stale fallback versions, cross-layer re-exports, and eager `librosa` imports.
- **Trade-offs:** Existing scripts using legacy root symbols or `vibewhl.analysis`/`vibewhl.foley`/`vibewhl.genres` will observe `DeprecationWarning` during `v0.3.x` until migrated before `v0.4.0`.
