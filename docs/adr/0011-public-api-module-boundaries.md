# ADR 0011: Public API Module Boundaries & Deprecation Schedule

## Status
Accepted

## Context
As `vibewhl` grew across core DAW primitives, DSP effects, instruments, music theory, assembly orchestration, and asset management, overlapping import layers emerged:
- Root `vibewhl/__init__.py` exposed active symbols in `__all__` alongside `_DEPRECATED_EXPORTS` targeting mixed leaf and facade modules.
- Undocumented top-level facade modules (`vibewhl.analysis`, `vibewhl.foley`, `vibewhl.genres`) overlapped the subpackage facades (`vibewhl.assembly`, `vibewhl.core`, `vibewhl.instruments`, `vibewhl.fx`, `vibewhl.theory`) and caused symbol drift (`core.analysis`, `instruments.foley`, and `instruments.genres` symbols missing from subpackage roots).
- `vibewhl.fx/__init__.py` re-exported `MidiFXChain` and `MidiFXStage` from `vibewhl.core.midi_fx`, creating a cross-layer boundary violation.
- Documentation (`SPEC.md`, `ADR 0009`, `.agents/skills/vibe-producer/SKILL.md`) cited conflicting import paths.

Human developers and coding agents need a single, deterministic, well-documented public import boundary aligned with the 5-layer architecture DAG (ADR 0010).

## Decision

### 1. Canonical Public API Surface
The canonical public Python API of `vibewhl` consists strictly of:
- **`vibewhl` (root package)**: Curated high-frequency production primitives (`Session`, `Track`, `Bus`, `Pattern`, `Playlist`, `Section`, `NoteEvent`, `Timeline`, `AudioBuffer`, `FXChain`, `Synth`, `DrumKit`, `SoundFont`, `SFZInstrument`, `SampleInstrument`, `SFX`, `StudioBundle`, `Key`, `Chord`, `voice_lead`, `apply_groove`, `master_bus`, `create_studio_session`, `__version__`, etc.).
- **`vibewhl.assembly`**: Layer 3 orchestration, discovery, presets, and interchange — `Session`, `Track`, `Bus`, `VCAGroup`, `RenderBundle`, `RenderPlan`, `RenderProgressEvent`, `MixVariant`, `PreviewResult`, `SendRoute`, `SidechainRoute`, `ModulationRoute`, `ValidationReport`, `ValidationIssue`, `InstrumentRegistry`, `get_instrument_registry`, `CatalogRegistry`, `get_catalog_registry`, `effect_catalog`, `export_catalog`, `instrument_catalog`, `midi_fx_catalog`, `soundbank_catalog`, `subsystem_catalog`, `build_fx_chain_from_preset`, `build_instrument_from_preset`, `build_midi_fx_chain_from_preset`, `preset_from_fx_chain`, `preset_from_instrument`, `create_studio_session`, `export_dawproject`, `import_dawproject`.
- **`vibewhl.core`**: Core DAW engine primitives — audio buffers, timelines, patterns, playlists, comping (`TakeLane`, `CompRegion`), automation, presets, MIDI I/O, MIDI FX (`MidiFXChain`, `MidiFXStage`), modulation, leaf catalog primitives (`Param`, `parse_faust_hsliders`), analysis (`AudioAnalyzer`, `analyze_audio`, `AudioAnalysisReport`, `ReportDiff`, `compare_reports`, `analyze_stems`, `compare_to_reference`, `estimate_pitch_key_tempo`), musical analysis (`analyze_musical`, `MusicalAnalysisReport`), SMS synthesis, mix reverse engineering, dither, export, local playback (`play_audio`, `detect_playback_backends`, `PlaybackResult`), score I/O, streaming, elastic warp, and typed errors (`VibewhlError`, `ParameterValidationError`, `SessionValidationError`, `MissingDependencyError`).
- **`vibewhl.fx`**: Audio DSP effects, `FXChain`, `FXStage`, `SUPPORTED_FX_STAGES`, `AudioEffectRack`, `EffectChain`, `MacroBinding`, `ParallelFX`, `FrequencySplitFX`, `MidSideFX`, sidechain/parallel routing, studio chains, amp/cab modeling, vocal DSP, restoration, convolution/algorithmic reverb, linear-phase/match EQ, and mastering (`master_bus`, `MASTER_LOOKS`).
- **`vibewhl.instruments`**: Sound generators and sample/soundbank players — `Synth`, `SFX`, `DrumKit`, `SoundFont`, `SFZInstrument`, `SampleInstrument`, `MultiZoneSampler`, `BeatSlicer`, `GranularSynth`, `WavetableSynth`, `PhysicalSynth`, `SpectralSynth`, `InstrumentRack`, parameterized synths (`SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`), procedural foley (`FOLEY_PRESETS`, `render_foley`, `bed_squeak`, `sparkle_chime`, `water_drop`, etc.), genre palettes (`GENRE_PALETTES`, `GenrePalette`, `get_genre_palette`, `plan_genre_banks`, `ensure_genre_banks`), sample library helpers, and instrument protocols.
- **`vibewhl.theory`**: Harmony (`Key`, `Chord`, `voice_lead`, progressions, maqam/scales), groove & rhythm (`GrooveTemplate`, `apply_groove`, `RHYTHM_PATTERNS`, strum/comp helpers), meter (`MeterMap`, `MeterChange`, `PolymeterOverlay`), and microtonal tuning (`TuningSystem`, Scala `.scl`/`.kbm` parsers).
- **`vibewhl.assets`**: Soundbank/IR registry, 4-step `get_assets_dir()` resolution, starter SFZ helpers, and asset planning/fetching utilities.
- **`vibewhl.cli`**: Typer CLI entrypoint (`app`) for `uv run vibewhl ...`.

Leaf submodules (e.g., `vibewhl.assembly.session`, `vibewhl.fx.effects`, `vibewhl.instruments.foley`) are internal implementation modules unless explicitly imported for advanced/internal usage; callers and documentation should prefer the root package and the canonical subpackage facades.

### 2. Acyclic Subpackage Boundaries
- Subpackage facades (`vibewhl.assembly`, `vibewhl.core`, `vibewhl.fx`, `vibewhl.instruments`, `vibewhl.theory`) MUST only re-export symbols defined within their own subpackage namespace (`vibewhl.<subpkg>.*`).
- Cross-layer re-exports are forbidden. `MidiFXChain` and `MidiFXStage` belong to `vibewhl.core`; accessing them on `vibewhl.fx` emits a `DeprecationWarning` redirecting to `vibewhl.core` during `v0.3.x`.

### 3. Lazy Loading & ADR 0005 LLVM Import Order
- `vibewhl/__init__.py` MUST install the ADR 0005 LLVM import guard (`_DawdreamerLLVMImportGuard`) before any `librosa`, `numba`, or `llvmlite` import can occur, ensuring `dawdreamer` is always loaded first without eagerly paying LLVM startup cost on lightweight CLI commands.
- `vibewhl/__init__.py` and all canonical subpackage `__init__.py` files MUST use PEP 562 module-level `__getattr__` / `__dir__` with `_LAZY_IMPORTS` so importing a package or CLI command does not eagerly load heavy DSP stacks (`scipy`, `librosa`, `pedalboard`, `httpx`).
- Submodules that call `librosa` (such as `vibewhl.instruments.sampler`, `vibewhl.core.reverse_engineer`, and `vibewhl.fx.vocal_dsp`) MUST import `librosa` lazily inside the functions/methods that require it.

### 4. Deprecation Policy & `v0.4.0` Removal Schedule
No existing import path is removed in `v0.3.x`. All deprecated entrypoints remain functional while emitting `DeprecationWarning` naming the canonical replacement, and are scheduled for removal in **`v0.4.0`**:
1. **Deprecated root re-exports (`vibewhl._DEPRECATED_EXPORTS`)**: Every entry redirects exclusively to a canonical subpackage root (`vibewhl.assembly`, `vibewhl.core`, `vibewhl.fx`, `vibewhl.instruments`, `vibewhl.theory`) or `vibewhl.assets`.
2. **Deprecated top-level facade modules**:
   - `vibewhl.analysis` → import from `vibewhl.core` (removed in `v0.4.0`).
   - `vibewhl.foley` → import from `vibewhl.instruments` (removed in `v0.4.0`).
   - `vibewhl.genres` → import from `vibewhl.instruments` (palettes/banks/world synths/hardcore kick), `vibewhl.core` (`build_anime_structure`), `vibewhl.fx` (genre FX), or `vibewhl.theory` (genre theory/groove helpers) (removed in `v0.4.0`).
3. **Deprecated cross-layer re-exports**:
   - `vibewhl.fx.MidiFXChain` / `vibewhl.fx.MidiFXStage` → import from `vibewhl.core` (removed in `v0.4.0`).
   - Layer-3 orchestration, catalog, registry, and DAWproject symbols on `vibewhl.core` (`Session`, `Track`, `Bus`, `VCAGroup`, `RenderBundle`, `PreviewResult`, `SendRoute`, `SidechainRoute`, `ModulationRoute`, `InstrumentRegistry`, `get_instrument_registry`, `effect_catalog`, `export_catalog`, `instrument_catalog`, `midi_fx_catalog`, `export_dawproject`, `import_dawproject`) → import from `vibewhl.assembly` (removed in `v0.4.0`).
   - All canonical subpackage facades MUST maintain exact 3-way AST parity between `__all__`, `_LAZY_IMPORTS`, and `if TYPE_CHECKING:` imports (enforced by `tests/test_public_api_boundaries.py` and the CI `mypy` facade check).

## Consequences
- **Positive:** One unambiguous import hierarchy for humans, tests, and coding agents; automated contract tests prevent export drift, stale fallback versions, cross-layer re-exports, and eager `librosa` imports.
- **Trade-offs:** Existing scripts using legacy root symbols or `vibewhl.analysis`/`vibewhl.foley`/`vibewhl.genres` will observe `DeprecationWarning` during `v0.3.x` until migrated before `v0.4.0`.
