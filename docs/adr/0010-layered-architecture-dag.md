# ADR 0010: Layered Package Architecture & Acyclic Dependency DAG

## Status
Accepted

## Context
An AST audit of all 73 non-vendored modules under `src/vibewhl/` at commit `487d940` uncovered structural dependency drift:

- **62 unique upward runtime import edges**, including:
  - `theory` importing upward into `core` (`theory/meter.py` -> `core/meter.py`, `theory/groove.py` -> `core/timeline.py`, `theory/harmony.py` -> `core/_suggestions.py`),
  - `core` eagerly or lazily importing `fx`, `instruments`, `assets`, and root `vibewhl` (`core/presets.py`, `core/session.py`, `core/catalog.py`, `core/registry.py`, `core/workflow.py`, `core/dawproject.py`, `core/analysis.py`, `core/playlist.py`).
- **3 private cross-layer `instruments -> fx` imports**, where `instruments/drumsynth.py`, `instruments/sfz.py`, and `instruments/wavetable.py` imported private `_rbj_section_coeffs` and `_timevarying_biquad_run` from `fx/effects.py`.
- **3 circular dependency strongly connected components (SCCs)** masked by lazy function-body imports:
  1. `core.buffer` <-> `core.export` (2 modules),
  2. `core.dawproject` <-> `core.session` (2 modules),
  3. `core.catalog` / `core.presets` / `core.registry` <-> `fx.*` & `instruments.*` (26 modules).

Without an explicit dependency DAG and automated CI check, contributors refactoring audio engines, presets, or sessions risk introducing hidden import cycles and pulling heavy DSP/synthesis backends into lightweight primitives.

## Decision

### 1. Strict Six-Tier Package Dependency DAG
All non-vendored Python modules under `src/vibewhl/` MUST obey the following strict downward dependency order (higher layers may import lower layers; lower layers MUST NEVER import higher layers at runtime):

```text
Layer 5: cli (cli.py, cli_preview.py, cli_templates.py) & root (__init__.py, analysis.py, foley.py, genres.py)
            │
            ▼
Layer 4: assembly (assembly/session.py, dawproject.py, catalog.py, registry.py, presets.py, workflow.py)
            │
            ▼
Layer 3: instruments (instruments/*)        (may compose public vibewhl.fx chains; never fx._* internals)
            │
            ▼
Layer 2: fx (fx/*)   │   assets (assets.py)
            │                       │
            └───────────────────────┘
                        │
                        ▼
Layer 1: core (buffer, timeline, pattern, playlist, dsp, params, presets schemas, analysis, export, ...)
                        │
                        ▼
Layer 0: theory (meter, events, harmony, groove, tuning, _suggestions)
```

### 2. Layer & Boundary Rules
1. **Zero Upward Runtime Imports:** A module in Layer $L_a$ MUST NOT contain any top-level or function-body runtime `import` or `from ... import` targeting a module in Layer $L_b$ where $L_b > L_a$.
2. **Zero Runtime Circular SCCs:** The runtime import graph across all non-vendored modules under `src/vibewhl/` MUST be a strict DAG (0 strongly connected components of size > 1).
3. **Instruments & FX Boundary Discipline:**
   - `instruments` sits above `fx` in the 6-tier DAG so instruments and genre/studio presets (`drum_kit.py`, `foley.py`, `genres.py`, `rack.py`, `studio.py`) may compose public `vibewhl.fx` chains (`FXChain`, `AudioEffectRack`, `master_bus`).
   - `instruments` MUST NOT import private (`_`-prefixed) helpers from `fx`. Shared DSP primitives (such as RBJ biquad filters, `oversampled_process`, `_adsr_envelope`, `_get_kaiser_sinc_lut`, oversampled true-peak metering, LUFS measurement, and time-stretching) live in leaf `vibewhl.core.dsp`.
   - `fx` MUST NOT import `instruments` (preserving strict acyclicity between synthesis and effects).
4. **Shared Leaf Primitives:**
   - `theory` owns canonical `MeterMap` (`theory/meter.py`), `NoteEvent`/`NoteExpression` (`theory/events.py`), and fuzzy suggestion formatting (`theory/_suggestions.py`), so `import vibewhl.theory` never imports `vibewhl.core`.
   - `core/params.py` owns shared `Param` and `ParameterSpec` metadata.
   - `core/presets.py` owns pure Pydantic preset schemas (`Preset`, `FXStageSpec`, `NoteSpec`, `CCSpec`, `PitchBendSpec`) without eagerly loading `fx` or `instruments` backends.
   - `core/_m4a.py` owns ffmpeg M4A encoding helpers so `core/buffer.py` and `core/export.py` form a one-way dependency.
   - `core/_hooks.py` provides typed dependency-inversion `Protocol` hook registries (populated by `core`, `fx`, and `instruments` package `__init__.py` modules) so leaf `core` modules never perform dynamic `importlib.import_module` upward imports.
   - `core/routing_types.py` owns `SendRoute` and `_normalize_sends`, while `assembly/_hooks.py` decouples `assembly/session.py` from `assembly/dawproject.py` so `dawproject -> session` is strictly one-way.
5. **Exclusions & Guardrails:**
   - `if TYPE_CHECKING:` blocks are excluded from runtime boundary checks.
   - Vendored code under `src/vibewhl/instruments/_vendor/` is excluded from boundary checks (matching `pyproject.toml` Ruff and `import-linter` exclusions).
   - ADR 0005 (`_DawdreamerLLVMImportGuard` installed by `src/vibewhl/__init__.py` so `dawdreamer` loads before `numba`/`llvmlite`/`librosa`) remains strictly enforced.

### 3. Automated CI Enforcement
Two complementary gates enforce the DAG on every pull request:
1. **`import-linter` (`PYTHONPATH=src uv run --no-sync lint-imports`, configured in `pyproject.toml`)**: Enforces the ordered layer contract (`vibewhl.cli` > `vibewhl.assembly` > `vibewhl.instruments` > `vibewhl.fx` > `vibewhl.core` > `vibewhl.theory`), acyclic sibling modules across `vibewhl`, and encapsulation of `vibewhl.instruments._vendor` behind `soundfont` and `cli`.
2. **AST Boundary & Dynamic-Import Gates (`tests/test_import_boundaries.py`, `tests/test_architecture_contracts.py`)**: Parses every non-vendored module under `src/vibewhl/` with Python's `ast` module, resolves relative imports, `from pkg import sub` imports, and dynamic `importlib.import_module` / `__import__` / `sys.modules` lookups, and fails CI on any runtime circular SCC, upward runtime import, unallowlisted dynamic import (only the 6 deprecated `v0.3.x` `core -> assembly` compatibility shims are allowlisted), private `instruments -> fx` import, or `fx -> instruments` import. It also verifies in isolated subprocesses that `vibewhl.theory` loads zero `vibewhl.core` modules and `vibewhl.core.presets` does not eagerly load `vibewhl.fx` or `vibewhl.instruments`.

## Alternatives Considered
- **Keep orchestration in `core/` and rely on lazy function-body or `importlib` dynamic imports:** Masks cycles at import time, bypasses static import checkers, makes refactoring hazardous, and still produces strongly connected components across 26+ modules.
- **Rely solely on `import-linter` without AST dynamic-import checks:** Static import-graph linters cannot detect `importlib.import_module` / `__import__` / `sys.modules` bypasses or verify subprocess lazy-loading invariants. Pairing `import-linter` with AST tests closes both static and dynamic loopholes.

## Consequences
- **Positive:** 0 circular SCCs, 0 upward runtime imports, and 0 private `instruments -> fx` imports across the entire codebase, enforced automatically on every PR.
- **Positive:** Lightweight consumers (`vibewhl.theory`, `vibewhl.core.presets`) load without pulling heavy DSP or synthesis backends.
- **Trade-off:** Legacy `vibewhl.core.{session,dawproject,catalog,registry,presets,workflow}` import paths remain supported via thin compatibility shims/lazy delegation while new code imports orchestration builders from `vibewhl.assembly.*` or the curated root `vibewhl` facade.
