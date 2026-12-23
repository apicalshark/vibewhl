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

### 1. Strict Five-Tier Package Dependency DAG
All non-vendored Python modules under `src/vibewhl/` MUST obey the following strict downward dependency order (higher layers may import lower layers; lower layers MUST NEVER import higher layers at runtime):

```text
Layer 4: cli (cli.py, cli_preview.py, cli_templates.py) & root (__init__.py, analysis.py, foley.py, genres.py)
            │
            ▼
Layer 3: assembly (assembly/session.py, dawproject.py, catalog.py, registry.py, presets.py, workflow.py)
            │
            ▼
Layer 2: fx (fx/*)   │   instruments (instruments/*)   │   assets (assets.py)
            │                       │                           │
            └───────────────────────┴───────────────────────────┘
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
3. **Peer Layer 2 Discipline:**
   - `instruments` MUST NOT import private (`_`-prefixed) helpers from `fx`. Shared DSP primitives (such as RBJ biquad filters, oversampled true-peak metering, LUFS measurement, and time-stretching) live in leaf `vibewhl.core.dsp`.
   - `fx` MUST NOT import `instruments` (preserving acyclicity between peer backends).
4. **Shared Leaf Primitives:**
   - `theory` owns canonical `MeterMap` (`theory/meter.py`), `NoteEvent`/`NoteExpression` (`theory/events.py`), and fuzzy suggestion formatting (`theory/_suggestions.py`), so `import vibewhl.theory` never imports `vibewhl.core`.
   - `core/params.py` owns shared `Param` and `ParameterSpec` metadata.
   - `core/presets.py` owns pure Pydantic preset schemas (`Preset`, `FXStageSpec`, `NoteSpec`, `CCSpec`, `PitchBendSpec`) without eagerly loading `fx` or `instruments` backends.
   - `core/_m4a.py` owns ffmpeg M4A encoding helpers so `core/buffer.py` and `core/export.py` form a one-way dependency.
   - `core/routing_types.py` owns `SendRoute` and `_normalize_sends`, while `assembly/_hooks.py` decouples `assembly/session.py` from `assembly/dawproject.py` so `dawproject -> session` is strictly one-way.
5. **Exclusions & Guardrails:**
   - `if TYPE_CHECKING:` blocks are excluded from runtime boundary checks.
   - Vendored code under `src/vibewhl/instruments/_vendor/` is excluded from boundary checks (matching `pyproject.toml` Ruff exclusions).
   - ADR 0005 (`dawdreamer` imported before `numba`/`librosa` in `src/vibewhl/__init__.py`) remains strictly enforced.

### 3. Automated CI Enforcement
`tests/test_import_boundaries.py` parses every non-vendored module under `src/vibewhl/` with Python's `ast` module, resolves relative imports and `from pkg import sub` imports (e.g., `from vibewhl.fx import racks as _racks`), and fails CI on any runtime circular SCC, upward runtime import, private `instruments -> fx` import, or `fx -> instruments` import. It also verifies in isolated subprocesses that `vibewhl.theory` does not import `vibewhl.core` and `vibewhl.core.presets` does not eagerly load `vibewhl.fx` or `vibewhl.instruments`.

## Alternatives Considered
- **Keep orchestration in `core/` and rely on lazy function-body imports:** Masks cycles at import time, makes refactoring hazardous, and still produces strongly connected components across 26+ modules.
- **External linter dependency (`import-linter`):** Adds another third-party dev dependency for a check that a self-contained ~150-line AST `pytest` test enforces directly in every `uv run pytest` run with zero extra dependencies.

## Consequences
- **Positive:** 0 circular SCCs, 0 upward runtime imports, and 0 private `instruments -> fx` imports across the entire codebase, enforced automatically on every PR.
- **Positive:** Lightweight consumers (`vibewhl.theory`, `vibewhl.core.presets`) load without pulling heavy DSP or synthesis backends.
- **Trade-off:** Legacy `vibewhl.core.{session,dawproject,catalog,registry,presets,workflow}` import paths remain supported via thin compatibility shims/lazy delegation while new code imports orchestration builders from `vibewhl.assembly.*` or the curated root `vibewhl` facade.
