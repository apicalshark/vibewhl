# ADR 0021: Synthesis Engines, Multi-Frame Wavetables, and Per-Note Expression

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Wavetable Synth**, **Physical Synth**, **Spectral Synth**, **DrumSynth**, **Note Event**, **Per-Note Expression**, **Instrument**, **Preset**

## Context
Expressive, genre-agnostic synthesis in a headless Python DAW requires more than static presets:
1. Bandlimited multi-frame wavetable synthesis with warp modes, dual oscillators, unison detune, and modulation routing.
2. Parameterized physical-modeling (exciter + resonator) and polyphonic additive/SMS spectral resynthesis engines alongside synthesized percussion models.
3. Sample-accurate per-note expression envelopes (pitch, timbre, pressure, gain, pan) that work uniformly across expressive instruments without requiring external VST/MPE hosts.

## Decision
1. **Expanded Layer 2 Synthesis Engines (`src/vibewhl/instruments/`)**:
   - Upgrade `WavetableSynth` (`wavetable.py`, `_wavetable_bank.py`) with multi-frame `.wt` bank loading, warp modes, secondary oscillator + sub oscillator, multi-mode resonant filter, and modulation matrix.
   - Add `PhysicalSynth` (`physical_synth.py`, `PHYSICAL_PRESETS`) combining Faust exciter/resonator models with topology caching and `Synth` polyphony.
   - Add `SpectralSynth` (`spectral_synth.py`, `SPECTRAL_PRESETS`) providing polyphonic additive and SMS spectral resynthesis with path-gated preset serialization.
   - Add `DrumSynth` (`drum_synth.py`, `DRUM_SYNTH_MODELS`) for parameterized electronic/acoustic drum synthesis alongside legacy `.ds` file rendering (`drumsynth.py`).
2. **Per-Note Expression Primitives (`src/vibewhl/theory/events.py`)**:
   - Standardize `NoteExpression` breakpoint curves (`pitch`, `timbre`, `pressure`, `gain`, `pan`) directly on `NoteEvent` in Layer 0 so all synthesis engines, `Pattern`, `MidiFXChain`, and `.dawproject` interchange share one immutable representation.
3. **Shared Layer 2 Preset Helpers & Validation (`_preset_validation.py`, `_preset_helpers.py`)**:
   - Centralize file-backed preset path gating (`allow_external_paths`, `allowed_root`) and `from_preset` scaffolding in Layer 2 private helpers so every engine enforces identical security boundaries.

## Consequences
- All synthesis engines implement `InstrumentProtocol`, appear in `instrument_catalog()` and `InstrumentRegistry`, and support deterministic `Preset` serialization with strict default path confinement.
