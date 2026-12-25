# ADR 0025: Third-Party Ecosystem Integration Boundaries

## Status

Accepted — 2026-12-25

- **Supersedes**: None
- **Related**: ADR 0001 (Canonical 48 kHz Stereo `float32` `AudioBuffer`), ADR 0010 (Layered Architecture DAG), ADR 0013 (Synthesis Architecture & Registry), ADR 0014 (MIDI FX & `ModulationGraph`), ADR 0024 (Typed Error Hierarchy)

## Context

VibeWHL integrates ported pure-Python/NumPy studio instrument, effect, MIDI FX, and modular CV ecosystems (Aquanode, Downspout, and SWTD Audio). Left unguarded, third-party ecosystem ports can drift away from VibeWHL's canonical contracts:

1. **Clock-rate drift**: Modular CV generators (`AquanodeModularPatch`, `SkewLFO`, `DrawLFO`, `RandomSweep`, `DXEnvelope`, `DXPitchEG`, `AnalogEG`, `CurveCV`, `SlewLimiter`, `SampleAndHold`, `V0ltControl`) accepted arbitrary `sample_rate` arguments rather than enforcing VibeWHL's fixed `48000 Hz` internal clock (ADR 0001).
2. **Parallel modulation APIs**: CV blocks exposed `.generate()` / `.process()` / `.render_jacks()` instead of the canonical `ModulationGraph` `evaluate(timeline, num_samples, ...)` and `serialize_modulator()` / `deserialize_modulator()` contracts.
3. **Silent interchange drops and preset gaps**: Ecosystem FX, MIDI FX, and instruments risked bypassing `Preset`, `TrackTemplate`, `dawproject`, and `InterchangeReport` fidelity tracking.
4. **Thread-affinity ambiguity**: Mixing pure-NumPy ecosystem DSP with DawDreamer/Faust engines inside wave-parallel rendering required explicit recursive `uses_dawdreamer()` declarations.

## Decision

All ported third-party studio ecosystems MUST integrate through VibeWHL's canonical contracts rather than maintaining parallel subsystems:

1. **Fixed 48 kHz Internal Clock (ADR 0001)**:
   - Every internal CV block, modular patch graph (`AquanodeModularPatch`), and Eurorack control engine (`V0ltControl`) enforces `sample_rate == SAMPLE_RATE (48000)` and raises `ParameterValidationError` on any other value.
   - Sample-rate conversion happens strictly at external I/O boundaries (`core/stream.py`, `core/buffer.py`, `core/export.py`).
2. **Unified Modulation Protocol (`ModulationGraph`)**:
   - All Aquanode CV blocks implement `evaluate(timeline, num_samples, **kwargs) -> np.ndarray` returning finite `float32` curves of length `num_samples`, plus `to_dict()` / `from_dict()` registered in `serialize_modulator()` and `deserialize_modulator()`.
   - Multi-output or dict-valued control blocks provide explicit scalar-curve adapters: `StateMorph.as_modulator(param=...)` (`StateMorphModulator`), `AquanodeModularPatch.as_modulator(node_id)` (`AquanodeModularPatchModulator`), and `V0ltControl.jack_modulator(jack)` (`V0ltJackModulator`).
   - Unregistered ad-hoc callables inside `AquanodeModularPatch` raise `ParameterValidationError` on `to_dict()` rather than silently dropping or using unsafe serialization.
3. **Catalog, Preset, and Interchange Governance**:
   - Ecosystem subsystems register in `subsystem_catalog()` (including `"modular_cv"`), `InstrumentRegistry`, `FX_STAGE_REGISTRY`, and `ALLOWED_MIDI_FX_STAGES`.
   - Any unsupported or custom stage encountered during `.dawproject` export/import records a structured `InterchangeIssue` on `InterchangeReport` instead of swallowing exceptions.
   - Pure-NumPy ecosystem stages declare `uses_dawdreamer() -> False` so wave-parallel rendering dispatches them safely to worker threads while keeping DawDreamer/Faust stages pinned to the main thread.

## Consequences

- Agents and users compose native VibeWHL modulators, Aquanode CV blocks, modular patches, and V0LT jacks interchangeably inside `ModulationGraph` and serialize them deterministically to JSON.
- Non-48 kHz internal clock misconfiguration fails fast with `ParameterValidationError`.
- Automated tests (`test_modular_cv_unification.py`, `test_terminology_governance.py`, `test_architecture_contracts.py`) enforce these boundaries continuously.
