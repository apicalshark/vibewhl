# ADR 0020: FX Ecosystem, Spatial/Spectral Processing, Linear-Phase EQ, and Racks

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**FX Chain**, **Audio Effect Rack**, **Instrument Rack**, **Linear-Phase & Match EQ**, **Spatial Audio FX**, **Spectral FX**, **Studio Reverb Suite**, **Creative & Media FX**, **Audio Buffer**

## Context
As `vibewhl` expanded beyond basic Pedalboard wrappers, studio mixing and sound-design workflows required:
1. Parallel and selector-switched multi-chain containers with 8-macro control (`AudioEffectRack`, `InstrumentRack`) sharing one deterministic macro-mapping and zone-crossfade core without duplicating curve math across Layer 2 packages.
2. Specialized offline DSP stages—7-algorithm studio/spring/gated reverbs, binaural HRTF/ITD/ILD spatialization, STFT spectral freeze/blur/gate/resonator/ring-mod, creative tape/vinyl/BBD/granular/stompbox/wah/octaver/step-filter stages, and linear-phase FIR EQ with Match EQ spectral profiling—all adhering to `(2, N)` `float32` @ `48,000 Hz` and lossless `Preset` round-tripping.

## Decision
1. **Shared Rack Primitives (`src/vibewhl/core/_rack_primitives.py`)**:
   - Place shared 8-macro names (`MACRO_NAMES`), curve mapping, and zone crossfade helpers in Layer 1 so both `AudioEffectRack` (`vibewhl.fx.effect_rack`) and `InstrumentRack` (`vibewhl.instruments.rack`) reuse identical semantics while preserving ADR 0010 peer-layer isolation.
2. **Modular Pure-Python FX Modules (`src/vibewhl/fx/`)**:
   - Organize new DSP domains into focused modules: `studio_reverb.py`, `spatial.py`, `creative_media.py`, `spectral.py`, and `linear_eq.py`, each registered declaratively in `FX_STAGE_REGISTRY` with typed `Param` descriptors, `effect_catalog()` introspection, and JSON-safe `Preset` serialization (`vibewhl.fx.presets`).
   - Support `AudioBuffer` reference serialization in `match_eq` by extracting a JSON-safe spectral profile (`extract_match_eq_profile`) so presets remain portable without embedding raw waveforms.

## Consequences
- Every FX stage and rack container is discoverable via `effect_catalog()`, validated at `Session.validate()` preflight, and round-trips losslessly through JSON `Preset` files.
- `FXChain` remains concise via descriptor-driven registration and shared `StageChainMixin` stage-lookup/validation/alias machinery.
