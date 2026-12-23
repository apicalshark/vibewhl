# ADR 0006: studio console-Inspired Mixing Console & Stereo Convolution Reverb

## Status
Accepted

## Context
Early `vibewhl` mixes suffered from flat dynamics (`rms_envelope_correlation < 0.10`), center-cluttered stereo imaging, phase cancellation from Haas delay hacks, and muddy/metallic spaces caused by baking individual `pedalboard.Reverb` (JUCE Freeverb) inserts onto every instrument track.

Studying the open-source Rust DAW **studio console** (`storytold/studio-console` — `crates/mix`, `crates/dsp`, `crates/time`, `crates/model`) highlights the essential console abstractions that separate real mixes from toy renders:
- Full **Track** strips (gain, constant-power pan, M/S width, phase invert, pre/post sends, solo-in-place)
- First-class Submix **Buses** and shared Send/Return **Aux Buses**
- Breakpoint **Automation Lanes** (smoothstep / linear / step) for volume and pan
- Piecewise-linear tempo maps on `Timeline`
- Introspectable `session.inspect()` state for agentic closed-loop mixing

## Decision
1. Refactor `Session` to support `Track` strips, `add_bus(...)`, `add_aux(...)`, `AutomationLane`, Solo-in-Place, Bus-level sidechain routing, and `session.inspect()` while preserving 100% backward compatibility with the v1 `Session` API.
2. Add a pure-NumPy/SciPy true stereo **Convolution Reverb** (`vibewhl.fx.reverb`) with sculpted Concert Hall, Cinema Cathedral, Studio Plate, and Tight Room impulse responses plus built-in Abbey Road return filtering (HPF/LPF on wet return).
3. Refactor `StudioBundle` to emit **dry, bus-ready** stems (removing baked-in per-instrument reverbs and comb-filtering Haas delays).

## Consequences
- Every instrument shares cohesive acoustic spaces via shared Aux Buses (`"hall"`, `"plate"`, `"delay"`).
- **Sessions** breathe dynamically via smoothstep volume/pan automation and bus glue compression.
- Sub-bass remains phase-coherent via `FXChain.mono_below(120.0)`.
