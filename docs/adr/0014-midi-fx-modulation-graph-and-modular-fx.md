# ADR 0014: MIDI FX Chain, ModulationGraph, Modular Split FX, and Amp/Cab & Vocal DSP

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**MIDI FX Chain**, **Modulation Graph**, **Mid-Side & Frequency-Split FX**, **Amp/Cab & Vocal DSP**, **FX Chain**

## Context
Modern composition and mixing workflows require four capabilities beyond linear audio insert chains:
1. Non-destructive symbolic transformations on **Note Events** before **Instrument** rendering (`MidiFXChain` in `src/vibewhl/core/midi_fx.py`).
2. Multi-source, sample-accurate control-rate modulation across **Instrument**, **FX Chain**, and mixer parameters (`ModulationGraph` in `src/vibewhl/core/modulation.py`).
3. Parallel stereo decomposition (Mid/Side and multi-band frequency crossovers) for surgical mixing and mastering (`MidSideFX` and `FrequencySplitFX` in `src/vibewhl/fx/modular.py`, with deprecated compatibility shim `src/vibewhl/fx/racks.py`).
4. Specialized guitar/bass amp-and-cabinet modeling (`src/vibewhl/fx/amp_cab.py`) and vocal processing (`src/vibewhl/fx/vocal_dsp.py`) without relying on external VST3/AU plugins.

## Decision
1. **Fluent `MidiFXChain` & `MidiFXStage`** (`src/vibewhl/core/midi_fx.py`): Provide pure-Python, deterministic note-list transformers (arpeggiator, chordizer, chop, flam, humanizer, velocity curves, scale quantizer) that compose fluently and never mutate input **Note Event** lists.
2. **Directed Acyclic `ModulationGraph`** (`src/vibewhl/core/modulation.py`): Represent `LFO`, `EnvelopeFollower`, `ADSRModulator`, `StepModulator`, and `MacroKnob` sources as deterministic `float32` control signals routed via `ModulatorRoute` edges and evaluated in topological order (`evaluate_modulation_graph`).
3. **Modular Parallel FX Splitters** (`src/vibewhl/fx/modular.py`): Implement `FrequencySplitFX` (phase-aligned 4th-order Linkwitz-Riley LR4 and linear-phase FFT crossovers) and `MidSideFX` (M/S encode, independent branch `FXChain` processing, decode) alongside `mid_side_eq`, `multiband_imager`, `haas_delay`, and `track_utility`. Retain `vibewhl.fx.racks` and `channel_utility` as deprecated shims emitting `DeprecationWarning`.
4. **Pure-Python Amp/Cab & Vocal DSP** (`src/vibewhl/fx/amp_cab.py`, `src/vibewhl/fx/vocal_dsp.py`): Implement oversampled nonlinear amp models (`guitar_amp`), minimum-phase cabinet convolution (`cabinet_ir`, `generate_cabinet_ir`), filterbank `vocoder`, scale-quantized `pitch_correct`, and cepstral `formant_shift` as first-class `FXChain` stages.

## Consequences
- Symbolic MIDI transformations, modulation routing, parallel M/S or multiband FX, and amp/vocal DSP all run deterministically offline under pure `uv` packaging.
- Every audio-domain processor integrates into `FXChain` stage introspection, per-stage `enabled` / `stage_mix` controls, and `effect_catalog()`.
- External `pedalboard` processors are wrapped via canonical `FXChain.add_processor()` (with `add_plugin()` retained as a deprecated alias), keeping native **FX Chain** terminology unambiguous.
