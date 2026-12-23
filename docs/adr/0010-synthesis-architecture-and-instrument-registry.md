# ADR 0010: Synthesis Architecture, InstrumentProtocol, InstrumentRegistry, and Foley Engine

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Instrument**, **Instrument Protocol & Registry**, **Multi-Zone Sampler**, **Granular Synth**, **Parameterized Synths**, **Foley Engine**

## Context
As `vibewhl` grew beyond fixed Faust presets (`Synth`) and SoundFont2 playback (`SoundFont`), several distinct synthesis and sampling paradigms were implemented:
- Multi-zone velocity/key-range sampling (`MultiZoneSampler` in `src/vibewhl/instruments/sampler.py`)
- Polyphonic overlap-add granular synthesis (`GranularSynth` in `src/vibewhl/instruments/granular.py`)
- Parameterized Faust JIT engines (`SubtractiveSynth`, `FMSynth`, and `DrawbarOrgan` in `src/vibewhl/instruments/parameterized_synths.py`)
- Procedural sound-design and transition generators (Foley Engine in `src/vibewhl/instruments/foley.py` / `src/vibewhl/foley.py`)

Without a shared interface and discovery registry, `Session`, `Preset`, and CLI catalog commands (`vibewhl catalog`, `vibewhl sounds`) would need per-engine branching to inspect parameters, apply expressive MIDI CC/pitch-bend, or locate sound sources.

## Decision
1. **Unified `InstrumentProtocol` & `ExpressiveInstrumentMixin`** (`src/vibewhl/instruments/protocol.py`): Define a runtime-checkable `InstrumentProtocol`, structured `ParameterSpec` metadata, and shared pure-Python expressive helpers (sustain-pedal extension, CC curves, block lowpass, pitch-bend resampling) so every **Instrument** renders deterministic 48 kHz stereo `float32` `AudioBuffer` outputs.
2. **Central `InstrumentRegistry`** (`src/vibewhl/core/registry.py`): Aggregate all built-in synthesis presets, **SoundFont** / **SFZ Bank** registries, wavetables, bundled samples, DrumSynth patches, and Foley presets behind a single queryable registry (`get_instrument_registry()`).
3. **Dynamic Float32 Faust Parameterized Synths** (`src/vibewhl/instruments/parameterized_synths.py`): Compile `SubtractiveSynth`, `FMSynth`, and `DrawbarOrgan` via DawDreamer/libfaust using single-precision `float32` graphs (never `-double`, per ABI constraints) with explicit `SynthModRoute` / `FMOperator` / 9-drawbar controls.
4. **Pure-Python Sampling, Granular, and Foley Engines**: Implement `MultiZoneSampler` (with `SampleZone` key/velocity/round-robin mapping and `soxr` resampling), `GranularSynth` (deterministic overlap-add windowed grains), and the **Foley Engine** (`render_foley`, `FOLEY_PRESETS`) purely in Python/NumPy/SciPy with zero external binaries or VST plugins.

## Consequences
- Agents and CLI tools inspect and instantiate any **Instrument** uniformly via `InstrumentRegistry` and `ParameterSpec`.
- All synthesis, sampling, granular, and foley engines uphold the canonical `(2, N)` 48 kHz `float32` `AudioBuffer` contract and deterministic offline rendering.
- Keeping expressive CC/pitch-bend processing in `ExpressiveInstrumentMixin` avoids duplicating MIDI expression logic across engines while allowing native per-engine overrides where supported.
