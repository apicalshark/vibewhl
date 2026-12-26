# Architecture Decision Records (ADRs)

> Note: ADR `0004` was intentionally skipped during early numbering; records run from `0001`–`0003` and `0005`–`0025`.

| ADR | Status | Title |
| --- | --- | --- |
| [0001-canonical-48khz-stereo-float32-buffer.md](0001-canonical-48khz-stereo-float32-buffer.md) | Accepted | Canonical 48 kHz Stereo `float32` `AudioBuffer` |
| [0002-vendored-meltysynth-over-pypi-sf2.md](0002-vendored-meltysynth-over-pypi-sf2.md) | Accepted | Vendored Pure-Python MeltySynth Over PyPI SF2 Packages |
| [0003-brickwall-limiter-and-two-pass-lufs-mastering.md](0003-brickwall-limiter-and-two-pass-lufs-mastering.md) | Accepted | Brickwall True-Peak Limiter & Two-Pass LUFS Mastering |
| `0004` | Skipped | *(Number intentionally unused)* |
| [0005-dawdreamer-llvm-import-order.md](0005-dawdreamer-llvm-import-order.md) | Accepted | Import `dawdreamer` Before `numba`/`librosa` on Linux |
| [0006-mixing-console-and-convolution-reverb.md](0006-mixing-console-and-convolution-reverb.md) | Accepted | Studio-Console-Inspired Mixing Console & Stereo Convolution Reverb |
| [0007-pure-python-sfz-and-curated-cinema-banks.md](0007-pure-python-sfz-and-curated-cinema-banks.md) | Accepted | Pure-Python SFZ Sampler & Curated Cinema Banks |
| [0008-python-first-session-and-hybrid-playlist.md](0008-python-first-session-and-hybrid-playlist.md) | Accepted | Python-First `Session` & Hybrid `Playlist` |
| [0009-world-music-primitives-and-dawproject-interchange.md](0009-world-music-primitives-and-dawproject-interchange.md) | Accepted | World Music Primitives & Native `.dawproject` Interchange |
| [0010-layered-architecture-dag.md](0010-layered-architecture-dag.md) | Accepted | Layered Architecture DAG (`theory` -> `core` -> `fx`/`instruments` -> `assembly` -> `cli`) |
| [0011-public-api-module-boundaries.md](0011-public-api-module-boundaries.md) | Accepted | Public API Facades and Module Boundaries |
| [0012-optional-host-binaries-and-local-preview.md](0012-optional-host-binaries-and-local-preview.md) | Accepted | Isolate Optional External Host Binaries (`ffmpeg`, FluidSynth) Behind Explicit Opt-In |
| [0013-synthesis-architecture-and-instrument-registry.md](0013-synthesis-architecture-and-instrument-registry.md) | Accepted (Retroactive) | Synthesis Architecture, `InstrumentProtocol`, `InstrumentRegistry`, and Foley Engine |
| [0014-midi-fx-modulation-graph-and-modular-fx.md](0014-midi-fx-modulation-graph-and-modular-fx.md) | Accepted (Retroactive) | MIDI FX Chain, `ModulationGraph`, Modular Split FX, and Amp/Cab & Vocal DSP |
| [0015-export-dithering-and-sms-analysis.md](0015-export-dithering-and-sms-analysis.md) | Accepted (Retroactive) | Unified `ExportConfig`, `DitherMode`, SMS Synthesis, and Mix Reverse-Engineering |
| [0016-local-playback-cli-fallback.md](0016-local-playback-cli-fallback.md) | Accepted (Retroactive) | Optional Local Playback Engine with Headless-Safe CLI Fallback |
| [0017-streaming-audio-io-and-track-freeze-caching.md](0017-streaming-audio-io-and-track-freeze-caching.md) | Accepted (Retroactive) | Streaming Audio I/O & Track Freeze Content-Addressed Caching |
| [0018-elastic-warp-and-audio-restoration-dsp.md](0018-elastic-warp-and-audio-restoration-dsp.md) | Accepted (Retroactive) | Elastic Audio Time-Warping & Audio Restoration DSP |
| [0019-score-interchange-and-audio-transcription.md](0019-score-interchange-and-audio-transcription.md) | Accepted (Retroactive) | Score Interchange (MusicXML/ABC) & Audio-to-MIDI Transcription |
| [0020-fx-and-racks.md](0020-fx-and-racks.md) | Accepted (Retroactive) | FX Ecosystem, Spatial/Spectral Processing, Linear-Phase EQ, and Racks |
| [0021-synthesis-engines.md](0021-synthesis-engines.md) | Accepted (Retroactive) | Synthesis Engines, Multi-Frame Wavetables, and Per-Note Expression |
| [0022-mixing-and-comping.md](0022-mixing-and-comping.md) | Accepted (Retroactive) | Mixing Console Ergonomics, Multi-Out Routing, Comping, and Stem Workflows |
| [0023-asset-and-batch-delivery.md](0023-asset-and-batch-delivery.md) | Accepted (Retroactive) | Portable Asset Bundling, Runtime Relinking, Delivery Presets, and Batch Render Queue |
| [0024-typed-errors-and-export-metadata.md](0024-typed-errors-and-export-metadata.md) | Accepted (Retroactive) | Typed Error Hierarchy, Pure-Python Export Metadata, and Archive Security |
| [0025-third-party-ecosystem-integration-boundaries.md](0025-third-party-ecosystem-integration-boundaries.md) | Accepted | Third-Party Ecosystem Integration Boundaries |
