# Architecture Decision Records

This directory records the architectural decisions that shape `vibewhl`. Each ADR documents the context, chosen design, constraints, and canonical `GLOSSARY.md` terms for its subsystem.

| Number | Title | Status |
| :--- | :--- | :--- |
| [0001](0001-canonical-48khz-stereo-float32-buffer.md) | Canonical 48 kHz Stereo float32 AudioBuffer | Accepted |
| [0002](0002-vendored-meltysynth-over-pypi-sf2.md) | Vendor MIT py-meltysynth Instead of Requiring a PyPI SF2 Package | Accepted |
| [0003](0003-brickwall-limiter-and-two-pass-lufs-mastering.md) | BrickwallLimiter and Two-Pass LUFS Mastering with 8x True-Peak Verification | Accepted |
| `0004` | *(Skipped / unassigned — intentionally left blank to preserve numbering stability for 0005+)* | N/A |
| [0005](0005-dawdreamer-llvm-import-order.md) | Import dawdreamer Before numba and librosa to Prevent Linux LLVM SIGSEGV | Accepted |
| [0006](0006-mixing-console-and-convolution-reverb.md) | Mixing Console & Stereo Convolution Reverb | Accepted |
| [0007](0007-pure-python-sfz-and-curated-cinema-banks.md) | Pure-Python SFZ Multi-Sample Engine & Curated Cinema Sound Banks | Accepted |
| [0008](0008-python-first-session-and-hybrid-playlist.md) | Python-First Session Model & Hybrid FL-Inspired Playlist | Accepted |
| [0009](0009-world-music-primitives-and-dawproject-interchange.md) | Three-Pillar World Music Primitives & Open `.dawproject` Interchange | Accepted |
| [0010](0010-synthesis-architecture-and-instrument-registry.md) | Synthesis Architecture, InstrumentProtocol, InstrumentRegistry, and Foley Engine | Accepted (Retroactive) |
| [0011](0011-midi-fx-modulation-graph-and-modular-fx.md) | MIDI FX Chain, ModulationGraph, Modular Split FX, and Amp/Cab & Vocal DSP | Accepted (Retroactive) |
| [0012](0012-export-dithering-and-sms-analysis.md) | Unified ExportConfig, DitherMode, SMS Synthesis, and Mix Reverse-Engineering | Accepted (Retroactive) |
| [0013](0013-local-playback-cli-fallback.md) | Optional Local Playback Engine with Headless-Safe CLI Fallback | Accepted (Retroactive) |
