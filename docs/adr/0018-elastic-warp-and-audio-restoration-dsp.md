# ADR 0018: Elastic Warp Markers and Audio Restoration DSP

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Elastic Warp**, **Audio Restoration FX**, **Audio Buffer**, **FX Chain**

## Context
Sample-based arrangement and recorded-stem cleanup required two deterministic pure-Python DSP subsystems without adding external binary plugins or neural inference dependencies:
1. Tempo-synced and beat-aligned audio manipulation on `AudioClip`s (`src/vibewhl/core/warp.py`).
2. Transparent studio cleanup for hum, clicks, plosives, broadband noise, and excessive room reverb (`src/vibewhl/fx/restoration.py`).

## Decision
1. **Elastic Warp (`src/vibewhl/core/warp.py`)**:
   - Provide `WarpMarker`, `apply_warp_markers`, `build_tempo_sync_markers`, `rebase_warp_markers`, `time_stretch_buffer`, and `pitch_shift_buffer` operating on canonical `(2, N)` `float32` @ `48,000 Hz` **Audio Buffers** with validated `VALID_WARP_MODES`.
2. **Audio Restoration FX (`src/vibewhl/fx/restoration.py`)**:
   - Implement deterministic pure-NumPy/SciPy restoration processors (`de_hum`, `de_click`, `de_plosive`, `spectral_denoise`, `de_reverb`) registered as first-class **FX Chain** stages so they compose cleanly with Pedalboard and Faust processors and participate in `effect_catalog()`.

## Consequences
- Recorded audio and bundled loops can be tempo-matched, pitched, and cleaned up deterministically offline with zero VST3/AU/DLL or cloud API dependencies.
- Restoration stages integrate seamlessly into `FXChain`, `Preset` serialization, and `Session` mixing graphs.
