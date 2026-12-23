# ADR 0015: Unified ExportConfig, DitherMode, SMS Synthesis, and Mix Reverse-Engineering

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Export Config & Dither Mode**, **SMS Synthesis & Mix Reverse-Engineering**, **Audio Analyzer**, **Render Bundle**

## Context
Two output and analysis capabilities were added on top of the core `48 kHz` `float32` `AudioBuffer` pipeline:
1. Delivery masters require configurable sample rates, bit depths (`PCM_16`, `PCM_24`, `FLOAT`), lossy/lossless containers (WAV, FLAC, OGG, M4A), embedded metadata tags, and deterministic quantization dithering (`src/vibewhl/core/export.py`, `src/vibewhl/core/dither.py`).
2. Agentic sound-matching and reference-guided mixing require spectral decomposition/resynthesis (`src/vibewhl/core/sms_synth.py`) and differentiable/heuristic reference mix analysis (`src/vibewhl/core/reverse_engineer.py`).

## Decision
1. **Unified `ExportConfig` & `DitherMode`** (`src/vibewhl/core/export.py`, `src/vibewhl/core/dither.py`):
   - Centralize delivery export in `export_buffer(..., config=ExportConfig(...))` supporting `ExportFormat`, `ExportMetadata`, boundary `soxr` resampling, and metadata read-back (`read_audio_metadata`).
   - Implement deterministic TPDF dithering and Numba-accelerated error-feedback noise shaping (`DitherMode`, `apply_dither`, `dither_for_subtype`) so integer quantization (e.g., 16-bit/24-bit PCM) is reproducible and free of correlated truncation distortion.
2. **Spectral Modeling Synthesis (SMS) & Mix Reverse-Engineering** (`src/vibewhl/core/sms_synth.py`, `src/vibewhl/core/reverse_engineer.py`):
   - Implement Xavier Serra's Sinusoidal + Stochastic FFT decomposition (`analyze_sms`, `synthesize_sms`, multi-resolution `MultiResSMSModel`, and `JointStereoSMSModel`) with Fast Griffin-Lim phase reconstruction in pure Python/NumPy/SciPy.
   - Implement `reverse_engineer_mix`, `mrstft_mel_loss`, and `stereo_metrics` to extract spectral envelopes, stereo imaging metrics, and candidate `ProcessorNode` chains from reference audio without requiring neural audio diffusion APIs.

## Consequences
- Delivery rendering remains decoupled from internal `48 kHz` `float32` mixing: all resampling and quantization dithering happen strictly at the export boundary.
- Deterministic RNG seeding in `dither.py` preserves bit-reproducible exports across runs.
- Because `dither.py` and `reverse_engineer.py` use `numba`/`librosa`, they rely on ADR 0005 (`_DawdreamerLLVMImportGuard` installed by `vibewhl/__init__.py`) to load `dawdreamer` first and avoid Linux LLVM symbol collisions.
