---
trigger: always_on
---

# vibewhl Development Rules

1. Enforce canonical `AudioBuffer` (`(2, N)`, `float32`, `48000` Hz) across all internal APIs.
2. Zero external VST3/AU/DLL, zero GUI/X11, zero system package managers, zero text-to-audio diffusion models. All commands run via `uv run ...`.
3. On Linux, `vibewhl/__init__.py` installs `_DawdreamerLLVMImportGuard` so `dawdreamer` is pre-imported before `librosa`/`numba`/`llvmlite` to prevent LLVM `SIGSEGV`; still import `vibewhl` (or `dawdreamer`) before `librosa`/`numba` in standalone scripts.
4. Use `pedalboard.BrickwallLimiter(..., true_peak=True)` (never `pedalboard.Limiter`) for mastering ceilings, verified with 8× `soxr` `VHQ` oversampled true-peak measurement and `±0.15 LU` loudness tolerance.
5. Keep domain terms aligned with `GLOSSARY.md` and architectural rationale recorded in `docs/adr/`.
6. Prefer canonical subpackage facades (`vibewhl.core`, `vibewhl.fx`, `vibewhl.instruments`, `vibewhl.assembly`, `vibewhl.theory`, `vibewhl.assets`) across all subsystems: Track Freeze, Streaming I/O, Elastic Warp, Comping (`TakeLane`), Multi-Out Routing, Dual-Pan (`pan_l`/`pan_r`), Restoration FX (279 `FX_STAGE_REGISTRY` stages), Musical Analysis (`--musical`), Score Interchange, Local Playback, and Delivery Presets (`--delivery-preset` / render CLI override flags).
7. Run `uv run pytest`, `uv run --no-sync ruff check src tests scripts`, `uv run --no-sync mypy src/vibewhl`, and `PYTHONPATH=src uv run --no-sync lint-imports` after every vertical slice.
