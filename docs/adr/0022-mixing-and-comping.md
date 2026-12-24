# ADR 0022: Mixing Console Ergonomics, Multi-Out Routing, Comping, and Stem Workflows

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Session**, **Track**, **Bus**, **VCA Group**, **Control Room**, **Pan Mode**, **Comping**, **Multi-Out Routing**, **Stem Separation & Drum Replacement**, **Mix Variant**, **Track Freeze**

## Context
Complex multi-track **Sessions** require studio-grade mixing, auditioning, and offline editing workflows while keeping `Session` modular and deterministic:
1. Offline non-destructive multi-take comping (`TakeLane`, `CompRegion`) and silence/transient editing without introducing live hardware recording.
2. Independent dual-pan stereo imaging (`PanMode`), linked `VCAGroup` fader scaling, Control Room monitoring (`ControlRoomConfig`, loudness-matched A/B reference comparison), per-pad/per-layer multi-out bus routing, in-place track/selection bounce, and `MixVariant` comparison renders.
3. Offline stem separation (`separate_stems`) and transient-driven drum replacement (`replace_drums`, `replace_session_drums`) integrated into `Session` workflows.

## Decision
1. **Layer 1 Pure Mixing & Comping Primitives**:
   - Implement `TakeLane`, `CompRegion`, `strip_silence`, and `split_on_transients` in `src/vibewhl/core/comping.py` with equal-power boundary crossfades.
   - Implement `separate_stems` and pluggable backend registration (`register_stem_backend`) in `src/vibewhl/core/stems.py`.
2. **Modular `Session` Mixin Decomposition (`src/vibewhl/assembly/_session_*.py`)**:
   - Keep `src/vibewhl/assembly/session.py` concise (< 900 lines) by decomposing monitoring (`_session_monitor.py`), multi-out routing (`_session_multiout.py`), bounce (`_session_bounce.py`), freeze (`_session_freeze.py`), mix variants (`_session_variants.py`), and dual-pan/VCA mix graph evaluation (`_session_mix_graph.py`) into cohesive internal mixins.
   - Implement transient-driven drum replacement and session stem/drum orchestration in `src/vibewhl/assembly/drum_replace.py`.

## Consequences
- `Session` supports full offline console ergonomics (dual pan, VCAs, Control Room A/B, multi-out kits/racks, comping, bounce, mix variants, and drum replacement) while maintaining strict determinism and modular maintainability.
