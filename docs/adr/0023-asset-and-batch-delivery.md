# ADR 0023: Portable Asset Bundling, Runtime Relinking, Delivery Presets, and Batch Render Queue

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Asset Bundle**, **Render Queue**, **Render Plan**, **Delivery Preset**, **Export Wildcards**, **Session**, **Render Bundle**

## Context
Sharing **Sessions** across machines, auditing missing external audio/IR/SFZ assets, and batch-rendering multiple stems, mix variants, or delivery loudness targets exposed operational gaps:
1. Hardcoded local paths broke portability when moving a **Session** script between environments.
2. Batch-rendering multiple jobs or platform-specific loudness targets (Spotify, Apple Music, YouTube, Club, EBU R128) required manual scripting without preflight planning or per-job failure isolation.

## Decision
1. **Portable Asset Bundling & Contextvars Resolution (`src/vibewhl/assembly/asset_bundle.py`, `src/vibewhl/core/_asset_resolver.py`)**:
   - Provide `discover_session_assets`, `collect_session_assets`, and `relink_session_assets` (`vibewhl collect`, `vibewhl relink`) backed by `vibewhl.assets.json` SHA-256 manifests.
   - Use a `contextvars`-scoped runtime asset resolver (`_asset_resolver.py`) supporting `VIBEWHL_ASSET_DIRS` fallback lookup, asset tracing, and non-fatal batch audit mode without mutating global state across threads.
2. **Batch Render Queue & Preflight Planning (`src/vibewhl/assembly/render_queue.py`, `src/vibewhl/assembly/_render_plan.py`)**:
   - Provide declarative YAML/JSON `RenderQueue` / `RenderJob` orchestration (`vibewhl render-queue`) with per-job error isolation, progress reporting, and `RenderQueueSummary`, paired with `RenderPlan` preflight inspection.
3. **Delivery Loudness Presets & Export Wildcards (`src/vibewhl/core/_loudness.py`, `src/vibewhl/core/_wildcards.py`)**:
   - Centralize platform delivery presets (`--delivery-preset`) and sanitized export filename wildcard tokens (`$project`, `$track`, `$bus`, `$region`, `$variant`, etc., with `$project` explicitly exempted from prose terminology rules for DAW wildcard compatibility).

## Consequences
- **Sessions** are self-contained and relinkable across machines via SHA-256 content hashes.
- Batch renders and platform-compliant masters execute deterministically with structured preflight validation and safe filename sanitization.
