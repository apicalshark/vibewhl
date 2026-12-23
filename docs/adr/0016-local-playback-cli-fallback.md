# ADR 0016: Optional Local Playback Engine with Headless-Safe CLI Fallback

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Playback Engine**, **Audio Buffer**

## Context
`vibewhl` is a headless-first DAW designed to run cleanly in CI runners, containers, and agent sandboxes with zero GUI/X11 and zero mandatory audio-device drivers. However, human developers using `vibewhl preview` or `vibewhl sounds --preview` on a local workstation often want immediate audible auditioning without manually opening rendered WAV files.

Adding a mandatory native audio backend (such as PortAudio via `sounddevice`) would introduce OS-level shared-library failures in headless Linux environments and violate the pure `uv` zero-system-dependency contract.

## Decision
Implement an optional, best-effort **Playback Engine** (`src/vibewhl/core/playback.py`) with strict headless safety:
1. **Priority Backend Probing (`detect_playback_backends`)**: Dynamically probe already-installed OS CLI audio players via `shutil.which` / `importlib.util.find_spec` in priority order: `ffplay`, platform-native player (`afplay` on macOS, `paplay`/`aplay` on Linux, `winsound` on Windows), and optional `sounddevice`.
2. **Zero Mandatory Dependencies**: Do not add `sounddevice` or `ffmpeg` to `pyproject.toml` runtime dependencies; treat every backend as optional.
3. **Graceful Headless Degradation (`play_audio` -> `PlaybackResult`)**:
   - If no playback backend is available, return `PlaybackResult(played=False, backend=None)` without raising an exception.
   - If multiple backends are present and one fails (e.g., no audio hardware attached), fall through to subsequent backends and clean up any lazily created temporary 16-bit WAV file in a `finally` block.
   - Handle `KeyboardInterrupt` cleanly by terminating the subprocess or stopping `sounddevice` and returning `PlaybackResult(played=True, backend=..., interrupted=True)`.

## Consequences
- Headless CI and agent environments never fail or block when audio hardware or CLI players are absent.
- Interactive workstation users get zero-config auditioning via whichever OS audio player is already installed.
- Core rendering, mixing, and mastering remain 100% deterministic and decoupled from local playback hardware.
