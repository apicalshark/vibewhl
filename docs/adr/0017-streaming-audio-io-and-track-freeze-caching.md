# ADR 0017: Streaming Audio I/O and Deterministic Track Freeze Caching

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Audio Stream I/O**, **Track Freeze**, **Audio Buffer**, **Session**, **Track**

## Context
Large multi-track **Sessions** and long audio files exposed two scalability and determinism bottlenecks:
1. Reading and writing long audio files entirely in RAM scales linearly with file duration, and M4A decoding previously probed host `ffmpeg` implicitly without opt-in.
2. Re-synthesizing expensive **Tracks** on every mix iteration slowed closed-loop mixing, while naive `repr()` / `st_mtime_ns` cache keys caused cross-process hash drift and missed mutations on callable modulators (`LFO`, `MacroKnob`) or file contents.

## Decision
1. **Constant-Memory Streaming I/O (`src/vibewhl/core/stream.py`)**:
   - Provide `AudioStreamReader`, `AudioStreamWriter`, and `read_audio_file()` backed by Pedalboard native streaming codecs (`WAV`, `FLAC`, `AIFF`, `OGG`, `MP3`) normalizing chunks to canonical `(2, N)` `float32` @ `48,000 Hz`.
   - Enforce ADR 0012 via keyword-only `allow_ffmpeg: bool = False` on `AudioStreamReader`, `read_audio_file()`, and `AudioBuffer.load_wav()` so host `ffmpeg` is never probed or spawned unless explicitly requested.
   - Use stateful constant-memory `soxr.ResampleStream(..., quality="VHQ")` in `AudioStreamWriter.write()` whenever `AudioBuffer.sample_rate != writer.sample_rate`, flushing pending frames on `close()` and rejecting mixed `AudioBuffer` + raw `np.ndarray` writes on a resampling writer.
2. **Deterministic Track Freeze (`src/vibewhl/core/freeze.py`, `src/vibewhl/assembly/_session_freeze.py`)**:
   - Keep pure Layer 1 serialization and content-addressed disk cache primitives (`FREEZE_CACHE_VERSION = 6`) in `core/freeze.py`, while `assembly/_session_freeze.py` owns `Session`/`Track`-level `track_freeze_fingerprint()` and `timeline_signature()` (zero upward coupling).
   - Serialize dataclass fields and public `__dict__` attributes before `callable(value)` so callable stateful modulators (`LFO`, `MacroKnob`) invalidate caches on parameter edits, eliminate `repr()` heap-address fallbacks, and hash referenced file paths by chunked (1 MiB) SHA-256 content + byte size rather than `st_mtime_ns`.

## Consequences
- Long files stream in bounded memory with accurate sample-rate conversion and strict ADR 0012 offline safety.
- Track freeze caches are deterministic across processes, immune to `utime`/checkout timestamp churn, and reliably invalidated on any parameter or asset byte change.
