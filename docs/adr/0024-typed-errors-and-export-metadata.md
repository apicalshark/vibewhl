# ADR 0024: Typed Error Hierarchy, Pure-Python Export Metadata, and Archive Security

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Typed Error Hierarchy**, **Export Config & Dither Mode**, **WAV RIFF Chunks**, **Archive Security**, **DAWproject**, **Score Interchange**

## Context
Reliability, debuggability, and security across headless agent workflows required three structural guarantees:
1. Callers and CLI handlers needed typed, catchable domain exceptions (with fuzzy-match suggestions and structured context) rather than ad-hoc built-in `ValueError`/`KeyError`/`RuntimeError` raises, without breaking existing `except ValueError:` compatibility.
2. Multi-format audio metadata tagging (ID3v2, Vorbis comments, MP4 atoms, cover art) and broadcast/sampler WAV chunks (`bext`, `cue `, `LIST adtl`, `smpl`) needed pure-Python, zero-external-binary reliability.
3. ZIP/XML archive loaders (`.dawproject` and `.mxl` MusicXML) shared identical Zip-Slip, symlink-escape, decompression-bomb, and XML entity-expansion attack surfaces.

## Decision
1. **Typed `VibewhlError` Hierarchy (`src/vibewhl/theory/_errors.py`, `src/vibewhl/core/errors.py`)**:
   - Anchor `VibewhlError` in Layer 0 (`theory/_errors.py`) and expose dual-inheriting subclasses in Layer 1 (`ParameterValidationError`, `TypeValidationError`, `LookupValidationError`, `SessionValidationError`, `AssetNotFoundError`, `DSPExecutionError`, `MissingDependencyError`, `MacroRouteDisabledError`) so existing `ValueError`/`TypeError`/`KeyError`/`FileNotFoundError` handlers remain compatible.
   - Enforce a per-file AST raw-raise ratchet in `tests/test_architecture_contracts.py` preventing new raw built-in raises in new or migrated modules.
2. **Pure-Python Metadata & WAV Chunk I/O (`src/vibewhl/core/_tagging.py`, `src/vibewhl/core/_wav_chunks.py`)**:
   - Delegate container tag writing and cover-art embedding across WAV, FLAC, MP3, OGG, AIFF, and M4A to `mutagen` via `_tagging.py`, removing legacy hand-rolled binary tag injectors from `core/export.py`.
   - Provide pure-Python WAV RIFF `bext`/`cue `/`LIST adtl`/`smpl` reading and writing in `_wav_chunks.py`.
3. **Shared Archive & XML Security (`src/vibewhl/core/_archive_security.py`)**:
   - Centralize ZIP entry path validation, symlink rejection, per-entry and cumulative decompression byte caps, and hardened XML parsing (`reject_all_doctype` / `ENTITY` blocking) in `_archive_security.py`, shared by both `assembly/dawproject.py` and `core/score_io.py`.

## Consequences
- Agents and CLI users receive structured, actionable error types while legacy exception handlers keep working.
- Audio metadata and broadcast/loop WAV chunks are written deterministically in pure Python, and archive importers share one audited security boundary.
