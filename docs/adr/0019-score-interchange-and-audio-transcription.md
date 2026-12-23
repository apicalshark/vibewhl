# ADR 0019: Score Interchange and Unified Audio-to-MIDI Transcription

## Status
Accepted (Retroactive)

## Canonical Glossary Terms
**Score Interchange**, **Audio-to-MIDI Transcription**, **Pattern**, **Groove Template**, **Audio Buffer**

## Context
Two high-level workflows bridge symbolic notation and audio analysis into `vibewhl` **Patterns** and **Sessions**:
1. Importing and exporting standard music notation (MusicXML and ABC) alongside explicit fidelity diagnostics (`src/vibewhl/core/score_io.py`, `src/vibewhl/core/interchange.py`).
2. Transcribing audio buffers/files into melodic, percussive, or harmonic **Patterns** and extracting audio **Groove Templates** (`src/vibewhl/core/transcription.py`, `src/vibewhl/core/musical_analysis.py`). Previously, `audio_to_midi()` existed in duplicate across both `core/transcription.py` and `core/musical_analysis.py`, and `extract_groove_from_audio()` lived in Layer 0 `theory/groove.py` with dynamic upward imports into Layer 1 `core`.

## Decision
1. **Score Interchange & Fidelity Diagnostics (`src/vibewhl/core/score_io.py`, `src/vibewhl/core/interchange.py`)**:
   - Provide pure-Python `ScoreData`, `import_musicxml`/`export_musicxml`, `import_abc`/`export_abc`, and unified `import_score`/`export_score` helpers alongside structured `InterchangeReport` and `InterchangeIssue` diagnostics.
2. **Unified Transcription & Layer-Pure Groove Extraction (`src/vibewhl/core/transcription.py`, `src/vibewhl/core/musical_analysis.py`)**:
   - Establish `vibewhl.core.transcription.audio_to_midi()` as the single canonical transcription entrypoint (re-exported by `vibewhl.core` and root `vibewhl`), while retaining `vibewhl.core.musical_analysis.audio_to_midi()` as a thin `DeprecationWarning` wrapper scheduled for removal in `v0.4.0`.
   - House `extract_groove_from_audio()` in Layer 1 `vibewhl.core.transcription` (re-exported by `vibewhl.core` and root `vibewhl`) so Layer 0 `vibewhl.theory` never imports `vibewhl.core`.
   - Import `librosa` lazily inside functions under ADR 0005 (`_DawdreamerLLVMImportGuard`).

## Consequences
- Eliminates duplicate `audio_to_midi()` implementations and removes the last Layer 0 -> Layer 1 dynamic import violation.
- Symbolic notation interchange and audio transcription share a single, deterministic, offline-testable Layer 1 contract.
