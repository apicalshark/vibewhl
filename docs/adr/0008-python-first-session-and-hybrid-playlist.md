# ADR 0008: Python-First Session Model & Hybrid FL-Inspired Playlist

## Status
Accepted

## Context
Auditing `vibewhl` alongside the open-source FL-inspired DAW **LYNX SHARE** (`research/LYNX-SHARE/`) surfaced two key architectural questions:

1. **Lack of Arrangement & Reuse Abstractions:** `Track` currently accepts only a single pre-rendered `AudioBuffer` with a single `offset_beats`. Real songs (e.g., `examples/circus_rave_benchmark.py`) must hand-roll raw NumPy timeline canvases (`place(canvas, clip, ...)`) for one-shots/risers and ad-hoc local helpers to repeat or transpose raw `list[NoteEvent]` blocks. There is no first-class `Pattern`, `Clip`, `Playlist`, `Section`, or `Chord Lane`, and `Bus` routing cannot nest (no bus-to-bus sub-groups).
2. **Project Representation & Maintainability:** Maintaining a lossless round-trip native JSON project format (`Session.to_json()`/`from_json()` + RFC-6902 JSON Patch) alongside Python APIs and `.dawproject` XML interchange creates severe double-maintenance drag—every new synth, Faust DSP, modulator, FX stage, or routing primitive would require mirroring in a versioned schema/deserializer/patch engine, while giant JSON dumps are harder for humans and AI agents to read and debug than clean Python scripts. Likewise, LYNX SHARE's `lynx-control/1` loopback TCP RPC daemon exists solely to coordinate a live GUI thread with external clients.

## Decision
1. **Python-First Session Model + Read-Only Introspection:**
   - **Python is the single source of truth** for projects: `uv run python song.py` is deterministic, readable, git-diffable, and directly editable by humans and AI agents.
   - Expose **one-way, read-only introspection** (`session.inspect()`, `AudioAnalyzer` reports, `instrument_catalog()`, `effect_catalog()`) so agents can query session structure, available synths/FX, and mix metrics without maintaining a deserializer or patch engine.
   - Keep `core/presets.py` strictly for small, reusable single-component presets (individual synth patches, FX chains, or patterns), and use **Full MIDI + `.dawproject` XML** ([ADR 0009](0009-world-music-primitives-and-dawproject-interchange.md)) for external DAW interchange.
   - Explicitly **reject** a full-session native JSON schema, RFC-6902 project patching, and any loopback TCP/RPC daemon.
2. **Hybrid FL-Inspired Arrangement Model:**
   - **Named `Track`s** remain the primary mixing & stem boundary: each `Track` owns either an `Instrument` or an audio clip lane and renders to a single isolated **Stem** routed through its **FX Chain** into the mixer.
   - **Reusable `Pattern`s** hold timed `Note Event`s (including per-note `slide`, `finePitch`, `pan`, `chance`, `velocityRange`, and MPE pitch/timbre/pressure curves) and step-sequencer / Euclidean grids for one or more `Track`s, with `.clone()`, `.transpose()`, `.shift()`, and `.slice()` operations.
   - **`Clip`s & `Playlist`:** Place `Pattern` clips, audio clips (with trim bounds, fades, declick, gain, and time-stretch/warp), and `Automation Lane` clips onto the `Playlist`, coordinated by a **Sections** lane (`Intro`, `Verse`, `Chorus`, `Bridge` supporting repeat/reorder/slice) and a global **Chord Lane** (`followChords` harmonic projection).
   - **Cycle-Checked `Bus` DAG:** Generalize mixer routing so `Track`s and `Bus`es can route to any acyclic graph of `Bus`es and `Aux Bus`es, with per-slot wet/dry & bypass, pre/post-fader sends, level-0 sidechain-only sends, and parallel FX containers.

## Alternatives Considered
- **Dual-Layer Python + Serializable Project JSON + RFC-6902 Patch:** Rejected because mirroring every DSP/synth/modulator/routing feature into a versioned JSON schema + deserializer + patch validator is high-maintenance "dev hell", harder to debug than Python, and redundant with `.dawproject` interchange.
- **Declarative JSON Only:** Destroys Python's algorithmic expressiveness for generative voice leading, Euclidean rhythms, humanization, and procedural arrangement.
- **Strict FL Studio Decoupled Channel Rack:** Allowing any `Playlist` lane to hold arbitrary mixed clips completely decoupled from mixer channels breaks `vibewhl`'s clean 1-`Track` = 1-`Stem` invariant and complicates agentic stem-by-stem mixing.
- **Pure Linear Track-Bound DAW:** Binding notes directly to linear tracks without reusable `Pattern`s forces copy-paste duplication for motifs, drum loops, and chorus variations.
- **Loopback TCP RPC Daemon (`lynx-control/1`):** Adds socket/auth/locking overhead for concurrent GUI mutations that do not exist in a headless, single-process offline renderer.

## Consequences
- **Positive:** Zero double-schema maintenance tax; faster iteration on new synths, modulators, and FX; cleaner debugging and git diffs.
- **Positive:** Eliminates raw NumPy canvas/placement hacks in song scripts; unlocks structural edits (`Section` repeat/reorder, `Chord Lane` reharmonization) and real multi-level submix consoles (`Bus` DAG).
- **Trade-offs:** Projects are authored and edited as Python code (or exchanged via `.dawproject`/MIDI) rather than reloaded from a native `vibewhl` JSON project file.
- **Backward Compatibility:** Existing v1/v2 `Session.add_track(name, buffer, ...)` calls remain supported as single-clip audio `Track`s on the `Playlist`.
