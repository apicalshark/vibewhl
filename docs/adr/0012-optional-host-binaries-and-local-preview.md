# ADR 0012: Optional Host Binaries, Extras, and Local Preview Boundaries

## Status
Accepted

## Context
`vibewhl`'s foundational contract (Hard Rule #1 in `SPEC.md` and `AGENTS.md`) guarantees a deterministic, headless, pure-`uv` core with zero system package managers (`apt`/`brew`), zero native compilation, and zero VST3/GUI/hardware-I/O requirements.

Over time, three host-dependent capabilities were introduced without an explicit governing boundary:

1. **FluidSynth SF2 acceleration (`pyfluidsynth` + host `libfluidsynth`)**: `pyfluidsynth>=1.4.0` was added to core `[project].dependencies` in `pyproject.toml`, and `SoundFont.__init__` defaulted to `backend="auto"`, silently switching synthesis between `libfluidsynth` and vendored `py-meltysynth` depending on whether a host shared library happened to be installed.
2. **External `ffmpeg` invocations**: `AudioBuffer.save_m4a()`, `export_buffer(..., format="m4a")`, `Session.render(..., export_m4a=True)`, and `SFZInstrument._load_sample()` invoked `ffmpeg` on `PATH` (with SFZ defaulting to `allow_ffmpeg=True`), while `validate_m4a_export()` and `vibewhl doctor` emitted `warn` statuses and `apt`/`brew` install hints when `ffmpeg` or `libfluidsynth` were absent.
3. **Local workstation CLI auditioning (`src/vibewhl/core/playback.py`, `vibewhl preview --play`)**: `core/playback.py` dispatches rendered buffers to OS audio players (`ffplay`, `afplay`, `paplay`, `aplay`, `winsound`) or an optional user-installed `sounddevice` package, creating ambiguity with the "No Real-Time Audio Engine / Hardware I/O" non-goal in `TODO.md`.

## Decision
1. **Zero-System-Lib Headless Core (`uv sync` default):**
   - Core `[project].dependencies` in `pyproject.toml` MUST contain only self-contained PyPI wheels and pure-Python packages; bindings that require host shared libraries (`pyfluidsynth`, `sounddevice`, etc.) MUST NOT appear in core dependencies.
   - `Session.render()`, core exports (`WAV`, `FLAC`, `AIFF`, `OGG`, `MP3` via bundled `soundfile` / `pedalboard`), default `SoundFont` rendering (`backend="meltysynth"` via vendored MIT `py-meltysynth`), and default `SFZInstrument` sample decoding (`allow_ffmpeg=False` via bundled `soundfile`) MUST succeed deterministically with zero external host binaries.
2. **Explicit Opt-In Host Integrations:**
   - **FluidSynth C-speed SF2 accelerator (`--extra fluidsynth`):**
     - `pyfluidsynth>=1.4.0` is isolated under `[project.optional-dependencies].fluidsynth`.
     - `SoundFont` defaults to `backend="meltysynth"` so identical inputs produce identical audio across hosts regardless of whether host `libfluidsynth` is present.
     - Callers who want FluidSynth MUST opt in explicitly via `backend="fluidsynth"` (or `backend="auto"`). Requesting `backend="fluidsynth"` without the optional extra and host `libfluidsynth` raises a clear `RuntimeError` instead of silently falling back.
   - **FFmpeg (`ffmpeg` on `PATH`):**
     - Used exclusively for explicit opt-in `.m4a` AAC export (`export_m4a=True`, `AudioBuffer.save_m4a()`, `ExportFormat.M4A`) and explicit opt-in SFZ fallback decoding (`SFZInstrument(..., allow_ffmpeg=True)` or `_load_sample(..., allow_ffmpeg=True)`).
     - By default, `SFZInstrument` raises `soundfile.LibsndfileError` on formats unsupported by bundled `libsndfile` without spawning `ffmpeg`.
   - **Local Workstation Preview (`src/vibewhl/core/playback.py`, `vibewhl preview --play`):**
     - Permitted strictly as an explicit, opt-in, best-effort offline file auditioning convenience for human developers on local workstations.
     - Never invoked during headless rendering (`Session.render()`), never adds `sounddevice` or any native audio I/O library to core dependencies, and degrades safely (`PlaybackResult(played=False, backend=None)`) on headless systems without audio hardware or CLI players.
     - Distinct from the real-time audio engine / hardware I/O non-goal: `vibewhl` still excludes ASIO/CoreAudio/PipeWire/JACK real-time DSP graphs, live audio recording/comping, and Ableton Link.
3. **Diagnostics & Error Messaging:**
   - `vibewhl doctor` reports absent optional host binaries (`ffmpeg`, `libfluidsynth`) with status `"info"` (never `"warn"` or `"fail"`), preserving JSON schema compatibility while yielding zero warnings and `"ok": true` on minimal headless Linux.
   - Error messages and doctor hints state the opt-in requirement (e.g., `--extra fluidsynth`, `ffmpeg` on `PATH`, or `export_m4a=False`) and MUST NOT recommend OS package manager commands (`apt install`, `brew install`) for core usage.

## Alternatives Considered
- **Keep `pyfluidsynth` in core dependencies and default to `backend="auto"`:** Causes silent cross-host synthesis drift between CI containers and developer workstations and violates Hard Rule #1.
- **Bundle a pure-Python AAC encoder to replace `ffmpeg` for `.m4a`:** High maintenance and patent/licensing complexity; out of scope when lossless WAV/FLAC/AIFF and lossy OGG/MP3 already work with zero external binaries.
- **Remove `core/playback.py` / `preview --play` entirely:** Removes a useful local auditioning ergonomics feature without improving headless safety, since it is already opt-in and dependency-free.

## Consequences
- **Positive:** Clean `uv sync` installs zero host-library bindings and passes `vibewhl doctor` with zero warnings on minimal headless Linux.
- **Positive:** Default `SoundFont` and `SFZInstrument` renders are deterministic across machines regardless of host packages.
- **Positive:** Workstation users retain C-speed SF2 rendering (`--extra fluidsynth` + `backend="fluidsynth"`), `.m4a` export (`export_m4a=True`), and `vibewhl preview --play` behind clear opt-in boundaries.
- **Trade-off:** Callers who previously relied on implicit `SoundFont` FluidSynth auto-selection or implicit SFZ `ffmpeg` decoding must explicitly pass `backend="fluidsynth"` / `backend="auto"` or `allow_ffmpeg=True`.
