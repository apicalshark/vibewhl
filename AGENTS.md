# AGENTS.md — `vibewhl` Engineering Contract

Read `GLOSSARY.md`, `SPEC.md`, and `reference/README.md` before designing or modifying code.

## Non-Negotiable Architecture Rules

1. **Pure `uv` Packaging Only:** Every command runs via `uv run ...`. Zero Docker, zero `apt`/`brew`, zero VST3/AU/DLL, zero X11/`Xvfb`, zero text-to-audio diffusion APIs.
2. **Canonical Buffer Contract:** Every internal module accepts and returns `AudioBuffer` wrapping `np.ndarray` of shape **`(2, N)`**, dtype **`float32`**, sample rate **`48000` Hz**.
   - `pedalboard` and `dawdreamer` use `(2, N)` natively.
   - `soundfile`, `pyloudnorm`, and `soxr` require `(N, 2)` — always transpose via `buf.to_frames_channels()` / `AudioBuffer.from_frames_channels(...)` at module boundaries.
3. **LLVM Import Order (Linux Crash Prevention):** Always load `dawdreamer` **before** `numba` or `librosa` (which imports `numba`/`llvmlite`) to avoid LLVM symbol-clash `SIGSEGV`. `vibewhl/__init__.py` installs a lazy `sys.meta_path` import guard (`_DawdreamerLLVMImportGuard`) at package import time that automatically pre-loads `dawdreamer` on the first `numba`/`llvmlite`/`librosa` import without paying LLVM startup cost on lightweight CLI commands; keep `_install_llvm_import_guard()` first.
4. **Mastering Limiter Rule:** Never use `pedalboard.Limiter` as a mastering ceiling (it applies automatic makeup gain and hard-clips at 0 dBFS). Use `pedalboard.BrickwallLimiter(ceiling_db=..., true_peak=True)` plus `soxr` 8× `VHQ` oversampled ITU-R BS.1770 true-peak verification and a 2-pass/iterative gain loop for `±0.15 LU`.
5. **SF2 Rendering:** `meltysynth` is NOT on PyPI; use the vendored MIT `sinshu/py-meltysynth` module and pass `array("f", bytes(4 * n))` (never raw `np.ndarray` to `render()`) wrapped zero-copy with `np.frombuffer`.
6. **Faust DSP Rules:**
   - Polyphonic Faust DSPs MUST declare `effect = _, _;` plus `freq`, `gain`, `gate`.
   - Call `proc.compile()` before `set_parameter()` or `get_parameters_description()`.
   - `add_midi_note` velocity is integer `0..127` (not `0.0..1.0`).
   - `pm.pluck` does not exist in `stdfaust.lib`; use `pm.ks`.
   - Never pass `-double` in DawDreamer `FaustProcessor.compile_flags` (ABI mismatch with DawDreamer's `float32` buffers silently outputs `NaN`); use float32 `aa.*` or Python-side 2×/4× `soxr` oversampling instead.

## Agent Session, CLI & Canonical Import Conventions

7. **Gain Staging & Session Diagnostics:**
   - Use `trim_db` (pre-FX input trim) on tracks and `fader_db` (post-FX output fader) on tracks/buses/auxes; never pass deprecated `gain_db=` to `Session.add_track()`, `Session.add_bus()`, `Session.add_aux()`, `Track`, or `Bus`.
   - Validate and inspect sessions before rendering with `Session.validate()`, `Session.inspect(compact=True, sections=..., tracks=..., offset=..., limit=...)`, `Session.inspect_text()`, and `Session.list_targets(category=..., search=..., compact=True)`.
   - Configure monitoring & reference A/B with `Session.set_control_room(ControlRoomConfig(...))` and `Session.compare_ab(...)` (`ReferenceABResult`), and configure pre-FX / muted sends with `SendRoute(tap=..., mute=...)`.
   - Mutate existing sessions cleanly with `Session.replace_track()` and `Session.remove_track()`.
8. **Canonical Submodule Imports (Zero Deprecation Warnings):**
   - Import specialized APIs from their canonical subpackage facades (ADR 0011) rather than deprecated top-level `vibewhl` re-exports or deprecated facade modules:
     - `vibewhl.core` (`AudioAnalyzer`, `analyze_audio`, `compare_reports`, `analyze_musical`, `TakeLane`, `CompRegion`, `MidiFXChain`, `audio_to_midi`, `extract_groove_from_audio`, `separate_stems`, `analyze_drum_transients`, `preset_for_role`, `VibewhlError` hierarchy)
     - `vibewhl.instruments` (`GENRE_PALETTES`, `get_genre_palette`, `plan_genre_banks`, `ensure_genre_banks`, procedural foley generators, `DrumSynth`, `SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`, `GranularSynth`, `PhysicalSynth`, `SpectralSynth`)
     - `vibewhl.assembly` (`Session`, `create_studio_session`, `ControlRoomConfig`, `ReferenceABResult`, `RenderQueue`, `RenderJob`, `collect_session_assets`, `relink_session_assets`, `replace_drums`, `effect_catalog`, `instrument_catalog`, `midi_fx_catalog`, `modulator_catalog`, `subsystem_catalog`, `export_dawproject`, `import_dawproject`)
     - `vibewhl.fx` (`FXChain`, `AudioEffectRack`, `master_bus`, `MASTER_LOOKS`, `get_track_chain`, restoration processors)
     - `vibewhl.theory` (`Key`, `Chord`, `MeterMap`, `TuningSystem`, `GrooveTemplate`, `apply_groove`)
9. **CLI Execution & Offline Dry-Runs:**
   - Full CLI surface (all JSON-capable subcommands support `--json` and `--compact`; mutating commands support `--dry-run` and `--force` overwrite guards):
     - `vibewhl doctor`, `vibewhl init` (`--from` MIDI/DAWproject/stems, `--dry-run`, `--force`), `vibewhl render` (`--delivery-preset`, `--format`, `--section`, `--bars`, `--tracks`, `--bypass-mastering`, `--master-look`, `--target-lufs`, `--ceiling-dbtp`, `--dry-run`, `--bus-stems`, `--report`, `--stem-diagnostics`, `--quiet`), `vibewhl render-queue` (YAML/JSON batch manifests).
     - `vibewhl catalog` (`--kind all|instruments|effects|midi_fx|modulators|export|subsystems`, `--summary`, `--fields`, `--limit`/`--offset` pagination envelopes), `vibewhl banks` (`--summary`, `--fields`, `--limit`/`--offset` pagination envelopes), `vibewhl genres`, `vibewhl sounds`, `vibewhl preview`, `vibewhl fetch-assets --dry-run`, `vibewhl fetch-genre --dry-run`.
     - `vibewhl analyze` (`--compare`, `--curve-mode`, `--musical`, `--musical-events`, `--max-events`), `vibewhl extract-groove`, `vibewhl warp` (`--dry-run`, `--force`), `vibewhl reverse-engineer`, `vibewhl export-dawproject`, `vibewhl import-dawproject`, `vibewhl export-rpp`, `vibewhl import-rpp`, `vibewhl convert`, `vibewhl master` (`--reference`, `--match-amount`), `vibewhl master-album` (`--ddp`, `--dry-run`, `--force`), `vibewhl batch-process` (`--fx-preset`, `--target-lufs`, `--format`, `--name-template`, `--dry-run`, `--force`), `vibewhl transcribe`, `vibewhl import-midi`, `vibewhl export-midi`, `vibewhl import-score`, `vibewhl export-score`, `vibewhl export-cues`, `vibewhl import-cues`, `vibewhl inspect`, `vibewhl validate`, `vibewhl restore`, `vibewhl tag`, `vibewhl diff`, `vibewhl trim`, `vibewhl split`, `vibewhl concat`, `vibewhl normalize`, `vibewhl export-otio`, `vibewhl import-otio`, `vibewhl plot`, `vibewhl ir-capture`, `vibewhl collect` (`--dry-run`, `--force`), `vibewhl relink` (`--dry-run`, `--force`), `vibewhl separate-stems` (`--dry-run`, `--force`), `vibewhl replace-drums` (`--dry-run`, `--force`).
   - Core & Studio Subsystems: **Track Freeze** & bounce-in-place (`Session.freeze_track`, `Session.freeze_tracks`, `Session.bounce_in_place`), **Streaming I/O** (`AudioStreamReader`, `AudioStreamWriter`), **Elastic Warp** (`AudioClip` beat warp markers, `time_stretch_buffer`, `pitch_shift_buffer`), **Comping** (`TakeLane`, `CompRegion`), **Multi-Out Routing** (`multi_out=True`), **Dual-Pan Modes** (`pan_mode="dual"`, `pan_l`/`pan_r`), **Restoration FX** (`spectral_denoise`, `de_hum`, `de_click`, `de_reverb`, `de_plosive` across 280 `FX_STAGE_REGISTRY` stages), **Stem Separation** (`separate_stems`), **Drum Replacement** (`replace_drums`, `DrumSynth`), **Control Room & Reference A/B** (`ControlRoomConfig`, `ReferenceABResult`), **Portable Asset Bundles** (`collect_session_assets`, `relink_session_assets`), **Batch Render Queue & Render Matrix** (`RenderQueue`, `Session.render_matrix_batch`), **Pre-Flight Mix Check** (`Session.preflight_check`, `measure_mono_sum_loss`), **Dialogue Automix & Pause Tightening** (`dialogue_automix`, `tighten_multitrack_pauses`), **PRO Music Cue Sheets** (`ProCueSheet`, `Session.export_pro_cue_sheet`), **Batch Audio Processor** (`batch_process_audio`), **Opt-In Video Audio Extract & Mux** (`probe_video_metadata`, `extract_audio_from_video`, `mux_audio_into_video`), **Score Interchange** (`export_musicxml`/`import_musicxml`, `export_abc`/`import_abc`, `export_dawproject`/`import_dawproject`), **Local Playback** (`play_audio`, `detect_playback_backends`), and **Delivery Presets** (`DELIVERY_PRESETS`, `MixVariant`).

## Disk Hygiene (No Littering)

10. **Never write anything to `~/.cache` or the Antigravity brain directory (`~/.gemini/antigravity/brain/`):**
   - Downloaded SF2/SFZ soundbanks follow `get_assets_dir()` 4-step resolution order (and NEVER use `~/.cache/`):
     1. Explicit `assets_dir` / `--dir` argument
     2. `VIBEWHL_ASSETS_DIR` environment variable
     3. Existing project-local `./soundbanks/` directory (if already present)
     4. OS-standard user data directory via `platformdirs` (Linux `~/.local/share/vibewhl/soundbanks`, macOS `~/Library/Application Support/vibewhl/soundbanks`, Windows `%LOCALAPPDATA%\vibewhl\soundbanks`)
     Never download a new multi-GB asset library without asking first.
   - Never write audio renders, stems, MIDI, spectrograms, or bulk scratch data into `~/.gemini/antigravity/brain/<conversation-id>/` (artifacts there are for short markdown reports only).
   - All renders and experiment outputs go to the project's git-ignored `outputs/<example_or_experiment>/`; throwaway scratch goes to `outputs/_scratch/` and must be deleted when the task ends.
   - Before finishing a task, delete any temporary files you created outside `outputs/`.

## Verification Matrix

| Scope | Command | Expected |
| :--- | :--- | :--- |
| Lint check | `uv run --no-sync ruff check src tests scripts examples` | Exit 0 |
| Format check | `uv run --no-sync ruff format --check src tests scripts examples` | Exit 0 |
| Import layer DAG check | `PYTHONPATH=src uv run --no-sync lint-imports` | All 3 contracts kept (Exit 0) |
| Type check | `uv run --no-sync mypy src/vibewhl scripts` | Exit 0 |
| Asset checksums (offline) | `uv run --no-sync python scripts/verify_asset_checksums.py` | Exit 0 across all registered assets |
| Pre-commit hooks | `uv run pre-commit run --all-files` | All hooks pass (Ruff, `lint-imports`, `mypy`, Exit 0) |
| Pytest shard partition | `uv run --no-sync python scripts/pytest_shard.py --shard 1 --total 2` | Prints deterministic shard file list (Exit 0) |
| Milestone 1 (Core & FX) | `uv run pytest tests/test_core_fx.py` | Pass (`±0.15 LU`, `<= -1.0 dBTP` at 8× `VHQ`, sidechain ducking) |
| Milestone 2 (Instruments & SFX) | `uv run pytest tests/test_instruments.py` | Pass (SF2 + 5 Faust synths + 8 SFX + 8-bar mix) |
| Full suite | `uv run pytest` | All tests pass |
| Build & metadata check | `uv build --no-build-logs && uv run --locked twine check --strict dist/*` | Sdist + wheel built and pass strict twine check |
| Isolated wheel smoke test | `uv run --quiet --isolated --no-project --python 3.12 --with dist/*.whl python -c "import vibewhl; print('vibewhl', vibewhl.__version__)" && uv run --quiet --isolated --no-project --python 3.12 --with dist/*.whl vibewhl doctor` | Wheel imports cleanly and `vibewhl doctor` exits 0 |
