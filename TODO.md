# vibewhl Roadmap (`TODO.md`)

> **Engineering Contract:** Pure `uv` Python only (`uv run ...`), canonical `(2, N)` `float32` @ `48000` Hz `AudioBuffer` ([ADR 0001](docs/adr/0001-canonical-48khz-stereo-float32-buffer.md)), `dawdreamer` imported before `librosa`/`numba` ([ADR 0005](docs/adr/0005-dawdreamer-llvm-import-order.md)), zero VST3/AU/DLL, zero GUI/X11, zero AGPL code copying.
>
> **Domain Language & Architecture:** Align all symbols and docs with [GLOSSARY.md](GLOSSARY.md), [ADR 0006](docs/adr/0006-mixing-console-and-convolution-reverb.md), [ADR 0007](docs/adr/0007-pure-python-sfz-and-curated-cinema-banks.md), [ADR 0008](docs/adr/0008-python-first-session-and-hybrid-playlist.md), and [ADR 0009](docs/adr/0009-world-music-primitives-and-dawproject-interchange.md). Reference audit: `research/LYNX-SHARE/` (git-ignored, clean-room inspiration only).

---

## Locked Architectural Decisions

1. **Python-First Session Model & Read-Only Introspection ([ADR 0008](docs/adr/0008-python-first-session-and-hybrid-playlist.md)):** Python scripts are the single, deterministic source of truth for projects—no full-session JSON schema or RFC-6902 patch engine. Agents inspect sessions via one-way read-only `session.inspect()`, `Audio Analyzer` reports, and `instrument_catalog()` / `effect_catalog()`.
2. **Hybrid FL-Inspired Arrangement Model ([ADR 0008](docs/adr/0008-python-first-session-and-hybrid-playlist.md)):** Named `Track`s (each owning an `Instrument` or audio clip lane and emitting 1 `Stem`) combined with reusable single/multi-track `Pattern`s, `Clip`s (Pattern, Audio with trim/fade/declick/warp, Automation), `Playlist`, `Section`s lane, and `Chord Lane` (`follow_chords`).
3. **Three-Pillar World-Genre Coverage ([ADR 0009](docs/adr/0009-world-music-primitives-and-dawproject-interchange.md)):** Orthogonal `Tuning System` + `Meter Map` + world groove primitives (Pillar A), expressive Faust physical/modal/formant synthesis & upgraded engines (Pillar B), and curated on-demand regional `SFZ Bank`s / `SoundFont`s (Pillar C)—no hardcoded 100-genre templates.
4. **Universal Modulation, DAG Mixer, Missing Studio DSP & Metering:** Universal `AutomationLane` + `Modulator` targeting any synth/FX/send parameter, cycle-checked `Bus` DAG routing, clean-room LYNX-inspired studio DSP roles, and a built-in `Audio Analyzer` with automated DSP/loudness/click-free regression gates.
5. **Open DAW Interchange ([ADR 0009](docs/adr/0009-world-music-primitives-and-dawproject-interchange.md)):** Full Type-1 MIDI I/O (preserving CC, pitch bend, tempo & meter maps) and open `.dawproject` XML import/export (Bitwig, Studio One, LYNX-SHARE).

---

## Phase 0 — Quick Fixes & Ergonomics

Small, zero-risk fixes addressing concrete friction points found in `src/vibewhl/` and `examples/`.

- [x] **Export `configure_genre_console` in `vibewhl/__init__.py`:** Add `configure_genre_console` to top-level exports and `__all__` (already referenced in `.agents/skills/vibe-producer/SKILL.md`).
- [x] **Add `post_master_fx` / tail-gate hook on `Session`:** Allow an optional post-master `FXChain` stage (e.g., `hard_cut`) and atomic `mix.wav` staging in `Session.render()`, removing the `tempfile.TemporaryDirectory` + `os.replace()` workaround in `examples/circus_rave_benchmark.py`.
- [x] **Add `AudioBuffer.layer()` / multi-buffer blend helper:** Replace raw NumPy mixing (`AudioBuffer((a.data * 0.72 + b.data * 0.38).astype(np.float32))`) with a clean canonical helper.
- [x] **Add `StudioBundle.list_sfz_patches(bank_name)` & friendly lookup:** Allow listing and fuzzy-resolving `.sfz` patches inside a downloaded `SFZ Bank` instead of memorizing exact glob strings like `"*Strings - Performance/1st Violins Sustain.sfz"`.
- [x] **Catalog Discovery API:** Expose `instrument_catalog()` and `effect_catalog()` returning structured metadata (presets, parameter names/ranges/defaults, tags) for agent introspection and CLI (`vibewhl sounds` / `vibewhl catalog`).

**Acceptance Criteria:**

- `from vibewhl import configure_genre_console, instrument_catalog, effect_catalog` succeeds.
- `Session.render(..., post_master_fx=FXChain().hard_cut(...))` produces exact `0.0` digital silence past the end of the hard-cut fade (accounting for its default `15.0` ms `fade_ms` duration) with zero IIR crossover tail and valid true peak `<= ceiling_dbtp`.
- `uv run pytest && uv run ruff check src tests` passes.

---

## Phase 1 — Hybrid FL-Inspired Arrangement Model & Read-Only Introspection

Eliminates raw `list[NoteEvent]` boilerplate and raw NumPy audio-placement canvases (`place(canvas, clip, ...)` in `examples/circus_rave_benchmark.py`) while preserving 100% backward compatibility with `Session.add_track(name, audio_buffer)`.

### 1A. Expressive `NoteEvent` & `Pattern`

- [x] **Extend `NoteEvent` with optional FL/MPE expression fields:** `fine_pitch_cents: float = 0.0`, `pan: float = 0.0`, `slide: bool = False` (glide/portamento target), `porta: bool = False`, `chance: float = 1.0` (deterministic seeded probability), `velocity_range: int = 0`, `mod_x: float = 0.5`, `mod_y: float = 0.5`, and optional per-note `expression` curves (`pitch`, `timbre`, `pressure`).
- [x] **Implement `Pattern` (`core/pattern.py`):** Reusable single- or multi-track note/expression container with:
  - Note builders & Piano Roll transforms: `.add_note(...)`, `.transpose(semitones)`, `.shift(beats)`, `.repeat(times)`, `.slice(start, end)`, `.clone()`, `.merge(...)`, `.humanize(...)`, `.quantize(...)`.
  - **Step Sequencer & Euclidean Generator:** `Pattern.from_steps(grid, step_beats=0.25, ...)` and `Pattern.euclidean(pulses, steps, ...)` supporting per-step velocity/pan/pitch/probability lanes and rotation.
  - Per-pattern `CCEvent` and `PitchBendEvent` lanes.

### 1B. `Clip`, `Playlist`, `Section`, and `Chord Lane`

- [x] **Implement `Clip` hierarchy (`core/playlist.py`):**
  - `PatternClip(pattern, start_beat, length_beats, offset_beats=0.0, transpose=0, gain_db=0.0, mute=False)`
  - `AudioClip(source, start_beat, trim_start_sec=0.0, trim_end_sec=None, gain_db=0.0, pan=0.0, fade_in_ms=2.0, fade_out_ms=4.0, declick=True, stretch_rate=1.0, reverse=False, warp_markers=...)`
  - `AutomationClip(lane, target, start_beat, length_beats)`
- [x] **Implement `Section` & `SectionsLane`:** Named arrangement ranges (`Intro`, `Verse`, `Chorus`, `Bridge`, `Outro`) with structural operations (`duplicate_section`, `reorder_sections`, `slice_range`, `mute_section`).
- [x] **Implement `ChordLane`:** Global harmonic timeline of `(start_beat, duration_beats, Chord)` blocks on the `Playlist`; support `follow_chords=True` on `PatternClip`/`Track` to automatically re-voice/quantize notes to the active chord.
- [x] **Integrate `Playlist` into `Session` & `Track`:**
  - `Track` can hold an `Instrument` (rendered from its `PatternClip`s), an `AudioClip` lane (multi-clip placement with fades/pan/gain), or a pre-rendered `AudioBuffer` (v2 backward compatible).
  - Always emits 1 `Stem` per `Track`.

### 1C. Read-Only Session Introspection & Small Presets

- [x] **Expand `session.inspect()` (`core/session.py`):** Return a structured, read-only summary (dict/pretty text) of `Timeline`, `Meter Map`, `Tuning System`, `Track`s, `Playlist` clips/`Section`s/`ChordLane`, `Bus`/`Aux Bus` DAG, active `FXChain` stages, and `SidechainRoute`s—zero round-trip deserializer or patch engine to maintain.
- [x] **Extend `core/presets.py`:** Support small, reusable single-component `Preset`s for `SFZInstrument`, `SoundFont`, and `Pattern` in addition to `Synth`/`DrumKit`/`SampleInstrument`/`WavetableSynth`/`FXChain`.

**Acceptance Criteria:**

- Multi-clip `AudioClip` track replaces manual NumPy `place()` canvases with click-free declick fades.
- `ChordLane` + `follow_chords=True` deterministically re-pitches a single `Pattern` across a 4-chord progression.
- `session.inspect()` accurately reports all tracks, clips, sections, buses, and routing in a structured read-only summary.
- `uv run pytest tests/test_playlist.py && uv run ruff check src tests` passes.

---

## Phase 2 — Universal Modulation, Cycle-Checked `Bus` DAG & Missing Studio DSP

Unlocks FL-Studio/studio-console freedom for parameter automation, arbitrary bus routing, and clean-room studio mixing processors.

### 2A. Universal `AutomationLane` & `Modulator` Engine

- [x] **Implement `Modulator` primitives (`core/modulation.py`):** `LFO` (sine/tri/saw/square/S&H, tempo-synced or Hz, phase, depth, bipolar/unipolar), `EnvelopeFollower` (sidechain-capable audio-to-control), `ADSRModulator`, `StepModulator`, and `MacroKnob` (1-to-many scaled parameter routing).
- [x] **Universal parameter targeting:** Allow `AutomationLane` and `Modulator` to target:
  - Any `Track`/`Bus` parameter (`gain_db`, `pan`, `width`, **send levels** `send:<aux_name>`).
  - Any `FXChain` stage parameter (e.g., delay feedback, reverb wet, distortion drive, bitcrush bits, EQ cutoff/gain, filter Q) via block-processed/overlap-add or Faust audio-rate modulation.
  - Any Faust `Synth` `hslider` parameter (see Phase 4A).

### 2B. Cycle-Checked `Bus` DAG & Parallel FX

- [x] **Arbitrary `Bus`-to-`Bus` DAG routing (`core/session.py`):** Allow `Bus(output_bus=...)` with topological sort and cycle detection (`ValueError` on cycle).
- [x] **Pre-fader, post-fader, and level-0 sidechain-only sends:** Extend `Track.sends` / `Bus.sends` with `SendRoute(target, gain_db, pre_fader=False, sidechain_only=False)`.
- [x] **Per-slot FX controls & `ParallelFX` container (`fx/chain.py`):**
  - Every `FXChain` stage supports `enabled: bool = True` and `mix: float = 1.0` (wet/dry blend).
  - `FXChain.parallel(chains: list[FXChain], weights=...)` ("Patcher-lite") for parallel compression, split-band processing, or multi-FX layering.
- [x] **Save optional `bus_stems` in `Session.render(..., save_bus_stems=False)`:** Allow inspecting submix and aux returns on disk during closed-loop mixing.

### 2C. Clean-Room Studio DSP Roles (Inspired by `LYNX-SHARE`, Zero AGPL Code)

- [x] **Console Strip (`fx/studio_chains.py` / `fx/console.py`):** Clean-room SSL/Harrison-style strip (HPF/LPF, 4-band musical parametric EQ, VCA bus/channel comp, subtle transformer warmth).
- [x] **Optical Leveler (`fx/dynamics.py`):** Clean-room LA-2A-style program-dependent opto compressor (smooth two-stage release, gentle harmonics).
- [x] **Multiband Saturator (`fx/saturation.py`):** 4-band crossover (`Linkwitz-Riley`) tube/tape/transistor/fuzz saturation with 2×–4× `soxr` oversampling to prevent aliasing.
- [x] **Sidechain-Keyed Dynamic EQ (`fx/effects.py`):** Upgrade `dynamic_eq` to accept an optional external `trigger: AudioBuffer` (e.g., vocal carving 2.5 kHz out of guitars/synths, kick carving 60 Hz out of bass).
- [x] **Shimmer / Supermassive Reverb & True-Stereo OpenAIR IRs (`fx/reverb.py`):** Add Faust-backed shimmer/supermassive preset leveraging MIT-licensed `re.valhallaSupermassive` / pitch-shifted feedback network in `stdfaust.lib`, and upgrade `convolve_reverb` from dual-mono (`L*IR_L`, `R*IR_R`) to 4-channel true-stereo (`LL/LR/RL/RR`) with curated on-demand CC0/CC-BY OpenAIR measured spaces.
- [x] **Upgrade `transient_shaper`:** Verify level-independent differential-envelope behavior across `-36 dBFS` to `-3 dBFS` input levels and expose directly on `FXChain.transient_shaper(...)`.

**Acceptance Criteria:**

- Cycle detection test rejects `bus_a -> bus_b -> bus_a` with a clear `ValueError`; valid 3-tier DAG (`kick -> drums -> all_music -> master`) renders cleanly.
- `FXChain` per-slot `mix=0.0` or `enabled=False` nulls identically against dry input.
- External-keyed `dynamic_eq` attenuates the target band only when the sidechain trigger has energy in that band.
- `uv run pytest tests/test_modulation_dag_dsp.py && uv run ruff check src tests` passes.

---

## Phase 3 — Built-in `Audio Analyzer` & Automated `fxparity`-Style Regression Gates

Provides first-class programmatic metering for agents and automated DSP quality verification in CI.

- [x] **Implement `AudioAnalyzer` / `analyze_audio(buf)` (`core/analysis.py`):** Deterministic report dataclass returning:
  - Integrated LUFS, Short-term LUFS (max/min/curve), Momentary LUFS max, Loudness Range (LRA, EBU R128).
  - Sample peak (dBFS), 4× `soxr` True Peak (dBTP), RMS (dBFS), Crest Factor (dB).
  - Stereo metrics: L/R phase correlation (`-1.0..+1.0`), M/S side-to-mid ratio (dB), sub-bass (`<120 Hz`) stereo width check.
  - Spectral metrics: 6-band energy distribution (`sub`, `bass`, `low_mid`, `mid`, `upper_mid/presence`, `air`), spectral centroid, spectral tilt (dB/octave), ear-fatigue `2.5–4.0 kHz` harshness index.
  - Artifact detectors: DC offset, NaN/Inf check, click/discontinuity detector (max sample-to-sample jump), silence/tail-length detector.
- [x] **Integrate into `Session.render()` & `vibewhl analyze <wav>` CLI:** Emit optional `report.json` alongside `mix.wav` and add CLI inspection command.
- [x] **Automated DSP & Regression Gates (`tests/test_dsp_gates.py`):**
  - `fxparity`-style black-box assertions: RT60/EDC decay verification on `convolution_reverb`, THD & anti-aliasing ceiling on oversampled saturation, click-free automation transitions (no step-jump clicks on `automated_filter`, `AutomationLane`, `AudioClip` fades), loudness/true-peak compliance across all 8 `MASTER_LOOKS`.

**Acceptance Criteria:**

- `analyze_audio(buf)` runs deterministically on any `AudioBuffer` in `< 200 ms` for a 10 s clip.
- `tests/test_dsp_gates.py` catches injected clicks, DC offsets, true-peak breaches, and aliased distortion.
- `uv run pytest tests/test_analysis.py tests/test_dsp_gates.py && uv run ruff check src tests` passes.

---

## Phase 4 — Expressive Instruments & Synthesis Upgrades (Pillar B)

Brings all `vibewhl` instrument engines up to expressive, studio-grade parity without external VSTs.

### 4A. Upgrade `Synth` (Faust DSP Engine)

- [x] **Support `CCEvent`, `PitchBendEvent`, and per-note `slide`/`fine_pitch_cents` in `Synth.render()`:** Map MIDI CC, pitch bend, and slide notes into DawDreamer's Faust processor (and/or per-note pitch curves).
- [x] **Audio-rate Faust Parameter Automation:** Accept `param_automation: dict[str, AutomationLane | Modulator]` in `Synth.render()` and wire directly to DawDreamer's `set_automation(param_name, curve)`.
- [x] **Tuning System support:** Pass optional `TuningSystem` to `Synth.render()` so polyphonic Faust synths play microtonal/non-12-TET pitches accurately (converting note pitch + fine_pitch via `tuning.note_to_hz(...)`).
- [x] **Anti-Aliasing & Safe Oversampling:** Upgrade harsh oscillators where needed (e.g., `os.squareN(4)`, float32 `aa.tanh1`) and add optional Python-side 2×/4× oversampling (`RenderEngine(48000 * k, ...)` + `soxr` downsample) for heavy FM/acid/distortion patches. **Never** pass `-double` in DawDreamer `compile_flags` (ABI mismatch with DawDreamer's `float32` buffers produces `NaN`).

### 4B. New Faust Physical-Model, Modal & Formant World Instruments (`instruments/faust_world.py`)

- [x] **Plucked Strings (`pm.*` waveguide / Karplus-Strong):** Oud, Sitar (with jawari buzz/sympathetic drone), Koto/Guzheng (with pitch-bend expression), Harp/Acoustic Guitar.
- [x] **Bowed Strings:** Erhu / Violin / Cello bowed waveguide with expressive bow pressure & vibrato (CC1/CC11).
- [x] **Blown Winds:** Shakuhachi / Bansuri / Ney / Flute physical breath+tube model with breath-noise chiff and pitch bend.
- [x] **Modal Percussion & Mallet Engines:** Gamelan metallophone/gong (inharmonic modal ratios), Tabla/Mridangam (pitched membrane modes), Taiko/Frame Drum/Djembe, Santoor/Yangqin.
- [x] **Expressive Vocal Formant / Choir Engine:** Morphable vowel formant bank (`a/e/i/o/u` automatable via `vowel` parameter/CC1).

### 4C. Upgrade `DrumKit`, `SFZInstrument`, and `WavetableSynth`

- [x] **`DrumKit` upgrades (`instruments/drum_kit.py`):**
  - Choke/cut groups (`choke_groups={42: [46], 44: [46]}` so closed/pedal hat cleanly chokes open hat with click-free micro-fade).
  - Per-pad `gain_db`, `pan`, `tune_semitones`, optional per-pad `FXChain`, and multi-velocity layer/round-robin pad lists.
- [x] **`SFZInstrument` upgrades (`instruments/sfz.py`):**
  - `PitchBendEvent` support (smooth resampling / pitch-bend curve).
  - `cutoff` / `resonance` / `fil_type` filter opcodes + CC filter modulation.
  - `group` / `off_by` choke groups (essential for hi-hats & cymbals in `virtuosity-drums`).
  - `trigger=release` (key-off / piano damper release samples) with opt-in flag.
  - Velocity crossfade & randomization opcodes (`xfin_lovel`/`xfout_lovel`, `amp_velcurve_N`, `lorand`/`hirand`, `amp_random`).
  - `TuningSystem` support for microtonal SFZ playback.
- [x] **`WavetableSynth` upgrades (`instruments/wavetable.py`):**
  - Filter ADSR envelope + resonant filter (`cutoff_hz`, `resonance`, `env_amount`).
  - LFO / `AutomationLane` modulation of `morph` and `cutoff_hz`.
  - User-supplied custom wavetable loading from 1D `np.ndarray` or single-cycle `.wav`/`.flac` (using bundled `data/samples/waveforms/` and `data/samples/shapes/`).

**Acceptance Criteria:**

- `Synth("acid_303").render(..., param_automation={"cutoff": lane})` measurably sweeps spectral centroid across time.
- `DrumKit` closed-hat hit immediately chokes a ringing open-hat tail without clicks.
- `SFZInstrument` honors `PitchBendEvent` and `off_by` choke groups on `virtuosity-drums`.
- Every new Faust world instrument compiles cleanly via `libfaust` JIT and renders non-silent, finite, ear-safe audio.
- `uv run pytest tests/test_instruments.py tests/test_world_synths.py && uv run ruff check src tests` passes.

---

## Phase 5 — Three-Pillar World-Music Primitives & Regional Banks (Pillars A & C)

Enables authentic global music composition across Western, Electronic, Folk, and non-Western traditions via composable primitives rather than rigid templates ([ADR 0009](docs/adr/0009-world-music-primitives-and-dawproject-interchange.md)).

### 5A. Pillar A — `Tuning System`, `Meter Map` & World Rhythm/Groove Primitives

- [x] **Implement `TuningSystem` (`theory/tuning.py`):**
  - Standard `12-TET` (default), `just_intonation`, `pythagorean`, `meantone`, `24-TET` (quarter-tone Arabic maqam), `22-shruti` (Indian raga), `pelog` (5/7-tone), `slendro`, and custom cents/ratio tables.
  - **Scala `.scl` & `.kbm` parser:** `TuningSystem.from_scl(path_or_text)` so any world tuning scale works out of the box.
  - Integrate `TuningSystem` into `Key`, `Synth`, `SFZInstrument`, and `WavetableSynth`.
- [x] **Implement `MeterMap` (`core/timeline.py` / `theory/meter.py`):**
  - Piecewise time-signature changes on `Timeline` (`[(bar, numerator, denominator, accent_grouping), ...]`), supporting `3/4`, `4/4`, `5/4` (`3+2`/`2+3`), `6/8`, `7/8` (`2+2+3`/`3+2+2`), `9/8` (Aksak `2+2+2+3`), `11/16`, `12/8`, and polymetric overlays.
  - `Timeline.bar_beat_to_samples(...)` and `apply_groove(...)` honor `MeterMap` accents.
- [x] **Expand `theory/harmony.py` & `theory/groove.py`:**
  - World scales/modes: Arabic Maqamat (`hijaz`, `bayati`, `rast`, `saba`, `nahawand`, `kurd`), Hindustani/Carnatic Thaats (`bhairav`, `kalyan`, `kafi`, `asavari`, `todi`, `purvi`, `marwa`, `bhairavi`), East Asian pentatonics (`insen`, `iwato`, `gong`, `shang`, `jiao`, `zhi`, `yu`), Balkan/Klezmer (`freygish`, `ukrainian_dorian`), Bebop/Altered/Diminished.
  - World rhythmic/groove frameworks: Son/Rumba Clave (`3-2`, `2-3`), Bossa Nova, Tresillo, West African `12/8` Bell (`Agogo`/Standard Pattern), Indian Talas (`Teental 16`, `Jhaptal 10`, `Rupak 7`, `Adi 8`), Balkan Aksak (`7/8`, `9/8`, `11/8`), Reggae/Dub one-drop, Polyrhythm/Tuplet builders (`3:2`, `4:3`, `5:4`).

### 5B. Pillar C — Curated On-Demand Regional `SFZ Bank`s & Genre Coverage Matrix

- [ ] **Curate permissive (CC0/CC-BY/MIT) regional `SFZ Bank`s in `assets.py`:** Research, pin commit hashes/SHA-256, and register on-demand banks covering East Asian, South Asian, Middle Eastern, Latin/Afro-Cuban percussion, Celtic/Folk, and Choir/Brass gaps (strictly on-demand—never auto-downloaded).
- [ ] **Expand `genres.py` coverage matrix:** Cover all 13 global families via composable palettes (linking `TuningSystem`, `MeterMap` defaults, `GrooveTemplate`, `SFZ Bank`s, Faust synths, reverb/mastering targets):
  1. Western Classical / Orchestral / Film / Game
  2. Electronic / EDM / House / Techno / DnB / Hardcore / Rave / Synthwave
  3. Hip-Hop / Trap / Boom-Bap / Drill / Modern R&B
  4. Rock / Metal / Indie / Pop-Punk / J-Rock
  5. Jazz / Funk / Soul / Neo-Soul / City Pop / Lo-Fi
  6. East Asian (Chinese / Japanese / Korean traditional & modern fusion)
  7. South Asian (Hindustani / Carnatic / Bhangra / Bollywood)
  8. Middle Eastern / North African (Maqam / Oud / Darbuka / Rai)
  9. Latin / Caribbean (Salsa / Bossa Nova / Samba / Reggaeton / Reggae / Dub)
  10. Sub-Saharan African (Afrobeat / Highlife / Polyrhythmic percussion)
  11. Folk / Celtic / Acoustic / Country / Bluegrass
  12. Balkan / Klezmer / Eastern European (odd meters & Aksak grooves)
  13. Ambient / Experimental / Microtonal / Soundscape

**Acceptance Criteria:**

- `TuningSystem.from_scl(...)` parses valid Scala `.scl` files and drives microtonal frequency output in `Synth` and `SFZInstrument`.
- `MeterMap` handles mid-song `7/8 -> 4/4 -> 5/4` transitions with sample-exact beat alignment.
- `uv run pytest tests/test_world_music.py && uv run ruff check src tests` passes.

---

## Phase 6 — Open DAW Interchange (Full MIDI + `.dawproject` XML)

Enables structured interchange with open DAWs (LYNX-SHARE, Bitwig Studio, Studio One) without proprietary binary reverse-engineering ([ADR 0009](docs/adr/0009-world-music-primitives-and-dawproject-interchange.md)); features outside a target DAW's `.dawproject` importer (such as per-note expressions/slide in LYNX-SHARE) are lossy on round-trip.

- [ ] **Upgrade `core/midi_io.py` (Full Type-1 MIDI I/O):**
  - Preserve `CCEvent`s, `PitchBendEvent`s, `MeterMap` (`time_signature` meta events), and tempo maps on both `import_midi` and `export_midi`:
    - `import_midi` preserves MIDI's stepwise `set_tempo` changes as zero-length step pairs `[(b, prev_bpm), (b, new_bpm)]` in `Timeline.tempo_points` so `Timeline.beats_to_seconds()` holds each tempo flat until the next `set_tempo` event.
    - `export_midi` preserves stepwise jumps and approximates linearly interpolated `Timeline.tempo_points` ramps as discrete MIDI `set_tempo` events sampled at `tempo_step_beats` (default `0.25` beats) plus ramp endpoints.
- [ ] **Implement `.dawproject` XML Import/Export (`core/dawproject.py`):**
  - Export `Session` (Tracks, Buses, Auxes, Timeline/Tempo/Meter, PatternClips/Notes/CCs, AudioClips embedded in zip, Volume/Pan AutomationLanes, basic EQ/Comp/Reverb device metadata) into a valid `.dawproject` archive (`project.xml` + `metadata.xml` + `audio/`).
  - Import `.dawproject` archives into a `vibewhl.Session` (mapping tracks, notes, audio clips, tempo/meter, and mixer gain/pan/automation).
- [ ] **CLI integration:** `vibewhl export-dawproject` / `vibewhl import-dawproject` (or via Python API `Session.export_dawproject(path)` / `Session.from_dawproject(path)`).

**Acceptance Criteria:**

- MIDI round-trip test preserves notes, CC64/CC11, pitch bends, tempo ramps, and `7/8` time signature changes.
- `.dawproject` export produces schema-valid XML zip archive; `Session.from_dawproject(session.export_dawproject(tmp))` preserves tracks, clips, tempo, and automation.
- `uv run pytest tests/test_interchange.py && uv run ruff check src tests` passes.

---

## Architecture Ratchet Follow-Ups

Tracked temporary baseline exceptions enforced by `pyproject.toml` (`[tool.importlinter]`) and `tests/test_architecture_contracts.py`:

- [ ] **Reconcile ADR 0002 (`docs/adr/0002-vendored-meltysynth-over-pypi-sf2.md`) with `pyproject.toml` SF2 dependencies:** Either move `pyfluidsynth>=1.4.0` out of unconditional `[project.dependencies]` into an optional extra and align/retire the documented `fast-sf2` (`pyTinySoundFont>=0.0.1`) extra in `SPEC.md` and ADR 0002, or supersede ADR 0002 with a new ADR reflecting the current `pyfluidsynth` optional runtime accelerator design.
- [ ] **Burn down baselined upward imports from `vibewhl.core` and the 3 existing import cycles:** Progressively remove entries from `[tool.importlinter.contracts]` `ignored_imports` in `pyproject.toml` and `tests/test_architecture_contracts.py` as `core/catalog.py`, `core/registry.py`, `core/presets.py`, `core/session.py`, `core/dawproject.py`, `core/workflow.py`, and `core/export.py` are decoupled from higher layers.

---

## Explicit Non-Goals (Intentionally Excluded from `vibewhl`)

Informed by our audit of `research/LYNX-SHARE/`, the following are **explicitly out of scope** for `vibewhl`:

- **No AGPL-3.0 Code Copying:** `LYNX-SHARE` is AGPL-3.0; all `vibewhl` DSP, data models, and schemas are clean-room Python/NumPy/SciPy/Faust implementations.
- **No GUI / Desktop App / Windowing:** Zero JUCE, Direct2D, X11, `Xvfb`, or interactive editors.
- **No Real-Time Audio Engine / Hardware I/O:** Zero ASIO, CoreAudio, PipeWire, JACK, live audio recording/comping, or Ableton Link.
- **No Third-Party Binary Plugin Hosting:** Zero VST2/VST3, AU, CLAP, ARA2, or out-of-process plugin sandboxing, and no third-party VST parameter-substitution tables (`PluginSubstitutes`).
- **No Proprietary Binary Format Reverse-Engineering:** Zero `.flp`, `.als`, `.nki`, `.gig`, `.dwp` binary parsers or bit-exact FL Studio DLL clones (use standard MIDI + open `.dawproject` XML + `.sf2`/`.sfz` + `.scl` instead).
- **No Full-Session JSON Schema or Loopback TCP RPC Daemon:** Python scripts are the single source of truth for projects (avoiding double-schema/deserializer/patch maintenance); external DAW interchange uses open `.dawproject` XML + Full MIDI (Phase 6), and agents inspect state via read-only `session.inspect()` and `AudioAnalyzer` reports.
