# SPEC.md — `vibewhl` Autonomous Music Production Package

> Verified against primary-source research in [`reference/`](./reference/README.md). Domain vocabulary is defined in [`GLOSSARY.md`](./GLOSSARY.md), agent engineering rules in [`AGENTS.md`](./AGENTS.md), and key trade-offs in [`docs/adr/`](./docs/adr/).

## 1. Mission & Immutable Constraints

Build **`vibewhl`**, a self-contained, pure-Python headless Digital Audio Workstation (DAW) and procedural sound effects engine managed strictly via **`uv`**.

### Hard Architectural Rules
1. **Pure `uv` Packaging Only:** Initialize and manage everything with `uv` (`pyproject.toml` + `uv.lock`). Zero Docker, zero system package managers (`apt`/`brew`), and zero manual post-install steps. All commands run via `uv run ...`.
2. **Zero External VST3 / GUI Binaries:** Do NOT use `.vst3`, `.au`, `.dll`, X11, or `Xvfb`. Rely strictly on pure PyPI wheels and vendored pure-Python MIT modules:
   - **`pedalboard`** (Spotify's native C++ studio FX: parametric EQ via `PeakFilter`/`LowShelfFilter`/`HighShelfFilter`, filters, `Compressor`, `BrickwallLimiter`, `Reverb`, `Chorus`, `Distortion`, `Delay`, `PitchShift`, `Gain`).
   - **`dawdreamer`** (bundled `libfaust` DSP compiler for custom synths, SFX, de-esser, and DAG audio graph routing for sidechain compression).
   - **Vendored `py-meltysynth`** (`sinshu/py-meltysynth`, MIT — NOT on PyPI) as the default pure-Python SoundFont2 `.sf2` engine, with explicit opt-in `--extra fluidsynth` (`pyfluidsynth>=1.4.0`, `backend="fluidsynth"`) C-speed acceleration per ADR 0012.
3. **Zero Text-to-Audio Diffusion:** Never use text-to-audio diffusion APIs. Every sound must be deterministically synthesized via Faust DSP or SF2/SFZ/sample playback.
4. **Standardized Memory Buffer (`AudioBuffer`):** Every internal audio module MUST operate at **48,000 Hz**, **`float32`**, stereo NumPy arrays of shape **`(2, num_samples)`**. Resample (via `soxr`) and upmix mono buffers at module boundaries; transpose via explicit helpers when calling `(N, 2)` libraries (`soundfile`, `pyloudnorm`, `soxr`).
5. **LLVM Import Safety:** `vibewhl/__init__.py` MUST install `_DawdreamerLLVMImportGuard` (`_install_llvm_import_guard()`) at package import time so `dawdreamer` is automatically loaded before any `librosa`, `numba`, or `llvmlite` import to avoid LLVM symbol-clash `SIGSEGV` on Linux without eager startup cost.
6. **Render Output (`Render Bundle`):** Every `Session.render()` call outputs:
   - `mix.wav` (mastered stereo **Mix**)
   - `stems/*.wav` (isolated **Stems** per **Track**)

---

## 2. Verified Dependency Contract (`pyproject.toml`)

- Python: `>=3.11,<3.13` (pinned to `3.12` in `.python-version`).
- Core runtime (16): `numpy>=1.26.0`, `scipy>=1.12.0`, `soxr>=1.0.0`, `soundfile>=0.12.1`, `pydantic>=2.7.0`, `pyyaml>=6.0.1`, `pedalboard>=0.9.20`, `dawdreamer>=0.9.0`, `librosa>=0.11.0,<1.0`, `numba>=0.59.0`, `pyloudnorm>=0.2.0`, `typer>=0.12.0`, `httpx>=0.27.0`, `platformdirs>=4.2.0`, `mido>=1.3.3`, `mutagen>=1.47.0`.
- Optional extras:
  - `fluidsynth`: `pyfluidsynth>=1.4.0` (explicit opt-in host FluidSynth acceleration; ADR 0012)
- Dev group (7): `import-linter>=2.0`, `mypy>=1.15.0`, `pre-commit>=4.0.0`, `pytest>=8.0.0`, `pytest-xdist>=3.6.0`, `ruff>=0.8.0`, `twine>=6.0.0`.
- Licensing note: `dawdreamer` and `pedalboard` are GPLv3; vendored `py-meltysynth` is MIT.

---

## 3. Repository Layout & Layer Dependency Rules

```text
vibewhl/
├── AGENTS.md
├── GLOSSARY.md
├── SPEC.md
├── docs/adr/                       # Architecture Decision Records (incl. ADR 0010 layered DAG)
├── reference/                      # Primary-source online research library
├── .agents/
│   ├── rules/vibewhl-dev.md
│   └── skills/vibe-producer/SKILL.md
├── pyproject.toml
├── src/vibewhl/
│   ├── __init__.py                 # Installs `_DawdreamerLLVMImportGuard`; exports Session, Synth, SoundFont, SFX, FXChain, Playlist, Pattern, Section, audio_to_midi, extract_groove_from_audio
│   ├── __main__.py                 # `python -m vibewhl` CLI entrypoint
│   ├── cli.py                      # `vibewhl doctor`, `vibewhl init`, `vibewhl render`, `vibewhl render-queue`, `vibewhl collect`, `vibewhl relink`, `vibewhl preview`, `vibewhl fetch-assets`, `vibewhl banks`, `vibewhl genres`, `vibewhl fetch-genre`, `vibewhl sounds`, `vibewhl catalog`, `vibewhl analyze`, `vibewhl separate-stems`, `vibewhl replace-drums`, `vibewhl export-dawproject`, `vibewhl import-dawproject`
│   ├── cli_common.py               # Acyclic shared Typer option aliases (`JsonOutOption`, `CompactOption`, `ForceOutputOption`, `ForceScaffoldOption`, `ScaffoldOption`) and CLI import/session helpers
│   ├── cli_preview.py              # CLI preview rendering helpers for `vibewhl preview`
│   ├── cli_interchange.py          # Dedicated CLI interchange, conversion, mastering, transcription, and RPP commands
│   ├── cli_templates.py            # Offline starter `Session` templates for `vibewhl init`
│   ├── analysis.py                 # Deprecated v0.3.x compatibility shim -> `vibewhl.core` (ADR 0011)
│   ├── genres.py                   # Deprecated v0.3.x compatibility shim -> `vibewhl.instruments` / `vibewhl.core` / `vibewhl.fx` / `vibewhl.theory` (ADR 0011)
│   ├── foley.py                    # Deprecated v0.3.x compatibility shim -> `vibewhl.instruments` (ADR 0011)
│   ├── assets.py                   # 4-step `get_assets_dir()` (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing `./soundbanks/` -> `platformdirs`, never `~/.cache/`) + 21 starter SFZ, 4 SF2, 69 SFZ banks
│   ├── theory/                     # Layer 0: pure music theory, meter, tuning, groove, and note events (never imports `core`)
│   │   ├── events.py               # Canonical `NoteEvent` & `NoteExpression` leaf primitives
│   │   ├── meter.py                # Canonical `MeterMap`, `MeterChange`, `PolymeterOverlay`
│   │   ├── harmony.py              # Pitch parsing, scales, chords, Roman numerals, voice leading
│   │   ├── groove.py               # Groove templates, humanization, strumming, arpeggiation, rhythm patterns
│   │   ├── tuning.py               # 12-TET, Scala `.scl`/`.kbm`, maqam, raga, pelog/slendro tuning systems
│   │   ├── _errors.py              # Leaf typed `VibewhlError` hierarchy root shared across layers
│   │   └── _suggestions.py         # Leaf fuzzy-match error suggestion formatter
│   ├── core/                       # Layer 1: audio buffer, timeline, patterns, playlist, streaming I/O, freeze, warp, score I/O, transcription, analysis, export
│   │   ├── buffer.py               # AudioBuffer validating (2, N) float32 @ 48000 Hz + resampling/channel helpers
│   │   ├── multichannel.py         # `MultichannelBuffer` N-channel Ambisonic/surround container (`ChannelLayout`, `resolve_channel_layout`, 5.1/7.1/7.1.4/FOA/HOA)
│   │   ├── alignment.py            # Phase-coherent multi-mic time alignment & vocal double/harmony timing alignment (`AlignmentReport`, `align_clip_to_guide`, `align_audio_warp_markers`, `align_audio_pitch_map`)
│   │   ├── _null_test.py           # Pure-core audio null-test (`null_test`, `NullTestReport`) & Layer 1 GCC-PHAT alignment (`gcc_phat_align`)
│   │   ├── plotting.py             # Zero-dependency PNG/SVG audio plotting (`render_spectrogram_png`, `render_waveform_png`, `render_waveform_svg`, `render_loudness_svg`, `render_spectrum_svg`)
│   │   ├── ir_capture.py           # Farina log-sine-sweep IR capture & deconvolution (`generate_log_sine_sweep`, `deconvolve_sine_sweep`)
│   │   ├── dsp.py                  # Shared leaf DSP/metering helpers (RBJ time-varying biquads, true-peak dBTP, LUFS, time-stretch)
│   │   ├── params.py               # Shared leaf parameter metadata (`Param`, `ParameterSpec`)
│   │   ├── timeline.py             # BPM, bars/beats <-> exact sample index conversion, `Timeline`, `CCEvent`, `PitchBendEvent`
│   │   ├── automation.py           # Breakpoint `AutomationLane`, `AutomationPoint`, volume/pan/width curves
│   │   ├── aquanode_modular.py     # `AquanodeModularPatch` audio/CV/MIDI graph engine (feedback + mutate/breed) & 11 CV/LFO/EG blocks (`SkewLFO`, `DrawLFO`, `RandomSweep`, `DXEnvelope`, `DXPitchEG`, `AnalogEG`, `CurveCV`, `SlewLimiter`, `PitchQuantizer`, `SampleAndHold`, `StateMorph`)
│   │   ├── downspout_midi.py       # 30 MIT-licensed Downspout generative MIDI, modulation, retuning, SMF scribe & polyphonic audio-to-MIDI processors (`ArpgenMidi`, `BassgenMidi`, `CadenceMidi`, `ConductorMidi`, `CounterpointerMidi`, `DriftMidi`, `DrumgenMidi`, `GhostMidi`, `HarmonicAtlasMidi`, `LifeformMidi`, `MarkovMidi`, `MelevolveMidi`, `MelgenMidi`, `MnemosyneMidi`, `OracleMidi`, `PadseqMidi`, `PolymeterMidi`, `SproutMidi`, `WormsMidi`, `XoxoloMidi`, `GaterMidi`, `GremlinDriverMidi`, `GroundMidi`, `LumaMidi`, `MMixMidi`, `MidiScribe`, `MixgenMidi`, `PolyscribeAudioToMidi`, `RetuneMidi`, `SidecarMidi`)
│   │   ├── swtd_control.py         # 2 SWTD Audio (MPL-2.0) sequencer & Eurorack CV engines (`T0x1cSequencer`, `V0ltControl`, `V0ltJackConfig`)
│   │   ├── modulation.py           # `LFO`, `ADSRModulator`, `EnvelopeFollower`, `StepModulator`, `MacroKnob`, `ModulationGraph`
│   │   ├── midi_fx.py              # `MidiFXChain` non-destructive MIDI FX processing
│   │   ├── midi_fx_rack.py         # `MidiFXRack`, `MidiFXRackChain`, `MidiMacroMapping`, MPE expression & session players
│   │   ├── session_players.py      # Arrangement-aware `SessionPlayer` accompaniment generators (`ArrangementContext`, `SectionProfile`, `BassPlayer`, `KeyboardPlayer`, `GuitarPlayer`, `DrummerPlayer`)
│   │   ├── metronome.py            # Tempo/meter-aware click track & count-in synthesizer (`render_click_track`, `prepend_count_in`)
│   │   ├── pitch_map.py            # Non-destructive note-level audio pitch/timing/formant map (`AudioPitchMap`, `PitchNote`)
│   │   ├── scene_matrix.py         # Clip-matrix arrangement compiler (`SceneMatrix`, `Scene`, `ClipSlot`, `FollowAction`, `CompiledSceneMatrix`)
│   │   ├── articulation.py         # Pure-Python keyswitch/CC articulation mapping (`ArticulationMap`, `ArticulationRule`, `ArticulationMap.from_sfz`)
│   │   ├── midi_io.py              # Standard MIDI File (SMF) Type-1 import/export preserving CC, pitch bend, tempo/meter
│   │   ├── pattern.py              # Reusable `Pattern` note/CC/pitch-bend containers and pure value transforms
│   │   ├── playlist.py             # Hybrid `Playlist`, `PatternClip`/`AudioClip`/`AutomationClip` (per-clip FX & gain/pan envelopes), `Section` lane, and `ChordLane`
│   │   ├── comping.py              # Non-destructive comping (`TakeLane`, `CompRegion`, `strip_silence`, `split_on_transients`)
│   │   ├── presets.py              # Pure Pydantic preset schemas (`Preset`, `FXStageSpec`, `NoteSpec`, `CCSpec`, `PitchBendSpec`)
│   │   ├── analysis.py             # Deterministic `AudioAnalyzer` / `analyze_audio()` / `compare_reports()` metering for `vibewhl analyze`
│   │   ├── musical_analysis.py     # Native librosa musical analysis (`analyze_musical`, `detect_tempo`, `detect_key`, `detect_onsets`)
│   │   ├── stems.py                # Stem separation engine & pluggable backend registry (`separate_stems`, `register_stem_backend`)
│   │   ├── transcription.py        # Canonical `audio_to_midi()` (melody/drums/harmony) and `extract_groove_from_audio()`
│   │   ├── stream.py               # Constant-memory `AudioStreamReader` / `AudioStreamWriter` (`soxr.ResampleStream`, opt-in `allow_ffmpeg=False`)
│   │   ├── freeze.py               # Deterministic Track Freeze serialization primitives & content-addressed disk cache (`FREEZE_CACHE_VERSION = 7`)
│   │   ├── warp.py                 # Elastic audio `WarpMarker`, `apply_warp_markers`, `time_stretch_buffer`, `pitch_shift_buffer`
│   │   ├── score_io.py             # Pure-Python MusicXML, ABC, LilyPond & MuseScore import/export (`ScoreData`, `import_score`, `export_score`)
│   │   ├── timeline_interchange.py # Pure-Python timeline cue interchange (`TimelineCue`, CSV, CMX3600 EDL, FCPXML, SRT, WebVTT)
│   │   ├── pro_cue_sheet.py        # ASCAP/BMI RapidCue PRO music cue sheet model & exporter (`ProCueSheet`, `ProCueEntry`, `CueCredit`, `PRO_USAGE_CODES`, `build_pro_cue_sheet_from_session`)
│   │   ├── dialogue.py             # Synchronized multitrack ripple pause tightening (`tighten_multitrack_pauses`, `TightenPausesResult`, `PauseEdit`)
│   │   ├── video.py                # Opt-in FFmpeg video metadata probing, audio stream extraction & stream-copy muxing (`probe_video_metadata`, `extract_audio_from_video`, `mux_audio_into_video`)
│   │   ├── interchange.py          # Structured `InterchangeReport` & `InterchangeIssue` fidelity diagnostics
│   │   ├── export.py               # Unified multi-format `ExportConfig`, `ExportFormat`, `ExportMetadata`, `read_audio_metadata`, `export_adm_bwf`
│   │   ├── delivery.py             # Streaming/broadcast `DeliveryPreset` / `DELIVERY_PRESETS`, loudness penalty analysis, and lossy codec roundtrip preview (`roundtrip_lossy_codec`, `CodecRoundtripReport`)
│   │   ├── dither.py               # Deterministic TPDF & noise-shaped quantization dithering (`DitherMode`, `apply_dither`)
│   │   ├── playback.py             # Optional local OS CLI / `sounddevice` auditioning (`play_audio`) with headless fallback
│   │   ├── sms_synth.py            # Sinusoidal + Stochastic Spectral Modeling Synthesis (`SMSModel`, `analyze_sms`, `synthesize_sms`)
│   │   ├── reverse_engineer.py     # Reference timbre analysis & candidate processor chain estimation (`reverse_engineer_mix`)
│   │   ├── faust_util.py           # Shared Faust DSP compilation utilities
│   │   ├── routing_types.py        # Shared `SendRoute` & `_normalize_sends` leaf types
│   │   ├── errors.py               # Typed error hierarchy (`VibewhlError`, `SessionValidationError`, `MissingDependencyError`, `ParameterValidationError`) & finiteness guards
│   │   ├── validation.py           # `ValidationReport` & `ValidationIssue` schemas
│   │   ├── _hooks.py               # Typed `Protocol` dependency-inversion hook registries (`register_hook_bootstrapper`) for Layer 1
│   │   ├── _archive_security.py    # Shared ZIP/XML archive security helpers (symlink rejection, bomb limits, defused XML parsing)
│   │   ├── _asset_resolver.py      # Contextvars-scoped runtime asset path resolver, tracer, and non-fatal batch auditor (`vibewhl.assets.json` + `VIBEWHL_ASSET_DIRS`)
│   │   ├── _biquad.py              # Shared RBJ biquad coefficient & filter internals
│   │   ├── _chain_protocol.py      # Structural protocol for FX chain metadata
│   │   ├── _dag.py                 # Cycle-detecting topological sort for mixer/modulation DAGs
│   │   ├── _denormal.py            # Subnormal flush & anti-denormal safety helpers
│   │   ├── _hpss.py                # Shared 2x-decimated float32 HPSS & JIT 1D sliding median helpers
│   │   ├── _loudness.py            # Loudness measurement (`measure_integrated_lufs_array`, `measure_true_peak_dbtp`) & ITU-R BS.1770 helpers
│   │   ├── _m4a.py                 # Optional host ffmpeg M4A encoding/validation helpers (ADR 0012)
│   │   ├── _midi_helpers.py        # Shared MIDI FX leaf helpers (`bjorklund_pattern`, `clamp_pitch`, `clamp_velocity`, `resolve_key`, callable processor mixins)
│   │   ├── _modulator_registry.py  # Unified declarative registry & allowlisted serialization for all 29 built-in modulators
│   │   ├── _rack_primitives.py     # Shared macro-mapping and zone crossfade helpers for instrument & audio effect racks
│   │   ├── _suggestions.py         # Core fuzzy-match suggestion formatter
│   │   ├── _tagging.py             # Pure-Python `mutagen` container tag & cover-art adapter (WAV/FLAC/MP3/OGG/AIFF/M4A)
│   │   ├── _cue_sheet.py           # Pure-Python CD-DA sidecar `.cue` sheet formatter and writer
│   │   ├── _wav_chunks.py          # Pure-Python WAV RIFF `bext`/`cue `/`LIST adtl`/`smpl`/`iXML` chunk writer & reader
│   │   ├── _wildcards.py           # Sanitized export filename wildcard resolver (`$project`, `$track`, `$bus`, `$region`, `$variant`, etc.)
│   │   └── {session,dawproject,catalog,registry,workflow}.py  # Deprecated v0.3.x compatibility shims -> `vibewhl.assembly`
│   ├── instruments/                # Layer 2: playable synthesis and sample engines
│   │   ├── _vendor/meltysynth.py   # Vendored sinshu/py-meltysynth (MIT; excluded from boundary/lint checks)
│   │   ├── protocol.py             # `InstrumentProtocol`, `ExpressiveInstrumentMixin`, `ParameterSpec`
│   │   ├── rack.py                 # Multi-layer `InstrumentRack`, `RackLayer`, `MacroBinding`
│   │   ├── studio.py               # `StudioBundle` unified soundbank & starter-patch loader
│   │   ├── soundfont.py            # SF2 engine (vendored `py-meltysynth` default + opt-in `--extra fluidsynth` backend)
│   │   ├── sfz.py                  # Pure-Python multi-sample `.sfz` parser, serializer & renderer (`SFZInstrument`, `SFZRegion`, `write_sfz`)
│   │   ├── autosampler.py          # Pure-Python multi-velocity SFZ auto-sampler (`auto_sample`, `AutoSampleConfig`, `AutoSampleResult`)
│   │   ├── _multisample_codec.py   # Low-level Bitwig `.multisample` & DecentSampler `.dspreset` XML/ZIP codec
│   │   ├── multisample_io.py       # Pure-Python Bitwig `.multisample` & DecentSampler `.dspreset` I/O (`export_multisample`, `import_multisample`, `export_dspreset`, `import_dspreset`)
│   │   ├── sampler.py              # `SampleInstrument`, `MultiZoneSampler`, `BeatSlicer`, `time_stretch`, `reverse_buffer`
│   │   ├── sample_library.py       # Bundled sample & wavetable index (`load_sample`, `resolve_sample`, `list_samples`)
│   │   ├── drum_kit.py             # `DrumKit` + 35 procedural `DRUM_PRESETS`
│   │   ├── drum_synth.py           # Synthesized drum engine (`DrumSynth`, `DRUM_SYNTH_MODELS`)
│   │   ├── drumsynth.py            # Pure-Python `.ds` DrumSynth patch renderer (`render_drumsynth`)
│   │   ├── electric_piano.py       # Physical-modeling Faust electric piano (`ElectricPianoEngine`, `ELECTRIC_PIANO_PRESETS`)
│   │   ├── foley.py                # Procedural foley & transition generators (`FOLEY_PRESETS`, `render_foley`)
│   │   ├── genres.py               # 15 curated `GENRE_PALETTES` (canonical export via `vibewhl.instruments` / `vibewhl genres`)
│   │   ├── parameterized_synths.py # `SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`
│   │   ├── physical_synth.py       # Parameterized exciter + resonator physical-modeling Faust synthesizer (`PhysicalSynth`, `PHYSICAL_PRESETS`)
│   │   ├── spectral_synth.py       # Polyphonic additive / SMS spectral resynthesis instrument (`SpectralSynth`, `SPECTRAL_PRESETS`)
│   │   ├── granular.py             # `GranularSynth`
│   │   ├── modular_synth.py        # Playable modular synthesizer instrument (`ModularSynth`, `MODULAR_SYNTH_PRESETS`, `build_modular_starter_patch`) backed by `AquanodeModularPatch`
│   │   ├── wavetable.py            # Multi-frame bandlimited mipmap `WavetableSynth` (`.wt` loader, warp modes, unison, Osc 2, Sub, multi-mode filter, mod matrix)
│   │   ├── aquanode_presets.py     # Pure-Python preset & MIDI loaders for Aquanode packs (`.syx` DX7, `.vital` wavetable/synth, `.fxp` Alpha 3, `.mid` patterns)
│   │   ├── aquanode_synths.py      # 11 clean-room pure-Python/NumPy/SciPy Aquanode synths (`DX7Synth`, `AliasSynth`, `AlphaBetaSynth`, `CombWeaveSynth`, `DropletsSynth`, `FM12Synth`, `PhizmOscSynth`, `SampleFieldSynth`, `SoundscapeEcologySynth`, `TidebreezeSynth`, `TablaSynth`)
│   │   ├── aquanode_synths_ext.py  # 22 clean-room extended Aquanode VA/hybrid/additive/wavetable synths (`AM20Synth`, `AquaVibrioSynth`, `AquanovaSynth`, `AquatiqueSynth`, `AdditiveKeysSynth`, `PhizmoSynth`, `VitaSynth`, `VirtualK5Synth`, `ReflexSynth`, `SupersawSynth`, `GrowlSynth`, `DualVCOSynth`, `PhaseDistortSynth`, `FormantFMSynth`, `ChordWavetableSynth`, `AdditiveWavetableSynth`, `WavetableMorphSynth`, `WavefoldSynth`, `SyncOscSynth`, `WarpOscSynth`, `SoftPadSynth`, `SummerWindsSynth`)
│   │   ├── aquanode_physical.py    # 12 clean-room Aquanode physical modeling engines (`AcousticGuitarSynth`, `ElectricGuitarSynth`, `CelloSynth`, `StringsSectionSynth`, `ClarinetSynth`, `WindSynth`, `SitarSynth`, `BowedSynth`, `PluckHarpSynth`, `DrawbarOrganSynth`, `ElectricPianoSynth`, `PianoModelSynth`)
│   │   ├── aquanode_drums.py       # 15 clean-room Aquanode drum, sampler & resynthesis engines (`Acid303Synth`, `Drum808Synth`, `Drum909Synth`, `AquaDrumkitSynth`, `CoveGrooveSynth`, `DrumResynthesizerSynth`, `DrumMorpherSynth`, `GrainFreezeSynth`, `GranulateSynth`, `FrequencyDrawerSynth`, `SampleFoundrySynth`, `MultipartSamplerSynth`, `RawDataSynth`, `SlicerSynth`, `PhraseMakerSynth`)
│   │   ├── downspout_physical_drums.py # 14 MIT-licensed Downspout physical-modeling & percussion engines (`BoreSynth`, `BubblesSynth`, `CanticleSynth`, `ClatterSynth`, `DownspoutDrumkitSynth`, `FontanaSynth`, `MokaSynth`, `MonochordSynth`, `PlankSynth`, `QuartetSynth`, `SyrinxSynth`, `ThumperSynth`, `TopsSynth`, `WheelhouseSynth`)
│   │   ├── downspout_synths.py     # 14 MIT-licensed Downspout synth & sampler engines (`BasilicoSynth`, `CampioneSynth`, `FathomSynth`, `FloozySynth`, `GenieSynth`, `GremlinSynth`, `MagnetoSynth`, `MosaicSynth`, `PaddySynth`, `PrattSynth`, `SnatchSynth`, `StrataSynth`, `TrajectorySynth`, `TuneySynth`)
│   │   ├── swtd_physical.py        # 12 SWTD Audio (MPL-2.0/GPL-3.0) sample-free physical & acoustic instruments (`PequodSynth`, `HeisseLuftSynth`, `HeiligsBlechleSynth`, `HeilandzackSynth`, `FluegelschlagSynth`, `PustekuchenSynth`, `NachteuleSynth`, `GrainPianoSynth`, `SaitensprungSynth`, `WuestenwindSynth`, `TrauerklossSynth`, `SandmanSynth`)
│   │   ├── swtd_drums.py           # 14 SWTD Audio (MPL-2.0/GPL-3.0) drum machines (`DichtDrumSynth`, `HexerDrumSynth`, `MFFranzbrDrumSynth`, `CollapseDrumSynth`, `DrumfruitSynth`, `HexenkesselDrumSynth`, `HD0815DrumSynth`, `DampfDrumSynth`, `Pilsner23DrumSynth`, `T000RDrumSynth`, `HerzrasenDrumSynth`, `EndegelaendeDrumSynth`, `DauerwelleDrumSynth`, `SixMachinesDrumSynth`)
│   │   ├── swtd_synths_analog.py   # 17 SWTD Audio (MPL-2.0/GPL-3.0) analog/classic/bass/lead synths (`PapageiSynth`, `VorspielSynth`, `Ar5chSynth`, `HeulsuseSynth`, `GargoyleSynth`, `Ba55Synth`, `OberbuergermeisterSynth`, `DoppelkopfSynth`, `BrutkastenSynth`, `PonyhofSynth`, `Stablo9000Synth`, `DiggatoniSynth`, `SzpiegSynth`, `GelenkbusfahrerSynth`, `Fr4nkySynth`, `MatratzeSynth`, `Problem6Synth`)
│   │   ├── swtd_synths_poly.py     # 17 SWTD Audio (MPL-2.0) poly/hybrid/vintage/west-coast synths (`CruiseSynth`, `Solarium23ASynth`, `SaunaSynth`, `DrohneSynth`, `HolzwegSynth`, `UBootSynth`, `Suedpol1ASynth`, `ReevesSynth`, `F1veSynth`, `PipapoSynth`, `GalaSh1tSynth`, `HolymolySynth`, `TreegoneSynth`, `HydrateSynth`, `HartermistSynth`, `Konsequent37Synth`, `UlisDmnaSynth`)
│   │   ├── swtd_synths_digital.py  # 17 SWTD Audio (MPL-2.0/GPL-3.0) digital/FM/wavetable/experimental/FM-1 synths (`FikhStSynth`, `JdNeinSynth`, `Dr34mlessSynth`, `SchultzSynth`, `Problem10Synth`, `Problem12Synth`, `UnfassbarMSynth`, `SuperGemeinSynth`, `SuperlovaSynth`, `KirreSynth`, `Yr1998Synth`, `OaseSynth`, `MonsunSynth`, `OffworldSynth`, `StrangerSynth`, `InsertCoinSynth`, `ChordRunSynth`)
│   │   ├── faust_synths.py         # 86 Faust synths (`SYNTH_PRESETS`: `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`, etc.; browse via `vibewhl sounds` / `vibewhl catalog`)
│   │   ├── faust_world.py          # World physical-modeling & modal Faust presets (`WORLD_SYNTH_PRESETS`)
│   │   ├── faust_sfx.py            # 8 Faust SFX: riser, downlifter, sub_drop, impact, laser, wind, vinyl_crackle, shimmer
│   │   ├── _preset_helpers.py      # Shared preset-loading source resolution & sample-backed builder helpers (`resolve_file_backed_preset_source`, `build_sample_backed_instrument_from_preset`)
│   │   ├── _preset_validation.py   # Layer 2 preset source/path-gate validation (`_validate_preset_paths`, `_validate_preset_source`)
│   │   └── {_faust_stereo,_sample_index,_tuning,_voice_mod,_wavetable_bank}.py  # Internal stereo Faust, sample index, tuning, voice modulation, and multi-frame wavetable bank helpers
│   ├── fx/                         # Layer 2: studio effects, restoration, spatial, spectral, routing, mastering, and FX preset builders
│   │   ├── chain.py                # Chainable Pedalboard wrapper + Faust split-band de-esser (299 cataloged FX stages) across 280 `FX_STAGE_REGISTRY` stages
│   │   ├── _ecosystem_base.py      # Shared ecosystem FX parameter validation, stereo sanitization, wet/dry blend, and `_CallableFX` base mixin
│   │   ├── aquanode_reverb_delay.py # 15 clean-room Aquanode reverbs, delays & time-stretch FX (`AquatonReverb`, `BloomReverb`, `SmoothHall`, `ShimmerReverb`, `SpringerReverb`, `SpringTank`, `ADelaySR`, `DubEcho`, `TapeEcho`, `MultibandDelay`, `FreeDelay`, `BeatRepeat`, `BeatStretcher`, `AudioStretcher`, `ChorusVerb83`)
│   │   ├── aquanode_filters_eq.py  # 22 clean-room Aquanode filters, EQs, resonators & convolution FX (`BandpassModulator`, `AutoMorphEQ`, `FlowEQ`, `FullFilter`, `PlayableEQ`, `PitchControlEQ`, `PitchLockFilter`, `CenterComb`, `CombFilterStereo`, `EqualLoudness`, `FilterTableEQ`, `Graphic7EQ`, `ProgramEQ`, `ResonanceSuppressor`, `WarmLadder`, `AquaFilter`, `PanFilter`, `ResonateBank`, `ModalBody`, `CepstralIR`, `IRConvolve`, `IRForge`)
│   │   ├── aquanode_mod_dynamics.py # 32 clean-room Aquanode distortion, modulation, glitch, vocoder, dynamics, utility & pitch FX (`ClipPreserve`, `SplineFolder`, `NyquistFolder`, `ClipFold`, `SRReduce`, `NoiseExciter`, `LiquidChorus`, `AquaChorus`, `PhorestPhaser`, `StereoPhaser`, `Circulator`, `Ensemble`, `Rotary`, `TapeWobble`, `TapElectric`, `QuadratureStereo`, `TapeStop`, `Stutter`, `Reverser`, `TranceGate`, `VocodeBank`, `AlphaBetaFX`, `VitaFX`, `AnyFM`, `FETComp`, `OptoComp`, `ThreeBandComp`, `SidechainComp`, `PrecisionUtility`, `BandSplitter`, `SineRetuner`, `LivePitchFormant`)
│   │   ├── aquanode_spectral.py    # 14 Aquanode Spectral Suite STFT processors + `EcoSee` bioacoustic analyzer (`SpectralCompare`, `SpectralCompress`, `SpectralEdit`, `SpectralEnhance`, `SpectralFilter`, `SpectralGate`, `SpectralLatency`, `SpectralLock`, `SpectralMorph`, `CepstralMorph`, `SpectralSmoothe`, `SpectralResolve`, `SpectralStereoize`, `SpecDiff`, `EcoSee`)
│   │   ├── downspout_space_time.py # 17 MIT-licensed Downspout reverbs, delays, spatial, resonators & time FX (`AmboFX`, `BoxFX`, `ChoraleFX`, `FrescoFX`, `HeavyverbFX`, `LightverbFX`, `LoopdelayFX`, `OrbitFX`, `OrchidFX`, `ResonanceGardenFX`, `RiftFX`, `SpenseFX`, `SpindownFX`, `SplayFX`, `TrioFX`, `WhirligigFX`, `DamianoFX`)
│   │   ├── downspout_filters_spectral.py # 17 MIT-licensed Downspout filters, EQs, spectral, vocal & morph FX (`BassopsFX`, `BeardsFX`, `InfraFX`, `InterleaverFX`, `KeyframeFX`, `LadderFX`, `MouthFX`, `OctetFX`, `PrismFX`, `QuefrencyFX`, `QuneFX`, `SieveFX`, `SinevoxFX`, `TiltFX`, `VoxmodFX`, `ZmorphFX`, `SilkenFX`)
│   │   ├── downspout_dynamics_mix.py # 17 MIT-licensed Downspout distortion, dynamics, safety, mixers & analyzer (`ChipperFX`, `EnergiseFX`, `GateFX`, `GlueFX`, `GristFX`, `GuardianFX`, `HelterskelterFX`, `NamFX`, `PaunchladFX`, `PrimefoldFX`, `SkreamFX`, `SpliffFX`, `TreatmentFX`, `EMixFX`, `PMixFX`, `TMixFX`, `ScopeAnalyzer`, `ScopeResult`)
│   │   ├── swtd_fx_space_color.py  # 13 SWTD Audio (MPL-2.0) space, time, modulation & color FX (`KornkreisFX`, `SchallRaumFX`, `ReplikantFX`, `TimezoneFX`, `SchlafwagenFX`, `BandsalatFX`, `TiefgarageFX`, `BreitwandFX`, `DoppelgaengerFX`, `KarussellFX`, `SchluckaufFX`, `GlanzstueckFX`, `SchattenmannFX`)
│   │   ├── swtd_fx_dynamics_drive.py # 13 SWTD Audio (MPL-2.0) dynamics, drive, EQ, filter, utility & sidechain FX (`DreckschleuderFX`, `KlebstoffFX`, `BlutdruckFX`, `GewaltenteilungFX`, `FaustschlagFX`, `EndstationFX`, `HellseherFX`, `ZahnarztFX`, `FettnapfFX`, `WachhundFX`, `TuersteherFX`, `LuftpumpeFX`, `Pump3FX`)
│   │   ├── effect_rack.py          # `AudioEffectRack`, `EffectChain`, `MacroBinding` (parallel/selector chains with 8 macros & presets)
│   │   ├── spatial.py              # Spatial audio FX (`binaural_pan`, `binaural_orbit`, `spatial_room`)
│   │   ├── ambisonics.py           # 1st/3rd-order SN3D/ACN Ambisonics encoder, 3D rotator, binaural/speaker decoder & ADM BWF export
│   │   ├── control_room.py         # Control Room monitoring DSP (`SPEAKER_PROFILES`, `HeadphoneCalBand`, `apply_control_room_dsp`, `apply_binaural_crossfeed`)
│   │   ├── spectral_dynamics.py    # Dynamic spectral sidechain ducking (`spectral_sidechain_duck`) and adaptive vocal rider (`vocal_rider`)
│   │   ├── dialogue_automix.py     # Multitrack Dugan-style loudness-balanced dialogue automixer (`dialogue_automix`, `DialogueAutomixResult`)
│   │   ├── studio_reverb.py        # 7-algorithm `studio_reverb`, `spring_reverb`, `gated_reverb`, `STUDIO_REVERB_MODES`
│   │   ├── creative_media.py       # Creative/media FX stages (`tape_machine`, `vinyl_emulator`, `granular_delay`, `reverse_delay`, `bbd_delay`, `stompbox_drive`, `wah_wah`, `auto_wah`, `octaver`, `step_filter`)
│   │   ├── spectral.py             # STFT spectral FX (`spectral_freeze`, `spectral_blur`, `spectral_gate`, `spectral_resonator`, `ring_modulator`)
│   │   ├── _fir_core.py            # Shared FIR linear-phase filter design & overlap-add convolution helpers
│   │   ├── linear_eq.py            # Linear-phase FIR EQ & Match EQ (`linear_phase_eq`, `match_eq`, `extract_match_eq_profile`)
│   │   ├── parametric_eq.py        # Unified multi-band parametric EQ (`parametric_eq`, `ParametricEQBand`)
│   │   ├── routing.py              # DawDreamer DAG sidechain ducking, parallel saturation, dynamic vocal pocket
│   │   ├── master.py               # Iterative pyloudnorm LUFS (`±0.15 LU`) + BrickwallLimiter(true_peak=True) + 8x soxr VHQ dBTP verify + 10 `MASTER_LOOKS`
│   │   ├── restoration.py          # Spectral & time-domain audio restoration (`de_hum`, `de_click`, `de_plosive`, `spectral_denoise`, `de_reverb`)
│   │   ├── effects.py              # Time-varying & creative DSP effects (`multiband_compressor`, `dynamic_eq`, `tape_delay`, `trance_gate`, etc.)
│   │   ├── modular.py              # `MidSideFX`, `FrequencySplitFX`, `track_utility`, `mid_side_eq`, `multiband_imager`, `haas_delay`
│   │   ├── reverb.py               # True-stereo `convolve_reverb`, `generate_ir`, `shimmer_reverb`, `supermassive_reverb`, `ping_pong_delay`
│   │   ├── dynamics.py             # `optical_leveler` LA-2A-inspired dynamics processor
│   │   ├── saturation.py           # `multiband_saturator` harmonic saturation
│   │   ├── console.py              # `console_strip` channel-strip emulation
│   │   ├── amp_cab.py              # `guitar_amp`, `cabinet_ir`, `AMP_MODELS`, `CABINET_PRESETS`
│   │   ├── vocal_dsp.py            # `pitch_correct`, `formant_shift`, `vocoder`, `vocal_harmonizer`, `vocal_doubler`
│   │   ├── studio_chains.py        # `goal_knob`, `get_track_chain`, `TRACK_CHAIN_PRESETS`, `de_harsh_eq`, `ducked_dark_echo`, `transient_shaper`
│   │   ├── oversample.py           # Deprecated v0.3.x compatibility shim -> `vibewhl.core.dsp`
│   │   ├── presets.py              # Lossless `FXChain` <-> `Preset` serialization and allowlisted builders
│   │   ├── validation.py           # FX parameter & stage validation helpers
│   │   ├── racks.py                # Deprecated v0.3.x compatibility shim -> `vibewhl.fx.modular`
│   │   └── {_builders,_builders_core,_builders_creative,_builders_extra,_builders_phase3,_builders_phase3_b,_builders_phase4,_builders_studio,_builders_temporal,_chain_typing,_descriptors,_descriptor_specs_a,_descriptor_specs_b,_descriptor_specs_c,_descriptor_specs_d,_descriptor_specs_e,_dynamics,_gain_match,_master_dsp,_mod_fastpath,_pedalboard,_preset_hooks,_processing,_stage,_stage_meta,_stage_ops,_stage_validation,_studio_dsp,_studio_meta_a,_studio_meta_b,_studio_meta_c,_studio_registry,_studio_specs_a,_studio_specs_b}.py  # Internal FXChain stage descriptors, builders, preset hooks, and mastering DSP leaves
│   └── assembly/                   # Layer 3: multi-backend orchestration, discovery catalogs, registry, workflow, and `.dawproject` interchange
│       ├── session.py              # Session (`trim_db`/`fader_db`, `replace_track`, `remove_track`, `Session.validate()`, `Session.inspect()`, `Session.inspect_text()`, `list_targets()`), Track, Bus -> Render Bundle
│       ├── dawproject.py           # Pure-Python `.dawproject` v1.0 XML/ZIP import and export
│       ├── otio.py                 # Pure-Python OpenTimelineIO `.otio` Session interchange (`export_otio`, `import_otio`)
│       ├── rpp.py                  # Pure-Python bidirectional REAPER `.rpp` ASCII project import and export (`export_rpp`, `import_rpp`)
│       ├── catalog.py              # `instrument_catalog()` (191 instruments), `effect_catalog()` (299 FX stages), `midi_fx_catalog()` (59 entries: 58 stages + MidiFXRack), `modulator_catalog()` (29 modulators), `subsystem_catalog()`, `studio_catalog()`, `CatalogRegistry`
│       ├── spatial_scene.py        # 3D object-based `SpatialScene` / `SpatialSource` Ambisonic bed & binaural/surround/ADM renderer
│       ├── aquanode_palettes.py    # Curated Aquatic, Ambient, Dub & Colorbass studio palettes (`AQUANODE_PALETTES`, `AquanodePalette`, `get_aquanode_palette`, `list_aquanode_palettes`)
│       ├── registry.py             # `InstrumentRegistry` & `get_instrument_registry()`
│       ├── presets.py              # Multi-instrument `build_instrument_from_preset()` and preset assembly helpers
│       ├── workflow.py             # `create_studio_session()` 4-bus + 2-aux studio console template
│       ├── drum_replace.py         # Drum transient analysis, replacement, and session stem/drum helpers (`analyze_drum_transients`, `replace_drums`, `separate_session_stems`, `replace_session_drums`)
│       ├── asset_bundle.py         # Portable asset bundle collection (`collect_session_assets`) and SHA-256/filename relinking (`relink_session_assets`)
│       ├── render_queue.py         # Declarative YAML/JSON batch `RenderQueue`, `RenderJob`, and isolated worker execution
│       ├── batch_processor.py      # Multi-file batch audio processor (`batch_process_audio`, `BatchProcessReport`, `BatchProcessItemResult`, `expand_batch_inputs`, `format_batch_output_name`)
│       ├── track_template.py       # Reusable `TrackTemplate` capture/instantiation schema
│       ├── album.py                # Album mastering & montage sequencer (`AlbumMontage`, `AlbumTrack`, `AlbumMasterReport`, DDP 2.00 + CUE export)
│       ├── _catalog_cache.py       # Shared thread-safe catalog snapshot cache (`_CatalogSnapshotCache`), deep-clone, JSON fast-path, and tokenized entry matching helpers
│       ├── _catalog_choices.py     # Canonical enum choices and metadata tables for cataloged instruments and effects
│       ├── _dawproject_sidecar_v5.py  # DAWproject sidecar v5 serialization, restoration, drop reporting, and ADR 0025 field-coverage manifests
│       ├── _hooks.py               # Typed hook storage breaking `assembly.session` <-> `assembly.dawproject` cycle
│       ├── _parallel_render.py     # Unified parallel rendering engine (`RenderTask`, `render_tasks_parallel`, `resolve_render_workers`, BLAS guard, Faust main-thread serialization, spawn SF2 pool)
│       ├── _render_plan.py         # Pure-Python `RenderPlan` preflight planner & `MixVariant` descriptors
│       ├── _session_bounce.py      # In-place track bounce (`bounce_track`, `bounce_in_place`) and freeze-backed stems
│       ├── _session_folders.py     # Hierarchical `FolderTrack` management (`add_folder`, `remove_folder`, `assign_to_folder`, `get_folder_tree`) and phase-locked multitrack warp quantization
│       ├── _session_monitor.py     # Control Room monitoring (`ControlRoomConfig`, `set_control_room`, `set_reference`, `ReferenceABResult`)
│       ├── _session_spatial.py     # Opt-in spatial Session mixin (`set_track_spatial`, `get_track_spatial`, `build_spatial_scene`, `render_spatial`, `export_adm_bwf`)
│       ├── _session_multiout.py    # Per-pad DrumKit and per-layer InstrumentRack multi-out routing (`render_live_multiout_stems`, `route_live_multiout_stems`, `validate_multiout_tracks`)
│       ├── _session_scene.py       # Scene matrix session application & track articulation post-processing (`apply_scene_matrix_to_session`, `apply_track_midi_post`)
│       └── _session_{buses,export,freeze,freeze_fingerprint,freeze_sidechain,groove,inspect,inspect_text,inspect_views,mix_graph,mix_helpers,mix_waves,mod_routes,models,modulation,pdc,preflight,preview,preview_window,render,render_export,render_matrix,render_matrix_io,ripple,routing,sections,snapshots,strips,targets,tracks,typing,validation,validation_helpers,variants}.py  # Modular Session mixin decomposition (34 additional internal modules; dual-pan `PanMode`, `VCAGroup`, `MixLinkGroup`, `MixSnapshot`, `MixVariant`, forward PDC, groove pool `add_groove`, pre-flight mix check `preflight_check`, persisted render matrix `render_matrix_batch`)
└── tests/
    ├── test_core_fx.py
    ├── test_instruments.py
    └── test_import_boundaries.py   # Automated AST DAG, dynamic-import & circular-import boundary enforcement
```

### Layer Dependency DAG (ADR 0010)
All non-vendored modules under `src/vibewhl/` MUST strictly follow the acyclic dependency hierarchy:

```text
theory (0) -> core (1) -> fx / instruments / assets (2; instruments -> fx allowed) -> assembly (3) -> cli / root (4)
```

- **Downward-only runtime imports:** Higher layers may import lower layers; lower layers MUST NOT import higher layers (static or dynamic `importlib.import_module`/`__import__`/`sys.modules`; only the 6 deprecated `v0.3.x` `core -> assembly` shims are allowlisted). `if TYPE_CHECKING:` blocks and `src/vibewhl/instruments/_vendor/` are excluded.
- **Zero runtime circular SCCs:** No circular dependency cycles across any non-vendored modules.
- **Peer Layer 2 isolation:** `instruments` MUST NOT import private (`_`-prefixed) helpers from `fx`, and `fx` MUST NOT import `instruments`. Shared DSP and metering helpers belong in `vibewhl.core.dsp`.
- **CI enforcement:** Both `PYTHONPATH=src uv run --no-sync lint-imports` (configured in `pyproject.toml`) and `uv run pytest tests/test_import_boundaries.py tests/test_architecture_contracts.py` verify all static and dynamic boundary rules on every pull request.

---

## 4. Phased Execution Plan

1. **Milestone 1 — Core, FX & Session (`core/`, `fx/`):**
   - `AudioBuffer`, `Timeline`, `NoteEvent`, `FXChain` (Pedalboard + Faust de-esser), `routing.py` (DawDreamer 4-in/2-out sidechain ducking), `master_bus` (iterative LUFS `±0.15 LU` + `BrickwallLimiter(true_peak=True)` + `soxr` 8× `VHQ` `<= -1.0 dBTP`), and `Session.render()` emitting the **Render Bundle**.
   - Gate: `uv run pytest tests/test_core_fx.py` + `uv run ruff check src tests`.
2. **Milestone 2 — Instruments, SoundFont & Procedural SFX (`instruments/`, `assets.py`):**
   - `assets.py` resolving soundbanks via 4-step `get_assets_dir()` precedence (`assets_dir` -> `VIBEWHL_ASSETS_DIR` -> existing project-local `./soundbanks/` -> OS-standard `platformdirs` user data directory, never `~/.cache/`) plus 21 bundled offline starter `.sfz` patches, 4 GM SoundFonts, and 69 downloadable SFZ banks.
   - Vendored `py-meltysynth` SF2 renderer (`array("f")` zero-copy bridge), 86 polyphonic Faust synths (`SYNTH_PRESETS`, e.g. `supersaw`, `reese_bass`, `fm_bell`, `pluck`, `acid_303`), 35 procedural drum presets (`DRUM_PRESETS`), 10 mastering looks (`MASTER_LOOKS`), 15 genre palettes (`GENRE_PALETTES`), and 8 procedural Faust SFX (`riser`, `downlifter`, `sub_drop`, `impact`, `laser`, `wind`, `vinyl_crackle`, `shimmer`).
   - Gate: `uv run pytest tests/test_instruments.py` rendering an 8-bar arrangement mixing SF2 drums, Faust bass/lead, and a 4-bar riser.
3. **Milestone 3 — CLI (`cli.py`):**
   - CLI: `uv run vibewhl doctor`, `uv run vibewhl init <dir>`, `uv run vibewhl render <script>`, `uv run vibewhl render-queue <manifest>`, `uv run vibewhl collect <script> --out <dir>`, `uv run vibewhl relink <target> --search-dir <dir>`, `uv run vibewhl preview <sound_id>`, `uv run vibewhl fetch-assets [--dry-run]`, `uv run vibewhl banks`, `uv run vibewhl genres`, `uv run vibewhl fetch-genre <genre> [--dry-run]`, `uv run vibewhl sounds`, `uv run vibewhl catalog [--kind all|instruments|effects|midi_fx|modulators|export|subsystems]`, `uv run vibewhl analyze <wav> [--compare <baseline>] [--curve-mode full|downsampled|none] [--musical] [--musical-events full|summary|none]`, `uv run vibewhl extract-groove <wav>`, `uv run vibewhl warp <audio> [--out <path>] [--source-bpm <bpm>] [--target-bpm <bpm>] [--pitch-semitones <n>] [--mode <mode>]`, `uv run vibewhl reverse-engineer <wav>`, `uv run vibewhl separate-stems <wav> --out-dir <dir> [--mode 2stem|4stem|6stem]`, `uv run vibewhl replace-drums <wav> --out <wav> [--bpm <bpm>] [--kit <name>]`, `uv run vibewhl export-dawproject <script> <output.dawproject> [--dry-run] [--force]`, `uv run vibewhl import-dawproject <archive.dawproject> [-o <session.json>] [--dry-run] [--force]`, `uv run vibewhl export-rpp <script> <output.rpp>`, `uv run vibewhl import-rpp <project.rpp> [-o <session.json>]`, `uv run vibewhl convert <input> <output>`, `uv run vibewhl master <input> <output> [--preset <name>]`, `uv run vibewhl master-album <sources...> --out <dir> [--fmt <format>] [--dry-run] [--force]`, `uv run vibewhl transcribe <audio> <output.mid>`, `uv run vibewhl import-midi <file.mid>`, `uv run vibewhl export-midi <source> <output.mid>`, `uv run vibewhl import-score <file>`, `uv run vibewhl export-score <source> <output>`, `uv run vibewhl export-cues <source> <output>`, `uv run vibewhl import-cues <file>`, `uv run vibewhl inspect <script>`, `uv run vibewhl validate <script>`, `uv run vibewhl restore <input> <output>`, `uv run vibewhl tag <audio>`, `uv run vibewhl diff <file_a> <file_b>`, `uv run vibewhl trim <source> <output>`, `uv run vibewhl split <source> <output_dir>`, `uv run vibewhl concat <sources...> -o <output>`, `uv run vibewhl normalize <source> <output>`, `uv run vibewhl export-otio <script> <output.otio>`, `uv run vibewhl import-otio <timeline.otio>`, `uv run vibewhl plot <source> <output>`, `uv run vibewhl ir-capture <sweep|deconvolve> -o <output.wav>`, `uv run vibewhl batch-process <inputs...> -o <output_dir> [--dry-run] [--force]`.
   - Ecosystem Subsystems: `AQUANODE_PALETTES` / `AquanodePalette` (`vibewhl.assembly.aquanode_palettes`), `DX7Patch` / `VitalPreset` / `load_dx7_bank` / `load_vital_preset` (`vibewhl.instruments.aquanode_presets`), and `ArpgenMidi` / `BassgenMidi` / `DrumgenMidi` (`vibewhl.core.downspout_midi`).
