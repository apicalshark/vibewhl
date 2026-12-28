# vibewhl

A headless, deterministic music production domain for agent-driven composition, mixing, and mastering.

## Language

### Core Audio & Arrangement

**Audio Buffer**:
A finite stereo audio signal in memory with a uniform sample rate and two channels representing left and right.
_Avoid_: Sample array, PCM blob, waveform matrix

**Timeline**:
The musical time coordinate system that maps tempo, time-signature changes, bars, and beats to exact sample positions within a **Session**.
_Avoid_: Clock, grid (as a synonym for **Timeline**), transport

**Meter Map**:
A timeline schedule of time-signature and polymetric bar changes (such as 5/4, 7/8, or 6/8) governing bar boundaries and rhythmic accent grids within a **Session**.
_Avoid_: Time sig hack, bar math

**Tuning System**:
A pitch-mapping specification (such as 12-TET, just intonation, maqam, raga, pelog/slendro, or Scala tuning tables) that translates scale degrees and note numbers into exact frequencies.
_Avoid_: Detune array, pitch offset hack

**Note Event**:
A timed musical instruction specifying pitch, onset, duration, and velocity on a **Track**.
_Avoid_: MIDI blip, hit, keystroke

**Track**:
An isolated musical lane within a **Session** that owns an **Instrument** or audio clip lane, produces a single **Stem**, and routes through an **FX Chain** into the mixer.
_Avoid_: Channel (for mixer lanes; stereo L/R audio channels in **Audio Buffer** and MIDI channels in **SoundFont** are distinct), layer (for mixer tracks), bus (use **Track** for source lanes and **Bus** for summed groups)

**Pattern**:
A reusable musical container holding timed **Note Events** (with optional per-note expression or step-sequencer grids) for one or more **Tracks**.
_Avoid_: MIDI clip blob, raw note list

**Clip**:
A placed instance of a **Pattern**, audio recording, or **Automation Lane** positioned on the **Playlist** with start time, trim bounds, gain, and fades.
_Avoid_: Region hack, numpy paste

**Playlist**:
The master arrangement view of a **Session** where **Clips**, **Sections**, and the **Chord Lane** are laid out across musical time.
_Avoid_: Canvas, song array

**Section**:
A named musical range on the **Playlist** (such as Intro, Verse, Chorus, or Bridge) that supports structural arrangement operations like repeating, reordering, or slicing.
_Avoid_: Marker hack, bar comment

**Chord Lane**:
A global harmonic timeline on the **Playlist** defining chord changes over time that **Patterns** and **Tracks** can follow or transpose against.
_Avoid_: Progression comment, harmony list

**Bus**:
A shared audio path that sums one or more **Tracks** for collective processing, such as drum glue, bass mono, sidechain ducking, or mastering.
_Avoid_: Group track, sub-folder

**Aux Bus**:
A shared send/return **Bus** (such as Concert Hall **Convolution Reverb** or Ping-Pong Delay) fed by post-fader sends from multiple **Tracks** or **Buses** so every element shares one cohesive acoustic space.
_Avoid_: Effect track, wet channel

**Automation Lane**:
A breakpoint curve (linear, smoothstep S-curve, or step) modulating any **Track**, **Bus**, **Instrument**, **FX Chain**, or send parameter across musical beats.
_Avoid_: Volume array, gain hack

**Modulator**:
A reusable control source (such as an LFO, envelope follower, ADSR envelope, or macro knob) that dynamically drives one or more **Instrument**, **FX Chain**, or mixer parameters.
_Avoid_: Modulation hack, control array

**Modulation Graph**:
A directed acyclic routing graph (`ModulationGraph`) connecting **Modulator** sources (`LFO`, `EnvelopeFollower`, `ADSRModulator`, `StepModulator`, `MacroKnob`) to **Instrument**, **FX Chain**, or mixer targets via `ModulatorRoute` edges.
_Avoid_: Modulation matrix hack, CV patch blob

**MIDI FX Chain**:
A fluent, non-destructive pipeline (`MidiFXChain`) of deterministic `MidiFXStage` processors that transform **Note Events** (arpeggiate, chordize, chop, flam, humanize, velocity curve, scale quantize) prior to **Instrument** rendering.
_Avoid_: MIDI plugin chain, note filter rack

**Session**:
A complete multi-track musical arrangement that coordinates its **Timeline**, **Tracks**, **Buses**, and mastering stage to produce a **Render Bundle**.
_Avoid_: Project (except the external **DAWproject** / `.dawproject` interchange format), DAW instance, song

**DAWproject**:
An open, vendor-neutral XML/ZIP interchange archive format (`.dawproject`, `export_dawproject`, `import_dawproject`) for exchanging **Sessions**—including **Tracks**, **Clips**, **Note Events**, **Automation Lanes**, tempo, and **Meter Maps**—with external DAWs.
_Avoid_: Proprietary project file, `.flp` / `.als` dump

### Synthesis & Sound Design

**Instrument**:
A deterministic sound source that turns **Note Events** into an **Audio Buffer**, either via procedural synthesis or a **SoundFont**.
_Avoid_: Generator (except **SFX Generator**), plugin (for native **Instruments**; external `pedalboard` DSP processors are wrapped via `FXChain.add_processor()`), VST

**Instrument Protocol & Registry**:
The unified runtime contract (`InstrumentProtocol`, `ParameterSpec`, `ExpressiveInstrumentMixin`) implemented by playable **Instruments** and the central catalog (`InstrumentRegistry`) aggregating all built-in synthesis engines, **SoundFonts**, **SFZ Banks**, and sample libraries.
_Avoid_: Plugin host interface, VST registry

**SoundFont**:
A sample-based instrument bank defining pitched instruments and percussion kits across MIDI programs and channels.
_Avoid_: Sample pack, SFZ (use **SFZ Bank** for `.sfz` instruments), rompler

**SFZ Bank**:
A directory of multi-sampled `.sfz` instruments with velocity layers, round-robin alternation, loop points, keyswitches, and CC1/CC11 expression rendered natively in pure Python.
_Avoid_: proprietary sample patch, ROM bank

**Voice Leading**:
The harmonic discipline of connecting consecutive chord voicings with minimal semitone motion, retained common tones, and clean register separation.
_Avoid_: Block chord stack

**Groove Template**:
A deterministic rhythmic feel defining swing, microtiming jitter, and metric velocity accents applied to **Note Events**.
_Avoid_: Randomizer, quantize noise

**Convolution Reverb**:
True stereo impulse-response reverb (`fftconvolve`) with sculpted early reflections, frequency-dependent decay, pre-delay, and Abbey Road wet-return EQ.
_Avoid_: Algorithmic room hack

**SFX Generator**:
A procedural sound source parameterized by duration and musical gesture (such as risers, impacts, or sub-drops) rather than melodic notes.
_Avoid_: One-shot, sound effect clip

**Foley Engine**:
A pure-Python procedural sound-design suite (`vibewhl.instruments.foley`, `render_foley`, `FOLEY_PRESETS`) synthesizing transitions, impacts, cartoon/slapstick foley, and glitch ear-candy deterministically into **Audio Buffers**.
_Avoid_: Sound effects pack, foley one-shots

**DrumSynth**:
A deterministic procedural drum engine that synthesizes `.ds` patch recipes (tone sweep, noise, overtones, noise bands, and distortion) into an **Audio Buffer**.
_Avoid_: Drum ROM, static hit

**Drum Kit**:
A multi-pad percussive **Instrument** mapping MIDI drum notes to any mix of procedural drum presets, **SFX Generator** sounds, **DrumSynth** patches, bundled audio samples, or custom **Audio Buffers**.
_Avoid_: Drum machine, beatbox

**Sample Instrument**:
A pitched, trimmable, loopable, and reversible audio sampler (ported from pitched/looped audio) with ADSR envelope and `soxr` pitch resampling.
_Avoid_: Audio clip player

**Multi-Zone Sampler**:
A key-range and velocity-layered sample **Instrument** (`MultiZoneSampler`, `SampleZone`) supporting round-robin alternation, loop bounds, and `soxr` pitch resampling across multiple **Audio Buffers**.
_Avoid_: Multisample rompler, zone rack

**Beat Slicer**:
A rhythmic **Instrument** (ported from transient/grid beat slicer) that segments a loop by transient onsets or equal grid divisions and maps each slice to sequential MIDI notes.
_Avoid_: Loop chopper

**Wavetable Synth**:
A polyphonic bandlimited **Instrument** powered by mipmap wavetables (`moog`, `saw`, `sqr`, `tri`) with dual-table morphing and unison detune.
_Avoid_: Table osc

**Granular Synth**:
A polyphonic overlap-add granular **Instrument** (`GranularSynth`) that extracts windowed audio grains from any **Audio Buffer** with configurable grain size, density, spray, pitch shift, and stereo spread.
_Avoid_: Grain cloud plugin, texture looper

**Parameterized Synths**:
Dynamic single-precision `float32` Faust JIT **Instruments** exposing structured synthesis parameters: virtual-analog subtractive synthesis (`SubtractiveSynth`), multi-operator FM synthesis (`FMSynth`), and 9-drawbar tonewheel organ (`DrawbarOrgan`).
_Avoid_: Softsynth VST, virtual instrument plugin

**Preset**:
A portable, validated JSON snapshot capturing an **Instrument**, **FX Chain**, or MIDI clip for saving and reloading across **Sessions**.
_Avoid_: Patch dump, config blob

**FX Chain**:
An ordered sequence of audio processors applied to a **Track** or **Bus** to shape tone, dynamics, width, or space.
_Avoid_: Rack, insert strip, pedalboard (as a synonym for **FX Chain**; `pedalboard` refers specifically to the underlying external DSP library)

**Mid-Side & Frequency-Split FX**:
Modular parallel **FX Chain** splitters (`MidSideFX`, `FrequencySplitFX` in `vibewhl.fx.modular`) that decompose stereo audio into Mid/Side components or phase-aligned LR4/linear-phase frequency bands for independent per-branch processing and recomposition.
_Avoid_: FX rack, crossover channel strip

**Amp/Cab & Vocal DSP**:
Specialized pure-Python **FX Chain** processors covering oversampled tube amplifier saturation with minimum-phase cabinet convolution (`guitar_amp`, `cabinet_ir` in `vibewhl.fx.amp_cab`) and vocal filterbank vocoding, scale-quantized pitch correction, and cepstral formant shifting (`vocoder`, `pitch_correct`, `formant_shift` in `vibewhl.fx.vocal_dsp`).
_Avoid_: Amp sim plugin, autotune VST

**Sidechain Route**:
A signal path where the amplitude envelope of a trigger **Track** modulates the gain or filtering of a target **Track** or **Bus**.
_Avoid_: Ducking hack, key link

### Mastering & Output

**Render Bundle**:
The audio output emitted by a **Session** render: the mastered **Mix** and isolated **Stems**.
_Avoid_: Export folder, build artifacts

**Mix**:
The final stereo **Audio Buffer** after summing all **Tracks** and **Buses** and passing through the mastering stage.
_Avoid_: Master wav, bounce

**Stem**:
An isolated stereo **Audio Buffer** rendered from a single **Track** for inspection or re-balancing.
_Avoid_: Track export, solo bounce

**Audio Analyzer**:
A deterministic metering and diagnostic tool that measures loudness, dynamic range, true peak, crest factor, stereo correlation, and spectral balance on any **Audio Buffer** or **Mix**.
_Avoid_: Loudness script, meter hack

**Export Config & Dither Mode**:
The multi-format audio export specification (`ExportConfig`, `ExportFormat`, `ExportMetadata`) and deterministic quantization dither/noise-shaping controls (`DitherMode`, `apply_dither`) governing output bit depth, sample rate, codec encoding, and metadata tags.
_Avoid_: Bounce settings, render dump config

**Playback Engine**:
An optional local audio auditioning utility (`play_audio`, `detect_playback_backends`, `PlaybackResult` in `vibewhl.core.playback`) that probes available OS CLI players (`ffplay`, `afplay`, `paplay`, `aplay`, `winsound`) or optional `sounddevice` while degrading safely to a no-op in headless environments.
_Avoid_: Audio daemon, real-time sound server

**SMS Synthesis & Mix Reverse-Engineering**:
Spectral Modeling Synthesis decomposing **Audio Buffers** into sinusoidal partials plus stochastic residuals (`SMSModel`, `analyze_sms`, `synthesize_sms` in `vibewhl.core.sms_synth`), paired with reference-timbre and processor-graph estimation (`reverse_engineer_mix` in `vibewhl.core.reverse_engineer`).
_Avoid_: Audio-to-MIDI hack, black-box stem clone

### Streaming, Caching, Warp, Interchange & Restoration

**Audio Stream I/O**:
Constant-memory chunked file reading and writing (`AudioStreamReader`, `AudioStreamWriter`, `read_audio_file` in `vibewhl.core.stream`) backed by `pedalboard` native codecs, stateful `soxr.ResampleStream` boundary resampling, and explicit opt-in `allow_ffmpeg=False` fallback (ADR 0012).
_Avoid_: Whole-file slurp, raw pipe hack

**Track Freeze**:
Content-addressed deterministic caching of a **Track**'s rendered source or post-FX **Audio Buffer** (`FreezeMode`, `TrackFreezeState`, `freeze_track`, `bounce_in_place` in `vibewhl.core.freeze` and `vibewhl.assembly._session_freeze`) using SHA-256 input fingerprinting without heap addresses or filesystem timestamp drift.
_Avoid_: Temp stem cache, mtime snapshot

**Elastic Warp**:
Marker-driven time-stretching and pitch-shifting on **Audio Buffers** (`WarpMarker`, `apply_warp_markers`, `time_stretch_buffer`, `pitch_shift_buffer` in `vibewhl.core.warp`) supporting transient, tonal, and complex warp modes.
_Avoid_: Speed hack, naive resampling stretch

**Score Interchange**:
Pure-Python symbolic notation import/export for MusicXML and ABC (`ScoreData`, `import_score`, `export_score` in `vibewhl.core.score_io`) paired with structured fidelity reporting (`InterchangeReport`, `InterchangeIssue` in `vibewhl.core.interchange`).
_Avoid_: Sheet scraper, lossless notation dump

**Audio-to-MIDI Transcription**:
Canonical offline extraction of melodic, percussive, or harmonic **Patterns** and **Groove Templates** from **Audio Buffers** (`audio_to_midi`, `extract_groove_from_audio` in `vibewhl.core.transcription`) alongside tempo, key, and onset detection (`analyze_musical` in `vibewhl.core.musical_analysis`).
_Avoid_: Pitch scraper, duplicate transcriber

**Audio Restoration FX**:
Deterministic spectral and time-domain signal cleanup processors (`de_hum`, `de_click`, `de_plosive`, `spectral_denoise`, `de_reverb` in `vibewhl.fx.restoration`) exposed as composable **FX Chain** stages.
_Avoid_: Repair hack, black-box denoiser

### Racks, Spatial/Spectral FX, Advanced Synthesis & Mixing Workflows

**Audio Effect Rack**:
A parallel or selector-switched container (`AudioEffectRack`, `EffectChain`, `MacroBinding` in `vibewhl.fx.effect_rack`) grouping multiple **FX Chains** under 8 assignable macro controls with JSON **Preset** round-tripping.
_Avoid_: Parallel insert wrapper, multi-FX strip

**Instrument Rack**:
A multi-voice container (`InstrumentRack`, `RackLayer`, `MacroBinding` in `vibewhl.instruments.rack`) combining multiple playable **Instruments** across key, velocity, and selector zones with crossfades, per-zone **MIDI FX Chains**, and 8 shared macros.
_Avoid_: Multisynth wrapper, instrument stack

**Linear-Phase & Match EQ**:
Zero-phase-shift FIR equalization (`linear_phase_eq`) and reference spectral matching (`match_eq`, `extract_match_eq_profile` in `vibewhl.fx.linear_eq`) preserving transient alignment during mastering and tonal transfer.
_Avoid_: FFT EQ hack, blind spectrum clone

**Spatial Audio FX**:
Deterministic stereo-field and binaural positioning stages (`binaural_pan`, `binaural_orbit`, `spatial_room` in `vibewhl.fx.spatial`) synthesizing interaural timing, level, and room cues on **Audio Buffers**.
_Avoid_: 3D panner hack, surround wrapper

**Spectral FX**:
Short-time Fourier transform frequency-domain stages (`spectral_freeze`, `spectral_blur`, `spectral_gate`, `spectral_resonator`, `ring_modulator` in `vibewhl.fx.spectral`) operating on stereo **Audio Buffers**.
_Avoid_: FFT smear hack, bin mangler

**Studio Reverb Suite**:
Algorithmic stereo reverberation modes (`studio_reverb`, `spring_reverb`, `gated_reverb`, `STUDIO_REVERB_MODES` in `vibewhl.fx.studio_reverb`) complementing **Convolution Reverb** for plate, hall, chamber, spring, and gated spaces.
_Avoid_: Echo box, generic reverb wrapper

**Creative & Media FX**:
Character, analog-media, and time-modulated **FX Chain** stages (`tape_machine`, `vinyl_emulator`, `granular_delay`, `reverse_delay`, `bbd_delay`, `stompbox_drive`, `wah_wah`, `auto_wah`, `octaver`, `step_filter` in `vibewhl.fx.creative_media`).
_Avoid_: Lo-fi filter hack, stompbox emulation wrapper

**Physical Synth**:
A parameterized exciter-plus-resonator Faust physical-modeling **Instrument** (`PhysicalSynth`, `PHYSICAL_PRESETS` in `vibewhl.instruments.physical_synth`) synthesizing plucked, bowed, struck, and blown acoustic timbres deterministically.
_Avoid_: Waveguide script, acoustic mock

**Spectral Synth**:
A polyphonic additive and **SMS Synthesis & Mix Reverse-Engineering** resynthesis **Instrument** (`SpectralSynth`, `SPECTRAL_PRESETS` in `vibewhl.instruments.spectral_synth`) supporting harmonic morphing and path-gated **Preset** loading.
_Avoid_: Additive script, harmonic cloud mock

**Per-Note Expression**:
Per-note breakpoint modulation curves (`NoteExpression` on **Note Events** in `vibewhl.theory.events`) carrying pitch, timbre, pressure, gain, and pan trajectories across polyphonic **Instruments** and **DAWproject** interchange.
_Avoid_: MPE blob, note CC hack

**Comping**:
Offline, non-destructive multi-take selection and editing (`TakeLane`, `CompRegion`, `strip_silence`, `split_on_transients` in `vibewhl.core.comping`) with equal-power boundary crossfades.
_Avoid_: Manual slice paste, destructive take trim

**Pan Mode**:
Stereo positioning law (`PanMode`: `balance`, `stereo`, `dual` on **Tracks** and **Buses**) controlling constant-power balance versus independent left/right stereo placement.
_Avoid_: Stereo hack, pan array

**VCA Group**:
A linked fader-scaling group (`VCAGroup` in `vibewhl.assembly.session`) that scales the gain of assigned **Tracks** and **Buses** proportionally without altering their audio routing topology.
_Avoid_: Virtual fader hack, linked bus

**Control Room**:
Non-destructive auditioning configuration (`ControlRoomConfig`, `ReferenceABResult` in `vibewhl.assembly._session_monitor`) providing dim, mono fold-down, polarity invert, monitor **FX Chain**, and loudness-matched A/B reference comparison.
_Avoid_: Preview hack, monitor bus strip

**Multi-Out Routing**:
Per-pad or per-voice routing (`vibewhl.assembly._session_multiout`) sending individual **Drum Kit** pads or **Instrument Rack** voices to dedicated **Buses** and **Aux Buses** for independent mixing.
_Avoid_: Split-bus hack, pad stem dump

**Mix Variant**:
A named parameter snapshot (`MixVariant` in `vibewhl.assembly._session_variants` and `vibewhl.assembly._render_plan`) allowing a single **Session** to render and compare alternate mix balances deterministically.
_Avoid_: Alternate render script, mix copy

**Stem Separation & Drum Replacement**:
Deterministic offline source separation (`separate_stems`, `register_stem_backend` in `vibewhl.core.stems`) paired with transient-driven drum replacement and augmentation (`analyze_drum_transients`, `replace_drums`, `replace_session_drums`, `separate_session_stems` in `vibewhl.assembly.drum_replace`).
_Avoid_: Stem splitter hack, drum trigger script

### Delivery, Bundling, Safety & Diagnostics

**Asset Bundle**:
A portable directory and `vibewhl.assets.json` SHA-256 manifest (`collect_session_assets`, `relink_session_assets`, `discover_session_assets` in `vibewhl.assembly.asset_bundle`) enabling offline **Session** archival and deterministic relinking.
_Avoid_: Media archive dump, path rewrite script

**Render Queue**:
Declarative YAML/JSON batch orchestration (`RenderQueue`, `RenderJob`, `RenderQueueSummary` in `vibewhl.assembly.render_queue`) executing multiple **Session** renders with per-job error isolation and progress reporting.
_Avoid_: Batch shell loop, render runner hack

**Render Plan**:
A read-only preflight inspection structure (`RenderPlan` in `vibewhl.assembly._render_plan`) enumerating output paths, **Mix Variants**, **Track Freeze** states, and delivery settings prior to audio rendering.
_Avoid_: Dry-run dict, render preview blob

**Delivery Preset**:
Named platform loudness and true-peak mastering profiles (`DELIVERY_PRESETS`, `DeliveryPreset` in `vibewhl.fx.master`, `--delivery-preset`) targeting Spotify, Apple Music, YouTube, Club, and EBU R128 compliance.
_Avoid_: Loudness magic numbers, platform limiter hack

**Export Wildcards**:
Sanitized filename template tokens (`vibewhl.core._wildcards`) expanding `$track`, `$bus`, `$region`, `$variant`, and the explicit DAW-compatibility token `$project` into safe output paths.
_Avoid_: Unsanitized path format, string interpolation hack

**Typed Error Hierarchy**:
The structured domain exception tree (`VibewhlError` in `vibewhl.theory._errors` and `ParameterValidationError`, `TypeValidationError`, `LookupValidationError`, `SessionValidationError`, `AssetNotFoundError`, `DSPExecutionError`, `MissingDependencyError`, `MacroRouteDisabledError` in `vibewhl.core.errors`).
_Avoid_: Generic exception strings, untyped errors

**WAV RIFF Chunks**:
Pure-Python Broadcast Wave and sampler metadata chunk I/O (`bext`, `cue `, `LIST adtl`, `smpl` in `vibewhl.core._wav_chunks`) paired with pure-Python `mutagen` container tagging (`vibewhl.core._tagging`).
_Avoid_: Raw byte tagging, binary header patch

**Archive Security**:
Shared ZIP and XML hardening primitives (`vibewhl.core._archive_security`) enforcing path-traversal containment, symlink rejection, decompression byte caps, and XML entity-expansion guards across **DAWproject** and **Score Interchange**.
_Avoid_: Raw zipfile extract, unchecked XML parse

**Hook Registry**:
Typed dependency-inversion callbacks (`vibewhl.core._hooks`, `register_hook_bootstrapper`) allowing `vibewhl.core` modules to invoke sibling or upstream subpackage implementations lazily without upward runtime imports or import cycles.
_Avoid_: Circular import hack, global monkeypatch

**Modular CV**:
Fixed-48 kHz deterministic control-voltage blocks (`AquanodeModularPatch`, `AquanodeModularPatchModulator`, `SkewLFO`, `StateMorphModulator` in `vibewhl.core.aquanode_modular` and `V0ltControl`, `V0ltJackModulator` in `vibewhl.core.swtd_control`) unified with **Modulation Graph** evaluation, JSON serialization, and third-party ecosystem boundaries (ADR 0025).
_Avoid_: Arbitrary-rate CV script, unserializable patch blob

**Aquanode Palettes**:
Curated multi-track genre palettes (`AQUANODE_PALETTES`, `AquanodePalette`, `get_aquanode_palette`, `list_aquanode_palettes` in `vibewhl.assembly.aquanode_palettes`) pairing Aquanode synthesizers, drum kits, and **FX Chains**.
_Avoid_: Hardcoded synth preset dict

**Aquanode Presets**:
Binary preset importers (`AlphaPreset`, `DX7Patch`, `VitalPreset`, `load_alpha_fxp`, `load_dx7_bank`, `load_vital_preset`, `load_aquanode_midi_pattern` in `vibewhl.instruments.aquanode_presets`) for DX7 SysEx banks, Vital presets, Alpha FXP patches, and MIDI patterns.
_Avoid_: Raw sysex blob, unvalidated binary patch

**Downspout MIDI**:
Pure-Python generative MIDI sequencers, harmonizers, and rhythmic processors (`ArpgenMidi`, `BassgenMidi`, `CadenceMidi`, `ConductorMidi`, `CounterpointerMidi`, `DriftMidi`, `DrumgenMidi`, `GaterMidi`, `GhostMidi` in `vibewhl.core.downspout_midi`) composable inside a **MIDI FX Chain**.
_Avoid_: Ad-hoc note randomizer script

**Multichannel & Ambisonics Spatial Audio**:
Multi-speaker surround and First-Order Ambisonics (AmbiX ACN/SN3D) containers, encoders, rotators, binaural/surround decoders, and 3D object scenes (`MultichannelBuffer`, `ChannelLayout` in `vibewhl.core.multichannel`, `encode_foa_ambix`, `decode_foa_binaural`, `decode_foa_surround` in `vibewhl.fx.ambisonics`, and `SpatialScene`, `SpatialSource` in `vibewhl.assembly.spatial_scene`).
_Avoid_: Raw surround array, ad-hoc 3D pan hack

**Audio Alignment**:
Deterministic cross-correlation and DTW time/pitch alignment (`AlignmentReport`, `align_clip_to_guide`, `align_audio_warp_markers`, `align_audio_pitch_map` in `vibewhl.core.alignment`) for tightening vocal doubles and multi-mic recordings.
_Avoid_: Manual slip edit, phase hack

**Control Room Monitoring DSP**:
Speaker profile emulation, headphone calibration EQ, stereo L/R/M/S auditioning modes, and binaural crossfeed (`SPEAKER_PROFILES`, `HeadphoneCalBand`, `apply_control_room_dsp` in `vibewhl.fx.control_room`) complementing **Control Room** auditioning.
_Avoid_: Monitor EQ hack, speaker mock

**Spectral Dynamics**:
Frequency-selective dynamic sidechain ducking and adaptive vocal level riding (`spectral_sidechain_duck`, `vocal_rider`, `analyze_vocal_rider_lane` in `vibewhl.fx.spectral_dynamics`).
_Avoid_: Static EQ duck hack, manual gain ride

**Album Mastering**:
Multi-track album sequencing, crossfade assembly, loudness alignment, and DDP 2.00 / CUE master image generation (`AlbumMontage`, `AlbumTrack`, `AlbumMasterReport` in `vibewhl.assembly.album`).
_Avoid_: Track concat script, manual album stitch

**Articulation Map**:
Per-track keyswitch, CC, and velocity articulation routing rules (`ArticulationMap`, `ArticulationRule` in `vibewhl.core.articulation`) translating expressive **Note Event** metadata into instrument switching instructions.
_Avoid_: Keyswitch hack, hard-coded CC map

**Auto-Sampler**:
Automated chromatic/velocity multi-sampling engine (`auto_sample`, `AutoSampleConfig`, `AutoSampleResult` in `vibewhl.instruments.autosampler`) that captures any playable **Instrument** into a portable **SFZ Bank** and WAV set.
_Avoid_: Manual note dump, ad-hoc sample recorder

**REAPER RPP Interchange**:
Pure-Python bidirectional REAPER `.rpp` ASCII session serializer and importer (`export_rpp`, `import_rpp` in `vibewhl.assembly.rpp`) preserving tracks, tempo envelopes, and paired regions/markers.
_Avoid_: Raw RPP text hack, unparsed REAPER dump

**Timeline Cue Interchange**:
Bidirectional subtitle, marker, and section cue sheet import/export (`TimelineCue`, `export_timeline_cues`, `import_timeline_cues`, `apply_cues_to_lanes` in `vibewhl.core.timeline_interchange`) mapping cues onto **Session** marker and section lanes.
_Avoid_: Raw SRT parser hack, ad-hoc cue list

**OpenTimelineIO (OTIO) Interchange**:
Pure-Python bidirectional `.otio` timeline import/export (`export_otio`, `import_otio` in `vibewhl.assembly.otio`) bridging **Sessions** with editorial video/audio timelines.
_Avoid_: Raw OTIO JSON hack

**Session Players**:
Arrangement-aware accompaniment generators (`BassPlayer`, `KeyboardPlayer`, `GuitarPlayer`, `DrummerPlayer`, `ArrangementContext` in `vibewhl.core.session_players`) synthesizing groove-locked parts from **Section** and **ChordLane** structures.
_Avoid_: Hardcoded loop generator

**Audio Pitch Map**:
Non-destructive note-level audio pitch, timing, and formant editing (`AudioPitchMap`, `PitchNote` in `vibewhl.core.pitch_map`) supporting selective pitch correction and rhythmic micro-alignment.
_Avoid_: Destructive autotune pass

**IR Capture & Deconvolution**:
Logarithmic sine-sweep generation and impulse-response deconvolution (`generate_log_sine_sweep`, `deconvolve_ir` in `vibewhl.core.ir_capture`) for capturing room and hardware spaces into convolution IRs.
_Avoid_: Raw sweep hack

**Groove Pool**:
Session-level shared groove library (`GroovePool`, `Session.add_groove`, `Session.quantize_track_to_groove` in `vibewhl.assembly._session_groove`) enabling non-destructive timing/velocity quantization across tracks.
_Avoid_: Copy-pasted timing offsets

**Pre-Flight Mix Check**:
Unified pre-render diagnostic audit (`PreflightMixReport`, `Session.preflight_check`, `measure_mono_sum_loss` in `vibewhl.assembly._session_preflight` and `vibewhl.core.analysis`) combining session validation, hygiene warnings, broadband/per-band mono-sum level loss, loudness, true-peak, and stereo correlation checks.
_Avoid_: Ad-hoc render checklist

**Dialogue Post-Processing**:
Multitrack Dugan-style loudness-balanced automixing (`dialogue_automix` in `vibewhl.fx.dialogue_automix`) paired with synchronized multitrack ripple pause tightening (`tighten_multitrack_pauses` in `vibewhl.core.dialogue`).
_Avoid_: Destructive silence strip

**PRO Music Cue Sheet**:
Broadcast/film ASCAP/BMI RapidCue CSV and JSON cue sheet model and exporter (`ProCueSheet`, `ProCueEntry`, `CueCredit`, `PRO_USAGE_CODES`, `Session.export_pro_cue_sheet` in `vibewhl.core.pro_cue_sheet`) with SMPTE timecodes and IPI/CAE + ownership split validation.
_Avoid_: Ad-hoc CSV cue dump

**Render Matrix**:
Persisted **Mix Variant** and region-by-variant render matrix specification (`Session.add_mix_variant`, `Session.set_render_matrix`, `Session.render_matrix_batch` in `vibewhl.assembly._session_render_matrix`) with DAWproject sidecar v5 round-tripping and CLI `--variants`/`--render-matrix` support.
_Avoid_: Manual render loop

**Batch Audio Processor**:
Multi-file offline audio processing pipeline (`batch_process_audio`, `BatchProcessReport` in `vibewhl.assembly.batch_processor` and `vibewhl batch-process`) supporting directories/globs, FX chains, loudness targeting, format conversion, wildcard naming, and dry-run/overwrite guards.
_Avoid_: Shell ffmpeg loop

**Video Audio Extract & Mux**:
Opt-in (`*, allow_ffmpeg: bool = False`) MP4/MOV video metadata probing, audio stream selection/extraction, and stream-copy video muxing (`probe_video_metadata`, `extract_audio_from_video`, `mux_audio_into_video` in `vibewhl.core.video`).
_Avoid_: Implicit ffmpeg subprocess call



