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
Content-addressed deterministic caching of a **Track**'s rendered source or post-FX **Audio Buffer** (`FreezeMode`, `TrackFreezeState` in `vibewhl.core.freeze` and `vibewhl.assembly._session_freeze`) using SHA-256 input fingerprinting without heap addresses or filesystem timestamp drift.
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
