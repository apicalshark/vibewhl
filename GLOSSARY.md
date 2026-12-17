# vibewhl

A headless, deterministic music production domain for agent-driven composition, mixing, and mastering.

## Language

### Core Audio & Arrangement

**Audio Buffer**:
A finite stereo audio signal in memory with a uniform sample rate and two channels representing left and right.
_Avoid_: Sample array, PCM blob, waveform matrix

**Timeline**:
The musical time coordinate system that maps tempo, time-signature changes, bars, and beats to exact sample positions within a **Session**.
_Avoid_: Clock, grid, transport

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
_Avoid_: Channel, layer, bus (use **Track** for source lanes and **Bus** for summed groups)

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

**Session**:
A complete multi-track musical arrangement that coordinates its **Timeline**, **Tracks**, **Buses**, and mastering stage to produce a **Render Bundle**.
_Avoid_: Project, DAW instance, song

### Synthesis & Sound Design

**Instrument**:
A deterministic sound source that turns **Note Events** into an **Audio Buffer**, either via procedural synthesis or a **SoundFont**.
_Avoid_: Generator, plugin, VST

**SoundFont**:
A sample-based instrument bank defining pitched instruments and percussion kits across MIDI programs and channels.
_Avoid_: Sample pack, SFZ, rompler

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

**DrumSynth**:
A deterministic procedural drum engine that synthesizes `.ds` patch recipes (tone sweep, noise, overtones, noise bands, and distortion) into an **Audio Buffer**.
_Avoid_: Drum ROM, static hit

**Drum Kit**:
A multi-pad percussive **Instrument** mapping MIDI drum notes to any mix of procedural vibewhl one-shots, **DrumSynth** patches, bundled audio samples, or custom **Audio Buffers**.
_Avoid_: Drum machine, beatbox

**Sample Instrument**:
A pitched, trimmable, loopable, and reversible audio sampler (ported from pitched/looped audio) with ADSR envelope and `soxr` pitch resampling.
_Avoid_: Audio clip player

**Beat Slicer**:
A rhythmic **Instrument** (ported from transient/grid beat slicer) that segments a loop by transient onsets or equal grid divisions and maps each slice to sequential MIDI notes.
_Avoid_: Loop chopper

**Wavetable Synth**:
A polyphonic bandlimited **Instrument** powered by mipmap wavetables (`moog`, `saw`, `sqr`, `tri`) with dual-table morphing and unison detune.
_Avoid_: Table osc

**Preset**:
A portable, validated JSON snapshot capturing an **Instrument**, **FX Chain**, or MIDI clip for saving and reloading across **Sessions**.
_Avoid_: Patch dump, config blob

**FX Chain**:
An ordered sequence of audio processors applied to a **Track** or **Bus** to shape tone, dynamics, width, or space.
_Avoid_: Rack, insert strip, pedalboard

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
