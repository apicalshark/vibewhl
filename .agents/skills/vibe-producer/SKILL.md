---
name: vibe-producer
description: Closed-loop autonomous music production workflow using vibewhl v2 (music theory & arrangement -> dry multi-engine rendering -> console-style bus/aux/automation mixing -> direct audio listening refinement).
---

# Vibe Producer — Pro Studio & Cinema Production Workflow (`vibewhl` v2)

Use this workflow whenever composing, arranging, mixing, or mastering a track with `vibewhl`.

## 1. Music Theory & Arrangement First (Zero AI-Slop Patterns!)
- **Banned AI-Slop Anti-Patterns**:
  - NEVER loop `i - bVI - bIII - bVII` over and over like a generic trailer template.
  - NEVER spam robotic 16th-note arpeggio grids or beat-1 block chords for an entire piece.
  - NEVER default to synthetic Faust synths or white-noise `SFX` risers when acoustic/orchestral realism is requested — use real recorded **SFZ** libraries first (`salamander-piano`, `sso`, `vsco2-ce`, `virtuosity-drums`, `karoryfer-*`)!
- **Write Real Music**:
  - Use genuine harmonic storytelling: stepwise/descending basslines, secondary dominants (`V/vi`, `V/ii`), suspensions (`sus4 -> 3`), modal colors, and modulations (`vibewhl.theory.Key`, `Chord`, `voice_lead`).
  - Write **antecedent + consequent** melodies with pickups (anacrusis), rests/breaths, and contrary-motion counterpoint (e.g., Solo Cello answering Piano/Flute).
  - Use **real tempo rubato** (`Session(..., tempo_points=[(beat, bpm), ...])`) at cadences and phrase turns.
  - Structure multi-section arrangements with `Playlist`, reusable `Pattern`s, and named `Section` lanes (`session.playlist.add_section(...)`, `PatternClip`) so parts can be duplicated, transposed, or muted cleanly.
  - Attach real MIDI expression: `sustain_pedal_events(...)` (CC64) on piano and `expression_swell(...)` (CC11) on strings/winds/brass (import both from `vibewhl.core`), and shape MIDI non-destructively with `MidiFXChain` (`from vibewhl.core import MidiFXChain`)!

## 2. Genre-Matched Sound Banks & Dry Stem Rendering
- Discover available engines, presets, FX stages, and modulators before composing via `uv run vibewhl catalog` (191 instrument engines, 299 FX stages across 280 `FX_STAGE_REGISTRY` stages, 59 MIDI FX entries across 58 stages + `MidiFXRack`, 29 modulators via `--kind modulators`), `uv run vibewhl sounds` (86 Faust `Synth` presets, 35 procedural drum presets, plus `physical` and `spectral` presets), and `uv run vibewhl banks` (21 offline starter SFZ patches, 69 downloadable SFZ banks).
- Match the soundbank palette to the genre using the 15 `GENRE_PALETTES` in `vibewhl.instruments` (`uv run vibewhl genres`, preview with `uv run vibewhl fetch-genre <genre> --dry-run` or `uv run vibewhl fetch-assets --dry-run`, or download with `uv run vibewhl fetch-genre <genre>`):
  - **`orchestral`**: `salamander-piano`, `sso`, `vsco2-ce` (pure acoustic film score / classical / anime OST).
  - **`rock`**: `virtuosity-drums`, `karoryfer-black-green-guitars`, `karoryfer-growlybass`, `salamander-piano` (+ optional `warm_lead`/`lush_pad`).
  - **`jazz_lofi`**: `jrhodes3c` (1977 Rhodes Mk I), `karoryfer-meatbass` (upright bass), `karoryfer-shinyguitar` (archtop), `virtuosity-drums`, `salamander-piano`.
  - **`acoustic_folk`**: `freepats-spanish-guitar` (nylon), `karoryfer-meatbass`, `salamander-piano`, `sso` (solo cello/flute/harp).
  - **`electronic`**: `freepats-synth-perc`, `jrhodes3c`, `salamander-piano` + 86 Faust `Synth` presets (`supersaw`, `reese_bass`, `sub_808`, `acid_303`, `lush_pad`, `warm_lead`, `arp_pluck`, `fm_bell`, etc.; browse via `uv run vibewhl sounds`).
  - **`hiphop_rnb`**: `virtuosity-drums`, `freepats-synth-perc`, `jrhodes3c`, `karoryfer-meatbass`, `sub_808`.
  - **`anime_pop`**: `salamander-piano`, `virtuosity-drums`, `karoryfer-black-green-guitars`, `karoryfer-growlybass`, `sso` + `supersaw`, `arp_pluck`, `lush_pad`, `fm_bell`.
  - **`jcore`**: `freepats-synth-perc`, `salamander-piano`, `sso` + `hyper_supersaw`, `supersaw`, `reese_bass`, `sub_bass`, `rave_piano`, `arp_pluck`, `chiptune_arp`, `fm_bell`.
  - **`east_asian`**: `ixox-flute`, `vcsl`, `salamander-piano` + `koto`, `guzheng`, `erhu`, `shakuhachi`, `yangqin`, `taiko`, `gamelan_gong`, `gamelan_metallophone`, `flute_physical` (Pythagorean tuning).
  - **`south_asian`**: `ixox-flute`, `vcsl`, `vsco2-ce` + `sitar`, `tabla`, `mridangam`, `bansuri`, `santoor` (`22-shruti`, `7/8` tala).
  - **`middle_eastern`**: `freepats-spanish-guitar`, `vsco2-ce`, `vcsl` + `oud`, `ney`, `frame_drum`, `santoor`, `violin_bowed`, `vocal_formant` (`24-TET`).
  - **`latin_caribbean`**: `freepats-spanish-guitar`, `karoryfer-meatbass`, `virtuosity-drums`, `jrhodes3c` + `acoustic_guitar`, `flute_physical`, `djembe`, `rhodes_ep` (clave / bossa nova / reggae).
  - **`african_polyrhythm`**: `virtuosity-drums`, `vcsl`, `karoryfer-meatbass` + `djembe`, `frame_drum`, `gamelan_metallophone`, `vocal_formant` (`12/8` bell timelines).
  - **`balkan_klezmer`**: `vsco2-ce`, `karoryfer-bigcat-cello`, `karoryfer-meatbass`, `ixox-flute` + `violin_bowed`, `cello_bowed`, `frame_drum`, `flute_physical` (`7/8` aksak).
  - **`ambient_experimental`**: `salamander-piano`, `vcsl`, `vsco2-ce`, `freepats-synth-perc` + `harp`, `morph_choir`, `vocal_formant`, `cello_bowed`, `gamelan_gong`, `gamelan_metallophone`, `lush_pad`, `fm_bell` (`just_intonation`).
- Synthesizers are welcome whenever the genre calls for them — in addition to Faust `Synth`, use parameterized engines (`SubtractiveSynth`, `FMSynth`, `DrawbarOrgan`, `GranularSynth`, `PhysicalSynth`, `SpectralSynth` from `vibewhl.instruments`) and procedural foley (`vibewhl.instruments`) — what is banned is **AI-slop writing** (mindless 4-chord loops, robotic grids, unshaped static patches).
- Start from `create_studio_session(bpm=..., bars=...)` (`from vibewhl.assembly import create_studio_session`) and inspect genre targets with `get_genre_palette(genre)` (`from vibewhl.instruments import GENRE_PALETTES, get_genre_palette`) for instant studio Submix Buses & Abbey Road Aux Returns.

## 3. Studio Console-Style Mixing (`Session`)
- **Gain Staging & Track Mutations**:
  - Use `trim_db` (pre-FX input trim) and `fader_db` (post-FX output fader) on tracks, buses, and auxes (never deprecated `gain_db=`).
  - Iteratively refine sessions with `session.replace_track(...)` and `session.remove_track(...)`, and discover valid automation/modulation paths via `session.list_targets()`.
- **Submix Buses (`session.add_bus`)**:
  - `"drums"` (bus glue comp + subtle tape saturation)
  - `"bass"` (`mono_below(120.0)` + tight comp)
  - `"orch"` / `"inst"` (highpass mud cleanup + stereo width)
- **Shared Aux Returns (`session.add_aux`) — Abbey Road Reverb Trick**:
  - `"hall"`: `FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0, hp_hz=300.0, lp_hz=6800.0)`
  - `"plate"`: `FXChain().convolution_reverb("studio_plate", wet=1.0, dry=0.0, hp_hz=450.0, lp_hz=8000.0)`
  - `"delay"`: `FXChain().ping_pong_delay(delay_seconds=..., feedback=0.32, mix=1.0, hp_hz=350.0, lp_hz=5200.0)`
  - Send tracks/buses via `sends={"hall": -10.0, "delay": -14.0}` instead of slapping separate reverbs on every track!
- **Pan, Width & Automation**:
  - Spread instruments across the stereo stage (`pan=-0.65..+0.65`); keep Kick, Bass, Snare, and Lead centered (`pan=0.0`).
  - Use `AutomationLane.from_pairs([(beat, db), ...], curve="smooth")` so sections breathe and swell into climaxes!
- **Sidechain Pockets**:
  - `session.add_sidechain(target="bass", trigger="drums", ratio=4.5)`

## 4. Direct Audio Listening & Refine
1. Verify session routing, buses, sidechains, and FX stages before rendering with `session.validate()`, `session.inspect()`, `print(session.inspect_text())`, and `session.list_targets()`. Render full scripts with `uv run vibewhl render song.py`, and during mixing iteration render fast pure-Python excerpts directly with `session.render_preview(...)` (zero `ffmpeg`, zero full-song render, zero stem churn):
   - Audition a named section with pre-roll so reverb tails and sidechains sound natural:
     `session.render_preview(section="Chorus", preroll_beats=4.0, out_path="outputs/_scratch/chorus.wav")`
   - Audition a bar range or isolated stem (sidechain triggers are resolved automatically without leaking into the preview):
     `session.render_preview(bars=(16, 24), tracks=["bass"], out_path="outputs/_scratch/bass_bar16_24.wav")`
2. Run deterministic metering with `uv run vibewhl analyze <out_dir>/mix.wav` (use `--json --curve-mode downsampled -o report.json` to serialize curves, `--musical` / `--musical-events summary` for tempo/key/beat/onset analysis, `--compare <baseline>` to diff mixes, or `compare_reports` from `vibewhl.core`) to check LUFS, true peak, stereo correlation, and spectral balance.
3. **LISTEN DIRECTLY TO THE AUDIO VIA `read_file`:**
   - Call `read_file` directly on the rendered WAV excerpts in `outputs/_scratch/` (Intro, Verse, Chorus, Solo/Climax, and key isolated stems) and perform an honest **ears-on A/B critique**:
     - Do the soundbanks sound genuinely rich and genre-authentic (zero cheesy GM/N64 timbre)?
     - Does the arrangement have real layering, ear-candy, dynamic contrast (Verse space vs Chorus explosion), and stereo depth?
     - Is the low-end tight and clean, without mud (`low_mid`) or harshness (`upper_mid`/`presence`)?
4. Iterate on soundbanks, arrangement details, EQ, and sends using `session.render_preview(...)` until your ears (`read_file`) and `vibewhl analyze` confirm cinema/studio grade, then run the full mastered `session.render(out_dir=..., target_lufs=-12.0, ceiling_dbtp=-1.0)` for final delivery.

## 5. Anti-Harshness Studio Toolkit (LYNX-Inspired Smooth Presets, Chains & Mastering Looks)
- **Zero Ear Fatigue Rules**:
  - NEVER run raw wide-open saw/square waves at 10–18 kHz or boost 2–4 kHz on distorted synths/guitars.
  - Always tame the human ear's pain zone (`2.5–4.0 kHz`, e.g., `de_harsh_eq(buf)` or `-2..-3 dB @ 2.8 kHz`), clear `300 Hz` mud, and keep reverbs/delays dark (`hp_hz=200–300`, `lp_hz=4500–6000`) with ducked echo (`ducked_dark_echo`). Import `de_harsh_eq`, `ducked_dark_echo`, `goal_knob`, and `get_track_chain` from `vibewhl.fx`.
  - Keep cymbals/hats low-passed around `15–16.5 kHz` so near-Nyquist energy doesn't trigger inter-sample peak ducking on loud masters.
- **Smooth Studio Synth Presets**:
  - `lynx_supersaw`, `lynx_lead`, `lynx_pad`, `lynx_pluck`, `lynx_reese`, `lynx_bell`, `modal_mallet`, `juno_chorus_pad` (plus anti-harshness tuned `hyper_supersaw`, `pulse_lead`, `formant_saw_lead`, `rave_piano`, `overdrive_guitar`, `chiptune_arp`, `screaming_lead`).
- **One-Knob Mixing Macros (`goal_knob`) & 14 Track Chain Presets (`get_track_chain`)** (`from vibewhl.fx import ...`):
  - Macros: `warm`, `brighter`, `bass`, `punch`, `level`, `dirty`, `room`, `echo`, `de_harsh`.
  - Track chains: `tight_kit`, `smash_room`, `round_low`, `growl`, `sub_glue`, `soft_felt`, `glass_keys`, `wide_stage`, `old_tape`, `clear_voice`, `canyon`, `night_hall`, `vocal_cleanup`, `field_restore`.
  - Instant 4-bus + 2-aux console: `create_studio_session(bpm=..., bars=...)` (`vibewhl.assembly`), plus `preset_for_role(name)` and Piano Roll tools (`chop_notes`, `flam_notes` from `vibewhl.core`, and `Pattern.humanize()` / `MidiFXChain().humanize(...)` for microtiming humanization).
- **10 Studio Mastering Looks (`session.render(..., master_look=...)` / `master_bus(..., look=...)`) & Delivery Presets**:
  - `warm_tape` (warm low-end + gentle 4 kHz/10 kHz silk roll-off + subtle tape warmth — ideal for dense loud electronic/rave mixes!), `punchy`, `balanced`, `gentle`, `loud`, `clarity`, `wide`, `cinematic`, `jpop_commercial`, `jpop_streaming`.
  - Use `delivery_preset` (`spotify`, `apple_music`, `youtube`, `club`, `ebu_r128`, `atsc_a85`, `podcast_stereo`, `cd_master`) and CLI override flags (`--delivery-preset`, `--section`, `--bypass-mastering`, `--master-look`, `--target-lufs`, `--ceiling-dbtp`, `--bus-stems`, `--report`, `--stem-diagnostics`, `--quiet`, `--compact`).
- **Studio Production Subsystems & Full CLI Workflows**:
  - **Discovery & Scaffolding**: `vibewhl doctor`, `vibewhl init` (`--from` MIDI/DAWproject/stems, `--dry-run`, `--force`), `vibewhl catalog` (`--summary`, `--fields`, `--limit`/`--offset`, `--compact`), `vibewhl banks` (`--summary`, `--fields`, `--limit`/`--offset`, `--compact`), `vibewhl genres`, `vibewhl sounds`, `vibewhl preview`, `vibewhl fetch-assets --dry-run`, `vibewhl fetch-genre --dry-run`.
  - **Rendering, Interchange & Asset Bundles**: `vibewhl render` (`--dry-run`), `vibewhl render-queue` (`RenderQueue`), `vibewhl inspect`, `vibewhl validate`, `vibewhl restore`, `vibewhl tag`, `vibewhl analyze` (`--musical`, `--compare`), `vibewhl extract-groove`, `vibewhl warp` (`--dry-run`, `--force`), `vibewhl reverse-engineer`, `vibewhl export-dawproject` / `vibewhl import-dawproject`, `vibewhl export-rpp` / `vibewhl import-rpp`, `vibewhl export-otio` / `vibewhl import-otio`, `vibewhl export-cues` / `vibewhl import-cues`, `vibewhl convert`, `vibewhl diff`, `vibewhl trim`, `vibewhl split`, `vibewhl concat`, `vibewhl normalize`, `vibewhl plot`, `vibewhl ir-capture`, `vibewhl master`, `vibewhl master-album`, `vibewhl batch-process`, `vibewhl transcribe`, `vibewhl import-midi` / `vibewhl export-midi`, `vibewhl import-score` / `vibewhl export-score`, `vibewhl collect` (`collect_session_assets`, `--dry-run`, `--force`), `vibewhl relink` (`relink_session_assets`, `--dry-run`, `--force`), `vibewhl separate-stems` (`separate_stems`, `--dry-run`, `--force`), `vibewhl replace-drums` (`replace_drums`, `DrumSynth`, `--dry-run`, `--force`).
  - **DSP & Session Architecture**: **Canonical Role Presets** (`from vibewhl.core import preset_for_role`), **Control Room & Reference A/B** (`ControlRoomConfig`, `ReferenceABResult`, `session.set_control_room()`, `session.compare_ab()`), **Compact Introspection** (`session.inspect(compact=True, sections=...)`, `session.list_targets(category=..., compact=True)`), **Track Freeze** & bounce-in-place (`session.freeze_track()`, `session.freeze_tracks()`, `session.bounce_in_place()`), **Streaming I/O** (`AudioStreamReader`, `AudioStreamWriter`), **Elastic Warp** (`AudioClip` beat warp markers, `time_stretch_buffer`, `pitch_shift_buffer`), **Comping** (`TakeLane`, `CompRegion`), **Multi-Out Routing** (`multi_out=True`), **Dual-Pan Modes** (`pan_mode="dual"`, `pan_l`/`pan_r`), **Restoration FX** (`spectral_denoise`, `de_hum`, `de_click`, `de_reverb`, `de_plosive`), **Score Interchange** (`export_musicxml`, `import_musicxml`, `export_dawproject`, `import_dawproject`), and **Local Playback** (`play_audio` from `vibewhl.core`).
