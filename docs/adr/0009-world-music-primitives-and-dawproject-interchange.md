# ADR 0009: Three-Pillar World Music Primitives & Open `.dawproject` Interchange

## Status
Accepted

## Context
To support genuine global musical freedom (spanning Western, Electronic/EDM/Rave, Hip-Hop/Trap/R&B, Rock/Metal, Jazz/Funk/Soul, Orchestral/Film/Game, East Asian, South Asian, Middle Eastern/North African, Latin/Caribbean, Sub-Saharan African, Folk/Celtic/Balkan, and Ambient/Experimental traditions), `vibewhl` faces two architectural choices:

1. **How to scale genre & cultural coverage:** Hardcoding dozens of rigid genre templates produces cookie-cutter output and fails immediately when a piece uses non-12-TET microtonality (maqam, raga, pelog/slendro), odd/polymetric meters (`5/4`, `7/8`, `11/16`), or regional timbres (plucked/bowed/blown/modal acoustic instruments).
2. **How to interoperate with external DAWs (including LYNX SHARE, Bitwig, Studio One, and FL Studio):** Our audit of **LYNX SHARE** (`research/LYNX-SHARE/`) showed that achieving bit-exact `.flp` / FL Studio DLL compatibility requires tens of thousands of lines of binary format reverse-engineering, VST2/VST3/CLAP plugin hosting, and **AGPL-3.0** code—all of which violate `vibewhl`'s pure-Python `uv` headless contract (zero VST3/AU/DLL, zero GUI/X11) and licensing boundaries.

## Decision
1. **Three-Pillar World-Genre Strategy (Composable Primitives Over Hardcoded Templates):**
   - **Pillar A — Orthogonal Theory & Rhythm Primitives:**
     - Introduce a first-class **`Tuning System`** supporting 12-TET, just intonation, Scala (`.scl`) tuning tables, maqam, raga, pelog/slendro, and pentatonic pitch mappings—decoupling pitch-to-frequency translation from 12-TET MIDI assumptions.
     - Introduce a **`Meter Map`** on `Timeline` supporting mid-song time-signature changes, odd meters (`5/4`, `7/8`, `11/16`), and polymetric grids alongside world rhythmic/groove frameworks (clave, tresillo, talas, asymmetric swing, tuplets, and microtiming humanization).
   - **Pillar B — Expressive Synthesis & Instruments:**
     - Expand Faust physical-modeling, modal, and formant synthesis (plucked strings, bowed strings, blown winds, modal percussion such as gamelan/tabla/taiko, and vocal formant/choir).
     - Upgrade existing engines (`Synth`, `DrumKit`, `SFZInstrument`, `WavetableSynth`) with full MIDI CC, pitch bend, per-note slide, choke groups, velocity layers, filter/LFO modulation, and parameter automation.
   - **Pillar C — Curated On-Demand Regional Soundbanks:**
     - Extend `vibewhl.assets` and `vibewhl.instruments` (`GENRE_PALETTES`) with openly licensed, on-demand downloadable regional **SFZ Banks** and **SoundFonts** resolved via the 4-step `get_assets_dir()` precedence in `src/vibewhl/assets.py` and `AGENTS.md` (`assets_dir` → `VIBEWHL_ASSETS_DIR` → existing `./soundbanks/` → OS-standard `platformdirs` user data directory, never `~/.cache/`), never auto-downloading multi-GB libraries without consent.
2. **Open DAW Interchange (Full MIDI + `.dawproject` XML):**
   - Upgrade `core/midi_io.py` to preserve `CCEvent`, `PitchBendEvent`, tempo maps, and `Meter Map` changes on import and export.
   - Implement open **`.dawproject`** XML import/export (the vendor-neutral specification supported by LYNX SHARE, Bitwig Studio, and Studio One) for tracks, clips, notes, audio, automation, tempo/meter maps, and mixer routing.
   - Explicitly **reject**: copying any AGPL-3.0 code from `LYNX-SHARE`, hosting VST2/VST3/CLAP/ARA2 plugins, reverse-engineering proprietary `.flp`/`.als` binaries, or cloning proprietary FL Studio DLLs.

## Alternatives Considered
- **Hardcoding 50–100 Genre Templates:** High maintenance burden, brittle stylistic lock-in, and still unable to express microtonal tunings or odd-meter cross-genre fusion.
- **Reverse-Engineering `.flp` / `.als` Binary Formats:** Massive engineering sink tied to undocumented proprietary schemas that break across DAW versions; unnecessary when `.dawproject` already bridges `vibewhl` to LYNX SHARE (which itself imports/exports `.flp` and `.als`).
- **Hosting VST3/CLAP Plugins for World Instruments:** Violates `vibewhl`'s Hard Rule #1 (pure `uv` packaging, zero external binaries/VST3/GUI/X11, deterministic offline Linux/macOS/Windows execution).

## Consequences
- **Positive:** Orthogonal `Tuning System` + `Meter Map` + physical/modal Faust synthesis + curated SFZ banks unlock virtually any musical tradition combinatorially without bloated template maintenance.
- **Positive:** `.dawproject` XML + full MIDI I/O give `vibewhl` open, legally unencumbered interchange with desktop DAWs (including LYNX SHARE, Bitwig Studio, and Studio One) while keeping zero proprietary dependencies, for the shared subset of tracks, clips, notes, audio, tempo/meter maps, and standard mixer automation.
- **Trade-offs & Target-DAW Limitations:**
  - Microtonal `Tuning System` support requires pitch-bend or frequency-level dispatch in `SFZInstrument`, `Synth`, and `SoundFont` (e.g., per-note frequency for Faust/SFZ and MPE/pitch-bend fallback for SF2).
  - `.dawproject` round-tripping maps `vibewhl`-native DSP devices to standard EQ/dynamics/reverb metadata where possible, so custom DSP parameters and non-standard devices do not round-trip losslessly across external DAWs.
  - **LYNX SHARE importer limitations** (observed in `research/LYNX-SHARE/src/core/DawProject.cpp`): LYNX SHARE omits per-note expressions when importing `.dawproject` files (`Per-note expressions` reported as not reproduced), collapses per-note MIDI channels onto the track's single instrument, and drops MIDI/expression automation lanes, unmapped device automation, note effects, and embedded audio without a file reference. Consequently, projects using planned per-note slide, per-note expression curves, or per-note microtonal pitch-bend/MPE channels cannot round-trip cleanly through LYNX SHARE.
