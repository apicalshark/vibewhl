# ADR 0007: Pure-Python SFZ Multi-Sample Engine & Curated Cinema Sound Banks

## Status
Accepted

## Context
Monolithic General MIDI `.sf2` banks (`GeneralUser-GS`, `SGM-V2.01`) lack multi-velocity orchestral expression, round-robin anti-machine-gunning, keyswitches, and modern acoustic realism needed for cinematic production. However, `vibewhl` Hard Rule #1 prohibits system binaries (`apt`/`brew`, VST3, `sfizz` native installs).

## Decision
1. Implement a pure-Python SFZ v1/v2 sampler (`vibewhl.instruments.sfz.SFZInstrument`) backed strictly by `soundfile`, `soxr`, and `numpy` — supporting `<control>/<global>/<group>/<region>`, `#include`/`#define`, velocity layers, round-robin (`seq_length`/`seq_position`), keyswitches (`sw_last`), looped sustains with seam crossfades, ADSR envelopes, CC64 sustain pedal, and CC1/CC11 expression curves.
2. Expand `vibewhl.assets` with:
   - `musescore-general` (MIT, ~200 MB orchestral/studio SF2)
   - Curated SFZ banks (`sso` Sonatina Symphonic Orchestra, `vsco2-ce` Versilian Studios Chamber Orchestra CC0, `salamander-piano` Yamaha C5 16-velocity-layer Grand Piano).
3. Upgrade `SoundFont` (FluidSynth & MeltySynth) to honor `CCEvent` (CC1/CC7/CC10/CC11/CC64) and `PitchBendEvent`.
4. Expand `Synth` (`faust_synths.py`) from the original 5 presets through the initial 12 cinema/studio presets (`cinema_braaam`, `lush_pad`, `sub_808`, `rhodes_ep`, `warm_lead`, `choir_pad`, `arp_pluck`, etc.) to `86` `SYNTH_PRESETS`.

## Consequences
- Zero external binary installs; 100% `uv run` reproducibility.
- Agents can compose with real multi-sampled orchestral/piano SFZ banks, expressive MIDI CC, and cinema Faust synths.
