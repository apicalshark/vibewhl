# Aquanode Music, Danja Downspout, and SWTD Audio Integration Matrix

This document provides the complete 1:1 coverage matrix, license provenance, explicit exclusion list, and Python usage examples for all three third-party ecosystems integrated into `vibewhl` across PR #203 (Waves 1–8).

## Final Live Catalog Totals

| Catalog | Count | Notes |
| :--- | :---: | :--- |
| `instrument_catalog()` | **191** | Zero Faust JIT on catalog enumeration |
| `effect_catalog()` | **299** | Across 280 `FX_STAGE_REGISTRY` stages + Aquanode, Downspout & SWTD FX suites |
| `midi_fx_catalog()` | **59** | Native + Aquanode (8) + Downspout (27) + SWTD `T0X1C` (1) |

---

## License Compliance Summary

| Ecosystem | Upstream Source | Upstream License | `vibewhl` Integration Strategy |
| :--- | :--- | :--- | :--- |
| **Aquanode Music** | `https://github.com/aquanodemusic` | `aquanode-soundscapes`: **CC0-1.0**; `aquanode-plugins`/`aquanode-modular`: AGPL-3.0 | Pinned CC0-1.0 asset pack (`c050fabf402a60f1e8946b1bdc62bfb8ac2a6e92`) + **100% clean-room pure-Python/NumPy/SciPy** DSP implementations (zero AGPL-3.0 C++ code copied). |
| **Danja Downspout** | `https://github.com/danja/downspout` (`v1.0.5`) | **MIT License** | 108 integrated MIDI, instrument, FX, mixer & analyzer engines. `plugins/sam` explicitly excluded due to unclear upstream license. |
| **SWTD Audio** | `https://github.com/swtdr34mz-afk` | **MPL-2.0** & **GPL-3.0** | 105 integrated engines ported from upstream C/C++ DSP source code into pure deterministic Python/NumPy/SciPy (compatible with `vibewhl`'s **GPL-3.0-or-later**). |

---

## 1. Aquanode Music Ecosystem (Waves 1–3)

### 1.1 Asset Pack & Preset Loaders
- **Asset Pack (`PRESET_PACK_REGISTRY`)**: `aquanode-soundscapes` (CC0-1.0, pinned commit `c050fabf402a60f1e8946b1bdc62bfb8ac2a6e92`, SHA-256 `24fdf2bfc53dcef4a34d8139c8f09ea0d4e241a9f1065381ae974a0913a70c73`).
- **Loaders (`src/vibewhl/instruments/aquanode_presets.py`)**: `parse_dx7_sysex`, `load_dx7_bank` (`.syx`), `parse_vital_preset`, `load_vital_preset`, `extract_vital_wavetables` (`.vital`), `parse_fxp_preset`, `load_alpha_fxp` (`.fxp`), `load_aquanode_midi_pattern` (`.mid`).

### 1.2 Clean-Room Instruments (60 Engines)

| Module | Engines |
| :--- | :--- |
| `src/vibewhl/instruments/aquanode_synths.py` (11) | `DX7Synth`, `AliasSynth`, `AlphaBetaSynth`, `CombWeaveSynth`, `DropletsSynth`, `FM12Synth`, `PhizmOscSynth`, `SampleFieldSynth`, `SoundscapeEcologySynth`, `TidebreezeSynth`, `TablaSynth` |
| `src/vibewhl/instruments/aquanode_synths_ext.py` (22) | `AM20Synth`, `AquaVibrioSynth`, `AquanovaSynth`, `AquatiqueSynth`, `AdditiveKeysSynth`, `PhizmoSynth`, `VitaSynth`, `VirtualK5Synth`, `ReflexSynth`, `SupersawSynth`, `GrowlSynth`, `DualVCOSynth`, `PhaseDistortSynth`, `FormantFMSynth`, `ChordWavetableSynth`, `AdditiveWavetableSynth`, `WavetableMorphSynth`, `WavefoldSynth`, `SyncOscSynth`, `WarpOscSynth`, `SoftPadSynth`, `SummerWindsSynth` |
| `src/vibewhl/instruments/aquanode_physical.py` (12) | `AcousticGuitarSynth`, `ElectricGuitarSynth`, `CelloSynth`, `StringsSectionSynth`, `ClarinetSynth`, `WindSynth`, `SitarSynth`, `BowedSynth`, `PluckHarpSynth`, `DrawbarOrganSynth`, `ElectricPianoSynth`, `PianoModelSynth` |
| `src/vibewhl/instruments/aquanode_drums.py` (15) | `Acid303Synth`, `Drum808Synth`, `Drum909Synth`, `AquaDrumkitSynth`, `CoveGrooveSynth`, `DrumResynthesizerSynth`, `DrumMorpherSynth`, `GrainFreezeSynth`, `GranulateSynth`, `FrequencyDrawerSynth`, `SampleFoundrySynth`, `MultipartSamplerSynth`, `RawDataSynth`, `SlicerSynth`, `PhraseMakerSynth` |

### 1.3 Modular Graph Engine, MIDI FX (8), Audio FX & Spectral Suite (83 + `EcoSee`) & Palettes
- **Modular & CV (`src/vibewhl/core/aquanode_modular.py`)**: `AquanodeModularPatch`, `SkewLFO`, `DrawLFO`, `RandomSweep`, `DXEnvelope`, `DXPitchEG`, `AnalogEG`, `CurveCV`, `SlewLimiter`, `PitchQuantizer`, `SampleAndHold`, `StateMorph`.
- **MIDI FX (`src/vibewhl/core/midi_fx.py`)**: `note_adder`, `midi_bloom`, `midi_rain`, `midi_stamp`, `note_random`, `super_midi`, `euclid_seq`, `step_seq`.
- **Reverbs & Delays (`src/vibewhl/fx/aquanode_reverb_delay.py`, 15)**: `AquatonReverb`, `BloomReverb`, `SmoothHall`, `ShimmerReverb`, `SpringerReverb`, `SpringTank`, `ADelaySR`, `DubEcho`, `TapeEcho`, `MultibandDelay`, `FreeDelay`, `BeatRepeat`, `BeatStretcher`, `AudioStretcher`, `ChorusVerb83`.
- **Filters, EQs & Convolution (`src/vibewhl/fx/aquanode_filters_eq.py`, 22)**: `BandpassModulator`, `AutoMorphEQ`, `FlowEQ`, `FullFilter`, `PlayableEQ`, `PitchControlEQ`, `PitchLockFilter`, `CenterComb`, `CombFilterStereo`, `EqualLoudness`, `FilterTableEQ`, `Graphic7EQ`, `ProgramEQ`, `ResonanceSuppressor`, `WarmLadder`, `AquaFilter`, `PanFilter`, `ResonateBank`, `ModalBody`, `CepstralIR`, `IRConvolve`, `IRForge`.
- **Distortion, Modulation, Glitch & Dynamics (`src/vibewhl/fx/aquanode_mod_dynamics.py`, 32)**: `ClipPreserve`, `SplineFolder`, `NyquistFolder`, `ClipFold`, `SRReduce`, `NoiseExciter`, `LiquidChorus`, `AquaChorus`, `PhorestPhaser`, `StereoPhaser`, `Circulator`, `Ensemble`, `Rotary`, `TapeWobble`, `TapElectric`, `QuadratureStereo`, `TapeStop`, `Stutter`, `Reverser`, `TranceGate`, `VocodeBank`, `AlphaBetaFX`, `VitaFX`, `AnyFM`, `FETComp`, `OptoComp`, `ThreeBandComp`, `SidechainComp`, `PrecisionUtility`, `BandSplitter`, `SineRetuner`, `LivePitchFormant`.
- **Spectral Suite & Bioacoustic Analyzer (`src/vibewhl/fx/aquanode_spectral.py`, 14 + `EcoSee`)**: `SpectralCompare`, `SpectralCompress`, `SpectralEdit`, `SpectralEnhance`, `SpectralFilter`, `SpectralGate`, `SpectralLatency`, `SpectralLock`, `SpectralMorph`, `CepstralMorph`, `SpectralSmoothe`, `SpectralResolve`, `SpectralStereoize`, `SpecDiff`, `EcoSee` (`EcoSeeResult`).
- **Studio Palettes (`src/vibewhl/assembly/aquanode_palettes.py`)**: `AQUANODE_PALETTES`, `get_aquanode_palette`, `list_aquanode_palettes`.

---

## 2. Danja Downspout Ecosystem (Waves 4–5, MIT License, 108 Engines)

| Module | Count | Integrated Classes |
| :--- | :---: | :--- |
| `src/vibewhl/core/downspout_midi.py` | 30 | `ArpgenMidi`, `BassgenMidi`, `CadenceMidi`, `ConductorMidi`, `CounterpointerMidi`, `DriftMidi`, `DrumgenMidi`, `GhostMidi`, `HarmonicAtlasMidi`, `LifeformMidi`, `MarkovMidi`, `MelevolveMidi`, `MelgenMidi`, `MnemosyneMidi`, `OracleMidi`, `PadseqMidi`, `PolymeterMidi`, `SproutMidi`, `WormsMidi`, `XoxoloMidi`, `GaterMidi`, `GremlinDriverMidi`, `GroundMidi`, `LumaMidi`, `MMixMidi`, `MidiScribe`, `MixgenMidi`, `PolyscribeAudioToMidi`, `RetuneMidi`, `SidecarMidi` (27 wired into `MidiFXChain` & `midi_fx_catalog()`) |
| `src/vibewhl/instruments/downspout_physical_drums.py` | 14 | `BoreSynth`, `BubblesSynth`, `CanticleSynth`, `ClatterSynth`, `DownspoutDrumkitSynth`, `FontanaSynth`, `MokaSynth`, `MonochordSynth`, `PlankSynth`, `QuartetSynth`, `SyrinxSynth`, `ThumperSynth`, `TopsSynth`, `WheelhouseSynth` |
| `src/vibewhl/instruments/downspout_synths.py` | 14 | `BasilicoSynth`, `CampioneSynth`, `FathomSynth`, `FloozySynth`, `GenieSynth`, `GremlinSynth`, `MagnetoSynth`, `MosaicSynth`, `PaddySynth`, `PrattSynth`, `SnatchSynth`, `StrataSynth`, `TrajectorySynth`, `TuneySynth` |
| `src/vibewhl/fx/downspout_space_time.py` | 17 | `AmboFX`, `BoxFX`, `ChoraleFX`, `FrescoFX`, `HeavyverbFX`, `LightverbFX`, `LoopdelayFX`, `OrbitFX`, `OrchidFX`, `ResonanceGardenFX`, `RiftFX`, `SpenseFX`, `SpindownFX`, `SplayFX`, `TrioFX`, `WhirligigFX`, `DamianoFX` |
| `src/vibewhl/fx/downspout_filters_spectral.py` | 17 | `BassopsFX`, `BeardsFX`, `InfraFX`, `InterleaverFX`, `KeyframeFX`, `LadderFX`, `MouthFX`, `OctetFX`, `PrismFX`, `QuefrencyFX`, `QuneFX`, `SieveFX`, `SinevoxFX`, `TiltFX`, `VoxmodFX`, `ZmorphFX`, `SilkenFX` |
| `src/vibewhl/fx/downspout_dynamics_mix.py` | 17 | `ChipperFX`, `EnergiseFX`, `GateFX`, `GlueFX`, `GristFX`, `GuardianFX`, `HelterskelterFX`, `NamFX`, `PaunchladFX`, `PrimefoldFX`, `SkreamFX`, `SpliffFX`, `TreatmentFX`, `EMixFX`, `PMixFX`, `TMixFX`, `ScopeAnalyzer` (`ScopeResult`) |

---

## 3. SWTD Audio Ecosystem (Waves 6–8, MPL-2.0 & GPL-3.0, 105 Engines)

| Module | Count | Integrated Classes (Source Repo & License) |
| :--- | :---: | :--- |
| `src/vibewhl/instruments/swtd_physical.py` | 12 | `PequodSynth` (`PEQUOD`, MPL-2.0), `HeisseLuftSynth` (`HEISSE-LUFT`, MPL-2.0), `HeiligsBlechleSynth` (`HEILIGS-BLECHLE`, MPL-2.0), `HeilandzackSynth` (`HEILANDZACK`, MPL-2.0), `FluegelschlagSynth` (`FLUEGELSCHLAG`, MPL-2.0), `PustekuchenSynth` (`PUSTEKUCHEN`, MPL-2.0), `NachteuleSynth` (`NACHTEULE`, MPL-2.0), `GrainPianoSynth` (`GRAIN_PIANO`, GPL-3.0), `SaitensprungSynth` (`SAITENSPRUNG`, MPL-2.0), `WuestenwindSynth` (`WUESTENWIND`, MPL-2.0), `TrauerklossSynth` (`TRAUERKLOSS`, MPL-2.0), `SandmanSynth` (`SANDMAN`, MPL-2.0) |
| `src/vibewhl/instruments/swtd_drums.py` | 14 | `DichtDrumSynth` (`DICHT`, MPL-2.0), `HexerDrumSynth` (`HEXER`, MPL-2.0), `MFFranzbrDrumSynth` (`MFFRANZBR`, MPL-2.0), `CollapseDrumSynth` (`COLLAPSE`, MPL-2.0), `DrumfruitSynth` (`DRUMFRUIT`, GPL-3.0), `HexenkesselDrumSynth` (`HEXENKESSEL`, MPL-2.0), `HD0815DrumSynth` (`HD-0815`, MPL-2.0), `DampfDrumSynth` (`DAMPF`, MPL-2.0), `Pilsner23DrumSynth` (`PILSNER-23`, MPL-2.0), `T000RDrumSynth` (`T000R`, MPL-2.0), `HerzrasenDrumSynth` (`HERZRASEN`, MPL-2.0), `EndegelaendeDrumSynth` (`ENDEGELAENDE`, MPL-2.0), `DauerwelleDrumSynth` (`DAUERWELLE`, MPL-2.0), `SixMachinesDrumSynth` (`6_MACHINES`, GPL-3.0) |
| `src/vibewhl/instruments/swtd_synths_analog.py` | 17 | `PapageiSynth`, `VorspielSynth`, `Ar5chSynth`, `HeulsuseSynth` (GPL-3.0), `GargoyleSynth` (GPL-3.0/MPL-2.0), `Ba55Synth` (GPL-3.0/MPL-2.0), `OberbuergermeisterSynth`, `DoppelkopfSynth`, `BrutkastenSynth`, `PonyhofSynth`, `Stablo9000Synth`, `DiggatoniSynth`, `SzpiegSynth`, `GelenkbusfahrerSynth`, `Fr4nkySynth`, `MatratzeSynth`, `Problem6Synth` |
| `src/vibewhl/instruments/swtd_synths_poly.py` | 17 | `CruiseSynth`, `Solarium23ASynth`, `SaunaSynth`, `DrohneSynth`, `HolzwegSynth`, `UBootSynth`, `Suedpol1ASynth`, `ReevesSynth`, `F1veSynth`, `PipapoSynth`, `GalaSh1tSynth`, `HolymolySynth`, `TreegoneSynth`, `HydrateSynth`, `HartermistSynth`, `Konsequent37Synth`, `UlisDmnaSynth` |
| `src/vibewhl/instruments/swtd_synths_digital.py` | 17 | `FikhStSynth`, `JdNeinSynth`, `Dr34mlessSynth`, `SchultzSynth`, `Problem10Synth`, `Problem12Synth`, `UnfassbarMSynth`, `SuperGemeinSynth`, `SuperlovaSynth`, `KirreSynth`, `Yr1998Synth`, `OaseSynth`, `MonsunSynth`, `OffworldSynth`, `StrangerSynth`, `InsertCoinSynth` (GPL-3.0), `ChordRunSynth` (GPL-3.0) |
| `src/vibewhl/fx/swtd_fx_space_color.py` | 13 | `KornkreisFX` (`KORNKREIS`), `SchallRaumFX` (`SCHALL-RAUM`), `ReplikantFX` (`REPLIKANT`), `TimezoneFX` (`TIMEZONE`), `SchlafwagenFX` (`SCHLAFWAGEN`), `BandsalatFX` (`BANDSALAT`), `TiefgarageFX` (`TIEFGARAGE`), `BreitwandFX` (`BREITWAND`), `DoppelgaengerFX` (`DOPPELGAENGER`), `KarussellFX` (`KARUSSELL`), `SchluckaufFX` (`SCHLUCKAUF`), `GlanzstueckFX` (`GLANZSTUECK`), `SchattenmannFX` (`SCHATTENMANN`) — all MPL-2.0 |
| `src/vibewhl/fx/swtd_fx_dynamics_drive.py` | 13 | `DreckschleuderFX` (`DRECKSCHLEUDER`), `KlebstoffFX` (`KLEBSTOFF`), `BlutdruckFX` (`BLUTDRUCK`), `GewaltenteilungFX` (`GEWALTENTEILUNG`), `FaustschlagFX` (`FAUSTSCHLAG`), `EndstationFX` (`ENDSTATION`), `HellseherFX` (`HELLSEHER`), `ZahnarztFX` (`ZAHNARZT`), `FettnapfFX` (`FETTNAPF`), `WachhundFX` (`WACHHUND`), `TuersteherFX` (`TUERSTEHER`), `LuftpumpeFX` (`LUFTPUMPE`), `Pump3FX` (`PUMP3`) — all MPL-2.0 |
| `src/vibewhl/core/swtd_control.py` | 2 | `T0x1cSequencer` (`T0X1C`, MPL-2.0, wired as `MidiFXChain.t0x1c()`), `V0ltControl` (`V0LT`, MPL-2.0, 8-jack Eurorack CV generator) |

---

## 4. Explicit Exclusions

| Item | Ecosystem | Reason Excluded |
| :--- | :--- | :--- |
| `plugins/sam` | `danja/downspout` | Unclear upstream license on underlying speech synthesis heritage. |
| Binary `.vst3` / `.au` / `.lv2` / `.dll` / `.so` builds | All 3 ecosystems | `vibewhl` is strictly pure-Python / `uv`-packaged with zero native plugin binaries or GUI/X11 dependencies. |
| Hardware-only MIDI/USB/network hubs (`P0RT4L`, `SYNC0P`, `BR41NROD`, `D4WN` host shell) | `swtdr34mz-afk` | Desktop launcher / hardware-port clock-bridge / DAW host utilities outside headless Python DSP rendering. |

---

## 5. Quick Python Usage Examples

### Aquanode Soundscapes & Modular Patch
```python
from vibewhl.core import AquanodeModularPatch, NoteEvent, SkewLFO, Timeline
from vibewhl.instruments import DX7Synth
from vibewhl.fx import ShimmerReverb

# Clean-room DX7 synth + ShimmerReverb
synth = DX7Synth(patch="aquatic_epiano")
buf = synth.render(
    [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=100)],
    timeline=Timeline(bpm=120.0),
)
wet = ShimmerReverb(decay_s=3.5, shimmer_amount=0.45)(buf)

# Modular CV graph
patch = AquanodeModularPatch()
lfo = SkewLFO(rate_hz=1.2, shape="triangle")
patch.add_node("lfo", lambda _ins, n: lfo.generate(n), signal_kind="cv")
```

### Danja Downspout MIDI, Synths & FX
```python
from vibewhl.core import MidiFXChain, NoteEvent, Timeline
from vibewhl.instruments import BubblesSynth
from vibewhl.fx import HeavyverbFX, ScopeAnalyzer

notes, _cc, _pb = MidiFXChain(seed=42).arpgen(pattern="up_down").cadence().process(
    [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
)
buf = BubblesSynth(mode="stream").render(notes, timeline=Timeline(bpm=120.0))
wet = HeavyverbFX(decay_s=4.5, mix=0.4)(buf)
report = ScopeAnalyzer().analyze(wet)
```

### SWTD Audio Synths, FX, `T0X1C` & `V0LT`
```python
from vibewhl.core import T0x1cSequencer, Timeline, V0ltControl
from vibewhl.instruments import Problem6Synth
from vibewhl.fx import EndstationFX, Pump3FX, TimezoneFX

# T0X1C generative chord progression -> Problem6Synth -> TimezoneFX -> Pump3FX -> EndstationFX
notes = T0x1cSequencer(mode="chord", progression="i_vi_iv_v", bars=2, seed=7).generate()
pad = Problem6Synth().render(notes, timeline=Timeline(bpm=124.0))
pad = TimezoneFX(era="sternstaub", x_amount=0.45)(pad)
pad = Pump3FX(shape="pump", depth=0.75, bpm=124.0)(pad)
master = EndstationFX(preset="streaming")(pad)

# V0LT 8-jack Eurorack CV generation
cv_jacks = V0ltControl(armed=True, root_note=48).render_jacks(48000, notes=notes)
```
