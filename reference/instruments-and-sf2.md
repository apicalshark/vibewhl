# Instruments, SoundFont2 (SF2), and Procedural Faust Synth/SFX Stack for `vibewhl`

> **Target environment:** Headless pure-Python DAW managed via `uv` on Linux `x86_64`, 48,000 Hz `float32` stereo `(2, N)` NumPy buffers, zero system package installs (`apt`/`brew`).  
> **Verification date:** Live-verified against PyPI JSON API, upstream GitHub repositories (`sinshu/py-meltysynth`, `DBraun/DawDreamer`, `grame-cncm/faustlibraries`, `mrbumpy409/GeneralUser-GS`, `pianobooster/fluid-soundfont`), and OSUOSL mirrors.

---

## 1. SoundFont2 (SF2) Synthesis Engines in Python (Zero System Libraries)

### 1.1 `py-meltysynth` (`sinshu/py-meltysynth`) — Verified Status, API & Gotchas

#### Packaging Gotcha: NOT on PyPI
* **PyPI status:** Neither `meltysynth`, `py-meltysynth`, `pymeltysynth`, nor `melty-synth` exists on PyPI (all return HTTP 404 from `https://pypi.org/pypi/<name>/json`).
* **Upstream source:** [`github.com/sinshu/py-meltysynth`](https://github.com/sinshu/py-meltysynth) (MIT License).
* **Distribution model:** It is a **single self-contained file** (`meltysynth.py`, ~3,915 lines) with zero external dependencies (stdlib only: `array`, `io`, `itertools`, `math`, `enum`, `collections.abc`, `typing`). Because the repo has no `pyproject.toml`/`setup.py` for PyPI, `vibewhl` must either **vendor `meltysynth.py`** directly into the package (permitted under MIT with license notice) or wrap it locally.

#### Exact Public API (Verified from `meltysynth.py`)
```python
import array
import numpy as np
import meltysynth as ms

# 1. Load SoundFont (.sf2 ONLY — does NOT support .sf3 Ogg-compressed SoundFonts)
sf = ms.SoundFont.from_file("GeneralUser-GS.sf2")

# 2. Configure SynthesizerSettings
settings = ms.SynthesizerSettings(48000)  # sample_rate: int
settings.block_size = 64                  # default 64 (valid range checked internally)
settings.maximum_polyphony = 64           # default 64
settings.enable_reverb_and_chorus = False # NOTE: Reverb & Chorus are NOT implemented yet!

synth = ms.Synthesizer(sf, settings)

# 3. Direct MIDI control
# process_midi_message(channel: int, command: int, data1: int, data2: int) -> None
synth.process_midi_message(0, 0xC0, 0, 0) # Program Change on ch 0 -> GM Acoustic Grand Piano
synth.note_on(0, 60, 100)                 # channel (0..15, ch 9 = GM drums), key (0..127), velocity (0..127)
synth.note_off(0, 60)                     # channel, key

# 4. Rendering audio buffers
n_samples = 48000 * 2
# create_buffer(length) returns array("d", itertools.repeat(0, length)) -> float64!
# Prefer array("f") for half the memory + zero-copy NumPy float32 conversion:
left = array.array("f", bytes(4 * n_samples))
right = array.array("f", bytes(4 * n_samples))
synth.render(left, right)                 # signature: render(left, right, offset=None, count=None)

# Zero-copy view into (2, N) float32 stereo buffer:
stereo = np.vstack([
    np.frombuffer(left, dtype=np.float32),
    np.frombuffer(right, dtype=np.float32),
])  # shape: (2, n_samples), dtype: float32

# 5. Standard MIDI File playback via MidiFileSequencer
midi = ms.MidiFile.from_file("song.mid")
seq = ms.MidiFileSequencer(synth)
seq.play(midi, loop=False)                # calls synth.reset() internally
n_midi = int(settings.sample_rate * midi.length)
left = array.array("f", bytes(4 * n_midi))
right = array.array("f", bytes(4 * n_midi))
seq.render(left, right)                   # signature: render(left, right, offset=None, count=None)
```

#### Critical `py-meltysynth` Gotchas
1. **Buffer type & NumPy performance:** `ms.create_buffer(n)` returns `array("d")` (`float64`), typed as `MutableSequence[float]`. Internally, `Synthesizer.render()` copies samples one-by-one in a Python `for` loop (`left[offset + wrote + t] = self._block_left[self._block_read + t]`). Passing a `np.ndarray` directly *works* (it supports `__len__` and `__setitem__`), **but is slower** than `array("f")` or `array("d")` due to per-element NumPy scalar boxing overhead. Use `array("f", bytes(4 * n))` + `np.frombuffer(..., dtype=np.float32)` for zero-copy conversion to `vibewhl`'s `(2, N)` `float32` format.
2. **Pure-Python CPU speed (SEVERE bottleneck):** `py-meltysynth` runs sample-by-sample oscillator interpolation, envelope, and biquad filter math in pure CPython. The author's own README benchmark (rendering the 90 s `flourish.mid` with `TimGM6mb.sf2`) warns: *"It works, but it's slow... Python is notably slower, taking dozens of times longer than the other languages in comparison"* (typically **slower than real-time**, e.g. 2–5× slower than real-time for polyphonic passages in CPython 3.11–3.13). Fine for short 1–4 bar stems or unit tests, **painful for full 3-minute multi-track renders**.
3. **No built-in Reverb or Chorus:** Even though `SynthesizerSettings.enable_reverb_and_chorus` exists as a property, the README Todo confirms **Reverb (`[ ]`) and Chorus (`[ ]`) are unimplemented**. (In `vibewhl`, this is actually acceptable because DawDreamer / Pedalboard / Faust provide superior post-FX reverb and chorus.)
4. **No `.sf3` support:** Only uncompressed `.sf2` files are supported.
5. **Channel 9 = Percussion:** Standard GM percussion channel is `9` (0-indexed; MIDI channel 10), hardcoded via `_PERCUSSION_CHANNEL = 9`.

---

### 1.2 Pure-Wheel (Zero System Library) SF2 Alternatives on PyPI

We audited PyPI (`https://pypi.org/pypi/<pkg>/json`) for Linux `x86_64` pre-compiled wheels that require **no** `apt`/`brew` system libraries (`libfluidsynth`, `portaudio19-dev`, etc.):

| Package | PyPI Version | Native Engine | Linux `x86_64` Wheel? | Dependencies / Gotchas | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`py-meltysynth`** (vendored) | GitHub `main` (not on PyPI) | Pure Python (MIT) | N/A (single `.py` file) | **Zero deps**, works on Python 3.11–3.14+, full MIDI/channel/CC/pitch-bend/program-change support. **Very slow** (pure Python). No `.sf3`, no reverb/chorus. | **Best zero-risk fallback** & deterministic pure-Python baseline. |
| **`pyTinySoundFont`** (`rdb/pytinysoundfont`) | `0.0.1` | C/C++ TinySoundFont (MIT) | **Yes** (`cp32-abi3-manylinux_2_5_x86_64`) | **Zero deps** (`requires_dist: None`), **ABI3 wheel** (works on Python 3.11–3.14+), ~50–100× faster than `py-meltysynth`. **Limitations:** Preset-level API only (`NoteOn(preset_idx, key, vel)`), no higher-level MIDI channel/CC/pitch-bend/sequencer layer (`SF2SynthRT.py`), unmaintained since v0.0.1. | **Not adopted** (unmaintained, lacks full MIDI/CC routing; see ADR 0010). |
| **`tinysoundfont`** (`amberwhitehead/tinysoundfont-pybind`) | `0.3.7` | C++ TinySoundFont via `pybind11` (MIT) | **Yes** (`cp37`–`cp312` `manylinux_2_17_x86_64`; **NO `cp313`/`cp314`!**) | **CRITICAL GOTCHA:** Unconditionally declares `requires_dist: ["pyaudio"]`. `pyaudio==0.2.14` has **zero Linux wheels** on PyPI and fails to compile without `apt install portaudio19-dev`! Also supports `.sf2`/`.sf3`/`.sfo` and full MIDI channel API if installed with `uv` dependency override (Python <=3.12 only). | **Avoid** as default in a zero-system-pkg `uv` project (especially if targeting Python 3.13+), unless explicitly pinning Python 3.12 and stripping `pyaudio` via `uv` `override-dependencies`. |
| **`pyfluidsynth`** | `1.4.0` | `ctypes` wrapper around `libfluidsynth` | Pure-Python wheel (`py3-none-any`), **no bundled `.so`** | Requires system `apt install libfluidsynth3` / `fluidsynth`. Violates zero-system-packages constraint. | **Disqualified** for zero-system-lib stack. |
| **`rustysynth` / `oxisynth` / `sfizz`** | **Not on PyPI** (HTTP 404) | Rust / C++ | None | Only exist as Rust crates (`crates.io`) or C++ libs. Would require maintaining a custom PyO3/maturin wheel. | **Not available** out-of-the-box; future optional Rust extension if needed. |
| **`dawdreamer`** (`SamplerProcessor`) | `0.9.0` | JUCE C++ (GPLv3) | **Yes** (`cp311`–`cp314` `manylinux_2_34_x86_64`) | Built-in `make_sampler_processor(name, np_array)` only plays a single raw PCM buffer (no `.sf2`/`.sfz` parser). `.sf2`/`.sfz` in DawDreamer requires hosting an external VST3 plugin (`make_plugin_processor`). | Use DawDreamer for **Faust synths/SFX & mixing**, not native `.sf2` parsing. |

#### Architectural Recommendation for `vibewhl` SF2 Rendering
1. **Default/Guaranteed Engine:** Vendor `meltysynth.py` (MIT) under `vibewhl/vendor/meltysynth.py` with a thin `SF2Renderer` wrapper using `array("f")` + `np.frombuffer(..., dtype=np.float32)` and a chunked MIDI event dispatcher (`note_on`, `note_off`, `process_midi_message` for program change / CC7 / CC10 / CC64 / pitch bend). It guarantees **100% zero-dependency portability across Python 3.11–3.14**.
2. **C-Speed Acceleration (Implemented — see ADR 0010):** `vibewhl.instruments.soundfont.SoundFont` uses a dual-backend design (`backend="auto" | "fluidsynth" | "meltysynth"`): it automatically selects `pyfluidsynth>=1.4.0` when `libfluidsynth` is available on the host (~50× faster, 7th-order sinc interpolation) and falls back seamlessly to vendored pure-Python `py-meltysynth` when `libfluidsynth` is absent.

---

## 2. Permissive General MIDI (`.sf2`) SoundFonts & Verified HTTPS URLs

All URLs and byte sizes below were **live-verified via `curl -sSIL` (HTTP 200)**.

| SoundFont | Version / Author | License | Size (Exact Bytes) | Verified Direct HTTPS URL | Notes for `assets.py` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`GeneralUser-GS.sf2`** ⭐ **(Recommended Default)** | v2.0.3 (S. Christian Collins) | **GeneralUser GS License v2.0** (Permissive: free for private & commercial music + software redistribution/modification; note disclaimer on legacy community samples) | **30.82 MiB** (`32,319,396` B) | `https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2` | **Best balance of size, quality, and permissiveness.** Full GM + Roland GS bank, excellent acoustic/synth/drum balance, fast 31 MB download, works natively in `meltysynth` and `TinySoundFont`. |
| **`FluidR3_GM.sf2`** ⭐ **(Best Strict-MIT HQ)** | v3.1 (Frank Wen) | **MIT License** | **141.52 MiB** (`148,398,306` B) | `https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2` | Strict OSI-approved **MIT** license. Classic Linux/FluidSynth standard GM bank. Larger download (~142 MB), ideal as an optional `"hq"` profile in `assets.py`. |
| **`MuseScore_General.sf2`** | v0.2 (S. Christian Collins / Frank Wen) | **MIT License** | **205.63 MiB** (`215,614,036` B) | `https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2` | Strict **MIT** license, orchestral/acoustic quality upgrade over FluidR3. Hosted on rock-solid OSUOSL mirror. *(Do NOT download `.sf3` [38.05 MiB] for `meltysynth`, as `.sf3` uses Ogg Vorbis compression.)* |
| **`TimGM6mb.sf2`** | Tim Brechbill (bundled in `pretty-midi`) | **GPLv2** *(NOT CC0/MIT!)* | **5.72 MiB** (`5,994,284` B) | `https://raw.githubusercontent.com/craffel/pretty-midi/main/pretty_midi/TimGM6mb.sf2` | **Tiny (5.7 MB)** and great for fast CI/smoke tests, **but licensed under GPLv2**. Safe for on-demand user download into the resolved `get_assets_dir()` soundbanks directory (do not vendor into an MIT repo). |

> **Note on pure CC0 GM SoundFonts:** There is no widely maintained, complete 128-program + drumkit General MIDI `.sf2` released strictly under CC0 1.0 (most public-domain/CC0 efforts like FreePats cover individual instruments rather than a full GM bank). Among permissive licenses, **`GeneralUser-GS.sf2` (30.8 MiB)** is the best default for quality-per-megabyte, and **`FluidR3_GM.sf2` (141.5 MiB, MIT)** / **`MuseScore_General.sf2` (205.6 MiB, MIT)** are the best strict-OSI-MIT choices.

### `assets.py` Storage & Download Best Practices
* Resolve the soundbanks directory via `vibewhl.assets.get_assets_dir()` 4-step precedence (never user cache directories):
  1. Explicit `assets_dir` / `--dir` argument
  2. `VIBEWHL_ASSETS_DIR` environment variable
  3. Existing project-local `./soundbanks/` directory (if already present)
  4. OS-standard user data directory via `platformdirs` (Linux `~/.local/share/vibewhl/soundbanks`, macOS `~/Library/Application Support/vibewhl/soundbanks`, Windows `%LOCALAPPDATA%\vibewhl\soundbanks`)
* Download atomically to `<filename>.part` with `httpx`/`urllib.request` (following HTTP 302 redirects — required for GitHub Releases like `FluidR3_GM.sf2`), verify SHA-256 (or minimum file size + RIFF/`sfbk` magic header bytes `b"RIFF" ... b"sfbk"`), then `os.replace()` into place.

---

## 3. Faust DSP (`stdfaust.lib`) Patterns for DawDreamer

### 3.1 DawDreamer `FaustProcessor` Mechanics & Critical Gotchas

Verified directly from [`DBraun/DawDreamer/tests/test_faust_poly.py`](https://github.com/DBraun/DawDreamer/blob/main/tests/test_faust_poly.py) and [`polyphonic.dsp`](https://github.com/DBraun/DawDreamer/blob/main/tests/faust_dsp/polyphonic.dsp) (`dawdreamer==0.9.0`, `manylinux_2_34_x86_64` wheels for Python 3.11–3.14):

1. **Polyphonic MIDI vs. Monophonic Parameter Mode:**
   * **Polyphonic Synths (`num_voices > 0`):**
     * Faust DSP **must** declare standard MIDI voice parameters named `freq` (Hz), `gain` (0..1), and `gate` (`button("gate")`).
     * Faust DSP **must** declare a stereo post-voice `effect` (even if pass-through: `effect = _, _;`). Without `effect = _, _;`, DawDreamer's polyphonic wrapper (`Sequencer/DSP1` + `DSP2`) can fail or misroute stereo output.
     * Set `fp.num_voices = 8` (default is `0` = mono), `fp.group_voices = True` (shares non-MIDI synth params across all voices), `fp.dynamic_voices = True`, and `fp.release_length = 0.5` (seconds, must be >= max envelope release to prevent voice stealing/clipping).
     * **MIDI Velocity is `0..127` (int), NOT `0.0..1.0`:**
       ```python
       fp.add_midi_note(midi_note=60, velocity=100, start_time=0.0, duration=0.5)
       # Optional: beats=True interprets start_time/duration in beats using engine.set_bpm(...)
       ```
       DawDreamer internally maps `velocity / 127.0` to Faust's `gain` and `440 * 2**((note-69)/12)` to `freq`.
   * **Monophonic / Procedural SFX (`num_voices = 0`):**
     * Leave `fp.num_voices = 0` (no `effect = _, _;` required).
     * Drive time-evolving SFX either internally via `ba.time / ma.SR` (with `duration` passed as a Faust `hslider` parameter!) or externally via `fp.set_automation("/<Name>/<param>", automation_array)` (sample-rate or `ppqn` grid).
2. **Exact Parameter Paths (`compile()` first!):**
   * Always call `fp.compile()` **after** `set_dsp_string(...)` and setting `num_voices`/`group_voices`, and **before** `get_parameters_description()`, `set_parameter()`, or `set_automation()`.
   * Parameter paths depend on mode and `declare name "SynthName";`:
     * **Mono (`num_voices = 0`):** `/SynthName/cutoff`
     * **Poly (`group_voices = True`, voice param):** `/Sequencer/DSP1/Polyphonic/Voices/SynthName/cutoff`
     * **Poly (`effect` param):** `/Sequencer/DSP2/SynthName/cutoff`
   * **Best practice in `vibewhl`:** Write a small helper `set_faust_param(fp, suffix, value)` that matches `par["name"].endswith("/" + suffix)` from `fp.get_parameters_description()` so code never breaks on Faust group path prefixes.
3. **Output shape & sample rate:** `engine = daw.RenderEngine(48000, 512)` -> `engine.get_audio()` returns a `np.ndarray` of shape `(2, N)` and dtype `float32` — matching `vibewhl`'s native buffer contract directly.

---

### 3.2 Verified `stdfaust.lib` Function Signatures

All signatures verified directly against `grame-cncm/faustlibraries` (`master`):

| Namespace | Function & Exact Signature | Purpose |
| :--- | :--- | :--- |
| `os.` (`oscillators.lib`) | `os.sawtooth(freq)`, `os.osc(freq)` / `os.oscsin(freq)`, `os.triangle(freq)`, `os.square(freq)` | Band-limited / wavetable oscillators |
| `no.` (`noises.lib`) | `no.noise`, `no.pink_noise`, `no.sparse_noise(f0)` | White noise, $1/f$ pink noise, sparse random impulses at avg rate `f0` Hz (ideal for vinyl crackle) |
| `fi.` (`filters.lib`) | `fi.resonlp(fc, Q, gain)`, `fi.resonhp(fc, Q, gain)`, `fi.resonbp(fc, Q, gain)`, `fi.lowpass(N, fc)`, `fi.highpass(N, fc)`, `fi.bandpass(Nh, fl, fu)` | Resonant 2nd-order filters & Butterworth Nth-order filters |
| `ve.` (`vaeffects.lib`) | `ve.moog_vcf(res, fr)` (`res` in `0..1`, `fr` in Hz, stable `< SR/7.6`), `ve.diodeLadder(normFreq, Q)` (`normFreq` in `0..1` = `log10(f/20)/3`, `Q` ~ `0.7..20`), `ve.korg35LPF(normFreq, Q)` | Virtual analog Moog ladder, TB-303 diode ladder, Korg MS-20 filters |
| `en.` (`envelopes.lib`) | `en.adsr(at, dt, sl, rt, gate)`, `en.ar(at, rt, trig)`, `en.asr(at, sl, rt, gate)` | Linear ADSR, percussive AR, and ASR envelopes (times in seconds) |
| `pm.` (`physmodels.lib`) | `pm.f2l(freq)`, `pm.ks(length, damping, excitation)`, `pm.pluckString(stringLength, cutoff, maxFreq, sharpness, gain, trigger)` | Karplus-Strong physical modeling string (`pm.pluck` does **not** exist!) |
| `ba.` (`basics.lib`) | `ba.time`, `ba.sAndH(trig)`, `ba.impulsify(trig)` | Elapsed sample counter (`0, 1, 2, ...`), sample-and-hold, rising-edge impulse |
| `ma.` (`maths.lib`) | `ma.SR`, `ma.PI`, `ma.tanh` | Sample rate (48000.0), $\pi$, soft-clipper saturation |
| `si.` (`signals.lib`) | `si.smoo` | Exponential parameter smoother (prevents zipper noise on automated sliders) |
| `re.` (`reverbs.lib`) | `re.stereo_freeverb(fb1, fb2, damp, spread)`, `re.jpverb(t60, damp, size, early_diff, mod_depth, mod_freq, low, mid, high, lowcut, highcut)` | Stereo reverb for shimmer/pads |

---

### 3.3 Clean DSP Architectures for the 5 Polyphonic Synths

All 5 synths follow the DawDreamer polyphonic contract (`freq`, `gain`, `gate`, stereo output, `effect = _, _;`).

#### 1. `supersaw` (7-Voice Detuned Stereo Supersaw)
* **Architecture:** 7 `os.sawtooth` oscillators symmetrically detuned in cents `[-1.0, -0.66, -0.33, 0.0, +0.33, +0.66, +1.0] * detune_cents` (converted via `pow(2.0, cents / 1200.0)`), alternately panned across L/R for stereo width, summed through a resonant lowpass `fi.resonlp(cutoff, q, 1.0)` with envelope modulation, and shaped by `en.adsr`.
* **Key params:** `detune` (0..50 cents, default 18), `cutoff` (200..16000 Hz), `q` (0.7..6), `attack`, `decay`, `sustain`, `release`.
* **Core DSP snippet:**
  ```faust
  declare name "Supersaw";
  import("stdfaust.lib");
  freq = hslider("freq", 220, 20, 20000, 0.01);
  gain = hslider("gain", 0.5, 0, 1, 0.01);
  gate = button("gate");
  detune = hslider("detune", 18, 0, 60, 0.1) : si.smoo;
  cutoff = hslider("cutoff", 4500, 100, 18000, 1) : si.smoo;
  q = hslider("q", 1.2, 0.5, 8.0, 0.05);
  env = en.adsr(0.01, 0.2, 0.8, 0.35, gate);
  oscL = par(i, 4, os.sawtooth(freq * pow(2, ((i - 1.5) * 0.65 * detune) / 1200.0))) :> _ * 0.25;
  oscR = par(i, 3, os.sawtooth(freq * pow(2, ((i - 1.0) * 0.85 * detune) / 1200.0))) :> _ * 0.33;
  process = (oscL, oscR) : (fi.resonlp(cutoff, q, 1), fi.resonlp(cutoff, q, 1)) : (_ * gain * env, _ * gain * env);
  effect = _, _;
  ```

#### 2. `reese_bass` (Detuned Dual-Saw + Sub + Saturated Lowpass)
* **Architecture:** 2 detuned `os.sawtooth` oscillators (`±detune` cents, creating classic beating/phasing) + 1 clean mono sub `os.osc(freq * 0.5)` (or `freq`), summed -> soft-clipped via `ma.tanh(drive * _)` -> filtered by `ve.moog_vcf(res, cutoff)` (keep `cutoff <= 5500` Hz for stability at 48 kHz) -> mono-centered or subtle stereo chorus in `effect`.
* **Key params:** `detune` (8..35 cents), `sub_mix` (0..1), `drive` (1..6), `cutoff` (120..3000 Hz), `res` (0..0.7).

#### 3. `fm_bell` (2-Operator Inharmonic FM Bell)
* **Architecture:** Classic Chowning FM bell with inharmonic carrier:modulator ratio (`ratio = 1.414` or `3.5` or `2.76`). Modulator index decays faster than carrier amplitude (`modEnv = en.adsr(0.001, mod_decay, 0.0, 0.3, gate)`), feeding `os.osc(freq + mod_index * freq * modEnv * os.osc(freq * ratio))` * `ampEnv`.
* **Key params:** `ratio` (1.0..7.0, default `3.5`), `mod_index` (0.5..10.0, default `4.0`), `mod_decay` (0.05..2.0 s), `release` (0.5..4.0 s).

#### 4. `pluck` (Karplus-Strong / Subtractive Pluck)
* **Architecture (Option A — Physical Modeling):** `pm.ks(pm.f2l(freq), damping, no.noise * en.ar(0.0005, 0.003, gate)) * gain` (note: clamp `freq >= 55` Hz so `pm.f2l(freq)` does not exceed max delay line length).
* **Architecture (Option B — Reliable EDM/Synth Pluck):** `0.7 * os.sawtooth(freq) + 0.3 * os.triangle(freq)` -> `fi.resonlp(200 + env_amt * en.adsr(0.002, decay, 0.0, 0.05, gate), q, 1)` * `en.adsr(0.002, decay * 1.4, 0.0, 0.08, gate) * gain`. Option B has zero delay-line edge cases across all octaves and is ideal for EDM/pop plucks; Option A is great for acoustic/guitar plucks.

#### 5. `acid_303` (TB-303 Diode Ladder Acid Bass)
* **Architecture:** Switchable sawtooth/square (`wave` crossfade `os.sawtooth(freq)` / `os.square(freq)`) -> `ve.diodeLadder(normFreq, Q)` where `normFreq = max(0.0, min(0.95, log10(fc / 20.0) / 3.0))` and `fc = cutoff + env_mod * en.adsr(0.003, decay, 0.0, 0.05, gate)` -> soft overdrive `ma.tanh(drive * _)` -> amp envelope `en.adsr(0.003, 0.15, 0.85, 0.04, gate)`.
* **Key params:** `wave` (0=saw, 1=square), `cutoff` (60..2500 Hz), `env_mod` (0..6000 Hz), `decay` (0.05..1.5 s), `resonance` (`Q` 1..15), `drive` (1..5).

---

### 3.4 Clean DSP Architectures for the 8 Procedural SFX (`num_voices = 0`)

All 8 SFX are **monophonic time-driven processors** (`num_voices = 0`) rendered for `duration` seconds. Define normalized progress `t = min(1.0, (ba.time / ma.SR) / max(0.01, dur))` where `dur = hslider("duration", 2.0, 0.05, 30.0, 0.01)`.

| SFX | Normalized Progress `t` & Core DSP Architecture (`stdfaust.lib`) |
| :--- | :--- |
| **`riser`** | Exponential pitch/filter sweep upward: `no.pink_noise` -> `fi.resonbp(150 * pow(40, t), 4.0, 1)` + layered `os.sawtooth(80 * pow(16, t))` * `0.25`, amplitude envelope `pow(t, 1.5) * (1 - max(0, (t - 0.98) / 0.02))` (2% anti-click fade-out). |
| **`downlifter`** | Inverse of riser: `no.pink_noise` -> `fi.resonlp(10000 * pow(0.015, t), 3.0, 1)` + pitch-falling sub `os.osc(180 * pow(0.2, t)) * 0.3`, amplitude `(1 - t)^1.5 * min(1, t / 0.005)`. |
| **`sub_drop`** | Exponential sine pitch drop (808/cinema boom): `f = f_end + (f_start - f_end) * exp(-t * 6.0)` (e.g. 120 Hz -> 32 Hz), `os.osc(f) : ma.tanh(_ * 1.4)` * `exp(-t * 3.5) * min(1, t / 0.004)`. |
| **`impact`** | Layered transient + low boom + noise tail: (1) sub drop `os.osc(35 + 140 * exp(-t * 25)) * exp(-t * 4)`, (2) filtered noise burst `no.pink_noise : fi.lowpass(2, 6000 * exp(-t * 5) + 200) * exp(-t * 6)`, (3) soft-clipped via `ma.tanh`, stereo-widened with short L/R Haas delay or `re.stereo_freeverb`. |
| **`laser`** | Fast exponential frequency sweep: `os.osc(2400 * exp(-t * 14) + 90)` (optionally light FM `os.osc(f + 0.3*f*os.osc(f*2.1))`), envelope `exp(-t * 5) * min(1, t / 0.002)`. |
| **`wind`** | Ambient howling wind: stereo decorrelated `no.pink_noise` (or two independent `no.noise` filtered to pink) -> 2 parallel `fi.resonbp` filters whose center frequencies drift slowly with low-rate LFOs (`os.osc(0.17)`, `os.osc(0.23)`) between 250–1200 Hz with `Q = 3..6`, smooth fade-in/out. |
| **`vinyl_crackle`** | Authentic lo-fi surface texture: (1) gentle hiss `no.pink_noise : fi.bandpass(2, 1200, 9000) * 0.03`, (2) sparse pops `no.sparse_noise(crackle_rate)` (e.g., `f0 = 12..30` Hz) -> `fi.resonhp(1800, 2.0, 1) * 0.4`, (3) occasional deeper thumps `no.sparse_noise(2.0) : fi.resonbp(400, 2.0, 1) * 0.25`. |
| **`shimmer`** | Ethereal pad/swell: chord of slow-beating `os.osc` / `os.triangle` partials (root, fifth, octave, +2 octaves) -> `re.stereo_freeverb(0.92, 0.5, 0.3, 23)` (or `re.jpverb`), shaped by a symmetric bell swell `sin(ma.PI * t)^2`. |

---

## 4. Citations & Primary Sources

1. **Py-MeltySynth:** `https://github.com/sinshu/py-meltysynth` (`README.md`, `meltysynth.py`, MIT License).
2. **PyPI Package Metadata (live-queried):**
   * `dawdreamer==0.9.0`: `https://pypi.org/pypi/dawdreamer/json`
   * `tinysoundfont==0.3.7`: `https://pypi.org/pypi/tinysoundfont/json` (and `https://github.com/amberwhitehead/tinysoundfont-pybind`)
   * `pyTinySoundFont==0.0.1`: `https://pypi.org/pypi/pyTinySoundFont/json` (and `https://github.com/fynv/pyTinySoundFont`)
   * `pyaudio==0.2.14`: `https://pypi.org/pypi/pyaudio/json` (0 Linux wheels)
3. **SoundFonts (live HTTP 200 verified):**
   * GeneralUser GS v2.0.3: `https://github.com/mrbumpy409/GeneralUser-GS` (`GeneralUser-GS.sf2`, `documentation/LICENSE.txt`)
   * FluidR3_GM v3.1: `https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2` (MIT)
   * MuseScore_General v0.2: `https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/` (`MuseScore_General.sf2`, `MuseScore_General_License.md`, MIT)
   * TimGM6mb: `https://raw.githubusercontent.com/craffel/pretty-midi/main/pretty_midi/TimGM6mb.sf2` (GPLv2)
4. **DawDreamer Faust Polyphony:** `https://github.com/DBraun/DawDreamer/blob/main/tests/test_faust_poly.py`, `https://github.com/DBraun/DawDreamer/blob/main/tests/faust_dsp/polyphonic.dsp`.
5. **Faust Standard Libraries (`stdfaust.lib`):** `https://github.com/grame-cncm/faustlibraries` (`filters.lib`, `oscillators.lib`, `noises.lib`, `envelopes.lib`, `vaeffects.lib`, `physmodels.lib`, `reverbs.lib`, `basics.lib`, `maths.lib`).
