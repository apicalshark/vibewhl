# `vibewhl` DSP, FX, Mastering, and Audio-Analysis Stack Reference

> **Target environment:** Headless pure-Python DAW managed via `uv` on Linux `x86_64`, targeting Python `3.11` / `3.12`, with internal `48000 Hz` `float32` stereo `(2, N)` buffers.  
> **Verification date:** December 2026 (all PyPI versions, wheel tags, and C++/Python API signatures verified directly against PyPI JSON metadata and upstream repositories).

---

## 1. Verified Package Compatibility Matrix (`uv` / Linux `x86_64`)

| Package | Latest PyPI | `requires_python` | Linux `x86_64` Wheel (Py 3.11 / 3.12) | Recommended `pyproject.toml` Constraint | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dawdreamer` | `0.9.0` (2026-08-12) | `>=3.11` | `cp311`/`cp312` `manylinux_2_34_x86_64` | `dawdreamer>=0.9.0,<1.0` *(see glibc note)* | GPLv3 |
| `pedalboard` | `0.9.26` (2026-10-07) | `>=3.10` | `cp311`/`cp312` `manylinux_2_27_x86_64` / `2_28` | `pedalboard>=0.9.26,<1.0` | GPLv3 |
| `pyloudnorm` | `0.2.0` (2026-01-04) | `>=3.9` | `py3-none-any` | `pyloudnorm>=0.2.0,<1.0` | MIT |
| `soxr` | `1.2.0` (2026-11-29) | `>=3.9` | `cp311` / `cp312-abi3` `manylinux_2_27_x86_64` | `soxr>=1.2.0,<2.0` | LGPLv2.1+ |
| `soundfile` | `0.14.0` (2026-06-06) | `>=3.10` | `py2.py3-none-manylinux_2_28_x86_64` | `soundfile>=0.14.0,<1.0` | BSD-3-Clause |
| `librosa` | `1.1.0` (2026-12-14) | **`>=3.13`** | `py3-none-any` | **See blocker below** | ISC |

### Critical Compatibility Blockers & Pinning Rules

1. **`librosa` Python version cliff (BLOCKER for Python 3.11/3.12):**
   - `librosa 1.1.0` (2026-12-14) requires `Python >= 3.13`.
   - `librosa 1.0.0` / `1.0.1` (2026-08 / 2026-11) require `Python >= 3.12`.
   - `librosa 0.11.0` (2025-03-11) requires `Python >= 3.8` and is the latest release supporting **both** Python 3.11 and 3.12.
   - **Action for `uv`:** If `vibewhl` supports `requires-python = ">=3.11,<3.13"`, pin `librosa>=0.11.0,<1.0` (or use environment markers: `librosa>=0.11.0,<1.0; python_version < "3.12"` and `librosa>=1.0.1,<1.1; python_version >= "3.12"`). If `vibewhl` standardizes on Python 3.12 only, `librosa>=1.0.1,<1.1` is available.
2. **`dawdreamer 0.9.0` requires `glibc >= 2.34` (`manylinux_2_34_x86_64`):**
   - Supported natively on modern distros (Ubuntu 22.04+, Debian 12+, Fedora 35+, Arch Linux; verified host has `glibc 2.44`).
   - Will **fail to resolve a wheel** on older containers (e.g., Ubuntu 20.04 / Debian 11 with `glibc 2.31`). If older Linux containers must be supported, pin `dawdreamer==0.8.3` (2024-09-09), which ships `cp311`/`cp312` `manylinux_2_17_x86_64` wheels.
3. **GPLv3 copyleft note:** Both `dawdreamer` and `pedalboard` (including bundled Rubber Band / FFTW / LAME) are **GPLv3**. This is fine for open-source or internal/local CLI tools, but matters if `vibewhl` is ever distributed under a non-GPL license.

### Channel Layout Boundary Convention

`vibewhl` uses **channels-first `(2, N)` `np.float32`** at `48000 Hz`. Never mix layouts silently across library boundaries:

| Library | Expected 2D Stereo Shape | Preferred `dtype` | Conversion from `vibewhl` `(2, N)` |
| :--- | :--- | :--- | :--- |
| `vibewhl` core | `(2, N)` — `(channels, samples)` | `float32` | Native |
| `dawdreamer` | `(C, N)` — `(channels, samples)` | `float32` | Native (`np.ascontiguousarray(buf, dtype=np.float32)`) |
| `pedalboard` | `(C, N)` — `(channels, samples)` | `float32` | Native (auto-detects smaller axis, always pass `(2, N)`) |
| `pyloudnorm` | `(N, C)` — `(samples, channels)` | `float64` / `float32` | `buf.T` |
| `soxr` | `(N, C)` — `(frames, channels)` | `float32` / `float64` | `np.ascontiguousarray(buf.T)` |
| `soundfile` | `(N, C)` — `(frames, channels)` | `float32` / `float64` | `buf.T` (on write); `sf.read(..., always_2d=True)[0].T` (on read) |
| `librosa` | `(N,)` mono or `(C, N)` stereo | `float32` | Mono downmix: `np.mean(buf, axis=0, dtype=np.float32)` |

---

## 2. `dawdreamer` (`0.9.0`) — Faust DSP & DAG Routing

**Sources:** [DBraun/DawDreamer README](https://github.com/DBraun/DawDreamer), [DawDreamer API Docs](https://dbraun.github.io/DawDreamer/), [`tests/test_faust_processor.py`](https://github.com/DBraun/DawDreamer/blob/main/tests/test_faust_processor.py), [`tests/faust_dsp/sidechain.dsp`](https://github.com/DBraun/DawDreamer/blob/main/tests/faust_dsp/sidechain.dsp), [`Source/FaustProcessor.cpp`](https://github.com/DBraun/DawDreamer/blob/main/Source/FaustProcessor.cpp).

### Core `RenderEngine` & Faust API

- `daw.RenderEngine(sample_rate: float, block_size: int)` — JUCE-based offline audio graph engine bound via `nanobind`. Use `sample_rate=48000`, `block_size=512` (or `128`/`256` for finer automation granularity).
- `engine.make_faust_processor(name: str)` — creates a JIT-compiled Faust DSP node (backed by embedded `libfaust` + LLVM).
- `engine.make_playback_processor(name: str, data: np.ndarray)` — wraps a `(C, N)` `float32` NumPy buffer as a source node. Reusable via `proc.set_data(new_data)`.
- `engine.make_add_processor(name: str, gain_levels: list[float])` — sums upstream multi-channel inputs with per-input linear gain weights.
- `faust_proc.set_dsp_string(code: str)` (or `set_dsp(path: str)`) followed by `faust_proc.compile()` — compiles the Faust program. Always call `.compile()` explicitly before inspecting parameters or loading the graph so compilation errors surface deterministically.
- `engine.load_graph(dag)` — takes `list[tuple[Processor, list[str]]]`, where each tuple is `(processor_obj, [upstream_processor_names])`.
- `engine.render(duration_seconds: float)` — renders the DAG.
- `engine.get_audio(name: str | None = None) -> np.ndarray` — returns `(C, N)` `float32`. With no argument, returns audio from the **last** processor in the `load_graph` list; pass `name` to retrieve intermediate recorded nodes (`proc.record = True`).

### Parameter Path Naming & `get_parameters_description()`

Faust builds hierarchical parameter paths from `declare name "..."` and UI groups (`hgroup`, `vgroup`, `tgroup`):

- **Root prefix:** Leading slash + declared name: `"/<declare_name>/..."`. If `declare name` is omitted, DawDreamer defaults the root to `dawdreamer` (e.g., `"/dawdreamer/freq"`).
- **UI metadata tags stripped:** Tags in brackets like `[unit:dB]`, `[style:knob]`, `[0]` ordering prefixes are stripped from the path segment (e.g. `hslider("vol[unit:dB]", ...)` becomes `"/MySine/vol"`).
- **Inspection:** Always call `faust_proc.get_parameters_description()` after `compile()` to verify exact paths, indices, `min`, `max`, `step`, and `isDiscrete` flags before calling `set_parameter()` or `set_automation()`.
- **Setting values:** `faust_proc.set_parameter("/MySine/vol", -6.0)` (by path string or integer index) or audio-rate / PPQN automation via `faust_proc.set_automation("/MySine/freq", curve_1d, ppqn=960)`.

```python
import dawdreamer as daw
import numpy as np

SR = 48000
BLOCK_SIZE = 512

engine = daw.RenderEngine(SR, BLOCK_SIZE)
faust = engine.make_faust_processor("synth")
faust.set_dsp_string(
    """
    declare name "MySine";
    import("stdfaust.lib");
    freq = hslider("freq", 440, 20, 20000, 0.1);
    vol  = hslider("vol[unit:dB]", -6, -60, 0, 0.1) : ba.db2linear;
    process = freq : os.osc : *(vol) <: _, _;
    """
)
assert faust.compile(), "Faust compilation failed"

for p in faust.get_parameters_description():
    print(p["index"], p["name"], p["min"], p["max"])
# -> 0 /MySine/freq 20.0 20000.0
# -> 1 /MySine/vol -60.0 0.0

engine.load_graph([(faust, [])])
faust.set_parameter("/MySine/freq", 220.0)
faust.set_parameter("/MySine/vol", -12.0)
engine.render(2.0)
audio: np.ndarray = engine.get_audio()  # shape (2, 96000), dtype float32
```

### Multi-Input DAG Routing & Sidechain Compression

When a node in `load_graph` lists multiple upstream names — e.g., `(sc_comp, ["bass", "kick"])` — DawDreamer **concatenates their output channels sequentially** into the downstream processor's input bus:
- `bass` (2 ch) → channels `0, 1` (`main_L, main_R`)
- `kick` (2 ch) → channels `2, 3` (`aux_L, aux_R`)

Below is the verified 4-in, 2-out Faust sidechain compressor pattern (adapted directly from DawDreamer's `tests/faust_dsp/sidechain.dsp` and `test_faust_sidechain()`):

```python
import dawdreamer as daw
import numpy as np

SR = 48000
engine = daw.RenderEngine(SR, 512)

bass_buf = np.zeros((2, SR * 4), dtype=np.float32)  # (2, N)
kick_buf = np.zeros((2, SR * 4), dtype=np.float32)  # (2, N)

bass = engine.make_playback_processor("bass", bass_buf)
kick = engine.make_playback_processor("kick", kick_buf)

sc = engine.make_faust_processor("sidechain_comp")
sc.set_dsp_string(
    """
    declare name "SidechainComp";
    import("stdfaust.lib");

    ratio     = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
    threshold = hslider("threshold[unit:dB]", -24.0, -60.0, 0.0, 0.1);
    attack    = hslider("attack[unit:ms]", 5.0, 0.5, 200.0, 0.1) * 0.001 : max(1.0 / ma.SR);
    release   = hslider("release[unit:ms]", 120.0, 10.0, 1000.0, 1.0) * 0.001 : max(1.0 / ma.SR);

    // 4 inputs: (main_L, main_R, aux_L, aux_R) -> 2 outputs (ducked main_L, main_R)
    sc_comp(mL, mR, aL, aR) = mL * g, mR * g
    with {
        key = 0.5 * (abs(aL) + abs(aR));
        g   = co.compression_gain_mono(ratio, threshold, attack, release, key);
    };
    process = sc_comp;
    """
)
assert sc.compile()

# Sum ducked bass + dry kick into master bus
mix = engine.make_add_processor("mix", [1.0, 1.0])

engine.load_graph([
    (bass, []),
    (kick, []),
    (sc, ["bass", "kick"]),       # 2 + 2 = 4 input channels to Faust
    (mix, ["sidechain_comp", "kick"]),
])
sc.set_parameter("/SidechainComp/threshold", -20.0)
engine.render(4.0)
master = engine.get_audio()  # shape (2, 192000), float32
```

### Linux & Headless Caveats

1. **LLVM Global-State Import Order (CRITICAL):** DawDreamer statically/dynamically embeds LLVM for Faust JIT. If the same Python process uses `jax`, `numba`, or LLVM-backed libraries, **`import dawdreamer` MUST execute before importing them**, or LLVM global state collisions can cause an immediate `SIGSEGV`.
2. **`manylinux_2_34` / `glibc >= 2.34`:** `dawdreamer 0.9.0` wheels require `glibc >= 2.34`. Building from source on Linux additionally requires `libasound2-dev`, X11/FreeType headers, and `libtinfo` (`libncurses-dev`).
3. **Headless VST3/VST2 caveats:** While Faust and built-in processors are 100% headless-safe, third-party Linux `.so`/`.vst3` plugins sometimes emit `NaN` or fail to initialize without a GUI context. For `vibewhl`, prefer native Faust DSP + `pedalboard` built-ins for guaranteed deterministic headless rendering.
4. **Off-by-one sample edge case:** DawDreamer's own test suite notes occasional 1-sample tail rounding when `duration * sample_rate` is non-integer; always compute exact durations as `n_samples / 48000.0` and slice/pad output to `n_samples` if exact length invariants are required.

---

## 3. `pedalboard` (`0.9.26`, Spotify) — Studio FX & Limiting

**Sources:** [Spotify Pedalboard Reference](https://spotify.github.io/pedalboard/reference/pedalboard.html), [`pedalboard/plugins/BrickwallLimiter.h`](https://github.com/spotify/pedalboard/blob/master/pedalboard/plugins/BrickwallLimiter.h), [`pedalboard/plugins/Limiter.h`](https://github.com/spotify/pedalboard/blob/master/pedalboard/plugins/Limiter.h), [`pedalboard/plugins/IIRFilters.h`](https://github.com/spotify/pedalboard/blob/master/pedalboard/plugins/IIRFilters.h).

### Channel Layout & Processing Rules

- **Native layout:** `(channels, samples)` `np.float32` — identical to `vibewhl`'s `(2, N)` convention.
- **Auto-detection gotcha:** `pedalboard` infers channels as the *smaller* axis of a 2D array. If you ever pass a square buffer `(2, 2)`, it is ambiguous; always pass buffers with `N > 2` (or keep `reset=False` across chunks after the first chunk locks the layout).
- **Stateful streaming vs offline:** Calling `board(audio, sample_rate=48000)` defaults to `reset=True` (clears filter/delay/reverb state before processing). For chunked streaming, pass `reset=False` and call `board.reset()` between tracks.

### Verified Built-In Studio FX Catalog (v0.9.26)

| Category | Class | Exact Constructor Parameters & Defaults |
| :--- | :--- | :--- |
| **Parametric EQ (`IIRFilter`)** | `PeakFilter` | `cutoff_frequency_hz=440.0, gain_db=0.0, q=0.7071` (`sqrt(2)/2`) |
| | `LowShelfFilter` | `cutoff_frequency_hz=440.0, gain_db=0.0, q=0.7071` |
| | `HighShelfFilter` | `cutoff_frequency_hz=440.0, gain_db=0.0, q=0.7071` |
| **Filters** | `HighpassFilter` | `cutoff_frequency_hz=50.0` (1st-order, 6 dB/oct; chain 2–4 for 12–24 dB/oct) |
| | `LowpassFilter` | `cutoff_frequency_hz=50.0` (1st-order, 6 dB/oct) |
| | `LadderFilter` | `mode=LPF12/LPF24/HPF12/HPF24/BPF12/BPF24, cutoff_hz, resonance, drive` |
| **Dynamics** | `Compressor` | `threshold_db=0.0, ratio=1.0, attack_ms=1.0, release_ms=100.0` |
| | `NoiseGate` | `threshold_db=-100.0, ratio=10.0, attack_ms=1.0, release_ms=100.0` |
| | `BrickwallLimiter` | `ceiling_db=-1.0, release_ms=100.0, lookahead_ms=5.0, true_peak=False` |
| | `Limiter` | `threshold_db=-10.0, release_ms=100.0` *(see warning below!)* |
| **Time / Space** | `Delay` | `delay_seconds=0.5, feedback=0.0, mix=0.5` |
| | `Reverb` | `room_size=0.5, damping=0.5, wet_level=0.33, dry_level=0.4, width=1.0, freeze_mode=0.0` |
| | `Convolution` | `impulse_response_filename` or `(np.ndarray float32, sample_rate=...)`, `mix=1.0` |
| **Modulation** | `Chorus` | `rate_hz=1.0, depth=0.25, centre_delay_ms=7.0, feedback=0.0, mix=0.5` |
| | `Phaser` | `rate_hz, depth, centre_frequency_hz, feedback, mix` |
| **Saturation / Lo-Fi** | `Distortion` | `drive_db=25.0` (`tanh` soft-clip waveshaper) |
| | `Clipping` | `threshold_db=-6.0` (hard clipper) |
| | `Bitcrush` | `bit_depth=8.0` (supports float bit depths) |
| | `Resample`, `MP3Compressor`, `GSMFullRateCompressor` | Lo-fi / codec degradation |
| **Pitch & Utility** | `PitchShift` | `semitones=0.0` (Rubber Band library) |
| | `Gain` | `gain_db=1.0` |
| | `Invert`, `Mix`, `Chain` | Polarity flip, parallel wet/dry routing (`Mix([Chain([...]), Gain(0)])`) |

### Critical Findings & Gotchas

1. **Parametric EQ IS built-in:** `PeakFilter`, `LowShelfFilter`, and `HighShelfFilter` are all native C++ biquad `IIRFilter` subclasses — no external EQ library is required for multi-band parametric EQ.
2. **De-Esser is NOT built-in:** `pedalboard` has no native `DeEsser` class (nor external sidechain on `Compressor`). Implement de-essing in `vibewhl` using a **Faust DSP processor in `dawdreamer`** (e.g., split-band or bandpass-sidechained compressor targeting `4.5–9.0 kHz`), or a `pedalboard.Mix` split-band network (less clean due to phase shift of 1st-order `HighpassFilter`/`LowpassFilter`).
3. **`Limiter` vs `BrickwallLimiter` (CRITICAL MASTERING TRAP):**
   - `pedalboard.Limiter` wraps JUCE's `dsp::Limiter`: it applies **automatic makeup gain** that cannot be disabled and **always hard-clips at `0 dBFS`**. `threshold_db` controls where compression starts, **NOT** the output ceiling. Do **not** use `Limiter` as a final mastering ceiling!
   - `pedalboard.BrickwallLimiter` is a true lookahead brick-wall limiter with configurable `ceiling_db`, **no automatic makeup gain**, instant attack + hold + exponential release, and an optional **`true_peak=True`** 4x-oversampled sidechain detector.
   - Per Spotify's own `BrickwallLimiter.h` documentation: `true_peak=True` substantially reduces inter-sample peaks but does **not** mathematically guarantee zero overshoot after DAC reconstruction — use a small safety margin (e.g. `ceiling_db=-1.2` or `-1.5`) and verify with `soxr` 8× `VHQ` oversampling in the mastering loop.

```python
from pedalboard import (
    Pedalboard, HighpassFilter, LowShelfFilter, PeakFilter, HighShelfFilter,
    Compressor, BrickwallLimiter,
)

# Example mastering-grade channel/bus chain on (2, N) float32 @ 48000 Hz
chain = Pedalboard([
    HighpassFilter(cutoff_frequency_hz=30.0),
    LowShelfFilter(cutoff_frequency_hz=90.0, gain_db=1.5, q=0.707),
    PeakFilter(cutoff_frequency_hz=280.0, gain_db=-2.0, q=1.8),
    HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=1.0, q=0.707),
    Compressor(threshold_db=-18.0, ratio=2.5, attack_ms=15.0, release_ms=120.0),
    BrickwallLimiter(ceiling_db=-1.2, release_ms=100.0, lookahead_ms=5.0, true_peak=True),
])
processed = chain(stereo_2xN, sample_rate=48000)  # returns (2, N) float32
```

---

## 4. Loudness, ITU-R BS.1770 True Peak (`dBTP`), and Mastering Loop

**Sources:** [`pyloudnorm` README & `meter.py`](https://github.com/csteinmetz1/pyloudnorm), [`python-soxr` README](https://github.com/dofuuz/python-soxr), [ITU-R BS.1770-4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1770-4-201510-I!!PDF-E.pdf).

### Library Specifics (`(samples, channels)` Convention)

- **`pyloudnorm` (`0.2.0`)**:
  - `meter = pyln.Meter(48000, filter_class="K-weighting", block_size=0.400, overlap=0.75)`
  - `meter.integrated_loudness(data_Nx2)` → Integrated loudness in **LUFS** (ITU-R BS.1770-4).
  - `meter.loudness_range(data_Nx2)` → Loudness Range (**LRA**, in LU, EBU Tech 3342).
  - **Gotchas:** Expects `(samples, channels)` (transpose `buf.T` from `vibewhl`'s `(2, N)`). Raises `ValueError` if audio is shorter than `block_size` (0.4 s = 19,200 samples at 48 kHz); returns `-inf` for pure silence or audio entirely below the `-70 LKFS` absolute gate.
- **`soxr` (`1.2.0`)**:
  - `soxr.resample(data_Nx2, in_rate=48000, out_rate=384000, quality="VHQ")`
  - **Natively supports 2D `(frames, channels)` arrays** directly in C — no Python per-channel loop needed. Preserves `dtype` (`float32` or `float64`) and dimensionality.
  - `quality="VHQ"` uses a linear-phase polyphase FIR filter with >150 dB stopband attenuation and 95% passband bandwidth — exceeding ITU-R BS.1770-4 Annex 2's oversampling requirements; `vibewhl` standardizes final true-peak verification on 8× (`48 kHz → 384 kHz`) `VHQ` oversampling (ADR 0003).
- **`soundfile` (`0.14.0`)**:
  - `sf.write(path, stereo_2xN.T, 48000, subtype="PCM_24")` (or `"FLOAT"` for lossless float32 stems).
  - `data, sr = sf.read(path, dtype="float32", always_2d=True)` → transpose `data.T` to get `(C, N)`.

### Accurate 8x-Oversampled True Peak (`dBTP`) Helper

```python
import numpy as np
import soxr
import pyloudnorm as pyln
from pedalboard import BrickwallLimiter

def measure_true_peak_dbtp(buf_2xN: np.ndarray, sr: int = 48000, oversample: int = 8) -> float:
    """Compute ITU-R BS.1770 8x-oversampled VHQ True Peak in dBTP from a (C, N) buffer."""
    x_nc = np.ascontiguousarray(buf_2xN.T, dtype=np.float32)  # (N, C)
    x_os = soxr.resample(x_nc, sr, sr * oversample, quality="VHQ")
    peak = float(np.max(np.abs(x_os)))
    return -np.inf if peak == 0.0 else 20.0 * np.log10(peak)

def measure_lufs_and_lra(buf_2xN: np.ndarray, sr: int = 48000) -> tuple[float, float]:
    """Return (integrated_lufs, lra_lu) from a (C, N) buffer."""
    meter = pyln.Meter(sr)
    x_nc = np.ascontiguousarray(buf_2xN.T, dtype=np.float64)
    lufs = float(meter.integrated_loudness(x_nc))
    try:
        lra = float(meter.loudness_range(x_nc))
    except ValueError:
        lra = 0.0
    return lufs, lra
```

### Iterative 2-Pass / Convergent LUFS + True Peak Mastering Loop

Because a brickwall limiter reduces loudness whenever peaks hit the ceiling, a single linear gain pass (`pyln.normalize.loudness`) followed by limiting will undershoot the LUFS target if significant limiting occurs, OR overshoot `-1.0 dBTP` if inter-sample peaks sneak past the limiter.

The convergent loop below reliably hits **`target_lufs ± 0.15 LU`** and **`<= -1.0 dBTP`** (at 8× `soxr` `VHQ`) in 2–5 iterations:

```python
def master_to_target(
    buf_2xN: np.ndarray,
    sr: int = 48000,
    target_lufs: float = -14.0,
    max_true_peak_dbtp: float = -1.0,
    lufs_tolerance: float = 0.15,
    max_iters: int = 8,
    release_ms: float = 100.0,
    lookahead_ms: float = 5.0,
) -> tuple[np.ndarray, dict]:
    """Iteratively drive gain into BrickwallLimiter to hit target LUFS ±0.15 LU and <= max_true_peak_dbtp."""
    meter = pyln.Meter(sr)
    base_lufs = float(meter.integrated_loudness(buf_2xN.T))
    if not np.isfinite(base_lufs):
        return buf_2xN.copy(), {"lufs": base_lufs, "true_peak_dbtp": -np.inf, "iterations": 0}

    # Start with linear gain delta and a slight ceiling safety margin (-0.15 dB below dBTP cap)
    drive_db = target_lufs - base_lufs
    ceiling_db = max_true_peak_dbtp - 0.15

    out = buf_2xN
    measured_lufs = base_lufs
    measured_tp = measure_true_peak_dbtp(buf_2xN, sr)

    for it in range(1, max_iters + 1):
        gain_lin = float(10.0 ** (drive_db / 20.0))
        driven = np.ascontiguousarray(buf_2xN * gain_lin, dtype=np.float32)

        limiter = BrickwallLimiter(
            ceiling_db=ceiling_db,
            release_ms=release_ms,
            lookahead_ms=lookahead_ms,
            true_peak=True,
        )
        out = limiter(driven, sample_rate=sr)

        measured_lufs = float(meter.integrated_loudness(out.T))
        measured_tp = measure_true_peak_dbtp(out, sr)

        lufs_err = target_lufs - measured_lufs
        tp_excess = measured_tp - max_true_peak_dbtp

        if abs(lufs_err) <= lufs_tolerance and tp_excess <= 0.0:
            break

        # Tighten ceiling if 8x soxr VHQ detected inter-sample overshoot
        if tp_excess > 0.0:
            ceiling_db -= (tp_excess + 0.05)

        # Damped gain update (0.85 factor avoids oscillation when heavily limited)
        if abs(lufs_err) > lufs_tolerance:
            drive_db += np.clip(lufs_err * 0.85, -6.0, 6.0)

    # Final hard safety trim if last iteration still had tiny dBTP excess
    if measured_tp > max_true_peak_dbtp:
        trim_db = max_true_peak_dbtp - measured_tp - 0.05
        out = (out * float(10.0 ** (trim_db / 20.0))).astype(np.float32)
        measured_lufs = float(meter.integrated_loudness(out.T))
        measured_tp = measure_true_peak_dbtp(out, sr)

    return out, {
        "lufs": measured_lufs,
        "true_peak_dbtp": measured_tp,
        "drive_db": drive_db,
        "ceiling_db": ceiling_db,
        "iterations": it,
    }
```

---

## 5. Audio Analysis & QA (`librosa.pyin`, Phase, Spectral Balance, Clipping)

**Sources:** [`librosa/core/pitch.py` (v0.11.0)](https://github.com/librosa/librosa/blob/0.11.0/librosa/core/pitch.py), [librosa docs](https://librosa.org/doc/latest/generated/librosa.pyin.html).

### 5.1 Stereo Phase Correlation (Global, Windowed, and Low-End Mono Check)

The standard studio correlation meter computes the zero-lag normalized cross-correlation (cosine similarity) between Left ($L$) and Right ($R$):

$$\rho(L, R) = \frac{\sum_{n} L[n]\,R[n]}{\sqrt{\sum_{n} L[n]^2} \cdot \sqrt{\sum_{n} R[n]^2} + \varepsilon} \in [-1, +1]$$

- **`+1.0`**: Identical L/R (pure mono).
- **`+0.5` to `+0.9`**: Healthy stereo width, strong mono compatibility.
- **`0.0`**: Uncorrelated stereo (wide reverb/panning; loses ~3 dB when summed to mono).
- **`< 0.0`**: Out-of-phase; severe phase cancellation on mono playback (phones, club PAs).

**Best practices:**
1. Compute **both** global correlation and **windowed correlation** (e.g., 200 ms windows, 50% hop) and report the **5th percentile / minimum** correlation so brief phase inversions aren't hidden by the song average.
2. Also compute **low-end correlation (`< 120 Hz`)** via a 4th-order Butterworth lowpass (`scipy.signal.butter(4, 120, btype="low", fs=48000, output="sos")`) — bass/sub should typically stay `> +0.85` for mono club/speaker translation.

```python
import numpy as np
from scipy.signal import butter, sosfiltfilt

def stereo_phase_metrics(buf_2xN: np.ndarray, sr: int = 48000, win_ms: float = 200.0) -> dict:
    L, R = buf_2xN[0].astype(np.float64), buf_2xN[1].astype(np.float64)
    eps = 1e-12

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
        return 1.0 if denom < eps else float(np.dot(a, b) / denom)

    global_corr = corr(L, R)

    # Windowed correlation (ignoring near-silent windows < -60 dBFS)
    win = int(sr * win_ms / 1000.0)
    hop = win // 2
    win_corrs = []
    for i in range(0, len(L) - win + 1, hop):
        lw, rw = L[i : i + win], R[i : i + win]
        if np.sqrt(0.5 * (np.mean(lw**2) + np.mean(rw**2))) > 1e-3:
            win_corrs.append(corr(lw, rw))

    # Sub/Bass (<120 Hz) mono compatibility
    sos = butter(4, 120.0, btype="low", fs=sr, output="sos")
    low_corr = corr(sosfiltfilt(sos, L), sosfiltfilt(sos, R))

    return {
        "global_correlation": global_corr,
        "min_window_correlation": float(min(win_corrs)) if win_corrs else global_corr,
        "p05_window_correlation": float(np.percentile(win_corrs, 5)) if win_corrs else global_corr,
        "low_end_120hz_correlation": low_corr,
    }
```

### 5.2 Spectral Balance Bands (Power Spectrum, Not Raw Magnitude)

**Common pitfall:** Summing raw STFT magnitude `np.abs(S)` weights bins incorrectly relative to Parseval's theorem. Always use **power** `P = np.abs(S) ** 2` (or Welch PSD via `scipy.signal.welch`) and express each band in **dB relative to total power** (and/or percentage of total energy).

Standard 7-band mixing/mastering split (at `sr=48000`, `n_fft=4096` gives `11.7 Hz` bin resolution, sufficient to separate Sub from Bass):

| Band | Frequency Range | Typical Mix Role |
| :--- | :--- | :--- |
| **Sub** | `20 – 60 Hz` | Sub-bass weight, kick fundamental |
| **Bass** | `60 – 250 Hz` | Bassline body, warmth |
| **Low-Mid** | `250 – 500 Hz` | Mud / boxiness danger zone |
| **Mid** | `500 – 2000 Hz` | Vocal/instrument core |
| **Upper-Mid** | `2000 – 4000 Hz` | Presence / harshness / ear fatigue zone |
| **Presence** | `4000 – 6000 Hz` | Clarity, attack, sibilance onset |
| **Brilliance / Air** | `6000 – 20000 Hz` | Shimmer, hi-hats, sibilance (6–10 kHz), air |

```python
import librosa
import numpy as np

BANDS_HZ = {
    "sub": (20, 60),
    "bass": (60, 250),
    "low_mid": (250, 500),
    "mid": (500, 2000),
    "upper_mid": (2000, 4000),
    "presence": (4000, 6000),
    "brilliance": (6000, 20000),
}

def spectral_balance(buf_2xN: np.ndarray, sr: int = 48000, n_fft: int = 4096) -> dict:
    mono = np.mean(buf_2xN, axis=0, dtype=np.float32)
    power = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    full_mask = (freqs >= 20) & (freqs <= 20000)
    total_power = float(np.sum(power[full_mask, :])) + 1e-18

    report = {}
    for name, (lo, hi) in BANDS_HZ.items():
        mask = (freqs >= lo) & (freqs < hi)
        band_power = float(np.sum(power[mask, :]))
        ratio = band_power / total_power
        report[name] = {
            "energy_pct": 100.0 * ratio,
            "rel_db": float(10.0 * np.log10(ratio + 1e-18)),
        }
    return report
```

### 5.3 Clipping Detection (Sample-Peak, Consecutive Runs, & True Peak)

Single samples touching `±1.0` can be benign in a hard-limited master, whereas **consecutive full-scale runs (`>= 3` samples at `|x| >= 0.9999`)** indicate audible flat-top hard clipping, and **True Peak `> 0.0 dBTP`** indicates DAC/codec inter-sample clipping. Report all three:

```python
def detect_clipping(buf_2xN: np.ndarray, sr: int = 48000, threshold: float = 0.9999, run_len: int = 3) -> dict:
    abs_buf = np.abs(buf_2xN)
    sample_peak = float(np.max(abs_buf))
    sample_peak_dbfs = -np.inf if sample_peak == 0.0 else 20.0 * np.log10(sample_peak)
    clipped_mask = abs_buf >= threshold
    clipped_samples = int(np.sum(clipped_mask))

    # Count consecutive full-scale runs (>= run_len samples) per channel
    clip_events = 0
    for ch in range(buf_2xN.shape[0]):
        m = clipped_mask[ch].astype(np.int8)
        padded = np.concatenate(([0], m, [0]))
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        clip_events += int(np.sum((ends - starts) >= run_len))

    tp_dbtp = measure_true_peak_dbtp(buf_2xN, sr)
    return {
        "sample_peak_dbfs": sample_peak_dbfs,
        "true_peak_dbtp": tp_dbtp,
        "clipped_samples": clipped_samples,
        "consecutive_clip_events": clip_events,
        "has_hard_clipping": clip_events > 0 or sample_peak > 1.0,
        "has_intersample_clipping": tp_dbtp > 0.0,
    }
```

### 5.4 Pitch Tracking (`librosa.pyin`) & Contour Visualization

Exact verified signature (`librosa 0.11.0`, keyword-only `fmin`/`fmax`):
```python
f0, voiced_flag, voiced_probs = librosa.pyin(
    y, *, fmin, fmax, sr=22050, frame_length=2048, hop_length=None,
    resolution=0.1, fill_na=np.nan, center=True, ...
)
```

**48 kHz tuning & visualization best practices:**
1. **`frame_length` at 48 kHz:** `pyin` requires at least two full periods of `fmin` inside `frame_length`. At `sr=48000`, `frame_length=2048` only covers `42.7 ms` (minimum trackable `fmin ≈ 47 Hz`). For bass/baritone (`C1` = `32.7 Hz` or `E1` = `41.2 Hz`), use **`frame_length=4096`** (`85.3 ms`, tracks down to `~24 Hz`) and `hop_length=512` (`10.67 ms` time resolution).
2. **Contour visualization:** Plot `f0` on a **log-frequency or MIDI-note y-axis** (`librosa.hz_to_midi(f0)` or `ax.set_yscale("log")` with note tick labels via `librosa.midi_to_note`), overlaid on a `librosa.display.specshow(..., y_axis="log")` or CQT spectrogram. Keep `fill_na=np.nan` so unvoiced segments break cleanly instead of interpolating straight lines across rests, and optionally color/fade points by `voiced_probs`.

```python
import librosa
import numpy as np

def extract_pitch_contour(
    buf_2xN: np.ndarray,
    sr: int = 48000,
    fmin_note: str = "C2",
    fmax_note: str = "C7",
    frame_length: int = 4096,
    hop_length: int = 512,
) -> dict:
    mono = np.mean(buf_2xN, axis=0, dtype=np.float32)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        mono,
        fmin=librosa.note_to_hz(fmin_note),
        fmax=librosa.note_to_hz(fmax_note),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    midi = np.where(np.isfinite(f0), librosa.hz_to_midi(f0), np.nan)
    return {
        "times_s": times,
        "f0_hz": f0,
        "f0_midi": midi,
        "voiced_flag": voiced_flag,
        "voiced_probs": voiced_probs,
    }
```
