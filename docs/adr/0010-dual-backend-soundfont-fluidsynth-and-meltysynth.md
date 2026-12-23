# ADR 0010: Dual-Backend SoundFont Engine (`fluidsynth` + Vendored `py-meltysynth`)

## Status
Accepted

Supersedes [ADR 0002](0002-vendored-meltysynth-over-pypi-sf2.md).

## Context
ADR 0002 established vendored pure-Python `py-meltysynth` (`src/vibewhl/instruments/_vendor/meltysynth.py`) to guarantee zero-system-dependency offline SoundFont2 (`.sf2`) rendering across platforms, and originally envisioned `pyTinySoundFont` as an optional `--extra fast-sf2` accelerator.

In practice, `pyTinySoundFont` proved unmaintained (v0.0.1) and lacked full MIDI channel, CC, and pitch-bend routing needed for expressive multi-channel `.sf2` arrangements. Meanwhile, `pyfluidsynth>=1.4.0` is a pure-Python `ctypes` wheel that installs cleanly via `uv sync` with zero build-time system dependencies, dynamically loading `libfluidsynth` only at runtime if present on the host.

## Decision
1. Implement a dual-backend `SoundFont` engine in `src/vibewhl/instruments/soundfont.py` supporting three explicit backend modes: `backend: Literal["auto", "fluidsynth", "meltysynth"] = "auto"`.
2. Include `pyfluidsynth>=1.4.0` as a core pure-Python dependency in `pyproject.toml` and remove any `fast-sf2` / `pyTinySoundFont` optional extra.
3. In `"auto"` mode (the default), select `"fluidsynth"` when `pyfluidsynth` can load a host `libfluidsynth` shared library (~50× faster C-speed rendering with 7th-order sinc interpolation), and fall back seamlessly to vendored pure-Python `"meltysynth"` when `libfluidsynth` is not present.
4. Retain vendored MIT `sinshu/py-meltysynth` under `src/vibewhl/instruments/_vendor/meltysynth.py` (using `array("f")` + zero-copy `np.frombuffer`) so `vibewhl` remains 100% functional with zero system packages installed.

## Considered Options
- **Vendored `py-meltysynth` only**: Guarantees zero system libraries, but renders large (~200 MB) studio SoundFonts slowly in pure Python.
- **`pyTinySoundFont` (`fast-sf2` extra)**: Unmaintained and lacks full MIDI channel/CC/pitch-bend support; removed from the dependency contract.
- **Requiring system `libfluidsynth` unconditionally**: Violates `vibewhl`'s zero-system-packages portability rule when `libfluidsynth` is absent.

## Consequences
- `uv sync` succeeds on every platform with zero system library build requirements.
- Hosts with `libfluidsynth` automatically get C-speed SoundFont rendering and full MIDI CC/pitch-bend fidelity; hosts without it fall back deterministically to vendored `py-meltysynth`.
- Both backends share a unified `SoundFont` API (`auto`, `fluidsynth`, `meltysynth`) honoring `NoteEvent`, `CCEvent`, `PitchBendEvent`, and `TuningSystem`.
