# Vendor MIT py-meltysynth Instead of Requiring a PyPI SF2 Package

## Status
Accepted (extended by [ADR 0012](0012-optional-host-binaries-and-local-preview.md) for opt-in `--extra fluidsynth`)

`vibewhl` vendors `sinshu/py-meltysynth` (single-file MIT pure Python) under `src/vibewhl/instruments/_vendor/meltysynth.py` behind a `SoundFontRenderer` protocol, using `array("f")` buffers wrapped zero-copy with `np.frombuffer` to avoid NumPy scalar boxing overhead.

## Considered Options

- **`meltysynth` from PyPI**: Does not exist on PyPI (HTTP 404).
- **`tinysoundfont` from PyPI**: Unconditionally depends on `pyaudio`, which has no Linux wheels and violates the zero-system-packages constraint (`portaudio19-dev`).
- **`pyfluidsynth` as a core dependency**: Rejected for core because it requires a host `libfluidsynth` shared library; isolated as an explicit opt-in `--extra fluidsynth` accelerator (`backend="fluidsynth"`) per [ADR 0012](./0012-optional-host-binaries-and-local-preview.md).
- **`pyTinySoundFont`**: Has a fast `abi3` Linux wheel but is unmaintained and lacks full MIDI channel/CC routing; not adopted in favor of vendored `py-meltysynth` as the deterministic default and optional `--extra fluidsynth` for C-speed rendering.

## Consequences

- Zero system dependencies and guaranteed cross-platform `uv sync`.
- Pure-Python rendering is slower than C; stem caching by note-event hash is recommended for long arrangements, and reverb/chorus are delegated to `FXChain` (`pedalboard`) since `py-meltysynth` leaves them unimplemented.
