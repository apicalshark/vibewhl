# Vendor MIT py-meltysynth Instead of Requiring a PyPI SF2 Package

## Status
Superseded by [ADR 0010](0010-dual-backend-soundfont-fluidsynth-and-meltysynth.md)

`vibewhl` vendors `sinshu/py-meltysynth` (single-file MIT pure Python) under `src/vibewhl/instruments/_vendor/meltysynth.py` behind a `SoundFontRenderer` protocol, using `array("f")` buffers wrapped zero-copy with `np.frombuffer` to avoid NumPy scalar boxing overhead.

## Considered Options

- **`meltysynth` from PyPI**: Does not exist on PyPI (HTTP 404).
- **`tinysoundfont` from PyPI**: Unconditionally depends on `pyaudio`, which has no Linux wheels and violates the zero-system-packages constraint (`portaudio19-dev`).
- **`pyfluidsynth`**: Requires system `libfluidsynth` via `apt`/`brew`.
- **`pyTinySoundFont` as sole backend**: Has a fast `abi3` Linux wheel but is unmaintained and lacks full MIDI channel/CC routing; kept only as an optional `--extra fast-sf2` accelerator.

## Consequences

- Zero system dependencies and guaranteed cross-platform `uv sync`.
- Pure-Python rendering is slower than C; stem caching by note-event hash is recommended for long arrangements, and reverb/chorus are delegated to `FXChain` (`pedalboard`) since `py-meltysynth` leaves them unimplemented.
