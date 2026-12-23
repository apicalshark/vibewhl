# Canonical 48 kHz Stereo float32 AudioBuffer

## Status
Accepted

Every internal `vibewhl` module exchanges audio exclusively as an `AudioBuffer` wrapping a C-contiguous `float32` NumPy array of shape `(2, num_samples)` at `48000` Hz. Mono sources are upmixed and non-48 kHz sources (such as 44.1 kHz SFZ/WAV samples) are resampled via `soxr` at module boundaries.

## Considered Options

- **Channel-last `(N, 2)`**: Matches `soundfile`, `pyloudnorm`, and `soxr`, but forces transposition on every `pedalboard` and `dawdreamer` DSP pass, which dominate the inner audio graph.
- **Dynamic sample rate per track**: Avoids resampling 44.1 kHz sample banks until mixdown, but complicates sample-exact `Timeline` indexing, Faust DSP delay lines, and stem alignment.

## Consequences

- `pedalboard` and `dawdreamer` operate zero-copy on `AudioBuffer.data`.
- Wrappers around `soundfile`, `pyloudnorm`, and `soxr` must explicitly call `buf.to_frames_channels()` / `AudioBuffer.from_frames_channels(...)`.
