# BrickwallLimiter and Two-Pass LUFS Mastering with 4x True-Peak Verification

`vibewhl.fx.master` uses `pedalboard.BrickwallLimiter(ceiling_db=..., true_peak=True)` inside an iterative gain-staging loop targeting `±0.2 LUFS`, followed by an independent 4× `soxr` (`192 kHz`, `VHQ`) ITU-R BS.1770 true-peak check enforcing `<= -1.0 dBTP`.

## Considered Options

- **`pedalboard.Limiter`**: Wraps JUCE's `dsp::Limiter`, applies automatic makeup gain, and always hard-clips at `0 dBFS`—its `threshold_db` parameter is not an output ceiling, causing guaranteed true-peak violations.
- **Single-pass `gain_db = target_lufs - current_lufs` before limiting**: Transient limiting reduces post-limiter integrated loudness, systematically undershooting the `±0.2 LUFS` target on percussive material.

## Consequences

- Mastering takes 2–4 fast DSP passes (milliseconds on typical stems) but deterministically satisfies both loudness (`±0.2 LUFS`) and broadcast/streaming true-peak (`<= -1.0 dBTP`) ceilings.
