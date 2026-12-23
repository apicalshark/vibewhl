# BrickwallLimiter and Two-Pass LUFS Mastering with 8x True-Peak Verification

## Status
Accepted

`vibewhl.fx.master` uses `pedalboard.BrickwallLimiter(ceiling_db=..., true_peak=True)` inside an iterative gain-staging loop targeting `±0.15 LU`, followed by an independent 8× `soxr` (`384 kHz`, `VHQ`) ITU-R BS.1770 true-peak guard enforcing `<= -1.0 dBTP` whenever the 4× `VHQ` peak is within `0.25 dB` of the ceiling (skipping the redundant 8× pass only on quiet signals whose 4× peak is already more than `0.25 dB` below ceiling), matching `Session.render` post-master checks and `AudioAnalyzer.analyze`.

## Considered Options

- **`pedalboard.Limiter`**: Wraps JUCE's `dsp::Limiter`, applies automatic makeup gain, and always hard-clips at `0 dBFS`—its `threshold_db` parameter is not an output ceiling, causing guaranteed true-peak violations.
- **Single-pass `gain_db = target_lufs - current_lufs` before limiting**: Transient limiting reduces post-limiter integrated loudness, systematically undershooting the `±0.15 LU` target on percussive material.
- **4× `soxr` (`192 kHz`) final true-peak verification**: Can under-read inter-sample peaks near Nyquist compared to 8× oversampling (ITU-R BS.1770 Annex 2); 4× is retained only inside the fast inner bisection loop, while final mastering verification, post-master checks, and audio analysis all standardize on 8× `VHQ`.

## Consequences

- Mastering takes 2–4 fast DSP passes (milliseconds on typical stems) and deterministically satisfies both loudness (`±0.15 LU`) and broadcast/streaming true-peak (`<= -1.0 dBTP` at 8× `VHQ`) ceilings consistently across mastering and analysis reports.
