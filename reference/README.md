# `vibewhl` Research Reference Library

Primary-source technical research gathered before implementation. All API signatures, wheel matrices, and DSP constraints in `SPEC.md` trace back to these documents.

| Document | Scope | Key Takeaways |
| :--- | :--- | :--- |
| [dsp-and-fx-stack.md](./dsp-and-fx-stack.md) | `dawdreamer`, `pedalboard`, `pyloudnorm`, `soxr`, `librosa` | Use `BrickwallLimiter(true_peak=True)` (not `Limiter`), import `dawdreamer` before `numba`/`librosa`, pin `librosa>=0.11.0,<1.0`, use 2-pass LUFS (`±0.15 LU`) + 8× `soxr` `VHQ` BS.1770 dBTP check |
| [instruments-and-sf2.md](./instruments-and-sf2.md) | `py-meltysynth`, SF2 alternatives, permissive `.sf2` URLs, Faust synths & SFX | `meltysynth` is not on PyPI—vendor `sinshu/py-meltysynth` (MIT) and pass `array("f")`; default SoundFont `GeneralUser-GS.sf2`; polyphonic Faust requires `effect = _, _;`, `add_midi_note` velocity `0..127`, `pm.ks` (no `pm.pluck`) |
