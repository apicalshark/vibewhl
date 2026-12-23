# Architecture Decision Records (`docs/adr/`)

This directory records key architectural decisions for `vibewhl`. Existing ADR numbers are immutable because source code comments (such as `src/vibewhl/__init__.py` referencing ADR 0005) and specifications link to them directly.

> **Note on ADR 0004:** Number `0004` was intentionally skipped during early development and is left reserved rather than renumbering ADRs `0005`–`0010`.

| ADR | Title | Status |
| :--- | :--- | :--- |
| [0001](0001-canonical-48khz-stereo-float32-buffer.md) | Canonical 48 kHz Stereo float32 AudioBuffer | Accepted |
| [0002](0002-vendored-meltysynth-over-pypi-sf2.md) | Vendor MIT py-meltysynth Instead of Requiring a PyPI SF2 Package | Superseded by [ADR 0010](0010-dual-backend-soundfont-fluidsynth-and-meltysynth.md) |
| [0003](0003-brickwall-limiter-and-two-pass-lufs-mastering.md) | BrickwallLimiter and Two-Pass LUFS Mastering with 8x True-Peak Verification | Accepted |
| `0004` | *(Skipped / reserved — not assigned to preserve downstream ADR references)* | Skipped |
| [0005](0005-dawdreamer-llvm-import-order.md) | Import dawdreamer Before numba and librosa to Prevent Linux LLVM SIGSEGV | Accepted |
| [0006](0006-mixing-console-and-convolution-reverb.md) | studio console-Inspired Mixing Console & Stereo Convolution Reverb | Accepted |
| [0007](0007-pure-python-sfz-and-curated-cinema-banks.md) | Pure-Python SFZ Multi-Sample Engine & Curated Cinema Sound Banks | Accepted |
| [0008](0008-python-first-session-and-hybrid-playlist.md) | Python-First Session Model & Hybrid FL-Inspired Playlist | Accepted |
| [0009](0009-world-music-primitives-and-dawproject-interchange.md) | Three-Pillar World Music Primitives & Open `.dawproject` Interchange | Accepted |
| [0010](0010-dual-backend-soundfont-fluidsynth-and-meltysynth.md) | Dual-Backend SoundFont Engine (`fluidsynth` + Vendored `py-meltysynth`) | Accepted |
