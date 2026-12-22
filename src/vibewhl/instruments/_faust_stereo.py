"""Shared mono-safe stereo widening helpers for Faust DSP presets."""

from __future__ import annotations

FAUST_MS_WIDEN_DEF = (
    "_ms_widen(x, w) = (m + s), (m - s)\n"
    "with {\n"
    "    m = x;\n"
    "    s = (x : fi.highpass(1, 180.0)"
    " : fi.allpass_comb(64, 19, 0.5)"
    " : fi.allpass_comb(64, 31, -0.5)) * w;\n"
    "};"
)


def with_ms_widen(dsp_code: str) -> str:
    """Append the `_ms_widen(x, w)` Faust helper definition to a DSP string."""
    return dsp_code.rstrip() + "\n" + FAUST_MS_WIDEN_DEF + "\n"
