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


FAUST_TPT_BANDPASS_DEF = (
    "_tpt_bp4(fl, fh) = fi.svf.hp(lo, 0.70710678) : fi.svf.lp(hi, 0.70710678)\n"
    "with {\n"
    "    nyq = 0.45 * ma.SR;\n"
    "    lo = min(nyq * 0.85, max(20.0, fl));\n"
    "    hi = min(nyq, max(lo * 1.15, fh));\n"
    "};"
)


def with_tpt_bandpass(dsp_code: str) -> str:
    """Append the `_tpt_bp4(fl, fh)` TPT SVF 4th-order bandpass helper to a DSP string."""
    return dsp_code.rstrip() + "\n" + FAUST_TPT_BANDPASS_DEF + "\n"


FAUST_TRUE_STEREO_WIDTH_DEF = (
    "_ms_width_stereo(l, r, w) = (m + s), (m - s)\n"
    "with {\n"
    "    m = 0.5 * (l + r);\n"
    "    raw_s = 0.5 * (l - r);\n"
    "    decor = (m : fi.highpass(1, 180.0)"
    " : fi.allpass_comb(64, 19, 0.5)"
    " : fi.allpass_comb(64, 31, -0.5));\n"
    "    s = raw_s * (2.0 * w) + decor * (0.25 * w);\n"
    "};"
)


def with_true_stereo_width(dsp_code: str) -> str:
    """Append the `_ms_width_stereo(l, r, w)` true-stereo Mid/Side width helper to a DSP string."""
    return dsp_code.rstrip() + "\n" + FAUST_TRUE_STEREO_WIDTH_DEF + "\n"
