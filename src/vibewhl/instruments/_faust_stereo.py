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


FAUST_MASTER_BUS_DEF = (
    "_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0)"
    " * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));\n"
    "_master_bus(l0, r0) = (l * gr : _soft_lim), (r * gr : _soft_lim)\n"
    "with {\n"
    '    _ph = hslider("poly_headroom", 1.0, 0.05, 1.0, 0.001);\n'
    "    l = (l0 * _ph) : fi.dcblocker;\n"
    "    r = (r0 * _ph) : fi.dcblocker;\n"
    "    pk_env = max(abs(l), abs(r)) : an.amp_follower_ud(0.001, 0.08);\n"
    "    pk = max(max(abs(l), abs(r)), pk_env);\n"
    "    gr = select2(pk > 0.72, 1.0,"
    " (0.72 + 0.16 * ma.tanh((pk - 0.72) / 0.16)) / max(1e-6, pk));\n"
    "};\n"
    "effect = _master_bus;"
)


def with_master_bus(dsp_code: str) -> str:
    """Append the shared DC-blocking, stereo-linked dynamic master bus effect to a DSP string."""
    return dsp_code.rstrip() + "\n" + FAUST_MASTER_BUS_DEF + "\n"
