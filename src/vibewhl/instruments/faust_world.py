"""Faust physical-model, modal, and formant world instruments (Phase 4B).

All presets follow the `vibewhl` Faust DSP contract:
- Polyphonic-compatible (`freq`, `gain`, `gate`, `effect = _soft_lim, _soft_lim;` — transparent below 0.85, soft-knee ceiling at 1.0).
- Pure `stdfaust.lib` (`pm.ks`, `pm.modeFilter`, `fi.resonbp`, `os.*`, `en.*`, `aa.*`).
- Strictly float32-safe, finite, DC-blocked, ear-safe stereo output.
- Registered automatically into `SYNTH_PRESETS` so `Synth("<world_preset>")` works
  seamlessly with `CCEvent`, `PitchBendEvent`, `TuningSystem`, and `param_automation`.
"""

from __future__ import annotations

from vibewhl.instruments._faust_stereo import with_ms_widen, with_tpt_bandpass

# ---------------------------------------------------------------------------
# 1. Plucked Strings (Waveguide / Karplus-Strong + Body Formants)
# ---------------------------------------------------------------------------

_OUD_DSP = with_ms_widen("""
declare name "oud";
import("stdfaust.lib");

freq    = hslider("freq", 220.0, 55.0, 4000.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.24, 0.02, 0.90, 0.01);

// Warm risha plectrum pluck into double-course gut waveguide + pear-shaped wooden body
exc = (no.noise : fi.lowpass(2, 3400.0)) * en.ar(0.0008, 0.009, gate);
ks_len(f) = max(0.01, pm.f2l(f / (1.0 + 0.5 * f / ma.SR)));
len1 = ks_len(freq);
len2 = ks_len(freq * 1.0018);
str = (pm.ks(len1, damping, exc) * 0.65 + pm.ks(len2, damping * 1.08, exc) * 0.35);
body = str * 0.55
     + (str : fi.resonbp(135.0, 3.2, 0.55))
     + (str : fi.resonbp(310.0, 4.0, 0.45))
     + (str : fi.resonbp(780.0, 3.5, 0.25));
out = (body : ma.tanh : fi.dcblocker) * gain * 0.72;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_SITAR_DSP = with_ms_widen("""
declare name "sitar";
import("stdfaust.lib");

freq        = hslider("freq", 220.0, 55.0, 4000.0, 0.01);
gain        = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate        = button("gate");
jawari      = hslider("jawari", 0.55, 0.0, 1.0, 0.01);
drone_level = hslider("drone_level", 0.14, 0.0, 0.5, 0.01);

// Mizrab plectrum pluck + jawari flat-bridge nonlinear shimmer + sympathetic drone
exc = (no.noise : fi.bandpass(2, 600.0, 6800.0)) * en.ar(0.0005, 0.008, gate);
len = max(0.01, pm.f2l(freq / (1.0 + 0.5 * freq / ma.SR)));
str = pm.ks(len, 0.11, exc);
// Jawari bridge buzz via asymmetric harmonic folding + resonant brightness
buzz = (str * (1.0 + jawari * 3.2) : ma.tanh) - str * 0.5;
buzz_flt = ((buzz : fi.resonbp(1850.0, 3.2, 0.75)) + (buzz : fi.resonbp(3600.0, 4.2, 0.45))) * 0.5;
// Sympathetic drone at fundamental & fifth below
drone_env = en.adsr(0.08, 0.4, 0.7, 0.8, gate);
drone = (os.sawtooth(freq * 0.5) * 0.45 + os.sawtooth(freq * 0.75) * 0.35)
        : fi.resonbp(950.0, 4.5, 0.5) * drone_env * drone_level;
sig = (str * 0.65 + buzz_flt * (0.28 + 0.42 * jawari) + drone) : ma.tanh : fi.dcblocker;
out = sig * gain * 0.68;

process = _ms_widen(out, 0.25);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_KOTO_DSP = with_ms_widen("""
declare name "koto";
import("stdfaust.lib");

freq    = hslider("freq", 293.66, 65.0, 5000.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.16, 0.02, 0.85, 0.01);

// Ivory tsume pick excitation + paulownia body resonances
exc = (no.noise : fi.highpass(1, 500.0) : fi.lowpass(2, 7200.0)) * en.ar(0.0004, 0.006, gate);
len = max(0.01, pm.f2l(freq / (1.0 + 0.5 * freq / ma.SR)));
str = pm.ks(len, damping, exc);
body = str * 0.62
     + (str : fi.resonbp(240.0, 3.5, 0.40))
     + (str : fi.resonbp(1450.0, 4.0, 0.32));
out = (body : ma.tanh : fi.dcblocker) * gain * 0.72;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_GUZHENG_DSP = """
declare name "guzheng";
import("stdfaust.lib");

freq    = hslider("freq", 293.66, 65.0, 6000.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.10, 0.01, 0.80, 0.01);

// Bright steel/nylon zither with shimmering long sustain and gentle stereo spread
exc = (no.noise : fi.bandpass(2, 400.0, 8500.0)) * en.ar(0.0003, 0.007, gate);
ks_len(f) = max(0.01, pm.f2l(f / (1.0 + 0.5 * f / ma.SR)));
l_str = pm.ks(ks_len(freq), damping, exc);
r_str = pm.ks(ks_len(freq * 1.0012), damping * 1.05, exc);
body(x) = x * 0.65 + (x : fi.resonbp(290.0, 3.8, 0.35)) + (x : fi.resonbp(2200.0, 4.5, 0.25));
l = (body(l_str) : ma.tanh : fi.dcblocker) * gain * 0.68;
r = (body(r_str) : ma.tanh : fi.dcblocker) * gain * 0.68;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_HARP_DSP = with_ms_widen("""
declare name "harp";
import("stdfaust.lib");

freq    = hslider("freq", 261.63, 40.0, 6000.0, 0.01);
gain    = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.09, 0.01, 0.70, 0.01);

// Finger-plucked concert harp: soft low-passed attack + warm spruce soundboard
exc = (no.noise : fi.lowpass(2, 2600.0)) * en.ar(0.0012, 0.011, gate);
len = max(0.01, pm.f2l(freq / (1.0 + 0.5 * freq / ma.SR)));
str = pm.ks(len, damping, exc);
board = str * 0.68 + (str : fi.resonbp(185.0, 3.0, 0.42)) + (str : fi.resonbp(540.0, 3.2, 0.28));
out = (board : ma.tanh : fi.dcblocker) * gain * 0.72;

process = _ms_widen(out, 0.26);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_ACOUSTIC_GUITAR_DSP = with_ms_widen("""
declare name "acoustic_guitar";
import("stdfaust.lib");

freq    = hslider("freq", 196.0, 55.0, 4000.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.15, 0.02, 0.85, 0.01);

exc = (no.noise : fi.lowpass(2, 4800.0)) * en.ar(0.0006, 0.008, gate);
len = max(0.01, pm.f2l(freq / (1.0 + 0.5 * freq / ma.SR)));
str = pm.ks(len, damping, exc);
// Classic dreadnought air/top/back body modes (~105 Hz, ~210 Hz, ~420 Hz)
body = str * 0.58
     + (str : fi.resonbp(105.0, 4.0, 0.48))
     + (str : fi.resonbp(210.0, 3.6, 0.42))
     + (str : fi.resonbp(420.0, 3.2, 0.25));
out = (body : ma.tanh : fi.dcblocker) * gain * 0.72;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

# ---------------------------------------------------------------------------
# 2. Bowed Strings (Expressive Bow Pressure & Vibrato, CC1/CC11 Ready)
# ---------------------------------------------------------------------------

_ERHU_DSP = with_ms_widen("""
declare name "erhu";
import("stdfaust.lib");

freq         = hslider("freq", 440.0, 130.0, 4000.0, 0.01);
gain         = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate         = button("gate");
bow_pressure = hslider("bow_pressure", 0.55, 0.1, 1.0, 0.01);
vibrato      = hslider("vibrato", 0.35, 0.0, 1.0, 0.01);

env = en.adsr(0.09, 0.18, 0.88, 0.22, gate);
vib_env = en.adsr(0.22, 0.10, 1.0, 0.15, gate);
vib = 1.0 + (0.002 + 0.011 * vibrato) * vib_env * os.osc(5.6);
f = freq * vib;

// Slip-stick bowed harmonic core + subtle bow rosin noise
rosin = (no.noise : fi.bandpass(2, 1200.0, 5200.0)) * 0.045 * bow_pressure;
core = (os.sawtooth(f) * 0.72 + os.triangle(f * 2.0) * 0.22 + rosin)
       : *(0.9 + 0.8 * bow_pressure) : ma.tanh;
// Signature nasal python-skin soundbox formants
body = ((core : fi.resonbp(520.0, 4.0, 0.55)) + (core : fi.resonbp(1080.0, 5.2, 0.85)) + (core : fi.resonbp(2450.0, 5.5, 0.45))) * 0.22 : ma.tanh : fi.dcblocker;
out = body * env * gain * 0.52;

process = _ms_widen(out, 0.22);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_VIOLIN_BOWED_DSP = with_ms_widen("""
declare name "violin_bowed";
import("stdfaust.lib");

freq         = hslider("freq", 440.0, 180.0, 5000.0, 0.01);
gain         = hslider("gain", 0.60, 0.0, 1.0, 0.01);
gate         = button("gate");
bow_pressure = hslider("bow_pressure", 0.55, 0.1, 1.0, 0.01);
vibrato      = hslider("vibrato", 0.30, 0.0, 1.0, 0.01);

env = en.adsr(0.08, 0.15, 0.86, 0.26, gate);
vib_env = en.adsr(0.25, 0.1, 1.0, 0.15, gate);
vib = 1.0 + (0.0015 + 0.0085 * vibrato) * vib_env * os.osc(5.8);
f = freq * vib;

rosin = (no.noise : fi.bandpass(2, 1800.0, 7000.0)) * 0.035 * bow_pressure;
src = (os.sawtooth(f) * 0.78 + os.sawtooth(f * 1.002) * 0.22 + rosin)
      : fi.lowpass(2, 1800.0 + 4800.0 * bow_pressure);
// Violin Helmholtz air (280 Hz), main wood (500 Hz), and bridge hill (2500 Hz)
body = ((src : fi.resonbp(280.0, 3.8, 0.65)) + (src : fi.resonbp(510.0, 4.2, 0.72)) + (src : fi.resonbp(1350.0, 3.5, 0.40)) + (src : fi.resonbp(2550.0, 4.5, 0.55))) * 0.20;
out = (body : ma.tanh : fi.dcblocker) * env * gain * 0.48;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_CELLO_BOWED_DSP = with_ms_widen("""
declare name "cello_bowed";
import("stdfaust.lib");

freq         = hslider("freq", 130.81, 55.0, 6000.0, 0.01);
gain         = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate         = button("gate");
bow_pressure = hslider("bow_pressure", 0.58, 0.1, 1.0, 0.01);
vibrato      = hslider("vibrato", 0.28, 0.0, 1.0, 0.01);

env = en.adsr(0.11, 0.22, 0.88, 0.34, gate);
vib_env = en.adsr(0.28, 0.1, 1.0, 0.18, gate);
vib = 1.0 + (0.0012 + 0.007 * vibrato) * vib_env * os.osc(5.1);
f = freq * vib;

rosin = (no.noise : fi.bandpass(2, 600.0, 3600.0)) * 0.03 * bow_pressure;
src = (os.sawtooth(f) * 0.76 + os.sawtooth(f * 0.9985) * 0.24 + rosin)
      : fi.lowpass(2, 950.0 + 2800.0 * bow_pressure);
// Cello A0 (100 Hz), B1 (195 Hz), bridge resonance (1100 Hz)
body = ((src : fi.resonbp(115.0, 3.2, 0.72)) + (src : fi.resonbp(220.0, 3.8, 0.68)) + (src : fi.resonbp(580.0, 3.4, 0.42)) + (src : fi.resonbp(1150.0, 4.2, 0.38))) * 0.25;
out = (body : ma.tanh : fi.dcblocker) * env * gain * 0.52;

process = _ms_widen(out, 0.25);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

# ---------------------------------------------------------------------------
# 3. Blown Winds (Physical Breath + Tube Resonance + Attack Chiff)
# ---------------------------------------------------------------------------

_SHAKUHACHI_DSP = with_tpt_bandpass(
    with_ms_widen("""
declare name "shakuhachi";
import("stdfaust.lib");

freq    = hslider("freq", 293.66, 110.0, 3200.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
breath  = hslider("breath", 0.42, 0.05, 1.0, 0.01);
vibrato = hslider("vibrato", 0.25, 0.0, 1.0, 0.01);

env = en.adsr(0.065, 0.14, 0.85, 0.22, gate);
chiff_env = en.ar(0.005, 0.075, gate);
vib = 1.0 + 0.006 * vibrato * en.adsr(0.30, 0.1, 1.0, 0.1, gate) * os.osc(4.8);
f = freq * vib;

// Airy bamboo edge-tone chiff + resonant odd-harmonic open pipe
chiff = (no.noise : _tpt_bp4(max(200.0, f * 1.4), min(9500.0, f * 4.5)))
        * (0.22 * chiff_env + 0.08 * env) * breath;
tone = (os.osc(f) * 0.68 + os.osc(f * 2.0) * 0.22 + os.osc(f * 3.0) * 0.12)
       : *(1.0 + 0.4 * breath) : ma.tanh;
pipe = (tone * env + chiff) : fi.lowpass(2, min(12000.0, f * 5.5 + 800.0));
out = (pipe : fi.dcblocker) * gain * 0.66;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")
)

_BANSURI_DSP = with_tpt_bandpass(
    with_ms_widen("""
declare name "bansuri";
import("stdfaust.lib");

freq    = hslider("freq", 329.63, 120.0, 3600.0, 0.01);
gain    = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate    = button("gate");
breath  = hslider("breath", 0.30, 0.05, 1.0, 0.01);
vibrato = hslider("vibrato", 0.30, 0.0, 1.0, 0.01);

env = en.adsr(0.055, 0.12, 0.88, 0.20, gate);
chiff_env = en.ar(0.006, 0.055, gate);
vib = 1.0 + 0.007 * vibrato * en.adsr(0.25, 0.1, 1.0, 0.1, gate) * os.osc(5.2);
f = freq * vib;

air = (no.noise : _tpt_bp4(max(250.0, f * 1.2), min(8500.0, f * 3.8)))
      * (0.14 * chiff_env + 0.05 * env) * breath;
tone = os.osc(f) * 0.76 + os.osc(f * 2.0) * 0.18 + os.triangle(f * 3.0) * 0.06;
out = ((tone * env + air) : ma.tanh : fi.dcblocker) * gain * 0.68;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")
)

_NEY_DSP = with_tpt_bandpass(
    with_ms_widen("""
declare name "ney";
import("stdfaust.lib");

freq    = hslider("freq", 293.66, 110.0, 3200.0, 0.01);
gain    = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate    = button("gate");
breath  = hslider("breath", 0.48, 0.05, 1.0, 0.01);
vibrato = hslider("vibrato", 0.28, 0.0, 1.0, 0.01);

env = en.adsr(0.075, 0.16, 0.84, 0.24, gate);
chiff_env = en.ar(0.008, 0.085, gate);
vib = 1.0 + 0.0065 * vibrato * en.adsr(0.26, 0.1, 1.0, 0.1, gate) * os.osc(5.0);
f = freq * vib;

air = (no.noise : _tpt_bp4(max(250.0, f * 1.5), min(9000.0, f * 5.0)))
      * (0.24 * chiff_env + 0.10 * env) * breath;
tone = (os.osc(f) * 0.60 + os.osc(f * 2.0) * 0.26 + os.osc(f * 3.0) * 0.14)
       : fi.resonbp(min(4500.0, f * 2.1), 2.2, 0.45) + os.osc(f) * 0.45;
out = ((tone * env + air) : ma.tanh : fi.dcblocker) * gain * 0.64;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")
)

_FLUTE_PHYSICAL_DSP = with_tpt_bandpass(
    with_ms_widen("""
declare name "flute_physical";
import("stdfaust.lib");

freq    = hslider("freq", 523.25, 180.0, 4200.0, 0.01);
gain    = hslider("gain", 0.60, 0.0, 1.0, 0.01);
gate    = button("gate");
breath  = hslider("breath", 0.26, 0.05, 1.0, 0.01);
vibrato = hslider("vibrato", 0.25, 0.0, 1.0, 0.01);

env = en.adsr(0.045, 0.10, 0.90, 0.18, gate);
chiff_env = en.ar(0.004, 0.045, gate);
vib = 1.0 + 0.005 * vibrato * en.adsr(0.24, 0.1, 1.0, 0.1, gate) * os.osc(5.4);
f = freq * vib;

chiff = (no.noise : _tpt_bp4(max(400.0, f * 1.5), min(11000.0, f * 4.2)))
        * (0.16 * chiff_env + 0.04 * env) * breath;
tone = os.osc(f) * 0.72 + os.osc(f * 2.0) * 0.20 + os.osc(f * 3.0) * 0.08;
out = ((tone * env + chiff) : ma.tanh : fi.dcblocker) * gain * 0.66;

process = _ms_widen(out, 0.22);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")
)

# ---------------------------------------------------------------------------
# 4. Modal Percussion & Mallet Engines
# ---------------------------------------------------------------------------

_GAMELAN_METALLOPHONE_DSP = """
declare name "gamelan_metallophone";
import("stdfaust.lib");

freq  = hslider("freq", 440.0, 80.0, 4000.0, 0.01);
gain  = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate  = button("gate");
ombak = hslider("ombak", 0.0055, 0.0, 0.02, 0.0005);

// Hard wooden/horn mallet strike exciting bronze bar modes + ombak beating pair
exc = (no.noise : fi.lowpass(2, 6500.0)) * en.ar(0.0004, 0.005, gate) * 0.5;
bar(f0) = exc <: (
    pm.modeFilter(min(18000.0, f0), 2.4, 0.55)
  + pm.modeFilter(min(18000.0, f0 * 2.756), 1.35, 0.30)
  + pm.modeFilter(min(18000.0, f0 * 5.404), 0.65, 0.16)
  + pm.modeFilter(min(18000.0, f0 * 8.933), 0.28, 0.08)
);
l = (bar(freq) : ma.tanh : fi.dcblocker) * gain * 0.65;
r = (bar(freq * (1.0 + ombak)) : ma.tanh : fi.dcblocker) * gain * 0.65;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_GAMELAN_GONG_DSP = with_ms_widen("""
declare name "gamelan_gong";
import("stdfaust.lib");

freq  = hslider("freq", 98.0, 35.0, 1200.0, 0.01);
gain  = hslider("gain", 0.70, 0.0, 1.0, 0.01);
gate  = button("gate");
ombak = hslider("ombak", 2.2, 0.2, 6.0, 0.1);

// Padded beater strike + rich inharmonic bronze gong modal bank + slow ombak shimmer
exc = (no.noise : fi.lowpass(2, 2200.0)) * en.ar(0.003, 0.022, gate) * 0.5;
modes = exc <: (
    pm.modeFilter(min(18000.0, freq), 4.8, 0.60)
  + pm.modeFilter(min(18000.0, freq * 1.52), 3.6, 0.38)
  + pm.modeFilter(min(18000.0, freq * 2.13), 2.8, 0.26)
  + pm.modeFilter(min(18000.0, freq * 2.89), 2.0, 0.18)
  + pm.modeFilter(min(18000.0, freq * 3.74), 1.4, 0.12)
  + pm.modeFilter(min(18000.0, freq * 4.82), 0.9, 0.08)
);
mono = (modes : ma.tanh : fi.dcblocker) * gain * 0.68;
shimmer_l = 0.78 + 0.22 * os.osc(ombak);
shimmer_r = 0.78 - 0.22 * os.osc(ombak * 1.04);

process = _ms_widen(mono, 0.20) : (*(shimmer_l), *(shimmer_r));
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_TABLA_DSP = with_ms_widen("""
declare name "tabla";
import("stdfaust.lib");

freq  = hslider("freq", 196.0, 55.0, 1200.0, 0.01);
gain  = hslider("gain", 0.70, 0.0, 1.0, 0.01);
gate  = button("gate");
decay = hslider("decay", 0.65, 0.15, 2.0, 0.02);

// Loaded syahi membrane: near-harmonic overtone series + subtle strike pitch bend
exc = (no.noise : fi.lowpass(2, 4200.0)) * en.ar(0.0004, 0.006, gate);
pitch_env = en.ar(0.001, 0.035, gate);
f = freq * (1.0 + 0.18 * pitch_env);
head = exc <: (
    pm.modeFilter(min(18000.0, f), decay * 1.0, 0.55)
  + pm.modeFilter(min(18000.0, f * 1.50), decay * 0.78, 0.42)
  + pm.modeFilter(min(18000.0, f * 2.00), decay * 0.62, 0.35)
  + pm.modeFilter(min(18000.0, f * 2.52), decay * 0.40, 0.20)
  + pm.modeFilter(min(18000.0, f * 3.01), decay * 0.25, 0.12)
);
out = (head : ma.tanh : fi.dcblocker) * gain * 0.78;

process = _ms_widen(out, 0.22);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_MRIDANGAM_DSP = with_ms_widen("""
declare name "mridangam";
import("stdfaust.lib");

freq  = hslider("freq", 146.83, 45.0, 900.0, 0.01);
gain  = hslider("gain", 0.72, 0.0, 1.0, 0.01);
gate  = button("gate");
decay = hslider("decay", 0.58, 0.12, 1.8, 0.02);

// Double-headed Carnatic barrel drum: harmonic right head + warm low left thump
exc = (no.noise : fi.lowpass(2, 3600.0)) * en.ar(0.0005, 0.008, gate);
pitch_env = en.ar(0.001, 0.04, gate);
f = freq * (1.0 + 0.15 * pitch_env);
head = exc <: (
    pm.modeFilter(min(18000.0, f * 0.5), decay * 0.45, 0.35)
  + pm.modeFilter(min(18000.0, f), decay * 1.0, 0.58)
  + pm.modeFilter(min(18000.0, f * 2.0), decay * 0.68, 0.36)
  + pm.modeFilter(min(18000.0, f * 3.0), decay * 0.36, 0.20)
  + pm.modeFilter(min(18000.0, f * 4.02), decay * 0.18, 0.10)
);
out = (head : ma.tanh : fi.dcblocker) * gain * 0.78;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_TAIKO_DSP = with_ms_widen("""
declare name "taiko";
import("stdfaust.lib");

freq  = hslider("freq", 75.0, 35.0, 400.0, 0.01);
gain  = hslider("gain", 0.78, 0.0, 1.0, 0.01);
gate  = button("gate");
decay = hslider("decay", 0.85, 0.20, 2.2, 0.02);

// Heavy bachi stick impact: deep membrane pitch drop + woody shell resonance
amp_env = en.ar(0.002, decay, gate);
pitch_env = en.ar(0.001, 0.055, gate);
f = freq * (1.0 + 0.85 * pitch_env);
body = (os.osc(f) * 0.75 + os.osc(f * 1.59) * 0.28 + os.osc(f * 2.14) * 0.14) * amp_env;
stick = (no.noise : fi.bandpass(2, 450.0, 2800.0)) * en.ar(0.0005, 0.018, gate) * 0.45;
out = ((body + stick) : *(1.35) : ma.tanh : fi.dcblocker) * gain * 0.76;

process = _ms_widen(out, 0.25);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_FRAME_DRUM_DSP = with_ms_widen("""
declare name "frame_drum";
import("stdfaust.lib");

freq  = hslider("freq", 110.0, 45.0, 600.0, 0.01);
gain  = hslider("gain", 0.72, 0.0, 1.0, 0.01);
gate  = button("gate");
decay = hslider("decay", 0.48, 0.10, 1.5, 0.02);

// Circular ideal-membrane modes (1.0, 1.594, 2.136, 2.296, 2.917) + finger slap
exc = (no.noise : fi.lowpass(2, 3200.0)) * en.ar(0.0008, 0.009, gate);
head = exc <: (
    pm.modeFilter(min(18000.0, freq), decay, 0.62)
  + pm.modeFilter(min(18000.0, freq * 1.594), decay * 0.68, 0.34)
  + pm.modeFilter(min(18000.0, freq * 2.136), decay * 0.48, 0.22)
  + pm.modeFilter(min(18000.0, freq * 2.917), decay * 0.26, 0.12)
);
out = (head : ma.tanh : fi.dcblocker) * gain * 0.82;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_DJEMBE_DSP = with_ms_widen("""
declare name "djembe";
import("stdfaust.lib");

freq  = hslider("freq", 130.0, 50.0, 700.0, 0.01);
gain  = hslider("gain", 0.72, 0.0, 1.0, 0.01);
gate  = button("gate");
slap  = hslider("slap", 0.35, 0.0, 1.0, 0.01);

// Goblet drum: deep Helmholtz bass + crisp goat-skin slap modes
exc = (no.noise : fi.lowpass(2, 4800.0)) * en.ar(0.0004, 0.007, gate);
pitch_env = en.ar(0.001, 0.032, gate);
f = freq * (1.0 + 0.35 * pitch_env);
head = exc <: (
    pm.modeFilter(min(18000.0, f), 0.38, 0.65)
  + pm.modeFilter(min(18000.0, f * 1.62), 0.24, 0.34)
  + pm.modeFilter(min(18000.0, f * 2.28), 0.16, 0.24)
  + pm.modeFilter(min(18000.0, f * 3.45), 0.09, 0.18 + 0.22 * slap)
);
slap_burst = (no.noise : fi.bandpass(2, 900.0, 5200.0)) * en.ar(0.0003, 0.012, gate) * slap * 0.40;
out = ((head + slap_burst) : ma.tanh : fi.dcblocker) * gain * 0.80;

process = _ms_widen(out, 0.22);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_SANTOOR_DSP = """
declare name "santoor";
import("stdfaust.lib");

freq    = hslider("freq", 392.0, 90.0, 5000.0, 0.01);
gain    = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.08, 0.01, 0.65, 0.01);

// Hammered dulcimer (mezrab): triple-course shimmering metallic strings
exc = (no.noise : fi.bandpass(2, 600.0, 9500.0)) * en.ar(0.0002, 0.005, gate);
ks_len(f) = max(0.01, pm.f2l(f / (1.0 + 0.5 * f / ma.SR)));
s1 = pm.ks(ks_len(freq), damping, exc);
s2 = pm.ks(ks_len(freq * 1.0022), damping * 1.04, exc);
s3 = pm.ks(ks_len(freq * 0.9978), damping * 1.06, exc);
l = ((s1 * 0.50 + s2 * 0.50) : ma.tanh : fi.dcblocker) * gain * 0.66;
r = ((s1 * 0.50 + s3 * 0.50) : ma.tanh : fi.dcblocker) * gain * 0.66;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_YANGQIN_DSP = """
declare name "yangqin";
import("stdfaust.lib");

freq    = hslider("freq", 392.0, 90.0, 5000.0, 0.01);
gain    = hslider("gain", 0.64, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.11, 0.01, 0.70, 0.01);

// Bamboo-hammered Chinese dulcimer: crisp percussive click + dual resonant courses
exc = (no.noise : fi.bandpass(2, 500.0, 8200.0)) * en.ar(0.0002, 0.0045, gate);
ks_len(f) = max(0.01, pm.f2l(f / (1.0 + 0.5 * f / ma.SR)));
s_l = pm.ks(ks_len(freq), damping, exc);
s_r = pm.ks(ks_len(freq * 1.0016), damping * 1.05, exc);
wood = (no.noise : fi.resonbp(2400.0, 5.0, 0.25)) * en.ar(0.0002, 0.004, gate);
l = ((s_l + wood) : ma.tanh : fi.dcblocker) * gain * 0.68;
r = ((s_r + wood) : ma.tanh : fi.dcblocker) * gain * 0.68;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

# ---------------------------------------------------------------------------
# 5. Expressive Morphable Vocal Formant / Choir Engine (a / e / i / o / u)
# ---------------------------------------------------------------------------

_VOCAL_FORMANT_DSP = with_ms_widen("""
declare name "vocal_formant";
import("stdfaust.lib");

freq    = hslider("freq", 220.0, 55.0, 2400.0, 0.01);
gain    = hslider("gain", 0.62, 0.0, 1.0, 0.01);
gate    = button("gate");
vowel   = hslider("vowel", 0.0, 0.0, 4.0, 0.01); // 0=a, 1=e, 2=i, 3=o, 4=u
vibrato = hslider("vibrato", 0.30, 0.0, 1.0, 0.01);

env = en.adsr(0.08, 0.22, 0.86, 0.35, gate);
vib = 1.0 + (0.002 + 0.009 * vibrato) * en.adsr(0.25, 0.1, 1.0, 0.1, gate) * os.osc(5.5);
f = freq * vib;

// Smoothly interpolate F1, F2, F3 across a(0) -> e(1) -> i(2) -> o(3) -> u(4)
v = si.smoo(vowel);
lerp5(v0, v1, v2, v3, v4, x) =
    ba.if(x < 1.0, v0 + (v1 - v0) * x,
    ba.if(x < 2.0, v1 + (v2 - v1) * (x - 1.0),
    ba.if(x < 3.0, v2 + (v3 - v2) * (x - 2.0),
                   v3 + (v4 - v3) * min(1.0, max(0.0, x - 3.0)))));

f1 = lerp5(730.0, 530.0, 270.0, 570.0, 300.0, v);
f2 = lerp5(1090.0, 1840.0, 2290.0, 840.0, 870.0, v);
f3 = lerp5(2440.0, 2480.0, 3010.0, 2410.0, 2240.0, v);

src = os.sawtooth(f) * 0.70 + os.sawtooth(f * 1.003) * 0.30 + (no.noise : fi.bandpass(2, 1500.0, 4500.0)) * 0.025;
formants(x) = (((x : fi.resonbp(f1, 5.5, 0.95)) + (x : fi.resonbp(f2, 7.0, 0.72)) + (x : fi.resonbp(f3, 9.0, 0.42))) * 0.18);
sig = (formants(src) : ma.tanh : fi.dcblocker) * env * gain * 0.56;

process = _ms_widen(sig, 0.25);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_MORPH_CHOIR_DSP = """
declare name "morph_choir";
import("stdfaust.lib");

freq    = hslider("freq", 220.0, 55.0, 2400.0, 0.01);
gain    = hslider("gain", 0.58, 0.0, 1.0, 0.01);
gate    = button("gate");
vowel   = hslider("vowel", 0.0, 0.0, 4.0, 0.01); // 0=a, 1=e, 2=i, 3=o, 4=u
vibrato = hslider("vibrato", 0.35, 0.0, 1.0, 0.01);

env = en.adsr(0.32, 0.45, 0.88, 0.95, gate);
v = si.smoo(vowel);
lerp5(v0, v1, v2, v3, v4, x) =
    ba.if(x < 1.0, v0 + (v1 - v0) * x,
    ba.if(x < 2.0, v1 + (v2 - v1) * (x - 1.0),
    ba.if(x < 3.0, v2 + (v3 - v2) * (x - 2.0),
                   v3 + (v4 - v3) * min(1.0, max(0.0, x - 3.0)))));

f1 = lerp5(730.0, 530.0, 270.0, 570.0, 300.0, v);
f2 = lerp5(1090.0, 1840.0, 2290.0, 840.0, 870.0, v);
f3 = lerp5(2440.0, 2480.0, 3010.0, 2410.0, 2240.0, v);

vib_l = 1.0 + (0.002 + 0.008 * vibrato) * os.osc(5.1);
vib_r = 1.0 + (0.002 + 0.008 * vibrato) * os.osc(5.6);
src_l = os.sawtooth(freq * vib_l) * 0.55 + os.sawtooth(freq * 1.0055 * vib_l) * 0.45;
src_r = os.sawtooth(freq * vib_r) * 0.55 + os.sawtooth(freq * 0.9945 * vib_r) * 0.45;
formants(x) = (((x : fi.resonbp(f1, 5.2, 0.92)) + (x : fi.resonbp(f2, 6.8, 0.70)) + (x : fi.resonbp(f3, 8.5, 0.38))) * 0.22);
l = (formants(src_l) : ma.tanh : fi.dcblocker) * env * gain * 0.48;
r = (formants(src_r) : ma.tanh : fi.dcblocker) * env * gain * 0.48;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

WORLD_SYNTH_PRESETS: dict[str, str] = {
    # Plucked strings
    "oud": _OUD_DSP,
    "sitar": _SITAR_DSP,
    "koto": _KOTO_DSP,
    "guzheng": _GUZHENG_DSP,
    "harp": _HARP_DSP,
    "acoustic_guitar": _ACOUSTIC_GUITAR_DSP,
    # Bowed strings
    "erhu": _ERHU_DSP,
    "violin_bowed": _VIOLIN_BOWED_DSP,
    "cello_bowed": _CELLO_BOWED_DSP,
    # Blown winds
    "shakuhachi": _SHAKUHACHI_DSP,
    "bansuri": _BANSURI_DSP,
    "ney": _NEY_DSP,
    "flute_physical": _FLUTE_PHYSICAL_DSP,
    # Modal percussion & mallets
    "gamelan_metallophone": _GAMELAN_METALLOPHONE_DSP,
    "gamelan_gong": _GAMELAN_GONG_DSP,
    "tabla": _TABLA_DSP,
    "mridangam": _MRIDANGAM_DSP,
    "taiko": _TAIKO_DSP,
    "frame_drum": _FRAME_DRUM_DSP,
    "djembe": _DJEMBE_DSP,
    "santoor": _SANTOOR_DSP,
    "yangqin": _YANGQIN_DSP,
    # Expressive vocal formant / choir
    "vocal_formant": _VOCAL_FORMANT_DSP,
    "morph_choir": _MORPH_CHOIR_DSP,
}
