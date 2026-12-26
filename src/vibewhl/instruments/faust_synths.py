"""Polyphonic Faust DSP synthesizers compiled via DawDreamer's bundled libfaust."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import soxr

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.params import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments._faust_stereo import with_ms_widen
from vibewhl.instruments._tuning import resolve_note_hz
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    ParameterSpec,
    extend_for_sustain_seconds,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

_SUPERSAW_DSP = """
declare name "supersaw";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
gain   = hslider("gain", 0.5, 0.0, 1.0, 0.01);
gate   = button("gate");
detune = hslider("detune", 0.012, 0.0, 0.05, 0.001);
cutoff = hslider("cutoff", 4800.0, 200.0, 18000.0, 10.0);

env = en.adsr(0.012, 0.18, 0.72, 0.28, gate);
s0 = os.sawtooth(freq);
s1 = os.sawtooth(freq * (1.0 + detune));
s2 = os.sawtooth(freq * (1.0 - detune));
s3 = os.sawtooth(freq * (1.0 + detune * 1.9));
s4 = os.sawtooth(freq * (1.0 - detune * 1.9));

l = (s0 * 0.35 + s1 * 0.35 + s3 * 0.30) : fi.resonlp(cutoff * (0.4 + 0.6 * env), 1.4, 0.9);
r = (s0 * 0.35 + s2 * 0.35 + s4 * 0.30) : fi.resonlp(cutoff * (0.4 + 0.6 * env), 1.4, 0.9);

process = (l * env * gain * 0.45), (r * env * gain * 0.45);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_REESE_BASS_DSP = """
declare name "reese_bass";
import("stdfaust.lib");

freq   = hslider("freq", 65.4, 20.0, 2000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
detune = hslider("detune", 0.009, 0.0, 0.04, 0.001);
cutoff = hslider("cutoff", 750.0, 80.0, 5000.0, 5.0);
res    = hslider("res", 0.35, 0.0, 0.85, 0.01);

env = en.adsr(0.01, 0.15, 0.85, 0.22, gate);
lfo = os.osc(0.35) * 0.25 + 1.0;
osc_l = (os.sawtooth(freq * (1.0 - detune)) + os.sawtooth(freq * (1.0 + detune)) * 0.8) * 0.45 + os.osc(freq) * 0.35;
osc_r = (os.sawtooth(freq * (1.0 + detune)) + os.sawtooth(freq * (1.0 - detune)) * 0.8) * 0.45 + os.osc(freq) * 0.35;
fr = max(60.0, min(10000.0, cutoff * lfo));

l = osc_l : ve.moog_vcf(res, fr) : aa.tanh1;
r = osc_r : ve.moog_vcf(res, fr) : aa.tanh1;

process = (l * env * gain * 0.55), (r * env * gain * 0.55);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_FM_BELL_DSP = """
declare name "fm_bell";
import("stdfaust.lib");

freq      = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
gain      = hslider("gain", 0.5, 0.0, 1.0, 0.01);
gate      = button("gate");
mod_ratio = hslider("mod_ratio", 2.756, 0.5, 8.0, 0.001);
mod_index = hslider("mod_index", 3.2, 0.0, 12.0, 0.1);

amp_env = en.adsr(0.002, 0.65, 0.12, 0.85, gate);
mod_env = en.adsr(0.001, 0.32, 0.02, 0.30, gate);

mod_l = os.osc(freq * mod_ratio) * freq * mod_index * mod_env;
mod_r = os.osc(freq * (mod_ratio * 1.003)) * freq * mod_index * mod_env;

l = os.osc(max(20.0, freq + mod_l)) * amp_env * gain * 0.5;
r = os.osc(max(20.0, freq + mod_r)) * amp_env * gain * 0.5;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_PLUCK_DSP = with_ms_widen("""
declare name "pluck";
import("stdfaust.lib");

freq    = hslider("freq", 220.0, 40.0, 8000.0, 0.01);
gain    = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.18, 0.01, 0.95, 0.01);

exc = (no.noise : fi.lowpass(2, max(3500.0, freq * 2.0))) * en.ar(0.0005, 0.007, gate) * 0.8;
// KS loop delay is N+0.5 samples; pre-compensate freq so perceived pitch is exact.
len = max(0.01, pm.f2l(freq / (1.0 + 0.5 * freq / ma.SR)));
sig = pm.ks(len, damping, exc) : fi.dcblocker : *(1.4) : ma.tanh : *(0.714) * gain * 0.5;

process = _ms_widen(sig, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_ACID_303_DSP = """
declare name "acid_303";
import("stdfaust.lib");

freq   = hslider("freq", 110.0, 20.0, 4000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 0.22, 0.04, 0.85, 0.01);
envmod = hslider("envmod", 0.45, 0.0, 0.75, 0.01);
res    = hslider("res", 7.5, 0.7, 16.0, 0.1);

amp_env = en.adsr(0.004, 0.18, 0.35, 0.08, gate);
flt_env = en.ar(0.003, 0.22, gate);

osc = os.sawtooth(freq) * 0.7 + os.squareN(4, freq) * 0.3;
norm_f = min(0.92, max(0.03, cutoff + envmod * flt_env));
sig = osc : ve.diodeLadder(norm_f, res) : *(1.6) : aa.tanh1;
out = sig * amp_env * gain * 1.25;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_CINEMA_BRAAAM_DSP = """
declare name "cinema_braaam";
import("stdfaust.lib");

freq   = hslider("freq", 55.0, 20.0, 2000.0, 0.01);
gain   = hslider("gain", 0.7, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 1600.0, 120.0, 10000.0, 10.0);

amp_env = en.adsr(0.08, 0.45, 0.82, 0.90, gate);
flt_env = en.adsr(0.18, 0.60, 0.55, 0.70, gate);
sub = os.osc(freq) * 0.45 + os.osc(freq * 0.5) * 0.25;
s1 = os.sawtooth(freq * 0.994) + os.sawtooth(freq * 1.006);
s2 = os.sawtooth(freq * 2.0 * 0.996) + os.sawtooth(freq * 2.0 * 1.004);
fc = max(80.0, min(14000.0, cutoff * (0.25 + 0.95 * flt_env)));
l = (sub + s1 * 0.32 + s2 * 0.16) : fi.resonlp(fc, 1.8, 0.9) : fi.dcblocker : *(1.7) : ma.tanh;
r = (sub + s1 * 0.30 + s2 * 0.18) : fi.resonlp(fc * 1.03, 1.8, 0.9) : fi.dcblocker : *(1.7) : ma.tanh;

process = (l * amp_env * gain * 0.55), (r * amp_env * gain * 0.55);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_LUSH_PAD_DSP = """
declare name "lush_pad";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 20.0, 10000.0, 0.01);
gain   = hslider("gain", 0.5, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 2200.0, 200.0, 12000.0, 10.0);
detune = hslider("detune", 0.007, 0.0, 0.03, 0.0005);

env = en.adsr(0.35, 0.60, 0.80, 1.10, gate);
lfo = os.osc(0.18) * 0.22 + 1.0;
fc = max(180.0, min(14000.0, cutoff * lfo * (0.45 + 0.55 * env)));
osc_l = (os.sawtooth(freq * (1.0 - detune)) + os.sawtooth(freq * (1.0 + detune * 0.5)) + os.triangle(freq * 0.5) * 0.6) * 0.35;
osc_r = (os.sawtooth(freq * (1.0 + detune)) + os.sawtooth(freq * (1.0 - detune * 0.5)) + os.triangle(freq * 0.5) * 0.6) * 0.35;
l = osc_l : fi.lowpass(2, fc);
r = osc_r : fi.lowpass(2, fc * 1.04);

process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SUB_808_DSP = """
declare name "sub_808";
import("stdfaust.lib");

freq  = hslider("freq", 55.0, 20.0, 1000.0, 0.01);
gain  = hslider("gain", 0.75, 0.0, 1.0, 0.01);
gate  = button("gate");
drive = hslider("drive", 1.35, 1.0, 3.5, 0.05);

amp_env = en.adsr(0.003, 0.45, 0.72, 0.22, gate);
pitch_env = en.ar(0.001, 0.045, gate);
f = freq * (1.0 + 1.6 * pitch_env);
sig = (os.osc(f) * 0.82 + os.triangle(f) * 0.25) : *(drive) : ma.tanh;
out = sig * amp_env * gain * 0.72;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_RHODES_EP_DSP = """
declare name "rhodes_ep";
import("stdfaust.lib");

freq = hslider("freq", 261.63, 20.0, 8000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");

amp_env = en.adsr(0.004, 1.20, 0.25, 0.45, gate);
tine_env = en.ar(0.001, 0.14, gate);
mod = os.osc(freq * 7.0) * freq * (0.4 + 2.8 * gain) * tine_env;
body = os.osc(max(20.0, freq + mod)) * 0.75 + os.osc(freq * 2.0) * 0.18 * tine_env;
trem_l = 0.85 + 0.15 * os.osc(4.2);
trem_r = 0.85 - 0.15 * os.osc(4.2);

process = (body * amp_env * gain * trem_l * 0.6), (body * amp_env * gain * trem_r * 0.6);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_WARM_LEAD_DSP = """
declare name "warm_lead";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 20.0, 12000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 3600.0, 300.0, 14000.0, 10.0);

amp_env = en.adsr(0.018, 0.22, 0.78, 0.25, gate);
flt_env = en.adsr(0.015, 0.28, 0.45, 0.25, gate);
vib = 1.0 + 0.0035 * os.osc(5.4);
f = freq * vib;
osc = os.sawtooth(f) * 0.55 + os.square(f * 0.5) * 0.25 + os.sawtooth(f * 1.004) * 0.35;
fc = max(200.0, min(16000.0, cutoff * (0.35 + 0.75 * flt_env)));
l = osc : fi.resonlp(fc, 1.6, 0.9) : ma.tanh;
r = osc : fi.resonlp(fc * 1.05, 1.6, 0.9) : ma.tanh;

process = (l * amp_env * gain * 0.48), (r * amp_env * gain * 0.48);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_CHOIR_PAD_DSP = """
declare name "choir_pad";
import("stdfaust.lib");

freq = hslider("freq", 220.0, 40.0, 4000.0, 0.01);
gain = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.45, 0.50, 0.85, 1.20, gate);
vib_l = 1.0 + 0.004 * os.osc(5.1);
vib_r = 1.0 + 0.004 * os.osc(5.5);
src_l = os.sawtooth(freq * vib_l) * 0.6 + os.sawtooth(freq * 1.005 * vib_l) * 0.4;
src_r = os.sawtooth(freq * vib_r) * 0.6 + os.sawtooth(freq * 0.995 * vib_r) * 0.4;
// Warm "Aah/Ooh" vocal formant filter bank (650 Hz, 1150 Hz, 2650 Hz)
formant(x) = (((x : fi.resonbp(650.0, 4.5, 0.9)) + (x : fi.resonbp(1150.0, 5.5, 0.65)) + (x : fi.resonbp(2650.0, 7.0, 0.35))) * 0.33) : ma.tanh;
l = formant(src_l) * env * gain * 0.42;
r = formant(src_r) * env * gain * 0.42;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_ARP_PLUCK_DSP = """
declare name "arp_pluck";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 40.0, 10000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 5200.0, 300.0, 16000.0, 10.0);

amp_env = en.adsr(0.002, 0.24, 0.08, 0.18, gate);
flt_env = en.ar(0.001, 0.14, gate);
s_l = os.sawtooth(freq * 0.996) * 0.6 + os.sawtooth(freq * 2.0) * 0.25;
s_r = os.sawtooth(freq * 1.004) * 0.6 + os.sawtooth(freq * 2.0) * 0.25;
fc = max(250.0, min(16000.0, 420.0 + cutoff * flt_env));
l = s_l : fi.resonlp(fc, 1.8, 0.9);
r = s_r : fi.resonlp(fc * 1.04, 1.8, 0.9);

process = (l * amp_env * gain * 0.52), (r * amp_env * gain * 0.52);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SUB_BASS_DSP = """
declare name "sub_bass";
import("stdfaust.lib");

freq = hslider("freq", 55.0, 20.0, 600.0, 0.01);
gain = hslider("gain", 0.75, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.008, 0.12, 0.90, 0.18, gate);
sig = os.osc(freq) * env * gain * 0.78;
process = sig, sig;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_DARK_PAD_DSP = """
declare name "dark_pad";
import("stdfaust.lib");

freq   = hslider("freq", 146.8, 20.0, 6000.0, 0.01);
gain   = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 900.0, 100.0, 6000.0, 10.0);

env = en.adsr(0.90, 0.80, 0.78, 1.80, gate);
lfo = os.osc(0.14) * 0.30 + 1.0;
fc = max(100.0, min(8000.0, cutoff * lfo * (0.4 + 0.6 * env)));
s_l = (os.sawtooth(freq * 0.993) + os.sawtooth(freq * 0.5) * 0.7 + os.triangle(freq * 1.005) * 0.5) * 0.35;
s_r = (os.sawtooth(freq * 1.007) + os.sawtooth(freq * 0.5) * 0.7 + os.triangle(freq * 0.995) * 0.5) * 0.35;
l = s_l : fi.resonlp(fc, 1.8, 0.9);
r = s_r : fi.resonlp(fc * 1.05, 1.8, 0.9);
process = (l * env * gain * 0.55), (r * env * gain * 0.55);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SYNTH_STRINGS_DSP = """
declare name "synth_strings";
import("stdfaust.lib");

freq = hslider("freq", 220.0, 30.0, 8000.0, 0.01);
gain = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.25, 0.40, 0.84, 1.00, gate);
vib_l = 1.0 + 0.003 * os.osc(4.8);
vib_r = 1.0 + 0.003 * os.osc(5.2);
l = (os.sawtooth(freq * vib_l * 0.995) + os.sawtooth(freq * vib_l * 1.004) + os.sawtooth(freq * 2.0) * 0.25) * 0.35 : fi.lowpass(2, 3600.0);
r = (os.sawtooth(freq * vib_r * 1.005) + os.sawtooth(freq * vib_r * 0.996) + os.sawtooth(freq * 2.0) * 0.25) * 0.35 : fi.lowpass(2, 3900.0);
process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_MUSIC_BOX_DSP = with_ms_widen("""
declare name "music_box";
import("stdfaust.lib");

freq = hslider("freq", 880.0, 60.0, 14000.0, 0.01);
gain = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate = button("gate");

amp_env = en.adsr(0.001, 0.90, 0.02, 0.80, gate);
tine_env = en.ar(0.0005, 0.12, gate);
mod = os.osc(freq * 6.02) * freq * 1.4 * tine_env;
body = os.osc(max(20.0, freq + mod)) * 0.75 + os.osc(freq * 2.0) * 0.25 * tine_env;
out = body * amp_env * gain * 0.55;
process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_ANALOG_BRASS_DSP = """
declare name "analog_brass";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 30.0, 8000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 1800.0, 200.0, 10000.0, 10.0);
res    = hslider("resonance", 1.2, 0.5, 6.0, 0.1);

amp_env = en.adsr(0.045, 0.25, 0.80, 0.35, gate);
flt_env = en.adsr(0.080, 0.35, 0.55, 0.30, gate);
s_l = (os.sawtooth(freq * 0.996) + os.sawtooth(freq * 1.004)) * 0.5;
s_r = (os.sawtooth(freq * 1.003) + os.sawtooth(freq * 0.997)) * 0.5;
fc = max(180.0, min(14000.0, 320.0 + cutoff * flt_env * 2.2));
l = s_l : fi.resonlp(fc, res, 0.9) : ma.tanh;
r = s_r : fi.resonlp(fc * 1.03, res, 0.9) : ma.tanh;
process = (l * amp_env * gain * 0.52), (r * amp_env * gain * 0.52);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_FM_BASS_DSP = """
declare name "fm_bass";
import("stdfaust.lib");

freq = hslider("freq", 65.4, 20.0, 2000.0, 0.01);
gain = hslider("gain", 0.7, 0.0, 1.0, 0.01);
gate = button("gate");
bite = hslider("bite", 4.0, 0.0, 16.0, 0.1);

amp_env = en.adsr(0.002, 0.28, 0.55, 0.14, gate);
mod_env = en.ar(0.001, 0.16, gate);
mod = os.osc(freq * 2.0) * freq * bite * mod_env;
sig = (os.osc(max(20.0, freq + mod)) * 0.8 + os.osc(freq) * 0.3) : ma.tanh;
out = sig * amp_env * gain * 0.62;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_MARIMBA_DSP = with_ms_widen("""
declare name "marimba";
import("stdfaust.lib");

freq = hslider("freq", 261.63, 40.0, 6000.0, 0.01);
gain = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate = button("gate");
bite = hslider("bite", 2.5, 0.0, 12.0, 0.1);

amp_env = en.adsr(0.002, 0.42, 0.02, 0.30, gate);
hit_env = en.ar(0.0008, 0.045, gate);
mod = os.osc(freq * 4.0) * freq * bite * hit_env;
body = os.osc(max(20.0, freq + mod)) * 0.85 + os.osc(freq * 4.0) * 0.15 * hit_env;
out = body * amp_env * gain * 0.65;
process = _ms_widen(out, 0.22);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_KALIMBA_DSP = with_ms_widen("""
declare name "kalimba";
import("stdfaust.lib");

freq = hslider("freq", 440.0, 60.0, 8000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");
bite = hslider("bite", 5.0, 0.0, 12.0, 0.1);

amp_env = en.adsr(0.001, 0.68, 0.02, 0.45, gate);
tine_env = en.ar(0.0005, 0.035, gate);
mod = os.osc(freq * 5.4) * freq * bite * tine_env;
sig = os.osc(max(20.0, freq + mod)) * 0.8 + os.triangle(freq * 2.0) * 0.2 * tine_env;
out = sig * amp_env * gain * 0.60;
process = _ms_widen(out, 0.23);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_CHIPTUNE_DSP = """
declare name "chiptune";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 30.0, 12000.0, 0.01);
gain   = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 7000.0, 300.0, 14000.0, 10.0);

env = en.adsr(0.002, 0.14, 0.72, 0.10, gate);
sig = os.pulsetrain(freq, 0.25) : fi.lowpass(2, cutoff);
out = sig * env * gain * 0.42;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_GLASS_PAD_DSP = """
declare name "glass_pad";
import("stdfaust.lib");

freq    = hslider("freq", 330.0, 40.0, 10000.0, 0.01);
gain    = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate    = button("gate");
shimmer = hslider("shimmer", 2.01, 0.5, 6.0, 0.01);

env = en.adsr(0.65, 0.60, 0.80, 1.60, gate);
am_l = 0.65 + 0.35 * os.osc(freq * shimmer);
am_r = 0.65 + 0.35 * os.osc(freq * (shimmer + 0.004));
l = (os.osc(freq) * am_l + os.osc(freq * 2.0) * 0.25) * env * gain * 0.48;
r = (os.osc(freq * 1.002) * am_r + os.osc(freq * 2.003) * 0.25) * env * gain * 0.48;
process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SAW_LEAD_DSP = """
declare name "saw_lead";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 30.0, 14000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 4200.0, 300.0, 16000.0, 10.0);

env = en.adsr(0.006, 0.18, 0.80, 0.20, gate);
vib = 1.0 + 0.0025 * os.osc(5.6);
sig = (os.sawtooth(freq * vib) * 0.7 + os.sawtooth(freq * vib * 1.005) * 0.3) : fi.resonlp(cutoff, 1.8, 0.9) : ma.tanh;
out = sig * env * gain * 0.48;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

# ------------------------------------------------------------------ Classic Synthesizers

_TRIPLE_OSC_DSP = """
declare name "triple_osc";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 20.0, 14000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
detune = hslider("detune", 0.008, 0.0, 0.05, 0.001);
pm_amt = hslider("pm", 0.25, 0.0, 4.0, 0.01);
cutoff = hslider("cutoff", 3600.0, 150.0, 16000.0, 10.0);

env = en.adsr(0.008, 0.22, 0.72, 0.25, gate);
osc3 = os.triangle(freq * 0.5);
osc2 = os.sawtooth(freq * (1.0 + detune));
osc1 = os.sawtooth(max(20.0, freq * (1.0 - detune) + osc3 * freq * pm_amt * 0.35));
l = (osc1 * 0.45 + osc2 * 0.35 + osc3 * 0.30) : fi.resonlp(cutoff * (0.35 + 0.65 * env), 1.5, 0.9);
r = (osc1 * 0.35 + osc2 * 0.45 + osc3 * 0.30) : fi.resonlp(cutoff * (0.35 + 0.65 * env) * 1.03, 1.5, 0.9);
process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_ORGANIC_DSP = """
declare name "organic";
import("stdfaust.lib");

freq = hslider("freq", 261.63, 30.0, 8000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.012, 0.10, 0.92, 0.16, gate);
// 8-harmonic drawbar additive organ (additive drawbar organ)
rot_l = 0.88 + 0.12 * os.osc(5.8);
rot_r = 0.88 - 0.12 * os.osc(5.8);
h = os.osc(freq * 0.5) * 0.35
  + os.osc(freq * 1.0) * 0.55
  + os.osc(freq * 1.5) * 0.28
  + os.osc(freq * 2.0) * 0.32
  + os.osc(freq * 3.0) * 0.18
  + os.osc(freq * 4.0) * 0.16
  + os.osc(freq * 6.0) * 0.09
  + os.osc(freq * 8.0) * 0.07;
process = (h * env * gain * rot_l * 0.42), (h * env * gain * rot_r * 0.42);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_NES_DSP = """
declare name "nes";
import("stdfaust.lib");

freq = hslider("freq", 440.0, 30.0, 12000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");
duty = hslider("duty", 0.25, 0.125, 0.5, 0.025);

env = en.adsr(0.001, 0.16, 0.68, 0.08, gate);
pulse = os.pulsetrain(freq, duty) * 0.6;
tri = os.triangle(freq * 0.5) * 0.4;
out = (pulse + tri) * env * gain * 0.48;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SID_DSP = """
declare name "sid";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 30.0, 10000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 2800.0, 120.0, 12000.0, 10.0);

env = en.adsr(0.004, 0.25, 0.65, 0.18, gate);
pw = 0.25 + 0.20 * os.osc(2.4);
osc = os.pulsetrain(freq, pw) * 0.65 + os.sawtooth(freq) * 0.35;
sig = osc : fi.resonlp(max(120.0, cutoff * (0.3 + 0.7 * env)), 2.4, 0.9);
out = sig * env * gain * 0.46;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_MONSTRO_DSP = """
declare name "monstro";
import("stdfaust.lib");

freq   = hslider("freq", 110.0, 20.0, 8000.0, 0.01);
gain   = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate   = button("gate");
wobble = hslider("wobble", 2.5, 0.1, 16.0, 0.1);
cutoff = hslider("cutoff", 1800.0, 150.0, 10000.0, 10.0);

env = en.adsr(0.01, 0.20, 0.80, 0.25, gate);
lfo = 0.55 + 0.45 * os.osc(wobble);
o1 = os.pulsetrain(freq, 0.35);
o2 = os.sawtooth(freq * 1.006);
o3 = os.osc(freq * 0.5);
fc = max(120.0, min(14000.0, cutoff * lfo));
l = (o1 * 0.4 + o2 * 0.4 + o3 * 0.4) : fi.resonlp(fc, 2.2, 0.9) : ma.tanh;
r = (o1 * 0.35 + o2 * 0.45 + o3 * 0.4) : fi.resonlp(fc * 1.04, 2.2, 0.9) : ma.tanh;
process = (l * env * gain * 0.52), (r * env * gain * 0.52);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_BIT_INVADER_DSP = """
declare name "bit_invader";
import("stdfaust.lib");

freq = hslider("freq", 220.0, 20.0, 10000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");
bits = hslider("bits", 5.0, 2.0, 12.0, 0.5);

env = en.adsr(0.005, 0.18, 0.72, 0.16, gate);
steps = pow(2.0, bits);
raw = os.sawtooth(freq) * 0.6 + os.triangle(freq * 2.0) * 0.4;
crushed = rint(raw * steps) / steps;
out = (crushed : fi.lowpass(2, 6500.0)) * env * gain * 0.48;
process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

# ------------------------------------------------------------------ High-BPM Rave / Circus / Denpa Synths (Anti-Harshness Studio Tuned)

_HYPER_SUPERSAW_DSP = """
declare name "hyper_supersaw";
import("stdfaust.lib");

freq    = hslider("freq", 440.0, 20.0, 20000.0, 0.01);
gain    = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate    = button("gate");
detune  = hslider("detune", 0.012, 0.0, 0.05, 0.001);
cutoff  = hslider("cutoff", 9500.0, 400.0, 16000.0, 10.0);
glide   = hslider("glide", 0.0, 0.0, 0.25, 0.005);
release = hslider("release", 0.16, 0.005, 1.5, 0.005);

f = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
env = en.adsr(0.008, 0.16, 0.82, release, gate);
// 7-voice silky stereo supersaw with warm fundamental body
c0 = os.sawtooth(f);
p1 = os.sawtooth(f * (1.0 + detune * 0.45));
m1 = os.sawtooth(f * (1.0 - detune * 0.47));
p2 = os.sawtooth(f * (1.0 + detune * 1.02));
m2 = os.sawtooth(f * (1.0 - detune * 1.06));
p3 = os.sawtooth(f * (1.0 + detune * 1.65));
m3 = os.sawtooth(f * (1.0 - detune * 1.69));
warm = os.triangle(f * 0.5) * 0.18;

raw_l = (c0 * 0.24 + p1 * 0.22 + m2 * 0.20 + p3 * 0.16 + m1 * 0.08 + warm);
raw_r = (c0 * 0.24 + m1 * 0.22 + p2 * 0.20 + m3 * 0.16 + p1 * 0.08 + warm);

// Silky open LP up to 14 kHz + gentle -2 dB @ 2.9 kHz ear-safety dip (zero aliased saturation)
fc = max(350.0, min(16000.0, cutoff * (0.55 + 0.45 * env)));
shape(x) = x : fi.highpass(2, 100.0) : fi.lowpass(2, fc) : fi.peak_eq(-2.0, 2900.0, 1300.0) : fi.lowpass(2, 14000.0);
l = shape(raw_l);
r = shape(raw_r);

process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_PULSE_LEAD_DSP = """
declare name "pulse_lead";
import("stdfaust.lib");

freq    = hslider("freq", 440.0, 30.0, 16000.0, 0.01);
gain    = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate    = button("gate");
duty    = hslider("duty", 0.34, 0.15, 0.5, 0.01);
cutoff  = hslider("cutoff", 8200.0, 500.0, 14000.0, 10.0);
glide   = hslider("glide", 0.0, 0.0, 0.2, 0.005);

f = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
vib = 1.0 + 0.0025 * os.osc(5.6);
pw = max(0.15, min(0.5, duty + 0.05 * os.osc(3.2)));
env = en.adsr(0.006, 0.14, 0.80, 0.12, gate);

osc = os.pulsetrain(f * vib, pw) * 0.64 + os.triangle(f * vib) * 0.20 + os.pulsetrain(f * vib * 1.003, 0.5) * 0.20;
fc = max(400.0, min(14000.0, cutoff * (0.60 + 0.40 * env)));
sig = osc : fi.highpass(2, 140.0) : fi.lowpass(2, fc) : fi.peak_eq(-2.0, 2900.0, 1200.0);
out = sig * env * gain * 0.46;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_FORMANT_SAW_LEAD_DSP = """
declare name "formant_saw_lead";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 30.0, 16000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
drive  = hslider("drive", 1.25, 1.0, 3.0, 0.05);
glide  = hslider("glide", 0.0, 0.0, 0.2, 0.005);

f = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
vib = 1.0 + 0.0024 * os.osc(5.4);
env = en.adsr(0.007, 0.16, 0.82, 0.14, gate);

raw = os.sawtooth(f * vib * 0.996) * 0.44 + os.sawtooth(f * vib * 1.004) * 0.44 + os.triangle(f * vib) * 0.22;
// Smooth warm analog tone (pre-LP before soft saturation prevents aliased 2-5kHz buzz)
pre = raw : fi.highpass(2, 130.0) : fi.lowpass(2, 7800.0);
warm = (pre * drive) : ma.tanh;
sig = warm : fi.peak_eq(1.2, 780.0, 450.0) : fi.peak_eq(-2.0, 2900.0, 1300.0) : fi.lowpass(2, 12000.0);
out = sig * env * gain * 0.48;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_RAVE_PIANO_DSP = with_ms_widen("""
declare name "rave_piano";
import("stdfaust.lib");

freq    = hslider("freq", 261.63, 27.5, 8000.0, 0.01);
gain    = hslider("gain", 0.7, 0.0, 1.0, 0.01);
gate    = button("gate");
release = hslider("release", 0.012, 0.004, 0.5, 0.002);
bright  = hslider("bright", 0.65, 0.1, 1.0, 0.05);

// Mechanical release-cut staccato envelope (~12ms prevents click while staying razor-tight)
amp_env = en.adsr(0.002, 0.42, 0.38, release, gate);
ham_env = en.ar(0.0008, 0.022, gate);
body_env = en.ar(0.001, 0.24, gate);

// Warm grand/house piano harmonic spectrum (natural rapid upper-harmonic roll-off)
h1 = os.osc(freq) * 0.56 + os.osc(freq * 1.0010) * 0.16;
h2 = os.osc(freq * 2.0) * 0.28 * (0.55 + 0.45 * body_env);
h3 = os.osc(freq * 3.001) * 0.15 * body_env;
h4 = os.osc(freq * 4.003) * 0.08 * body_env * bright;
h5 = os.osc(freq * 5.008) * 0.04 * ham_env * bright;
hammer = (no.pink_noise : fi.resonbp(1450.0, 1.8, 0.8)) * ham_env * 0.12 * bright;

raw = (h1 + h2 + h3 + h4 + h5 + hammer)
    : fi.highpass(2, 90.0)
    : fi.lowpass(2, 4800.0 + 2200.0 * bright)
    : fi.peak_eq(-2.2, 2800.0, 1100.0);
out = raw * amp_env * gain * 0.62;

process = _ms_widen(out, 0.24);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_OVERDRIVE_GUITAR_DSP = """
declare name "overdrive_guitar";
import("stdfaust.lib");

freq    = hslider("freq", 146.83, 40.0, 4000.0, 0.01);
gain    = hslider("gain", 0.7, 0.0, 1.0, 0.01);
gate    = button("gate");
drive   = hslider("drive", 2.4, 1.0, 6.0, 0.1);
release = hslider("release", 0.018, 0.004, 0.4, 0.002);

// Tight palm-muted / chopped guitar envelope
amp_env = en.adsr(0.002, 0.18, 0.65, release, gate);
pick_env = en.ar(0.0006, 0.014, gate);

// Warm string fundamental + power fifth, pre-LPF'd BEFORE saturation (zero chainsaw fizz)
pick = (no.pink_noise : fi.resonbp(1800.0, 1.8, 0.8)) * pick_env * 0.25;
str_sig = (os.sawtooth(freq) * 0.52 + os.triangle(freq * 1.498) * 0.30 + os.osc(freq) * 0.28 + pick)
        : fi.lowpass(2, 2600.0);

// Warm tube amp crunch + authentic 4x12 guitar cabinet roll-off at 3.5 kHz
driven = (str_sig * drive) : ma.tanh;
cab = driven : fi.highpass(2, 110.0) : fi.peak_eq(2.0, 190.0, 120.0) : fi.peak_eq(-2.5, 2600.0, 1000.0) : fi.lowpass(4, 3600.0);
out = cab * amp_env * gain * 0.55;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_CHIPTUNE_ARP_DSP = """
declare name "chiptune_arp";
import("stdfaust.lib");

freq    = hslider("freq", 523.25, 40.0, 14000.0, 0.01);
gain    = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate    = button("gate");
pw_rate = hslider("pw_rate", 6.16, 0.5, 24.0, 0.1);
cutoff  = hslider("cutoff", 7800.0, 500.0, 13000.0, 10.0);

env = en.adsr(0.002, 0.09, 0.45, 0.035, gate);
// Smoothly interpolated 50% / 25% pulse width (zero switching clicks)
duty = select2(os.osc(pw_rate) >= 0.0, 0.25, 0.50) : si.smooth(ba.tau2pole(0.008));
sig = os.pulsetrain(freq, duty) : fi.lowpass(2, cutoff) : fi.peak_eq(-1.8, 2900.0, 1200.0);
out = sig * env * gain * 0.44;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_EERIE_MUSIC_BOX_DSP = with_ms_widen("""
declare name "eerie_music_box";
import("stdfaust.lib");

freq = hslider("freq", 880.0, 80.0, 14000.0, 0.01);
gain = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate = button("gate");
wow  = hslider("wow", 0.0055, 0.0, 0.025, 0.0005);

// Delicate antique wow (0.65 Hz) + flutter (5.2 Hz) pitch wobble
pitch_mod = 1.0 + wow * os.osc(0.65) + (wow * 0.30) * os.osc(5.2);
f = freq * pitch_mod;

amp_env = en.adsr(0.0015, 1.05, 0.015, 0.85, gate);
tine_env = en.ar(0.0006, 0.065, gate);
mod = os.osc(f * 3.0) * f * 0.75 * tine_env;
body = (os.osc(max(20.0, f + mod)) * 0.74
     + os.osc(f * 2.0) * 0.18 * tine_env
     + os.osc(f * 4.02) * 0.08 * tine_env)
     : fi.lowpass(2, 9500.0);
out = body * amp_env * gain * 0.56;

process = _ms_widen(out, 0.25);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_CALLIOPE_DSP = """
declare name "calliope";
import("stdfaust.lib");

freq = hslider("freq", 440.0, 40.0, 10000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.016, 0.12, 0.86, 0.10, gate);
chuff_env = en.ar(0.003, 0.024, gate);
// Gentle steam-organ pitch drift + vibrato
vib_l = 1.0 + 0.0038 * os.osc(5.2) + 0.0015 * os.osc(1.1);
vib_r = 1.0 + 0.0038 * os.osc(5.5) - 0.0015 * os.osc(1.3);

// Warm reedy circus pipe ranks (flute/reed blend, zero harsh 3kHz buzz)
reed(f) = os.triangle(f) * 0.45
        + os.pulsetrain(f, 0.40) * 0.32
        + os.osc(f * 2.0) * 0.18
        + os.osc(f * 3.0) * 0.07;
chuff = (no.pink_noise : fi.resonbp(1400.0, 2.0, 0.8)) * chuff_env * 0.12;

pipe(x) = (x * 0.60 + (x : fi.resonbp(720.0, 1.8, 0.8)) * 0.30 + (x : fi.resonbp(1450.0, 2.0, 0.7)) * 0.20)
        : fi.highpass(2, 160.0) : fi.lowpass(2, 7500.0) : fi.peak_eq(-1.8, 2900.0, 1200.0);

l = (pipe(reed(freq * vib_l)) + chuff) * env * gain * 0.52;
r = (pipe(reed(freq * vib_r)) + chuff) * env * gain * 0.52;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_DISSONANT_DARK_PAD_DSP = """
declare name "dissonant_dark_pad";
import("stdfaust.lib");

freq   = hslider("freq", 110.0, 20.0, 4000.0, 0.01);
gain   = hslider("gain", 0.58, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 680.0, 100.0, 4000.0, 10.0);

env = en.adsr(0.65, 0.70, 0.82, 1.40, gate);
lfo = 0.72 + 0.28 * os.osc(0.22);
fc = max(90.0, min(4000.0, cutoff * lfo * (0.45 + 0.55 * env)));

// Heavily detuned ominous dark saws + subtle tritone tension + warm sub rumble
rumble = os.osc(max(24.0, freq * 0.5)) * 0.45;
s_l = os.sawtooth(freq * 0.988) * 0.35 + os.sawtooth(freq * 1.012) * 0.30 + os.triangle(freq * 1.414) * 0.10;
s_r = os.sawtooth(freq * 1.012) * 0.35 + os.sawtooth(freq * 0.988) * 0.30 + os.triangle(freq * 1.059) * 0.09;

l = ((s_l : fi.lowpass(2, fc)) + rumble) : ma.tanh;
r = ((s_r : fi.lowpass(2, fc * 1.05)) + rumble) : ma.tanh;

process = (l * env * gain * 0.55), (r * env * gain * 0.55);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_GRIT_SAW_BASS_DSP = """
declare name "grit_saw_bass";
import("stdfaust.lib");

freq   = hslider("freq", 73.42, 25.0, 2000.0, 0.01);
gain   = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 1600.0, 200.0, 6000.0, 10.0);
drive  = hslider("drive", 1.8, 1.0, 5.0, 0.1);

amp_env = en.adsr(0.003, 0.13, 0.78, 0.045, gate);
flt_env = en.ar(0.002, 0.11, gate);

s_l = os.sawtooth(freq * 0.996) * 0.55 + os.sawtooth(freq * 1.004) * 0.45;
s_r = os.sawtooth(freq * 1.004) * 0.55 + os.sawtooth(freq * 0.996) * 0.45;
fc = max(160.0, min(6500.0, 260.0 + cutoff * (0.35 + 0.65 * flt_env)));
// Pre-LP before warm saturation + post-LP so bass growls warmly with zero harsh fizz
l = (s_l : fi.highpass(2, 95.0) : fi.lowpass(2, fc) : *(drive) : ma.tanh) : fi.lowpass(2, 2800.0);
r = (s_r : fi.highpass(2, 95.0) : fi.lowpass(2, fc * 1.03) : *(drive) : ma.tanh) : fi.lowpass(2, 2800.0);

process = (l * amp_env * gain * 0.54), (r * amp_env * gain * 0.54);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_STACCATO_PLUCK_BASS_DSP = """
declare name "staccato_pluck_bass";
import("stdfaust.lib");

freq   = hslider("freq", 73.42, 25.0, 2000.0, 0.01);
gain   = hslider("gain", 0.7, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 2400.0, 200.0, 8000.0, 10.0);

amp_env = en.adsr(0.002, 0.12, 0.18, 0.03, gate);
flt_env = en.ar(0.001, 0.08, gate);

osc = os.sawtooth(freq) * 0.52 + os.pulsetrain(freq, 0.38) * 0.32;
fc = max(140.0, min(8000.0, 180.0 + cutoff * flt_env));
sig = (osc : fi.lowpass(2, fc)) + os.osc(freq) * 0.44;
out = sig * amp_env * gain * 0.60;

process = out, out;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_SCREAMING_LEAD_DSP = """
declare name "screaming_lead";
import("stdfaust.lib");

freq  = hslider("freq", 1174.66, 80.0, 18000.0, 0.01);
gain  = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate  = button("gate");
glide = hslider("glide", 0.0, 0.0, 0.15, 0.005);

f = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
vib = 1.0 + 0.0038 * os.osc(6.2);
env = en.adsr(0.006, 0.14, 0.84, 0.16, gate);

// Silky high-register soaring rave layer (bright & airy up to 11.5 kHz, gentle 3 kHz ear-safety dip)
l = (os.osc(f * vib) * 0.26 + os.triangle(f * vib) * 0.30 + os.sawtooth(f * vib * 0.996) * 0.24 + os.sawtooth(f * vib * 1.004) * 0.20)
  : fi.highpass(2, 240.0) : fi.lowpass(2, 11500.0) : fi.peak_eq(-2.2, 3000.0, 1300.0);
r = (os.osc(f * vib) * 0.26 + os.triangle(f * vib) * 0.30 + os.sawtooth(f * vib * 1.004) * 0.24 + os.sawtooth(f * vib * 0.996) * 0.20)
  : fi.highpass(2, 240.0) : fi.lowpass(2, 11500.0) : fi.peak_eq(-2.2, 3000.0, 1300.0);

process = (l * env * gain * 0.44), (r * env * gain * 0.44);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

# ------------------------------------------------------------------ LYNX-Inspired Smooth Band-Limited Studio Synths

_LYNX_SUPERSAW_DSP = """
declare name "lynx_supersaw";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 20.0, 18000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 9200.0, 400.0, 16000.0, 10.0);

env = en.adsr(0.020, 0.40, 0.80, 0.40, gate);
// Clean 3-voice detuned saw (-18c / 0 / +18c) + silky open LP + gentle de-harsh dip
s_m = os.sawtooth(freq * 0.98966);
s_0 = os.sawtooth(freq);
s_p = os.sawtooth(freq * 1.01045);
l = (s_0 * 0.42 + s_m * 0.40 + s_p * 0.18) : fi.highpass(2, 100.0) : fi.lowpass(2, cutoff) : fi.peak_eq(-1.8, 2900.0, 1300.0) : fi.lowpass(2, 14000.0);
r = (s_0 * 0.42 + s_p * 0.40 + s_m * 0.18) : fi.highpass(2, 100.0) : fi.lowpass(2, cutoff) : fi.peak_eq(-1.8, 2900.0, 1300.0) : fi.lowpass(2, 14000.0);

process = (l * env * gain * 0.52), (r * env * gain * 0.52);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_LYNX_LEAD_DSP = """
declare name "lynx_lead";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 30.0, 16000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 8500.0, 400.0, 15000.0, 10.0);
glide  = hslider("glide", 0.0, 0.0, 0.2, 0.005);

f = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
env = en.adsr(0.010, 0.20, 0.80, 0.20, gate);
// Warm dual detuned saw (-7c/+7c) + subtle +1 oct pulse
l = (os.sawtooth(f * 0.99596) * 0.52 + os.sawtooth(f * 1.00405) * 0.34 + os.pulsetrain(f * 2.0, 0.5) * 0.14)
  : fi.highpass(2, 120.0) : fi.lowpass(2, cutoff) : fi.peak_eq(-1.8, 2900.0, 1300.0);
r = (os.sawtooth(f * 1.00405) * 0.52 + os.sawtooth(f * 0.99596) * 0.34 + os.pulsetrain(f * 2.0, 0.5) * 0.14)
  : fi.highpass(2, 120.0) : fi.lowpass(2, cutoff) : fi.peak_eq(-1.8, 2900.0, 1300.0);

process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_LYNX_PAD_DSP = """
declare name "lynx_pad";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 20.0, 10000.0, 0.01);
gain   = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 2200.0, 200.0, 8000.0, 10.0);

env = en.adsr(0.80, 1.00, 0.70, 1.50, gate);
// Saw(-9c) + +1 oct Tri(+9c) + -1 oct Sine sub -> warm silky pad
l = (os.sawtooth(freq * 0.99481) * 0.42 + os.triangle(freq * 2.0 * 1.00521) * 0.32 + os.osc(freq * 0.5) * 0.36)
  : fi.lowpass(2, cutoff);
r = (os.sawtooth(freq * 1.00521) * 0.42 + os.triangle(freq * 2.0 * 0.99481) * 0.32 + os.osc(freq * 0.5) * 0.36)
  : fi.lowpass(2, cutoff * 1.04);

process = (l * env * gain * 0.52), (r * env * gain * 0.52);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_LYNX_PLUCK_DSP = with_ms_widen("""
declare name "lynx_pluck";
import("stdfaust.lib");

freq   = hslider("freq", 440.0, 30.0, 12000.0, 0.01);
gain   = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 3500.0, 300.0, 10000.0, 10.0);

env = en.adsr(0.001, 0.25, 0.0, 0.20, gate);
flt = en.ar(0.001, 0.16, gate);
fc = max(250.0, min(10000.0, 350.0 + cutoff * flt));
raw = os.pulsetrain(freq, 0.5) * 0.65 + os.sawtooth(freq * 2.0 * 1.00289) * 0.28;
out = (raw : fi.lowpass(2, fc) : fi.peak_eq(-2.0, 2800.0, 1200.0)) * env * gain * 0.52;

process = _ms_widen(out, 0.23);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_LYNX_REESE_DSP = """
declare name "lynx_reese";
import("stdfaust.lib");

freq   = hslider("freq", 65.41, 20.0, 2000.0, 0.01);
gain   = hslider("gain", 0.68, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 900.0, 100.0, 4000.0, 10.0);

env = en.adsr(0.005, 0.30, 1.0, 0.15, gate);
l = (os.sawtooth(freq * 0.99309) * 0.50 + os.sawtooth(freq * 1.00695) * 0.50 + os.osc(freq * 0.5) * 0.32)
  : fi.lowpass(2, cutoff) : ma.tanh;
r = (os.sawtooth(freq * 1.00695) * 0.55 + os.sawtooth(freq * 0.99309) * 0.45 + os.osc(freq * 0.5) * 0.32)
  : fi.lowpass(2, cutoff * 1.05) : ma.tanh;

process = (l * env * gain * 0.58), (r * env * gain * 0.58);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_LYNX_BELL_DSP = """
declare name "lynx_bell";
import("stdfaust.lib");

freq = hslider("freq", 523.25, 60.0, 12000.0, 0.01);
gain = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate = button("gate");

env = en.adsr(0.001, 1.50, 0.0, 1.20, gate);
// Pure 3-sine crystalline bell (zero FM aliasing/fizz)
l = (os.osc(freq) * 0.65 + os.osc(freq * 2.0) * 0.25 + os.osc(freq * 3.0 * 1.0017) * 0.12) * env * gain * 0.60;
r = (os.osc(freq * 1.0008) * 0.65 + os.osc(freq * 2.001) * 0.25 + os.osc(freq * 3.0 * 0.9983) * 0.12) * env * gain * 0.60;

process = l, r;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_MODAL_MALLET_DSP = with_ms_widen("""
declare name "modal_mallet";
import("stdfaust.lib");

freq = hslider("freq", 440.0, 60.0, 8000.0, 0.01);
gain = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate = button("gate");

// Critically damped mallet strike -> harmonic modal resonators (zero digital fizz)
e1 = en.ar(0.0008, 0.52, gate);
e2 = en.ar(0.0008, 0.26, gate);
e3 = en.ar(0.0008, 0.12, gate);
knock = (no.pink_noise : fi.resonbp(min(4000.0, freq * 2.5), 2.5, 0.9)) * en.ar(0.0005, 0.012, gate) * 0.16;
body = os.osc(freq) * 0.68 * e1 + os.osc(freq * 3.98) * 0.22 * e2 + os.osc(freq * 9.2) * 0.07 * e3 + knock;
sig = body : fi.lowpass(2, 6500.0);
out = sig * gain * 0.68;

process = _ms_widen(out, 0.23);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
""")

_JUNO_CHORUS_PAD_DSP = """
declare name "juno_chorus_pad";
import("stdfaust.lib");

freq   = hslider("freq", 220.0, 30.0, 8000.0, 0.01);
gain   = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate   = button("gate");
cutoff = hslider("cutoff", 2800.0, 200.0, 9000.0, 10.0);

env = en.adsr(0.18, 0.45, 0.80, 0.95, gate);
pw = 0.5 + 0.22 * os.osc(0.75);
dco = (os.sawtooth(freq) * 0.45 + os.pulsetrain(freq, pw) * 0.35 + os.osc(freq * 0.5) * 0.30)
    : fi.lowpass(2, cutoff * (0.45 + 0.55 * env));
// Lush BBD Juno stereo chorus (0.55 Hz quadrature LFO)
d_l = 180.0 + 75.0 * os.osc(0.55);
d_r = 180.0 - 75.0 * os.osc(0.55);
l = (dco * 0.62 + (dco : de.fdelay(512, d_l)) * 0.48) : fi.lowpass(2, 7500.0);
r = (dco * 0.62 + (dco : de.fdelay(512, d_r)) * 0.48) : fi.lowpass(2, 7500.0);

process = (l * env * gain * 0.50), (r * env * gain * 0.50);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""


_KAWAII_SUPERSAW_DSP = """
declare name "kawaii_supersaw";
import("stdfaust.lib");

freq    = hslider("freq", 440.0, 20.0, 18000.0, 0.01);
gain    = hslider("gain", 0.65, 0.0, 1.0, 0.01);
gate    = button("gate");
cutoff  = hslider("cutoff", 14500.0, 300.0, 18500.0, 10.0) : si.smoo;
q       = hslider("q", 0.75, 0.5, 4.0, 0.05);
attack  = hslider("attack", 0.004, 0.001, 0.5, 0.001);
release = hslider("release", 0.09, 0.01, 1.5, 0.01);

env = en.adsr(attack, 0.20, 0.80, release, gate);
pluck_env = en.ar(0.0015, 0.13, gate);
chime_env = en.ar(0.0008, 0.060, gate);

// Wide, glossy 7-voice stereo supersaw + subtle stereo octave shimmer + crystal FM attack kiss
s0  = os.sawtooth(freq);
sm1 = os.sawtooth(freq * 0.9964); // -6.2c
sp1 = os.sawtooth(freq * 1.0036); // +6.2c
sm2 = os.sawtooth(freq * 0.9912); // -15.3c
sp2 = os.sawtooth(freq * 1.0089); // +15.3c
sm3 = os.sawtooth(freq * 0.9862); // -24.0c
sp3 = os.sawtooth(freq * 1.0140); // +24.0c
// Sparkling stereo upper-octave saw shimmer for commercial Kawaii Bass gloss
octL = os.sawtooth(freq * 2.0 * 0.9955) * 0.14;
octR = os.sawtooth(freq * 2.0 * 1.0045) * 0.14;
// Lean warm sine foundation (no boxy mid buildup)
body = os.osc(freq) * 0.12;
// Crystal glass chime kiss on chord attack
glassL = os.osc(freq * 2.0 * 0.998 + os.osc(freq * 4.0) * (freq * 0.90 * chime_env)) * chime_env * 0.14;
glassR = os.osc(freq * 2.0 * 1.002 + os.osc(freq * 4.0) * (freq * 0.90 * chime_env)) * chime_env * 0.14;

// True wide stereo panning of detuned pairs (outer voices strongly separated L vs R)
rawL = (s0 * 0.15 + sm1 * 0.24 + sp1 * 0.04 + sm2 * 0.25 + sp2 * 0.02 + sm3 * 0.22 + octL + body + glassL) * 0.29;
rawR = (s0 * 0.15 + sp1 * 0.24 + sm1 * 0.04 + sp2 * 0.25 + sm2 * 0.02 + sp3 * 0.22 + octR + body + glassR) * 0.29;

fc = max(450.0, min(18200.0, cutoff * (0.64 + 0.36 * pluck_env)));
shape = fi.highpass(2, 210.0)
      : fi.resonlp(fc, q, 1.0)
      : fi.peak_eq(-4.2, 340.0, 190.0)
      : fi.peak_eq(-1.2, 2900.0, 1400.0)
      : fi.high_shelf(4.8, 6800.0);

// Phase-safe wide stereo detuned voices (zero Haas comb-filtering!)
l = (rawL : shape);
r = (rawR : shape);

process = l * env * gain, r * env * gain;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_KAWAII_LEAD_DSP = """
declare name "kawaii_lead";
import("stdfaust.lib");

freq      = hslider("freq", 440.0, 40.0, 16000.0, 0.01);
gain      = hslider("gain", 0.68, 0.0, 1.0, 0.01);
gate      = button("gate");
cutoff    = hslider("cutoff", 10500.0, 500.0, 17500.0, 10.0) : si.smoo;
glide     = hslider("glide", 0.018, 0.0, 0.20, 0.002);
scoop_amt = hslider("scoop_amt", 0.024, 0.0, 0.15, 0.005);
vibrato   = hslider("vibrato", 0.32, 0.0, 1.0, 0.01);

f_glide = freq : si.polySmooth(gate, ba.tau2pole(glide), 32);
scoop = 1.0 - scoop_amt * en.ar(0.0005, 0.020, gate);
vib = 1.0 + (0.0055 * vibrato) * en.adsr(0.14, 0.10, 1.0, 0.10, gate) * os.osc(5.6);
fp = max(40.0, f_glide * scoop * vib);

env = en.adsr(0.0045, 0.16, 0.64, 0.12, gate);
fm_env = en.ar(0.002, 0.085, gate);
spark_env = en.ar(0.0015, 0.032, gate);
flt_env = en.ar(0.003, 0.18, gate);

// Lush, thick commercial anime-pop crystal lead: warm sub-octave body + 3-voice unison FM glass bell + silky shimmer
body = os.osc(fp * 0.5) * 0.24 + os.osc(fp) * 0.22;
fm_mod = os.osc(fp * 2.0) * (fp * 1.45 * fm_env) + os.osc(fp * 3.0) * (fp * 0.42 * spark_env);
coreL = body + os.osc(fp * 0.9968 + fm_mod) * 0.42 + os.triangle(fp * 0.9974) * 0.24 + os.osc(fp * 2.0 * 0.9980) * 0.16;
coreR = body + os.osc(fp * 1.0032 + fm_mod) * 0.42 + os.triangle(fp * 1.0026) * 0.24 + os.osc(fp * 2.0 * 1.0020) * 0.16;
// Silky band-limited crystal attack kiss (no harsh ultrasonic clicks)
air_click = (no.pink_noise : fi.bandpass(2, 3800.0, 8800.0)) * en.ar(0.0015, 0.014, gate) * 0.12;

fc = max(1600.0, min(14500.0, cutoff * (0.62 + 0.38 * flt_env)));
l = (coreL + air_click) : fi.highpass(2, 200.0) : fi.lowpass(2, fc) : fi.peak_eq(1.6, 4200.0, 1600.0) : fi.high_shelf(3.2, 6800.0);
r = (coreR + air_click) : fi.highpass(2, 200.0) : fi.lowpass(2, fc * 1.02) : fi.peak_eq(1.6, 4200.0, 1600.0) : fi.high_shelf(3.2, 6800.0);

process = (l * env * gain * 0.78), (r * env * gain * 0.78);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_KAWAII_GLASS_PLUCK_DSP = """
declare name "kawaii_glass_pluck";
import("stdfaust.lib");

freq   = hslider("freq", 523.25, 60.0, 14000.0, 0.01);
gain   = hslider("gain", 0.74, 0.0, 1.0, 0.01);
gate   = button("gate");
bright = hslider("bright", 1.15, 0.2, 2.0, 0.05);

// Signature Kawaii Bass / Emocute crystal candy pluck: pitch-pop + glassy FM chime + clean pure body
pop = 1.0 + 0.065 * en.ar(0.0004, 0.014, gate);
fp = max(60.0, freq * pop);

body_env = en.ar(0.001, 0.25, gate);
fm_env   = en.ar(0.0006, 0.058, gate);
spark_env = en.ar(0.0005, 0.024, gate);

fm1 = os.osc(fp * 2.0) * (fp * 1.45 * bright * fm_env);
fm2 = os.osc(fp * 4.0) * (fp * 0.72 * bright * spark_env);
toneL = os.osc(fp * 0.9985 + fm1 + fm2) * 0.66 + os.triangle(fp * 2.0) * 0.18 * fm_env;
toneR = os.osc(fp * 1.0015 + fm1 + fm2) * 0.66 + os.triangle(fp * 2.0) * 0.18 * fm_env;
click = (no.pink_noise : fi.bandpass(2, 4800.0, 13000.0)) * en.ar(0.0003, 0.008, gate) * 0.16;

l = (toneL + click) : fi.highpass(2, 240.0) : fi.high_shelf(2.8, 6500.0) : fi.lowpass(2, 14800.0);
r = (toneR + click) : fi.highpass(2, 240.0) : fi.high_shelf(2.8, 6500.0) : fi.lowpass(2, 14800.0);

process = (l * body_env * gain * 0.82), (r * body_env * gain * 0.82);
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

_KAWAII_WUB_BASS_DSP = """
declare name "kawaii_wub_bass";
import("stdfaust.lib");

freq     = hslider("freq", 77.78, 25.0, 600.0, 0.01);
gain     = hslider("gain", 0.78, 0.0, 1.0, 0.01);
gate     = button("gate");
wub_rate = hslider("wub_rate", 5.0, 0.5, 16.0, 0.1);
growl    = hslider("growl", 0.92, 0.1, 1.5, 0.05);

// Juicy, glossy Kawaii Riddim / Future Bass talking FM wub stab (dead-mono sub + wide OTT-style sparkling FM mid!)
env = en.adsr(0.0025, 0.14, 0.84, 0.040, gate);
// Rubbery pitch-drop bounce on attack + tempo-friendly talking "yoi/wub" vowel curve
p_drop = 1.0 + 0.32 * en.ar(0.0008, 0.032, gate);
fp = max(25.0, freq * p_drop);
talk_env = en.ar(0.010, 0.19, gate);
lfo = 0.5 + 0.5 * os.osc(wub_rate);
mod_amt = (0.36 + 0.64 * talk_env) * (0.46 + 0.54 * lfo) * growl;

// Dead-mono clean sub foundation
sub = os.osc(freq) * 0.48;

// Dense rubbery FM talking riddim mid-bass (2:1 + 3:1 + 5:1 metallic FM growl + unison bite)
fm_car = os.osc(fp * 2.0
              + os.osc(fp * 3.0) * (fp * 7.6 * mod_amt)
              + os.osc(fp * 5.0) * (fp * 3.4 * mod_amt));
saw_grit = (os.sawtooth(fp * 2.0 * 0.993) + os.sawtooth(fp * 2.0 * 1.007)) * 0.28;
mid_raw = (fm_car * 0.76 + saw_grit) : ma.tanh(_ * (1.9 + 1.8 * mod_amt));

// Expressive dual talking vowel formant sweep ("oo -> ah -> yee": F1 330->860 Hz, F2 900->2650 Hz) + resonant lowpass
f_lp = max(400.0, min(11500.0, 520.0 + 7800.0 * mod_amt));
f_vow1 = max(310.0, min(940.0, 330.0 + 520.0 * mod_amt));
f_vow2 = max(880.0, min(2800.0, 900.0 + 1750.0 * talk_env));
mid_shaped = mid_raw
           : fi.highpass(2, 165.0)
           : fi.resonlp(f_lp, 1.4, 1.0)
           : fi.peak_eq(3.5, f_vow1, f_vow1 * 0.30)
           : fi.peak_eq(3.8, f_vow2, f_vow2 * 0.28)
           : fi.high_shelf(3.0, 4200.0)
           : fi.lowpass(2, 13200.0) : *(1.6) : ma.tanh : *(0.625);

// Glossy band-limited OTT-style top-end sparkle fizz locked to the wub envelope!
fizz = (no.pink_noise : fi.bandpass(2, 4200.0, 12200.0)) * (0.070 * mod_amt);

// Wide stereo dimension spread ONLY on mid/high (> 175 Hz) while sub stays 100% phase-locked mono!
d_l = 52.0 + 18.0 * os.osc(2.1);
d_r = 52.0 - 18.0 * os.osc(2.1);
midL = (mid_shaped + fizz) * 0.62 + (mid_shaped : de.fdelay(128, d_l)) * 0.38;
midR = (mid_shaped + fizz) * 0.62 + (mid_shaped : de.fdelay(128, d_r)) * 0.38;

process = (sub + midL * 0.70) * env * gain * 0.60, (sub + midR * 0.70) * env * gain * 0.60;
_soft_lim(x) = select2(abs(x) > 0.85, x, select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));
effect = _soft_lim, _soft_lim;  // transparent below 0.85, soft-knee ceiling at 1.0
"""

SYNTH_PRESETS: dict[str, str] = {
    # Core vibewhl synths
    "supersaw": _SUPERSAW_DSP,
    "reese_bass": _REESE_BASS_DSP,
    "fm_bell": _FM_BELL_DSP,
    "pluck": _PLUCK_DSP,
    "acid_303": _ACID_303_DSP,
    "cinema_braaam": _CINEMA_BRAAAM_DSP,
    "lush_pad": _LUSH_PAD_DSP,
    "sub_808": _SUB_808_DSP,
    "rhodes_ep": _RHODES_EP_DSP,
    "warm_lead": _WARM_LEAD_DSP,
    "choir_pad": _CHOIR_PAD_DSP,
    "arp_pluck": _ARP_PLUCK_DSP,
    # vibewhl catalog synths
    "sub_bass": _SUB_BASS_DSP,
    "dark_pad": _DARK_PAD_DSP,
    "synth_strings": _SYNTH_STRINGS_DSP,
    "music_box": _MUSIC_BOX_DSP,
    "analog_brass": _ANALOG_BRASS_DSP,
    "fm_bass": _FM_BASS_DSP,
    "marimba": _MARIMBA_DSP,
    "kalimba": _KALIMBA_DSP,
    "chiptune": _CHIPTUNE_DSP,
    "glass_pad": _GLASS_PAD_DSP,
    "saw_lead": _SAW_LEAD_DSP,
    # vibewhl friendly ID aliases
    "epiano": _RHODES_EP_DSP,
    "pluck_guitar": _PLUCK_DSP,
    "bass808": _SUB_808_DSP,
    "reese": _REESE_BASS_DSP,
    "pad": _LUSH_PAD_DSP,
    "strings": _SYNTH_STRINGS_DSP,
    "bell": _FM_BELL_DSP,
    "lead": _SAW_LEAD_DSP,
    "choir": _CHOIR_PAD_DSP,
    # classic synthesizers
    "triple_osc": _TRIPLE_OSC_DSP,
    "organic": _ORGANIC_DSP,
    "nes": _NES_DSP,
    "sid": _SID_DSP,
    "monstro": _MONSTRO_DSP,
    "bit_invader": _BIT_INVADER_DSP,
    # High-BPM Rave / Circus / Denpa synths
    "hyper_supersaw": _HYPER_SUPERSAW_DSP,
    "pulse_lead": _PULSE_LEAD_DSP,
    "formant_saw_lead": _FORMANT_SAW_LEAD_DSP,
    "rave_piano": _RAVE_PIANO_DSP,
    "overdrive_guitar": _OVERDRIVE_GUITAR_DSP,
    "chiptune_arp": _CHIPTUNE_ARP_DSP,
    "eerie_music_box": _EERIE_MUSIC_BOX_DSP,
    "calliope": _CALLIOPE_DSP,
    "dissonant_dark_pad": _DISSONANT_DARK_PAD_DSP,
    "grit_saw_bass": _GRIT_SAW_BASS_DSP,
    "staccato_pluck_bass": _STACCATO_PLUCK_BASS_DSP,
    "screaming_lead": _SCREAMING_LEAD_DSP,
    # LYNX-inspired smooth band-limited studio synths
    "lynx_supersaw": _LYNX_SUPERSAW_DSP,
    "lynx_lead": _LYNX_LEAD_DSP,
    "lynx_pad": _LYNX_PAD_DSP,
    "lynx_pluck": _LYNX_PLUCK_DSP,
    "lynx_reese": _LYNX_REESE_DSP,
    "lynx_bell": _LYNX_BELL_DSP,
    "kawaii_supersaw": _KAWAII_SUPERSAW_DSP,
    "kawaii_lead": _KAWAII_LEAD_DSP,
    "kawaii_glass_pluck": _KAWAII_GLASS_PLUCK_DSP,
    "kawaii_wub_bass": _KAWAII_WUB_BASS_DSP,
    "modal_mallet": _MODAL_MALLET_DSP,
    "juno_chorus_pad": _JUNO_CHORUS_PAD_DSP,
}

from vibewhl.instruments.faust_world import WORLD_SYNTH_PRESETS

SYNTH_PRESETS.update(WORLD_SYNTH_PRESETS)


def _clip_to_desc(desc: dict, val: float) -> float:
    """Clip a parameter value to its Faust descriptor [min, max] range.

    Unclamped values (e.g. cutoff=-50 or 999999) previously reached tf2s-based
    filters and produced NaN buffers; descriptor ranges are the contract.
    """
    lo = float(desc.get("min", -np.inf))
    hi = float(desc.get("max", np.inf))
    if lo > hi:
        lo, hi = hi, lo
    return float(np.clip(float(val), lo, hi))


def _preset_release_seconds(
    dsp_code: str, params: dict[str, float] | None = None
) -> float:
    """Longest release or resonator decay time in a Faust DSP string (seconds).

    Resolves `en.adsr` release arguments (numeric literals, `params` overrides,
    and `hslider` defaults), `decay_s`/`decay` sliders, and `pm.modeFilter`
    numeric T60 decay literals.
    """
    import re

    vals: list[float] = []
    for raw_rel in re.findall(
        r"en\.adsr\([^,]+,[^,]+,[^,]+,\s*([^,\)]+)\s*[,)]", dsp_code
    ):
        token = raw_rel.strip()
        try:
            vals.append(float(token))
            continue
        except ValueError:
            pass
        if params and token in params:
            vals.append(float(params[token]))
            continue
        slider_match = re.search(
            rf'hslider\(\s*"{re.escape(token)}"\s*,\s*([0-9]*\.?[0-9]+)',
            dsp_code,
        )
        if slider_match:
            vals.append(float(slider_match.group(1)))

    # Resonator decay sliders (e.g. PhysicalSynth decay_s or custom decay sliders)
    for decay_key in ("decay_s", "decay"):
        if params and decay_key in params:
            try:
                vals.append(float(params[decay_key]))
            except (TypeError, ValueError):
                pass
        else:
            dm = re.search(
                rf'hslider\(\s*"{decay_key}"\s*,\s*([0-9]*\.?[0-9]+)',
                dsp_code,
            )
            if dm:
                vals.append(float(dm.group(1)))

    # Explicit pm.modeFilter(freq_expr, t60_literal, gain) decay literals
    for raw_t60 in re.findall(
        r"pm\.modeFilter\(\s*(?:[^,()]|\([^()]*\))+\s*,\s*([0-9]*\.?[0-9]+)\s*,",
        dsp_code,
    ):
        try:
            vals.append(float(raw_t60))
        except ValueError:
            pass

    return float(np.clip(max(vals) if vals else 0.5, 0.08, 6.0))


_COMPILED_PARAM_DEFAULTS_CACHE: dict[tuple[str, int], dict[str, float]] = {}
_COMPILED_PARAM_SPECS_CACHE: dict[tuple[str, int], dict[str, ParameterSpec]] = {}


def clear_faust_compile_cache() -> None:
    """Clear the shared thread-safe Faust engine pool and reset its hit/miss stats."""
    from vibewhl.core.faust_util import clear_faust_engine_pool

    clear_faust_engine_pool()


def faust_compile_cache_stats() -> dict[str, int]:
    """Return hit/miss/size counts for the shared Faust engine pool."""
    from vibewhl.core.faust_util import get_faust_engine_pool_stats

    return get_faust_engine_pool_stats()


def _build_cc_curve_sr(
    cc_events: Sequence[CCEvent] | None,
    controller: int,
    default_val: int,
    tl: Timeline,
    num_samples: int,
    sr: int,
) -> np.ndarray:
    """Build a sample-indexed 0.0..1.0 CC curve at `sr`."""
    default_norm = default_val / 127.0
    curve = np.full(num_samples, default_norm, dtype=np.float32)
    if not cc_events:
        return curve
    pts = sorted(
        [
            (
                round(tl.beats_to_seconds(c.beat) * sr),
                float(np.clip(c.value, 0, 127)) / 127.0,
            )
            for c in cc_events
            if c.controller == controller
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return curve
    if pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [num_samples],
            dtype=np.float64,
        )
        ys = np.array(
            [default_norm, default_norm] + [p[1] for p in pts] + [pts[-1][1]],
            dtype=np.float64,
        )
    else:
        xs = np.array([0] + [p[0] for p in pts] + [num_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(num_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _skip_faust_ws_and_comments(code: str, i: int) -> int:
    """Advance index past whitespace, `//` line comments, and `/* ... */` block comments."""
    n = len(code)
    while i < n:
        ch = code[i]
        if ch.isspace():
            i += 1
        elif ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
        elif ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            i = n if end == -1 else end + 2
        else:
            break
    return i


_FAUST_PRECISION_QUALIFIERS = frozenset(
    {"singleprecision", "doubleprecision", "quadprecision", "fixedpointprecision"}
)
_POLY_EFFECT_PREFIXES = ("/Sequencer/DSP2", "/Polyphonic/Effect")


def _normalize_effect_param_key(key: str) -> str:
    """Map polyphonic wrapper effect parameter paths to standalone effect descriptor paths."""
    for prefix in _POLY_EFFECT_PREFIXES:
        if key.startswith(prefix + "/"):
            return key[len(prefix) :]
    return key


def _find_top_level_defs(dsp_code: str, ident: str) -> list[tuple[int, int, int]]:
    """Find top-level Faust definitions `<ident> = ...;` outside comments, strings, and nested blocks.

    Returns a list of ``(ident_start, ident_end, eq_index)`` tuples.
    """
    n = len(dsp_code)
    i = 0
    depth = 0
    at_stmt_start = True
    found: list[tuple[int, int, int]] = []

    while i < n:
        i = _skip_faust_ws_and_comments(dsp_code, i)
        if i >= n:
            break
        ch = dsp_code[i]
        if ch == '"':
            i += 1
            while i < n:
                if dsp_code[i] == "\\" and i + 1 < n:
                    i += 2
                elif dsp_code[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            if depth == 0:
                at_stmt_start = False
            continue
        if ch in "({[":
            depth += 1
            at_stmt_start = False
            i += 1
            continue
        if ch in ")}]":
            depth = max(0, depth - 1)
            i += 1
            continue
        if ch == ";":
            if depth == 0:
                at_stmt_start = True
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (dsp_code[i].isalnum() or dsp_code[i] == "_"):
                i += 1
            token = dsp_code[start:i]
            if depth == 0 and at_stmt_start:
                if token in _FAUST_PRECISION_QUALIFIERS:
                    # Preserve statement-start status so `singleprecision process = ...;` is matched
                    continue
                if token == ident:
                    j = _skip_faust_ws_and_comments(dsp_code, i)
                    if (
                        j < n
                        and dsp_code[j] == "="
                        and (j + 1 >= n or dsp_code[j + 1] != "=")
                    ):
                        found.append((start, i, j))
            if depth == 0:
                at_stmt_start = False
            continue
        if depth == 0:
            at_stmt_start = False
        i += 1

    return found


def _rename_top_level_def(dsp_code: str, old_name: str, new_name: str) -> str:
    """Rename top-level Faust definitions of `old_name` to `new_name`."""
    defs = _find_top_level_defs(dsp_code, old_name)
    if not defs:
        return dsp_code
    out = dsp_code
    for start, end, _ in reversed(defs):
        out = out[:start] + new_name + out[end:]
    return out


def _rewrite_dsp_for_effect(dsp_code: str) -> str:
    """Rewrite a Faust DSP so its top-level `process` is renamed and `process = _, _ :> effect;` runs."""
    return (
        _rename_top_level_def(dsp_code, "process", "_vibewhl_voice_process")
        + "\nprocess = _, _ :> effect;\n"
    )


def _rewrite_dsp_bypass_effect(dsp_code: str) -> str:
    """Rewrite a Faust DSP so its top-level `effect` is bypassed (`effect = _, _;`)."""
    return (
        _rename_top_level_def(dsp_code, "effect", "_vibewhl_orig_effect")
        + "\neffect = _, _;\n"
    )


def _has_non_identity_effect(dsp_code: str) -> bool:
    defs = _find_top_level_defs(dsp_code, "effect")
    if not defs:
        return False
    _, _, eq_idx = defs[-1]
    n = len(dsp_code)
    i = eq_idx + 1
    depth = 0
    rhs_parts: list[str] = []
    while i < n:
        i = _skip_faust_ws_and_comments(dsp_code, i)
        if i >= n:
            break
        ch = dsp_code[i]
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if dsp_code[i] == "\\" and i + 1 < n:
                    i += 2
                elif dsp_code[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            rhs_parts.append(dsp_code[start:i])
            continue
        if ch in "({[":
            depth += 1
            rhs_parts.append(ch)
            i += 1
            continue
        if ch in ")}]":
            depth = max(0, depth - 1)
            rhs_parts.append(ch)
            i += 1
            continue
        if ch == ";" and depth == 0:
            break
        rhs_parts.append(ch)
        i += 1
    expr = "".join(rhs_parts)
    return expr not in ("_,_", "(_,_)")


def _stream_downsample_add(
    src_os: np.ndarray,
    render_sr: int,
    target_sr: int,
    out_1x: np.ndarray,
    dst_start_1x: int,
    *,
    os_factor: int,
    block_peaks: np.ndarray | None = None,
    chunk_frames: int = 65536,
) -> None:
    """Stream-downsample a `(2, N_os)` float32 span via `soxr.ResampleStream` and accumulate into `out_1x`."""
    n_os = src_os.shape[1]
    if n_os <= 0:
        return
    total_1x = out_1x.shape[1]
    if dst_start_1x >= total_1x:
        return

    if block_peaks is not None and block_peaks.size > 0:
        blk_os = 4096 * os_factor
        n_blks = block_peaks.shape[0]
        pos = 0
        while pos < n_os:
            b_idx = (dst_start_1x + (pos // os_factor)) // 4096
            if b_idx >= n_blks:
                break
            b_end_1x = (b_idx + 1) * 4096 - dst_start_1x
            next_pos = min(n_os, max(pos + blk_os, b_end_1x * os_factor))
            seg = src_os[:, pos:next_pos]
            if seg.size:
                block_peaks[b_idx] += np.float32(np.max(np.abs(seg)))
            pos = next_pos

    rs = soxr.ResampleStream(
        render_sr, target_sr, num_channels=2, dtype=np.float32, quality="HQ"
    )
    w = 0
    for s in range(0, n_os, chunk_frames):
        s_end = min(n_os, s + chunk_frames)
        y = rs.resample_chunk(
            np.ascontiguousarray(src_os[:, s:s_end].T, dtype=np.float32),
            last=(s_end >= n_os),
        )
        if y.shape[0] > 0:
            dst_pos = dst_start_1x + w
            if dst_pos >= total_1x:
                break
            take = min(y.shape[0], total_1x - dst_pos)
            out_1x[:, dst_pos : dst_pos + take] += y[:take].T
            w += take


def _build_pitch_bend_curve_sr(
    pitch_bends: Sequence[PitchBendEvent] | None,
    tl: Timeline,
    num_samples: int,
    sr: int,
) -> np.ndarray:
    """Build a sample-indexed pitch-bend curve in semitones at `sr`."""
    curve = np.zeros(num_samples, dtype=np.float32)
    if not pitch_bends:
        return curve
    pts = sorted(
        [
            (round(tl.beats_to_seconds(pb.beat) * sr), float(pb.semitones))
            for pb in pitch_bends
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return curve
    # Hold 0.0 before the first event if the first event starts after sample 0
    if pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [num_samples],
            dtype=np.float64,
        )
        ys = np.array([0.0, 0.0] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [num_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(num_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def _resample_control_array(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Resample a 1D float32 control array to `target_len` via linear interpolation."""
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == target_len:
        return arr
    if arr.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if arr.size == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)


_NONLINEAR_EFFECT_RE = re.compile(
    r"\b(?:tanh|atan|atan2|cubicnl|softclip|hardclip|clip|fold|dist|overdrive|pow|aa\.\w+)\b|\^",
    re.IGNORECASE,
)


def _global_effect_is_linear(dsp_code: str) -> bool:
    """Return True if the Faust ``effect = ...;`` clause contains only linear DSP."""
    m = re.search(r"^\s*effect\s*=(.+?);", dsp_code, re.MULTILINE | re.DOTALL)
    if not m:
        return True
    body = m.group(1)
    return _NONLINEAR_EFFECT_RE.search(body) is None


def _estimate_peak_polyphony(
    notes: Sequence[NoteEvent], tl: Timeline, release_sec: float
) -> int:
    """Return maximum simultaneous active+releasing note count via sweep-line."""
    if not notes:
        return 0
    events: list[tuple[float, int]] = []
    rel = max(0.0, float(release_sec))
    for n in notes:
        s = tl.note_start_seconds(n)
        e = s + tl.note_duration_seconds(n) + rel
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda item: (item[0], item[1]))
    cur = 0
    peak = 0
    for _t, delta in events:
        cur += delta
        peak = max(peak, cur)
    return peak


def _preallocate_poly_note_batches(
    scheduled: Sequence[tuple[int, int, float, float]],
    *,
    max_voices: int,
    release_sec: float,
    static_voices: bool = False,
) -> list[list[tuple[int, int, float, float]]]:
    """Partition scheduled notes into voice-safe batches so DawDreamer never steals releasing voices.

    Each returned batch has at most ``max_voices`` simultaneously active+releasing
    notes at any point in time (and at most ``max_voices`` total notes when
    ``static_voices=True``, because DawDreamer with ``dynamic_voices=False`` never
    returns released voices to the free pool), eliminating DawDreamer C++
    ``Steal release voice`` messages without mutating file descriptors or dropping notes.
    """
    if not scheduled or max_voices <= 0:
        return [list(scheduled)] if scheduled else []
    ordered = sorted(scheduled, key=lambda item: (item[2], item[0]))
    if static_voices:
        return [ordered[i : i + max_voices] for i in range(0, len(ordered), max_voices)]
    # Safety margin slightly above DawDreamer's release_length window
    rel_pad = max(0.0, float(release_sec)) + 0.02
    batches: list[list[tuple[int, int, float, float]]] = []
    batch_slots: list[list[float]] = []

    for note_tuple in ordered:
        _pitch, _vel, start_s, dur_s = note_tuple
        busy_until = start_s + dur_s + rel_pad
        placed = False
        for b_idx, slots in enumerate(batch_slots):
            # Find a slot that is free before start_s
            best_slot = -1
            for s_idx, free_at in enumerate(slots):
                if free_at <= start_s:
                    best_slot = s_idx
                    break
            if best_slot >= 0:
                slots[best_slot] = busy_until
                batches[b_idx].append(note_tuple)
                placed = True
                break
            if len(slots) < max_voices:
                slots.append(busy_until)
                batches[b_idx].append(note_tuple)
                placed = True
                break
        if not placed:
            batches.append([note_tuple])
            batch_slots.append([busy_until])
    return batches


class Synth(ExpressiveInstrumentMixin):
    """Polyphonic Faust DSP synthesizer backed by DawDreamer.

    Supports MIDI CC events (CC1/CC7/CC11/CC64/CC74), continuous ``PitchBendEvent``s,
    per-note ``slide``/``porta``/``fine_pitch_cents``/``pan``/``expression``,
    microtonal ``TuningSystem`` objects, Faust ``param_automation``, and safe
    Python-side 2x/4x ``soxr`` oversampling (never ``-double`` in compile flags).
    """

    #: DawDreamer RenderEngine block size for fast polyphonic mode (~10.67 ms at 48 kHz).
    AUTOMATION_BLOCK_SIZE: int = 512
    #: Finer block size for expressive voice-lane pitch/slide/bend mode (~1.33 ms at 48 kHz).
    EXPRESSIVE_BLOCK_SIZE: int = 64

    def __init__(
        self,
        preset: str = "supersaw",
        *,
        dsp_code: str | None = None,
        params: dict[str, float] | None = None,
        num_voices: Annotated[
            int,
            Param(min=1, unit="voices", description="Maximum polyphonic voice count"),
        ] = 12,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=4,
                choices=(1, 2, 4),
                unit="x",
                description="Python-side oversampling factor (1, 2, or 4)",
            ),
        ] = 1,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
        adaptive_oversample: bool = True,
    ) -> None:
        from vibewhl.instruments._voice_mod import validate_voice_mode

        if oversample not in (1, 2, 4):
            raise ValueError(f"oversample must be 1, 2, or 4, got {oversample}")
        if dsp_code is not None:
            self.preset = preset
            self.dsp_code = dsp_code
        else:
            if preset not in SYNTH_PRESETS:
                from vibewhl.theory._suggestions import format_unknown_name_error

                raise ValueError(
                    format_unknown_name_error("synth preset", preset, SYNTH_PRESETS)
                )
            self.preset = preset
            self.dsp_code = SYNTH_PRESETS[preset]
        self.params: dict[str, float] = dict(params or {})
        self.num_voices = int(num_voices)
        self.oversample = int(oversample)
        self.voice_mode = validate_voice_mode(voice_mode)
        self.glide_ms = max(0.0, float(glide_ms))
        self.adaptive_oversample = bool(adaptive_oversample)

    def _resolve_effective_oversample(
        self,
        requested_os: int,
        notes: Sequence[NoteEvent],
        param_automation: Mapping[str, Any] | None,
        pitch_bends: Sequence[PitchBendEvent] | None,
    ) -> int:
        """Choose effective oversampling factor, stepping down only for provably low-aliasing cases."""
        if requested_os <= 1 or not self.adaptive_oversample:
            return requested_os
        if not notes:
            return 1
        max_midi = max(int(n.pitch) for n in notes)
        if pitch_bends:
            max_midi += 12
        has_auto = bool(param_automation)

        cls_name = type(self).__name__
        if cls_name == "SubtractiveSynth":
            drive = float(self.params.get("drive", 1.0))
            sync = float(self.params.get("osc_sync", 0.0))
            fm_amt = float(self.params.get("osc_fm_amount", 0.0))
            ring = float(self.params.get("ring_mod_amount", 0.0))
            res = float(self.params.get("resonance", 0.0))
            topo: tuple[Any, ...] = tuple(getattr(self, "topology_key", ()))
            osc1_w = str(topo[1]).lower() if len(topo) > 2 else "saw"
            osc2_w = str(topo[2]).lower() if len(topo) > 2 else "saw"
            osc2_lvl = float(self.params.get("osc2_level", 0.0))
            sub_lvl = float(self.params.get("sub_level", 0.0))
            sub_w = str(topo[3]).lower() if len(topo) > 3 else "sine"
            if (
                has_auto
                or drive > 1.05
                or sync > 0.0
                or fm_amt > 0.0
                or ring > 0.0
                or res > 0.75
            ):
                return requested_os
            if (
                osc1_w == "sine"
                and (osc2_lvl <= 1e-4 or osc2_w == "sine")
                and (sub_lvl <= 1e-4 or sub_w == "sine")
            ):
                return 1
            return requested_os

        if cls_name == "FMSynth":
            mod_index = float(self.params.get("mod_index", 1.0))
            feedback = float(self.params.get("feedback", 0.0))
            drive = float(self.params.get("drive", 1.0))
            if (
                has_auto
                or feedback > 0.01
                or drive > 1.05
                or mod_index > 0.1
                or max_midi > 60
            ):
                return requested_os
            return 1

        if cls_name == "ElectricPianoEngine":
            bark = float(self.params.get("bark", 0.0))
            bell = float(self.params.get("tine_bell", 0.0))
            if has_auto or bark > 0.35 or bell > 0.35 or max_midi > 60:
                return requested_os
            return 1

        # Generic Synth: only step down for very low-pitch, strictly linear DSPs
        if (
            not has_auto
            and max_midi <= 45
            and _NONLINEAR_EFFECT_RE.search(self.dsp_code) is None
            and "saw" not in self.dsp_code.lower()
            and "square" not in self.dsp_code.lower()
        ):
            return 1
        return requested_os

    def inspect(self) -> dict[str, Any]:
        """Return read-only zero-compile structural metadata for Synth."""
        from vibewhl.core.catalog import parse_faust_hsliders

        slider_defaults = {
            str(k): float(meta["default"])
            for k, meta in parse_faust_hsliders(self.dsp_code).items()
        }
        effective_params = {
            **slider_defaults,
            **{str(k): float(v) for k, v in self.params.items()},
        }
        return {
            "preset": str(self.preset),
            "custom_dsp": self.preset not in SYNTH_PRESETS
            or self.dsp_code != SYNTH_PRESETS.get(self.preset),
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "params": effective_params,
        }

    @classmethod
    def default_parameter_specs(
        cls, preset: str = "supersaw"
    ) -> dict[str, ParameterSpec]:
        """Return static parameter specs for a built-in Faust synth preset without JIT compilation."""
        from vibewhl.core.catalog import parse_faust_hsliders

        dsp = SYNTH_PRESETS.get(preset)
        if dsp is None:
            raise ValueError(f"Unknown synth preset '{preset}'")
        specs: dict[str, ParameterSpec] = {}
        for name, meta in parse_faust_hsliders(dsp).items():
            specs[str(name)] = ParameterSpec(
                name=str(name),
                default=float(meta["default"]),
                min_value=float(meta["min"]) if meta.get("min") is not None else None,
                max_value=float(meta["max"]) if meta.get("max") is not None else None,
                step=float(meta["step"]) if meta.get("step") is not None else None,
            )
        return specs

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """Return ``{param_name: ParameterSpec}`` from compiled Faust metadata."""
        dsp = str(getattr(self, "dsp_code", ""))
        cache_key = (dsp, int(self.num_voices))
        cached = _COMPILED_PARAM_SPECS_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

        from vibewhl.core.faust_util import acquire_faust_engine

        with acquire_faust_engine(
            dsp,
            sample_rate=SAMPLE_RATE,
            block_size=self.AUTOMATION_BLOCK_SIZE,
            num_voices=self.num_voices,
            group_voices=True,
            processor_name=self.preset,
        ) as pooled:
            params_desc = pooled.params_desc

        out: dict[str, ParameterSpec] = {}
        defaults: dict[str, float] = {}
        for desc in params_desc:
            short_name = str(desc["name"]).rsplit("/", 1)[-1]
            val = float(desc["value"])
            lo = float(desc["min"]) if desc.get("min") is not None else None
            hi = float(desc["max"]) if desc.get("max") is not None else None
            step = float(desc["step"]) if desc.get("step") is not None else None
            out[short_name] = ParameterSpec(
                name=short_name,
                default=val,
                min_value=lo,
                max_value=hi,
                step=step,
            )
            defaults[short_name] = val
        _COMPILED_PARAM_SPECS_CACHE[cache_key] = dict(out)
        _COMPILED_PARAM_DEFAULTS_CACHE[cache_key] = dict(defaults)
        return out

    def parameter_defaults(self) -> dict[str, float]:
        """Return ``{param_name: default}`` from the compiled Faust parameter metadata."""
        dsp = str(getattr(self, "dsp_code", ""))
        cache_key = (dsp, int(self.num_voices))
        cached = _COMPILED_PARAM_DEFAULTS_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
        specs = self.parameter_specs()
        return {name: float(spec.default) for name, spec in specs.items()}

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this Synth configuration to a lossless ``Preset``."""
        from vibewhl.core.presets import Preset

        params: dict[str, Any] = {
            **{str(k): float(v) for k, v in self.params.items()},
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }
        if self.preset not in SYNTH_PRESETS or self.dsp_code != SYNTH_PRESETS.get(
            self.preset
        ):
            params["dsp_code"] = self.dsp_code
        return Preset(
            name=name or self.preset,
            kind="synth",
            tags=list(tags or []),
            instrument=self.preset,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: Preset, *, allow_custom_dsp: bool = False) -> Synth:
        """Reconstruct a ``Synth`` from a ``Preset`` preserving oversample, voice count, and params.

        Arbitrary Faust ``dsp_code`` in preset payloads is rejected by default for
        security; pass ``allow_custom_dsp=True`` to explicitly opt in.
        """
        raw = dict(preset.params)
        num_voices = int(raw.pop("num_voices", 12))
        oversample = int(raw.pop("oversample", 1))
        voice_mode = str(raw.pop("voice_mode", "poly"))
        glide_ms = float(raw.pop("glide_ms", 0.0))
        dsp_code = raw.pop("dsp_code", None)
        if dsp_code is not None and not allow_custom_dsp:
            raise ValueError(
                f"Synth preset '{preset.name}' contains custom Faust 'dsp_code'; "
                "pass allow_custom_dsp=True to permit loading untrusted DSP code."
            )
        nested = raw.pop("params", None)
        synth_params: dict[str, float] = {}
        if isinstance(nested, Mapping):
            synth_params.update({str(k): float(v) for k, v in nested.items()})
        for k, v in raw.items():
            if isinstance(v, (int, float)):
                synth_params[str(k)] = float(v)
        return cls(
            preset.instrument or "supersaw",
            dsp_code=str(dsp_code) if dsp_code is not None else None,
            params=synth_params or None,
            num_voices=num_voices,
            oversample=oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
        )

    @property
    def parameter_names(self) -> list[str]:
        """Names of all compiled Faust parameters exposed by this synth."""
        return list(self.parameter_defaults())

    def _resolve_param_automations(
        self,
        descs: list[dict[str, Any]],
        tl: Timeline,
        total_samples: int,
        render_samples: int,
        render_sr: int,
        param_automation: Mapping[str, Any] | None,
        cc_events: Sequence[CCEvent] | None,
        *,
        allow_missing: bool = False,
        matched_keys: set[str] | None = None,
        available_names: set[str] | None = None,
        key_normalizer: Any | None = None,
    ) -> dict[str, np.ndarray]:
        """Resolve `param_automation` and mapped CCs (CC1, CC74) to `render_samples` arrays."""
        resolved: dict[str, np.ndarray] = {}
        short_to_desc: dict[str, dict[str, Any]] = {}
        full_to_desc: dict[str, dict[str, Any]] = {}
        for d in descs:
            full_name = str(d["name"])
            short = full_name.rsplit("/", 1)[-1]
            short_to_desc[short] = d
            full_to_desc[full_name] = d
            if key_normalizer is not None:
                norm_full = key_normalizer(full_name)
                if norm_full != full_name and norm_full not in full_to_desc:
                    full_to_desc[norm_full] = d
            if available_names is not None:
                available_names.add(short)

        if param_automation:
            from vibewhl.core.modulation import evaluate_modulator

            for key, source in param_automation.items():
                raw_key = str(key)
                norm_key = (
                    key_normalizer(raw_key) if key_normalizer is not None else raw_key
                )
                if norm_key.startswith("/"):
                    desc = full_to_desc.get(norm_key)
                else:
                    desc = (
                        full_to_desc.get(norm_key)
                        or next(
                            (
                                d
                                for full, d in full_to_desc.items()
                                if full.endswith(f"/{norm_key}")
                            ),
                            None,
                        )
                        or short_to_desc.get(norm_key)
                    )
                if desc is None:
                    if allow_missing:
                        continue
                    available = ", ".join(short_to_desc)
                    raise ValueError(
                        f"Synth '{self.preset}' has no Faust hslider parameter '{key}'. "
                        f"Available: {available}"
                    )
                if matched_keys is not None:
                    matched_keys.add(str(key))
                target_name = str(desc["name"])
                if isinstance(source, np.ndarray):
                    arr = np.asarray(source, dtype=np.float32).reshape(-1)
                else:
                    arr = np.asarray(
                        evaluate_modulator(source, tl, total_samples, target=str(key)),
                        dtype=np.float32,
                    ).reshape(-1)
                if arr.size < total_samples:
                    arr = np.pad(arr, (0, total_samples - arr.size), mode="edge")
                arr = arr[:total_samples]
                if render_samples != total_samples:
                    arr = _resample_control_array(arr, render_samples)
                arr = np.clip(
                    arr,
                    float(desc.get("min", -np.inf)),
                    float(desc.get("max", np.inf)),
                )
                resolved[target_name] = arr.astype(np.float32)

        # Map CC1 (Mod Wheel) and CC74 (Brightness / Cutoff) to matching Faust sliders if not explicitly automated
        if cc_events:
            has_cc1 = any(c.controller == 1 for c in cc_events)
            if has_cc1:
                cc1 = _build_cc_curve_sr(cc_events, 1, 0, tl, render_samples, render_sr)
                for candidate in (
                    "vowel",
                    "vibrato",
                    "bow_pressure",
                    "breath",
                    "mod",
                    "cc1",
                ):
                    desc = short_to_desc.get(candidate)
                    if desc is not None and str(desc["name"]) not in resolved:
                        lo = float(desc.get("min", 0.0))
                        hi = float(desc.get("max", 1.0))
                        resolved[str(desc["name"])] = (lo + cc1 * (hi - lo)).astype(
                            np.float32
                        )
                        break

            has_cc74 = any(c.controller == 74 for c in cc_events)
            if has_cc74:
                cc74 = _build_cc_curve_sr(
                    cc_events, 74, 64, tl, render_samples, render_sr
                )
                cc74_desc = short_to_desc.get("cc74")
                if cc74_desc is not None and str(cc74_desc["name"]) not in resolved:
                    lo = float(cc74_desc.get("min", 0.0))
                    hi = float(cc74_desc.get("max", 1.0))
                    resolved[str(cc74_desc["name"])] = (lo + cc74 * (hi - lo)).astype(
                        np.float32
                    )
                else:
                    desc = short_to_desc.get("cutoff")
                    if desc is not None and str(desc["name"]) not in resolved:
                        lo = float(desc.get("min", 100.0))
                        hi = float(desc.get("max", 10000.0))
                        if lo > 0.0 and hi / max(lo, 1e-6) > 20.0:
                            # Log-scaled frequency sweep for Hz cutoffs
                            curve = lo * np.power(hi / lo, cc74.astype(np.float64))
                            resolved[str(desc["name"])] = curve.astype(np.float32)
                        else:
                            resolved[str(desc["name"])] = (
                                lo + cc74 * (hi - lo)
                            ).astype(np.float32)

            has_cc11 = any(c.controller == 11 for c in cc_events)
            if has_cc11:
                cc11_desc = short_to_desc.get("cc11")
                if cc11_desc is not None and str(cc11_desc["name"]) not in resolved:
                    cc11 = _build_cc_curve_sr(
                        cc_events, 11, 127, tl, render_samples, render_sr
                    )
                    lo = float(cc11_desc.get("min", 0.0))
                    hi = float(cc11_desc.get("max", 1.0))
                    resolved[str(cc11_desc["name"])] = (lo + cc11 * (hi - lo)).astype(
                        np.float32
                    )

        return resolved

    def _needs_expressive_lanes(
        self,
        notes: Sequence[NoteEvent],
        pitch_bends: Sequence[PitchBendEvent] | None,
        tuning: Any | None,
    ) -> bool:
        if tuning is not None or pitch_bends:
            return True
        for n in notes:
            if (
                abs(n.fine_pitch_cents) > 1e-4
                or n.slide
                or n.porta
                or abs(n.pan) > 1e-3
                or abs(float(n.mod_x) - 0.5) > 1e-4
                or abs(float(n.mod_y) - 0.5) > 1e-4
                or (
                    n.expression is not None
                    and (
                        n.expression.pitch
                        or n.expression.timbre
                        or n.expression.pressure
                    )
                )
            ):
                return True
        return False

    def _render_expressive_lanes(
        self,
        notes: Sequence[NoteEvent],
        *,
        tl: Timeline,
        total_sec: float,
        total_samples: int,
        render_sr: int,
        render_samples: int,
        os_factor: int,
        cc_events: Sequence[CCEvent] | None,
        pitch_bends: Sequence[PitchBendEvent] | None,
        param_automation: Mapping[str, Any] | None,
        tuning: Any | None,
        sustain_downs_s: list[float],
        sustain_ups_s: list[float],
        slide_time_ms: float,
        allow_missing_auto: bool = False,
        matched_auto_keys: set[str] | None = None,
        available_param_names: set[str] | None = None,
        out: np.ndarray | None = None,
        down_out: np.ndarray | None = None,
        cc_gain_curves: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
        block_peaks: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render notes across monophonic voice lanes for exact microtonal/slide/bend/pan accuracy."""
        from vibewhl.core.faust_util import acquire_faust_engine

        sorted_notes = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
        is_mono_family = self.voice_mode in ("mono", "legato", "retrigger")
        max_lanes = 1 if is_mono_family else max(1, self.num_voices)
        # Each lane holds a list of (note, start_s, end_s)
        lanes: list[list[tuple[NoteEvent, float, float]]] = []
        lane_free_s: list[float] = []
        last_lane_idx = 0
        # Preset-aware: a lane stays busy until the preset's own adsr release has rung
        # out (the fixed 80 ms margin truncated long releases, then the lane was stolen).
        release_margin_s = 0.05 + _preset_release_seconds(self.dsp_code, self.params)

        for note in sorted_notes:
            s_on = tl.note_start_seconds(note)
            if round(s_on * render_sr) >= render_samples:
                continue
            s_off = s_on + tl.note_duration_seconds(note)
            s_off = extend_for_sustain_seconds(
                s_off, sustain_downs_s, sustain_ups_s, total_sec
            )

            if (note.slide or note.porta) and lanes:
                chosen = last_lane_idx
                lanes[chosen].append((note, s_on, s_off))
                lane_free_s[chosen] = max(lane_free_s[chosen], s_off + release_margin_s)
                continue

            chosen = -1
            for idx, free_at in enumerate(lane_free_s):
                if s_on >= free_at:
                    chosen = idx
                    break
            if chosen == -1:
                if len(lanes) < max_lanes:
                    chosen = len(lanes)
                    lanes.append([])
                    lane_free_s.append(0.0)
                else:
                    # Steal the earliest-finishing lane
                    chosen = int(np.argmin(lane_free_s))
            lanes[chosen].append((note, s_on, s_off))
            lane_free_s[chosen] = s_off + release_margin_s
            last_lane_idx = chosen

        pb_ratio: np.ndarray | None = None
        if pitch_bends:
            pb_semis = _build_pitch_bend_curve_sr(
                pitch_bends, tl, render_samples, render_sr
            )
            pb_ratio = np.power(
                np.float32(2.0), pb_semis.astype(np.float32) / np.float32(12.0)
            )

        block_size = self.EXPRESSIVE_BLOCK_SIZE * os_factor
        if down_out is not None:
            result_buf = down_out
        elif out is not None:
            result_buf = out
        else:
            out = np.zeros((2, render_samples), dtype=np.float32)
            result_buf = out
        if not lanes:
            return result_buf

        with acquire_faust_engine(
            self.dsp_code,
            sample_rate=render_sr,
            block_size=block_size,
            num_voices=0,
            processor_name=f"{self.preset}_expr",
        ) as pooled:
            engine = pooled.engine
            proc = pooled.processor
            descs = list(pooled.params_desc)

            short_to_desc = {str(d["name"]).rsplit("/", 1)[-1]: d for d in descs}

            auto_map = self._resolve_param_automations(
                descs,
                tl,
                total_samples,
                render_samples,
                render_sr,
                param_automation,
                cc_events,
                allow_missing=allow_missing_auto,
                matched_keys=matched_auto_keys,
                available_names=available_param_names,
            )

            freq_desc = short_to_desc.get("freq")
            gate_desc = short_to_desc.get("gate")
            gain_desc = short_to_desc.get("gain")
            freq_min = float(freq_desc.get("min", 20.0)) if freq_desc else 20.0
            freq_max = float(freq_desc.get("max", 20000.0)) if freq_desc else 20000.0

            # Resolve optional per-note timbre and pressure target controls
            pressure_desc: dict[str, Any] | None = short_to_desc.get("pressure")
            if pressure_desc is not None and str(pressure_desc["name"]) in auto_map:
                pressure_desc = None
            timbre_desc: dict[str, Any] | None = None
            for cand in (
                "timbre",
                "vowel",
                "cutoff",
                "brightness",
                "bow_pressure",
                "breath",
            ):
                cand_desc = short_to_desc.get(cand)
                if cand_desc is not None and str(cand_desc["name"]) not in auto_map:
                    timbre_desc = cand_desc
                    break

            t_default = 0.0
            if timbre_desc is not None:
                t_name = str(timbre_desc["name"])
                t_default = float(timbre_desc.get("value", 0.0))
                if self.params:
                    for key, val in self.params.items():
                        if t_name.endswith(f"/{key}") or t_name == key:
                            t_default = float(val)

            static_param_values: list[tuple[str, float]] = []
            if self.params:
                for desc in descs:
                    name = str(desc["name"])
                    for key, val in self.params.items():
                        if name.endswith(f"/{key}") or name == key:
                            static_param_values.append((name, _clip_to_desc(desc, val)))

            slide_samples_default = max(1, round((slide_time_ms / 1000.0) * render_sr))
            release_margin_samples = max(
                block_size, round(release_margin_s * render_sr)
            )

            def _partition_lane_spans(
                lane_notes: list[tuple[NoteEvent, float, float]],
            ) -> list[tuple[int, int, list[tuple[NoteEvent, float, float]]]]:
                spans: list[tuple[int, int, list[tuple[NoteEvent, float, float]]]] = []
                for entry in lane_notes:
                    _, s_on, s_off = entry
                    raw_i0 = round(s_on * render_sr)
                    if raw_i0 >= render_samples:
                        continue
                    i0 = max(0, raw_i0)
                    i1 = max(i0 + 1, min(render_samples, round(s_off * render_sr)))
                    span_s0 = (i0 // block_size) * block_size
                    span_s1 = min(render_samples, max(i1, i1 + release_margin_samples))
                    if down_out is not None and os_factor > 1:
                        rem_os = (span_s1 - span_s0) % os_factor
                        if rem_os != 0:
                            span_s1 = min(
                                render_samples, span_s1 + (os_factor - rem_os)
                            )
                    if spans and span_s0 <= spans[-1][1]:
                        prev_s0, prev_s1, prev_entries = spans[-1]
                        prev_entries.append(entry)
                        spans[-1] = (prev_s0, max(prev_s1, span_s1), prev_entries)
                    else:
                        spans.append((span_s0, span_s1, [entry]))
                return spans

            def _prepare_lane_spans(
                lane_notes: list[tuple[NoteEvent, float, float]],
            ) -> list[
                tuple[
                    int,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray | None,
                    bool,
                    np.ndarray | None,
                    bool,
                    np.ndarray | None,
                    bool,
                    list[tuple[int, int, float, float]],
                ]
            ]:
                spans = _partition_lane_spans(lane_notes)
                if not spans:
                    return []

                prepared_spans: list[
                    tuple[
                        int,
                        int,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray | None,
                        bool,
                        np.ndarray | None,
                        bool,
                        np.ndarray | None,
                        bool,
                        list[tuple[int, int, float, float]],
                    ]
                ] = []

                for span_s0, span_s1, span_notes in spans:
                    span_len = span_s1 - span_s0
                    if span_len <= 0:
                        continue

                    span_has_pressure = pressure_desc is not None and any(
                        n.expression is not None and bool(n.expression.pressure)
                        for n, _, _ in span_notes
                    )
                    pressure_arr: np.ndarray | None = (
                        np.zeros(span_len, dtype=np.float32)
                        if span_has_pressure
                        else None
                    )
                    has_pressure_slider = False
                    span_has_timbre = timbre_desc is not None and any(
                        n.expression is not None and bool(n.expression.timbre)
                        for n, _, _ in span_notes
                    )
                    timbre_arr: np.ndarray | None = (
                        np.full(span_len, t_default, dtype=np.float32)
                        if span_has_timbre
                        else None
                    )
                    has_timbre = False

                    first_hz = resolve_note_hz(
                        span_notes[0][0].pitch,
                        span_notes[0][0].fine_pitch_cents,
                        tuning,
                    )
                    freq_arr = np.full(span_len, first_hz, dtype=np.float32)
                    gate_arr = np.zeros(span_len, dtype=np.float32)
                    gain_arr = np.full(
                        span_len,
                        float(span_notes[0][0].velocity) / 127.0,
                        dtype=np.float32,
                    )
                    span_has_pan = any(abs(n.pan) > 1e-3 for n, _, _ in span_notes)
                    pan_arr: np.ndarray | None = (
                        np.zeros(span_len, dtype=np.float32) if span_has_pan else None
                    )
                    has_pan = False
                    mod_xy_spans: list[tuple[int, int, float, float]] = []

                    prev_hz = first_hz
                    prev_end_idx = -1

                    for idx_in_span, (note, s_on, s_off) in enumerate(span_notes):
                        raw_i0 = round(s_on * render_sr) - span_s0
                        if raw_i0 >= span_len:
                            continue
                        i0 = max(0, raw_i0)
                        i1 = max(
                            i0 + 1, min(span_len, round(s_off * render_sr) - span_s0)
                        )
                        target_hz = resolve_note_hz(
                            note.pitch, note.fine_pitch_cents, tuning
                        )
                        vel = float(np.clip(note.velocity, 0, 127)) / 127.0

                        # Determine tail boundary until next note starts so pitch/gain hold cleanly during release
                        if idx_in_span + 1 < len(span_notes):
                            next_i0 = max(
                                i1,
                                min(
                                    span_len,
                                    round(span_notes[idx_in_span + 1][1] * render_sr)
                                    - span_s0,
                                ),
                            )
                        else:
                            next_i0 = span_len

                        is_glide = (note.slide or note.porta) and idx_in_span > 0
                        if is_glide:
                            if (
                                self.voice_mode == "retrigger"
                                and prev_end_idx >= i0 >= block_size
                            ):
                                gate_arr[max(0, i0 - block_size) : i0] = 0.0
                            glide_len = (
                                (i1 - i0)
                                if note.slide
                                else min(i1 - i0, slide_samples_default)
                            )
                            glide_len = max(1, glide_len)
                            t_ramp = np.linspace(0.0, 1.0, glide_len, dtype=np.float32)
                            glide_hz = (
                                np.float32(prev_hz)
                                * np.power(
                                    np.float32(target_hz / max(1e-3, prev_hz)), t_ramp
                                )
                            ).astype(np.float32, copy=False)
                            freq_arr[i0 : i0 + glide_len] = glide_hz
                            if i0 + glide_len < next_i0:
                                freq_arr[i0 + glide_len : next_i0] = target_hz
                        else:
                            # Insert a brief 1-block gate-off retrigger gap if touching/stealing previous note
                            if (
                                self.voice_mode != "legato"
                                and prev_end_idx >= i0 >= block_size
                            ):
                                gate_arr[max(0, i0 - block_size) : i0] = 0.0
                            freq_arr[i0:next_i0] = target_hz

                        # Truncate any stolen/previous note's gate beyond this replacement note's release
                        if prev_end_idx > i1:
                            gate_arr[i1:prev_end_idx] = 0.0

                        # Reset this note's timbre span to default before applying optional expression
                        if timbre_arr is not None:
                            timbre_arr[i0:next_i0] = t_default

                        # Per-note expression curves (pitch in cents, pressure 0..1, timbre 0..1)
                        if note.expression is not None:
                            if note.expression.pitch:
                                sorted_pitch = sorted(
                                    note.expression.pitch, key=lambda pt: pt[0]
                                )
                                expr_xs = [
                                    i0
                                    + round(
                                        (
                                            tl.beats_to_seconds(note.start_beat + b_off)
                                            - s_on
                                        )
                                        * render_sr
                                    )
                                    for b_off, _ in sorted_pitch
                                ]
                                expr_ys = [float(c) for _, c in sorted_pitch]
                                seg_idx = np.arange(i0, i1, dtype=np.float64)
                                cents_curve = np.interp(seg_idx, expr_xs, expr_ys)
                                freq_arr[i0:i1] *= np.power(
                                    np.float32(2.0),
                                    (cents_curve / 1200.0).astype(np.float32),
                                )
                            if note.expression.pressure:
                                sorted_pres = sorted(
                                    note.expression.pressure, key=lambda pt: pt[0]
                                )
                                p_xs = [
                                    i0
                                    + round(
                                        (
                                            tl.beats_to_seconds(note.start_beat + b_off)
                                            - s_on
                                        )
                                        * render_sr
                                    )
                                    for b_off, _ in sorted_pres
                                ]
                                p_ys = [
                                    float(np.clip(v, 0.0, 1.0)) for _, v in sorted_pres
                                ]
                                seg_idx = np.arange(i0, i1, dtype=np.float64)
                                p_norm = np.interp(seg_idx, p_xs, p_ys).astype(
                                    np.float32
                                )
                                if pressure_arr is not None:
                                    pressure_arr[i0:i1] = p_norm
                                    if i1 < next_i0:
                                        pressure_arr[i1:next_i0] = (
                                            float(p_norm[-1])
                                            if p_norm.size > 0
                                            else 0.0
                                        )
                                    has_pressure_slider = True
                                    gain_arr[i0:next_i0] = vel
                                else:
                                    p_curve = (vel * p_norm).astype(np.float32)
                                    gain_arr[i0:i1] = p_curve
                                    if i1 < next_i0:
                                        gain_arr[i1:next_i0] = (
                                            float(p_curve[-1])
                                            if p_curve.size > 0
                                            else vel
                                        )
                            else:
                                gain_arr[i0:next_i0] = vel
                            if (
                                note.expression.timbre
                                and timbre_desc is not None
                                and timbre_arr is not None
                            ):
                                sorted_timbre = sorted(
                                    note.expression.timbre, key=lambda pt: pt[0]
                                )
                                t_xs = [
                                    i0
                                    + round(
                                        (
                                            tl.beats_to_seconds(note.start_beat + b_off)
                                            - s_on
                                        )
                                        * render_sr
                                    )
                                    for b_off, _ in sorted_timbre
                                ]
                                t_ys = [
                                    float(np.clip(v, 0.0, 1.0))
                                    for _, v in sorted_timbre
                                ]
                                seg_idx = np.arange(i0, i1, dtype=np.float64)
                                t_norm = np.interp(seg_idx, t_xs, t_ys)
                                lo = float(timbre_desc.get("min", 0.0))
                                hi = float(timbre_desc.get("max", 1.0))
                                t_short = str(timbre_desc["name"]).rsplit("/", 1)[-1]
                                if (
                                    t_short == "cutoff"
                                    and lo > 0.0
                                    and hi / max(lo, 1e-6) > 20.0
                                ):
                                    t_vals = (lo * np.power(hi / lo, t_norm)).astype(
                                        np.float32
                                    )
                                else:
                                    t_vals = (lo + t_norm * (hi - lo)).astype(
                                        np.float32
                                    )
                                timbre_arr[i0:i1] = t_vals
                                if i1 < next_i0:
                                    timbre_arr[i1:next_i0] = float(t_vals[-1])
                                has_timbre = True
                        else:
                            gain_arr[i0:next_i0] = vel

                        # Ensure positive-duration notes wholly between block boundaries still reach a block boundary
                        gate_end = i1
                        b_hit = ((i0 + block_size - 1) // block_size) * block_size
                        if b_hit >= i1:
                            if b_hit < span_len:
                                gate_end = b_hit + 1
                            else:
                                b_prev = (i0 // block_size) * block_size
                                gate_arr[b_prev:i1] = 1.0
                                freq_arr[b_prev:i0] = freq_arr[i0]
                                gain_arr[b_prev:i0] = gain_arr[i0]
                                if timbre_arr is not None:
                                    timbre_arr[b_prev:i0] = timbre_arr[i0]
                        gate_arr[i0:gate_end] = 1.0
                        if pan_arr is not None:
                            if abs(note.pan) > 1e-3:
                                has_pan = True
                            pan_arr[i0:next_i0] = float(np.clip(note.pan, -1.0, 1.0))
                        mx_off = (
                            float(note.mod_x) - 0.5
                            if abs(float(note.mod_x) - 0.5) > 1e-4
                            else 0.0
                        )
                        my_off = (
                            float(note.mod_y) - 0.5
                            if abs(float(note.mod_y) - 0.5) > 1e-4
                            else 0.0
                        )
                        if abs(mx_off) > 1e-4 or abs(my_off) > 1e-4:
                            mod_xy_spans.append((i0, next_i0, mx_off, my_off))

                        prev_hz = target_hz
                        prev_end_idx = max(i1, gate_end)

                    # Apply continuous pitch bend curve across this active span
                    if pb_ratio is not None:
                        freq_arr *= pb_ratio[span_s0:span_s1]

                    np.clip(
                        freq_arr,
                        np.float32(freq_min),
                        np.float32(freq_max),
                        out=freq_arr,
                    )
                    freq_final = freq_arr
                    prepared_spans.append(
                        (
                            span_s0,
                            span_s1,
                            freq_final,
                            gate_arr,
                            gain_arr,
                            pressure_arr,
                            has_pressure_slider,
                            timbre_arr,
                            has_timbre,
                            pan_arr,
                            has_pan,
                            mod_xy_spans,
                        )
                    )
                return prepared_spans

            # Stream each lane in deterministic lane_idx order so only one lane's
            # span automation and stereo audio buffers are live at a time.
            # DawDreamer/JUCE RenderEngine is not thread-safe under concurrent
            # multi-thread render() calls, so single-engine streaming avoids
            # deadlocks while keeping peak 4x RAM bounded to O(1) lane.
            rendered_any = False
            for ln in lanes:
                prepared_spans = _prepare_lane_spans(ln)
                for (
                    span_s0,
                    span_s1,
                    freq_final,
                    gate_arr,
                    gain_arr,
                    pressure_arr,
                    has_pressure_slider,
                    timbre_arr,
                    has_timbre,
                    pan_arr,
                    has_pan,
                    mod_xy_spans,
                ) in prepared_spans:
                    if rendered_any:
                        pooled.reset()
                    rendered_any = True
                    for p_name, p_val in static_param_values:
                        proc.set_parameter(p_name, p_val)

                    if freq_desc is not None and str(freq_desc["name"]) not in auto_map:
                        proc.set_automation(str(freq_desc["name"]), freq_final)
                    if gate_desc is not None and str(gate_desc["name"]) not in auto_map:
                        proc.set_automation(str(gate_desc["name"]), gate_arr)
                    if gain_desc is not None and str(gain_desc["name"]) not in auto_map:
                        proc.set_automation(str(gain_desc["name"]), gain_arr)
                    if (
                        has_pressure_slider
                        and pressure_desc is not None
                        and pressure_arr is not None
                    ):
                        proc.set_automation(str(pressure_desc["name"]), pressure_arr)
                    if (
                        has_timbre
                        and timbre_desc is not None
                        and timbre_arr is not None
                    ):
                        proc.set_automation(str(timbre_desc["name"]), timbre_arr)

                    for target_name, arr in auto_map.items():
                        proc.set_automation(target_name, arr[span_s0:span_s1])

                    span_len = span_s1 - span_s0
                    span_sec = span_len / float(render_sr)
                    engine.load_graph([(proc, [])])
                    engine.render(span_sec)
                    span_audio = engine.get_audio().astype(np.float32)
                    if span_audio.shape[1] < span_len:
                        pad = np.zeros(
                            (2, span_len - span_audio.shape[1]), dtype=np.float32
                        )
                        span_audio = np.concatenate([span_audio, pad], axis=1)
                    else:
                        span_audio = span_audio[:, :span_len]

                    if mod_xy_spans:
                        from vibewhl.instruments.protocol import (
                            apply_note_expression_post,
                        )

                        span_audio = span_audio.copy()
                        for m0, m1, mx_off, my_off in mod_xy_spans:
                            if m1 > m0:
                                span_audio[:, m0:m1] = apply_note_expression_post(
                                    span_audio[:, m0:m1],
                                    mod_x_offset=mx_off,
                                    mod_y_offset=my_off,
                                    resample_pitch=False,
                                )

                    if has_pan and pan_arr is not None:
                        if not mod_xy_spans:
                            span_audio = span_audio.copy()
                        angle = (pan_arr + np.float32(1.0)) * np.float32(np.pi / 4.0)
                        s2 = np.float32(np.sqrt(2.0))
                        span_audio[0] *= np.cos(angle) * s2
                        span_audio[1] *= np.sin(angle) * s2

                    cc11_curve, cc7_curve = cc_gain_curves
                    if cc11_curve is not None:
                        span_audio *= cc11_curve[np.newaxis, span_s0:span_s1]
                    if cc7_curve is not None:
                        span_audio *= cc7_curve[np.newaxis, span_s0:span_s1]

                    if down_out is not None and os_factor > 1:
                        _stream_downsample_add(
                            span_audio,
                            render_sr,
                            SAMPLE_RATE,
                            down_out,
                            span_s0 // os_factor,
                            os_factor=os_factor,
                            block_peaks=block_peaks,
                        )
                    elif out is not None:
                        out[:, span_s0:span_s1] += span_audio

        return result_buf

    def _apply_global_faust_effect(
        self,
        summed_audio: np.ndarray,
        *,
        tl: Timeline,
        total_sec: float,
        total_samples: int,
        render_sr: int,
        render_samples: int,
        block_size: int,
        cc_events: Sequence[CCEvent] | None,
        param_automation: Mapping[str, Any] | None,
        matched_auto_keys: set[str],
        available_param_names: set[str],
        voice_descs_inspected: bool,
        voice_dsp: str,
        downsample_to_samples: int | None = None,
        peak_tracker: list[float] | None = None,
    ) -> np.ndarray:
        """Apply the DSP's global `effect` once to the summed voice mix, with full param automation.

        When ``downsample_to_samples`` is provided and ``render_sr > SAMPLE_RATE``,
        processes long buffers in overlap-save chunks (with a 1.5 s warm-up halo so
        reverb/delay tails carry cleanly across chunk boundaries) and streams each
        completed chunk through a stateful ``soxr.ResampleStream`` directly into the
        final 48 kHz stereo ``float32`` output buffer.
        """
        from vibewhl.core.faust_util import acquire_faust_engine

        fx_dsp = _rewrite_dsp_for_effect(self.dsp_code)
        with acquire_faust_engine(
            fx_dsp,
            sample_rate=render_sr,
            block_size=block_size,
            num_voices=0,
            playback_names=("summed_voices",),
            processor_name=f"{self.preset}_fx",
        ) as pooled_fx:
            fx_engine = pooled_fx.engine
            fx_proc = pooled_fx.processor

            fx_descs = list(pooled_fx.params_desc)
            if self.params and fx_descs:
                for desc in fx_descs:
                    name = str(desc["name"])
                    for key, val in self.params.items():
                        norm_key = _normalize_effect_param_key(str(key))
                        if norm_key.startswith("/"):
                            if name == norm_key:
                                fx_proc.set_parameter(name, _clip_to_desc(desc, val))
                        elif name.endswith(f"/{norm_key}") or name == norm_key:
                            fx_proc.set_parameter(name, _clip_to_desc(desc, val))

            fx_auto_map = self._resolve_param_automations(
                fx_descs,
                tl,
                total_samples,
                render_samples,
                render_sr,
                param_automation,
                cc_events,
                allow_missing=True,
                matched_keys=matched_auto_keys,
                available_names=available_param_names,
                key_normalizer=_normalize_effect_param_key,
            )
            if param_automation:
                unmatched = [
                    str(k) for k in param_automation if str(k) not in matched_auto_keys
                ]
                if unmatched and not voice_descs_inspected:
                    with acquire_faust_engine(
                        voice_dsp,
                        sample_rate=render_sr,
                        block_size=block_size,
                        num_voices=0,
                        processor_name=f"{self.preset}_probe",
                    ) as pooled_probe:
                        probe_descs = list(pooled_probe.params_desc)
                    self._resolve_param_automations(
                        probe_descs,
                        tl,
                        total_samples,
                        render_samples,
                        render_sr,
                        {k: param_automation[k] for k in unmatched},
                        None,
                        allow_missing=True,
                        matched_keys=matched_auto_keys,
                        available_names=available_param_names,
                    )
                for key in param_automation:
                    if str(key) not in matched_auto_keys:
                        available = ", ".join(sorted(available_param_names))
                        raise ValueError(
                            f"Synth '{self.preset}' has no Faust hslider parameter '{key}'. "
                            f"Available: {available}"
                        )

            os_factor = max(1, render_sr // SAMPLE_RATE)
            chunk_os = 131072 * os_factor
            use_stream_down = (
                downsample_to_samples is not None and render_sr > SAMPLE_RATE
            )

            if use_stream_down and downsample_to_samples is not None:
                out_1x = np.zeros((2, downsample_to_samples), dtype=np.float32)
                rs = soxr.ResampleStream(
                    render_sr,
                    SAMPLE_RATE,
                    num_channels=2,
                    dtype=np.float32,
                    quality="HQ",
                )
                write_pos = 0
                pre_peak = 0.0
                halo_os = round(1.5 * render_sr) if render_samples > chunk_os else 0
                c0 = 0
                while c0 < render_samples:
                    c1 = min(render_samples, c0 + chunk_os)
                    h0 = max(0, c0 - halo_os)
                    seg_len = c1 - h0
                    pb_proc = pooled_fx.set_playback_data(
                        "summed_voices", summed_audio[:, h0:c1]
                    )
                    for target_name, arr in fx_auto_map.items():
                        fx_proc.set_automation(target_name, arr[h0:c1])
                    fx_engine.load_graph([(pb_proc, []), (fx_proc, ["summed_voices"])])
                    fx_engine.render(seg_len / float(render_sr))
                    fx_seg = fx_engine.get_audio().astype(np.float32, copy=False)
                    trim_start = c0 - h0
                    trim_end = c1 - h0
                    if fx_seg.shape[1] < trim_end:
                        valid = np.zeros((2, c1 - c0), dtype=np.float32)
                        avail = max(0, fx_seg.shape[1] - trim_start)
                        if avail > 0:
                            valid[:, :avail] = fx_seg[
                                :, trim_start : trim_start + avail
                            ]
                    else:
                        valid = fx_seg[:, trim_start:trim_end]
                    if valid.size:
                        seg_peak = float(np.max(np.abs(valid)))
                        pre_peak = max(pre_peak, seg_peak)
                    is_last = c1 >= render_samples
                    # Feed in 65536-frame sub-blocks to keep transpose memory tiny
                    sub_step = 65536
                    n_valid = valid.shape[1]
                    for s in range(0, n_valid, sub_step):
                        s_end = min(n_valid, s + sub_step)
                        sub_last = is_last and (s_end >= n_valid)
                        y = rs.resample_chunk(
                            np.ascontiguousarray(valid[:, s:s_end].T, dtype=np.float32),
                            last=sub_last,
                        )
                        if y.shape[0] > 0 and write_pos < downsample_to_samples:
                            take = min(y.shape[0], downsample_to_samples - write_pos)
                            out_1x[:, write_pos : write_pos + take] = y[:take].T
                            write_pos += take
                    c0 = c1
                if peak_tracker is not None:
                    peak_tracker[0] = max(peak_tracker[0], pre_peak)
                return out_1x

            pb_proc = pooled_fx.set_playback_data("summed_voices", summed_audio)
            for target_name, arr in fx_auto_map.items():
                fx_proc.set_automation(target_name, arr)

            fx_engine.load_graph([(pb_proc, []), (fx_proc, ["summed_voices"])])
            fx_engine.render(total_sec)
            fx_audio = fx_engine.get_audio().astype(np.float32, copy=False)
        if fx_audio.shape[1] < render_samples:
            pad = np.zeros((2, render_samples - fx_audio.shape[1]), dtype=np.float32)
            return np.concatenate([fx_audio, pad], axis=1)
        return fx_audio[:, :render_samples]

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: Annotated[
            float | None,
            Param(min=0.0, unit="beats", description="Optional render length in beats"),
        ] = None,
        duration_seconds: Annotated[
            float | None,
            Param(min=0.0, unit="s", description="Optional render length in seconds"),
        ] = None,
        tail_seconds: Annotated[
            float,
            Param(
                min=0.0,
                unit="s",
                description="Extra decay tail appended after the last note",
            ),
        ] = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
        oversample: Annotated[
            int | None,
            Param(
                min=1,
                max=4,
                choices=(1, 2, 4),
                unit="x",
                description="Optional per-render oversampling override (1, 2, or 4)",
            ),
        ] = None,
        slide_time_ms: Annotated[
            float,
            Param(
                min=0.0, unit="ms", description="Default portamento/slide glide time"
            ),
        ] = 65.0,
    ) -> AudioBuffer:
        """Render polyphonic `notes` into a canonical (2, N) float32 @ 48 kHz AudioBuffer.

        Supports:
        - ``cc_events``: CC64 sustain pedal, CC11/CC7 expression/volume, CC1 mod/vibrato/vowel,
          CC74 cutoff/brightness.
        - ``pitch_bends``: continuous ``PitchBendEvent`` curves in semitones.
        - Per-note ``fine_pitch_cents``, ``slide``, ``porta``, ``pan``, and ``expression``
          (``NoteExpression.timbre`` maps to a supported timbre control such as ``vowel``,
          ``cutoff``, ``brightness``, ``bow_pressure``, or ``breath`` when present on the
          patch, and is ignored on patches without a mapped timbre control).
        - ``tuning``: optional ``TuningSystem`` / ``TuningProtocol`` (microtonal ``note_to_hz``).
        - ``param_automation``: maps any compiled Faust parameter name to an
          ``AutomationLane``, ``Modulator``, or sample-indexed control array.
        - ``oversample``: optional 1, 2, or 4x Python-side oversampling via ``soxr`` downsampling.
        """
        os_factor = self.oversample if oversample is None else int(oversample)
        if os_factor not in (1, 2, 4):
            raise ValueError(f"oversample must be 1, 2, or 4, got {os_factor}")
        if oversample is None and self.adaptive_oversample:
            os_factor = self._resolve_effective_oversample(
                os_factor, notes, param_automation, pitch_bends
            )

        tl = timeline or Timeline()

        # Group notes by MIDI channel so CC/pitch-bend/sustain stay channel-scoped
        channels_present: list[int] = (
            sorted({int(n.channel) for n in notes}) if notes else [0]
        )
        ch_cc_map: dict[int, list[CCEvent]] = {
            ch: [c for c in (cc_events or []) if int(c.channel) == ch]
            for ch in channels_present
        }
        ch_pb_map: dict[int, list[PitchBendEvent]] = {
            ch: [pb for pb in (pitch_bends or []) if int(pb.channel) == ch]
            for ch in channels_present
        }
        ch_sustain_downs: dict[int, list[float]] = {
            ch: sorted(
                tl.beats_to_seconds(c.beat)
                for c in ch_cc_map[ch]
                if c.controller == 64 and c.value >= 64
            )
            for ch in channels_present
        }
        ch_sustain_ups: dict[int, list[float]] = {
            ch: sorted(
                tl.beats_to_seconds(c.beat)
                for c in ch_cc_map[ch]
                if c.controller == 64 and c.value < 64
            )
            for ch in channels_present
        }

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            max_end_s = 0.0
            for n in notes:
                ch = int(n.channel)
                n_start_s = tl.note_start_seconds(n)
                n_end_s = n_start_s + tl.note_duration_seconds(n)
                # Extend inferred duration for known CC64 releases without extending unboundedly
                downs_before = [d for d in ch_sustain_downs[ch] if d <= n_end_s]
                if downs_before:
                    ups_after = [u for u in ch_sustain_ups[ch] if u > downs_before[-1]]
                    if ups_after and ups_after[0] > n_end_s:
                        n_end_s = ups_after[0]
                max_end_s = max(max_end_s, n_end_s)
            # Inferred duration: always leave room for the preset's release tail
            # (previously last sample was a hard cut mid-release when tail_seconds=0).
            inferred_tail = max(
                float(tail_seconds),
                min(6.0, _preset_release_seconds(self.dsp_code, self.params) + 0.1),
            )
            total_sec = max_end_s + inferred_tail
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        render_sr = SAMPLE_RATE * os_factor
        render_samples = total_samples * os_factor

        force_voice_alloc = self.voice_mode != "poly" or self.glide_ms > 1e-3
        eff_slide_ms = self.glide_ms if self.glide_ms > 1e-3 else slide_time_ms
        if force_voice_alloc and notes:
            from vibewhl.instruments._voice_mod import allocate_voices

            notes = [
                n
                for n, _prev, _tie in allocate_voices(
                    notes, voice_mode=self.voice_mode, glide_ms=self.glide_ms
                )
            ]

        preset_rel_sec = _preset_release_seconds(self.dsp_code, self.params)
        peak_poly = _estimate_peak_polyphony(notes, tl, preset_rel_sec)
        # Cost-aware high-SR mono-lane dispatch: at >96 kHz DawDreamer disables
        # dynamic_voices (allocating all num_voices statically). Use mono lanes
        # only when actual peak polyphony is small enough to beat static polyphony,
        # or when mono/legato/glide voice allocation is explicitly required.
        use_mono_lanes_for_high_sr = bool(
            force_voice_alloc
            or (
                render_sr > 96000
                and self.num_voices > 0
                and 0 < peak_poly <= max(2, self.num_voices // 3)
            )
        )
        has_global_fx = _has_non_identity_effect(self.dsp_code)
        linear_global_fx = has_global_fx and _global_effect_is_linear(self.dsp_code)
        use_unified_engine = False
        if (
            has_global_fx
            and len(channels_present) == 1
            and not use_mono_lanes_for_high_sr
            and not (os_factor > 1 and linear_global_fx)
        ):
            only_ch = channels_present[0]
            only_notes = (
                [n for n in notes if int(n.channel) == only_ch] if notes else []
            )
            only_cc = ch_cc_map[only_ch]
            only_pb = ch_pb_map[only_ch]
            needs_expr = bool(
                only_notes and self._needs_expressive_lanes(only_notes, only_pb, tuning)
            )
            has_post_cc7 = any(c.controller == 7 for c in only_cc)
            has_post_cc11 = any(c.controller == 11 for c in only_cc)
            if has_post_cc11:
                from vibewhl.core.catalog import parse_faust_hsliders

                has_post_cc11 = "cc11" not in parse_faust_hsliders(self.dsp_code)
            use_unified_engine = (
                not needs_expr and not has_post_cc7 and not has_post_cc11
            )

        run_global_fx = has_global_fx and not use_unified_engine
        voice_poly_dsp = (
            _rewrite_dsp_bypass_effect(self.dsp_code)
            if run_global_fx
            else self.dsp_code
        )
        matched_auto_keys: set[str] = set()
        available_param_names: set[str] = set()
        used_expressive = False
        voice_descs_inspected = False

        stream_direct_1x = (not run_global_fx) and (os_factor > 1)
        mixed_out: np.ndarray | None = (
            np.zeros((2, total_samples), dtype=np.float32) if stream_direct_1x else None
        )
        mixed_render: np.ndarray | None = (
            None
            if stream_direct_1x
            else np.zeros((2, render_samples), dtype=np.float32)
        )
        block_peaks: np.ndarray | None = (
            np.zeros((total_samples + 4095) // 4096, dtype=np.float32)
            if stream_direct_1x
            else None
        )
        pre_peak_box = [0.0]

        for ch in channels_present:
            ch_notes = [n for n in notes if int(n.channel) == ch] if notes else []
            ch_cc = ch_cc_map[ch]
            ch_pb = ch_pb_map[ch]
            sustain_downs_s = ch_sustain_downs[ch]
            sustain_ups_s = ch_sustain_ups[ch]

            cc11_curve: np.ndarray | None = None
            cc7_curve: np.ndarray | None = None
            if ch_cc:
                if any(c.controller == 11 for c in ch_cc):
                    from vibewhl.core.catalog import parse_faust_hsliders

                    if "cc11" not in parse_faust_hsliders(voice_poly_dsp):
                        cc11_curve = _build_cc_curve_sr(
                            ch_cc, 11, 127, tl, render_samples, render_sr
                        )
                if any(c.controller == 7 for c in ch_cc):
                    cc7_curve = _build_cc_curve_sr(
                        ch_cc, 7, 100, tl, render_samples, render_sr
                    )

            if ch_notes and (
                use_mono_lanes_for_high_sr
                or self._needs_expressive_lanes(ch_notes, ch_pb, tuning)
            ):
                used_expressive = True
                self._render_expressive_lanes(
                    ch_notes,
                    tl=tl,
                    total_sec=total_sec,
                    total_samples=total_samples,
                    render_sr=render_sr,
                    render_samples=render_samples,
                    os_factor=os_factor,
                    cc_events=ch_cc or None,
                    pitch_bends=ch_pb or None,
                    param_automation=param_automation,
                    tuning=tuning,
                    sustain_downs_s=sustain_downs_s,
                    sustain_ups_s=sustain_ups_s,
                    slide_time_ms=eff_slide_ms,
                    allow_missing_auto=run_global_fx,
                    matched_auto_keys=matched_auto_keys if run_global_fx else None,
                    available_param_names=available_param_names
                    if run_global_fx
                    else None,
                    out=mixed_render,
                    down_out=mixed_out,
                    cc_gain_curves=(cc11_curve, cc7_curve),
                    block_peaks=block_peaks,
                )
            else:
                from vibewhl.core.faust_util import acquire_faust_engine

                with acquire_faust_engine(
                    voice_poly_dsp,
                    sample_rate=render_sr,
                    block_size=self.AUTOMATION_BLOCK_SIZE * os_factor,
                    num_voices=self.num_voices,
                    group_voices=True,
                    release_length=_preset_release_seconds(voice_poly_dsp, self.params),
                    processor_name=self.preset,
                ) as pooled:
                    engine = pooled.engine
                    proc = pooled.processor

                    descs = (
                        list(pooled.params_desc)
                        if (self.params or param_automation or ch_cc)
                        else []
                    )
                    if descs:
                        voice_descs_inspected = True
                    if self.params:
                        for desc in descs:
                            name = str(desc["name"])
                            norm_name = (
                                _normalize_effect_param_key(name)
                                if use_unified_engine
                                else name
                            )
                            for key, val in self.params.items():
                                raw_key = str(key)
                                norm_key = (
                                    _normalize_effect_param_key(raw_key)
                                    if use_unified_engine
                                    else raw_key
                                )
                                if use_unified_engine and norm_key.startswith("/"):
                                    if name == raw_key or norm_name == norm_key:
                                        proc.set_parameter(
                                            name, _clip_to_desc(desc, val)
                                        )
                                elif name.endswith(f"/{norm_key}") or name == norm_key:
                                    proc.set_parameter(name, _clip_to_desc(desc, val))

                    auto_map = self._resolve_param_automations(
                        descs,
                        tl,
                        total_samples,
                        render_samples,
                        render_sr,
                        param_automation,
                        ch_cc or None,
                        allow_missing=run_global_fx,
                        matched_keys=matched_auto_keys if run_global_fx else None,
                        available_names=available_param_names
                        if run_global_fx
                        else None,
                        key_normalizer=_normalize_effect_param_key
                        if use_unified_engine
                        else None,
                    )
                    for target_name, arr in auto_map.items():
                        proc.set_automation(target_name, arr)

                    scheduled_notes: list[tuple[int, int, float, float]] = []
                    for note in ch_notes:
                        start_s = tl.note_start_seconds(note)
                        end_s = start_s + tl.note_duration_seconds(note)
                        end_s = extend_for_sustain_seconds(
                            end_s, sustain_downs_s, sustain_ups_s, total_sec
                        )
                        dur_s = max(1e-4, end_s - start_s)
                        scheduled_notes.append(
                            (int(note.pitch), int(note.velocity), start_s, dur_s)
                        )

                    rel_len_s = _preset_release_seconds(voice_poly_dsp, self.params)
                    note_batches = _preallocate_poly_note_batches(
                        scheduled_notes,
                        max_voices=self.num_voices,
                        release_sec=rel_len_s,
                        static_voices=(render_sr > 96000),
                    )
                    if not note_batches:
                        engine.load_graph([(proc, [])])
                        engine.render(total_sec)
                        audio = engine.get_audio().astype(np.float32, copy=False)
                    else:
                        audio = np.zeros((2, render_samples), dtype=np.float32)
                        for b_idx, batch in enumerate(note_batches):
                            if b_idx > 0:
                                pooled.reset()
                                if self.params:
                                    for desc in descs:
                                        name = str(desc["name"])
                                        norm_name = (
                                            _normalize_effect_param_key(name)
                                            if use_unified_engine
                                            else name
                                        )
                                        for key, val in self.params.items():
                                            raw_key = str(key)
                                            norm_key = (
                                                _normalize_effect_param_key(raw_key)
                                                if use_unified_engine
                                                else raw_key
                                            )
                                            if (
                                                use_unified_engine
                                                and norm_key.startswith("/")
                                            ):
                                                if (
                                                    name == raw_key
                                                    or norm_name == norm_key
                                                ):
                                                    proc.set_parameter(
                                                        name, _clip_to_desc(desc, val)
                                                    )
                                            elif (
                                                name.endswith(f"/{norm_key}")
                                                or name == norm_key
                                            ):
                                                proc.set_parameter(
                                                    name, _clip_to_desc(desc, val)
                                                )
                                for target_name, arr in auto_map.items():
                                    proc.set_automation(target_name, arr)
                            for p_midi, v_midi, st_s, du_s in batch:
                                proc.add_midi_note(p_midi, v_midi, st_s, du_s)
                            engine.load_graph([(proc, [])])
                            engine.render(total_sec)
                            b_audio = engine.get_audio().astype(np.float32, copy=False)
                            take_b = min(b_audio.shape[1], render_samples)
                            if take_b > 0:
                                audio[:, :take_b] += b_audio[:, :take_b]

                take_n = min(audio.shape[1], render_samples)
                if take_n > 0:
                    ch_view = audio[:, :take_n]
                    if cc11_curve is not None:
                        ch_view = ch_view * cc11_curve[np.newaxis, :take_n]
                    if cc7_curve is not None:
                        ch_view = ch_view * cc7_curve[np.newaxis, :take_n]
                    if stream_direct_1x and mixed_out is not None:
                        _stream_downsample_add(
                            ch_view,
                            render_sr,
                            SAMPLE_RATE,
                            mixed_out,
                            0,
                            os_factor=os_factor,
                            block_peaks=block_peaks,
                        )
                    elif mixed_render is not None:
                        mixed_render[:, :take_n] += ch_view

        # Apply global Faust `effect` once to the summed mix across all channels
        if run_global_fx and mixed_render is not None:
            fx_block = (
                self.EXPRESSIVE_BLOCK_SIZE
                if used_expressive
                else self.AUTOMATION_BLOCK_SIZE
            ) * os_factor
            fx_cc = (
                ch_cc_map[channels_present[0]] or None
                if len(channels_present) == 1
                else None
            )
            if available_param_names:
                voice_descs_inspected = True
            if os_factor > 1 and linear_global_fx:
                # Downsample summed voices to 48 kHz before running linear global Faust FX at 1x.
                pre_peak_box[0] = max(
                    pre_peak_box[0],
                    float(np.max(np.abs(mixed_render))) if mixed_render.size else 0.0,
                )
                down_1x = np.zeros((2, total_samples), dtype=np.float32)
                _stream_downsample_add(
                    mixed_render,
                    render_sr,
                    SAMPLE_RATE,
                    down_1x,
                    0,
                    os_factor=os_factor,
                )
                mixed_render = None
                fx_block_1x = (
                    self.EXPRESSIVE_BLOCK_SIZE
                    if used_expressive
                    else self.AUTOMATION_BLOCK_SIZE
                )
                mixed_out = self._apply_global_faust_effect(
                    down_1x,
                    tl=tl,
                    total_sec=total_sec,
                    total_samples=total_samples,
                    render_sr=SAMPLE_RATE,
                    render_samples=total_samples,
                    block_size=fx_block_1x,
                    cc_events=fx_cc,
                    param_automation=param_automation,
                    matched_auto_keys=matched_auto_keys,
                    available_param_names=available_param_names,
                    voice_descs_inspected=voice_descs_inspected,
                    voice_dsp=voice_poly_dsp,
                )
            elif os_factor > 1:
                mixed_out = self._apply_global_faust_effect(
                    mixed_render,
                    tl=tl,
                    total_sec=total_sec,
                    total_samples=total_samples,
                    render_sr=render_sr,
                    render_samples=render_samples,
                    block_size=fx_block,
                    cc_events=fx_cc,
                    param_automation=param_automation,
                    matched_auto_keys=matched_auto_keys,
                    available_param_names=available_param_names,
                    voice_descs_inspected=voice_descs_inspected,
                    voice_dsp=voice_poly_dsp,
                    downsample_to_samples=total_samples,
                    peak_tracker=pre_peak_box,
                )
                mixed_render = None
            else:
                mixed_out = self._apply_global_faust_effect(
                    mixed_render,
                    tl=tl,
                    total_sec=total_sec,
                    total_samples=total_samples,
                    render_sr=render_sr,
                    render_samples=render_samples,
                    block_size=fx_block,
                    cc_events=fx_cc,
                    param_automation=param_automation,
                    matched_auto_keys=matched_auto_keys,
                    available_param_names=available_param_names,
                    voice_descs_inspected=voice_descs_inspected,
                    voice_dsp=voice_poly_dsp,
                )
        elif mixed_out is None:
            assert mixed_render is not None
            mixed_out = mixed_render

        if os_factor > 1:
            if block_peaks is not None and block_peaks.size:
                pre_peak = float(np.max(block_peaks))
            else:
                pre_peak = pre_peak_box[0]
            if (
                pre_peak <= 1.0
                and mixed_out.size
                and float(np.max(np.abs(mixed_out))) > 1.0
            ):
                # Guard against brickwall FIR Gibbs overshoot from soxr downsampling
                # when the oversampled synth output was already limited to <= 1.0.
                abs_x = np.abs(mixed_out)
                knee = 0.95
                headroom = 1.0 - knee
                mixed_out = np.where(
                    abs_x > knee,
                    np.sign(mixed_out)
                    * (knee + headroom * np.tanh((abs_x - knee) / headroom)),
                    mixed_out,
                ).astype(np.float32)

        out_buf = AudioBuffer(mixed_out).pad_or_trim(total_samples)
        if self.preset in SYNTH_PRESETS and out_buf.num_samples >= 64:
            tail_peak = float(np.max(np.abs(out_buf.data[:, -64:])))
            if tail_peak > 1e-3:
                from vibewhl.core.dsp import apply_tail_fade_out

                out_buf = AudioBuffer(
                    apply_tail_fade_out(
                        out_buf.data, fade_ms=12.0, sample_rate=SAMPLE_RATE
                    )
                )
        return out_buf
