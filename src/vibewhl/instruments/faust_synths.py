"""Polyphonic Faust DSP synthesizers compiled via DawDreamer's bundled libfaust."""

from __future__ import annotations

from collections.abc import Sequence

import dawdreamer as daw
import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline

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
effect = _, _;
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

l = osc_l : ve.moog_vcf(res, fr) : ma.tanh;
r = osc_r : ve.moog_vcf(res, fr) : ma.tanh;

process = (l * env * gain * 0.55), (r * env * gain * 0.55);
effect = _, _;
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
effect = _, _;
"""

_PLUCK_DSP = """
declare name "pluck";
import("stdfaust.lib");

freq    = hslider("freq", 220.0, 40.0, 8000.0, 0.01);
gain    = hslider("gain", 0.6, 0.0, 1.0, 0.01);
gate    = button("gate");
damping = hslider("damping", 0.18, 0.01, 0.95, 0.01);

exc = no.noise * en.ar(0.0005, 0.007, gate);
len = max(0.01, pm.f2l(freq));
sig = pm.ks(len, damping, exc) * gain * 0.8;

process = sig, (sig : de.delay(256, 17));
effect = _, _;
"""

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

osc = os.sawtooth(freq) * 0.7 + os.square(freq) * 0.3;
norm_f = min(0.92, max(0.03, cutoff + envmod * flt_env));
sig = osc : ve.diodeLadder(norm_f, res) : *(1.6) : ma.tanh;
out = sig * amp_env * gain * 0.5;

process = out, out;
effect = _, _;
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
l = (sub + s1 * 0.32 + s2 * 0.16) : fi.resonlp(fc, 1.8, 0.9) : *(1.7) : ma.tanh;
r = (sub + s1 * 0.30 + s2 * 0.18) : fi.resonlp(fc * 1.03, 1.8, 0.9) : *(1.7) : ma.tanh;

process = (l * amp_env * gain * 0.55), (r * amp_env * gain * 0.55);
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
formant(x) = (x : fi.resonbp(650.0, 4.5, 0.9)) + (x : fi.resonbp(1150.0, 5.5, 0.65)) + (x : fi.resonbp(2650.0, 7.0, 0.35));
l = formant(src_l) * env * gain * 0.42;
r = formant(src_r) * env * gain * 0.42;

process = l, r;
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
"""

_MUSIC_BOX_DSP = """
declare name "music_box";
import("stdfaust.lib");

freq = hslider("freq", 880.0, 60.0, 14000.0, 0.01);
gain = hslider("gain", 0.55, 0.0, 1.0, 0.01);
gate = button("gate");

amp_env = en.adsr(0.001, 0.90, 0.02, 0.80, gate);
tine_env = en.ar(0.0005, 0.12, gate);
mod = os.osc(freq * 6.02) * freq * 1.4 * tine_env;
body = os.osc(max(20.0, freq + mod)) * 0.75 + os.osc(freq * 2.0) * 0.25 * tine_env;
l = body * amp_env * gain * 0.55;
r = (body : de.delay(64, 11)) * amp_env * gain * 0.55;
process = l, r;
effect = _, _;
"""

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
effect = _, _;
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
effect = _, _;
"""

_MARIMBA_DSP = """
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
l = body * amp_env * gain * 0.65;
r = (body : de.delay(64, 7)) * amp_env * gain * 0.65;
process = l, r;
effect = _, _;
"""

_KALIMBA_DSP = """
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
l = sig * amp_env * gain * 0.60;
r = (sig : de.delay(64, 9)) * amp_env * gain * 0.60;
process = l, r;
effect = _, _;
"""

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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
effect = _, _;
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
}


class Synth:
    """Polyphonic Faust DSP synthesizer backed by DawDreamer."""

    def __init__(
        self,
        preset: str = "supersaw",
        *,
        dsp_code: str | None = None,
        params: dict[str, float] | None = None,
        num_voices: int = 12,
    ) -> None:
        if dsp_code is not None:
            self.preset = preset
            self.dsp_code = dsp_code
        else:
            if preset not in SYNTH_PRESETS:
                valid = ", ".join(sorted(SYNTH_PRESETS))
                raise ValueError(f"Unknown synth preset '{preset}'. Available: {valid}")
            self.preset = preset
            self.dsp_code = SYNTH_PRESETS[preset]
        self.params: dict[str, float] = dict(params or {})
        self.num_voices = int(num_voices)

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
    ) -> AudioBuffer:
        """Render polyphonic `notes` into a canonical (2, N) float32 @ 48 kHz AudioBuffer."""
        tl = timeline or Timeline()

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + float(tail_seconds)
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        from vibewhl.core.faust_util import make_faust_processor_quiet

        engine = daw.RenderEngine(SAMPLE_RATE, 512)
        proc = make_faust_processor_quiet(engine, self.preset)
        proc.set_dsp_string(self.dsp_code)
        proc.num_voices = self.num_voices
        proc.group_voices = True
        proc.compile()

        if self.params:
            for desc in proc.get_parameters_description():
                name = desc["name"]
                for key, val in self.params.items():
                    if name.endswith(f"/{key}"):
                        proc.set_parameter(name, float(val))

        for note in notes:
            start_s = tl.note_start_seconds(note)
            dur_s = tl.note_duration_seconds(note)
            proc.add_midi_note(int(note.pitch), int(note.velocity), start_s, dur_s)

        engine.load_graph([(proc, [])])
        engine.render(total_sec)
        audio = engine.get_audio().astype(np.float32)
        return AudioBuffer(audio).pad_or_trim(total_samples)
