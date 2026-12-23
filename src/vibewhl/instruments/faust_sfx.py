"""Procedural Faust DSP sound effects generators compiled via DawDreamer."""

from __future__ import annotations

from typing import Annotated

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.faust_util import acquire_faust_engine

_RISER_DSP = """
declare name "riser";
import("stdfaust.lib");

dur     = hslider("duration", 4.0, 0.2, 32.0, 0.05);
f_start = hslider("f_start", 180.0, 40.0, 2000.0, 1.0);
f_end   = hslider("f_end", 12000.0, 1000.0, 18000.0, 10.0);

ramp   = min(1.0, ba.time / max(1.0, dur * ma.SR));
cutoff = f_start * pow(f_end / f_start, ramp);
osc_l  = no.pink_noise * 0.55 + os.sawtooth(55.0 + ramp * 220.0) * 0.45;
osc_r  = no.pink_noise * 0.55 + os.sawtooth(55.4 + ramp * 221.5) * 0.45;
env    = pow(ramp, 1.8) * 0.7;

process = (osc_l : fi.resonlp(cutoff, 4.0, 0.8) * env), (osc_r : fi.resonlp(cutoff, 4.0, 0.8) * env);
"""

_DOWNLIFTER_DSP = """
declare name "downlifter";
import("stdfaust.lib");

dur     = hslider("duration", 4.0, 0.2, 32.0, 0.05);
f_start = hslider("f_start", 11000.0, 1000.0, 18000.0, 10.0);
f_end   = hslider("f_end", 140.0, 40.0, 2000.0, 1.0);

ramp   = min(1.0, ba.time / max(1.0, dur * ma.SR));
cutoff = f_start * pow(f_end / f_start, ramp);
osc_l  = no.pink_noise * 0.65 + os.sawtooth(260.0 * pow(0.25, ramp)) * 0.35;
osc_r  = no.pink_noise * 0.65 + os.sawtooth(261.5 * pow(0.25, ramp)) * 0.35;
env    = pow(1.0 - ramp, 1.6) * 0.7;

process = (osc_l : fi.resonlp(cutoff, 3.5, 0.8) * env), (osc_r : fi.resonlp(cutoff, 3.5, 0.8) * env);
"""

_SUB_DROP_DSP = """
declare name "sub_drop";
import("stdfaust.lib");

dur     = hslider("duration", 2.0, 0.2, 16.0, 0.05);
f_start = hslider("f_start", 110.0, 40.0, 300.0, 1.0);
f_end   = hslider("f_end", 30.0, 20.0, 80.0, 0.5);

ramp = min(1.0, ba.time / max(1.0, dur * ma.SR));
freq = f_start * pow(f_end / f_start, pow(ramp, 0.65));
env  = min(1.0, ba.time / (0.008 * ma.SR)) * pow(1.0 - ramp, 1.2);
sig  = (os.osc(freq) * 1.2) : ma.tanh : *(env * 0.85);

process = sig, sig;
"""

_IMPACT_DSP = """
declare name "impact";
import("stdfaust.lib");

dur = hslider("duration", 2.0, 0.2, 16.0, 0.05);

t_sec = ba.time / ma.SR;
sub_env = exp(-t_sec * 4.5);
sub_f   = 38.0 + 120.0 * exp(-t_sec * 22.0);
sub     = os.osc(sub_f) * sub_env * 0.8;

boom_env = exp(-t_sec * (3.5 / max(0.3, dur)));
noise_l  = no.pink_noise : fi.resonbp(280.0 + 1200.0 * exp(-t_sec * 8.0), 1.8, 0.9) * boom_env * 0.6;
noise_r  = no.pink_noise : fi.resonbp(310.0 + 1150.0 * exp(-t_sec * 8.0), 1.8, 0.9) * boom_env * 0.6;

process = ((sub + noise_l) : ma.tanh) * 0.75, ((sub + noise_r) : ma.tanh) * 0.75;
"""

_LASER_DSP = """
declare name "laser";
import("stdfaust.lib");

dur     = hslider("duration", 0.8, 0.05, 8.0, 0.01);
f_start = hslider("f_start", 3200.0, 500.0, 12000.0, 10.0);
f_end   = hslider("f_end", 120.0, 30.0, 1000.0, 1.0);

ramp = min(1.0, ba.time / max(1.0, dur * ma.SR));
freq = f_start * pow(f_end / f_start, pow(ramp, 0.45));
env  = min(1.0, ba.time / (0.003 * ma.SR)) * pow(1.0 - ramp, 1.4);
sig  = (os.osc(freq) * 0.7 + os.sawtooth(freq) * 0.3) * env * 0.6;

process = sig, sig;
"""

_WIND_DSP = """
declare name "wind";
import("stdfaust.lib");

dur = hslider("duration", 4.0, 0.2, 32.0, 0.05);

ramp = min(1.0, ba.time / max(1.0, dur * ma.SR));
env  = sin(ma.PI * ramp) * 2.9;
f_l  = 420.0 + 320.0 * os.osc(0.27);
f_r  = 460.0 + 340.0 * os.osc(0.31);

l = no.pink_noise : fi.resonbp(max(80.0, f_l), 3.2, 0.9) * env;
r = no.pink_noise : fi.resonbp(max(80.0, f_r), 3.2, 0.9) * env;

process = l, r;
"""

_VINYL_CRACKLE_DSP = """
declare name "vinyl_crackle";
import("stdfaust.lib");

density = hslider("density", 18.0, 1.0, 80.0, 1.0);
hiss    = hslider("hiss", 0.03, 0.0, 0.25, 0.005);

pops_l = no.sparse_noise(density) : fi.highpass(2, 1800.0) : *(0.55);
pops_r = no.sparse_noise(density * 1.13) : fi.highpass(2, 1950.0) : *(0.55);
bed    = no.pink_noise : fi.bandpass(2, 400.0, 8500.0) : *(hiss);

process = ((pops_l + bed) : ma.tanh), ((pops_r + bed) : ma.tanh);
"""

_SHIMMER_DSP = """
declare name "shimmer";
import("stdfaust.lib");

dur  = hslider("duration", 4.0, 0.2, 32.0, 0.05);
root = hslider("root", 523.25, 110.0, 2000.0, 0.5);

ramp = min(1.0, ba.time / max(1.0, dur * ma.SR));
env  = sin(ma.PI * ramp) * 0.35;

l = (os.osc(root) + os.osc(root * 1.501) * 0.6 + os.osc(root * 2.003) * 0.5 + os.osc(root * 3.005) * 0.35) * env;
r = (os.osc(root * 0.998) + os.osc(root * 1.499) * 0.6 + os.osc(root * 1.997) * 0.5 + os.osc(root * 2.996) * 0.35) * env;

process = l, r;
"""

SFX_PRESETS: dict[str, str] = {
    "riser": _RISER_DSP,
    "downlifter": _DOWNLIFTER_DSP,
    "sub_drop": _SUB_DROP_DSP,
    "impact": _IMPACT_DSP,
    "laser": _LASER_DSP,
    "wind": _WIND_DSP,
    "vinyl_crackle": _VINYL_CRACKLE_DSP,
    "shimmer": _SHIMMER_DSP,
}


_COMPILED_SFX_PARAM_SPECS_CACHE: dict[str, dict[str, dict[str, float]]] = {}


class SFX:
    """Procedural Faust DSP sound effect generator."""

    @staticmethod
    def parameter_specs(
        kind: str | None = None,
        *,
        dsp_code: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return ``{param_name: {default, min, max, step}}`` from compiled Faust metadata."""
        if dsp_code is None:
            if kind is None:
                raise ValueError(
                    "Provide either 'kind' or 'dsp_code' to inspect SFX parameters."
                )
            if kind not in SFX_PRESETS:
                valid = ", ".join(sorted(SFX_PRESETS))
                raise ValueError(f"Unknown SFX kind '{kind}'. Available: {valid}")
            dsp_code = SFX_PRESETS[kind]

        cached = _COMPILED_SFX_PARAM_SPECS_CACHE.get(dsp_code)
        if cached is not None:
            return {k: dict(v) for k, v in cached.items()}

        import dawdreamer as daw

        from vibewhl.core.faust_util import make_faust_processor_quiet

        engine = daw.RenderEngine(SAMPLE_RATE, 512)
        proc = make_faust_processor_quiet(engine, kind or "custom_sfx")
        proc.set_dsp_string(dsp_code)
        proc.compile()

        out: dict[str, dict[str, float]] = {}
        for desc in proc.get_parameters_description():
            short_name = str(desc["name"]).rsplit("/", 1)[-1]
            out[short_name] = {
                "default": float(desc["value"]),
                "min": float(desc["min"]),
                "max": float(desc["max"]),
                "step": float(desc["step"]),
            }
        _COMPILED_SFX_PARAM_SPECS_CACHE[dsp_code] = {k: dict(v) for k, v in out.items()}
        return out

    @staticmethod
    def render(
        kind: str,
        *,
        duration_seconds: Annotated[
            float,
            Param(
                min=0.0, unit="s", description="SFX render duration in seconds (> 0)"
            ),
        ] = 2.0,
        params: dict[str, float] | None = None,
        dsp_code: str | None = None,
    ) -> AudioBuffer:
        """Synthesize a procedural SFX clip to a canonical (2, N) float32 @ 48 kHz AudioBuffer."""
        if duration_seconds <= 0.0:
            raise ValueError(f"duration_seconds must be > 0, got {duration_seconds}")

        if dsp_code is None:
            if kind not in SFX_PRESETS:
                valid = ", ".join(sorted(SFX_PRESETS))
                raise ValueError(f"Unknown SFX kind '{kind}'. Available: {valid}")
            dsp_code = SFX_PRESETS[kind]

        total_samples = round(duration_seconds * SAMPLE_RATE)
        merged_params: dict[str, float] = {"duration": float(duration_seconds)}
        if params:
            merged_params.update({k: float(v) for k, v in params.items()})

        with acquire_faust_engine(
            dsp_code,
            sample_rate=SAMPLE_RATE,
            block_size=512,
            num_voices=0,
            processor_name=kind,
        ) as pooled:
            engine = pooled.engine
            proc = pooled.processor
            for desc in pooled.params_desc:
                name = desc["name"]
                for key, val in merged_params.items():
                    if name.endswith(f"/{key}"):
                        proc.set_parameter(name, val)

            engine.load_graph([(proc, [])])
            engine.render(duration_seconds)
            audio = engine.get_audio().astype(np.float32)
        out = AudioBuffer(audio).pad_or_trim(total_samples)
        # Edge fades for envelopes that are maximal at a buffer boundary
        # (riser ends at full level, downlifter starts at full level).
        data = out.data.astype(np.float64)
        if kind == "riser" and data.shape[1] > 64:
            fade_n = min(data.shape[1] // 4, round(0.010 * SAMPLE_RATE))
            ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n))
            data[:, -fade_n:] *= ramp[np.newaxis, :]
        elif kind == "downlifter" and data.shape[1] > 64:
            fade_n = min(data.shape[1] // 4, round(0.005 * SAMPLE_RATE))
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n))
            data[:, :fade_n] *= ramp[np.newaxis, :]
        return AudioBuffer(data.astype(np.float32))
