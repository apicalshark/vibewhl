"""Physical modeling Faust JIT synthesizer (``PhysicalSynth``).

Combines selectable exciters (``mallet``, ``pluck``, ``bow``, ``breath``, ``noise``)
with physical resonators (``string``, ``beam``, ``membrane``, ``plate``, ``tube``,
``modal_bank``) using ``stdfaust.lib`` single-precision float32 DSP.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.instruments._faust_stereo import (
    FAUST_TPT_BANDPASS_DEF,
    FAUST_TRUE_STEREO_WIDTH_DEF,
)
from vibewhl.instruments.parameterized_synths import (
    _SOFT_LIM_FAUST,
    _TOPOLOGY_DSP_CACHE,
    _TOPOLOGY_DSP_CACHE_LOCK,
    _UNSET,
    VALID_LFO_WAVEFORMS,
    SynthModRoute,
    _build_mod_matrix_faust,
    _faust_lfo_expr,
    _normalize_mod_routes,
    _ParameterizedFaustSynth,
    _serialize_mod_routes,
    _specs_from_faust_dsp,
)
from vibewhl.instruments.protocol import ParameterSpec

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

VALID_EXCITERS: tuple[str, ...] = ("mallet", "pluck", "bow", "breath", "noise")
VALID_RESONATORS: tuple[str, ...] = (
    "string",
    "beam",
    "membrane",
    "plate",
    "tube",
    "modal_bank",
)

_PHYSICAL_SOURCES = frozenset(
    {
        "velocity",
        "keytrack",
        "lfo1",
        "lfo2",
        "cc1",
        "cc74",
        "cc11",
        "pressure",
        "timbre",
    }
)
_PHYSICAL_TARGETS: dict[str, str] = {
    "pitch": "pitch",
    "brightness": "brightness",
    "damping": "damping",
    "hardness": "hardness",
    "inharmonicity": "inharmonicity",
    "level": "level",
    "amp": "level",
}

PHYSICAL_PRESETS: dict[str, dict[str, Any]] = {
    "marimba": {
        "exciter": "mallet",
        "resonator": "beam",
        "hardness": 0.45,
        "damping": 0.35,
        "brightness": 0.55,
        "inharmonicity": 0.08,
        "decay_s": 0.85,
        "stereo_width": 0.35,
    },
    "vibraphone": {
        "exciter": "mallet",
        "resonator": "beam",
        "hardness": 0.35,
        "damping": 0.15,
        "brightness": 0.65,
        "inharmonicity": 0.04,
        "decay_s": 2.2,
        "lfo1_rate": 5.2,
        "mod_routes": [SynthModRoute("lfo1", "level", 0.18)],
        "stereo_width": 0.45,
    },
    "nylon_guitar": {
        "exciter": "pluck",
        "resonator": "string",
        "hardness": 0.55,
        "damping": 0.32,
        "brightness": 0.62,
        "inharmonicity": 0.0,
        "decay_s": 1.6,
        "stereo_width": 0.25,
    },
    "harp": {
        "exciter": "pluck",
        "resonator": "string",
        "hardness": 0.42,
        "damping": 0.18,
        "brightness": 0.72,
        "inharmonicity": 0.0,
        "decay_s": 2.4,
        "stereo_width": 0.4,
    },
    "bowed_cello": {
        "exciter": "bow",
        "resonator": "string",
        "hardness": 0.5,
        "damping": 0.25,
        "brightness": 0.58,
        "inharmonicity": 0.02,
        "decay_s": 1.2,
        "lfo1_rate": 5.5,
        "mod_routes": [SynthModRoute("lfo1", "pitch", 0.08, via="cc1")],
        "stereo_width": 0.3,
    },
    "flute": {
        "exciter": "breath",
        "resonator": "tube",
        "hardness": 0.45,
        "damping": 0.22,
        "brightness": 0.68,
        "inharmonicity": 0.0,
        "decay_s": 0.6,
        "lfo1_rate": 5.0,
        "mod_routes": [SynthModRoute("lfo1", "pitch", 0.05)],
        "stereo_width": 0.25,
    },
    "steel_drum": {
        "exciter": "mallet",
        "resonator": "membrane",
        "hardness": 0.72,
        "damping": 0.28,
        "brightness": 0.78,
        "inharmonicity": 0.12,
        "decay_s": 1.1,
        "stereo_width": 0.4,
    },
    "tubular_bell": {
        "exciter": "mallet",
        "resonator": "plate",
        "hardness": 0.8,
        "damping": 0.12,
        "brightness": 0.82,
        "inharmonicity": 0.2,
        "decay_s": 3.0,
        "stereo_width": 0.55,
    },
    "kalimba": {
        "exciter": "pluck",
        "resonator": "modal_bank",
        "hardness": 0.6,
        "damping": 0.3,
        "brightness": 0.7,
        "inharmonicity": 0.15,
        "decay_s": 1.3,
        "stereo_width": 0.35,
    },
    "glass_harp": {
        "exciter": "bow",
        "resonator": "modal_bank",
        "hardness": 0.3,
        "damping": 0.1,
        "brightness": 0.75,
        "inharmonicity": 0.06,
        "decay_s": 2.6,
        "stereo_width": 0.6,
    },
}


def _exciter_faust_expr(exciter: str) -> str:
    if exciter == "mallet":
        return (
            "(en.ar(0.0005, max(0.002, 0.018 * (1.0 - 0.7 * eff_hard)), gate) * "
            "(no.noise : fi.lowpass(2, max(250.0, min(14000.0, 400.0 + eff_hard * 9500.0))) * 0.75 + "
            "os.osc(max(60.0, eff_freq * 2.0)) * 0.25))"
        )
    if exciter == "pluck":
        return (
            "(en.ar(0.0002, max(0.0015, 0.009 * (1.0 - 0.6 * eff_hard)), gate) * "
            "(no.noise : fi.lowpass(2, max(350.0, min(16000.0, 600.0 + eff_hard * 12000.0)))))"
        )
    if exciter == "bow":
        return (
            "(en.adsr(0.045, 0.12, 0.85, 0.12, gate) * "
            "(((os.sawN(4, eff_freq) : fi.dcblockerat(20.0)) * 0.65 + (no.noise : _tpt_bp4(max(120.0, eff_freq * 0.5), min(12000.0, eff_freq * 4.0))) * 0.35) "
            "* (0.35 + 0.65 * eff_hard)))"
        )
    if exciter == "breath":
        return (
            "(en.adsr(0.035, 0.1, 0.9, 0.12, gate) * "
            "(((no.noise : _tpt_bp4(max(120.0, eff_freq * 0.75), min(14000.0, eff_freq * 3.5))) * 0.55) + "
            "os.osc(eff_freq) * (0.35 + 0.45 * eff_hard)))"
        )
    if exciter == "noise":
        return (
            "(en.adsr(0.004, 0.12, 0.45, 0.15, gate) * "
            "(no.noise : fi.lowpass(2, max(300.0, min(15000.0, 500.0 + eff_hard * 11000.0)))))"
        )
    raise ParameterValidationError(
        f"Unsupported exciter '{exciter}'. Valid: {VALID_EXCITERS}"
    )


def _modal_bank_lines(
    ratios: tuple[float, ...],
    gains: tuple[float, ...],
    inharm_scale: float,
) -> list[str]:
    lines: list[str] = []
    l_terms: list[str] = []
    r_terms: list[str] = []
    for idx, (r, g) in enumerate(zip(ratios, gains, strict=True)):
        f_var = f"_mf{idx}"
        t_var = f"_mt{idx}"
        m_var = f"_m{idx}"
        lines.append(
            f"{f_var} = max(25.0, min(0.44 * ma.SR, eff_freq * {r:.4f} * (1.0 + eff_inharm * {inharm_scale * idx * idx:.4f})));"
        )
        lines.append(
            f"{t_var} = max(0.03, decay_s * (1.0 - 0.75 * eff_damp) / (1.0 + {0.35 * idx:.2f} * (1.2 - eff_bright)));"
        )
        lines.append(
            f"{m_var} = exciter : pm.modeFilter({f_var}, {t_var}, {g:.4f} * (0.45 + 0.55 * eff_bright));"
        )
        if idx % 2 == 0:
            l_terms.append(f"{m_var} * 0.85")
            r_terms.append(f"{m_var} * 0.65")
        else:
            l_terms.append(f"{m_var} * 0.65")
            r_terms.append(f"{m_var} * 0.85")
    lines.append(f"res_l = ({' + '.join(l_terms)}) * 0.45;")
    lines.append(f"res_r = ({' + '.join(r_terms)}) * 0.45;")
    return lines


def _resonator_faust_lines(resonator: str) -> list[str]:
    if resonator == "string":
        return [
            "_lp_a = max(0.05, min(0.5, 0.08 + eff_damp * 0.42));",
            "_str_d = max(1.0, min(4090.0, (ma.SR / max(20.0, eff_freq)) - 1.0 - _lp_a));",
            "_str_fb = max(0.5, min(0.9995, pow(0.001, 1.0 / max(1.0, max(0.05, decay_s) * max(20.0, eff_freq))) * (1.0 - 0.03 * eff_damp)));",
            "_str_lp = _ <: (*(1.0 - _lp_a), mem * _lp_a) :> +;",
            "_sig = ((exciter * 1.4) : ((+ : de.fdelay(4096, _str_d)) ~ (_str_lp : *(_str_fb)))) : fi.dcblockerat(20.0);",
            "res_l = _sig;",
            "res_r = _sig;",
        ]
    if resonator == "beam":
        return _modal_bank_lines(
            (1.0, 2.756, 5.404, 8.933, 13.344, 18.64),
            (1.0, 0.55, 0.32, 0.18, 0.11, 0.07),
            0.03,
        )
    if resonator == "membrane":
        return _modal_bank_lines(
            (1.0, 1.594, 2.136, 2.296, 2.653, 2.918),
            (1.0, 0.72, 0.5, 0.38, 0.25, 0.16),
            0.04,
        )
    if resonator == "plate":
        return _modal_bank_lines(
            (1.0, 1.48, 2.09, 2.67, 3.41, 4.19),
            (1.0, 0.75, 0.58, 0.42, 0.3, 0.2),
            0.05,
        )
    if resonator == "tube":
        return [
            "_d_samps = max(4.0, min(4090.0, (ma.SR / max(30.0, eff_freq)) - 1.5));",
            "_fb = max(0.1, min(0.985, 0.96 - eff_damp * 0.45));",
            "_lp_cut = max(300.0, min(15000.0, 800.0 + eff_bright * 11000.0));",
            "_bore = (+ : de.fdelay(4096, _d_samps)) ~ (fi.lowpass(1, _lp_cut) : *(_fb) : ma.tanh);",
            "_sig = (exciter * 0.65) : _bore;",
            "res_l = _sig;",
            "res_r = _sig;",
        ]
    if resonator == "modal_bank":
        return _modal_bank_lines(
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
            (1.0, 0.68, 0.48, 0.35, 0.26, 0.19, 0.14, 0.1),
            0.025,
        )
    raise ParameterValidationError(
        f"Unsupported resonator '{resonator}'. Valid: {VALID_RESONATORS}"
    )


def _generate_physical_dsp(
    *,
    exciter: str,
    resonator: str,
    lfo1_waveform: str,
    lfo2_waveform: str,
    route_topology: tuple[tuple[str, str, str | None], ...],
) -> str:
    key = (
        "physical",
        exciter,
        resonator,
        lfo1_waveform,
        lfo2_waveform,
        route_topology,
    )
    with _TOPOLOGY_DSP_CACHE_LOCK:
        cached = _TOPOLOGY_DSP_CACHE.get(key)
        if cached is not None:
            return cached

    mod_sliders, mod_exprs = _build_mod_matrix_faust(
        route_topology, tuple(sorted(set(_PHYSICAL_TARGETS.values())))
    )
    lfo1_expr = _faust_lfo_expr(lfo1_waveform, "lfo1_rate")
    lfo2_expr = _faust_lfo_expr(lfo2_waveform, "lfo2_rate")
    exc_expr = _exciter_faust_expr(exciter)
    res_lines = _resonator_faust_lines(resonator)

    lines = [
        'import("stdfaust.lib");',
        _SOFT_LIM_FAUST,
        FAUST_TRUE_STEREO_WIDTH_DEF,
        FAUST_TPT_BANDPASS_DEF,
        "",
        'freq = hslider("freq", 220.0, 20.0, 12000.0, 0.01);',
        'gain = hslider("gain", 0.8, 0.0, 2.0, 0.001);',
        'gate = button("gate");',
        'hardness = hslider("hardness", 0.5, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'damping = hslider("damping", 0.25, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'brightness = hslider("brightness", 0.65, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'inharmonicity = hslider("inharmonicity", 0.05, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'decay_s = hslider("decay_s", 1.4, 0.05, 8.0, 0.01);',
        'lfo1_rate = hslider("lfo1_rate", 4.5, 0.05, 30.0, 0.01);',
        'lfo2_rate = hslider("lfo2_rate", 0.8, 0.05, 30.0, 0.01);',
        'stereo_width = hslider("stereo_width", 0.35, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'level = hslider("level", 0.8, 0.0, 2.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        *mod_sliders,
        "",
        "velocity = max(0.0, min(1.0, gain));",
        "keytrack = max(-1.0, min(1.0, (ba.hz2midikey(max(20.0, freq)) - 60.0) / 36.0));",
        f"lfo1 = {lfo1_expr};",
        f"lfo2 = {lfo2_expr};",
        *mod_exprs,
        "",
        "eff_freq = max(20.0, min(0.42 * ma.SR, freq * pow(2.0, mod_pitch / 12.0)));",
        "eff_hard = max(0.0, min(1.0, hardness + mod_hardness));",
        "eff_damp = max(0.0, min(1.0, damping + mod_damping));",
        "eff_bright = max(0.0, min(1.0, brightness + mod_brightness));",
        "eff_inharm = max(0.0, min(1.0, inharmonicity + mod_inharmonicity));",
        "eff_level = max(0.0, level * (1.0 + mod_level));",
        "",
        f"exciter = {exc_expr};",
        *res_lines,
        "",
        "_tone_cut = max(300.0, min(18000.0, 600.0 + eff_bright * 15000.0));",
        "_pre_l = res_l : fi.lowpass(2, _tone_cut) : *(gain * eff_level);",
        "_pre_r = res_r : fi.lowpass(2, _tone_cut) : *(gain * eff_level);",
        '_bus_lim(l0, r0) = (l * gr : _soft_lim), (r * gr : _soft_lim) with { _ph = hslider("poly_headroom", 1.0, 0.05, 1.0, 0.001); l = (l0 * _ph) : fi.svf.hp(20.0, 0.70710678); r = (r0 * _ph) : fi.svf.hp(20.0, 0.70710678); pk = max(max(abs(l), abs(r)), max(abs(l), abs(r)) : an.amp_follower_ud(0.0005, 0.05)); gr = select2(pk > 0.72, 1.0, (0.72 + 0.16 * ma.tanh((pk - 0.72) / 0.16)) / max(1e-6, pk)); };',
        "process = _ms_width_stereo(_pre_l, _pre_r, stereo_width) : (_soft_lim : fi.svf.hp(20.0, 0.70710678)), (_soft_lim : fi.svf.hp(20.0, 0.70710678));",
        "effect = _bus_lim;",
    ]
    dsp = "\n".join(lines) + "\n"
    with _TOPOLOGY_DSP_CACHE_LOCK:
        _TOPOLOGY_DSP_CACHE[key] = dsp
    return dsp


class PhysicalSynth(_ParameterizedFaustSynth):
    """Physical modeling Faust synthesizer (mallet/pluck/bow/breath/noise x string/beam/membrane/plate/tube/modal_bank)."""

    def __init__(
        self,
        preset: str | None = None,
        *,
        exciter: str = _UNSET,
        resonator: str = _UNSET,
        hardness: float = _UNSET,
        damping: float = _UNSET,
        brightness: float = _UNSET,
        inharmonicity: float = _UNSET,
        decay_s: float = _UNSET,
        lfo1_waveform: str = _UNSET,
        lfo1_rate: float = _UNSET,
        lfo2_waveform: str = _UNSET,
        lfo2_rate: float = _UNSET,
        stereo_width: float = _UNSET,
        level: float = _UNSET,
        mod_routes: Sequence[SynthModRoute | Mapping[str, Any]] | None = _UNSET,
        num_voices: int = 8,
        oversample: int | None = None,
        adaptive_oversample: bool | None = None,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
    ) -> None:
        base: dict[str, Any] = {}
        self.preset_name: str | None = None
        if preset is not None:
            p_key = str(preset).strip().lower()
            if p_key not in PHYSICAL_PRESETS:
                avail = ", ".join(sorted(PHYSICAL_PRESETS))
                raise LookupValidationError(
                    f"Unknown PhysicalSynth preset '{preset}'. Available: {avail}"
                )
            base = dict(PHYSICAL_PRESETS[p_key])
            self.preset_name = p_key

        def _pick(name: str, val: Any, default: Any) -> Any:
            if val is not _UNSET:
                return val
            return base.get(name, default)

        self.exciter = str(_pick("exciter", exciter, "mallet")).strip().lower()
        if self.exciter not in VALID_EXCITERS:
            raise ParameterValidationError(
                f"Unsupported exciter '{self.exciter}'. Valid: {VALID_EXCITERS}"
            )
        self.resonator = str(_pick("resonator", resonator, "beam")).strip().lower()
        if self.resonator not in VALID_RESONATORS:
            raise ParameterValidationError(
                f"Unsupported resonator '{self.resonator}'. Valid: {VALID_RESONATORS}"
            )
        self.lfo1_waveform = (
            str(_pick("lfo1_waveform", lfo1_waveform, "sine")).strip().lower()
        )
        self.lfo2_waveform = (
            str(_pick("lfo2_waveform", lfo2_waveform, "tri")).strip().lower()
        )
        for wf in (self.lfo1_waveform, self.lfo2_waveform):
            if wf not in VALID_LFO_WAVEFORMS:
                raise ParameterValidationError(
                    f"Unsupported LFO waveform '{wf}'. Valid: {VALID_LFO_WAVEFORMS}"
                )

        raw_routes = _pick("mod_routes", mod_routes, ())
        self.mod_routes = _normalize_mod_routes(
            raw_routes,
            valid_sources=_PHYSICAL_SOURCES,
            target_aliases=_PHYSICAL_TARGETS,
            engine_name="PhysicalSynth",
        )
        route_topology = tuple((r.source, r.target, r.via) for r in self.mod_routes)
        self.topology_key = (
            "physical",
            self.exciter,
            self.resonator,
            self.lfo1_waveform,
            self.lfo2_waveform,
            route_topology,
        )

        dsp = _generate_physical_dsp(
            exciter=self.exciter,
            resonator=self.resonator,
            lfo1_waveform=self.lfo1_waveform,
            lfo2_waveform=self.lfo2_waveform,
            route_topology=route_topology,
        )
        params: dict[str, float] = {
            "hardness": float(_pick("hardness", hardness, 0.5)),
            "damping": float(_pick("damping", damping, 0.25)),
            "brightness": float(_pick("brightness", brightness, 0.65)),
            "inharmonicity": float(_pick("inharmonicity", inharmonicity, 0.05)),
            "decay_s": float(_pick("decay_s", decay_s, 1.4)),
            "lfo1_rate": float(_pick("lfo1_rate", lfo1_rate, 4.5)),
            "lfo2_rate": float(_pick("lfo2_rate", lfo2_rate, 0.8)),
            "stereo_width": float(_pick("stereo_width", stereo_width, 0.35)),
            "level": float(_pick("level", level, 0.8)),
        }
        for idx, route in enumerate(self.mod_routes):
            params[f"mod_{idx}_amt"] = float(route.amount)

        super().__init__(
            dsp_code=dsp,
            num_voices=num_voices,
            params=params,
            oversample=oversample,
            adaptive_oversample=adaptive_oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
        )

    @classmethod
    def default_parameter_specs(
        cls, preset: str = "marimba"
    ) -> dict[str, ParameterSpec]:
        base = PHYSICAL_PRESETS.get(str(preset).strip().lower(), {})
        dsp = _generate_physical_dsp(
            exciter=str(base.get("exciter", "mallet")),
            resonator=str(base.get("resonator", "beam")),
            lfo1_waveform=str(base.get("lfo1_waveform", "sine")),
            lfo2_waveform=str(base.get("lfo2_waveform", "tri")),
            route_topology=(),
        )
        return _specs_from_faust_dsp(dsp)

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural metadata for PhysicalSynth."""
        return {
            "preset": self.preset_name,
            "exciter": self.exciter,
            "resonator": self.resonator,
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "mod_routes": _serialize_mod_routes(self.mod_routes, self.params),
            "params": {k: float(v) for k, v in self.params.items()},
        }

    def validate(self, *, location: str = "physical_synth") -> list[Any]:
        """Preflight-validate PhysicalSynth configuration without compiling Faust DSP."""
        import math

        from vibewhl.core.validation import ValidationIssue

        issues: list[ValidationIssue] = []
        if self.exciter not in VALID_EXCITERS:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_physical_exciter",
                    location=f"{location}.exciter",
                    message=f"Unknown PhysicalSynth exciter {self.exciter!r}.",
                    hint=f"Use one of: {', '.join(sorted(VALID_EXCITERS))}.",
                )
            )
        if self.resonator not in VALID_RESONATORS:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_physical_resonator",
                    location=f"{location}.resonator",
                    message=f"Unknown PhysicalSynth resonator {self.resonator!r}.",
                    hint=f"Use one of: {', '.join(sorted(VALID_RESONATORS))}.",
                )
            )
        if not isinstance(self.num_voices, int) or self.num_voices < 1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_instrument_parameter",
                    location=f"{location}.num_voices",
                    message=f"PhysicalSynth.num_voices must be >= 1, got {self.num_voices!r}.",
                    hint="Set num_voices to a positive integer.",
                )
            )
        if self.oversample not in (1, 2, 4):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_instrument_parameter",
                    location=f"{location}.oversample",
                    message=f"PhysicalSynth.oversample must be 1, 2, or 4, got {self.oversample!r}.",
                    hint="Set oversample to 1, 2, or 4.",
                )
            )
        specs = self.default_parameter_specs()
        for k, v in self.params.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.params.{k}",
                        message=f"PhysicalSynth parameter '{k}' must be numeric, got {v!r}.",
                        hint=f"Set '{k}' to a finite float.",
                    )
                )
                continue
            if not math.isfinite(fv):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_instrument_parameter",
                        location=f"{location}.params.{k}",
                        message=f"PhysicalSynth parameter '{k}' must be finite, got {v!r}.",
                        hint=f"Set '{k}' to a finite float.",
                    )
                )
                continue
            spec = specs.get(k)
            if spec is not None:
                if spec.min_value is not None and fv < spec.min_value:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_instrument_parameter",
                            location=f"{location}.params.{k}",
                            message=(
                                f"PhysicalSynth parameter '{k}' ({fv}) is below minimum "
                                f"{spec.min_value}."
                            ),
                            hint=f"Set '{k}' >= {spec.min_value}.",
                        )
                    )
                if spec.max_value is not None and fv > spec.max_value:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_instrument_parameter",
                            location=f"{location}.params.{k}",
                            message=(
                                f"PhysicalSynth parameter '{k}' ({fv}) exceeds maximum "
                                f"{spec.max_value}."
                            ),
                            hint=f"Set '{k}' <= {spec.max_value}.",
                        )
                    )
        return issues

    def supported_note_expressions(self) -> frozenset[str]:
        return frozenset(
            {"pitch_bend", "timbre", "pressure", "vibrato", "pan", "fine_pitch"}
        )

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        from vibewhl.core.presets import Preset

        p_dict: dict[str, Any] = {
            "exciter": self.exciter,
            "resonator": self.resonator,
            "lfo1_waveform": self.lfo1_waveform,
            "lfo2_waveform": self.lfo2_waveform,
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "mod_routes": _serialize_mod_routes(self.mod_routes, self.params),
        }
        for k, v in self.params.items():
            if not k.startswith("mod_"):
                p_dict[k] = float(v)
        return Preset(
            name=name
            or self.preset_name
            or f"physical_{self.exciter}_{self.resonator}",
            kind="physical_synth",
            tags=list(tags or []),
            instrument=self.preset_name or "physical_synth",
            params=p_dict,
        )

    @classmethod
    def from_preset(
        cls, preset: Preset, *, allow_custom_dsp: bool = False
    ) -> PhysicalSynth:
        _ = allow_custom_dsp
        if preset.kind not in ("physical_synth", "physical"):
            raise ParameterValidationError(
                f"PhysicalSynth.from_preset() requires kind='physical_synth', got '{preset.kind}'"
            )
        p = dict(preset.params)
        return cls(
            exciter=p.get("exciter", "mallet"),
            resonator=p.get("resonator", "beam"),
            hardness=float(p.get("hardness", 0.5)),
            damping=float(p.get("damping", 0.25)),
            brightness=float(p.get("brightness", 0.65)),
            inharmonicity=float(p.get("inharmonicity", 0.05)),
            decay_s=float(p.get("decay_s", 1.4)),
            lfo1_waveform=p.get("lfo1_waveform", "sine"),
            lfo1_rate=float(p.get("lfo1_rate", 4.5)),
            lfo2_waveform=p.get("lfo2_waveform", "tri"),
            lfo2_rate=float(p.get("lfo2_rate", 0.8)),
            stereo_width=float(p.get("stereo_width", 0.35)),
            level=float(p.get("level", 0.8)),
            mod_routes=p.get("mod_routes"),
            num_voices=int(p.get("num_voices", p.get("voices", 8))),
            oversample=int(p.get("oversample", 1)),
            voice_mode=str(p.get("voice_mode", "poly")),
            glide_ms=float(p.get("glide_ms", 0.0)),
        )
