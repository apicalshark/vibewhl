"""Parameterized Faust JIT synthesizers: SubtractiveSynth, FMSynth, and DrawbarOrgan.

All three instruments dynamically generate single-precision float32 Faust DSP graphs
from Python configuration, cache generated DSP strings by topology key so slider-only
changes reuse compiled Faust processors, and inherit the full polyphonic rendering,
MIDI expression (CC, pitch bend, sustain, microtonal tuning), `param_automation`,
`parameter_defaults`, and `soxr` oversampling pipeline from `Synth`.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from vibewhl.core.catalog import Param, parse_faust_hsliders
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.instruments._faust_stereo import FAUST_MS_WIDEN_DEF
from vibewhl.instruments._voice_mod import VALID_VOICE_MODES, SynthModRoute
from vibewhl.instruments.faust_synths import Synth
from vibewhl.instruments.protocol import ParameterSpec

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

# ---------------------------------------------------------------------------
# Topology DSP cache (maps immutable topology tuple -> generated Faust DSP)
# ---------------------------------------------------------------------------

_TOPOLOGY_DSP_CACHE: dict[tuple[Any, ...], str] = {}
_TOPOLOGY_DSP_CACHE_LOCK = threading.RLock()


class _UnsetType:
    """Sentinel distinguishing omitted kwargs from explicit default-valued overrides."""

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET: Any = _UnsetType()

_SOFT_LIM_FAUST = (
    "_soft_lim(x) = select2(abs(x) > 0.85, x, "
    "select2(x >= 0.0, -1.0, 1.0) * (0.85 + 0.15 * ma.tanh((abs(x) - 0.85) / 0.15)));"
)

VALID_OSC_WAVEFORMS = ("saw", "square", "pwm", "tri", "sine")
VALID_FM_OP_WAVEFORMS = ("sine", "tri", "saw", "square")
VALID_FILTER_MODES = ("lp12", "lp24", "hp12", "bp12")
VALID_FM_FILTER_MODES = ("off", "lp12", "lp24", "hp12", "bp12")
VALID_LFO_WAVEFORMS = ("sine", "tri", "saw", "square")
VALID_NOISE_TYPES = ("white", "pink")
VALID_VIBRATO_MODES = ("off", "vibrato", "chorus")

_SOURCE_ALIASES: dict[str, str] = {
    "vel": "velocity",
    "velocity": "velocity",
    "key": "keytrack",
    "keytrack": "keytrack",
    "amp_env": "amp_env",
    "env_amp": "amp_env",
    "filter_env": "filter_env",
    "env_filter": "filter_env",
    "op1_env": "op1_env",
    "op2_env": "op2_env",
    "op3_env": "op3_env",
    "op4_env": "op4_env",
    "lfo1": "lfo1",
    "lfo2": "lfo2",
    "cc1": "cc1",
    "mod_wheel": "cc1",
    "modwheel": "cc1",
    "cc74": "cc74",
    "brightness": "cc74",
    "cc11": "cc11",
    "expression": "cc11",
    "pressure": "pressure",
    "aftertouch": "pressure",
    "timbre": "timbre",
    "slide": "timbre",
}

_SUBTRACTIVE_SOURCES = frozenset(
    {
        "velocity",
        "keytrack",
        "amp_env",
        "filter_env",
        "lfo1",
        "lfo2",
        "cc1",
        "cc74",
        "cc11",
        "pressure",
        "timbre",
    }
)
_SUBTRACTIVE_TARGETS: dict[str, str] = {
    "pitch": "pitch",
    "osc2_pitch": "osc2_pitch",
    "pw": "pw",
    "pulse_width": "pw",
    "cutoff": "cutoff",
    "resonance": "resonance",
    "res": "resonance",
    "amp": "amp",
    "level": "amp",
}

_FM_SOURCES = frozenset(
    {
        "velocity",
        "keytrack",
        "op1_env",
        "op2_env",
        "op3_env",
        "op4_env",
        "lfo1",
        "lfo2",
        "cc1",
        "cc74",
        "cc11",
        "pressure",
        "timbre",
    }
)
_FM_TARGETS: dict[str, str] = {
    "pitch": "pitch",
    "mod_index": "mod_index",
    "feedback": "feedback",
    "op1_level": "op1_level",
    "op2_level": "op2_level",
    "op3_level": "op3_level",
    "op4_level": "op4_level",
    "cutoff": "cutoff",
    "level": "level",
    "amp": "level",
}

# Classic 4-operator FM routing algorithms (TX81Z / DX21 / Operator standard 1..8)
FM_ALGORITHMS: dict[int, str] = {
    1: "serial_4",  # 4 -> 3 -> 2 -> 1 (carrier: 1)
    2: "dual_mod_stack",  # (4 + 3) -> 2 -> 1 (carrier: 1)
    3: "branch_32_4",  # (3 -> 2) + 4 -> 1 (carrier: 1)
    4: "mod_split",  # 4 -> (3, 2) -> 1 (carrier: 1)
    5: "dual_pairs",  # 4 -> 3, 2 -> 1 (carriers: 1, 3)
    6: "three_carriers",  # 4 -> (1, 2, 3) (carriers: 1, 2, 3)
    7: "pair_plus_two",  # 4 -> 3, 2, 1 (carriers: 1, 2, 3)
    8: "four_parallel",  # 4, 3, 2, 1 (carriers: 1, 2, 3, 4)
}
_FM_ALGO_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in FM_ALGORITHMS.items()}

DRAWBAR_NAMES: tuple[str, ...] = (
    "db_16",
    "db_5_13",
    "db_8",
    "db_4",
    "db_2_23",
    "db_2",
    "db_1_35",
    "db_1_13",
    "db_1",
)
DRAWBAR_RATIOS: tuple[float, ...] = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)


@dataclass(frozen=True)
class FMOperator:
    """Configuration for a single FM phase-modulation operator."""

    ratio: float = 1.0
    detune_cents: float = 0.0
    level: float = 0.8
    velocity_sens: float = 0.5
    attack: float = 0.005
    decay: float = 0.25
    sustain: float = 0.6
    release: float = 0.25
    feedback: float = 0.0
    waveform: str = "sine"


def _normalize_mod_routes(
    mod_routes: Sequence[SynthModRoute | Mapping[str, Any]] | None,
    *,
    valid_sources: frozenset[str],
    target_aliases: Mapping[str, str],
    engine_name: str,
) -> tuple[SynthModRoute, ...]:
    if not mod_routes:
        return ()
    normalized: list[SynthModRoute] = []
    for item in mod_routes:
        if isinstance(item, SynthModRoute):
            raw_src, raw_tgt, amt, raw_via = (
                item.source,
                item.target,
                item.amount,
                item.via,
            )
        elif isinstance(item, Mapping):
            raw_src = str(item["source"])
            raw_tgt = str(item["target"])
            amt = float(item.get("amount", 0.0))
            raw_via = item.get("via")
        else:
            raise TypeValidationError(
                f"{engine_name} mod_routes entries must be SynthModRoute or dict, got {type(item)}"
            )

        src = _SOURCE_ALIASES.get(str(raw_src).strip().lower())
        if src is None or src not in valid_sources:
            raise ParameterValidationError(
                f"{engine_name} invalid modulation source '{raw_src}'. "
                f"Valid: {', '.join(sorted(valid_sources))}"
            )
        tgt = target_aliases.get(str(raw_tgt).strip().lower())
        if tgt is None:
            raise ParameterValidationError(
                f"{engine_name} invalid modulation target '{raw_tgt}'. "
                f"Valid: {', '.join(sorted(set(target_aliases.values())))}"
            )
        via: str | None = None
        if raw_via is not None:
            via = _SOURCE_ALIASES.get(str(raw_via).strip().lower())
            if via is None or via not in valid_sources:
                raise ParameterValidationError(
                    f"{engine_name} invalid modulation via source '{raw_via}'. "
                    f"Valid: {', '.join(sorted(valid_sources))}"
                )
        normalized.append(
            SynthModRoute(source=src, target=tgt, amount=float(amt), via=via)
        )
    return tuple(normalized)


def _faust_lfo_expr(waveform: str, rate_var: str) -> str:
    if waveform == "sine":
        return f"sin(2.0 * ma.PI * os.phasor(1.0, {rate_var}))"
    if waveform == "tri":
        return f"(1.0 - 4.0 * abs(os.phasor(1.0, {rate_var}) - 0.5))"
    if waveform == "saw":
        return f"(2.0 * os.phasor(1.0, {rate_var}) - 1.0)"
    if waveform == "square":
        return f"(select2(os.phasor(1.0, {rate_var}) < 0.5, -1.0, 1.0) : si.smooth(ba.tau2pole(0.003)))"
    raise ParameterValidationError(
        f"Unsupported LFO waveform '{waveform}'. Valid: {VALID_LFO_WAVEFORMS}"
    )


def _faust_osc_expr(waveform: str, freq_expr: str, pw_expr: str) -> str:
    safe_f = f"max(20.0, min(0.42 * ma.SR, {freq_expr}))"
    if waveform == "saw":
        return f"os.sawtooth({safe_f})"
    if waveform == "square":
        return f"os.square({safe_f})"
    if waveform == "pwm":
        return f"os.pulsetrain({safe_f}, max(0.05, min(0.95, {pw_expr})))"
    if waveform == "tri":
        return f"os.triangle({safe_f})"
    if waveform == "sine":
        return f"os.osc({safe_f})"
    raise ParameterValidationError(
        f"Unsupported oscillator waveform '{waveform}'. Valid: {VALID_OSC_WAVEFORMS}"
    )


def _build_mod_matrix_faust(
    route_topology: tuple[tuple[str, str, str | None], ...],
    targets: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """Build Faust slider declarations and target sum expressions for a modulation matrix."""
    sliders: list[str] = []
    cc_used: set[str] = set()
    target_terms: dict[str, list[str]] = {t: [] for t in targets}

    _expressive_sliders = ("cc1", "cc74", "cc11", "pressure", "timbre")
    for idx, (src, tgt, via) in enumerate(route_topology):
        if src in _expressive_sliders:
            cc_used.add(src)
        if via in _expressive_sliders:
            cc_used.add(via)
        amt_var = f"mod_{idx}_amt"
        sliders.append(f'{amt_var} = hslider("{amt_var}", 0.0, -2.0, 2.0, 0.001);')
        if via is not None:
            term = f"({src} * {via} * {amt_var})"
        else:
            term = f"({src} * {amt_var})"
        target_terms[tgt].append(term)

    cc_sliders: list[str] = []
    for cc_name in sorted(cc_used):
        default_val = (
            1.0
            if cc_name == "cc11"
            else (0.5 if cc_name in ("cc74", "timbre") else 0.0)
        )
        cc_sliders.append(
            f'{cc_name} = hslider("{cc_name}", {default_val}, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));'
        )

    expr_lines: list[str] = []
    for tgt in targets:
        terms = target_terms[tgt]
        rhs = " + ".join(terms) if terms else "0.0"
        expr_lines.append(f"mod_{tgt} = {rhs};")

    return cc_sliders + sliders, expr_lines


def _specs_from_faust_dsp(dsp: str) -> dict[str, ParameterSpec]:
    """Parse Faust ``hslider`` metadata statically into ``ParameterSpec`` entries without JIT."""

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


def _serialize_mod_routes(
    routes: Sequence[SynthModRoute],
    params: Mapping[str, float],
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for idx, route in enumerate(routes):
        entry: dict[str, Any] = {
            "source": route.source,
            "target": route.target,
            "amount": float(params.get(f"mod_{idx}_amt", route.amount)),
        }
        if route.via is not None:
            entry["via"] = route.via
        serialized.append(entry)
    return serialized


class _ParameterizedFaustSynth(Synth):
    """Shared base for dynamically generated Faust synthesizers with effective parameter defaults."""

    topology_key: tuple[Any, ...]

    def parameter_defaults(self) -> dict[str, float]:
        """Return effective ``{param_name: value}`` defaults for this configured instrument."""
        defaults = super().parameter_defaults()
        for key, val in self.params.items():
            if key in defaults:
                defaults[key] = float(val)
        return defaults

    @staticmethod
    def _serialize_mod_routes(routes: Sequence[SynthModRoute]) -> list[dict[str, Any]]:
        return [
            {
                "index": idx,
                "source": str(route.source),
                "target": str(route.target),
                "amount": float(route.amount),
                "via": str(route.via) if route.via is not None else None,
            }
            for idx, route in enumerate(routes)
        ]


# ===========================================================================
# 1. SubtractiveSynth
# ===========================================================================


def _build_subtractive_dsp(topology_key: tuple[Any, ...]) -> str:
    with _TOPOLOGY_DSP_CACHE_LOCK:
        cached = _TOPOLOGY_DSP_CACHE.get(topology_key)
        if cached is not None:
            return cached

    (
        _kind,
        osc1_wf,
        osc2_wf,
        sub_wf,
        sub_oct,
        noise_type,
        unison_voices,
        filter_mode,
        lfo1_wf,
        lfo2_wf,
        route_topology,
    ) = topology_key

    sub_mult = 0.5 if sub_oct == -1 else 0.25
    noise_expr = "no.pink_noise" if noise_type == "pink" else "no.noise"

    mod_sliders, mod_exprs = _build_mod_matrix_faust(
        route_topology,
        targets=("pitch", "osc2_pitch", "pw", "cutoff", "resonance", "amp"),
    )

    # Unison stereo oscillator bank
    u_count = int(unison_voices)
    unison_lines: list[str] = []
    l_terms: list[str] = []
    r_terms: list[str] = []
    norm_gain = f"{(1.0 / (u_count**0.5)):.6f}"
    for u in range(u_count):
        if u_count == 1:
            pos = 0.0
        else:
            pos = -1.0 + 2.0 * (u / (u_count - 1))
        det_expr = f"pow(2.0, ({pos:.6f} * unison_detune_cents) / 1200.0)"
        f1_expr = f"(base_freq * {det_expr})"
        f2_expr = f"(osc2_base_freq * {det_expr})"
        o2_raw = _faust_osc_expr(osc2_wf, f2_expr, "eff_pw2")
        unison_lines.append(
            f"p1_{u} = os.phasor(1.0, max(20.0, min(0.42 * ma.SR, {f1_expr})));"
        )
        unison_lines.append(
            f"sync_r_{u} = max(1.0, min(16.0, {f2_expr} / max(20.0, {f1_expr})));"
        )
        unison_lines.append(
            f"sync_ph_{u} = (p1_{u} * sync_r_{u}) - floor(p1_{u} * sync_r_{u});"
        )
        unison_lines.append(
            f"o2_sync_{u} = (2.0 * sync_ph_{u} - 1.0) * (0.5 - 0.5 * cos(2.0 * ma.PI * p1_{u}));"
        )
        unison_lines.append(
            f"o2_{u} = ({o2_raw}) * (1.0 - osc_sync) + o2_sync_{u} * osc_sync;"
        )
        f1_fm_expr = f"({f1_expr} * (1.0 + o2_{u} * osc_fm_amount * 2.5))"
        o1 = _faust_osc_expr(osc1_wf, f1_fm_expr, "eff_pw1")
        unison_lines.append(f"o1_{u} = {o1};")
        unison_lines.append(
            f"u_{u} = (o1_{u} * osc1_level + o2_{u} * osc2_level + o1_{u} * o2_{u} * ring_mod_amount);"
        )
        if u_count == 1:
            l_terms.append(f"u_{u}")
            r_terms.append(f"u_{u}")
        else:
            pan_expr = f"({pos:.6f} * unison_spread)"
            l_terms.append(f"(u_{u} * (0.5 - 0.5 * {pan_expr}))")
            r_terms.append(f"(u_{u} * (0.5 + 0.5 * {pan_expr}))")

    sub_expr = _faust_osc_expr(sub_wf, f"(base_freq * {sub_mult})", "0.5")
    mix_l = f"(({' + '.join(l_terms)}) * {norm_gain} + sub_sig + noise_sig)"
    mix_r = f"(({' + '.join(r_terms)}) * {norm_gain} + sub_sig + noise_sig)"

    if filter_mode == "lp12":
        filt_fn = "fi.resonlp(fc_clamped, q_val, 1.0)"
    elif filter_mode == "lp24":
        filt_fn = (
            "fi.resonlp(fc_clamped, q_lp24, 1.0) : fi.resonlp(fc_clamped, q_lp24, 1.0)"
        )
    elif filter_mode == "hp12":
        filt_fn = "fi.resonhp(fc_clamped, q_val, 1.0)"
    elif filter_mode == "bp12":
        filt_fn = "fi.resonbp(fc_clamped, q_val, 1.0)"
    else:
        raise ParameterValidationError(
            f"Unsupported filter_mode '{filter_mode}'. Valid: {VALID_FILTER_MODES}"
        )

    lfo1_expr = _faust_lfo_expr(lfo1_wf, "lfo1_rate")
    lfo2_expr = _faust_lfo_expr(lfo2_wf, "lfo2_rate")

    lines = [
        'declare name "subtractive_synth";',
        'import("stdfaust.lib");',
        "",
        'freq = hslider("freq", 220.0, 20.0, 18000.0, 0.01);',
        'gain = hslider("gain", 0.7, 0.0, 1.0, 0.001);',
        'gate = button("gate");',
        "",
        'osc1_level = hslider("osc1_level", 0.75, 0.0, 1.5, 0.001);',
        'osc2_level = hslider("osc2_level", 0.5, 0.0, 1.5, 0.001);',
        'osc2_semitones = hslider("osc2_semitones", 0.0, -24.0, 24.0, 0.01);',
        'osc2_detune_cents = hslider("osc2_detune_cents", 7.0, -100.0, 100.0, 0.1);',
        'osc1_pw = hslider("osc1_pw", 0.5, 0.05, 0.95, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'osc2_pw = hslider("osc2_pw", 0.5, 0.05, 0.95, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'osc_sync = hslider("osc_sync", 0.0, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'osc_fm_amount = hslider("osc_fm_amount", 0.0, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'ring_mod_amount = hslider("ring_mod_amount", 0.0, 0.0, 1.0, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'sub_level = hslider("sub_level", 0.25, 0.0, 1.5, 0.001);',
        'noise_level = hslider("noise_level", 0.0, 0.0, 1.0, 0.001);',
        'unison_detune_cents = hslider("unison_detune_cents", 10.0, 0.0, 60.0, 0.1);',
        'unison_spread = hslider("unison_spread", 0.6, 0.0, 1.0, 0.01);',
        "",
        'cutoff = hslider("cutoff", 2400.0, 40.0, 16000.0, 1.0) : si.smooth(ba.tau2pole(0.005));',
        'resonance = hslider("resonance", 0.2, 0.0, 0.92, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'filter_env_amount = hslider("filter_env_amount", 0.35, -1.0, 1.0, 0.001);',
        'filter_keytrack = hslider("filter_keytrack", 0.25, 0.0, 1.0, 0.01);',
        'drive = max(1.0, hslider("drive", 1.0, 1.0, 4.0, 0.01) : si.smooth(ba.tau2pole(0.005)));',
        "",
        'amp_attack = hslider("amp_attack", 0.008, 0.001, 4.0, 0.001);',
        'amp_decay = hslider("amp_decay", 0.18, 0.001, 4.0, 0.001);',
        'amp_sustain = hslider("amp_sustain", 0.75, 0.0, 1.0, 0.001);',
        'amp_release = hslider("amp_release", 0.22, 0.005, 4.0, 0.001);',
        'filter_attack = hslider("filter_attack", 0.005, 0.001, 4.0, 0.001);',
        'filter_decay = hslider("filter_decay", 0.25, 0.001, 4.0, 0.001);',
        'filter_sustain = hslider("filter_sustain", 0.3, 0.0, 1.0, 0.001);',
        'filter_release = hslider("filter_release", 0.2, 0.005, 4.0, 0.001);',
        "",
        'lfo1_rate = hslider("lfo1_rate", 5.0, 0.05, 30.0, 0.01);',
        'lfo2_rate = hslider("lfo2_rate", 0.8, 0.05, 30.0, 0.01);',
        'master_level = hslider("master_level", 0.45, 0.0, 1.5, 0.001);',
        *mod_sliders,
        "",
        "amp_env = en.adsr(amp_attack, amp_decay, amp_sustain, amp_release, gate);",
        "filter_env = en.adsr(filter_attack, filter_decay, filter_sustain, filter_release, gate);",
        "velocity = gain;",
        "keytrack = max(-1.0, min(1.0, (log(max(20.0, freq) / 261.625565) / log(2.0)) / 4.0));",
        f"lfo1 = {lfo1_expr};",
        f"lfo2 = {lfo2_expr};",
        *mod_exprs,
        "",
        "base_freq = max(20.0, min(16000.0, freq * pow(2.0, max(-4.0, min(4.0, mod_pitch)))));",
        (
            "osc2_base_freq = max(20.0, min(16000.0, base_freq * "
            "pow(2.0, (osc2_semitones + osc2_detune_cents / 100.0) / 12.0 + "
            "max(-4.0, min(4.0, mod_osc2_pitch)))));"
        ),
        "eff_pw1 = max(0.05, min(0.95, osc1_pw + mod_pw * 0.45));",
        "eff_pw2 = max(0.05, min(0.95, osc2_pw + mod_pw * 0.45));",
        f"sub_sig = {sub_expr} * sub_level;",
        f"noise_sig = {noise_expr} * noise_level;",
        *unison_lines,
        f"raw_l = {mix_l};",
        f"raw_r = {mix_r};",
        "",
        "cutoff_oct = filter_env * filter_env_amount * 4.0 + keytrack * filter_keytrack * 4.0 + mod_cutoff * 4.0;",
        "fc_target = max(35.0, min(16000.0, cutoff * pow(2.0, max(-6.0, min(6.0, cutoff_oct)))));",
        "fc_clamped = max(35.0, min(16000.0, fc_target : si.smooth(ba.tau2pole(0.003))));",
        "res_clamped = max(0.0, min(0.92, (resonance + mod_resonance * 0.85) : si.smooth(ba.tau2pole(0.003))));",
        "q_val = 0.707 + res_clamped * 7.2;",
        "q_lp24 = 0.707 + res_clamped * 3.2;",
        "_sat(x) = ma.tanh(x * drive) / max(0.001, ma.tanh(drive));",
        f"filt_l = raw_l : {filt_fn} : _sat;",
        f"filt_r = raw_r : {filt_fn} : _sat;",
        "amp_mod = max(0.0, min(2.0, 1.0 + mod_amp));",
        "out_gain = amp_env * gain * master_level * amp_mod;",
        "process = (filt_l * out_gain), (filt_r * out_gain);",
        _SOFT_LIM_FAUST,
        "effect = (fi.dcblocker : _soft_lim), (fi.dcblocker : _soft_lim);",
    ]
    dsp = "\n".join(lines) + "\n"
    with _TOPOLOGY_DSP_CACHE_LOCK:
        _TOPOLOGY_DSP_CACHE[topology_key] = dsp
    return dsp


SUBTRACTIVE_PRESETS: dict[str, dict[str, Any]] = {
    "analog_bass": {
        "osc1_waveform": "saw",
        "osc2_waveform": "pwm",
        "osc2_semitones": 0.0,
        "osc2_detune_cents": 8.0,
        "osc1_level": 0.8,
        "osc2_level": 0.65,
        "osc2_pw": 0.35,
        "sub_waveform": "sine",
        "sub_level": 0.45,
        "sub_octave": -1,
        "unison_voices": 2,
        "unison_detune_cents": 9.0,
        "unison_spread": 0.35,
        "filter_mode": "lp24",
        "cutoff": 620.0,
        "resonance": 0.32,
        "filter_env_amount": 0.55,
        "filter_keytrack": 0.3,
        "drive": 1.6,
        "amp_attack": 0.005,
        "amp_decay": 0.22,
        "amp_sustain": 0.78,
        "amp_release": 0.16,
        "filter_attack": 0.004,
        "filter_decay": 0.24,
        "filter_sustain": 0.18,
        "filter_release": 0.15,
        "mod_routes": (
            SynthModRoute("lfo1", "pitch", 0.03, via="cc1"),
            SynthModRoute("velocity", "cutoff", 0.25),
        ),
    },
    "detuned_lead": {
        "osc1_waveform": "saw",
        "osc2_waveform": "square",
        "osc2_semitones": 0.0,
        "osc2_detune_cents": 11.0,
        "osc1_level": 0.8,
        "osc2_level": 0.55,
        "sub_level": 0.15,
        "unison_voices": 3,
        "unison_detune_cents": 14.0,
        "unison_spread": 0.75,
        "filter_mode": "lp24",
        "cutoff": 2600.0,
        "resonance": 0.28,
        "filter_env_amount": 0.4,
        "filter_keytrack": 0.5,
        "drive": 1.3,
        "amp_attack": 0.01,
        "amp_decay": 0.2,
        "amp_sustain": 0.85,
        "amp_release": 0.25,
        "lfo1_rate": 5.5,
        "mod_routes": (SynthModRoute("lfo1", "pitch", 0.04, via="cc1"),),
    },
    "pwm_pad": {
        "osc1_waveform": "pwm",
        "osc2_waveform": "pwm",
        "osc2_semitones": 12.0,
        "osc2_detune_cents": 6.0,
        "osc1_level": 0.7,
        "osc2_level": 0.45,
        "sub_waveform": "tri",
        "sub_level": 0.3,
        "unison_voices": 3,
        "unison_detune_cents": 12.0,
        "unison_spread": 0.85,
        "filter_mode": "lp12",
        "cutoff": 1900.0,
        "resonance": 0.18,
        "filter_env_amount": 0.3,
        "amp_attack": 0.28,
        "amp_decay": 0.5,
        "amp_sustain": 0.82,
        "amp_release": 0.65,
        "filter_attack": 0.35,
        "filter_decay": 0.6,
        "filter_sustain": 0.45,
        "filter_release": 0.5,
        "lfo2_rate": 0.45,
        "mod_routes": (SynthModRoute("lfo2", "pw", 0.65),),
    },
    "acid_pluck": {
        "osc1_waveform": "saw",
        "osc2_waveform": "square",
        "osc1_level": 0.85,
        "osc2_level": 0.25,
        "sub_level": 0.2,
        "unison_voices": 1,
        "filter_mode": "lp24",
        "cutoff": 420.0,
        "resonance": 0.62,
        "filter_env_amount": 0.75,
        "drive": 1.8,
        "amp_attack": 0.003,
        "amp_decay": 0.18,
        "amp_sustain": 0.1,
        "amp_release": 0.12,
        "filter_attack": 0.002,
        "filter_decay": 0.15,
        "filter_sustain": 0.05,
        "filter_release": 0.1,
        "mod_routes": (SynthModRoute("velocity", "cutoff", 0.35),),
    },
    "hollow_bandpass": {
        "osc1_waveform": "square",
        "osc2_waveform": "tri",
        "osc2_semitones": 7.0,
        "osc1_level": 0.75,
        "osc2_level": 0.5,
        "noise_level": 0.08,
        "unison_voices": 2,
        "unison_detune_cents": 10.0,
        "filter_mode": "bp12",
        "cutoff": 1400.0,
        "resonance": 0.45,
        "filter_env_amount": 0.45,
        "amp_attack": 0.02,
        "amp_decay": 0.3,
        "amp_sustain": 0.65,
        "amp_release": 0.3,
        "lfo2_rate": 1.2,
        "mod_routes": (SynthModRoute("lfo2", "cutoff", 0.22),),
    },
    "bright_hp_arp": {
        "osc1_waveform": "saw",
        "osc2_waveform": "saw",
        "osc2_semitones": 12.0,
        "osc1_level": 0.7,
        "osc2_level": 0.55,
        "unison_voices": 2,
        "unison_detune_cents": 8.0,
        "filter_mode": "hp12",
        "cutoff": 550.0,
        "resonance": 0.3,
        "filter_env_amount": -0.2,
        "amp_attack": 0.003,
        "amp_decay": 0.14,
        "amp_sustain": 0.25,
        "amp_release": 0.12,
    },
}


class SubtractiveSynth(_ParameterizedFaustSynth):
    """Parameterized dual-oscillator + sub + noise analog subtractive Faust synthesizer."""

    def __init__(
        self,
        *,
        preset: Annotated[
            str | None,
            Param(
                choices=(
                    "analog_bass",
                    "detuned_lead",
                    "pwm_pad",
                    "acid_pluck",
                    "hollow_bandpass",
                    "bright_hp_arp",
                ),
                description="Optional starter preset name",
            ),
        ] = None,
        osc1_waveform: Annotated[
            str, Param(choices=VALID_OSC_WAVEFORMS, description="Oscillator 1 waveform")
        ] = _UNSET,
        osc2_waveform: Annotated[
            str, Param(choices=VALID_OSC_WAVEFORMS, description="Oscillator 2 waveform")
        ] = _UNSET,
        osc1_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.001,
                unit="linear",
                description="Oscillator 1 mix level",
            ),
        ] = _UNSET,
        osc2_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.001,
                unit="linear",
                description="Oscillator 2 mix level",
            ),
        ] = _UNSET,
        osc2_semitones: Annotated[
            float,
            Param(
                min=-24.0,
                max=24.0,
                step=0.01,
                unit="semitones",
                description="Oscillator 2 coarse pitch offset",
            ),
        ] = _UNSET,
        osc2_detune_cents: Annotated[
            float,
            Param(
                min=-100.0,
                max=100.0,
                step=0.1,
                unit="cents",
                description="Oscillator 2 fine detune",
            ),
        ] = _UNSET,
        osc1_pw: Annotated[
            float,
            Param(
                min=0.05,
                max=0.95,
                step=0.001,
                unit="ratio",
                description="Oscillator 1 pulse width",
            ),
        ] = _UNSET,
        osc2_pw: Annotated[
            float,
            Param(
                min=0.05,
                max=0.95,
                step=0.001,
                unit="ratio",
                description="Oscillator 2 pulse width",
            ),
        ] = _UNSET,
        osc_sync: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Oscillator 2 hard-sync blend to Oscillator 1",
            ),
        ] = _UNSET,
        osc_fm_amount: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Linear FM depth from Oscillator 2 to Oscillator 1",
            ),
        ] = _UNSET,
        ring_mod_amount: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Ring modulation blend between Oscillator 1 and Oscillator 2",
            ),
        ] = _UNSET,
        sub_waveform: Annotated[
            str,
            Param(choices=VALID_OSC_WAVEFORMS, description="Sub-oscillator waveform"),
        ] = _UNSET,
        sub_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.001,
                unit="linear",
                description="Sub-oscillator mix level",
            ),
        ] = _UNSET,
        sub_octave: Annotated[
            int,
            Param(
                min=-2,
                max=-1,
                choices=(-1, -2),
                unit="octaves",
                description="Sub-oscillator octave offset (-1 or -2)",
            ),
        ] = _UNSET,
        noise_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="linear",
                description="Noise generator mix level",
            ),
        ] = _UNSET,
        noise_type: Annotated[
            str, Param(choices=VALID_NOISE_TYPES, description="Noise generator color")
        ] = _UNSET,
        unison_voices: Annotated[
            int,
            Param(
                min=1,
                max=5,
                step=1,
                unit="voices",
                description="Per-note unison voice count",
            ),
        ] = _UNSET,
        unison_detune_cents: Annotated[
            float,
            Param(
                min=0.0,
                max=60.0,
                step=0.1,
                unit="cents",
                description="Unison detune spread",
            ),
        ] = _UNSET,
        unison_spread: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Unison stereo pan spread",
            ),
        ] = _UNSET,
        filter_mode: Annotated[
            str,
            Param(choices=VALID_FILTER_MODES, description="Multi-mode filter topology"),
        ] = _UNSET,
        cutoff: Annotated[
            float,
            Param(
                min=40.0,
                max=16000.0,
                step=1.0,
                unit="Hz",
                description="Filter cutoff frequency",
            ),
        ] = _UNSET,
        resonance: Annotated[
            float,
            Param(
                min=0.0,
                max=0.92,
                step=0.001,
                unit="ratio",
                description="Filter resonance",
            ),
        ] = _UNSET,
        filter_env_amount: Annotated[
            float,
            Param(
                min=-1.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Bipolar filter envelope depth",
            ),
        ] = _UNSET,
        filter_keytrack: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Filter keyboard tracking amount",
            ),
        ] = _UNSET,
        drive: Annotated[
            float,
            Param(
                min=1.0,
                max=4.0,
                step=0.01,
                unit="linear",
                description="Post-filter tanh saturation drive",
            ),
        ] = _UNSET,
        amp_attack: Annotated[
            float,
            Param(
                min=0.001,
                max=4.0,
                step=0.001,
                unit="s",
                description="Amplitude envelope attack time",
            ),
        ] = _UNSET,
        amp_decay: Annotated[
            float,
            Param(
                min=0.001,
                max=4.0,
                step=0.001,
                unit="s",
                description="Amplitude envelope decay time",
            ),
        ] = _UNSET,
        amp_sustain: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Amplitude envelope sustain level",
            ),
        ] = _UNSET,
        amp_release: Annotated[
            float,
            Param(
                min=0.005,
                max=4.0,
                step=0.001,
                unit="s",
                description="Amplitude envelope release time",
            ),
        ] = _UNSET,
        filter_attack: Annotated[
            float,
            Param(
                min=0.001,
                max=4.0,
                step=0.001,
                unit="s",
                description="Filter envelope attack time",
            ),
        ] = _UNSET,
        filter_decay: Annotated[
            float,
            Param(
                min=0.001,
                max=4.0,
                step=0.001,
                unit="s",
                description="Filter envelope decay time",
            ),
        ] = _UNSET,
        filter_sustain: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.001,
                unit="ratio",
                description="Filter envelope sustain level",
            ),
        ] = _UNSET,
        filter_release: Annotated[
            float,
            Param(
                min=0.005,
                max=4.0,
                step=0.001,
                unit="s",
                description="Filter envelope release time",
            ),
        ] = _UNSET,
        lfo1_rate: Annotated[
            float,
            Param(min=0.05, max=30.0, step=0.01, unit="Hz", description="LFO 1 rate"),
        ] = _UNSET,
        lfo1_waveform: Annotated[
            str, Param(choices=VALID_LFO_WAVEFORMS, description="LFO 1 waveform")
        ] = _UNSET,
        lfo2_rate: Annotated[
            float,
            Param(min=0.05, max=30.0, step=0.01, unit="Hz", description="LFO 2 rate"),
        ] = _UNSET,
        lfo2_waveform: Annotated[
            str, Param(choices=VALID_LFO_WAVEFORMS, description="LFO 2 waveform")
        ] = _UNSET,
        master_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.001,
                unit="linear",
                description="Master output gain",
            ),
        ] = _UNSET,
        mod_routes: Sequence[SynthModRoute | Mapping[str, Any]] | None = _UNSET,
        num_voices: Annotated[
            int,
            Param(
                min=1,
                max=64,
                step=1,
                unit="voices",
                description="Polyphonic voice count",
            ),
        ] = 12,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=4,
                choices=(1, 2, 4),
                unit="factor",
                description="Oversampling factor",
            ),
        ] = 4,
        voice_mode: Annotated[
            str,
            Param(
                choices=VALID_VOICE_MODES,
                description="Voice allocation mode (poly, mono, legato, retrigger)",
            ),
        ] = "poly",
        glide_ms: Annotated[
            float,
            Param(
                min=0.0,
                max=5000.0,
                step=1.0,
                unit="ms",
                description="Portamento glide time in milliseconds",
            ),
        ] = 0.0,
    ) -> None:
        raw_cfg: dict[str, Any] = {
            "osc1_waveform": osc1_waveform,
            "osc2_waveform": osc2_waveform,
            "osc1_level": osc1_level,
            "osc2_level": osc2_level,
            "osc2_semitones": osc2_semitones,
            "osc2_detune_cents": osc2_detune_cents,
            "osc1_pw": osc1_pw,
            "osc2_pw": osc2_pw,
            "osc_sync": osc_sync,
            "osc_fm_amount": osc_fm_amount,
            "ring_mod_amount": ring_mod_amount,
            "sub_waveform": sub_waveform,
            "sub_level": sub_level,
            "sub_octave": sub_octave,
            "noise_level": noise_level,
            "noise_type": noise_type,
            "unison_voices": unison_voices,
            "unison_detune_cents": unison_detune_cents,
            "unison_spread": unison_spread,
            "filter_mode": filter_mode,
            "cutoff": cutoff,
            "resonance": resonance,
            "filter_env_amount": filter_env_amount,
            "filter_keytrack": filter_keytrack,
            "drive": drive,
            "amp_attack": amp_attack,
            "amp_decay": amp_decay,
            "amp_sustain": amp_sustain,
            "amp_release": amp_release,
            "filter_attack": filter_attack,
            "filter_decay": filter_decay,
            "filter_sustain": filter_sustain,
            "filter_release": filter_release,
            "lfo1_rate": lfo1_rate,
            "lfo1_waveform": lfo1_waveform,
            "lfo2_rate": lfo2_rate,
            "lfo2_waveform": lfo2_waveform,
            "master_level": master_level,
            "mod_routes": mod_routes,
        }
        cfg: dict[str, Any] = dict(_SUBTRACTIVE_DEFAULTS)
        if preset is not None:
            if preset not in SUBTRACTIVE_PRESETS:
                valid = ", ".join(sorted(SUBTRACTIVE_PRESETS))
                raise ParameterValidationError(
                    f"Unknown SubtractiveSynth preset '{preset}'. Available: {valid}"
                )
            cfg.update(SUBTRACTIVE_PRESETS[preset])
        for k, v in raw_cfg.items():
            if v is not _UNSET:
                cfg[k] = v

        for wf_key in ("osc1_waveform", "osc2_waveform", "sub_waveform"):
            val = str(cfg[wf_key]).strip().lower()
            if val not in VALID_OSC_WAVEFORMS:
                raise ParameterValidationError(
                    f"Invalid {wf_key} '{val}'. Valid: {VALID_OSC_WAVEFORMS}"
                )
            cfg[wf_key] = val

        sub_oct_val = int(cfg["sub_octave"])
        if sub_oct_val not in (-1, -2):
            raise ParameterValidationError(
                f"sub_octave must be -1 or -2, got {sub_oct_val}"
            )
        cfg["sub_octave"] = sub_oct_val

        noise_t = str(cfg["noise_type"]).strip().lower()
        if noise_t not in VALID_NOISE_TYPES:
            raise ParameterValidationError(
                f"Invalid noise_type '{noise_t}'. Valid: {VALID_NOISE_TYPES}"
            )
        cfg["noise_type"] = noise_t

        u_voices = int(cfg["unison_voices"])
        if not (1 <= u_voices <= 5):
            raise ParameterValidationError(
                f"unison_voices must be in 1..5, got {u_voices}"
            )
        cfg["unison_voices"] = u_voices

        f_mode = str(cfg["filter_mode"]).strip().lower()
        if f_mode not in VALID_FILTER_MODES:
            raise ParameterValidationError(
                f"Invalid filter_mode '{f_mode}'. Valid: {VALID_FILTER_MODES}"
            )
        cfg["filter_mode"] = f_mode

        for lfo_key in ("lfo1_waveform", "lfo2_waveform"):
            lfo_wf = str(cfg[lfo_key]).strip().lower()
            if lfo_wf not in VALID_LFO_WAVEFORMS:
                raise ParameterValidationError(
                    f"Invalid {lfo_key} '{lfo_wf}'. Valid: {VALID_LFO_WAVEFORMS}"
                )
            cfg[lfo_key] = lfo_wf

        routes = _normalize_mod_routes(
            cfg["mod_routes"],
            valid_sources=_SUBTRACTIVE_SOURCES,
            target_aliases=_SUBTRACTIVE_TARGETS,
            engine_name="SubtractiveSynth",
        )
        route_topology = tuple((r.source, r.target, r.via) for r in routes)

        self.mod_routes: tuple[SynthModRoute, ...] = routes
        self.topology_key = (
            "subtractive",
            cfg["osc1_waveform"],
            cfg["osc2_waveform"],
            cfg["sub_waveform"],
            cfg["sub_octave"],
            cfg["noise_type"],
            cfg["unison_voices"],
            cfg["filter_mode"],
            cfg["lfo1_waveform"],
            cfg["lfo2_waveform"],
            route_topology,
        )
        dsp_code = _build_subtractive_dsp(self.topology_key)

        slider_params: dict[str, float] = {
            "osc1_level": float(cfg["osc1_level"]),
            "osc2_level": float(cfg["osc2_level"]),
            "osc2_semitones": float(cfg["osc2_semitones"]),
            "osc2_detune_cents": float(cfg["osc2_detune_cents"]),
            "osc1_pw": float(cfg["osc1_pw"]),
            "osc2_pw": float(cfg["osc2_pw"]),
            "osc_sync": float(cfg["osc_sync"]),
            "osc_fm_amount": float(cfg["osc_fm_amount"]),
            "ring_mod_amount": float(cfg["ring_mod_amount"]),
            "sub_level": float(cfg["sub_level"]),
            "noise_level": float(cfg["noise_level"]),
            "unison_detune_cents": float(cfg["unison_detune_cents"]),
            "unison_spread": float(cfg["unison_spread"]),
            "cutoff": float(cfg["cutoff"]),
            "resonance": float(cfg["resonance"]),
            "filter_env_amount": float(cfg["filter_env_amount"]),
            "filter_keytrack": float(cfg["filter_keytrack"]),
            "drive": float(cfg["drive"]),
            "amp_attack": float(cfg["amp_attack"]),
            "amp_decay": float(cfg["amp_decay"]),
            "amp_sustain": float(cfg["amp_sustain"]),
            "amp_release": float(cfg["amp_release"]),
            "filter_attack": float(cfg["filter_attack"]),
            "filter_decay": float(cfg["filter_decay"]),
            "filter_sustain": float(cfg["filter_sustain"]),
            "filter_release": float(cfg["filter_release"]),
            "lfo1_rate": float(cfg["lfo1_rate"]),
            "lfo2_rate": float(cfg["lfo2_rate"]),
            "master_level": float(cfg["master_level"]),
        }
        for idx, route in enumerate(routes):
            slider_params[f"mod_{idx}_amt"] = float(route.amount)

        super().__init__(
            preset=preset or "subtractive_synth",
            dsp_code=dsp_code,
            params=slider_params,
            num_voices=num_voices,
            oversample=oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
        )

    def inspect(self) -> dict[str, Any]:
        """Return read-only structural topology and modulation routes without compiling Faust."""
        (
            _kind,
            osc1_wf,
            osc2_wf,
            sub_wf,
            sub_oct,
            noise_type,
            unison_voices,
            filter_mode,
            lfo1_wf,
            lfo2_wf,
            _route_topology,
        ) = self.topology_key
        return {
            "osc1_waveform": str(osc1_wf),
            "osc2_waveform": str(osc2_wf),
            "sub_waveform": str(sub_wf),
            "sub_octave": int(sub_oct),
            "noise_type": str(noise_type),
            "unison_voices": int(unison_voices),
            "filter_mode": str(filter_mode),
            "lfo1_waveform": str(lfo1_wf),
            "lfo2_waveform": str(lfo2_wf),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "mod_routes": self._serialize_mod_routes(self.mod_routes),
        }

    @classmethod
    def default_parameter_specs(
        cls, preset: str | None = None
    ) -> dict[str, ParameterSpec]:
        """Return static parameter specs for ``SubtractiveSynth`` without Faust JIT compilation."""
        default_key = (
            "subtractive",
            _SUBTRACTIVE_DEFAULTS["osc1_waveform"],
            _SUBTRACTIVE_DEFAULTS["osc2_waveform"],
            _SUBTRACTIVE_DEFAULTS["sub_waveform"],
            _SUBTRACTIVE_DEFAULTS["sub_octave"],
            _SUBTRACTIVE_DEFAULTS["noise_type"],
            _SUBTRACTIVE_DEFAULTS["unison_voices"],
            _SUBTRACTIVE_DEFAULTS["filter_mode"],
            _SUBTRACTIVE_DEFAULTS["lfo1_waveform"],
            _SUBTRACTIVE_DEFAULTS["lfo2_waveform"],
            (),
        )
        return _specs_from_faust_dsp(_build_subtractive_dsp(default_key))

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this SubtractiveSynth declaratively without raw Faust ``dsp_code``."""
        from vibewhl.core.presets import Preset

        (
            _kind,
            osc1_wf,
            osc2_wf,
            sub_wf,
            sub_oct,
            noise_type,
            unison_voices,
            filter_mode,
            lfo1_wf,
            lfo2_wf,
            _route_topology,
        ) = self.topology_key

        params: dict[str, Any] = {
            "osc1_waveform": osc1_wf,
            "osc2_waveform": osc2_wf,
            "sub_waveform": sub_wf,
            "sub_octave": int(sub_oct),
            "noise_type": noise_type,
            "unison_voices": int(unison_voices),
            "filter_mode": filter_mode,
            "lfo1_waveform": lfo1_wf,
            "lfo2_waveform": lfo2_wf,
            "mod_routes": _serialize_mod_routes(self.mod_routes, self.params),
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }
        for key, val in self.params.items():
            if not key.startswith("mod_"):
                params[key] = float(val)

        return Preset(
            name=name or self.preset,
            kind="subtractive_synth",
            tags=list(tags or []),
            instrument=self.preset if self.preset in SUBTRACTIVE_PRESETS else None,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: str | Preset, **overrides: Any) -> SubtractiveSynth:
        """Instantiate a `SubtractiveSynth` from a starter preset name or a ``Preset`` object."""
        if isinstance(preset, str):
            if preset not in SUBTRACTIVE_PRESETS:
                valid = ", ".join(sorted(SUBTRACTIVE_PRESETS))
                raise ParameterValidationError(
                    f"Unknown SubtractiveSynth preset '{preset}'. Available: {valid}"
                )
            kwargs = {**SUBTRACTIVE_PRESETS[preset], **overrides}
            return cls(**kwargs)

        from vibewhl.core.presets import Preset

        if isinstance(preset, Preset):
            if preset.kind != "subtractive_synth":
                raise ParameterValidationError(
                    f"SubtractiveSynth.from_preset() requires kind='subtractive_synth', got '{preset.kind}'."
                )
            raw = dict(preset.params)
            if "dsp_code" in raw:
                raise ParameterValidationError(
                    f"SubtractiveSynth preset '{preset.name}' must not contain raw Faust 'dsp_code'."
                )
            if preset.instrument in SUBTRACTIVE_PRESETS and "preset" not in raw:
                raw["preset"] = preset.instrument
            raw.update(overrides)
            return cls(**raw)

        raise TypeValidationError(
            f"SubtractiveSynth.from_preset() expects a preset name str or Preset, got {type(preset).__name__}"
        )


_SUBTRACTIVE_DEFAULTS: dict[str, Any] = {
    "osc1_waveform": "saw",
    "osc2_waveform": "square",
    "osc1_level": 0.75,
    "osc2_level": 0.5,
    "osc2_semitones": 0.0,
    "osc2_detune_cents": 7.0,
    "osc1_pw": 0.5,
    "osc2_pw": 0.5,
    "osc_sync": 0.0,
    "osc_fm_amount": 0.0,
    "ring_mod_amount": 0.0,
    "sub_waveform": "sine",
    "sub_level": 0.25,
    "sub_octave": -1,
    "noise_level": 0.0,
    "noise_type": "white",
    "unison_voices": 1,
    "unison_detune_cents": 10.0,
    "unison_spread": 0.6,
    "filter_mode": "lp24",
    "cutoff": 2400.0,
    "resonance": 0.2,
    "filter_env_amount": 0.35,
    "filter_keytrack": 0.25,
    "drive": 1.0,
    "amp_attack": 0.008,
    "amp_decay": 0.18,
    "amp_sustain": 0.75,
    "amp_release": 0.22,
    "filter_attack": 0.005,
    "filter_decay": 0.25,
    "filter_sustain": 0.3,
    "filter_release": 0.2,
    "lfo1_rate": 5.0,
    "lfo1_waveform": "sine",
    "lfo2_rate": 0.8,
    "lfo2_waveform": "tri",
    "master_level": 0.45,
    "mod_routes": None,
}


# ===========================================================================
# 2. FMSynth (4-Operator Phase Modulation)
# ===========================================================================


def _fm_op_wave_expr(waveform: str, phase_expr: str) -> str:
    wf = str(waveform).strip().lower()
    if wf == "sine":
        return f"sin(2.0 * ma.PI * ({phase_expr}))"
    if wf == "tri":
        return f"_fm_tri({phase_expr})"
    if wf == "saw":
        return f"_fm_saw({phase_expr})"
    if wf == "square":
        return f"_fm_sq({phase_expr})"
    raise ParameterValidationError(
        f"Unsupported FM operator waveform '{waveform}'. Valid: {VALID_FM_OP_WAVEFORMS}"
    )


def _build_fm_dsp(topology_key: tuple[Any, ...]) -> str:
    with _TOPOLOGY_DSP_CACHE_LOCK:
        cached = _TOPOLOGY_DSP_CACHE.get(topology_key)
        if cached is not None:
            return cached

    (
        _kind,
        algorithm,
        lfo1_wf,
        lfo2_wf,
        op_waveforms,
        filter_mode,
        route_topology,
    ) = topology_key
    algo_id = int(algorithm)
    op1_wf, op2_wf, op3_wf, op4_wf = op_waveforms

    mod_sliders, mod_exprs = _build_mod_matrix_faust(
        route_topology,
        targets=(
            "pitch",
            "mod_index",
            "feedback",
            "op1_level",
            "op2_level",
            "op3_level",
            "op4_level",
            "cutoff",
            "level",
        ),
    )

    lfo1_expr = _faust_lfo_expr(lfo1_wf, "lfo1_rate")
    lfo2_expr = _faust_lfo_expr(lfo2_wf, "lfo2_rate")

    op_sliders: list[str] = []
    op_defs: list[str] = []
    for i in (1, 2, 3, 4):
        op_sliders.extend(
            [
                f'op{i}_ratio = hslider("op{i}_ratio", 1.0, 0.125, 16.0, 0.001);',
                f'op{i}_detune = hslider("op{i}_detune", 0.0, -100.0, 100.0, 0.1);',
                f'op{i}_level = hslider("op{i}_level", 0.8, 0.0, 1.5, 0.001);',
                f'op{i}_vel_sens = hslider("op{i}_vel_sens", 0.5, 0.0, 1.0, 0.001);',
                f'op{i}_attack = hslider("op{i}_attack", 0.005, 0.001, 4.0, 0.001);',
                f'op{i}_decay = hslider("op{i}_decay", 0.25, 0.001, 4.0, 0.001);',
                f'op{i}_sustain = hslider("op{i}_sustain", 0.6, 0.0, 1.0, 0.001);',
                f'op{i}_release = hslider("op{i}_release", 0.25, 0.005, 4.0, 0.001);',
            ]
        )
        op_defs.extend(
            [
                f"op{i}_env = en.adsr(op{i}_attack, op{i}_decay, op{i}_sustain, op{i}_release, gate);",
                f"op{i}_vel = (1.0 - op{i}_vel_sens) + op{i}_vel_sens * gain;",
            ]
        )

    op_freq_and_amp: list[str] = []
    for i in (1, 2, 3, 4):
        op_freq_and_amp.extend(
            [
                (
                    f"op{i}_f = max(20.0, min(0.42 * ma.SR, base_freq * op{i}_ratio * "
                    f"pow(2.0, op{i}_detune / 1200.0)));"
                ),
                f"op{i}_ph = os.phasor(1.0, op{i}_f);",
                f"op{i}_amp = max(0.0, min(2.0, op{i}_level + mod_op{i}_level)) * op{i}_env * op{i}_vel;",
            ]
        )

    op4_wave_chain = {
        "sine": "*(2.0 * ma.PI) : sin",
        "tri": "_fm_tri",
        "saw": "_fm_saw",
        "square": "_fm_sq",
    }[op4_wf]

    # Operator 4 self-feedback (2-sample averaged to suppress Nyquist bifurcation;
    # bounded in [-1, 1], fb_amt clamped <= 0.92)
    routing_lines: list[str] = [
        "_fm_wrap(p) = p - floor(p);",
        "_fm_tri(p) = 1.0 - 4.0 * abs(_fm_wrap(p) - 0.5);",
        "_fm_saw(p) = 2.0 * _fm_wrap(p) - 1.0;",
        "_fm_sq(p) = ma.tanh(4.0 * sin(2.0 * ma.PI * p));",
        "fb_clamped = max(0.0, min(0.92, feedback + mod_feedback));",
        "mod_scale = max(0.0, min(8.0, mod_index + mod_mod_index * 4.0)) * 0.5;",
        f"op4_raw = (+(op4_ph) : {op4_wave_chain}) ~ ((_ <: _, mem) : + : *(0.5) : *(fb_clamped * 0.45));",
        "op4 = op4_raw * op4_amp;",
    ]

    if algo_id == 1:  # 4 -> 3 -> 2 -> 1
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph + op4 * mod_scale')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph + op3 * mod_scale')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + op2 * mod_scale')} * op1_amp;",
                "carrier_sum = op1;",
            ]
        )
    elif algo_id == 2:  # (4 + 3) -> 2 -> 1
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph + (op4 + op3) * mod_scale')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + op2 * mod_scale')} * op1_amp;",
                "carrier_sum = op1;",
            ]
        )
    elif algo_id == 3:  # (3 -> 2) + 4 -> 1
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph + op3 * mod_scale')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + (op2 + op4) * mod_scale')} * op1_amp;",
                "carrier_sum = op1;",
            ]
        )
    elif algo_id == 4:  # 4 -> (3, 2) -> 1
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph + op4 * mod_scale')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph + op4 * mod_scale')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + (op3 + op2) * mod_scale')} * op1_amp;",
                "carrier_sum = op1;",
            ]
        )
    elif algo_id == 5:  # 4 -> 3, 2 -> 1 (dual pairs)
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph + op4 * mod_scale')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + op2 * mod_scale')} * op1_amp;",
                "carrier_sum = (op1 + op3) * 0.65;",
            ]
        )
    elif algo_id == 6:  # 4 -> (1, 2, 3)
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph + op4 * mod_scale')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph + op4 * mod_scale')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph + op4 * mod_scale')} * op1_amp;",
                "carrier_sum = (op1 + op2 + op3) * 0.5;",
            ]
        )
    elif algo_id == 7:  # 4 -> 3, 2, 1
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph + op4 * mod_scale')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph')} * op1_amp;",
                "carrier_sum = (op1 + op2 + op3) * 0.5;",
            ]
        )
    elif algo_id == 8:  # 4, 3, 2, 1 (additive parallel)
        routing_lines.extend(
            [
                f"op3 = {_fm_op_wave_expr(op3_wf, 'op3_ph')} * op3_amp;",
                f"op2 = {_fm_op_wave_expr(op2_wf, 'op2_ph')} * op2_amp;",
                f"op1 = {_fm_op_wave_expr(op1_wf, 'op1_ph')} * op1_amp;",
                "carrier_sum = (op1 + op2 + op3 + op4) * 0.4;",
            ]
        )
    else:
        raise ParameterValidationError(
            f"Unsupported FM algorithm {algo_id}. Valid: 1..8"
        )

    filter_sliders: list[str] = []
    filter_lines: list[str] = []
    if filter_mode == "off":
        mono_post_filter = "mono_raw"
    else:
        filter_sliders = [
            'cutoff = hslider("cutoff", 16000.0, 40.0, 16000.0, 1.0) : si.smooth(ba.tau2pole(0.005));',
            'resonance = hslider("resonance", 0.15, 0.0, 0.92, 0.001) : si.smooth(ba.tau2pole(0.005));',
        ]
        if filter_mode == "lp12":
            fm_filt_fn = "fi.resonlp(fm_fc, fm_q, 1.0)"
        elif filter_mode == "lp24":
            fm_filt_fn = (
                "fi.resonlp(fm_fc, fm_q24, 1.0) : fi.resonlp(fm_fc, fm_q24, 1.0)"
            )
        elif filter_mode == "hp12":
            fm_filt_fn = "fi.resonhp(fm_fc, fm_q, 1.0)"
        elif filter_mode == "bp12":
            fm_filt_fn = "fi.resonbp(fm_fc, fm_q, 1.0)"
        else:
            raise ParameterValidationError(
                f"Unsupported FMSynth filter_mode '{filter_mode}'. Valid: {VALID_FM_FILTER_MODES}"
            )
        filter_lines = [
            "fm_fc = max(35.0, min(16000.0, cutoff * pow(2.0, max(-6.0, min(6.0, mod_cutoff * 4.0)))));",
            "fm_q = 0.707 + max(0.0, min(0.92, resonance)) * 7.2;",
            "fm_q24 = 0.707 + max(0.0, min(0.92, resonance)) * 3.2;",
            f"mono_filt = mono_raw : {fm_filt_fn};",
        ]
        mono_post_filter = "mono_filt"

    lines = [
        'declare name "fm_synth";',
        'import("stdfaust.lib");',
        "",
        'freq = hslider("freq", 220.0, 20.0, 18000.0, 0.01);',
        'gain = hslider("gain", 0.7, 0.0, 1.0, 0.001);',
        'gate = button("gate");',
        "",
        *op_sliders,
        'feedback = hslider("feedback", 0.0, 0.0, 0.92, 0.001);',
        'mod_index = hslider("mod_index", 1.5, 0.0, 8.0, 0.01);',
        'stereo_spread = hslider("stereo_spread", 0.25, 0.0, 1.0, 0.01);',
        'lfo1_rate = hslider("lfo1_rate", 5.0, 0.05, 30.0, 0.01);',
        'lfo2_rate = hslider("lfo2_rate", 0.7, 0.05, 30.0, 0.01);',
        'master_level = hslider("master_level", 0.5, 0.0, 1.5, 0.001);',
        *filter_sliders,
        *mod_sliders,
        "",
        *op_defs,
        "velocity = gain;",
        "keytrack = max(-1.0, min(1.0, (log(max(20.0, freq) / 261.625565) / log(2.0)) / 4.0));",
        f"lfo1 = {lfo1_expr};",
        f"lfo2 = {lfo2_expr};",
        *mod_exprs,
        "",
        "base_freq = max(20.0, min(16000.0, freq * pow(2.0, max(-4.0, min(4.0, mod_pitch)))));",
        *op_freq_and_amp,
        *routing_lines,
        "",
        "lvl_mod = max(0.0, min(2.0, 1.0 + mod_level));",
        "mono_raw = carrier_sum * master_level * lvl_mod : fi.dcblocker;",
        *filter_lines,
        FAUST_MS_WIDEN_DEF,
        f"process = _ms_widen({mono_post_filter}, stereo_spread * 0.45);",
        _SOFT_LIM_FAUST,
        "effect = _soft_lim, _soft_lim;",
    ]
    dsp = "\n".join(lines) + "\n"
    with _TOPOLOGY_DSP_CACHE_LOCK:
        _TOPOLOGY_DSP_CACHE[topology_key] = dsp
    return dsp


FM_PRESETS: dict[str, dict[str, Any]] = {
    "epiano": {
        "algorithm": 5,
        "op1": FMOperator(
            ratio=1.0,
            level=0.85,
            velocity_sens=0.6,
            attack=0.003,
            decay=0.85,
            sustain=0.25,
            release=0.35,
        ),
        "op2": FMOperator(
            ratio=14.0,
            level=0.35,
            velocity_sens=0.9,
            attack=0.001,
            decay=0.12,
            sustain=0.0,
            release=0.08,
        ),
        "op3": FMOperator(
            ratio=1.0,
            detune_cents=4.0,
            level=0.75,
            velocity_sens=0.55,
            attack=0.004,
            decay=0.75,
            sustain=0.3,
            release=0.35,
        ),
        "op4": FMOperator(
            ratio=1.0,
            level=0.55,
            velocity_sens=0.85,
            attack=0.002,
            decay=0.45,
            sustain=0.12,
            release=0.2,
            feedback=0.18,
        ),
        "mod_index": 1.6,
        "stereo_spread": 0.35,
        "mod_routes": (SynthModRoute("lfo1", "pitch", 0.025, via="cc1"),),
    },
    "fm_bass": {
        "algorithm": 1,
        "op1": FMOperator(
            ratio=1.0,
            level=0.9,
            velocity_sens=0.5,
            attack=0.002,
            decay=0.28,
            sustain=0.65,
            release=0.14,
        ),
        "op2": FMOperator(
            ratio=1.0,
            level=0.75,
            velocity_sens=0.85,
            attack=0.001,
            decay=0.16,
            sustain=0.2,
            release=0.1,
        ),
        "op3": FMOperator(
            ratio=2.0,
            level=0.45,
            velocity_sens=0.8,
            attack=0.001,
            decay=0.12,
            sustain=0.1,
            release=0.08,
        ),
        "op4": FMOperator(
            ratio=1.0,
            level=0.5,
            velocity_sens=0.7,
            attack=0.001,
            decay=0.1,
            sustain=0.15,
            release=0.08,
            feedback=0.45,
        ),
        "mod_index": 2.1,
        "stereo_spread": 0.05,
    },
    "metallic_bell": {
        "algorithm": 3,
        "op1": FMOperator(
            ratio=1.0,
            level=0.85,
            velocity_sens=0.6,
            attack=0.001,
            decay=1.2,
            sustain=0.08,
            release=0.85,
        ),
        "op2": FMOperator(
            ratio=2.756,
            level=0.7,
            velocity_sens=0.85,
            attack=0.001,
            decay=0.65,
            sustain=0.02,
            release=0.4,
        ),
        "op3": FMOperator(
            ratio=5.404,
            level=0.45,
            velocity_sens=0.9,
            attack=0.001,
            decay=0.3,
            sustain=0.0,
            release=0.2,
        ),
        "op4": FMOperator(
            ratio=3.5,
            level=0.6,
            velocity_sens=0.9,
            attack=0.001,
            decay=0.4,
            sustain=0.0,
            release=0.25,
            feedback=0.35,
        ),
        "mod_index": 2.8,
        "stereo_spread": 0.5,
    },
    "fm_brass": {
        "algorithm": 2,
        "op1": FMOperator(
            ratio=1.0,
            level=0.88,
            velocity_sens=0.5,
            attack=0.045,
            decay=0.3,
            sustain=0.8,
            release=0.22,
        ),
        "op2": FMOperator(
            ratio=1.0,
            level=0.72,
            velocity_sens=0.8,
            attack=0.06,
            decay=0.28,
            sustain=0.55,
            release=0.2,
        ),
        "op3": FMOperator(
            ratio=2.0,
            level=0.4,
            velocity_sens=0.7,
            attack=0.05,
            decay=0.25,
            sustain=0.35,
            release=0.18,
        ),
        "op4": FMOperator(
            ratio=1.0,
            level=0.55,
            velocity_sens=0.75,
            attack=0.04,
            decay=0.2,
            sustain=0.4,
            release=0.18,
            feedback=0.5,
        ),
        "mod_index": 1.8,
        "stereo_spread": 0.3,
    },
    "marimba": {
        "algorithm": 5,
        "op1": FMOperator(
            ratio=1.0,
            level=0.9,
            velocity_sens=0.65,
            attack=0.001,
            decay=0.32,
            sustain=0.0,
            release=0.18,
        ),
        "op2": FMOperator(
            ratio=4.0,
            level=0.5,
            velocity_sens=0.9,
            attack=0.001,
            decay=0.05,
            sustain=0.0,
            release=0.05,
        ),
        "op3": FMOperator(
            ratio=2.0,
            level=0.3,
            velocity_sens=0.7,
            attack=0.001,
            decay=0.14,
            sustain=0.0,
            release=0.08,
        ),
        "op4": FMOperator(
            ratio=10.0,
            level=0.35,
            velocity_sens=0.95,
            attack=0.001,
            decay=0.02,
            sustain=0.0,
            release=0.02,
            feedback=0.1,
        ),
        "mod_index": 1.4,
        "stereo_spread": 0.2,
    },
    "glass_pad": {
        "algorithm": 6,
        "op1": FMOperator(
            ratio=1.0,
            level=0.7,
            velocity_sens=0.4,
            attack=0.35,
            decay=0.5,
            sustain=0.8,
            release=0.75,
        ),
        "op2": FMOperator(
            ratio=2.0,
            detune_cents=5.0,
            level=0.55,
            velocity_sens=0.45,
            attack=0.4,
            decay=0.5,
            sustain=0.75,
            release=0.8,
        ),
        "op3": FMOperator(
            ratio=3.0,
            detune_cents=-5.0,
            level=0.4,
            velocity_sens=0.5,
            attack=0.45,
            decay=0.5,
            sustain=0.7,
            release=0.85,
        ),
        "op4": FMOperator(
            ratio=1.5,
            level=0.45,
            velocity_sens=0.6,
            attack=0.3,
            decay=0.6,
            sustain=0.4,
            release=0.6,
            feedback=0.25,
        ),
        "mod_index": 1.3,
        "stereo_spread": 0.65,
        "lfo2_rate": 0.4,
        "mod_routes": (SynthModRoute("lfo2", "op4_level", 0.25),),
    },
}


def _coerce_fm_operator(
    op: FMOperator | Mapping[str, Any] | None, fallback: FMOperator
) -> FMOperator:
    if op is None:
        return fallback
    if isinstance(op, FMOperator):
        wf = str(op.waveform).strip().lower()
        if wf not in VALID_FM_OP_WAVEFORMS:
            raise ParameterValidationError(
                f"Invalid FMOperator waveform '{op.waveform}'. Valid: {VALID_FM_OP_WAVEFORMS}"
            )
        if wf != op.waveform:
            return FMOperator(
                ratio=op.ratio,
                detune_cents=op.detune_cents,
                level=op.level,
                velocity_sens=op.velocity_sens,
                attack=op.attack,
                decay=op.decay,
                sustain=op.sustain,
                release=op.release,
                feedback=op.feedback,
                waveform=wf,
            )
        return op
    if isinstance(op, Mapping):
        base: dict[str, Any] = {
            "ratio": fallback.ratio,
            "detune_cents": fallback.detune_cents,
            "level": fallback.level,
            "velocity_sens": fallback.velocity_sens,
            "attack": fallback.attack,
            "decay": fallback.decay,
            "sustain": fallback.sustain,
            "release": fallback.release,
            "feedback": fallback.feedback,
            "waveform": fallback.waveform,
        }
        for k, v in op.items():
            if k == "waveform":
                wf = str(v).strip().lower()
                if wf not in VALID_FM_OP_WAVEFORMS:
                    raise ParameterValidationError(
                        f"Invalid FMOperator waveform '{v}'. Valid: {VALID_FM_OP_WAVEFORMS}"
                    )
                base[k] = wf
            else:
                base[k] = float(v)
        return FMOperator(**base)
    raise TypeValidationError(f"FM operator must be FMOperator or dict, got {type(op)}")


def _resolve_fm_algorithm(algorithm: int | str) -> int:
    if isinstance(algorithm, int) and not isinstance(algorithm, bool):
        if algorithm not in FM_ALGORITHMS:
            raise ParameterValidationError(
                f"FM algorithm must be 1..8, got {algorithm}"
            )
        return algorithm
    key = str(algorithm).strip().lower()
    if key.isdigit():
        idx = int(key)
        if idx in FM_ALGORITHMS:
            return idx
    if key in _FM_ALGO_NAME_TO_ID:
        return _FM_ALGO_NAME_TO_ID[key]
    raise ParameterValidationError(
        f"Unknown FM algorithm '{algorithm}'. Valid IDs: 1..8 or names: {', '.join(FM_ALGORITHMS.values())}"
    )


class FMSynth(_ParameterizedFaustSynth):
    """Parameterized 4-operator phase-modulation FM Faust synthesizer with 8 algorithms."""

    def __init__(
        self,
        *,
        preset: Annotated[
            str | None,
            Param(
                choices=(
                    "epiano",
                    "fm_bass",
                    "metallic_bell",
                    "fm_brass",
                    "marimba",
                    "glass_pad",
                ),
                description="Optional starter preset name",
            ),
        ] = None,
        algorithm: Annotated[
            int | str,
            Param(
                min=1,
                max=8,
                choices=(1, 2, 3, 4, 5, 6, 7, 8, *tuple(FM_ALGORITHMS.values())),
                description="4-operator FM routing algorithm (1..8 or algorithm name)",
            ),
        ] = _UNSET,
        op1: FMOperator | Mapping[str, Any] | None = _UNSET,
        op2: FMOperator | Mapping[str, Any] | None = _UNSET,
        op3: FMOperator | Mapping[str, Any] | None = _UNSET,
        op4: FMOperator | Mapping[str, Any] | None = _UNSET,
        feedback: Annotated[
            float | None,
            Param(
                min=0.0,
                max=0.92,
                step=0.001,
                unit="ratio",
                description="Operator 4 self-feedback amount",
            ),
        ] = _UNSET,
        mod_index: Annotated[
            float,
            Param(
                min=0.0,
                max=8.0,
                step=0.01,
                unit="index",
                description="Global FM phase-modulation depth",
            ),
        ] = _UNSET,
        stereo_spread: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Output stereo widening amount",
            ),
        ] = _UNSET,
        lfo1_rate: Annotated[
            float,
            Param(min=0.05, max=30.0, step=0.01, unit="Hz", description="LFO 1 rate"),
        ] = _UNSET,
        lfo1_waveform: Annotated[
            str, Param(choices=VALID_LFO_WAVEFORMS, description="LFO 1 waveform")
        ] = _UNSET,
        lfo2_rate: Annotated[
            float,
            Param(min=0.05, max=30.0, step=0.01, unit="Hz", description="LFO 2 rate"),
        ] = _UNSET,
        lfo2_waveform: Annotated[
            str, Param(choices=VALID_LFO_WAVEFORMS, description="LFO 2 waveform")
        ] = _UNSET,
        master_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.001,
                unit="linear",
                description="Master output gain",
            ),
        ] = _UNSET,
        filter_mode: Annotated[
            str,
            Param(
                choices=VALID_FM_FILTER_MODES,
                description="Optional post-FM multimode filter (off, lp12, lp24, hp12, bp12)",
            ),
        ] = _UNSET,
        cutoff: Annotated[
            float,
            Param(
                min=40.0,
                max=16000.0,
                step=1.0,
                unit="Hz",
                description="Optional post-FM filter cutoff frequency",
            ),
        ] = _UNSET,
        resonance: Annotated[
            float,
            Param(
                min=0.0,
                max=0.92,
                step=0.001,
                unit="ratio",
                description="Optional post-FM filter resonance",
            ),
        ] = _UNSET,
        mod_routes: Sequence[SynthModRoute | Mapping[str, Any]] | None = _UNSET,
        num_voices: Annotated[
            int,
            Param(
                min=1,
                max=64,
                step=1,
                unit="voices",
                description="Polyphonic voice count",
            ),
        ] = 12,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=4,
                choices=(1, 2, 4),
                unit="factor",
                description="Oversampling factor",
            ),
        ] = 4,
        voice_mode: Annotated[
            str,
            Param(
                choices=VALID_VOICE_MODES,
                description="Voice allocation mode (poly, mono, legato, retrigger)",
            ),
        ] = "poly",
        glide_ms: Annotated[
            float,
            Param(
                min=0.0,
                max=5000.0,
                step=1.0,
                unit="ms",
                description="Portamento glide time in milliseconds",
            ),
        ] = 0.0,
    ) -> None:
        base_ops = (
            FMOperator(
                ratio=1.0,
                level=0.85,
                velocity_sens=0.5,
                attack=0.005,
                decay=0.35,
                sustain=0.65,
                release=0.25,
            ),
            FMOperator(
                ratio=2.0,
                level=0.6,
                velocity_sens=0.75,
                attack=0.003,
                decay=0.25,
                sustain=0.35,
                release=0.2,
            ),
            FMOperator(
                ratio=3.0,
                level=0.4,
                velocity_sens=0.7,
                attack=0.003,
                decay=0.2,
                sustain=0.25,
                release=0.18,
            ),
            FMOperator(
                ratio=1.0,
                level=0.35,
                velocity_sens=0.7,
                attack=0.003,
                decay=0.18,
                sustain=0.2,
                release=0.18,
                feedback=0.15,
            ),
        )
        preset_cfg: dict[str, Any] = {}
        if preset is not None:
            if preset not in FM_PRESETS:
                valid = ", ".join(sorted(FM_PRESETS))
                raise ParameterValidationError(
                    f"Unknown FMSynth preset '{preset}'. Available: {valid}"
                )
            preset_cfg = dict(FM_PRESETS[preset])

        eff_algo = _resolve_fm_algorithm(
            algorithm if algorithm is not _UNSET else preset_cfg.get("algorithm", 1)
        )
        eff_op1 = _coerce_fm_operator(
            op1 if op1 is not _UNSET else preset_cfg.get("op1"), base_ops[0]
        )
        eff_op2 = _coerce_fm_operator(
            op2 if op2 is not _UNSET else preset_cfg.get("op2"), base_ops[1]
        )
        eff_op3 = _coerce_fm_operator(
            op3 if op3 is not _UNSET else preset_cfg.get("op3"), base_ops[2]
        )
        eff_op4 = _coerce_fm_operator(
            op4 if op4 is not _UNSET else preset_cfg.get("op4"), base_ops[3]
        )

        eff_fb = (
            float(feedback)
            if (feedback is not _UNSET and feedback is not None)
            else float(preset_cfg.get("feedback", eff_op4.feedback))
        )
        eff_mod_idx = float(
            mod_index if mod_index is not _UNSET else preset_cfg.get("mod_index", 1.5)
        )
        eff_spread = float(
            stereo_spread
            if stereo_spread is not _UNSET
            else preset_cfg.get("stereo_spread", 0.25)
        )
        eff_lfo1_rate = float(
            lfo1_rate if lfo1_rate is not _UNSET else preset_cfg.get("lfo1_rate", 5.0)
        )
        eff_lfo2_rate = float(
            lfo2_rate if lfo2_rate is not _UNSET else preset_cfg.get("lfo2_rate", 0.7)
        )
        eff_lfo1_wf = (
            str(
                lfo1_waveform
                if lfo1_waveform is not _UNSET
                else preset_cfg.get("lfo1_waveform", "sine")
            )
            .strip()
            .lower()
        )
        eff_lfo2_wf = (
            str(
                lfo2_waveform
                if lfo2_waveform is not _UNSET
                else preset_cfg.get("lfo2_waveform", "tri")
            )
            .strip()
            .lower()
        )
        eff_master = float(
            master_level
            if master_level is not _UNSET
            else preset_cfg.get("master_level", 0.5)
        )
        eff_filter_mode = (
            str(
                filter_mode
                if filter_mode is not _UNSET
                else preset_cfg.get("filter_mode", "off")
            )
            .strip()
            .lower()
        )
        if eff_filter_mode not in VALID_FM_FILTER_MODES:
            raise ParameterValidationError(
                f"Invalid FMSynth filter_mode '{eff_filter_mode}'. Valid: {VALID_FM_FILTER_MODES}"
            )
        eff_cutoff = float(
            cutoff if cutoff is not _UNSET else preset_cfg.get("cutoff", 16000.0)
        )
        eff_resonance = float(
            resonance if resonance is not _UNSET else preset_cfg.get("resonance", 0.15)
        )
        eff_routes_raw = (
            mod_routes if mod_routes is not _UNSET else preset_cfg.get("mod_routes")
        )

        for wf in (eff_lfo1_wf, eff_lfo2_wf):
            if wf not in VALID_LFO_WAVEFORMS:
                raise ParameterValidationError(
                    f"Invalid LFO waveform '{wf}'. Valid: {VALID_LFO_WAVEFORMS}"
                )

        routes = _normalize_mod_routes(
            eff_routes_raw,
            valid_sources=_FM_SOURCES,
            target_aliases=_FM_TARGETS,
            engine_name="FMSynth",
        )
        route_topology = tuple((r.source, r.target, r.via) for r in routes)

        self.algorithm: int = eff_algo
        self.algorithm_name: str = FM_ALGORITHMS[eff_algo]
        self.filter_mode: str = eff_filter_mode
        self.operators: tuple[FMOperator, FMOperator, FMOperator, FMOperator] = (
            eff_op1,
            eff_op2,
            eff_op3,
            eff_op4,
        )
        self.mod_routes: tuple[SynthModRoute, ...] = routes
        op_waveforms = tuple(op.waveform for op in self.operators)
        self.topology_key = (
            "fm",
            eff_algo,
            eff_lfo1_wf,
            eff_lfo2_wf,
            op_waveforms,
            eff_filter_mode,
            route_topology,
        )
        dsp_code = _build_fm_dsp(self.topology_key)

        slider_params: dict[str, float] = {
            "feedback": float(eff_fb),
            "mod_index": float(eff_mod_idx),
            "stereo_spread": float(eff_spread),
            "lfo1_rate": float(eff_lfo1_rate),
            "lfo2_rate": float(eff_lfo2_rate),
            "master_level": float(eff_master),
        }
        if eff_filter_mode != "off":
            slider_params["cutoff"] = float(eff_cutoff)
            slider_params["resonance"] = float(eff_resonance)
        for idx, op in enumerate(self.operators, start=1):
            slider_params[f"op{idx}_ratio"] = float(op.ratio)
            slider_params[f"op{idx}_detune"] = float(op.detune_cents)
            slider_params[f"op{idx}_level"] = float(op.level)
            slider_params[f"op{idx}_vel_sens"] = float(op.velocity_sens)
            slider_params[f"op{idx}_attack"] = float(op.attack)
            slider_params[f"op{idx}_decay"] = float(op.decay)
            slider_params[f"op{idx}_sustain"] = float(op.sustain)
            slider_params[f"op{idx}_release"] = float(op.release)
        for idx, route in enumerate(routes):
            slider_params[f"mod_{idx}_amt"] = float(route.amount)

        super().__init__(
            preset=preset or "fm_synth",
            dsp_code=dsp_code,
            params=slider_params,
            num_voices=num_voices,
            oversample=oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
        )

    def inspect(self) -> dict[str, Any]:
        """Return read-only FM algorithm, operator topology, and modulation routes."""
        (
            _kind,
            _algo,
            lfo1_wf,
            lfo2_wf,
            _op_waveforms,
            filter_mode,
            _route_topology,
        ) = self.topology_key
        return {
            "algorithm": int(self.algorithm),
            "algorithm_name": str(self.algorithm_name),
            "filter_mode": str(filter_mode),
            "lfo1_waveform": str(lfo1_wf),
            "lfo2_waveform": str(lfo2_wf),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "operators": [
                {
                    "index": idx,
                    "waveform": str(op.waveform),
                    "ratio": float(op.ratio),
                    "detune_cents": float(op.detune_cents),
                    "level": float(op.level),
                    "velocity_sens": float(op.velocity_sens),
                    "attack": float(op.attack),
                    "decay": float(op.decay),
                    "sustain": float(op.sustain),
                    "release": float(op.release),
                    "feedback": float(op.feedback),
                }
                for idx, op in enumerate(self.operators, start=1)
            ],
            "mod_routes": self._serialize_mod_routes(self.mod_routes),
        }

    @classmethod
    def default_parameter_specs(
        cls, preset: str | None = None
    ) -> dict[str, ParameterSpec]:
        """Return static parameter specs for ``FMSynth`` without Faust JIT compilation."""
        default_key = (
            "fm",
            1,
            "sine",
            "tri",
            ("sine", "sine", "sine", "sine"),
            "off",
            (),
        )
        return _specs_from_faust_dsp(_build_fm_dsp(default_key))

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this FMSynth declaratively without raw Faust ``dsp_code``."""
        from vibewhl.core.presets import Preset

        (
            _kind,
            algo,
            lfo1_wf,
            lfo2_wf,
            _op_waveforms,
            filter_mode,
            _route_topology,
        ) = self.topology_key
        params: dict[str, Any] = {
            "algorithm": int(algo),
            "feedback": float(self.params.get("feedback", self.operators[3].feedback)),
            "mod_index": float(self.params.get("mod_index", 1.5)),
            "stereo_spread": float(self.params.get("stereo_spread", 0.25)),
            "lfo1_rate": float(self.params.get("lfo1_rate", 5.0)),
            "lfo1_waveform": lfo1_wf,
            "lfo2_rate": float(self.params.get("lfo2_rate", 0.7)),
            "lfo2_waveform": lfo2_wf,
            "master_level": float(self.params.get("master_level", 0.5)),
            "filter_mode": str(filter_mode),
            "mod_routes": _serialize_mod_routes(self.mod_routes, self.params),
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }
        if filter_mode != "off":
            params["cutoff"] = float(self.params.get("cutoff", 16000.0))
            params["resonance"] = float(self.params.get("resonance", 0.15))
        for idx, op in enumerate(self.operators, start=1):
            params[f"op{idx}"] = {
                "waveform": str(op.waveform),
                "ratio": float(self.params.get(f"op{idx}_ratio", op.ratio)),
                "detune_cents": float(
                    self.params.get(f"op{idx}_detune", op.detune_cents)
                ),
                "level": float(self.params.get(f"op{idx}_level", op.level)),
                "velocity_sens": float(
                    self.params.get(f"op{idx}_vel_sens", op.velocity_sens)
                ),
                "attack": float(self.params.get(f"op{idx}_attack", op.attack)),
                "decay": float(self.params.get(f"op{idx}_decay", op.decay)),
                "sustain": float(self.params.get(f"op{idx}_sustain", op.sustain)),
                "release": float(self.params.get(f"op{idx}_release", op.release)),
                "feedback": float(op.feedback),
            }

        return Preset(
            name=name or self.preset,
            kind="fm_synth",
            tags=list(tags or []),
            instrument=self.preset if self.preset in FM_PRESETS else None,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: str | Preset, **overrides: Any) -> FMSynth:
        """Instantiate an `FMSynth` from a starter preset name or a ``Preset`` object."""
        if isinstance(preset, str):
            if preset not in FM_PRESETS:
                valid = ", ".join(sorted(FM_PRESETS))
                raise ParameterValidationError(
                    f"Unknown FMSynth preset '{preset}'. Available: {valid}"
                )
            kwargs = {**FM_PRESETS[preset], **overrides}
            return cls(**kwargs)

        from vibewhl.core.presets import Preset

        if isinstance(preset, Preset):
            if preset.kind != "fm_synth":
                raise ParameterValidationError(
                    f"FMSynth.from_preset() requires kind='fm_synth', got '{preset.kind}'."
                )
            raw = dict(preset.params)
            if "dsp_code" in raw:
                raise ParameterValidationError(
                    f"FMSynth preset '{preset.name}' must not contain raw Faust 'dsp_code'."
                )
            if preset.instrument in FM_PRESETS and "preset" not in raw:
                raw["preset"] = preset.instrument
            raw.update(overrides)
            return cls(**raw)

        raise TypeValidationError(
            f"FMSynth.from_preset() expects a preset name str or Preset, got {type(preset).__name__}"
        )


# ===========================================================================
# 3. DrawbarOrgan (9-Drawbar Tonewheel Organ + Percussion + Rotary Speaker)
# ===========================================================================


def _build_organ_dsp(topology_key: tuple[Any, ...]) -> str:
    with _TOPOLOGY_DSP_CACHE_LOCK:
        cached = _TOPOLOGY_DSP_CACHE.get(topology_key)
        if cached is not None:
            return cached

    (_kind, perc_harmonic, vibrato_mode) = topology_key
    perc_mult = 2.0 if int(perc_harmonic) == 2 else 3.0

    drawbar_sliders = [
        f'{name} = hslider("{name}", 0.0, 0.0, 8.0, 0.1) : si.smooth(ba.tau2pole(0.005));'
        for name in DRAWBAR_NAMES
    ]
    drawbar_terms = [
        f"_tw({ratio}, {name})"
        for name, ratio in zip(DRAWBAR_NAMES, DRAWBAR_RATIOS, strict=True)
    ]

    if vibrato_mode == "off":
        vib_line = "vib_sig = raw_voice;"
    elif vibrato_mode == "vibrato":
        vib_line = "vib_sig = raw_voice : de.fdelay(1024, vib_delay);"
    elif vibrato_mode == "chorus":
        vib_line = "vib_sig = raw_voice * 0.55 + (raw_voice : de.fdelay(1024, vib_delay)) * 0.55;"
    else:
        raise ParameterValidationError(
            f"Unsupported vibrato_mode '{vibrato_mode}'. Valid: {VALID_VIBRATO_MODES}"
        )

    lines = [
        'declare name "drawbar_organ";',
        'import("stdfaust.lib");',
        "",
        'freq = hslider("freq", 220.0, 20.0, 12000.0, 0.01);',
        'gain = hslider("gain", 0.8, 0.0, 1.0, 0.001);',
        'gate = button("gate");',
        "",
        *drawbar_sliders,
        'key_click = hslider("key_click", 0.25, 0.0, 1.0, 0.01) : si.smooth(ba.tau2pole(0.005));',
        'percussion_level = hslider("percussion_level", 0.35, 0.0, 1.0, 0.01) : si.smooth(ba.tau2pole(0.005));',
        'percussion_decay = hslider("percussion_decay", 0.18, 0.03, 0.8, 0.005) : si.smooth(ba.tau2pole(0.005));',
        'vibrato_depth = hslider("vibrato_depth", 0.35, 0.0, 1.0, 0.01) : si.smooth(ba.tau2pole(0.005));',
        'vibrato_rate = hslider("vibrato_rate", 6.8, 1.0, 10.0, 0.05) : si.smooth(ba.tau2pole(0.005));',
        'attack = hslider("attack", 0.004, 0.001, 0.5, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'release = hslider("release", 0.035, 0.005, 1.5, 0.001) : si.smooth(ba.tau2pole(0.005));',
        'master_level = hslider("master_level", 0.55, 0.0, 1.5, 0.01) : si.smooth(ba.tau2pole(0.005));',
        "",
        "_tw(mult, lvl) = select2((freq * mult) < (0.45 * ma.SR), 0.0, os.osc(min(0.45 * ma.SR, max(20.0, freq * mult)))) * (lvl / 8.0);",
        f"tonewheels = ({' + '.join(drawbar_terms)}) * 0.26;",
        "amp_env = en.adsr(attack, 0.01, 1.0, release, gate);",
        "click_env = en.ar(0.0005, 0.005, gate);",
        "click_sig = (no.noise : fi.resonbp(2600.0, 1.4, 1.0)) * click_env * key_click * 0.35;",
        "perc_env = en.ar(0.001, percussion_decay, gate);",
        f"perc_sig = _tw({perc_mult}, 8.0) * perc_env * percussion_level * 0.42;",
        "vel_scale = 0.5 + 0.5 * gain;",
        "raw_voice = (tonewheels * amp_env + click_sig + perc_sig) * vel_scale * master_level;",
        "vib_delay = max(1.0, (0.001 + os.osc(vibrato_rate) * vibrato_depth * 0.0006666667) * ma.SR);",
        vib_line,
        "process = vib_sig, vib_sig;",
        "",
        _SOFT_LIM_FAUST,
        "_rotary_fx(l, r) = _soft_lim(out_l), _soft_lim(out_r) with {",
        '    rotary_speed = hslider("rotary_speed", 0.85, 0.3, 8.5, 0.01) : si.smooth(ba.tau2pole(0.005));',
        '    rotary_depth = hslider("rotary_depth", 0.45, 0.0, 1.0, 0.01) : si.smooth(ba.tau2pole(0.005));',
        '    drive = hslider("drive", 1.25, 1.0, 4.0, 0.01) : si.smooth(ba.tau2pole(0.005));',
        "    mono = (l + r) * 0.5;",
        "    driven = ma.tanh(mono * drive) / max(0.001, ma.tanh(drive));",
        "    drum = driven : fi.crossover2LR4(800.0) : (_, !);",
        "    horn = driven : fi.crossover2LR4(800.0) : (!, _);",
        "    base_d = max(1.0, 0.0007 * ma.SR);",
        "    excursion = 0.00008 * ma.SR * rotary_depth;",
        "    h_lfo_l = os.osc(rotary_speed);",
        "    h_lfo_r = os.oscp(rotary_speed, ma.PI * 0.5);",
        "    d_lfo_l = os.osc(rotary_speed * 0.82);",
        "    d_lfo_r = os.oscp(rotary_speed * 0.82, ma.PI * 0.5);",
        "    h_dl = max(1.0, base_d + h_lfo_l * excursion);",
        "    h_dr = max(1.0, base_d + h_lfo_r * excursion);",
        "    horn_l = (horn : de.fdelay(1024, h_dl)) * (1.0 + 0.25 * rotary_depth * h_lfo_l);",
        "    horn_r = (horn : de.fdelay(1024, h_dr)) * (1.0 + 0.25 * rotary_depth * h_lfo_r);",
        "    drum_d = drum : de.fdelay(1024, base_d);",
        "    drum_l = drum_d * (1.0 + 0.18 * rotary_depth * d_lfo_l);",
        "    drum_r = drum_d * (1.0 + 0.18 * rotary_depth * d_lfo_r);",
        "    out_l = horn_l + drum_l;",
        "    out_r = horn_r + drum_r;",
        "};",
        "effect = _rotary_fx;",
    ]
    dsp = "\n".join(lines) + "\n"
    with _TOPOLOGY_DSP_CACHE_LOCK:
        _TOPOLOGY_DSP_CACHE[topology_key] = dsp
    return dsp


ORGAN_PRESETS: dict[str, dict[str, Any]] = {
    "jazz_888": {
        "drawbars": (8.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "key_click": 0.25,
        "percussion_harmonic": 3,
        "percussion_level": 0.45,
        "percussion_decay": 0.16,
        "vibrato_mode": "chorus",
        "vibrato_depth": 0.35,
        "rotary_speed": 0.85,
        "rotary_depth": 0.45,
        "drive": 1.25,
    },
    "gospel_full": {
        "drawbars": (8.0, 8.0, 8.0, 8.0, 6.0, 6.0, 4.0, 6.0, 8.0),
        "key_click": 0.35,
        "percussion_harmonic": 2,
        "percussion_level": 0.3,
        "percussion_decay": 0.22,
        "vibrato_mode": "chorus",
        "vibrato_depth": 0.5,
        "rotary_speed": 6.2,
        "rotary_depth": 0.65,
        "drive": 1.75,
    },
    "rock_overdrive": {
        "drawbars": (8.0, 8.0, 8.0, 8.0, 4.0, 6.0, 0.0, 0.0, 4.0),
        "key_click": 0.45,
        "percussion_harmonic": 3,
        "percussion_level": 0.2,
        "percussion_decay": 0.12,
        "vibrato_mode": "chorus",
        "vibrato_depth": 0.3,
        "rotary_speed": 5.8,
        "rotary_depth": 0.55,
        "drive": 3.2,
    },
    "percussive_b3": {
        "drawbars": (8.0, 0.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "key_click": 0.4,
        "percussion_harmonic": 2,
        "percussion_level": 0.75,
        "percussion_decay": 0.15,
        "vibrato_mode": "vibrato",
        "vibrato_depth": 0.25,
        "rotary_speed": 1.0,
        "rotary_depth": 0.35,
        "drive": 1.3,
    },
    "ballad_soft": {
        "drawbars": (0.0, 0.0, 8.0, 4.0, 0.0, 2.0, 0.0, 0.0, 0.0),
        "key_click": 0.08,
        "percussion_harmonic": 2,
        "percussion_level": 0.0,
        "vibrato_mode": "chorus",
        "vibrato_depth": 0.4,
        "rotary_speed": 0.75,
        "rotary_depth": 0.4,
        "drive": 1.05,
        "attack": 0.012,
        "release": 0.08,
    },
}

_ORGAN_DEFAULTS: dict[str, Any] = {
    "drawbars": (8.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "key_click": 0.25,
    "percussion_harmonic": 2,
    "percussion_level": 0.35,
    "percussion_decay": 0.18,
    "vibrato_mode": "chorus",
    "vibrato_depth": 0.35,
    "vibrato_rate": 6.8,
    "rotary_speed": 0.85,
    "rotary_depth": 0.45,
    "drive": 1.25,
    "attack": 0.004,
    "release": 0.035,
    "master_level": 0.55,
}


def _resolve_percussion_harmonic(val: int | str) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val in (2, 3):
        return val
    s = str(val).strip().lower()
    if s in ("2", "2nd"):
        return 2
    if s in ("3", "3rd"):
        return 3
    raise ParameterValidationError(
        f"percussion_harmonic must be 2/'2nd' or 3/'3rd', got {val!r}"
    )


class DrawbarOrgan(_ParameterizedFaustSynth):
    """Parameterized 9-drawbar tonewheel organ with key click, percussion, vibrato/chorus, and rotary speaker."""

    def __init__(
        self,
        *,
        preset: Annotated[
            str | None,
            Param(
                choices=(
                    "jazz_888",
                    "gospel_full",
                    "rock_overdrive",
                    "percussive_b3",
                    "ballad_soft",
                ),
                description="Optional starter preset name",
            ),
        ] = None,
        drawbars: Annotated[
            Sequence[float],
            Param(
                min=0.0,
                max=8.0,
                step=0.1,
                unit="drawbar",
                description="9 drawbar registration levels in 0.0..8.0 (16' through 1')",
            ),
        ] = _UNSET,
        key_click: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Key-contact click transient level",
            ),
        ] = _UNSET,
        percussion_harmonic: Annotated[
            int | str,
            Param(
                min=2,
                max=3,
                choices=(2, 3, "2nd", "3rd"),
                description="Percussion harmonic (2/'2nd' or 3/'3rd')",
            ),
        ] = _UNSET,
        percussion_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Harmonic percussion level",
            ),
        ] = _UNSET,
        percussion_decay: Annotated[
            float,
            Param(
                min=0.03,
                max=0.8,
                step=0.005,
                unit="s",
                description="Harmonic percussion decay time",
            ),
        ] = _UNSET,
        vibrato_mode: Annotated[
            str,
            Param(
                choices=VALID_VIBRATO_MODES, description="Scanner vibrato/chorus mode"
            ),
        ] = _UNSET,
        vibrato_depth: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Scanner vibrato/chorus depth",
            ),
        ] = _UNSET,
        vibrato_rate: Annotated[
            float,
            Param(
                min=1.0,
                max=10.0,
                step=0.05,
                unit="Hz",
                description="Scanner vibrato/chorus rate",
            ),
        ] = _UNSET,
        rotary_speed: Annotated[
            float,
            Param(
                min=0.3,
                max=8.5,
                step=0.01,
                unit="Hz",
                description="Rotary speaker rotor speed",
            ),
        ] = _UNSET,
        rotary_depth: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                step=0.01,
                unit="ratio",
                description="Rotary speaker modulation depth",
            ),
        ] = _UNSET,
        drive: Annotated[
            float,
            Param(
                min=1.0,
                max=4.0,
                step=0.01,
                unit="linear",
                description="Tube preamp overdrive amount",
            ),
        ] = _UNSET,
        attack: Annotated[
            float,
            Param(
                min=0.001, max=0.5, step=0.001, unit="s", description="Note attack time"
            ),
        ] = _UNSET,
        release: Annotated[
            float,
            Param(
                min=0.005,
                max=1.5,
                step=0.001,
                unit="s",
                description="Note release time",
            ),
        ] = _UNSET,
        master_level: Annotated[
            float,
            Param(
                min=0.0,
                max=1.5,
                step=0.01,
                unit="linear",
                description="Master output gain",
            ),
        ] = _UNSET,
        num_voices: Annotated[
            int,
            Param(
                min=1,
                max=64,
                step=1,
                unit="voices",
                description="Polyphonic voice count",
            ),
        ] = 12,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=4,
                choices=(1, 2, 4),
                unit="factor",
                description="Oversampling factor",
            ),
        ] = 1,
        voice_mode: Annotated[
            str,
            Param(
                choices=VALID_VOICE_MODES,
                description="Voice allocation mode (poly, mono, legato, retrigger)",
            ),
        ] = "poly",
        glide_ms: Annotated[
            float,
            Param(
                min=0.0,
                max=5000.0,
                step=1.0,
                unit="ms",
                description="Portamento glide time in milliseconds",
            ),
        ] = 0.0,
    ) -> None:
        raw_cfg: dict[str, Any] = {
            "drawbars": tuple(float(x) for x in drawbars)
            if drawbars is not _UNSET
            else _UNSET,
            "key_click": key_click,
            "percussion_harmonic": percussion_harmonic,
            "percussion_level": percussion_level,
            "percussion_decay": percussion_decay,
            "vibrato_mode": vibrato_mode,
            "vibrato_depth": vibrato_depth,
            "vibrato_rate": vibrato_rate,
            "rotary_speed": rotary_speed,
            "rotary_depth": rotary_depth,
            "drive": drive,
            "attack": attack,
            "release": release,
            "master_level": master_level,
        }
        cfg: dict[str, Any] = dict(_ORGAN_DEFAULTS)
        if preset is not None:
            if preset not in ORGAN_PRESETS:
                valid = ", ".join(sorted(ORGAN_PRESETS))
                raise ParameterValidationError(
                    f"Unknown DrawbarOrgan preset '{preset}'. Available: {valid}"
                )
            cfg.update(ORGAN_PRESETS[preset])
        for k, v in raw_cfg.items():
            if v is not _UNSET:
                cfg[k] = v

        bars = tuple(float(x) for x in cfg["drawbars"])
        if len(bars) != 9:
            raise ParameterValidationError(
                f"drawbars must have exactly 9 levels (16' through 1'), got {len(bars)}"
            )

        perc_h = _resolve_percussion_harmonic(cfg["percussion_harmonic"])
        vib_mode = str(cfg["vibrato_mode"]).strip().lower()
        if vib_mode not in VALID_VIBRATO_MODES:
            raise ParameterValidationError(
                f"Invalid vibrato_mode '{vib_mode}'. Valid: {VALID_VIBRATO_MODES}"
            )

        self.drawbars: tuple[float, ...] = bars
        self.percussion_harmonic: int = perc_h
        self.vibrato_mode: str = vib_mode
        self.topology_key = ("drawbar_organ", perc_h, vib_mode)
        dsp_code = _build_organ_dsp(self.topology_key)

        slider_params: dict[str, float] = {
            name: float(level) for name, level in zip(DRAWBAR_NAMES, bars, strict=True)
        }
        slider_params.update(
            {
                "key_click": float(cfg["key_click"]),
                "percussion_level": float(cfg["percussion_level"]),
                "percussion_decay": float(cfg["percussion_decay"]),
                "vibrato_depth": float(cfg["vibrato_depth"]),
                "vibrato_rate": float(cfg["vibrato_rate"]),
                "rotary_speed": float(cfg["rotary_speed"]),
                "rotary_depth": float(cfg["rotary_depth"]),
                "drive": float(cfg["drive"]),
                "attack": float(cfg["attack"]),
                "release": float(cfg["release"]),
                "master_level": float(cfg["master_level"]),
            }
        )

        super().__init__(
            preset=preset or "drawbar_organ",
            dsp_code=dsp_code,
            params=slider_params,
            num_voices=num_voices,
            oversample=oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
        )

    def inspect(self) -> dict[str, Any]:
        """Return read-only tonewheel drawbars, percussion harmonic, and vibrato mode."""
        return {
            "drawbars": [float(x) for x in self.drawbars],
            "percussion_harmonic": int(self.percussion_harmonic),
            "vibrato_mode": str(self.vibrato_mode),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }

    @classmethod
    def default_parameter_specs(
        cls, preset: str | None = None
    ) -> dict[str, ParameterSpec]:
        """Return static parameter specs for ``DrawbarOrgan`` without Faust JIT compilation."""
        default_key = (
            "drawbar_organ",
            _ORGAN_DEFAULTS["percussion_harmonic"],
            _ORGAN_DEFAULTS["vibrato_mode"],
        )
        return _specs_from_faust_dsp(_build_organ_dsp(default_key))

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        """Serialize this DrawbarOrgan declaratively without raw Faust ``dsp_code``."""
        from vibewhl.core.presets import Preset

        drawbars = [
            float(self.params.get(db_name, level))
            for db_name, level in zip(DRAWBAR_NAMES, self.drawbars, strict=True)
        ]
        params: dict[str, Any] = {
            "drawbars": drawbars,
            "key_click": float(
                self.params.get("key_click", _ORGAN_DEFAULTS["key_click"])
            ),
            "percussion_harmonic": int(self.percussion_harmonic),
            "percussion_level": float(
                self.params.get("percussion_level", _ORGAN_DEFAULTS["percussion_level"])
            ),
            "percussion_decay": float(
                self.params.get("percussion_decay", _ORGAN_DEFAULTS["percussion_decay"])
            ),
            "vibrato_mode": self.vibrato_mode,
            "vibrato_depth": float(
                self.params.get("vibrato_depth", _ORGAN_DEFAULTS["vibrato_depth"])
            ),
            "vibrato_rate": float(
                self.params.get("vibrato_rate", _ORGAN_DEFAULTS["vibrato_rate"])
            ),
            "rotary_speed": float(
                self.params.get("rotary_speed", _ORGAN_DEFAULTS["rotary_speed"])
            ),
            "rotary_depth": float(
                self.params.get("rotary_depth", _ORGAN_DEFAULTS["rotary_depth"])
            ),
            "drive": float(self.params.get("drive", _ORGAN_DEFAULTS["drive"])),
            "attack": float(self.params.get("attack", _ORGAN_DEFAULTS["attack"])),
            "release": float(self.params.get("release", _ORGAN_DEFAULTS["release"])),
            "master_level": float(
                self.params.get("master_level", _ORGAN_DEFAULTS["master_level"])
            ),
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
        }

        return Preset(
            name=name or self.preset,
            kind="drawbar_organ",
            tags=list(tags or []),
            instrument=self.preset if self.preset in ORGAN_PRESETS else None,
            params=params,
        )

    @classmethod
    def from_preset(cls, preset: str | Preset, **overrides: Any) -> DrawbarOrgan:
        """Instantiate a `DrawbarOrgan` from a starter preset name or a ``Preset`` object."""
        if isinstance(preset, str):
            if preset not in ORGAN_PRESETS:
                valid = ", ".join(sorted(ORGAN_PRESETS))
                raise ParameterValidationError(
                    f"Unknown DrawbarOrgan preset '{preset}'. Available: {valid}"
                )
            kwargs = {**ORGAN_PRESETS[preset], **overrides}
            return cls(**kwargs)

        from vibewhl.core.presets import Preset

        if isinstance(preset, Preset):
            if preset.kind != "drawbar_organ":
                raise ParameterValidationError(
                    f"DrawbarOrgan.from_preset() requires kind='drawbar_organ', got '{preset.kind}'."
                )
            raw = dict(preset.params)
            if "dsp_code" in raw:
                raise ParameterValidationError(
                    f"DrawbarOrgan preset '{preset.name}' must not contain raw Faust 'dsp_code'."
                )
            if preset.instrument in ORGAN_PRESETS and "preset" not in raw:
                raw["preset"] = preset.instrument
            raw.update(overrides)
            return cls(**raw)

        raise TypeValidationError(
            f"DrawbarOrgan.from_preset() expects a preset name str or Preset, got {type(preset).__name__}"
        )


__all__ = [
    "DRAWBAR_NAMES",
    "DRAWBAR_RATIOS",
    "FM_ALGORITHMS",
    "FM_PRESETS",
    "ORGAN_PRESETS",
    "SUBTRACTIVE_PRESETS",
    "VALID_FILTER_MODES",
    "VALID_FM_FILTER_MODES",
    "VALID_FM_OP_WAVEFORMS",
    "VALID_LFO_WAVEFORMS",
    "VALID_NOISE_TYPES",
    "VALID_OSC_WAVEFORMS",
    "VALID_VIBRATO_MODES",
    "DrawbarOrgan",
    "FMOperator",
    "FMSynth",
    "SubtractiveSynth",
    "SynthModRoute",
]
