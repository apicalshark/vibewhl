"""Dedicated Electric & Acoustic Piano Faust JIT engine (``ElectricPianoEngine``).

Supports four physically-inspired keyboard models (``tine``, ``reed``,
``clavinet``, ``acoustic_piano``) with automatable mechanical controls
(``tine_bell``, ``bark``, ``key_click``, ``damper_noise``, ``tremolo_rate``,
``tremolo_depth``, ``brightness``, ``decay``, ``stereo_width``) using
``stdfaust.lib`` single-precision float32 DSP.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.instruments._faust_stereo import FAUST_TRUE_STEREO_WIDTH_DEF
from vibewhl.instruments.parameterized_synths import (
    _SOFT_LIM_FAUST,
    _TOPOLOGY_DSP_CACHE,
    _TOPOLOGY_DSP_CACHE_LOCK,
    _UNSET,
    _ParameterizedFaustSynth,
    _specs_from_faust_dsp,
)
from vibewhl.instruments.protocol import ParameterSpec

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

ElectricPianoModel = Literal["tine", "reed", "clavinet", "acoustic_piano"]
VALID_ELECTRIC_PIANO_MODELS: tuple[ElectricPianoModel, ...] = (
    "tine",
    "reed",
    "clavinet",
    "acoustic_piano",
)

ELECTRIC_PIANO_PRESETS: dict[str, dict[str, Any]] = {
    "rhodes_mk1": {
        "model": "tine",
        "tine_bell": 0.42,
        "bark": 0.35,
        "key_click": 0.18,
        "damper_noise": 0.12,
        "tremolo_rate": 4.2,
        "tremolo_depth": 0.25,
        "brightness": 0.58,
        "decay": 2.4,
        "stereo_width": 0.55,
    },
    "wurlitzer_200a": {
        "model": "reed",
        "tine_bell": 0.28,
        "bark": 0.58,
        "key_click": 0.22,
        "damper_noise": 0.15,
        "tremolo_rate": 5.5,
        "tremolo_depth": 0.32,
        "brightness": 0.64,
        "decay": 1.8,
        "stereo_width": 0.35,
    },
    "clavinet_d6": {
        "model": "clavinet",
        "tine_bell": 0.55,
        "bark": 0.48,
        "key_click": 0.45,
        "damper_noise": 0.2,
        "tremolo_rate": 0.0,
        "tremolo_depth": 0.0,
        "brightness": 0.82,
        "decay": 0.85,
        "stereo_width": 0.3,
    },
    "studio_grand": {
        "model": "acoustic_piano",
        "tine_bell": 0.32,
        "bark": 0.15,
        "key_click": 0.24,
        "damper_noise": 0.18,
        "tremolo_rate": 0.0,
        "tremolo_depth": 0.0,
        "brightness": 0.72,
        "decay": 3.2,
        "stereo_width": 0.5,
    },
}


def _model_voice_faust(model: ElectricPianoModel) -> str:
    """Return the Faust voice oscillator/resonator expression for ``model``."""
    if model == "tine":
        # Fundamental tine + bell overtone (approx 7th/inharmonic partial) + warm bark saturation
        return """
        fund = os.osc(f) * en.adsr(0.0015, decay * 0.85, 0.18, 0.22, gate);
        bell = (_nyq_osc(6.98) * 0.45 + _nyq_osc(13.7) * 0.2)
               * en.ar(0.0005, max(0.015, decay * 0.12), gate)
               * tine_bell * (0.4 + 0.6 * gain);
        harm2 = _nyq_osc(2.0) * 0.22 * en.adsr(0.002, decay * 0.45, 0.08, 0.18, gate);
        raw_voice = fund + harm2 + bell;
        """
    if model == "reed":
        # Asymmetric reed harmonics (2nd + 3rd) with prominent bark drive on high velocity
        return """
        fund = os.osc(f) * en.adsr(0.001, decay * 0.75, 0.14, 0.18, gate);
        odd3 = _nyq_osc(3.01) * (0.28 + 0.35 * bark * gain)
               * en.adsr(0.001, decay * 0.35, 0.05, 0.14, gate);
        bell = _nyq_osc(5.04) * 0.18 * tine_bell * en.ar(0.0008, 0.09, gate);
        raw_voice = fund + odd3 + bell;
        """
    if model == "clavinet":
        # Plucked string pulse/sawtooth with tight percussive decay and twangy pickup comb
        return """
        env_main = en.adsr(0.0006, decay * 0.45, 0.05, 0.08, gate);
        plk = (os.sawtooth(f) * 0.65 - _nyq_saw(2.0) * 0.35) * env_main;
        twang = _nyq_osc(4.0) * 0.25 * tine_bell * en.ar(0.0004, 0.06, gate);
        raw_voice = plk + twang;
        """
    # acoustic_piano: rich multi-partial string resonance with slight detuned unison
    return """
    env_main = en.adsr(0.0015, decay, 0.12, 0.28, gate);
    s1 = _nyq_osc(0.9992) + _nyq_osc(1.0008);
    s2 = _nyq_osc(2.001) * 0.42 * en.adsr(0.001, decay * 0.65, 0.06, 0.22, gate);
    s3 = _nyq_osc(3.003) * 0.22 * en.adsr(0.001, decay * 0.4, 0.03, 0.16, gate);
    s4 = _nyq_osc(4.006) * 0.14 * tine_bell * en.ar(0.0008, max(0.05, decay * 0.2), gate);
    raw_voice = (s1 * 0.5 + s2 + s3 + s4) * env_main;
    """


def _build_electric_piano_dsp(model: ElectricPianoModel) -> str:
    key = ("electric_piano", model)
    with _TOPOLOGY_DSP_CACHE_LOCK:
        cached = _TOPOLOGY_DSP_CACHE.get(key)
        if cached is not None:
            return cached

    voice_block = _model_voice_faust(model)
    dsp = f"""
import("stdfaust.lib");

freq = hslider("freq", 261.63, 20.0, 8000.0, 0.01);
gain = hslider("gain", 0.7, 0.0, 1.0, 0.001);
gate = button("gate");

tine_bell = hslider("tine_bell", 0.4, 0.0, 1.0, 0.001) : si.smoo;
bark = hslider("bark", 0.35, 0.0, 1.0, 0.001) : si.smoo;
key_click = hslider("key_click", 0.2, 0.0, 1.0, 0.001) : si.smoo;
damper_noise = hslider("damper_noise", 0.15, 0.0, 1.0, 0.001) : si.smoo;
tremolo_rate = hslider("tremolo_rate", 4.0, 0.0, 16.0, 0.01) : si.smoo;
tremolo_depth = hslider("tremolo_depth", 0.2, 0.0, 1.0, 0.001) : si.smoo;
brightness = hslider("brightness", 0.6, 0.05, 1.0, 0.001) : si.smoo;
decay = hslider("decay", 2.2, 0.1, 8.0, 0.01) : si.smoo;
stereo_width = hslider("stereo_width", 0.45, 0.0, 1.0, 0.001) : si.smoo;

{_SOFT_LIM_FAUST}
{FAUST_TRUE_STEREO_WIDTH_DEF}

f = max(20.0, min(ma.SR * 0.42, freq));
_nyq_osc(ratio) = select2((f * ratio) < (0.45 * ma.SR), 0.0, os.osc(min(0.45 * ma.SR, max(20.0, f * ratio))));
_nyq_saw(ratio) = select2((f * ratio) < (0.45 * ma.SR), 0.0, os.sawtooth(min(0.45 * ma.SR, max(20.0, f * ratio))));
{voice_block}

// Mechanical key-click transient on attack and damper thump on release
click_env = en.ar(0.0002, 0.006, gate);
click_sig = (no.noise : fi.bandpass(1, 1400.0, 4800.0)) * click_env * key_click * 0.35;
rel_trig = (gate' > 0.5) & (gate <= 0.5);
damp_env = en.ar(0.001, 0.028, rel_trig);
damp_sig = (no.noise : fi.lowpass(1, 320.0)) * damp_env * damper_noise * 0.4;

// Bark / pickup asymmetric saturation driven by velocity
drive_amt = 1.0 + bark * (1.2 + 2.8 * gain);
driven = ma.tanh((raw_voice + click_sig) * drive_amt) / max(1.0, ma.tanh(drive_amt));

// Velocity-sensitive tone lowpass
cut_hz = max(250.0, min(14000.0, 450.0 + brightness * (5500.0 + 7500.0 * gain)));
toned = (driven + damp_sig) : fi.lowpass(2, cut_hz);

// Stereo autopan / tremolo (autopan for tine, mono-amplitude tremolo for reed/others)
trem_lfo = os.osc(max(0.01, tremolo_rate));
trem_l = 1.0 - tremolo_depth * 0.5 * (1.0 + trem_lfo);
trem_r = 1.0 - tremolo_depth * 0.5 * (1.0 - trem_lfo);

_clean = toned : fi.svf.hp(20.0, 0.70710678);
sig_l = _soft_lim(_clean * gain * 0.72 * trem_l);
sig_r = _soft_lim(_clean * gain * 0.72 * trem_r);
_bus_lim = _ <: _, max(1.0, (abs : an.amp_follower_ud(0.0005, 0.08)) / 0.82) : / : _soft_lim;
process = _ms_width_stereo(sig_l, sig_r, stereo_width) : (_soft_lim : fi.svf.hp(20.0, 0.70710678)), (_soft_lim : fi.svf.hp(20.0, 0.70710678));
effect = (fi.svf.hp(20.0, 0.70710678) : _bus_lim), (fi.svf.hp(20.0, 0.70710678) : _bus_lim);
"""
    with _TOPOLOGY_DSP_CACHE_LOCK:
        _TOPOLOGY_DSP_CACHE[key] = dsp
    return dsp


class ElectricPianoEngine(_ParameterizedFaustSynth):
    """Dedicated Faust JIT Electric & Acoustic Piano synthesizer.

    Models: ``"tine"`` (Rhodes-style), ``"reed"`` (Wurlitzer-style),
    ``"clavinet"`` (Clavinet D6-style), and ``"acoustic_piano"`` (studio grand).
    """

    def __init__(
        self,
        *,
        model: ElectricPianoModel = "tine",
        preset: str | None = None,
        tine_bell: float | Any = _UNSET,
        bark: float | Any = _UNSET,
        key_click: float | Any = _UNSET,
        damper_noise: float | Any = _UNSET,
        tremolo_rate: float | Any = _UNSET,
        tremolo_depth: float | Any = _UNSET,
        brightness: float | Any = _UNSET,
        decay: float | Any = _UNSET,
        stereo_width: float | Any = _UNSET,
        num_voices: int = 12,
        oversample: int = 2,
        adaptive_oversample: bool = True,
        voice_mode: str = "poly",
        glide_ms: float = 0.0,
        name: str | None = None,
        **extra_params: Any,
    ) -> None:
        if int(oversample) not in (1, 2, 4):
            raise ParameterValidationError(
                f"ElectricPianoEngine.oversample must be one of (1, 2, 4), got {oversample!r}"
            )
        if int(num_voices) < 1:
            raise ParameterValidationError(
                f"ElectricPianoEngine.num_voices must be >= 1, got {num_voices!r}"
            )

        base: dict[str, Any] = {}
        if preset is not None:
            pkey = str(preset).strip().lower()
            if pkey not in ELECTRIC_PIANO_PRESETS:
                valid = ", ".join(sorted(ELECTRIC_PIANO_PRESETS))
                raise LookupValidationError(
                    f"Unknown ElectricPianoEngine preset {preset!r}. Available: {valid}"
                )
            base.update(ELECTRIC_PIANO_PRESETS[pkey])
            if model == "tine" and "model" in base:
                model = base["model"]

        mdl = str(model).strip().lower()
        if mdl not in VALID_ELECTRIC_PIANO_MODELS:
            raise ParameterValidationError(
                f"ElectricPianoEngine.model must be one of {VALID_ELECTRIC_PIANO_MODELS}, got {model!r}"
            )
        self.model: ElectricPianoModel = mdl  # type: ignore[assignment]
        self.preset_name: str | None = preset

        param_inputs: dict[str, Any] = {
            "tine_bell": tine_bell,
            "bark": bark,
            "key_click": key_click,
            "damper_noise": damper_noise,
            "tremolo_rate": tremolo_rate,
            "tremolo_depth": tremolo_depth,
            "brightness": brightness,
            "decay": decay,
            "stereo_width": stereo_width,
        }
        resolved: dict[str, float] = {}
        for k, v in base.items():
            if k != "model" and isinstance(v, (int, float)):
                resolved[k] = float(v)
        for k, v in param_inputs.items():
            if v is not _UNSET:
                resolved[k] = float(v)
        for k, v in extra_params.items():
            if isinstance(v, (int, float)):
                resolved[k] = float(v)

        dsp_code = _build_electric_piano_dsp(self.model)
        self.name: str = name or preset or f"electric_piano_{self.model}"
        super().__init__(
            dsp_code=dsp_code,
            num_voices=int(num_voices),
            params=resolved,
            oversample=int(oversample),
            adaptive_oversample=bool(adaptive_oversample),
            voice_mode=voice_mode,
            glide_ms=float(glide_ms),
        )

    @classmethod
    def from_preset_name(
        cls, preset_name: str, **overrides: Any
    ) -> ElectricPianoEngine:
        """Instantiate an ``ElectricPianoEngine`` from a curated preset name."""
        return cls(preset=preset_name, **overrides)

    @classmethod
    def default_parameter_specs(cls, preset: str = "tine") -> dict[str, ParameterSpec]:
        mdl = preset if preset in VALID_ELECTRIC_PIANO_MODELS else "tine"
        return _specs_from_faust_dsp(_build_electric_piano_dsp(mdl))

    def inspect(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "engine": "ElectricPianoEngine",
            "model": self.model,
            "preset": self.preset_name,
            "num_voices": int(self.num_voices),
            "oversample": int(self.oversample),
            "voice_mode": str(self.voice_mode),
            "glide_ms": float(self.glide_ms),
            "params": dict(self.params),
        }

    def to_preset(
        self, name: str | None = None, *, tags: list[str] | None = None
    ) -> Preset:
        from vibewhl.core.presets import Preset

        return Preset(
            name=name or self.name,
            kind="electric_piano",
            tags=list(tags or ["keys", "electric_piano", self.model]),
            instrument="electric_piano",
            params={
                "model": self.model,
                "preset": self.preset_name,
                "num_voices": int(self.num_voices),
                "oversample": int(self.oversample),
                "voice_mode": str(self.voice_mode),
                "glide_ms": float(self.glide_ms),
                **{k: float(v) for k, v in self.params.items()},
            },
        )

    @classmethod
    def from_preset(
        cls, preset: Preset, *, allow_custom_dsp: bool = False
    ) -> ElectricPianoEngine:
        _ = allow_custom_dsp
        if preset.kind != "electric_piano":
            raise ParameterValidationError(
                f"ElectricPianoEngine.from_preset() requires kind='electric_piano', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        mdl = raw.pop("model", "tine")
        pname = raw.pop("preset", None)
        num_voices = int(raw.pop("num_voices", 12))
        oversample = int(raw.pop("oversample", 2))
        voice_mode = str(raw.pop("voice_mode", "poly"))
        glide_ms = float(raw.pop("glide_ms", 0.0))
        return cls(
            model=mdl,
            preset=pname,
            num_voices=num_voices,
            oversample=oversample,
            voice_mode=voice_mode,
            glide_ms=glide_ms,
            name=preset.name,
            **raw,
        )


__all__ = [
    "ELECTRIC_PIANO_PRESETS",
    "VALID_ELECTRIC_PIANO_MODELS",
    "ElectricPianoEngine",
    "ElectricPianoModel",
]
